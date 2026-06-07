"""LightningModule for BraTS segmentation (Phase 0: 2D thin slice; Phase 2: 3D).

The label tensor coming in is the raw BraTS NIfTI integer label. The loss and metrics
operate on a 3-channel binary representation (WT, TC, ET) produced by
:func:`src.data.brats.labels_to_brats_regions`.

Validation runs sliding-window inference at native volume resolution and accumulates
per-region Dice and HD95 across the val set via state-bearing MONAI metrics. The
validation frequency is owned by the trainer (``check_val_every_n_epoch``), not by
this module.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightning as L
import torch
from torch import nn

from src.data.brats import REGION_NAMES, labels_to_brats_regions


class SegmentationModule(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., Any] | None = None,
        roi_size: tuple[int, ...] = (96, 96, 96),
        sw_batch_size: int = 4,
        sw_overlap: float = 0.5,
        loss: str = "dicece",
        mode: str = "3d",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer", "scheduler"])
        self.model = model
        self._optimizer_factory = optimizer
        self._scheduler_factory = scheduler
        self.roi_size = roi_size
        self.sw_batch_size = sw_batch_size
        self.sw_overlap = sw_overlap
        # "3d": volumetric sliding-window validation. "2d": the model is a 2D net trained
        # on slices; validation predicts each axial slice and stacks them back into a
        # volume so Dice/HD95 are still computed in 3D (comparable to the 3D models).
        if mode not in ("3d", "2d"):
            raise ValueError(f"Unknown mode '{mode}', expected '3d' or '2d'")
        self.mode = mode

        # Lazy imports keep this importable in environments without the [seg] extras
        # at module-load time (e.g. CI subsets that test only classification code).
        from monai.losses import DiceCELoss, DiceLoss
        from monai.metrics import DiceMetric, HausdorffDistanceMetric

        # DiceCE (Dice + per-channel BCE) is the default: pure Dice with smooth_nr=0 was
        # unstable on the small 3D U-Net (2/3 seeds collapsed to ~0.62 WT and plateaued),
        # while the CE term keeps gradients informative when a region's Dice degenerates.
        # ``loss="dice"`` reproduces the original pure-Dice recipe for the ablation row.
        if loss == "dice":
            self.loss = DiceLoss(
                sigmoid=True, include_background=True, smooth_nr=1e-5, smooth_dr=1e-5
            )
        elif loss == "dicece":
            self.loss = DiceCELoss(
                sigmoid=True, include_background=True, smooth_nr=1e-5, smooth_dr=1e-5
            )
        else:
            raise ValueError(f"Unknown loss '{loss}', expected 'dicece' or 'dice'")
        # State-bearing metrics: accumulate per-region values across val batches, then
        # aggregate at on_validation_epoch_end. ``reduction="mean_batch"`` returns one
        # value per region channel.
        self._val_dice = DiceMetric(include_background=True, reduction="mean_batch")
        self._val_hd95 = HausdorffDistanceMetric(
            include_background=True,
            reduction="mean_batch",
            percentile=95.0,
            directed=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _extract_image_label(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image = batch["image"]
        # MONAI label tensor is single-channel integer; collapse channel dim before mapping.
        raw = batch["label"]
        if raw.dim() in (4, 5) and raw.shape[1] == 1:
            raw = raw.squeeze(1)
        regions = torch.stack([labels_to_brats_regions(r) for r in raw], dim=0)
        return image, regions.to(image.device)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx  # required by Lightning API, not used here
        image, target = self._extract_image_label(batch)
        logits = self.model(image)
        loss = self.loss(logits, target)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_dice.reset()
        self._val_hd95.reset()

    def _predict_volume_2d(self, image: torch.Tensor) -> torch.Tensor:
        """Run the 2D model over every axial slice and stack into a 3D prediction.

        ``image`` is ``(1, C, H, W, D)``. Slices become the batch dim; H/W are zero-padded
        to a multiple of 16 (the 2D U-Net has four stride-2 levels) and cropped back.
        """
        from torch.nn import functional as F

        vol = image[0].permute(3, 0, 1, 2)  # (D, C, H, W)
        depth, _, h, w = vol.shape
        ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
        vol = F.pad(vol, (0, pw, 0, ph))
        chunks = []
        with torch.no_grad():
            for start in range(0, depth, 32):
                logits = self.model(vol[start : start + 32])
                chunks.append((logits.sigmoid() > 0.5).float())
        pred = torch.cat(chunks, dim=0)[:, :, :h, :w]  # (D, R, H, W)
        return pred.permute(1, 2, 3, 0).unsqueeze(0)  # (1, R, H, W, D)

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        image, target = self._extract_image_label(batch)
        if self.mode == "2d":
            pred = self._predict_volume_2d(image)
        else:
            from monai.inferers import sliding_window_inference

            with torch.no_grad():
                logits = sliding_window_inference(
                    inputs=image,
                    roi_size=self.roi_size,
                    sw_batch_size=self.sw_batch_size,
                    predictor=self.model,
                    overlap=self.sw_overlap,
                )
            pred = (logits.sigmoid() > 0.5).float()
        self._val_dice(y_pred=pred, y=target)
        self._val_hd95(y_pred=pred, y=target)

    def on_validation_epoch_end(self) -> None:
        per_region_dice = self._val_dice.aggregate().detach().cpu().tolist()
        per_region_hd95 = self._val_hd95.aggregate().detach().cpu().tolist()

        for name, dice_val in zip(REGION_NAMES, per_region_dice, strict=True):
            self.log(f"val/dice_{name}", float(dice_val), on_epoch=True, prog_bar=(name == "WT"))
        self.log(
            "val/dice_mean",
            float(sum(per_region_dice) / len(per_region_dice)),
            on_epoch=True,
            prog_bar=True,
        )
        for name, hd_val in zip(REGION_NAMES, per_region_hd95, strict=True):
            # HD95 can return inf when one side of the comparison is empty (e.g., no ET
            # predicted on a case without ET). Log as nan in that case so the epoch
            # average isn't poisoned to inf.
            scalar = float("nan") if hd_val == float("inf") else float(hd_val)
            self.log(f"val/hd95_{name}", scalar, on_epoch=True)

    def configure_optimizers(self) -> Any:
        optimizer = self._optimizer_factory(params=self.parameters())
        if self._scheduler_factory is None:
            return optimizer
        scheduler = self._scheduler_factory(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
