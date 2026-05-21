"""LightningModule for BraTS segmentation (Phase 0: 2D thin slice; Phase 2: 3D).

The label tensor coming in is the raw BraTS NIfTI integer label. The loss and metrics
operate on a 3-channel binary representation (WT, TC, ET) produced by
:func:`src.data.brats.labels_to_brats_regions`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightning as L
import torch
from torch import nn

from src.data.brats import labels_to_brats_regions


class SegmentationModule(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., Any] | None = None,
        roi_size: tuple[int, ...] = (96, 96, 96),
        sw_batch_size: int = 4,
        sw_overlap: float = 0.5,
        val_every_n_epochs: int = 1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer", "scheduler"])
        self.model = model
        self._optimizer_factory = optimizer
        self._scheduler_factory = scheduler
        self.roi_size = roi_size
        self.sw_batch_size = sw_batch_size
        self.sw_overlap = sw_overlap

        # Lazy imports keep this importable in environments without the [seg] extras
        # at module-load time (e.g. CI subsets that test only classification code).
        from monai.losses import DiceLoss

        self.loss = DiceLoss(sigmoid=True, include_background=True, smooth_nr=0.0, smooth_dr=1e-5)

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

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        from monai.inferers import sliding_window_inference
        from monai.metrics import DiceMetric

        image, target = self._extract_image_label(batch)
        with torch.no_grad():
            logits = sliding_window_inference(
                inputs=image,
                roi_size=self.roi_size,
                sw_batch_size=self.sw_batch_size,
                predictor=self.model,
                overlap=self.sw_overlap,
            )
        pred = (logits.sigmoid() > 0.5).float()
        dice = DiceMetric(include_background=True, reduction="mean_batch")
        dice(y_pred=pred, y=target)
        per_region = dice.aggregate().detach().cpu().tolist()
        names = ("WT", "TC", "ET")
        for name, value in zip(names, per_region, strict=False):
            self.log(f"val/dice_{name}", float(value), on_epoch=True, prog_bar=(name == "WT"))
        self.log("val/dice_mean", float(sum(per_region) / len(per_region)), on_epoch=True)

    def configure_optimizers(self) -> Any:
        optimizer = self._optimizer_factory(params=self.parameters())
        if self._scheduler_factory is None:
            return optimizer
        scheduler = self._scheduler_factory(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
