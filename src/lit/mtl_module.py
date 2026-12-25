"""LightningModule for the multi-task study.

Trains a shared-encoder model on two tasks at once: 4-class Kaggle classification
(primary) and BraTS 2D tumor segmentation (auxiliary). Each training step consumes a
combined batch ``{"cls": (x, y), "seg": {"image", "label"}}`` and optimizes
``L = L_cls + alpha * L_seg``. Validation reports classification metrics only - the
research question is whether the auxiliary task improves classification.

``alpha = 0`` is the classification-only baseline: identical data pipeline and schedule,
seg loss simply switched off. For alpha > 0 the BraTS slices also update the encoder's
BatchNorm statistics, so the comparison does not isolate the auxiliary loss.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightning as L
import torch
from torch import nn
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassCalibrationError,
    MulticlassF1Score,
)

from src.data.brats import labels_to_brats_regions


class MTLModule(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., Any] | None = None,
        num_classes: int = 4,
        alpha: float = 0.5,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer", "scheduler"])
        self.model = model
        self._optimizer_factory = optimizer
        self._scheduler_factory = scheduler
        self.alpha = alpha
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self._seg_loss: Any = None  # lazy (monai)

        self.val_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")
        self.val_auroc = MulticlassAUROC(num_classes=num_classes, average="macro")
        self.val_ece = MulticlassCalibrationError(num_classes=num_classes, n_bins=15)

    def _seg_criterion(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self._seg_loss is None:
            from monai.losses import DiceCELoss

            self._seg_loss = DiceCELoss(
                sigmoid=True, include_background=True, smooth_nr=1e-5, smooth_dr=1e-5
            )
        return self._seg_loss(logits, target)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_cls(x)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        del batch_idx
        cls_batch = batch["cls"] if isinstance(batch, dict) else batch
        x_cls, y_cls = cls_batch
        l_cls = self.cls_loss(self.model.forward_cls(x_cls), y_cls)
        self.log("train/loss_cls", l_cls, on_step=False, on_epoch=True, prog_bar=True)

        loss = l_cls
        if self.alpha > 0 and isinstance(batch, dict) and "seg" in batch:
            seg = batch["seg"]
            raw = seg["label"]
            if raw.dim() == 4 and raw.shape[1] == 1:
                raw = raw.squeeze(1)
            target = torch.stack([labels_to_brats_regions(r) for r in raw]).to(x_cls.device)
            l_seg = self._seg_criterion(self.model.forward_seg(seg["image"]), target)
            loss = l_cls + self.alpha * l_seg
            self.log("train/loss_seg", l_seg, on_step=False, on_epoch=True)
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        del batch_idx
        x, y = batch
        probs = self.model.forward_cls(x).softmax(dim=1)
        self.val_acc.update(probs, y)
        self.val_f1.update(probs, y)
        self.val_auroc.update(probs, y)
        self.val_ece.update(probs, y)

    def on_validation_epoch_end(self) -> None:
        self.log("val/acc", self.val_acc.compute(), prog_bar=True)
        self.log("val/f1", self.val_f1.compute())
        self.log("val/auroc", self.val_auroc.compute())
        self.log("val/ece", self.val_ece.compute(), prog_bar=True)
        for metric in (self.val_acc, self.val_f1, self.val_auroc, self.val_ece):
            metric.reset()

    def configure_optimizers(self) -> Any:
        optimizer = self._optimizer_factory(self.parameters())
        if self._scheduler_factory is None:
            return optimizer
        scheduler = self._scheduler_factory(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
