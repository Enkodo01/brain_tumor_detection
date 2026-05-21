"""LightningModule for 4-class brain MRI classification.

The model, optimizer factory, and scheduler factory are *passed in* (not built here)
so the module stays Hydra-friendly: every component is composed in
``configs/`` and instantiated in ``src/train.py``.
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

from src.data.kaggle_cls import NUM_CLASSES


class ClassificationModule(L.LightningModule):
    """Train/val/test step bundle for multi-class image classification."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., Any] | None = None,
        num_classes: int = NUM_CLASSES,
        class_weights: list[float] | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        # Avoid pickling the model/factories into the Lightning checkpoint hparams blob.
        self.save_hyperparameters(ignore=["model", "optimizer", "scheduler"])

        self.model = model
        self._optimizer_factory = optimizer
        self._scheduler_factory = scheduler

        weight = torch.tensor(class_weights, dtype=torch.float) if class_weights else None
        self.criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

        metric_kwargs = {"num_classes": num_classes, "average": "macro"}
        self.train_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_f1 = MulticlassF1Score(**metric_kwargs)
        self.val_auroc = MulticlassAUROC(num_classes=num_classes, average="macro")
        self.val_ece = MulticlassCalibrationError(num_classes=num_classes, n_bins=15)
        self.test_acc = MulticlassAccuracy(num_classes=num_classes)
        self.test_f1 = MulticlassF1Score(**metric_kwargs)
        self.test_auroc = MulticlassAUROC(num_classes=num_classes, average="macro")
        self.test_ece = MulticlassCalibrationError(num_classes=num_classes, n_bins=15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        logits = self.model(x)
        loss = self.criterion(logits, y)
        return loss, logits, y

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        del batch_idx  # required by Lightning API, not used here
        loss, logits, y = self._step(batch)
        self.train_acc.update(logits.softmax(dim=-1), y)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        loss, logits, y = self._step(batch)
        probs = logits.softmax(dim=-1)
        self.val_acc.update(probs, y)
        self.val_f1.update(probs, y)
        self.val_auroc.update(probs, y)
        self.val_ece.update(probs, y)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_epoch=True)
        self.log("val/auroc", self.val_auroc, on_epoch=True)
        self.log("val/ece", self.val_ece, on_epoch=True)

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        _, logits, y = self._step(batch)
        probs = logits.softmax(dim=-1)
        self.test_acc.update(probs, y)
        self.test_f1.update(probs, y)
        self.test_auroc.update(probs, y)
        self.test_ece.update(probs, y)
        self.log("test/acc", self.test_acc, on_epoch=True)
        self.log("test/f1", self.test_f1, on_epoch=True)
        self.log("test/auroc", self.test_auroc, on_epoch=True)
        self.log("test/ece", self.test_ece, on_epoch=True)

    def configure_optimizers(self) -> Any:
        optimizer = self._optimizer_factory(params=self.parameters())
        if self._scheduler_factory is None:
            return optimizer
        scheduler = self._scheduler_factory(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
