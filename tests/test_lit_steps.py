"""Smoke-test the classification Lightning module's train/val steps end-to-end on CPU."""

from __future__ import annotations

from pathlib import Path

import lightning as L
import torch

from src.data.datamodule import KaggleClsDataModule
from src.lit.cls_module import ClassificationModule
from src.models.classification.baseline_cnn import BaselineCNN


def _build_module() -> ClassificationModule:
    model = BaselineCNN(num_classes=4, in_channels=3, img_size=64)

    def opt_factory(params: torch.nn.Parameter) -> torch.optim.Optimizer:
        return torch.optim.Adam(params, lr=1e-3)

    return ClassificationModule(model=model, optimizer=opt_factory)


def test_classification_module_training_step_returns_scalar_loss() -> None:
    module = _build_module()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3])
    loss = module.training_step((x, y), batch_idx=0)
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()


def test_classification_module_fits_one_short_epoch(kaggle_root: Path) -> None:
    dm = KaggleClsDataModule(
        root=kaggle_root,
        batch_size=2,
        num_workers=0,
        val_fraction=0.25,
        seed=0,
        persistent_workers=False,
    )
    # Override the default transform path: the synthetic images are 64×64; the baseline
    # CNN works on any divisible-by-8 size, so we use a tiny img_size.
    module = _build_module()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2,
        log_every_n_steps=1,
        enable_progress_bar=False,
        enable_checkpointing=False,
        logger=False,
        deterministic="warn",
    )
    trainer.fit(model=module, datamodule=dm)
    assert trainer.state.finished
