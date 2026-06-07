"""DataModule that pairs Kaggle classification with BraTS 2D segmentation for MTL.

Composes two existing datamodules (passed in, Hydra-instantiated) and serves a combined
training stream ``{"cls": ..., "seg": ...}`` via Lightning's ``CombinedLoader``.
Validation uses the classification val set only — the headline metric is classification.

The combined loader is used for *every* alpha (including the alpha=0 baseline) so the
data pipeline and per-epoch step count are identical across the sweep; only the seg
*loss weight* changes. ``mode="max_size_cycle"`` cycles the shorter loader.
"""

from __future__ import annotations

from typing import Any

import lightning as L
from torch.utils.data import DataLoader


class MTLDataModule(L.LightningDataModule):
    def __init__(self, cls: L.LightningDataModule, seg: L.LightningDataModule) -> None:
        super().__init__()
        self.cls = cls
        self.seg = seg

    def setup(self, stage: str | None = None) -> None:
        self.cls.setup(stage)
        self.seg.setup(stage)

    def train_dataloader(self) -> Any:
        from lightning.pytorch.utilities.combined_loader import CombinedLoader

        return CombinedLoader(
            {"cls": self.cls.train_dataloader(), "seg": self.seg.train_dataloader()},
            mode="max_size_cycle",
        )

    def val_dataloader(self) -> DataLoader:
        return self.cls.val_dataloader()

    def test_dataloader(self) -> DataLoader:
        return self.cls.test_dataloader()
