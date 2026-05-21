"""PyTorch port of the original Keras 3-layer CNN used in ``legacy/model.py``.

Kept architecturally faithful (16 → 32 → 64 filters, ReLU, max-pool, FC-128 head)
so that the row in the headline results table is a fair apples-to-apples baseline.
Augmentation is NOT included here — that was an internal Keras layer in the original;
in this project augmentation lives in the data pipeline (albumentations).
"""

from __future__ import annotations

import torch
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 4, in_channels: int = 3, img_size: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        feat_size = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * feat_size * feat_size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
