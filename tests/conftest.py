"""Shared pytest fixtures.

All fixtures are synthetic - they produce tensors/files that match the expected shapes
and on-disk layout, so the tests work without downloading any real data.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.kaggle_cls import CLASS_NAMES


@pytest.fixture()
def kaggle_root(tmp_path: Path) -> Iterator[Path]:
    """Create a tiny on-disk Kaggle-shaped dataset (4 classes × 6 PNGs per split).

    Six per class leaves room for a stratified train/val split that yields at least
    one sample per class in each fold (sklearn requires ≥ n_classes per split).
    """
    rng = np.random.default_rng(123)
    for split in ("Training", "Testing"):
        for cls in CLASS_NAMES:
            (tmp_path / split / cls).mkdir(parents=True, exist_ok=True)
            for i in range(6):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(tmp_path / split / cls / f"sample_{i:03d}.png")
    yield tmp_path


@pytest.fixture()
def brats_label_tensor() -> object:
    """A small integer tensor exercising the BraTS 2023 label set {0, 1, 2, 3}."""
    import torch

    return torch.tensor(
        [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
            [0, 0, 3, 3],
        ],
        dtype=torch.int64,
    )
