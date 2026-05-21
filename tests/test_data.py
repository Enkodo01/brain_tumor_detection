"""Tests for the Kaggle classification dataset and its DataModule."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.brats import discover_brats_cases, zscore_within_mask
from src.data.datamodule import KaggleClsDataModule
from src.data.kaggle_cls import CLASS_NAMES, NUM_CLASSES, KaggleClsDataset


def test_kaggle_dataset_lists_all_classes(kaggle_root: Path) -> None:
    ds = KaggleClsDataset(kaggle_root, split="Training", transform=None)
    assert len(ds) == NUM_CLASSES * 6
    labels = set(ds.labels().tolist())
    assert labels == set(range(NUM_CLASSES))


def test_kaggle_dataset_default_transform_returns_tensor(kaggle_root: Path) -> None:
    ds = KaggleClsDataset(kaggle_root, split="Training", transform=None)
    image, label = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32
    assert image.shape == (3, 64, 64)
    assert 0 <= label < NUM_CLASSES


def test_kaggle_datamodule_splits_train_val(kaggle_root: Path) -> None:
    dm = KaggleClsDataModule(
        root=kaggle_root,
        batch_size=2,
        num_workers=0,
        val_fraction=0.25,
        seed=0,
        persistent_workers=False,
    )
    dm.setup("fit")
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    # 24 samples total, val_fraction=0.25 → 6 val / 18 train.
    assert len(train_loader.dataset) == 18
    assert len(val_loader.dataset) == 6


def test_kaggle_datamodule_test_loader_uses_testing_split(kaggle_root: Path) -> None:
    dm = KaggleClsDataModule(
        root=kaggle_root,
        batch_size=4,
        num_workers=0,
        val_fraction=0.25,
        seed=0,
        persistent_workers=False,
    )
    dm.setup("test")
    test_loader = dm.test_dataloader()
    assert len(test_loader.dataset) == NUM_CLASSES * 6


def test_zscore_within_mask_only_normalizes_nonzero_region() -> None:
    # Two channels: first has a bright region embedded in zeros; second is all zeros.
    arr = torch.zeros((2, 5, 5))
    arr[0, 1:4, 1:4] = torch.tensor([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0], [11.0, 12.0, 13.0]])
    out = zscore_within_mask(arr)
    # Outside the mask (zeros) stays zero.
    assert torch.allclose(out[0, 0], torch.zeros(5))
    # Inside the mask is Z-scored — mean ≈ 0.
    mask = arr[0] > 0
    assert abs(out[0][mask].mean().item()) < 1e-5
    # All-zero channel survives.
    assert torch.allclose(out[1], torch.zeros_like(out[1]))


def test_discover_brats_cases_missing_root() -> None:
    import pytest

    with pytest.raises(FileNotFoundError):
        discover_brats_cases("/nonexistent/path/that/does/not/exist")


def test_class_names_matches_legacy_order() -> None:
    # Hard-coded sanity check: the order must match the legacy script's prediction code.
    assert CLASS_NAMES == ("glioma", "meningioma", "notumor", "pituitary")
