"""MONAI transform pipelines for BraTS-GLI 2023.

The MONAI imports are deferred to function bodies so that this module can be imported
in CI without the ``[seg]`` extras installed (tests use synthetic tensors directly).
"""

from __future__ import annotations

from typing import Any


def train_transforms(
    patch_size: tuple[int, int, int] = (96, 96, 96),
    pos: float = 1.0,
    neg: float = 1.0,
    num_samples: int = 1,
) -> Any:
    """Standard BraTS training pipeline: load → channel-first → stack → normalize → crop → augment.

    Uses ``RandCropByPosNegLabeld`` with ``pos:neg = 1:1`` because background voxels
    dominate (~99%); uniform random crops would rarely sample tumor.
    """
    from monai.transforms import (
        Compose,
        ConcatItemsd,
        EnsureChannelFirstd,
        EnsureTyped,
        LoadImaged,
        NormalizeIntensityd,
        RandCropByPosNegLabeld,
        RandFlipd,
        RandGaussianNoised,
        RandRotate90d,
        RandScaleIntensityd,
        RandShiftIntensityd,
    )

    return Compose(
        [
            LoadImaged(keys=["image", "label"], image_only=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ConcatItemsd(keys=["image"], name="image", dim=0),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                pos=pos,
                neg=neg,
                num_samples=num_samples,
                image_key="image",
                image_threshold=0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 1)),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.1),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def val_transforms() -> Any:
    """Validation pipeline: load → stack → normalize. No crop - sliding-window inference handles that."""
    from monai.transforms import (
        Compose,
        ConcatItemsd,
        EnsureChannelFirstd,
        EnsureTyped,
        LoadImaged,
        NormalizeIntensityd,
    )

    return Compose(
        [
            LoadImaged(keys=["image", "label"], image_only=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ConcatItemsd(keys=["image"], name="image", dim=0),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def precompute_transforms() -> Any:
    """Deterministic prefix applied once per case by ``scripts/preprocess_brats.py``.

    load → channel-first → concat modalities → crop to brain bbox → z-score normalize.
    ``CropForegroundd`` runs *before* normalization while background is still exactly
    zero (z-scoring pushes some brain voxels negative, which would confuse the ``>0``
    foreground test). Normalizing the cropped volume is numerically identical to
    normalizing the full volume because the non-zero voxel set is unchanged.
    """
    from monai.transforms import (
        Compose,
        ConcatItemsd,
        CropForegroundd,
        EnsureChannelFirstd,
        LoadImaged,
        NormalizeIntensityd,
    )

    return Compose(
        [
            LoadImaged(keys=["image", "label"], image_only=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ConcatItemsd(keys=["image"], name="image", dim=0),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        ]
    )


def _load_precomputed_npy(data: dict) -> dict:
    """Load the precomputed .npy arrays referenced by the ``image``/``label`` paths.

    Module-level (not a closure) so it stays picklable for spawn DataLoader workers.
    """
    import numpy as np
    import torch

    d = dict(data)
    d["image"] = torch.as_tensor(np.load(d["image"]).astype(np.float32))  # (4, H, W, D)
    d["label"] = torch.as_tensor(np.load(d["label"]).astype(np.float32))  # (1, H, W, D)
    return d


def precomputed_train_transforms(
    patch_size: tuple[int, int, int] = (96, 96, 96),
    pos: float = 1.0,
    neg: float = 1.0,
    num_samples: int = 1,
) -> Any:
    """Training pipeline for precomputed cases: load .npy → random crop → augment.

    The expensive deterministic work (NIfTI decode, foreground crop, normalize) is
    already baked into the .npy by the preprocessing script, so only the random
    transforms run per batch. Crops now sample from the brain bbox rather than the
    full 240³ volume, which is strictly better (fewer pure-background patches).
    """
    from monai.transforms import (
        Compose,
        EnsureTyped,
        RandCropByPosNegLabeld,
        RandFlipd,
        RandGaussianNoised,
        RandRotate90d,
        RandScaleIntensityd,
        RandShiftIntensityd,
    )

    return Compose(
        [
            _load_precomputed_npy,
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                pos=pos,
                neg=neg,
                num_samples=num_samples,
                image_key="image",
                image_threshold=0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 1)),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.1),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def precomputed_val_transforms() -> Any:
    """Validation pipeline for precomputed cases: load .npy only (already normalized)."""
    from monai.transforms import Compose, EnsureTyped

    return Compose([_load_precomputed_npy, EnsureTyped(keys=["image", "label"])])
