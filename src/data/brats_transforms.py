"""MONAI transform pipelines for BraTS 2021.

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
    """Validation pipeline: load → stack → normalize. No crop — sliding-window inference handles that."""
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
