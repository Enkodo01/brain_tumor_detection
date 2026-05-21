"""albumentations transforms for the 4-class brain MRI classification task.

Imports are lazy so this module can be referenced from Hydra configs without forcing
the ``[cls]`` extras to be installed in every environment (e.g. dev-only CI).
"""

from __future__ import annotations

from typing import Any

# ImageNet normalization stats (used by timm pretrained models). The Kaggle MRI images
# are JPEGs already in [0,255] uint8 RGB; this is a domain shift but is consistent with
# how every published medical-imaging benchmark uses ImageNet-pretrained backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transforms(img_size: int = 224) -> Any:
    """Training augmentations.

    Deliberately moderate: brain MRI scans are largely upright with a fixed orientation
    on axial slices, so heavy geometric jitter hurts. The augmentations target intensity
    and small-scale perturbations.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, value=0),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.5, border_mode=0),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),
            A.CoarseDropout(
                max_holes=4,
                max_height=img_size // 16,
                max_width=img_size // 16,
                min_holes=1,
                p=0.2,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def eval_transforms(img_size: int = 224) -> Any:
    """Validation / test pipeline: resize, normalize, tensorify. No randomness."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, value=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def baseline_train_transforms(img_size: int = 128) -> Any:
    """Training transforms for the legacy 3-layer CNN baseline.

    Matches the original Keras model's input distribution (128×128, scaled to [0, 1])
    and replays its augmentation menu (RandomFlip / RandomRotation / RandomZoom) in
    albumentations form so the PyTorch baseline row is a fair apples-to-apples
    reproduction of the 90%-accuracy number reported by the Keras code in ``legacy/``.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.5, border_mode=0),
            A.Affine(scale=(0.9, 1.1), p=0.5),  # mirrors Keras' RandomZoom(0.1)
            # mean=0, std=1, max_pixel_value=255 → pixels land in [0, 1].
            A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )


def baseline_eval_transforms(img_size: int = 128) -> Any:
    """Validation / test pipeline for the baseline CNN. Plain resize + [0, 1] scaling."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
