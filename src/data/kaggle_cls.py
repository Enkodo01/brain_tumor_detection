"""Kaggle 4-class Brain Tumor MRI classification dataset.

Expected on-disk layout (unchanged from the original Keras project):

    <root>/
        Training/
            glioma/
            meningioma/
            notumor/
            pituitary/
        Testing/
            (same four subfolders)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES: int = len(CLASS_NAMES)

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _scan_split(split_dir: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for name in CLASS_NAMES:
        cls_dir = split_dir / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for path in sorted(cls_dir.iterdir()):
            if path.suffix.lower() in _IMAGE_SUFFIXES:
                samples.append((path, CLASS_TO_IDX[name]))
    if not samples:
        raise RuntimeError(f"No images found under {split_dir}")
    return samples


class KaggleClsDataset(Dataset):
    """PyTorch ``Dataset`` for the Kaggle Brain Tumor MRI 4-class set.

    The ``transform`` callable receives a ``numpy.ndarray`` of shape (H, W, 3) in
    uint8 RGB. albumentations pipelines work out of the box via ``transform=A.Compose([...])``
    and ``return_tensors="pt"``-style outputs are produced by the caller.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "Training",
        transform: Callable | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        self.samples = _scan_split(split_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8)

        if self.transform is None:
            image = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        elif _looks_like_albumentations(self.transform):
            image = self.transform(image=arr)["image"]
        else:
            image = self.transform(arr)

        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        return image, int(label)

    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASS_NAMES

    def labels(self) -> np.ndarray:
        return np.asarray([y for _, y in self.samples], dtype=np.int64)


def _looks_like_albumentations(transform: Callable) -> bool:
    # albumentations Compose accepts and requires the ``image=`` kwarg
    return hasattr(transform, "transforms") and transform.__class__.__module__.startswith(
        "albumentations"
    )
