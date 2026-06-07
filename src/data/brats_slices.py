"""2D axial-slice datasets over the precomputed BraTS .npy volumes.

The 2D U-Net ablation ("does going 3D actually help?") trains on individual axial
slices and is validated per-slice, with predictions stacked back into a volume so its
Dice is computed on the same 3D cases as the 3D models. Both read the same precomputed
.npy (already cropped + normalized), and use the same seeded train/val split, so the
comparison is apples-to-apples.

Randomness uses torch's RNG (per-worker seeded by the DataLoader) rather than numpy's,
which would be duplicated across workers.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _crop_or_pad_2d(
    image: torch.Tensor, label: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random ``size``x``size`` crop (zero-padded first if the slice is smaller).

    Makes every training slice a uniform shape so a batch collates, and matches the
    2D U-Net's working resolution.
    """
    h, w = image.shape[1], image.shape[2]
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        image = F.pad(image, (0, pw, 0, ph))
        label = F.pad(label, (0, pw, 0, ph))
        h, w = image.shape[1], image.shape[2]
    top = int(torch.randint(0, h - size + 1, (1,)).item())
    left = int(torch.randint(0, w - size + 1, (1,)).item())
    image = image[:, top : top + size, left : left + size]
    label = label[:, top : top + size, left : left + size]
    return image, label


class BraTSSliceTrainDataset(Dataset):
    """Tumor-biased 2D axial slices for training the 2D U-Net.

    Length is ``len(records) * slices_per_case`` so each epoch sees several slices per
    case; ``pos_frac`` of draws are from slices that contain tumor (the rest are uniform
    over depth, so the model also sees tumor-free anatomy).
    """

    def __init__(
        self,
        records: list[dict],
        patch_size: int = 128,
        pos_frac: float = 0.9,
        slices_per_case: int = 8,
        augment: bool = True,
    ) -> None:
        self.records = records
        self.patch_size = patch_size
        self.pos_frac = pos_frac
        self.slices_per_case = slices_per_case
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records) * self.slices_per_case

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i % len(self.records)]
        img = np.load(rec["image"], mmap_mode="r")  # (4, H, W, D), only the slice is read
        lab_full = np.load(rec["label"])[0]  # (H, W, D), small
        depth = lab_full.shape[-1]
        tumor_z = np.nonzero(lab_full.any(axis=(0, 1)))[0]
        if len(tumor_z) and torch.rand(1).item() < self.pos_frac:
            z = int(tumor_z[int(torch.randint(len(tumor_z), (1,)).item())])
        else:
            z = int(torch.randint(depth, (1,)).item())

        image = torch.from_numpy(np.ascontiguousarray(img[:, :, :, z])).float()  # (4, H, W)
        label = torch.from_numpy(lab_full[:, :, z].astype(np.float32))[None]  # (1, H, W)
        image, label = _crop_or_pad_2d(image, label, self.patch_size)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                image, label = torch.flip(image, [1]), torch.flip(label, [1])
            if torch.rand(1).item() < 0.5:
                image, label = torch.flip(image, [2]), torch.flip(label, [2])
            image = image * (1.0 + (torch.rand(1).item() - 0.5) * 0.2)
            image = image + (torch.rand(1).item() - 0.5) * 0.2
        return {"image": image, "label": label, "case_id": rec["case_id"]}


class BraTSVolumeDataset(Dataset):
    """Full precomputed volume per case, for 2D per-slice validation + 3D-Dice scoring."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        image = torch.from_numpy(np.load(rec["image"]).astype(np.float32))  # (4, H, W, D)
        label = torch.from_numpy(np.load(rec["label"]).astype(np.float32))  # (1, H, W, D)
        return {"image": image, "label": label, "case_id": rec["case_id"]}
