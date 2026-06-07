"""Shared inference helpers for the segmentation models."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def predict_volume_2d(
    model: torch.nn.Module,
    image: torch.Tensor,
    chunk_size: int = 32,
    pad_multiple: int = 16,
) -> torch.Tensor:
    """Run a 2D model over every axial slice of a ``(1, C, H, W, D)`` volume and stack the
    binarized predictions back into ``(1, R, H, W, D)``.

    Slices form the batch dimension; H/W are zero-padded to a multiple of ``pad_multiple``
    (the 2D U-Net's total downsampling factor) and cropped back afterwards. Processing in
    chunks of ``chunk_size`` slices bounds peak memory.
    """
    vol = image[0].permute(3, 0, 1, 2)  # (D, C, H, W)
    depth, _, h, w = vol.shape
    ph = (pad_multiple - h % pad_multiple) % pad_multiple
    pw = (pad_multiple - w % pad_multiple) % pad_multiple
    vol = F.pad(vol, (0, pw, 0, ph))
    chunks = []
    with torch.no_grad():
        for start in range(0, depth, chunk_size):
            logits = model(vol[start : start + chunk_size])
            chunks.append((logits.sigmoid() > 0.5).float())
    pred = torch.cat(chunks, dim=0)[:, :, :h, :w]  # (D, R, H, W)
    return pred.permute(1, 2, 3, 0).unsqueeze(0)  # (1, R, H, W, D)
