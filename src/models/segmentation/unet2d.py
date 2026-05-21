"""2D U-Net for the Phase 0 thin segmentation slice (single MRI slice → 3-region mask).

Kept as a thin factory around MONAI's ``UNet`` so that the model configuration lives
in Hydra YAML and the code stays declarative. MONAI is imported lazily for the same
reason as in :mod:`src.data.brats_transforms`.
"""

from __future__ import annotations

from typing import Any


def build_unet2d(
    in_channels: int = 4,
    out_channels: int = 3,
    channels: tuple[int, ...] = (16, 32, 64, 128, 256),
    strides: tuple[int, ...] = (2, 2, 2, 2),
    num_res_units: int = 2,
    dropout: float = 0.0,
) -> Any:
    """Construct a 2D MONAI ``UNet``.

    ``in_channels=4`` matches the four BraTS modalities stacked as channels;
    ``out_channels=3`` matches the three regions (WT, TC, ET) decoded by the dataset.
    """
    from monai.networks.nets import UNet

    return UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        dropout=dropout,
    )
