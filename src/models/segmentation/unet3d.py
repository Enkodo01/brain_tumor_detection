"""3D U-Net for BraTS 2021 segmentation (Phase 2).

Thin factory around MONAI's ``UNet`` with ``spatial_dims=3``. Same shape conventions
as the 2D variant (4 input channels = stacked modalities, 3 output channels = WT/TC/ET
binary regions). MONAI is imported lazily so this module is import-safe in
environments without the ``[seg]`` extras.
"""

from __future__ import annotations

from typing import Any


def build_unet3d(
    in_channels: int = 4,
    out_channels: int = 3,
    channels: tuple[int, ...] = (16, 32, 64, 128, 256),
    strides: tuple[int, ...] = (2, 2, 2, 2),
    num_res_units: int = 2,
    dropout: float = 0.0,
) -> Any:
    """Construct a 3D MONAI ``UNet``.

    Defaults match the standard MONAI BraTS recipe. Patch size is controlled by the
    data pipeline / sliding-window inference, not by the model.
    """
    from monai.networks.nets import UNet

    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        dropout=dropout,
    )
