"""Swin-UNETR for BraTS 2021 segmentation (Phase 2).

Thin factory around MONAI's ``SwinUNETR``. ``feature_size=48`` matches the standard
BraTS recipe from Hatamizadeh et al. (2022). MONAI is imported lazily so this module
is import-safe in environments without the ``[seg]`` extras.
"""

from __future__ import annotations

from typing import Any


def build_swin_unetr(
    in_channels: int = 4,
    out_channels: int = 3,
    feature_size: int = 48,
    drop_rate: float = 0.0,
    attn_drop_rate: float = 0.0,
    dropout_path_rate: float = 0.0,
    use_checkpoint: bool = False,
) -> Any:
    """Construct a MONAI ``SwinUNETR``.

    Input volume size is not declared up front (MONAI 1.5+ removed the ``img_size`` arg);
    the network accepts any 3D input whose spatial dims are divisible by 32 (4 Swin
    downsampling stages at stride 2 with patch size 2). ``feature_size=48`` matches the
    BraTS recipe from Hatamizadeh et al. (2022). ``use_checkpoint=True`` trades compute
    for memory.
    """
    from monai.networks.nets import SwinUNETR

    return SwinUNETR(
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
        drop_rate=drop_rate,
        attn_drop_rate=attn_drop_rate,
        dropout_path_rate=dropout_path_rate,
        use_checkpoint=use_checkpoint,
    )
