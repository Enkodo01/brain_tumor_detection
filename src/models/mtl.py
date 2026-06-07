"""Multi-task model: a shared 2D encoder with a classification head and a U-Net
segmentation head (Phase 3 MTL study).

The EfficientNet encoder body is the representation under test and is **fully shared**.
Only a thin per-task input projection and the two task heads differ: classification
images are 3-channel (ImageNet-normalized MRI), segmentation inputs are 4-channel
(BraTS modalities), so segmentation gets a 1x1 adapter onto the encoder's 3-channel stem.

`timm` is imported lazily so the package stays importable without the `[cls]` extras.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _DecoderBlock(nn.Module):
    """Upsample x2, concatenate the encoder skip, then two conv-BN-ReLU layers."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class MTLNet(nn.Module):
    """Shared timm encoder + classification head + U-Net segmentation decoder.

    Args:
        num_classes: classification output classes (Kaggle 4-class).
        seg_classes: segmentation output channels (WT/TC/ET = 3).
        seg_in_chans: segmentation input channels (4 BraTS modalities).
        backbone: any timm model supporting ``features_only=True``.
        pretrained: load ImageNet weights for the encoder.
        dropout: classifier-head dropout.
        decoder_channels: output channels of the 5 decoder stages (deep -> shallow).
    """

    def __init__(
        self,
        num_classes: int = 4,
        seg_classes: int = 3,
        seg_in_chans: int = 4,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.2,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            backbone, features_only=True, pretrained=pretrained, in_chans=3
        )
        enc_ch = self.encoder.feature_info.channels()  # shallow -> deep
        if len(enc_ch) != len(decoder_channels):
            raise ValueError(
                f"{backbone} exposes {len(enc_ch)} feature levels but "
                f"{len(decoder_channels)} decoder stages were configured"
            )

        # Segmentation-only input adapter (cls feeds the 3-channel stem directly).
        self.seg_adapter = nn.Conv2d(seg_in_chans, 3, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(enc_ch[-1], num_classes),
        )

        rev = enc_ch[::-1]  # deep -> shallow
        skip_chs = list(rev[1:]) + [0]  # last decoder stage has no skip
        blocks, in_ch = [], rev[0]
        for skip_ch, out_ch in zip(skip_chs, decoder_channels, strict=True):
            blocks.append(_DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.decoder = nn.ModuleList(blocks)
        self.seg_head = nn.Conv2d(decoder_channels[-1], seg_classes, kernel_size=1)

    def forward_cls(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls_head(self.encoder(x)[-1])

    def forward_seg(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(self.seg_adapter(x))[::-1]  # deep -> shallow
        out = feats[0]
        skips = list(feats[1:]) + [None]
        for block, skip in zip(self.decoder, skips, strict=True):
            out = block(out, skip)
        return self.seg_head(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convenience default = classification (the primary task).
        return self.forward_cls(x)
