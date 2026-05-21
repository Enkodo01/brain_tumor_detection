"""Thin wrapper around ``timm.create_model`` for the classification trio.

Used for EfficientNet-B0, ViT-Small/16, and Swin-Tiny in Phase 1. The constructor lazily
imports ``timm`` so that environments without the ``[cls]`` extras can still import the
package (for example, the segmentation-only tests).
"""

from __future__ import annotations

import torch
from torch import nn


class TimmBackbone(nn.Module):
    """Configurable timm backbone with a fresh classification head.

    Args:
        model_name: any string accepted by ``timm.create_model`` (e.g.
            ``"efficientnet_b0"``, ``"vit_small_patch16_224"``, ``"swin_tiny_patch4_window7_224"``).
        num_classes: output class count.
        pretrained: whether to load ImageNet weights.
        drop_rate: classifier dropout (used by MC Dropout at inference).
        drop_path_rate: stochastic depth (transformer backbones).
        in_chans: input channel count. For RGB brain MRI slices this is 3.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 4,
        pretrained: bool = True,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        import timm  # local import: keeps the package usable without [cls] extras

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            in_chans=in_chans,
        )
        self.model_name = model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
