"""Grad-CAM overlays for CNN-style backbones (Baseline CNN, EfficientNet).

Wraps the `pytorch-grad-cam` library so we don't reimplement well-tested machinery.
The choice of target layer is backbone-specific; helpers below cover the models in
this repository.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models.classification.baseline_cnn import BaselineCNN


def find_default_target_layer(model: nn.Module) -> nn.Module:
    """Pick a sensible Grad-CAM target layer for the models we ship.

    For convolutional models the rule of thumb is the deepest spatial conv before the
    classifier. ``BaselineCNN.features`` ends in a conv-relu-pool stack; we point to the
    last conv. For timm EfficientNet we use the ``conv_head`` / final block.
    """
    if isinstance(model, BaselineCNN):
        return model.features[-3]  # the last Conv2d before its ReLU+MaxPool

    inner = getattr(model, "model", model)
    # timm EfficientNet exposes a `conv_head` at the top of the trunk.
    if hasattr(inner, "conv_head"):
        return inner.conv_head
    # Fallback: the last Conv2d in the module hierarchy.
    last_conv: nn.Module | None = None
    for m in inner.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("could not find a default Grad-CAM target layer for this model")
    return last_conv


def grad_cam(
    model: nn.Module,
    images: torch.Tensor,
    target_class: int | list[int] | None = None,
    target_layer: nn.Module | None = None,
    use_cuda: bool = False,
) -> np.ndarray:
    """Compute Grad-CAM activations for a batch of images.

    Args:
        model: classification model.
        images: (B, C, H, W) input batch, already normalized.
        target_class: integer (broadcast across batch), per-sample list, or None
            (defaults to the predicted class).
        target_layer: module to compute CAM at. Defaults to :func:`find_default_target_layer`.
        use_cuda: forwarded to pytorch-grad-cam.

    Returns:
        (B, H, W) numpy array of CAM heatmaps in [0, 1].
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as e:
        raise ImportError(
            "Grad-CAM requires the [cls] extras (`pip install -e .[cls]`): " + str(e)
        ) from e

    if target_layer is None:
        target_layer = find_default_target_layer(model)

    if target_class is None:
        with torch.no_grad():
            preds = model(images).argmax(dim=1).tolist()
    elif isinstance(target_class, int):
        preds = [target_class] * images.shape[0]
    else:
        preds = list(target_class)

    targets = [ClassifierOutputTarget(int(p)) for p in preds]
    cam = GradCAM(model=model, target_layers=[target_layer])
    return cam(input_tensor=images, targets=targets)
