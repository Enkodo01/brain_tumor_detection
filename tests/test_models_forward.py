"""Forward-pass tests for the classification models we ship without [cls] extras.

The timm- and MONAI-backed models live in extras-gated modules; their forward passes
are exercised end-to-end in CI when those extras are installed.
"""

from __future__ import annotations

import torch

from src.models.classification.baseline_cnn import BaselineCNN


def test_baseline_cnn_forward_shape() -> None:
    model = BaselineCNN(num_classes=4, in_channels=3, img_size=128)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 4)


def test_baseline_cnn_supports_other_img_sizes() -> None:
    model = BaselineCNN(num_classes=4, in_channels=3, img_size=64)
    x = torch.randn(1, 3, 64, 64)
    out = model(x)
    assert out.shape == (1, 4)


def test_baseline_cnn_param_count_is_finite_and_reasonable() -> None:
    model = BaselineCNN()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # A 3-layer CNN with an FC-128 head at this resolution is a few million params.
    assert 1_000_000 < n_params < 10_000_000
