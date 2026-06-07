"""Tests for the Phase 3 multi-task model and module."""

from __future__ import annotations

import pytest
import torch

timm = pytest.importorskip("timm")


def _build_net():
    from src.models.mtl import MTLNet

    return MTLNet(num_classes=4, seg_classes=3, seg_in_chans=4, pretrained=False)


def test_mtlnet_cls_forward_shape():
    net = _build_net().eval()
    out = net.forward_cls(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


def test_mtlnet_seg_forward_shape_matches_input():
    net = _build_net().eval()
    out = net.forward_seg(torch.randn(2, 4, 128, 128))
    assert out.shape == (2, 3, 128, 128)


def test_mtlnet_seg_handles_non_power_of_two():
    net = _build_net().eval()
    out = net.forward_seg(torch.randn(1, 4, 120, 136))
    assert out.shape[-2:] == (120, 136)


def test_mtl_module_training_step_runs():
    pytest.importorskip("monai")
    from src.lit.mtl_module import MTLModule

    net = _build_net()
    module = MTLModule(
        model=net,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-4),
        alpha=0.5,
    )
    label = torch.zeros(2, 1, 128, 128, dtype=torch.long)
    label[:, :, 40:70, 50:80] = 3  # some enhancing tumor
    batch = {
        "cls": (torch.randn(2, 3, 224, 224), torch.tensor([0, 3])),
        "seg": {"image": torch.randn(2, 4, 128, 128), "label": label.float()},
    }
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss) and loss.item() > 0


def test_mtl_module_alpha_zero_skips_segmentation():
    """alpha=0 must give exactly the classification loss (baseline path)."""
    from src.lit.mtl_module import MTLModule

    net = _build_net()
    module = MTLModule(
        model=net,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-4),
        alpha=0.0,
    )
    module.eval()  # deterministic forward (no dropout/BN updates) so the two passes match
    x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
    batch = {
        "cls": (x, y),
        "seg": {"image": torch.randn(2, 4, 128, 128), "label": torch.zeros(2, 1, 128, 128)},
    }
    with torch.no_grad():
        loss = module.training_step(batch, 0)
        expected = module.cls_loss(net.forward_cls(x), y)
    assert torch.allclose(loss, expected)
