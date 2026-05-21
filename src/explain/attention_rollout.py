"""Attention rollout for Vision Transformers (Abnar & Zuidema, 2020).

For each transformer block we read off the post-softmax attention weights, average
over heads, add an identity term for the residual connection, then multiply down the
stack. The row corresponding to the CLS token gives a (patch_grid_h, patch_grid_w)
saliency map.

This implementation targets timm's ``vit_*`` family. Swin's windowed attention does
not fit the same recipe; for Swin we recommend Grad-CAM on a stage's output instead.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


def _vit_blocks(model: nn.Module) -> Iterable[nn.Module]:
    """Yield transformer blocks from a timm ViT."""
    inner = getattr(model, "model", model)
    blocks = getattr(inner, "blocks", None)
    if blocks is None:
        raise ValueError(
            "attention_rollout expects a timm ViT (has model.blocks); got "
            f"{type(inner).__name__}"
        )
    return blocks


class _AttentionRecorder:
    """Forward hook that captures the softmax attention output of one block."""

    def __init__(self) -> None:
        self.attn: torch.Tensor | None = None
        self._handle = None

    def _hook(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        # timm's Attention.attn_drop receives the post-softmax probabilities.
        # Output shape: (B, heads, tokens, tokens).
        self.attn = output.detach()

    def attach(self, attention_module: nn.Module) -> None:
        # Hook the attn_drop module — its input/output is the softmax distribution.
        self._handle = attention_module.attn_drop.register_forward_hook(self._hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def attention_rollout(
    model: nn.Module,
    images: torch.Tensor,
    discard_ratio: float = 0.0,
    head_fusion: str = "mean",
) -> torch.Tensor:
    """Compute rollout maps for a batch of images.

    Args:
        model: a timm ViT (e.g. ``vit_small_patch16_224``).
        images: (B, C, H, W) normalized inputs.
        discard_ratio: optional fraction of the lowest attention weights per head to
            zero out before rollout (Abnar & Zuidema's pruning trick). 0 = no pruning.
        head_fusion: how to combine the head dimension before multiplication —
            ``"mean"``, ``"max"``, or ``"min"``.

    Returns:
        (B, gh, gw) tensor of CLS→patch attention, normalized to [0, 1] per sample.
    """
    blocks = list(_vit_blocks(model))
    recorders = [_AttentionRecorder() for _ in blocks]
    for r, block in zip(recorders, blocks, strict=True):
        r.attach(block.attn)

    model.eval()
    try:
        with torch.no_grad():
            _ = model(images)
    finally:
        for r in recorders:
            r.detach()

    attentions: list[torch.Tensor] = []
    for r in recorders:
        if r.attn is None:
            raise RuntimeError("attention recorder did not capture any tensor")
        attentions.append(r.attn)

    # Each: (B, heads, T, T) where T = 1 + patches (CLS + grid).
    attn = torch.stack(attentions, dim=0)  # (L, B, heads, T, T)
    if head_fusion == "mean":
        attn = attn.mean(dim=2)
    elif head_fusion == "max":
        attn = attn.max(dim=2).values
    elif head_fusion == "min":
        attn = attn.min(dim=2).values
    else:
        raise ValueError(f"unknown head_fusion: {head_fusion}")

    if discard_ratio > 0:
        flat = attn.flatten(-2)
        k = int(flat.shape[-1] * discard_ratio)
        if k > 0:
            thresh = flat.kthvalue(k, dim=-1).values.unsqueeze(-1).unsqueeze(-1)
            attn = torch.where(attn < thresh, torch.zeros_like(attn), attn)

    # Add identity for the residual stream, then row-normalize.
    bsz, tokens = attn.shape[1], attn.shape[-1]
    eye = torch.eye(tokens, device=attn.device).expand(bsz, tokens, tokens)
    rollout = eye.clone()
    for layer in range(attn.shape[0]):
        a = attn[layer] + eye
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout

    cls_to_patches = rollout[:, 0, 1:]  # (B, patches)
    n_patches = cls_to_patches.shape[-1]
    side = int(n_patches**0.5)
    if side * side != n_patches:
        raise RuntimeError(
            f"non-square patch grid ({n_patches} patches) — supply expected H,W explicitly"
        )
    grid = cls_to_patches.reshape(bsz, side, side)
    # Per-sample min-max normalization to [0, 1] for visualization.
    grid_min = grid.flatten(1).min(dim=1).values[:, None, None]
    grid_max = grid.flatten(1).max(dim=1).values[:, None, None]
    return (grid - grid_min) / (grid_max - grid_min + 1e-8)
