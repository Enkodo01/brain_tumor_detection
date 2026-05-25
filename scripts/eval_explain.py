"""Qualitative explainability overlays — Grad-CAM (CNN/EfficientNet, Swin) and attention rollout (ViT).

For one architecture this script:
1. Discovers the seed=0 checkpoint via ``assets/calibration/calibration_<arch>_seed0.json``.
2. Picks ``n_per_class`` correctly-classified test examples per class.
3. Renders the appropriate saliency overlay per architecture.
4. Saves a (classes x n_per_class) grid figure to ``assets/qual/<arch>.png``.

Usage::

    python -m scripts.eval_explain experiment=cls_baseline arch=baseline
    python -m scripts.eval_explain experiment=cls_effnet   arch=effnet
    python -m scripts.eval_explain experiment=cls_vit      arch=vit
    python -m scripts.eval_explain experiment=cls_swin     arch=swin n_per_class=3
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig

from src.data.kaggle_cls import CLASS_NAMES

GRADCAM_ARCHS = {"baseline", "effnet", "swin"}
ROLLOUT_ARCHS = {"vit"}


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_display(img: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet/baseline normalization heuristically so overlays look right."""
    x = img.detach().cpu().numpy().transpose(1, 2, 0)
    lo, hi = x.min(), x.max()
    return np.clip((x - lo) / max(hi - lo, 1e-8), 0.0, 1.0)


def _swin_target_layer(inner: torch.nn.Module) -> torch.nn.Module:
    """Last LayerNorm of Swin (post the last stage) — best Grad-CAM target for Swin."""
    norm = getattr(inner, "norm", None)
    if norm is not None:
        return norm
    raise RuntimeError("Could not locate a Swin output-norm layer for Grad-CAM target.")


def _swin_reshape(tensor: torch.Tensor) -> torch.Tensor:
    """timm Swin emits either (B, H*W, C) or (B, H, W, C) at the last norm; both need
    permuting to (B, C, H, W) for Grad-CAM."""
    if tensor.dim() == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    b, n, c = tensor.shape
    side = int(n**0.5)
    if side * side != n:
        raise RuntimeError(f"Swin tokens not square: {n}")
    return tensor.permute(0, 2, 1).reshape(b, c, side, side)


@torch.no_grad()
def _select_examples(
    module: torch.nn.Module, loader, device: torch.device, n_per_class: int, num_classes: int
) -> dict[int, list[tuple[torch.Tensor, int]]]:
    out: dict[int, list[tuple[torch.Tensor, int]]] = {c: [] for c in range(num_classes)}
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        preds = module(x).argmax(dim=-1).cpu()
        for i in range(x.shape[0]):
            cls = int(y[i].item())
            if cls < num_classes and len(out[cls]) < n_per_class and preds[i].item() == cls:
                out[cls].append((x[i].detach().cpu(), cls))
        if all(len(v) >= n_per_class for v in out.values()):
            break
    return out


def _gradcam_overlay(
    module: torch.nn.Module, batch: torch.Tensor, arch: str, device: torch.device
) -> np.ndarray:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    inner = getattr(module, "model", module)
    inner_inner = getattr(inner, "model", inner)
    if arch == "swin":
        target = _swin_target_layer(inner_inner)
        cam = GradCAM(model=module, target_layers=[target], reshape_transform=_swin_reshape)
    else:
        from src.explain.gradcam import find_default_target_layer

        target = find_default_target_layer(inner)
        cam = GradCAM(model=module, target_layers=[target])

    module.eval()
    batch = batch.to(device)
    with torch.enable_grad():
        preds = module(batch).argmax(dim=-1).tolist()
    targets = [ClassifierOutputTarget(int(p)) for p in preds]
    return cam(input_tensor=batch, targets=targets)


def _rollout_overlay(
    module: torch.nn.Module, batch: torch.Tensor, device: torch.device
) -> np.ndarray:
    from src.explain.attention_rollout import attention_rollout

    inner = getattr(module, "model", module)
    # Newer timm ViTs route through F.scaled_dot_product_attention when fused_attn=True,
    # which bypasses block.attn.attn_drop and breaks the rollout hook. Force the slow path.
    blocks = getattr(getattr(inner, "model", inner), "blocks", None) or getattr(
        inner, "blocks", None
    )
    if blocks is not None:
        for b in blocks:
            if hasattr(b, "attn") and hasattr(b.attn, "fused_attn"):
                b.attn.fused_attn = False
    rollout = attention_rollout(inner, batch.to(device))  # (B, gh, gw)
    return rollout.detach().cpu().numpy()


def _resize_to(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize a (B, h, w) or (h, w) heatmap to (B, size, size)."""
    t = torch.as_tensor(arr, dtype=torch.float32)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    t = t.unsqueeze(1)  # (B, 1, h, w)
    out = torch.nn.functional.interpolate(
        t, size=(size, size), mode="bilinear", align_corners=False
    )
    return out.squeeze(1).numpy()


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    arch = cfg.get("arch")
    if arch is None:
        raise ValueError("Pass arch=<baseline|effnet|vit|swin>.")
    n_per_class = int(cfg.get("n_per_class", 5))

    cal_dir = Path(cfg.get("cal_dir", "assets/calibration"))
    out_dir = Path(cfg.get("qual_out_dir", "assets/qual"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_path = cal_dir / f"calibration_{arch}_seed0.json"
    if not cal_path.exists():
        raise RuntimeError(f"Missing {cal_path} — run eval_calibration first.")
    ckpt_path = json.loads(cal_path.read_text())["ckpt_path"]
    print(f"Using ckpt: {ckpt_path}")

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="test")
    test_loader = datamodule.test_dataloader()

    module = hydra.utils.instantiate(cfg.model)
    module.load_state_dict(
        torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"], strict=False
    )
    device = _pick_device()
    module.to(device).eval()

    selected = _select_examples(
        module, test_loader, device, n_per_class=n_per_class, num_classes=len(CLASS_NAMES)
    )

    fig, axes = plt.subplots(
        len(CLASS_NAMES), n_per_class, figsize=(2.2 * n_per_class, 2.2 * len(CLASS_NAMES))
    )
    if len(CLASS_NAMES) == 1:
        axes = np.array([axes])
    if n_per_class == 1:
        axes = axes[:, None]

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        examples = selected[cls_idx]
        if not examples:
            for j in range(n_per_class):
                axes[cls_idx, j].set_axis_off()
            continue
        batch = torch.stack([e[0] for e in examples], dim=0)
        img_size = batch.shape[-1]

        if arch in GRADCAM_ARCHS:
            heatmaps = _gradcam_overlay(module, batch, arch, device)
        elif arch in ROLLOUT_ARCHS:
            raw = _rollout_overlay(module, batch, device)
            heatmaps = _resize_to(raw, img_size)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        for j in range(n_per_class):
            ax = axes[cls_idx, j]
            ax.set_axis_off()
            if j >= len(examples):
                continue
            ax.imshow(_to_display(batch[j]))
            ax.imshow(heatmaps[j], cmap="jet", alpha=0.45)
            if j == 0:
                ax.set_title(cls_name, fontsize=10, loc="left")

    fig.suptitle(
        f"{arch} — {'Grad-CAM' if arch in GRADCAM_ARCHS else 'attention rollout'}", y=0.995
    )
    fig.tight_layout()
    out_path = out_dir / f"{arch}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
