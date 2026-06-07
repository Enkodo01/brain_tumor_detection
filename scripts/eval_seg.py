"""Evaluate a trained segmentation checkpoint: per-case Dice + qualitative overlays.

Loads a checkpoint, reconstructs the model from its run's hparams.yaml, runs
sliding-window inference over the (seed-matched) precomputed validation split, and writes:

    assets/seg_eval/<model>_seed<seed>_percase.csv   # case_id, dice_WT/TC/ET
    assets/seg_overlays/<model>_seed<seed>_<case>.png  # T1c | GT | prediction

Run it once per model on the SAME seed so the per-case Dice rows are paired
(identical val cases) for a Wilcoxon test downstream.

Usage:
    python scripts/eval_seg.py <ckpt> --seed 0 --overlays 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.brats import (  # noqa: E402
    discover_precomputed_records,
    labels_to_brats_regions,
)
from src.models.segmentation.swin_unetr import build_swin_unetr  # noqa: E402
from src.models.segmentation.unet2d import build_unet2d  # noqa: E402
from src.models.segmentation.unet3d import build_unet3d  # noqa: E402

REGIONS = ("WT", "TC", "ET")


def _load_model(ckpt_path: Path, device: torch.device):
    """Rebuild the model from the run's hparams and load the checkpoint weights."""
    hp = ckpt_path.parent.parent / "hparams.yaml"
    cfg = yaml.safe_load(hp.read_text())
    mcfg = dict(cfg["model"]["model"])
    target = str(mcfg.pop("_target_", ""))
    mcfg.pop("_partial_", None)
    if "swin_unetr" in target:
        name, model = "swin_unetr", build_swin_unetr(**mcfg)
    elif "unet3d" in target:
        name, model = "unet3d", build_unet3d(**mcfg)
    elif "unet2d" in target:
        name, model = "unet2d", build_unet2d(**mcfg)
    else:
        raise ValueError(f"Unsupported model target: {target}")

    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model_state = {k[len("model.") :]: v for k, v in state.items() if k.startswith("model.")}
    model.load_state_dict(model_state)
    model.eval().to(device)

    mode = str(cfg["model"].get("mode", "3d"))
    roi = tuple(cfg["model"].get("roi_size", [96, 96, 96]))
    sw_batch = int(cfg["model"].get("sw_batch_size", 4))
    overlap = float(cfg["model"].get("sw_overlap", 0.5))
    return name, model, mode, roi, sw_batch, overlap


def _predict_2d(model, image: torch.Tensor) -> torch.Tensor:
    """Per-slice 2D prediction stacked into a volume. image (1,C,H,W,D) -> (R,H,W,D)."""
    import torch.nn.functional as F

    vol = image[0].permute(3, 0, 1, 2)  # (D, C, H, W)
    depth, _, h, w = vol.shape
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    vol = F.pad(vol, (0, pw, 0, ph))
    chunks = []
    with torch.no_grad():
        for start in range(0, depth, 32):
            logits = model(vol[start : start + 32])
            chunks.append((logits.sigmoid() > 0.5).float())
    pred = torch.cat(chunks, dim=0)[:, :, :h, :w]  # (D, R, H, W)
    return pred.permute(1, 2, 3, 0)  # (R, H, W, D)


def _val_records(seed: int, root: str, val_fraction: float = 0.1) -> list[dict]:
    """Reproduce BraTSDataModule's seed-shuffled val split exactly."""
    records = discover_precomputed_records(root)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(records))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_fraction))
    return [records[i] for i in idx[:n_val]]


def _dice(pred: torch.Tensor, gt: torch.Tensor) -> float:
    inter = (pred * gt).sum()
    denom = pred.sum() + gt.sum()
    return float((2 * inter / denom).item()) if denom > 0 else float("nan")


def _region_rgb(regions: np.ndarray) -> np.ndarray:
    """Color nested regions: ET red, TC\\ET green, WT\\TC blue. regions: (3, H, W)."""
    wt, tc, et = regions[0] > 0, regions[1] > 0, regions[2] > 0
    rgb = np.zeros((*wt.shape, 3), dtype=np.float32)
    rgb[wt & ~tc] = (0, 0, 1)
    rgb[tc & ~et] = (0, 1, 0)
    rgb[et] = (1, 0, 0)
    return rgb


def _save_overlay(img_t1c, gt_reg, pred_reg, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = int((gt_reg[0] > 0).sum(axis=(0, 1)).argmax())  # axial slice with most tumor
    base = img_t1c[:, :, z]
    base = (base - base.min()) / (np.ptp(base) + 1e-6)
    panels = [("T1c", None), ("Ground truth", gt_reg[..., z]), ("Prediction", pred_reg[..., z])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (title, reg) in zip(axes, panels, strict=True):
        ax.imshow(base.T, cmap="gray", origin="lower")
        if reg is not None:
            rgb = _region_rgb(reg)
            alpha = (rgb.sum(-1) > 0).astype(np.float32) * 0.5
            ax.imshow(np.concatenate([rgb, alpha[..., None]], -1).transpose(1, 0, 2), origin="lower")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    from monai.inferers import sliding_window_inference

    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", type=str, default="data/brats2023_gli_npy")
    ap.add_argument("--overlays", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, model, mode, roi, sw_batch, overlap = _load_model(Path(args.ckpt), device)
    records = _val_records(args.seed, args.root)
    print(f"[eval] {name} ({mode}) seed={args.seed}: {len(records)} val cases on {device}")

    rows: list[dict] = []
    for i, rec in enumerate(records):
        image = torch.as_tensor(np.load(rec["image"]).astype("float32"))[None].to(device)
        label = torch.as_tensor(np.load(rec["label"]).astype("float32"))
        gt = labels_to_brats_regions(label[0]).to(device)  # (3, H, W, D)
        if mode == "2d":
            pred = _predict_2d(model, image)  # (3, H, W, D)
        else:
            with torch.no_grad():
                logits = sliding_window_inference(image, roi, sw_batch, model, overlap=overlap)
            pred = (torch.sigmoid(logits)[0] > 0.5).float()
        row = {"case_id": rec["case_id"]}
        for r, gch, pch in zip(REGIONS, gt, pred, strict=True):
            row[f"dice_{r}"] = round(_dice(pch, gch), 4)
        rows.append(row)
        if i < args.overlays:
            out = Path("assets/seg_overlays") / f"{name}_seed{args.seed}_{rec['case_id']}.png"
            _save_overlay(image[0, 1].cpu().numpy(), gt.cpu().numpy(), pred.cpu().numpy(), out)
        if (i + 1) % 20 == 0:
            print(f"[eval] {i + 1}/{len(records)}")

    out_csv = Path("assets/seg_eval") / f"{name}_seed{args.seed}_percase.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", *(f"dice_{r}" for r in REGIONS)])
        w.writeheader()
        w.writerows(rows)
    means = {r: np.nanmean([row[f"dice_{r}"] for row in rows]) for r in REGIONS}
    print(f"[eval] saved {out_csv}  mean Dice: " + ", ".join(f"{r}={means[r]:.3f}" for r in REGIONS))


if __name__ == "__main__":
    main()
