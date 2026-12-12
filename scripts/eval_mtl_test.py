"""Evaluate an MTL checkpoint on the held-out Kaggle Testing set.

Reconstructs the model from the run's hparams.yaml, runs the classification head over
the Testing split, and writes test accuracy + ECE plus per-sample predictions (for a
downstream McNemar test). About a third of the Testing images are copies of Training
images; scripts/dedup_summary.py reports the metrics without them.

Usage:
    KAGGLE_BRAIN_ROOT=/workspace/data python scripts/eval_mtl_test.py <ckpt>
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.cls_transforms import eval_transforms  # noqa: E402
from src.data.datamodule import KaggleClsDataModule  # noqa: E402
from src.models.mtl import MTLNet  # noqa: E402


def _load_model(ckpt_path: Path, device: torch.device) -> tuple[MTLNet, float, int]:
    hp = ckpt_path.parent.parent / "hparams.yaml"
    cfg = yaml.safe_load(hp.read_text())
    mcfg = dict(cfg["model"]["model"])
    mcfg.pop("_target_", None)
    mcfg.pop("_partial_", None)
    mcfg["pretrained"] = False  # weights come from the checkpoint
    model = MTLNet(**mcfg)
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model_state = {k[len("model.") :]: v for k, v in state.items() if k.startswith("model.")}
    model.load_state_dict(model_state)
    model.eval().to(device)
    return model, float(cfg["model"].get("alpha", 0.0)), int(cfg.get("seed", 0))


def main() -> None:
    from torchmetrics.classification import MulticlassAccuracy, MulticlassCalibrationError

    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--root", type=str, default=None, help="Kaggle root (else KAGGLE_BRAIN_ROOT)")
    ap.add_argument("--img-size", type=int, default=224)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alpha, seed = _load_model(Path(args.ckpt), device)

    import os

    root = args.root or os.environ.get("KAGGLE_BRAIN_ROOT", "dataset")
    dm = KaggleClsDataModule(
        root=root, eval_transform=eval_transforms(args.img_size), num_workers=4
    )
    dm.setup("test")
    loader = dm.test_dataloader()

    acc = MulticlassAccuracy(num_classes=4)
    ece = MulticlassCalibrationError(num_classes=4, n_bins=15)
    rows: list[dict] = []
    idx = 0
    with torch.no_grad():
        for x, y in loader:
            probs = model.forward_cls(x.to(device)).softmax(dim=1).cpu()
            preds = probs.argmax(dim=1)
            acc.update(probs, y)
            ece.update(probs, y)
            confs = probs.max(dim=1).values.tolist()
            for yi, pi, conf in zip(y.tolist(), preds.tolist(), confs, strict=True):
                rows.append(
                    {
                        "idx": idx,
                        "label": yi,
                        "pred": pi,
                        "correct": int(yi == pi),
                        "conf": round(conf, 4),
                    }
                )
                idx += 1

    test_acc = float(acc.compute())
    test_ece = float(ece.compute())
    tag = "baseline" if alpha == 0 else f"alpha{alpha}"
    out = Path("assets/mtl_eval") / f"{tag}_seed{seed}_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "label", "pred", "correct", "conf"])
        w.writeheader()
        w.writerows(rows)
    print(
        f"[eval] {tag} seed={seed}: test_acc={test_acc:.4f}  test_ece={test_ece:.4f}  (n={len(rows)})"
    )
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
