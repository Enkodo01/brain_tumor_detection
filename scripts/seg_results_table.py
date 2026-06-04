"""Build the Phase 2 segmentation results table from CSVLogger outputs.

Each run wrote ``<dir>/version_0/metrics.csv`` (per-epoch metrics) and
``hparams.yaml`` (the resolved Hydra config, logged by src/train.py). We read the
model + seed from hparams.yaml and the final-epoch validation metrics from
metrics.csv, then aggregate mean ± std across seeds per model.

Usage:
    python scripts/seg_results_table.py                 # scans outputs/csv/*
    python scripts/seg_results_table.py outputs/csv     # explicit base dir
    python scripts/seg_results_table.py a/metrics.csv b/metrics.csv   # explicit files
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

import yaml

REGIONS = ("WT", "TC", "ET")


def _find_metrics(args: list[str]) -> list[Path]:
    if not args:
        args = ["outputs/csv"]
    files: list[Path] = []
    for a in args:
        p = Path(a)
        if p.is_file() and p.name == "metrics.csv":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob("**/metrics.csv")))
    return files


def _model_and_seed(metrics_csv: Path) -> tuple[str, int | None]:
    hp = metrics_csv.parent / "hparams.yaml"
    if not hp.is_file():
        return ("unknown", None)
    cfg = yaml.safe_load(hp.read_text()) or {}
    seed = cfg.get("seed")
    target = ""
    model = cfg.get("model")
    if isinstance(model, dict):
        inner = model.get("model")
        if isinstance(inner, dict):
            target = str(inner.get("_target_", ""))
    if "swin_unetr" in target:
        name = "Swin-UNETR"
    elif "unet3d" in target:
        name = "3D U-Net"
    elif "unet2d" in target:
        name = "2D U-Net"
    else:
        name = target or "unknown"
    return (name, seed)


def _final_val_metrics(metrics_csv: Path) -> dict[str, float]:
    """Last non-empty value of every ``val/`` column (the final validation epoch)."""
    out: dict[str, float] = {}
    with metrics_csv.open() as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k.startswith("val/") and v not in ("", None):
                    try:
                        fv = float(v)
                    except ValueError:
                        continue
                    if not math.isnan(fv):
                        out[k] = fv
    return out


def _fmt(values: list[float]) -> str:
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f} ± {statistics.pstdev(vals):.3f}"


def main() -> None:
    files = _find_metrics(sys.argv[1:])
    if not files:
        print("No metrics.csv found.", file=sys.stderr)
        sys.exit(1)

    runs: list[tuple[str, int | None, dict[str, float]]] = []
    print("## Runs found\n")
    for fp in files:
        model, seed = _model_and_seed(fp)
        m = _final_val_metrics(fp)
        wt = m.get("val/dice_WT", float("nan"))
        runs.append((model, seed, m))
        print(f"- {model} seed={seed}  WT={wt:.3f}  ({fp})")

    models = sorted({r[0] for r in runs})
    metric_keys = [f"val/dice_{r}" for r in REGIONS] + ["val/dice_mean"]
    metric_keys += [f"val/hd95_{r}" for r in REGIONS]

    headers = ["Model", "n", "Dice WT", "Dice TC", "Dice ET", "Dice mean", "HD95 WT", "HD95 TC", "HD95 ET"]
    lines = ["", "## Results (mean ± std across seeds)", "", "| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for model in models:
        group = [r for r in runs if r[0] == model]
        cells = [model, str(len(group))]
        for key in metric_keys:
            cells.append(_fmt([g[2].get(key, float("nan")) for g in group]))
        lines.append("| " + " | ".join(cells) + " |")

    table = "\n".join(lines)
    print(table)

    out_path = Path("assets/seg_results_table.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table.lstrip("\n") + "\n")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
