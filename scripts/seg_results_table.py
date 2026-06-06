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

import contextlib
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


def _run_info(metrics_csv: Path) -> dict:
    """Model name, seed, and the trainer settings needed to filter out smokes."""
    hp = metrics_csv.parent / "hparams.yaml"
    cfg = yaml.safe_load(hp.read_text()) if hp.is_file() else {}
    cfg = cfg or {}
    target = ""
    model = cfg.get("model")
    if isinstance(model, dict) and isinstance(model.get("model"), dict):
        target = str(model["model"].get("_target_", ""))
    name = None
    if "swin_unetr" in target:
        name = "Swin-UNETR"
    elif "unet3d" in target:
        name = "3D U-Net"
    elif "unet2d" in target:
        name = "2D U-Net"
    trainer = cfg.get("trainer") or {}
    return {
        "name": name,  # None => not a segmentation run (e.g. a classification model)
        "seed": cfg.get("seed"),
        "max_epochs": trainer.get("max_epochs") or 0,
        "limited": trainer.get("limit_train_batches") is not None,
    }


def _max_epoch(metrics_csv: Path) -> int:
    mx = -1
    with metrics_csv.open() as f:
        for row in csv.DictReader(f):
            e = row.get("epoch")
            if e not in ("", None):
                with contextlib.suppress(ValueError):
                    mx = max(mx, int(float(e)))
    return mx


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

    # Keep the latest completed run per (model, seed): re-running a fixed recipe should
    # supersede the earlier one. The CSVLogger dir name is a sortable timestamp.
    latest: dict[tuple[str, int | None], tuple[str, dict[str, float], int]] = {}
    skipped = 0
    for fp in files:
        info = _run_info(fp)
        last_epoch = _max_epoch(fp)
        completed = (
            info["name"] is not None
            and not info["limited"]
            and info["max_epochs"] >= 10
            and last_epoch >= info["max_epochs"] - 2
        )
        if not completed:
            skipped += 1
            continue
        key = (info["name"], info["seed"])
        ts = fp.parent.parent.name  # outputs/csv/<timestamp>/version_0/metrics.csv
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, _final_val_metrics(fp), last_epoch)

    print("## Completed segmentation runs (latest per model/seed)\n")
    runs: list[tuple[str, int | None, dict[str, float]]] = []
    for (name, seed), (ts, m, last_epoch) in sorted(latest.items()):
        runs.append((name, seed, m))
        wt = m.get("val/dice_WT", float("nan"))
        print(f"- {name} seed={seed}  epoch={last_epoch}  WT={wt:.3f}  ({ts})")
    print(f"\n(skipped {skipped} incomplete/smoke/non-seg runs)")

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
