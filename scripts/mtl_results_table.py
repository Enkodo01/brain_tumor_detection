"""Build the Phase 3 MTL results table (classification metrics vs alpha) from CSV logs.

Reads the CSVLogger outputs of the MTL sweep, groups completed runs by the auxiliary
loss weight alpha, and aggregates the final-epoch validation metrics across seeds.
alpha=0 is the classification-only baseline; alpha>0 adds the segmentation head.

Usage:
    python scripts/mtl_results_table.py                 # scans outputs/csv/*
    python scripts/mtl_results_table.py outputs/csv     # explicit base dir
"""

from __future__ import annotations

import contextlib
import csv
import statistics
import sys
from pathlib import Path

import yaml

METRICS = ["val/acc", "val/ece", "val/f1", "val/auroc"]


def _find_metrics(args: list[str]) -> list[Path]:
    bases = [Path(a) for a in (args or ["outputs/csv"])]
    files: list[Path] = []
    for p in bases:
        if p.is_file() and p.name == "metrics.csv":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob("**/metrics.csv")))
    return files


def _run_info(metrics_csv: Path) -> dict:
    hp = metrics_csv.parent / "hparams.yaml"
    cfg = (yaml.safe_load(hp.read_text()) if hp.is_file() else {}) or {}
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    trainer = cfg.get("trainer") or {}
    return {
        "is_mtl": "MTLModule" in str(model.get("_target_", "")),
        "alpha": model.get("alpha"),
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


def _final_vals(metrics_csv: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with metrics_csv.open() as f:
        for row in csv.DictReader(f):
            for k in METRICS:
                v = row.get(k)
                if v not in ("", None):
                    with contextlib.suppress(ValueError):
                        out[k] = float(v)
    return out


def _fmt(values: list[float], pct: bool = False) -> str:
    vals = [v for v in values if v == v]  # drop nan
    if not vals:
        return "—"
    mean = statistics.mean(vals)
    std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    if pct:
        return f"{100 * mean:.1f} ± {100 * std:.1f}"
    return f"{mean:.4f} ± {std:.4f}"


def main() -> None:
    files = _find_metrics(sys.argv[1:])
    # Keep the latest completed MTL run per (alpha, seed).
    latest: dict[tuple, tuple] = {}
    for fp in files:
        info = _run_info(fp)
        last = _max_epoch(fp)
        ok = (
            info["is_mtl"]
            and not info["limited"]
            and info["max_epochs"] >= 10
            and last >= info["max_epochs"] - 2
        )
        if not ok:
            continue
        key = (info["alpha"], info["seed"])
        ts = fp.parent.parent.name
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, _final_vals(fp))

    if not latest:
        print("No completed MTL runs found.", file=sys.stderr)
        sys.exit(1)

    alphas = sorted({a for a, _ in latest})
    print("## Completed MTL runs\n")
    for (alpha, seed), (ts, m) in sorted(latest.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        acc = m.get("val/acc", float("nan"))
        ece = m.get("val/ece", float("nan"))
        tag = "baseline" if alpha == 0 else "MTL"
        print(f"- alpha={alpha} ({tag}) seed={seed}  acc={acc:.4f}  ece={ece:.4f}  ({ts})")

    lines = [
        "",
        "## Classification metrics vs auxiliary-loss weight alpha (val, 3-seed mean ± std)",
        "",
        "| alpha | n | Val acc (%) | Val ECE | Val F1 | Val AUROC |",
        "|---|---|---|---|---|---|",
    ]
    for alpha in alphas:
        group = [m for (a, _), (_, m) in latest.items() if a == alpha]
        label = f"{alpha} (baseline)" if alpha == 0 else str(alpha)
        lines.append(
            f"| {label} | {len(group)} | "
            f"{_fmt([m.get('val/acc', float('nan')) for m in group], pct=True)} | "
            f"{_fmt([m.get('val/ece', float('nan')) for m in group])} | "
            f"{_fmt([m.get('val/f1', float('nan')) for m in group])} | "
            f"{_fmt([m.get('val/auroc', float('nan')) for m in group])} |"
        )
    table = "\n".join(lines)
    print(table)
    out = Path("assets/mtl_results_table.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table.lstrip("\n") + "\n")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
