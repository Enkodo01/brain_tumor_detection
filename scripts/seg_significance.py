"""Paired Wilcoxon signed-rank tests on per-case segmentation Dice.

Reads the per-case Dice CSVs written by scripts/eval_seg.py (same seed-matched val
cases across models, so the rows are paired) and tests, per region, whether the Dice
differences between each model pair are significant. Mirrors the McNemar significance
reporting used for the Phase 1 classification models.

Usage:
    python scripts/seg_significance.py            # reads assets/seg_eval/*_seed0_percase.csv
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from scipy.stats import wilcoxon

MODELS = {"2D U-Net": "unet2d", "3D U-Net": "unet3d", "Swin-UNETR": "swin_unetr"}
REGIONS = ("WT", "TC", "ET")
PAIRS = [("Swin-UNETR", "3D U-Net"), ("Swin-UNETR", "2D U-Net"), ("3D U-Net", "2D U-Net")]
EVAL_DIR = Path("assets/seg_eval")


def _load(stem: str) -> dict[str, dict[str, float]]:
    path = EVAL_DIR / f"{stem}_seed0_percase.csv"
    out: dict[str, dict[str, float]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["case_id"]] = {r: float(row[f"dice_{r}"]) for r in REGIONS}
    return out


def main() -> None:
    data = {name: _load(stem) for name, stem in MODELS.items()}
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    print(f"{len(common)} paired val cases\n")

    lines = [
        "| Comparison | Region | median ΔDice | Wilcoxon p | significant (p<0.05) |",
        "|---|---|---:|---:|:---:|",
    ]
    for a, b in PAIRS:
        for region in REGIONS:
            xa = [data[a][c][region] for c in common]
            xb = [data[b][c][region] for c in common]
            diffs = [x - y for x, y in zip(xa, xb, strict=True)]
            med = statistics.median(diffs)
            # zsplit handles zero-differences (identical Dice on a case) gracefully.
            _, p = wilcoxon(xa, xb, zero_method="zsplit")
            sig = "yes" if p < 0.05 else "no"
            lines.append(f"| {a} vs {b} | {region} | {med:+.4f} | {p:.2e} | {sig} |")

    table = "\n".join(lines)
    print(table)
    out = EVAL_DIR / "significance.md"
    out.write_text(table + "\n")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
