"""Summarize the MTL test results: acc + ECE vs alpha, and McNemar significance.

Reads the per-sample test CSVs written by scripts/eval_mtl_test.py
(assets/mtl_eval/<tag>_seed<seed>_test.csv) and produces:
  * a test-set table (accuracy + 15-bin top-label ECE, 3-seed mean ± std per alpha)
  * paired McNemar tests of baseline (alpha=0) vs each MTL alpha, per seed.

These numbers are on the full Testing split, about a third of which are copies of Training
images (see scripts/find_test_duplicates.py). scripts/dedup_summary.py gives the same metrics
without them.
"""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

EVAL_DIR = Path("assets/mtl_eval")
N_BINS = 15


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    conf, correct = [], []
    with path.open() as f:
        for row in csv.DictReader(f):
            conf.append(float(row["conf"]))
            correct.append(int(row["correct"]))
    return np.array(conf), np.array(correct)


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total, n = 0.0, len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        if mask.sum():
            total += abs(correct[mask].mean() - conf[mask].mean()) * mask.sum() / n
    return total


def _alpha_of(name: str) -> float:
    if name.startswith("baseline"):
        return 0.0
    m = re.match(r"alpha([0-9.]+)_", name)
    return float(m.group(1)) if m else float("nan")


def main() -> None:
    runs: dict[float, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for path in sorted(EVAL_DIR.glob("*_test.csv")):
        alpha = _alpha_of(path.name)
        seed = int(re.search(r"seed(\d+)", path.name).group(1))
        runs.setdefault(alpha, {})[seed] = _load(path)

    alphas = sorted(runs)
    print("## Full test set: accuracy and ECE vs alpha (3-seed mean ± std)\n")
    print("| alpha | n | Test acc (%) | Test ECE |")
    print("|---|---|---|---|")
    table_lines = []
    for alpha in alphas:
        accs = [c.mean() for _, c in runs[alpha].values()]
        eces = [_ece(cf, c) for cf, c in runs[alpha].values()]
        label = f"{alpha} (baseline)" if alpha == 0 else str(alpha)

        def _fmt(v, pct=False):
            m = statistics.mean(v)
            s = statistics.stdev(v) if len(v) > 1 else 0.0
            return f"{100 * m:.1f} ± {100 * s:.1f}" if pct else f"{m:.4f} ± {s:.4f}"

        line = f"| {label} | {len(accs)} | {_fmt(accs, pct=True)} | {_fmt(eces)} |"
        print(line)
        table_lines.append(line)

    print("\n## McNemar: alpha=0 vs MTL, per seed (exact, two-sided)\n")
    print("| alpha | seed | b (base✓/mtl✗) | c (base✗/mtl✓) | p |")
    print("|---|---|---|---|---|")
    mcnemar_lines = []
    base = runs.get(0.0, {})
    for alpha in [a for a in alphas if a > 0]:
        for seed in sorted(runs[alpha]):
            if seed not in base:
                continue
            _, base_c = base[seed]
            _, mtl_c = runs[alpha][seed]
            b = int(((base_c == 1) & (mtl_c == 0)).sum())
            c = int(((base_c == 0) & (mtl_c == 1)).sum())
            p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0
            line = f"| {alpha} | {seed} | {b} | {c} | {p:.3f} |"
            print(line)
            mcnemar_lines.append(line)

    out = EVAL_DIR / "test_summary.md"
    out.write_text(
        "## Full test set: accuracy and ECE vs alpha (3-seed mean ± std)\n\n"
        "| alpha | n | Test acc (%) | Test ECE |\n|---|---|---|---|\n"
        + "\n".join(table_lines)
        + "\n\n## McNemar: alpha=0 vs MTL, per seed (exact, two-sided)\n\n"
        "| alpha | seed | b (base✓/mtl✗) | c (base✗/mtl✓) | p |\n|---|---|---|---|---|\n"
        + "\n".join(mcnemar_lines)
        + "\n"
    )
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
