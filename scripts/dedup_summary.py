"""Classification test metrics on the full Kaggle Testing split and without its duplicates.

Reads assets/dedup/test_duplicates.csv (scripts/find_test_duplicates.py) and the per-image
test predictions of the classification runs (assets/calibration/test_predictions_*.csv,
written by scripts/eval_calibration.py) and of the multi-task runs (assets/mtl_eval/*_test.csv,
written by scripts/eval_mtl_test.py), and runs paired McNemar tests between the
classification models for each seed. Almost all "notumor" test images are copies, so removing
them changes the class mix: per-class and balanced accuracies, and the multi-task metrics on
the three tumor classes only, separate that from the effect of the copies. Three test sets:

  all             the 1,600 Testing images
  no copies       without the images whose nearest Training image has correlation >= 0.97
  no near copies  without those >= 0.90 (neighbouring slices of the same scan)

    python scripts/dedup_summary.py > assets/dedup/summary.md
"""

from __future__ import annotations

import csv
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics.significance import mcnemar_test  # noqa: E402

DUPLICATES = Path("assets/dedup/test_duplicates.csv")
SUBSETS = {"all": 2.0, "no copies": 0.97, "no near copies": 0.90}  # keep correlation < value
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
N_BINS = 15
ARCHS = {
    "baseline": "Baseline CNN",
    "effnet": "EfficientNet-B0",
    "vit": "ViT-Small/16",
    "swin": "Swin-Tiny",
}


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    """15-bin top-label ECE, same binning as src.metrics.calibration."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += abs(correct[mask].mean() - conf[mask].mean()) * mask.sum() / len(conf)
    return total


def load(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def mean_std(values: list[float], scale: float = 1.0, digits: int = 3) -> str:
    m = statistics.mean(values) * scale
    s = statistics.stdev(values) * scale if len(values) > 1 else 0.0
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def table(runs: dict[str, list[dict[str, np.ndarray]]], keep: dict[str, np.ndarray], ts: bool):
    head = "| Model | " + " | ".join(f"Acc {s} (%) | ECE {s}" for s in SUBSETS) + " |"
    print(head)
    print("|---|" + "---:|---:|" * len(SUBSETS))
    for name, seeds in runs.items():
        cells = []
        for subset in SUBSETS:
            m = keep[subset]
            accs = [r["correct"][m].mean() for r in seeds]
            eces = [ece(r["conf"][m], r["correct"][m]) for r in seeds]
            cells += [mean_std(accs, 100, 1), mean_std(eces)]
        print(f"| {name} | " + " | ".join(cells) + " |")
        if ts:
            cells = []
            for subset in SUBSETS:
                m = keep[subset]
                eces = [ece(r["conf_ts"][m], r["correct"][m]) for r in seeds]
                cells += ["", mean_std(eces)]
            print(f"| {name}, after temperature scaling | " + " | ".join(cells) + " |")
    print()


def per_class(runs: dict[str, list[dict[str, np.ndarray]]], keep: dict[str, np.ndarray]):
    print("| Model | Test set | Balanced acc (%) | " + " | ".join(CLASSES) + " |")
    print("|---|---|---:|" + "---:|" * len(CLASSES))
    for name, seeds in runs.items():
        for subset, m in keep.items():
            accs = [
                [r["correct"][m & (r["label"] == c)].mean() for c in range(len(CLASSES))]
                for r in seeds
            ]
            per = np.mean(accs, axis=0)
            bal = [float(np.mean(a)) for a in accs]
            print(
                f"| {name} | {subset} | {mean_std(bal, 100, 1)} | "
                + " | ".join(f"{100 * a:.1f}" for a in per)
                + " |"
            )
    print()


def main() -> None:
    with DUPLICATES.open() as f:
        dup = list(csv.DictReader(f))
    corr = np.array([float(r["correlation"]) for r in dup])
    labels = [r["label"] for r in dup]
    keep = {name: corr < limit for name, limit in SUBSETS.items()}

    print("## Test sets\n")
    print("| Test set | Images | " + " | ".join(CLASSES) + " |")
    print("|---|---:|" + "---:|" * len(CLASSES))
    for name, m in keep.items():
        counts = [
            sum(1 for k, lab in zip(m, labels, strict=True) if k and lab == c) for c in CLASSES
        ]
        print(f"| {name} | {int(m.sum())} | " + " | ".join(map(str, counts)) + " |")
    print()

    cls_runs = {
        label: [
            load(Path(f"assets/calibration/test_predictions_{arch}_seed{s}.csv")) for s in range(3)
        ]
        for arch, label in ARCHS.items()
    }
    print("## Classification models (3 seeds, mean ± std)\n")
    table(cls_runs, keep, ts=True)
    print("## Per-class accuracy (%, mean over 3 seeds) and balanced accuracy\n")
    per_class(cls_runs, keep)

    print("## McNemar between classification models, per seed (exact mid-P, two-sided)\n")
    print("`b`: A right and B wrong, `c`: A wrong and B right.\n")
    print("| Test set | A | B | seed 0: b / c, p | seed 1: b / c, p | seed 2: b / c, p |")
    print("|---|---|---|---|---|---|")
    pairs = [("baseline", "effnet"), ("effnet", "vit"), ("effnet", "swin"), ("vit", "swin")]
    runs = {a: cls_runs[label] for a, label in ARCHS.items()}
    for subset in SUBSETS:
        m = keep[subset]
        for a, b in pairs:
            cells = []
            for s in range(3):
                ra, rb = runs[a][s], runs[b][s]
                t = mcnemar_test(ra["pred"][m], rb["pred"][m], ra["label"][m])
                cells.append(f"{int(t['b'])} / {int(t['c'])}, {t['p_value']:.3f}")
            print(f"| {subset} | {ARCHS[a]} | {ARCHS[b]} | " + " | ".join(cells) + " |")
    print()

    mtl_runs: dict[str, list] = {}

    def alpha_of(path: Path) -> float:
        m = re.match(r"alpha([0-9.]+)_", path.name)
        return float(m.group(1)) if m else 0.0

    for path in sorted(
        Path("assets/mtl_eval").glob("*_test.csv"), key=lambda p: (alpha_of(p), p.name)
    ):
        alpha = alpha_of(path)
        name = "α = 0 (no segmentation)" if alpha == 0 else f"α = {alpha}"
        mtl_runs.setdefault(name, []).append(load(path))
    print("## Multi-task models, EfficientNet-B0 encoder (3 seeds, mean ± std)\n")
    table(mtl_runs, keep, ts=False)
    tumor = np.array([lab != "notumor" for lab in labels])
    print("## Multi-task models, tumor classes only (3 seeds, mean ± std)\n")
    table(mtl_runs, {name: m & tumor for name, m in keep.items()}, ts=False)
    print("## Multi-task models, no tumor class only (3 seeds, mean ± std)\n")
    table(mtl_runs, {name: m & ~tumor for name, m in keep.items()}, ts=False)


if __name__ == "__main__":
    main()
