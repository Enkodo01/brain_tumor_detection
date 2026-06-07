"""Shared helpers for reading Lightning CSVLogger run directories.

Each run writes ``<base>/<run>/version_0/metrics.csv`` (per-epoch metrics) and
``hparams.yaml`` (the resolved config logged by ``src/train.py``). The results-table
scripts use these to locate runs, read their config, and pull final-epoch metrics.
"""

from __future__ import annotations

import contextlib
import csv
import math
from pathlib import Path

import yaml


def find_metrics(args: list[str], default: str = "outputs/csv") -> list[Path]:
    """Resolve CLI args (dirs or explicit metrics.csv paths) to a list of metrics.csv."""
    files: list[Path] = []
    for a in args or [default]:
        p = Path(a)
        if p.is_file() and p.name == "metrics.csv":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob("**/metrics.csv")))
    return files


def read_hparams(metrics_csv: Path) -> dict:
    """Resolved config dict logged alongside a metrics.csv (empty if missing)."""
    hp = metrics_csv.parent / "hparams.yaml"
    return (yaml.safe_load(hp.read_text()) if hp.is_file() else {}) or {}


def max_epoch(metrics_csv: Path) -> int:
    """Highest epoch index recorded in the file (-1 if none)."""
    mx = -1
    with metrics_csv.open() as f:
        for row in csv.DictReader(f):
            e = row.get("epoch")
            if e not in ("", None):
                with contextlib.suppress(ValueError):
                    mx = max(mx, int(float(e)))
    return mx


def final_values(metrics_csv: Path, prefix: str = "val/") -> dict[str, float]:
    """Last non-empty, non-nan value of every column starting with ``prefix``.

    CSVLogger writes sparse rows (train vs val metrics on different rows), so the final
    validation metrics are the last populated value per column.
    """
    out: dict[str, float] = {}
    with metrics_csv.open() as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k.startswith(prefix) and v not in ("", None):
                    with contextlib.suppress(ValueError):
                        fv = float(v)
                        if not math.isnan(fv):
                            out[k] = fv
    return out
