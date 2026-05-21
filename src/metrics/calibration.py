"""Calibration metrics + reliability diagrams.

Provides ECE / MCE and the reliability-diagram plot used in the README. The plot
overlays the calibration curve before and after temperature scaling so the effect is
visible at a glance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _to_numpy(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def bin_calibration(
    probs: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    n_bins: int = 15,
) -> dict[str, np.ndarray]:
    """Bucket predictions by max-probability confidence and compute per-bin accuracy.

    Returns a dict with arrays of length ``n_bins``:
        bin_centers (float), bin_counts (int), bin_confidence (mean confidence per bin),
        bin_accuracy (per-bin accuracy). Empty bins use 0 for confidence and accuracy.
    """
    probs_np = _to_numpy(probs)
    labels_np = _to_numpy(labels).astype(np.int64)
    if probs_np.ndim != 2:
        raise ValueError(f"probs must be (N, C), got {probs_np.shape}")

    preds = probs_np.argmax(axis=1)
    confidences = probs_np.max(axis=1)
    correct = (preds == labels_np).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(confidences, bin_edges) - 1, 0, n_bins - 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    bin_confidence = np.zeros(n_bins, dtype=np.float64)
    bin_accuracy = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = bin_idx == b
        bin_counts[b] = int(mask.sum())
        if bin_counts[b] > 0:
            bin_confidence[b] = float(confidences[mask].mean())
            bin_accuracy[b] = float(correct[mask].mean())
    return {
        "bin_centers": bin_centers,
        "bin_counts": bin_counts,
        "bin_confidence": bin_confidence,
        "bin_accuracy": bin_accuracy,
    }


def expected_calibration_error(
    probs: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error: sum_b (|bin| / N) * |acc_b - conf_b|."""
    stats = bin_calibration(probs, labels, n_bins=n_bins)
    total = stats["bin_counts"].sum()
    if total == 0:
        return 0.0
    weights = stats["bin_counts"] / total
    diffs = np.abs(stats["bin_accuracy"] - stats["bin_confidence"])
    return float((weights * diffs).sum())


def maximum_calibration_error(
    probs: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Maximum Calibration Error: max over bins of |acc_b - conf_b| (non-empty bins only)."""
    stats = bin_calibration(probs, labels, n_bins=n_bins)
    diffs = np.abs(stats["bin_accuracy"] - stats["bin_confidence"])
    diffs[stats["bin_counts"] == 0] = 0.0
    return float(diffs.max())


def plot_reliability_diagram(
    probs_before: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    probs_after: torch.Tensor | np.ndarray | None = None,
    n_bins: int = 15,
    title: str = "Reliability diagram",
    save_path: str | Path | None = None,
) -> object:
    """Plot a reliability diagram. If ``probs_after`` is given, overlay both curves."""
    import matplotlib.pyplot as plt

    stats = bin_calibration(probs_before, labels, n_bins=n_bins)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Perfectly calibrated")
    width = 1.0 / n_bins
    ax.bar(
        stats["bin_centers"],
        stats["bin_accuracy"],
        width=width * 0.95,
        edgecolor="black",
        alpha=0.5,
        label=f"Before TS (ECE={expected_calibration_error(probs_before, labels, n_bins):.3f})",
    )
    if probs_after is not None:
        stats_after = bin_calibration(probs_after, labels, n_bins=n_bins)
        ax.plot(
            stats_after["bin_centers"],
            stats_after["bin_accuracy"],
            marker="o",
            linewidth=1.5,
            label=(
                f"After TS (ECE=" f"{expected_calibration_error(probs_after, labels, n_bins):.3f})"
            ),
        )
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig
