"""Tests for temperature scaling and reliability-diagram utilities."""

from __future__ import annotations

import numpy as np
import torch

from src.calibration.temperature_scaling import TemperatureScaler
from src.metrics.calibration import (
    expected_calibration_error,
    maximum_calibration_error,
    plot_reliability_diagram,
)


def _make_overconfident_logits(
    n_per_class: int = 100,
    n_classes: int = 4,
    scale: float = 12.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, labels) where the model is correct ~75% of the time but the
    probabilities are pegged near 1 (i.e. overconfident - large ECE before calibration)."""
    rng = np.random.default_rng(seed)
    n = n_per_class * n_classes
    labels = np.repeat(np.arange(n_classes), n_per_class)
    rng.shuffle(labels)

    # 75% of the time the argmax matches the label; otherwise it points at a random
    # other class. Inflate the logit gap so the softmax is near a delta.
    correct = rng.random(n) < 0.75
    argmax = np.where(correct, labels, (labels + rng.integers(1, n_classes, size=n)) % n_classes)
    logits = rng.standard_normal((n, n_classes)).astype(np.float32) * 0.5
    logits[np.arange(n), argmax] += scale
    return torch.from_numpy(logits), torch.from_numpy(labels.astype(np.int64))


def test_temperature_scaler_reduces_ece() -> None:
    logits, labels = _make_overconfident_logits(seed=0)
    pre_probs = logits.softmax(dim=-1)
    pre_ece = expected_calibration_error(pre_probs, labels, n_bins=15)

    ts = TemperatureScaler().fit(logits, labels, max_iter=200, lr=0.1)
    post_probs = ts(logits).softmax(dim=-1)
    post_ece = expected_calibration_error(post_probs, labels, n_bins=15)

    # TS must reduce ECE; on this synthetic overconfident setup we expect a large drop.
    assert post_ece < pre_ece
    # T > 1 indicates the model was over-confident (probabilities get softened).
    assert ts.temperature.item() > 1.5
    # Confidence on the most-confident bin should drop noticeably.
    assert post_probs.max(dim=-1).values.mean() < pre_probs.max(dim=-1).values.mean()


def test_temperature_scaler_preserves_argmax() -> None:
    logits, labels = _make_overconfident_logits(seed=1)
    ts = TemperatureScaler().fit(logits, labels)
    pre_argmax = logits.argmax(dim=-1)
    post_argmax = ts(logits).argmax(dim=-1)
    # Temperature scaling is monotonic so predictions are invariant.
    assert torch.equal(pre_argmax, post_argmax)


def test_ece_zero_on_perfect_predictions() -> None:
    logits = torch.eye(4) * 50.0  # near one-hot, perfect accuracy
    labels = torch.arange(4)
    probs = logits.softmax(dim=-1)
    assert expected_calibration_error(probs, labels) < 1e-3
    assert maximum_calibration_error(probs, labels) < 1e-3


def test_plot_reliability_diagram_smoke(tmp_path) -> None:
    logits, labels = _make_overconfident_logits(seed=2)
    probs = logits.softmax(dim=-1)
    save = tmp_path / "reliability.png"
    fig = plot_reliability_diagram(probs, labels, probs_after=probs, save_path=save)
    assert save.exists()
    assert fig is not None
