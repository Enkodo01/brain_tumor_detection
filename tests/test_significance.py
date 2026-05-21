"""Tests for the statistical-significance helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score

from src.metrics.significance import (
    mcnemar_test,
    paired_bootstrap_metric,
    paired_wilcoxon_dice,
)


def test_mcnemar_p_value_near_one_when_models_agree() -> None:
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    pred_a = labels.copy()
    pred_b = labels.copy()
    res = mcnemar_test(pred_a, pred_b, labels)
    assert res["b"] == 0.0
    assert res["c"] == 0.0
    assert res["p_value"] == 1.0


def test_mcnemar_detects_clear_disagreement() -> None:
    # A is right everywhere, B is wrong everywhere → b=N, c=0 → p << 0.05.
    n = 30
    labels = np.zeros(n, dtype=np.int64)
    pred_a = np.zeros(n, dtype=np.int64)
    pred_b = np.ones(n, dtype=np.int64)
    res = mcnemar_test(pred_a, pred_b, labels)
    assert res["b"] == 30.0
    assert res["c"] == 0.0
    assert res["p_value"] < 1e-6


def test_mcnemar_two_sided_symmetry() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=200)
    pred_a = labels.copy()
    pred_b = labels.copy()
    # Flip some A's to wrong, some B's to wrong (different positions).
    pred_a[rng.choice(200, 30, replace=False)] = (pred_a[:30] + 1) % 4
    pred_b[rng.choice(200, 30, replace=False)] = (pred_b[:30] + 1) % 4

    a_vs_b = mcnemar_test(pred_a, pred_b, labels)
    b_vs_a = mcnemar_test(pred_b, pred_a, labels)
    assert np.isclose(a_vs_b["p_value"], b_vs_a["p_value"])
    assert np.isclose(a_vs_b["statistic"], b_vs_a["statistic"])


def test_paired_bootstrap_returns_consistent_observed() -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 4, size=200)
    pred_a = labels.copy()
    pred_b = labels.copy()
    # Make B worse than A on a known fraction.
    pred_b[:40] = (pred_b[:40] + 1) % 4

    res = paired_bootstrap_metric(pred_a, pred_b, labels, accuracy_score, n_resamples=500, rng=0)
    expected = accuracy_score(labels, pred_a) - accuracy_score(labels, pred_b)
    assert np.isclose(res["observed"], expected, atol=1e-9)
    # The 95% CI should sit above zero (A really is better).
    assert res["ci_low"] > 0
    assert res["p_value"] < 0.05


def test_paired_wilcoxon_dice_smoke() -> None:
    # Model A consistently wins by ~0.05 Dice per case.
    rng = np.random.default_rng(0)
    base = 0.75 + 0.05 * rng.standard_normal(40)
    dice_a = base + 0.05
    dice_b = base
    res = paired_wilcoxon_dice(dice_a, dice_b)
    assert "statistic" in res
    assert res["p_value"] < 0.05
