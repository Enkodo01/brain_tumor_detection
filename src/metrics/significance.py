"""Statistical significance tests for paired classifier and segmenter comparison.

Why these specifically:
* **McNemar** (exact mid-P) - the standard paired test for two classifiers on the same
  test set. Operates on the 2×2 contingency of (model A correct?) × (model B correct?).
* **Paired bootstrap** - non-parametric CI / p-value for any metric (accuracy, F1) that
  is a function of pairs (y_true, y_pred_A, y_pred_B).
* **Paired Wilcoxon signed-rank** - used for per-case Dice differences in segmentation.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def mcnemar_test(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Exact mid-P McNemar test for two paired classifiers.

    Args:
        pred_a, pred_b: integer class predictions of shape (N,) for two models on the
            same test set.
        labels: integer ground-truth labels of shape (N,).

    Returns:
        Dict with keys ``b`` (A correct, B wrong), ``c`` (A wrong, B correct),
        ``statistic`` (McNemar chi-square w/ continuity), and ``p_value``
        (exact mid-P, two-sided).
    """
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    labels = np.asarray(labels)
    correct_a = pred_a == labels
    correct_b = pred_b == labels
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return {"b": float(b), "c": float(c), "statistic": 0.0, "p_value": 1.0}

    # Continuity-corrected statistic.
    statistic = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0

    # Exact mid-P value via the binomial distribution (b ~ Binomial(n, 0.5) under H0).
    k = min(b, c)
    cum = 0.0
    for i in range(k + 1):
        cum += math.comb(n, i) * 0.5**n
    p_two_sided = 2.0 * cum
    # Mid-P correction: subtract half the probability mass exactly at k.
    p_two_sided -= math.comb(n, k) * 0.5**n
    p_two_sided = max(0.0, min(1.0, p_two_sided))

    return {
        "b": float(b),
        "c": float(c),
        "statistic": float(statistic),
        "p_value": float(p_two_sided),
    }


def paired_bootstrap_metric(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    labels: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 10_000,
    rng: np.random.Generator | int | None = 0,
) -> dict[str, float]:
    """Paired bootstrap for metric(A) - metric(B) on the same test indices.

    Args:
        pred_a, pred_b, labels: each of shape (N,).
        metric_fn: callable taking (labels, predictions) → float.
        n_resamples: number of bootstrap resamples.
        rng: a Generator, an int seed, or None.

    Returns:
        Dict with the observed difference, 95% CI bounds, and two-sided p-value
        (fraction of resamples whose sign disagrees with the observed difference).
    """
    if isinstance(rng, int) or rng is None:
        rng = np.random.default_rng(rng)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    labels = np.asarray(labels)
    n = len(labels)
    if not (len(pred_a) == len(pred_b) == n):
        raise ValueError("pred_a, pred_b, labels must share length")

    observed = metric_fn(labels, pred_a) - metric_fn(labels, pred_b)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = metric_fn(labels[idx], pred_a[idx]) - metric_fn(labels[idx], pred_b[idx])
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value via the sign-flip test (Efron's basic interpretation):
    # fraction of resamples that fall on the opposite side of 0 from the observed effect.
    sign = math.copysign(1.0, observed) if observed != 0 else 1.0
    opposite = float((diffs * sign <= 0).mean())
    p_value = min(1.0, 2.0 * opposite)
    return {
        "observed": float(observed),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
    }


def paired_wilcoxon_dice(
    dice_a: np.ndarray,
    dice_b: np.ndarray,
) -> dict[str, float]:
    """Wilcoxon signed-rank test on per-case Dice differences (segmentation).

    Args:
        dice_a, dice_b: per-case Dice scores of shape (N,) from two segmenters
            evaluated on the same cases (same order).

    Returns:
        Dict with the test statistic and two-sided p-value.
    """
    from scipy import stats

    if len(dice_a) != len(dice_b):
        raise ValueError("dice arrays must have the same length")
    res = stats.wilcoxon(dice_a, dice_b, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}
