"""Deep ensembles (Lakshminarayanan et al., 2017).

Operates on stacked per-member probability tensors so it's trivial to compose with the
multi-seed sweep: every seed produces its own ``probs.pt`` on the test set, then this
module aggregates them.

We decompose total uncertainty into aleatoric and epistemic parts via the standard
information-theoretic decomposition:

    H[mean p_m]              = total predictive entropy
    mean_m H[p_m]            = expected (aleatoric) entropy
    H[mean p_m] - mean H[p_m] = mutual information (epistemic)
"""

from __future__ import annotations

from pathlib import Path

import torch


def stack_probs(prob_paths: list[str | Path]) -> torch.Tensor:
    """Load and stack per-member probability tensors. Shape returned: (M, N, C)."""
    if len(prob_paths) < 2:
        raise ValueError(f"deep ensembles require at least 2 members, got {len(prob_paths)}")
    members = [
        torch.as_tensor(torch.load(p, weights_only=True), dtype=torch.float32) for p in prob_paths
    ]
    shapes = {tuple(m.shape) for m in members}
    if len(shapes) != 1:
        raise ValueError(f"ensemble members have mismatched shapes: {shapes}")
    return torch.stack(members, dim=0)


def aggregate(probs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute ensemble mean and the H / E[H] / MI decomposition.

    Args:
        probs: (M, N, C) per-member softmax probabilities.

    Returns:
        Dict with keys:
            ``mean_probs`` (N, C): ensemble-averaged distribution
            ``predictive_entropy`` (N,): H[mean_m p_m] - total
            ``expected_entropy`` (N,): mean_m H[p_m] - aleatoric
            ``mutual_information`` (N,): predictive_entropy - expected_entropy - epistemic
    """
    if probs.dim() != 3:
        raise ValueError(f"expected probs of shape (M,N,C), got {probs.shape}")
    probs = probs.clamp_min(1e-12)
    mean_probs = probs.mean(dim=0)  # (N, C)
    predictive_entropy = -(mean_probs * mean_probs.log()).sum(dim=-1)  # (N,)
    member_entropies = -(probs * probs.log()).sum(dim=-1)  # (M, N)
    expected_entropy = member_entropies.mean(dim=0)  # (N,)
    mutual_information = predictive_entropy - expected_entropy
    return {
        "mean_probs": mean_probs,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }
