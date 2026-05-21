"""Monte Carlo Dropout (Gal & Ghahramani, 2016).

Keep dropout layers active at inference time and run *N* stochastic forward passes.
The mean of the resulting softmax distributions is the predictive distribution;
its entropy decomposes into aleatoric + epistemic uncertainty.

For backbones from timm, the dropout sits in the classifier head (`drop_rate`) and
in stochastic-depth blocks (`drop_path_rate`). We only re-enable nn.Dropout-like
modules; stochastic depth is left in its eval state because it isn't intended as a
posterior sampler.
"""

from __future__ import annotations

import torch
from torch import nn

# Modules whose ``training`` flag should be set to True even when ``model.eval()`` is on.
_DROPOUT_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


def enable_mc_dropout(model: nn.Module) -> int:
    """Flip every dropout module's training flag to True. Returns the number flipped."""
    n = 0
    for m in model.modules():
        if isinstance(m, _DROPOUT_MODULES):
            m.train()
            n += 1
    return n


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    inputs: torch.Tensor,
    n_samples: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``n_samples`` stochastic forward passes; return mean probs and predictive entropy.

    Args:
        model: a classification model returning logits of shape (B, C).
        inputs: a batch of inputs.
        n_samples: number of stochastic forward passes.

    Returns:
        mean_probs: (B, C) mean softmax distribution across samples.
        predictive_entropy: (B,) total predictive entropy of the mean distribution.
    """
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")

    model.eval()
    enable_mc_dropout(model)

    samples: list[torch.Tensor] = []
    for _ in range(n_samples):
        logits = model(inputs)
        samples.append(logits.softmax(dim=-1))
    stacked = torch.stack(samples, dim=0)  # (S, B, C)
    mean_probs = stacked.mean(dim=0)  # (B, C)
    predictive_entropy = -(mean_probs * (mean_probs.clamp_min(1e-12)).log()).sum(dim=-1)
    return mean_probs, predictive_entropy
