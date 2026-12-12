"""Post-hoc temperature scaling (Guo et al., 2017).

Single learnable scalar ``T``; calibrated probabilities are ``softmax(logits / T)``.
Fit by L-BFGS on validation NLL with labels fixed. T does not change the argmax, so
accuracy is unchanged - but ECE typically drops substantially.

Usage::

    ts = TemperatureScaler()
    ts.fit(val_logits, val_labels)
    test_probs = ts(test_logits).softmax(-1)
"""

from __future__ import annotations

import torch
from torch import nn


class TemperatureScaler(nn.Module):
    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        # Parameterized in log-space so L-BFGS never produces T <= 0.
        self.log_temperature = nn.Parameter(torch.tensor(float(initial_temperature)).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    @torch.enable_grad()
    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        max_iter: int = 50,
        lr: float = 0.01,
    ) -> TemperatureScaler:
        """Fit ``T`` by L-BFGS on validation NLL.

        Args:
            logits: (N, C) raw model logits on the validation set.
            labels: (N,) integer class labels.
            max_iter: L-BFGS iterations.
            lr: L-BFGS step size.
        """
        # .clone() strips the inference-mode flag set by @torch.inference_mode()
        # callers; without it, L-BFGS can't save the tensor for backward.
        logits = logits.detach().clone().float()
        labels = labels.detach().clone().long()
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=lr, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = nll(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self
