"""Tests for MC Dropout and deep ensembles."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from src.uncertainty.ensemble import aggregate, stack_probs
from src.uncertainty.mc_dropout import enable_mc_dropout, mc_dropout_predict


class _DropoutNet(nn.Module):
    """Tiny classifier with a non-trivial dropout layer for MC Dropout testing."""

    def __init__(self, in_dim: int = 8, n_classes: int = 4, p: float = 0.5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 16)
        self.drop = nn.Dropout(p)
        self.fc2 = nn.Linear(16, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(torch.relu(self.fc1(x))))


def test_enable_mc_dropout_counts_dropout_layers() -> None:
    model = nn.Sequential(nn.Linear(2, 4), nn.Dropout(0.5), nn.Linear(4, 2), nn.Dropout(0.3))
    model.eval()
    assert all(not m.training for m in model.modules() if isinstance(m, nn.Dropout))
    n_flipped = enable_mc_dropout(model)
    assert n_flipped == 2
    assert all(m.training for m in model.modules() if isinstance(m, nn.Dropout))


def test_mc_dropout_predict_returns_consistent_shapes() -> None:
    torch.manual_seed(0)
    model = _DropoutNet(in_dim=8, n_classes=4, p=0.5)
    x = torch.randn(5, 8)
    mean, entropy = mc_dropout_predict(model, x, n_samples=10)
    assert mean.shape == (5, 4)
    assert entropy.shape == (5,)
    # Probabilities sum to 1.
    assert torch.allclose(mean.sum(dim=-1), torch.ones(5), atol=1e-5)
    # Entropy bounded by log(n_classes).
    assert (entropy >= 0).all()
    assert (entropy <= torch.log(torch.tensor(4.0)) + 1e-5).all()


def test_mc_dropout_predict_is_stochastic() -> None:
    torch.manual_seed(0)
    model = _DropoutNet(p=0.7)
    x = torch.randn(3, 8)
    mean_a, _ = mc_dropout_predict(model, x, n_samples=5)
    mean_b, _ = mc_dropout_predict(model, x, n_samples=5)
    # Without seeding between calls, the two MC means should differ.
    assert not torch.allclose(mean_a, mean_b, atol=1e-4)


def test_mc_dropout_requires_min_two_samples() -> None:
    model = _DropoutNet()
    x = torch.randn(2, 8)
    with pytest.raises(ValueError, match="n_samples"):
        mc_dropout_predict(model, x, n_samples=1)


def _write_member(tmp_path: Path, name: str, probs: torch.Tensor) -> Path:
    path = tmp_path / name
    torch.save(probs, path)
    return path


def test_ensemble_aggregate_decomposes_uncertainty(tmp_path: Path) -> None:
    p1 = torch.tensor([[0.9, 0.05, 0.05], [0.4, 0.3, 0.3]])
    p2 = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.4, 0.4]])
    p3 = torch.tensor([[0.6, 0.3, 0.1], [0.3, 0.4, 0.3]])
    paths = [
        _write_member(tmp_path, "m1.pt", p1),
        _write_member(tmp_path, "m2.pt", p2),
        _write_member(tmp_path, "m3.pt", p3),
    ]
    stacked = stack_probs(paths)
    assert stacked.shape == (3, 2, 3)
    out = aggregate(stacked)
    assert out["mean_probs"].shape == (2, 3)
    assert out["predictive_entropy"].shape == (2,)
    assert out["mutual_information"].shape == (2,)
    # The H = E[H] + MI decomposition must hold within numerical tolerance.
    assert torch.allclose(
        out["predictive_entropy"], out["expected_entropy"] + out["mutual_information"], atol=1e-5
    )
    # MI is non-negative (Jensen's inequality applied to the entropy concavity).
    assert (out["mutual_information"] >= -1e-6).all()


def test_ensemble_requires_at_least_two_members(tmp_path: Path) -> None:
    p = torch.tensor([[0.9, 0.1]])
    path = _write_member(tmp_path, "only.pt", p)
    with pytest.raises(ValueError, match="at least 2"):
        stack_probs([path])


def test_ensemble_rejects_shape_mismatch(tmp_path: Path) -> None:
    p1 = torch.tensor([[0.5, 0.5]])
    p2 = torch.tensor([[0.5, 0.5], [0.3, 0.7]])
    paths = [_write_member(tmp_path, "a.pt", p1), _write_member(tmp_path, "b.pt", p2)]
    with pytest.raises(ValueError, match="mismatched shapes"):
        stack_probs(paths)
