"""Per-architecture uncertainty evaluation: MC Dropout + deep ensembles.

For each architecture, this script:
1. Discovers the 3 seed checkpoints from ``assets/calibration/calibration_<arch>_seed*.json``.
2. Picks the seed=0 checkpoint and runs ``n_samples`` MC Dropout forward passes
   on the test set, computing per-sample predictive entropy.
3. Runs all three seeds in eval mode, stacks their softmax outputs, and computes
   the deep-ensemble H = E[H] + MI decomposition.
4. Writes a JSON summary + per-sample tensors to ``assets/uncertainty/``.

Usage::

    python -m scripts.eval_uncertainty experiment=cls_swin arch=swin
    python -m scripts.eval_uncertainty experiment=cls_effnet arch=effnet n_mc=10
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn

from src.uncertainty.ensemble import aggregate

_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def _enable_stochastic_inference(model: nn.Module) -> int:
    """Activate every dropout path (including timm's F.dropout) while keeping norm
    statistics frozen. Returns 1 if any dropout fires, 0 if outputs are deterministic.
    """
    model.train()
    for m in model.modules():
        if isinstance(m, _NORM_TYPES):
            m.eval()
    return 1  # caller verifies stochasticity post-hoc via a 2-sample check


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _collect_probs(
    module: torch.nn.Module, loader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    module.eval()
    prob_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        prob_chunks.append(module(x).softmax(dim=-1).detach().cpu().float())
        label_chunks.append(y.detach().cpu().long())
    return torch.cat(prob_chunks), torch.cat(label_chunks)


@torch.no_grad()
def _mc_dropout_probs(
    module: torch.nn.Module, loader, device: torch.device, n_samples: int
) -> torch.Tensor | None:
    """Returns (n_samples, N, C) softmax probabilities, or None if the model is deterministic."""
    _enable_stochastic_inference(module)
    # Verify dropout actually fires — BaselineCNN has neither nn.Dropout nor F.dropout,
    # so two passes are identical and MC Dropout degenerates to a single deterministic sample.
    probe_x, _ = next(iter(loader))
    probe_x = probe_x.to(device, non_blocking=True)
    p1 = module(probe_x).softmax(dim=-1)
    p2 = module(probe_x).softmax(dim=-1)
    if torch.allclose(p1, p2, atol=1e-6):
        return None

    samples: list[torch.Tensor] = []
    for _ in range(n_samples):
        prob_chunks: list[torch.Tensor] = []
        for x, _y in loader:
            x = x.to(device, non_blocking=True)
            prob_chunks.append(module(x).softmax(dim=-1).detach().cpu().float())
        samples.append(torch.cat(prob_chunks))
    return torch.stack(samples, dim=0)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    arch = cfg.get("arch")
    if arch is None:
        raise ValueError(
            "Pass arch=<baseline|effnet|vit|swin> so we can find the seed checkpoints."
        )
    n_mc = int(cfg.get("n_mc", 20))

    cal_dir = Path(cfg.get("cal_dir", "assets/calibration"))
    out_dir = Path(cfg.get("unc_out_dir", "assets/uncertainty"))
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_jsons = sorted(cal_dir.glob(f"calibration_{arch}_seed*.json"))
    if not seed_jsons:
        raise RuntimeError(f"No calibration JSONs found for arch={arch} under {cal_dir}")
    ckpts = [json.loads(p.read_text())["ckpt_path"] for p in seed_jsons]
    print(f"Found {len(ckpts)} seed checkpoints for {arch}:")
    for p in ckpts:
        print(f"  {p}")

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="test")
    test_loader = datamodule.test_dataloader()

    device = _pick_device()

    # 1) MC Dropout on seed=0
    mc_module = hydra.utils.instantiate(cfg.model)
    state = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    mc_module.load_state_dict(state["state_dict"], strict=False)
    mc_module.to(device)
    print(f"\n[MC Dropout] {n_mc} forward passes on seed=0...")
    mc_samples = _mc_dropout_probs(mc_module, test_loader, device, n_samples=n_mc)
    mc_stats = aggregate(mc_samples) if mc_samples is not None else None
    if mc_stats is None:
        print("  -> skipped (no Dropout layers in this architecture)")
    del mc_module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Deep ensemble across 3 seeds (clean eval mode)
    print("\n[Ensemble] collecting eval-mode probabilities per seed...")
    members: list[torch.Tensor] = []
    labels_ref: torch.Tensor | None = None
    for i, ckpt in enumerate(ckpts):
        em = hydra.utils.instantiate(cfg.model)
        em.load_state_dict(
            torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=False
        )
        em.to(device)
        probs, labels = _collect_probs(em, test_loader, device)
        members.append(probs)
        if labels_ref is None:
            labels_ref = labels
        del em
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  seed{i} done")
    assert labels_ref is not None
    ens_stacked = torch.stack(members, dim=0)
    ens_stats = aggregate(ens_stacked)

    # Accuracy on each (sanity check + final number) using the ensemble mean
    ens_preds = ens_stats["mean_probs"].argmax(dim=-1)
    ens_acc = float((ens_preds == labels_ref).float().mean().item())

    summary: dict = {
        "arch": arch,
        "n_mc_samples": n_mc,
        "n_ensemble_members": len(members),
        "n_test": int(labels_ref.numel()),
        "deep_ensemble": {
            "test_acc": ens_acc,
            "mean_predictive_entropy": float(ens_stats["predictive_entropy"].mean().item()),
            "mean_expected_entropy": float(ens_stats["expected_entropy"].mean().item()),
            "mean_mutual_information": float(ens_stats["mutual_information"].mean().item()),
        },
    }
    np.save(out_dir / f"ens_pe_{arch}.npy", ens_stats["predictive_entropy"].numpy())
    np.save(out_dir / f"ens_mi_{arch}.npy", ens_stats["mutual_information"].numpy())

    if mc_stats is not None:
        mc_preds = mc_stats["mean_probs"].argmax(dim=-1)
        mc_acc = float((mc_preds == labels_ref).float().mean().item())
        summary["mc_dropout_seed0"] = {
            "test_acc": mc_acc,
            "mean_predictive_entropy": float(mc_stats["predictive_entropy"].mean().item()),
            "mean_expected_entropy": float(mc_stats["expected_entropy"].mean().item()),
            "mean_mutual_information": float(mc_stats["mutual_information"].mean().item()),
        }
        np.save(out_dir / f"mc_pe_{arch}.npy", mc_stats["predictive_entropy"].numpy())
        np.save(out_dir / f"mc_mi_{arch}.npy", mc_stats["mutual_information"].numpy())

    summary_path = out_dir / f"uncertainty_{arch}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Uncertainty [{arch}] ===")
    if mc_stats is not None:
        print(
            f"MC Dropout (seed=0, {n_mc} samples):  acc={summary['mc_dropout_seed0']['test_acc']:.4f}  H={summary['mc_dropout_seed0']['mean_predictive_entropy']:.4f}  MI={summary['mc_dropout_seed0']['mean_mutual_information']:.4f}"
        )
    print(
        f"Deep ensemble ({len(members)} seeds): acc={ens_acc:.4f}  H={summary['deep_ensemble']['mean_predictive_entropy']:.4f}  MI={summary['deep_ensemble']['mean_mutual_information']:.4f}"
    )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
