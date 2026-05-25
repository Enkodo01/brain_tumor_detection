"""Pairwise McNemar significance test between architectures.

Re-collects test-set predictions for each architecture (using seed=0 by default),
then runs the exact mid-P McNemar test on every pair. Writes a markdown table
to ``assets/significance/`` for paste into the README.

Auto-discovers checkpoint paths by scanning ``assets/calibration/calibration_*.json``
(which were written by ``scripts/eval_calibration.py``). No CLI args required for
the common case::

    python -m scripts.eval_significance

To use a different seed or limit to a subset of architectures::

    python -m scripts.eval_significance seed=1 archs='[swin,vit]'
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from src.metrics.significance import mcnemar_test

ARCH_TO_EXPERIMENT = {
    "baseline": "cls_baseline",
    "effnet": "cls_effnet",
    "vit": "cls_vit",
    "swin": "cls_swin",
}


def _discover_ckpts(cal_dir: Path, archs: list[str], seed: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for arch in archs:
        path = cal_dir / f"calibration_{arch}_seed{seed}.json"
        if not path.exists():
            print(f"[skip] {arch}: {path.name} not found")
            continue
        summary = json.loads(path.read_text())
        out[arch] = summary["ckpt_path"]
    return out


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _collect_preds(
    module: torch.nn.Module, loader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    module.eval()
    preds_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        preds_chunks.append(module(x).argmax(dim=-1).detach().cpu())
        label_chunks.append(y.detach().cpu())
    return torch.cat(preds_chunks).numpy(), torch.cat(label_chunks).numpy()


def _build_module_for(
    arch: str, ckpt_path: str, configs_dir: Path
) -> tuple[torch.nn.Module, torch.utils.data.DataLoader]:
    # @hydra.main owns the global; clear and re-init to compose a sibling config.
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(configs_dir)):
        cfg = compose(config_name="train", overrides=[f"experiment={ARCH_TO_EXPERIMENT[arch]}"])

    datamodule = hydra.utils.instantiate(cfg.data)
    module = hydra.utils.instantiate(cfg.model)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    module.load_state_dict(state["state_dict"], strict=False)
    datamodule.setup(stage="test")
    return module, datamodule.test_dataloader()


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    seed = int(cfg.get("sig_seed", 0))
    archs: list[str] = list(cfg.get("archs") or list(ARCH_TO_EXPERIMENT.keys()))
    cal_dir = Path(cfg.get("cal_dir", "assets/calibration"))
    out_dir = Path(cfg.get("sig_out_dir", "assets/significance"))
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts = _discover_ckpts(cal_dir, archs, seed)
    if len(ckpts) < 2:
        raise RuntimeError(
            f"Need >=2 archs with calibration JSONs for seed={seed}; found {list(ckpts)}"
        )

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    device = _pick_device()

    preds_by_arch: dict[str, np.ndarray] = {}
    labels_ref: np.ndarray | None = None
    for arch, ckpt_path in ckpts.items():
        print(f"[collect] {arch}  <-  {ckpt_path}")
        module, loader = _build_module_for(arch, ckpt_path, configs_dir)
        module.to(device).eval()
        preds, labels = _collect_preds(module, loader, device)
        if labels_ref is None:
            labels_ref = labels
        elif not np.array_equal(labels_ref, labels):
            raise RuntimeError(f"label order mismatch between architectures (arch={arch})")
        preds_by_arch[arch] = preds
        del module

    assert labels_ref is not None

    rows: list[dict] = []
    for a, b in combinations(preds_by_arch.keys(), 2):
        result = mcnemar_test(preds_by_arch[a], preds_by_arch[b], labels_ref)
        acc_a = float((preds_by_arch[a] == labels_ref).mean())
        acc_b = float((preds_by_arch[b] == labels_ref).mean())
        rows.append(
            {
                "a": a,
                "b": b,
                "acc_a": acc_a,
                "acc_b": acc_b,
                "b_count": result["b"],
                "c_count": result["c"],
                "statistic": result["statistic"],
                "p_value": result["p_value"],
            }
        )

    json_path = out_dir / f"mcnemar_seed{seed}.json"
    json_path.write_text(json.dumps(rows, indent=2))

    lines = [
        f"# Pairwise McNemar significance (test set, seed={seed})",
        "",
        "Exact mid-P, two-sided. `b` = A correct & B wrong, `c` = A wrong & B correct.",
        "Test set has 1600 samples; the columns `b` and `c` are the only discordant pairs.",
        "",
        "| Model A | Model B | acc(A) | acc(B) | b | c | chi2 | p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sig = "**" if r["p_value"] < 0.05 else ""
        lines.append(
            f"| {r['a']} | {r['b']} | {r['acc_a']:.3f} | {r['acc_b']:.3f} | "
            f"{int(r['b_count'])} | {int(r['c_count'])} | {r['statistic']:.2f} | "
            f"{sig}{r['p_value']:.4f}{sig} |"
        )
    md_path = out_dir / f"mcnemar_seed{seed}.md"
    md_path.write_text("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    main()
