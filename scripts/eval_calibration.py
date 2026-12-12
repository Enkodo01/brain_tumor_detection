"""Post-hoc temperature scaling evaluation.

Loads a trained Lightning checkpoint, fits a single-parameter temperature on the
validation set, then reports ECE before/after on the test set and saves a reliability
diagram and the per-image test predictions (used by scripts/dedup_summary.py).

Usage
-----
    python -m scripts.eval_calibration \
        ckpt_path=outputs_runpod/wandb/brain-tumor-detection/<run_id>/checkpoints/epoch=29-step=4200.ckpt \
        experiment=cls_effnet \
        tag=effnet_seed0

The experiment override is required because the Lightning checkpoint stores the
model state_dict but not the architecture (``save_hyperparameters(ignore=["model",...])``);
Hydra rebuilds the right module from the same config used during training.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from src.calibration.temperature_scaling import TemperatureScaler
from src.metrics.calibration import expected_calibration_error, plot_reliability_diagram


@torch.no_grad()
def _collect_logits(
    module: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
):
    """Use ``no_grad`` (not ``inference_mode``) so the collected tensors can later
    flow through the TemperatureScaler - which has a grad-requiring parameter and
    so triggers autograd even at eval time. Inference-mode tensors are rejected
    by that path."""
    module.eval()
    logits_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits_chunks.append(module(x).detach().cpu().float())
        label_chunks.append(y.detach().cpu().long())
    return torch.cat(logits_chunks), torch.cat(label_chunks)


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    if cfg.get("ckpt_path") in (None, ""):
        raise ValueError(
            "Pass ckpt_path=... alongside experiment=cls_xxx so the architecture matches the weights."
        )

    tag = cfg.get("tag", Path(cfg.ckpt_path).parent.parent.name)
    out_dir = Path(cfg.get("eval_out_dir", "assets/calibration"))
    out_dir.mkdir(parents=True, exist_ok=True)

    datamodule = hydra.utils.instantiate(cfg.data)
    module = hydra.utils.instantiate(cfg.model)

    state = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=False)
    # ``strict=False`` tolerates torchmetric state buffers that may have been reset.
    missing, unexpected = module.load_state_dict(state["state_dict"], strict=False)
    if any("model." in k for k in missing):
        raise RuntimeError(
            f"Checkpoint architecture mismatch - missing model weights: {missing[:5]}"
        )

    device = _pick_device()
    module.to(device).eval()

    datamodule.setup(stage="fit")
    datamodule.setup(stage="test")

    val_logits, val_labels = _collect_logits(module, datamodule.val_dataloader(), device)
    test_logits, test_labels = _collect_logits(module, datamodule.test_dataloader(), device)

    ts = TemperatureScaler().to(val_logits.device)
    ts.fit(val_logits, val_labels)
    temperature = float(ts.temperature.item())

    with torch.no_grad():
        probs_before = test_logits.softmax(dim=-1)
        probs_after = ts(test_logits).softmax(dim=-1)

    ece_before = expected_calibration_error(probs_before, test_labels)
    ece_after = expected_calibration_error(probs_after, test_labels)
    acc_before = float((probs_before.argmax(dim=-1) == test_labels).float().mean().item())
    acc_after = float((probs_after.argmax(dim=-1) == test_labels).float().mean().item())

    plot_path = out_dir / f"reliability_{tag}.png"
    plot_reliability_diagram(
        probs_before,
        test_labels,
        probs_after=probs_after,
        title=f"{tag}: ECE {ece_before:.3f} -> {ece_after:.3f} (T={temperature:.2f})",
        save_path=plot_path,
    )

    pred_path = out_dir / f"test_predictions_{tag}.csv"
    with open(pred_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "label", "pred", "correct", "conf", "conf_ts"])
        conf, pred = probs_before.max(dim=-1)
        conf_ts = probs_after.max(dim=-1).values
        for i in range(test_labels.numel()):
            y, p = int(test_labels[i]), int(pred[i])
            writer.writerow([i, y, p, int(y == p), f"{conf[i]:.4f}", f"{conf_ts[i]:.4f}"])

    summary = {
        "tag": tag,
        "ckpt_path": str(cfg.ckpt_path),
        "temperature": temperature,
        "n_val": int(val_labels.numel()),
        "n_test": int(test_labels.numel()),
        "test_ece_before": float(ece_before),
        "test_ece_after": float(ece_after),
        "test_acc_before": acc_before,
        "test_acc_after": acc_after,
        "reliability_plot": str(plot_path),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
    summary_path = out_dir / f"calibration_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Calibration eval [{tag}] ===")
    print(f"T            : {temperature:.4f}")
    print(f"Test ECE     : {ece_before:.4f}  ->  {ece_after:.4f}")
    print(f"Test acc     : {acc_before:.4f}  ->  {acc_after:.4f}  (TS preserves argmax)")
    print(f"Plot         : {plot_path}")
    print(f"Summary JSON : {summary_path}")


if __name__ == "__main__":
    main()
