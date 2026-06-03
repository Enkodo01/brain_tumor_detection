"""Hydra entrypoint.

Run examples
------------

    # Phase 0 thin classification slice on CI (synthetic-friendly)
    python -m src.train experiment=cls_baseline trainer=ci

    # Real classification run (needs the Kaggle dataset and a GPU)
    python -m src.train experiment=cls_effnet logger=wandb seed=0

    # Multi-seed sweep
    python -m src.train -m experiment=cls_effnet seed=0,1,2

    # Segmentation thin slice (requires the [seg] extras and BraTS data)
    python -m src.train experiment=seg_baseline trainer=gpu
"""

from __future__ import annotations

import os
import subprocess
from typing import Any

import hydra
import lightning as L
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

# PyTorch's default tensor-sharing strategy ('file_descriptor') passes tensors between
# DataLoader workers and the pin_memory thread via UNIX domain socket FDs. With many
# workers + cached tensors, this hits the container's open-FD limit (often 1024) and
# crashes with "received 0 items of ancdata" / "Pin memory thread exited unexpectedly".
# 'file_system' uses shared memory files instead and avoids the limit.
mp.set_sharing_strategy("file_system")


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _build_logger(cfg: DictConfig) -> Any:
    """Logger lives in the entrypoint, not the LightningModule.

    Building it inside the module breaks Hydra multirun sweeps because the W&B run state
    leaks across runs in the same process. The fix is to construct it here and pass it
    to the Trainer explicitly.
    """
    if cfg.get("logger") is None:
        return False
    return hydra.utils.instantiate(cfg.logger)


def _build_trainer(cfg: DictConfig, logger: Any) -> L.Trainer:
    return hydra.utils.instantiate(cfg.trainer, logger=logger)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    logger = _build_logger(cfg)
    trainer = _build_trainer(cfg, logger)

    # Log resolved config + git SHA for reproducibility.
    if logger and hasattr(logger, "log_hyperparams"):
        try:
            payload = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(payload, dict)
            payload["git_sha"] = _git_sha()
            payload["cwd"] = os.getcwd()
            logger.log_hyperparams(payload)
        except Exception as e:
            print(f"[train] could not log hyperparameters: {e}")

    try:
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
        if cfg.get("test", False):
            trainer.test(model=model, datamodule=datamodule)
    finally:
        # Required for Hydra multirun: without an explicit finish(), the next
        # task in the same process can attach to the previous wandb run.
        if logger and hasattr(logger, "experiment") and hasattr(logger.experiment, "finish"):
            try:
                logger.experiment.finish()
            except Exception as e:
                print(f"[train] logger finish failed: {e}")


if __name__ == "__main__":
    main()
