"""Hydra entrypoint.

Run examples
------------

    # Small classification run for CI (synthetic-friendly)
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
import resource
import subprocess
from typing import Any

# Single-threaded BLAS so the many DataLoader workers running numpy/MONAI transforms
# don't each spawn one BLAS thread per core (N_workers * ncores threads thrashing the
# CPU, which starves the GPU). Inherited by spawn workers. Must precede numpy/torch.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hydra  # noqa: E402
import lightning as L  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, ListConfig, OmegaConf  # noqa: E402

# Keep PyTorch's default 'file_descriptor' sharing strategy: tensors pass between
# DataLoader workers via UNIX socket FDs (no /dev/shm pressure). RunPod containers
# ship with /dev/shm capped at ~64MB, so 'file_system' strategy overflows on cached
# datasets ("Bus error / leaked semaphores"). Instead we raise the FD soft limit to
# the hard limit so we don't hit the "received 0 items of ancdata" path either.
_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _build_loggers(cfg: DictConfig) -> list[Any]:
    """Build the logger(s) in the entrypoint, not the LightningModule.

    Building inside the module breaks Hydra multirun sweeps because the W&B run state
    leaks across runs in the same process. Returns a list so single-logger and
    dual-logger (e.g. csv_wandb) configs are handled uniformly.
    """
    if cfg.get("logger") is None:
        return []
    obj = hydra.utils.instantiate(cfg.logger)
    if isinstance(obj, (list, tuple, ListConfig)):
        return list(obj)
    return [obj]


def _build_trainer(cfg: DictConfig, loggers: list[Any]) -> L.Trainer:
    return hydra.utils.instantiate(cfg.trainer, logger=loggers or False)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    loggers = _build_loggers(cfg)
    trainer = _build_trainer(cfg, loggers)

    # Log resolved config + git SHA for reproducibility (to every logger).
    if loggers:
        try:
            payload = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(payload, dict)
            payload["git_sha"] = _git_sha()
            payload["cwd"] = os.getcwd()
            for lg in loggers:
                lg.log_hyperparams(payload)
        except Exception as e:
            print(f"[train] could not log hyperparameters: {e}")

    try:
        try:
            trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
            if cfg.get("test", False):
                trainer.test(model=model, datamodule=datamodule)
        except RuntimeError as e:
            # PyTorch DataLoader workers using 'spawn' + persistent_workers=True race on
            # CUDA driver state during shutdown -> the parent sees the worker process die
            # with SIGABRT and raises this from inside trainer._teardown. The training
            # work itself is already complete at this point (the error fires after the
            # epoch loop returns), so propagating it would mark every successful sweep
            # run as failed in Hydra. We catch ONLY this signature and re-raise anything
            # else so real bugs still surface.
            msg = str(e)
            known_teardown_race = (
                "is killed by signal" in msg
                or "Pin memory thread exited" in msg
                or "Please call `iter(combined_loader)` first" in msg
            )
            if not known_teardown_race:
                raise
            print(
                f"[train] DataLoader teardown race ignored (training complete): {msg.splitlines()[0]}"
            )
    finally:
        # Required for Hydra multirun: without an explicit finish(), the next
        # task in the same process can attach to the previous wandb run.
        for lg in loggers:
            if hasattr(lg, "experiment") and hasattr(lg.experiment, "finish"):
                try:
                    lg.experiment.finish()
                except Exception as e:
                    print(f"[train] logger finish failed: {e}")


if __name__ == "__main__":
    main()
