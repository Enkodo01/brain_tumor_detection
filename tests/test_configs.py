"""Hydra-compose tests: every committed experiment config must load and resolve.

This catches typos, dangling references, and incompatible overrides before they
explode on a real run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = (Path(__file__).resolve().parent.parent / "configs").resolve()
EXPERIMENTS = sorted(p.stem for p in (CONFIG_DIR / "experiment").glob("*.yaml"))


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiment_config_loads(experiment: str) -> None:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment={experiment}", "trainer=ci"],
        )
    assert "data" in cfg
    assert "model" in cfg
    assert "trainer" in cfg
    assert "seed" in cfg


def test_default_train_config_loads() -> None:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="train")
    assert cfg.data._target_.startswith("src.data.")
    assert cfg.model._target_.startswith("src.lit.")
