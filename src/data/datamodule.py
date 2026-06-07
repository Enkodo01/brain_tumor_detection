"""Lightning DataModules for both tasks.

Kept lightweight: dataset construction and transform pipelines live in their own modules.
The DataModules handle splits, DataLoader wiring, and num_workers concerns.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from src.data.brats import (
    BraTSCase,
    build_monai_dicts,
    discover_brats_cases,
    discover_precomputed_records,
)
from src.data.kaggle_cls import KaggleClsDataset


class KaggleClsDataModule(L.LightningDataModule):
    """Kaggle 4-class brain MRI classification.

    Setup creates train/val by stratified split on the ``Training`` folder
    (``val_fraction``) and uses ``Testing`` as the test set. The held-out test
    set must only be touched once, after model selection on val.
    """

    def __init__(
        self,
        root: str | Path,
        train_transform: Callable | None = None,
        eval_transform: Callable | None = None,
        batch_size: int = 32,
        num_workers: int = 4,
        val_fraction: float = 0.2,
        seed: int = 0,
        persistent_workers: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.train_transform = train_transform
        self.eval_transform = eval_transform
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.seed = seed
        self.persistent_workers = persistent_workers and num_workers > 0

        self._train: Subset | None = None
        self._val: Subset | None = None
        self._test: KaggleClsDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit", "validate"):
            full = KaggleClsDataset(self.root, split="Training", transform=None)
            labels = full.labels()
            idx_train, idx_val = train_test_split(
                np.arange(len(full)),
                test_size=self.val_fraction,
                random_state=self.seed,
                stratify=labels,
            )
            # Two thin views with different transforms, sharing the underlying file list.
            train_view = KaggleClsDataset(
                self.root, split="Training", transform=self.train_transform
            )
            val_view = KaggleClsDataset(self.root, split="Training", transform=self.eval_transform)
            self._train = Subset(train_view, idx_train.tolist())
            self._val = Subset(val_view, idx_val.tolist())

        if stage in (None, "test", "predict"):
            self._test = KaggleClsDataset(self.root, split="Testing", transform=self.eval_transform)

    def _loader(self, ds: Any, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )

    def train_dataloader(self) -> DataLoader:
        assert self._train is not None
        return self._loader(self._train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        assert self._val is not None
        return self._loader(self._val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        assert self._test is not None
        return self._loader(self._test, shuffle=False)


class BraTSDataModule(L.LightningDataModule):
    """BraTS-GLI 2023 segmentation DataModule.

    MONAI imports happen in :meth:`setup` / :meth:`train_dataloader` so this class can
    be unit-tested without the ``[seg]`` extras present. Real runs require
    ``pip install -e .[seg]``.
    """

    def __init__(
        self,
        root: str | Path,
        train_transform_factory: Callable[[], Any] | None = None,
        val_transform_factory: Callable[[], Any] | None = None,
        batch_size: int = 1,
        num_workers: int = 4,
        cache_num_workers: int = 8,
        val_fraction: float = 0.1,
        cache_rate: float = 0.0,
        precomputed: bool = False,
        seed: int = 0,
        persistent_workers: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        # When True, ``root`` holds precomputed .npy pairs (see scripts/preprocess_brats.py)
        # and the transform factories must be the precomputed_* ones (load-npy only).
        self.precomputed = precomputed
        self.train_transform_factory = train_transform_factory
        self.val_transform_factory = val_transform_factory
        self.batch_size = batch_size
        self.num_workers = num_workers
        # Decoupled from num_workers: this only parallelizes the one-shot CacheDataset
        # build (a transient pool that joins cleanly and never touches CUDA), so it is
        # safe to keep high even when num_workers=0 for the DataLoader.
        self.cache_num_workers = cache_num_workers
        self.val_fraction = val_fraction
        self.cache_rate = cache_rate
        self.seed = seed
        self.persistent_workers = persistent_workers and num_workers > 0

        self._train_ds: Any = None
        self._val_ds: Any = None
        self.cases: list[BraTSCase] = []

    def setup(self, stage: str | None = None) -> None:
        from monai.data import CacheDataset

        if self.precomputed:
            records = discover_precomputed_records(self.root)
            if not records:
                raise RuntimeError(f"No precomputed .npy cases found under {self.root}")
        else:
            self.cases = discover_brats_cases(self.root)
            labelled = [c for c in self.cases if c.seg_path is not None]
            if not labelled:
                raise RuntimeError(f"No labelled BraTS cases found under {self.root}")
            records = build_monai_dicts(labelled)

        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(records))
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * self.val_fraction))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        train_tx = (
            self.train_transform_factory() if self.train_transform_factory is not None else None
        )
        val_tx = self.val_transform_factory() if self.val_transform_factory is not None else None

        # num_workers on CacheDataset parallelizes the one-shot startup caching (load
        # + deterministic transforms). Independent of the DataLoader's num_workers, so
        # the build stays fast even when the DataLoader runs single-process.
        cache_num_workers = max(1, self.cache_num_workers)
        self._train_ds = CacheDataset(
            data=train_records,
            transform=train_tx,
            cache_rate=self.cache_rate,
            num_workers=cache_num_workers,
        )
        self._val_ds = CacheDataset(
            data=val_records,
            transform=val_tx,
            cache_rate=self.cache_rate,
            num_workers=cache_num_workers,
        )

    def train_dataloader(self) -> DataLoader:
        # RandCropByPosNegLabeld returns a list of length num_samples (even when 1), so
        # the default PyTorch collate produces a list-of-dicts that the LightningModule
        # can't index by key. MONAI's list_data_collate unwraps the inner list and then
        # stacks like the standard collate.
        # multiprocessing_context='spawn': required because Lightning initializes CUDA
        # in the main process before .fit(); fork-based workers inherit a broken CUDA
        # context. forkserver was tried but bus-errors on this dataset's cache size.
        # The downside of spawn (worker shutdown race -> exit 1 with persistent workers)
        # is handled by the targeted teardown-error catch in src/train.py.
        from monai.data import list_data_collate

        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            collate_fn=list_data_collate,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
        )

    def val_dataloader(self) -> DataLoader:
        # Batch size 1: validation does sliding-window inference on full volumes. The
        # val transforms emit a single dict (no random crop), so the default collate is
        # fine here.
        return DataLoader(
            self._val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
        )


class BraTS2DDataModule(L.LightningDataModule):
    """2D axial-slice DataModule for the U-Net ablation, over precomputed .npy volumes.

    Train yields tumor-biased 2D slices (uniform shape, so batches collate); val yields
    full 3D volumes (batch size 1) which the 2D-mode ``SegmentationModule`` predicts
    slice-by-slice and scores in 3D. Uses the same seeded split as ``BraTSDataModule``
    so the val cases match the 3D models exactly.
    """

    def __init__(
        self,
        root: str | Path,
        batch_size: int = 32,
        num_workers: int = 8,
        val_fraction: float = 0.1,
        patch_size: int = 128,
        pos_frac: float = 0.9,
        slices_per_case: int = 8,
        seed: int = 0,
        persistent_workers: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.patch_size = patch_size
        self.pos_frac = pos_frac
        self.slices_per_case = slices_per_case
        self.seed = seed
        self.persistent_workers = persistent_workers and num_workers > 0
        self._train_ds: Any = None
        self._val_ds: Any = None

    def setup(self, stage: str | None = None) -> None:
        from src.data.brats_slices import BraTSSliceTrainDataset, BraTSVolumeDataset

        records = discover_precomputed_records(self.root)
        if not records:
            raise RuntimeError(f"No precomputed .npy cases found under {self.root}")
        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(records))
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * self.val_fraction))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]
        self._train_ds = BraTSSliceTrainDataset(
            train_records,
            patch_size=self.patch_size,
            pos_frac=self.pos_frac,
            slices_per_case=self.slices_per_case,
        )
        self._val_ds = BraTSVolumeDataset(val_records)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
        )
