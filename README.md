# Brain Tumor MRI — Classification, Segmentation, and a Multi-Task Study

> **Research question.** Does an auxiliary BraTS tumor-segmentation head improve
> classification calibration and accuracy on the Kaggle 4-class brain MRI task by
> producing better shared encoder features?

This repository hosts a reproducible PyTorch benchmark on brain MRI that pairs two tasks
and studies whether they help each other:

1. **Classification** of T1-weighted MRI slices into four classes — *glioma*, *meningioma*,
   *no tumor*, *pituitary* — on the Kaggle Brain Tumor MRI dataset.
2. **Segmentation** of three nested tumor regions — *whole tumor (WT)*, *tumor core (TC)*,
   *enhancing tumor (ET)* — on BraTS 2021.
3. A **multi-task learning** experiment (cls + seg) testing the question above.

**Not for clinical use.** This is a research showcase. The trained models have no
regulatory clearance and must not inform medical decisions.

---

## Status

| Phase | Scope | Status |
|------:|-------|--------|
| 0 | PyTorch + Lightning + Hydra + W&B foundation; thin vertical slice on both tasks; tests + CI | Done |
| 1 | Classification depth: EfficientNet-B0, ViT-Small/16, Swin-Tiny; calibration (temperature scaling, ECE); uncertainty (MC Dropout, deep ensembles); explainability (Grad-CAM, attention rollout); paired significance tests | Done (code); training runs pending |
| 2 | BraTS 2021 segmentation: 3D U-Net + Swin-UNETR (MONAI); per-region Dice + HD95 | Pending |
| 3 | MTL experiment + headline results table + model card | Pending |

The full plan is checked into `/Users/moi/.claude/plans/` — see the `Decisions (locked)`
section there for design rationale.

---

## Getting started

```bash
# 1. Clone & enter
git clone <repo-url> && cd brain_tumor_detection

# 2. Create a virtualenv
python3.11 -m venv .venv && source .venv/bin/activate

# 3. Install — pick the extras you need
pip install -e ".[dev]"            # tests + lint (CPU only)
pip install -e ".[cls,log,dev]"    # classification + W&B
pip install -e ".[seg,log,dev]"    # segmentation + W&B
pip install -e ".[cls,seg,log,dev]" # everything
```

### Run experiments

```bash
# CPU smoke run of the legacy CNN baseline (synthetic OK)
python -m src.train experiment=cls_baseline trainer=ci

# Classification with EfficientNet-B0, W&B logging, GPU
python -m src.train experiment=cls_effnet logger=wandb trainer=gpu

# ViT-Small / Swin-Tiny
python -m src.train experiment=cls_vit logger=wandb trainer=gpu
python -m src.train experiment=cls_swin logger=wandb trainer=gpu

# Full 4-architecture × 3-seed sweep
LOGGER=wandb bash scripts/run_cls_sweep.sh

# 3-seed sweep, single architecture
python -m src.train -m experiment=cls_effnet seed=0,1,2 logger=wandb

# Segmentation thin slice (2D U-Net) — requires the [seg] extras and BraTS data
python -m src.train experiment=seg_baseline trainer=gpu
```

### Tests

```bash
pytest -q
```

All tests use synthetic tensors/files; no data download is required.

---

## Repository layout

```
.
├── pyproject.toml             # deps, ruff/black/pytest config, extras = {cls, seg, log, dev}
├── configs/                   # Hydra: data/, model/, trainer/, logger/, experiment/
├── src/
│   ├── train.py               # Hydra entrypoint
│   ├── data/                  # KaggleClsDataset, BraTS MONAI pipeline, DataModules
│   ├── models/                # baseline CNN (port of legacy), timm wrapper, MONAI UNets
│   ├── lit/                   # LightningModules for classification + segmentation
│   ├── metrics/, calibration/, uncertainty/, explain/, utils/
├── tests/                     # synthetic-fixture-based test suite (CPU, <60 s)
├── notebooks/                 # results + figure generation
├── legacy/                    # original Keras code, preserved
└── assets/                    # qualitative figures committed for the README
```

---

## Datasets

This repository **does not redistribute imaging data**. Download instructions:

* **Kaggle Brain Tumor MRI (4-class)** — extract under `dataset/` so the layout matches
  `dataset/Training/{glioma,meningioma,notumor,pituitary}/` and `dataset/Testing/...`.
* **BraTS 2021 (RSNA-ASNR-MICCAI Brain Tumor Segmentation Challenge)** — register on
  Synapse to access the data; extract under `data/brats2021/<case_id>/`. Each case
  directory must contain four NIfTI modalities (`*_t1.nii.gz`, `*_t1ce.nii.gz`,
  `*_t2.nii.gz`, `*_flair.nii.gz`) and a segmentation file (`*_seg.nii.gz`).

Use environment variables to point the datamodules at non-default locations:

```bash
export KAGGLE_BRAIN_ROOT=/data/kaggle/brain
export BRATS_ROOT=/data/brats2021
```

---

## Reproducibility

* Every run sets a seed (`pl.seed_everything(seed, workers=True)`) and `cudnn.deterministic`.
* Headline numbers are reported as **mean ± std across 3 seeds**.
* Statistical significance: paired bootstrap / McNemar for classification, paired
  Wilcoxon on per-case Dice for segmentation.
* Resolved configs + git SHA are logged to the experiment tracker on every run.
* Test set is touched **once**, after model selection on val.

---

## License

MIT. See [LICENSE](LICENSE) (added in Phase 3).
