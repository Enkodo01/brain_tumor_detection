# Brain Tumor MRI — Classification, Segmentation, and a Multi-Task Study

> **Research question.** Does an auxiliary BraTS tumor-segmentation head improve
> classification calibration and accuracy on the Kaggle 4-class brain MRI task by
> producing better shared encoder features?
>
> **Answer.** Yes — for *calibration*. A small auxiliary segmentation loss cuts
> held-out test ECE by ~30% (0.054 → 0.038) with no statistically significant change
> in accuracy. See the Phase 3 results section below.

This repository hosts a reproducible PyTorch benchmark on brain MRI that pairs two tasks
and studies whether they help each other:

1. **Classification** of T1-weighted MRI slices into four classes — *glioma*, *meningioma*,
   *no tumor*, *pituitary* — on the Kaggle Brain Tumor MRI dataset.
2. **Segmentation** of three nested tumor regions — *whole tumor (WT)*, *tumor core (TC)*,
   *enhancing tumor (ET)* — on BraTS-GLI 2023 (adult glioma cohort).
3. A **multi-task learning** experiment (cls + seg) testing the question above.

**Not for clinical use.** This is a research showcase. The trained models have no
regulatory clearance and must not inform medical decisions.

---

## Status

| Phase | Scope | Status |
|------:|-------|--------|
| 0 | PyTorch + Lightning + Hydra + W&B foundation; thin vertical slice on both tasks; tests + CI | Done |
| 1 | Classification depth: EfficientNet-B0, ViT-Small/16, Swin-Tiny; 3-seed sweep; temperature-scaling calibration | Done |
| 2 | BraTS-GLI 2023 segmentation: 2D/3D U-Net + Swin-UNETR (MONAI); per-region Dice + HD95 + paired Wilcoxon | Done |
| 3 | MTL experiment: shared-encoder cls + auxiliary seg; α ablation; held-out test + McNemar | Done |

---

## Phase 1 results — classification

Three seeds per architecture (12 runs total), 30 epochs each. The pretrained
backbones (EfficientNet-B0, ViT-Small/16, Swin-Tiny) are fine-tuned at 224 px with
label smoothing α = 0.1; the baseline CNN is trained from scratch at 128 px with
α = 0. Test set is the Kaggle "Testing" split (1600 images), touched once per
model after seed-averaged model selection.

### Headline table

| Model | Test acc (%) | Test F1 | Test AUROC | Test ECE | n |
|---|---:|---:|---:|---:|---:|
| Baseline CNN (3-layer, no pretraining) | 91.7 ± 1.3 | 0.916 ± 0.013 | 0.971 ± 0.001 | 0.069 ± 0.013 | 3 |
| EfficientNet-B0 (ImageNet) | 95.4 ± 0.1 | 0.953 ± 0.001 | 0.988 ± 0.003 | 0.064 ± 0.003 | 3 |
| ViT-Small/16 (ImageNet) | 96.0 ± 0.2 | 0.959 ± 0.002 | 0.988 ± 0.003 | 0.048 ± 0.001 | 3 |
| **Swin-Tiny (ImageNet)** | **96.3 ± 0.2** | **0.962 ± 0.002** | **0.993 ± 0.001** | **0.044 ± 0.002** | 3 |

Swin-Tiny wins on every metric, but the gaps between the three pretrained
architectures are small (≤1 pp accuracy, ≤0.005 AUROC). The interesting axis is
calibration.

### Calibration — temperature scaling

Single-parameter temperature scaling (Guo et al., 2017) fit by L-BFGS on the
validation NLL. Temperature does not change argmax, so accuracy is identical
before and after.

| Model | Mean T | Test ECE before | Test ECE after | Δ |
|---|---:|---:|---:|---:|
| Baseline CNN | **1.33** | 0.069 | 0.063 | ~1.1× |
| EfficientNet-B0 | 0.84 | 0.064 | 0.034 | 1.9× |
| ViT-Small/16 | 0.85 | 0.048 | 0.019 | 2.5× |
| Swin-Tiny | 0.84 | 0.044 | **0.012** | **3.7×** |

**The label-smoothing inversion.** The baseline CNN (no label smoothing) is
mildly *over*confident: optimal T > 1, which softens the distribution. The
three pretrained models (label smoothing α = 0.1) are *under*confident: optimal
T < 1, which sharpens. Same temperature-scaling fix, opposite direction —
driven entirely by whether the model was trained against one-hot or smoothed
targets. Temperature scaling reduces test ECE by 3.7× on the best model
(Swin-Tiny: 0.044 → 0.012). Per-seed reliability diagrams for every (model,
seed) pair are in `assets/calibration/`.

![Per-seed accuracy and ECE across architectures](assets/phase1_per_seed_scatter.png)

### Statistical significance (paired McNemar)

Pairwise McNemar test (exact mid-P, two-sided) on the test set. `b` and `c` are the
counts of discordant predictions: A-correct/B-wrong and A-wrong/B-correct.

| Model A | Model B | acc(A) | acc(B) | b | c | p |
|---|---|---:|---:|---:|---:|---:|
| Baseline | EfficientNet | 0.931 | 0.953 | 7 | 43 | **< 0.0001** |
| Baseline | ViT | 0.931 | 0.959 | 7 | 53 | **< 0.0001** |
| Baseline | Swin | 0.931 | 0.960 | 9 | 56 | **< 0.0001** |
| EfficientNet | ViT | 0.953 | 0.959 | 7 | 17 | **0.043** |
| EfficientNet | Swin | 0.953 | 0.960 | 8 | 19 | **0.036** |
| ViT | Swin | 0.959 | 0.960 | 8 | 9 | 0.815 |

**Finding.** Swin-Tiny's nominal +0.3 pp lead over ViT-Small is *not* statistically
significant (p = 0.81). The two attention-based architectures are tied; both
significantly outperform EfficientNet (p ≈ 0.04), which in turn significantly
outperforms the baseline (p ≪ 0.001). The "best architecture" question collapses
into "any pretrained attention model wins; the rest is noise."

### Uncertainty — deep ensembles + MC Dropout

Two posterior approximations: a deep ensemble across the three training seeds,
and MC Dropout (10–20 stochastic forward passes on seed = 0). Reported as test-set
means of predictive entropy *H* (total uncertainty) and mutual information *MI*
between members (epistemic only).

| Model | Ens acc | Ens H | Ens MI | MC H | MC MI |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.929 | 0.083 | **0.047** | — | — |
| EfficientNet-B0 | 0.956 | 0.378 | 0.006 | 0.375 | 0.002 |
| ViT-Small/16 | 0.960 | 0.351 | 0.009 | 0.367 | 0.008 |
| Swin-Tiny | **0.963** | 0.348 | 0.008 | 0.368 | 0.008 |

MC Dropout is unavailable for the baseline (no `nn.Dropout` in the legacy 3-layer
architecture). The deep ensemble lifts test accuracy by +1.2 pp on baseline,
+0.3 pp on Swin — diminishing returns as the single-seed model gets stronger.

**Finding.** The baseline has *low* total entropy but *high* epistemic MI: each
individual seed is confidently wrong in different places, so independent seeds
disagree a lot. The label-smoothed pretrained models invert this — high H, low
MI: the three seeds basically converge to the same solution, and the residual
uncertainty is mostly the smoothing-induced floor. This is the same calibration
signature as the temperature reversal above, viewed through a different lens.

### Qualitative explainability

Five examples per class with the appropriate saliency overlay: Grad-CAM for
CNN/EfficientNet/Swin (target = last conv / last LayerNorm), Abnar-Zuidema
attention rollout for ViT.

| Baseline CNN | EfficientNet-B0 |
|---|---|
| ![](assets/qual/baseline.png) | ![](assets/qual/effnet.png) |
| **ViT-Small/16 (attention rollout)** | **Swin-Tiny** |
| ![](assets/qual/vit.png) | ![](assets/qual/swin.png) |

The baseline localizes to brain regions for *meningioma* / *pituitary* but
frequently attends to the image periphery for *glioma* — likely a marker
mining low-level texture statistics rather than tumor structure. The
ImageNet-pretrained models attend more uniformly across the brain. ViT's
attention rollout shows scattered global tokens, consistent with its lack of
locality prior; Swin's Grad-CAM heatmap is diffuse because the last-stage
norm operates on already-pooled features (better localization would require
a stage-2 hook — left as a known limitation).

### Reproducing these numbers

```bash
# 4 architectures x 3 seeds (needs a CUDA GPU; ~6-10 GPU-hours on RTX 3090/4090)
LOGGER=wandb bash scripts/run_cls_sweep.sh

# Pull runs from W&B, build mean+/-std table, save per-seed scatter
.venv/bin/jupyter lab notebooks/01_classification_results.ipynb

# Per checkpoint: fit temperature scaling on val, evaluate ECE before/after on test
.venv/bin/python -m scripts.eval_calibration \
    experiment=cls_swin \
    ckpt_path='outputs_runpod/wandb/<project>/<run_id>/checkpoints/epoch\=29-step\=4200.ckpt' \
    tag=swin_seed0

# All-pairs McNemar between architectures (auto-discovers ckpts from calibration JSONs)
.venv/bin/python -m scripts.eval_significance

# Per architecture: deep ensemble + MC Dropout uncertainty
.venv/bin/python -m scripts.eval_uncertainty experiment=cls_swin arch=swin

# Per architecture: Grad-CAM / attention rollout qualitative overlays
.venv/bin/python -m scripts.eval_explain experiment=cls_swin arch=swin
```

The full plan is checked into `/Users/moi/.claude/plans/` — see the `Decisions (locked)`
section there for design rationale.

---

## Phase 2 results — segmentation

Three architectures, three seeds each (9 runs), 30 epochs on BraTS-GLI 2023 (1,251
multimodal cases, 4 MRI modalities). All models share the same preprocessing
(foreground-cropped, z-scored volumes), the same seeded train/val split, and a
DiceCE loss. Metrics are computed on full 3D volumes — the 2D U-Net predicts
slice-by-slice and is stacked back into a volume before scoring, so the comparison is
apples-to-apples. Dice and 95th-percentile Hausdorff distance (HD95, mm) on the three
nested regions whole tumor / tumor core / enhancing tumor.

### Headline table

| Model | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT | HD95 TC | HD95 ET |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D U-Net | 0.830 ± 0.014 | 0.761 ± 0.029 | 0.735 ± 0.042 | 0.775 ± 0.025 | 61.1 | 71.0 | 65.3 |
| 3D U-Net | 0.905 ± 0.005 | 0.862 ± 0.009 | 0.807 ± 0.026 | 0.858 ± 0.012 | 11.5 | 9.7 | 8.5 |
| **Swin-UNETR** | **0.919 ± 0.008** | **0.892 ± 0.010** | **0.870 ± 0.002** | **0.894 ± 0.004** | **8.7** | **6.8** | **5.5** |

A clean monotonic ladder on Dice — 2D → 3D → Swin-UNETR — with the architecture gap
widening on the harder regions (ET: 0.735 → 0.807 → 0.870).

**The HD95 story.** The most dramatic gap isn't Dice, it's boundary distance. The 2D
U-Net's HD95 explodes to ~60–70 mm versus ~6–11 mm for the volumetric models.
Predicting each axial slice independently produces 3D-*inconsistent* false positives —
stray blobs on slices far from the tumor. Dice (an overlap measure) barely notices a
few stray voxels; HD95 (a worst-case boundary distance) is dominated by them. A concrete
demonstration of *why* volumetric context matters beyond the headline Dice number. (No
connected-component post-processing was applied — it would mitigate the 2D HD95 but is
orthogonal to the architecture comparison.)

### Statistical significance (paired Wilcoxon)

Wilcoxon signed-rank test on per-case Dice over the 125 validation cases (seed 0),
paired by case across models.

| Comparison | Region | median ΔDice | p |
|---|---|---:|---:|
| Swin-UNETR vs 3D U-Net | WT | +0.016 | 1.0e-18 |
| Swin-UNETR vs 3D U-Net | TC | +0.011 | 6.3e-14 |
| Swin-UNETR vs 3D U-Net | ET | +0.035 | 6.1e-20 |
| 3D U-Net vs 2D U-Net | WT / TC / ET | +0.053 … +0.101 | < 1e-19 |
| Swin-UNETR vs 2D U-Net | WT / TC / ET | +0.073 … +0.119 | < 1e-19 |

**Finding.** Every pairwise gap is significant. Unlike the Phase 1 classification result
— where the top architectures were statistically tied — even Swin-UNETR's modest +0.016
WT lead over the 3D U-Net is highly significant (p ≈ 1e-18): small, but *consistent*
across cases. Architecture choice matters more for volumetric segmentation than it did
for 2D classification.

### Qualitative overlays

One representative validation case; each panel is T1c · ground truth · prediction
(enhancing tumor red, tumor core green, whole tumor blue).

| 2D U-Net | 3D U-Net | Swin-UNETR |
|---|---|---|
| ![](assets/seg_overlays/unet2d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/unet3d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/swin_unetr_seed0_BraTS-GLI-00140-000.png) |

### Reproducing these numbers

```bash
# One-time: precompute cropped + normalized .npy for fast training I/O
python scripts/preprocess_brats.py --in data/brats2023_gli --out data/brats2023_gli_npy

# 3D models: 2 architectures x 3 seeds (needs CUDA; ~5-6 GPU-hours on RTX 3090)
python -m src.train -m experiment=seg_unet3d,seg_swin_unetr seed=0,1,2 \
    logger=csv_wandb data=brats_gli_npy data.batch_size=4 data.num_workers=16 \
    trainer.max_epochs=30 trainer.check_val_every_n_epoch=10

# 2D U-Net ablation: 3 seeds (~1 GPU-hour)
python -m src.train -m experiment=seg_baseline seed=0,1,2 \
    logger=csv_wandb trainer.max_epochs=30 trainer.check_val_every_n_epoch=10

# Mean+/-std results table from the CSV logs (keeps latest run per model/seed)
python scripts/seg_results_table.py outputs/csv

# Per-case Dice + qualitative overlays (one checkpoint per model, same seed -> paired)
python scripts/eval_seg.py <unet2d_ckpt> --seed 0
python scripts/eval_seg.py <unet3d_ckpt> --seed 0
python scripts/eval_seg.py <swin_ckpt>   --seed 0

# Paired Wilcoxon across models
python scripts/seg_significance.py
```

---

## Phase 3 results — multi-task learning

The headline experiment: a **shared EfficientNet-B0 encoder** with two heads — a
classification head (Kaggle 4-class) and a U-Net segmentation decoder (BraTS 2D tumor
slices) — trained jointly with `L = L_cls + α·L_seg`. `α = 0` is the classification-only
baseline using the *identical* data pipeline and schedule, so sweeping α isolates the
auxiliary task's effect. Three seeds per α; classification metrics are reported on the
held-out Kaggle `Testing` split (same touch-test-once discipline as Phase 1).

### Held-out test results (3-seed mean ± std)

| α | Test acc (%) | Test ECE |
|---|---:|---:|
| 0 (baseline) | 95.6 ± 0.3 | 0.054 ± 0.003 |
| **0.1** | 94.9 ± 1.1 | **0.038 ± 0.005** |
| 0.5 | 94.7 ± 0.8 | 0.045 ± 0.002 |
| 1.0 | 94.9 ± 0.5 | 0.045 ± 0.008 |

**Calibration improves, accuracy holds.** The auxiliary segmentation task cuts test ECE
by ~30% at α = 0.1 (0.054 → 0.038), and the ±std ranges do not overlap across the three
seeds — a consistent effect. Calibration follows an inverted-U in α (best at 0.1,
regressing toward baseline as the seg loss starts to dominate). Test accuracy is
statistically unchanged (overlapping CIs; per-seed McNemar flips direction across seeds,
i.e. no systematic accuracy effect).

The *validation* set told a misleading story (~99% acc, an apparent ~1 pp drop under MTL)
because the Kaggle `Training` split has near-duplicate slices that leak into a random
val split. On the leakage-free `Testing` set the accuracy gap evaporates and only the
calibration gain remains — a good reminder of why the held-out split matters.

### Interpretation

This is the repo's headline: **learning to segment tumors (BraTS) regularizes the shared
encoder toward better-calibrated tumor classification (Kaggle), at no accuracy cost** — a
second, *architectural* route to calibration that complements Phase 1's post-hoc
temperature scaling. For medical decision-support, where trustworthy confidence gates
human review, that is a meaningful gain.

Honest caveats: the two tasks use different datasets (cross-dataset MTL as feature
regularization, not joint labels); the benefit is in calibration, not accuracy; and α
must be tuned (too large erodes the gain). A null result would have been reported the same.

### Reproducing

```bash
# 12 runs: alpha in {0, 0.1, 0.5, 1.0} x 3 seeds (needs Kaggle + BraTS .npy; ~3-5 GPU-hours)
KAGGLE_BRAIN_ROOT=/path/to/kaggle python -m src.train -m experiment=mtl \
    model.alpha=0,0.1,0.5,1.0 seed=0,1,2 logger=csv_wandb \
    trainer.max_epochs=30 trainer.check_val_every_n_epoch=1

# Validation acc/ECE vs alpha
python scripts/mtl_results_table.py outputs/csv

# Held-out test eval per checkpoint (acc + ECE + per-sample predictions)
KAGGLE_BRAIN_ROOT=/path/to/kaggle python scripts/eval_mtl_test.py <ckpt>

# Test table + McNemar significance
python scripts/mtl_test_summary.py
```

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

# Segmentation — requires the [seg] extras + BraTS data precomputed to .npy
# (see data/README.md and scripts/preprocess_brats.py). The experiment configs
# already select the GPU trainer; the 3D models read the precomputed .npy path.
python -m src.train experiment=seg_baseline   logger=csv_wandb                     # 2D U-Net ablation
python -m src.train experiment=seg_unet3d     logger=csv_wandb data=brats_gli_npy  # 3D U-Net
python -m src.train experiment=seg_swin_unetr logger=csv_wandb data=brats_gli_npy  # Swin-UNETR

# Multi-task (Phase 3) — shared encoder, classification + auxiliary segmentation.
# Needs both datasets; alpha=0 is the classification-only baseline.
KAGGLE_BRAIN_ROOT=/path/to/kaggle python -m src.train experiment=mtl model.alpha=0.1 logger=csv_wandb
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
* **BraTS-GLI 2023 (Adult Glioma sub-challenge of RSNA-ASNR-MICCAI BraTS 2023)** —
  register on Synapse to access the data; extract under `data/brats2023_gli/<case_id>/`.
  Each case directory must contain four NIfTI modalities (`*-t1n.nii.gz`,
  `*-t1c.nii.gz`, `*-t2w.nii.gz`, `*-t2f.nii.gz`) and a segmentation file
  (`*-seg.nii.gz`). See `data/README.md` for the full download recipe and the
  2023 label-scheme change (ET is label `3`, not `4`).

Use environment variables to point the datamodules at non-default locations:

```bash
export KAGGLE_BRAIN_ROOT=/data/kaggle/brain
export BRATS_ROOT=/data/brats2023_gli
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

MIT. See [LICENSE](LICENSE). The datasets carry their own terms (Kaggle license; BraTS
data use agreement) and are not redistributed here — see [data/README.md](data/README.md).
