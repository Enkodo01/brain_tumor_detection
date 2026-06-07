# Model Card — Brain Tumor MRI: Classification, Segmentation, and Multi-Task Study

This card covers the models trained in this repository. It is a **research showcase**;
none of these models are clinically validated.

## Overview

| Family | Task | Models | Data |
|---|---|---|---|
| Classification | 4-class brain MRI (glioma / meningioma / no-tumor / pituitary) | Baseline CNN, EfficientNet-B0, ViT-Small/16, Swin-Tiny | Kaggle Brain Tumor MRI |
| Segmentation | 3 nested tumor regions (WT / TC / ET) | 2D U-Net, 3D U-Net, Swin-UNETR (MONAI) | BraTS-GLI 2023 |
| Multi-task | shared-encoder classification + auxiliary segmentation | EfficientNet-B0 encoder + cls head + U-Net decoder | Kaggle (cls) + BraTS-GLI 2023 (seg) |

## Intended use

- **In scope:** ML research and education — benchmarking architectures, calibration and
  uncertainty methods, and multi-task learning on brain MRI; a reproducible reference.
- **Out of scope (do not use for):** any clinical, diagnostic, or triage decision. The
  models have no regulatory clearance, are trained on public research datasets with their
  own population biases, and were evaluated only on held-out splits of those same datasets.

## Training data

- **Kaggle Brain Tumor MRI** — 2D slices, four classes, predefined Training/Testing
  folders. The Training split contains near-duplicate slices, so validation accuracy
  (random split of Training) is optimistic; the held-out Testing folder is the honest
  measure. Images are ImageNet-normalized 3-channel at 224 px.
- **BraTS-GLI 2023** — 1,251 multimodal (t1n/t1c/t2w/t2f) adult-glioma volumes with expert
  segmentations; labels {0,1,2,3}. Foreground-cropped and z-scored per channel. The 2D
  models/MTL train on axial slices; metrics are computed on full 3D volumes.
- Datasets are **not redistributed** here (Kaggle license; BraTS data use agreement). See
  `data/README.md` for retrieval.

## Evaluation & key results

All results are 3-seed mean ± std on held-out data.

- **Classification (test set):** Swin-Tiny 96.3% acc / 0.044 ECE; temperature scaling
  reduces ECE up to 3.7×. Top pretrained architectures are statistically tied (McNemar).
- **Segmentation (val, Dice):** Swin-UNETR 0.894 mean Dice > 3D U-Net 0.858 > 2D U-Net
  0.775; all pairwise gaps significant (paired Wilcoxon, p < 1e-13). 2D's HD95 is far
  worse (~61 mm vs ~9 mm) due to 3D-inconsistent per-slice predictions.
- **Multi-task (test set):** an auxiliary segmentation loss at α = 0.1 cuts classification
  ECE ~30% (0.054 → 0.038) with no significant accuracy change (95.6% → 94.9%, overlapping
  CIs). Calibration follows an inverted-U in α. **Auxiliary segmentation acts as a
  calibration regularizer.**

## Limitations & ethical considerations

- **Calibration, not accuracy:** the MTL benefit is improved confidence calibration; it
  does not raise accuracy, and α must be tuned (large α erodes the gain).
- **Cross-dataset MTL:** classification (Kaggle) and segmentation (BraTS) use different
  cohorts; the shared encoder transfers tumor-relevant features rather than learning joint
  labels on the same images.
- **Dataset bias / leakage:** both datasets are public research sets with unknown scanner,
  demographic, and acquisition biases; Kaggle Training near-duplicates inflate validation
  metrics (handled by reporting held-out Testing numbers).
- **No clinical validity, no external validation, no fairness audit.** Not for medical use.

## Reproducibility

Hydra configs + 3-seed sweeps + pinned dependencies; per-phase commands in the
[README](README.md). Significance via McNemar (classification) and paired Wilcoxon
(segmentation). Determinism enabled (`torch.use_deterministic_algorithms`).
