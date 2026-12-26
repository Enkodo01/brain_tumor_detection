# Brain tumor MRI: classification, segmentation and a multi-task study

[![ci](https://github.com/Enkodo01/brain_tumor_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Enkodo01/brain_tumor_detection/actions/workflows/ci.yml)

Brain MRI classification, segmentation and multi-task learning, each with 3 seeds and paired significance tests. The main findings:

- **A third of the Kaggle test set is copied from its training set.** The notes of version 2 of the popular Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (February 2026) say that the overlap between its training and test sets was removed. But 514 of its 1,600 test images are still copies of training images (re-encoded, resized or with another contrast), and many more are neighbouring slices of the same scans. 371 of the 400 "no tumor" test images are copies, so the test set says almost nothing about that class on new scans. On the 512 images with no close match in training, balanced accuracy drops by 2.6 to 5.4 points, mostly on glioma ([details](#duplicates-in-the-kaggle-test-set)).
- **The calibration gain of an auxiliary segmentation task does not hold up.** An auxiliary tumor segmentation head (trained on BraTS) lowers the expected calibration error (ECE) of the classifier from 0.054 to 0.038 on the full test set. Most of the gain is on the "no tumor" class, where the models are right 99.2 to 99.8% of the time and the auxiliary task only makes them less underconfident. On the three tumor classes the gain is within the noise between seeds once the copies are removed. Accuracy is 0.7 to 0.9 points lower with the auxiliary task, also within the noise ([details](#multi-task-learning)).
- **Temperature scaling makes the models overconfident on hard images.** It divides the ECE of the pretrained models by 1.8 to 3 on the full test set, but raises it, up to twice, on the images without a near copy, where glioma is the largest class (40%).
- **3D models segment better than a 2D U-Net.** On validation cases of BraTS-GLI 2023, Swin-UNETR reaches a mean Dice of 0.894 against 0.858 for a 3D U-Net and 0.775 for a 2D U-Net, whose 95th percentile Hausdorff distance is 5 to 12 times larger. The split is by scan, not by patient: 14 to 19% of the validation cases have another scan of the same patient in training ([details](#segmentation)).

The repository contains three studies in PyTorch Lightning with Hydra configs, each with 3 seeds:

1. **Classification** of MRI slices into glioma, meningioma, no tumor and pituitary tumor (Kaggle Brain Tumor MRI): a small CNN trained from scratch against three ImageNet-pretrained backbones, with calibration, uncertainty and saliency maps.
2. **Segmentation** of the three nested tumor regions of BraTS-GLI 2023 (whole tumor, tumor core, enhancing tumor) with a 2D U-Net, a 3D U-Net and Swin-UNETR.
3. **Multi-task learning**: a shared EfficientNet-B0 encoder trained on both tasks.

These are research experiments on public datasets, not clinical tools.

## Duplicates in the Kaggle test set

The Kaggle set has no patient identifiers. Many images of its `Testing` folder are re-encoded copies of `Training` images, or neighbouring slices of the same scan. [`scripts/find_test_duplicates.py`](scripts/find_test_duplicates.py) matches each test image to its nearest training image (correlation between 64×64 grayscale versions):

<img src="assets/dedup/pairs.png" width="360" alt="Four test images next to their nearest training image, at correlations 1.0, 0.98, 0.95 and 0.92: the same slice re-encoded, the same slice with another contrast, and two neighbouring slices of the same scan">

Above 0.97 the pair is almost always the same slice; between 0.90 and 0.97 it is mostly a neighbouring slice. 2 of the 514 pairs have different labels: `Te-gl_160` and `Te-gl_68`, labelled glioma, are the same images as two meningioma training images (correlations 0.9998 and 0.9999), so the dataset also has some label noise. The results below are given on three test sets:

| Test set | Images | glioma | meningioma | no tumor | pituitary |
|---|---:|---:|---:|---:|---:|
| all | 1600 | 400 | 400 | 400 | 400 |
| no copies (correlation < 0.97) | 1086 | 379 | 291 | 29 | 387 |
| no near copies (correlation < 0.90) | 512 | 204 | 162 | 18 | 128 |

Almost all "no tumor" test images are copies, so the smaller test sets are mostly made of the three tumor classes, and their plain accuracy mostly reflects this change of class mix. The tables below therefore give the balanced accuracy, the mean of the per-class accuracies. The `Training` folder itself contains 171 exact copies of its own images, so the validation split, drawn from it, is also optimistic.

According to its Kaggle page, the dataset combines three public sets (figshare, SARTAJ and Br35H), and the "no tumor" images come from Br35H. A model may partly recognise the source of an image rather than the absence of a tumor, which could also explain the near-perfect accuracy on that class.

## Classification

Each backbone is trained 3 times for 30 epochs. The pretrained ones (EfficientNet-B0, ViT-Small/16, Swin-Tiny) are fine-tuned at 224 px with label smoothing 0.1; the baseline CNN (3 conv layers) is trained from scratch at 128 px without label smoothing. Test metrics, mean ± std over the 3 seeds:

| Model | Balanced acc, all (%) | Balanced acc, no copies (%) | Balanced acc, no near copies (%) | Glioma acc, all → no near copies (%) | ECE, all | ECE, no near copies |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 91.7 ± 1.3 | 91.7 ± 1.1 | 86.3 ± 1.6 | 78.8 → 62.3 | 0.069 | 0.176 |
| EfficientNet-B0 | 95.4 ± 0.1 | 95.3 ± 0.2 | 91.7 ± 0.4 | 82.8 → 67.8 | 0.064 | 0.056 |
| ViT-Small/16 | 96.0 ± 0.2 | 95.9 ± 0.2 | 93.0 ± 0.5 | 85.9 → 74.5 | 0.048 | 0.032 |
| **Swin-Tiny** | **96.2 ± 0.2** | **96.2 ± 0.3** | **93.6 ± 0.3** | **86.7 → 75.5** | **0.044** | **0.027** |

- The full test set is balanced, so its balanced accuracy is also its plain accuracy.
- Removing the copies changes balanced accuracy by at most 0.1 point. This says little about whether copies are easier: only 21 images of glioma, the hardest class, are copies. On the images with no near copy, balanced accuracy drops by 2.6 (Swin-Tiny) to 5.4 (baseline) points, almost all on glioma, while the pretrained models stay above 98% on meningioma and pituitary tumors.
- Glioma accuracy depends strongly on how close the test image is to its nearest training image (%, mean of 3 seeds, from the per-image predictions in [`assets/calibration/`](assets/calibration/)):

  | Correlation with the nearest training image | Glioma images | Baseline CNN | EfficientNet-B0 | ViT-Small/16 | Swin-Tiny |
  |---|---:|---:|---:|---:|---:|
  | 0.97 or more | 21 | 90.5 | 90.5 | 90.5 | 90.5 |
  | 0.90 to 0.97 | 175 | 96.8 | 99.4 | 98.7 | 99.2 |
  | 0.80 to 0.90 | 124 | 87.4 | 92.7 | 94.9 | 95.2 |
  | below 0.80 | 80 | 23.3 | 29.2 | 42.9 | 45.0 |

  42 glioma test images are wrong in all 9 runs of the pretrained models, and 35 of them are below 0.80. Two are the mislabelled images above. The others may be mislabelled, unusual or from another source; I have not inspected them yet. The drop on the images without a near copy therefore mixes the effect of the leak with this hard subgroup.
- The ranking holds. The pretrained models score 4 to 7 points of balanced accuracy above the baseline, which also differs in architecture, resolution and training recipe. Swin-Tiny and ViT-Small beat EfficientNet-B0 in every seed on the images without a near copy (paired McNemar test, p ≤ 0.035); on the full test set ViT-Small beats it in 2 seeds of 3. Swin-Tiny and ViT-Small are tied, except one seed of three on the full test set (p = 0.035). These p-values are not corrected for multiple tests, and slices of one patient are not independent.
- Plain accuracies, per-class accuracies and every McNemar test are in [`assets/dedup/summary.md`](assets/dedup/summary.md). F1 and AUROC on the full test set, logged during training, and the per-seed points are in [`assets/cls_headline_table.md`](assets/cls_headline_table.md) and [`assets/cls_per_seed_scatter.png`](assets/cls_per_seed_scatter.png).

### Calibration and temperature scaling

Temperature scaling (Guo et al., 2017) divides the logits by one scalar T fitted on the validation split. It does not change the predicted class.

| Model | Mean T | ECE, all | ECE after scaling, all | ECE, no near copies | ECE after scaling, no near copies |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 1.45 | 0.069 | 0.062 | 0.176 | 0.163 |
| EfficientNet-B0 | 0.84 | 0.064 | 0.035 | 0.056 | 0.066 |
| ViT-Small/16 | 0.86 | 0.048 | 0.023 | 0.032 | 0.062 |
| Swin-Tiny | 0.86 | 0.044 | 0.014 | 0.027 | 0.056 |

- The fitted temperature goes in opposite directions. The baseline, trained on one-hot targets, is overconfident (T > 1); the pretrained models, trained with label smoothing, are underconfident (T < 1) and scaling sharpens them.
- On the full test set, scaling divides the ECE of the pretrained models by 1.8 to 3. On the images without a near copy (40% glioma, the class where the models fail most) it makes them worse: the temperature is fitted on a validation split drawn from `Training`, duplicates included, where the models are more accurate than on these images, so the sharpened models become overconfident there.
- Reliability diagrams for every model and seed are in [`assets/calibration/`](assets/calibration/).

### Uncertainty

A deep ensemble of the 3 seeds, and MC Dropout with 10 stochastic passes on seed 0 (the baseline has no dropout). For ViT and Swin, the stochastic passes also turn on stochastic depth, while EfficientNet-B0 only has dropout in its head, so their MC Dropout values are not directly comparable. Means over the full test set of the predictive entropy H (total uncertainty) and of the mutual information MI between members (the part due to the model):

| Model | Ensemble acc | Ensemble H | Ensemble MI | MC Dropout H | MC Dropout MI |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.929 | 0.083 | **0.047** | | |
| EfficientNet-B0 | 0.956 | 0.378 | 0.006 | 0.375 | 0.002 |
| ViT-Small/16 | 0.960 | 0.351 | 0.009 | 0.367 | 0.008 |
| Swin-Tiny | **0.963** | 0.348 | 0.008 | 0.368 | 0.008 |

The baseline has a low entropy but the highest mutual information: each seed is confident, and the seeds disagree. The pretrained models show the opposite pattern, a high entropy that comes from label smoothing and seeds that agree. Ensembling adds 1.2 points of accuracy to the baseline and almost nothing to Swin-Tiny (96.3 against 96.2 for one model on average).

### Saliency maps

Grad-CAM (Selvaraju et al., 2017) for the CNNs and Swin-Tiny, attention rollout (Abnar and Zuidema, 2020) for ViT, on three test images per class:

| Baseline CNN | EfficientNet-B0 |
|---|---|
| ![](assets/qual/baseline.png) | ![](assets/qual/effnet.png) |
| **ViT-Small/16 (attention rollout)** | **Swin-Tiny** |
| ![](assets/qual/vit.png) | ![](assets/qual/swin.png) |

The baseline maps are scattered and often outside the brain. The EfficientNet-B0 maps are strongest on the right edge and in the corners, outside the brain, with almost the same pattern on every image. This may come from the layer used for Grad-CAM or from a border shortcut; I have not resolved it yet. The Swin-Tiny maps cover the brain and, for the three meningiomas, the tumor itself. They are blurry because the last stage only has 7 × 7 positions. All the images shown are correctly classified, and three per class are too few to say more.

## Segmentation

BraTS-GLI 2023: 1,251 adult glioma cases with 4 MRI sequences each. The three models share the preprocessing (crop to the brain, per-channel z-score), a seeded split of 125 validation cases and a Dice + cross-entropy loss, and are trained 3 times for 30 epochs, each seed with its own split. The 2D U-Net is trained on single slices, at least 90% of them with tumor (`pos_frac: 0.9`). Its predictions are stacked back into a volume, so all models are scored in 3D. Dice and 95th percentile Hausdorff distance (HD95, mm) on the validation cases:

| Model | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT | HD95 TC | HD95 ET |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D U-Net | 0.830 ± 0.014 | 0.761 ± 0.029 | 0.735 ± 0.042 | 0.775 ± 0.025 | 61.1 | 71.0 | 65.3 |
| 3D U-Net | 0.905 ± 0.005 | 0.862 ± 0.009 | 0.807 ± 0.026 | 0.858 ± 0.012 | 11.5 | 9.7 | 8.5 |
| **Swin-UNETR** | **0.919 ± 0.008** | **0.892 ± 0.010** | **0.870 ± 0.002** | **0.894 ± 0.004** | **8.7** | **6.8** | **5.5** |

The Dice of this table is MONAI's `DiceMetric` logged during validation, which skips a case when a region is absent from its ground truth. The per-case files in [`assets/seg_eval/`](assets/seg_eval/), used for the Wilcoxon test below, count a prediction on an empty region as a Dice of 0 instead (4 enhancing tumor cases per model), which gives lower seed-0 means: 0.840 instead of about 0.87 for the enhancing tumor of Swin-UNETR.

- Dice improves from 2D to 3D to Swin-UNETR, and the gap grows on the hardest region, the enhancing tumor (0.735, 0.807, 0.870).
- The largest difference is in HD95: about 65 mm for the 2D U-Net against 6 to 11 mm for the 3D models. Predicting each slice alone, after training on few slices without tumor, probably leaves isolated false positives far from the tumor. Dice barely sees a few stray voxels, while HD95, a near worst-case distance, is dominated by them. No connected-component post-processing is applied.
- Every pairwise difference is significant (paired Wilcoxon test on the per-case Dice of seed 0, p < 1e-13), including the small gain of Swin-UNETR over the 3D U-Net on the whole tumor (median 0.016 per case): small but consistent across cases. Details are in [`assets/seg_eval/significance.md`](assets/seg_eval/significance.md).

**Limits.** The split is by scan, not by patient: 118 patients have two scans (`BraTS-GLI-<patient>-<timepoint>`), and 24, 18 and 23 of the 125 validation cases of seeds 0, 1 and 2 have another scan of the same patient in training. On seed 0 these cases score higher, but the ranking is the same on the 101 others (per-case Dice WT / TC / ET, empty regions counted as 0):

| Model | 24 cases with the patient in training | 101 other cases |
|---|---|---|
| 2D U-Net | 0.827 / 0.770 / 0.783 | 0.807 / 0.719 / 0.689 |
| 3D U-Net | 0.919 / 0.901 / 0.854 | 0.904 / 0.869 / 0.783 |
| Swin-UNETR | 0.937 / 0.911 / 0.884 | 0.925 / 0.899 / 0.830 |

There is no separate test set either, and some settings, such as the learning rate of the 3D U-Net, were tuned on these validation cases. The learning rates also differ between models (1e-3, 3e-4 and 1e-4 for the 2D U-Net, the 3D U-Net and Swin-UNETR). A split by patient with a held-out test set is the next fix.

One validation case, each panel showing T1c, ground truth and prediction (enhancing tumor red, tumor core green, whole tumor blue):

| 2D U-Net | 3D U-Net | Swin-UNETR |
|---|---|---|
| ![](assets/seg_overlays/unet2d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/unet3d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/swin_unetr_seed0_BraTS-GLI-00140-000.png) |

## Multi-task learning

A shared EfficientNet-B0 encoder feeds a classification head (Kaggle) and a U-Net segmentation decoder (axial BraTS slices, at least 90% with tumor), trained jointly on `L = L_cls + α · L_seg`. With α = 0 the model is a classifier trained with exactly the same data pipeline and schedule. Varying α does not isolate the auxiliary loss, though: for α > 0 the BraTS slices also change the BatchNorm statistics that the classifier uses at test time. The two tasks use different patients: segmentation can only shape the features of the encoder. Test metrics, mean ± std over 3 seeds:

| α | Acc, all (%) | ECE, all | Acc, no copies (%) | ECE, no copies | Acc, no near copies (%) | ECE, no near copies |
|---|---:|---:|---:|---:|---:|---:|
| 0 (no segmentation) | 95.6 ± 0.3 | 0.054 ± 0.004 | 93.8 ± 0.5 | 0.046 ± 0.005 | 87.4 ± 0.9 | 0.041 ± 0.010 |
| 0.1 | 94.9 ± 1.3 | 0.038 ± 0.006 | 93.0 ± 2.1 | 0.039 ± 0.009 | 87.0 ± 2.9 | 0.061 ± 0.023 |
| 0.5 | 94.7 ± 1.0 | 0.045 ± 0.002 | 92.7 ± 1.4 | 0.041 ± 0.003 | 86.7 ± 1.7 | 0.055 ± 0.017 |
| 1.0 | 94.9 ± 0.6 | 0.045 ± 0.010 | 93.1 ± 0.8 | 0.046 ± 0.010 | 86.9 ± 1.2 | 0.049 ± 0.010 |

The same metrics on the three tumor classes and on the "no tumor" class alone:

| α | Tumor classes: ECE, all | ECE, no copies | ECE, no near copies | No tumor: accuracy (%) | ECE |
|---|---:|---:|---:|---:|---:|
| 0 (no segmentation) | 0.047 ± 0.005 | 0.045 ± 0.005 | 0.046 ± 0.010 | 99.8 | 0.076 ± 0.001 |
| 0.1 | 0.038 ± 0.007 | 0.039 ± 0.009 | 0.065 ± 0.024 | 99.8 | 0.040 ± 0.005 |
| 0.5 | 0.043 ± 0.001 | 0.041 ± 0.004 | 0.057 ± 0.017 | 99.2 | 0.055 ± 0.013 |
| 1.0 | 0.045 ± 0.014 | 0.047 ± 0.011 | 0.052 ± 0.008 | 99.4 | 0.068 ± 0.034 |

- On the full test set every α lowers the ECE, by 30% at α = 0.1. Most of this comes from the "no tumor" class: the models are right 99.2 to 99.8% of the time on it, the classifier trained with label smoothing is underconfident there, and the auxiliary task makes it less so.
- On the three tumor classes the gain at α = 0.1 (0.047 to 0.038) is within one standard deviation once the copies are removed (0.045 against 0.039). On the images without a near copy the ECE is higher for every α, but the spread between seeds is large.
- Mean accuracy is lower with the auxiliary task for every α, but within the spread between seeds. Per seed, the paired McNemar test finds a significant loss in 5 of 9 runs, all in seeds 0 and 2, and no significant gain; in seed 1, α = 0.1 and 0.5 are slightly more accurate than the baseline ([`assets/mtl_eval/test_summary.md`](assets/mtl_eval/test_summary.md)).
- With 3 seeds, the auxiliary task shows no reliable effect on the tumor classes. A fair test would need images with both labels from the same patients, or a test set split by patient. The figshare part of the Kaggle data (Cheng et al., 2015) has patient identifiers and tumor masks, so it could provide both.

## Reproducing the results

```bash
# Classification: 4 architectures x 3 seeds (CUDA GPU, about 6 to 10 GPU-hours on an RTX 3090 or 4090)
LOGGER=wandb bash scripts/run_cls_sweep.sh

# Per checkpoint: temperature scaling, reliability diagram and per-image test predictions
python -m scripts.eval_calibration experiment=cls_swin seed=0 tag=swin_seed0 \
    ckpt_path='<run_dir>/checkpoints/epoch\=29-step\=4200.ckpt'   # Hydra needs the = escaped
python -m scripts.eval_significance                                    # McNemar on seed 0, full test set
python -m scripts.eval_uncertainty experiment=cls_swin arch=swin n_mc=10   # deep ensemble and MC Dropout
python -m scripts.eval_explain experiment=cls_swin arch=swin            # saliency maps

# Segmentation: preprocess once, then 3 architectures x 3 seeds (about 6 GPU-hours)
python scripts/preprocess_brats.py --in data/brats2023_gli --out data/brats2023_gli_npy
python -m src.train -m experiment=seg_unet3d,seg_swin_unetr seed=0,1,2 \
    logger=csv_wandb data=brats_gli_npy data.batch_size=4 data.num_workers=16 \
    trainer.max_epochs=30 trainer.check_val_every_n_epoch=10
python -m src.train -m experiment=seg_baseline seed=0,1,2 \
    logger=csv_wandb trainer.max_epochs=30 trainer.check_val_every_n_epoch=10
python scripts/seg_results_table.py outputs/csv
python scripts/eval_seg.py <checkpoint> --seed 0                        # per-case Dice and overlays
python scripts/seg_significance.py                                      # paired Wilcoxon

# Multi-task: alpha in {0, 0.1, 0.5, 1} x 3 seeds (about 3 to 5 GPU-hours)
KAGGLE_BRAIN_ROOT=/path/to/kaggle python -m src.train -m experiment=mtl \
    model.alpha=0,0.1,0.5,1.0 seed=0,1,2 logger=csv_wandb \
    trainer.max_epochs=30 trainer.check_val_every_n_epoch=1
KAGGLE_BRAIN_ROOT=/path/to/kaggle python scripts/eval_mtl_test.py <checkpoint>
python scripts/mtl_test_summary.py

# Test duplicates, then every classification metric on the three test sets
python scripts/find_test_duplicates.py --root dataset
python scripts/dedup_summary.py > assets/dedup/summary.md
```

## Setup

```bash
git clone https://github.com/Enkodo01/brain_tumor_detection.git && cd brain_tumor_detection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[cls,seg,log,dev]"   # or only the extras you need: cls, seg, log, dev
pytest -q                             # synthetic data only, no download needed, CPU
```

A CPU smoke run, with the Kaggle data under `dataset/`: `python -m src.train experiment=cls_baseline trainer=ci`.

### Data

The imaging data is not redistributed here, apart from the few example slices in the figures.

- **Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)** (version 2, 7,200 images in 4 classes, by Masoud Nickparvar): extract it under `dataset/`, so that the folders are `dataset/Training/{glioma,meningioma,notumor,pituitary}/` and `dataset/Testing/...`.
- **BraTS-GLI 2023** (adult glioma, RSNA-ASNR-MICCAI BraTS 2023): register on Synapse to download it, and extract it under `data/brats2023_gli/<case_id>/`. Each case holds the four sequences (`*-t1n.nii.gz`, `*-t1c.nii.gz`, `*-t2w.nii.gz`, `*-t2f.nii.gz`) and the segmentation (`*-seg.nii.gz`). In the 2023 labels, the enhancing tumor is label 3 (it was 4 before).

Other locations can be given with `KAGGLE_BRAIN_ROOT` and `BRATS_ROOT`.

## Layout

```
configs/      Hydra configs: data, model, trainer, logger, experiment
src/
  train.py    Hydra entry point
  data/       Kaggle and BraTS datasets and data modules
  models/     baseline CNN, timm backbones, MONAI U-Nets, shared-encoder multi-task model
  lit/        Lightning modules for classification, segmentation and multi-task
  metrics/, calibration/, uncertainty/, explain/
scripts/      evaluation, tables and significance tests
tests/        unit tests on synthetic data
notebooks/    result tables and figures
assets/       results and figures shown here
```

Every run fixes its seed (`pl.seed_everything(seed, workers=True)`) and uses deterministic cuDNN; the resolved config and git commit are logged with each run. [`MODEL_CARD.md`](MODEL_CARD.md) describes the models and their limits.

## References

1. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
2. R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
3. S. Abnar, W. Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020. [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
4. A. Hatamizadeh et al. *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images.* BrainLes 2021. [arXiv:2201.01266](https://arxiv.org/abs/2201.01266)
5. U. Baid et al. *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* 2021. [arXiv:2107.02314](https://arxiv.org/abs/2107.02314)
6. J. Cheng et al. *Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition.* PLoS ONE, 2015. [doi:10.1371/journal.pone.0140381](https://doi.org/10.1371/journal.pone.0140381)

## License

MIT, see [LICENSE](LICENSE). The datasets have their own terms (Kaggle license, BraTS data use agreement).
