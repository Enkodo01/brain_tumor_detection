# Brain tumor MRI: classification, segmentation and a multi-task study

[![ci](https://github.com/Enkodo01/brain_tumor_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Enkodo01/brain_tumor_detection/actions/workflows/ci.yml)

Brain MRI classification, segmentation and multi-task learning, each with 3 seeds and paired significance tests. The main findings:

- **A third of the Kaggle test set is copied from its training set.** The popular Kaggle Brain Tumor MRI set has no patient identifiers, and 514 of its 1,600 test images are copies of training images (re-encoded, resized or with another contrast), many more being neighbouring slices of the same scans. On images without a close match in training, the classifiers lose 6 to 12 points of accuracy ([details](#duplicates-in-the-kaggle-test-set)).
- **The leak can create a result.** An auxiliary tumor segmentation head (trained on BraTS) seems to make the classifier better calibrated: the expected calibration error (ECE) drops from 0.054 to 0.038 on the full test set. Without the copied images the gap is within the noise between seeds (0.046 against 0.039), and without the neighbouring slices it reverses (0.041 against 0.061), while accuracy drops by 0.7 to 0.9 points ([details](#multi-task-learning)).
- **Temperature scaling does not transfer to new scans.** Fitted on a validation split that shares the duplicates, it divides the ECE of the pretrained models by 1.8 to 3 on the full test set, but raises it, up to twice, on the images without a near copy.
- **Volumetric context matters for segmentation.** On BraTS-GLI 2023, Swin-UNETR reaches a mean Dice of 0.894 against 0.858 for a 3D U-Net and 0.775 for a 2D U-Net, whose 95th percentile Hausdorff distance is 5 to 12 times larger.

The repository contains three studies in PyTorch Lightning with Hydra configs, each with 3 seeds:

1. **Classification** of MRI slices into glioma, meningioma, no tumor and pituitary tumor (Kaggle Brain Tumor MRI): a small CNN trained from scratch against three ImageNet-pretrained backbones, with calibration, uncertainty and saliency maps.
2. **Segmentation** of the three nested tumor regions of BraTS-GLI 2023 (whole tumor, tumor core, enhancing tumor) with a 2D U-Net, a 3D U-Net and Swin-UNETR.
3. **Multi-task learning**: a shared EfficientNet-B0 encoder trained on both tasks.

These are research experiments on public datasets, not clinical tools.

## Duplicates in the Kaggle test set

The Kaggle set has no patient identifiers. Many images of its `Testing` folder are re-encoded copies of `Training` images, or neighbouring slices of the same scan. [`scripts/find_test_duplicates.py`](scripts/find_test_duplicates.py) matches each test image to its nearest training image (correlation between 64×64 grayscale versions):

<img src="assets/dedup/pairs.png" width="360" alt="Four test images next to their nearest training image, at correlations 1.0, 0.98, 0.95 and 0.92: the same slice re-encoded, the same slice with another contrast, and two neighbouring slices of the same scan">

Above 0.97 the pair is the same slice; between 0.90 and 0.97 it is mostly a neighbouring slice. The results below are given on three test sets:

| Test set | Images | glioma | meningioma | no tumor | pituitary |
|---|---:|---:|---:|---:|---:|
| all | 1600 | 400 | 400 | 400 | 400 |
| no copies (correlation < 0.97) | 1086 | 379 | 291 | 29 | 387 |
| no near copies (correlation < 0.90) | 512 | 204 | 162 | 18 | 128 |

Almost all "no tumor" test images are copies, so the smaller test sets are mostly made of the three tumor classes. The `Training` folder itself contains 171 exact copies of its own images, so the validation split, drawn from it, is also optimistic.

## Classification

Each backbone is trained 3 times for 30 epochs. The pretrained ones (EfficientNet-B0, ViT-Small/16, Swin-Tiny) are fine-tuned at 224 px with label smoothing 0.1; the baseline CNN (3 conv layers) is trained from scratch at 128 px without label smoothing. Test metrics, mean ± std over the 3 seeds:

| Model | Acc, all (%) | Acc, no copies (%) | Acc, no near copies (%) | ECE, all | ECE, no near copies |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 91.7 ± 1.3 | 89.5 ± 1.1 | 79.7 ± 1.9 | 0.069 | 0.176 |
| EfficientNet-B0 | 95.4 ± 0.1 | 93.5 ± 0.2 | 86.8 ± 0.5 | 0.064 | 0.056 |
| ViT-Small/16 | 96.0 ± 0.2 | 94.4 ± 0.3 | 89.1 ± 0.7 | 0.048 | 0.032 |
| **Swin-Tiny** | **96.2 ± 0.2** | **94.8 ± 0.3** | **89.9 ± 0.4** | **0.044** | **0.027** |

- The duplicates inflate every accuracy. On images with no close match in training, the pretrained models lose 6 to 9 points and the baseline 12.
- The ranking does not change. Pretraining is worth 4 to 10 points, depending on the model and the test set. Swin-Tiny beats EfficientNet-B0 in all 3 seeds (paired McNemar test, p < 0.02 on the test set without copies); ViT-Small beats it in 2 seeds of 3; Swin-Tiny and ViT-Small are tied (p from 0.08 to 0.82).
- F1 and AUROC on the full test set (computed during training, hence Swin-Tiny at 96.3), and the per-seed points, are in [`assets/cls_headline_table.md`](assets/cls_headline_table.md) and [`assets/cls_per_seed_scatter.png`](assets/cls_per_seed_scatter.png). All the tables of this section come from [`assets/dedup/summary.md`](assets/dedup/summary.md).

### Calibration and temperature scaling

Temperature scaling (Guo et al., 2017) divides the logits by one scalar T fitted on the validation split. It does not change the predicted class.

| Model | Mean T | ECE, all | ECE after scaling, all | ECE, no near copies | ECE after scaling, no near copies |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 1.45 | 0.069 | 0.062 | 0.176 | 0.163 |
| EfficientNet-B0 | 0.84 | 0.064 | 0.035 | 0.056 | 0.066 |
| ViT-Small/16 | 0.86 | 0.048 | 0.023 | 0.032 | 0.062 |
| Swin-Tiny | 0.86 | 0.044 | 0.014 | 0.027 | 0.056 |

- The fitted temperature goes in opposite directions. The baseline, trained on one-hot targets, is overconfident (T > 1); the pretrained models, trained with label smoothing, are underconfident (T < 1) and scaling sharpens them.
- On the full test set, scaling divides the ECE of the pretrained models by 1.8 to 3. On the images without a near copy it makes them worse: the temperature is fitted on a validation split that shares the duplicates of `Training`, where the models are more accurate than on new scans, so the sharpened models become overconfident there.
- Reliability diagrams for every model and seed are in [`assets/calibration/`](assets/calibration/).

### Uncertainty

A deep ensemble of the 3 seeds, and MC Dropout with 10 stochastic passes on seed 0 (the baseline has no dropout). Means over the full test set of the predictive entropy H (total uncertainty) and of the mutual information MI between members (the part due to the model):

| Model | Ensemble acc | Ensemble H | Ensemble MI | MC Dropout H | MC Dropout MI |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.929 | 0.083 | **0.047** | | |
| EfficientNet-B0 | 0.956 | 0.378 | 0.006 | 0.375 | 0.002 |
| ViT-Small/16 | 0.960 | 0.351 | 0.009 | 0.367 | 0.008 |
| Swin-Tiny | **0.963** | 0.348 | 0.008 | 0.368 | 0.008 |

The baseline has a low entropy but the highest mutual information: each seed is confident, and the seeds disagree. The pretrained models show the opposite pattern, a high entropy that comes from label smoothing and seeds that agree. Ensembling adds 1.2 points of accuracy to the baseline and almost nothing to Swin-Tiny (96.3 against 96.2 for one model on average).

### Saliency maps

Grad-CAM for the CNNs and Swin-Tiny, attention rollout (Abnar and Zuidema, 2020) for ViT, on five test images per class:

| Baseline CNN | EfficientNet-B0 |
|---|---|
| ![](assets/qual/baseline.png) | ![](assets/qual/effnet.png) |
| **ViT-Small/16 (attention rollout)** | **Swin-Tiny** |
| ![](assets/qual/vit.png) | ![](assets/qual/swin.png) |

The baseline often looks at the edge of the image for glioma, which suggests it uses texture rather than the tumor. The pretrained models spread their attention over the brain. The Swin-Tiny maps are blurry because the hook is on the last stage, where the features are already pooled.

## Segmentation

BraTS-GLI 2023: 1,251 adult glioma cases with 4 MRI sequences each. The three models share the preprocessing (crop to the brain, per-channel z-score), a seeded split of 125 validation cases and a Dice + cross-entropy loss, and are trained 3 times for 30 epochs. The 2D U-Net predicts slice by slice and its slices are stacked back into a volume, so all models are scored in 3D. Dice and 95th percentile Hausdorff distance (HD95, mm) on the validation cases:

| Model | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT | HD95 TC | HD95 ET |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D U-Net | 0.830 ± 0.014 | 0.761 ± 0.029 | 0.735 ± 0.042 | 0.775 ± 0.025 | 61.1 | 71.0 | 65.3 |
| 3D U-Net | 0.905 ± 0.005 | 0.862 ± 0.009 | 0.807 ± 0.026 | 0.858 ± 0.012 | 11.5 | 9.7 | 8.5 |
| **Swin-UNETR** | **0.919 ± 0.008** | **0.892 ± 0.010** | **0.870 ± 0.002** | **0.894 ± 0.004** | **8.7** | **6.8** | **5.5** |

- Dice improves from 2D to 3D to Swin-UNETR, and the gap grows on the hardest region, the enhancing tumor (0.735, 0.807, 0.870).
- The largest difference is in HD95: about 65 mm for the 2D U-Net against 6 to 11 mm for the 3D models. Predicting each slice alone leaves isolated false positives far from the tumor. Dice barely sees a few stray voxels, while HD95, a near worst-case distance, is dominated by them. No connected-component post-processing is applied.
- Every pairwise difference is significant (paired Wilcoxon test on the per-case Dice of seed 0, p < 1e-13), including the small 0.016 Dice gain of Swin-UNETR over the 3D U-Net on the whole tumor: small but consistent across cases. Details are in [`assets/seg_eval/significance.md`](assets/seg_eval/significance.md).

One validation case, each panel showing T1c, ground truth and prediction (enhancing tumor red, tumor core green, whole tumor blue):

| 2D U-Net | 3D U-Net | Swin-UNETR |
|---|---|---|
| ![](assets/seg_overlays/unet2d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/unet3d_seed0_BraTS-GLI-00140-000.png) | ![](assets/seg_overlays/swin_unetr_seed0_BraTS-GLI-00140-000.png) |

## Multi-task learning

A shared EfficientNet-B0 encoder feeds a classification head (Kaggle) and a U-Net segmentation decoder (axial BraTS slices with tumor), trained jointly on `L = L_cls + α · L_seg`. With α = 0 the model is a classifier trained with exactly the same data pipeline and schedule, so varying α isolates the effect of the auxiliary task. The two tasks use different patients: segmentation can only shape the features of the encoder. Test metrics, mean ± std over 3 seeds:

| α | Acc, all (%) | ECE, all | Acc, no copies (%) | ECE, no copies | Acc, no near copies (%) | ECE, no near copies |
|---|---:|---:|---:|---:|---:|---:|
| 0 (no segmentation) | 95.6 ± 0.3 | 0.054 ± 0.004 | 93.8 ± 0.5 | 0.046 ± 0.005 | 87.4 ± 0.9 | 0.041 ± 0.010 |
| 0.1 | 94.9 ± 1.3 | 0.038 ± 0.006 | 93.0 ± 2.1 | 0.039 ± 0.009 | 87.0 ± 2.9 | 0.061 ± 0.023 |
| 0.5 | 94.7 ± 1.0 | 0.045 ± 0.002 | 92.7 ± 1.4 | 0.041 ± 0.003 | 86.7 ± 1.7 | 0.055 ± 0.017 |
| 1.0 | 94.9 ± 0.6 | 0.045 ± 0.010 | 93.1 ± 0.8 | 0.046 ± 0.010 | 86.9 ± 1.2 | 0.049 ± 0.010 |

- On the full test set, every α lowers the ECE, by 30% at α = 0.1. Most of this gain comes from the copied test images: without them the differences are within one standard deviation, and on the images without a near copy calibration is worse for every α, with a large spread between seeds.
- Accuracy is lower with the auxiliary task for every α. Per seed, the paired McNemar test finds a significant loss in 5 of 9 runs and no significant gain ([`assets/mtl_eval/test_summary.md`](assets/mtl_eval/test_summary.md)).
- The experiment therefore gives no evidence that segmenting BraTS tumors helps the Kaggle classifier. A fair test would need images with both labels from the same patients, or a test set split by patient.

## Reproducing the results

```bash
# Classification: 4 architectures x 3 seeds (CUDA GPU, about 6 to 10 GPU-hours on an RTX 3090 or 4090)
LOGGER=wandb bash scripts/run_cls_sweep.sh

# Per checkpoint: temperature scaling, reliability diagram and per-image test predictions
python -m scripts.eval_calibration experiment=cls_swin seed=0 tag=swin_seed0 ckpt_path=<checkpoint>
python -m scripts.eval_significance                                    # McNemar on seed 0, full test set
python -m scripts.eval_uncertainty experiment=cls_swin arch=swin        # deep ensemble and MC Dropout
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

A CPU smoke run: `python -m src.train experiment=cls_baseline trainer=ci`.

### Data

The imaging data is not redistributed here.

- **Kaggle Brain Tumor MRI (4 classes)**: extract it under `dataset/`, so that the folders are `dataset/Training/{glioma,meningioma,notumor,pituitary}/` and `dataset/Testing/...`.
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

## License

MIT, see [LICENSE](LICENSE). The datasets have their own terms (Kaggle license, BraTS data use agreement).
