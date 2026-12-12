# Model card: brain tumor MRI classification, segmentation and multi-task models

The models of this repository are research experiments. None is clinically validated.

## Models

| Family | Task | Models | Data |
|---|---|---|---|
| Classification | 4 classes (glioma, meningioma, no tumor, pituitary) | baseline CNN, EfficientNet-B0, ViT-Small/16, Swin-Tiny | Kaggle Brain Tumor MRI |
| Segmentation | 3 nested regions (whole tumor, tumor core, enhancing tumor) | 2D U-Net, 3D U-Net, Swin-UNETR (MONAI) | BraTS-GLI 2023 |
| Multi-task | classification with an auxiliary segmentation head | EfficientNet-B0 encoder, classification head, U-Net decoder | Kaggle and BraTS-GLI 2023 |

## Intended use

- In scope: research and teaching on architectures, calibration, uncertainty and multi-task learning for brain MRI.
- Out of scope: any clinical, diagnostic or triage decision. The models have no regulatory clearance, were trained on public research datasets with their own population biases, and were only evaluated on splits of those same datasets.

## Training data

- **Kaggle Brain Tumor MRI**: 2D slices in four classes, with `Training` (5,600 images) and `Testing` (1,600) folders and no patient identifiers. `Training` contains 171 exact copies of its own images, and about a third of `Testing` are copies of `Training` images (see below). Images are resized to 224 px and normalized with ImageNet statistics; the baseline CNN uses 128 px.
- **BraTS-GLI 2023**: 1,251 adult glioma volumes with 4 sequences (t1n, t1c, t2w, t2f) and expert labels {0, 1, 2, 3}, cropped to the brain and z-scored per channel. The 2D models and the multi-task model train on axial slices; metrics are computed on full volumes.
- The data is not redistributed here (Kaggle license, BraTS data use agreement).

## Results

Mean ± std over 3 seeds.

- **Classification**: Swin-Tiny reaches 96.2% accuracy on the full test set, 94.8% without the test images copied from `Training` and 89.9% without the neighbouring slices of training scans. The ranking (pretrained models above the baseline, Swin-Tiny and ViT-Small tied, both above EfficientNet-B0) holds on every test set. Temperature scaling lowers the ECE on the full test set but raises it on the images without a near copy.
- **Segmentation** (validation cases): mean Dice 0.894 for Swin-UNETR, 0.858 for the 3D U-Net and 0.775 for the 2D U-Net; all pairwise differences are significant (paired Wilcoxon, p < 1e-13). The 2D U-Net has a much larger HD95 (about 65 mm against 6 to 11 mm), due to isolated false positives on slices far from the tumor.
- **Multi-task**: the auxiliary segmentation loss lowers the ECE on the full test set (0.054 to 0.038 at α = 0.1) but not without the copied images, and it lowers accuracy by 0.7 to 0.9 points. There is no evidence that it helps the classifier.

## Limitations

- **Leakage in the Kaggle split**: test accuracies on the full test set are inflated by copies of training images, and calibration measured there does not transfer to new scans. The tables of the README report all classification metrics with and without these images.
- **No patient-level split** is possible on the Kaggle data, and the two tasks of the multi-task model come from different patients.
- **Unknown biases**: both datasets are public research sets with unknown scanner, demographic and acquisition biases. There is no external validation and no fairness audit.

## Reproducibility

Hydra configs, 3 seeds per setting, pinned dependencies in `requirements.lock.txt`, deterministic cuDNN, and the commands of the [README](README.md). Significance tests: McNemar for classification, paired Wilcoxon for segmentation.
