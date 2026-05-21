# Legacy: original Keras baseline

This directory contains the original TensorFlow/Keras implementation that this repository started from. It is **preserved for historical reference and reproducibility of the baseline number** reported in the headline results table — it is **not maintained**.

## Original architecture

A 3-layer Sequential CNN (16 → 32 → 64 filters, ReLU, max-pool) on 128×128 RGB inputs, with built-in `RandomFlip / RandomRotation / RandomZoom` augmentation layers. Trained with Adam + `sparse_categorical_crossentropy` for 15 epochs on the Kaggle 4-class Brain Tumor MRI dataset.

Reported test accuracy: ~90%.

## Why this is kept

The new PyTorch project re-implements this architecture verbatim in `src/models/classification/baseline_cnn.py` so the same CNN appears as a baseline row in the headline results table. Keeping the original Keras source here lets a reader confirm the port is faithful.

## Running the original (not recommended)

```bash
pip install tensorflow matplotlib scikit-learn seaborn numpy
python legacy/train.py
python legacy/evaluate.py
python legacy/predict.py <image_path>
```

Note: the original scripts hardcode `dataset/Training` and `dataset/Testing` as working-directory-relative paths and use `from data_loader import ...` (not package-style imports). Run from the repo root.
