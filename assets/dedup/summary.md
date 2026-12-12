## Test sets

| Test set | Images | glioma | meningioma | notumor | pituitary |
|---|---:|---:|---:|---:|---:|
| all | 1600 | 400 | 400 | 400 | 400 |
| no copies | 1086 | 379 | 291 | 29 | 387 |
| no near copies | 512 | 204 | 162 | 18 | 128 |

## Classification models (3 seeds, mean ± std)

| Model | Acc all (%) | ECE all | Acc no copies (%) | ECE no copies | Acc no near copies (%) | ECE no near copies |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 91.7 ± 1.3 | 0.069 ± 0.013 | 89.5 ± 1.1 | 0.088 ± 0.011 | 79.7 ± 1.9 | 0.176 ± 0.017 |
| Baseline CNN, after temperature scaling |  | 0.062 ± 0.012 |  | 0.078 ± 0.011 |  | 0.163 ± 0.016 |
| EfficientNet-B0 | 95.4 ± 0.1 | 0.064 ± 0.003 | 93.5 ± 0.2 | 0.060 ± 0.006 | 86.8 ± 0.5 | 0.056 ± 0.018 |
| EfficientNet-B0, after temperature scaling |  | 0.035 ± 0.001 |  | 0.034 ± 0.001 |  | 0.066 ± 0.004 |
| ViT-Small/16 | 96.0 ± 0.2 | 0.048 ± 0.001 | 94.4 ± 0.3 | 0.041 ± 0.004 | 89.1 ± 0.7 | 0.032 ± 0.004 |
| ViT-Small/16, after temperature scaling |  | 0.023 ± 0.002 |  | 0.017 ± 0.004 |  | 0.062 ± 0.008 |
| Swin-Tiny | 96.2 ± 0.2 | 0.044 ± 0.002 | 94.8 ± 0.3 | 0.034 ± 0.004 | 89.9 ± 0.4 | 0.027 ± 0.005 |
| Swin-Tiny, after temperature scaling |  | 0.014 ± 0.002 |  | 0.010 ± 0.003 |  | 0.056 ± 0.004 |

## McNemar between classification models, per seed (exact mid-P, two-sided)

`b`: A right and B wrong, `c`: A wrong and B right.

| Test set | A | B | seed 0: b / c, p | seed 1: b / c, p | seed 2: b / c, p |
|---|---|---|---|---|---|
| all | Baseline CNN | EfficientNet-B0 | 7 / 43, 0.000 | 6 / 84, 0.000 | 4 / 67, 0.000 |
| all | EfficientNet-B0 | ViT-Small/16 | 7 / 17, 0.043 | 6 / 19, 0.009 | 15 / 18, 0.608 |
| all | EfficientNet-B0 | Swin-Tiny | 8 / 19, 0.036 | 1 / 17, 0.000 | 8 / 21, 0.016 |
| all | ViT-Small/16 | Swin-Tiny | 8 / 9, 0.815 | 6 / 9, 0.454 | 6 / 16, 0.035 |
| no copies | Baseline CNN | EfficientNet-B0 | 7 / 36, 0.000 | 5 / 60, 0.000 | 4 / 50, 0.000 |
| no copies | EfficientNet-B0 | ViT-Small/16 | 6 / 17, 0.023 | 6 / 19, 0.009 | 12 / 17, 0.362 |
| no copies | EfficientNet-B0 | Swin-Tiny | 7 / 19, 0.019 | 1 / 17, 0.000 | 7 / 20, 0.013 |
| no copies | ViT-Small/16 | Swin-Tiny | 8 / 9, 0.815 | 6 / 9, 0.454 | 6 / 14, 0.078 |

## Multi-task models, EfficientNet-B0 encoder (3 seeds, mean ± std)

| Model | Acc all (%) | ECE all | Acc no copies (%) | ECE no copies | Acc no near copies (%) | ECE no near copies |
|---|---:|---:|---:|---:|---:|---:|
| α = 0 (no segmentation) | 95.6 ± 0.3 | 0.054 ± 0.004 | 93.8 ± 0.5 | 0.046 ± 0.005 | 87.4 ± 0.9 | 0.041 ± 0.010 |
| α = 0.1 | 94.9 ± 1.3 | 0.038 ± 0.006 | 93.0 ± 2.1 | 0.039 ± 0.009 | 87.0 ± 2.9 | 0.061 ± 0.023 |
| α = 0.5 | 94.7 ± 1.0 | 0.045 ± 0.002 | 92.7 ± 1.4 | 0.041 ± 0.003 | 86.7 ± 1.7 | 0.055 ± 0.017 |
| α = 1.0 | 94.9 ± 0.6 | 0.045 ± 0.010 | 93.1 ± 0.8 | 0.046 ± 0.010 | 86.9 ± 1.2 | 0.049 ± 0.010 |

