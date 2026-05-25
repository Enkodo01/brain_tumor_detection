# Pairwise McNemar significance (test set, seed=0)

Exact mid-P, two-sided. `b` = A correct & B wrong, `c` = A wrong & B correct.
Test set has 1600 samples; the columns `b` and `c` are the only discordant pairs.

| Model A | Model B | acc(A) | acc(B) | b | c | chi2 | p |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | effnet | 0.931 | 0.953 | 7 | 43 | 24.50 | **0.0000** |
| baseline | vit | 0.931 | 0.959 | 7 | 53 | 33.75 | **0.0000** |
| baseline | swin | 0.931 | 0.960 | 9 | 56 | 32.55 | **0.0000** |
| effnet | vit | 0.953 | 0.959 | 7 | 17 | 3.38 | **0.0433** |
| effnet | swin | 0.953 | 0.960 | 8 | 19 | 3.70 | **0.0357** |
| vit | swin | 0.959 | 0.960 | 8 | 9 | 0.00 | 0.8145 |
