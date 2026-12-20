# Strict L-infinity <= 2.0 comparison

Detected evaluation-split packets, N = 5,000 per regime. FGSM eps = 2; PGD-50 step = 0.2; DeepFool bounded at 2; WGAN checkpoint eps = 2.
Every row asserts per-sample max L-infinity within the budget.

## Scanning

| Method | Evaded | ASR_cond (95% CI) | ER_total | Mean L∞ | Max L∞ |
|---|---:|---|---:|---:|---:|
| FGSM | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 2.0000 | 2.0000 |
| PGD-50 box | 22/5000 | 0.44% [0.29–0.67%] | 12.24% | 2.0000 | 2.0000 |
| DeepFool bounded | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 1.9874 | 2.0000 |
| WGAN 1 draw | 16/5000 | 0.32% [0.20–0.52%] | 12.13% | 1.9990 | 1.9999 |
| WGAN best-of-10 | 19/5000 | 0.38% [0.24–0.59%] | 12.18% | 1.9992 | 1.9999 |

## Flood

| Method | Evaded | ASR_cond (95% CI) | ER_total | Mean L∞ | Max L∞ |
|---|---:|---|---:|---:|---:|
| FGSM | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 2.0000 | 2.0000 |
| PGD-50 box | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 2.0000 | 2.0000 |
| DeepFool bounded | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 1.9986 | 2.0000 |
| WGAN 1 draw | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 1.9998 | 1.9999 |
| WGAN best-of-10 | 0/5000 | 0.00% [0.00–0.08%] | 11.85% | 1.9998 | 1.9999 |

