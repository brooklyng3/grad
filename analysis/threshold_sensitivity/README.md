# Threshold Sensitivity Analysis

Reproducible defender-only sensitivity analysis for thesis Section 4.4.

The analysis reuses the θ₀-trained WGAN checkpoints, attacks only the held-out
eval split once, and then filters the same attacked packets through a grid of
calibration-percentile thresholds. It answers what happens if the defender
tightens or relaxes the alert threshold while the attacker does not retrain.

## Reproduce

From the repository root:

```bash
.venv/bin/python analysis/threshold_sensitivity/threshold_sensitivity.py
```

Optional flags:

```bash
--output_dir analysis/threshold_sensitivity/outputs
--device cuda
--batch_size 256
--pgd_eps 2.0
--pgd_steps 50
--seed 42
```

Defaults use the repository's model, threshold config, feature matrix, labels,
and WGAN checkpoints. Outputs are written only under this folder.

## Protocol

- **Attack set:** eval split only, `(index - 121,621) % 3 == 1`.
  The split has 214,172 packets. The holdout third is excluded because it was
  used for checkpoint selection/test.
- **Clean baseline:** all 642,516 malicious packets, matching the canonical
  detector baseline.
- **Threshold grid:** benign calibration percentiles 99.9, 99.8, 99.5, 99.0,
  98.0, 95.0, 90.0. The 99.9 row is pinned to the stored θ₀ after a tolerance
  check, so cohort and metric partitions use one exact threshold.
- **Validation FPR:** strict `score > theta` on the disjoint benign validation
  half (33,310 packets).
- **WGAN:** one additive draw over every eval packet for ε = 16 (primary) and
  ε = 2 (secondary). No retraining and no per-threshold re-attack.
- **PGD control:** PGD-50 at ε = 2 on all 5,685 θ₉₀-detected scanning eval
  packets. The implementation runs a fixed 50 steps and has no θ₀ early stop.
- **Regimes:** scanning is attack-relative offset `< 20,000`; flood is
  `>= 20,000`.

## Metric definitions

Let:

- `B` be eval packets detected at baseline θ₀.
- `N_new(theta)` be eval packets with `theta < clean_rmse <= theta_0`.
- `D(theta) = B + N_new(theta)`.
- `success(theta)` mean adversarial RMSE `<= theta`.

Then:

```text
ASR_cond(theta)  = success(D(theta)) / |D(theta)|
ASR_fixed(theta) = success(B) / |B|
ASR_new(theta)   = success(N_new(theta)) / |N_new(theta)|
```

`ASR_fixed` holds the baseline-detected cohort fixed and evaluates it at each
θ. It isolates the threshold effect from changing cohort composition.
`ASR_new` is undefined at θ₀ because `N_new = 0`. The success counts satisfy
the weighted decomposition:

```text
ASR_cond = (|B| ASR_fixed + |N_new| ASR_new) / |D|
```

`ER_total` extrapolates the eval conditional ASR to the matching full attack
population. Regime rows use their regime's full population; pooled rows use
all 642,516 malicious packets. The extrapolation scope is written to each CSV.

## Key results

Baseline threshold behavior:

| Percentile | Target FPR | theta | Validation FP | Observed FPR | FP multiplier |
|---:|---:|---:|---:|---:|---:|
| 99.9 | 0.1% | 0.455985606 | 32/33,310 | 0.096% | 1.00x |
| 99.8 | 0.2% | 0.265815616 | 74/33,310 | 0.222% | 2.31x |
| 99.5 | 0.5% | 0.102905400 | 184/33,310 | 0.552% | 5.75x |
| 99.0 | 1.0% | 0.076054454 | 325/33,310 | 0.976% | 10.16x |
| 98.0 | 2.0% | 0.059432302 | 643/33,310 | 1.930% | 20.09x |
| 95.0 | 5.0% | 0.036015555 | 1,605/33,310 | 4.818% | 50.16x |
| 90.0 | 10.0% | 0.025706004 | 3,229/33,310 | 9.694% | 100.91x |

Clean attack baseline at θ₀: 566,393/642,516 detected (88.15%), 76,123
pre-evaded (11.85%).

Primary WGAN, ε = 16:

| Regime | Percentile | D | ASR_cond | ER_total |
|---|---:|---:|---:|---:|
| scanning | 99.9 | 5,462 | 25.17% | 38.60% |
| scanning | 99.8 | 5,468 | 13.81% | 29.16% |
| scanning | 99.5 | 5,495 | 0.00% | 17.43% |
| flood | 99.9 | 183,319 | 0.35% | 11.96% |
| flood | 99.8 | 183,336 | 0.19% | 11.81% |
| flood | 99.5 | 183,478 | 0.00% | 11.57% |
| pooled | 99.9 | 188,781 | 1.06% | 12.79% |
| pooled | 99.8 | 188,804 | 0.59% | 12.35% |
| pooled | 99.5 | 188,973 | 0.00% | 11.75% |

Secondary WGAN, ε = 2:

| Regime | Percentile | D | ASR_cond | ER_total |
|---|---:|---:|---:|---:|
| scanning | 99.9 | 5,462 | 0.31% | 18.20% |
| scanning | 99.8 | 5,468 | 0.13% | 17.92% |
| scanning | 99.5 | 5,495 | 0.00% | 17.43% |
| flood | 99.9 | 183,319 | 0.04% | 11.69% |
| flood | 99.8 | 183,336 | 0.01% | 11.65% |
| flood | 99.5 | 183,478 | 0.00% | 11.57% |
| pooled | 99.9 | 188,781 | 0.05% | 11.89% |
| pooled | 99.8 | 188,804 | 0.02% | 11.85% |
| pooled | 99.5 | 188,973 | 0.00% | 11.75% |

PGD-50 ε = 2 scanning control, all 5,685 θ₉₀-detected scanning eval packets:

| Percentile | D | ASR_cond | ER scanning |
|---|---:|---:|---:|
| 99.9 | 5,462 | 0.40% | 18.28% |
| 99.8 | 5,468 | 0.37% | 18.11% |
| 99.5 | 5,495 | 0.05% | 17.47% |
| 99.0 | 5,511 | 0.00% | 17.21% |

The WGAN scanning contribution is strongly threshold-sensitive: 25.17% at θ₀,
13.81% at the 99.8th percentile, and zero from 99.5 downward. Flood is already
near-null at θ₀.

Post-attack RMSE of baseline evaders vs validation benign:

| Source | n | Median | p90 | Max |
|---|---:|---:|---:|---:|
| Validation benign | 33,310 | 0.0098 | 0.0253 | 2.4404 |
| WGAN ε = 16, pooled | 2,008 | 0.2561 | 0.3795 | 0.4558 |
| WGAN ε = 2, pooled | 88 | 0.3182 | 0.4052 | 0.4546 |
| PGD-50 ε = 2, scanning | 22 | 0.2223 | 0.3719 | 0.4155 |

The evaders are below θ₀ but an order of magnitude above the benign median.
"Below threshold" is not the same as "benign-like". Evader quantiles are
conditional on `clean > theta_0` and `adv_rmse <= theta_0`, so their maximum
is truncated by θ₀; the benign row is not truncated.

## WGAN budget note

The additive generator perturbation is within its ε budget in normalized
space: max generator L∞ is 15.999916 at ε = 16 and 1.999926 at ε = 2.

The final post-domain displacement can be much larger because the AfterImage
source has a small number of signed covariance/PCC values outside their legal
domain. The domain projection corrects those features, producing a maximum
final post-domain L∞ of 664,359.75 for both runs. Both the generator budget and
the final displacement are recorded in `wgan_eps*.csv`; the assertion applies
to the generator budget.

## Outputs

| File | Contents |
|---|---|
| `threshold_grid.csv` | Calibration percentile, target FPR, θ′ |
| `benign_fpr.csv` | Validation FP, FPR, Wilson CI, multiplier, alerts/10k |
| `clean_attack.csv` | Clean detected/pre-evaded counts and TPR over all attacks |
| `cohorts_eval.csv` | `B`, `N_new`, `D` by threshold and regime |
| `wgan_eps16.csv` | Primary WGAN metrics with counts and Wilson CIs |
| `wgan_eps2.csv` | Secondary WGAN metrics |
| `pgd50_eps2.csv` | PGD control metrics, pool, seed, steps, no early stop |
| `rmse_quantiles.csv` | Evader vs validation benign RMSE quantiles |
| `summary.md` | Full generated tables and reading notes |
| `figures/fpr_vs_evasion.png` | FPR vs ASR_cond, ASR_fixed, and ER |
| `figures/fpr_vs_evasion.svg` | Vector version |

## Caveats

- The attacker is fixed at θ₀. Retraining per θ′ is a separate best-response
  experiment, not part of this run.
- `ER_total` is an extrapolation from eval conditional ASR to the matching
  attack population; it is not a re-attack of train or holdout packets.
- PGD is a secondary, non-adaptive gradient control on a scanning-only pool.
- The 99.9 threshold is the stored baseline θ₀. Lower rows trade a larger
  benign false-positive cost for more clean detections.
- No training checkpoint, split definition, or file outside this folder is
  modified by the analysis.
