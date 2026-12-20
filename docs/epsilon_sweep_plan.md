# Implementation Plan: Budget Sweep and Strict ε = 2 Comparison

Status: implemented and executed (2026-12-06). Results are in
`reports/eps_sweep_summary.md`; the ε = 16 pilot was added because flood was
still null at ε = 8.
Applies to: `run_pipeline.py`, `src/pipeline/feedback_loop.py`,
`src/attacker/perturbations.py`, `src/utils/metrics.py`, report generation.

---

## 1. Goal

Replace the single-budget presentation with two complementary views:

1. A **strict ε = 2.0 table** containing only attacks whose realised
   `L∞ ≤ 2.0`, reported with raw counts (`k / N`).
2. An **evasion-vs-budget analysis** over
   `ε ∈ {1.0, 2.0, 4.0, 8.0}` for scanning and flood, with

   - `ASR_cond` vs nominal ε for budgeted methods;
   - `ASR_cond` vs achieved mean `L∞` for all methods, including unbudgeted
     references.

The existing ε = 2 table remains the canonical snapshot; the sweep is an
additional analysis, not a replacement.

**Decisions accepted.** Four mixed-regime WGAN training runs (one per ε), and
sample size `N = 5,000` for the low-ASR sweep points at ε ∈ {1, 2} versus
`N = 1,000` at ε ∈ {4, 8}.

**Execution note.** The ε = 16 pilot was run because flood remained 0% through
ε = 8. The final run uses `N = 5,000` at every budget, including the unbudgeted
references, and replaces the untrained-WGAN control with bounded DeepFool. At 16 the additive WGAN reaches
0.92% on flood (1.02% best-of-10) and 27.32% on scanning (28.54% best-of-10);
see `reports/eps_sweep_summary.md`. A follow-up
`scripts/feature_group_attribution.py` pass decomposes the ε = 16 displacement
by AfterImage block/statistic/window for the unselected, success, and stall
cells; see `reports/feature_attribution_summary.md`.

---

## 2. Design decisions

### 2.1 Strict ε = 2 table

Rows (only methods that respect the budget):

| Method | Notes |
|---|---|
| FGSM, ε = 2.0 | Add this row; do not show only 0.05/0.25 |
| PGD-50 box, ε = 2.0 | Step size must be budget-aware (§2.4) |
| DeepFool bounded, ε ≤ 2.0 | Do not drop it |
| WGAN additive, 1 draw | Uses ε from checkpoint metadata |
| WGAN additive, best-of-10 | Each draw within ε; report draws/pkt |

Move to the achieved-L∞ view, not the strict table:

- WGAN 10-step refine (aggregate L∞ ≈ 10.4 scanning / 19.7 flood),
- envelope clamp only (unbudgeted),
- PGD manifold and trained manifold (unbudgeted).

Every row reports `k / N` and a Wilson 95% interval. The strict table uses the
canonical `N = 1,000` so it remains directly comparable with the existing
ε = 2 table. The sweep (§2.2) uses the larger sample sizes below.

### 2.2 Sweep grid

`ε ∈ {1.0, 2.0, 4.0, 8.0}`; skip 0.5. If flood is still 0% at 8.0, add a
single 16.0 pilot point before finalising the flood panel.

Sample size per sweep point (final execution):

- `N = 5,000` at every ε, applied uniformly to every method and to the
  unbudgeted references. The original draft used 1,000 packets at ε ≥ 4; the
  final run dropped that split so all rows share one sample.

### 2.3 WGAN training design

Primary: **one mixed-regime generator per ε = 4 training runs**, preserving the
current protocol (early + spread malicious pool) and allowing both regimes to
be evaluated with the same model. This is the accepted design.

Deferred: regime-specific generators (8 runs), filtering training pools and
selection/test holdout by regime. Not part of this pass.

Checkpoint naming must include ε (and regime if applicable), otherwise runs
overwrite each other:

```
data/attack_samples/
  wgan_generator_eps1.0.pt
  wgan_generator_eps1.0.meta.json
  ...
  wgan_generator.pt              # keep the canonical ε = 2 file
```

For regime-specific mode: `wgan_generator_scanning_eps4.0.pt`, etc.

### 2.4 PGD step sizing

Current PGD: 50 steps × 0.1 = 5.0 maximum movement. At ε = 8 it cannot reach
the budget. Use `step_size = ε / 10` (50 steps) for the sweep, and record the
value used. FGSM is evaluated as-is at each ε; non-monotonic behaviour at large
ε is expected and should be reported, not corrected.

### 2.5 Controls

| Control | ε points | Cost |
|---|---|---|
| Untrained WGAN (random weights) | all four | free (no training) |
| Envelope clamp only | unbudgeted | free |
| Unbudgeted manifold ceiling | one point | existing checkpoint |

The untrained control must be evaluated at every ε because random-output
magnitude scales with ε and could evade by chance at 8.0.

### 2.6 Uncertainty

Add a Wilson score interval helper and report it alongside percentages.
Examples: `0/1000` → upper bound ≈ 0.38%; `16/1000` → 1.6% [1.0–2.6%].

---

## 3. Experiment matrix

| Method | ε = 1 | ε = 2 | ε = 4 | ε = 8 | Unbudgeted |
|---|---|---|---|---|---|
| **Sample size N** | **5,000** | **5,000** | **5,000** | **5,000** | 5,000 |
| FGSM | × | × | × | × | — |
| PGD-50 box | × | × | × | × | — |
| WGAN 1 draw | trained | trained | trained | trained | — |
| WGAN best-of-10 | × | × | × | × | — |
| Untrained WGAN | × | × | × | × | — |
| WGAN refine (10) | — | — | — | — | × (aggregate point) |
| Clamp only | — | — | — | — | × |
| PGD manifold | — | — | — | — | × |
| Manifold trained | — | — | — | — | × |

Each cell is evaluated on 5,000 detected packets from the `%3 == 1` eval split,
per regime (scanning and flood), seed 42; the final execution dropped the
original 1,000-packet points at ε ≥ 4 so every row shares one sample. Optional
robustness pass: seeds 43–44 for the low-ASR additive rows.

---

## 4. Code changes

### 4.1 `src/utils/metrics.py`

- `wilson_interval(successes: int, total: int, z: float = 1.96)` for ASR counts.
- Helper to format `k / N` plus interval for report tables.

### 4.2 `src/attacker/perturbations.py`

- No algorithmic change required; pass a per-ε `step_size` from the caller.
- Confirm `pgd_attack` exposes `step_size`; add it to the CLI plumbing if not.

### 4.3 `src/pipeline/feedback_loop.py`

- Expose `holdout_size` (currently fixed at 1,000) as a constructor/CLI value.
- Add checkpoint naming that includes ε (and optional regime tag).
- Optional: regime-filtered training pool and holdout for the 8-run variant.

### 4.4 `run_pipeline.py`

- `train_wgan`: accept a checkpoint suffix / derive it from `--eps`; persist it
  in `.meta.json`.
- Add a sweep mode, e.g. `--mode eps_sweep --eps_values 1,2,4,8`, that:
  1. loads model/features/threshold once,
  2. for each ε and regime selects the per-point sample size from §2.2
     (5,000 at ε ≤ 2, 1,000 at ε ≥ 4) from detected eval-split packets,
  3. evaluates FGSM, PGD (with ε-aware steps), WGAN single / best-of-10,
     untrained WGAN,
  4. writes per-regime CSVs with counts, intervals, ASR, ER, RMSE, L∞, L2,
     kNN, draws, latency.
- Keep `evaluate_all` unchanged so the canonical ε = 2 table still regenerates.

### 4.5 Plot script (new)

`scripts/plot_eps_sweep.py` reads the two CSVs and produces, per regime:

1. `ASR_cond` vs nominal ε — FGSM, PGD-50, WGAN 1-draw, untrained WGAN.
2. `ASR_cond` vs achieved mean L∞ — all points, including best-of-10, refine,
   clamp, manifold; manifold/clamp as horizontal references.

Outputs: PNG + SVG under `reports/figures/`.

---

## 5. Outputs and documentation

New files:

```
reports/eps_sweep_scanning.csv
reports/eps_sweep_flood.csv
reports/eps_sweep_summary.md          # strict ε=2 table + sweep tables
reports/figures/asr_vs_eps_scanning.png / .svg
reports/figures/asr_vs_eps_flood.png / .svg
reports/figures/asr_vs_linf_scanning.png / .svg
reports/figures/asr_vs_linf_flood.png / .svg
reports/feature_attribution_groups.csv
reports/feature_attribution_features.csv
reports/feature_attribution_summary.md
scripts/feature_group_attribution.py
```

Docs to update:

- `docs/detailed/phase_5_detailed.md` / `phase_6_detailed.md`: add a
  “Budget sweep” subsection and refer to `eps_sweep_summary.md`.
- `docs/overview/phase_6_overview.md`: one paragraph on the sweep and its
  conclusion.
- `README.md`: commands for reproducing the sweep.
- Note in `reports/evaluation_table.md`: it is the ε = 2 snapshot; the sweep is
  separate.

---

## 6. Execution order

1. Implement metrics helper + tests.
2. Add checkpoint naming by ε; run one ε = 2 training and confirm existing
   results are unchanged.
3. Add `eps_sweep` mode and CSV export; verify against the current ε = 2 rows
   (FGSM 0%, PGD 2.30%, WGAN 1.60%/1.80% scanning; 0% flood) within counts.
4. Train the four WGAN checkpoints (ε = 1, 2, 4, 8).
5. Run sweeps for both regimes, both seeds if budget allows.
6. Generate plots and `eps_sweep_summary.md`.
7. Update phase docs/README.
8. Run `pytest -q`, `flake8`, `black --check`.

Estimated compute: four WGAN trainings at 10 epochs each (short), plus
evaluation of 4 ε × 2 regimes × ~6 methods at 5,000 packets per point,
including the unbudgeted references; dominated by training. Gradient sweeps
are negligible.

---

## 7. Acceptance criteria

- Strict table contains only methods with realised `L∞ ≤ 2.0`, counts and
  intervals, and includes FGSM at ε = 2 and DeepFool.
- Sweep uses `N = 5,000` at every ε and for the unbudgeted references, as
  recorded in each CSV row.
- PGD at each ε actually uses the budget (`step_size = ε / 10`).
- Each WGAN checkpoint is keyed to its ε; no overwrite; metadata records ε.
- Bounded DeepFool replaces the untrained control at every ε.
- Four plots exist and are consistent with the CSVs.
- Existing ε = 2 canonical rows reproduce within sampling noise.
- `pytest -q` (47 tests), `flake8`, `black --check` pass.

---

## 8. Risks and open decisions

- **Training cost / fairness:** separate generators per ε are the fair design;
  inference-time scaling of a single ε = 2 generator is cheaper but confounds
  budget and training. Four mixed-regime runs are accepted.
- **4 vs 8 runs (resolved):** mixed-regime (4) preserves comparability; the
  regime-specific (8-run) variant is deferred.
- **Flood saturation:** ε = 8 may still be 0% for additive attacks. Keep the
  manifold reference visible so the reader sees the gap; add 16.0 only as a
  pilot.
- **Low-ASR noise (resolved):** counts and Wilson intervals are mandatory;
  `N = 5,000` at ε ≤ 2 limits resolution to 0.02% there.
- **Scope:** this is an additional analysis; the ε = 2 table and headline
  results remain valid even if the sweep is abbreviated to FGSM/PGD only.
