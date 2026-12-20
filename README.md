# Kitsune NIDS vs. Polymorphic WGAN — Evaluation Pipeline

Automated adversarial-ML evaluation harness for the Kitsune/KitNET Network
Intrusion Detection System. It calibrates a benign alert threshold, trains and
runs FGSM / PGD / DeepFool / WGAN-GP attacks in AfterImage feature space, and
reports evasion, distortion, latency, and detection metrics.

## Important result qualification

The **budgeted** WGAN (additive mode, ε·s box) is weak at the canonical ε = 2:
1.6% scanning (1.8% with best-of-10) and 0% flood ASR. At ε = 16 it reaches
27.32% / 0.92%; see the budget sweep below. Ten feedback-refinement steps raise scanning
to 3.8% and cut flood RMSE from 13.5 to 5.19, but aggregate perturbation grows
to 10.4–19.7 ε.

The **manifold** WGAN is unbudgeted and now learns the target step itself (no
post-hoc clamp). It reaches 99.9–100% evasion with lower RMSE than the naive
clamp (0.0779 vs 0.1136 scanning, 0.0475 vs 0.1092 flood) and closer
benign-neighbour distance (0.77/0.67 vs 0.91/0.87), while an untrained generator
scores 0%. The pipeline still reports the controls:

- `Envelope Clamp Only` — projection with no generator at all
- `WGAN-GP (Manifold, untrained)` — random weights, same forward
- `WGAN-GP (Manifold, trained)` — the learned attack
- `WGAN-GP (Box)` — bounded learned attack, single/best-of-k/refinement

See `docs/detailed/phase_6_detailed.md` for the analysis.

## Repository layout

```
configs/                 YAML configuration
data/raw/                PCAP, TSV dissection, labels (not committed)
data/processed/          memmapped features and model (not committed)
data/attack_samples/     generator/critic checkpoints + training metadata
scripts/                 extraction, training, sweep and attribution utilities
src/defender/            differentiable KitNET, threshold calibration
src/attacker/            FGSM, PGD, DeepFool, WGAN-GP generator/critic
src/pipeline/            evaluator and closed-loop feedback training
src/utils/               constraints, metrics, splits, seeding
tests/                   pytest suite
docs/overview/           executive phase summaries
docs/detailed/           full technical logs
reports/                 benchmark tables and JSON/CSV metrics
```

## Setup

Python 3.10+, CUDA 12.x, `tshark`, and the packages in the environment section of
`AGENTS.md`. Then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install cython scipy scikit-learn dpkt scapy pyyaml pytest black flake8
python -c "import torch; print(torch.cuda.is_available())"
```

The pure-Python AfterImage extractor is the default. Set
`KITSUNE_USE_CYTHON=1` to use the compiled `AfterImage_extrapolate` extension;
if it is missing it is built on import. It is parity-tested against the pure
extractor (`tests/test_extractor_parity.py`) and yields identical features.

## Data preparation

The repository does not commit the 60 MB capture, the 94 MB TSV, or the 305 MB
feature matrix. Follow `docs/detailed/phase_0_5_detailed.md` to extract
`mirai.pcap` and `mirai_labels.csv`, then:

```bash
python scripts/extract_and_train.py        # ~30 min, creates features + model
python src/defender/eval_threshold.py      # calibrates theta on a benign split
```

The extraction script writes `data/processed/mirai_features.npy` and
`data/processed/kitsune_mirai_model.pkl`.

`threshold_config.yaml` and generator `*.meta.json` are committed. The model
pickle and `.pt` checkpoints are not; regenerate them with the extraction and
training commands above (about 30 minutes plus training).

## Reproduce the benchmark

```bash
# Train both WGAN modes (writes checkpoints + .meta.json with the budget)
python run_pipeline.py --mode train_wgan --eps 2.0 --seed 42
python run_pipeline.py --mode train_wgan --eps 2.0 --seed 42 --manifold_shaping

# Full comparative suite over both attack regimes
python run_pipeline.py --mode evaluate_all --samples 1000 --attack_phase both --seed 42

# Individual sweeps
python run_pipeline.py --mode evaluate_clean --seed 42
python run_pipeline.py --mode fgsm_sweep --attack_phase flood --samples 1000 --seed 42
python run_pipeline.py --mode pgd_attack --attack_phase flood --samples 1000 --seed 42

# Budget sweep: one checkpoint per epsilon, then sweep both regimes
# (16 is the pilot point added because flood was still null at 8)
for eps in 1 2 4 8 16; do
  python run_pipeline.py --mode train_wgan --eps "$eps" --seed 42
done
python run_pipeline.py --mode eps_sweep --eps_values 1,2,4,8,16 \
    --attack_phase both --seed 42
python scripts/plot_eps_sweep.py
python scripts/strict_eps2_table.py    # strict L∞ <= 2 table, N = 5,000

# Per-feature attribution at the ε = 16 pilot (all outcome cells)
python scripts/feature_group_attribution.py --eps 16 --samples 5000 \
    --regimes scanning,flood --attack wgan --seed 42
```

The sweep writes `reports/eps_sweep_{scanning,flood}.csv` and figures under
`reports/figures/`; `reports/eps_sweep_summary.md` records the strict ε = 2
table and the per-budget results. Every budget point uses 5,000 packets.

`scripts/feature_group_attribution.py` re-runs one attack and writes
`reports/feature_attribution_{groups,features}.csv` plus
`reports/feature_attribution_summary.md`. It breaks realised displacement down
by AfterImage block, statistic, and decay window for the unselected sample and
for success/stall cells. The default ε = 16 run shows packet-rate channels
carry 89–94% of L1 displacement (99–99.8% of L2); flood stalls saturate the
long-window rate channels while scanning successes do not.

All evaluation runs are seeded. The `--eps` value used at training is stored in
`data/attack_samples/*.meta.json` and reused at evaluation, so the two cannot
drift apart silently.

## Evaluation protocol

- Benign packets after grace period 55,000 are split by parity: even indices
  calibrate θ, odd indices measure FPR out-of-sample. They never overlap.
- Attack packets are split by `(index - 121,621) % 3`: remainder 0 trains,
  remainder 1 is the published evaluation split, remainder 2 is reserved for
  checkpoint selection/test. No two partitions overlap.
- Training draws half its attacks from the early scanning window and half
  spread across the whole capture, so flood traffic is represented.
- The best generator epoch is selected by held-out ASR on the selection half
  of the `%3 == 2` partition; the reported ASR uses the untouched other half.
- The canonical benchmark table is `reports/evaluation_table.md`. ER is a
  per-regime extrapolation, so Phase A and Phase B values differ.

## Testing

```bash
pytest -q
flake8 src tests run_pipeline.py scripts
black --check src tests run_pipeline.py scripts
```

## Documentation

- `docs/implementation_plan.md` — milestone plan
- `docs/detailed/phase_0_detailed.md` … `phase_5_detailed.md` — per-phase logs
- `docs/detailed/phase_6_detailed.md` — review remediation log
- `docs/review_findings.md` — the first independent review
- `docs/final_review_findings.md` — round-2 review and remediation
- `docs/final_review_findings_v2.md` — round-3 review and remediation
