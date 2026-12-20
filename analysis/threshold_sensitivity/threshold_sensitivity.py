#!/usr/bin/env python3
"""Threshold sensitivity analysis for the Kitsune NIDS thesis.

This script is deliberately self-contained under
``analysis/threshold_sensitivity``.  It changes no training checkpoints, no
split definitions, and no files outside its own ``outputs`` directory.

Protocol
--------
* Attack set: eval split only, ``(index - 121621) % 3 == 1`` (214,172 packets).
* Clean baseline: all 642,516 malicious packets, matching the canonical
  detector baseline.
* Threshold grid: benign calibration percentiles 99.9, 99.8, 99.5, 99.0,
  98.0, 95.0, 90.0.  The 99.9 row must reproduce the stored theta.
* Validation FPR: strict ``score > theta`` on the disjoint benign validation
  half (33,310 packets).
* Attack: one additive WGAN draw over every eval packet for epsilon = 16
  (primary) and epsilon = 2 (secondary).  The same attacked tensor is filtered
  by clean RMSE at every theta.
* PGD control: PGD-50 at epsilon = 2 on all theta_90-detected scanning eval
  packets (5,685).  The implementation runs a fixed 50 steps and has no
  theta-0 early stopping.
* Regimes: scanning is attack-relative offset < 20,000; flood is
  offset >= 20,000.

Metric definitions
------------------
Let ``B`` be eval packets detected at baseline theta_0, ``N_new(theta)`` be
eval packets with ``theta < clean <= theta_0``, and ``D = B union N_new``.
Let ``success(theta)`` mean adversarial RMSE <= theta.

* ``ASR_cond(theta) = success(D) / |D|``
* ``ASR_fixed(theta) = success(theta, B) / |B|``
* ``ASR_new(theta) = success(theta, N_new) / |N_new|``

``ASR_fixed`` holds the baseline-detected cohort fixed and evaluates it at
each threshold, so it isolates the threshold effect from the changing cohort
composition.  ``ASR_cond`` is the operational rate.  ``ER_total`` extrapolates
the eval conditional ASR to the matching full attack population; the
extrapolation scope is written to every CSV row.

All output is Markdown/CSV/PNG/SVG.  No LaTeX is emitted.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Kitsune-py"))

import run_pipeline as rp  # noqa: E402
from src.utils.data_splits import (  # noqa: E402
    ATTACK_START,
    TOTAL_ATTACKS,
    attack_indices_for_split,
    benign_indices_for_split,
)
from src.utils.metrics import format_markdown_table, wilson_interval  # noqa: E402

PERCENTILES: Tuple[float, ...] = (99.9, 99.8, 99.5, 99.0, 98.0, 95.0, 90.0)
REGIMES: Tuple[str, ...] = ("scanning", "flood", "pooled")
SCAN_OFFSET_LIMIT = 20_000
WGAN_EPSILONS: Tuple[float, ...] = (16.0, 2.0)
EXPECTED_EVAL = 214_172
EXPECTED_SCANNING_EVAL = 6_667
EXPECTED_FLOOD_EVAL = 207_505
EXPECTED_CALIBRATION = 33_311
EXPECTED_VALIDATION = 33_310
EXPECTED_BASELINE_FP = 32
EXPECTED_BASELINE_DETECTED = 566_393
EXPECTED_BASELINE_PRE_EVADED = 76_123
EXPECTED_PGD_POOL = 5_685


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        default="analysis/threshold_sensitivity/outputs",
        help="Directory for CSV/Markdown/figure outputs.",
    )
    parser.add_argument(
        "--features_path",
        default="data/processed/mirai_features.npy",
    )
    parser.add_argument(
        "--labels_path",
        default="data/raw/mirai_labels.csv",
    )
    parser.add_argument(
        "--model_path",
        default="data/processed/kitsune_mirai_model.pkl",
    )
    parser.add_argument(
        "--threshold_config",
        default="data/processed/threshold_config.yaml",
    )
    parser.add_argument("--checkpoint_dir", default="data/attack_samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--pgd_eps", type=float, default=2.0)
    parser.add_argument("--pgd_steps", type=int, default=50)
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device; defaults to CUDA when available.",
    )
    return parser


def _rooted(path: str) -> str:
    """Resolve a repository-relative path without changing directories."""
    value = Path(path)
    return str(value if value.is_absolute() else ROOT / value)


def _load_components(
    args: argparse.Namespace,
) -> Tuple[torch.nn.Module, float, np.ndarray, Any, torch.device]:
    """Load the defender, threshold, memory-mapped features, and evaluator."""
    device = rp.get_device(args.device)
    component_args = SimpleNamespace(
        config=_rooted("configs/kitsune_config.yaml"),
        wgan_config=_rooted("configs/wgan_config.yaml"),
        threshold_config=_rooted(args.threshold_config),
        features_path=_rooted(args.features_path),
        labels_path=_rooted(args.labels_path),
        model_path=_rooted(args.model_path),
        output_dir=_rooted("reports"),
        checkpoint_dir=_rooted(args.checkpoint_dir),
        samples=1000,
        attack_phase="both",
        seed=args.seed,
        batch_size=max(1, int(args.batch_size)),
        eps=2.0,
        device=args.device,
    )
    model, theta, feats, evaluator = rp.load_pipeline_components(component_args, device)
    return model, theta, feats, evaluator, device


def _load_baseline_config(args: argparse.Namespace) -> Dict[str, Any]:
    with open(_rooted(args.threshold_config), "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _score_indices(
    feats: np.ndarray,
    indices: np.ndarray,
    evaluator: Any,
) -> np.ndarray:
    """Score a fixed index array through the evaluator's batched inference."""
    x = torch.from_numpy(np.asarray(feats[indices], dtype=np.float32))
    return evaluator.score_batches(x)


def _pct_bounds(successes: int, total: int) -> Tuple[float, float]:
    """Wilson 95% bounds in percent; NaN when the cohort is empty."""
    if total <= 0:
        return float("nan"), float("nan")
    lower, upper = wilson_interval(int(successes), int(total))
    return 100.0 * lower, 100.0 * upper


def _rate_pct(successes: int, total: int) -> float:
    return float("nan") if total <= 0 else 100.0 * successes / total


def _fmt_count_rate(successes: int, total: int, digits: int = 2) -> str:
    """Render ``k/N (pct% [lo-hi%])`` without Markdown-breaking characters."""
    if total <= 0:
        return "n/a (0/0)"
    lower, upper = _pct_bounds(successes, total)
    rate = 100.0 * successes / total
    return (
        f"{successes}/{total} ({rate:.{digits}f}% "
        f"[{lower:.{digits}f}-{upper:.{digits}f}%])"
    )


def _fmt_interval(value: float, lower: float, upper: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.2f}% [{lower:.2f}-{upper:.2f}%]"


def _fmt_nan(value: float, digits: int = 6) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def _csv_num(value: float, digits: int = 4) -> str:
    """Format a numeric CSV cell with one missing-value token."""
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def _write_csv(
    path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def _quantiles(values: np.ndarray) -> Dict[str, float]:
    """Return the requested quantiles, or NaNs for an empty cohort."""
    keys = ("min", "p10", "p25", "median", "p75", "p90", "max")
    if values.size == 0:
        return {key: float("nan") for key in keys}
    percentiles = np.percentile(values, [0, 10, 25, 50, 75, 90, 100])
    return {key: float(value) for key, value in zip(keys, percentiles)}


def _regime_masks(
    eval_indices: np.ndarray, attack_indices: np.ndarray
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build disjoint scanning/flood masks for eval and the full attack set."""
    eval_offset = eval_indices - ATTACK_START
    attack_offset = attack_indices - ATTACK_START

    eval_masks: Dict[str, np.ndarray] = {
        "scanning": eval_offset < SCAN_OFFSET_LIMIT,
        "flood": eval_offset >= SCAN_OFFSET_LIMIT,
    }
    eval_masks["pooled"] = np.ones(eval_indices.size, dtype=bool)

    attack_masks: Dict[str, np.ndarray] = {
        "scanning": attack_offset < SCAN_OFFSET_LIMIT,
        "flood": attack_offset >= SCAN_OFFSET_LIMIT,
    }
    attack_masks["pooled"] = np.ones(attack_indices.size, dtype=bool)
    return eval_masks, attack_masks


def _threshold_rows(
    calibration_scores: np.ndarray,
    validation_scores: np.ndarray,
    theta_0: float,
) -> List[Dict[str, float]]:
    """Build the calibration-percentile threshold grid and validation FPRs."""
    rows: List[Dict[str, float]] = []
    for index, percentile in enumerate(PERCENTILES):
        theta = float(np.percentile(calibration_scores, percentile))
        if index == 0:
            if not np.isclose(theta, theta_0, rtol=0.0, atol=1e-6):
                raise AssertionError(
                    f"99.9th percentile threshold {theta!r} does not match "
                    f"stored theta {theta_0!r}"
                )
            # Pin the baseline row to the exact stored theta so the threshold
            # grid, cohort partition, and metric decomposition all use one
            # value rather than two values within the tolerance window.
            theta = theta_0
        fp = int(np.sum(validation_scores > theta))
        lower, upper = _pct_bounds(fp, validation_scores.size)
        rows.append(
            {
                "percentile": percentile,
                "target_fpr_pct": 100.0 - percentile,
                "theta": theta,
                "validation_fp": float(fp),
                "validation_n": float(validation_scores.size),
                "validation_fpr_pct": 100.0 * fp / validation_scores.size,
                "validation_fpr_low_pct": lower,
                "validation_fpr_high_pct": upper,
                "fp_multiplier": fp / EXPECTED_BASELINE_FP,
                "alerts_per_10k": 100.0 * fp / validation_scores.size * 100.0,
            }
        )

    if int(rows[0]["validation_fp"]) != EXPECTED_BASELINE_FP:
        raise AssertionError("Baseline validation FP does not reproduce 32")
    return rows


def _clean_attack_rows(
    attack_scores: np.ndarray,
    thresholds: Sequence[Dict[str, float]],
) -> List[Dict[str, float]]:
    """Build clean detection/pre-evasion rows over all 642,516 attacks."""
    total = attack_scores.size
    rows: List[Dict[str, float]] = []
    for row in thresholds:
        theta = row["theta"]
        detected = int(np.sum(attack_scores > theta))
        pre_evaded = total - detected
        lower, upper = _pct_bounds(detected, total)
        rows.append(
            {
                "percentile": row["percentile"],
                "theta": theta,
                "detected": float(detected),
                "pre_evaded": float(pre_evaded),
                "tpr_pct": 100.0 * detected / total,
                "tpr_low_pct": lower,
                "tpr_high_pct": upper,
            }
        )

    baseline = rows[0]
    if int(baseline["detected"]) != EXPECTED_BASELINE_DETECTED:
        raise AssertionError("Clean baseline detected count does not reproduce")
    if int(baseline["pre_evaded"]) != EXPECTED_BASELINE_PRE_EVADED:
        raise AssertionError("Clean baseline pre-evaded count does not reproduce")
    return rows


def _cohort_rows(
    clean_eval: np.ndarray,
    eval_masks: Dict[str, np.ndarray],
    thresholds: Sequence[Dict[str, float]],
    theta_0: float,
) -> List[Dict[str, float]]:
    """Count B, N_new, and D at each threshold and regime."""
    rows: List[Dict[str, float]] = []
    baseline = clean_eval > theta_0
    for threshold in thresholds:
        detected = clean_eval > threshold["theta"]
        new = detected & ~baseline
        for regime in REGIMES:
            mask = eval_masks[regime]
            n_baseline = int(np.sum(mask & baseline))
            n_new = int(np.sum(mask & new))
            n_detected = int(np.sum(mask & detected))
            if n_detected != n_baseline + n_new:
                raise AssertionError("Cohort partition failed")
            rows.append(
                {
                    "percentile": threshold["percentile"],
                    "theta": threshold["theta"],
                    "regime": regime,
                    "baseline_detected": n_baseline,
                    "new_detections": n_new,
                    "detected_at_theta": n_detected,
                }
            )
    return rows


def _attack_wgan(
    feats: np.ndarray,
    eval_indices: np.ndarray,
    generator: torch.nn.Module,
    evaluator: Any,
    eps: float,
    batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, float, float]:
    """Run one additive WGAN draw over every eval packet.

    The generator budget is checked in normalized space before the physical
    domain projection.  The final post-projection displacement is also
    returned because the AfterImage source has a small number of signed
    covariance/PCC values outside their legal domain, which the projection
    corrects by a large raw amount.
    """
    rp.seed_everything(seed)
    adv_scores = np.empty(eval_indices.size, dtype=np.float32)
    max_final_linf = 0.0
    max_generator_linf = 0.0
    scales = evaluator.scales
    model = evaluator.model
    generator.eval()
    model.eval()

    for start in range(0, eval_indices.size, batch_size):
        end = min(start + batch_size, eval_indices.size)
        batch_np = np.asarray(feats[eval_indices[start:end]], dtype=np.float32)
        x = torch.from_numpy(batch_np).to(evaluator.device)
        z = torch.randn(
            (x.size(0), generator.latent_dim),
            device=x.device,
            dtype=x.dtype,
        )
        with torch.no_grad():
            x_adv = generator.mutate_raw(
                x,
                evaluator.norm_min,
                scales,
                eps=eps,
                z=z,
                mode="additive",
            )
            x_norm = (x - evaluator.norm_min) / torch.clamp(scales, min=1e-8)
            x_adv_norm = generator.forward(
                x_norm,
                z=z,
                eps=eps,
                mode="additive",
            )
            batch_scores = model(x_adv)
            final_linf = torch.amax(
                torch.abs(x_adv - x) / torch.clamp(scales, min=1e-8), dim=1
            )
            generator_linf = torch.amax(torch.abs(x_adv_norm - x_norm), dim=1)
        max_final_linf = max(max_final_linf, float(torch.max(final_linf).item()))
        max_generator_linf = max(
            max_generator_linf, float(torch.max(generator_linf).item())
        )
        adv_scores[start:end] = batch_scores.detach().cpu().numpy().astype(np.float32)

    if max_generator_linf > eps + 1e-4:
        raise AssertionError(
            f"WGAN eps={eps:g} exceeded its generator L_inf budget: "
            f"{max_generator_linf:.6f}"
        )
    return adv_scores, max_final_linf, max_generator_linf


def _attack_pgd(
    feats: np.ndarray,
    pool_indices: np.ndarray,
    model: torch.nn.Module,
    evaluator: Any,
    eps: float,
    steps: int,
    theta_0: float,
    batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, float]:
    """Run the fixed-step PGD control on the supplied pool in batches."""
    rp.seed_everything(seed)
    model.eval()
    adv_scores = np.empty(pool_indices.size, dtype=np.float32)
    max_linf = 0.0

    for start in range(0, pool_indices.size, batch_size):
        end = min(start + batch_size, pool_indices.size)
        x = torch.from_numpy(
            np.asarray(feats[pool_indices[start:end]], dtype=np.float32)
        ).to(evaluator.device)
        x_adv, rmse_adv = rp.pgd_attack(
            model=model,
            x=x,
            theta=theta_0,
            scales=evaluator.scales,
            eps=eps,
            alpha=eps / 10.0,
            num_steps=steps,
            manifold_projection=False,
            norm_min=evaluator.norm_min,
            norm_max=evaluator.norm_max,
        )
        linf = torch.amax(
            torch.abs(x_adv - x) / torch.clamp(evaluator.scales, min=1e-8), dim=1
        )
        batch_max = float(torch.max(linf).item())
        max_linf = max(max_linf, batch_max)
        adv_scores[start:end] = rmse_adv.detach().cpu().numpy().astype(np.float32)

    if max_linf > eps + 1e-4:
        raise AssertionError(
            f"PGD eps={eps:g} exceeded its L_inf budget: {max_linf:.6f}"
        )
    return adv_scores, max_linf


def _metric_rows(
    clean_eval: np.ndarray,
    adv_eval: np.ndarray,
    eval_masks: Dict[str, np.ndarray],
    clean_attack: np.ndarray,
    attack_masks: Dict[str, np.ndarray],
    thresholds: Sequence[Dict[str, float]],
    theta_0: float,
    regimes: Sequence[str] = REGIMES,
) -> List[Dict[str, Any]]:
    """Compute ASR_cond, ASR_fixed, ASR_new, and ER_total for every row."""
    baseline = clean_eval > theta_0
    rows: List[Dict[str, Any]] = []

    for threshold in thresholds:
        theta = threshold["theta"]
        detected = clean_eval > theta
        new = detected & ~baseline
        success = adv_eval <= theta

        for regime in regimes:
            eval_mask = eval_masks[regime]
            attack_mask = attack_masks[regime]

            b_mask = eval_mask & baseline
            d_mask = eval_mask & detected
            new_mask = eval_mask & new

            n_baseline = int(np.sum(b_mask))
            n_detected = int(np.sum(d_mask))
            n_new = int(np.sum(new_mask))
            k_cond = int(np.sum(success & d_mask))
            k_fixed = int(np.sum(success & b_mask))
            k_new = int(np.sum(success & new_mask))
            if k_cond != k_fixed + k_new:
                raise AssertionError("ASR decomposition failed")

            asr_cond = _rate_pct(k_cond, n_detected)
            asr_fixed = _rate_pct(k_fixed, n_baseline)
            asr_new = _rate_pct(k_new, n_new)
            cond_low, cond_high = _pct_bounds(k_cond, n_detected)
            fixed_low, fixed_high = _pct_bounds(k_fixed, n_baseline)
            new_low, new_high = _pct_bounds(k_new, n_new)

            n_population = int(np.sum(attack_mask))
            n_detected_population = int(np.sum(attack_mask & (clean_attack > theta)))
            n_pre_evaded_population = n_population - n_detected_population
            if np.isfinite(asr_cond):
                er_total = (
                    100.0
                    * (
                        n_pre_evaded_population
                        + n_detected_population * (asr_cond / 100.0)
                    )
                    / n_population
                )
                er_low = (
                    100.0
                    * (
                        n_pre_evaded_population
                        + n_detected_population * (cond_low / 100.0)
                    )
                    / n_population
                )
                er_high = (
                    100.0
                    * (
                        n_pre_evaded_population
                        + n_detected_population * (cond_high / 100.0)
                    )
                    / n_population
                )
            else:
                er_total = er_low = er_high = float("nan")

            scope = (
                "all_attack_population_extrapolation"
                if regime == "pooled"
                else f"{regime}_population_extrapolation"
            )
            rows.append(
                {
                    "eps": float("nan"),
                    "percentile": threshold["percentile"],
                    "theta": theta,
                    "regime": regime,
                    "baseline_detected": n_baseline,
                    "new_detections": n_new,
                    "detected_at_theta": n_detected,
                    "successes_cond": k_cond,
                    "asr_cond_pct": asr_cond,
                    "asr_cond_low_pct": cond_low,
                    "asr_cond_high_pct": cond_high,
                    "successes_fixed": k_fixed,
                    "asr_fixed_pct": asr_fixed,
                    "asr_fixed_low_pct": fixed_low,
                    "asr_fixed_high_pct": fixed_high,
                    "successes_new": k_new,
                    "asr_new_pct": asr_new,
                    "asr_new_low_pct": new_low,
                    "asr_new_high_pct": new_high,
                    "er_total_pct": er_total,
                    "er_low_pct": er_low,
                    "er_high_pct": er_high,
                    "er_scope": scope,
                    "max_linf": float("nan"),
                }
            )
    return rows


def _wgan_csv_rows(
    rows: Sequence[Dict[str, Any]],
    eps: float,
    max_linf: float,
    max_generator_linf: float,
) -> List[List[Any]]:
    output: List[List[Any]] = []
    for row in rows:
        output.append(
            [
                f"{eps:g}",
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                row["regime"],
                row["baseline_detected"],
                row["new_detections"],
                row["detected_at_theta"],
                row["successes_cond"],
                _csv_num(row["asr_cond_pct"]),
                _csv_num(row["asr_cond_low_pct"]),
                _csv_num(row["asr_cond_high_pct"]),
                row["successes_fixed"],
                _csv_num(row["asr_fixed_pct"]),
                _csv_num(row["asr_fixed_low_pct"]),
                _csv_num(row["asr_fixed_high_pct"]),
                row["successes_new"],
                _csv_num(row["asr_new_pct"]),
                _csv_num(row["asr_new_low_pct"]),
                _csv_num(row["asr_new_high_pct"]),
                _csv_num(row["er_total_pct"]),
                _csv_num(row["er_low_pct"]),
                _csv_num(row["er_high_pct"]),
                row["er_scope"],
                _csv_num(max_linf, 6),
                _csv_num(max_generator_linf, 6),
            ]
        )
    return output


def _rmse_quantile_rows(
    clean_eval: np.ndarray,
    eval_masks: Dict[str, np.ndarray],
    wgan_results: Dict[float, np.ndarray],
    pgd_clean: np.ndarray,
    pgd_adv: np.ndarray,
    pgd_eps: float,
    theta_0: float,
    validation_scores: np.ndarray,
) -> List[Dict[str, Any]]:
    """Compare post-attack RMSE of baseline evaders with benign validation."""
    rows: List[Dict[str, Any]] = []

    def append_row(
        source: str,
        eps: float,
        regime: str,
        values: np.ndarray,
        scope: str,
    ) -> None:
        quantiles = _quantiles(values)
        rows.append(
            {
                "source": source,
                "eps": eps,
                "regime": regime,
                "n": int(values.size),
                "scope": scope,
                **quantiles,
            }
        )

    append_row(
        "validation_benign",
        float("nan"),
        "benign",
        validation_scores,
        "all validation benign",
    )

    for eps, adv in wgan_results.items():
        for regime in REGIMES:
            mask = eval_masks[regime] & (clean_eval > theta_0) & (adv <= theta_0)
            append_row(
                "wgan_1draw",
                eps,
                regime,
                adv[mask],
                "baseline evaders: clean > theta0 and adv <= theta0",
            )

    pgd_mask = (pgd_clean > theta_0) & (pgd_adv <= theta_0)
    append_row(
        "pgd_control",
        pgd_eps,
        "scanning",
        pgd_adv[pgd_mask],
        "baseline evaders: clean > theta0 and adv <= theta0",
    )
    return rows


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    return format_markdown_table(list(headers), [list(row) for row in rows])


def _write_summary(
    path: Path,
    threshold_rows: Sequence[Dict[str, float]],
    clean_rows: Sequence[Dict[str, float]],
    cohort_rows: Sequence[Dict[str, float]],
    wgan_rows: Dict[float, List[Dict[str, Any]]],
    wgan_linf: Dict[float, float],
    wgan_generator_linf: Dict[float, float],
    pgd_rows: Sequence[Dict[str, Any]],
    pgd_max_linf: float,
    pgd_eps: float,
    pgd_steps: int,
    quantile_rows: Sequence[Dict[str, Any]],
    eval_counts: Dict[str, int],
    theta_0: float,
) -> None:
    threshold_table = _markdown_table(
        [
            "Percentile",
            "Target FPR",
            "theta",
            "Validation FP",
            "Validation FPR (95% CI)",
            "FP multiplier",
            "Alerts / 10k",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['target_fpr_pct']:g}%",
                f"{row['theta']:.9f}",
                f"{int(row['validation_fp'])}/{int(row['validation_n'])}",
                _fmt_interval(
                    row["validation_fpr_pct"],
                    row["validation_fpr_low_pct"],
                    row["validation_fpr_high_pct"],
                ),
                f"{row['fp_multiplier']:.2f}x",
                f"{row['alerts_per_10k']:.2f}",
            ]
            for row in threshold_rows
        ],
    )

    clean_table = _markdown_table(
        [
            "Percentile",
            "theta",
            f"Detected / {TOTAL_ATTACKS:,}",
            "Clean TPR (95% CI)",
            "Pre-evaded",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                f"{int(row['detected'])}/{TOTAL_ATTACKS:,}",
                _fmt_interval(row["tpr_pct"], row["tpr_low_pct"], row["tpr_high_pct"]),
                _fmt_count_rate(int(row["pre_evaded"]), TOTAL_ATTACKS),
            ]
            for row in clean_rows
        ],
    )

    cohort_table = _markdown_table(
        [
            "Percentile",
            "theta",
            "Regime",
            "B",
            "N_new",
            "D",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                row["regime"],
                row["baseline_detected"],
                row["new_detections"],
                row["detected_at_theta"],
            ]
            for row in cohort_rows
        ],
    )

    def wgan_table(eps: float) -> str:
        rows = []
        for row in wgan_rows[eps]:
            new = (
                "n/a (N_new=0)"
                if row["new_detections"] == 0
                else _fmt_count_rate(
                    int(row["successes_new"]), int(row["new_detections"])
                )
            )
            rows.append(
                [
                    row["regime"],
                    f"{row['percentile']:g}",
                    f"{row['theta']:.9f}",
                    row["detected_at_theta"],
                    _fmt_count_rate(
                        int(row["successes_cond"]), int(row["detected_at_theta"])
                    ),
                    _fmt_count_rate(
                        int(row["successes_fixed"]), int(row["baseline_detected"])
                    ),
                    new,
                    _fmt_interval(
                        row["er_total_pct"],
                        row["er_low_pct"],
                        row["er_high_pct"],
                    ),
                ]
            )
        return _markdown_table(
            [
                "Regime",
                "Percentile",
                "theta",
                "D",
                "ASR_cond (95% CI)",
                "ASR_fixed (95% CI)",
                "ASR_new (95% CI)",
                "ER_total (95% CI)",
            ],
            rows,
        )

    pgd_table = _markdown_table(
        [
            "Percentile",
            "theta",
            "D",
            "ASR_cond (95% CI)",
            "ASR_fixed (95% CI)",
            "ASR_new (95% CI)",
            "ER scanning (95% CI)",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                row["detected_at_theta"],
                _fmt_count_rate(
                    int(row["successes_cond"]), int(row["detected_at_theta"])
                ),
                _fmt_count_rate(
                    int(row["successes_fixed"]), int(row["baseline_detected"])
                ),
                (
                    "n/a (N_new=0)"
                    if row["new_detections"] == 0
                    else _fmt_count_rate(
                        int(row["successes_new"]), int(row["new_detections"])
                    )
                ),
                _fmt_interval(
                    row["er_total_pct"], row["er_low_pct"], row["er_high_pct"]
                ),
            ]
            for row in pgd_rows
        ],
    )

    quantile_table = _markdown_table(
        [
            "Source",
            "eps",
            "Regime",
            "n",
            "min",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "max",
        ],
        [
            [
                row["source"],
                "n/a" if not np.isfinite(row["eps"]) else f"{row['eps']:g}",
                row["regime"],
                row["n"],
                _fmt_nan(row["min"]),
                _fmt_nan(row["p10"]),
                _fmt_nan(row["p25"]),
                _fmt_nan(row["median"]),
                _fmt_nan(row["p75"]),
                _fmt_nan(row["p90"]),
                _fmt_nan(row["max"]),
            ]
            for row in quantile_rows
        ],
    )

    lines = [
        "# Threshold Sensitivity Analysis",
        "",
        "Generated by `analysis/threshold_sensitivity/threshold_sensitivity.py`.",
        "",
        "## Scope",
        "",
        f"- Eval split only: `(index - {ATTACK_START:,}) % 3 == 1`, "
        f"{EXPECTED_EVAL:,} packets.",
        f"- Scanning (offset < {SCAN_OFFSET_LIMIT:,}): "
        f"{eval_counts['scanning']:,} eval packets; flood (offset >= "
        f"{SCAN_OFFSET_LIMIT:,}): {eval_counts['flood']:,} eval packets.",
        "- Clean detection uses all "
        f"{TOTAL_ATTACKS:,} malicious packets; validation benign "
        f"half is {EXPECTED_VALIDATION:,} packets.",
        f"- Baseline theta = {theta_0:.9f}.",
        "- WGAN checkpoints are reused at every threshold; the attacker is not "
        "retrained.",
        "- Every WGAN run attacks every eval packet once (1 additive draw). "
        "The same attacked tensor is filtered by clean RMSE at each threshold.",
        "",
        "## Threshold grid",
        "",
        threshold_table,
        "",
        "The 99.9th-percentile row reproduces the stored theta and the canonical "
        f"validation FP count of {EXPECTED_BASELINE_FP}. FPR uses strict "
        "`score > theta`.",
        "",
        "## Clean attack baseline",
        "",
        clean_table,
        "",
        "At theta_0 the clean row reproduces "
        f"{EXPECTED_BASELINE_DETECTED:,} detected and "
        f"{EXPECTED_BASELINE_PRE_EVADED:,} pre-evaded packets.",
        "",
        "## Eval cohorts",
        "",
        cohort_table,
        "",
        "`B` is baseline-detected eval packets, `N_new` is newly detected between "
        "theta and theta_0, and `D = B + N_new`.",
        "",
        "## WGAN additive, 1 draw: eps = 16 (primary)",
        "",
        wgan_table(16.0),
        "",
        f"Max generator delta L-infinity: {wgan_generator_linf[16.0]:.6f}; "
        f"max final post-domain L-infinity: {wgan_linf[16.0]:.6f}.",
        "",
        "## WGAN additive, 1 draw: eps = 2 (secondary)",
        "",
        wgan_table(2.0),
        "",
        f"Max generator delta L-infinity: {wgan_generator_linf[2.0]:.6f}; "
        f"max final post-domain L-infinity: {wgan_linf[2.0]:.6f}.",
        "",
        "`ER_total` is the eval conditional ASR extrapolated to the matching "
        "full attack population; the scope is recorded in the CSV. For regime "
        "rows the denominator is that regime's full attack population, not the "
        f"{TOTAL_ATTACKS:,} total.",
        "",
        "The generator budget assertion is evaluated in normalized space "
        "before physical domain projection. A small number of eval packets "
        "contain signed covariance/PCC values outside their legal domain; the "
        "projection corrects those features, so the final post-domain "
        "displacement can exceed the generator budget on those packets.",
        "",
        f"## PGD-{pgd_steps} control: eps = {pgd_eps:g}, scanning only",
        "",
        f"Pool: all {EXPECTED_PGD_POOL:,} theta_90-detected scanning eval packets. "
        f"Fixed {pgd_steps} steps; the implementation has no "
        "theta_0 early stop. This is a secondary, non-adaptive gradient control.",
        "",
        pgd_table,
        "",
        f"Observed max realised L-infinity: {pgd_max_linf:.6f}. `ER scanning` "
        "extrapolates the scanning conditional ASR to the full scanning attack "
        "population.",
        "",
        "## Post-attack RMSE quantiles",
        "",
        quantile_table,
        "",
        "Evader rows are conditional on `clean > theta_0` and "
        "`adv_rmse <= theta_0`, so their maximum is truncated by theta_0; the "
        "benign validation row is not truncated. The comparison shows whether "
        "an evader is merely below threshold or actually benign-like.",
        "",
        "## Reading notes",
        "",
        "- `ASR_cond(theta)` is the operational conditional evasion rate on all "
        "eval packets detected at theta.",
        "- `ASR_fixed(theta)` holds the baseline-detected cohort fixed and "
        "evaluates success at each theta; it isolates the threshold effect from "
        "the changing cohort composition.",
        "- `ASR_new(theta)` is the rate on packets newly detected between theta "
        "and theta_0. It is undefined at theta_0 because `N_new = 0`.",
        "- Cohort counts satisfy "
        "`ASR_cond = (|B| ASR_fixed + |N_new| ASR_new) / |D|`; the script "
        "asserts the underlying success counts add up.",
        "- At theta_0, `ASR_cond = ASR_fixed` and `ASR_new` is n/a.",
        "- All rates carry Wilson 95% intervals. `ER_total` intervals scale the "
        "`ASR_cond` interval through the same extrapolation formula.",
        "",
        "Figure: `figures/fpr_vs_evasion.png` and `.svg` (ASR_cond, "
        "ASR_fixed, and ER panels; baseline marked; ER panel includes regime "
        "and pooled WGAN curves).",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_figure(
    path: Path,
    threshold_rows: Sequence[Dict[str, float]],
    wgan_rows: Dict[float, List[Dict[str, Any]]],
    pgd_rows: Sequence[Dict[str, Any]],
    pgd_eps: float,
    pgd_steps: int,
) -> None:
    """Plot FPR cost against operational ASR, fixed-cohort ASR, and ER."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr_by_percentile = {
        row["percentile"]: row["validation_fpr_pct"] for row in threshold_rows
    }
    baseline_fpr = threshold_rows[0]["validation_fpr_pct"]
    baseline_fp = int(threshold_rows[0]["validation_fp"])
    baseline_n = int(threshold_rows[0]["validation_n"])

    colors = {
        ("wgan", 16.0, "scanning"): "#257de0",
        ("wgan", 16.0, "flood"): "#f47230",
        ("wgan", 2.0, "scanning"): "#00b894",
        ("wgan", 2.0, "flood"): "#f2a600",
        ("wgan", 16.0, "pooled"): "#6a4ce2",
        ("wgan", 2.0, "pooled"): "#ec4647",
        ("pgd", pgd_eps, "scanning"): "#ee7fac",
    }
    text_ink = "#191919"
    secondary_ink = "#666666"
    grid_ink = "#e7e7e7"
    axis_ink = "#c2c2c2"

    def series(
        rows: Sequence[Dict[str, Any]], regime: str, value_key: str
    ) -> Tuple[List[float], List[float]]:
        xs: List[float] = []
        ys: List[float] = []
        for row in rows:
            if row["regime"] != regime:
                continue
            xs.append(fpr_by_percentile[row["percentile"]])
            ys.append(row[value_key])
        return xs, ys

    panels = (
        ("asr_cond_pct", "ASR_cond (%)", "Operational conditional ASR"),
        ("asr_fixed_pct", "ASR_fixed (%)", "Fixed baseline cohort"),
        (
            "er_total_pct",
            "ER (%)",
            "Extrapolated ER (regime + pooled)",
        ),
    )
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(12.4, 4.4),
        sharex=True,
    )
    pooled_handles: List[Any] = []
    for ax, (value_key, ylabel, title) in zip(axes, panels):
        for eps in WGAN_EPSILONS:
            for regime in ("scanning", "flood"):
                xs, ys = series(wgan_rows[eps], regime, value_key)
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    markersize=4,
                    linewidth=2.0,
                    linestyle="-" if eps == 16.0 else "--",
                    color=colors[("wgan", eps, regime)],
                    label=f"WGAN eps={eps:g}, {regime}",
                )
            if value_key == "er_total_pct":
                xs, ys = series(wgan_rows[eps], "pooled", value_key)
                (line,) = ax.plot(
                    xs,
                    ys,
                    marker="D",
                    markersize=4,
                    linewidth=1.4,
                    linestyle="-." if eps == 16.0 else ":",
                    color=colors[("wgan", eps, "pooled")],
                    label=f"WGAN eps={eps:g}, pooled",
                )
                pooled_handles.append(line)
        xs, ys = series(pgd_rows, "scanning", value_key)
        ax.plot(
            xs,
            ys,
            marker="s",
            markersize=4,
            linewidth=1.6,
            linestyle=":",
            color=colors[("pgd", pgd_eps, "scanning")],
            label=f"PGD-{pgd_steps} eps={pgd_eps:g}, scanning",
        )
        ax.axvline(
            baseline_fpr,
            color=secondary_ink,
            linewidth=1.0,
            linestyle=":",
            label=f"theta_0 ({baseline_fp}/{baseline_n})",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Validation benign FPR (%)", color=secondary_ink)
        ax.set_ylabel(ylabel, color=secondary_ink)
        ax.set_title(title, color=text_ink, fontsize=10)
        ax.tick_params(colors=secondary_ink, labelsize=8)
        ax.grid(True, which="both", color=grid_ink, linewidth=0.6, alpha=1.0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(axis_ink)
        ax.axhline(0.0, color=axis_ink, linewidth=0.8)

    handles, labels = axes[0].get_legend_handles_labels()
    for line in pooled_handles:
        handles.append(line)
        labels.append(line.get_label())
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        fontsize=7.2,
        frameon=False,
    )
    fig.suptitle(
        "Threshold cost: false positives vs evasion",
        color=text_ink,
        fontsize=12,
    )
    fig.subplots_adjust(bottom=0.30, top=0.86, wspace=0.24)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    args = _parser().parse_args()
    args.batch_size = max(1, int(args.batch_size))
    args.pgd_steps = max(1, int(args.pgd_steps))
    args.pgd_eps = float(args.pgd_eps)
    if args.pgd_eps <= 0.0:
        raise ValueError("--pgd_eps must be positive")
    output_dir = Path(_rooted(args.output_dir))
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 74)
    rp.seed_everything(args.seed)

    model, theta_0, feats, evaluator, device = _load_components(args)
    baseline = _load_baseline_config(args)
    if not np.isclose(float(baseline["threshold"]), theta_0, atol=1e-12):
        raise AssertionError("Evaluator theta and threshold config disagree")

    labels = rp.load_labels(_rooted(args.labels_path))
    if labels.size != feats.shape[0]:
        raise AssertionError("Label/feature length mismatch")
    attack_indices = np.where(labels == 1)[0]
    eval_indices = attack_indices_for_split(attack_indices, "eval")
    if attack_indices.size != TOTAL_ATTACKS or eval_indices.size != EXPECTED_EVAL:
        raise AssertionError("Attack/eval split counts changed")

    calibration_indices = benign_indices_for_split(labels, "calibration")
    validation_indices = benign_indices_for_split(labels, "validation")
    if (
        calibration_indices.size != EXPECTED_CALIBRATION
        or validation_indices.size != EXPECTED_VALIDATION
    ):
        raise AssertionError("Benign split counts changed")

    print(f"[*] Device: {device}")
    print(
        f"[*] Attacks: {attack_indices.size:,}; eval: {eval_indices.size:,}; "
        f"calibration benign: {calibration_indices.size:,}; "
        f"validation benign: {validation_indices.size:,}"
    )

    print("[*] Scoring clean benign calibration/validation and all attacks...")
    calibration_scores = _score_indices(feats, calibration_indices, evaluator)
    validation_scores = _score_indices(feats, validation_indices, evaluator)
    attack_scores = _score_indices(feats, attack_indices, evaluator)
    eval_positions = np.searchsorted(attack_indices, eval_indices)
    if not np.array_equal(attack_indices[eval_positions], eval_indices):
        raise AssertionError("Eval index mapping failed")
    clean_eval = attack_scores[eval_positions]

    thresholds = _threshold_rows(calibration_scores, validation_scores, theta_0)
    clean_rows = _clean_attack_rows(attack_scores, thresholds)
    eval_masks, attack_masks = _regime_masks(eval_indices, attack_indices)
    cohort_rows = _cohort_rows(clean_eval, eval_masks, thresholds, theta_0)

    eval_counts = {
        "scanning": int(eval_masks["scanning"].sum()),
        "flood": int(eval_masks["flood"].sum()),
        "pooled": int(eval_masks["pooled"].sum()),
    }
    if (
        eval_counts["scanning"] != EXPECTED_SCANNING_EVAL
        or eval_counts["flood"] != EXPECTED_FLOOD_EVAL
    ):
        raise AssertionError("Scanning/flood partition counts changed")

    theta_90 = thresholds[-1]["theta"]
    scanning_pool = clean_eval[eval_masks["scanning"]] > theta_90
    pgd_indices = eval_indices[eval_masks["scanning"]][scanning_pool]
    if pgd_indices.size != EXPECTED_PGD_POOL:
        raise AssertionError(
            f"PGD pool is {pgd_indices.size}; expected {EXPECTED_PGD_POOL}"
        )
    pgd_clean = clean_eval[eval_masks["scanning"]][scanning_pool]

    _write_csv(
        output_dir / "threshold_grid.csv",
        [
            "percentile",
            "target_fpr_pct",
            "theta",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['target_fpr_pct']:g}",
                f"{row['theta']:.9f}",
            ]
            for row in thresholds
        ],
    )
    _write_csv(
        output_dir / "benign_fpr.csv",
        [
            "percentile",
            "theta",
            "false_positives",
            "validation_n",
            "fpr_pct",
            "wilson_low_pct",
            "wilson_high_pct",
            "multiplier_vs_baseline",
            "alerts_per_10k",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                int(row["validation_fp"]),
                int(row["validation_n"]),
                f"{row['validation_fpr_pct']:.6f}",
                f"{row['validation_fpr_low_pct']:.6f}",
                f"{row['validation_fpr_high_pct']:.6f}",
                f"{row['fp_multiplier']:.4f}",
                f"{row['alerts_per_10k']:.4f}",
            ]
            for row in thresholds
        ],
    )
    _write_csv(
        output_dir / "clean_attack.csv",
        [
            "percentile",
            "theta",
            "detected",
            "pre_evaded",
            "detected_pct",
            "wilson_low_pct",
            "wilson_high_pct",
            "pre_evaded_pct",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                int(row["detected"]),
                int(row["pre_evaded"]),
                f"{row['tpr_pct']:.6f}",
                f"{row['tpr_low_pct']:.6f}",
                f"{row['tpr_high_pct']:.6f}",
                f"{100.0 - row['tpr_pct']:.6f}",
            ]
            for row in clean_rows
        ],
    )
    _write_csv(
        output_dir / "cohorts_eval.csv",
        [
            "percentile",
            "theta",
            "regime",
            "baseline_detected",
            "new_detections",
            "detected_at_theta",
        ],
        [
            [
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                row["regime"],
                row["baseline_detected"],
                row["new_detections"],
                row["detected_at_theta"],
            ]
            for row in cohort_rows
        ],
    )

    wgan_metric_rows: Dict[float, List[Dict[str, Any]]] = {}
    wgan_adv: Dict[float, np.ndarray] = {}
    wgan_linf: Dict[float, float] = {}
    wgan_generator_linf: Dict[float, float] = {}
    for eps in WGAN_EPSILONS:
        checkpoint = Path(_rooted(args.checkpoint_dir)) / rp.checkpoint_names(eps)[0]
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing WGAN checkpoint: {checkpoint}")
        generator, checkpoint_eps = rp._load_generator(
            str(checkpoint), "additive", device, eps
        )
        if not np.isclose(checkpoint_eps, eps, rtol=0.0, atol=1e-12):
            raise AssertionError(
                f"Checkpoint budget {checkpoint_eps} does not match eps={eps}"
            )
        print(f"[*] WGAN eps={eps:g}: attacking all {eval_indices.size:,} eval packets")
        adv_scores, max_linf, max_generator_linf = _attack_wgan(
            feats,
            eval_indices,
            generator,
            evaluator,
            eps,
            args.batch_size,
            args.seed,
        )
        wgan_adv[eps] = adv_scores
        wgan_linf[eps] = max_linf
        wgan_generator_linf[eps] = max_generator_linf
        rows = _metric_rows(
            clean_eval,
            adv_scores,
            eval_masks,
            attack_scores,
            attack_masks,
            thresholds,
            theta_0,
        )
        for row in rows:
            row["eps"] = eps
            row["max_linf"] = max_linf
            row["max_generator_linf"] = max_generator_linf
        wgan_metric_rows[eps] = rows
        _write_csv(
            output_dir / f"wgan_eps{eps:g}.csv",
            [
                "eps",
                "percentile",
                "theta",
                "regime",
                "baseline_detected",
                "new_detections",
                "detected_at_theta",
                "successes_cond",
                "asr_cond_pct",
                "asr_cond_low_pct",
                "asr_cond_high_pct",
                "successes_fixed",
                "asr_fixed_pct",
                "asr_fixed_low_pct",
                "asr_fixed_high_pct",
                "successes_new",
                "asr_new_pct",
                "asr_new_low_pct",
                "asr_new_high_pct",
                "er_total_pct",
                "er_low_pct",
                "er_high_pct",
                "er_scope",
                "max_linf_observed",
                "max_generator_linf",
            ],
            _wgan_csv_rows(rows, eps, max_linf, max_generator_linf),
        )
        scan_90 = next(
            row
            for row in rows
            if row["regime"] == "scanning" and row["percentile"] == PERCENTILES[-1]
        )
        print(
            f"    max generator L_inf = {max_generator_linf:.6f}; "
            f"max final (post-domain) L_inf = {max_linf:.6f}; "
            f"ASR_cond(scan, 90th) = {scan_90['asr_cond_pct']:.2f}%"
        )

    print(
        f"[*] PGD-{args.pgd_steps} eps={args.pgd_eps:g}: attacking "
        f"{pgd_indices.size:,} theta_90-detected scanning eval packets"
    )
    pgd_adv, pgd_max_linf = _attack_pgd(
        feats,
        pgd_indices,
        model,
        evaluator,
        args.pgd_eps,
        args.pgd_steps,
        theta_0,
        args.batch_size,
        args.seed,
    )
    pgd_pool_masks = {"scanning": np.ones(pgd_indices.size, dtype=bool)}
    pgd_pool_attack_masks = {"scanning": attack_masks["scanning"]}
    pgd_rows = _metric_rows(
        pgd_clean,
        pgd_adv,
        pgd_pool_masks,
        attack_scores,
        pgd_pool_attack_masks,
        thresholds,
        theta_0,
        regimes=("scanning",),
    )
    for row in pgd_rows:
        row["eps"] = args.pgd_eps
        row["max_linf"] = pgd_max_linf
    pgd_csv_path = output_dir / (f"pgd{args.pgd_steps}_eps{args.pgd_eps:g}.csv")
    _write_csv(
        pgd_csv_path,
        [
            "eps",
            "percentile",
            "theta",
            "regime",
            "pool",
            "pool_n",
            "run_seed",
            "steps",
            "early_stop",
            "baseline_detected",
            "new_detections",
            "detected_at_theta",
            "successes_cond",
            "asr_cond_pct",
            "asr_cond_low_pct",
            "asr_cond_high_pct",
            "successes_fixed",
            "asr_fixed_pct",
            "asr_fixed_low_pct",
            "asr_fixed_high_pct",
            "successes_new",
            "asr_new_pct",
            "asr_new_low_pct",
            "asr_new_high_pct",
            "er_total_pct",
            "er_low_pct",
            "er_high_pct",
            "er_scope",
            "max_linf_observed",
        ],
        [
            [
                f"{args.pgd_eps:g}",
                f"{row['percentile']:g}",
                f"{row['theta']:.9f}",
                row["regime"],
                "theta90_detected_scanning_eval",
                pgd_indices.size,
                args.seed,
                args.pgd_steps,
                "none",
                row["baseline_detected"],
                row["new_detections"],
                row["detected_at_theta"],
                row["successes_cond"],
                _csv_num(row["asr_cond_pct"]),
                _csv_num(row["asr_cond_low_pct"]),
                _csv_num(row["asr_cond_high_pct"]),
                row["successes_fixed"],
                _csv_num(row["asr_fixed_pct"]),
                _csv_num(row["asr_fixed_low_pct"]),
                _csv_num(row["asr_fixed_high_pct"]),
                row["successes_new"],
                _csv_num(row["asr_new_pct"]),
                _csv_num(row["asr_new_low_pct"]),
                _csv_num(row["asr_new_high_pct"]),
                _csv_num(row["er_total_pct"]),
                _csv_num(row["er_low_pct"]),
                _csv_num(row["er_high_pct"]),
                row["er_scope"],
                _csv_num(pgd_max_linf, 6),
            ]
            for row in pgd_rows
        ],
    )

    quantile_rows = _rmse_quantile_rows(
        clean_eval,
        eval_masks,
        wgan_adv,
        pgd_clean,
        pgd_adv,
        args.pgd_eps,
        theta_0,
        validation_scores,
    )
    _write_csv(
        output_dir / "rmse_quantiles.csv",
        [
            "source",
            "eps",
            "regime",
            "n",
            "min",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "max",
            "scope",
        ],
        [
            [
                row["source"],
                "n/a" if not np.isfinite(row["eps"]) else f"{row['eps']:g}",
                row["regime"],
                row["n"],
                _fmt_nan(row["min"]),
                _fmt_nan(row["p10"]),
                _fmt_nan(row["p25"]),
                _fmt_nan(row["median"]),
                _fmt_nan(row["p75"]),
                _fmt_nan(row["p90"]),
                _fmt_nan(row["max"]),
                row["scope"],
            ]
            for row in quantile_rows
        ],
    )

    _write_summary(
        output_dir / "summary.md",
        thresholds,
        clean_rows,
        cohort_rows,
        wgan_metric_rows,
        wgan_linf,
        wgan_generator_linf,
        pgd_rows,
        pgd_max_linf,
        args.pgd_eps,
        args.pgd_steps,
        quantile_rows,
        eval_counts,
        theta_0,
    )
    _write_figure(
        figure_dir / "fpr_vs_evasion",
        thresholds,
        wgan_metric_rows,
        pgd_rows,
        args.pgd_eps,
        args.pgd_steps,
    )

    print(f"[+] Threshold grid: {output_dir / 'threshold_grid.csv'}")
    print(f"[+] WGAN eps=16:   {output_dir / 'wgan_eps16.csv'}")
    print(f"[+] WGAN eps=2:    {output_dir / 'wgan_eps2.csv'}")
    print(f"[+] PGD control:   {pgd_csv_path}")
    print(f"[+] Summary:       {output_dir / 'summary.md'}")
    print(f"[+] Figure:        {figure_dir / 'fpr_vs_evasion.png'}")
    print("[*] Threshold sensitivity analysis complete.")


if __name__ == "__main__":
    main()
