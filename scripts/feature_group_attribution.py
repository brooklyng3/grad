#!/usr/bin/env python3
"""Per-feature attribution of adversarial perturbations in AfterImage space.

The epsilon sweep reports aggregate distortion only.  This script re-runs one
attack on the detected evaluation split and breaks the realised displacement
down by AfterImage block, statistic, and decay window.  It is intended to
answer questions such as which channels absorb the budget in successful
scanning evasions versus stalled flood attempts.

Feature metadata is derived from ``netStat().getNetStatHeaders()`` so the
100-D map has a single source of truth.  The script writes three artifacts:

* ``{prefix}_groups.csv`` -- long-format group metrics.
* ``{prefix}_features.csv`` -- per-feature metrics.
* ``{prefix}_summary.md`` -- human-readable summary tables.

Example:
    python scripts/feature_group_attribution.py \
        --eps 16 --samples 5000 --regimes scanning,flood \
        --attack wgan --seed 42
"""

import argparse
import csv
import os
import re
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "Kitsune-py"))

import run_pipeline as rp  # noqa: E402
from netStat import netStat  # noqa: E402
from src.utils.constraints import (  # noqa: E402
    COV_FEATURE_INDICES,
    IAT_STAT_INDICES,
    PCC_FEATURE_INDICES,
    SIZE_MEAN_INDICES,
)
from src.utils.metrics import wilson_interval  # noqa: E402

BLOCKS = ("MI", "HH", "HH_jit", "HpHp")
LAMBDAS = (5.0, 3.0, 1.0, 0.1, 0.01)
OUTCOMES = ("all", "success", "stall")

_HEADER_RE = re.compile(
    r"^(MI_dir|HH_jit|HH|HpHp)_([0-9.]+)_"
    r"(weight|mean|std|radius|magnitude|covariance|pcc)"
    r"(?:_0(?:_1)?)?$"
)
_STAT_ALIASES = {"covariance": "cov"}

GROUP_FIELDS = [
    "attack",
    "eps",
    "regime",
    "outcome",
    "scope",
    "group",
    "n_features",
    "n_samples",
    "successes",
    "success_rate_pct",
    "wilson_low_pct",
    "wilson_high_pct",
    "mean_abs_delta",
    "median_abs_delta",
    "iqr_abs_delta",
    "mean_signed_delta",
    "mean_abs_required",
    "median_abs_required",
    "iqr_abs_required",
    "l1_share",
    "l2_share",
    "saturation",
    "sign_match",
    "sign_pairs",
    "cosine",
    "achieved_required_ratio",
    "median_per_sample_ratio",
]

FEATURE_FIELDS = [
    "attack",
    "eps",
    "regime",
    "outcome",
    "feature_index",
    "feature_name",
    "block",
    "stat",
    "lambda",
    "n_samples",
    "mean_abs_delta",
    "median_abs_delta",
    "iqr_abs_delta",
    "mean_signed_delta",
    "mean_abs_required",
    "median_abs_required",
    "iqr_abs_required",
    "saturation",
    "argmax_fraction",
    "achieved_required_ratio",
]


@dataclass(frozen=True)
class FeatureMap:
    """Parsed 100-D AfterImage metadata."""

    names: List[str]
    blocks: np.ndarray
    stats: np.ndarray
    lambdas: np.ndarray


def build_feature_map() -> FeatureMap:
    """Builds and validates the feature map from the extractor headers."""
    headers = netStat().getNetStatHeaders()
    if len(headers) != 100:
        raise ValueError(f"Expected 100 AfterImage features, got {len(headers)}")

    blocks: List[str] = []
    stats: List[str] = []
    lambdas: List[float] = []
    for index, name in enumerate(headers):
        match = _HEADER_RE.match(name)
        if match is None:
            raise ValueError(f"Unrecognised AfterImage header at {index}: {name}")
        block = "MI" if match.group(1) == "MI_dir" else match.group(1)
        stat = _STAT_ALIASES.get(match.group(3), match.group(3))
        blocks.append(block)
        stats.append(stat)
        lambdas.append(float(match.group(2)))

    block_array = np.array(blocks)
    stat_array = np.array(stats)
    lambda_array = np.array(lambdas)

    cov_indices = [i for i, stat in enumerate(stat_array) if stat == "cov"]
    pcc_indices = [i for i, stat in enumerate(stat_array) if stat == "pcc"]
    size_mean_indices = [
        i
        for i, (block, stat) in enumerate(zip(block_array, stat_array))
        if stat == "mean" and block != "HH_jit"
    ]
    iat_indices = [
        i
        for i, (block, stat) in enumerate(zip(block_array, stat_array))
        if block == "HH_jit" and stat in ("mean", "std")
    ]

    if cov_indices != COV_FEATURE_INDICES:
        raise ValueError(f"Covariance map mismatch: {cov_indices}")
    if pcc_indices != PCC_FEATURE_INDICES:
        raise ValueError(f"PCC map mismatch: {pcc_indices}")
    if size_mean_indices != SIZE_MEAN_INDICES:
        raise ValueError(f"Size-mean map mismatch: {size_mean_indices}")
    if sorted(iat_indices) != sorted(IAT_STAT_INDICES):
        raise ValueError(f"IAT map mismatch: {iat_indices}")

    return FeatureMap(
        names=headers,
        blocks=block_array,
        stats=stat_array,
        lambdas=lambda_array,
    )


def kind_masks(feature_map: FeatureMap) -> Dict[str, np.ndarray]:
    """Returns the disjoint statistic-group masks used in the summary."""
    weights = feature_map.stats == "weight"
    jitter = (feature_map.blocks == "HH_jit") & np.isin(
        feature_map.stats, ["mean", "std"]
    )
    size_std = (feature_map.stats == "std") & (feature_map.blocks != "HH_jit")
    size_mean = (feature_map.stats == "mean") & (feature_map.blocks != "HH_jit")
    corr = np.isin(feature_map.stats, ["cov", "pcc"])
    radius = feature_map.stats == "radius"
    magnitude = feature_map.stats == "magnitude"
    masks = {
        "rate": weights,
        "jitter": jitter,
        "size_std": size_std,
        "jitter+size_std": jitter | size_std,
        "size_mean": size_mean,
        "corr": corr,
        "radius": radius,
        "magnitude": magnitude,
    }
    disjoint = weights | jitter | size_std | size_mean | corr | radius | magnitude
    if int(disjoint.sum()) != 100:
        raise ValueError("Statistic groups do not partition the 100 features")
    return masks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps", type=float, default=16.0)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--regimes", default="scanning,flood")
    parser.add_argument(
        "--attack",
        choices=["wgan", "wgan_best_of_k", "pgd", "fgsm", "deepfool"],
        default="wgan",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Generator checkpoint; defaults to the epsilon-keyed file.",
    )
    parser.add_argument("--checkpoint_dir", default="data/attack_samples")
    parser.add_argument(
        "--model_path", default="data/processed/kitsune_mirai_model.pkl"
    )
    parser.add_argument(
        "--threshold_config", default="data/processed/threshold_config.yaml"
    )
    parser.add_argument("--features_path", default="data/processed/mirai_features.npy")
    parser.add_argument("--labels_path", default="data/raw/mirai_labels.csv")
    parser.add_argument("--output_dir", default="reports")
    parser.add_argument("--prefix", default="feature_attribution")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--pgd_steps", type=int, default=50)
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--device", default=None)
    return parser


def _parse_regimes(text: str) -> List[str]:
    regimes = [part.strip() for part in text.split(",") if part.strip()]
    if not regimes:
        raise ValueError("--regimes must contain at least one regime")
    for regime in regimes:
        if regime not in ("scanning", "flood"):
            raise ValueError(f"Unknown regime: {regime}")
    return regimes


def _components(args: argparse.Namespace, device: torch.device) -> Tuple[Any, ...]:
    namespace = SimpleNamespace(
        model_path=args.model_path,
        threshold_config=args.threshold_config,
        features_path=args.features_path,
        labels_path=args.labels_path,
        batch_size=args.batch_size,
    )
    return rp.load_pipeline_components(namespace, device)


def _load_generator(
    args: argparse.Namespace, device: torch.device
) -> Tuple[Optional[Any], Optional[str]]:
    if args.attack not in ("wgan", "wgan_best_of_k"):
        return None, None
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = os.path.join(args.checkpoint_dir, rp.checkpoint_names(args.eps)[0])
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Generator checkpoint not found: {checkpoint}")
    generator, _ = rp._load_generator(checkpoint, "additive", device, args.eps)
    return generator, checkpoint


def _run_attack(
    args: argparse.Namespace,
    model: Any,
    evaluator: Any,
    generator: Optional[Any],
    x: torch.Tensor,
) -> torch.Tensor:
    if args.attack == "wgan":
        if generator is None:
            raise RuntimeError("WGAN attack requires a generator checkpoint")
        with torch.no_grad():
            return generator.mutate_raw(
                x,
                evaluator.norm_min,
                evaluator.scales,
                eps=args.eps,
                mode="additive",
            )
    if args.attack == "wgan_best_of_k":
        if generator is None:
            raise RuntimeError("best-of-k requires a generator checkpoint")
        x_adv, _, _ = rp.wgan_best_of_k(
            generator,
            model,
            x,
            evaluator.theta,
            evaluator.norm_min,
            evaluator.scales,
            eps=args.eps,
            mode="additive",
            max_retries=args.retries,
        )
        return x_adv
    if args.attack == "pgd":
        x_adv, _ = rp.pgd_attack(
            model=model,
            x=x,
            theta=evaluator.theta,
            scales=evaluator.scales,
            eps=args.eps,
            alpha=args.eps / 10.0,
            num_steps=args.pgd_steps,
            manifold_projection=False,
            norm_min=evaluator.norm_min,
            norm_max=evaluator.norm_max,
        )
        return x_adv
    if args.attack == "fgsm":
        x_adv, _ = rp.fgsm_attack(
            model=model, x=x, eps=args.eps, scales=evaluator.scales
        )
        return x_adv
    if args.attack == "deepfool":
        x_adv, _, _ = rp.deepfool_attack(
            model=model,
            x=x,
            theta=evaluator.theta,
            scales=evaluator.scales,
            max_iter=50,
            step_size=0.1,
            max_eps=args.eps,
        )
        return x_adv
    raise ValueError(f"Unsupported attack: {args.attack}")


def _metrics(
    abs_delta: np.ndarray,
    signed_delta: np.ndarray,
    abs_required: np.ndarray,
    signed_required: np.ndarray,
    row_mask: np.ndarray,
    feature_mask: np.ndarray,
    eps: float,
) -> Optional[Dict[str, Any]]:
    """Computes group metrics for one regime/outcome/feature subset."""
    n_samples = int(row_mask.sum())
    if n_samples == 0 or not bool(feature_mask.any()):
        return None

    delta = abs_delta[row_mask][:, feature_mask]
    signed = signed_delta[row_mask][:, feature_mask]
    required = abs_required[row_mask][:, feature_mask]
    required_signed = signed_required[row_mask][:, feature_mask]
    all_delta = abs_delta[row_mask]

    total_l1 = all_delta.sum(axis=1)
    total_l2 = np.square(all_delta).sum(axis=1)
    l1_share = float(np.mean(delta.sum(axis=1) / np.maximum(total_l1, 1e-12)))
    l2_share = float(
        np.mean(np.square(delta).sum(axis=1) / np.maximum(total_l2, 1e-12))
    )

    sign_pairs = np.abs(required_signed) > 0.1
    if bool(sign_pairs.any()):
        sign_match = float(
            np.mean(np.sign(signed[sign_pairs]) == np.sign(required_signed[sign_pairs]))
        )
        sign_count = int(sign_pairs.sum())
    else:
        sign_match = float("nan")
        sign_count = 0

    numerator = (signed * required_signed).sum(axis=1)
    denominator = np.linalg.norm(signed, axis=1) * np.linalg.norm(
        required_signed, axis=1
    )
    cosine = float(np.mean(numerator / np.maximum(denominator, 1e-12)))

    per_sample_ratio = delta.sum(axis=1) / np.maximum(required.sum(axis=1), 1e-12)
    return {
        "n_features": int(feature_mask.sum()),
        "n_samples": n_samples,
        "mean_abs_delta": float(delta.mean()),
        "median_abs_delta": float(np.median(delta)),
        "iqr_abs_delta": float(np.percentile(delta, 75) - np.percentile(delta, 25)),
        "mean_signed_delta": float(signed.mean()),
        "mean_abs_required": float(required.mean()),
        "median_abs_required": float(np.median(required)),
        "iqr_abs_required": float(
            np.percentile(required, 75) - np.percentile(required, 25)
        ),
        "l1_share": l1_share,
        "l2_share": l2_share,
        "saturation": float(np.mean(delta >= 0.99 * eps)),
        "sign_match": sign_match,
        "sign_pairs": sign_count,
        "cosine": cosine,
        "achieved_required_ratio": float(delta.sum() / max(required.sum(), 1e-12)),
        "median_per_sample_ratio": float(np.median(per_sample_ratio)),
    }


def _group_specs(feature_map: FeatureMap) -> List[Tuple[str, str, np.ndarray]]:
    masks = kind_masks(feature_map)
    specs: List[Tuple[str, str, np.ndarray]] = [
        ("all", "all", np.ones(100, dtype=bool))
    ]
    for block in BLOCKS:
        specs.append(("block", block, feature_map.blocks == block))
    for name, mask in masks.items():
        specs.append(("kind", name, mask))
    for lam in LAMBDAS:
        label = f"{lam:g}"
        specs.append(
            (
                "rate_window",
                label,
                masks["rate"] & (feature_map.lambdas == lam),
            )
        )
        specs.append(
            (
                "jitter_window",
                label,
                masks["jitter"] & (feature_map.lambdas == lam),
            )
        )
        specs.append(
            (
                "size_std_window",
                label,
                masks["size_std"] & (feature_map.lambdas == lam),
            )
        )
    return specs


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        return round(value, 6)
    return value


def _write_csv(
    path: str, fieldnames: Sequence[str], rows: List[Dict[str, Any]]
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _rounded(row[key]) for key in fieldnames})


def _markdown(headers: Sequence[str], rows: List[Sequence[Any]]) -> List[str]:
    def cell(value: Any) -> str:
        # Pipe characters inside a cell (e.g. "mean |delta|") must be escaped
        # or they are parsed as extra columns.
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(cell(header) for header in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return lines


def _lookup(
    rows: List[Dict[str, Any]],
    regime: str,
    outcome: str,
    scope: str,
    group: str,
) -> Optional[Dict[str, Any]]:
    for row in rows:
        if (
            row["regime"] == regime
            and row["outcome"] == outcome
            and row["scope"] == scope
            and row["group"] == group
        ):
            return row
    return None


def _write_summary(
    path: str,
    args: argparse.Namespace,
    theta: float,
    checkpoint: Optional[str],
    group_rows: List[Dict[str, Any]],
    feature_rows: List[Dict[str, Any]],
    regime_stats: Dict[str, Tuple[int, int]],
) -> None:
    lines = [
        "# AfterImage Feature-Group Attribution",
        "",
        "Generated by `scripts/feature_group_attribution.py`.",
        "",
        f"- Attack: `{args.attack}`, epsilon: {args.eps:g}, seed: {args.seed}",
        f"- Samples per regime: {args.samples:,} detected evaluation-split packets",
        f"- Threshold: theta = {theta:.6f}",
        f"- Checkpoint: `{checkpoint or 'n/a'}`",
        "",
        "Normalised displacement is `|x_adv - x_orig| / scales`; required",
        "displacement is the per-feature move into the benign envelope,",
        "`|clamp(x_orig, benign_min, benign_max) - x_orig| / scales`.",
        "Outcome groups are conditioned on post-attack RMSE; `all` is unselected.",
        "",
        "## Outcome counts",
        "",
    ]
    outcome_table = []
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        successes, total = regime_stats[regime]
        low, high = wilson_interval(successes, total)
        outcome_table.append(
            [
                regime,
                successes,
                total - successes,
                f"{100.0 * successes / max(total, 1):.2f}% "
                f"[{100.0 * low:.2f}–{100.0 * high:.2f}%]",
            ]
        )
    lines.extend(
        _markdown(
            ["Regime", "Successes", "Stalls", "ASR_cond (95% CI)"],
            outcome_table,
        )
    )

    lines.extend(
        [
            "",
            "## Energy by statistic group",
            "",
        ]
    )
    group_table = []
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        for outcome in OUTCOMES:
            rate = _lookup(group_rows, regime, outcome, "kind", "rate")
            other = _lookup(group_rows, regime, outcome, "kind", "jitter+size_std")
            if rate is None or other is None:
                continue
            group_table.append(
                [
                    regime,
                    outcome,
                    rate["n_samples"],
                    f"{100.0 * rate['l1_share']:.1f}%",
                    f"{100.0 * other['l1_share']:.1f}%",
                    f"{100.0 * rate['l2_share']:.1f}%",
                    f"{rate['mean_abs_delta']:.2f}",
                ]
            )
    lines.extend(
        _markdown(
            [
                "Regime",
                "Outcome",
                "n",
                "Rate L1",
                "Jitter+size-std L1",
                "Rate L2",
                "Rate mean |delta|",
            ],
            group_table,
        )
    )

    lines.extend(
        [
            "",
            "## Packet-rate windows",
            "",
            "Higher lambda decays faster (shorter window); lower lambda keeps a",
            "longer history. Saturation is the fraction of entries at >= 0.99 epsilon.",
            "",
        ]
    )
    window_table = []
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        for outcome in OUTCOMES:
            for lam in LAMBDAS:
                row = _lookup(group_rows, regime, outcome, "rate_window", f"{lam:g}")
                if row is None:
                    continue
                window_table.append(
                    [
                        regime,
                        outcome,
                        f"{lam:g}",
                        f"{row['mean_abs_delta']:.3f}",
                        f"{row['mean_abs_required']:.3f}",
                        f"{row['achieved_required_ratio']:.3f}",
                        f"{100.0 * row['saturation']:.1f}%",
                    ]
                )
    lines.extend(
        _markdown(
            [
                "Regime",
                "Outcome",
                "lambda",
                "mean |delta|",
                "mean required",
                "achieved/required",
                "saturation",
            ],
            window_table,
        )
    )

    lines.extend(
        [
            "",
            "## Direction alignment (packet-rate channels)",
            "",
        ]
    )
    direction_table = []
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        for outcome in OUTCOMES:
            rate = _lookup(group_rows, regime, outcome, "kind", "rate")
            if rate is None:
                continue
            direction_table.append(
                [
                    regime,
                    outcome,
                    (
                        f"{100.0 * rate['sign_match']:.1f}%"
                        if rate["sign_match"] != ""
                        else "n/a"
                    ),
                    f"{rate['cosine']:.3f}",
                ]
            )
    lines.extend(
        _markdown(["Regime", "Outcome", "Sign match", "Cosine"], direction_table)
    )

    lines.extend(
        [
            "",
            "## Largest per-feature displacements",
            "",
        ]
    )
    top_table = []
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        for outcome in OUTCOMES:
            rows = [
                row
                for row in feature_rows
                if row["regime"] == regime and row["outcome"] == outcome
            ]
            rows.sort(key=lambda row: row["mean_abs_delta"], reverse=True)
            for row in rows[:6]:
                top_table.append(
                    [
                        regime,
                        outcome,
                        row["feature_name"],
                        f"{row['mean_abs_delta']:.3f}",
                        f"{row['mean_abs_required']:.3f}",
                        f"{100.0 * row['saturation']:.1f}%",
                    ]
                )
    lines.extend(
        _markdown(
            [
                "Regime",
                "Outcome",
                "Feature",
                "mean |delta|",
                "mean required",
                "saturation",
            ],
            top_table,
        )
    )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `all` is the unselected anchor; `success` and `stall` are",
            "  conditioned on the post-attack RMSE.",
            "- Flood successes can be a small cell (tens of packets), so their",
            "  per-feature means are noisier than the stall rows.",
            "- The required displacement is the clamp target, not a proven",
            "  minimal L-infinity attack. It is used as an interpretable",
            "  distance-to-envelope proxy.",
            "",
        ]
    )

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    args = _parser().parse_args()
    regimes = _parse_regimes(args.regimes)
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    if args.eps <= 0:
        raise ValueError("--eps must be positive")

    feature_map = build_feature_map()
    specs = _group_specs(feature_map)
    features = list(range(100))

    rp.seed_everything(args.seed)
    device = rp.get_device(args.device)
    model, theta, feats_mmap, evaluator = _components(args, device)
    generator, checkpoint = _load_generator(args, device)

    group_rows: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, Any]] = []
    regime_stats: Dict[str, Tuple[int, int]] = {}

    for regime in regimes:
        print(f"[*] Regime: {regime.upper()}")
        x_orig, _ = rp.get_detected_attack_sample(
            feats_mmap,
            evaluator,
            args.samples,
            device,
            phase=regime,
            return_indices=True,
            labels_path=args.labels_path,
        )
        rp.seed_everything(args.seed)
        x_adv = _run_attack(args, model, evaluator, generator, x_orig)

        scales = torch.clamp(evaluator.scales, min=1e-8)
        rmse_adv = evaluator.score_batches(x_adv)
        success = rmse_adv <= evaluator.theta
        signed_delta = ((x_adv - x_orig) / scales).cpu().numpy()
        abs_delta = np.abs(signed_delta)

        x_req = rp.envelope_projection(x_orig, evaluator.norm_min, evaluator.norm_max)
        signed_required = ((x_req - x_orig) / scales).cpu().numpy()
        abs_required = np.abs(signed_required)

        total = int(success.size)
        successes = int(success.sum())
        regime_stats[regime] = (successes, total)
        low, high = wilson_interval(successes, total)
        print(
            f"    {successes}/{total} evaded "
            f"({100.0 * successes / max(total, 1):.2f}% "
            f"[{100.0 * low:.2f}-{100.0 * high:.2f}%])"
        )

        outcome_masks = {
            "all": np.ones(total, dtype=bool),
            "success": success,
            "stall": ~success,
        }
        for outcome in OUTCOMES:
            row_mask = outcome_masks[outcome]
            for scope, group, feature_mask in specs:
                metrics = _metrics(
                    abs_delta,
                    signed_delta,
                    abs_required,
                    signed_required,
                    row_mask,
                    feature_mask,
                    args.eps,
                )
                if metrics is None:
                    continue
                group_rows.append(
                    {
                        "attack": args.attack,
                        "eps": args.eps,
                        "regime": regime,
                        "outcome": outcome,
                        "scope": scope,
                        "group": group,
                        "successes": successes,
                        "success_rate_pct": 100.0 * successes / max(total, 1),
                        "wilson_low_pct": 100.0 * low,
                        "wilson_high_pct": 100.0 * high,
                        **metrics,
                    }
                )

            if not bool(row_mask.any()):
                continue
            feature_argmax = abs_delta[row_mask].argmax(axis=1)
            for index in features:
                single = np.zeros(100, dtype=bool)
                single[index] = True
                metrics = _metrics(
                    abs_delta,
                    signed_delta,
                    abs_required,
                    signed_required,
                    row_mask,
                    single,
                    args.eps,
                )
                if metrics is None:
                    continue
                feature_rows.append(
                    {
                        "attack": args.attack,
                        "eps": args.eps,
                        "regime": regime,
                        "outcome": outcome,
                        "feature_index": index,
                        "feature_name": feature_map.names[index],
                        "block": str(feature_map.blocks[index]),
                        "stat": str(feature_map.stats[index]),
                        "lambda": float(feature_map.lambdas[index]),
                        "argmax_fraction": float(np.mean(feature_argmax == index)),
                        **metrics,
                    }
                )
        torch.cuda.empty_cache()

    os.makedirs(args.output_dir, exist_ok=True)
    groups_path = os.path.join(args.output_dir, f"{args.prefix}_groups.csv")
    features_path = os.path.join(args.output_dir, f"{args.prefix}_features.csv")
    summary_path = os.path.join(args.output_dir, f"{args.prefix}_summary.md")
    _write_csv(groups_path, GROUP_FIELDS, group_rows)
    _write_csv(features_path, FEATURE_FIELDS, feature_rows)
    _write_summary(
        summary_path,
        args,
        theta,
        checkpoint,
        group_rows,
        feature_rows,
        regime_stats,
    )
    print(f"[+] Wrote {groups_path}")
    print(f"[+] Wrote {features_path}")
    print(f"[+] Wrote {summary_path}")


if __name__ == "__main__":
    main()
