#!/usr/bin/env python3
"""Builds the strict epsilon = 2.0 comparison table.

Only methods whose *per-sample* realised L-infinity satisfies
``|x_adv - x_orig| <= 2.0 * scales`` are included. Reports raw counts and
Wilson 95% intervals on the detected evaluation-split sample.

Writes ``reports/strict_eps2_table.md`` and prints the same table.
"""

import argparse
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, Tuple

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import run_pipeline as rp  # noqa: E402
from src.utils.metrics import wilson_interval  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--eps", type=float, default=2.0)
    parser.add_argument(
        "--pgd_step",
        type=float,
        default=None,
        help="PGD step size; defaults to eps / 10.",
    )
    parser.add_argument(
        "--regimes", default="scanning,flood", help="Comma-separated regimes."
    )
    parser.add_argument("--output_dir", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _components(seed: int) -> Tuple[Any, float, Any, Any]:
    args = SimpleNamespace(
        config="configs/kitsune_config.yaml",
        wgan_config="configs/wgan_config.yaml",
        threshold_config="data/processed/threshold_config.yaml",
        features_path="data/processed/mirai_features.npy",
        labels_path="data/raw/mirai_labels.csv",
        model_path="data/processed/kitsune_mirai_model.pkl",
        output_dir="reports",
        checkpoint_dir="data/attack_samples",
        samples=1000,
        attack_phase="both",
        seed=seed,
        batch_size=256,
        eps=2.0,
        device=None,
    )
    device = rp.get_device(None)
    model, theta, feats, evaluator = rp.load_pipeline_components(args, device)
    return model, theta, feats, evaluator


def _evaluate(
    name: str,
    x_orig: torch.Tensor,
    x_adv: torch.Tensor,
    evaluator: Any,
    eps: float,
    attempts: float = 1.0,
) -> Dict[str, Any]:
    res = evaluator.evaluate_evasion(
        x_orig=x_orig,
        x_adv=x_adv,
        num_pre_evaded=evaluator.num_pre_evaded,
        total_attack_population=evaluator.total_attack_population,
    )
    max_linf = float(res["perturbation_distances"]["max_linf"])
    if max_linf > eps + 1e-4:
        raise ValueError(f"{name} violates the L_inf budget: max={max_linf}")
    successes = int(res["num_successfully_evaded"])
    total = int(res["num_detected_evaluated"])
    lower, upper = wilson_interval(successes, total)
    return {
        "method": name,
        "successes": successes,
        "total": total,
        "asr": res["conditional_asr_pct"],
        "low": lower * 100.0,
        "high": upper * 100.0,
        "er": res["overall_evasion_rate_pct"],
        "mean_linf": res["perturbation_distances"]["mean_linf"],
        "max_linf": max_linf,
        "attempts": attempts,
    }


def _row(result: Dict[str, Any]) -> str:
    return (
        f"| {result['method']} | {result['successes']}/{result['total']} | "
        f"{result['asr']:.2f}% [{result['low']:.2f}–{result['high']:.2f}%] | "
        f"{result['er']:.2f}% | {result['mean_linf']:.4f} | "
        f"{result['max_linf']:.4f} |"
    )


def main() -> None:
    args = _parser().parse_args()
    if args.pgd_step is None:
        args.pgd_step = args.eps / 10.0

    rp.seed_everything(args.seed)
    model, theta, feats, evaluator = _components(args.seed)
    generator, gen_eps = rp._load_generator(
        os.path.join("data/attack_samples", "wgan_generator.pt"),
        "additive",
        evaluator.device,
        args.eps,
    )

    lines = [
        "# Strict L-infinity <= 2.0 comparison",
        "",
        f"Detected evaluation-split packets, N = {args.samples:,} per regime. "
        f"FGSM eps = {args.eps:g}; PGD-50 step = {args.pgd_step:g}; "
        f"DeepFool bounded at {args.eps:g}; WGAN checkpoint eps = {gen_eps:g}.",
        "Every row asserts per-sample max L-infinity within the budget.",
        "",
    ]

    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        mal = rp.get_detected_attack_sample(
            feats,
            evaluator,
            args.samples,
            evaluator.device,
            phase=regime,
            labels_path="data/raw/mirai_labels.csv",
        )

        x, _ = rp.fgsm_attack(model=model, x=mal, eps=args.eps, scales=evaluator.scales)
        fgsm = _evaluate("FGSM", mal, x, evaluator, args.eps)

        x, _ = rp.pgd_attack(
            model=model,
            x=mal,
            theta=theta,
            scales=evaluator.scales,
            eps=args.eps,
            alpha=args.pgd_step,
            num_steps=50,
            manifold_projection=False,
            norm_min=evaluator.norm_min,
            norm_max=evaluator.norm_max,
        )
        pgd = _evaluate("PGD-50 box", mal, x, evaluator, args.eps)

        x, _, _ = rp.deepfool_attack(
            model=model,
            x=mal,
            theta=theta,
            scales=evaluator.scales,
            max_iter=50,
            step_size=0.1,
            max_eps=args.eps,
        )
        deepfool = _evaluate("DeepFool bounded", mal, x, evaluator, args.eps)

        with torch.no_grad():
            x = generator.mutate_raw(
                mal,
                evaluator.norm_min,
                evaluator.scales,
                eps=gen_eps,
                mode="additive",
            )
        wgan1 = _evaluate("WGAN 1 draw", mal, x, evaluator, args.eps)

        x, _, attempts = rp.wgan_best_of_k(
            generator,
            model,
            mal,
            theta,
            evaluator.norm_min,
            evaluator.scales,
            eps=gen_eps,
            mode="additive",
            max_retries=10,
        )
        wgank = _evaluate(
            "WGAN best-of-10",
            mal,
            x,
            evaluator,
            args.eps,
            float(attempts.float().mean().item()),
        )

        results = [fgsm, pgd, deepfool, wgan1, wgank]
        lines.extend(
            [
                f"## {regime.capitalize()}",
                "",
                "| Method | Evaded | ASR_cond (95% CI) | ER_total | Mean L∞ | Max L∞ |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        lines.extend(_row(result) for result in results)
        lines.append("")

    table = "\n".join(lines)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "strict_eps2_table.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)
    print(f"[+] Saved strict table to: {path}")


if __name__ == "__main__":
    main()
