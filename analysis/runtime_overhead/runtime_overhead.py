#!/usr/bin/env python3
"""Reproducible runtime-latency and query-overhead benchmark.

This script measures the inference cost of the thesis attack implementations and
their defender query footprint.  It is self-contained under
``analysis/runtime_overhead`` and writes only to its own ``outputs`` directory.
It does not train a model, alter a checkpoint, or change any split.

Attack set
----------
One fixed, uniformly sampled set of 1,024 baseline-detected scanning packets
from the held-out eval split (``(index - 121621) % 3 == 1``).  The same tensor,
preloaded on the GPU, is reused by every attack and timing pass.  The streaming
mode uses the first 200 packets of that fixed sample, repeated five times
(1,000 per-packet timings).  The streaming subset is nested inside the batched
sample.

Attack configuration
--------------------
* FGSM: eps = 2.0, one gradient step.
* PGD-50: eps = 2.0, alpha = eps / 10, 50 steps.
* DeepFool: at most 50 iterations, step 0.1, max eps = 2.0.
* WGAN 1-draw: additive checkpoint at eps = 16.0, one draw plus one final
  defender score.
* WGAN best-of-10: the same checkpoint, retry until each packet evades or 10
  draws have been attempted.

Query accounting
----------------
Per packet:

* Clean: 1 defender forward, 0 backward, 0 generator.
* FGSM: 2 defender forwards, 1 defender backward, 0 generator.
* PGD-50: 51 defender forwards, 50 defender backwards, 0 generator.
* DeepFool: ``1 + i`` defender forwards and ``i`` defender backwards, where
  ``i`` is the number of completed iterations.  Streaming runs are per packet;
  batched runs stop early only when every packet in the batch has evaded.
* WGAN 1-draw: 1 defender forward (final score), 0 backward, 1 generator.
  A generator-only submetric reports 0 defender forwards.
* WGAN best-of-10: ``d`` defender forwards and ``d`` generator draws for ``d``
  sampled attempts, with 0 defender backwards.  Batched runs also stop early
  when every packet in the batch has evaded.

Query counts and query break-even are measured in the streaming
batch-size-1 pass; batched timing is reported separately.

Timing
------
Batched throughput uses 256-packet batches and CUDA events plus synchronized
wall clock.  Streaming wall clock is the primary per-packet metric because it
includes Python/autograd dispatch overhead.  A separate CUDA-event pass records
elapsed device-stream time from the first kernel to the last; for multi-step
attacks it can include idle gaps between kernel launches and is not pure kernel
compute time.  Warmups, disk I/O, and host-to-device copies are excluded.
Latency distributions are medians over five repeats unless stated otherwise;
cumulative totals and crossover arithmetic use per-packet means.

Training provenance
-------------------
The WGAN training timer includes the ten epoch loops and the per-epoch 1,000
packet selection holdout, but excludes initial data loading and the final test.
The timed segment consumes 109,840 defender forwards and 99,840 defender
backwards; the full ``train_loop`` call consumes 137,840 forwards and 99,840
backwards.  The five recorded 10-epoch wall times are 80.56, 84.93, 97.51,
101.81, and 102.80 seconds; 97.51 seconds is the median.  The 84.93 second run
is the eps = 16 run and 97.51 seconds is the primary conservative point estimate
for wall-clock break-even.  The JSON summaries do not store wall time, so these
values come from the recorded run logs on the same host and GPU.

No LaTeX is emitted.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Kitsune-py"))

import run_pipeline as rp  # noqa: E402
from src.utils.data_splits import (  # noqa: E402
    ATTACK_START,
    TOTAL_ATTACKS,
    attack_indices_for_split,
)
from src.utils.metrics import format_markdown_table  # noqa: E402

SCAN_OFFSET_LIMIT = 20_000
EXPECTED_SCANNING_EVAL = 6_667
EXPECTED_BASELINE_DETECTED_SCANNING = 5_462
PROJECTION_N = (1_000, 10_000, 214_172, TOTAL_ATTACKS)

TRAINING_EPOCHS = 10
TRAINING_BATCH_SIZE = 128
TRAINING_SAMPLES = 10_000
TRAINING_BATCHES_PER_EPOCH = TRAINING_SAMPLES // TRAINING_BATCH_SIZE
TRAINING_SAMPLES_PER_EPOCH = TRAINING_BATCHES_PER_EPOCH * TRAINING_BATCH_SIZE
TRAINING_SAMPLES_DROPPED_PER_EPOCH = TRAINING_SAMPLES - TRAINING_SAMPLES_PER_EPOCH
SELECTION_HOLDOUT = 1_000

TRAIN_TIMED_FORWARD = (
    TRAINING_EPOCHS * TRAINING_SAMPLES_PER_EPOCH + TRAINING_EPOCHS * SELECTION_HOLDOUT
)
TRAIN_TIMED_BACKWARD = TRAINING_EPOCHS * TRAINING_SAMPLES_PER_EPOCH
TRAIN_FULL_FORWARD = TRAIN_TIMED_FORWARD + 20_000 + 6_000 + 2_000
TRAIN_FULL_BACKWARD = TRAIN_TIMED_BACKWARD

# Ten-epoch runs recorded on the same host and GPU.  Epsilon does not change the
# WGAN graph, so the spread is WSL2/GPU-run variance rather than model size.
TRAINING_SECONDS_BY_EPS: Dict[float, float] = {
    1.0: 101.81,
    2.0: 80.56,
    4.0: 102.80,
    8.0: 97.51,
    16.0: 84.93,
}
TRAINING_TIME_MEDIAN = float(np.median(list(TRAINING_SECONDS_BY_EPS.values())))
TRAINING_TIME_RANGE_LOW = min(TRAINING_SECONDS_BY_EPS.values())
TRAINING_TIME_RANGE_HIGH = max(TRAINING_SECONDS_BY_EPS.values())

TRAINING_SUMMARY_FILES: Dict[float, str] = {
    1.0: "reports/wgan_training_summary_eps1.0.json",
    2.0: "reports/wgan_training_summary.json",
    4.0: "reports/wgan_training_summary_eps4.0.json",
    8.0: "reports/wgan_training_summary_eps8.0.json",
    16.0: "reports/wgan_training_summary_eps16.0.json",
}

ATTACK_METHODS: Tuple[str, ...] = (
    "Clean baseline",
    "FGSM",
    "PGD-50",
    "DeepFool bounded",
    "WGAN 1-draw",
    "WGAN best-of-10",
)
GRADIENT_METHODS: Tuple[str, ...] = ("FGSM", "PGD-50", "DeepFool bounded")
WGAN_VARIANTS: Tuple[str, ...] = ("WGAN 1-draw", "WGAN best-of-10")
TIMING_MODES: Tuple[str, ...] = ("batched_amortized", "stream_wall_mean")

SERIES_COLORS: Tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BAR_COLOR = "#257de0"


@dataclass
class AttackOutput:
    """Minimal attack output: RMSE plus optional stochastic counters."""

    rmse: torch.Tensor
    attempts: Optional[torch.Tensor] = None
    iterations: int = 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        default="analysis/runtime_overhead/outputs",
        help="Directory for CSV/Markdown/figure outputs.",
    )
    parser.add_argument("--features_path", default="data/processed/mirai_features.npy")
    parser.add_argument("--labels_path", default="data/raw/mirai_labels.csv")
    parser.add_argument(
        "--model_path", default="data/processed/kitsune_mirai_model.pkl"
    )
    parser.add_argument(
        "--threshold_config", default="data/processed/threshold_config.yaml"
    )
    parser.add_argument("--checkpoint_dir", default="data/attack_samples")
    parser.add_argument("--wgan_eps", type=float, default=16.0)
    parser.add_argument("--wgan_retries", type=int, default=10)
    parser.add_argument("--samples", type=int, default=1_024)
    parser.add_argument("--stream_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fgsm_eps", type=float, default=2.0)
    parser.add_argument("--pgd_eps", type=float, default=2.0)
    parser.add_argument("--pgd_steps", type=int, default=50)
    parser.add_argument("--deepfool_steps", type=int, default=50)
    parser.add_argument("--deepfool_step", type=float, default=0.1)
    parser.add_argument("--deepfool_max_eps", type=float, default=2.0)
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device; defaults to CUDA when available.",
    )
    return parser


def _rooted(path: str) -> str:
    value = Path(path)
    return str(value if value.is_absolute() else ROOT / value)


def _method_label(method: str, args: argparse.Namespace) -> str:
    """Render an internal method key using the configured step/retry counts."""
    if method == "PGD-50":
        return f"PGD-{args.pgd_steps}"
    if method == "WGAN best-of-10":
        return f"WGAN best-of-{args.wgan_retries}"
    return method


def _recorded_training_seconds(eps: float) -> float:
    """Return the recorded wall time for an epsilon within tolerance."""
    for value, seconds in TRAINING_SECONDS_BY_EPS.items():
        if np.isclose(eps, value, rtol=0.0, atol=1e-12):
            return seconds
    raise ValueError(f"No recorded training time for eps={eps:g}")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _finite(value: float, digits: int = 6) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def _fmt_packets(value: float) -> str:
    """Format an integer packet count with thousands separators."""
    return "n/a" if not np.isfinite(value) else f"{int(round(value)):,}"


def _csv_cell(value: Any) -> Any:
    if isinstance(value, float):
        return "n/a" if not np.isfinite(value) else f"{value:.6f}"
    return value


def _write_csv(
    path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows([[_csv_cell(value) for value in row] for row in rows])


def _stats(values: Sequence[float]) -> Dict[str, float]:
    """Return median/mean/std/percentile summaries, or NaNs for no samples."""
    keys = (
        "n",
        "p50",
        "p95",
        "p99",
        "mean",
        "std",
        "iqr",
        "min",
        "max",
    )
    arr = np.asarray(
        [float(value) for value in values if np.isfinite(float(value))],
        dtype=float,
    )
    if arr.size == 0:
        return {key: float("nan") for key in keys}

    q25, q50, q75, q95, q99 = np.percentile(arr, [25, 50, 75, 95, 99])
    return {
        "n": float(arr.size),
        "p50": float(q50),
        "p95": float(q95),
        "p99": float(q99),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _count_stats(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {
            "p50": float("nan"),
            "mean": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "p50": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _ceil_div(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return float("nan")
    if denominator <= 0.0:
        return float("nan")
    return int(math.ceil(numerator / denominator))


def _query_arrays(
    method: str,
    n: int,
    args: argparse.Namespace,
    attempts: Optional[np.ndarray] = None,
    iterations: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-packet query arrays after the timed block has finished."""
    zeros = np.zeros(n, dtype=np.int64)
    if method == "Clean baseline":
        return np.ones(n, dtype=np.int64), zeros, zeros, zeros
    if method == "FGSM":
        return np.full(n, 2, dtype=np.int64), np.ones(n, dtype=np.int64), zeros, zeros
    if method == "PGD-50":
        steps = int(args.pgd_steps)
        return (
            np.full(n, steps + 1, dtype=np.int64),
            np.full(n, steps, dtype=np.int64),
            zeros,
            np.full(n, steps, dtype=np.int64),
        )
    if method == "DeepFool bounded":
        if iterations is None:
            raise ValueError("DeepFool requires measured iteration counts")
        return iterations + 1, iterations.copy(), zeros, iterations.copy()
    if method == "WGAN 1-draw":
        return (
            np.ones(n, dtype=np.int64),
            zeros,
            np.ones(n, dtype=np.int64),
            np.ones(n, dtype=np.int64),
        )
    if method == "WGAN best-of-10":
        if attempts is None:
            raise ValueError("WGAN best-of-k requires measured draw counts")
        return attempts.copy(), zeros, attempts.copy(), attempts.copy()
    raise ValueError(f"Unknown attack method: {method!r}")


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
        eps=args.wgan_eps,
        device=args.device,
    )
    model, theta, feats, evaluator = rp.load_pipeline_components(component_args, device)
    return model, theta, feats, evaluator, device


def _fixed_sample(
    feats: np.ndarray,
    labels_path: str,
    evaluator: Any,
    sample_size: int,
    seed: int,
) -> Tuple[np.ndarray, int, int, torch.Tensor]:
    """Draw one fixed sample of baseline-detected scanning eval packets."""
    labels = rp.load_labels(labels_path)
    eval_attacks = attack_indices_for_split(np.where(labels == 1)[0], "eval")
    scanning = eval_attacks[(eval_attacks - ATTACK_START) < SCAN_OFFSET_LIMIT]
    if scanning.size != EXPECTED_SCANNING_EVAL:
        raise AssertionError(
            f"Scanning eval count {scanning.size} != {EXPECTED_SCANNING_EVAL}"
        )

    scores = evaluator.score_batches(
        torch.from_numpy(np.asarray(feats[scanning], dtype=np.float32))
    )
    detected = scanning[scores > evaluator.theta]
    if detected.size != EXPECTED_BASELINE_DETECTED_SCANNING:
        raise AssertionError(
            f"Baseline-detected scanning count {detected.size} != "
            f"{EXPECTED_BASELINE_DETECTED_SCANNING}"
        )
    if sample_size > detected.size:
        raise ValueError(
            f"--samples={sample_size} exceeds the available cohort of "
            f"{detected.size} packets"
        )

    rng = np.random.default_rng(seed)
    positions = rng.choice(detected.size, size=sample_size, replace=False)
    selected = detected[positions]
    x = torch.from_numpy(np.asarray(feats[selected], dtype=np.float32))
    return selected, int(scanning.size), int(detected.size), x


def _run_attack(
    method: str,
    x: torch.Tensor,
    model: torch.nn.Module,
    evaluator: Any,
    generator: Optional[torch.nn.Module],
    theta: float,
    args: argparse.Namespace,
) -> AttackOutput:
    """Run one attack batch without allocating query-count arrays."""
    if method == "Clean baseline":
        with torch.no_grad():
            rmse = model(x)
        return AttackOutput(rmse)

    if method == "FGSM":
        _, rmse = rp.fgsm_attack(
            model=model,
            x=x,
            eps=args.fgsm_eps,
            scales=evaluator.scales,
        )
        return AttackOutput(rmse)

    if method == "PGD-50":
        _, rmse = rp.pgd_attack(
            model=model,
            x=x,
            theta=theta,
            scales=evaluator.scales,
            eps=args.pgd_eps,
            alpha=args.pgd_eps / 10.0,
            num_steps=args.pgd_steps,
            manifold_projection=False,
            norm_min=evaluator.norm_min,
            norm_max=evaluator.norm_max,
        )
        return AttackOutput(rmse, iterations=int(args.pgd_steps))

    if method == "DeepFool bounded":
        _, rmse, iterations = rp.deepfool_attack(
            model=model,
            x=x,
            theta=theta,
            scales=evaluator.scales,
            max_iter=args.deepfool_steps,
            step_size=args.deepfool_step,
            max_eps=args.deepfool_max_eps,
        )
        return AttackOutput(rmse, iterations=int(iterations))

    if generator is None:
        raise RuntimeError("A WGAN method requires a loaded generator")

    if method == "WGAN 1-draw":
        with torch.no_grad():
            x_adv = generator.mutate_raw(
                x,
                evaluator.norm_min,
                evaluator.scales,
                eps=args.wgan_eps,
                mode="additive",
            )
            rmse = model(x_adv)
        return AttackOutput(rmse)

    if method == "WGAN best-of-10":
        _, rmse, attempts = rp.wgan_best_of_k(
            generator,
            model,
            x,
            theta,
            evaluator.norm_min,
            evaluator.scales,
            eps=args.wgan_eps,
            mode="additive",
            max_retries=args.wgan_retries,
        )
        return AttackOutput(rmse, attempts=attempts)

    raise ValueError(f"Unknown attack method: {method!r}")


def _run_batched_once(
    method: str,
    x: torch.Tensor,
    batch_size: int,
    model: torch.nn.Module,
    evaluator: Any,
    generator: Optional[torch.nn.Module],
    theta: float,
    args: argparse.Namespace,
) -> None:
    for start in range(0, x.size(0), batch_size):
        _run_attack(
            method,
            x[start : start + batch_size],
            model,
            evaluator,
            generator,
            theta,
            args,
        )


def _cuda_event_ms(
    fn: Callable[[], Any],
    device: torch.device,
) -> float:
    """Measure elapsed CUDA-stream time from first to last kernel, in ms."""
    if device.type != "cuda":
        return float("nan")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _measure_batched(
    method: str,
    x: torch.Tensor,
    model: torch.nn.Module,
    evaluator: Any,
    generator: Optional[torch.nn.Module],
    theta: float,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure batched throughput over full batches, excluding warmup."""
    warm_n = min(args.batch_size, x.size(0))
    _run_batched_once(
        method,
        x[:warm_n],
        args.batch_size,
        model,
        evaluator,
        generator,
        theta,
        args,
    )
    _sync(device)

    wall_totals: List[float] = []
    for repeat in range(args.repeats):
        rp.seed_everything(args.seed + repeat)
        _sync(device)
        start = time.perf_counter()
        _run_batched_once(
            method,
            x,
            args.batch_size,
            model,
            evaluator,
            generator,
            theta,
            args,
        )
        _sync(device)
        wall_totals.append((time.perf_counter() - start) * 1000.0)

    event_totals: List[float] = []
    for repeat in range(args.repeats):
        rp.seed_everything(args.seed + repeat)
        elapsed = _cuda_event_ms(
            lambda: _run_batched_once(
                method,
                x,
                args.batch_size,
                model,
                evaluator,
                generator,
                theta,
                args,
            ),
            device,
        )
        event_totals.append(elapsed)

    wall_stats = _stats(wall_totals)
    wall_stats["ms_per_pkt"] = wall_stats["p50"] / max(1, x.size(0))
    wall_stats["mean_ms_per_pkt"] = wall_stats["mean"] / max(1, x.size(0))
    wall_stats["packets_per_s_p50"] = (
        1000.0 * x.size(0) / wall_stats["p50"]
        if np.isfinite(wall_stats["p50"]) and wall_stats["p50"] > 0.0
        else float("nan")
    )
    wall_stats["packets_per_s_mean"] = (
        1000.0 * x.size(0) / wall_stats["mean"]
        if np.isfinite(wall_stats["mean"]) and wall_stats["mean"] > 0.0
        else float("nan")
    )
    event_stats = _stats(event_totals)
    event_stats["ms_per_pkt"] = event_stats["p50"] / max(1, x.size(0))
    event_stats["mean_ms_per_pkt"] = event_stats["mean"] / max(1, x.size(0))

    print(
        f"  {_method_label(method, args):<22} batched p50 "
        f"{wall_stats['ms_per_pkt']:.4f} ms/pkt, "
        f"mean {wall_stats['mean_ms_per_pkt']:.4f} ms/pkt "
        f"(p50 {wall_stats['packets_per_s_p50']:.1f} pkts/s)"
    )
    return {
        "wall_total": wall_stats,
        "event_total": event_stats,
    }


def _measure_stream(
    method: str,
    x: torch.Tensor,
    model: torch.nn.Module,
    evaluator: Any,
    generator: Optional[torch.nn.Module],
    theta: float,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure one-packet-at-a-time wall latency and a CUDA-event pass."""
    warm_n = min(5, x.size(0))
    for index in range(warm_n):
        _run_attack(
            method,
            x[index : index + 1],
            model,
            evaluator,
            generator,
            theta,
            args,
        )
    _sync(device)

    wall_times: List[float] = []
    attempt_chunks: List[torch.Tensor] = []
    iteration_values: List[int] = []
    for repeat in range(args.repeats):
        rp.seed_everything(args.seed + repeat)
        for index in range(x.size(0)):
            packet = x[index : index + 1]
            _sync(device)
            start = time.perf_counter()
            output = _run_attack(
                method,
                packet,
                model,
                evaluator,
                generator,
                theta,
                args,
            )
            _sync(device)
            wall_times.append((time.perf_counter() - start) * 1000.0)
            if output.attempts is not None:
                attempt_chunks.append(output.attempts.detach())
            if method == "DeepFool bounded":
                iteration_values.append(output.iterations)

    event_times: List[float] = []
    for repeat in range(args.repeats):
        rp.seed_everything(args.seed + repeat)
        for index in range(x.size(0)):
            packet = x[index : index + 1]
            event_times.append(
                _cuda_event_ms(
                    lambda: _run_attack(
                        method,
                        packet,
                        model,
                        evaluator,
                        generator,
                        theta,
                        args,
                    ),
                    device,
                )
            )

    wall_stats = _stats(wall_times)
    wall_stats["ms_per_pkt"] = wall_stats["p50"]
    event_stats = _stats(event_times)
    event_stats["ms_per_pkt"] = event_stats["p50"]
    print(
        f"  {_method_label(method, args):<22} streaming p50 "
        f"{wall_stats['p50']:.4f} ms, mean {wall_stats['mean']:.4f} ms, "
        f"p95 {wall_stats['p95']:.4f} ms, CUDA-event p50 "
        f"{event_stats['p50']:.4f} ms"
    )

    attempts = (
        torch.cat(attempt_chunks).cpu().numpy().astype(np.int64)
        if attempt_chunks
        else None
    )
    iterations = (
        np.asarray(iteration_values, dtype=np.int64) if iteration_values else None
    )
    forward, backward, generator_counts, iteration_counts = _query_arrays(
        method,
        x.size(0) * args.repeats,
        args,
        attempts=attempts,
        iterations=iterations,
    )
    return {
        "wall": wall_stats,
        "event": event_stats,
        "forward": forward,
        "backward": backward,
        "generator": generator_counts,
        "iterations": iteration_counts,
    }


def _load_generator(
    args: argparse.Namespace,
    device: torch.device,
) -> torch.nn.Module:
    checkpoint = (
        Path(_rooted(args.checkpoint_dir)) / rp.checkpoint_names(args.wgan_eps)[0]
    )
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing WGAN checkpoint: {checkpoint}")
    generator, checkpoint_eps = rp._load_generator(
        str(checkpoint), "additive", device, args.wgan_eps
    )
    if not np.isclose(checkpoint_eps, args.wgan_eps, rtol=0.0, atol=1e-12):
        raise AssertionError(
            f"Checkpoint budget {checkpoint_eps} does not match "
            f"--wgan_eps={args.wgan_eps}"
        )
    return generator


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _environment_rows(device: torch.device) -> List[List[str]]:
    rows: List[List[str]] = [
        ["python", platform.python_version()],
        ["torch", torch.__version__],
        ["torch_cuda", str(torch.version.cuda)],
        ["cudnn", str(torch.backends.cudnn.version())],
        ["device_type", device.type],
        ["platform", platform.platform()],
        ["kernel", platform.release()],
        ["cpu", _cpu_model()],
        ["logical_cpus", str(os.cpu_count())],
        ["wsl2", str("microsoft-standard-WSL2" in platform.release()).lower()],
    ]
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        rows.extend(
            [
                ["gpu", torch.cuda.get_device_name(device)],
                ["gpu_capability", f"{props.major}.{props.minor}"],
                ["gpu_total_memory_mib", f"{props.total_memory / 1024**2:.1f}"],
            ]
        )
    else:
        rows.append(["gpu", "n/a"])
    return rows


def _training_provenance() -> List[Dict[str, Any]]:
    """Verify the five 10-epoch summaries and attach recorded wall times."""
    rows: List[Dict[str, Any]] = []
    for eps, relative_path in TRAINING_SUMMARY_FILES.items():
        path = ROOT / relative_path
        epochs = 0
        best_epoch = 0
        holdout_size = 0
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            epochs = len(summary.get("history", []))
            best_epoch = int(summary.get("best_epoch", 0))
            holdout_size = int(summary.get("holdout_size", 0))
            if epochs != TRAINING_EPOCHS:
                raise AssertionError(
                    f"{relative_path} has {epochs} history entries, expected "
                    f"{TRAINING_EPOCHS}"
                )
            if holdout_size != SELECTION_HOLDOUT:
                raise AssertionError(
                    f"{relative_path} holdout size {holdout_size} != "
                    f"{SELECTION_HOLDOUT}"
                )
        rows.append(
            {
                "eps": eps,
                "summary_file": relative_path,
                "summary_found": path.exists(),
                "history_epochs": epochs,
                "best_epoch": best_epoch,
                "holdout_size": holdout_size,
                "wall_seconds": TRAINING_SECONDS_BY_EPS[eps],
                "is_primary_median": bool(
                    np.isclose(TRAINING_SECONDS_BY_EPS[eps], TRAINING_TIME_MEDIAN)
                ),
            }
        )
    return rows


def _query_overhead_rows(
    stream: Dict[str, Dict[str, Any]], args: argparse.Namespace
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for method in ATTACK_METHODS:
        result = stream[method]
        fwd = _count_stats(result["forward"])
        bwd = _count_stats(result["backward"])
        gen = _count_stats(result["generator"])
        iters = _count_stats(result["iterations"])
        if method == "WGAN 1-draw":
            note = "Scored row: one final defender forward plus one generator draw."
        elif method == "WGAN best-of-10":
            note = (
                f"Empirical draws until evasion, cap {args.wgan_retries}; "
                "each draw is one generator pass plus one defender score."
            )
        elif method == "DeepFool bounded":
            note = "Streaming batch size 1; iterations vary per packet."
        else:
            note = "Exact fixed count from the implementation."
        rows.append(
            [
                _method_label(method, args),
                fwd["p50"],
                fwd["mean"],
                fwd["min"],
                fwd["max"],
                bwd["p50"],
                bwd["mean"],
                bwd["min"],
                bwd["max"],
                gen["p50"],
                gen["mean"],
                gen["min"],
                gen["max"],
                iters["p50"],
                iters["mean"],
                iters["min"],
                iters["max"],
                note,
            ]
        )

    rows.append(
        [
            _method_label("WGAN 1-draw", args) + " (generator only)",
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "Generator-only submetric: excludes the final defender score.",
        ]
    )
    return rows


def _query_map(
    stream: Dict[str, Dict[str, Any]],
) -> Dict[str, Tuple[float, float]]:
    """Mean per-packet queries, which is what scales linearly with N."""
    mapping: Dict[str, Tuple[float, float]] = {}
    for method in ATTACK_METHODS:
        fwd = float(np.mean(stream[method]["forward"]))
        bwd = float(np.mean(stream[method]["backward"]))
        mapping[method] = (fwd, bwd)
    return mapping


def _timing_maps(
    stream: Dict[str, Dict[str, Any]],
    batched: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Per-packet means for cumulative totals and break-even arithmetic."""
    return {
        "batched_amortized": {
            method: float(batched[method]["wall_total"]["mean_ms_per_pkt"])
            for method in ATTACK_METHODS
        },
        "stream_wall_mean": {
            method: float(stream[method]["wall"]["mean"]) for method in ATTACK_METHODS
        },
    }


def _breakeven_rows(
    stream: Dict[str, Dict[str, Any]],
    batched: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    query_map = _query_map(stream)
    scopes = {
        "timed_loop": (TRAIN_TIMED_FORWARD, TRAIN_TIMED_BACKWARD),
        "full_train_loop": (TRAIN_FULL_FORWARD, TRAIN_FULL_BACKWARD),
    }

    for wgan_variant in WGAN_VARIANTS:
        wgan_fwd, wgan_bwd = query_map[wgan_variant]
        for alternative in GRADIENT_METHODS:
            alt_fwd, alt_bwd = query_map[alternative]
            for scope_name, (train_fwd, train_bwd) in scopes.items():
                fwd_gap = alt_fwd - wgan_fwd
                bwd_gap = alt_bwd - wgan_bwd
                rows.append(
                    [
                        "query",
                        _method_label(wgan_variant, args),
                        _method_label(alternative, args),
                        "hardware_independent",
                        scope_name,
                        "n/a",
                        alt_fwd,
                        wgan_fwd,
                        fwd_gap,
                        alt_bwd,
                        wgan_bwd,
                        bwd_gap,
                        "n/a",
                        "n/a",
                        "n/a",
                        _ceil_div(train_fwd, fwd_gap),
                        _ceil_div(train_bwd, bwd_gap),
                        "n/a",
                        "N* uses measured streaming mean per-packet counts.",
                    ]
                )

    timing_maps = _timing_maps(stream, batched)
    exact_seconds = _recorded_training_seconds(float(args.wgan_eps))
    candidates = (
        ("primary_median", TRAINING_TIME_MEDIAN),
        (f"eps{args.wgan_eps:g}_exact", exact_seconds),
        ("range_low", TRAINING_TIME_RANGE_LOW),
        ("range_high", TRAINING_TIME_RANGE_HIGH),
    )
    training_scenarios: List[Tuple[str, float]] = []
    seen_seconds = set()
    for scenario_name, training_seconds in candidates:
        key = round(training_seconds, 6)
        if key not in seen_seconds:
            seen_seconds.add(key)
            training_scenarios.append((scenario_name, training_seconds))
    for wgan_variant in WGAN_VARIANTS:
        for alternative in GRADIENT_METHODS:
            for timing_mode in TIMING_MODES:
                timing = timing_maps[timing_mode]
                alt_ms = timing[alternative]
                wgan_ms = timing[wgan_variant]
                gap_ms = alt_ms - wgan_ms
                for scenario_name, training_seconds in training_scenarios:
                    rows.append(
                        [
                            "wall",
                            _method_label(wgan_variant, args),
                            _method_label(alternative, args),
                            timing_mode,
                            scenario_name,
                            training_seconds,
                            "n/a",
                            "n/a",
                            "n/a",
                            "n/a",
                            "n/a",
                            "n/a",
                            alt_ms,
                            wgan_ms,
                            gap_ms,
                            "n/a",
                            "n/a",
                            _ceil_div(training_seconds * 1000.0, gap_ms),
                            "WGAN total = training + inference.",
                        ]
                    )
    return rows


def _scaling_rows(
    stream: Dict[str, Dict[str, Any]],
    batched: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    timing_maps = _timing_maps(stream, batched)
    for timing_mode in TIMING_MODES:
        timing = timing_maps[timing_mode]
        for method in ATTACK_METHODS:
            per_pkt = timing[method]
            training = TRAINING_TIME_MEDIAN if method in WGAN_VARIANTS else 0.0
            for population in PROJECTION_N:
                inference = population * per_pkt / 1000.0
                rows.append(
                    [
                        timing_mode,
                        _method_label(method, args),
                        population,
                        training,
                        inference,
                        training + inference,
                    ]
                )
    return rows


def _training_rows_csv(
    provenance: Sequence[Dict[str, Any]],
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for row in provenance:
        rows.append(
            [
                f"{row['eps']:g}",
                row["summary_file"],
                str(row["summary_found"]).lower(),
                row["history_epochs"] if row["summary_found"] else "n/a",
                row["best_epoch"] if row["summary_found"] else "n/a",
                row["holdout_size"] if row["summary_found"] else "n/a",
                TRAINING_BATCHES_PER_EPOCH,
                TRAINING_SAMPLES_PER_EPOCH,
                TRAINING_SAMPLES_DROPPED_PER_EPOCH,
                "true",
                TRAIN_TIMED_FORWARD,
                TRAIN_TIMED_BACKWARD,
                TRAIN_FULL_FORWARD,
                TRAIN_FULL_BACKWARD,
                row["wall_seconds"],
                str(row["is_primary_median"]).lower(),
            ]
        )
    return rows


def _figure(
    output_stem: Path,
    stream: Dict[str, Dict[str, Any]],
    batched: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    """Draw a per-packet latency panel and a cumulative break-even panel."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
        }
    )
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12.4, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )
    fig.patch.set_facecolor(SURFACE)
    for axis in (left, right):
        axis.set_facecolor(SURFACE)
        axis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(AXIS)

    ordered = sorted(
        ATTACK_METHODS,
        key=lambda name: stream[name]["wall"]["p50"],
    )
    values = [stream[name]["wall"]["p50"] for name in ordered]
    y_positions = np.arange(len(ordered))
    left.barh(
        y_positions,
        values,
        height=0.56,
        color=BAR_COLOR,
        edgecolor="none",
        zorder=2,
    )
    left.set_yticks(y_positions)
    left.set_yticklabels(
        [_method_label(name, args) for name in ordered], color=TEXT_PRIMARY
    )
    left.set_xscale("log")
    left.set_xlabel("Streaming wall-clock median (ms per packet, log scale)")
    left.set_title(
        "Per-packet latency, batch size 1",
        loc="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    left.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    max_latency = max(values)
    for y, value in zip(y_positions, values):
        left.text(
            value * 1.08,
            y,
            f"{value:.3f} ms",
            va="center",
            ha="left",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    left.set_xlim(min(values) * 0.55, max_latency * 3.0)

    n_grid = np.logspace(2.0, math.log10(TOTAL_ATTACKS), 250, dtype=float)
    line_methods = (
        "PGD-50",
        "DeepFool bounded",
        "WGAN 1-draw",
        "WGAN best-of-10",
    )
    line_ends: List[Tuple[str, str, float]] = []
    for color, method in zip(SERIES_COLORS, line_methods):
        per_pkt_s = batched[method]["wall_total"]["mean_ms_per_pkt"] / 1000.0
        training = TRAINING_TIME_MEDIAN if method in WGAN_VARIANTS else 0.0
        cumulative = training + n_grid * per_pkt_s
        right.plot(
            n_grid,
            cumulative,
            color=color,
            linewidth=2.0,
            solid_capstyle="round",
            zorder=3,
        )
        line_ends.append((_method_label(method, args), color, float(cumulative[-1])))

    right.set_xscale("log")
    right.set_yscale("log")
    y_low, y_high = right.get_ylim()
    right.set_ylim(y_low * 0.8, y_high * 1.55)

    log_low = math.log10(right.get_ylim()[0])
    log_high = math.log10(right.get_ylim()[1])
    log_span = log_high - log_low
    label_gap = 0.055 * log_span
    ordered_ends = sorted(line_ends, key=lambda entry: entry[2])
    label_y = [math.log10(entry[2]) for entry in ordered_ends]
    for index in range(1, len(label_y)):
        label_y[index] = max(label_y[index], label_y[index - 1] + label_gap)
    top_target = log_low + 0.9 * log_span
    if label_y[-1] > top_target:
        shift = label_y[-1] - top_target
        label_y = [value - shift for value in label_y]
    bottom_target = log_low + 0.05 * log_span
    if label_y[0] < bottom_target:
        shift = bottom_target - label_y[0]
        label_y = [value + shift for value in label_y]

    for entry, log_label in zip(ordered_ends, label_y):
        method, color, end_value = entry
        right.annotate(
            method,
            xy=(n_grid[-1], end_value),
            xytext=(0.985, (log_label - log_low) / log_span),
            textcoords="axes fraction",
            va="center",
            ha="left",
            fontsize=8,
            color=TEXT_PRIMARY,
            annotation_clip=False,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            zorder=5,
        )

    right.set_xlabel("Packets attacked (log scale)")
    right.set_ylabel("Cumulative wall time (s, log scale)")
    right.set_title(
        "Cumulative runtime with WGAN training (batched mean)",
        loc="left",
        fontsize=11,
        color=TEXT_PRIMARY,
        pad=18,
    )
    right.text(
        0.0,
        1.012,
        f"WGAN lines include {TRAINING_TIME_MEDIAN:.2f} s training",
        transform=right.transAxes,
        fontsize=8,
        color=TEXT_SECONDARY,
        ha="left",
        va="bottom",
    )
    right.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: (
                f"{value / 1_000_000:.1f}M"
                if value >= 1_000_000
                else f"{value / 1000:.0f}k" if value >= 1000 else f"{value:.0f}"
            )
        )
    )
    right.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    right.set_xlim(n_grid[0], n_grid[-1] * 1.22)

    fig.subplots_adjust(left=0.19, right=0.83, bottom=0.12, top=0.9, wspace=0.5)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=180, facecolor=SURFACE)
    fig.savefig(output_stem.with_suffix(".svg"), facecolor=SURFACE)
    plt.close(fig)


def _write_summary(
    path: Path,
    environment: Sequence[Sequence[str]],
    provenance: Sequence[Dict[str, Any]],
    query_rows: Sequence[Sequence[Any]],
    batched: Dict[str, Dict[str, Any]],
    stream: Dict[str, Dict[str, Any]],
    breakeven: Sequence[Sequence[Any]],
    scaling: Sequence[Sequence[Any]],
    args: argparse.Namespace,
    theta: float,
    scanning_n: int,
    detected_n: int,
) -> None:
    env_table = format_markdown_table(
        ["Item", "Value"],
        [[row[0], row[1]] for row in environment],
    )
    provenance_table = format_markdown_table(
        [
            "eps",
            "Found",
            "Summary file",
            "Epochs",
            "Best epoch",
            "Holdout",
            "Wall seconds",
            "Primary median",
        ],
        [
            [
                f"{row['eps']:g}",
                "yes" if row["summary_found"] else "no",
                row["summary_file"],
                row["history_epochs"] if row["summary_found"] else "n/a",
                row["best_epoch"] if row["summary_found"] else "n/a",
                row["holdout_size"] if row["summary_found"] else "n/a",
                f"{row['wall_seconds']:.2f}",
                "yes" if row["is_primary_median"] else "no",
            ]
            for row in provenance
        ],
        alignments=[
            "left",
            "center",
            "left",
            "center",
            "center",
            "center",
            "right",
            "center",
        ],
    )
    query_table = format_markdown_table(
        [
            "Method",
            "F p50",
            "B p50",
            "G p50",
            "F mean [min-max]",
            "B mean [min-max]",
            "Iter/draw p50 [min-max]",
            "Note",
        ],
        [
            [
                row[0],
                _finite(row[1], 2),
                _finite(row[5], 2),
                _finite(row[9], 2),
                f"{_finite(row[2], 2)} [{_finite(row[3], 0)}-{_finite(row[4], 0)}]",
                f"{_finite(row[6], 2)} [{_finite(row[7], 0)}-{_finite(row[8], 0)}]",
                (
                    f"{_finite(row[13], 2)} "
                    f"[{_finite(row[15], 0)}-{_finite(row[16], 0)}]"
                ),
                row[17],
            ]
            for row in query_rows
        ],
        alignments=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "left",
        ],
    )
    batched_table = format_markdown_table(
        [
            "Method",
            "Total p50 (ms)",
            "Total mean (ms)",
            "p50 ms/pkt",
            "Mean ms/pkt",
            "p50 pkts/s",
            "Mean pkts/s",
            "Total IQR (ms)",
            "CUDA event mean ms/pkt",
        ],
        [
            [
                _method_label(method, args),
                f"{batched[method]['wall_total']['p50']:.3f}",
                f"{batched[method]['wall_total']['mean']:.3f}",
                f"{batched[method]['wall_total']['ms_per_pkt']:.4f}",
                f"{batched[method]['wall_total']['mean_ms_per_pkt']:.4f}",
                f"{batched[method]['wall_total']['packets_per_s_p50']:.1f}",
                f"{batched[method]['wall_total']['packets_per_s_mean']:.1f}",
                f"{batched[method]['wall_total']['iqr']:.3f}",
                _finite(batched[method]["event_total"]["mean_ms_per_pkt"], 4),
            ]
            for method in ATTACK_METHODS
        ],
        alignments=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
        ],
    )
    streaming_table = format_markdown_table(
        [
            "Method",
            "Wall p50 (ms)",
            "Wall p95 (ms)",
            "Wall p99 (ms)",
            "Wall mean +/- sd (ms)",
            "Wall IQR (ms)",
            "CUDA event p50 (ms)",
        ],
        [
            [
                _method_label(method, args),
                f"{stream[method]['wall']['p50']:.4f}",
                f"{stream[method]['wall']['p95']:.4f}",
                f"{stream[method]['wall']['p99']:.4f}",
                (
                    f"{stream[method]['wall']['mean']:.4f} +/- "
                    f"{stream[method]['wall']['std']:.4f}"
                ),
                f"{stream[method]['wall']['iqr']:.4f}",
                _finite(stream[method]["event"]["p50"], 4),
            ]
            for method in ATTACK_METHODS
        ],
        alignments=["left", "right", "right", "right", "right", "right", "right"],
    )

    wall_primary = [
        row
        for row in breakeven
        if row[0] == "wall"
        and row[4] == "primary_median"
        and row[3] == "batched_amortized"
    ]
    wall_primary_table = format_markdown_table(
        [
            "WGAN",
            "Alternative",
            "Alt mean ms/pkt",
            "WGAN mean ms/pkt",
            "Gap mean ms/pkt",
            "N* wall",
        ],
        [
            [
                row[1],
                row[2],
                _finite(row[12], 4),
                _finite(row[13], 4),
                _finite(row[14], 4),
                _fmt_packets(row[17]),
            ]
            for row in wall_primary
        ],
        alignments=["left", "left", "right", "right", "right", "right"],
    )
    wgan_one_label = _method_label("WGAN 1-draw", args)
    pgd_label = _method_label("PGD-50", args)
    wall_variants = [
        row
        for row in breakeven
        if row[0] == "wall"
        and row[1] == wgan_one_label
        and row[2] == pgd_label
        and row[3] == "batched_amortized"
    ]
    wall_training_table = format_markdown_table(
        ["Training scenario", "Training seconds", "N* wall"],
        [[row[4], f"{row[5]:.2f}", _fmt_packets(row[17])] for row in wall_variants],
        alignments=["left", "right", "right"],
    )
    query_breakeven_rows = [row for row in breakeven if row[0] == "query"]
    query_breakeven_table = format_markdown_table(
        [
            "Training scope",
            "WGAN",
            "Alternative",
            "F alt mean",
            "F WGAN mean",
            "F gap",
            "B alt mean",
            "B WGAN mean",
            "B gap",
            "N* fwd",
            "N* bwd",
        ],
        [
            [
                row[4],
                row[1],
                row[2],
                _finite(row[6], 2),
                _finite(row[7], 2),
                _finite(row[8], 2),
                _finite(row[9], 2),
                _finite(row[10], 2),
                _finite(row[11], 2),
                _fmt_packets(row[15]),
                _fmt_packets(row[16]),
            ]
            for row in query_breakeven_rows
        ],
        alignments=[
            "left",
            "left",
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
        ],
    )
    scaling_table = format_markdown_table(
        ["Mode", "Method", "N", "Training (s)", "Inference (s)", "Total (s)"],
        [
            [
                row[0],
                row[1],
                f"{int(row[2]):,}",
                f"{row[3]:.2f}",
                f"{row[4]:.1f}",
                f"{row[5]:.1f}",
            ]
            for row in scaling
            if row[0] == "batched_amortized" and int(row[2]) in (214_172, TOTAL_ATTACKS)
        ],
        alignments=["left", "left", "right", "right", "right", "right"],
    )
    latency_batched_note = (
        f"{args.repeats}-repeat batched total/mean time, ms/pkt, packets/s, IQR"
    )
    latency_stream_note = (
        f"{args.stream_samples * args.repeats:,} per-packet wall and "
        "CUDA-event elapsed percentiles"
    )
    figure_note = "Streaming p50 bars and batched-mean cumulative crossover"

    text = f"""# Runtime and Query-Overhead Benchmark

Generated by `analysis/runtime_overhead/runtime_overhead.py`.

## Protocol

- Fixed sample: {args.samples:,} packets drawn uniformly with seed {args.seed}
  from the {detected_n:,} baseline-detected scanning eval packets. The scanning
  eval cohort contains {scanning_n:,} packets in total.
- Streaming subset: the first {args.stream_samples:,} packets of that fixed
  sample, repeated {args.repeats} times, for
  {args.stream_samples * args.repeats:,} per-packet timings.
- Batched mode: {args.batch_size}-packet batches over the full fixed sample,
  {args.repeats} timed repeats. {args.samples} / {args.batch_size} =
  {args.samples // args.batch_size} full batches and no partial tail.
- Streaming wall clock is primary. The CUDA-event delta is a separate
  device-stream submetric from first to last kernel, so multi-step attacks can
  include idle gaps between launches. Warmups, disk I/O, and host-to-device
  copies are excluded.
- The same preloaded GPU tensor is reused across all methods.
- Defender threshold: theta = {theta:.9f}.
- Latency distributions report p50 as the median. Cumulative totals,
  wall-clock break-even, scaling projections, and query break-even use
  per-packet means, because totals over N packets scale with the mean.
- Large-N projections use batched amortized means; streaming-mean crossovers
  are also written to `breakeven.csv`.

## Environment

{env_table}

## Training provenance

The WGAN timer includes the ten epoch loops and the per-epoch 1,000-packet
selection holdout. It excludes initial data loading, the final test, and
checkpoint writes. The five recorded runs are on the same host as this
benchmark. Their wall times are
{", ".join(f"{value:.2f} s" for value in TRAINING_SECONDS_BY_EPS.values())};
the median is {TRAINING_TIME_MEDIAN:.2f} s and is the primary conservative
wall-clock point estimate. The eps = {args.wgan_eps:g} run was
{_recorded_training_seconds(float(args.wgan_eps)):.2f} s.
The JSON summaries do not store wall time, so the seconds come from the run
logs rather than from the JSON files.

{provenance_table}

Each epoch runs {TRAINING_BATCHES_PER_EPOCH} batches of
{TRAINING_BATCH_SIZE}, covering {TRAINING_SAMPLES_PER_EPOCH:,} of
{TRAINING_SAMPLES:,} samples. The final
{TRAINING_SAMPLES_DROPPED_PER_EPOCH} samples are dropped by the integer batch
count, equivalent to `drop_last=True`; this is a manual slice loop, not a
PyTorch `DataLoader`.

Defender query counts:

| Scope | Defender forwards | Defender backwards |
|---|---:|---:|
| Timed training segment | {TRAIN_TIMED_FORWARD:,} | {TRAIN_TIMED_BACKWARD:,} |
| Full `train_loop` call | {TRAIN_FULL_FORWARD:,} | {TRAIN_FULL_BACKWARD:,} |

The timed segment is {TRAINING_EPOCHS} epochs x
{TRAINING_SAMPLES_PER_EPOCH:,} batch forwards/backwards plus
{TRAINING_EPOCHS} x {SELECTION_HOLDOUT:,} selection forwards. The full call
adds 20,000 training-pool detection forwards, 6,000 holdout-load forwards, and
2,000 final-test forwards (the original and adversarial test batches).

## Per-packet query overhead

Values are per packet from the streaming batch-size-1 pass. `F` is a defender
forward, `B` a defender backward, and `G` a generator forward. The WGAN
1-draw scored row uses F = 1, B = 0, G = 1; the generator-only submetric reports
F = 0, B = 0, G = 1. {_method_label("WGAN best-of-10", args)} draws depend on
eps = {args.wgan_eps:g}; eps does not change the single-draw pass count. The
`Iter/draw` column is the fixed {pgd_label} step count, the measured DeepFool
iteration count, and the WGAN draw count; it is 0 where no iteration or draw
applies.

{query_table}

## Batched throughput (ms)

{batched_table}

## Streaming latency (ms)

{streaming_table}

## Wall-clock break-even

Primary table uses the median {TRAINING_TIME_MEDIAN:.2f} s training cost and
mean batched inference time per packet. WGAN total is training plus inference.

{wall_primary_table}

{wgan_one_label} vs {pgd_label} across training-time scenarios:

{wall_training_table}

The exact eps = {args.wgan_eps:g} training time is
{_recorded_training_seconds(float(args.wgan_eps)):.2f} s. The full observed range
is {TRAINING_TIME_RANGE_LOW:.2f}-{TRAINING_TIME_RANGE_HIGH:.2f} s.
A non-positive denominator reports `n/a` because no finite crossover exists.

## Query break-even

Hardware-independent N* for both training scopes. N* is the number of packets
at which the alternative attack's extra queries exceed the WGAN training query
footprint. Counts are means per packet over the streaming pass. The timed row
uses the measured training segment; the full row includes the full
`train_loop` loading and final-test queries. `n/a` means the denominator is
non-positive.

{query_breakeven_table}

## Scaling projections

Mean batched inference time with the primary {TRAINING_TIME_MEDIAN:.2f} s
training cost included for WGAN rows.

{scaling_table}

## Reading notes

- The streaming wall clock is deliberately the primary metric: it captures
  Python and autograd dispatch overhead. The CUDA-event delta runs from first
  to last kernel and can include idle inter-kernel launch gaps, so it is not
  pure kernel compute time.
- DeepFool and {_method_label("WGAN best-of-10", args)} stop the whole batch
  when every packet in it has evaded. Streaming therefore gives exact
  per-packet iteration and draw counts; batched timing shares the batch stop.
  Query counts and query break-even use the streaming batch-size-1 pass.
- {_method_label("WGAN best-of-10", args)} attempts are measured per packet in
  streaming mode. At eps = {args.wgan_eps:g}, the retry loop can stop earlier
  than the {args.wgan_retries}-draw cap. {wgan_one_label} always uses one draw.
- Budgets: FGSM eps = {args.fgsm_eps:g}; PGD eps = {args.pgd_eps:g}; DeepFool
  max eps = {args.deepfool_max_eps:g}; WGAN eps = {args.wgan_eps:g}. The
  comparison is operational, not budget-matched.
- CPU/GPU noise in WSL2 can move absolute milliseconds. Ratios and the
  hardware-independent query N* are the more portable results.
- No output outside `analysis/runtime_overhead/` is modified.

## Outputs

| File | Contents |
|---|---|
| `latency_batched.csv` | {latency_batched_note} |
| `latency_streaming.csv` | {latency_stream_note} |
| `query_overhead.csv` | Per-packet defender/generator counts and empirical spreads |
| `breakeven.csv` | Wall-clock and query crossovers with training scenarios |
| `scaling.csv` | Projected total runtime at four attack populations |
| `training_provenance.csv` | Epoch/holdout/query details and recorded wall times |
| `environment.csv` | Host, GPU, Python, PyTorch, and CUDA versions |
| `summary.md` | This report |
| `figures/runtime_break_even.png` | {figure_note} |
| `figures/runtime_break_even.svg` | Vector version |
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main() -> None:
    args = _parser().parse_args()
    if args.samples <= 0 or args.stream_samples <= 0:
        raise ValueError("--samples and --stream_samples must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if args.stream_samples > args.samples:
        raise ValueError("--stream_samples cannot exceed --samples")
    if args.samples % args.batch_size != 0:
        raise ValueError("--samples must divide evenly by --batch_size")
    if args.wgan_retries < 1:
        raise ValueError("--wgan_retries must be at least 1")
    for name in (
        "wgan_eps",
        "fgsm_eps",
        "pgd_eps",
        "deepfool_step",
        "deepfool_max_eps",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"--{name} must be positive and finite")
    for name in ("pgd_steps", "deepfool_steps"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name} must be a positive integer")
    if not any(
        np.isclose(args.wgan_eps, value, rtol=0.0, atol=1e-12)
        for value in TRAINING_SECONDS_BY_EPS
    ):
        available = ", ".join(f"{value:g}" for value in TRAINING_SECONDS_BY_EPS)
        raise ValueError(
            f"--wgan_eps={args.wgan_eps:g} has no recorded training time; "
            f"available eps values: {available}"
        )

    output_dir = Path(_rooted(args.output_dir))
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    model, theta, feats, evaluator, device = _load_components(args)
    model.eval()
    generator = _load_generator(args, device)
    generator.eval()

    selected, scanning_n, detected_n, x_cpu = _fixed_sample(
        feats,
        _rooted(args.labels_path),
        evaluator,
        args.samples,
        args.seed,
    )
    x = x_cpu.to(device)
    x_stream = x[: args.stream_samples]
    rp.seed_everything(args.seed)

    environment = _environment_rows(device)
    provenance = _training_provenance()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    print(
        f"[*] Fixed sample: {len(selected):,} of {detected_n:,} detected "
        f"scanning eval packets; stream subset {x_stream.size(0):,}; "
        f"theta={theta:.9f}"
    )
    print(
        f"[*] Device={device}, WGAN eps={args.wgan_eps:g}, "
        f"retries={args.wgan_retries}"
    )

    batched: Dict[str, Dict[str, Any]] = {}
    stream: Dict[str, Dict[str, Any]] = {}
    for method in ATTACK_METHODS:
        print(f"[*] Timing {_method_label(method, args)}")
        batched[method] = _measure_batched(
            method,
            x,
            model,
            evaluator,
            generator if method.startswith("WGAN") else None,
            theta,
            args,
            device,
        )
        stream[method] = _measure_stream(
            method,
            x_stream,
            model,
            evaluator,
            generator if method.startswith("WGAN") else None,
            theta,
            args,
            device,
        )

    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**2
        environment.extend(
            [
                ["peak_vram_allocated_mib", f"{peak_allocated:.1f}"],
                ["peak_vram_reserved_mib", f"{peak_reserved:.1f}"],
            ]
        )

    query_rows = _query_overhead_rows(stream, args)
    breakeven = _breakeven_rows(stream, batched, args)
    scaling = _scaling_rows(stream, batched, args)

    _write_csv(
        output_dir / "environment.csv",
        ["item", "value"],
        environment,
    )
    _write_csv(
        output_dir / "training_provenance.csv",
        [
            "eps",
            "summary_file",
            "summary_found",
            "history_epochs",
            "best_epoch",
            "holdout_size",
            "batches_per_epoch",
            "samples_per_epoch",
            "samples_dropped_per_epoch",
            "drop_last_equivalent",
            "timed_defender_forward",
            "timed_defender_backward",
            "full_defender_forward",
            "full_defender_backward",
            "wall_seconds",
            "primary_median_run",
        ],
        _training_rows_csv(provenance),
    )
    _write_csv(
        output_dir / "query_overhead.csv",
        [
            "method",
            "defender_forward_p50",
            "defender_forward_mean",
            "defender_forward_min",
            "defender_forward_max",
            "defender_backward_p50",
            "defender_backward_mean",
            "defender_backward_min",
            "defender_backward_max",
            "generator_p50",
            "generator_mean",
            "generator_min",
            "generator_max",
            "iterations_or_draws_p50",
            "iterations_or_draws_mean",
            "iterations_or_draws_min",
            "iterations_or_draws_max",
            "note",
        ],
        query_rows,
    )
    _write_csv(
        output_dir / "latency_batched.csv",
        [
            "method",
            "samples",
            "batch_size",
            "repeats",
            "wall_total_p50_ms",
            "wall_total_p95_ms",
            "wall_total_p99_ms",
            "wall_total_mean_ms",
            "wall_total_std_ms",
            "wall_total_iqr_ms",
            "wall_ms_per_pkt",
            "wall_mean_ms_per_pkt",
            "packets_per_s_p50",
            "packets_per_s_mean",
            "cuda_event_total_p50_ms",
            "cuda_event_ms_per_pkt",
            "cuda_event_mean_ms_per_pkt",
        ],
        [
            [
                _method_label(method, args),
                args.samples,
                args.batch_size,
                args.repeats,
                batched[method]["wall_total"]["p50"],
                batched[method]["wall_total"]["p95"],
                batched[method]["wall_total"]["p99"],
                batched[method]["wall_total"]["mean"],
                batched[method]["wall_total"]["std"],
                batched[method]["wall_total"]["iqr"],
                batched[method]["wall_total"]["ms_per_pkt"],
                batched[method]["wall_total"]["mean_ms_per_pkt"],
                batched[method]["wall_total"]["packets_per_s_p50"],
                batched[method]["wall_total"]["packets_per_s_mean"],
                batched[method]["event_total"]["p50"],
                batched[method]["event_total"]["ms_per_pkt"],
                batched[method]["event_total"]["mean_ms_per_pkt"],
            ]
            for method in ATTACK_METHODS
        ],
    )
    _write_csv(
        output_dir / "latency_streaming.csv",
        [
            "method",
            "packets",
            "repeats",
            "wall_p50_ms",
            "wall_p95_ms",
            "wall_p99_ms",
            "wall_mean_ms",
            "wall_std_ms",
            "wall_iqr_ms",
            "cuda_event_p50_ms",
            "cuda_event_p95_ms",
            "cuda_event_p99_ms",
            "cuda_event_mean_ms",
            "cuda_event_std_ms",
        ],
        [
            [
                _method_label(method, args),
                x_stream.size(0),
                args.repeats,
                stream[method]["wall"]["p50"],
                stream[method]["wall"]["p95"],
                stream[method]["wall"]["p99"],
                stream[method]["wall"]["mean"],
                stream[method]["wall"]["std"],
                stream[method]["wall"]["iqr"],
                stream[method]["event"]["p50"],
                stream[method]["event"]["p95"],
                stream[method]["event"]["p99"],
                stream[method]["event"]["mean"],
                stream[method]["event"]["std"],
            ]
            for method in ATTACK_METHODS
        ],
    )
    _write_csv(
        output_dir / "breakeven.csv",
        [
            "comparison_type",
            "wgan_variant",
            "alternative",
            "timing_mode",
            "training_scope",
            "training_seconds",
            "alt_forward_per_pkt",
            "wgan_forward_per_pkt",
            "forward_gap",
            "alt_backward_per_pkt",
            "wgan_backward_per_pkt",
            "backward_gap",
            "alt_ms_per_pkt",
            "wgan_ms_per_pkt",
            "wall_gap_ms_per_pkt",
            "n_star_fwd",
            "n_star_bwd",
            "n_star_wall",
            "note",
        ],
        breakeven,
    )
    _write_csv(
        output_dir / "scaling.csv",
        [
            "timing_mode",
            "method",
            "packets",
            "training_seconds",
            "inference_seconds",
            "total_seconds",
        ],
        scaling,
    )

    _write_summary(
        output_dir / "summary.md",
        environment,
        provenance,
        query_rows,
        batched,
        stream,
        breakeven,
        scaling,
        args,
        theta,
        scanning_n,
        detected_n,
    )
    _figure(figure_dir / "runtime_break_even", stream, batched, args)

    print(f"[+] Batched latency:   {output_dir / 'latency_batched.csv'}")
    print(f"[+] Streaming latency: {output_dir / 'latency_streaming.csv'}")
    print(f"[+] Query overhead:    {output_dir / 'query_overhead.csv'}")
    print(f"[+] Break-even:        {output_dir / 'breakeven.csv'}")
    print(f"[+] Scaling:           {output_dir / 'scaling.csv'}")
    print(f"[+] Summary:           {output_dir / 'summary.md'}")
    print(f"[+] Figure:            {figure_dir / 'runtime_break_even.png'}")
    print("[*] Runtime benchmark complete.")


if __name__ == "__main__":
    main()
