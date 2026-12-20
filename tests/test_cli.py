"""End-to-end checks for the Phase 6 evaluation CLI."""

import json
import os
import subprocess
import sys

import numpy as np
import torch

import run_pipeline
from src.attacker.generator import PolymorphicGenerator
from src.defender.torch_kitnet import PyTorchKitNET
from src.pipeline.evaluator import PipelineEvaluator
from src.utils.data_splits import attack_indices_for_split, benign_indices_for_split


def _components():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PyTorchKitNET.from_file(
        "data/processed/kitsune_mirai_model.pkl", device=device
    )
    model.eval()
    with open("data/processed/threshold_config.yaml", "r") as f:
        import yaml

        theta = float(yaml.safe_load(f)["threshold"])
    evaluator = PipelineEvaluator(
        model=model, theta=theta, device=device, batch_size=64
    )
    evaluator.num_pre_evaded = 76123
    evaluator.total_attack_population = 642516
    return model, evaluator, device


def test_cli_help_exposes_phase6_flags():
    out = subprocess.run(
        [sys.executable, "run_pipeline.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for flag in (
        "--seed",
        "--eps",
        "--retries",
        "--train_epochs",
        "--train_batch_size",
        "--deepfool_max_eps",
        "--pgd_eps",
        "--refine_steps",
        "--labels_path",
        "--eps_values",
        "--holdout_size",
    ):
        assert flag in out
    assert "eps_sweep" in out


def test_sampler_uses_only_eval_split():
    _, evaluator, device = _components()
    features = np.load("data/processed/mirai_features.npy", mmap_mode="r")
    labels = run_pipeline.load_labels()
    attacks = np.where(labels == 1)[0]
    train = set(attack_indices_for_split(attacks, "train").tolist())
    evals = set(attack_indices_for_split(attacks, "eval").tolist())
    holdout = set(attack_indices_for_split(attacks, "holdout").tolist())
    assert train.isdisjoint(evals)
    assert train.isdisjoint(holdout)
    assert evals.isdisjoint(holdout)

    selected, indices = run_pipeline.get_detected_attack_sample(
        features, evaluator, 20, device, phase="scanning", return_indices=True
    )
    assert selected.size(0) == len(indices)
    assert all(int(i) in evals for i in indices)
    assert all(int(i) not in train for i in indices)
    assert all(int(i) not in holdout for i in indices)


def test_metadata_round_trip(tmp_path):
    path = tmp_path / "gen.pt"
    meta = tmp_path / "gen.meta.json"
    generator = PolymorphicGenerator(
        100, 32, [128, 256, 128], max_eps=1.5, mode="additive"
    )
    torch.save(generator.state_dict(), path)
    meta.write_text(json.dumps({"eps": 1.5, "mode": "additive"}))

    loaded, eps = run_pipeline._load_generator(
        str(path), "additive", torch.device("cpu"), default_eps=2.0
    )
    assert eps == 1.5
    assert loaded.max_eps == 1.5


def test_trained_manifold_checkpoint_evades():
    model, evaluator, device = _components()
    generator, _ = run_pipeline._load_generator(
        "data/attack_samples/wgan_manifold_generator.pt",
        "manifold",
        device,
        default_eps=2.0,
    )
    features = np.load("data/processed/mirai_features.npy", mmap_mode="r")
    x, _ = run_pipeline.get_detected_attack_sample(
        features, evaluator, 64, device, phase="flood", return_indices=True
    )
    with torch.no_grad():
        adv = generator.mutate_raw(
            x, evaluator.norm_min, evaluator.scales, eps=2.0, mode="manifold"
        )
        rmse = model(adv)
    assert float((rmse <= evaluator.theta).float().mean()) >= 0.9


def test_clean_eval_uses_validation_split_only(tmp_path):
    labels = run_pipeline.load_labels()
    validation = benign_indices_for_split(labels, "validation")
    calibration = set(benign_indices_for_split(labels, "calibration").tolist())
    assert validation.size == 33310
    assert not calibration.intersection(set(validation.tolist()))


def test_zero_sample_and_batch_are_clamped(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "run_pipeline.py",
            "--mode",
            "fgsm_sweep",
            "--attack_phase",
            "scanning",
            "--samples",
            "0",
            "--batch_size",
            "0",
            "--output_dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "."},
    )


def test_eps_sweep_emits_counts_and_intervals(tmp_path):
    import csv

    output = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            "run_pipeline.py",
            "--mode",
            "eps_sweep",
            "--eps_values",
            "2,4",
            "--attack_phase",
            "scanning",
            "--output_dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    csv_path = output / "eps_sweep_scanning.csv"
    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    assert {
        "method",
        "nominal_eps",
        "sample_size",
        "successes",
        "asr_cond_pct",
        "wilson_low_pct",
        "wilson_high_pct",
    }.issubset(rows[0].keys())

    by_method = {row["method"]: row for row in rows}
    for method in ("FGSM", "PGD-50 (Box)", "DeepFool bounded"):
        sizes = {
            row["nominal_eps"]: row["sample_size"]
            for row in rows
            if row["method"] == method
        }
        assert sizes == {"2": "5000", "4": "5000"}

    eps2 = {row["method"]: row for row in rows if row["nominal_eps"] == "2"}
    assert eps2["WGAN 1 draw"]["sample_size"] == "5000"
    assert eps2["WGAN best-of-k"]["sample_size"] == "5000"
    for method in (
        "Envelope clamp only",
        "PGD manifold",
        "Manifold trained",
        "WGAN 10-step refine",
    ):
        assert by_method[method]["sample_size"] == "5000"
    assert by_method["Envelope clamp only"]["nominal_eps"] == ""
    assert "Untrained WGAN" not in by_method

    for row in rows:
        asr = float(row["asr_cond_pct"])
        low = float(row["wilson_low_pct"])
        high = float(row["wilson_high_pct"])
        assert 0.0 <= low <= asr <= high <= 100.0
        assert int(row["successes"]) <= int(row["sample_size"])


def test_train_wgan_keys_checkpoints_and_summary_by_eps(tmp_path):
    checkpoint_dir = tmp_path / "attack_samples"
    output = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            "run_pipeline.py",
            "--mode",
            "train_wgan",
            "--eps",
            "4",
            "--train_epochs",
            "0",
            "--checkpoint_dir",
            str(checkpoint_dir),
            "--output_dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    assert (checkpoint_dir / "wgan_generator_eps4.0.pt").exists()
    assert (checkpoint_dir / "wgan_critic_eps4.0.pt").exists()
    assert (checkpoint_dir / "wgan_generator_eps4.0.meta.json").exists()
    summary = output / "wgan_training_summary_eps4.0.json"
    assert summary.exists()
    data = json.loads(summary.read_text())
    assert data["eps"] == 4.0
    assert data["holdout_size"] == 1000


def test_evaluate_all_emits_full_row_set(tmp_path):
    output = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            "run_pipeline.py",
            "--mode",
            "evaluate_all",
            "--samples",
            "20",
            "--attack_phase",
            "scanning",
            "--output_dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    table = (output / "evaluation_table.md").read_text()
    for row in (
        "Envelope Clamp Only",
        "DeepFool",
        "best-of-k",
        "feedback refine",
        "Manifold, trained",
        "Manifold, untrained",
        "kNN->benign",
    ):
        assert row in table
