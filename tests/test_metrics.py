"""
Unit Tests for Evaluation Metrics and Reporting Utilities (Phase 5).
"""

import os
import json
import numpy as np
import pytest

from src.utils.metrics import (
    compute_detection_metrics,
    compute_roc_auc,
    format_count_with_interval,
    format_markdown_table,
    export_metrics_json,
    export_metrics_csv,
    wilson_interval,
)


def test_compute_detection_metrics():
    # 3 benign (0), 3 malicious (1)
    y_true = np.array([0, 0, 0, 1, 1, 1])
    # Threshold = 0.5
    # Predictions: [0, 0, 1, 0, 1, 1] -> TN=2, FP=1, FN=1, TP=2
    scores = np.array([0.1, 0.4, 0.8, 0.3, 0.6, 0.9])

    metrics = compute_detection_metrics(y_true, scores, threshold=0.5)

    assert metrics["threshold"] == 0.5
    assert metrics["total_samples"] == 6
    cm = metrics["confusion_matrix"]
    assert cm["true_negatives"] == 2
    assert cm["false_positives"] == 1
    assert cm["false_negatives"] == 1
    assert cm["true_positives"] == 2

    rates = metrics["rates"]
    assert pytest.approx(rates["tpr_recall"], 1e-4) == 2.0 / 3.0
    assert pytest.approx(rates["fpr"], 1e-4) == 1.0 / 3.0
    assert pytest.approx(rates["precision"], 1e-4) == 2.0 / 3.0
    assert pytest.approx(rates["accuracy"], 1e-4) == 4.0 / 6.0


def test_compute_roc_auc():
    y_true = np.array([0, 0, 1, 1])
    # Perfectly separated
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    auc_val, fpr, tpr, thresholds = compute_roc_auc(y_true, scores)
    assert pytest.approx(auc_val, 1e-4) == 1.0
    assert len(fpr) == len(tpr) == len(thresholds)


def test_format_markdown_table():
    headers = ["Method", "ASR (%)", "Linf"]
    rows = [
        ["Baseline", 0.0, 0.0],
        ["FGSM", 15.5, 0.25],
    ]
    table = format_markdown_table(headers, rows)
    assert "| Method | ASR (%) | Linf |" in table
    assert "| :--- | :---: | :---: |" in table
    assert "| Baseline | 0.0000 | 0.0000 |" in table
    assert "| FGSM | 15.5000 | 0.2500 |" in table


def test_wilson_interval_known_values():
    # 0/1000: one-sided upper bound ~0.383% at 95%
    lower, upper = wilson_interval(0, 1000)
    assert lower == 0.0
    assert pytest.approx(upper, abs=1e-6) == 0.0038269

    # 16/1000: 1.6% with 95% interval [0.987%, 2.583%]
    lower, upper = wilson_interval(16, 1000)
    assert pytest.approx(lower, abs=1e-6) == 0.0098722
    assert pytest.approx(upper, abs=1e-6) == 0.0258323

    # Intervals always contain the point estimate and stay within [0, 1]
    for successes, total in [(0, 5000), (1, 5000), (178, 1000), (1000, 1000)]:
        lower, upper = wilson_interval(successes, total)
        assert 0.0 <= lower <= successes / total <= upper <= 1.0

    # Degenerate sample: no information
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_narrower_with_lower_confidence():
    # z = 1.645 (90%) must give a strictly narrower interval than z = 1.96
    lower_90, upper_90 = wilson_interval(16, 1000, z=1.645)
    lower_95, upper_95 = wilson_interval(16, 1000, z=1.96)
    assert lower_90 > lower_95
    assert upper_90 < upper_95


def test_wilson_interval_validation():
    with pytest.raises(ValueError):
        wilson_interval(-1, 1000)
    with pytest.raises(ValueError):
        wilson_interval(10, -5)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_format_count_with_interval():
    assert format_count_with_interval(0, 1000) == "0/1000 (0.00% [0.00–0.38%])"
    assert format_count_with_interval(16, 1000) == "16/1000 (1.60% [0.99–2.58%])"
    assert format_count_with_interval(0, 0) == "0/0 (n/a)"


def test_export_metrics(tmp_path):
    json_path = os.path.join(tmp_path, "sub", "test_metrics.json")
    csv_path = os.path.join(tmp_path, "sub", "test_metrics.csv")

    data = {"test_metric": 42.0, "status": "success"}
    export_metrics_json(data, json_path)
    assert os.path.exists(json_path)
    with open(json_path) as f:
        loaded = json.load(f)
    assert loaded["test_metric"] == 42.0

    headers = ["ColA", "ColB"]
    rows = [[1, 2], [3, 4]]
    export_metrics_csv(headers, rows, csv_path)
    assert os.path.exists(csv_path)
    with open(csv_path) as f:
        content = f.read()
    assert "ColA,ColB" in content
