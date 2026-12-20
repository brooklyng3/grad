"""CPU-only checks for the AfterImage feature-attribution map."""

import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from feature_group_attribution import (  # noqa: E402
    _markdown,
    _metrics,
    build_feature_map,
    kind_masks,
)
from src.utils.constraints import (  # noqa: E402
    COV_FEATURE_INDICES,
    IAT_STAT_INDICES,
    PCC_FEATURE_INDICES,
    SIZE_MEAN_INDICES,
)


def test_feature_map_matches_extractor_headers():
    feature_map = build_feature_map()

    assert len(feature_map.names) == 100
    assert dict(zip(*np.unique(feature_map.blocks, return_counts=True))) == {
        "HH": 35,
        "HH_jit": 15,
        "HpHp": 35,
        "MI": 15,
    }
    assert set(feature_map.lambdas.tolist()) == {5.0, 3.0, 1.0, 0.1, 0.01}

    assert [i for i, s in enumerate(feature_map.stats) if s == "cov"] == (
        COV_FEATURE_INDICES
    )
    assert [i for i, s in enumerate(feature_map.stats) if s == "pcc"] == (
        PCC_FEATURE_INDICES
    )
    assert [
        i
        for i, (block, stat) in enumerate(zip(feature_map.blocks, feature_map.stats))
        if stat == "mean" and block != "HH_jit"
    ] == SIZE_MEAN_INDICES
    assert sorted(
        i
        for i, (block, stat) in enumerate(zip(feature_map.blocks, feature_map.stats))
        if block == "HH_jit" and stat in ("mean", "std")
    ) == sorted(IAT_STAT_INDICES)


def test_kind_masks_partition_all_features():
    masks = kind_masks(build_feature_map())
    assert int(masks["rate"].sum()) == 20
    assert int(masks["jitter"].sum()) == 10
    assert int(masks["size_std"].sum()) == 15
    assert int(masks["size_mean"].sum()) == 15
    assert int(masks["corr"].sum()) == 20
    assert int(masks["radius"].sum()) == 10
    assert int(masks["magnitude"].sum()) == 10

    disjoint = (
        masks["rate"]
        | masks["jitter"]
        | masks["size_std"]
        | masks["size_mean"]
        | masks["corr"]
        | masks["radius"]
        | masks["magnitude"]
    )
    assert int(disjoint.sum()) == 100
    assert int((masks["jitter"] & masks["size_std"]).sum()) == 0


def test_metrics_use_signed_required_displacement():
    abs_delta = np.ones((2, 3))
    signed_delta = -np.ones((2, 3))
    abs_required = np.ones((2, 3))
    signed_required = -np.ones((2, 3))
    row_mask = np.ones(2, dtype=bool)
    feature_mask = np.ones(3, dtype=bool)

    metrics = _metrics(
        abs_delta,
        signed_delta,
        abs_required,
        signed_required,
        row_mask,
        feature_mask,
        16.0,
    )

    assert metrics is not None
    assert metrics["sign_match"] == 1.0
    assert abs(metrics["cosine"] - 1.0) < 1e-9
    assert abs(metrics["achieved_required_ratio"] - 1.0) < 1e-9


def test_markdown_escapes_pipes_inside_cells():
    lines = _markdown(["mean |delta|"], [["1.23 | 4.56"]])
    assert lines[0] == "| mean \\|delta\\| |"
    assert lines[2] == "| 1.23 \\| 4.56 |"
