"""Phase 3 tests: paired observation-level and ROI-cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.bootstrap import (
    paired_observation_bootstrap,
    paired_roi_cluster_bootstrap,
)


def _synthetic_df() -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(12)],
        "roi_id": [f"roi_{i // 3}" for i in range(12)],
        "payload_bytes": [100] * 12,
        "gt_clear_pixels": [90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 2, 1],
        "pred_a": [90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 2, 1],   # perfect
        "pred_b": [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90],   # inverted
    })


def test_observation_bootstrap_reproducible_and_sign():
    df = _synthetic_df()
    b1, s1 = paired_observation_bootstrap(
        df, pred_col_a="pred_a", pred_col_b="pred_b",
        budgets=(0.25, 0.50), n_resamples=50, seed=42,
    )
    b2, s2 = paired_observation_bootstrap(
        df, pred_col_a="pred_a", pred_col_b="pred_b",
        budgets=(0.25, 0.50), n_resamples=50, seed=42,
    )
    assert len(b1) == 100
    assert s1.equals(s2)
    assert (s1["bootstrap_unit"] == "observation").all()
    assert (s1["mean_difference_percentage_points"] > 0).all()
    assert (s1["ci95_difference_lower"] <= s1["ci95_difference_upper"]).all()


def test_roi_cluster_bootstrap_reproducible_and_grouped():
    df = _synthetic_df()
    b1, s1 = paired_roi_cluster_bootstrap(
        df, pred_col_a="pred_a", pred_col_b="pred_b",
        budgets=(0.25, 0.50), n_resamples=50, seed=42,
    )
    _, s2 = paired_roi_cluster_bootstrap(
        df, pred_col_a="pred_a", pred_col_b="pred_b",
        budgets=(0.25, 0.50), n_resamples=50, seed=42,
    )
    assert len(b1) == 100
    assert s1.equals(s2)
    assert (s1["bootstrap_unit"] == "ROI cluster").all()
    assert (s1["roi_clusters"] == 4).all()
    assert (s1["mean_difference_pp"] > 0).all()
    assert (s1["ci_2_5_pp"] <= s1["ci_97_5_pp"]).all()


def test_missing_roi_rejected():
    df = _synthetic_df()
    df.loc[0, "roi_id"] = np.nan
    with pytest.raises(ValueError, match="missing ROI"):
        paired_roi_cluster_bootstrap(
            df, pred_col_a="pred_a", pred_col_b="pred_b",
            budgets=(0.5,), n_resamples=5, seed=0,
        )
