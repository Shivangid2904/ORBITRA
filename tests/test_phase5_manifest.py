"""Phase 5 tests: manifest validation and end-to-end integration with simulator."""

from __future__ import annotations

from pathlib import Path

from src.data.manifest import load_test_table, load_validation_table
from src.triage.simulator import run_downlink_simulation

REPO = Path(__file__).resolve().parents[1]


def test_load_validation_table_and_simulate():
    df = load_validation_table(
        REPO / "reports/dataset/canonical_observations.csv",
        REPO / "reports/stage3/validation/brightness_validation_predictions.csv",
        REPO / "reports/stage3/validation/unet_fp32_validation_predictions.csv",
        REPO / "reports/stage3/validation/s2cloudless_validation_predictions.csv",
    )
    assert len(df) == 612
    assert int(df["valid_pixels"].sum()) == 427_080_613
    assert int(df["gt_clear_pixels"].sum()) == 262_133_336
    sim_df, rnd_df, ub_df = run_downlink_simulation(
        df,
        predicted_clear_cols={
            "Brightness": "brightness_clear_pixels",
            "s2cloudless": "s2cloudless_clear_pixels",
            "U-Net FP32": "unet_clear_pixels",
        },
        random_seeds=(0, 1),
    )
    assert len(sim_df) == 24  # 6 strategies x 4 budgets
    assert len(rnd_df) == 8   # 2 seeds x 4 budgets
    assert len(ub_df) == 4


def test_load_test_table_and_simulate():
    df = load_test_table(
        REPO / "reports/stage3/test/test_observation_manifest.csv",
        REPO / "reports/stage3/test/test_full_resolution_audit.csv",
        REPO / "reports/stage3/test/brightness_test_predictions.csv",
        REPO / "reports/stage3/test/unet_test_predictions.csv",
        REPO / "reports/stage3/test/s2cloudless_test_predictions.csv",
    )
    assert len(df) == 1060
    assert int(df["valid_pixels"].sum()) == 583_545_975
    assert int(df["gt_clear_pixels"].sum()) == 353_240_288
    sim_df, _, ub_df = run_downlink_simulation(
        df,
        predicted_clear_cols={
            "Brightness": "brightness_clear_pixels",
            "s2cloudless": "s2cloudless_clear_pixels",
            "U-Net": "unet_clear_pixels",
        },
        random_seeds=(0,),
    )
    assert len(sim_df) == 24
    assert len(ub_df) == 4
