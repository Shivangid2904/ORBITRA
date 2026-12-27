"""ORBITRA Milestone 1 regression & equivalence tests.

Compares extracted modules directly against the verified Stage 3 reference
artifacts in ``reports/`` without modifying any report, notebook, or model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.tiling import (
    TILE_SIZE,
    count_tiles,
    make_tiles,
    pad_tile,
    slice_precomputed_valid_mask,
)
from src.triage.ranking import (
    all_clear_scores,
    fractional_knapsack_upper_bound,
    greedy_select,
    oracle_greedy_scores,
    select_observations,
)
from src.triage.simulator import DEFAULT_BUDGETS, run_downlink_simulation

REPO = Path(__file__).resolve().parents[1]
VAL_DIR = REPO / "reports/stage3/validation"
TEST_DIR = REPO / "reports/stage3/test"
DATA_DIR = REPO / "reports/dataset"


# ---------------------------------------------------------------- helpers

def _load_validation_merged() -> pd.DataFrame:
    canon = pd.read_csv(DATA_DIR / "canonical_observations.csv")
    br = pd.read_csv(VAL_DIR / "brightness_validation_predictions.csv")
    un = pd.read_csv(VAL_DIR / "unet_fp32_validation_predictions.csv")
    s2 = pd.read_csv(VAL_DIR / "s2cloudless_validation_predictions.csv")

    canon = canon[["sample_id", "payload_size_bytes", "acquisition_datetime"]].copy()
    canon["sample_id"] = canon["sample_id"].astype(str)
    canon = canon.sort_values(["acquisition_datetime", "sample_id"], kind="mergesort").reset_index(drop=True)
    canon["fifo_rank"] = np.arange(len(canon))

    df = canon.merge(
        br[["sample_id", "predicted_clear_pixels"]].rename(columns={"predicted_clear_pixels": "brightness_clear_pixels"}),
        on="sample_id", validate="one_to_one",
    ).merge(
        un[["sample_id", "valid_pixels", "gt_clear_pixels", "unet_predicted_clear_pixels"]].rename(
            columns={"unet_predicted_clear_pixels": "unet_clear_pixels"}
        ),
        on="sample_id", validate="one_to_one",
    ).merge(
        s2[["sample_id", "predicted_clear_pixels"]].rename(columns={"predicted_clear_pixels": "s2cloudless_clear_pixels"}),
        on="sample_id", validate="one_to_one",
    )
    assert len(df) == 612
    return df


def _load_test_merged() -> pd.DataFrame:
    manifest = pd.read_csv(TEST_DIR / "test_observation_manifest.csv")
    audit = pd.read_csv(TEST_DIR / "test_full_resolution_audit.csv")
    br = pd.read_csv(TEST_DIR / "brightness_test_predictions.csv")
    s2 = pd.read_csv(TEST_DIR / "s2cloudless_test_predictions.csv")
    un = pd.read_csv(TEST_DIR / "unet_test_predictions.csv")

    df = manifest[["sample_id", "acquisition_datetime"]].copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df = df.merge(
        audit[["sample_id", "payload_bytes", "valid_pixels", "gt_clear_pixels"]],
        on="sample_id", validate="one_to_one",
    )
    df = df.sort_values(["acquisition_datetime", "sample_id"], kind="mergesort").reset_index(drop=True)
    df["fifo_rank"] = np.arange(len(df))

    for name, pdf in (("Brightness", br), ("s2cloudless", s2), ("U-Net", un)):
        pcol = [c for c in pdf.columns if "predicted_clear" in c.lower()][0]
        df = df.merge(
            pdf[["sample_id", pcol]].rename(columns={pcol: f"{name}_clear_pixels"}),
            on="sample_id", validate="one_to_one",
        )
    assert len(df) == 1060
    return df


# ---------------------------------------------------------------- tiling

class TestTiling:
    def test_standard_and_large_scene_counts(self):
        tiles_512 = list(make_tiles(512, 512, TILE_SIZE))
        assert tiles_512 == [(0, 0, 512, 512)]
        assert count_tiles(512, 512, TILE_SIZE) == 1

        tiles_2048 = list(make_tiles(2048, 2048, TILE_SIZE))
        assert len(tiles_2048) == 16
        assert count_tiles(2048, 2048, TILE_SIZE) == 16
        # Verify complete, non-overlapping coverage
        cov = np.zeros((2048, 2048), dtype=np.int32)
        for y0, x0, y1, x1 in tiles_2048:
            cov[y0:y1, x0:x1] += 1
        assert (cov == 1).all()

    def test_boundary_tile_and_padding(self):
        tiles = list(make_tiles(600, 700, 512))
        assert len(tiles) == 4
        assert tiles[-1] == (512, 512, 600, 700)

        small = np.ones((4, 88, 188), dtype=np.uint16) * 7
        padded = pad_tile(small, 512)
        assert padded.shape == (4, 512, 512) and padded.dtype == np.uint16
        assert (padded[:, :88, :188] == 7).all()
        assert (padded[:, 88:, :] == 0).all()
        assert (padded[:, :, 188:] == 0).all()

        # Pre-tile mask preserves full-image validity count
        full_mask = np.ones((600, 700), dtype=bool)
        full_mask[590:, :] = False
        total = sum(int(slice_precomputed_valid_mask(full_mask, *t).sum()) for t in tiles)
        assert total == int(full_mask.sum())

    def test_audit_total_tile_counts_match(self):
        audit = pd.read_csv(TEST_DIR / "test_full_resolution_audit.csv")
        computed = sum(count_tiles(int(r.height), int(r.width)) for r in audit.itertuples())
        assert computed == 2335
        assert computed == int(audit["tile_count"].sum())


# ---------------------------------------------------------------- equivalence

class TestValidationEquivalence:
    def test_validation_deterministic_strategies_exact(self):
        df = _load_validation_merged()
        ref = pd.read_csv(VAL_DIR / "downlink_simulation_results.csv")
        ref_rnd = pd.read_csv(VAL_DIR / "downlink_random_seed_results.csv")
        val_seeds = sorted(ref_rnd["random_seed"].unique().astype(int).tolist())

        sim_df, rnd_df, _ = run_downlink_simulation(
            df,
            predicted_clear_cols={
                "Brightness": "brightness_clear_pixels",
                "s2cloudless": "s2cloudless_clear_pixels",
                "U-Net FP32": "unet_clear_pixels",
            },
            budgets=DEFAULT_BUDGETS,
            random_seeds=val_seeds,
            all_clear_label="All-Clear Reference",
            oracle_label="Oracle Greedy",
        )

        det_ref = ref[ref["strategy"] != "Random"]
        for r in det_ref.itertuples():
            match = sim_df[
                (sim_df["strategy"] == r.strategy)
                & (np.isclose(sim_df["budget_fraction"], r.budget_fraction))
            ]
            assert len(match) == 1
            m = match.iloc[0]
            assert int(m["selected_observations"]) == int(r.selected_observations)
            assert int(m["bytes_used"]) == int(r.bytes_used)
            assert int(m["gt_clear_pixels_delivered"]) == int(r.gt_clear_pixels_delivered)
            assert m["fractional_upper_bound_clear_pixels"] == pytest.approx(
                float(r.fractional_upper_bound_clear_pixels), abs=1e-4
            )
            assert int(m["bytes_used"]) <= int(m["budget_bytes"])

        # Random seed replay exact check
        for r in ref_rnd.itertuples():
            match = rnd_df[
                (rnd_df["random_seed"] == int(r.random_seed))
                & (np.isclose(rnd_df["budget_fraction"], r.budget_fraction))
            ]
            assert len(match) == 1
            m = match.iloc[0]
            assert int(m["selected_observations"]) == int(r.selected_observations)
            assert int(m["bytes_used"]) == int(r.bytes_used)
            assert int(m["gt_clear_pixels_delivered"]) == int(r.gt_clear_pixels_delivered)


class TestTestEquivalence:
    def test_test_deterministic_random_and_upper_bound_exact(self):
        df = _load_test_merged()
        ref = pd.read_csv(TEST_DIR / "test_downlink_simulation_results.csv")
        ref_rnd = pd.read_csv(TEST_DIR / "test_downlink_random_seed_results.csv")
        ref_ub = pd.read_csv(TEST_DIR / "test_fractional_upper_bound.csv")

        sim_df, rnd_df, ub_df = run_downlink_simulation(
            df,
            predicted_clear_cols={
                "Brightness": "Brightness_clear_pixels",
                "s2cloudless": "s2cloudless_clear_pixels",
                "U-Net": "U-Net_clear_pixels",
            },
            budgets=DEFAULT_BUDGETS,
            random_seeds=range(30),
            payload_col="payload_bytes",
            all_clear_label="All-Clear",
            oracle_label="Oracle Greedy",
        )

        # Deterministic strategies exact integer equality
        for r in ref.itertuples():
            match = sim_df[
                (sim_df["strategy"] == r.strategy)
                & (np.isclose(sim_df["budget_fraction"], r.budget_fraction))
            ]
            assert len(match) == 1
            m = match.iloc[0]
            assert int(m["selected_observations"]) == int(r.images_selected)
            assert int(m["bytes_used"]) == int(r.bytes_used)
            assert int(m["gt_clear_pixels_delivered"]) == int(r.true_clear_pixels_delivered)
            assert int(m["bytes_used"]) <= int(m["budget_bytes"])

        # Fractional upper bound exact match within 1e-4 px
        for r in ref_ub.itertuples():
            match = ub_df[np.isclose(ub_df["budget_fraction"], r.budget_fraction)]
            assert len(match) == 1
            assert float(match.iloc[0]["fractional_upper_bound_clear_pixels"]) == pytest.approx(
                float(r.fractional_upper_bound_clear_pixels), abs=1e-4
            )

        # Random 30 seeds exact replay
        for r in ref_rnd.itertuples():
            match = rnd_df[
                (rnd_df["random_seed"] == int(r.seed))
                & (np.isclose(rnd_df["budget_fraction"], r.budget_fraction))
            ]
            assert len(match) == 1
            m = match.iloc[0]
            assert int(m["selected_observations"]) == int(r.images_selected)
            assert int(m["bytes_used"]) == int(r.bytes_used)
            assert int(m["gt_clear_pixels_delivered"]) == int(r.true_clear_pixels_delivered)


# ---------------------------------------------------------------- invariants

class TestInvariants:
    def test_skip_if_doesnt_fit_and_tie_breaking(self):
        df = pd.DataFrame({
            "sample_id": ["b", "a", "c"],
            "payload_size_bytes": [100, 100, 50],
            "valid_pixels": [100, 100, 40],
            "gt_clear_pixels": [80, 80, 30],
            "pred": [80, 80, 30],
        })
        df["score"] = df["pred"] / df["payload_size_bytes"]
        # Budget 150: tie between 'a' and 'b' picks 'a' first, skips 'b' (doesn't fit), picks 'c'
        sel = greedy_select(df, "score", 150)
        assert sel["selected_sample_ids"] == ["a", "c"]
        assert sel["bytes_used"] == 150
        assert sel["gt_clear_pixels_delivered"] == 110

    def test_all_clear_vs_oracle_and_gt_isolation(self):
        df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "payload_size_bytes": [100, 100],
            "valid_pixels": [100, 50],
            "gt_clear_pixels": [10, 50],
            "pred_clear": [90, 20],
        })
        assert list(all_clear_scores(df)) == [1.0, 0.5]
        assert list(oracle_greedy_scores(df)) == [0.1, 0.5]

        # Scrambling GT must not change which IDs a predictive strategy selects
        df["pred_score"] = df["pred_clear"] / df["payload_size_bytes"]
        sel1 = greedy_select(df, "pred_score", 100)
        df2 = df.copy()
        df2["gt_clear_pixels"] = [0, 0]
        sel2 = greedy_select(df2, "pred_score", 100)
        assert sel1["selected_sample_ids"] == sel2["selected_sample_ids"]

    def test_fractional_upper_bound_exceeds_or_equals_oracle_greedy(self):
        df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "payload_size_bytes": [80, 100],
            "gt_clear_pixels": [60, 70],
        })
        df["oracle"] = oracle_greedy_scores(df)
        og = greedy_select(df, "oracle", 120)["gt_clear_pixels_delivered"]
        fub = fractional_knapsack_upper_bound(df, 120)
        assert fub >= og
        assert fub == pytest.approx(60.0 + 0.4 * 70.0)

    def test_invalid_payload_rejected(self):
        df = pd.DataFrame({
            "sample_id": ["s1"],
            "payload_size_bytes": [0],
            "valid_pixels": [100],
            "gt_clear_pixels": [50],
        })
        with pytest.raises(ValueError, match="strictly positive"):
            all_clear_scores(df)
        with pytest.raises(ValueError, match="non-positive"):
            select_observations(df, 100)
