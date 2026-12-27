"""ORBITRA Stage 4 M3 tests: strategies, live simulation, equivalence, and model status."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas.models import ModelsStatusResponse
from src.api.schemas.simulation import SimulationResponse
from src.api.schemas.strategy import StrategyCatalogResponse
from src.api.services.catalog import ObservationCatalog

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
ARTIFACTS = REPO / "artifacts"
TACOCAT = REPO / "data/raw/cloudsen12plus-l1c-high/.tacocat"

REAL_DATA_PRESENT = (
    (REPORTS / "dataset/canonical_observations.csv").exists()
    and (REPORTS / "stage3/validation/downlink_simulation_results.csv").exists()
    and (REPORTS / "stage3/test/test_downlink_simulation_results.csv").exists()
)


def _fixture_catalog(tmp_path: Path) -> ObservationCatalog:
    df = pd.DataFrame([
        {
            "sample_id": "S1", "acquisition_datetime": "2020-01-01",
            "payload_size_bytes": 100, "valid_pixels": 100, "gt_clear_pixels": 20,
            "fifo_rank": 0, "brightness_clear_pixels": 90,
            "s2cloudless_clear_pixels": 85, "unet_clear_pixels": 80,
        },
        {
            "sample_id": "S2", "acquisition_datetime": "2020-01-02",
            "payload_size_bytes": 100, "valid_pixels": 100, "gt_clear_pixels": 90,
            "fifo_rank": 1, "brightness_clear_pixels": 10,
            "s2cloudless_clear_pixels": 15, "unet_clear_pixels": 20,
        },
        {
            "sample_id": "S3", "acquisition_datetime": "2020-01-03",
            "payload_size_bytes": 50, "valid_pixels": 50, "gt_clear_pixels": 40,
            "fifo_rank": 2, "brightness_clear_pixels": 40,
            "s2cloudless_clear_pixels": 40, "unet_clear_pixels": 40,
        },
    ])
    cat = ObservationCatalog(reports_dir=tmp_path)
    cat._register("validation", df.copy())
    cat._register("test", df.copy())
    return cat


class TestStrategiesAndValidation:
    def test_strategy_catalog_classifications(self, tmp_path):
        app = create_app(catalog=_fixture_catalog(tmp_path), reports_dir=tmp_path, artifacts_dir=tmp_path)
        with TestClient(app) as client:
            r = client.get("/api/strategies")
            assert r.status_code == 200
            cat = StrategyCatalogResponse.model_validate(r.json())
            by_id = {s.id: s for s in cat.items}
            assert set(by_id) == {
                "fifo", "random", "brightness", "s2cloudless",
                "unet_fp32", "all_clear", "oracle_greedy", "fractional_upper_bound",
            }
            assert by_id["unet_fp32"].deployable is True
            assert by_id["unet_fp32"].uses_ground_truth is False
            assert by_id["unet_fp32"].requires_predictions is True
            assert by_id["oracle_greedy"].category == "research_reference"
            assert by_id["oracle_greedy"].uses_ground_truth is True
            assert by_id["oracle_greedy"].deployable is False
            assert by_id["fractional_upper_bound"].category == "theoretical_bound"
            assert by_id["fractional_upper_bound"].executable_in_simulator is False
            assert by_id["all_clear"].category == "research_reference"
            assert by_id["all_clear"].requires_predictions is False

    def test_invalid_simulation_requests_rejected(self, tmp_path):
        app = create_app(catalog=_fixture_catalog(tmp_path), reports_dir=tmp_path, artifacts_dir=tmp_path)
        with TestClient(app) as client:
            assert client.post("/api/simulations", json={"split": "train"}).status_code == 422
            assert client.post("/api/simulations", json={"split": "validation", "budgets": [0.33]}).status_code == 422
            assert client.post("/api/simulations", json={"split": "validation", "strategies": ["fractional_upper_bound"]}).status_code == 422
            assert client.post("/api/simulations", json={"split": "validation", "strategies": ["unknown"]}).status_code == 422

    def test_gt_does_not_affect_predictive_selection_and_skip_works(self, tmp_path):
        cat1 = _fixture_catalog(tmp_path)
        df2 = cat1.get_table("validation")
        df2["gt_clear_pixels"] = [0, 0, 0]  # completely scrub GT
        cat2 = ObservationCatalog(reports_dir=tmp_path)
        cat2._register("validation", df2)
        cat2._register("test", df2)

        req = {
            "split": "validation",
            "strategies": ["unet_fp32"],
            "budgets": [0.50],  # 125 bytes: S1 (100B, 0.80) fits, S2 (100B) skipped, S3 (50B) skipped
            "include_selection": True,
        }
        with TestClient(create_app(catalog=cat1)) as c1, TestClient(create_app(catalog=cat2)) as c2:
            r1 = SimulationResponse.model_validate(c1.post("/api/simulations", json=req).json())
            r2 = SimulationResponse.model_validate(c2.post("/api/simulations", json=req).json())
            assert r1.source == "live"
            assert r1.results[0].selected_sample_ids == r2.results[0].selected_sample_ids
            assert r1.results[0].bytes_used == r2.results[0].bytes_used
            assert r1.results[0].evaluation.evaluation_only is True

    def test_random_seed_reproducibility(self, tmp_path):
        app = create_app(catalog=_fixture_catalog(tmp_path), reports_dir=tmp_path, artifacts_dir=tmp_path)
        req = {
            "split": "validation",
            "strategies": ["random"],
            "budgets": [0.50],
            "random_seed": 7,
            "include_selection": True,
        }
        with TestClient(app) as client:
            r1 = client.post("/api/simulations", json=req).json()
            r2 = client.post("/api/simulations", json=req).json()
            assert r1["results"] == r2["results"]


@pytest.mark.skipif(not REAL_DATA_PRESENT, reason="archived research reports not present")
class TestArchivedLiveEquivalenceAndModels:
    def test_live_simulation_matches_archived_validation_exact(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        ref = pd.read_csv(REPORTS / "stage3/validation/downlink_simulation_results.csv")
        ref_rnd = pd.read_csv(REPORTS / "stage3/validation/downlink_random_seed_results.csv")
        label_to_id = {
            "FIFO": "fifo", "Brightness": "brightness", "s2cloudless": "s2cloudless",
            "U-Net FP32": "unet_fp32", "Oracle Greedy": "oracle_greedy",
            "All-Clear Reference": "all_clear",
        }
        with TestClient(app) as client:
            resp = client.post("/api/simulations", json={"split": "validation", "random_seeds": 30})
            assert resp.status_code == 200
            live = SimulationResponse.model_validate(resp.json())
            assert live.source == "live"
            assert live.observations == 612

            for r in ref[ref["strategy"] != "Random"].itertuples():
                sid = label_to_id[r.strategy]
                m = next(
                    x for x in live.results
                    if x.strategy_id == sid and abs(x.budget_fraction - r.budget_fraction) < 1e-9
                )
                assert m.selected_observations == int(r.selected_observations)
                assert m.bytes_used == int(r.bytes_used)
                assert m.evaluation.gt_clear_pixels_delivered == int(r.gt_clear_pixels_delivered)
                assert m.evaluation.percent_of_all_gt_clear == pytest.approx(
                    float(r.percent_of_all_gt_clear), abs=1e-9
                )
                assert m.evaluation.fractional_upper_bound_clear_pixels == pytest.approx(
                    float(r.fractional_upper_bound_clear_pixels), abs=1e-4
                )

            for b in (0.10, 0.25, 0.50, 0.75):
                sub = ref_rnd[np.isclose(ref_rnd["budget_fraction"], b)]
                rs = next(x for x in live.random_summary if abs(x.budget_fraction - b) < 1e-9)
                assert rs.seeds == 30
                assert rs.mean_percent_of_all_gt_clear == pytest.approx(
                    float(sub["percent_of_all_gt_clear"].mean()), abs=1e-9
                )

    def test_live_simulation_matches_archived_test_exact(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        ref = pd.read_csv(REPORTS / "stage3/test/test_downlink_simulation_results.csv")
        ref_rnd = pd.read_csv(REPORTS / "stage3/test/test_downlink_random_summary.csv")
        ref_ub = pd.read_csv(REPORTS / "stage3/test/test_fractional_upper_bound.csv")
        label_to_id = {
            "FIFO": "fifo", "Brightness": "brightness", "s2cloudless": "s2cloudless",
            "U-Net": "unet_fp32", "Oracle Greedy": "oracle_greedy", "All-Clear": "all_clear",
        }
        with TestClient(app) as client:
            resp = client.post("/api/simulations", json={"split": "test", "random_seeds": 30})
            assert resp.status_code == 200
            live = SimulationResponse.model_validate(resp.json())
            assert live.source == "live"
            assert live.observations == 1060

            for r in ref.itertuples():
                sid = label_to_id[r.strategy]
                m = next(
                    x for x in live.results
                    if x.strategy_id == sid and abs(x.budget_fraction - r.budget_fraction) < 1e-9
                )
                assert m.selected_observations == int(r.images_selected)
                assert m.bytes_used == int(r.bytes_used)
                assert m.evaluation.gt_clear_pixels_delivered == int(r.true_clear_pixels_delivered)
                assert m.evaluation.percent_of_all_gt_clear == pytest.approx(
                    float(r.percent_of_all_gt_clear_delivered), abs=1e-9
                )

            for r in ref_ub.itertuples():
                ub = next(x for x in live.upper_bound if abs(x.budget_fraction - r.budget_fraction) < 1e-9)
                assert ub.fractional_upper_bound_clear_pixels == pytest.approx(
                    float(r.fractional_upper_bound_clear_pixels), abs=1e-4
                )

            for r in ref_rnd.itertuples():
                rs = next(x for x in live.random_summary if abs(x.budget_fraction - r.budget_fraction) < 1e-9)
                assert rs.seeds == 30
                assert rs.mean_percent_of_all_gt_clear == pytest.approx(
                    float(r.random_mean_percent), abs=1e-9
                )

    def test_models_status_metadata_only_and_int8_rejected(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            r = client.get("/api/models/status")
            assert r.status_code == 200
            ms = ModelsStatusResponse.model_validate(r.json())
            by_id = {m.id: m for m in ms.items}
            fp32 = by_id["unet_fp32_onnx"]
            assert fp32.deployable is True
            assert fp32.loaded is False  # never loads ONNX just to serve status
            assert fp32.opset_version == 17
            onnx_file = ARTIFACTS / "onnx/orbitra_fp32.onnx"
            if onnx_file.exists():
                assert fp32.available is True
                actual_sha = hashlib.sha256(onnx_file.read_bytes()).hexdigest()
                assert fp32.sha256 == actual_sha
            int8 = by_id["unet_int8_static"]
            assert int8.status == "rejected"
            assert int8.deployable is False
            assert int8.available is False
