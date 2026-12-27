"""ORBITRA Stage 4 M2 tests: archived results and experiments APIs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas.experiments import ExperimentDetail, ExperimentListResponse
from src.api.schemas.results import (
    ComparisonResponse,
    TestResultsResponse,
    ValidationResultsResponse,
)

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
ARTIFACTS = REPO / "artifacts"
TACOCAT = REPO / "data/raw/cloudsen12plus-l1c-high/.tacocat"

REAL_DATA_PRESENT = (
    (REPORTS / "stage3/validation/downlink_simulation_results.csv").exists()
    and (REPORTS / "stage3/test/test_downlink_simulation_results.csv").exists()
    and (REPORTS / "stage2/final_test_evaluation.json").exists()
)


class TestMissingReportsErrorHandling:
    def test_missing_results_return_503_with_detail(self, tmp_path):
        app = create_app(reports_dir=tmp_path, artifacts_dir=tmp_path, tacocat_dir=tmp_path)
        with TestClient(app) as client:
            for path in ("/api/results/validation", "/api/results/test", "/api/results/comparison"):
                r = client.get(path)
                assert r.status_code == 503
                assert r.json()["code"] == "service_unavailable"
                assert "missing" in r.json()["detail"].lower()

    def test_malformed_csv_returns_503(self, tmp_path):
        val_dir = tmp_path / "stage3/validation"
        val_dir.mkdir(parents=True)
        (val_dir / "downlink_simulation_results.csv").write_text("bad_col\n1\n", encoding="utf-8")
        app = create_app(reports_dir=tmp_path, artifacts_dir=tmp_path, tacocat_dir=tmp_path)
        with TestClient(app) as client:
            r = client.get("/api/results/validation")
            assert r.status_code == 503
            assert "missing required columns" in r.json()["detail"].lower()

    def test_experiments_empty_when_no_reports(self, tmp_path):
        app = create_app(reports_dir=tmp_path, artifacts_dir=tmp_path, tacocat_dir=tmp_path)
        with TestClient(app) as client:
            r = client.get("/api/experiments")
            assert r.status_code == 200
            assert r.json() == {"items": [], "total": 0}
            r404 = client.get("/api/experiments/nonexistent")
            assert r404.status_code == 404
            assert r404.json()["code"] == "not_found"


@pytest.mark.skipif(not REAL_DATA_PRESENT, reason="archived research reports not present")
class TestArchivedResultsAndExperiments:
    def test_validation_results_schema_and_values(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            r = client.get("/api/results/validation")
            assert r.status_code == 200
            payload = ValidationResultsResponse.model_validate(r.json())
            assert payload.source == "archived"
            assert payload.split == "validation"
            assert payload.observations == 612
            assert payload.total_payload_bytes == 2_520_116_887
            assert payload.total_gt_clear_pixels == 262_133_336
            assert payload.budgets == [0.1, 0.25, 0.5, 0.75]
            assert "paired_observation" in payload.bootstrap
            assert "roi_cluster" in payload.bootstrap
            assert len(payload.random_summary) == 4
            assert all(row.seeds == 30 for row in payload.random_summary)

            # Spot check verified U-Net FP32 @ 50%
            row = next(
                x for x in payload.downlink
                if x.strategy == "U-Net FP32" and abs(x.budget_fraction - 0.5) < 1e-9
            )
            assert row.selected_observations == 228
            assert row.gt_clear_pixels_delivered == 196_978_550
            assert row.percent_of_all_gt_clear == pytest.approx(75.1444104766591)

    def test_test_results_separated_from_validation(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            r = client.get("/api/results/test")
            assert r.status_code == 200
            payload = TestResultsResponse.model_validate(r.json())
            assert payload.source == "archived"
            assert payload.split == "test"
            assert payload.split_label == "held_out_test"
            assert payload.observations == 1060
            assert payload.unique_rois == 280
            assert payload.total_payload_bytes == 3_452_391_979
            assert payload.total_gt_clear_pixels == 353_240_288
            # No observation-level bootstrap claimed on test
            assert "paired_observation" not in payload.bootstrap
            assert "roi_cluster" in payload.bootstrap
            assert len(payload.bootstrap["roi_cluster"]) == 4

            # Spot check verified U-Net @ 50% held-out test
            row = next(
                x for x in payload.downlink
                if x.strategy == "U-Net" and abs(x.budget_fraction - 0.5) < 1e-9
            )
            assert row.percent_of_all_gt_clear == pytest.approx(76.1892, abs=1e-3)

    def test_comparison_endpoint_keeps_splits_distinct(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            r = client.get("/api/results/comparison")
            assert r.status_code == 200
            cmp = ComparisonResponse.model_validate(r.json())
            assert cmp.source == "archived"
            assert cmp.validation.split == "validation"
            assert cmp.validation.observations == 612
            assert cmp.test.split == "test"
            assert cmp.test.observations == 1060
            val_ids = {s.strategy_id for s in cmp.validation.strategies}
            test_ids = {s.strategy_id for s in cmp.test.strategies}
            assert "unet_fp32" in val_ids and "fractional_upper_bound" in val_ids
            assert val_ids == test_ids

    def test_experiments_listing_and_detail(self):
        app = create_app(reports_dir=REPORTS, artifacts_dir=ARTIFACTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            lr = client.get("/api/experiments")
            assert lr.status_code == 200
            listing = ExperimentListResponse.model_validate(lr.json())
            assert listing.total >= 6
            ids = {item.id for item in listing.items}
            assert "stage2_test_segmentation" in ids
            assert "stage2_int8_investigation" in ids
            assert "stage3_validation_downlink" in ids
            assert "stage3_test_downlink" in ids

            dr = client.get("/api/experiments/stage2_int8_investigation")
            assert dr.status_code == 200
            detail = ExperimentDetail.model_validate(dr.json())
            assert detail.split == "validation"
            assert detail.status == "completed_rejected"

            r404 = client.get("/api/experiments/unknown_experiment_id")
            assert r404.status_code == 404
