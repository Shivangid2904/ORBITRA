"""ORBITRA Stage 4 Milestone 1 — FastAPI catalog & health endpoint tests.

Includes:
- Fixture-based tests that always run independently (even on a fresh clone
  without research CSVs or ``sample.parquet``).
- Real-data tests verifying actual validation (612) and test (1,060) catalogs,
  which skip cleanly with a clear reason if required report files are absent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas.observation import ObservationDetail, ObservationPage
from src.api.services.catalog import FORBIDDEN_RESPONSE_FIELDS, ObservationCatalog

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
TACOCAT = REPO / "data/raw/cloudsen12plus-l1c-high/.tacocat"

REAL_DATA_PRESENT = (
    (REPORTS / "dataset/canonical_observations.csv").exists()
    and (REPORTS / "stage3/validation/unet_fp32_validation_predictions.csv").exists()
    and (REPORTS / "stage3/validation/brightness_validation_predictions.csv").exists()
    and (REPORTS / "stage3/validation/s2cloudless_validation_predictions.csv").exists()
    and (REPORTS / "stage3/test/test_observation_manifest.csv").exists()
    and (REPORTS / "stage3/test/test_full_resolution_audit.csv").exists()
    and (REPORTS / "stage3/test/unet_test_predictions.csv").exists()
    and (REPORTS / "stage3/test/brightness_test_predictions.csv").exists()
    and (REPORTS / "stage3/test/s2cloudless_test_predictions.csv").exists()
)


def _assert_no_forbidden_keys(obj) -> None:
    """Recursively verify no ground-truth/evaluation fields leak anywhere."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in FORBIDDEN_RESPONSE_FIELDS, f"forbidden GT field leaked: {k}"
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _build_fixture_catalog(tmp_path: Path) -> ObservationCatalog:
    """Build a minimal fixture catalog with intentionally missing optional fields."""
    val_df = pd.DataFrame([
        {
            "sample_id": "VAL_1",
            "acquisition_datetime": "2020-01-01T00:00:00+00:00",
            "payload_size_bytes": 1000,
            "valid_pixels": 100,
            "gt_clear_pixels": 80,
            "fifo_rank": 0,
            "brightness_clear_pixels": 70,
            "s2cloudless_clear_pixels": 75,
            "unet_clear_pixels": 78,
            # intentionally omit height, width, roi_id, source_archive, etc.
        },
        {
            "sample_id": "VAL_2",
            "acquisition_datetime": "2020-01-02T00:00:00+00:00",
            "payload_size_bytes": 2000,
            "valid_pixels": 200,
            "gt_clear_pixels": 120,
            "fifo_rank": 1,
            "roi_id": "ROI_A",
            "brightness_clear_pixels": 100,
            "s2cloudless_clear_pixels": 110,
            "unet_clear_pixels": 115,
        },
    ])
    test_df = pd.DataFrame([
        {
            "sample_id": "TEST_1",
            "acquisition_datetime": "2021-01-01T00:00:00+00:00",
            "payload_size_bytes": 1500,
            "valid_pixels": 150,
            "gt_clear_pixels": 90,
            "fifo_rank": 0,
            "roi_id": "ROI_T1",
            "height": 512,
            "width": 512,
            "brightness_clear_pixels": 80,
            "s2cloudless_clear_pixels": 85,
            "unet_clear_pixels": 88,
        }
    ])
    cat = ObservationCatalog(reports_dir=tmp_path)
    cat._register("validation", val_df)
    cat._register("test", test_df)
    return cat


# ---------------------------------------------------------------- fixture tests

class TestFixtureAPI:
    def test_startup_health_and_openapi(self, tmp_path):
        app = create_app(catalog=_build_fixture_catalog(tmp_path))
        with TestClient(app) as client:
            r = client.get("/api/health")
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "ok"
            assert body["catalog"] == {"loaded": True, "validation": 2, "test": 1}
            # OpenAPI schema generation works
            spec = client.get("/openapi.json")
            assert spec.status_code == 200
            paths = spec.json()["paths"]
            assert "/api/health" in paths
            assert "/api/observations" in paths
            assert "/api/observations/{observation_id}" in paths

    def test_missing_optional_fields_are_none_and_gt_excluded(self, tmp_path):
        app = create_app(catalog=_build_fixture_catalog(tmp_path))
        with TestClient(app) as client:
            lr = client.get("/api/observations?split=validation&page=1&page_size=10")
            assert lr.status_code == 200
            page = ObservationPage.model_validate(lr.json())
            _assert_no_forbidden_keys(lr.json())
            assert page.total == 2
            item0 = page.items[0]
            assert item0.sample_id == "VAL_1"
            assert item0.roi_id is None
            assert item0.height is None
            assert item0.width is None

            dr = client.get("/api/observations/VAL_1?split=validation")
            assert dr.status_code == 200
            detail = ObservationDetail.model_validate(dr.json())
            _assert_no_forbidden_keys(dr.json())
            assert detail.roi_id is None
            assert detail.height is None
            assert detail.width is None
            assert detail.source_archive is None
            assert detail.radio_add_offset is None

    def test_pagination_sorting_roi_and_errors(self, tmp_path):
        app = create_app(catalog=_build_fixture_catalog(tmp_path))
        with TestClient(app) as client:
            # Pagination
            p2 = client.get("/api/observations?split=validation&page=2&page_size=1")
            assert p2.status_code == 200
            assert p2.json()["total"] == 2
            assert [x["sample_id"] for x in p2.json()["items"]] == ["VAL_2"]

            # ROI filter
            rf = client.get("/api/observations?split=validation&roi_id=ROI_A")
            assert rf.status_code == 200
            assert rf.json()["total"] == 1
            assert rf.json()["items"][0]["sample_id"] == "VAL_2"

            # Sorting descending by payload_size_bytes
            sd = client.get("/api/observations?split=validation&sort_by=payload_size_bytes&order=desc")
            assert sd.status_code == 200
            assert [x["sample_id"] for x in sd.json()["items"]] == ["VAL_2", "VAL_1"]

            # Invalid split
            bad_split = client.get("/api/observations?split=train")
            assert bad_split.status_code == 422
            assert bad_split.json()["code"] == "validation_error"

            # Unknown observation
            missing = client.get("/api/observations/DOES_NOT_EXIST?split=validation")
            assert missing.status_code == 404
            assert missing.json()["code"] == "not_found"

            # Forbidden GT sort field rejected
            bad_sort = client.get("/api/observations?split=validation&sort_by=gt_clear_pixels")
            assert bad_sort.status_code == 422

    def test_unavailable_catalog_returns_503(self, tmp_path):
        app = create_app(reports_dir=tmp_path / "missing", tacocat_dir=tmp_path / "no_tacocat")
        with TestClient(app) as client:
            h = client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["status"] == "degraded"
            assert h.json()["catalog"]["loaded"] is False
            r = client.get("/api/observations?split=validation")
            assert r.status_code == 503
            assert r.json()["code"] == "service_unavailable"


# ---------------------------------------------------------------- real-data tests

@pytest.mark.skipif(not REAL_DATA_PRESENT, reason="archived research reports not present")
class TestRealDataAPI:
    def test_real_catalog_counts_and_gt_exclusion(self):
        app = create_app(reports_dir=REPORTS, tacocat_dir=TACOCAT)
        with TestClient(app) as client:
            hr = client.get("/api/health")
            assert hr.status_code == 200
            assert hr.json()["catalog"] == {"loaded": True, "validation": 612, "test": 1060}

            # Validation list
            vr = client.get("/api/observations?split=validation&page=1&page_size=5")
            assert vr.status_code == 200
            vpage = ObservationPage.model_validate(vr.json())
            _assert_no_forbidden_keys(vr.json())
            assert vpage.total == 612
            assert len(vpage.items) == 5

            # Test list
            tr = client.get("/api/observations?split=test&page=1&page_size=5")
            assert tr.status_code == 200
            tpage = ObservationPage.model_validate(tr.json())
            _assert_no_forbidden_keys(tr.json())
            assert tpage.total == 1060
            assert len(tpage.items) == 5

            # Real ROI filter on test split
            sample_roi = tpage.items[0].roi_id
            assert sample_roi is not None
            rf = client.get(f"/api/observations?split=test&roi_id={sample_roi}")
            assert rf.status_code == 200
            assert rf.json()["total"] >= 1
            assert all(item["roi_id"] == sample_roi for item in rf.json()["items"])

            # Real validation & test detail lookup (no GT leaked)
            val_id = vpage.items[0].sample_id
            vdet = client.get(f"/api/observations/{val_id}?split=validation")
            assert vdet.status_code == 200
            ObservationDetail.model_validate(vdet.json())
            _assert_no_forbidden_keys(vdet.json())

            test_id = tpage.items[0].sample_id
            tdet = client.get(f"/api/observations/{test_id}?split=test")
            assert tdet.status_code == 200
            ObservationDetail.model_validate(tdet.json())
            _assert_no_forbidden_keys(tdet.json())

            # Unknown ID on real catalog
            unk = client.get("/api/observations/UNKNOWN_ID_XYZ?split=test")
            assert unk.status_code == 404
