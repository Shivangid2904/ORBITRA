"""Phase 2 tests: s2cloudless optional baseline runner."""

from __future__ import annotations

import numpy as np
import pytest

from src.baselines.s2cloudless_runner import (
    DEFAULT_ALL_BANDS,
    DEFAULT_AVERAGE_OVER,
    DEFAULT_CLOUD_THRESHOLD,
    DEFAULT_DILATION_SIZE,
    S2CLOUDLESS_VERSION_TARGET,
    infer_scene_cloud_probability,
    predict_scene_s2cloudless,
)


class _FakeDetector:
    """Stub implementing get_cloud_probability_maps for offline unit tests."""

    def __init__(self, fill_value: float = 0.2):
        self.fill_value = fill_value
        self.batch_shapes = []

    def get_cloud_probability_maps(self, batch: np.ndarray) -> np.ndarray:
        assert batch.ndim == 4 and batch.shape[-1] == 10
        self.batch_shapes.append(tuple(batch.shape))
        return np.full(batch.shape[:3], self.fill_value, dtype=np.float32)


def test_frozen_defaults():
    assert S2CLOUDLESS_VERSION_TARGET == "1.7.3"
    assert DEFAULT_CLOUD_THRESHOLD == 0.4
    assert DEFAULT_ALL_BANDS is False
    assert DEFAULT_AVERAGE_OVER == 1
    assert DEFAULT_DILATION_SIZE == 1


def test_tiling_and_clear_proxy_counting():
    raw = np.full((13, 600, 700), 1000, dtype=np.uint16)
    raw[:, 590:, :] = 0
    det = _FakeDetector(fill_value=0.39)  # below 0.4 -> Clear proxy
    res = predict_scene_s2cloudless(raw, det, cloud_threshold=0.4, batch_size=2)
    assert res["tile_count"] == 4
    assert res["valid_pixels"] == 590 * 700
    assert res["predicted_clear_pixels"] == 590 * 700
    assert all(s[1:] == (512, 512, 10) for s in det.batch_shapes)


def test_cloudy_threshold_blocks_clear_proxy():
    raw = np.full((13, 512, 512), 1000, dtype=np.uint16)
    det = _FakeDetector(fill_value=0.40)  # not < 0.4 -> cloudy
    res = predict_scene_s2cloudless(raw, det, cloud_threshold=0.4)
    assert res["predicted_clear_pixels"] == 0


def test_out_of_range_probability_rejected():
    raw = np.full((13, 512, 512), 1000, dtype=np.uint16)
    det = _FakeDetector(fill_value=1.5)
    with pytest.raises(ValueError, match="outside"):
        infer_scene_cloud_probability(raw, det)


def test_optional_live_s2cloudless_import():
    pytest.importorskip("s2cloudless")
    from src.baselines.s2cloudless_runner import create_s2cloudless_detector
    det = create_s2cloudless_detector()
    assert det is not None
