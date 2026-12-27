"""Phase 1 tests: shared ONNX/model inference and Brightness baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.baselines.brightness import (
    FROZEN_BRIGHTNESS_THRESHOLD,
    compute_brightness_map,
    count_brightness_clear_pixels,
    load_brightness_threshold,
    predict_brightness_clear_mask,
)
from src.models.inference import (
    ONNX_INPUT_NAME,
    ONNX_OUTPUT_NAME,
    load_normalization_stats,
    predict_scene_onnx,
    prepare_model_tile,
)

REPO = Path(__file__).resolve().parents[1]


def _const_scene(h: int, w: int, dn: int = 1000, pad_bottom: int = 0, pad_right: int = 0):
    arr = np.full((13, h, w), dn, dtype=np.uint16)
    if pad_bottom:
        arr[:, h - pad_bottom:, :] = 0
    if pad_right:
        arr[:, :, w - pad_right:] = 0
    return arr


class _FakeSession:
    """Minimal ONNX session stub returning fixed logits preferring `pred_class`."""

    def __init__(self, pred_class: int = 0):
        self.pred_class = pred_class
        self.calls = []

    def run(self, output_names, feed_dict):
        assert output_names == [ONNX_OUTPUT_NAME]
        inp = feed_dict[ONNX_INPUT_NAME]
        assert inp.shape == (1, 4, 512, 512) and inp.dtype == np.float32
        self.calls.append(inp.shape)
        logits = np.full((1, 4, 512, 512), -5.0, dtype=np.float32)
        logits[:, self.pred_class, :, :] = 5.0
        return [logits]


class TestBrightnessBaseline:
    def test_frozen_threshold_matches_report(self):
        path = REPO / "reports/stage3/validation/brightness_threshold.json"
        loaded = load_brightness_threshold(path)
        assert loaded == FROZEN_BRIGHTNESS_THRESHOLD

    def test_inclusive_vs_exclusive_operator_difference(self):
        # DN 2724 -> reflectance 0.2724 > 0.27239999175071716; use exact float32 match
        raw = _const_scene(16, 16, dn=2724)
        bmap = compute_brightness_map(raw)
        exact_thr = float(bmap[0, 0])

        inc = predict_brightness_clear_mask(raw, threshold=exact_thr, inclusive=True)
        exc = predict_brightness_clear_mask(raw, threshold=exact_thr, inclusive=False)
        assert int(inc.sum()) == 16 * 16   # validation Cell [153]: <=
        assert int(exc.sum()) == 0         # test Cell [178]: <

    def test_padding_excluded_from_clear_count(self):
        raw = _const_scene(32, 32, dn=1000, pad_bottom=3, pad_right=3)
        cnt = count_brightness_clear_pixels(raw, inclusive=True)
        assert cnt == 29 * 29


class TestSharedInference:
    def test_prepare_model_tile_normalisation_and_padding(self):
        mean, std = load_normalization_stats(REPO / "configs/normalization.json")
        raw = _const_scene(600, 700, dn=1000)
        tile = prepare_model_tile(raw, 512, 512, 600, 700, mean, std, tile_size=512)
        assert tile.shape == (1, 4, 512, 512) and tile.dtype == np.float32
        expected_c0 = (0.1 - mean[0]) / std[0]
        assert tile[0, 0, 0, 0] == pytest.approx(expected_c0, abs=1e-5)
        # Padded region had DN=0 -> (0.0 - mean) / std
        assert tile[0, 0, 400, 400] == pytest.approx((0.0 - mean[0]) / std[0], abs=1e-5)

    def test_predict_scene_onnx_tiling_and_valid_mask(self):
        mean, std = load_normalization_stats(REPO / "configs/normalization.json")
        raw = _const_scene(2048, 2048, dn=1000, pad_bottom=48, pad_right=48)
        sess = _FakeSession(pred_class=0)
        res = predict_scene_onnx(raw, sess, mean, std, return_full_map=True)
        assert res["tile_count"] == 16
        assert len(sess.calls) == 16
        assert res["valid_pixels"] == 2000 * 2000
        assert res["predicted_clear_pixels"] == 2000 * 2000
        pmap = res["prediction_map"]
        assert pmap.shape == (2048, 2048)
        assert (pmap[:2000, :2000] == 0).all()
        assert (pmap[2000:, :] == 255).all()
        assert (pmap[:, 2000:] == 255).all()

    def test_non_clear_class_counts_zero_clear(self):
        mean, std = load_normalization_stats(REPO / "configs/normalization.json")
        raw = _const_scene(512, 512, dn=1000)
        sess = _FakeSession(pred_class=2)  # Thin Cloud
        res = predict_scene_onnx(raw, sess, mean, std)
        assert res["tile_count"] == 1
        assert res["predicted_clear_pixels"] == 0
