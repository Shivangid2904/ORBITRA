"""s2cloudless baseline runner (ORBITRA Phase 2).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [158]: Full-resolution validation ``s2cloudless`` inference.
- Cell [178]: Held-out test ``s2cloudless`` inference (``run_s2cloudless``).

Frozen baseline configuration:
- Package version: ``s2cloudless==1.7.3`` (optional dependency).
- ``threshold=0.4`` (Clear proxy when ``cloud_probability < threshold``).
- ``all_bands=False``, ``average_over=1``, ``dilation_size=1``.
- Official 10-band Sentinel-2 input via ``src.data.preprocessing.prepare_s2cloudless``.

Important scientific limitation:
- ``s2cloudless`` is a binary cloud detector; it does **not** explicitly model
  cloud shadow (unlike the four-class U-Net). Shadowed pixels may therefore be
  treated as Clear under its cloud-only prediction policy.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.data.preprocessing import prepare_s2cloudless, valid_pixel_mask
from src.data.tiling import TILE_SIZE, make_tiles

S2CLOUDLESS_VERSION_TARGET = "1.7.3"
DEFAULT_CLOUD_THRESHOLD = 0.4
DEFAULT_ALL_BANDS = False
DEFAULT_AVERAGE_OVER = 1
DEFAULT_DILATION_SIZE = 1
DEFAULT_BATCH_SIZE = 8


def create_s2cloudless_detector(
    *,
    threshold: float = DEFAULT_CLOUD_THRESHOLD,
    all_bands: bool = DEFAULT_ALL_BANDS,
    average_over: int = DEFAULT_AVERAGE_OVER,
    dilation_size: int = DEFAULT_DILATION_SIZE,
):
    """Instantiate ``S2PixelCloudDetector`` with optional-dependency guard."""
    try:
        from s2cloudless import S2PixelCloudDetector
    except ImportError as exc:
        raise ImportError(
            "s2cloudless is an optional baseline dependency and is not installed. "
            f"Install with: pip install s2cloudless=={S2CLOUDLESS_VERSION_TARGET}"
        ) from exc

    return S2PixelCloudDetector(
        threshold=threshold,
        all_bands=all_bands,
        average_over=average_over,
        dilation_size=dilation_size,
    )


def infer_scene_cloud_probability(
    raw_image: np.ndarray,
    detector: Any,
    *,
    tile_size: int = TILE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, int, float]:
    """Run ``detector`` across non-overlapping tiles covering the full scene.

    Returns ``(probability_map, tile_count, inference_seconds)``.
    """
    image = np.asarray(prepare_s2cloudless(raw_image), dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 10:
        raise ValueError(f"unexpected s2cloudless input shape: {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError("non-finite values found in s2cloudless input")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    height, width, channels = image.shape
    probability_map = np.full((height, width), np.nan, dtype=np.float32)
    tile_records = []

    for y0, x0, y1, x1 in make_tiles(height, width, tile_size=tile_size):
        tile = image[y0:y1, x0:x1, :]
        actual_h, actual_w = tile.shape[:2]
        if actual_h != tile_size or actual_w != tile_size:
            padded = np.zeros((tile_size, tile_size, channels), dtype=np.float32)
            padded[:actual_h, :actual_w, :] = tile
            tile = padded
        tile_records.append((y0, x0, y1, x1, actual_h, actual_w, tile))

    tile_count = len(tile_records)
    t0 = time.perf_counter()
    for start in range(0, tile_count, batch_size):
        batch_recs = tile_records[start:start + batch_size]
        batch = np.stack([rec[6] for rec in batch_recs], axis=0)
        probs = np.asarray(detector.get_cloud_probability_maps(batch), dtype=np.float32)
        expected_shape = (len(batch_recs), tile_size, tile_size)
        if probs.shape != expected_shape:
            raise ValueError(
                f"unexpected probability output shape: {probs.shape}; expected {expected_shape}"
            )
        if not np.isfinite(probs).all():
            raise ValueError("non-finite cloud probabilities detected")
        for prob, (y0, x0, y1, x1, ah, aw, _) in zip(probs, batch_recs):
            probability_map[y0:y1, x0:x1] = prob[:ah, :aw]
    inference_seconds = time.perf_counter() - t0

    if not np.isfinite(probability_map).all():
        raise ValueError("probability map contains unprocessed pixels")
    if probability_map.min() < 0.0 or probability_map.max() > 1.0:
        raise ValueError("cloud probabilities are outside [0, 1]")

    return probability_map, tile_count, inference_seconds


def predict_scene_s2cloudless(
    raw_image: np.ndarray,
    detector: Any,
    *,
    cloud_threshold: float = DEFAULT_CLOUD_THRESHOLD,
    valid_mask: np.ndarray | None = None,
    tile_size: int = TILE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """Count Clear-proxy pixels (``cloud_probability < threshold``) on valid area."""
    raw_image = np.asarray(raw_image)
    prob_map, tile_count, infer_s = infer_scene_cloud_probability(
        raw_image, detector, tile_size=tile_size, batch_size=batch_size
    )
    if valid_mask is None:
        full_valid = valid_pixel_mask(raw_image)
    else:
        full_valid = np.asarray(valid_mask, dtype=bool)
        if full_valid.shape != prob_map.shape:
            raise ValueError(
                f"valid_mask shape {full_valid.shape} != prob_map {prob_map.shape}"
            )
    predicted_clear = (prob_map < cloud_threshold) & full_valid
    return {
        "predicted_clear_pixels": int(np.count_nonzero(predicted_clear)),
        "valid_pixels": int(np.count_nonzero(full_valid)),
        "tile_count": tile_count,
        "inference_seconds": infer_s,
        "cloud_probability_mean": float(prob_map[full_valid].mean()) if full_valid.any() else float("nan"),
        "cloud_probability_max": float(prob_map[full_valid].max()) if full_valid.any() else float("nan"),
    }
