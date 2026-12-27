"""RGB mean brightness baseline (ORBITRA Phase 1).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [152]: Brightness threshold calibration on 200 training scenes (seed 42).
- Cell [153]: Full-resolution validation inference.
- Cell [178]: Full-resolution held-out test inference.

Frozen threshold: ``0.27239999175071716`` (``reports/stage3/validation/brightness_threshold.json``).

IMPORTANT — Historical comparison operator difference preserved explicitly:
- Validation inference (Cell [153], L439): ``brightness_map <= threshold`` (``inclusive=True``).
- Held-out test inference (Cell [178], L144): ``brightness_map < threshold`` (``inclusive=False``).

Do NOT silently unify these operators when reproducing historical split results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.preprocessing import prepare_brightness, valid_pixel_mask

FROZEN_BRIGHTNESS_THRESHOLD = 0.27239999175071716


def load_brightness_threshold(path: Path | str) -> float:
    """Load the frozen brightness threshold from JSON metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    val = data.get("threshold", data.get("brightness_threshold"))
    if val is None:
        raise ValueError(f"missing threshold key in {path}")
    return float(val)


def compute_brightness_map(raw_image: np.ndarray) -> np.ndarray:
    """Compute per-pixel mean RGB reflectance ``(B02 + B03 + B04) / 3``."""
    rgb = np.asarray(prepare_brightness(raw_image), dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"expected (3, H, W) RGB reflectance, got {rgb.shape}")
    return rgb.mean(axis=0)


def predict_brightness_clear_mask(
    raw_image: np.ndarray,
    *,
    threshold: float = FROZEN_BRIGHTNESS_THRESHOLD,
    inclusive: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean ``(H, W)`` mask of predicted Clear pixels within valid area.

    Parameters
    ----------
    inclusive:
        ``True`` reproduces validation Cell [153] (``brightness_map <= threshold``).
        ``False`` reproduces held-out test Cell [178] (``brightness_map < threshold``).
    """
    raw_image = np.asarray(raw_image)
    brightness_map = compute_brightness_map(raw_image)
    if valid_mask is None:
        valid = valid_pixel_mask(raw_image)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != brightness_map.shape:
            raise ValueError(
                f"valid_mask shape {valid.shape} != brightness_map {brightness_map.shape}"
            )
    if inclusive:
        pred_clear = brightness_map <= threshold
    else:
        pred_clear = brightness_map < threshold
    return pred_clear & valid


def count_brightness_clear_pixels(
    raw_image: np.ndarray,
    *,
    threshold: float = FROZEN_BRIGHTNESS_THRESHOLD,
    inclusive: bool = True,
    valid_mask: np.ndarray | None = None,
) -> int:
    """Count predicted Clear pixels on valid area using the Brightness baseline."""
    mask = predict_brightness_clear_mask(
        raw_image,
        threshold=threshold,
        inclusive=inclusive,
        valid_mask=valid_mask,
    )
    return int(np.count_nonzero(mask))
