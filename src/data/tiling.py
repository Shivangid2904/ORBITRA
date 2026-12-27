"""Non-overlapping spatial tiling helpers (ORBITRA Milestone 1).

Extracted verbatim from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [153] ``make_tiles`` / tile padding logic inside ``prepare_model_tile``
- Cell [178] ``scene_tiles``

Design notes:
- Default tile size is 512 x 512 with no resizing or interpolation.
- Tiles are emitted in row-major order ``(y0, x0, y1, x1)`` where boundary
  tiles are clipped to ``(height, width)``.
- Validity masks must be computed on the **full original image before tiling**
  and sliced using the same tile coordinates.
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np

TILE_SIZE = 512


def make_tiles(
    height: int,
    width: int,
    tile_size: int = TILE_SIZE,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield non-overlapping row-major ``(y0, x0, y1, x1)`` tiles.

    Covers the entire ``(height, width)`` image with boundary tiles clipped to
    the image dimensions.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            yield (
                y,
                x,
                min(y + tile_size, height),
                min(x + tile_size, width),
            )


def count_tiles(height: int, width: int, tile_size: int = TILE_SIZE) -> int:
    """Return the exact number of non-overlapping tiles covering an image."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    return math.ceil(height / tile_size) * math.ceil(width / tile_size)


def pad_tile(raw_tile: np.ndarray, tile_size: int = TILE_SIZE) -> np.ndarray:
    """Zero-pad a ``(C, H, W)`` tile on bottom/right only if smaller than ``tile_size``.

    Matches Cell [153] ``prepare_model_tile``: preserves dtype and leaves
    full-sized tiles unchanged.
    """
    if raw_tile.ndim != 3:
        raise ValueError(f"expected (C, H, W) tile, got shape {raw_tile.shape}")
    channels, actual_h, actual_w = raw_tile.shape
    if actual_h > tile_size or actual_w > tile_size:
        raise ValueError(
            f"tile spatial size ({actual_h}, {actual_w}) exceeds tile_size={tile_size}"
        )
    if actual_h == tile_size and actual_w == tile_size:
        return raw_tile
    padded = np.zeros((channels, tile_size, tile_size), dtype=raw_tile.dtype)
    padded[:, :actual_h, :actual_w] = raw_tile
    return padded


def slice_precomputed_valid_mask(
    full_valid_mask: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
) -> np.ndarray:
    """Slice a pre-tile full-image ``(H, W)`` validity mask for a tile window.

    Preserves the Stage 3 rule that structural padding and nodata masking are
    evaluated on the full original image before tiling rather than per tile.
    """
    if full_valid_mask.ndim != 2:
        raise ValueError(
            f"expected 2D (H, W) validity mask, got shape {full_valid_mask.shape}"
        )
    h, w = full_valid_mask.shape
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError(
            f"invalid tile slice ({y0}, {x0}, {y1}, {x1}) for mask shape ({h}, {w})"
        )
    return full_valid_mask[y0:y1, x0:x1]
