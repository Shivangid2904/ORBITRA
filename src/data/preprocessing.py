"""ORBITRA preprocessing prototype (Task 1.7).

Minimal, reusable preprocessing for CloudSEN12+ TACO samples.

Scope: band extraction, DN->reflectance conversion, validity masking
(padding / nodata / label-ignore), and per-method input preparation.
No model inference, training, augmentation, or resizing is performed.

Verified dataset facts this module relies on (see
docs/DATASET_DOCUMENTATION.md §13.3-13.4):

- ``s2.tif`` decodes as uint16, shape ``(13, H, W)``, channels-first,
  contract band order B01..B12 (indices 0-12).
- ``label.tif`` decodes as uint8 ``(H, W)`` or ``(1, H, W)``.
- DN = 10000 x TOA reflectance  =>  reflectance = DN * 1e-4.
- Contract nodata = 65535; contract label ignore_index = 255.
- Patches are zero-padded to a multiple of 32: 512^2 stores a 509^2
  scene (3-px border on bottom+right), 2048^2 stores a 2000^2 scene
  (48-px border on bottom+right). Padding pixels are all-zero in every
  band and are labelled class 0 (Clear) — they are NOT genuine clear
  observations and must be masked out of loss and metrics.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Verified constants
# ---------------------------------------------------------------------------

SCALE_FACTOR = 1e-4          # DN -> TOA reflectance (contract scale_factor)
NODATA_DN = 65535            # contract nodata value
IGNORE_INDEX = 255           # contract label ignore_index

# Band selections — verified, do not change (configs/dataset.yaml, Task 1.6)
UNET_BANDS = (1, 2, 3, 7)                    # B02, B03, B04, B08
BRIGHTNESS_BANDS = (1, 2, 3)                 # B02, B03, B04
# s2cloudless official model bands (MODEL_BAND_IDS over S2_BANDS order)
S2CLOUDLESS_BANDS = (0, 1, 3, 4, 7, 8, 9, 10, 11, 12)
S2CLOUDLESS_BAND_NAMES = ("B01", "B02", "B04", "B05", "B08", "B8A",
                          "B09", "B10", "B11", "B12")

SPATIAL_MULTIPLE = 32        # all stored patches are divisible by 32


# ---------------------------------------------------------------------------
# Core conversions
# ---------------------------------------------------------------------------

def dn_to_reflectance(dn: np.ndarray) -> np.ndarray:
    """Convert uint16 DN raster(s) to float32 reflectance.

    Parameters
    ----------
    dn:
        Integer DN array of any shape (typically ``(C, H, W)`` or
        ``(H, W)``). Values equal to ``NODATA_DN`` are set to 0.0 —
        their invalidity is carried by :func:`valid_pixel_mask`, not by
        the reflectance value itself.

    Returns
    -------
    np.ndarray
        float32 array, same shape, ``DN * 1e-4`` with nodata -> 0.0.
    """
    dn = np.asarray(dn)
    refl = dn.astype(np.float32) * np.float32(SCALE_FACTOR)
    return np.where(dn == NODATA_DN, np.float32(0.0), refl)


def extract_bands(image: np.ndarray, indices) -> np.ndarray:
    """Extract the given band indices, preserving order, as reflectance.

    Parameters
    ----------
    image:
        uint16 array ``(13, H, W)`` (a single s2.tif decode).
    indices:
        Iterable of zero-based band indices, e.g. ``UNET_BANDS``.

    Returns
    -------
    np.ndarray
        float32 ``(len(indices), H, W)`` reflectance, channels-first.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] != 13:
        raise ValueError(f"expected s2 image of shape (13, H, W), got {image.shape}")
    idx = list(indices)
    if not idx or min(idx) < 0 or max(idx) > 12:
        raise ValueError(f"band indices out of range 0-12: {idx}")
    return dn_to_reflectance(image[idx])


# ---------------------------------------------------------------------------
# Padding / nodata / validity
# ---------------------------------------------------------------------------

def detect_padding(image: np.ndarray) -> tuple[int, int, int, int]:
    """Detect zero-padding border widths on a raw uint16 s2 image.

    A padding row/column is one that is **entirely zero in every band**
    (``(image == 0).all`` over bands and the orthogonal axis) and sits
    contiguously on an image edge. Interior all-zero pixels are never
    treated as padding.

    Parameters
    ----------
    image:
        uint16 array ``(13, H, W)``.

    Returns
    -------
    (top, bottom, left, right)
        Border widths in pixels. Verified on real samples:
        512^2 -> (0, 3, 0, 3); 2048^2 -> (0, 48, 0, 48).
    """
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"expected (C, H, W) image, got {image.shape}")
    all_zero = (image == 0).all(axis=0)          # (H, W) pixel zero in all bands
    row_flags = all_zero.all(axis=1)             # whole row zero
    col_flags = all_zero.all(axis=0)             # whole col zero

    def edge_runs(flags: np.ndarray) -> tuple[int, int]:
        # contiguous True count from each edge; interior Trues ignored
        lead = 0
        for v in flags:
            if not v:
                break
            lead += 1
        trail = 0
        for v in flags[::-1]:
            if not v:
                break
            trail += 1
        return lead, trail

    top, bottom = edge_runs(row_flags)
    left, right = edge_runs(col_flags)
    return top, bottom, left, right


def padding_mask(image: np.ndarray) -> np.ndarray:
    """Boolean ``(H, W)`` mask of structural zero-padding pixels."""
    top, bottom, left, right = detect_padding(image)
    h, w = image.shape[1:]
    mask = np.zeros((h, w), dtype=bool)
    if top:
        mask[:top, :] = True
    if bottom:
        mask[h - bottom:, :] = True
    if left:
        mask[:, :left] = True
    if right:
        mask[:, w - right:] = True
    return mask


def valid_pixel_mask(image: np.ndarray) -> np.ndarray:
    """Boolean ``(H, W)`` mask of usable pixels.

    A pixel is valid iff it is NOT structural zero-padding AND NOT
    nodata (65535) in any band. Genuine zero-valued interior pixels
    remain valid — zero DN alone does not imply padding.
    """
    image = np.asarray(image)
    pad = padding_mask(image)
    nodata = (image == NODATA_DN).any(axis=0)
    return ~(pad | nodata)


def training_labels(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return a NEW label array with invalid pixels set to IGNORE_INDEX.

    The input ``mask`` is never modified. Genuine labels — including
    class 0 Clear — are preserved; only pixels flagged invalid by
    :func:`valid_pixel_mask` (padding or nodata) become 255. Pre-existing
    255 values are kept as 255.
    """
    out = np.asarray(mask).copy()
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    out[~np.asarray(valid, dtype=bool)] = IGNORE_INDEX
    return out


# ---------------------------------------------------------------------------
# Per-method input preparation
# ---------------------------------------------------------------------------

def prepare_unet(image: np.ndarray) -> np.ndarray:
    """U-Net input: (4, H, W) float32 reflectance, order B02,B03,B04,B08."""
    return extract_bands(image, UNET_BANDS)


def prepare_brightness(image: np.ndarray) -> np.ndarray:
    """Brightness baseline input: (3, H, W) float32, order B02,B03,B04."""
    return extract_bands(image, BRIGHTNESS_BANDS)


def prepare_s2cloudless(image: np.ndarray) -> np.ndarray:
    """s2cloudless input: (H, W, 10) float32 reflectance, channels-last.

    Band order matches the official ``MODEL_BANDS``:
    B01,B02,B04,B05,B08,B8A,B09,B10,B11,B12. The official package accepts
    ``(N, H, W, C)`` — batch by adding a leading axis when calling it.
    """
    bands = extract_bands(image, S2CLOUDLESS_BANDS)
    return np.transpose(bands, (1, 2, 0))


def prepare_all(image: np.ndarray) -> dict[str, np.ndarray]:
    """Convenience: all three method inputs plus validity mask."""
    return {
        "unet": prepare_unet(image),
        "brightness": prepare_brightness(image),
        "s2cloudless": prepare_s2cloudless(image),
        "valid": valid_pixel_mask(image),
    }


# ---------------------------------------------------------------------------
# Shape handling
# ---------------------------------------------------------------------------

def validate_spatial_shape(image: np.ndarray, mask: np.ndarray | None = None,
                           multiple: int = SPATIAL_MULTIPLE) -> tuple[int, int]:
    """Assert image/mask share spatial dims divisible by ``multiple``.

    No resizing, cropping or padding is performed — CloudSEN12+ stores
    512^2 and 2048^2, both divisible by 32, so patches pass unchanged.
    Nearest-neighbour would be the only permitted mask resize; none is
    needed at this stage.
    """
    h, w = image.shape[-2:]
    if mask is not None and mask.shape[-2:] != (h, w):
        raise ValueError(f"image/mask spatial mismatch: {image.shape} vs {mask.shape}")
    if h % multiple or w % multiple:
        raise ValueError(
            f"spatial dims ({h},{w}) not divisible by {multiple}; "
            "downstream model input requires a decision (crop vs pad)"
        )
    return h, w
