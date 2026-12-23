"""Tests for src/data/preprocessing.py (Task 1.7).

All tests use synthetic arrays — no dataset download required.
Expected values are derived from verified dataset facts
(DATASET_DOCUMENTATION.md §13.3-13.4), not from the implementation.
"""

import numpy as np
import pytest

from src.data import preprocessing as pp


def make_image(h: int = 512, w: int = 512, fill: int = 1000,
               pad: int = 3, bands: int = 13) -> np.ndarray:
    """Synthetic s2 image: valid top-left content, zero-padded bottom/right.

    Mimics verified CloudSEN12+ geometry: 512^2 stores 509^2 content with
    a 3-px zero border on bottom+right (pad=3). For 2048 use pad=48.
    """
    img = np.full((bands, h, w), fill, dtype=np.uint16)
    vh, vw = h - pad, w - pad
    img[:, vh:, :] = 0
    img[:, :, vw:] = 0
    return img


def make_mask(h: int = 512, w: int = 512, pad: int = 3) -> np.ndarray:
    """Label raster: padding region labelled 0 (Clear), as in real data."""
    m = np.random.default_rng(0).integers(0, 4, size=(h, w)).astype(np.uint8)
    m[h - pad:, :] = 0
    m[:, w - pad:] = 0
    return m


# --- band extraction / channel order -------------------------------------

def test_extract_bands_order_and_values():
    img = np.zeros((13, 8, 8), dtype=np.uint16)
    for i in range(13):
        img[i] = i * 1000  # band i carries DN = i*1000
    out = pp.extract_bands(img, (1, 2, 3, 7))
    assert out.shape == (4, 8, 8)
    assert out.dtype == np.float32
    # channel 0 must be band index 1 (B02), channel 3 must be index 7 (B08)
    assert out[0].mean() == pytest.approx(1000 * pp.SCALE_FACTOR)
    assert out[3].mean() == pytest.approx(7000 * pp.SCALE_FACTOR)


def test_dn_to_reflectance_scaling():
    dn = np.array([[[[0, 1000, 10000, 65535]]]], dtype=np.uint16)
    refl = pp.dn_to_reflectance(dn)
    assert refl.dtype == np.float32
    assert refl[0, 0, 0, 1] == pytest.approx(0.1)
    assert refl[0, 0, 0, 2] == pytest.approx(1.0)
    # nodata 65535 -> 0.0 (validity tracked separately, not via reflectance)
    assert refl[0, 0, 0, 3] == 0.0


def test_unet_input_shape_and_order():
    img = make_image(64, 64, pad=0)
    out = pp.prepare_unet(img)
    assert out.shape == (4, 64, 64)
    # uniform fill -> every channel identical reflectance
    assert np.allclose(out, 1000 * pp.SCALE_FACTOR)


def test_brightness_input_shape():
    out = pp.prepare_brightness(make_image(64, 64, pad=0))
    assert out.shape == (3, 64, 64)
    assert out.dtype == np.float32


def test_s2cloudless_channels_last():
    img = np.zeros((13, 8, 8), dtype=np.uint16)
    for i in range(13):
        img[i] = i * 1000
    out = pp.prepare_s2cloudless(img)
    assert out.shape == (8, 8, 10)          # (H, W, C) channels-last
    # official order: B01,B02,B04,B05,B08,B8A,B09,B10,B11,B12
    # -> contract indices 0,1,3,4,7,8,9,10,11,12
    expected_dn = [0, 1, 3, 4, 7, 8, 9, 10, 11, 12]
    for c, idx in enumerate(expected_dn):
        assert out[0, 0, c] == pytest.approx(idx * 1000 * pp.SCALE_FACTOR)


# --- padding / validity ----------------------------------------------------

def test_detect_padding_512_geometry():
    img = make_image(512, 512, pad=3)
    assert pp.detect_padding(img) == (0, 3, 0, 3)
    pm = pp.padding_mask(img)
    assert pm.sum() == 512 * 512 - 509 * 509  # exactly 3,063
    assert not pm[:509, :509].any()          # valid region untouched


def test_detect_padding_2048_geometry():
    img = make_image(2048, 2048, pad=48)
    assert pp.detect_padding(img) == (0, 48, 0, 48)
    pm = pp.padding_mask(img)
    assert pm.sum() == 2048 * 2048 - 2000 * 2000  # exactly 194,304


def test_no_padding_detected_on_full_image():
    img = make_image(512, 512, pad=0)
    assert pp.detect_padding(img) == (0, 0, 0, 0)
    assert not pp.padding_mask(img).any()


def test_interior_zeros_are_not_padding():
    """A genuine all-zero interior pixel must stay valid."""
    img = make_image(64, 64, pad=0)
    img[:, 10:12, 10:12] = 0   # small interior black patch, not edge
    pm = pp.padding_mask(img)
    assert not pm.any()
    valid = pp.valid_pixel_mask(img)
    assert valid[10, 10]       # interior zero pixel remains valid


def test_nodata_invalidates_pixel():
    img = make_image(64, 64, pad=0)
    img[0, 5, 5] = 65535       # nodata in one band only
    valid = pp.valid_pixel_mask(img)
    assert not valid[5, 5]
    assert valid[5, 6]


def test_valid_mask_excludes_padding_and_nodata():
    img = make_image(512, 512, pad=3)
    img[3, 100, 100] = 65535
    valid = pp.valid_pixel_mask(img)
    assert valid.sum() == 509 * 509 - 1
    assert not valid[100, 100]
    assert valid[0, 0]


# --- labels ---------------------------------------------------------------

def test_training_labels_ignore_index():
    img = make_image(512, 512, pad=3)
    mask = make_mask(512, 512, pad=3)
    mask_orig = mask.copy()
    valid = pp.valid_pixel_mask(img)
    out = pp.training_labels(mask, valid)
    # invalid pixels -> 255
    assert set(np.unique(out[~valid])) == {255}
    # genuine labels preserved, incl. class 0 Clear inside valid region
    assert (out[valid] == mask[valid]).all()
    # original mask untouched
    assert (mask == mask_orig).all()
    assert mask.dtype == np.uint8 and out.dtype == np.uint8


def test_existing_255_labels_preserved():
    mask = np.array([[0, 1, 2, 3, 255]], dtype=np.uint8)
    valid = np.ones((1, 5), dtype=bool)
    out = pp.training_labels(mask, valid)
    assert out[0, 4] == 255
    assert (out[0, :4] == mask[0, :4]).all()


def test_image_mask_alignment_preserved():
    """Preprocessing performs no spatial transform: shapes must match."""
    img = make_image(512, 512, pad=3)
    mask = make_mask(512, 512, pad=3)
    valid = pp.valid_pixel_mask(img)
    labels = pp.training_labels(mask, valid)
    for arr in (pp.prepare_unet(img), pp.prepare_brightness(img)):
        assert arr.shape[-2:] == mask.shape
    assert pp.prepare_s2cloudless(img).shape[:2] == mask.shape
    assert labels.shape == mask.shape == valid.shape
    pp.validate_spatial_shape(img, mask)


# --- shapes ---------------------------------------------------------------

def test_validate_spatial_shape_accepts_512_and_2048():
    for n in (512, 2048):
        img = make_image(n, n, pad=3 if n == 512 else 48)
        mask = make_mask(n, n, pad=3 if n == 512 else 48)
        assert pp.validate_spatial_shape(img, mask) == (n, n)


def test_validate_spatial_shape_rejects_mismatch_and_nonmultiple():
    img = make_image(100, 100, pad=0)
    mask = make_mask(96, 96, pad=0)
    with pytest.raises(ValueError):
        pp.validate_spatial_shape(img, mask)
    with pytest.raises(ValueError):
        pp.validate_spatial_shape(img)  # 100 not divisible by 32


# --- integration with real fetched sample (optional, catalog present) -----

def test_real_sample_padding_counts_if_catalog_present():
    """Verify detected padding counts against Task 1.5 findings.

    Runs only when the .tacocat cache exists locally; performs two small
    HTTP range reads (~1.4 MB + ~20 MB). Skipped otherwise.
    """
    cache = pp.__dict__  # noqa: F841 - keep linters quiet
    from pathlib import Path
    cat = Path("data/raw/cloudsen12plus-l1c-high/.tacocat/sample.parquet")
    if not cat.exists():
        pytest.skip("tacocat cache not present")

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.inspect_cloudsen12 import DEFAULT_CACHE, download_catalog
    from scripts.visualize_samples import _fetch_tif, _load_pairs, _location, _select_samples

    download_catalog(DEFAULT_CACHE)
    picks = dict(_select_samples(_load_pairs(DEFAULT_CACHE)))
    expectations = {"train-cloudy": 3063, "mixed-2048": 194304}
    for key, expected in expectations.items():
        roles = picks[key]["roles"]
        s2 = _fetch_tif(_location(roles["input"]["internal:source_file"],
                                  int(roles["input"]["internal:offset"]),
                                  int(roles["input"]["internal:size"])))
        assert pp.padding_mask(s2).sum() == expected
