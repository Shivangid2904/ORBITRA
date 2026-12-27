"""Shared full-resolution tiled model inference helpers (ORBITRA Phase 1).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [153]: Full-resolution validation inference (``prepare_model_tile``)
- Cell [178]: Full-resolution held-out test inference (``run_unet``)

Reuses existing project modules without duplicating logic:
- ``src/models/unet_mobilenetv3.py`` (PyTorch model definition)
- ``src/data/preprocessing.py`` (``prepare_unet``, ``valid_pixel_mask``)
- ``src/data/tiling.py`` (``TILE_SIZE``, ``make_tiles``, ``pad_tile``, ``slice_precomputed_valid_mask``)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.preprocessing import prepare_unet, valid_pixel_mask
from src.data.tiling import (
    TILE_SIZE,
    make_tiles,
    pad_tile,
    slice_precomputed_valid_mask,
)
from src.models.unet_mobilenetv3 import UNetMobileNetV3

CLEAR_CLASS = 0
NUM_CLASSES = 4
ONNX_INPUT_NAME = "input"
ONNX_OUTPUT_NAME = "logits"


def load_normalization_stats(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load per-channel ``(4,)`` float32 ``(mean, std)`` from ``normalization.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mean = np.asarray(data["mean"], dtype=np.float32).reshape(4)
    std = np.asarray(data["std"], dtype=np.float32).reshape(4)
    if np.any(std <= 0) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("normalization stats must be finite with strictly positive std")
    return mean, std


def load_pytorch_model(
    checkpoint_path: Path | str,
    *,
    num_classes: int = NUM_CLASSES,
    device: str = "cpu",
) -> UNetMobileNetV3:
    """Load a trained ``UNetMobileNetV3`` checkpoint in ``eval()`` mode."""
    model = UNetMobileNetV3(pretrained=False, num_classes=num_classes)
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def create_onnx_session(
    onnx_path: Path | str,
    *,
    providers: list[str] | None = None,
):
    """Create an ONNX Runtime ``InferenceSession`` (defaults to CPU)."""
    import onnxruntime as ort

    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    return ort.InferenceSession(
        str(path),
        providers=providers or ["CPUExecutionProvider"],
    )


def prepare_model_tile(
    raw_image: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    tile_size: int = TILE_SIZE,
) -> np.ndarray:
    """Extract, zero-pad if partial, preprocess (B02/B03/B04/B08), and normalise a tile.

    Returns contiguous float32 tensor of shape ``(1, 4, tile_size, tile_size)``.
    """
    raw_tile = raw_image[:, y0:y1, x0:x1]
    padded = pad_tile(raw_tile, tile_size=tile_size)
    prepared = np.asarray(prepare_unet(padded), dtype=np.float32)
    if prepared.shape != (4, tile_size, tile_size):
        raise ValueError(f"unexpected U-Net preprocessing shape: {prepared.shape}")
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(4, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(4, 1, 1)
    normalized = (prepared - mean_arr) / std_arr
    return np.ascontiguousarray(normalized[None, ...], dtype=np.float32)


def predict_scene_onnx(
    raw_image: np.ndarray,
    session,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    tile_size: int = TILE_SIZE,
    clear_class: int = CLEAR_CLASS,
    return_full_map: bool = False,
) -> dict:
    """Run full-resolution tiled FP32 ONNX inference on one ``(13, H, W)`` scene.

    Validity masking is computed on the **full original image before tiling**
    unless a precomputed ``valid_mask`` is supplied.
    """
    raw_image = np.asarray(raw_image)
    if raw_image.ndim != 3 or raw_image.shape[0] != 13:
        raise ValueError(f"expected raw scene (13, H, W), got shape {raw_image.shape}")
    _, height, width = raw_image.shape

    if valid_mask is None:
        full_valid = valid_pixel_mask(raw_image)
    else:
        full_valid = np.asarray(valid_mask, dtype=bool)
        if full_valid.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {full_valid.shape} != scene shape {(height, width)}"
            )

    full_pred = np.full((height, width), 255, dtype=np.uint8) if return_full_map else None
    predicted_clear_count = 0
    tile_count = 0
    inference_seconds = 0.0

    for y0, x0, y1, x1 in make_tiles(height, width, tile_size=tile_size):
        actual_h = y1 - y0
        actual_w = x1 - x0
        model_input = prepare_model_tile(
            raw_image, y0, x0, y1, x1, mean, std, tile_size=tile_size
        )

        t0 = time.perf_counter()
        logits = session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: model_input})[0]
        inference_seconds += time.perf_counter() - t0

        pred = np.argmax(logits[0], axis=0).astype(np.uint8)
        tile_pred = pred[:actual_h, :actual_w]
        tile_valid = slice_precomputed_valid_mask(full_valid, y0, x0, y1, x1)

        predicted_clear_count += int(
            np.count_nonzero((tile_pred == clear_class) & tile_valid)
        )
        if full_pred is not None:
            full_pred[y0:y1, x0:x1] = np.where(tile_valid, tile_pred, np.uint8(255))
        tile_count += 1

    out = {
        "predicted_clear_pixels": predicted_clear_count,
        "valid_pixels": int(np.count_nonzero(full_valid)),
        "tile_count": tile_count,
        "inference_seconds": inference_seconds,
    }
    if full_pred is not None:
        out["prediction_map"] = full_pred
    return out
