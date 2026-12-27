"""FP32 ONNX export, graph validation, parity check & metadata (ORBITRA Phase 4).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb`` Cells [78]–[81].

Preserves the official FP32 export contract:
- ONNX opset: ``17``
- Dynamic batch dimension (``batch_size``), fixed spatial size ``512 x 512``
- Input name: ``"input"`` · Output name: ``"logits"``
- FP32 precision only (static INT8 quantisation was investigated and rejected).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ONNX_OPSET = 17
INPUT_NAME = "input"
OUTPUT_NAME = "logits"
SPATIAL_SIZE = 512


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 checksum of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_fp32_onnx(
    model: torch.nn.Module,
    output_path: Path | str,
    *,
    spatial_size: int = SPATIAL_SIZE,
    opset_version: int = ONNX_OPSET,
    input_name: str = INPUT_NAME,
    output_name: str = OUTPUT_NAME,
    in_channels: int = 4,
) -> Path:
    """Export a PyTorch segmentation model to FP32 ONNX with dynamic batch axis."""
    import onnx

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval()
    dummy = torch.randn(1, in_channels, spatial_size, spatial_size, dtype=torch.float32)

    with torch.inference_mode():
        torch.onnx.export(
            model_cpu,
            dummy,
            str(out),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={
                input_name: {0: "batch_size"},
                output_name: {0: "batch_size"},
            },
            dynamo=False,
        )

    graph = onnx.load(str(out))
    onnx.checker.check_model(graph)
    return out


def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path | str,
    test_input: torch.Tensor | np.ndarray,
    *,
    input_name: str = INPUT_NAME,
    output_name: str = OUTPUT_NAME,
    atol: float = 1e-4,
) -> dict:
    """Compare PyTorch vs ONNX Runtime outputs on ``test_input``."""
    import onnxruntime as ort

    if isinstance(test_input, np.ndarray):
        x_np = np.ascontiguousarray(test_input, dtype=np.float32)
        x_pt = torch.from_numpy(x_np)
    else:
        x_pt = test_input.detach().cpu().to(torch.float32)
        x_np = np.ascontiguousarray(x_pt.numpy(), dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        pt_out = model(x_pt).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run([output_name], {input_name: x_np})[0]

    abs_diff = np.abs(pt_out - ort_out)
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())
    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "within_tolerance": bool(max_diff <= atol),
        "atol": float(atol),
        "output_shape": list(ort_out.shape),
    }


def build_onnx_metadata(
    onnx_path: Path | str,
    *,
    model_name: str = "UNetMobileNetV3",
    checkpoint_name: str = "best.pt",
    checkpoint_epoch: int | None = None,
    parameters: int | None = None,
    spatial_size: int = SPATIAL_SIZE,
    num_classes: int = 4,
    opset_version: int = ONNX_OPSET,
    metadata_output: Path | str | None = None,
) -> dict:
    """Generate (and optionally write) standardized FP32 ONNX artifact metadata."""
    path = Path(onnx_path)
    meta = {
        "project": "ORBITRA",
        "model": model_name,
        "checkpoint": checkpoint_name,
        "checkpoint_epoch": checkpoint_epoch,
        "precision": "FP32",
        "onnx_opset": opset_version,
        "input_shape": ["batch", 4, spatial_size, spatial_size],
        "output_shape": ["batch", num_classes, spatial_size, spatial_size],
        "parameters": parameters,
        "onnx_size_mb": round(path.stat().st_size / (1024 ** 2), 2),
        "sha256": sha256_file(path),
    }
    if metadata_output is not None:
        out = Path(metadata_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(meta, indent=4) + "\n", encoding="utf-8")
    return meta
