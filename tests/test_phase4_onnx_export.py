"""Phase 4 tests: FP32 ONNX export, parity verification, and metadata."""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.tiny_unet import TinyUNet
from src.optimization.onnx_export import (
    INPUT_NAME,
    ONNX_OPSET,
    OUTPUT_NAME,
    build_onnx_metadata,
    export_fp32_onnx,
    sha256_file,
    verify_onnx_parity,
)


def test_export_parity_and_metadata_in_tmp(tmp_path):
    torch.manual_seed(0)
    model = TinyUNet().eval()
    onnx_path = tmp_path / "tiny_fp32.onnx"
    meta_path = tmp_path / "tiny_fp32_metadata.json"

    out = export_fp32_onnx(model, onnx_path, spatial_size=64, opset_version=ONNX_OPSET)
    assert out == onnx_path and onnx_path.exists()

    # Check dynamic batch axis works for batch size 2
    x = torch.randn(2, 4, 64, 64)
    parity = verify_onnx_parity(model, onnx_path, x, atol=1e-4)
    assert parity["within_tolerance"] is True
    assert parity["output_shape"] == [2, 4, 64, 64]

    meta = build_onnx_metadata(
        onnx_path,
        model_name="TinyUNet",
        checkpoint_name="synthetic.pt",
        checkpoint_epoch=0,
        parameters=sum(p.numel() for p in model.parameters()),
        spatial_size=64,
        metadata_output=meta_path,
    )
    assert meta_path.exists()
    assert meta["onnx_opset"] == ONNX_OPSET
    assert meta["precision"] == "FP32"
    assert meta["input_shape"] == ["batch", 4, 64, 64]
    assert meta["sha256"] == sha256_file(onnx_path)
    assert INPUT_NAME == "input" and OUTPUT_NAME == "logits"


def test_historical_fp32_onnx_metadata_intact():
    repo_meta = Path(__file__).resolve().parents[1] / "artifacts/onnx/orbitra_fp32_metadata.json"
    assert repo_meta.exists()
    import json
    m = json.loads(repo_meta.read_text(encoding="utf-8"))
    assert m["sha256"] == "ffc57398cb5ea8fd5584582494315293d35efb51b8ada7c01922606100dc0654"
    assert m["onnx_opset"] == 17
    assert m["precision"] == "FP32"
