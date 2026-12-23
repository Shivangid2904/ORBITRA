"""End-to-end integration test on a REAL CloudSEN12+ sample (Task 1.9).

Fetches one 512x512 sample via TACO HTTP range reads (a few MB, no bulk
download), runs the real preprocessing chain, the tiny U-Net and an
ONNX Runtime session. Skipped when the .tacocat cache is absent.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from src.data import preprocessing as pp  # noqa: E402


def _fetch_sample():
    cat = Path("data/raw/cloudsen12plus-l1c-high/.tacocat/sample.parquet")
    if not cat.exists():
        pytest.skip("tacocat cache not present")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.inspect_cloudsen12 import DEFAULT_CACHE, download_catalog
    from scripts.visualize_samples import _fetch_tif, _load_pairs, _location, _select_samples

    download_catalog(DEFAULT_CACHE)
    picks = dict(_select_samples(_load_pairs(DEFAULT_CACHE)))
    roles = picks["train-cloudy"]["roles"]
    s2 = _fetch_tif(_location(roles["input"]["internal:source_file"],
                              int(roles["input"]["internal:offset"]),
                              int(roles["input"]["internal:size"])))
    mask = _fetch_tif(_location(roles["target"]["internal:source_file"],
                                int(roles["target"]["internal:offset"]),
                                int(roles["target"]["internal:size"])))
    return s2, (mask[0] if mask.ndim == 3 else mask)


def test_real_sample_preprocessing_and_inference():
    import torch
    from src.models.tiny_unet import TinyUNet

    s2, label = _fetch_sample()

    # preprocessing chain
    unet_in = pp.prepare_unet(s2)
    valid = pp.valid_pixel_mask(s2)
    labels = pp.training_labels(label, valid)
    assert unet_in.shape == (4, 512, 512)
    assert unet_in.dtype == np.float32
    assert np.isfinite(unet_in).all()
    assert int((~valid).sum()) == 3063          # verified padding count
    assert int((labels == 255).sum()) == 3063   # invalid -> ignore_index
    assert set(np.unique(label)) <= {0, 1, 2, 3}

    # PyTorch forward on real input
    torch.manual_seed(0)
    model = TinyUNet().eval()
    x = torch.from_numpy(unet_in).unsqueeze(0)
    with torch.no_grad():
        pt = model(x).numpy()
    assert pt.shape == (1, 4, 512, 512)
    assert np.isfinite(pt).all()

    # ONNX Runtime on the same real input
    onnx_path = Path("experiments/artifacts/tiny_unet_dynamic.onnx")
    if not onnx_path.exists():
        dummy = torch.randn(1, 4, 64, 64)
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=["input"], output_names=["logits"],
                          opset_version=17, dynamo=False,
                          dynamic_axes={"input": {2: "h", 3: "w"},
                                        "logits": {2: "h", 3: "w"}})
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": x.numpy()})[0]
    assert ort_out.shape == pt.shape
    assert np.abs(ort_out - pt).max() < 1e-4
