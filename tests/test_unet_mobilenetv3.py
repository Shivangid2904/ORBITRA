"""Tests for UNetMobileNetV3 (Task 2.1).

All tests use ``pretrained=False`` — no weight downloads, no network.
Pretrained-weight adaptation is tested with controlled local tensors.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.unet_mobilenetv3 import UNetMobileNetV3, adapt_stem_conv
from src.models.tiny_unet import parameter_count


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = UNetMobileNetV3(pretrained=False).eval()
    return m


@pytest.fixture(scope="module")
def sample():
    torch.manual_seed(0)
    return torch.randn(1, 4, 256, 256)


# --- construction / contracts --------------------------------------------

def test_construction_weights_none():
    m = UNetMobileNetV3(pretrained=False)
    assert parameter_count(m) > 1_000_000


def test_forward_shape_dtype_finite(model, sample):
    with torch.no_grad():
        out = model(sample)
    assert out.shape == (1, 4, 256, 256)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_output_spatial_matches_input():
    torch.manual_seed(0)
    m = UNetMobileNetV3(pretrained=False).eval()
    for size in (64, 128, 512):
        x = torch.randn(1, 4, size, size)
        with torch.no_grad():
            assert m(x).shape == (1, 4, size, size)


def test_rejects_wrong_channels_and_odd_size():
    m = UNetMobileNetV3(pretrained=False).eval()
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 256, 256))
    with pytest.raises(ValueError):
        m(torch.randn(1, 4, 100, 100))   # not divisible by 32


# --- weight adaptation (O9) -----------------------------------------------

def test_stem_weight_shape_and_zero_nir():
    m = UNetMobileNetV3(pretrained=False)
    w = m.encoder[0][0].weight
    assert w.shape == (16, 4, 3, 3)
    assert bool((w[:, 3] == 0).all())          # B08 channel zero-init


def test_adapt_stem_conv_preserves_rgb_weights():
    """Controlled local tensor: first 3 channels copied, 4th zeroed."""
    conv = torch.nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.arange(8 * 3 * 3 * 3, dtype=torch.float32).reshape(8, 3, 3, 3))
    new = adapt_stem_conv(conv, in_channels=4)
    assert new.weight.shape == (8, 4, 3, 3)
    assert torch.equal(new.weight[:, :3], conv.weight)
    assert bool((new.weight[:, 3] == 0).all())
    assert conv.weight.shape[1] == 3           # original untouched


def test_adapt_stem_conv_preserves_bias():
    conv = torch.nn.Conv2d(3, 4, 1, bias=True)
    with torch.no_grad():
        conv.bias.fill_(0.5)
    new = adapt_stem_conv(conv, in_channels=4)
    assert new.bias is not None and torch.equal(new.bias, conv.bias)


# --- backward / gradients --------------------------------------------------

def test_backward_and_nir_gradient(sample):
    torch.manual_seed(0)
    m = UNetMobileNetV3(pretrained=False)
    m.train()
    target = torch.randint(0, 4, (1, 256, 256))
    loss = F.cross_entropy(m(sample), target)
    loss.backward()
    stem_w = m.encoder[0][0].weight
    assert stem_w.grad is not None
    assert torch.isfinite(stem_w.grad).all()
    # NIR (channel 3) weights must receive nonzero gradient
    assert bool((stem_w.grad[:, 3] != 0).any())
    # and RGB channels too
    assert bool((stem_w.grad[:, :3] != 0).any())


def test_ignore_index_255_excluded():
    torch.manual_seed(0)
    m = UNetMobileNetV3(pretrained=False).eval()
    x = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        logits = m(x)
    labels = torch.randint(0, 4, (1, 64, 64), dtype=torch.int64)
    labels.view(-1)[:100] = 255
    base = F.cross_entropy(logits, labels, ignore_index=255, reduction="sum")
    labels2 = labels.clone()
    labels2.view(-1)[:100] = torch.randint(0, 4, (100,))
    changed = F.cross_entropy(logits, labels2, ignore_index=255, reduction="sum")
    assert not torch.allclose(base, changed)


# --- ONNX ------------------------------------------------------------------

def test_onnx_export_and_runtime(model, sample, tmp_path):
    onnx_path = tmp_path / "unet_mv3.onnx"
    torch.onnx.export(model, torch.randn(1, 4, 64, 64), str(onnx_path),
                      input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"input": {2: "h", 3: "w"},
                                    "logits": {2: "h", 3: "w"}})
    import onnx
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    small = torch.randn(1, 4, 64, 64)
    ort_out = sess.run(["logits"], {"input": small.numpy()})[0]
    with torch.no_grad():
        pt_out = model(small).numpy()
    assert ort_out.shape == pt_out.shape == (1, 4, 64, 64)
    diff = np.abs(ort_out - pt_out)
    assert diff.max() < 1e-3   # GroupNorm/HardSwish: slightly looser tol
