"""Tests for the Task 1.8 tiny-U-Net feasibility pipeline.

Covers model shapes, forward pass, loss/backward, gradient checks,
ONNX export, ONNX Runtime inference and PyTorch-vs-ONNX agreement.
Synthetic tensors only; ONNX artefact written to pytest tmp dir.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.tiny_unet import TinyUNet, parameter_count

ONNX_OPSET = 17


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = TinyUNet()
    m.eval()
    return m


@pytest.fixture(scope="module")
def sample():
    torch.manual_seed(0)
    return torch.randn(1, 4, 64, 64)


def test_parameter_count_small():
    assert parameter_count(TinyUNet()) < 100_000


def test_forward_shape_and_finite(model, sample):
    with torch.no_grad():
        out = model(sample)
    assert out.shape == (1, 4, 64, 64)
    assert torch.isfinite(out).all()


def test_loss_and_backward(sample):
    torch.manual_seed(0)
    m = TinyUNet()
    m.train()
    target = torch.randint(0, 4, (1, 64, 64))
    logits = m(sample)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_ignore_index_loss_excludes_invalid_pixels():
    """Verify ignore_index=255 actually excludes padding/nodata pixels.

    Mechanism check (Task 1.9): labels carry 255 at invalid positions.
    - Labelling invalid pixels with real classes MUST change the loss
      (proves they were excluded while marked 255).
    - Permuting VALID labels MUST change the loss (proves genuine
      Clear/other classes still contribute).
    """
    torch.manual_seed(0)
    m = TinyUNet().eval()
    x = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        logits = m(x)

    labels = torch.randint(0, 4, (1, 64, 64), dtype=torch.int64)
    valid = torch.ones(1, 64, 64, dtype=torch.bool)
    invalid_idx = torch.randperm(64 * 64)[:500]
    labels.view(-1)[invalid_idx] = 255
    valid.view(-1)[invalid_idx] = False

    loss_base = F.cross_entropy(logits, labels, ignore_index=255, reduction="sum")

    # invalid pixels given real classes -> they now contribute -> differs
    labels_b = labels.clone()
    labels_b.view(-1)[invalid_idx] = torch.randint(0, 4, (500,))
    loss_b = F.cross_entropy(logits, labels_b, ignore_index=255, reduction="sum")
    assert not torch.allclose(loss_base, loss_b)

    # permute 200 valid labels -> differs (genuine classes contribute)
    labels_c = labels.clone()
    valid_flat = torch.nonzero(valid.view(-1)).squeeze(1)
    sel = valid_flat[torch.randperm(len(valid_flat))[:200]]
    labels_c.view(-1)[sel] = (labels_c.view(-1)[sel] + 1) % 4
    loss_c = F.cross_entropy(logits, labels_c, ignore_index=255, reduction="sum")
    assert not torch.allclose(loss_base, loss_c)

    # mean loss == sum / n_valid exactly
    n_valid = int(valid.sum())
    mean = F.cross_entropy(logits, labels, ignore_index=255).item()
    assert mean == pytest.approx(loss_base.item() / n_valid, rel=1e-5)


def test_onnx_export_and_runtime(model, sample, tmp_path):
    onnx_path = tmp_path / "tiny_unet.onnx"
    dummy = torch.randn(1, 4, 64, 64)
    torch.onnx.export(model, dummy, str(onnx_path),
                      input_names=["input"], output_names=["logits"],
                      opset_version=ONNX_OPSET, dynamo=False)
    assert onnx_path.exists() and onnx_path.stat().st_size > 0

    import onnx
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    dims = [d.dim_value for d in om.graph.input[0].type.tensor_type.shape.dim]
    assert dims[1] == 4

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": sample.numpy()})[0]
    pt_out = model(sample).detach().numpy()
    assert ort_out.shape == pt_out.shape == (1, 4, 64, 64)
    diff = np.abs(ort_out - pt_out)
    assert diff.max() < 1e-4
    assert diff.mean() < 1e-5
