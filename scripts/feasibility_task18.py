"""ORBITRA Task 1.8 — tiny U-Net PyTorch->ONNX->ORT feasibility check.

Runs a synthetic-tensor smoke test on CPU:
forward pass, CE+Dice-style loss, backward pass, ONNX export
(opset 17), ONNX Runtime inference, and PyTorch-vs-ONNX comparison.

Saves the ONNX model to ``experiments/artifacts/`` (git-ignored).
No dataset download, no training, no accuracy claims.

Usage (repo root, .venv active):

    python scripts/feasibility_task18.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F

from src.models.tiny_unet import TinyUNet, parameter_count

ONNX_OPSET = 17
INPUT_SHAPE = (1, 4, 64, 64)
OUT_DIR = Path("experiments/artifacts")
ONNX_PATH = OUT_DIR / "tiny_unet_feasibility.onnx"


def main() -> int:
    torch.manual_seed(0)
    model = TinyUNet()
    model.eval()
    n_params = parameter_count(model)
    print(f"TinyUNet parameters: {n_params:,}")

    # --- forward ---------------------------------------------------------
    x = torch.randn(*INPUT_SHAPE)
    with torch.no_grad():
        logits = model(x)
    print(f"forward: in={tuple(x.shape)} out={tuple(logits.shape)} "
          f"finite={torch.isfinite(logits).all().item()}")
    assert logits.shape == (1, 4, 64, 64)
    assert torch.isfinite(logits).all()

    # --- loss + backward --------------------------------------------------
    model.train()
    target = torch.randint(0, 4, (1, 64, 64))
    logits = model(x)
    ce = F.cross_entropy(logits, target)
    # ignore_index=255 path: label tensor supports it (used by preprocessing)
    probs = F.softmax(logits, dim=1)
    dice = 1.0 - (2 * (probs * F.one_hot(target, 4).permute(0, 3, 1, 2).float()).sum()
                  / (probs.sum() + F.one_hot(target, 4).permute(0, 3, 1, 2).float().sum() + 1e-6)).mean()
    loss = ce + dice
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    finite = all(torch.isfinite(g).all() for g in grads)
    nonzero = sum(float(g.abs().sum()) > 0 for g in grads)
    print(f"loss: CE={ce.item():.4f} Dice={dice.item():.4f} total={loss.item():.4f}")
    print(f"backward: {len(grads)} param tensors with grad, all finite={finite}, "
          f"nonzero-grad tensors={nonzero}")
    assert finite and nonzero > 0
    model.eval()

    # --- ONNX export -----------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(*INPUT_SHAPE)
    torch.onnx.export(
        model, dummy, str(ONNX_PATH),
        input_names=["input"], output_names=["logits"],
        opset_version=ONNX_OPSET, dynamo=False,
    )
    print(f"ONNX exported: {ONNX_PATH} ({ONNX_PATH.stat().st_size:,} bytes, opset {ONNX_OPSET})")

    import onnx
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    in_dims = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
    print(f"ONNX check: OK | input dims={in_dims} output dims={out_dims}")
    assert in_dims[1] == 4 and out_dims[1] == 4

    # --- ONNX Runtime inference ------------------------------------------
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": x.numpy()})[0]
    pt_out = model(x).detach().numpy()

    diff = np.abs(ort_out - pt_out)
    print(f"ORT inference: out shape={ort_out.shape} dtype={ort_out.dtype}")
    print(f"PyTorch-vs-ONNX: max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e}")
    assert ort_out.shape == pt_out.shape == (1, 4, 64, 64)
    assert diff.max() < 1e-4, f"ONNX mismatch too large: {diff.max()}"
    print("All feasibility checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
