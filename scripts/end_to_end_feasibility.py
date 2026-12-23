"""ORBITRA Task 1.9 — end-to-end feasibility on a REAL CloudSEN12+ sample.

Chains the existing components on one real sample fetched via TACO HTTP
range reads (no bulk download):

    s2.tif + label.tif  ->  preprocessing  ->  TinyUNet (PyTorch)
                        ->  ONNX export (dynamic H/W)  ->  ONNX Runtime CPU

Also validates mask-aware loss (ignore_index=255 excludes padding) and
records lightweight CPU latency / memory prototype measurements.

Saves ONNX to ``experiments/artifacts/`` (git-ignored).
No training, no accuracy claims.

Usage (repo root, .venv active):

    python scripts/end_to_end_feasibility.py
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F

from src.data import preprocessing as pp
from src.models.tiny_unet import TinyUNet, parameter_count

ONNX_OPSET = 17
OUT_DIR = Path("experiments/artifacts")
ONNX_PATH = OUT_DIR / "tiny_unet_dynamic.onnx"
SAMPLE_KEY = "train-cloudy"   # 512^2, all four classes, has padding


def _peak_working_set_mb() -> float:
    """Approximate peak working-set size of this process (Windows)."""
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (f, ctypes.c_size_t) for f in (
                    "PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return float("nan")


def main() -> int:
    torch.manual_seed(0)

    # --- 1. fetch real sample -------------------------------------------
    from scripts.inspect_cloudsen12 import DEFAULT_CACHE, download_catalog
    from scripts.visualize_samples import _fetch_tif, _load_pairs, _location, _select_samples

    download_catalog(DEFAULT_CACHE)
    picks = dict(_select_samples(_load_pairs(DEFAULT_CACHE)))
    roles = picks[SAMPLE_KEY]["roles"]
    meta = roles["input"]
    print(f"sample: {meta['ml:sample_id']} split={meta['ml:split']}")

    s2 = _fetch_tif(_location(roles["input"]["internal:source_file"],
                              int(roles["input"]["internal:offset"]),
                              int(roles["input"]["internal:size"])))
    mask_raw = _fetch_tif(_location(roles["target"]["internal:source_file"],
                                    int(roles["target"]["internal:offset"]),
                                    int(roles["target"]["internal:size"])))
    label = mask_raw[0] if mask_raw.ndim == 3 else mask_raw

    # --- 2. preprocessing -------------------------------------------------
    unet_in = pp.prepare_unet(s2)                    # (4,H,W) f32
    valid = pp.valid_pixel_mask(s2)                  # (H,W) bool
    labels = pp.training_labels(label, valid)        # (H,W) uint8, invalid->255
    pp.validate_spatial_shape(s2, label)

    n_pad = int((~valid).sum())
    n_ignore = int((labels == 255).sum())
    print(f"preprocess: unet_in={unet_in.shape} {unet_in.dtype} "
          f"finite={np.isfinite(unet_in).all()} valid={valid.sum():,} "
          f"invalid={n_pad:,} label255={n_ignore:,}")
    assert unet_in.shape == (4, 512, 512) and unet_in.dtype == np.float32
    assert n_pad == 3063 and n_ignore == 3063       # verified padding count
    assert set(np.unique(label)) <= {0, 1, 2, 3}    # raw label untouched

    # --- 3. mask-aware loss check -----------------------------------------
    model = TinyUNet().eval()
    x = torch.from_numpy(unet_in).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    print(f"forward on real input: {tuple(logits.shape)} finite={torch.isfinite(logits).all().item()}")

    tgt = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0)  # CE needs int64
    # reduction='sum' gives per-pixel sensitivity for the checks below
    # A: real labels (invalid = 255 -> ignored by ignore_index)
    model.train()
    logits = model(x)
    loss_a = F.cross_entropy(logits, tgt, ignore_index=255, reduction="sum")
    # B: give INVALID pixels real class labels -> they now contribute,
    #    proving the 255 positions were excluded in loss A
    tgt_b = tgt.clone()
    inv = ~torch.from_numpy(valid).unsqueeze(0)
    tgt_b[inv] = torch.randint(0, 4, (int(inv.sum()),))
    loss_b = F.cross_entropy(model(x), tgt_b, ignore_index=255, reduction="sum")
    # C: permute 1,000 VALID labels -> loss must change (valid px count)
    tgt_c = tgt.clone()
    flat = tgt_c.view(-1)
    valid_flat_idx = torch.nonzero(torch.from_numpy(valid).view(-1)).squeeze(1)
    sel = valid_flat_idx[torch.randperm(len(valid_flat_idx))[:1000]]
    flat[sel] = (flat[sel] + 1) % 4
    loss_c = F.cross_entropy(model(x), tgt_c, ignore_index=255, reduction="sum")
    model.eval()
    n_valid = int(valid.sum())
    print(f"mask-aware loss (sum over {n_valid:,} valid px): "
          f"base={loss_a.item():.2f} invalid-labelled={loss_b.item():.2f} "
          f"(differs={not torch.allclose(loss_a, loss_b)}) "
          f"valid-permuted={loss_c.item():.2f} (differs={not torch.allclose(loss_a, loss_c)})")
    # sanity: mean-reduction loss ~= sum / n_valid
    mean_check = F.cross_entropy(model(x), tgt, ignore_index=255).item()
    print(f"  mean loss={mean_check:.4f} vs sum/n={loss_a.item()/n_valid:.4f}")
    assert not torch.allclose(loss_a, loss_b)   # invalid px were excluded
    assert not torch.allclose(loss_a, loss_c)   # valid px do contribute

    # --- 4. ONNX export (dynamic H/W) + ORT on real input -----------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, 64, 64)
    torch.onnx.export(
        model, dummy, str(ONNX_PATH),
        input_names=["input"], output_names=["logits"],
        opset_version=ONNX_OPSET, dynamo=False,
        dynamic_axes={"input": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
    )
    import onnx
    onnx.checker.check_model(onnx.load(str(ONNX_PATH)))
    print(f"ONNX exported (dynamic H/W): {ONNX_PATH.name} "
          f"({ONNX_PATH.stat().st_size:,} bytes)")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": x.numpy()})[0]
    with torch.no_grad():
        pt_out = model(x).numpy()
    diff = np.abs(ort_out - pt_out)
    print(f"ORT on real input: shape={ort_out.shape} "
          f"max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e}")
    assert ort_out.shape == pt_out.shape
    assert diff.max() < 1e-4

    # --- 5. lightweight resource measurements ------------------------------
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__, "onnxruntime": ort.__version__,
        "device": "CPU", "params": parameter_count(model),
        "onnx_bytes": ONNX_PATH.stat().st_size,
    }
    print("\n=== prototype measurements (tiny U-Net, NOT final model) ===")
    print(env)
    peak0 = _peak_working_set_mb()

    for shape, tag in [((1, 4, 64, 64), "64x64"), ((1, 4, 256, 256), "256x256")]:
        xin = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        for _ in range(5):  # warmup
            sess.run(["logits"], {"input": xin})
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            sess.run(["logits"], {"input": xin})
            times.append((time.perf_counter() - t0) * 1000)
        times = np.array(times)
        print(f"ORT {tag} batch=1: mean={times.mean():.1f} ms median={np.median(times):.1f} ms "
              f"min={times.min():.1f} max={times.max():.1f} ms (20 runs)")

    peak1 = _peak_working_set_mb()
    print(f"peak working set: before={peak0:.0f} MB after={peak1:.0f} MB "
          f"(process-wide, approximate)")
    print("All end-to-end feasibility checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
