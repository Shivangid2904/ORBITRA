"""Model and baseline status service (metadata-only; never loads ONNX binaries)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.api.schemas.models import ModelsStatusResponse, ModelStatusItem


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class ModelsStatusService:
    """Reads verified model/baseline metadata without loading model weights."""

    def __init__(self, *, reports_dir: Path, artifacts_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)
        self.artifacts_dir = Path(artifacts_dir)

    def get_status(self) -> ModelsStatusResponse:
        fp32_meta = _read_json_optional(self.artifacts_dir / "onnx/orbitra_fp32_metadata.json")
        int8_meta = _read_json_optional(self.artifacts_dir / "onnx/orbitra_int8_metadata.json")
        int8_v2_meta = _read_json_optional(self.artifacts_dir / "onnx/orbitra_int8_v2_metadata.json")
        fp32_file = self.artifacts_dir / "onnx/orbitra_fp32.onnx"

        s2_test = _read_json_optional(self.reports_dir / "stage2/final_test_evaluation.json")
        val_metrics = _read_json_optional(self.reports_dir / "stage3/validation/unet_brightness_pixel_metrics.json")
        s2c_val = _read_json_optional(self.reports_dir / "stage3/validation/s2cloudless_validation_summary.json")
        br_thr = _read_json_optional(self.reports_dir / "stage3/validation/brightness_threshold.json")
        int8_v1_cmp = _read_json_optional(self.reports_dir / "stage2/int8_validation_comparison.json")
        int8_v2_cmp = _read_json_optional(self.reports_dir / "stage2/int8_v2_validation_comparison.json")
        int8_p999 = _read_json_optional(self.reports_dir / "stage2/int8_p99_9_noSE_fixed50.json")
        frozen_cfg = _read_json_optional(self.reports_dir / "stage3/test/frozen_test_evaluation_config.json")

        items = [
            ModelStatusItem(
                id="unet_fp32_onnx",
                name="U-Net + MobileNetV3-Large (FP32 ONNX)",
                architecture=fp32_meta.get("model", "UNetMobileNetV3"),
                precision=fp32_meta.get("precision", "FP32"),
                status="selected",
                deployable=True,
                available=fp32_file.exists(),
                loaded=False,
                artifact_path="artifacts/onnx/orbitra_fp32.onnx",
                size_mb=fp32_meta.get("onnx_size_mb"),
                opset_version=fp32_meta.get("onnx_opset"),
                input_shape=fp32_meta.get("input_shape"),
                output_shape=fp32_meta.get("output_shape"),
                parameters=fp32_meta.get("parameters"),
                checkpoint_epoch=fp32_meta.get("checkpoint_epoch"),
                sha256=fp32_meta.get("sha256"),
                performance_by_split={
                    "stage2_test_crop_4class": s2_test.get("metrics"),
                    "stage3_validation_full_res_clear": val_metrics.get("unet_clear_metrics"),
                    "kaggle_cpu_inference_ms_per_tile": val_metrics.get("unet_mean_inference_ms_per_tile"),
                },
                notes=(
                    "Official deployable model. Latency figure (~133.21 ms/tile) was measured "
                    "on Kaggle CPU for model inference only (excludes preprocessing and data loading). "
                    "Peak RAM was not measured. Status endpoint does not load the model."
                ),
            ),
            ModelStatusItem(
                id="unet_int8_static",
                name="U-Net + MobileNetV3-Large (Static INT8 Investigation)",
                architecture="UNetMobileNetV3",
                precision="INT8 static QDQ",
                status="rejected",
                deployable=False,
                available=False,
                loaded=False,
                size_mb=int8_meta.get("int8_size_mb") or int8_v2_meta.get("int8_size_mb"),
                sha256=int8_meta.get("sha256"),
                performance_by_split={
                    "validation_full_612_fp32_miou": int8_v1_cmp.get("fp32", {}).get("miou"),
                    "validation_full_612_minmax_miou": int8_v1_cmp.get("int8", {}).get("miou"),
                    "validation_full_612_minmax_v2_miou": int8_v2_cmp.get("int8_v2", {}).get("mIoU"),
                    "validation_fixed50_p99_9_noSE_miou": int8_p999.get("metrics", {}).get("miou"),
                },
                notes=(
                    "Investigated on validation split only and rejected due to unacceptable "
                    "accuracy degradation. Not available for deployment."
                ),
            ),
            ModelStatusItem(
                id="brightness_baseline",
                name="Brightness Baseline (RGB Mean Reflectance)",
                architecture="Threshold heuristic",
                precision="FP32",
                status="baseline_available",
                deployable=True,
                available=bool(br_thr),
                loaded=False,
                performance_by_split={
                    "train_calibration": {
                        "threshold": br_thr.get("threshold"),
                        "calibration_f1": br_thr.get("calibration_f1"),
                        "scenes": br_thr.get("training_scenes_successful"),
                    },
                    "stage3_validation_full_res_clear": val_metrics.get("brightness_clear_metrics"),
                },
                notes=(
                    "Bands B02/B03/B04. Historical operator: <= on validation, < on held-out test."
                ),
            ),
            ModelStatusItem(
                id="s2cloudless_baseline",
                name="s2cloudless Baseline",
                architecture="Sentinel Hub pixel-based cloud detector",
                precision="FP32",
                status="baseline_available",
                deployable=True,
                available=bool(s2c_val or frozen_cfg),
                loaded=False,
                performance_by_split={
                    "config": frozen_cfg.get("s2cloudless"),
                    "stage3_validation_full_res_clear": s2c_val.get("binary_clear_metrics"),
                },
                notes=(
                    "Official 10-band configuration. Does not explicitly detect cloud shadow."
                ),
            ),
        ]
        return ModelsStatusResponse(items=items, total=len(items))
