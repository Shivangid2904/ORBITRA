"""Archived experiment catalogue assembled strictly from existing report files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.api.schemas.experiments import (
    ExperimentDetail,
    ExperimentListResponse,
    ExperimentSummary,
)


def _safe_load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class ExperimentsService:
    """Builds verified experiment records from existing repository artifacts."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)

    def _build_all(self) -> list[ExperimentDetail]:
        r = self.reports_dir
        specs: list[tuple[str, str, str, str, str, str, list[str], str, list[float] | None, int | None, dict[str, Any], dict[str, Any], str | None]] = []

        # 1. Stage 2 crop-based 4-class test
        s2_test = r / "stage2/final_test_evaluation.json"
        if s2_test.exists():
            d = _safe_load_json(s2_test)
            specs.append((
                "stage2_test_segmentation",
                "Stage 2 — Crop-Based 4-Class Segmentation Test",
                "Stage 2",
                "test",
                "completed",
                "segmentation_metrics",
                ["reports/stage2/final_test_evaluation.json"],
                "Four-class U-Net + MobileNetV3-Large evaluation on 1,060 held-out test observations (one 512x512 crop per observation; centre crop for 2048x2048).",
                None,
                None,
                {"precision": "FP32", "crop_size": 512, "evaluation_type": "crop_based"},
                d.get("metrics", {}),
                "Not directly comparable with Stage 3 full-resolution binary Clear metrics.",
            ))

        # 2. Stage 2 INT8 investigation (validation only, rejected)
        int8_v1 = r / "stage2/int8_validation_comparison.json"
        int8_v2 = r / "stage2/int8_v2_validation_comparison.json"
        int8_p999 = r / "stage2/int8_p99_9_noSE_fixed50.json"
        if int8_v1.exists() and int8_v2.exists():
            d1 = _safe_load_json(int8_v1)
            d2 = _safe_load_json(int8_v2)
            dp = _safe_load_json(int8_p999)
            files = [
                "reports/stage2/int8_validation_comparison.json",
                "reports/stage2/int8_v2_validation_comparison.json",
            ]
            if int8_p999.exists():
                files.append("reports/stage2/int8_p99_9_noSE_fixed50.json")
            specs.append((
                "stage2_int8_investigation",
                "Stage 2 — Static INT8 Quantisation Investigation",
                "Stage 2",
                "validation",
                "completed_rejected",
                "quantisation_investigation",
                files,
                "Static INT8 quantisation investigated on validation split only. All tested configurations produced unacceptable accuracy degradation; FP32 ONNX remains selected.",
                None,
                None,
                {"split_used": "validation", "test_split_used": False},
                {
                    "full_val_fp32_miou": d1.get("fp32", {}).get("miou"),
                    "full_val_int8_minmax_miou": d1.get("int8", {}).get("miou"),
                    "full_val_int8_v2_minmax_miou": d2.get("int8_v2", {}).get("mIoU"),
                    "fixed50_p99_9_noSE_miou": dp.get("metrics", {}).get("miou") if dp else None,
                },
                "INT8 was rejected; no INT8 model is selected for deployment.",
            ))

        # 3. Brightness calibration (train split)
        br_thr = r / "stage3/validation/brightness_threshold.json"
        if br_thr.exists():
            db = _safe_load_json(br_thr)
            specs.append((
                "stage2_brightness_calibration",
                "Stage 2 — Brightness Baseline Threshold Calibration",
                "Stage 2",
                "train",
                "completed",
                "baseline_calibration",
                ["reports/stage3/validation/brightness_threshold.json"],
                "RGB mean brightness threshold calibrated on 200 training scenes (seed 42). Validation and test labels were not used for threshold selection.",
                None,
                1,
                {
                    "input_bands": db.get("input_bands"),
                    "threshold": db.get("threshold"),
                    "calibration_split": db.get("calibration_split"),
                    "calibration_seed": db.get("calibration_seed"),
                },
                {
                    "calibration_f1": db.get("calibration_f1"),
                    "calibration_precision": db.get("calibration_precision"),
                    "calibration_recall": db.get("calibration_recall"),
                },
                "Historical operator: <= on validation, < on held-out test.",
            ))

        # 4. Radiometric offset audit
        rad = r / "dataset/radiometric_offset_audit.json"
        if rad.exists():
            dr = _safe_load_json(rad)
            specs.append((
                "dataset_radiometric_audit",
                "Dataset — Radiometric Offset Audit (AUDIT-RAD1)",
                "Stage 3",
                "validation",
                "completed",
                "dataset_audit",
                ["reports/dataset/radiometric_offset_audit.json", "reports/dataset/radiometric_offset_audit.csv"],
                "Verified that ml:radio_add_offset=-1000 metadata reflects original Sentinel-2 products already corrected in the CloudSEN12+ TACO release. Retain DN * 0.0001 with no additional correction.",
                None,
                None,
                {"conversion": "DN * 0.0001", "additional_offset_correction": False},
                {
                    "observations_checked": dr.get("observations_checked"),
                    "all_zero_count": dr.get("all_zero_count"),
                    "nonzero_offset_count": dr.get("nonzero_offset_count"),
                },
                None,
            ))

        # 5. Stage 3 validation downlink simulation
        val_sim = r / "stage3/validation/downlink_simulation_results.csv"
        val_sum = r / "stage3/validation/downlink_simulation_summary.json"
        if val_sim.exists() and val_sum.exists():
            vs = _safe_load_json(val_sum)
            specs.append((
                "stage3_validation_downlink",
                "Stage 3 — Full-Resolution Validation Downlink Simulation",
                "Stage 3",
                "validation",
                "completed",
                "downlink_simulation",
                [
                    "reports/stage3/validation/downlink_simulation_results.csv",
                    "reports/stage3/validation/downlink_random_seed_results.csv",
                    "reports/stage3/validation/downlink_simulation_summary.json",
                ],
                "Greedy downlink triage across 612 full-resolution validation observations (1,767 tiles) using original compressed TACO payload bytes.",
                vs.get("budgets"),
                len(vs.get("random_seeds", [])) or 30,
                {
                    "observations": vs.get("observations"),
                    "total_payload_bytes": vs.get("total_payload_bytes"),
                    "strategies": vs.get("strategies"),
                },
                {
                    "total_valid_pixels": vs.get("total_valid_pixels"),
                    "total_ground_truth_clear_pixels": vs.get("total_ground_truth_clear_pixels"),
                },
                None,
            ))

        # 6. Stage 3 validation bootstraps
        v_obs_boot = r / "stage3/validation/paired_bootstrap_1000_summary.csv"
        v_roi_boot = r / "stage3/validation/roi_cluster_bootstrap_1000_summary.json"
        if v_obs_boot.exists() and v_roi_boot.exists():
            vr = _safe_load_json(v_roi_boot)
            specs.append((
                "stage3_validation_bootstraps",
                "Stage 3 — Validation Paired Bootstraps (Obs & ROI-Cluster)",
                "Stage 3",
                "validation",
                "completed",
                "statistical_bootstrap",
                [
                    "reports/stage3/validation/paired_bootstrap_1000_summary.csv",
                    "reports/stage3/validation/roi_cluster_bootstrap_1000_summary.json",
                ],
                "Paired observation-level and 184-ROI cluster bootstrap comparisons (U-Net FP32 vs s2cloudless, 1,000 resamples).",
                vr.get("budgets"),
                None,
                {
                    "resamples": vr.get("bootstrap_resamples"),
                    "unique_roi_clusters": vr.get("unique_roi_clusters"),
                    "seed": vr.get("random_seed"),
                },
                {},
                "Only the 75% validation 95% CI excluded zero.",
            ))

        # 7. Stage 3 held-out test downlink & ROI bootstrap
        t_sum = r / "stage3/test/FINAL_TEST_EVALUATION_SUMMARY.json"
        t_cfg = r / "stage3/test/frozen_test_evaluation_config.json"
        if t_sum.exists() and t_cfg.exists():
            ts = _safe_load_json(t_sum)
            tc = _safe_load_json(t_cfg)
            specs.append((
                "stage3_test_downlink",
                "Stage 3 — Held-Out Test Downlink & ROI-Cluster Bootstrap",
                "Stage 3",
                "test",
                "completed",
                "downlink_simulation",
                [
                    "reports/stage3/test/test_downlink_simulation_results.csv",
                    "reports/stage3/test/test_downlink_random_summary.csv",
                    "reports/stage3/test/test_fractional_upper_bound.csv",
                    "reports/stage3/test/test_roi_cluster_bootstrap_summary.csv",
                    "reports/stage3/test/FINAL_TEST_EVALUATION_SUMMARY.json",
                ],
                "Final untouched held-out test evaluation across 1,060 observations (280 ROIs, 2,335 tiles) and 1,000-resample paired ROI-cluster bootstrap.",
                ts.get("budgets"),
                ts.get("random_seeds", 30),
                {
                    "observations": ts.get("observations"),
                    "unique_rois": ts.get("unique_rois"),
                    "brightness_threshold": tc.get("brightness_threshold"),
                    "s2cloudless": tc.get("s2cloudless"),
                },
                {
                    "total_valid_pixels": ts.get("total_valid_pixels"),
                    "total_ground_truth_clear_pixels": ts.get("total_ground_truth_clear_pixels"),
                    "roi_bootstrap_summary": ts.get("roi_bootstrap_summary"),
                },
                ts.get("important_metric_limitation"),
            ))

        # 8. Post-refactoring verification evidence
        vp1 = r / "verification/phase1_bootstrap/bootstrap_equivalence_report.json"
        vp2 = r / "verification/phase2_s2cloudless/s2cloudless_live_report.json"
        vp3 = r / "verification/phase3_onnx/onnx_parity_report.json"
        if vp1.exists() and vp2.exists() and vp3.exists():
            specs.append((
                "post_refactoring_verification",
                "Post-Refactoring Verification Evidence (Phases 1–3)",
                "Verification",
                "validation/test",
                "completed",
                "verification",
                [
                    "reports/verification/phase1_bootstrap/bootstrap_equivalence_report.json",
                    "reports/verification/phase2_s2cloudless/s2cloudless_live_report.json",
                    "reports/verification/phase3_onnx/onnx_parity_report.json",
                ],
                "Numerical equivalence verification for extracted bootstrap, live s2cloudless==1.7.3, and real-scene PyTorch vs FP32 ONNX parity.",
                None,
                None,
                {},
                {},
                None,
            ))

        return [
            ExperimentDetail(
                id=s[0],
                title=s[1],
                stage=s[2],
                split=s[3],
                status=s[4],
                kind=s[5],
                report_files=s[6],
                description=s[7],
                budgets=s[8],
                random_seeds=s[9],
                config_summary=s[10],
                metrics_summary=s[11],
                notes=s[12],
            )
            for s in specs
        ]

    def list_experiments(self) -> ExperimentListResponse:
        items = [
            ExperimentSummary(
                id=e.id,
                title=e.title,
                stage=e.stage,
                split=e.split,
                status=e.status,
                kind=e.kind,
                report_files=e.report_files,
            )
            for e in self._build_all()
        ]
        return ExperimentListResponse(items=items, total=len(items))

    def get_experiment(self, experiment_id: str) -> ExperimentDetail | None:
        for e in self._build_all():
            if e.id == experiment_id:
                return e
        return None
