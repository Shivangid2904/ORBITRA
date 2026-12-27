"""Archived research results service reading verified Stage 2/3 reports.

Reads files directly from ``reports_dir`` (never recalculates or mutates
archived results, never mixes validation and test splits).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.api.schemas.results import (
    BootstrapCIRow,
    ComparisonResponse,
    ComparisonSplitBlock,
    ComparisonStrategySeries,
    DownlinkStrategyRow,
    FractionalBoundRow,
    RandomSummaryRow,
    TestResultsResponse,
    ValidationResultsResponse,
)

# Canonical mapping from archived CSV labels to stable strategy IDs
_LABEL_TO_ID = {
    "FIFO": "fifo",
    "Random": "random",
    "Brightness": "brightness",
    "s2cloudless": "s2cloudless",
    "U-Net FP32": "unet_fp32",
    "U-Net": "unet_fp32",
    "All-Clear Reference": "all_clear",
    "All-Clear": "all_clear",
    "Oracle Greedy": "oracle_greedy",
}
_STRATEGY_ORDER = (
    ("oracle_greedy", "Oracle Greedy", "research_reference"),
    ("unet_fp32", "U-Net FP32", "predictive"),
    ("s2cloudless", "s2cloudless", "predictive"),
    ("brightness", "Brightness", "predictive"),
    ("random", "Random (30 seeds)", "scheduling"),
    ("all_clear", "All-Clear", "research_reference"),
    ("fifo", "FIFO", "scheduling"),
)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) or math.isinf(f) else f


def _clean_int(val: Any) -> int | None:
    f = _clean_float(val)
    return int(round(f)) if f is not None else None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"required report file missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {path.name}: {exc}") from exc


def _read_csv(path: Path, required_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required report file missing: {path.name}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"malformed CSV in {path.name}: {exc}") from exc
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"report {path.name} missing required columns: {missing}")
    return df


class ResultsService:
    """Read-only loader for archived Stage 2 and Stage 3 research outputs."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)

    def _rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.reports_dir.parent)).replace("\\", "/")
        except ValueError:
            return str(path).replace("\\", "/")

    def get_validation_results(self) -> ValidationResultsResponse:
        val_dir = self.reports_dir / "stage3/validation"
        sim_path = val_dir / "downlink_simulation_results.csv"
        rnd_path = val_dir / "downlink_random_seed_results.csv"
        sum_path = val_dir / "downlink_simulation_summary.json"
        unet_path = val_dir / "unet_brightness_pixel_metrics.json"
        s2_path = val_dir / "s2cloudless_validation_summary.json"
        obs_boot_path = val_dir / "paired_bootstrap_1000_summary.csv"
        roi_boot_path = val_dir / "roi_cluster_bootstrap_1000_summary.json"

        sim_df = _read_csv(
            sim_path,
            ("strategy", "budget_fraction", "gt_clear_pixels_delivered", "percent_of_all_gt_clear"),
        )
        rnd_df = _read_csv(
            rnd_path,
            ("budget_fraction", "gt_clear_pixels_delivered", "percent_of_all_gt_clear", "selected_observations"),
        )
        sim_summary = _read_json(sum_path)
        unet_metrics = _read_json(unet_path)
        s2_summary = _read_json(s2_path)
        obs_boot_df = _read_csv(
            obs_boot_path,
            (
                "budget_fraction",
                "mean_difference_percentage_points",
                "ci95_difference_percentage_points_lower",
                "ci95_difference_percentage_points_upper",
            ),
        )
        roi_boot = _read_json(roi_boot_path)

        total_gt = int(sim_summary["total_ground_truth_clear_pixels"])
        budgets = sorted({float(b) for b in sim_df["budget_fraction"].tolist()})

        downlink_rows = [
            DownlinkStrategyRow(
                strategy=str(r["strategy"]),
                budget_fraction=float(r["budget_fraction"]),
                budget_bytes=_clean_int(r.get("budget_bytes")),
                selected_observations=_clean_int(r.get("selected_observations")),
                bytes_used=_clean_int(r.get("bytes_used")),
                bytes_utilisation=_clean_float(r.get("bytes_utilisation")),
                gt_clear_pixels_delivered=_clean_int(r.get("gt_clear_pixels_delivered")),
                percent_of_all_gt_clear=float(r["percent_of_all_gt_clear"]),
                clear_pixels_per_mb=_clean_float(r.get("clear_pixels_per_mb")),
                fractional_upper_bound_clear_pixels=_clean_float(
                    r.get("fractional_upper_bound_clear_pixels")
                ),
                gap_to_upper_bound_pixels=_clean_float(r.get("gap_to_upper_bound_pixels")),
                gap_to_upper_bound_percent=_clean_float(r.get("gap_to_upper_bound_percent")),
                selected_observations_std=_clean_float(r.get("selected_observations_std")),
                gt_clear_pixels_delivered_std=_clean_float(r.get("gt_clear_pixels_delivered_std")),
                percent_of_all_gt_clear_std=_clean_float(r.get("percent_of_all_gt_clear_std")),
            )
            for r in sim_df.to_dict(orient="records")
        ]

        # Build Random summary directly from archived seed CSV
        random_summary: list[RandomSummaryRow] = []
        for b in budgets:
            sub = rnd_df[rnd_df["budget_fraction"].astype(float).sub(b).abs() < 1e-9]
            if len(sub):
                random_summary.append(
                    RandomSummaryRow(
                        budget_fraction=b,
                        random_mean_clear_pixels=float(sub["gt_clear_pixels_delivered"].mean()),
                        random_std_clear_pixels=float(sub["gt_clear_pixels_delivered"].std(ddof=1)),
                        random_mean_percent=float(sub["percent_of_all_gt_clear"].mean()),
                        random_std_percent=float(sub["percent_of_all_gt_clear"].std(ddof=1)),
                        random_mean_images=float(sub["selected_observations"].mean()),
                        seeds=int(len(sub)),
                    )
                )

        # Build fractional upper bound rows from archived simulation CSV
        ub_rows: list[FractionalBoundRow] = []
        for b in budgets:
            row = sim_df[sim_df["budget_fraction"].astype(float).sub(b).abs() < 1e-9].iloc[0]
            ub_px = float(row["fractional_upper_bound_clear_pixels"])
            ub_rows.append(
                FractionalBoundRow(
                    budget_fraction=b,
                    budget_bytes=_clean_int(row.get("budget_bytes")),
                    fractional_upper_bound_clear_pixels=ub_px,
                    fractional_upper_bound_percent=100.0 * ub_px / total_gt if total_gt else 0.0,
                )
            )

        obs_boot_rows = [
            BootstrapCIRow(
                budget_fraction=float(r["budget_fraction"]),
                mean_difference_pp=float(r["mean_difference_percentage_points"]),
                ci_95_lower_pp=float(r["ci95_difference_percentage_points_lower"]),
                ci_95_upper_pp=float(r["ci95_difference_percentage_points_upper"]),
                probability_unet_better=_clean_float(r.get("bootstrap_probability_unet_better")),
                resamples=1000,
                bootstrap_unit="observation",
            )
            for r in obs_boot_df.to_dict(orient="records")
        ]

        roi_boot_rows = [
            BootstrapCIRow(
                budget_fraction=float(r["budget_fraction"]),
                mean_difference_pp=float(r["mean_difference_percentage_points"]),
                ci_95_lower_pp=float(r["ci95_difference_lower"]),
                ci_95_upper_pp=float(r["ci95_difference_upper"]),
                probability_unet_better=_clean_float(r.get("bootstrap_probability_unet_better")),
                resamples=int(r.get("bootstrap_resamples", 1000)),
                bootstrap_unit="ROI cluster",
                roi_clusters=_clean_int(r.get("roi_clusters_sampled")),
            )
            for r in roi_boot["results"]
        ]

        return ValidationResultsResponse(
            observations=int(sim_summary["observations"]),
            total_payload_bytes=int(sim_summary["total_payload_bytes"]),
            total_valid_pixels=int(sim_summary["total_valid_pixels"]),
            total_gt_clear_pixels=total_gt,
            budgets=budgets,
            downlink=downlink_rows,
            random_summary=random_summary,
            fractional_upper_bound=ub_rows,
            segmentation={
                "evaluation_type": "full_resolution_binary_clear",
                "unet_fp32": unet_metrics.get("unet_clear_metrics"),
                "brightness": unet_metrics.get("brightness_clear_metrics"),
                "s2cloudless": s2_summary.get("binary_clear_metrics"),
            },
            bootstrap={
                "paired_observation": obs_boot_rows,
                "roi_cluster": roi_boot_rows,
            },
            report_files=[
                self._rel(p)
                for p in (sim_path, rnd_path, sum_path, unet_path, s2_path, obs_boot_path, roi_boot_path)
            ],
        )

    def get_test_results(self) -> TestResultsResponse:
        test_dir = self.reports_dir / "stage3/test"
        sim_path = test_dir / "test_downlink_simulation_results.csv"
        rnd_path = test_dir / "test_downlink_random_summary.csv"
        ub_path = test_dir / "test_fractional_upper_bound.csv"
        roi_boot_path = test_dir / "test_roi_cluster_bootstrap_summary.csv"
        audit_path = test_dir / "test_full_resolution_audit_summary.json"
        final_summary_path = test_dir / "FINAL_TEST_EVALUATION_SUMMARY.json"
        s2_test_path = self.reports_dir / "stage2/final_test_evaluation.json"

        sim_df = _read_csv(
            sim_path,
            ("strategy", "budget_fraction", "bytes_used", "true_clear_pixels_delivered", "percent_of_all_gt_clear_delivered"),
        )
        rnd_df = _read_csv(
            rnd_path,
            ("budget_fraction", "random_mean_clear_pixels", "random_std_clear_pixels", "random_mean_percent", "random_std_percent", "random_mean_images"),
        )
        ub_df = _read_csv(
            ub_path,
            ("budget_fraction", "budget_bytes", "fractional_upper_bound_clear_pixels", "fractional_upper_bound_percent"),
        )
        roi_boot_df = _read_csv(
            roi_boot_path,
            ("budget_fraction", "mean_difference_pp", "ci_2_5_pp", "ci_97_5_pp", "probability_unet_better"),
        )
        audit = _read_json(audit_path)
        final_summary = _read_json(final_summary_path)
        s2_test = _read_json(s2_test_path)

        total_bytes = int(audit["total_payload_bytes"])
        budgets = sorted({float(b) for b in sim_df["budget_fraction"].tolist()})

        downlink_rows: list[DownlinkStrategyRow] = []
        for r in sim_df.to_dict(orient="records"):
            bf = float(r["budget_fraction"])
            bbytes = int(total_bytes * bf)
            used = _clean_int(r.get("bytes_used"))
            downlink_rows.append(
                DownlinkStrategyRow(
                    strategy=str(r["strategy"]),
                    budget_fraction=bf,
                    budget_bytes=bbytes,
                    selected_observations=_clean_int(r.get("images_selected")),
                    bytes_used=used,
                    bytes_utilisation=(used / bbytes if (used is not None and bbytes) else None),
                    gt_clear_pixels_delivered=_clean_int(r.get("true_clear_pixels_delivered")),
                    percent_of_all_gt_clear=float(r["percent_of_all_gt_clear_delivered"]),
                    clear_pixels_per_mb=_clean_float(r.get("clear_pixels_per_MB")),
                    fractional_upper_bound_clear_pixels=_clean_float(
                        r.get("fractional_upper_bound_clear_pixels")
                    ),
                    gap_to_upper_bound_percent=_clean_float(
                        r.get("gap_to_fractional_upper_bound_percent")
                    ),
                )
            )

        random_summary = [
            RandomSummaryRow(
                budget_fraction=float(r["budget_fraction"]),
                random_mean_clear_pixels=float(r["random_mean_clear_pixels"]),
                random_std_clear_pixels=float(r["random_std_clear_pixels"]),
                random_mean_percent=float(r["random_mean_percent"]),
                random_std_percent=float(r["random_std_percent"]),
                random_mean_images=float(r["random_mean_images"]),
                seeds=30,
            )
            for r in rnd_df.to_dict(orient="records")
        ]

        ub_rows = [
            FractionalBoundRow(
                budget_fraction=float(r["budget_fraction"]),
                budget_bytes=_clean_int(r.get("budget_bytes")),
                fractional_upper_bound_clear_pixels=float(r["fractional_upper_bound_clear_pixels"]),
                fractional_upper_bound_percent=float(r["fractional_upper_bound_percent"]),
            )
            for r in ub_df.to_dict(orient="records")
        ]

        roi_boot_rows = [
            BootstrapCIRow(
                budget_fraction=float(r["budget_fraction"]),
                mean_difference_pp=float(r["mean_difference_pp"]),
                ci_95_lower_pp=float(r["ci_2_5_pp"]),
                ci_95_upper_pp=float(r["ci_97_5_pp"]),
                probability_unet_better=_clean_float(r.get("probability_unet_better")),
                resamples=int(r.get("resamples", 1000)),
                bootstrap_unit=str(r.get("bootstrap_unit", "ROI cluster")),
                roi_clusters=int(audit["unique_rois"]),
            )
            for r in roi_boot_df.to_dict(orient="records")
        ]

        return TestResultsResponse(
            observations=int(audit["observations"]),
            unique_rois=int(audit["unique_rois"]),
            total_payload_bytes=total_bytes,
            total_valid_pixels=int(audit["total_valid_pixels"]),
            total_gt_clear_pixels=int(audit["total_gt_clear_pixels"]),
            budgets=budgets,
            downlink=downlink_rows,
            random_summary=random_summary,
            fractional_upper_bound=ub_rows,
            bootstrap={"roi_cluster": roi_boot_rows},
            stage2_crop_segmentation={
                "evaluation_type": "crop_based_512x512_four_class",
                **s2_test,
            },
            pixel_metrics_limitation=str(
                final_summary.get(
                    "important_metric_limitation",
                    "Test pixel-level Precision, Recall, and F1 were not computed.",
                )
            ),
            report_files=[
                self._rel(p)
                for p in (sim_path, rnd_path, ub_path, roi_boot_path, audit_path, final_summary_path, s2_test_path)
            ],
        )

    def _build_split_block(
        self,
        split: str,
        observations: int,
        budgets: list[float],
        downlink: list[DownlinkStrategyRow],
        random_summary: list[RandomSummaryRow],
        upper_bound: list[FractionalBoundRow],
        roi_boot: list[BootstrapCIRow],
    ) -> ComparisonSplitBlock:
        by_id: dict[str, dict[float, float]] = {}
        for row in downlink:
            sid = _LABEL_TO_ID.get(row.strategy)
            if sid is None:
                continue
            by_id.setdefault(sid, {})[row.budget_fraction] = row.percent_of_all_gt_clear

        rnd_means = {r.budget_fraction: r.random_mean_percent for r in random_summary}
        rnd_stds = {r.budget_fraction: r.random_std_percent for r in random_summary}
        ub_pcts = {r.budget_fraction: r.fractional_upper_bound_percent for r in upper_bound}

        series: list[ComparisonStrategySeries] = []
        for sid, label, cat in _STRATEGY_ORDER:
            if sid == "random":
                series.append(
                    ComparisonStrategySeries(
                        strategy_id=sid,
                        label=label,
                        category=cat,
                        values=[rnd_means.get(b) for b in budgets],
                        std=[rnd_stds.get(b) for b in budgets],
                    )
                )
            else:
                vals = by_id.get(sid, {})
                series.append(
                    ComparisonStrategySeries(
                        strategy_id=sid,
                        label=label,
                        category=cat,
                        values=[vals.get(b) for b in budgets],
                    )
                )
        series.append(
            ComparisonStrategySeries(
                strategy_id="fractional_upper_bound",
                label="Fractional Upper Bound",
                category="theoretical_bound",
                values=[ub_pcts.get(b) for b in budgets],
            )
        )
        return ComparisonSplitBlock(
            split=split,  # type: ignore[arg-type]
            observations=observations,
            budgets=budgets,
            strategies=series,
            unet_vs_s2cloudless_roi_bootstrap=roi_boot,
        )

    def get_comparison(self) -> ComparisonResponse:
        val = self.get_validation_results()
        test = self.get_test_results()
        budgets = sorted(set(val.budgets) & set(test.budgets)) or val.budgets
        return ComparisonResponse(
            budgets=budgets,
            validation=self._build_split_block(
                "validation",
                val.observations,
                budgets,
                val.downlink,
                val.random_summary,
                val.fractional_upper_bound,
                val.bootstrap.get("roi_cluster", []),
            ),
            test=self._build_split_block(
                "test",
                test.observations,
                budgets,
                test.downlink,
                test.random_summary,
                test.fractional_upper_bound,
                test.bootstrap.get("roi_cluster", []),
            ),
        )
