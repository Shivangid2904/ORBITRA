"""Paired observation-level and ROI-cluster bootstrap evaluation (ORBITRA Phase 3).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [160]: Validation paired observation-level bootstrap (1,000 resamples, seed 42).
- Cell [162]: Validation paired ROI-cluster bootstrap (184 ROIs, 1,000 resamples, seed 42).
- Cell [179]: Held-out test paired ROI-cluster bootstrap (280 ROIs, 1,000 resamples, seed 42).

Preserves the statistical distinction between observation-level and ROI-cluster
resampling:
- Observation-level bootstrap treats individual observations as independent
  (used on validation only).
- ROI-cluster bootstrap resamples geographic ROI clusters with replacement and
  keeps every observation belonging to each selected ROI together, re-running
  greedy downlink selection in every resample.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_BUDGETS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 42


def _greedy_delivered_percent(
    df: pd.DataFrame,
    prediction_col: str,
    budget_fraction: float,
    *,
    payload_col: str = "payload_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    tie_cols: Sequence[str] = ("sample_id",),
) -> tuple[int, int, float]:
    """Run greedy selection and return ``(selected_count, delivered_px, delivered_pct)``."""
    total_bytes = int(df[payload_col].sum())
    total_gt = int(df[gt_clear_col].sum())
    budget_bytes = int(total_bytes * float(budget_fraction))

    ranked = df.assign(_score=df[prediction_col] / df[payload_col]).sort_values(
        by=["_score", *tie_cols],
        ascending=[False, *([True] * len(tie_cols))],
        kind="mergesort",
    )

    remaining = budget_bytes
    delivered = 0
    selected = 0
    for row in ranked.to_dict("records"):
        size = int(row[payload_col])
        if size <= remaining:
            remaining -= size
            delivered += int(row[gt_clear_col])
            selected += 1

    pct = (100.0 * delivered / total_gt) if total_gt else float("nan")
    return selected, delivered, pct


def paired_observation_bootstrap(
    df: pd.DataFrame,
    *,
    pred_col_a: str,
    pred_col_b: str,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    payload_col: str = "payload_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired observation-level bootstrap comparing ``pred_col_a`` minus ``pred_col_b``.

    Matches Cell [160]: draws ``n`` observations with replacement using
    ``np.random.default_rng(seed).integers(0, n, size=n)`` and breaks score ties
    by ``(sample_id, _boot_row)``.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    records: list[dict] = []

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        sample = df.iloc[idx].copy().reset_index(drop=True)
        sample["_boot_row"] = np.arange(n)

        for budget in budgets:
            cnt_a, del_a, pct_a = _greedy_delivered_percent(
                sample, pred_col_a, budget,
                payload_col=payload_col, gt_clear_col=gt_clear_col,
                tie_cols=(id_col, "_boot_row"),
            )
            cnt_b, del_b, pct_b = _greedy_delivered_percent(
                sample, pred_col_b, budget,
                payload_col=payload_col, gt_clear_col=gt_clear_col,
                tie_cols=(id_col, "_boot_row"),
            )
            records.append({
                "bootstrap_iteration": b + 1,
                "budget_fraction": float(budget),
                "a_percent": pct_a,
                "b_percent": pct_b,
                "difference_clear_pixels": del_a - del_b,
                "difference_percentage_points": pct_a - pct_b,
                "a_selected_observations": cnt_a,
                "b_selected_observations": cnt_b,
            })

    boot_df = pd.DataFrame(records)
    summary_rows = []
    for budget in budgets:
        sub = boot_df[np.isclose(boot_df["budget_fraction"], float(budget))]
        diffs = sub["difference_percentage_points"].dropna().to_numpy()
        summary_rows.append({
            "budget_fraction": float(budget),
            "mean_difference_percentage_points": float(np.mean(diffs)),
            "ci95_difference_lower": float(np.percentile(diffs, 2.5)),
            "ci95_difference_upper": float(np.percentile(diffs, 97.5)),
            "bootstrap_probability_a_better": float(np.mean(diffs > 0)),
            "bootstrap_resamples": int(len(diffs)),
            "bootstrap_unit": "observation",
        })
    return boot_df, pd.DataFrame(summary_rows)


def paired_roi_cluster_bootstrap(
    df: pd.DataFrame,
    *,
    pred_col_a: str,
    pred_col_b: str,
    roi_col: str = "roi_id",
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    payload_col: str = "payload_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired ROI-cluster bootstrap comparing ``pred_col_a`` minus ``pred_col_b``.

    Matches Cells [162] and [179]: draws ``K = n_rois`` ROI clusters with
    replacement using ``np.random.default_rng(seed).choice(roi_ids, size=K, replace=True)``
    and keeps every observation inside each selected ROI.
    """
    if df[roi_col].isna().any():
        raise ValueError(f"missing ROI identifiers in {roi_col!r}")

    rng = np.random.default_rng(seed)
    roi_ids = np.array(sorted(df[roi_col].unique()))
    roi_groups = {roi: df.loc[df[roi_col] == roi].copy() for roi in roi_ids}

    records: list[dict] = []
    for b in range(n_resamples):
        sampled_rois = rng.choice(roi_ids, size=len(roi_ids), replace=True)
        pieces = []
        for draw_id, roi in enumerate(sampled_rois):
            part = roi_groups[roi].copy()
            part["_draw_id"] = draw_id
            pieces.append(part)
        boot = pd.concat(pieces, ignore_index=True)

        for budget in budgets:
            _, _, pct_a = _greedy_delivered_percent(
                boot, pred_col_a, budget,
                payload_col=payload_col, gt_clear_col=gt_clear_col,
                tie_cols=(id_col, "_draw_id"),
            )
            _, _, pct_b = _greedy_delivered_percent(
                boot, pred_col_b, budget,
                payload_col=payload_col, gt_clear_col=gt_clear_col,
                tie_cols=(id_col, "_draw_id"),
            )
            records.append({
                "resample": b,
                "budget_fraction": float(budget),
                "a_percent": pct_a,
                "b_percent": pct_b,
                "difference_percentage_points": pct_a - pct_b,
            })

    boot_df = pd.DataFrame(records)
    summary_rows = []
    for budget in budgets:
        sub = boot_df[np.isclose(boot_df["budget_fraction"], float(budget))]
        diffs = sub["difference_percentage_points"].dropna().to_numpy()
        summary_rows.append({
            "budget_fraction": float(budget),
            "mean_difference_pp": float(np.mean(diffs)),
            "ci_2_5_pp": float(np.percentile(diffs, 2.5)),
            "ci_97_5_pp": float(np.percentile(diffs, 97.5)),
            "probability_a_better": float(np.mean(diffs > 0)),
            "resamples": int(len(diffs)),
            "roi_clusters": int(len(roi_ids)),
            "bootstrap_unit": "ROI cluster",
        })
    return boot_df, pd.DataFrame(summary_rows)
