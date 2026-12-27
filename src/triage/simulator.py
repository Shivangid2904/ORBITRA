"""Bandwidth-constrained downlink simulation runner (ORBITRA Milestone 1).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [159] (validation downlink simulation)
- Cell [179] (held-out test downlink simulation)

Historical Brightness comparison discrepancy (outside Milestone 1 scope):
- Validation inference (Cell [153]) used ``brightness_map <= 0.27239999175071716``.
- Held-out test inference (Cell [178]) used ``brightness_map < 0.27239999175071716``.
This simulator consumes precomputed per-observation Clear pixel counts and
never alters those historical predictions.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from .ranking import (
    all_clear_scores,
    compute_score,
    fifo_select,
    fractional_knapsack_upper_bound,
    greedy_select,
    oracle_greedy_scores,
    random_select,
)

DEFAULT_BUDGETS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)
DEFAULT_RANDOM_SEEDS: tuple[int, ...] = tuple(range(30))


def _evaluate_row(
    strategy: str,
    budget_fraction: float,
    budget_bytes: int,
    selected: dict,
    total_gt_clear: int,
    upper_bound: float,
    seed: int | None = None,
) -> dict:
    used = int(selected["bytes_used"])
    delivered = int(selected["gt_clear_pixels_delivered"])
    return {
        "strategy": strategy,
        "budget_fraction": budget_fraction,
        "budget_bytes": budget_bytes,
        "random_seed": seed,
        "selected_observations": int(selected["selected_observations"]),
        "bytes_used": used,
        "bytes_utilisation": (used / budget_bytes if budget_bytes else 0.0),
        "gt_clear_pixels_delivered": delivered,
        "percent_of_all_gt_clear": (
            100.0 * delivered / total_gt_clear if total_gt_clear else 0.0
        ),
        "clear_pixels_per_mb": (
            delivered / (used / 1_000_000.0) if used else 0.0
        ),
        "fractional_upper_bound_clear_pixels": upper_bound,
        "gap_to_upper_bound_pixels": upper_bound - delivered,
        "gap_to_upper_bound_percent": (
            100.0 * (upper_bound - delivered) / upper_bound if upper_bound else 0.0
        ),
    }


def run_downlink_simulation(
    df: pd.DataFrame,
    *,
    predicted_clear_cols: dict[str, str],
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
    payload_col: str = "payload_size_bytes",
    valid_col: str = "valid_pixels",
    gt_clear_col: str = "gt_clear_pixels",
    fifo_col: str = "fifo_rank",
    id_col: str = "sample_id",
    all_clear_label: str = "All-Clear",
    oracle_label: str = "Oracle Greedy",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all deterministic strategies, Random seeds, and fractional upper bound.

    Parameters
    ----------
    df:
        One row per observation with unique ``id_col``, strictly positive
        ``payload_col``, non-negative ``valid_col`` and ``gt_clear_col``,
        ``fifo_col``, and each predictor column in ``predicted_clear_cols``.
    predicted_clear_cols:
        Mapping of strategy label -> column name containing predicted Clear
        pixel counts (e.g. ``{"Brightness": ..., "s2cloudless": ..., "U-Net": ...}``).

    Returns
    -------
    ``(simulation_df, random_seed_df, upper_bound_df)``
    """
    if df[id_col].duplicated().any():
        raise ValueError(f"duplicate identifiers found in {id_col!r}")
    if (df[payload_col] <= 0).any():
        raise ValueError(f"{payload_col!r} must be strictly positive")
    if (df[valid_col] < 0).any() or (df[gt_clear_col] < 0).any():
        raise ValueError("pixel counts must be non-negative")
    if (df[gt_clear_col] > df[valid_col]).any():
        raise ValueError(f"{gt_clear_col!r} exceeds {valid_col!r}")

    total_bytes = int(df[payload_col].sum())
    total_gt_clear = int(df[gt_clear_col].sum())

    scored = df.copy()
    score_cols: dict[str, str] = {}
    for strategy_name, pred_col in predicted_clear_cols.items():
        if (scored[pred_col] < 0).any() or (scored[pred_col] > scored[valid_col]).any():
            raise ValueError(f"predicted Clear counts in {pred_col!r} out of [0, valid_pixels]")
        sc = f"_score_{strategy_name}"
        scored[sc] = compute_score(scored[pred_col], scored[payload_col])
        score_cols[strategy_name] = sc

    oracle_col = "_score__oracle_greedy"
    all_clear_col = "_score__all_clear"
    scored[oracle_col] = oracle_greedy_scores(
        scored, gt_clear_col=gt_clear_col, payload_col=payload_col
    )
    scored[all_clear_col] = all_clear_scores(
        scored, valid_col=valid_col, payload_col=payload_col
    )

    sim_rows: list[dict] = []
    random_rows: list[dict] = []
    upper_rows: list[dict] = []

    for budget_fraction in budgets:
        budget_bytes = int(total_bytes * float(budget_fraction))
        upper = fractional_knapsack_upper_bound(
            scored,
            budget_bytes,
            payload_col=payload_col,
            gt_clear_col=gt_clear_col,
            id_col=id_col,
        )
        upper_rows.append({
            "budget_fraction": float(budget_fraction),
            "budget_bytes": budget_bytes,
            "fractional_upper_bound_clear_pixels": upper,
            "fractional_upper_bound_percent": (
                100.0 * upper / total_gt_clear if total_gt_clear else 0.0
            ),
        })

        # FIFO
        fifo_sel = fifo_select(
            scored,
            budget_bytes,
            fifo_col=fifo_col,
            payload_col=payload_col,
            gt_clear_col=gt_clear_col,
            id_col=id_col,
        )
        sim_rows.append(
            _evaluate_row("FIFO", float(budget_fraction), budget_bytes, fifo_sel, total_gt_clear, upper)
        )

        # Predictive strategies
        for strategy_name, sc in score_cols.items():
            sel = greedy_select(
                scored,
                sc,
                budget_bytes,
                payload_col=payload_col,
                gt_clear_col=gt_clear_col,
                id_col=id_col,
            )
            sim_rows.append(
                _evaluate_row(strategy_name, float(budget_fraction), budget_bytes, sel, total_gt_clear, upper)
            )

        # Oracle Greedy (separate from fractional upper bound)
        oracle_sel = greedy_select(
            scored,
            oracle_col,
            budget_bytes,
            payload_col=payload_col,
            gt_clear_col=gt_clear_col,
            id_col=id_col,
        )
        sim_rows.append(
            _evaluate_row(oracle_label, float(budget_fraction), budget_bytes, oracle_sel, total_gt_clear, upper)
        )

        # All-Clear reference (valid_pixels / original_payload_bytes)
        all_clear_sel = greedy_select(
            scored,
            all_clear_col,
            budget_bytes,
            payload_col=payload_col,
            gt_clear_col=gt_clear_col,
            id_col=id_col,
        )
        sim_rows.append(
            _evaluate_row(all_clear_label, float(budget_fraction), budget_bytes, all_clear_sel, total_gt_clear, upper)
        )

        # Random seeds
        for seed in random_seeds:
            rsel = random_select(
                scored,
                budget_bytes,
                int(seed),
                payload_col=payload_col,
                gt_clear_col=gt_clear_col,
                id_col=id_col,
            )
            random_rows.append(
                _evaluate_row("Random", float(budget_fraction), budget_bytes, rsel, total_gt_clear, upper, seed=int(seed))
            )

    return (
        pd.DataFrame(sim_rows),
        pd.DataFrame(random_rows),
        pd.DataFrame(upper_rows),
    )
