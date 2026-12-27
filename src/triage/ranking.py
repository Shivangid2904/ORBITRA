"""Observation ranking and greedy downlink selection (ORBITRA Milestone 1).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb``:
- Cell [159]: ``select_observations``, ``rank_by_score``,
  ``fractional_knapsack_upper_bound``, scoring formulas.
- Cell [179]: ``greedy_select``, ``fifo_select``, ``random_select``,
  ``fractional_upper_bound``.

Frozen research rules preserved:
- Predictive score: ``predicted_clear_pixels / original_payload_bytes``.
- All-Clear reference score: ``valid_pixels / original_payload_bytes``
  (NOT ``1 / bytes``).
- Oracle Greedy score: ``ground_truth_clear_pixels / original_payload_bytes``
  (non-deployable greedy heuristic; distinct from the fractional-knapsack
  upper bound).
- Deterministic tie-breaking: stable mergesort, ascending ``sample_id``.
- Greedy skip-if-doesn't-fit selection under an integer byte budget.
- Ground-truth Clear pixels are read **only** for post-selection delivery
  accounting and Oracle / upper-bound methods — never for predictive ranking.
"""

from __future__ import annotations

import pandas as pd


def compute_score(
    useful_pixels: pd.Series,
    payload_bytes: pd.Series,
) -> pd.Series:
    """Compute ``useful_pixels / payload_bytes`` with strict positive-byte validation."""
    bytes_num = pd.to_numeric(payload_bytes, errors="raise")
    useful_num = pd.to_numeric(useful_pixels, errors="raise")
    if (bytes_num <= 0).any():
        raise ValueError("payload_bytes must be strictly positive for all observations")
    if (useful_num < 0).any():
        raise ValueError("useful_pixels must be non-negative for all observations")
    return useful_num / bytes_num


def all_clear_scores(
    df: pd.DataFrame,
    valid_col: str = "valid_pixels",
    payload_col: str = "payload_size_bytes",
) -> pd.Series:
    """All-Clear reference score: ``valid_pixels / original_payload_bytes``."""
    return compute_score(df[valid_col], df[payload_col])


def oracle_greedy_scores(
    df: pd.DataFrame,
    gt_clear_col: str = "gt_clear_pixels",
    payload_col: str = "payload_size_bytes",
) -> pd.Series:
    """Oracle Greedy score: ``ground_truth_clear_pixels / original_payload_bytes``."""
    return compute_score(df[gt_clear_col], df[payload_col])


def rank_by_score(
    data: pd.DataFrame,
    score_column: str,
    tie_col: str = "sample_id",
) -> pd.DataFrame:
    """Sort descending by score, breaking ties deterministically ascending by ID."""
    return data.sort_values(
        by=[score_column, tie_col],
        ascending=[False, True],
        kind="mergesort",
    )


def rank_fifo(
    data: pd.DataFrame,
    fifo_col: str = "fifo_rank",
    tie_col: str = "sample_id",
) -> pd.DataFrame:
    """Sort ascending by FIFO order, breaking ties deterministically ascending by ID."""
    return data.sort_values(
        by=[fifo_col, tie_col],
        ascending=[True, True],
        kind="mergesort",
    )


def rank_random(data: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return a reproducible random permutation matching notebook ``df.sample(frac=1)``."""
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def select_observations(
    ranked_df: pd.DataFrame,
    budget_bytes: int,
    *,
    payload_col: str = "payload_size_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> dict:
    """Greedy whole-observation selection with skip-if-doesn't-fit behaviour.

    Iterates in ``ranked_df`` order. If an observation fits in the remaining
    budget it is selected; otherwise it is skipped and evaluation continues.
    """
    if budget_bytes < 0:
        raise ValueError(f"budget_bytes must be non-negative, got {budget_bytes}")

    selected_ids: list[str] = []
    bytes_used = 0
    clear_delivered = 0

    for row in ranked_df.to_dict("records"):
        payload = int(row[payload_col])
        if payload <= 0:
            raise ValueError(f"non-positive payload ({payload}) for {row[id_col]}")
        if bytes_used + payload <= budget_bytes:
            selected_ids.append(row[id_col])
            bytes_used += payload
            clear_delivered += int(row[gt_clear_col])

    return {
        "selected_observations": len(selected_ids),
        "bytes_used": bytes_used,
        "gt_clear_pixels_delivered": clear_delivered,
        "selected_sample_ids": selected_ids,
    }


def greedy_select(
    df: pd.DataFrame,
    score_col: str,
    budget_bytes: int,
    *,
    payload_col: str = "payload_size_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> dict:
    """Rank descending by ``score_col`` (tie-break ascending ``id_col``) and select."""
    ordered = rank_by_score(df, score_col, tie_col=id_col)
    return select_observations(
        ordered,
        budget_bytes,
        payload_col=payload_col,
        gt_clear_col=gt_clear_col,
        id_col=id_col,
    )


def fifo_select(
    df: pd.DataFrame,
    budget_bytes: int,
    *,
    fifo_col: str = "fifo_rank",
    payload_col: str = "payload_size_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> dict:
    """Rank by FIFO order and greedily select under ``budget_bytes``."""
    ordered = rank_fifo(df, fifo_col=fifo_col, tie_col=id_col)
    return select_observations(
        ordered,
        budget_bytes,
        payload_col=payload_col,
        gt_clear_col=gt_clear_col,
        id_col=id_col,
    )


def random_select(
    df: pd.DataFrame,
    budget_bytes: int,
    seed: int,
    *,
    payload_col: str = "payload_size_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> dict:
    """Shuffle reproducibly with ``seed`` and greedily select under ``budget_bytes``."""
    ordered = rank_random(df, seed=seed)
    return select_observations(
        ordered,
        budget_bytes,
        payload_col=payload_col,
        gt_clear_col=gt_clear_col,
        id_col=id_col,
    )


def fractional_knapsack_upper_bound(
    data: pd.DataFrame,
    budget_bytes: int,
    *,
    payload_col: str = "payload_size_bytes",
    gt_clear_col: str = "gt_clear_pixels",
    id_col: str = "sample_id",
) -> float:
    """Theoretical fractional-knapsack upper bound on ground-truth Clear pixels.

    Distinct from Oracle Greedy: allows taking a fractional share of the last
    observation that exhausts ``budget_bytes``.
    """
    if budget_bytes < 0:
        raise ValueError(f"budget_bytes must be non-negative, got {budget_bytes}")

    scored = data.assign(
        _oracle_ratio=oracle_greedy_scores(
            data, gt_clear_col=gt_clear_col, payload_col=payload_col
        )
    )
    ranked = rank_by_score(scored, "_oracle_ratio", tie_col=id_col)

    remaining = float(budget_bytes)
    delivered = 0.0
    for row in ranked.to_dict("records"):
        if remaining <= 0:
            break
        payload = float(row[payload_col])
        clear_pixels = float(row[gt_clear_col])
        fraction = min(1.0, remaining / payload)
        delivered += fraction * clear_pixels
        remaining -= fraction * payload
    return delivered
