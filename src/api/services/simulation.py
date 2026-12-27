"""Live downlink simulation service wrapping ``src.triage.simulator``."""

from __future__ import annotations

import time

from src.api.schemas.simulation import (
    SimulationEvaluation,
    SimulationRandomSummary,
    SimulationRequest,
    SimulationResponse,
    SimulationStrategyResult,
    SimulationUpperBound,
)
from src.api.services.catalog import ObservationCatalog
from src.api.services.strategies import STRATEGY_BY_ID
from src.triage.ranking import (
    all_clear_scores,
    compute_score,
    fifo_select,
    greedy_select,
    oracle_greedy_scores,
    random_select,
)
from src.triage.simulator import run_downlink_simulation

_PRED_COL_MAP = {
    "brightness": ("Brightness", "brightness_clear_pixels"),
    "s2cloudless": ("s2cloudless", "s2cloudless_clear_pixels"),
    "unet_fp32": ("U-Net FP32", "unet_clear_pixels"),
}
_LABEL_TO_ID = {
    "FIFO": "fifo",
    "Random": "random",
    "Brightness": "brightness",
    "s2cloudless": "s2cloudless",
    "U-Net FP32": "unet_fp32",
    "All-Clear": "all_clear",
    "Oracle Greedy": "oracle_greedy",
}


class SimulationService:
    """Executes deterministic downlink simulations using the frozen research simulator."""

    def __init__(self, catalog: ObservationCatalog) -> None:
        self.catalog = catalog

    def run(self, req: SimulationRequest) -> SimulationResponse:
        t0 = time.perf_counter()
        df = self.catalog.get_table(req.split)
        total_bytes = int(df["payload_size_bytes"].sum())
        total_gt = int(df["gt_clear_pixels"].sum())

        seeds: tuple[int, ...]
        if req.random_seed is not None:
            seeds = (int(req.random_seed),)
        else:
            seeds = tuple(range(int(req.random_seeds)))

        requested_set = set(req.strategies)
        pred_cols = {
            label: col
            for sid, (label, col) in _PRED_COL_MAP.items()
            if sid in requested_set
        }

        sim_df, rnd_df, ub_df = run_downlink_simulation(
            df,
            predicted_clear_cols=pred_cols,
            budgets=req.budgets,
            random_seeds=seeds if "random" in requested_set else (),
            payload_col="payload_size_bytes",
            valid_col="valid_pixels",
            gt_clear_col="gt_clear_pixels",
            fifo_col="fifo_rank",
            id_col="sample_id",
            all_clear_label="All-Clear",
            oracle_label="Oracle Greedy",
        )

        # Optionally compute ordered selected_sample_ids using the exact ranking helpers
        selection_map: dict[tuple[str, float, int | None], list[str]] = {}
        if req.include_selection:
            scored = df.copy()
            for sid, (_, col) in _PRED_COL_MAP.items():
                if sid in requested_set:
                    scored[f"_s_{sid}"] = compute_score(scored[col], scored["payload_size_bytes"])
            if "all_clear" in requested_set:
                scored["_s_all_clear"] = all_clear_scores(scored)
            if "oracle_greedy" in requested_set:
                scored["_s_oracle_greedy"] = oracle_greedy_scores(scored)

            for b in req.budgets:
                budget_bytes = int(total_bytes * float(b))
                if "fifo" in requested_set:
                    selection_map[("fifo", float(b), None)] = fifo_select(
                        scored, budget_bytes
                    )["selected_sample_ids"]
                for sid in ("brightness", "s2cloudless", "unet_fp32", "all_clear", "oracle_greedy"):
                    if sid in requested_set:
                        selection_map[(sid, float(b), None)] = greedy_select(
                            scored, f"_s_{sid}", budget_bytes
                        )["selected_sample_ids"]
                if "random" in requested_set:
                    for seed in seeds:
                        selection_map[("random", float(b), int(seed))] = random_select(
                            scored, budget_bytes, int(seed)
                        )["selected_sample_ids"]

        results: list[SimulationStrategyResult] = []
        for r in sim_df.to_dict(orient="records"):
            sid = _LABEL_TO_ID[str(r["strategy"])]
            if sid not in requested_set:
                continue
            info = STRATEGY_BY_ID[sid]
            bf = float(r["budget_fraction"])
            results.append(
                SimulationStrategyResult(
                    strategy_id=sid,
                    strategy=str(r["strategy"]),
                    category=info.category,
                    uses_ground_truth_for_selection=info.uses_ground_truth,
                    budget_fraction=bf,
                    budget_bytes=int(r["budget_bytes"]),
                    selected_observations=int(r["selected_observations"]),
                    bytes_used=int(r["bytes_used"]),
                    bytes_utilisation=float(r["bytes_utilisation"]),
                    selected_sample_ids=selection_map.get((sid, bf, None)),
                    evaluation=SimulationEvaluation(
                        gt_clear_pixels_delivered=int(r["gt_clear_pixels_delivered"]),
                        percent_of_all_gt_clear=float(r["percent_of_all_gt_clear"]),
                        clear_pixels_per_mb=float(r["clear_pixels_per_mb"]),
                        fractional_upper_bound_clear_pixels=float(
                            r["fractional_upper_bound_clear_pixels"]
                        ),
                        gap_to_upper_bound_pixels=float(r["gap_to_upper_bound_pixels"]),
                        gap_to_upper_bound_percent=float(r["gap_to_upper_bound_percent"]),
                    ),
                )
            )

        random_summary: list[SimulationRandomSummary] = []
        if "random" in requested_set and len(rnd_df):
            for b in req.budgets:
                sub = rnd_df[rnd_df["budget_fraction"].astype(float).sub(float(b)).abs() < 1e-9]
                if len(sub):
                    std_px = float(sub["gt_clear_pixels_delivered"].std(ddof=1)) if len(sub) > 1 else 0.0
                    std_pct = float(sub["percent_of_all_gt_clear"].std(ddof=1)) if len(sub) > 1 else 0.0
                    random_summary.append(
                        SimulationRandomSummary(
                            budget_fraction=float(b),
                            seeds=int(len(sub)),
                            mean_selected_observations=float(sub["selected_observations"].mean()),
                            mean_bytes_used=float(sub["bytes_used"].mean()),
                            mean_gt_clear_pixels_delivered=float(sub["gt_clear_pixels_delivered"].mean()),
                            std_gt_clear_pixels_delivered=std_px,
                            mean_percent_of_all_gt_clear=float(sub["percent_of_all_gt_clear"].mean()),
                            std_percent_of_all_gt_clear=std_pct,
                        )
                    )
            if req.random_seed is not None:
                for r in rnd_df.to_dict(orient="records"):
                    bf = float(r["budget_fraction"])
                    s = int(r["random_seed"])
                    results.append(
                        SimulationStrategyResult(
                            strategy_id="random",
                            strategy="Random",
                            category="scheduling",
                            uses_ground_truth_for_selection=False,
                            budget_fraction=bf,
                            budget_bytes=int(r["budget_bytes"]),
                            selected_observations=int(r["selected_observations"]),
                            bytes_used=int(r["bytes_used"]),
                            bytes_utilisation=float(r["bytes_utilisation"]),
                            random_seed=s,
                            selected_sample_ids=selection_map.get(("random", bf, s)),
                            evaluation=SimulationEvaluation(
                                gt_clear_pixels_delivered=int(r["gt_clear_pixels_delivered"]),
                                percent_of_all_gt_clear=float(r["percent_of_all_gt_clear"]),
                                clear_pixels_per_mb=float(r["clear_pixels_per_mb"]),
                                fractional_upper_bound_clear_pixels=float(
                                    r["fractional_upper_bound_clear_pixels"]
                                ),
                                gap_to_upper_bound_pixels=float(r["gap_to_upper_bound_pixels"]),
                                gap_to_upper_bound_percent=float(r["gap_to_upper_bound_percent"]),
                            ),
                        )
                    )

        upper_bounds = [
            SimulationUpperBound(
                budget_fraction=float(r["budget_fraction"]),
                budget_bytes=int(r["budget_bytes"]),
                fractional_upper_bound_clear_pixels=float(r["fractional_upper_bound_clear_pixels"]),
                fractional_upper_bound_percent=float(r["fractional_upper_bound_percent"]),
            )
            for r in ub_df.to_dict(orient="records")
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SimulationResponse(
            split=req.split,
            observations=int(len(df)),
            total_payload_bytes=total_bytes,
            elapsed_ms=round(elapsed_ms, 2),
            ranking_rule="predicted_clear_pixels / original_payload_bytes (skip if doesn't fit; tie-break sample_id)",
            results=results,
            random_summary=random_summary,
            upper_bound=upper_bounds,
        )
