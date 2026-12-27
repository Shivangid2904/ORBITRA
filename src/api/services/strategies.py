"""Canonical ORBITRA strategy catalogue service."""

from __future__ import annotations

from src.api.schemas.strategy import StrategyCatalogResponse, StrategyInfo

STRATEGY_CATALOG: tuple[StrategyInfo, ...] = (
    StrategyInfo(
        id="fifo",
        display_name="FIFO",
        description="Selects observations in chronological acquisition order (tie-break: sample_id).",
        category="scheduling",
        executable_in_simulator=True,
        requires_predictions=False,
        uses_ground_truth=False,
        deployable=True,
        scoring_formula="ascending (acquisition_datetime, sample_id)",
    ),
    StrategyInfo(
        id="random",
        display_name="Random",
        description="Uniform random observation ordering averaged across canonical seeds (0..29).",
        category="scheduling",
        executable_in_simulator=True,
        requires_predictions=False,
        uses_ground_truth=False,
        deployable=True,
        scoring_formula="uniform random permutation (df.sample(frac=1, random_state=seed))",
        default_seeds=30,
    ),
    StrategyInfo(
        id="brightness",
        display_name="Brightness",
        description=(
            "Classical RGB (B02/B03/B04) mean-reflectance threshold baseline "
            "(frozen threshold 0.27239999175071716 calibrated on 200 training scenes). "
            "Historical operator: <= on validation, < on held-out test."
        ),
        category="predictive",
        executable_in_simulator=True,
        requires_predictions=True,
        uses_ground_truth=False,
        deployable=True,
        scoring_formula="predicted_clear_pixels / original_payload_bytes",
    ),
    StrategyInfo(
        id="s2cloudless",
        display_name="s2cloudless",
        description=(
            "Sentinel Hub s2cloudless v1.7.3 (threshold 0.4, 10 official bands, "
            "all_bands=False, average_over=1, dilation_size=1). Does not explicitly "
            "predict a cloud-shadow class."
        ),
        category="predictive",
        executable_in_simulator=True,
        requires_predictions=True,
        uses_ground_truth=False,
        deployable=True,
        scoring_formula="predicted_clear_pixels / original_payload_bytes",
    ),
    StrategyInfo(
        id="unet_fp32",
        display_name="U-Net FP32",
        description=(
            "Four-band (B02/B03/B04/B08) U-Net + MobileNetV3-Large FP32 ONNX model "
            "(opset 17, 22.98 MB). Uses predicted Clear (Class 0) pixel counts only."
        ),
        category="predictive",
        executable_in_simulator=True,
        requires_predictions=True,
        uses_ground_truth=False,
        deployable=True,
        scoring_formula="predicted_clear_pixels / original_payload_bytes",
    ),
    StrategyInfo(
        id="all_clear",
        display_name="All-Clear Reference",
        description=(
            "Non-predictive reference treating every valid pixel as useful. "
            "Not a cloud-detection model."
        ),
        category="research_reference",
        executable_in_simulator=True,
        requires_predictions=False,
        uses_ground_truth=False,
        deployable=False,
        scoring_formula="valid_pixels / original_payload_bytes",
    ),
    StrategyInfo(
        id="oracle_greedy",
        display_name="Oracle Greedy",
        description=(
            "Non-deployable research reference ranking observations using ground-truth "
            "Clear pixels per byte. Distinct from the fractional-knapsack upper bound."
        ),
        category="research_reference",
        executable_in_simulator=True,
        requires_predictions=False,
        uses_ground_truth=True,
        deployable=False,
        scoring_formula="ground_truth_clear_pixels / original_payload_bytes",
    ),
    StrategyInfo(
        id="fractional_upper_bound",
        display_name="Fractional Knapsack Upper Bound",
        description=(
            "Mathematical upper bound allowing fractional selection of the final "
            "observation that exhausts the byte budget. Not a deployable or whole-image strategy."
        ),
        category="theoretical_bound",
        executable_in_simulator=False,
        requires_predictions=False,
        uses_ground_truth=True,
        deployable=False,
        scoring_formula="fractional greedy on ground_truth_clear_pixels / original_payload_bytes",
    ),
)

STRATEGY_BY_ID: dict[str, StrategyInfo] = {s.id: s for s in STRATEGY_CATALOG}


def get_strategy_catalog() -> StrategyCatalogResponse:
    """Return the immutable canonical strategy catalogue."""
    return StrategyCatalogResponse(items=list(STRATEGY_CATALOG), total=len(STRATEGY_CATALOG))
