export type SplitName = 'validation' | 'test'

export type ExecutableStrategyId =
  | 'fifo'
  | 'random'
  | 'brightness'
  | 's2cloudless'
  | 'unet_fp32'
  | 'all_clear'
  | 'oracle_greedy'

export type StrategyCategory =
  | 'scheduling'
  | 'predictive'
  | 'research_reference'
  | 'theoretical_bound'

export interface ApiErrorPayload {
  detail: string
  code?: string
}

export interface CatalogHealth {
  loaded: boolean
  validation: number
  test: number
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | string
  version: string
  catalog: CatalogHealth
}

export interface PredictionSummary {
  brightness_clear_pixels: number | null
  s2cloudless_clear_pixels: number | null
  unet_clear_pixels: number | null
}

export interface PredictionDetail extends PredictionSummary {
  brightness_predicted_clear_fraction: number | null
  brightness_predicted_clear_per_byte: number | null
  s2cloudless_predicted_clear_fraction: number | null
  s2cloudless_predicted_clear_per_byte: number | null
  s2cloudless_inference_seconds: number | null
  s2cloudless_tiles_processed: number | null
  s2cloudless_threshold: number | null
  unet_predicted_clear_fraction: number | null
  unet_predicted_clear_per_byte: number | null
  unet_inference_seconds: number | null
  unet_tiles_processed: number | null
}

export interface ObservationListItem {
  sample_id: string
  split: SplitName
  fifo_rank: number
  acquisition_datetime: string | null
  roi_id: string | null
  height: number | null
  width: number | null
  payload_size_bytes: number
  valid_pixels: number
  predictions: PredictionSummary
}

export interface ObservationPage {
  items: ObservationListItem[]
  total: number
  page: number
  page_size: number
  split: SplitName
}

export interface ObservationDetail {
  sample_id: string
  split: SplitName
  fifo_rank: number
  acquisition_datetime: string | null
  roi_id: string | null
  height: number | null
  width: number | null
  payload_size_bytes: number
  valid_pixels: number
  source_archive: string | null
  source_offset: number | null
  source_split: string | null
  radio_add_offset: number | null
  predictions: PredictionDetail
}

export type ObservationSortField =
  | 'fifo_rank'
  | 'sample_id'
  | 'acquisition_datetime'
  | 'payload_size_bytes'
  | 'valid_pixels'
  | 'roi_id'
  | 'brightness_clear_pixels'
  | 's2cloudless_clear_pixels'
  | 'unet_clear_pixels'

export interface DownlinkStrategyRow {
  strategy: string
  budget_fraction: number
  budget_bytes: number | null
  selected_observations: number | null
  bytes_used: number | null
  bytes_utilisation: number | null
  gt_clear_pixels_delivered: number | null
  percent_of_all_gt_clear: number
  clear_pixels_per_mb: number | null
  fractional_upper_bound_clear_pixels: number | null
  gap_to_upper_bound_pixels: number | null
  gap_to_upper_bound_percent: number | null
  selected_observations_std: number | null
  gt_clear_pixels_delivered_std: number | null
  percent_of_all_gt_clear_std: number | null
}

export interface RandomSummaryRow {
  budget_fraction: number
  random_mean_clear_pixels: number
  random_std_clear_pixels: number
  random_mean_percent: number
  random_std_percent: number
  random_mean_images: number
  seeds: number
}

export interface FractionalBoundRow {
  budget_fraction: number
  budget_bytes: number | null
  fractional_upper_bound_clear_pixels: number
  fractional_upper_bound_percent: number
}

export interface BootstrapCIRow {
  budget_fraction: number
  mean_difference_pp: number
  ci_95_lower_pp: number
  ci_95_upper_pp: number
  probability_unet_better: number | null
  resamples: number
  bootstrap_unit: string
  roi_clusters: number | null
}

export interface ValidationResultsResponse {
  source: 'archived'
  split: 'validation'
  observations: number
  total_payload_bytes: number
  total_valid_pixels: number
  total_gt_clear_pixels: number
  budgets: number[]
  downlink: DownlinkStrategyRow[]
  random_summary: RandomSummaryRow[]
  fractional_upper_bound: FractionalBoundRow[]
  segmentation: Record<string, unknown>
  bootstrap: {
    paired_observation?: BootstrapCIRow[]
    roi_cluster?: BootstrapCIRow[]
    [key: string]: BootstrapCIRow[] | undefined
  }
  report_files: string[]
}

export interface TestResultsResponse {
  source: 'archived'
  split: 'test'
  split_label: 'held_out_test'
  observations: number
  unique_rois: number
  total_payload_bytes: number
  total_valid_pixels: number
  total_gt_clear_pixels: number
  budgets: number[]
  downlink: DownlinkStrategyRow[]
  random_summary: RandomSummaryRow[]
  fractional_upper_bound: FractionalBoundRow[]
  bootstrap: {
    roi_cluster?: BootstrapCIRow[]
    [key: string]: BootstrapCIRow[] | undefined
  }
  stage2_crop_segmentation: Record<string, unknown>
  pixel_metrics_limitation: string
  report_files: string[]
}

export interface ComparisonStrategySeries {
  strategy_id: string
  label: string
  category: string
  values: Array<number | null>
  std?: Array<number | null> | null
}

export interface ComparisonSplitBlock {
  split: SplitName
  observations: number
  budgets: number[]
  strategies: ComparisonStrategySeries[]
  unet_vs_s2cloudless_roi_bootstrap: BootstrapCIRow[]
}

export interface ComparisonResponse {
  source: 'archived'
  metric: 'percent_of_all_gt_clear'
  budgets: number[]
  validation: ComparisonSplitBlock
  test: ComparisonSplitBlock
}

export interface StrategyInfo {
  id: string
  display_name: string
  description: string
  category: StrategyCategory
  executable_in_simulator: boolean
  requires_predictions: boolean
  uses_ground_truth: boolean
  deployable: boolean
  scoring_formula: string
  default_seeds: number | null
}

export interface StrategyCatalogResponse {
  items: StrategyInfo[]
  total: number
}

export interface SimulationRequest {
  split: SplitName
  strategies: ExecutableStrategyId[]
  budgets: number[]
  random_seeds?: number
  random_seed?: number | null
  include_selection?: boolean
}

export interface SimulationEvaluation {
  evaluation_only: true
  gt_clear_pixels_delivered: number
  percent_of_all_gt_clear: number
  clear_pixels_per_mb: number
  fractional_upper_bound_clear_pixels: number
  gap_to_upper_bound_pixels: number
  gap_to_upper_bound_percent: number
}

export interface SimulationStrategyResult {
  strategy_id: string
  strategy: string
  category: string
  uses_ground_truth_for_selection: boolean
  budget_fraction: number
  budget_bytes: number
  selected_observations: number
  bytes_used: number
  bytes_utilisation: number
  random_seed: number | null
  selected_sample_ids: string[] | null
  evaluation: SimulationEvaluation
}

export interface SimulationRandomSummary {
  budget_fraction: number
  seeds: number
  mean_selected_observations: number
  mean_bytes_used: number
  mean_gt_clear_pixels_delivered: number
  std_gt_clear_pixels_delivered: number
  mean_percent_of_all_gt_clear: number
  std_percent_of_all_gt_clear: number
}

export interface SimulationUpperBound {
  budget_fraction: number
  budget_bytes: number
  fractional_upper_bound_clear_pixels: number
  fractional_upper_bound_percent: number
}

export interface SimulationResponse {
  source: 'live'
  split: SplitName
  observations: number
  total_payload_bytes: number
  elapsed_ms: number
  ranking_rule: string
  results: SimulationStrategyResult[]
  random_summary: SimulationRandomSummary[]
  upper_bound: SimulationUpperBound[]
}

export interface ExperimentSummary {
  id: string
  title: string
  stage: string
  split: string
  status: string
  kind: string
  report_files: string[]
}

export interface ExperimentListResponse {
  items: ExperimentSummary[]
  total: number
}

export interface ExperimentDetail extends ExperimentSummary {
  dataset: string
  description: string
  budgets: number[] | null
  random_seeds: number | null
  config_summary: Record<string, unknown>
  metrics_summary: Record<string, unknown>
  notes: string | null
}

export interface ModelStatusItem {
  id: string
  name: string
  architecture: string | null
  precision: string | null
  status: string
  deployable: boolean
  available: boolean
  loaded: boolean
  artifact_path: string | null
  size_mb: number | null
  opset_version: number | null
  input_shape: unknown[] | null
  output_shape: unknown[] | null
  parameters: number | null
  checkpoint_epoch: number | null
  sha256: string | null
  performance_by_split: Record<string, unknown>
  notes: string | null
}

export interface ModelsStatusResponse {
  items: ModelStatusItem[]
  total: number
}
