import { apiGet } from './client'
import type {
  ExperimentDetail,
  ExperimentListResponse,
  ModelsStatusResponse,
} from '../types/api'

export function fetchExperiments(signal?: AbortSignal): Promise<ExperimentListResponse> {
  return apiGet<ExperimentListResponse>('/api/experiments', { signal })
}

export function fetchExperimentDetail(
  experimentId: string,
  signal?: AbortSignal,
): Promise<ExperimentDetail> {
  return apiGet<ExperimentDetail>(`/api/experiments/${encodeURIComponent(experimentId)}`, {
    signal,
  })
}

export function fetchModelsStatus(signal?: AbortSignal): Promise<ModelsStatusResponse> {
  return apiGet<ModelsStatusResponse>('/api/models/status', { signal })
}
