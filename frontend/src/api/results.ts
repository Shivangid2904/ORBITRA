import { apiGet } from './client'
import type {
  ComparisonResponse,
  HealthResponse,
  TestResultsResponse,
  ValidationResultsResponse,
} from '../types/api'

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiGet<HealthResponse>('/api/health', { signal })
}

export function fetchValidationResults(signal?: AbortSignal): Promise<ValidationResultsResponse> {
  return apiGet<ValidationResultsResponse>('/api/results/validation', { signal })
}

export function fetchTestResults(signal?: AbortSignal): Promise<TestResultsResponse> {
  return apiGet<TestResultsResponse>('/api/results/test', { signal })
}

export function fetchComparisonResults(signal?: AbortSignal): Promise<ComparisonResponse> {
  return apiGet<ComparisonResponse>('/api/results/comparison', { signal })
}
