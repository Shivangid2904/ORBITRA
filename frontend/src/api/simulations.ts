import { apiGet, apiPost } from './client'
import type {
  SimulationRequest,
  SimulationResponse,
  StrategyCatalogResponse,
} from '../types/api'

export function fetchStrategies(signal?: AbortSignal): Promise<StrategyCatalogResponse> {
  return apiGet<StrategyCatalogResponse>('/api/strategies', { signal })
}

export function runSimulation(
  payload: SimulationRequest,
  signal?: AbortSignal,
): Promise<SimulationResponse> {
  return apiPost<SimulationResponse, SimulationRequest>('/api/simulations', payload, { signal })
}
