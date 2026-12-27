import { apiGet } from './client'
import type {
  ObservationDetail,
  ObservationPage,
  ObservationSortField,
  SplitName,
} from '../types/api'

export interface ListObservationsParams {
  split: SplitName
  roi_id?: string
  sort_by?: ObservationSortField
  order?: 'asc' | 'desc'
  page?: number
  page_size?: number
}

export function fetchObservations(
  params: ListObservationsParams,
  signal?: AbortSignal,
): Promise<ObservationPage> {
  return apiGet<ObservationPage>('/api/observations', {
    query: {
      split: params.split,
      roi_id: params.roi_id,
      sort_by: params.sort_by,
      order: params.order,
      page: params.page,
      page_size: params.page_size,
    },
    signal,
  })
}

export function fetchObservationDetail(
  observationId: string,
  split: SplitName,
  signal?: AbortSignal,
): Promise<ObservationDetail> {
  return apiGet<ObservationDetail>(`/api/observations/${encodeURIComponent(observationId)}`, {
    query: { split },
    signal,
  })
}
