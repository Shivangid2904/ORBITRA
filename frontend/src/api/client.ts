import type { ApiErrorPayload } from '../types/api'

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? ''
const API_BASE = RAW_BASE.replace(/\/+$/, '')

export class ApiError extends Error {
  status: number
  code?: string

  constructor(message: string, status: number, code?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

function buildUrl(path: string, query?: Record<string, string | number | boolean | undefined | null>): string {
  const normalized = path.startsWith('/') ? path : `/${path}`
  const base = `${API_BASE}${normalized}`
  if (!query) return base

  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== '') {
      params.set(key, String(value))
    }
  }
  const qs = params.toString()
  return qs ? `${base}?${qs}` : base
}

async function parseError(response: Response): Promise<ApiError> {
  try {
    const data = (await response.json()) as Partial<ApiErrorPayload>
    return new ApiError(
      data.detail || `Request failed with status ${response.status}`,
      response.status,
      data.code,
    )
  } catch {
    return new ApiError(`Request failed with status ${response.status}`, response.status)
  }
}

export async function apiGet<T>(
  path: string,
  options?: {
    query?: Record<string, string | number | boolean | undefined | null>
    signal?: AbortSignal
  },
): Promise<T> {
  const response = await fetch(buildUrl(path, options?.query), {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: options?.signal,
  })
  if (!response.ok) {
    throw await parseError(response)
  }
  return (await response.json()) as T
}

export async function apiPost<TResponse, TBody>(
  path: string,
  body: TBody,
  options?: { signal?: AbortSignal },
): Promise<TResponse> {
  const response = await fetch(buildUrl(path), {
    method: 'POST',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
    signal: options?.signal,
  })
  if (!response.ok) {
    throw await parseError(response)
  }
  return (await response.json()) as TResponse
}
