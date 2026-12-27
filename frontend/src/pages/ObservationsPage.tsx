import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, ShieldCheck, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { fetchObservationDetail, fetchObservations } from '../api/observations'
import { Badge } from '../components/common/Badge'
import { EmptyState, ErrorState, LoadingState } from '../components/common/StateViews'
import { useAsync } from '../hooks/useAsync'
import type { ObservationDetail, ObservationSortField, SplitName } from '../types/api'
import { formatBytes, formatDateTime, formatMegapixels, formatNumber } from '../utils/format'

const SORT_OPTIONS: Array<{ value: ObservationSortField; label: string }> = [
  { value: 'fifo_rank', label: 'FIFO Rank' },
  { value: 'acquisition_datetime', label: 'Acquisition Time' },
  { value: 'payload_size_bytes', label: 'Payload Size' },
  { value: 'valid_pixels', label: 'Valid Pixels' },
  { value: 'unet_clear_pixels', label: 'U-Net Pred. Clear' },
  { value: 's2cloudless_clear_pixels', label: 's2cloudless Pred. Clear' },
  { value: 'brightness_clear_pixels', label: 'Brightness Pred. Clear' },
  { value: 'roi_id', label: 'ROI ID' },
  { value: 'sample_id', label: 'Sample ID' },
]

export function ObservationsPage() {
  const [split, setSplit] = useState<SplitName>('validation')
  const [roiInput, setRoiInput] = useState('')
  const [appliedRoi, setAppliedRoi] = useState('')
  const [sortBy, setSortBy] = useState<ObservationSortField>('fifo_rank')
  const [order, setOrder] = useState<'asc' | 'desc'>('asc')
  const [page, setPage] = useState(1)
  const pageSize = 25

  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<ObservationDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<string | null>(null)

  const { data, loading, error, reload } = useAsync(
    (signal) =>
      fetchObservations(
        {
          split,
          roi_id: appliedRoi || undefined,
          sort_by: sortBy,
          order,
          page,
          page_size: pageSize,
        },
        signal,
      ),
    [split, appliedRoi, sortBy, order, page],
  )

  useEffect(() => {
    if (!selectedId) {
      setDetail(null)
      setDetailError(null)
      return
    }
    const controller = new AbortController()
    setDetailLoading(true)
    setDetailError(null)
    fetchObservationDetail(selectedId, split, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setDetail(res)
          setDetailLoading(false)
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setDetailError(err instanceof Error ? err.message : 'Unable to load observation detail')
        setDetailLoading(false)
      })
    return () => controller.abort()
  }, [selectedId, split])

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1

  const handleSplitChange = (next: SplitName) => {
    setSplit(next)
    setPage(1)
    setAppliedRoi('')
    setRoiInput('')
    setSelectedId(null)
  }

  const handleApplyRoi = (e: React.FormEvent) => {
    e.preventDefault()
    setPage(1)
    setAppliedRoi(roiInput.trim())
  }

  const handleClearRoi = () => {
    setRoiInput('')
    setAppliedRoi('')
    setPage(1)
  }

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="eyebrow eyebrow-accent">Catalog Inspection</div>
          <h1 className="page-title">Observation Explorer</h1>
          <p className="page-subtitle">
            Browse real CloudSEN12+ L1C observation metadata and precomputed cloud predictions.
            Ground-truth labels are strictly excluded from catalog responses.
          </p>
        </div>
        <Badge tone="success" dot>
          <ShieldCheck size={12} /> Ground-Truth Isolated
        </Badge>
      </div>

      <section className="card">
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 16,
            alignItems: 'flex-end',
            justifyContent: 'space-between',
          }}
        >
          <div className="field">
            <span className="field-label">Dataset Split</span>
            <div className="segmented" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={split === 'validation'}
                className={`segmented-btn ${split === 'validation' ? 'active' : ''}`}
                onClick={() => handleSplitChange('validation')}
              >
                Validation (612)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={split === 'test'}
                className={`segmented-btn ${split === 'test' ? 'active' : ''}`}
                onClick={() => handleSplitChange('test')}
              >
                Held-Out Test (1,060)
              </button>
            </div>
          </div>

          <form onSubmit={handleApplyRoi} className="row" style={{ alignItems: 'flex-end' }}>
            <div className="field">
              <label htmlFor="roi-filter" className="field-label">
                Exact ROI ID Filter
              </label>
              <input
                id="roi-filter"
                type="text"
                className="input mono"
                placeholder="e.g. ROI_0001"
                value={roiInput}
                onChange={(e) => setRoiInput(e.target.value)}
                style={{ width: 175 }}
              />
            </div>
            <button type="submit" className="btn btn-sm">
              Apply
            </button>
            {appliedRoi && (
              <button type="button" className="btn btn-sm" onClick={handleClearRoi}>
                Clear
              </button>
            )}
          </form>

          <div className="row" style={{ alignItems: 'flex-end' }}>
            <div className="field">
              <label htmlFor="sort-select" className="field-label">
                Sort By
              </label>
              <select
                id="sort-select"
                className="select"
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value as ObservationSortField)
                  setPage(1)
                }}
              >
                {SORT_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setOrder((o) => (o === 'asc' ? 'desc' : 'asc'))
                setPage(1)
              }}
              aria-label={`Sort direction ${order}`}
              title={`Sort ${order === 'asc' ? 'ascending' : 'descending'}`}
              style={{ height: 36 }}
            >
              {order === 'asc' ? <ArrowUp size={14} /> : <ArrowDown size={14} />}
              {order.toUpperCase()}
            </button>
          </div>
        </div>
      </section>

      {loading && <LoadingState label={`Loading ${split} catalog…`} />}
      {error && <ErrorState message={error} onRetry={reload} />}

      {data && data.items.length === 0 && (
        <EmptyState
          title="No observations matched"
          description={
            appliedRoi
              ? `No observations in ${split} have exact ROI ID "${appliedRoi}".`
              : 'The catalog returned no records.'
          }
        />
      )}

      {data && data.items.length > 0 && (
        <section className="card" style={{ padding: 0, overflow: 'hidden' }}>
          <div
            style={{
              padding: '14px 18px',
              borderBottom: '1px solid var(--border-subtle)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 10,
            }}
          >
            <div className="muted" style={{ fontSize: 12.5 }}>
              Showing{' '}
              <strong style={{ color: 'var(--text-primary)' }}>
                {(data.page - 1) * data.page_size + 1}–
                {Math.min(data.page * data.page_size, data.total)}
              </strong>{' '}
              of <strong style={{ color: 'var(--text-primary)' }}>{formatNumber(data.total)}</strong>{' '}
              {split} observations
              {appliedRoi ? ` · ROI ${appliedRoi}` : ''}
            </div>
            <div className="dim" style={{ fontSize: 12 }}>
              Select any row to inspect metadata &amp; predictions
            </div>
          </div>

          <div className="table-wrap" style={{ border: 'none', borderRadius: 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>FIFO</th>
                  <th>Sample ID</th>
                  <th>ROI</th>
                  <th>Acquisition (UTC)</th>
                  <th className="num">Dimensions</th>
                  <th className="num">Payload</th>
                  <th className="num">Valid px</th>
                  <th className="num">U-Net Pred.</th>
                  <th className="num">s2c Pred.</th>
                  <th className="num">Bright. Pred.</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((row) => (
                  <tr
                    key={row.sample_id}
                    className={`clickable ${selectedId === row.sample_id ? 'selected' : ''}`}
                    onClick={() => setSelectedId(row.sample_id)}
                  >
                    <td className="mono dim">#{row.fifo_rank}</td>
                    <td className="mono" style={{ color: 'var(--accent-primary)', fontWeight: 500 }}>
                      {row.sample_id}
                    </td>
                    <td className="mono muted">{row.roi_id ?? '—'}</td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {formatDateTime(row.acquisition_datetime)}
                    </td>
                    <td className="num mono muted">
                      {row.height && row.width ? `${row.height}×${row.width}` : '—'}
                    </td>
                    <td className="num mono">{formatBytes(row.payload_size_bytes)}</td>
                    <td className="num mono">{formatMegapixels(row.valid_pixels, 2)}</td>
                    <td className="num mono" style={{ color: 'var(--accent-primary)' }}>
                      {formatMegapixels(row.predictions.unet_clear_pixels, 2)}
                    </td>
                    <td className="num mono" style={{ color: 'var(--accent-secondary)' }}>
                      {formatMegapixels(row.predictions.s2cloudless_clear_pixels, 2)}
                    </td>
                    <td className="num mono muted">
                      {formatMegapixels(row.predictions.brightness_clear_pixels, 2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div
            style={{
              padding: '12px 18px',
              borderTop: '1px solid var(--border-subtle)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <button
              type="button"
              className="btn btn-sm"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft size={14} /> Previous
            </button>
            <div className="mono muted" style={{ fontSize: 12 }}>
              Page {data.page} of {totalPages}
            </div>
            <button
              type="button"
              className="btn btn-sm"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight size={14} />
            </button>
          </div>
        </section>
      )}

      {selectedId && (
        <div
          className="drawer-backdrop"
          onClick={() => setSelectedId(null)}
          role="dialog"
          aria-modal="true"
          aria-label="Observation detail drawer"
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <div className="eyebrow eyebrow-accent">Observation Metadata</div>
                <h2 className="card-title mono" style={{ marginTop: 4, fontSize: 15 }}>
                  {selectedId}
                </h2>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setSelectedId(null)}
                aria-label="Close detail drawer"
              >
                <X size={16} />
              </button>
            </div>

            <div className="drawer-body">
              {detailLoading && <LoadingState label="Loading observation record…" />}
              {detailError && <ErrorState message={detailError} />}

              {detail && (
                <>
                  <div className="callout callout-cyan">
                    <div style={{ fontSize: 12.5 }}>
                      <strong>No Satellite Imagery Preview:</strong> Raw Sentinel-2 TACO GeoTIFF
                      rasters are not bundled in the API runtime. Only verified catalog metadata and
                      predicted Clear-pixel outputs are displayed.
                    </div>
                  </div>

                  <div>
                    <div className="eyebrow" style={{ marginBottom: 8 }}>
                      Scene Properties
                    </div>
                    <div className="kv-grid">
                      <div className="kv-item">
                        <div className="kv-key">Split</div>
                        <div className="kv-val mono">{detail.split}</div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">FIFO Rank</div>
                        <div className="kv-val mono">#{detail.fifo_rank}</div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">ROI ID</div>
                        <div className="kv-val mono">{detail.roi_id ?? '—'}</div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">Dimensions</div>
                        <div className="kv-val mono">
                          {detail.height && detail.width
                            ? `${detail.height} × ${detail.width} px`
                            : '—'}
                        </div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">Payload Size</div>
                        <div className="kv-val mono">
                          {formatBytes(detail.payload_size_bytes)} (
                          {formatNumber(detail.payload_size_bytes)} B)
                        </div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">Valid Pixels</div>
                        <div className="kv-val mono">{formatNumber(detail.valid_pixels)}</div>
                      </div>
                      <div className="kv-item" style={{ gridColumn: '1 / -1' }}>
                        <div className="kv-key">Acquisition Timestamp</div>
                        <div className="kv-val mono">
                          {formatDateTime(detail.acquisition_datetime)}
                        </div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">Source Archive</div>
                        <div className="kv-val mono" style={{ fontSize: 12 }}>
                          {detail.source_archive ?? '—'}
                        </div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-key">Radio Add Offset</div>
                        <div className="kv-val mono">
                          {detail.radio_add_offset !== null ? detail.radio_add_offset : 'null'}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div>
                    <div className="eyebrow" style={{ marginBottom: 8 }}>
                      Predicted Clear-Pixel Outputs (No Ground Truth)
                    </div>
                    <div className="stack" style={{ gap: 10 }}>
                      <div className="kv-item">
                        <div className="row" style={{ justifyContent: 'space-between' }}>
                          <span style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                            U-Net + MobileNetV3-Large (FP32)
                          </span>
                          <span className="mono">
                            {formatNumber(detail.predictions.unet_clear_pixels)} px
                          </span>
                        </div>
                        <div className="dim mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                          Clear fraction:{' '}
                          {detail.predictions.unet_predicted_clear_fraction !== null
                            ? `${(detail.predictions.unet_predicted_clear_fraction * 100).toFixed(2)}%`
                            : '—'}{' '}
                          · Tiles: {detail.predictions.unet_tiles_processed ?? '—'} · Time:{' '}
                          {detail.predictions.unet_inference_seconds !== null
                            ? `${detail.predictions.unet_inference_seconds.toFixed(2)}s`
                            : '—'}
                        </div>
                      </div>

                      <div className="kv-item">
                        <div className="row" style={{ justifyContent: 'space-between' }}>
                          <span style={{ color: 'var(--accent-secondary)', fontWeight: 600 }}>
                            s2cloudless (v1.7.3)
                          </span>
                          <span className="mono">
                            {formatNumber(detail.predictions.s2cloudless_clear_pixels)} px
                          </span>
                        </div>
                        <div className="dim mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                          Clear fraction:{' '}
                          {detail.predictions.s2cloudless_predicted_clear_fraction !== null
                            ? `${(detail.predictions.s2cloudless_predicted_clear_fraction * 100).toFixed(2)}%`
                            : '—'}{' '}
                          · Threshold: {detail.predictions.s2cloudless_threshold ?? '—'} · Tiles:{' '}
                          {detail.predictions.s2cloudless_tiles_processed ?? '—'}
                        </div>
                      </div>

                      <div className="kv-item">
                        <div className="row" style={{ justifyContent: 'space-between' }}>
                          <span style={{ color: 'var(--accent-warning)', fontWeight: 600 }}>
                            Brightness Baseline
                          </span>
                          <span className="mono">
                            {formatNumber(detail.predictions.brightness_clear_pixels)} px
                          </span>
                        </div>
                        <div className="dim mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                          Clear fraction:{' '}
                          {detail.predictions.brightness_predicted_clear_fraction !== null
                            ? `${(detail.predictions.brightness_predicted_clear_fraction * 100).toFixed(2)}%`
                            : '—'}
                        </div>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
