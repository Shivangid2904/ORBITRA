import { CheckCircle2, Layers, X, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { fetchExperimentDetail, fetchExperiments, fetchModelsStatus } from '../api/experiments'
import { Badge } from '../components/common/Badge'
import { ErrorState, LoadingState } from '../components/common/StateViews'
import { useAsync } from '../hooks/useAsync'
import type { ExperimentDetail } from '../types/api'
import { formatBudgetPercent, formatNumber } from '../utils/format'

const CLASSES = [
  { id: 0, name: 'Clear', role: 'Mission-specific useful-imagery assumption', color: '#A5E6D0' },
  { id: 1, name: 'Thick Cloud', role: 'Occluded surface', color: '#E8F0FA' },
  { id: 2, name: 'Thin Cloud', role: 'Partially obscured (may have value in other missions)', color: '#8A9CFF' },
  { id: 3, name: 'Cloud Shadow', role: 'Shadow-affected surface (may have value in other missions)', color: '#60748B' },
  { id: 255, name: 'Ignore / Invalid', role: 'Excluded from loss & metrics', color: '#253A52' },
]

export function ResearchPage() {
  const { data: models, loading: modelsLoading, error: modelsError, reload: reloadModels } =
    useAsync((signal) => fetchModelsStatus(signal), [])
  const { data: experiments, loading: expLoading, error: expError } = useAsync(
    (signal) => fetchExperiments(signal),
    [],
  )

  const [selectedExpId, setSelectedExpId] = useState<string | null>(null)
  const [expDetail, setExpDetail] = useState<ExperimentDetail | null>(null)
  const [expDetailLoading, setExpDetailLoading] = useState(false)
  const [expDetailError, setExpDetailError] = useState<string | null>(null)

  useEffect(() => {
    if (!selectedExpId) {
      setExpDetail(null)
      setExpDetailError(null)
      return
    }
    const controller = new AbortController()
    setExpDetailLoading(true)
    setExpDetailError(null)
    fetchExperimentDetail(selectedExpId, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setExpDetail(res)
          setExpDetailLoading(false)
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setExpDetailError(err instanceof Error ? err.message : 'Unable to load experiment detail')
        setExpDetailLoading(false)
      })
    return () => controller.abort()
  }, [selectedExpId])

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="eyebrow eyebrow-accent">Methodology &amp; Artifacts</div>
          <h1 className="page-title">Research &amp; Model</h1>
          <p className="page-subtitle">
            Verified CloudSEN12+ L1C dataset specification, four-band preprocessing, U-Net +
            MobileNetV3-Large FP32 ONNX artifact status, and documented baseline configurations.
          </p>
        </div>
        <Badge tone="cyan">Metadata Only · No Live ONNX Execution</Badge>
      </div>

      <section className="grid grid-2">
        <div className="card stack" style={{ gap: 14 }}>
          <div>
            <div className="eyebrow">Dataset &amp; Preprocessing</div>
            <h2 className="card-title" style={{ marginTop: 4 }}>
              CloudSEN12+ L1C Expert-Labelled Subset
            </h2>
          </div>
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-key">Hugging Face ID</div>
              <div className="kv-val mono" style={{ fontSize: 11.5 }}>
                isp-uv-es/cloudsen12plus-l1c-high-taco
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Licence</div>
              <div className="kv-val mono">CC0-1.0</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Splits (ROI-Separated)</div>
              <div className="kv-val mono">9,175 / 612 / 1,060</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Spectral Input Bands</div>
              <div className="kv-val mono">B02, B03, B04, B08</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Reflectance Scaling</div>
              <div className="kv-val mono">DN × 0.0001</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Spatial Tiling</div>
              <div className="kv-val mono">512 × 512 (non-overlapping)</div>
            </div>
          </div>
        </div>

        <div className="card stack" style={{ gap: 14 }}>
          <div>
            <div className="eyebrow">Semantic Segmentation Taxonomy</div>
            <h2 className="card-title" style={{ marginTop: 4 }}>
              Four-Class Labels &amp; Ignore Index
            </h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Class</th>
                  <th>Downlink Interpretation</th>
                </tr>
              </thead>
              <tbody>
                {CLASSES.map((c) => (
                  <tr key={c.id}>
                    <td className="mono">{c.id}</td>
                    <td>
                      <div className="row" style={{ gap: 8 }}>
                        <span
                          style={{
                            width: 9,
                            height: 9,
                            borderRadius: '50%',
                            background: c.color,
                          }}
                        />
                        <span style={{ fontWeight: 500 }}>{c.name}</span>
                      </div>
                    </td>
                    <td className="muted">{c.role}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <div className="eyebrow eyebrow-accent">Live API Metadata</div>
            <h2 className="card-title" style={{ marginTop: 4 }}>
              Models &amp; Baselines Status
            </h2>
            <p className="card-description">
              Retrieved from <span className="mono">GET /api/models/status</span>. Model weights
              are not loaded into the API process (<span className="mono">loaded=false</span>).
            </p>
          </div>
        </div>

        {modelsLoading && <LoadingState label="Loading model status metadata…" />}
        {modelsError && <ErrorState message={modelsError} onRetry={reloadModels} />}

        {models && (
          <div className="grid grid-2" style={{ gap: 14 }}>
            {models.items.map((m) => (
              <div
                key={m.id}
                className="kv-item"
                style={{
                  padding: 16,
                  borderColor:
                    m.id === 'unet_fp32_onnx'
                      ? 'var(--border-accent)'
                      : m.id === 'unet_int8_static'
                        ? 'rgba(248, 113, 113, 0.35)'
                        : 'var(--border-subtle)',
                }}
              >
                <div className="row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                  <div className="row" style={{ gap: 8 }}>
                    <Layers size={15} color="var(--accent-primary)" />
                    <strong style={{ color: 'var(--text-primary)' }}>{m.name}</strong>
                  </div>
                  <Badge tone={m.deployable ? 'success' : 'danger'}>
                    {m.deployable ? (
                      <>
                        <CheckCircle2 size={11} /> Deployable
                      </>
                    ) : (
                      <>
                        <XCircle size={11} /> {m.status}
                      </>
                    )}
                  </Badge>
                </div>

                <div className="muted" style={{ fontSize: 12.5, marginBottom: 10 }}>
                  {m.architecture ?? 'Baseline method'}
                  {m.precision ? ` · ${m.precision}` : ''}
                  {m.parameters ? ` · ${formatNumber(m.parameters)} params` : ''}
                  {m.size_mb ? ` · ${m.size_mb.toFixed(2)} MB` : ''}
                  {m.opset_version ? ` · ONNX opset ${m.opset_version}` : ''}
                </div>

                {m.sha256 && (
                  <div className="dim mono" style={{ fontSize: 10.5, marginBottom: 8, wordBreak: 'break-all' }}>
                    SHA-256: {m.sha256}
                  </div>
                )}

                {m.notes && (
                  <div className="muted" style={{ fontSize: 12, lineHeight: 1.45 }}>
                    {m.notes}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="callout callout-warning">
        <div>
          <strong>INT8 Static Quantisation Investigated &amp; Rejected:</strong> Static INT8
          quantisation was evaluated on the validation split only and rejected due to severe
          accuracy collapse: <strong>64.94%</strong> vs <strong>74.13%</strong> FP32 on the
          fixed-50 diagnostic, and <strong>33.51% / 18.55%</strong> vs <strong>71.56%</strong> on
          full validation. FP32 ONNX remains the official deployable model. Peak RAM was not
          measured.
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <div className="eyebrow">Reproducible Research Record</div>
            <h2 className="card-title" style={{ marginTop: 4 }}>
              Archived Experiments ({experiments?.total ?? '—'})
            </h2>
            <p className="card-description">
              Select any experiment row to inspect verified metadata from{' '}
              <span className="mono">GET /api/experiments/&#123;id&#125;</span>.
            </p>
          </div>
        </div>

        {expLoading && <LoadingState label="Loading experiment catalogue…" />}
        {expError && <ErrorState message={expError} />}

        {experiments && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Stage</th>
                  <th>Split</th>
                  <th>Kind</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {experiments.items.map((exp) => (
                  <tr
                    key={exp.id}
                    className={`clickable ${selectedExpId === exp.id ? 'selected' : ''}`}
                    onClick={() => setSelectedExpId(exp.id)}
                  >
                    <td>
                      <div style={{ fontWeight: 500, color: 'var(--accent-primary)' }}>
                        {exp.title}
                      </div>
                      <div className="dim mono" style={{ fontSize: 11 }}>
                        {exp.id}
                      </div>
                    </td>
                    <td className="mono muted">{exp.stage}</td>
                    <td className="mono muted">{exp.split}</td>
                    <td className="muted">{exp.kind}</td>
                    <td>
                      <Badge tone={exp.status.toLowerCase().includes('reject') ? 'danger' : 'success'}>
                        {exp.status}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedExpId && (
        <div
          className="drawer-backdrop"
          onClick={() => setSelectedExpId(null)}
          role="dialog"
          aria-modal="true"
          aria-label="Experiment detail drawer"
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <div className="eyebrow eyebrow-accent">Archived Experiment Record</div>
                <h2 className="card-title" style={{ marginTop: 4, fontSize: 15 }}>
                  {expDetail?.title ?? selectedExpId}
                </h2>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setSelectedExpId(null)}
                aria-label="Close experiment drawer"
              >
                <X size={16} />
              </button>
            </div>
            <div className="drawer-body">
              {expDetailLoading && <LoadingState label="Loading experiment details…" />}
              {expDetailError && <ErrorState message={expDetailError} />}
              {expDetail && (
                <>
                  <p className="muted" style={{ margin: 0, fontSize: 13.5 }}>
                    {expDetail.description}
                  </p>
                  <div className="kv-grid">
                    <div className="kv-item">
                      <div className="kv-key">Stage</div>
                      <div className="kv-val mono">{expDetail.stage}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-key">Split</div>
                      <div className="kv-val mono">{expDetail.split}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-key">Status</div>
                      <div className="kv-val">{expDetail.status}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-key">Random Seeds</div>
                      <div className="kv-val mono">{expDetail.random_seeds ?? '—'}</div>
                    </div>
                    {expDetail.budgets && (
                      <div className="kv-item" style={{ gridColumn: '1 / -1' }}>
                        <div className="kv-key">Budgets</div>
                        <div className="kv-val mono">
                          {expDetail.budgets.map(formatBudgetPercent).join(' · ')}
                        </div>
                      </div>
                    )}
                  </div>

                  {Object.keys(expDetail.metrics_summary).length > 0 && (
                    <div>
                      <div className="eyebrow" style={{ marginBottom: 8 }}>
                        Metrics Summary
                      </div>
                      <pre
                        className="mono"
                        style={{
                          margin: 0,
                          padding: 12,
                          fontSize: 11.5,
                          borderRadius: 'var(--radius-md)',
                          background: 'var(--bg-card)',
                          border: '1px solid var(--border-subtle)',
                          overflowX: 'auto',
                          color: 'var(--text-primary)',
                        }}
                      >
                        {JSON.stringify(expDetail.metrics_summary, null, 2)}
                      </pre>
                    </div>
                  )}

                  {expDetail.report_files.length > 0 && (
                    <div>
                      <div className="eyebrow" style={{ marginBottom: 8 }}>
                        Archived Report Files
                      </div>
                      <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12 }}>
                        {expDetail.report_files.map((f) => (
                          <li key={f} className="mono muted">
                            {f}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {expDetail.notes && (
                    <div className="callout">
                      <div style={{ fontSize: 12.5 }}>{expDetail.notes}</div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
