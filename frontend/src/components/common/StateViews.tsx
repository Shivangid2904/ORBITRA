import { AlertTriangle, Inbox, RefreshCw } from 'lucide-react'

export function LoadingState({ label = 'Loading research data…' }: { label?: string }) {
  return (
    <div className="state-box" role="status" aria-live="polite">
      <div className="spinner" />
      <div style={{ fontSize: 13 }}>{label}</div>
    </div>
  )
}

export function EmptyState({ title, description }: { title: string; description?: string }) {
  return (
    <div className="state-box">
      <Inbox size={26} color="var(--text-muted)" />
      <div style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{title}</div>
      {description && <div style={{ maxWidth: 440, fontSize: 13 }}>{description}</div>}
    </div>
  )
}

export function ErrorState({
  title = 'Unable to load data',
  message,
  onRetry,
}: {
  title?: string
  message: string
  onRetry?: () => void
}) {
  return (
    <div
      className="state-box"
      role="alert"
      style={{ borderColor: 'rgba(248, 113, 113, 0.45)', background: 'rgba(248, 113, 113, 0.05)' }}
    >
      <AlertTriangle size={26} color="var(--accent-danger)" />
      <div style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{title}</div>
      <div style={{ maxWidth: 500, fontSize: 13 }}>{message}</div>
      {onRetry && (
        <button type="button" className="btn btn-sm" onClick={onRetry} style={{ marginTop: 6 }}>
          <RefreshCw size={14} /> Retry
        </button>
      )}
    </div>
  )
}
