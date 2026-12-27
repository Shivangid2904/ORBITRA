import type { ReactNode } from 'react'

export type BadgeTone = 'neutral' | 'cyan' | 'indigo' | 'success' | 'warning' | 'danger'

interface BadgeProps {
  tone?: BadgeTone
  dot?: boolean
  children: ReactNode
}

export function Badge({ tone = 'neutral', dot = false, children }: BadgeProps) {
  const toneClass = tone === 'neutral' ? '' : `badge-${tone}`
  return (
    <span className={`badge ${toneClass}`}>
      {dot && <span className="status-dot" />}
      {children}
    </span>
  )
}
