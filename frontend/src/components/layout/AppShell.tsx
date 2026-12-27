import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  Info,
  Menu,
  Orbit,
  Sliders,
  X,
} from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import type { HealthResponse } from '../../types/api'
import { Badge } from '../common/Badge'

export type PageId =
  | 'overview'
  | 'observations'
  | 'simulator'
  | 'comparison'
  | 'research'
  | 'about'

interface NavItemDef {
  id: PageId
  label: string
  group: 'Workspace' | 'Analysis'
  icon: typeof Activity
}

const NAV_ITEMS: NavItemDef[] = [
  { id: 'overview', label: 'Overview', group: 'Workspace', icon: Activity },
  { id: 'observations', label: 'Observation Explorer', group: 'Workspace', icon: Compass },
  { id: 'simulator', label: 'Triage Simulator', group: 'Workspace', icon: Sliders },
  { id: 'comparison', label: 'Strategy Comparison', group: 'Analysis', icon: BarChart3 },
  { id: 'research', label: 'Research & Model', group: 'Analysis', icon: BookOpen },
  { id: 'about', label: 'About', group: 'Analysis', icon: Info },
]

interface AppShellProps {
  activePage: PageId
  onNavigate: (page: PageId) => void
  health: HealthResponse | null
  healthError: string | null
  children: ReactNode
}

export function AppShell({
  activePage,
  onNavigate,
  health,
  healthError,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false)

  useEffect(() => {
    if (!mobileOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMobileOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [mobileOpen])

  const handleSelect = (page: PageId) => {
    onNavigate(page)
    setMobileOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const activeLabel = NAV_ITEMS.find((n) => n.id === activePage)?.label ?? 'Overview'
  const groups: Array<'Workspace' | 'Analysis'> = ['Workspace', 'Analysis']

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${mobileOpen ? 'open' : ''}`}
        onClick={() => setMobileOpen(false)}
      />

      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`} aria-label="Primary navigation">
        <div className="sidebar-brand">
          <div className="brand-mark">
            <Orbit size={19} />
          </div>
          <div>
            <div className="brand-name">ORBITRA</div>
            <div className="brand-sub">Downlink Triage</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          {groups.map((group) => (
            <div key={group} style={{ display: 'flex', flexDirection: 'column', gap: 3, marginBottom: 8 }}>
              <div className="nav-section-label">{group}</div>
              {NAV_ITEMS.filter((item) => item.group === group).map((item) => {
                const Icon = item.icon
                const isActive = item.id === activePage
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`nav-item ${isActive ? 'active' : ''}`}
                    onClick={() => handleSelect(item.id)}
                    aria-current={isActive ? 'page' : undefined}
                  >
                    <Icon size={16} />
                    <span>{item.label}</span>
                  </button>
                )
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ color: 'var(--text-secondary)', fontWeight: 600, marginBottom: 4 }}>
            CloudSEN12+ L1C
          </div>
          Offline research simulation. Validation &amp; held-out test splits kept strictly separate.
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="menu-btn"
              onClick={() => setMobileOpen((prev) => !prev)}
              aria-label="Toggle navigation menu"
            >
              {mobileOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
            <div className="topbar-title">
              ORBITRA <span className="dim">/</span> <strong>{activeLabel}</strong>
            </div>
          </div>

          <div className="topbar-right">
            {health ? (
              <Badge tone={health.status === 'ok' ? 'success' : 'warning'} dot>
                API {health.status.toUpperCase()} · v{health.version}
              </Badge>
            ) : healthError ? (
              <Badge tone="danger" dot>
                API Offline
              </Badge>
            ) : (
              <Badge tone="neutral">Connecting…</Badge>
            )}
          </div>
        </header>

        <main className="page-container">{children}</main>
      </div>
    </div>
  )
}
