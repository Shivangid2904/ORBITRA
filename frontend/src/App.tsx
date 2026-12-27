import { lazy, Suspense, useState } from 'react'
import { fetchHealth } from './api/results'
import { LoadingState } from './components/common/StateViews'
import { AppShell, type PageId } from './components/layout/AppShell'
import { useAsync } from './hooks/useAsync'

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
)
const ObservationsPage = lazy(() =>
  import('./pages/ObservationsPage').then((m) => ({ default: m.ObservationsPage })),
)
const SimulatorPage = lazy(() =>
  import('./pages/SimulatorPage').then((m) => ({ default: m.SimulatorPage })),
)
const ComparisonPage = lazy(() =>
  import('./pages/ComparisonPage').then((m) => ({ default: m.ComparisonPage })),
)
const ResearchPage = lazy(() =>
  import('./pages/ResearchPage').then((m) => ({ default: m.ResearchPage })),
)
const AboutPage = lazy(() =>
  import('./pages/AboutPage').then((m) => ({ default: m.AboutPage })),
)

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview')
  const { data: health, error: healthError } = useAsync((signal) => fetchHealth(signal), [])

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewPage onNavigate={setActivePage} />
      case 'observations':
        return <ObservationsPage />
      case 'simulator':
        return <SimulatorPage />
      case 'comparison':
        return <ComparisonPage />
      case 'research':
        return <ResearchPage />
      case 'about':
        return <AboutPage />
    }
  }

  return (
    <AppShell
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthError={healthError}
    >
      <Suspense fallback={<LoadingState label="Loading workspace view…" />}>
        {renderPage()}
      </Suspense>
    </AppShell>
  )
}

export default App
