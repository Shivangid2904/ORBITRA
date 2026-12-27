import { ArrowRight, BookOpen, Compass, ShieldAlert, Sliders } from 'lucide-react'
import { useState } from 'react'
import { fetchComparisonResults } from '../api/results'
import { BudgetLineChart } from '../components/charts/BudgetLineChart'
import { StrategyBarChart } from '../components/charts/StrategyBarChart'
import { Badge } from '../components/common/Badge'
import { EarthOrbitVisual } from '../components/common/EarthOrbitVisual'
import { ErrorState, LoadingState } from '../components/common/StateViews'
import type { PageId } from '../components/layout/AppShell'
import { useAsync } from '../hooks/useAsync'
import type { ComparisonSplitBlock, SplitName } from '../types/api'
import { formatBudgetPercent, formatPercent } from '../utils/format'

interface OverviewPageProps {
  onNavigate: (page: PageId) => void
}

const FOUR_CLASS_IOU = [
  { label: 'Clear', value: 87.23, color: '#A5E6D0' },
  { label: 'Thick Cloud', value: 84.23, color: '#E8F0FA' },
  { label: 'Cloud Shadow', value: 58.24, color: '#60748B' },
  { label: 'Thin Cloud', value: 46.38, color: '#8A9CFF' },
]

function getBudgetValue(block: ComparisonSplitBlock, strategyId: string, budget: number): number | null {
  const bIdx = block.budgets.findIndex((b) => Math.abs(b - budget) < 1e-6)
  if (bIdx === -1) return null
  const series = block.strategies.find((s) => s.strategy_id === strategyId)
  return series?.values[bIdx] ?? null
}

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const { data, loading, error, reload } = useAsync(
    (signal) => fetchComparisonResults(signal),
    [],
  )
  const [selectedSplit, setSelectedSplit] = useState<SplitName>('test')
  const [selectedBudget, setSelectedBudget] = useState<number>(0.5)

  const activeBlock = data ? (selectedSplit === 'test' ? data.test : data.validation) : null
  const budgetIdx = activeBlock
    ? activeBlock.budgets.findIndex((b) => Math.abs(b - selectedBudget) < 1e-6)
    : -1

  const testUnet50 = data ? getBudgetValue(data.test, 'unet_fp32', 0.5) : null
  const testS2c50 = data ? getBudgetValue(data.test, 's2cloudless', 0.5) : null
  const testFifo50 = data ? getBudgetValue(data.test, 'fifo', 0.5) : null
  const testOracle50 = data ? getBudgetValue(data.test, 'oracle_greedy', 0.5) : null

  const barData =
    activeBlock && budgetIdx >= 0
      ? activeBlock.strategies
          .filter((s) => s.category !== 'theoretical_bound')
          .map((s) => ({
            strategy_id: s.strategy_id,
            label: s.label.replace(' (30 seeds)', ''),
            value: s.values[budgetIdx] ?? 0,
            category: s.category,
          }))
          .sort((a, b) => b.value - a.value)
      : []

  return (
    <div className="stack">
      <section className="hero">
        <div>
          <div className="row" style={{ marginBottom: 4 }}>
            <Badge tone="cyan" dot>
              Offline Research Simulation
            </Badge>
            <Badge tone="neutral">CloudSEN12+ L1C</Badge>
          </div>
          <h1 className="hero-title">
            Satellite Image Triage under Limited Downlink
          </h1>
          <p className="hero-lead">
            ORBITRA evaluates how four-band semantic cloud segmentation prioritises Sentinel-2
            observations before downlink so constrained satellite budgets deliver more useful,
            cloud-free imagery.
          </p>
          <div className="row">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onNavigate('simulator')}
            >
              <Sliders size={16} /> Open Triage Simulator
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onNavigate('observations')}
            >
              <Compass size={16} /> Explore Observations
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onNavigate('comparison')}
            >
              Compare Strategies <ArrowRight size={15} />
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onNavigate('research')}
            >
              <BookOpen size={15} /> Research &amp; Model
            </button>
          </div>
        </div>
        <div className="hero-visual">
          <EarthOrbitVisual />
        </div>
      </section>

      <section className="grid grid-4">
        <div className="stat-card">
          <div className="stat-label">Expert Dataset (Observations)</div>
          <div className="stat-value">10,847</div>
          <div className="stat-meta">9,175 train · 612 val · 1,060 test (not tiles)</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">U-Net FP32 · Test @ 50%</div>
          <div className="stat-value accent">{formatPercent(testUnet50)}</div>
          <div className="stat-meta">
            vs {formatPercent(testS2c50)} s2cloudless · {formatPercent(testFifo50)} FIFO
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Oracle Greedy · Test @ 50%</div>
          <div className="stat-value success">{formatPercent(testOracle50)}</div>
          <div className="stat-meta">Ground-truth reference (non-deployable)</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Stage 2 Crop mIoU</div>
          <div className="stat-value">69.02%</div>
          <div className="stat-meta">Held-out test · 88.35% pixel accuracy</div>
        </div>
      </section>

      <section className="card">
        <div className="card-header" style={{ marginBottom: 12 }}>
          <div>
            <div className="eyebrow">Stage 2 Model Performance</div>
            <h2 className="card-title" style={{ marginTop: 4 }}>
              U-Net + MobileNetV3-Large (FP32) Segmentation Metrics
            </h2>
            <p className="card-description">
              Split-labelled crop-based four-class metrics (512 × 512). Distinct from Stage 3
              full-resolution tiled downlink results.
            </p>
          </div>
          <Badge tone="cyan">Best Val mIoU: 71.56% (Epoch 15)</Badge>
        </div>

        <div className="grid grid-4" style={{ gap: 12 }}>
          {FOUR_CLASS_IOU.map((cls) => (
            <div key={cls.label} className="kv-item">
              <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
                <span className="kv-key">{cls.label} IoU (Test)</span>
                <span
                  style={{
                    width: 8,
                    height: 8,
                    borderRadius: '50%',
                    background: cls.color,
                    display: 'inline-block',
                  }}
                />
              </div>
              <div className="kv-val mono" style={{ fontSize: 18, fontWeight: 700 }}>
                {cls.value.toFixed(2)}%
              </div>
              <div
                style={{
                  marginTop: 8,
                  height: 4,
                  borderRadius: 999,
                  background: 'rgba(37, 58, 82, 0.7)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${cls.value}%`,
                    height: '100%',
                    background: cls.color,
                    borderRadius: 999,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </section>

      <div className="callout callout-cyan">
        <ShieldAlert size={18} color="var(--accent-primary)" style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Archived vs. Live Separation:</strong> Charts below display{' '}
          <span className="mono">source=&quot;archived&quot;</span> Stage 3 full-resolution results.
          Validation (612 observations, 184 ROIs) and Held-Out Test (1,060 observations, 280 ROIs)
          are never averaged together.
        </div>
      </div>

      {loading && <LoadingState label="Loading archived comparison metrics…" />}
      {error && <ErrorState message={error} onRetry={reload} />}

      {data && activeBlock && (
        <section className="stack">
          <div className="card">
            <div className="card-header">
              <div>
                <div className="eyebrow eyebrow-accent">Archived Results</div>
                <h2 className="card-title" style={{ marginTop: 4 }}>
                  Clear Pixels Delivered Across Downlink Budgets
                </h2>
                <p className="card-description">
                  Showing {selectedSplit === 'test' ? 'Held-Out Test' : 'Validation'} split (
                  {activeBlock.observations.toLocaleString()} observations). Click legend items to
                  toggle series. Dashed lines denote non-deployable research references.
                </p>
              </div>
              <div className="segmented" role="tablist" aria-label="Split selector">
                <button
                  type="button"
                  role="tab"
                  aria-selected={selectedSplit === 'test'}
                  className={`segmented-btn ${selectedSplit === 'test' ? 'active' : ''}`}
                  onClick={() => setSelectedSplit('test')}
                >
                  Held-Out Test (1,060)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={selectedSplit === 'validation'}
                  className={`segmented-btn ${selectedSplit === 'validation' ? 'active' : ''}`}
                  onClick={() => setSelectedSplit('validation')}
                >
                  Validation (612)
                </button>
              </div>
            </div>
            <BudgetLineChart block={activeBlock} height={350} />
          </div>

          <div className="grid grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">
                    Strategy Ranking at {formatBudgetPercent(selectedBudget)} Budget
                  </h2>
                  <p className="card-description">
                    {selectedSplit === 'test' ? 'Held-Out Test' : 'Validation'} split — % of all
                    ground-truth Clear pixels delivered.
                  </p>
                </div>
                <div className="segmented" role="tablist" aria-label="Budget selector">
                  {activeBlock.budgets.map((b) => (
                    <button
                      key={b}
                      type="button"
                      role="tab"
                      aria-selected={Math.abs(b - selectedBudget) < 1e-6}
                      className={`segmented-btn ${Math.abs(b - selectedBudget) < 1e-6 ? 'active' : ''}`}
                      onClick={() => setSelectedBudget(b)}
                    >
                      {formatBudgetPercent(b)}
                    </button>
                  ))}
                </div>
              </div>
              <StrategyBarChart data={barData} height={290} />
            </div>

            <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div>
                <div className="eyebrow">Key Research Highlights</div>
                <h2 className="card-title" style={{ marginTop: 4 }}>
                  Verified Findings Summary
                </h2>
              </div>

              <div className="callout callout-success">
                <div>
                  <strong>Consistent Held-Out Gain:</strong> On the 1,060-observation held-out test
                  split, U-Net FP32 outperforms predictive baselines and approaches the Oracle
                  Greedy reference across all four budgets (all four ROI-cluster 95% CIs vs{' '}
                  <span className="mono">s2cloudless</span> exclude zero).
                </div>
              </div>

              <div className="callout">
                <div>
                  <strong>Conservative Validation Evidence:</strong> On the smaller 612-observation
                  validation split, only the 75% budget ROI-cluster bootstrap 95% CI excludes zero.
                </div>
              </div>

              <div className="callout callout-warning">
                <div>
                  <strong>INT8 Rejected:</strong> Static INT8 quantisation degraded validation
                  performance (64.94% vs 74.13% FP32 fixed-50 diagnostic; 33.51% / 18.55% vs 71.56%
                  full validation). FP32 ONNX (22.98 MB) is the official model.
                </div>
              </div>

              <div className="dim" style={{ fontSize: 12, marginTop: 'auto' }}>
                Note: This is an offline software-based simulation using processed Sentinel-2 L1C
                data. No real spacecraft hardware, RF link, or live telemetry is simulated.
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
