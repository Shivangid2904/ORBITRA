import { useState } from 'react'
import { fetchComparisonResults } from '../api/results'
import { fetchStrategies } from '../api/simulations'
import { BootstrapCIChart } from '../components/charts/BootstrapCIChart'
import { BudgetLineChart } from '../components/charts/BudgetLineChart'
import { StrategyBarChart } from '../components/charts/StrategyBarChart'
import { Badge } from '../components/common/Badge'
import { ErrorState, LoadingState } from '../components/common/StateViews'
import { useAsync } from '../hooks/useAsync'
import type { SplitName } from '../types/api'
import { formatBudgetPercent, formatPercent, formatSignedPp, getStrategyColor } from '../utils/format'

export function ComparisonPage() {
  const { data: comparison, loading, error, reload } = useAsync(
    (signal) => fetchComparisonResults(signal),
    [],
  )
  const { data: strategies } = useAsync((signal) => fetchStrategies(signal), [])

  const [split, setSplit] = useState<SplitName>('test')
  const [selectedBudget, setSelectedBudget] = useState<number>(0.5)

  const block = comparison ? (split === 'test' ? comparison.test : comparison.validation) : null
  const budgetIdx = block
    ? block.budgets.findIndex((b) => Math.abs(b - selectedBudget) < 1e-6)
    : -1

  const barData =
    block && budgetIdx >= 0
      ? block.strategies.map((s) => ({
          strategy_id: s.strategy_id,
          label: s.label.replace(' (30 seeds)', ''),
          value: s.values[budgetIdx] ?? 0,
          category: s.category,
        }))
      : []

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="eyebrow eyebrow-accent">Archived Evidence Comparison</div>
          <h1 className="page-title">Strategy Comparison</h1>
          <p className="page-subtitle">
            Compare scheduling, predictive, and non-deployable research reference strategies across
            all canonical downlink budgets. Validation and held-out test remain strictly separate.
          </p>
        </div>
        <div className="segmented" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={split === 'test'}
            className={`segmented-btn ${split === 'test' ? 'active' : ''}`}
            onClick={() => setSplit('test')}
          >
            Held-Out Test (1,060)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={split === 'validation'}
            className={`segmented-btn ${split === 'validation' ? 'active' : ''}`}
            onClick={() => setSplit('validation')}
          >
            Validation (612)
          </button>
        </div>
      </div>

      {loading && <LoadingState label="Loading comparison curves and bootstrap CIs…" />}
      {error && <ErrorState message={error} onRetry={reload} />}

      {block && (
        <>
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">
                  {split === 'test' ? 'Held-Out Test' : 'Validation'} Downlink Performance Curves
                </h2>
                <p className="card-description">
                  Percentage of all ground-truth Clear pixels delivered ({block.observations.toLocaleString()}{' '}
                  observations, source=&quot;archived&quot;).
                </p>
              </div>
              <Badge tone="neutral">source=&quot;archived&quot;</Badge>
            </div>
            <BudgetLineChart block={block} height={360} />
          </section>

          <section className="grid grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">
                    Grouped Comparison at {formatBudgetPercent(selectedBudget)}
                  </h2>
                  <p className="card-description">
                    Includes non-deployable research references for ceiling context.
                  </p>
                </div>
                <div className="segmented">
                  {block.budgets.map((b) => (
                    <button
                      key={b}
                      type="button"
                      className={`segmented-btn ${Math.abs(b - selectedBudget) < 1e-6 ? 'active' : ''}`}
                      onClick={() => setSelectedBudget(b)}
                    >
                      {formatBudgetPercent(b)}
                    </button>
                  ))}
                </div>
              </div>
              <StrategyBarChart data={barData} height={300} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">ROI-Cluster Bootstrap (U-Net − s2cloudless)</h2>
                  <p className="card-description">
                    Mean difference in percentage points with 95% confidence interval.
                  </p>
                </div>
                <Badge tone={split === 'test' ? 'cyan' : 'warning'}>
                  {split === 'test' ? '4/4 CIs > 0' : 'Only 75% CI > 0'}
                </Badge>
              </div>
              <BootstrapCIChart rows={block.unet_vs_s2cloudless_roi_bootstrap} height={240} />
              <div className="table-wrap" style={{ marginTop: 12 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Budget</th>
                      <th className="num">Mean Diff</th>
                      <th className="num">95% CI</th>
                      <th className="num">P(U-Net &gt; s2c)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {block.unet_vs_s2cloudless_roi_bootstrap.map((row) => (
                      <tr key={row.budget_fraction}>
                        <td className="mono">{formatBudgetPercent(row.budget_fraction)}</td>
                        <td className="num mono" style={{ color: 'var(--accent-primary)' }}>
                          {formatSignedPp(row.mean_difference_pp)}
                        </td>
                        <td className="num mono muted">
                          [{row.ci_95_lower_pp.toFixed(2)}, {row.ci_95_upper_pp.toFixed(2)}]
                        </td>
                        <td className="num mono">
                          {row.probability_unet_better !== null
                            ? formatPercent(row.probability_unet_better * 100, 1)
                            : '—'}
                        </td>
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
                <h2 className="card-title">
                  {split === 'test' ? 'Held-Out Test' : 'Validation'} Performance Matrix
                </h2>
                <p className="card-description">
                  Exact archived values (% of all ground-truth Clear pixels delivered).
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Category</th>
                    {block.budgets.map((b) => (
                      <th key={b} className="num">
                        {formatBudgetPercent(b)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.strategies.map((s) => (
                    <tr key={s.strategy_id}>
                      <td>
                        <div className="row" style={{ gap: 8 }}>
                          <span
                            style={{
                              width: 10,
                              height: 10,
                              borderRadius: '50%',
                              background: getStrategyColor(s.strategy_id),
                              display: 'inline-block',
                            }}
                          />
                          <span style={{ fontWeight: 500 }}>{s.label}</span>
                        </div>
                      </td>
                      <td>
                        <Badge
                          tone={
                            s.category === 'predictive'
                              ? 'cyan'
                              : s.category === 'research_reference' ||
                                  s.category === 'theoretical_bound'
                                ? 'warning'
                                : 'neutral'
                          }
                        >
                          {s.category.replace('_', ' ')}
                        </Badge>
                      </td>
                      {block.budgets.map((b, i) => (
                        <td key={b} className="num mono">
                          {formatPercent(s.values[i], 2)}
                          {s.std && s.std[i] !== null && s.std[i] !== undefined ? (
                            <span className="dim" style={{ fontSize: 11 }}>
                              {' '}
                              ±{s.std[i]!.toFixed(2)}
                            </span>
                          ) : null}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {strategies && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Strategy Taxonomy &amp; Deployability</h2>
              <p className="card-description">
                Clear separation between deployable predictive/scheduling methods and
                non-deployable research references. Oracle Greedy executes discrete whole-scene
                selection using ground truth; Fractional Knapsack allows splitting the boundary
                observation and represents a mathematical upper bound.
              </p>
            </div>
          </div>
          <div className="grid grid-2" style={{ gap: 12 }}>
            {strategies.items.map((s) => (
              <div key={s.id} className="kv-item" style={{ padding: 14 }}>
                <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
                  <strong style={{ color: 'var(--text-primary)' }}>{s.display_name}</strong>
                  <div className="row" style={{ gap: 6 }}>
                    <Badge tone={s.deployable ? 'cyan' : 'warning'}>
                      {s.deployable ? 'Deployable' : 'Research Reference'}
                    </Badge>
                    {s.uses_ground_truth && <Badge tone="danger">Uses GT</Badge>}
                  </div>
                </div>
                <div className="muted" style={{ fontSize: 12.5, marginBottom: 6 }}>
                  {s.description}
                </div>
                <div className="mono dim" style={{ fontSize: 11.5 }}>
                  {s.scoring_formula}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}
