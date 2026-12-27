import { Play, ShieldAlert, Sparkles } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { fetchStrategies, runSimulation } from '../api/simulations'
import { StrategyBarChart } from '../components/charts/StrategyBarChart'
import { Badge } from '../components/common/Badge'
import { ErrorState, LoadingState } from '../components/common/StateViews'
import { useAsync } from '../hooks/useAsync'
import type { ExecutableStrategyId, SimulationResponse, SplitName } from '../types/api'
import {
  formatBudgetPercent,
  formatBytes,
  formatMegapixels,
  formatNumber,
  formatPercent,
} from '../utils/format'

const ALL_BUDGETS = [0.1, 0.25, 0.5, 0.75]
const DEFAULT_STRATEGIES: ExecutableStrategyId[] = [
  'fifo',
  'random',
  'brightness',
  's2cloudless',
  'unet_fp32',
  'all_clear',
  'oracle_greedy',
]

export function SimulatorPage() {
  const { data: catalog, loading: catalogLoading, error: catalogError } = useAsync(
    (signal) => fetchStrategies(signal),
    [],
  )

  const [split, setSplit] = useState<SplitName>('validation')
  const [selectedStrategies, setSelectedStrategies] =
    useState<ExecutableStrategyId[]>(DEFAULT_STRATEGIES)
  const [selectedBudgets, setSelectedBudgets] = useState<number[]>([0.1, 0.25, 0.5, 0.75])
  const [randomSeeds, setRandomSeeds] = useState<number>(30)
  const [explicitSeed, setExplicitSeed] = useState<string>('')

  const [running, setRunning] = useState(false)
  const [simError, setSimError] = useState<string | null>(null)
  const [simResult, setSimResult] = useState<SimulationResponse | null>(null)
  const [chartBudget, setChartBudget] = useState<number>(0.5)
  const inFlightRef = useRef(false)

  const executableStrategies = useMemo(
    () => (catalog?.items ?? []).filter((s) => s.executable_in_simulator),
    [catalog],
  )

  const toggleStrategy = (id: ExecutableStrategyId) => {
    setSelectedStrategies((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    )
  }

  const toggleBudget = (budget: number) => {
    setSelectedBudgets((prev) => {
      const exists = prev.some((b) => Math.abs(b - budget) < 1e-6)
      if (exists) return prev.filter((b) => Math.abs(b - budget) >= 1e-6)
      return [...prev, budget].sort((a, b) => a - b)
    })
  }

  const handleRun = async () => {
    if (inFlightRef.current) return
    if (selectedStrategies.length === 0 || selectedBudgets.length === 0) {
      setSimError('Select at least one strategy and one downlink budget before running.')
      return
    }

    inFlightRef.current = true
    setRunning(true)
    setSimError(null)
    try {
      const seedOverride =
        explicitSeed.trim() !== '' && Number.isInteger(Number(explicitSeed))
          ? Number(explicitSeed)
          : null
      const response = await runSimulation({
        split,
        strategies: selectedStrategies,
        budgets: selectedBudgets,
        random_seeds: randomSeeds,
        random_seed: seedOverride,
      })
      setSimResult(response)
      if (!selectedBudgets.some((b) => Math.abs(b - chartBudget) < 1e-6)) {
        setChartBudget(selectedBudgets[0])
      }
    } catch (err: unknown) {
      setSimError(err instanceof Error ? err.message : 'Simulation request failed')
    } finally {
      inFlightRef.current = false
      setRunning(false)
    }
  }

  const activeBudgets = simResult
    ? Array.from(new Set(simResult.results.map((r) => r.budget_fraction))).sort((a, b) => a - b)
    : []

  const chartData = simResult
    ? simResult.results
        .filter((r) => Math.abs(r.budget_fraction - chartBudget) < 1e-6)
        .map((r) => ({
          strategy_id: r.strategy_id,
          label: r.strategy.replace(' (30 seeds)', ''),
          value: r.evaluation.percent_of_all_gt_clear,
          category: r.category,
        }))
        .sort((a, b) => b.value - a.value)
    : []

  const randomSelected = selectedStrategies.includes('random')

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="eyebrow eyebrow-accent">Live Execution Engine</div>
          <h1 className="page-title">Triage Simulator</h1>
          <p className="page-subtitle">
            Execute the exact ORBITRA greedy skip-if-doesn&apos;t-fit downlink simulator on real
            validation or held-out test observations via <span className="mono">POST /api/simulations</span>.
          </p>
        </div>
        {simResult && (
          <Badge tone="cyan" dot>
            source=&quot;{simResult.source}&quot; · {simResult.elapsed_ms.toFixed(1)} ms
          </Badge>
        )}
      </div>

      {catalogLoading && <LoadingState label="Loading strategy definitions…" />}
      {catalogError && <ErrorState message={catalogError} />}

      <section className="card stack">
        <div className="grid grid-2">
          <div className="field">
            <span className="field-label">1. Target Split</span>
            <div className="segmented" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={split === 'validation'}
                className={`segmented-btn ${split === 'validation' ? 'active' : ''}`}
                onClick={() => setSplit('validation')}
              >
                Validation (612 obs)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={split === 'test'}
                className={`segmented-btn ${split === 'test' ? 'active' : ''}`}
                onClick={() => setSplit('test')}
              >
                Held-Out Test (1,060 obs)
              </button>
            </div>
          </div>

          <div className="field">
            <span className="field-label">2. Downlink Budgets (% of Total Payload Bytes)</span>
            <div className="row">
              {ALL_BUDGETS.map((b) => {
                const active = selectedBudgets.some((x) => Math.abs(x - b) < 1e-6)
                return (
                  <button
                    key={b}
                    type="button"
                    className={`btn btn-sm ${active ? 'btn-primary' : ''}`}
                    onClick={() => toggleBudget(b)}
                  >
                    {formatBudgetPercent(b)}
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        <div className="field">
          <span className="field-label">3. Prioritisation Strategies</span>
          <div className="grid grid-3" style={{ gap: 10 }}>
            {executableStrategies.map((s) => {
              const id = s.id as ExecutableStrategyId
              const active = selectedStrategies.includes(id)
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleStrategy(id)}
                  style={{
                    textAlign: 'left',
                    padding: '12px 14px',
                    borderRadius: 'var(--radius-md)',
                    border: active
                      ? '1px solid var(--border-accent)'
                      : '1px solid var(--border-default)',
                    background: active ? 'rgba(66, 217, 245, 0.1)' : 'var(--bg-secondary)',
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                >
                  <div className="row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                    <span style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: 13 }}>
                      {s.display_name}
                    </span>
                    <Badge tone={s.uses_ground_truth ? 'warning' : s.deployable ? 'cyan' : 'neutral'}>
                      {s.uses_ground_truth ? 'GT Ref' : s.category}
                    </Badge>
                  </div>
                  <div className="dim" style={{ fontSize: 11.5, lineHeight: 1.4 }}>
                    {s.scoring_formula}
                  </div>
                </button>
              )
            })}
          </div>
        </div>

        {randomSelected && (
          <div className="row" style={{ gap: 18 }}>
            <div className="field">
              <label htmlFor="random-seeds" className="field-label">
                Random Seeds Count (1–30)
              </label>
              <input
                id="random-seeds"
                type="number"
                min={1}
                max={30}
                className="input mono"
                value={randomSeeds}
                onChange={(e) => setRandomSeeds(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                style={{ width: 120 }}
              />
            </div>
            <div className="field">
              <label htmlFor="explicit-seed" className="field-label">
                Optional Single Seed Override
              </label>
              <input
                id="explicit-seed"
                type="number"
                min={0}
                className="input mono"
                placeholder="Blank = 0..N-1"
                value={explicitSeed}
                onChange={(e) => setExplicitSeed(e.target.value)}
                style={{ width: 160 }}
              />
            </div>
          </div>
        )}

        <div className="row" style={{ justifyContent: 'space-between', paddingTop: 6 }}>
          <div className="dim" style={{ fontSize: 12 }}>
            Ranking executes without ground-truth labels for all predictive/scheduling strategies.
            Oracle Greedy is isolated as a non-deployable research reference.
          </div>
          <button
            type="button"
            className="btn btn-primary"
            disabled={running}
            onClick={handleRun}
          >
            {running ? <span className="spinner" style={{ width: 14, height: 14 }} /> : <Play size={15} />}
            {running ? 'Running Simulation…' : 'Run Simulation'}
          </button>
        </div>

        {simError && <ErrorState title="Simulation failed" message={simError} />}
      </section>

      {simResult && (
        <section className="stack">
          <div className="callout callout-cyan">
            <Sparkles size={17} color="var(--accent-primary)" style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Live Execution Complete:</strong> Executed on{' '}
              <span className="mono">{simResult.split}</span> ({formatNumber(simResult.observations)}{' '}
              observations, {formatBytes(simResult.total_payload_bytes)} total payload) in{' '}
              <span className="mono">{simResult.elapsed_ms.toFixed(1)} ms</span>. Rule:{' '}
              <span className="mono">{simResult.ranking_rule}</span>.
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">
                  Delivered Clear Pixels at {formatBudgetPercent(chartBudget)} Budget
                </h2>
                <p className="card-description">
                  Live simulation results ({simResult.split} split, source=&quot;live&quot;).
                </p>
              </div>
              <div className="segmented">
                {activeBudgets.map((b) => (
                  <button
                    key={b}
                    type="button"
                    className={`segmented-btn ${Math.abs(b - chartBudget) < 1e-6 ? 'active' : ''}`}
                    onClick={() => setChartBudget(b)}
                  >
                    {formatBudgetPercent(b)}
                  </button>
                ))}
              </div>
            </div>
            <StrategyBarChart data={chartData} height={300} />
          </div>

          <div className="gt-section stack">
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <div>
                <div className="eyebrow" style={{ color: 'var(--accent-success)' }}>
                  POST-SIMULATION EVALUATION — GROUND TRUTH
                </div>
                <h2 className="card-title" style={{ marginTop: 4 }}>
                  Selection Accounting &amp; Ground-Truth Clear-Pixel Evaluation
                </h2>
              </div>
              <Badge tone="success" dot>
                Evaluation Only
              </Badge>
            </div>

            <div className="callout">
              <ShieldAlert size={16} color="var(--accent-warning)" style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ fontSize: 12.5 }}>
                <strong>Evaluation only — not used for predictive selection.</strong> Ground-truth
                labels were accessed only after selection to measure how many actual Clear pixels
                each strategy delivered. Fractional Knapsack Upper Bound is reported separately
                below as a non-executable mathematical ceiling.
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th className="num">Budget</th>
                    <th className="num">Selected</th>
                    <th className="num">Bytes Used</th>
                    <th className="num">Util.</th>
                    <th className="num">GT Clear px</th>
                    <th className="num">% All GT Clear</th>
                    <th className="num">Gap to UB</th>
                  </tr>
                </thead>
                <tbody>
                  {simResult.results.map((r) => (
                    <tr key={`${r.strategy_id}-${r.budget_fraction}`}>
                      <td>
                        <div className="row" style={{ gap: 8 }}>
                          <span style={{ fontWeight: 500 }}>{r.strategy}</span>
                          {r.uses_ground_truth_for_selection && (
                            <Badge tone="warning">GT Ref</Badge>
                          )}
                        </div>
                      </td>
                      <td className="num mono">{formatBudgetPercent(r.budget_fraction)}</td>
                      <td className="num mono">{formatNumber(r.selected_observations)}</td>
                      <td className="num mono">{formatBytes(r.bytes_used)}</td>
                      <td className="num mono">{formatPercent(r.bytes_utilisation * 100, 1)}</td>
                      <td className="num mono">
                        {formatMegapixels(r.evaluation.gt_clear_pixels_delivered, 2)}
                      </td>
                      <td className="num mono" style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                        {formatPercent(r.evaluation.percent_of_all_gt_clear, 2)}
                      </td>
                      <td className="num mono muted">
                        {formatPercent(r.evaluation.gap_to_upper_bound_percent, 2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {simResult.upper_bound.length > 0 && (
              <div>
                <div className="eyebrow" style={{ marginBottom: 8 }}>
                  Mathematical Ceiling — Fractional Knapsack Upper Bound (Non-Executable)
                </div>
                <div className="grid grid-4" style={{ gap: 10 }}>
                  {simResult.upper_bound.map((ub) => (
                    <div key={ub.budget_fraction} className="kv-item">
                      <div className="kv-key">{formatBudgetPercent(ub.budget_fraction)} Budget</div>
                      <div className="kv-val mono" style={{ color: 'var(--accent-success)' }}>
                        {formatPercent(ub.fractional_upper_bound_percent, 2)}
                      </div>
                      <div className="dim mono" style={{ fontSize: 11 }}>
                        {formatMegapixels(ub.fractional_upper_bound_clear_pixels, 2)} px
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  )
}
