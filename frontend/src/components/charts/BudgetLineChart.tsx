import { useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ComparisonSplitBlock } from '../../types/api'
import { formatBudgetPercent, getStrategyColor } from '../../utils/format'

interface BudgetLineChartProps {
  block: ComparisonSplitBlock
  height?: number
  highlightReference?: boolean
}

export function BudgetLineChart({
  block,
  height = 330,
  highlightReference = true,
}: BudgetLineChartProps) {
  const [hiddenSeries, setHiddenSeries] = useState<Record<string, boolean>>({})

  const handleLegendClick = (entry: { dataKey?: unknown }) => {
    const key = typeof entry.dataKey === 'string' ? entry.dataKey : ''
    if (!key) return
    setHiddenSeries((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const chartData = block.budgets.map((budget, idx) => {
    const point: Record<string, string | number | null> = {
      budget: formatBudgetPercent(budget),
    }
    for (const s of block.strategies) {
      point[s.strategy_id] = s.values[idx] ?? null
    }
    return point
  })

  return (
    <div style={{ width: '100%', height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 10, right: 20, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="rgba(37, 58, 82, 0.55)" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="budget"
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 12 }}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
          />
          <YAxis
            domain={[0, 100]}
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 12 }}
            tickFormatter={(v) => `${v}%`}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
            width={46}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#0D1929',
              borderColor: '#253A52',
              borderRadius: 10,
              fontSize: 12.5,
              color: '#E8F0FA',
              boxShadow: '0 14px 36px rgba(2, 6, 14, 0.6)',
            }}
            formatter={(value: unknown, name: unknown) => {
              const num = typeof value === 'number' ? value : Number(value)
              return [Number.isFinite(num) ? `${num.toFixed(2)}%` : '—', String(name)]
            }}
            labelFormatter={(label) => `Downlink Budget: ${label}`}
          />
          <Legend
            wrapperStyle={{ fontSize: 12, paddingTop: 10, color: '#9AADC2', cursor: 'pointer' }}
            iconType="circle"
            onClick={(entry) => handleLegendClick(entry as { dataKey?: unknown })}
          />
          {block.strategies.map((s) => {
            const isRef =
              s.category === 'research_reference' || s.category === 'theoretical_bound'
            const isPrimary = s.strategy_id === 'unet_fp32'
            return (
              <Line
                key={s.strategy_id}
                type="monotone"
                dataKey={s.strategy_id}
                name={s.label}
                hide={Boolean(hiddenSeries[s.strategy_id])}
                stroke={getStrategyColor(s.strategy_id)}
                strokeWidth={isPrimary ? 3 : isRef ? 1.8 : 2}
                strokeDasharray={isRef && highlightReference ? '5 4' : undefined}
                dot={{ r: isPrimary ? 4.5 : 3.2, strokeWidth: 1.5 }}
                activeDot={{ r: 6 }}
                connectNulls
              />
            )
          })}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
