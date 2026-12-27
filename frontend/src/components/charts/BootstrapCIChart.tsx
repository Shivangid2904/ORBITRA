import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { BootstrapCIRow } from '../../types/api'
import { formatBudgetPercent } from '../../utils/format'

interface BootstrapCIChartProps {
  rows: BootstrapCIRow[]
  height?: number
}

export function BootstrapCIChart({ rows, height = 240 }: BootstrapCIChartProps) {
  const data = rows.map((row) => ({
    budget: formatBudgetPercent(row.budget_fraction),
    mean: row.mean_difference_pp,
    lower: row.ci_95_lower_pp,
    upper: row.ci_95_upper_pp,
    excludesZero: row.ci_95_lower_pp > 0 || row.ci_95_upper_pp < 0,
  }))

  return (
    <div style={{ width: '100%', height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="rgba(37, 58, 82, 0.55)" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="budget"
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 12 }}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
          />
          <YAxis
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 12 }}
            tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}`}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
            width={44}
          />
          <ReferenceLine y={0} stroke="#9AADC2" strokeDasharray="4 4" />
          <Tooltip
            cursor={{ fill: 'rgba(66, 217, 245, 0.06)' }}
            contentStyle={{
              backgroundColor: '#0D1929',
              borderColor: '#253A52',
              borderRadius: 10,
              fontSize: 12.5,
              color: '#E8F0FA',
            }}
            formatter={(_val: unknown, _name: unknown, props: { payload?: (typeof data)[number] }) => {
              const p = props.payload
              if (!p) return ['—', 'Diff']
              return [
                `${p.mean >= 0 ? '+' : ''}${p.mean.toFixed(2)} pp (95% CI [${p.lower.toFixed(2)}, ${p.upper.toFixed(2)}])`,
                'U-Net − s2cloudless',
              ]
            }}
          />
          <Bar dataKey="mean" radius={[6, 6, 0, 0]} maxBarSize={52}>
            {data.map((entry) => (
              <Cell
                key={entry.budget}
                fill={entry.excludesZero ? '#42D9F5' : '#60748B'}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
