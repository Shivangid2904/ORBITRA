import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { getStrategyColor } from '../../utils/format'

export interface BarDatum {
  strategy_id: string
  label: string
  value: number
  category?: string
}

interface StrategyBarChartProps {
  data: BarDatum[]
  height?: number
  yAxisMax?: number
  unit?: string
}

export function StrategyBarChart({
  data,
  height = 300,
  yAxisMax = 100,
  unit = '%',
}: StrategyBarChartProps) {
  return (
    <div style={{ width: '100%', height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 18, left: 4, bottom: 26 }}>
          <CartesianGrid stroke="rgba(37, 58, 82, 0.55)" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="label"
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 11.5 }}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
            interval={0}
            angle={-18}
            textAnchor="end"
          />
          <YAxis
            domain={[0, yAxisMax]}
            stroke="#9AADC2"
            tick={{ fill: '#9AADC2', fontSize: 12 }}
            tickFormatter={(v) => `${v}${unit}`}
            axisLine={{ stroke: '#253A52' }}
            tickLine={false}
            width={48}
          />
          <Tooltip
            cursor={{ fill: 'rgba(66, 217, 245, 0.06)' }}
            contentStyle={{
              backgroundColor: '#0D1929',
              borderColor: '#253A52',
              borderRadius: 10,
              fontSize: 12.5,
              color: '#E8F0FA',
            }}
            formatter={(value: unknown) => {
              const num = typeof value === 'number' ? value : Number(value)
              return [Number.isFinite(num) ? `${num.toFixed(2)}${unit}` : '—', 'Delivered Clear']
            }}
          />
          <Bar dataKey="value" radius={[6, 6, 0, 0]} maxBarSize={54}>
            {data.map((entry) => (
              <Cell key={entry.strategy_id} fill={getStrategyColor(entry.strategy_id)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
