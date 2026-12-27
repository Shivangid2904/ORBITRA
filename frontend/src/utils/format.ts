export function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${value.toFixed(digits)}%`
}

export function formatBudgetPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '—'
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(2)} MB`
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`
  return `${bytes} B`
}

export function formatMegapixels(pixels: number | null | undefined, digits = 1): string {
  if (pixels === null || pixels === undefined || Number.isNaN(pixels)) return '—'
  return `${(pixels / 1e6).toFixed(digits)}M`
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC'
}

export function formatSignedPp(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  const prefix = value > 0 ? '+' : ''
  return `${prefix}${value.toFixed(digits)} pp`
}

export const STRATEGY_COLORS: Record<string, string> = {
  unet_fp32: '#42D9F5',
  s2cloudless: '#8A9CFF',
  brightness: '#F5B971',
  random: '#9AADC2',
  all_clear: '#7BA0C4',
  fifo: '#60748B',
  oracle_greedy: '#A5E6D0',
  fractional_upper_bound: '#C6F6E5',
}

export const STRATEGY_LABELS: Record<string, string> = {
  unet_fp32: 'U-Net FP32',
  s2cloudless: 's2cloudless',
  brightness: 'Brightness',
  random: 'Random (30 seeds)',
  all_clear: 'All-Clear',
  fifo: 'FIFO',
  oracle_greedy: 'Oracle Greedy',
  fractional_upper_bound: 'Fractional Upper Bound',
}

export function normalizeStrategyKey(nameOrId: string): string {
  const lower = nameOrId.toLowerCase().trim()
  if (lower.includes('u-net') || lower === 'unet_fp32' || lower === 'unet') return 'unet_fp32'
  if (lower.includes('s2cloudless')) return 's2cloudless'
  if (lower.includes('brightness')) return 'brightness'
  if (lower.includes('random')) return 'random'
  if (lower.includes('all-clear') || lower === 'all_clear' || lower.includes('all clear')) return 'all_clear'
  if (lower.includes('fifo')) return 'fifo'
  if (lower.includes('oracle')) return 'oracle_greedy'
  if (lower.includes('fractional')) return 'fractional_upper_bound'
  return lower
}

export function getStrategyColor(nameOrId: string): string {
  return STRATEGY_COLORS[normalizeStrategyKey(nameOrId)] ?? '#9AADC2'
}
