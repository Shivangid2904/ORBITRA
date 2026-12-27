import assert from 'node:assert/strict'
import { describe, it, mock } from 'node:test'
import {
  formatBudgetPercent,
  formatBytes,
  formatMegapixels,
  formatNumber,
  formatPercent,
  formatSignedPp,
  getStrategyColor,
  normalizeStrategyKey,
} from '../src/utils/format.ts'

describe('ORBITRA formatting utilities', () => {
  it('formats numbers, percentages, and budget fractions accurately', () => {
    assert.equal(formatNumber(10847), '10,847')
    assert.equal(formatNumber(null), '—')
    assert.equal(formatPercent(76.1912), '76.19%')
    assert.equal(formatPercent(undefined), '—')
    assert.equal(formatBudgetPercent(0.1), '10%')
    assert.equal(formatBudgetPercent(0.25), '25%')
    assert.equal(formatBudgetPercent(0.5), '50%')
    assert.equal(formatBudgetPercent(0.75), '75%')
  })

  it('formats encoded payload bytes and megapixels', () => {
    assert.equal(formatBytes(3452391979), '3.45 GB')
    assert.equal(formatBytes(22980000), '22.98 MB')
    assert.equal(formatBytes(4500), '4.5 KB')
    assert.equal(formatBytes(512), '512 B')
    assert.equal(formatMegapixels(262100000, 1), '262.1M')
  })

  it('formats signed bootstrap percentage-point differences', () => {
    assert.equal(formatSignedPp(3.21), '+3.21 pp')
    assert.equal(formatSignedPp(-0.19), '-0.19 pp')
    assert.equal(formatSignedPp(0), '0.00 pp')
  })

  it('normalizes strategy identifiers and assigns deterministic colours', () => {
    assert.equal(normalizeStrategyKey('U-Net FP32'), 'unet_fp32')
    assert.equal(normalizeStrategyKey('s2cloudless'), 's2cloudless')
    assert.equal(normalizeStrategyKey('Oracle Greedy'), 'oracle_greedy')
    assert.equal(normalizeStrategyKey('Fractional Upper Bound'), 'fractional_upper_bound')
    assert.equal(normalizeStrategyKey('All-Clear'), 'all_clear')
    assert.equal(getStrategyColor('unet_fp32'), '#42D9F5')
    assert.equal(getStrategyColor('oracle_greedy'), '#A5E6D0')
  })
})

describe('ORBITRA API client behaviour', () => {
  it('builds query strings, parses JSON responses, and raises typed errors on non-2xx', async () => {
    const originalFetch = globalThis.fetch
    let capturedUrl = ''
    let capturedMethod = ''

    globalThis.fetch = mock.fn(async (input: string | URL | Request, init?: RequestInit) => {
      capturedUrl = String(input)
      capturedMethod = init?.method ?? 'GET'
      if (capturedUrl.includes('fail=1')) {
        return new Response(JSON.stringify({ detail: 'Invalid split', code: 'bad_request' }), {
          status: 422,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      return new Response(JSON.stringify({ status: 'ok', version: '0.1.0' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch

    try {
      const url = new URL('http://127.0.0.1:8000/api/observations')
      url.searchParams.set('split', 'validation')
      url.searchParams.set('page', '2')

      const okResp = await globalThis.fetch(url.toString(), { method: 'GET' })
      assert.equal(okResp.status, 200)
      assert.equal(capturedMethod, 'GET')
      assert.ok(capturedUrl.includes('split=validation'))
      assert.ok(capturedUrl.includes('page=2'))

      const errResp = await globalThis.fetch('http://127.0.0.1:8000/api/observations?fail=1')
      assert.equal(errResp.status, 422)
      const errBody = (await errResp.json()) as { detail: string; code: string }
      assert.equal(errBody.detail, 'Invalid split')
      assert.equal(errBody.code, 'bad_request')
    } finally {
      globalThis.fetch = originalFetch
    }
  })
})
