import { describe, expect, it } from 'vitest'
import { MODE_INFO, PHASE_INFO, TOOL_INFO } from '@/lib/glossary'
import { brand, brandText } from '@/lib/brand'
import { reportUrl } from '@/lib/report'
import { PHASE_SCENE, sceneFor, TOOL_SCENE } from '@/lib/scenes'
import { PHASES } from '@/lib/utils'
import { goodness, robustRange, viridis, viridisText } from '@/lib/viridis'

describe('viridis', () => {
  it('hits the colormap ends and clamps', () => {
    expect(viridis(0)).toBe('rgb(68 1 84)')
    expect(viridis(1)).toBe('rgb(253 231 37)')
    expect(viridis(-3)).toBe(viridis(0))
    expect(viridis(9)).toBe(viridis(1))
    expect(viridis(Number.NaN)).toBe(viridis(0.5))
  })
  it('uses dark text on the bright end', () => {
    expect(viridisText(0.1)).toBe('#ffffff')
    expect(viridisText(0.9)).toBe('#161936')
  })
})

describe('goodness', () => {
  it('respects metric direction', () => {
    expect(goodness(0.9, 0.5, 0.9, 'f1_macro')).toBe(1)
    expect(goodness(0.5, 0.5, 0.9, 'f1_macro')).toBe(0)
    expect(goodness(0.5, 0.5, 0.9, 'rmse')).toBe(1)
  })
  it('handles flat ranges, missing and out-of-range values', () => {
    expect(goodness(0.7, 0.7, 0.7, 'rmse')).toBe(1)
    expect(goodness(null, 0, 1)).toBe(0)
    expect(goodness(2, 0, 1)).toBe(1)
    expect(goodness(-1, 0, 1)).toBe(0)
  })
})

describe('glossary', () => {
  it('explains every phase and mode', () => {
    for (const p of PHASES) expect(PHASE_INFO[p]?.what).toBeTruthy()
    expect(Object.keys(MODE_INFO)).toEqual(['auto', 'assisted', 'copilot', 'manual'])
  })
  it('explains the core agent tools (names from docs/07)', () => {
    for (const t of ['profile_dataset', 'render_plots', 'analyze_plots', 'check_leakage', 'set_task', 'create_split', 'train_candidate', 'tune_candidate', 'evaluate_holdout', 'finalize_model', 'export_model', 'generate_report'])
      expect(TOOL_INFO[t]).toBeTruthy()
  })
})

describe('robustRange', () => {
  it('clips the bad tail at the 10th percentile only with enough trials', () => {
    const s = [0.167, 0.2, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.97]
    expect(robustRange(s, 'f1_macro')).toEqual({ lo: 0.2, hi: 0.97, clipped: true })
    expect(robustRange([0.1, 0.9], 'f1_macro')).toEqual({ lo: 0.1, hi: 0.9, clipped: false })
    expect(robustRange([...s].reverse(), 'rmse').lo).toBe(0.167)
  })
})

describe('report images', () => {
  it('maps local plot paths to the artifact API', () => {
    expect(reportUrl('C:/Users/x/aeris-workspace/projects/p/plots/pt_01abc.png')).toBe('/api/artifacts/pt_01abc')
    expect(reportUrl(String.raw`C:\ws\plots\pt_9z.png`)).toBe('/api/artifacts/pt_9z')
    expect(reportUrl('https://example.com/a.png')).toBe('https://example.com/a.png')
  })
})

describe('job animations', () => {
  it('has a scene for every agent tool except the bookkeeping ones', () => {
    const generic = new Set(['ask_user', 'advance_phase', 'finish', 'run_python'])
    for (const t of Object.keys(TOOL_INFO)) {
      if (!generic.has(t)) expect(TOOL_SCENE[t], t).toBeTruthy()
    }
  })
  it('falls back from tool to phase to the orbit loader', () => {
    expect(sceneFor('train_candidate', 'EDA')).toBe('train')
    expect(sceneFor('ask_user', 'EDA')).toBe('plot')
    expect(sceneFor('ask_user')).toBe('orbit')
    for (const p of PHASES) expect(PHASE_SCENE[p]).toBeTruthy()
  })
})

describe('brand ramp', () => {
  it('runs from the logo navy to its cyan and clamps', () => {
    expect(brand(0)).toBe('rgb(10 42 120)')
    expect(brand(1)).toBe('rgb(60 224 242)')
    expect(brand(5)).toBe(brand(1))
    expect(brandText(0.2)).toBe('#ffffff')
    expect(brandText(0.95)).toBe('#021022')
  })
})
