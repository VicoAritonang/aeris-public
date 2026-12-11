import { Plot } from '@/components/Plot'
import { plotTheme } from '@/lib/plotTheme'
import { fmt } from '@/lib/utils'

/** Design token value at render time, so charts follow the light/dark theme. */
export function cssVar(name: string, fallback = '#888'): string {
  if (typeof document === 'undefined') return fallback
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
}

function base(height: number, left = 8) {
  const grid = cssVar('--grid', 'rgba(128,128,128,.15)')
  return {
    ...plotTheme(),
    height,
    autosize: true,
    margin: { l: left, r: 16, t: 8, b: 32 },
    showlegend: false,
    xaxis: { gridcolor: grid, zeroline: false, automargin: true, tickfont: { size: 10.5 } },
    yaxis: { gridcolor: 'rgba(0,0,0,0)', zeroline: false, automargin: true, tickfont: { size: 11 } },
    hovermode: 'closest' as const,
  }
}

const CONFIG = { displaylogo: false, responsive: true, displayModeBar: false } as const

/** One horizontal dot-with-error-bar per trial (CV mean ± std); the best trial in the highlight token. */
export function ScoreChart({ rows, metric, best }: {
  rows: { id: string; label: string; mean: number; std?: number | null }[]; metric: string; best?: string | null
}) {
  if (!rows.length) return null
  const accent = cssVar('--accent')
  const hi = cssVar('--best')
  const ink = cssVar('--muted')
  const data = rows.slice().reverse()
  return (
    <Plot
      data={[{
        type: 'scatter', mode: 'markers', orientation: 'h',
        x: data.map((r) => r.mean), y: data.map((r) => r.label),
        error_x: { type: 'data', array: data.map((r) => r.std ?? 0), color: ink, thickness: 1.5, width: 0 },
        marker: { size: 9, color: data.map((r) => (r.id === best ? hi : accent)), line: { width: 2, color: cssVar('--panel', '#fff') } },
        customdata: data.map((r) => [r.std ?? 0, r.id === best ? ' · best' : '']),
        hovertemplate: `%{y}<br>${metric} %{x:.4f} ± %{customdata[0]:.4f}%{customdata[1]}<extra></extra>`,
      }] as never}
      layout={{ ...base(Math.max(140, 26 * data.length + 48)), xaxis: { ...base(0).xaxis, title: { text: `${metric} (CV mean ± std)`, font: { size: 11 } } } } as never}
      useResizeHandler style={{ width: '100%' }} config={CONFIG}
    />
  )
}

/** Horizontal bars, longest at the top (feature importance, missingness). */
export function BarList({ rows, unit, max = 15, valueFormat = '.4f' }: {
  rows: { label: string; value: number; err?: number | null }[]; unit: string; max?: number; valueFormat?: string
}) {
  const data = rows.slice(0, max).reverse()
  if (!data.length) return null
  return (
    <Plot
      data={[{
        type: 'bar', orientation: 'h', x: data.map((r) => r.value), y: data.map((r) => r.label),
        marker: { color: cssVar('--accent'), line: { width: 0 } },
        error_x: data.some((r) => r.err) ? { type: 'data', array: data.map((r) => r.err ?? 0), color: cssVar('--muted'), thickness: 1.2, width: 0 } : undefined,
        hovertemplate: `%{y}: %{x:${valueFormat}} ${unit}<extra></extra>`,
      }] as never}
      layout={{ ...base(Math.max(120, 22 * data.length + 44)), bargap: 0.35, xaxis: { ...base(0).xaxis, title: { text: unit, font: { size: 11 } } } } as never}
      useResizeHandler style={{ width: '100%' }} config={CONFIG}
    />
  )
}

/** Holdout scores with their bootstrap 95% CIs: one row per metric, the CV estimate as a hollow marker. */
export function HoldoutForest({ scores, ci, cv }: {
  scores: Record<string, number | null>; ci: Record<string, (number | null)[]>; cv: Record<string, number | null>
}) {
  const ms = Object.keys(scores).filter((m) => scores[m] !== null && scores[m] !== undefined)
  if (!ms.length) return null
  const y = ms.slice().reverse()
  const x = y.map((m) => scores[m] as number)
  const lo = y.map((m, i) => x[i] - ((ci[m]?.[0] as number | null) ?? x[i]))
  const hi = y.map((m, i) => ((ci[m]?.[1] as number | null) ?? x[i]) - x[i])
  const cvx = y.map((m) => cv[m] ?? null)
  return (
    <Plot
      data={[
        {
          type: 'scatter', mode: 'markers', name: 'holdout', x, y,
          error_x: { type: 'data', symmetric: false, array: hi, arrayminus: lo, color: cssVar('--muted'), thickness: 1.5, width: 4 },
          marker: { size: 10, color: cssVar('--accent'), line: { width: 2, color: cssVar('--panel', '#fff') } },
          hovertemplate: '%{y}: %{x:.4f} (holdout, 95% CI)<extra></extra>',
        },
        {
          type: 'scatter', mode: 'markers', name: 'CV', x: cvx, y,
          marker: { size: 9, symbol: 'circle-open', color: cssVar('--fg'), line: { width: 1.5 } },
          hovertemplate: '%{y}: %{x:.4f} (CV mean)<extra></extra>',
        },
      ] as never}
      layout={{ ...base(Math.max(130, 30 * y.length + 50)), showlegend: true, legend: { orientation: 'h', y: -0.25, font: { size: 11 } } } as never}
      useResizeHandler style={{ width: '100%' }} config={CONFIG}
    />
  )
}

export function fmtNum(v: unknown): string {
  return typeof v === 'number' ? fmt(v, 4) : String(v ?? '—')
}
