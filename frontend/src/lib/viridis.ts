/** Viridis colormap (matplotlib), 10 stops. Used to encode score / progress, never as decoration. */
export const VIRIDIS = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'] as const

function hex(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** t in [0, 1] → interpolated viridis color as `rgb(...)`. */
export function viridis(t: number): string {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0.5)) * (VIRIDIS.length - 1)
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x))
  const f = x - i
  const a = hex(VIRIDIS[i])
  const b = hex(VIRIDIS[i + 1])
  const c = a.map((v, k) => Math.round(v + (b[k] - v) * f))
  return `rgb(${c[0]} ${c[1]} ${c[2]})`
}

/** Readable text color on top of viridis(t): dark text on the bright (yellow/green) end. */
export function viridisText(t: number): string {
  return t > 0.62 ? '#161936' : '#ffffff'
}

/** Metrics where lower is better (docs/08). */
export const LOWER_IS_BETTER = new Set(['log_loss', 'rmse', 'mae', 'mape', 'rmsle', 'davies_bouldin'])

/**
 * Color range for scores, clipped at the 10th percentile on the "bad" side (like matplotlib's vmin),
 * so a few collapsed models don't flatten the scale for everything else. `clipped` tells the legend.
 */
export function robustRange(scores: number[], metric?: string): { lo: number; hi: number; clipped: boolean } {
  const s = scores.filter(Number.isFinite).sort((a, b) => a - b)
  if (!s.length) return { lo: 0, hi: 0, clipped: false }
  const q = (p: number) => s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))]
  if (metric && LOWER_IS_BETTER.has(metric)) {
    const hi = s.length >= 10 ? q(0.9) : s[s.length - 1]
    return { lo: s[0], hi, clipped: hi < s[s.length - 1] }
  }
  const lo = s.length >= 10 ? q(0.1) : s[0]
  return { lo, hi: s[s.length - 1], clipped: lo > s[0] }
}

/** Relative goodness in [0, 1] of `v` among [lo, hi], respecting metric direction. */
export function goodness(v: number | null | undefined, lo: number, hi: number, metric?: string): number {
  if (v === null || v === undefined || !Number.isFinite(v)) return 0
  if (!(hi > lo)) return 1
  const rel = (v - lo) / (hi - lo)
  const g = metric && LOWER_IS_BETTER.has(metric) ? 1 - rel : rel
  return Math.min(1, Math.max(0, g))
}
