/**
 * The AERIS logo's gradient as a sequential ramp (navy → royal blue → azure → cyan). Encodes progress
 * through a run or a project (phase ribbon, timeline, project steps). Model scores stay on viridis.
 */
export const BRAND = ['#0a2a78', '#0a5fc8', '#12a8f0', '#3ce0f2'] as const

function hex(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** t in [0, 1] → interpolated brand color as `rgb(...)`. */
export function brand(t: number): string {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0.5)) * (BRAND.length - 1)
  const i = Math.min(BRAND.length - 2, Math.floor(x))
  const f = x - i
  const a = hex(BRAND[i])
  const b = hex(BRAND[i + 1])
  const c = a.map((v, k) => Math.round(v + (b[k] - v) * f))
  return `rgb(${c[0]} ${c[1]} ${c[2]})`
}

/** Readable text on brand(t): dark navy on the bright cyan end. */
export function brandText(t: number): string {
  return t > 0.7 ? '#021022' : '#ffffff'
}
