import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** 3 significant digits, the UI default (docs/12 §4). */
export function fmt(v: unknown, digits = 3): string {
  if (v === null || v === undefined || v === '') return '—'
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return '—'
    if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v)
    const a = Math.abs(v)
    if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2)
    return Number(v.toPrecision(digits + (a >= 1 ? Math.floor(Math.log10(a)) : 0))).toString()
  }
  return String(v)
}

export function fmtScore(mean?: number | null, std?: number | null): string {
  if (mean === null || mean === undefined) return '—'
  return std === null || std === undefined ? mean.toFixed(4) : `${mean.toFixed(4)} ± ${std.toFixed(4)}`
}

export function shortId(id?: string | null, n = 6): string {
  return id ? id.slice(-n) : '—'
}

export function timeAgo(iso?: string | null): string {
  if (!iso) return ''
  const d = (Date.now() - new Date(iso.endsWith('Z') || iso.includes('+') ? iso : iso + 'Z').getTime()) / 1000
  if (d < 60) return `${Math.max(0, Math.floor(d))}s ago`
  if (d < 3600) return `${Math.floor(d / 60)}m ago`
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`
  return `${Math.floor(d / 86400)}d ago`
}

export const PHASES = ['UNDERSTAND', 'EDA', 'PREPARE', 'BASELINE', 'SEARCH', 'REFINE', 'FINALIZE', 'REPORT'] as const
