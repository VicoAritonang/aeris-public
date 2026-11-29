import type { Budgets, Usage } from '@/api/types'
import { PHASE_INFO } from '@/lib/glossary'
import { cn, fmt, PHASES } from '@/lib/utils'
import { brand } from '@/lib/brand'

/**
 * Phase ribbon: a thin segment per phase, filled along the brand ramp (navy → cyan) as the run advances,
 * with the phase name under it. The current phase carries a sweeping band of light; hover/focus a
 * segment to read what the phase does.
 */
export function PhaseStepper({ phase, history }: { phase: string; history?: { from: string; to: string; summary: string }[] }) {
  const visited = new Set((history ?? []).flatMap((h) => [h.from, h.to]))
  const shown = PHASES.filter((p) => p !== 'REFINE' || visited.has('REFINE') || phase === 'REFINE')
  const idx = shown.indexOf(phase as never)
  const done = phase === 'DONE'
  const failed = ['FAILED', 'CANCELLED'].includes(phase)
  const lastVisited = failed ? Math.max(...shown.map((p, i) => (visited.has(p) ? i : -1))) : -1
  return (
    <ol className="flex w-full items-start gap-1.5">
      {shown.map((p, i) => {
        const state = done || (idx >= 0 && i < idx) || (failed && i < lastVisited) ? 'done' : p === phase || (failed && i === lastVisited) ? (failed ? 'failed' : 'current') : 'todo'
        const t = i / (shown.length - 1)
        const info = PHASE_INFO[p]
        return (
          <li key={p} tabIndex={0} data-tip={`${info?.title ?? p}: ${info?.what ?? ''}`}
            className={cn('tip group min-w-0 flex-1 outline-none', i === 0 && 'tip-left', i === shown.length - 1 && 'tip-right')}>
            <span className={cn('relative block h-[5px] overflow-hidden rounded-full transition-[background-color] duration-700',
              state === 'todo' && 'bg-[color-mix(in_oklab,var(--fg)_9%,transparent)]', state === 'current' && 'sweep', state === 'failed' && 'bg-err')}
              style={state === 'done' || state === 'current' ? { background: brand(t) } : undefined} />
            <span className={cn('mt-1.5 block truncate text-[11.5px] transition-colors',
              state === 'current' ? 'font-[600] text-fg' : state === 'done' ? 'text-fg/70' : state === 'failed' ? 'font-[600] text-err' : 'text-faint group-hover:text-muted')}>
              {info?.title ?? p}
            </span>
          </li>
        )
      })}
    </ol>
  )
}

/** Small ring meter: label, used/max, ring fills and turns amber/red near the limit. */
function Meter({ label, tip, used, max, unit = '' }: { label: string; tip: string; used: number; max: number; unit?: string }) {
  const f = max > 0 ? Math.min(1, used / max) : 0
  const c = f > 0.9 ? 'var(--err)' : f > 0.7 ? 'var(--warn)' : 'var(--accent)'
  const r = 6.5
  const len = 2 * Math.PI * r
  return (
    <span tabIndex={0} data-tip={`${tip}: ${unit}${fmt(used)} of ${unit}${fmt(max)}`} className="tip tip-right flex items-center gap-2 rounded-lg px-1.5 py-1 outline-none hover:bg-panel2">
      <svg viewBox="0 0 16 16" className="size-4 -rotate-90" aria-hidden>
        <circle cx="8" cy="8" r={r} fill="none" stroke="color-mix(in oklab, var(--fg) 12%, transparent)" strokeWidth="2.2" />
        <circle cx="8" cy="8" r={r} fill="none" stroke={c} strokeWidth="2.2" strokeLinecap="round" strokeDasharray={len} strokeDashoffset={len * (1 - f)}
          style={{ transition: 'stroke-dashoffset .8s cubic-bezier(.2,.8,.2,1), stroke .3s' }} />
      </svg>
      <span className="leading-none">
        <span className="block text-[10.5px] text-muted">{label}</span>
        <span className="mt-0.5 block font-mono text-[11.5px] text-fg tabular-nums">{unit}{fmt(used)}<span className="text-faint">/{unit}{fmt(max)}</span></span>
      </span>
    </span>
  )
}

export function BudgetBar({ used, limits, llmCost }: { used?: Usage; limits?: Budgets; llmCost: number }) {
  if (!used || !limits) return null
  return (
    <div className="flex flex-wrap items-center gap-0.5">
      <Meter label="LLM cost" tip="LLM spend" used={llmCost} max={limits.max_llm_usd} unit="$" />
      <Meter label="Minutes" tip="Wall-clock minutes" used={used.wall_minutes} max={limits.max_wall_minutes} />
      <Meter label="Trials" tip="Models trained" used={used.trials} max={limits.max_trials} />
      <Meter label="Errors" tip="Tool errors" used={used.tool_errors} max={limits.max_tool_errors} />
      <Meter label="Patience" tip="Rounds without improvement" used={used.rounds_without_improvement} max={limits.patience} />
    </div>
  )
}
