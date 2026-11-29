import { PHASE_INFO } from '@/lib/glossary'
import { useCycle } from '@/lib/useCycle'
import { cn, PHASES } from '@/lib/utils'
import { JobGlyph } from './JobGlyph'

/* REFINE is optional (docs/06), so the walkthrough shows the seven phases every run goes through */
const STEPS = PHASES.filter((p) => p !== 'REFINE')
const STEP_MS = 1800

/**
 * "How a run works": the phases as a rail. A signal travels along it; the phase it is on plays its job
 * animation and lights up, the ones behind it stay lit, the ones ahead wait.
 */
export function HowItWorks() {
  const at = useCycle(STEPS.length, STEP_MS)
  const progress = at < 0 ? 1 : at / (STEPS.length - 1)
  return (
    <div className="relative">
      {/* rail (md and up): the lit part grows with the signal */}
      <div aria-hidden className="absolute top-[27px] right-[calc(100%/14)] left-[calc(100%/14)] hidden h-px bg-border md:block">
        <div className="h-full origin-left bg-accent transition-transform duration-700 ease-out" style={{ transform: `scaleX(${progress})` }} />
      </div>
      <ol className="relative grid gap-x-3 gap-y-6 sm:grid-cols-2 md:grid-cols-7">
        {STEPS.map((p, i) => {
          const info = PHASE_INFO[p]
          const state = at < 0 || i < at ? 'done' : i === at ? 'now' : 'next'
          return (
            <li key={p} className="flex gap-4 md:flex-col md:items-center md:gap-0 md:text-center">
              <span className={cn('relative grid size-14 shrink-0 place-items-center rounded-full border bg-bg transition-colors duration-500',
                state === 'now' ? 'border-accent text-fg' : state === 'done' ? 'border-fg/30 text-fg/80' : 'border-border text-muted/60')}>
                {state === 'now' && <span aria-hidden className="anim-ring absolute inset-0 rounded-full" />}
                <JobGlyph phase={p} size={26} still={state !== 'now'} />
              </span>
              <span className="min-w-0 md:mt-4">
                <span className="flex items-baseline gap-2 md:justify-center">
                  <span className={cn('font-mono text-[11px] tabular-nums transition-colors', state === 'now' ? 'text-link' : 'text-muted')}>{String(i + 1).padStart(2, '0')}</span>
                  <span className="text-[15px] font-[620] tracking-[-0.016em]">{info.title}</span>
                </span>
                <span className="mt-1.5 block text-[13px] leading-snug text-muted md:mx-auto md:max-w-[22ch]">{info.what}</span>
              </span>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
