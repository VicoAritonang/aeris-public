import { Check } from 'lucide-react'
import type { CSSProperties } from 'react'
import { TOOL_INFO } from '@/lib/glossary'
import { useCycle } from '@/lib/useCycle'
import { cn } from '@/lib/utils'
import { JobGlyph } from './JobGlyph'

/** The order a typical classification run calls its tools in (docs/06), replayed on the hero. */
const RUN_SEQUENCE = [
  'profile_dataset', 'render_plots', 'analyze_plots', 'check_leakage', 'set_task', 'create_split', 'create_pipeline',
  'train_candidate', 'tune_candidate', 'build_ensemble', 'finalize_model', 'evaluate_holdout', 'export_model', 'generate_report',
]
const TAPE_ROWS = 5

/** A replay of a run's journal: tool calls appear one by one, the newest one plays its job animation. */
export function RunTape({ className }: { className?: string }) {
  const tick = useCycle(RUN_SEQUENCE.length, 1700)
  // the newest row is the one running; the tape wraps around, so it is always full
  const at = Math.max(0, tick) + TAPE_ROWS - 1
  const rows = Array.from({ length: TAPE_ROWS }, (_, k) => RUN_SEQUENCE[(at - TAPE_ROWS + 1 + k) % RUN_SEQUENCE.length])
  return (
    <div className={cn('anim-rise hidden overflow-hidden rounded-2xl border border-white/10 bg-[#0e1014]/75 shadow-[0_30px_60px_-20px_rgb(0_0_0/.8)] backdrop-blur-xl lg:block', className)} style={{ '--i': 7 } as CSSProperties}>
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
        <span className="eyebrow text-muted">Agent journal · example run</span>
        <span className="flex items-center gap-1.5 font-mono text-[11px] text-link"><span className="size-1.5 rounded-full bg-accent anim-blink" />live</span>
      </div>
      <ol className="px-2 py-2">
        {rows.map((tool, k) => {
          const now = k === rows.length - 1
          return (
            <li key={tool} className={cn('flex gap-3 rounded-xl px-2.5 py-2.5', now && 'anim-slide bg-white/[0.05]')}>
              <span className="mt-0.5 grid w-6 shrink-0 place-items-center">
                {now ? <JobGlyph tool={tool} size={15} className="text-fg" /> : <Check className="size-3.5 text-ok" />}
              </span>
              <span className="min-w-0">
                <span className={cn('block font-mono text-[12.5px]', now ? 'text-fg' : 'text-fg/60')}>{tool}</span>
                <span className={cn('mt-0.5 block text-xs leading-snug', now ? 'text-muted' : 'text-muted/60 line-clamp-1')}>{TOOL_INFO[tool]}</span>
              </span>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
