import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from '@tanstack/react-router'
import { ReactFlowProvider } from '@xyflow/react'
import { AlertOctagon, ArrowUpRight, PanelRight, Pause, Play, Square } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { post, get, toastError } from '@/api/client'
import type { RunInfo } from '@/api/types'
import { useRunEvents } from '@/api/ws'
import { Badge, Button, Crumbs, Spinner } from '@/components/ui'
import { runTone } from '@/features/projects/ProjectPage'
import { shortId } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'
import { AgentChat } from './AgentChat'
import { Inspector } from './Inspector'
import { BudgetBar, PhaseStepper } from './PhaseStepper'
import { RunCanvas } from './RunCanvas'
import { stationOf, stationStates, type InspectorTab, type StationId } from './stations'

/**
 * Run cockpit (docs/12 §2): the agent chat docked on the left steers the run; the run itself is a canvas
 * of stations the agent works through; the inspector sheet holds the detailed views.
 */
export function Cockpit() {
  const { pid, rid } = useParams({ strict: false }) as { pid: string; rid: string }
  useRunEvents(rid)
  const qc = useQueryClient()
  const live = useRunStore()
  const run = useQuery({ queryKey: ['run', rid], queryFn: () => get<RunInfo>(`/api/runs/${rid}`), refetchInterval: live.finished ? false : 3000 })
  const [tab, setTab] = useState<InspectorTab | null>(null)
  const [wide, setWide] = useState(false)
  const [focus, setFocus] = useState<{ id: StationId; n: number }>()
  const announced = useRef<string | undefined>(undefined)
  useEffect(() => {
    if (!live.finished) return
    qc.invalidateQueries({ queryKey: ['run', rid] })
    if (announced.current !== rid && live.timeline.length > 0) {
      announced.current = rid
      if (live.finished === 'done') toast.success('Run complete', { description: 'The final model is scored on the holdout and the report is ready.' })
      else toast.warning(`Run ${live.finished}`, { description: 'The best model so far is kept.' })
    }
  }, [live.finished, live.timeline.length, qc, rid])
  const control = useMutation({
    mutationFn: (a: 'pause' | 'resume' | 'cancel') => post(`/api/runs/${rid}/${a}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['run', rid] }),
    onError: toastError,
  })
  const locate = useCallback((phase: string) => setFocus((f) => ({ id: stationOf(phase), n: (f?.n ?? 0) + 1 })), [])
  const closeInspector = useCallback(() => setTab(null), [])
  if (!run.data) return <Spinner label="Opening the run" />
  const r = run.data
  const terminal = ['DONE', 'FAILED', 'CANCELLED'].includes(r.phase)
  const phase = (terminal ? r.phase : live.phase !== 'UNDERSTAND' ? live.phase : r.phase) as string
  const used = live.used ?? r.used
  const limits = live.limits ?? r.budgets
  const states = stationStates(phase, r.phase_history)
  const plotTick = Math.floor(live.timeline.length / 5)
  return (
    <div className="flex h-full">
      <aside className="flex w-[360px] shrink-0 flex-col border-r border-border bg-panel xl:w-[400px]">
        <AgentChat rid={rid} run={r} phase={phase} onLocate={locate} />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="border-b border-border bg-panel px-5 pt-3 pb-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="anim-rise min-w-0">
              <Crumbs>
                <Link to="/p/$pid" params={{ pid }}>Project</Link>
                <span>Run <span className="font-mono">{shortId(rid, 10)}</span></span>
              </Crumbs>
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <h1 className="max-w-[48ch] truncate text-[19px] leading-tight">{r.goal}</h1>
                <Badge>{r.mode}</Badge>
                <Badge tone={runTone(r.status)} dot={!!r.alive}>{r.status}</Badge>
                {!live.connected && !live.finished && <Badge tone="warn">reconnecting…</Badge>}
              </div>
            </div>
            <div className="flex items-center gap-2">
              {r.final_model_version_id && (
                <Link to="/p/$pid/models/$mvid" params={{ pid, mvid: r.final_model_version_id }}
                  className="anim-pop group inline-flex h-7 items-center gap-1 rounded-md bg-accent px-2.5 text-[12.5px] font-[560] text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] transition hover:brightness-110">
                  final model {r.final_model_version_id}<ArrowUpRight className="size-3.5 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                </Link>
              )}
              <Button size="sm" variant={tab ? 'secondary' : 'ghost'} onClick={() => setTab(tab ? null : 'leaderboard')} aria-pressed={!!tab}><PanelRight className="size-3.5" />Inspector</Button>
              {r.status === 'paused' ? (
                <Button size="sm" onClick={() => control.mutate('resume')}><Play className="size-3.5" />Resume</Button>
              ) : (
                <Button size="sm" disabled={!r.alive} onClick={() => control.mutate('pause')}><Pause className="size-3.5" />Pause</Button>
              )}
              <Button size="sm" variant="danger" disabled={!r.alive} onClick={() => control.mutate('cancel')}><Square className="size-3" />Cancel</Button>
            </div>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-2">
            <div className="min-w-[340px] flex-1"><PhaseStepper phase={phase} history={r.phase_history} /></div>
            <BudgetBar used={used} limits={limits} llmCost={Math.max(live.llmCost, used?.llm_usd ?? 0)} />
          </div>
          {r.error && <div className="anim-pop mt-3 flex items-center gap-2 rounded-lg border border-err/30 bg-err/8 px-3 py-2 text-[13px] text-err"><AlertOctagon className="size-4 shrink-0" />{r.error}</div>}
        </header>
        <div className="relative min-h-0 flex-1 bg-canvas">
          <ReactFlowProvider>
            <RunCanvas run={r} pid={pid} rid={rid} phase={phase} states={states} timeline={live.timeline} trialTick={live.trialTick}
              onOpen={setTab} focus={focus} />
          </ReactFlowProvider>
          {tab && (
            <Inspector run={r} pid={pid} rid={rid} tab={tab} onTab={setTab} onClose={closeInspector} wide={wide} onWide={() => setWide(!wide)}
              trialTick={live.trialTick} plotTick={plotTick} />
          )}
        </div>
      </div>
    </div>
  )
}
