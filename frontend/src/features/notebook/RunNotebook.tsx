import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from '@tanstack/react-router'
import { ReactFlowProvider } from '@xyflow/react'
import { AlertOctagon, ArrowUpRight, BookOpenText, Crosshair, Download, Map as MapIcon, PanelRight, Pause, Play, ShieldCheck, Square } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { authUrl, get, post, toastError } from '@/api/client'
import type { Approval, NotebookCell, NotebookDoc, RunInfo, StagePanel as Panel } from '@/api/types'
import { useRunEvents } from '@/api/ws'
import { Badge, Button, Crumbs, Segmented, Spinner } from '@/components/ui'
import { runTone } from '@/features/projects/ProjectPage'
import { ApprovalCard } from '@/features/runs/AgentChat'
import { Inspector } from '@/features/runs/Inspector'
import { BudgetBar, PhaseStepper } from '@/features/runs/PhaseStepper'
import { RunCanvas } from '@/features/runs/RunCanvas'
import { stationOf, stationStates, type InspectorTab, type StationId } from '@/features/runs/stations'
import { MODE_INFO } from '@/lib/glossary'
import { cn, PHASES, shortId } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'
import { GateCard, phaseColor, QuestionCard, Section } from './cells'
import { CommandBar, type Mode, type ToolDraft } from './CommandBar'
import { StagePanel } from './StagePanel'

const TERMINAL = ['DONE', 'FAILED', 'CANCELLED']

/**
 * The run as a live notebook (docs/21): the agent writes it cell by cell and drives the workspace (which cell is
 * in view, which panel is open), stops at review gates for a person's sign-off, and a person can steer, ask,
 * annotate or run their own cells at any time. The canvas view remains one toggle away.
 */
export function RunNotebook() {
  const { pid, rid } = useParams({ strict: false }) as { pid: string; rid: string }
  useRunEvents(rid)
  const qc = useQueryClient()
  const live = useRunStore()
  const run = useQuery({ queryKey: ['run', rid], queryFn: () => get<RunInfo>(`/api/runs/${rid}`), refetchInterval: live.finished ? false : 3000 })
  const doc = useQuery({ queryKey: ['notebook', rid], queryFn: () => get<NotebookDoc>(`/api/runs/${rid}/notebook`), placeholderData: (p) => p })
  const [view, setView] = useState<'notebook' | 'canvas'>('notebook')
  const [follow, setFollow] = useState(true)
  const [panel, setPanel] = useState<Panel>('quality')
  const [panelOpen, setPanelOpen] = useState(true)
  const [narration, setNarration] = useState<string>()
  const [mode, setMode] = useState<Mode>('instruct')
  const [draft, setDraft] = useState<ToolDraft>()
  const scroller = useRef<HTMLDivElement>(null)
  const pendingFocus = useRef<string | undefined>(undefined)

  // the notebook document follows the event stream (debounced: a burst of events is one refetch)
  useEffect(() => {
    const t = setTimeout(() => qc.invalidateQueries({ queryKey: ['notebook', rid] }), 350)
    return () => clearTimeout(t)
  }, [live.bookTick, qc, rid])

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

  const scrollTo = useCallback((id: string) => {
    const el = document.getElementById(id)
    if (!el) return false
    el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    return true
  }, [])

  // the agent drives the workspace: follow its cursor, open the panels it asks for
  useEffect(() => {
    const u = live.ui
    if (!u || !follow) return
    if (u.action === 'focus_cell' && u.callId) {
      if (!scrollTo(`cell-${u.callId}`)) pendingFocus.current = u.callId
    } else if (u.action === 'focus_gate' && u.approvalId) {
      setTimeout(() => scrollTo(`gate-${u.approvalId}`), 120)
    } else if ((u.action === 'open_panel' || u.action === 'present') && u.panel) {
      setPanel(u.panel)
      setPanelOpen(true)
      if (u.action === 'present' && u.narration) setNarration(u.narration)
    }
  }, [live.ui, follow, scrollTo])
  useEffect(() => {
    if (follow && pendingFocus.current && scrollTo(`cell-${pendingFocus.current}`)) pendingFocus.current = undefined
  }, [doc.data, follow, scrollTo])

  const control = useMutation({
    mutationFn: (a: 'pause' | 'resume' | 'cancel') => post(`/api/runs/${rid}/${a}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['run', rid] }),
    onError: toastError,
  })
  const answer = useMutation({
    mutationFn: (t: string) => post(`/api/runs/${rid}/messages`, { text: t }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['run', rid] }); qc.invalidateQueries({ queryKey: ['notebook', rid] }) },
    onError: toastError,
  })
  const r = run.data
  const approvals = useQuery({
    queryKey: ['approvals', rid, live.proposals.length], queryFn: () => get<Approval[]>(`/api/runs/${rid}/approvals`),
    enabled: !!r && r.mode === 'copilot', refetchInterval: r?.mode === 'copilot' ? 3000 : false,
  })
  const rerun = useCallback((c: NotebookCell) => {
    setDraft((d) => ({ tool: c.tool ?? 'write_note', input: (c.input ?? {}) as Record<string, unknown>, n: (d?.n ?? 0) + 1 }))
    setMode('tool')
  }, [])
  const userScrolled = useCallback(() => setFollow(false), [])
  const [tab, setTab] = useState<InspectorTab | null>(null)
  const [focus, setFocus] = useState<{ id: StationId; n: number }>()
  const closeInspector = useCallback(() => setTab(null), [])

  const sections = doc.data?.sections ?? []
  const openGates = live.gates
  if (!r) return <Spinner label="Opening the run" />
  const terminal = TERMINAL.includes(r.phase)
  const phase = (terminal ? r.phase : live.phase !== 'UNDERSTAND' ? live.phase : r.phase) as string
  const used = live.used ?? r.used
  const limits = live.limits ?? r.budgets
  const plotTick = Math.floor(live.timeline.length / 5)
  const questions = r.pending_questions ?? []
  const copilot = (approvals.data ?? []).filter((a) => !(a.rationale ?? '').startsWith('[gate:'))
  const needsYou = openGates.length + questions.length + copilot.length
  return (
    <div className="flex h-full min-w-0 flex-col">
      <header className="border-b border-border bg-panel px-5 pt-3 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="anim-rise min-w-0">
            <Crumbs>
              <Link to="/p/$pid" params={{ pid }}>Project</Link>
              <span>Run <span className="font-mono">{shortId(rid, 10)}</span></span>
            </Crumbs>
            <div className="mt-1 flex flex-wrap items-center gap-2">
              <h1 className="max-w-[48ch] truncate text-[19px] leading-tight">{r.goal}</h1>
              <span title={MODE_INFO[r.mode]?.what}><Badge>{MODE_INFO[r.mode]?.label ?? r.mode}</Badge></span>
              <Badge tone={runTone(r.status)} dot={!!r.alive}>{r.status === 'awaiting_approval' ? 'waiting for you' : r.status}</Badge>
              {!live.connected && !live.finished && <Badge tone="warn">reconnecting…</Badge>}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {r.final_model_version_id && (
              <Link to="/p/$pid/models/$mvid" params={{ pid, mvid: r.final_model_version_id }}
                className="anim-pop group inline-flex h-7 items-center gap-1 rounded-md bg-accent px-2.5 text-[12.5px] font-[560] text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] transition hover:brightness-110">
                final model<ArrowUpRight className="size-3.5" />
              </Link>
            )}
            <Segmented<'notebook' | 'canvas'> size="sm" value={view} onChange={setView}
              items={[{ id: 'notebook', label: <><BookOpenText />Notebook</> }, { id: 'canvas', label: <><MapIcon />Canvas</> }]} />
            <a href={authUrl(`/api/runs/${rid}/notebook.ipynb`)} title="Download as a Jupyter notebook that replays every step">
              <Button size="sm" variant="ghost"><Download className="size-3.5" />.ipynb</Button>
            </a>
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

      {view === 'canvas' ? (
        <div className="relative min-h-0 flex-1 bg-canvas">
          <ReactFlowProvider>
            <RunCanvas run={r} pid={pid} rid={rid} phase={phase} states={stationStates(phase, r.phase_history)} timeline={live.timeline} trialTick={live.trialTick}
              onOpen={setTab} focus={focus} />
          </ReactFlowProvider>
          {tab && <Inspector run={r} pid={pid} rid={rid} tab={tab} onTab={setTab} onClose={closeInspector} wide={false} onWide={() => {}} trialTick={live.trialTick} plotTick={plotTick} />}
          <button onClick={() => setFocus((f) => ({ id: stationOf(phase), n: (f?.n ?? 0) + 1 }))} className="glass absolute bottom-4 left-4 flex h-8 items-center gap-1.5 rounded-full border border-border px-3 text-[12px]"><Crosshair className="size-3.5" />Current stage</button>
        </div>
      ) : (
        <div className="flex min-h-0 flex-1">
          <Outline doc={doc.data} phase={phase} needsYou={needsYou} onJump={(id) => { setFollow(false); scrollTo(id) }} />
          <div className="relative flex min-w-0 flex-1 flex-col bg-canvas">
            <div ref={scroller} onWheel={userScrolled} onTouchMove={userScrolled} className="min-h-0 flex-1 overflow-y-auto">
              <div className="mx-auto max-w-[860px] space-y-8 px-6 pt-6 pb-10">
                {sections.length === 0 && (doc.isLoading ? <Spinner label="Loading the notebook" /> : <div className="py-10 text-center text-[13px] text-muted">The agent is starting. Cells appear here as it works.</div>)}
                {sections.map((s, i) => <Section key={s.id} s={s} ctx={{ pid, rid }} active={!terminal && i === sections.length - 1} onRerun={rerun} />)}
                {needsYou > 0 && (
                  <div id="needs-you" className="space-y-3">
                    {openGates.map((g) => <GateCard key={g.approval_id} g={g} rid={rid} />)}
                    {questions.map((q) => <QuestionCard key={q.question_id} q={q} onAnswer={(t) => answer.mutate(t)} />)}
                    {copilot.map((a) => <ApprovalCard key={a.id} rid={rid} a={a} />)}
                  </div>
                )}
              </div>
            </div>
            <div className="shrink-0 px-6 pb-4">
              <div className="mx-auto max-w-[860px]">
                <div className="mb-2 flex items-center gap-2">
                  {!follow && r.alive && (
                    <button onClick={() => { setFollow(true); const run = document.querySelector('[data-running]'); run?.scrollIntoView({ behavior: 'smooth', block: 'center' }) }}
                      className="anim-pop flex h-7 items-center gap-1.5 rounded-full border border-accent/40 bg-panel px-3 text-[12px] font-[560] text-link shadow-sm hover:bg-panel2">
                      <Crosshair className="size-3.5" />Follow the agent
                    </button>
                  )}
                  {follow && r.alive && <span className="flex items-center gap-1.5 text-[11.5px] text-muted"><span className="anim-blink size-1.5 rounded-full bg-accent" />Following the agent · scroll to take over</span>}
                  {needsYou > 0 && (
                    <button onClick={() => { setFollow(false); scrollTo('needs-you') }} className="ml-auto flex h-7 items-center gap-1.5 rounded-full bg-accent px-3 text-[12px] font-[600] text-accent-fg shadow-sm">
                      <ShieldCheck className="size-3.5" />{needsYou} waiting for you
                    </button>
                  )}
                  {!panelOpen && <Button size="sm" variant="ghost" className={cn(needsYou === 0 && 'ml-auto')} onClick={() => setPanelOpen(true)}><PanelRight className="size-3.5" />Panel</Button>}
                </div>
                <CommandBar rid={rid} run={r} mode={mode} onMode={setMode} draft={draft} onPause={() => control.mutate('pause')} />
              </div>
            </div>
          </div>
          {panelOpen && (
            <div className="hidden w-[min(460px,38vw)] shrink-0 lg:block">
              <StagePanel panel={panel} onPanel={(p) => { setPanel(p); setNarration(undefined) }} onClose={() => setPanelOpen(false)}
                narration={narration} onDismiss={() => setNarration(undefined)} run={r} doc={doc.data} pid={pid} rid={rid}
                trialTick={live.trialTick} plotTick={plotTick} />
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function Outline({ doc, phase, needsYou, onJump }: { doc?: NotebookDoc; phase: string; needsYou: number; onJump: (id: string) => void }) {
  const sections = doc?.sections ?? []
  const seen = new Set(sections.map((x) => x.phase))
  const s = doc?.standards_summary
  const k = PHASES.indexOf(phase as never)
  return (
    <nav aria-label="Notebook outline" className="hidden w-[232px] shrink-0 flex-col gap-4 overflow-y-auto border-r border-border bg-panel px-3 py-4 xl:flex">
      <div>
        <div className="eyebrow mb-1.5 px-1.5 text-faint">Notebook</div>
        <ol className="space-y-0.5">
          {sections.map((x) => (
            <li key={x.id}>
              <button onClick={() => onJump(`sec-${x.id}`)} className="flex w-full items-center gap-2 rounded-lg px-1.5 py-1.5 text-left text-[13px] transition-colors hover:bg-panel2">
                <span className="size-2 shrink-0 rounded-full" style={{ background: phaseColor(x.phase) }} />
                <span className="min-w-0 flex-1 truncate">{x.title}</span>
                <span className="font-mono text-[10.5px] text-faint">{x.n_tools}</span>
              </button>
            </li>
          ))}
          {PHASES.filter((p, i) => !seen.has(p) && i > k && p !== 'REFINE').map((p) => (
            <li key={p} className="flex items-center gap-2 px-1.5 py-1.5 text-[13px] text-faint"><span className="size-2 rounded-full border border-border-strong" />{p.charAt(0) + p.slice(1).toLowerCase()}</li>
          ))}
        </ol>
      </div>
      {s && (
        <div className="rounded-xl border border-border bg-panel2/50 px-3 py-2.5">
          <div className="text-[11.5px] text-muted">Quality checklist</div>
          <div className="font-mono text-[18px] font-[650] tabular-nums">{s.passed}<span className="text-[12px] text-muted">/{s.applicable} pass</span></div>
          <div className="mt-1.5 flex h-1.5 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--fg)_8%,transparent)]">
            <span className="bg-ok" style={{ width: `${(s.passed / Math.max(1, s.applicable)) * 100}%` }} />
          </div>
        </div>
      )}
      {doc && doc.mode === 'assisted' && (
        <div>
          <div className="eyebrow mb-1.5 px-1.5 text-faint">Review gates</div>
          <ul className="space-y-1 px-1.5 text-[12.5px]">
            {doc.gates.map((g) => {
              const done = doc.gates_passed.includes(g)
              return <li key={g} className="flex items-center gap-2"><ShieldCheck className={cn('size-3.5', done ? 'text-ok' : 'text-faint')} /><span className={done ? '' : 'text-muted'}>{g === 'framing' ? 'Problem framing' : g === 'data' ? 'Data readiness' : 'Model selection'}</span></li>
            })}
          </ul>
          {needsYou > 0 && <button onClick={() => onJump('needs-you')} className="mt-2 w-full rounded-lg bg-accent/10 px-2 py-1.5 text-[12px] font-[560] text-link">{needsYou} waiting for you →</button>}
        </div>
      )}
    </nav>
  )
}
