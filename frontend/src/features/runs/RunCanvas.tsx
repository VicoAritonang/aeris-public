import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import {
  applyNodeChanges, Background, BackgroundVariant, Handle, Panel, Position, ReactFlow, useNodesInitialized, useReactFlow, useViewport, ViewportPortal,
  type Edge, type Node, type NodeChange, type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { ArrowUpRight, Boxes, Check, Crosshair, Database, FileText, Lock, Maximize2, Minus, Plus, ScanSearch, ShieldCheck, Target, Workflow, X } from 'lucide-react'
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { get } from '@/api/client'
import type { Artifact, DatasetVersion, RunInfo, Trial } from '@/api/types'
import { JobGlyph } from '@/components/JobGlyph'
import { Badge, CountUp, OrbitLoader } from '@/components/ui'
import { PHASE_INFO } from '@/lib/glossary'
import { cn, fmt, fmtScore } from '@/lib/utils'
import { goodness, robustRange, viridis } from '@/lib/viridis'
import type { TimelineItem } from '@/stores/runStore'
import { LINKS, station, STATIONS, stationOf, type InspectorTab, type Station, type StationId, type StationState } from './stations'

interface Ctx {
  run: RunInfo
  pid: string
  rid: string
  trialTick: number
  plotTick: number
  open: (tab: InspectorTab) => void
}
const CanvasCtx = createContext<Ctx | null>(null)
const useCanvas = () => useContext(CanvasCtx)!

type StationData = { station: Station; index: number; state: StationState; activity: TimelineItem[] }
type StationNode = Node<StationData, 'station'>

const ICON: Record<StationId, ReactNode> = {
  data: <Database />, task: <Target />, explore: <ScanSearch />, prepare: <Workflow />, models: <Boxes />, final: <ShieldCheck />, report: <FileText />,
}
const OPEN_LABEL: Partial<Record<StationId, string>> = {
  task: 'Findings', explore: 'Plots', prepare: 'Pipeline', models: 'Leaderboard', final: 'Leaderboard', report: 'Read report',
}

/**
 * The run as a canvas the agent works on: one station per stage, connected in order. The station the
 * agent is on glows and plays its job animation, an "AERIS" cursor glides to it, and the camera follows
 * unless the user takes over (pan/zoom). Click a station to open its inspector view.
 */
export function RunCanvas({ run, pid, rid, phase, states, timeline, trialTick, onOpen, focus }: {
  run: RunInfo; pid: string; rid: string; phase: string; states: Record<StationId, StationState>; timeline: TimelineItem[]
  trialTick: number; onOpen: (tab: InspectorTab) => void; focus?: { id: StationId; n: number }
}) {
  const rf = useReactFlow()
  const ready = useNodesInitialized()
  const [follow, setFollow] = useState(true)
  const running = [...timeline].reverse().find((t) => t.status === 'running')
  const activeId = (Object.entries(states).find(([, s]) => s === 'active' || s === 'failed')?.[0] as StationId | undefined)
  const cursorAt: StationId | undefined = run.alive ? (running ? stationOf(running.phase) : activeId) : undefined

  const built = useMemo<StationNode[]>(() => STATIONS.map((s, i) => ({
    id: s.id, type: 'station', position: { x: s.x, y: s.y }, draggable: true,
    data: { station: s, index: i, state: states[s.id], activity: timeline.filter((t) => s.phases.includes(t.phase)).slice(-3) },
  })), [states, timeline])
  const [nodes, setNodes] = useState<StationNode[]>(built)
  useEffect(() => {
    setNodes((prev) => built.map((n) => {
      const p = prev.find((o) => o.id === n.id)
      return p ? { ...p, data: n.data } : n
    }))
  }, [built])

  const edges = useMemo<Edge[]>(() => LINKS.map((l) => {
    const t = states[l.target]
    const live = t === 'active'
    return {
      id: `${l.source}-${l.target}`, source: l.source, target: l.target, type: 'smoothstep', animated: live,
      sourceHandle: l.h === 'rl' ? 'r' : 'b', targetHandle: l.h === 'rl' ? 'l' : 't', pathOptions: { borderRadius: 20 },
      style: {
        stroke: live ? 'var(--accent)' : t === 'todo' ? 'var(--border-strong)' : 'color-mix(in oklab, var(--accent) 50%, var(--border-strong))',
        strokeWidth: live ? 2 : 1.5, strokeDasharray: t === 'todo' ? '2 6' : undefined,
      },
    }
  }), [states])

  const focusOn = (id: StationId, tight = false) => {
    const k = STATIONS.findIndex((s) => s.id === id)
    const ids = tight ? [id] : STATIONS.slice(Math.max(0, k - 1), k + 2).map((s) => s.id)
    rf.fitView({ nodes: ids.map((x) => ({ id: x })), duration: 900, padding: tight ? 0.45 : 0.18, maxZoom: tight ? 1.15 : 1 })
  }
  useEffect(() => {
    if (ready && follow && activeId) focusOn(activeId)
    else if (ready && follow && run.phase === 'DONE') rf.fitView({ duration: 900, padding: 0.12 })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, follow, activeId, run.phase])
  useEffect(() => {
    if (focus && ready) {
      setFollow(false)
      focusOn(focus.id, true)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus?.n, ready])

  const ctx: Ctx = { run, pid, rid, trialTick, plotTick: Math.floor(timeline.length / 5), open: onOpen }
  const at = cursorAt ? station(cursorAt) : undefined
  return (
    <CanvasCtx.Provider value={ctx}>
      <ReactFlow<StationNode> className="run-canvas" nodes={nodes} edges={edges} nodeTypes={NODE_TYPES}
        onNodesChange={(ch: NodeChange<StationNode>[]) => setNodes((ns) => applyNodeChanges(ch, ns))}
        onNodeClick={(_, n) => { const t = station(n.id as StationId).tab; if (t) onOpen(t) }}
        onMoveStart={(e) => { if (e) setFollow(false) }}
        fitView fitViewOptions={{ padding: 0.14 }} minZoom={0.3} maxZoom={1.8} nodesConnectable={false} elementsSelectable={false}
        proOptions={{ hideAttribution: true }}>
        <Background variant={BackgroundVariant.Dots} gap={22} size={1.3} color="var(--grid)" />
        {at && <AgentCursor x={at.x + at.w - 120} y={at.y - 3} tool={running?.tool} pulse={running?.callId} />}
        <Panel position="top-center"><StatusPill run={run} phase={phase} tool={running?.tool} /></Panel>
        <Panel position="bottom-left"><Toolbar follow={follow} onFollow={() => setFollow(!follow)} /></Panel>
      </ReactFlow>
    </CanvasCtx.Provider>
  )
}

function StationCard({ data }: NodeProps<StationNode>) {
  const { station: s, state, index, activity } = data
  const info = PHASE_INFO[s.phases[0]]
  const active = state === 'active'
  const runningTool = activity.find((a) => a.status === 'running')?.tool
  const label = OPEN_LABEL[s.id]
  return (
    <div style={{ width: s.w }}
      className={cn('relative cursor-pointer rounded-2xl border bg-panel text-left transition-[border-color,box-shadow,opacity,background-color] duration-500',
        state === 'active' && 'border-accent/50 shadow-[0_0_0_5px_color-mix(in_oklab,var(--accent)_12%,transparent),var(--sh-lg)]',
        state === 'done' && 'border-border shadow-md hover:border-border-strong',
        state === 'todo' && 'border-dashed border-border-strong bg-[color-mix(in_oklab,var(--panel)_55%,transparent)] opacity-70 hover:opacity-100',
        state === 'failed' && 'border-err/50 shadow-md')}>
      <Handle type="target" position={Position.Left} id="l" isConnectable={false} />
      <Handle type="target" position={Position.Top} id="t" isConnectable={false} />
      <Handle type="source" position={Position.Right} id="r" isConnectable={false} />
      <Handle type="source" position={Position.Bottom} id="b" isConnectable={false} />
      {active && <span aria-hidden className="sweep absolute inset-x-8 -top-px h-px rounded-full bg-accent/30" />}
      <div className="flex items-center gap-3 px-4 pt-4 pb-3">
        <span className={cn('grid size-10 shrink-0 place-items-center rounded-xl border transition-colors duration-500 [&>svg]:size-[18px]',
          active ? 'border-accent/30 bg-accent/10 text-fg' : state === 'done' ? 'border-border bg-panel2 text-fg/80' : 'border-border bg-panel2 text-faint')}>
          {active ? <JobGlyph tool={runningTool} phase={s.phases[0] ?? 'UNDERSTAND'} size={22} /> : ICON[s.id]}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-[10.5px] text-faint tabular-nums">{String(index + 1).padStart(2, '0')}</span>
            <StateChip state={state} />
          </div>
          <div className="mt-0.5 truncate text-[15px] font-[620] tracking-[-0.016em]">{s.title}</div>
        </div>
      </div>
      {(active || state === 'todo') && info && <p className="-mt-1 px-4 pb-3 text-[12.5px] leading-snug text-muted">{info.what}</p>}
      <StationBody id={s.id} state={state} />
      {activity.length > 0 && state !== 'todo' && (
        <ul className="space-y-1.5 border-t border-border px-4 py-3">
          {activity.map((a) => (
            <li key={a.callId} className="anim-fade flex items-start gap-2 text-[12px]">
              <span className="mt-[3px] grid size-3.5 shrink-0 place-items-center">
                {a.status === 'running' ? <OrbitLoader className="size-3.5" /> : a.status === 'ok' ? <Check className="size-3.5 text-ok" /> : <X className="size-3.5 text-err" />}
              </span>
              <span className="min-w-0">
                <span className="font-mono text-[11.5px] text-fg/90">{a.tool}</span>
                <span className="block truncate text-muted">{a.status === 'running' ? a.progressMsg ?? 'running…' : a.error ? a.error.code : a.summary}</span>
              </span>
            </li>
          ))}
        </ul>
      )}
      {label && state !== 'todo' && (
        <div className="flex items-center justify-between rounded-b-2xl border-t border-border px-4 py-2.5 text-[12.5px] text-muted transition-colors hover:bg-panel2/70 hover:text-fg">
          {label}<ArrowUpRight className="size-3.5" />
        </div>
      )}
    </div>
  )
}

const NODE_TYPES = { station: StationCard }

function StateChip({ state }: { state: StationState }) {
  if (state === 'active') return <Badge tone="accent" dot>Working</Badge>
  if (state === 'done') return <span className="flex items-center gap-1 text-[11.5px] font-[540] text-ok"><Check className="size-3" />Done</span>
  if (state === 'failed') return <Badge tone="err">Stopped</Badge>
  return <span className="text-[11.5px] text-faint">Queued</span>
}

/** Facts about a station, all read from run data (never from LLM text). */
function StationBody({ id, state }: { id: StationId; state: StationState }) {
  const { run, pid, rid, trialTick, plotTick } = useCanvas()
  const row = 'flex items-center justify-between gap-3 text-[12.5px]'
  const k = 'text-muted'
  const v = 'truncate font-mono text-[12px] text-fg'
  if (id === 'data') return <DataFacts pid={pid} dsid={run.dataset_version_id} />
  if (id === 'task') {
    if (!run.task) return null
    return (
      <div className="space-y-1.5 border-t border-border px-4 py-3">
        <div className={row}><span className={k}>Task</span><span className={v}>{run.task.task_type}</span></div>
        <div className={row}><span className={k}>Target</span><span className={v}>{run.task.target ?? '—'}</span></div>
        <div className={row}><span className={k}>Metric</span><span className={v}>{run.task.primary_metric}</span></div>
      </div>
    )
  }
  if (id === 'explore') return state === 'todo' ? null : <ExploreFacts run={run} pid={pid} rid={rid} tick={plotTick} />
  if (id === 'prepare') {
    if (!run.split_id && !run.current_pipeline_id) return null
    return (
      <div className="flex flex-wrap gap-1.5 border-t border-border px-4 py-3">
        {run.split_id && <Badge tone="ok"><Lock className="size-3" />holdout locked</Badge>}
        {run.current_pipeline_id && <PipelineChip pid={pid} id={run.current_pipeline_id} />}
      </div>
    )
  }
  if (id === 'models') return state === 'todo' ? null : <ModelFacts run={run} pid={pid} rid={rid} tick={trialTick} />
  if (id === 'final') return <FinalFacts run={run} pid={pid} />
  if (id === 'report') {
    return run.report_artifact_id
      ? <div className="border-t border-border px-4 py-3 text-[12.5px] text-muted">Written from the run records. Every number comes from the data.</div>
      : null
  }
  return null
}

function DataFacts({ pid, dsid }: { pid: string; dsid?: string | null }) {
  const q = useQuery({ queryKey: ['dataset', dsid], queryFn: () => get<DatasetVersion>(`/api/projects/${pid}/datasets/${dsid}`), enabled: !!dsid, staleTime: 60_000 })
  if (!q.data) return null
  return (
    <div className="space-y-1.5 border-t border-border px-4 py-3">
      <div className="truncate text-[13px] font-[560]">{q.data.name}</div>
      <div className="flex items-baseline gap-1.5 text-[12.5px] text-muted">
        <span className="font-mono text-fg tabular-nums">{q.data.n_rows.toLocaleString()}</span>rows
        <span className="text-faint">×</span>
        <span className="font-mono text-fg tabular-nums">{q.data.n_cols}</span>columns
      </div>
      <Link to="/p/$pid/data/$dsid" params={{ pid, dsid: q.data.id }} onClick={(e) => e.stopPropagation()}
        className="nodrag inline-flex items-center gap-1 text-[12px] text-link hover:underline">Open dataset<ArrowUpRight className="size-3" /></Link>
    </div>
  )
}

function ExploreFacts({ run, pid, rid, tick }: { run: RunInfo; pid: string; rid: string; tick: number }) {
  const plots = useQuery({ queryKey: ['artifacts', pid, rid, 'plot', tick], queryFn: () => get<Artifact[]>(`/api/projects/${pid}/artifacts?kind=plot&run_id=${rid}`) })
  const f = run.findings ?? []
  const n = (s: string) => f.filter((x) => x.severity === s).length
  return (
    <div className="grid grid-cols-3 gap-2 border-t border-border px-4 py-3">
      <Fact label="plots" value={plots.data?.length ?? 0} />
      <Fact label="findings" value={f.length} />
      <Fact label="critical" value={n('critical')} tone={n('critical') ? 'text-err' : undefined} />
    </div>
  )
}

function Fact({ label, value, tone }: { label: string; value: number; tone?: string }) {
  return (
    <div>
      <div className={cn('display text-[19px] leading-none tabular-nums', tone)}><CountUp value={value} /></div>
      <div className="mt-1 text-[11.5px] text-muted">{label}</div>
    </div>
  )
}

function PipelineChip({ pid, id }: { pid: string; id: string }) {
  const q = useQuery({ queryKey: ['pipeline', id], queryFn: () => get<{ version: number; steps_json: unknown[] }>(`/api/projects/${pid}/pipelines/${id}`) })
  return <Badge>pipeline{q.data ? ` v${q.data.version} · ${q.data.steps_json.length} steps` : ''}</Badge>
}

function ModelFacts({ run, pid, rid, tick }: { run: RunInfo; pid: string; rid: string; tick: number }) {
  const q = useQuery({
    queryKey: ['trials', pid, rid, tick],
    queryFn: () => get<Trial[]>(`/api/projects/${pid}/trials?sort=cv_desc&run_id=${rid}`),
    placeholderData: (p) => p,
  })
  const m = run.task?.primary_metric ?? q.data?.[0]?.primary_metric ?? ''
  const trials = q.data ?? []
  const ok = trials.filter((t) => t.status === 'ok' && t.cv_mean !== null && t.cv_mean !== undefined && t.family !== 'dummy')
  const { lo, hi } = robustRange(ok.map((t) => t.cv_mean as number), m)
  const top = ok.slice(0, 4)
  return (
    <div className="border-t border-border px-4 py-3">
      <div className="mb-3 flex items-end justify-between gap-4">
        <div className="flex gap-6">
          <Fact label="trials" value={trials.length} />
          <Fact label="families" value={new Set(trials.map((t) => t.family)).size} />
        </div>
        {top[0] && (
          <div className="text-right">
            <div className="display text-[19px] leading-none tabular-nums"><CountUp value={top[0].cv_mean} /></div>
            <div className="mt-1 text-[11.5px] text-muted">best CV {m}</div>
          </div>
        )}
      </div>
      {top.length > 0 ? (
        <ol className="space-y-1.5">
          {top.map((t, i) => {
            const g = goodness(t.cv_mean, lo, hi, m)
            return (
              <li key={t.id} className="anim-fade grid grid-cols-[18px_1fr_120px_96px] items-center gap-2 text-[12.5px]">
                <span className="font-mono text-[11px] text-faint">{i + 1}</span>
                <span className="truncate font-[540]">{t.family}</span>
                <span className="h-1.5 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--fg)_8%,transparent)]">
                  <span className="anim-grow block h-full rounded-full" style={{ width: `${12 + g * 88}%`, background: viridis(g) }} />
                </span>
                <span className="text-right font-mono text-[11.5px] text-muted tabular-nums">{fmtScore(t.cv_mean, t.cv_std).split(' ± ')[0]}</span>
              </li>
            )
          })}
        </ol>
      ) : <div className="text-[12.5px] text-muted">The first models are training…</div>}
    </div>
  )
}

function FinalFacts({ run, pid }: { run: RunInfo; pid: string }) {
  const pm = run.task?.primary_metric
  if (!run.final_model_version_id) return null
  return (
    <div className="border-t border-border px-4 py-3">
      {run.holdout && pm ? (
        <>
          <div className="text-[11.5px] text-muted">holdout {pm}</div>
          <div className="display mt-0.5 text-[30px] leading-none tabular-nums"><CountUp value={run.holdout.scores[pm]} /></div>
          <div className="mt-1.5 font-mono text-[11px] text-muted">95% CI [{run.holdout.ci95[pm]?.map((x) => fmt(x)).join(', ')}]</div>
          <div className="mt-2"><Badge tone={run.holdout.gap_ok ? 'ok' : 'warn'}>CV ↔ holdout gap {run.holdout.gap_ok ? 'ok' : 'flagged'}</Badge></div>
        </>
      ) : <div className="flex items-center gap-2 text-[12.5px] text-muted"><JobGlyph tool="evaluate_holdout" size={16} />Scoring on the holdout…</div>}
      <Link to="/p/$pid/models/$mvid" params={{ pid, mvid: run.final_model_version_id }} onClick={(e) => e.stopPropagation()}
        className="nodrag mt-3 inline-flex h-8 items-center gap-1.5 rounded-lg bg-accent px-3 text-[12.5px] font-[560] text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] transition hover:brightness-110">
        Open model card<ArrowUpRight className="size-3.5" />
      </Link>
    </div>
  )
}

/** The agent's presence on the canvas: a labelled cursor that glides to the station it works on. */
function AgentCursor({ x, y, tool, pulse }: { x: number; y: number; tool?: string; pulse?: string }) {
  const { zoom } = useViewport()
  return (
    <ViewportPortal>
      <div className="pointer-events-none absolute top-0 left-0 z-[1000]"
        style={{ transform: `translate(${x}px, ${y}px)`, transition: 'transform 1.1s cubic-bezier(.2,.8,.2,1)' }}>
        <div style={{ transform: `scale(${1 / zoom})`, transformOrigin: '0 0' }}>
          <div className="anim-float relative">
            {pulse && <span key={pulse} aria-hidden className="absolute -top-2.5 -left-2.5 size-5 rounded-full bg-accent" style={{ animation: 'ripple 1s ease-out 1 forwards' }} />}
            <svg width="18" height="20" viewBox="0 0 18 20" className="relative drop-shadow-[0_2px_4px_rgb(0_0_0/.35)]">
              <path d="M1.5 1.5 L16 9.2 L9.4 10.6 L6.3 17.8 Z" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.5" strokeLinejoin="round" />
            </svg>
            {/* the label rides in the empty band above the station row, so it never covers a card */}
            <div className="absolute -top-[26px] left-3 flex items-center gap-1 whitespace-nowrap">
              <span className="rounded-full rounded-bl-[4px] bg-accent px-2 py-[4px] text-[11px] leading-none font-[620] text-accent-fg shadow-md">AERIS</span>
              {tool && <span key={tool} className="anim-pop glass rounded-full border border-border px-2 py-[3px] font-mono text-[10.5px] leading-none text-fg shadow-sm">{tool}</span>}
            </div>
          </div>
        </div>
      </div>
    </ViewportPortal>
  )
}

function StatusPill({ run, phase, tool }: { run: RunInfo; phase: string; tool?: string }) {
  const info = PHASE_INFO[phase]
  const done = run.phase === 'DONE'
  const stopped = run.phase === 'FAILED' || run.phase === 'CANCELLED'
  return (
    <div key={`${phase}-${run.status}`} className="anim-pop glass mt-1 flex h-9 items-center gap-2.5 rounded-full border border-border px-3.5 text-[12.5px] shadow-md">
      {run.alive ? <OrbitLoader className="size-4" /> : done ? <Check className="size-4 text-ok" /> : stopped ? <X className="size-4 text-err" /> : <span className="size-2 rounded-full bg-warn" />}
      {run.alive ? (
        <span className="text-muted">Working on <b className="font-[600] text-fg">{info?.title ?? phase}</b>{tool && <span className="ml-1.5 font-mono text-[11.5px]">· {tool}</span>}</span>
      ) : done ? <span><b className="font-[600]">Run complete.</b> <span className="text-muted">Every station is done.</span></span>
        : stopped ? <span className="text-muted">Run {run.phase.toLowerCase()}</span> : <span className="text-muted">Run {run.status}</span>}
    </div>
  )
}

function Toolbar({ follow, onFollow }: { follow: boolean; onFollow: () => void }) {
  const rf = useReactFlow()
  const { zoom } = useViewport()
  const btn = 'grid size-8 place-items-center rounded-lg text-muted transition-colors hover:bg-panel2 hover:text-fg [&>svg]:size-4'
  return (
    <div className="glass flex items-center gap-0.5 rounded-xl border border-border p-1 shadow-md">
      <button className={btn} aria-label="zoom out" onClick={() => rf.zoomOut({ duration: 250 })}><Minus /></button>
      <span className="w-11 text-center font-mono text-[11px] text-muted tabular-nums">{Math.round(zoom * 100)}%</span>
      <button className={btn} aria-label="zoom in" onClick={() => rf.zoomIn({ duration: 250 })}><Plus /></button>
      <button className={btn} aria-label="fit canvas" onClick={() => rf.fitView({ duration: 600, padding: 0.12 })}><Maximize2 /></button>
      <span className="mx-1 h-5 w-px bg-border" />
      <button onClick={onFollow} aria-pressed={follow}
        className={cn('flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[12.5px] font-[540] transition-colors [&>svg]:size-3.5', follow ? 'bg-accent/12 text-link' : 'text-muted hover:bg-panel2 hover:text-fg')}>
        <Crosshair />Follow agent
      </button>
    </div>
  )
}
