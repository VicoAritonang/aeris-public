import { useQuery } from '@tanstack/react-query'
import { ExternalLink, Maximize2, Minimize2, X } from 'lucide-react'
import { useEffect, type CSSProperties } from 'react'
import { authUrl, get } from '@/api/client'
import type { Artifact, RunInfo } from '@/api/types'
import { Markdown } from '@/components/Markdown'
import { PlotCard } from '@/components/PlotView'
import { Badge, Button, Empty, IconButton, Segmented, Skeleton, Spinner } from '@/components/ui'
import { cn } from '@/lib/utils'
import { Leaderboard } from './Leaderboard'
import { PipelineFlow } from './PipelineFlow'
import { SearchTree } from './SearchTree'
import type { InspectorTab } from './stations'

const TITLES: Record<InspectorTab, string> = {
  leaderboard: 'Leaderboard', tree: 'Search tree', pipeline: 'Pipeline', plots: 'Plots', findings: 'Findings', report: 'Report',
}

/** Sheet over the canvas with the detailed views of a run. Esc closes it. */
export function Inspector({ run, pid, rid, tab, onTab, onClose, wide, onWide, trialTick, plotTick }: {
  run: RunInfo; pid: string; rid: string; tab: InspectorTab; onTab: (t: InspectorTab) => void; onClose: () => void
  wide: boolean; onWide: () => void; trialTick: number; plotTick: number
}) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [onClose])
  const nFindings = run.findings?.length ?? 0
  return (
    <aside aria-label="Inspector"
      className={cn('anim-sheet absolute top-3 right-3 bottom-3 z-20 flex flex-col overflow-hidden rounded-2xl border border-border bg-panel shadow-lg transition-[width] duration-300 ease-out',
        wide ? 'w-[calc(100%-24px)]' : 'w-[min(760px,calc(100%-24px))]')}>
      <header className="flex items-center gap-3 border-b border-border px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="text-[12px] text-muted">Inspector</div>
          <h2 className="truncate text-[17px] leading-tight">{TITLES[tab]}</h2>
        </div>
        <IconButton aria-label={wide ? 'shrink inspector' : 'expand inspector'} onClick={onWide}>{wide ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}</IconButton>
        <IconButton aria-label="close inspector" onClick={onClose}><X className="size-4" /></IconButton>
      </header>
      <div className="overflow-x-auto border-b border-border px-4 py-2.5">
        <Segmented<InspectorTab> value={tab} onChange={onTab} items={[
          { id: 'leaderboard', label: 'Leaderboard' }, { id: 'tree', label: 'Search tree' }, { id: 'pipeline', label: 'Pipeline' },
          { id: 'plots', label: 'Plots' }, { id: 'findings', label: <>Findings{nFindings > 0 && <span className="rounded-full bg-panel2 px-1.5 text-[10.5px] tabular-nums">{nFindings}</span>}</> },
          { id: 'report', label: 'Report' }]} />
      </div>
      <div key={tab} className="anim-fade min-h-0 flex-1 overflow-auto p-4">
        {tab === 'leaderboard' && <Leaderboard pid={pid} rid={rid} metric={run.task?.primary_metric} tick={trialTick} />}
        {tab === 'tree' && <SearchTree rid={rid} pid={pid} tick={trialTick} />}
        {tab === 'pipeline' && <PipelineFlow pid={pid} pipelineId={run.current_pipeline_id} />}
        {tab === 'plots' && <RunPlots pid={pid} rid={rid} tick={plotTick} />}
        {tab === 'findings' && <Findings run={run} />}
        {tab === 'report' && <ReportTab rid={rid} ready={!!run.report_artifact_id} />}
      </div>
    </aside>
  )
}

export function RunPlots({ pid, rid, tick }: { pid: string; rid: string; tick: number }) {
  const q = useQuery({ queryKey: ['artifacts', pid, rid, 'plot', tick], queryFn: () => get<Artifact[]>(`/api/projects/${pid}/artifacts?kind=plot&run_id=${rid}`) })
  if (!q.data) return <div className="grid gap-4 xl:grid-cols-2">{[0, 1].map((i) => <Skeleton key={i} className="h-80" />)}</div>
  if (!q.data.length) return <Empty title="No plots yet">The agent renders and reads the EDA plots in the Explore phase; diagnostics and SHAP plots follow later.</Empty>
  return <div className="stagger grid gap-4 xl:grid-cols-2">{q.data.map((a, i) => <PlotCard key={a.id} artifact={a} style={{ '--i': Math.min(i, 10) } as CSSProperties} />)}</div>
}

export function Findings({ run }: { run: RunInfo }) {
  const f = run.findings ?? []
  if (!f.length) return <Empty title="No findings yet">Findings are facts about your data the agent must act on or explain, e.g. sorted rows, leakage or class imbalance.</Empty>
  return (
    <ul className="stagger space-y-2.5">
      {f.map((x, i) => (
        <li key={x.id} style={{ '--i': i } as CSSProperties} className="relative overflow-hidden rounded-xl border border-border bg-panel p-4 pl-5 text-sm shadow-sm">
          <span aria-hidden className={cn('absolute top-0 bottom-0 left-0 w-[3px]', x.severity === 'critical' ? 'bg-err' : x.severity === 'warn' ? 'bg-warn' : 'bg-border-strong')} />
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={x.severity === 'critical' ? 'err' : x.severity === 'warn' ? 'warn' : 'neutral'}>{x.severity}</Badge>
            <Badge tone={x.status === 'open' ? 'accent' : 'ok'}>{x.status}</Badge>
            <span className="ml-auto font-mono text-[11px] text-faint">{x.source} · {x.id}</span>
          </div>
          <div className="mt-2 text-[14px] leading-snug">{x.statement}</div>
          {x.evidence && <div className="mt-1.5 text-[12.5px] text-muted"><span className="font-[560] text-fg/80">Evidence</span> · {x.evidence}</div>}
          {x.note && <div className="mt-1 text-[12.5px] text-ok"><span className="font-[560]">Resolution</span> · {x.note}</div>}
        </li>))}
    </ul>
  )
}

export function ReportTab({ rid, ready }: { rid: string; ready: boolean }) {
  const q = useQuery({ queryKey: ['report', rid], queryFn: () => get<string>(`/api/runs/${rid}/report?format=md`), enabled: ready })
  if (!ready) return <Empty title="The report comes at the end">It is written in the Report phase. Every number in it is pulled from the run data, never typed by the LLM.</Empty>
  if (!q.data) return <Spinner />
  return (
    <div>
      <div className="mb-4 flex flex-wrap gap-2">
        <a href={authUrl(`/api/runs/${rid}/report/download?format=html`)}><Button size="sm" variant="secondary">Download HTML</Button></a>
        <a href={authUrl(`/api/runs/${rid}/report/download?format=md`)}><Button size="sm" variant="secondary">Download Markdown</Button></a>
        <a href={authUrl(`/api/runs/${rid}/report`)} target="_blank" rel="noreferrer"><Button size="sm" variant="ghost"><ExternalLink className="size-3.5" />Open full report</Button></a>
      </div>
      <article className="anim-rise rounded-xl border border-border bg-panel p-7 shadow-sm"><Markdown>{q.data}</Markdown></article>
    </div>
  )
}
