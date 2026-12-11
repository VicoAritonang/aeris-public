import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { Sparkles, X } from 'lucide-react'
import type { CSSProperties } from 'react'
import { get } from '@/api/client'
import type { NotebookDoc, RunInfo, SearchNode, StagePanel as Panel } from '@/api/types'
import { Empty, IconButton, Segmented } from '@/components/ui'
import { cn } from '@/lib/utils'
import { Findings, ReportTab, RunPlots } from '@/features/runs/Inspector'
import { Leaderboard } from '@/features/runs/Leaderboard'
import { PipelineFlow } from '@/features/runs/PipelineFlow'
import { CheckRow, STATUS_META } from './cells'
import { ScoreChart } from './charts'
import { CellOutput } from './outputs'

/** run phase -> CRISP-DM stage (mirrors aeris.standards.CRISP_DM) */
const CRISP: Record<string, string> = {
  UNDERSTAND: 'Business understanding', EDA: 'Data understanding', PREPARE: 'Data preparation', BASELINE: 'Modeling',
  SEARCH: 'Modeling', REFINE: 'Modeling', FINALIZE: 'Evaluation', REPORT: 'Deployment',
}

export const PANELS: { id: Panel; label: string }[] = [
  { id: 'quality', label: 'Quality' }, { id: 'data', label: 'Data' }, { id: 'plots', label: 'Plots' },
  { id: 'findings', label: 'Findings' }, { id: 'pipeline', label: 'Pipeline' }, { id: 'leaderboard', label: 'Models' },
  { id: 'report', label: 'Report' },
]

/**
 * The stage beside the notebook (docs/21 §3). The agent opens the panel that shows what it just produced and can
 * `present` a result with a narration; a person can switch panels at any time (that pauses following).
 */
export function StagePanel({ panel, onPanel, onClose, narration, onDismiss, run, doc, pid, rid, trialTick, plotTick }: {
  panel: Panel; onPanel: (p: Panel) => void; onClose: () => void; narration?: string; onDismiss: () => void
  run: RunInfo; doc?: NotebookDoc; pid: string; rid: string; trialTick: number; plotTick: number
}) {
  const nFindings = run.findings?.length ?? 0
  return (
    <aside aria-label="Workspace panel" className="anim-sheet flex h-full min-h-0 flex-col border-l border-border bg-panel">
      <header className="flex items-center gap-2 border-b border-border px-3 py-2">
        <div className="min-w-0 flex-1 overflow-x-auto">
          <Segmented<Panel> size="sm" value={panel} onChange={onPanel}
            items={PANELS.map((p) => ({ id: p.id, label: p.id === 'findings' && nFindings ? <>{p.label}<span className="rounded-full bg-panel2 px-1 text-[10px] tabular-nums">{nFindings}</span></> : p.label }))} />
        </div>
        <IconButton aria-label="close panel" onClick={onClose} className="size-7"><X className="size-4" /></IconButton>
      </header>
      {narration && (
        <div className="anim-pop mx-3 mt-3 flex gap-2 rounded-xl border border-accent/35 bg-accent/[.05] px-3 py-2.5 text-[13px] leading-snug">
          <Sparkles className="mt-0.5 size-4 shrink-0 text-link" />
          <p className="flex-1"><span className="font-[600]">AERIS · </span>{narration}</p>
          <button aria-label="dismiss" onClick={onDismiss} className="self-start text-faint hover:text-fg"><X className="size-3.5" /></button>
        </div>
      )}
      <div key={panel} className="anim-fade min-h-0 flex-1 overflow-auto p-3">
        {panel === 'quality' && <Quality doc={doc} />}
        {panel === 'data' && <DataPanel doc={doc} pid={pid} rid={rid} run={run} />}
        {panel === 'plots' && <RunPlots pid={pid} rid={rid} tick={plotTick} />}
        {panel === 'findings' && <Findings run={run} />}
        {panel === 'pipeline' && <PipelineFlow pid={pid} pipelineId={run.current_pipeline_id} />}
        {panel === 'leaderboard' && <Models pid={pid} rid={rid} metric={run.task?.primary_metric} tick={trialTick} />}
        {panel === 'report' && <ReportTab rid={rid} ready={!!run.report_artifact_id} />}
      </div>
    </aside>
  )
}

function Quality({ doc }: { doc?: NotebookDoc }) {
  if (!doc) return null
  const s = doc.standards_summary
  const stages = [...new Set(doc.standards.map((c) => c.stage))]
  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-border bg-panel2/50 p-3.5">
        <div className="flex items-baseline gap-2">
          <span className="font-mono text-[26px] font-[650] tabular-nums">{s.passed}<span className="text-[15px] text-muted">/{s.applicable}</span></span>
          <span className="text-[12.5px] text-muted">applicable checks pass</span>
        </div>
        <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11.5px]">
          {(['pass', 'warn', 'fail', 'manual', 'pending'] as const).filter((k) => s.counts[k]).map((k) => (
            <span key={k} className={cn('flex items-center gap-1 [&_svg]:size-3.5', STATUS_META[k].cls)}>{STATUS_META[k].icon}{s.counts[k]} {STATUS_META[k].label}</span>
          ))}
        </div>
        <p className="mt-2 text-[11.5px] leading-snug text-faint">Computed from the run record against CRISP-DM, Google's ML Test Score, Model Cards and Datasheets for Datasets. It shows what the evidence covers; it is not a certification.</p>
      </div>
      {stages.map((st) => (
        <div key={st}>
          <div className="eyebrow mb-1 text-faint">{CRISP[st] ?? st} <span className="font-mono normal-case">· {st}</span></div>
          <ul className="divide-y divide-border">{doc.standards.filter((c) => c.stage === st && c.status !== 'na').map((c) => <CheckRow key={c.id} c={c} />)}</ul>
        </div>
      ))}
    </div>
  )
}

function DataPanel({ doc, pid, rid, run }: { doc?: NotebookDoc; pid: string; rid: string; run: RunInfo }) {
  const prof = doc?.sections.flatMap((s) => s.cells).filter((c) => c.tool === 'profile_dataset' && c.status === 'ok').at(-1)
  return (
    <div className="space-y-3">
      {run.dataset_version_id && (
        <Link to="/p/$pid/data/$dsid" params={{ pid, dsid: run.dataset_version_id }} className="text-[12.5px] text-link hover:underline">Open dataset {run.dataset_version_id} →</Link>
      )}
      {prof ? <CellOutput cell={prof} ctx={{ pid, rid }} /> : <Empty title="Not profiled yet">The agent profiles the data at the start of the Explore phase.</Empty>}
    </div>
  )
}

function Models({ pid, rid, metric, tick }: { pid: string; rid: string; metric?: string; tick: number }) {
  const tree = useQuery({ queryKey: ['tree', rid, tick], queryFn: () => get<{ nodes: SearchNode[]; best_trial_id?: string; metric?: string }>(`/api/runs/${rid}/tree`), placeholderData: (p) => p })
  const nodes = (tree.data?.nodes ?? []).filter((n) => n.status === 'ok' && n.cv_mean != null)
  const m = metric ?? tree.data?.metric ?? ''
  const lower = /loss|rmse|mae|mape|rmsle|davies/.test(m)
  const rows = nodes.map((n) => ({ id: n.trial_id, label: `${n.family} · ${n.trial_id.slice(-4)}`, mean: n.cv_mean as number, std: n.cv_std }))
    .sort((a, b) => (lower ? a.mean - b.mean : b.mean - a.mean)).slice(0, 15)
  return (
    <div className="space-y-4" style={{ '--i': 0 } as CSSProperties}>
      {rows.length > 0 && (
        <div className="rounded-xl border border-border bg-panel p-2">
          <div className="px-1.5 pt-1 text-[12.5px] font-[600]">Cross-validated score per trial <span className="font-[400] text-muted">(top 15, best highlighted)</span></div>
          <ScoreChart rows={rows} metric={m} best={tree.data?.best_trial_id} />
        </div>
      )}
      <Leaderboard pid={pid} rid={rid} metric={metric} tick={tick} />
    </div>
  )
}
