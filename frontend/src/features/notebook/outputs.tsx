import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { useState, type ReactNode } from 'react'
import { get } from '@/api/client'
import type { NotebookCell } from '@/api/types'
import { Markdown } from '@/components/Markdown'
import { PlotView } from '@/components/PlotView'
import { Badge, Skeleton, severityTone } from '@/components/ui'
import { cn, fmt, shortId } from '@/lib/utils'
import { BarList, HoldoutForest, fmtNum } from './charts'

type Out = Record<string, unknown>
type Ctx = { pid: string; rid: string }

/** Full output of a cell (the journal holds a trimmed copy; the full one is fetched when the cell renders). */
export function useCellOutput(rid: string, cell: NotebookCell) {
  return useQuery({
    queryKey: ['cell-output', rid, cell.call_id],
    queryFn: () => get<Out>(`/api/runs/${rid}/cells/${cell.call_id}/output`),
    enabled: cell.status === 'ok' && !!cell.has_full_output,
    staleTime: Infinity,
    placeholderData: (cell.output ?? undefined) as Out | undefined,
  })
}

const arr = <T,>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : [])
const obj = (v: unknown): Out => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Out) : {})

/** Rich view of a finished tool cell; tools without a dedicated view fall back to key facts + JSON. */
export function CellOutput({ cell, ctx }: { cell: NotebookCell; ctx: Ctx }) {
  const q = useCellOutput(ctx.rid, cell)
  const out = q.data
  if (!out) return q.isLoading ? <Skeleton className="h-24" /> : null
  const view = VIEWS[cell.tool ?? '']?.(out, ctx, cell)
  return view ?? <Facts out={out} />
}

const VIEWS: Record<string, (o: Out, c: Ctx, cell: NotebookCell) => ReactNode> = {
  load_dataset: (o) => <Facts out={o} keys={['dataset_version_id', 'n_rows', 'n_cols', 'name']} />,
  clean_dataset: (o) => <Facts out={o} />,
  profile_dataset: (o) => <ProfileView p={obj(o.profile)} />,
  render_plots: (o) => <Plots refs={arr(o.plots)} />,
  diagnose_trial: (o) => (
    <div className="space-y-3">
      <Plots refs={arr(o.plots)} />
      {arr<string>(obj(o.summary).suggestions).length > 0 && <Bullets items={arr<string>(obj(o.summary).suggestions)} />}
    </div>
  ),
  analyze_plots: (o) => <AnalysisView a={obj(o.analysis)} mode={String(o.mode ?? '')} />,
  check_leakage: (o) => <LeakageView r={obj(o.report)} />,
  set_task: (o) => <TaskView o={o} />,
  create_split: (o) => <SplitView o={o} />,
  preview_pipeline: (o) => <PreviewView o={o} />,
  train_candidate: (o, c) => <TrialView o={o} ctx={c} />,
  build_ensemble: (o, c) => <TrialView o={o} ctx={c} />,
  tune_candidate: (o, c) => <TrialView o={obj(o.best) && Object.keys(obj(o.best)).length ? obj(o.best) : o} ctx={c} />,
  explain_model: (o) => <ExplainView o={o} />,
  evaluate_holdout: (o) => <HoldoutView o={o} />,
  finalize_model: (o, c) => <FinalView o={o} ctx={c} />,
  export_model: (o) => <ExportView o={o} />,
  generate_report: (_o, c) => <ReportLink rid={c.rid} />,
  consult_knowledge: (o) => <KnowledgeView o={o} />,
  ask_user: (o) => <Facts out={o} />,
  present: () => null,
  write_note: () => null,
}

function Facts({ out, keys }: { out: Out; keys?: string[] }) {
  const [open, setOpen] = useState(false)
  const ks = (keys ?? Object.keys(out)).filter((k) => out[k] !== null && out[k] !== undefined && typeof out[k] !== 'object').slice(0, 8)
  return (
    <div className="space-y-2">
      {ks.length > 0 && (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-[12.5px] sm:grid-cols-3">
          {ks.map((k) => (
            <div key={k} className="min-w-0"><dt className="text-[11px] text-faint">{k.replace(/_/g, ' ')}</dt><dd className="truncate font-mono text-fg/90" title={String(out[k])}>{fmtNum(out[k])}</dd></div>
          ))}
        </dl>
      )}
      <button onClick={() => setOpen(!open)} className="text-[11.5px] text-link hover:underline">{open ? 'Hide' : 'Show'} raw output</button>
      {open && <pre className="max-h-72 overflow-auto rounded-lg border border-border bg-panel2 p-2.5 font-mono text-[11px] leading-relaxed">{JSON.stringify(out, null, 1)}</pre>}
    </div>
  )
}

function Bullets({ items, tone }: { items: string[]; tone?: string }) {
  return <ul className={cn('list-disc space-y-1 pl-5 text-[13px] leading-snug', tone)}>{items.map((x, i) => <li key={i}>{x}</li>)}</ul>
}

function Kpis({ items }: { items: { label: string; value: ReactNode; tone?: string }[] }) {
  return (
    <div className="flex flex-wrap gap-2">
      {items.map((k) => (
        <div key={k.label} className="min-w-[96px] rounded-lg border border-border bg-panel2/60 px-3 py-2">
          <div className="text-[11px] text-faint">{k.label}</div>
          <div className={cn('font-mono text-[15px] font-[600] tabular-nums', k.tone)}>{k.value}</div>
        </div>
      ))}
    </div>
  )
}

type PlotRef = { plot_id: string; kind: string; caption?: string; plotly_json_path?: string | null }

function Plots({ refs }: { refs: PlotRef[] }) {
  const [i, setI] = useState(0)
  if (!refs.length) return null
  const cur = refs[Math.min(i, refs.length - 1)]
  return (
    <figure className="overflow-hidden rounded-xl border border-border bg-panel">
      <div className="flex gap-1 overflow-x-auto border-b border-border px-2 py-1.5">
        {refs.map((r, k) => (
          <button key={r.plot_id} onClick={() => setI(k)}
            className={cn('shrink-0 rounded-md px-2 py-1 text-[11.5px] capitalize transition-colors', k === i ? 'bg-panel2 font-[560] text-fg' : 'text-muted hover:text-fg')}>
            {r.kind.replace(/_/g, ' ')}
          </button>
        ))}
      </div>
      <div className="p-2"><PlotView artifact={{ id: cur.plot_id, meta_json: { kind: cur.kind, caption: cur.caption, plotly_json_path: cur.plotly_json_path } }} height={340} /></div>
      {cur.caption && <figcaption className="border-t border-border bg-panel2/50 px-3 py-2 text-[12px] leading-relaxed text-muted">{cur.caption}</figcaption>}
    </figure>
  )
}

function ProfileView({ p }: { p: Out }) {
  const cols = arr<Out>(p.columns)
  const missing = cols.filter((c) => Number(c.missing_pct) > 0).map((c) => ({ label: String(c.name), value: Number(c.missing_pct) }))
    .sort((a, b) => b.value - a.value)
  const warnings = arr<string>(p.warnings)
  return (
    <div className="space-y-3">
      <Kpis items={[
        { label: 'rows', value: fmtNum(p.n_rows) }, { label: 'columns', value: fmtNum(p.n_cols) },
        { label: 'duplicate rows', value: fmtNum(p.duplicate_rows), tone: Number(p.duplicate_rows) > 0 ? 'text-warn' : undefined },
        { label: 'columns with missing', value: missing.length, tone: missing.length ? 'text-warn' : undefined },
      ]} />
      <div className="max-h-72 overflow-auto rounded-lg border border-border">
        <table className="w-full text-left text-[12px]">
          <thead className="sticky top-0 bg-panel2 text-[11px] text-muted"><tr>{['column', 'type', 'missing %', 'unique', 'mean', 'min', 'max'].map((h) => <th key={h} className="px-2.5 py-1.5 font-[560]">{h}</th>)}</tr></thead>
          <tbody>
            {cols.map((c) => (
              <tr key={String(c.name)} className="border-t border-border">
                <td className="px-2.5 py-1 font-mono">{String(c.name)}</td>
                <td className="px-2.5 py-1 text-muted">{String(c.type)}</td>
                <td className={cn('px-2.5 py-1 font-mono tabular-nums', Number(c.missing_pct) > 0 && 'text-warn')}>{fmt(c.missing_pct as number, 2)}</td>
                <td className="px-2.5 py-1 font-mono tabular-nums">{fmtNum(c.unique)}</td>
                <td className="px-2.5 py-1 font-mono tabular-nums">{c.mean !== undefined ? fmtNum(c.mean) : ''}</td>
                <td className="px-2.5 py-1 font-mono tabular-nums">{c.min !== undefined ? fmtNum(c.min) : ''}</td>
                <td className="px-2.5 py-1 font-mono tabular-nums">{c.max !== undefined ? fmtNum(c.max) : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {missing.length > 0 && <div><div className="mb-1 text-[12px] font-[560]">Missing values by column</div><BarList rows={missing} unit="% missing" valueFormat=".1f" /></div>}
      {warnings.length > 0 && <Bullets items={warnings} tone="text-warn" />}
    </div>
  )
}

function AnalysisView({ a, mode }: { a: Out; mode: string }) {
  const findings = arr<Out>(a.findings)
  return (
    <div className="space-y-2.5">
      <div className="text-[11.5px] text-faint">read by: {mode === 'vision' ? 'vision model (plots + statistics)' : mode === 'numeric_llm' ? 'LLM on the statistics' : 'deterministic rules'}</div>
      <ul className="space-y-1.5">
        {findings.map((f) => (
          <li key={String(f.id)} className="flex gap-2 text-[13px] leading-snug">
            <Badge tone={severityTone(String(f.severity))} className="mt-0.5 shrink-0">{String(f.severity)}</Badge>
            <span>{String(f.statement)} <span className="text-[11.5px] text-faint">({String(f.evidence)})</span></span>
          </li>
        ))}
      </ul>
      {arr<string>(a.risks).length > 0 && <div><div className="text-[12px] font-[560]">Risks</div><Bullets items={arr<string>(a.risks)} /></div>}
      {arr<string>(a.suggested_model_families).length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[12px] text-muted">suggested families {arr<string>(a.suggested_model_families).map((f) => <Badge key={f}>{f}</Badge>)}</div>
      )}
    </div>
  )
}

function LeakageView({ r }: { r: Out }) {
  const verdict = String(r.verdict ?? 'clean')
  const scores = arr<Out>(r.single_feature_scores).sort((a, b) => Number(b.score) - Number(a.score))
  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        verdict <Badge tone={verdict === 'clean' ? 'ok' : verdict === 'leaky' ? 'err' : 'warn'}>{verdict}</Badge>
        {r.reference_score !== undefined && <span className="text-muted">all-feature reference score <span className="font-mono">{fmtNum(r.reference_score)}</span></span>}
      </div>
      {scores.length > 0 && (
        <div><div className="mb-1 text-[12px] font-[560]">Score of each feature on its own</div>
          <BarList rows={scores.map((s) => ({ label: `${s.feature}${s.flag !== 'ok' ? ` (${s.flag})` : ''}`, value: Number(s.score) }))} unit={String(scores[0]?.metric ?? 'score')} max={12} /></div>
      )}
      {arr<string>(r.details).length > 0 && <Bullets items={arr<string>(r.details)} />}
    </div>
  )
}

function TaskView({ o }: { o: Out }) {
  const t = obj(o.task)
  const counts = obj(o.class_counts)
  return (
    <div className="space-y-2.5">
      <Kpis items={[{ label: 'task', value: String(t.task_type) }, { label: 'target', value: String(t.target ?? '—') }, { label: 'primary metric', value: String(t.primary_metric) }]} />
      {Object.keys(counts).length > 0 && <BarList rows={Object.entries(counts).map(([k, v]) => ({ label: k, value: Number(v) })).sort((a, b) => b.value - a.value)} unit="rows" valueFormat=",d" />}
      {arr<string>(o.warnings).length > 0 && <Bullets items={arr<string>(o.warnings)} tone="text-warn" />}
    </div>
  )
}

function SplitView({ o }: { o: Out }) {
  const spec = obj(o.spec)
  return (
    <div className="space-y-2">
      <Kpis items={[{ label: 'train rows', value: fmtNum(o.n_train) }, { label: 'sealed holdout', value: fmtNum(o.n_holdout) },
        { label: 'CV folds', value: arr(o.fold_sizes).length }, { label: 'strategy', value: String(spec.holdout_strategy ?? spec.cv_strategy ?? '—') }]} />
      {arr<string>(o.warnings).length > 0 && <Bullets items={arr<string>(o.warnings)} tone="text-warn" />}
    </div>
  )
}

function PreviewView({ o }: { o: Out }) {
  return (
    <div className="space-y-2">
      <Kpis items={[{ label: 'features in', value: fmtNum(o.n_features_in) }, { label: 'features out', value: fmtNum(o.n_features_out) },
        { label: 'NaN after', value: fmtNum(o.nan_after), tone: Number(o.nan_after) ? 'text-err' : undefined }]} />
      {arr<string>(o.auto_inserted).length > 0 && <div className="text-[12px] text-muted">auto-inserted steps: {arr<string>(o.auto_inserted).join(', ')}</div>}
      {arr<string>(o.warnings).length > 0 && <Bullets items={arr<string>(o.warnings)} tone="text-warn" />}
    </div>
  )
}

function TrialView({ o, ctx }: { o: Out; ctx: Ctx }) {
  const m = String(o.primary_metric ?? '')
  const train = obj(o.train_scores)[m] as number | undefined
  const flags = arr<string>(o.diagnostics_flags)
  return (
    <div className="flex flex-wrap items-center gap-3">
      <Kpis items={[
        { label: `${m} CV`, value: <>{fmt(o.cv_mean as number, 4)}<span className="text-[12px] text-muted"> ± {fmt(o.cv_std as number, 4)}</span></> },
        ...(train !== undefined ? [{ label: 'train', value: fmt(train, 4) }] : []),
        { label: 'fit s', value: fmt(o.fit_time_s as number, 2) },
      ]} />
      <div className="flex flex-wrap gap-1.5">
        {Boolean(o.is_new_best) && <Badge tone="accent">new best</Badge>}
        {flags.map((f) => <Badge key={f} tone="warn">{f}</Badge>)}
        {o.trial_id !== undefined && <Link to="/p/$pid/trials/$trid" params={{ pid: ctx.pid, trid: String(o.trial_id) }} className="font-mono text-[11.5px] text-link hover:underline">{shortId(String(o.trial_id), 8)} →</Link>}
      </div>
    </div>
  )
}

function ExplainView({ o }: { o: Out }) {
  const g = arr<Out>(o.global_importance)
  return (
    <div className="space-y-3">
      {g.length > 0 && <div><div className="mb-1 text-[12px] font-[560]">Permutation importance (drop in score when the feature is shuffled)</div>
        <BarList rows={g.map((r) => ({ label: String(r.feature), value: Number(r.importance), err: r.std as number | undefined }))} unit="score drop" /></div>}
      {arr<string>(o.notes).length > 0 && <Bullets items={arr<string>(o.notes)} />}
    </div>
  )
}

function HoldoutView({ o }: { o: Out }) {
  const gapOk = o.gap_ok as boolean | null | undefined
  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        <Badge tone="accent">opened once</Badge>
        <span className="text-muted">n = <span className="font-mono">{fmtNum(o.n_holdout)}</span></span>
        {gapOk !== undefined && gapOk !== null && <Badge tone={gapOk ? 'ok' : 'err'}>{gapOk ? 'CV ≈ holdout' : 'CV–holdout gap flagged'}</Badge>}
      </div>
      <HoldoutForest scores={obj(o.scores) as Record<string, number | null>} ci={obj(o.ci95) as Record<string, (number | null)[]>} cv={obj(o.cv_scores) as Record<string, number | null>} />
      <Plots refs={arr(o.plots)} />
    </div>
  )
}

function FinalView({ o, ctx }: { o: Out; ctx: Ctx }) {
  return (
    <div className="space-y-2 text-[13px]">
      <div className="flex flex-wrap items-center gap-2"><Badge tone="accent">{String(o.family)}</Badge>
        <Link to="/p/$pid/models/$mvid" params={{ pid: ctx.pid, mvid: String(o.model_version_id) }} className="font-mono text-[12px] text-link hover:underline">{String(o.model_version_id)} →</Link></div>
      <p className="leading-snug text-fg/85">{String(o.selection_reason ?? '')}</p>
    </div>
  )
}

function ExportView({ o }: { o: Out }) {
  const onnx = obj(o.onnx)
  return (
    <div className="flex flex-wrap gap-1.5 text-[12.5px]">
      {Object.keys(obj(o.artifacts)).map((k) => <Badge key={k}>{k}</Badge>)}
      {Object.keys(onnx).length > 0 && <Badge tone={onnx.ok ? 'ok' : 'warn'}>ONNX parity {onnx.ok ? 'passed' : 'not available'}</Badge>}
      <Badge tone="ok">model card</Badge>
    </div>
  )
}

function KnowledgeView({ o }: { o: Out }) {
  return (
    <ul className="space-y-1.5 text-[12.5px]">
      {arr<Out>(o.cards).slice(0, 5).map((c) => <li key={String(c.id)}><span className="font-mono text-[11px] text-faint">{String(c.id)}</span> <span className="font-[560]">{String(c.title)}</span> — <span className="text-muted">{String(c.guidance ?? '').slice(0, 220)}</span></li>)}
    </ul>
  )
}

function ReportLink({ rid }: { rid: string }) {
  const q = useQuery({ queryKey: ['report', rid], queryFn: () => get<string>(`/api/runs/${rid}/report?format=md`) })
  if (!q.data) return <Skeleton className="h-20" />
  const summary = q.data.split('## 2.')[0]
  return <div className="max-h-64 overflow-hidden rounded-lg border border-border bg-panel p-4 text-[13px] [mask-image:linear-gradient(to_bottom,black_70%,transparent)]"><Markdown>{summary}</Markdown></div>
}
