import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from '@tanstack/react-router'
import { ArrowRight, Bot, Boxes, Check, Database, FileUp, Play, Rocket, Upload } from 'lucide-react'
import { useRef, useState, type CSSProperties, type DragEvent, type ReactNode } from 'react'
import { toast } from 'sonner'
import { api, get, post, toastError } from '@/api/client'
import type { DatasetVersion, ModelVersion, Project, RunInfo } from '@/api/types'
import { Badge, Button, Card, Crumbs, PageHeader, Select, Spinner, Table } from '@/components/ui'
import { cn, fmt, shortId, timeAgo } from '@/lib/utils'
import { brand, brandText } from '@/lib/brand'

const BUILTINS = ['iris', 'wine', 'breast_cancer', 'diabetes', 'california_housing', 'penguins', 'titanic']
const BUILTIN_TASK: Record<string, string> = {
  iris: 'multiclass', wine: 'multiclass', breast_cancer: 'binary', diabetes: 'regression',
  california_housing: 'regression', penguins: 'multiclass', titanic: 'binary',
}
const ACCEPT = '.csv,.tsv,.parquet,.xlsx,.json,.jsonl,.feather'

export function runTone(status?: string) {
  return status === 'done' ? 'ok' : status === 'failed' ? 'err' : status === 'cancelled' ? 'neutral' : 'accent'
}

export function ProjectPage() {
  const { pid } = useParams({ strict: false }) as { pid: string }
  const qc = useQueryClient()
  const project = useQuery({ queryKey: ['project', pid], queryFn: () => get<Project>(`/api/projects/${pid}`) })
  const datasets = useQuery({ queryKey: ['datasets', pid], queryFn: () => get<DatasetVersion[]>(`/api/projects/${pid}/datasets`) })
  const runs = useQuery({ queryKey: ['runs', pid], queryFn: () => get<RunInfo[]>(`/api/projects/${pid}/runs`), refetchInterval: 5000 })
  const models = useQuery({ queryKey: ['models', pid], queryFn: () => get<ModelVersion[]>(`/api/projects/${pid}/models`) })
  const [builtin, setBuiltin] = useState('iris')
  const [drag, setDrag] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ['datasets', pid] })
    qc.invalidateQueries({ queryKey: ['project', pid] })
  }
  const addBuiltin = useMutation({ mutationFn: (name: string) => post(`/api/projects/${pid}/datasets/builtin`, { name }), onSuccess: (_, name) => { toast.success(`Added ${name}`); refresh() }, onError: toastError })
  const upload = useMutation({
    mutationFn: (f: File) => { const fd = new FormData(); fd.append('file', f); return api('POST', `/api/projects/${pid}/datasets/upload`, fd) },
    onSuccess: (_, f) => { toast.success(`Uploaded ${f.name}`); refresh() },
    onError: toastError,
  })
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDrag(false)
    const f = e.dataTransfer.files?.[0]
    if (f) upload.mutate(f)
  }
  if (project.isLoading) return <Spinner />
  const latest = datasets.data?.[datasets.data.length - 1]
  const lastModel = models.data?.[0]
  const busy = upload.isPending || addBuiltin.isPending
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><Link to="/projects">Projects</Link><span>{project.data?.name}</span></Crumbs>}
        title={project.data?.name}
        meta={<><span className="font-mono text-[12px]">{project.data?.slug}</span><span className="text-faint">·</span><span className="font-mono text-[12px]">seed {project.data?.seed}</span></>}
        actions={
          <Link to="/p/$pid/runs/new" params={{ pid }} search={{ ds: latest?.id } as never}>
            <Button variant="primary" disabled={!latest}><Play className="size-4" />Run AERIS</Button>
          </Link>
        }
      />

      <NextSteps pid={pid} project={project.data} hasData={!!latest} hasRun={!!runs.data?.length} lastModel={lastModel} dsid={latest?.id} />

      <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={onDrop} className="relative">
        <Card title="Datasets" icon={<Database className="size-4" />} hint="every cleaning step makes a new immutable version" actions={
          <>
            <Select value={builtin} onChange={(e) => setBuiltin(e.target.value)} options={BUILTINS.map((b) => ({ value: b, label: `${b} · ${BUILTIN_TASK[b]}` }))} className="h-7 rounded-md text-[12.5px]" aria-label="builtin dataset" />
            <Button size="sm" onClick={() => addBuiltin.mutate(builtin)} loading={addBuiltin.isPending}>Add builtin</Button>
            <input ref={fileRef} type="file" hidden accept={ACCEPT} onChange={(e) => e.target.files?.[0] && upload.mutate(e.target.files[0])} />
            <Button size="sm" variant="primary" onClick={() => fileRef.current?.click()} loading={upload.isPending}><Upload className="size-3.5" />Upload</Button>
          </>
        } bodyClass="p-0">
          {!datasets.data?.length ? (
            <button type="button" onClick={() => fileRef.current?.click()} disabled={busy}
              className="dot-grid group m-4 flex w-[calc(100%-2rem)] flex-col items-center gap-2 rounded-xl border border-dashed border-border-strong px-6 py-12 text-center transition-colors hover:border-accent/60 hover:bg-accent/[.03]">
              <span className="mb-1 grid size-12 place-items-center rounded-2xl border border-border bg-panel shadow-sm transition-transform duration-300 group-hover:-translate-y-1">
                <FileUp className="size-5 text-muted transition-colors group-hover:text-link" />
              </span>
              <span className="text-[15px] font-[600]">Drop a data file here</span>
              <span className="text-[13px] text-muted">CSV, TSV, Parquet, Excel, JSON or Feather. Or pick a builtin dataset above to practice with.</span>
            </button>
          ) : (
            <Table head={['Version', 'Name', 'Shape', 'Derived from', 'Operations', 'Created']}>
              {[...datasets.data].reverse().map((d, i) => (
                <tr key={d.id} className="anim-fade hover:bg-panel2/60" style={{ animationDelay: `${i * 30}ms` }}>
                  <td className="px-3 py-2.5"><Link to="/p/$pid/data/$dsid" params={{ pid, dsid: d.id }} className="font-mono text-xs text-link hover:underline">{d.id}</Link></td>
                  <td className="px-3 py-2.5 font-[560]">{d.name}</td>
                  <td className="px-3 py-2.5"><Shape rows={d.n_rows} cols={d.n_cols} /></td>
                  <td className="px-3 py-2.5 font-mono text-xs text-muted">{d.parent_id ? shortId(d.parent_id, 8) : '—'}</td>
                  <td className="px-3 py-2.5">{d.ops_json?.length ? <div className="flex flex-wrap gap-1">{d.ops_json.map((o, k) => <Badge key={k}>{String(o.op)}</Badge>)}</div> : <span className="text-xs text-muted">original</span>}</td>
                  <td className="px-3 py-2.5 text-xs text-muted">{timeAgo(d.created_at)}</td>
                </tr>
              ))}
            </Table>
          )}
        </Card>
        {drag && (
          <div className="anim-fade pointer-events-none absolute inset-0 grid place-items-center rounded-xl border-2 border-dashed border-accent bg-accent/10 backdrop-blur-[2px]">
            <span className="anim-pop flex items-center gap-2 rounded-xl border border-border bg-panel px-3.5 py-2 text-sm font-[560] shadow-lg"><FileUp className="size-4 text-link" />Drop to upload</span>
          </div>
        )}
      </div>

      <Card title="Agent runs" icon={<Bot className="size-4" />} hint="click a run to open its live cockpit" bodyClass="p-0">
        {!runs.data?.length ? <div className="px-4 py-6 text-[13.5px] text-muted">No runs yet. Start one with <b className="font-[600] text-fg">Run AERIS</b> once you have data.</div> : (
          <Table head={['Run', 'Goal', 'Mode', 'Phase', 'Status', 'Holdout', 'Trials', 'LLM $', 'Started']}>
            {runs.data.map((r) => {
              const pm = r.task?.primary_metric
              const alive = !['done', 'failed', 'cancelled'].includes(r.status)
              return (
                <tr key={r.id} className="hover:bg-panel2/60">
                  <td className="px-3 py-2.5"><Link to="/p/$pid/runs/$rid" params={{ pid, rid: r.id }} className="font-mono text-xs text-link hover:underline">{shortId(r.id, 10)}</Link></td>
                  <td className="max-w-xs truncate px-3 py-2.5">{r.goal}</td>
                  <td className="px-3 py-2.5"><Badge>{r.mode}</Badge></td>
                  <td className="px-3 py-2.5 font-mono text-[11px] text-muted">{r.phase}</td>
                  <td className="px-3 py-2.5"><Badge tone={runTone(r.status)} dot={alive}>{r.status}</Badge></td>
                  <td className="px-3 py-2.5 font-mono text-xs tabular-nums">{pm && r.holdout ? <><span className="text-muted">{pm}</span> {fmt(r.holdout.scores[pm])}</> : '—'}</td>
                  <td className="px-3 py-2.5 font-mono text-xs tabular-nums">{r.used?.trials}</td>
                  <td className="px-3 py-2.5 font-mono text-xs tabular-nums">{fmt(r.used?.llm_usd)}</td>
                  <td className="px-3 py-2.5 text-xs text-muted">{timeAgo(r.started_at)}</td>
                </tr>
              )
            })}
          </Table>
        )}
      </Card>

      <Card title="Model versions" icon={<Boxes className="size-4" />} hint="the final model of each run, ready to export or deploy" bodyClass="p-0">
        {!models.data?.length ? <div className="px-4 py-6 text-[13.5px] text-muted">Models appear here after a run finalizes.</div> : (
          <Table head={['Model', 'Family', 'Stage', 'CV', 'Holdout', 'ONNX', 'Created']}>
            {models.data.map((m) => {
              const pm = m.trial?.primary_metric ?? ''
              return (
                <tr key={m.id} className="hover:bg-panel2/60">
                  <td className="px-3 py-2.5"><Link to="/p/$pid/models/$mvid" params={{ pid, mvid: m.id }} className="font-mono text-xs text-link hover:underline">{shortId(m.id, 10)}</Link></td>
                  <td className="px-3 py-2.5 font-[560]">{m.trial?.family}</td>
                  <td className="px-3 py-2.5"><Badge tone={m.stage === 'production' ? 'ok' : 'neutral'} dot={m.stage === 'production'}>{m.stage}</Badge></td>
                  <td className="px-3 py-2.5 font-mono text-xs tabular-nums">{fmt(m.trial?.cv_mean)}</td>
                  <td className="px-3 py-2.5 font-mono text-xs tabular-nums">{fmt(m.holdout_json?.scores?.[pm])}</td>
                  <td className="px-3 py-2.5">{m.meta?.onnx?.ok ? <Badge tone="ok">parity ok</Badge> : <Badge>—</Badge>}</td>
                  <td className="px-3 py-2.5 text-xs text-muted">{timeAgo(m.created_at)}</td>
                </tr>
              )
            })}
          </Table>
        )}
      </Card>
    </div>
  )
}

/** rows × cols with a tiny proportional glyph. */
function Shape({ rows, cols }: { rows: number; cols: number }) {
  const w = Math.max(3, Math.min(22, Math.round(Math.log10(cols + 1) * 14)))
  const h = Math.max(3, Math.min(14, Math.round(Math.log10(rows + 1) * 3)))
  return (
    <span className="inline-flex items-center gap-2 font-mono text-xs tabular-nums">
      <span aria-hidden className="inline-block rounded-[3px] border border-accent/50 bg-accent/15" style={{ width: w, height: h }} />
      {rows.toLocaleString()} × {cols}
    </span>
  )
}

/** The four steps of a project, with the current one highlighted (a real sequence, hence numbered). */
function NextSteps({ pid, project, hasData, hasRun, lastModel, dsid }: {
  pid: string; project?: Project; hasData: boolean; hasRun: boolean; lastModel?: ModelVersion; dsid?: string
}) {
  const steps: { title: string; text: string; done: boolean; icon: ReactNode; cta?: ReactNode }[] = [
    { title: 'Add data', text: 'Upload a file or add a builtin dataset below.', done: hasData, icon: <Database className="size-4" /> },
    {
      title: 'Start a run', text: 'Say what you want to predict. The agent does the rest.', done: hasRun, icon: <Play className="size-4" />,
      cta: hasData && <Link to="/p/$pid/runs/new" params={{ pid }} search={{ ds: dsid } as never} className="inline-flex items-center gap-1 text-[12.5px] font-[560] text-link hover:underline">Set the goal <ArrowRight className="size-3" /></Link>,
    },
    {
      title: 'Review the model', text: 'Check holdout scores, the report and SHAP explanations.', done: !!lastModel, icon: <Boxes className="size-4" />,
      cta: lastModel && <Link to="/p/$pid/models/$mvid" params={{ pid, mvid: lastModel.id }} className="inline-flex items-center gap-1 text-[12.5px] font-[560] text-link hover:underline">Open latest model <ArrowRight className="size-3" /></Link>,
    },
    {
      title: 'Promote & deploy', text: 'Serve it as an API, a Docker image or a zip bundle.', done: !!project?.production_model_version_id, icon: <Rocket className="size-4" />,
      cta: lastModel && <Link to="/p/$pid/models/$mvid" params={{ pid, mvid: project?.production_model_version_id ?? lastModel.id }} className="inline-flex items-center gap-1 text-[12.5px] font-[560] text-link hover:underline">Deploy options <ArrowRight className="size-3" /></Link>,
    },
  ]
  const current = steps.findIndex((s) => !s.done)
  return (
    <ol className="stagger grid gap-1.5 rounded-2xl border border-border bg-panel p-1.5 shadow-sm sm:grid-cols-2 lg:grid-cols-4">
      {steps.map((s, i) => {
        const state = s.done ? 'done' : i === current ? 'current' : 'todo'
        const t = i / 3
        const c = brand(t)
        return (
          <li key={s.title} style={{ '--i': i } as CSSProperties}
            className={cn('relative flex gap-3 rounded-xl p-3.5 transition-colors', state === 'current' && 'bg-accent/[.07] ring-1 ring-accent/30')}>
            <span className={cn('grid size-8 shrink-0 place-items-center rounded-full font-mono text-xs font-semibold', state === 'current' && 'anim-ring')}
              style={state === 'todo' ? { background: 'var(--panel2)', color: 'var(--faint)', boxShadow: 'inset 0 0 0 1px var(--border)' } : { background: c, color: brandText(t) }}>
              {s.done ? <Check className="size-4" /> : i + 1}
            </span>
            <div className="min-w-0">
              <div className={cn('flex items-center gap-1.5 text-[13.5px] font-[600]', state === 'todo' && 'text-muted')}>{s.title}</div>
              <div className="mt-0.5 text-[12.5px] leading-snug text-muted">{s.text}</div>
              {state !== 'todo' && s.cta && <div className="mt-1.5">{s.cta}</div>}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
