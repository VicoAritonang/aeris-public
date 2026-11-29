import { Plot } from '@/components/Plot'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Link, useParams } from '@tanstack/react-router'
import { Gauge, ListChecks, Microscope, Sparkles } from 'lucide-react'
import type { CSSProperties } from 'react'
import { toast } from 'sonner'
import { api, get, toastError } from '@/api/client'
import type { Artifact, Trial } from '@/api/types'
import { PlotCard } from '@/components/PlotView'
import { Badge, Button, Callout, Card, Crumbs, PageHeader, Spinner, Table } from '@/components/ui'
import { fmt, fmtScore } from '@/lib/utils'
import { VIRIDIS } from '@/lib/viridis'
import { plotTheme } from '@/lib/plotTheme'

type TrialDetail = Trial & { spec: Record<string, unknown>; pipeline_steps: string[] }

export function TrialPage() {
  const { pid, trid } = useParams({ strict: false }) as { pid: string; trid: string }
  const q = useQuery({ queryKey: ['trial', trid], queryFn: () => get<TrialDetail>(`/api/projects/${pid}/trials/${trid}`) })
  const plots = useQuery({ queryKey: ['artifacts', pid, 'plot', 'all'], queryFn: () => get<Artifact[]>(`/api/projects/${pid}/artifacts?kind=plot`) })
  const diag = useMutation({
    mutationFn: (tool: 'diagnose_trial' | 'explain_model') => api('POST', `/api/projects/${pid}/tools/${tool}?run_id=${q.data?.run_id ?? ''}`, { trial_id: trid }),
    onSuccess: (_, tool) => { toast.success(tool === 'diagnose_trial' ? 'Diagnosis plots added' : 'SHAP plots added'); plots.refetch() },
    onError: toastError,
  })
  if (!q.data) return <Spinner />
  const t = q.data
  const m = t.primary_metric ?? ''
  const folds = t.cv_json?.[m]?.per_fold ?? []
  const after = new Date(t.created_at).getTime()
  const related = (plots.data ?? []).filter((a) => a.run_id === t.run_id && new Date(a.created_at).getTime() >= after &&
    ['confusion_matrix', 'roc_pr', 'calibration', 'residuals', 'learning_curve', 'shap_bar', 'shap_beeswarm'].includes(a.meta_json?.kind ?? '')).slice(-8)
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><Link to="/p/$pid/experiments" params={{ pid }}>Experiments</Link><span>Trial</span></Crumbs>}
        title={<>{t.family} <span className="ml-1 align-middle font-mono text-[13px] font-normal tracking-normal text-faint">{t.id}</span></>}
        meta={<><Badge tone={t.status === 'ok' ? 'ok' : 'err'}>{t.status}</Badge><Badge>{t.operator}</Badge>{(t.flags_json ?? []).map((f) => <Badge key={f} tone="warn">{f}</Badge>)}</>}
        actions={t.status === 'ok' && !t.family.startsWith('cluster') && t.family !== 'ensemble' ? <>
          <Button loading={diag.isPending && diag.variables === 'diagnose_trial'} onClick={() => diag.mutate('diagnose_trial')}><Microscope className="size-4" />Diagnose</Button>
          <Button variant="primary" loading={diag.isPending && diag.variables === 'explain_model'} onClick={() => diag.mutate('explain_model')}><Sparkles className="size-4" />Explain (SHAP)</Button>
        </> : undefined}
      />
      {t.rationale && <Callout label="Why the agent tried this:">{t.rationale}</Callout>}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="anim-rise" icon={<Gauge className="size-4" />} title="Cross-validation scores" hint="bold = the primary metric">
          <Table head={['Metric', 'CV mean ± std', 'Train']}>
            {Object.entries(t.cv_json ?? {}).map(([k, v]) => (
              <tr key={k} className={k === m ? 'bg-accent/6 font-semibold' : ''}>
                <td className="px-3 py-1.5">{k}</td><td className="px-3 py-1.5 font-mono text-xs">{fmtScore(v.mean, v.std)}</td>
                <td className="px-3 py-1.5 font-mono text-xs">{fmt(t.train_json?.[k])}</td>
              </tr>))}
          </Table>
          {folds.length > 1 && (
            <Plot data={[{ type: 'bar', x: folds.map((_, i) => `fold ${i + 1}`), y: folds, marker: { color: folds.map((_, i) => VIRIDIS[2 + Math.round((i / Math.max(1, folds.length - 1)) * 6)]) } }] as never}
              layout={{ height: 210, margin: { l: 40, r: 10, t: 30, b: 40 }, title: { text: `${m} per fold: a stable model has even bars`, font: { size: 11 } }, ...plotTheme(10) } as never}
              useResizeHandler style={{ width: '100%' }} config={{ displaylogo: false }} />
          )}
        </Card>
        <Card className="anim-rise" style={{ '--i': 1 } as CSSProperties} icon={<ListChecks className="size-4" />} title="Specification">
          <dl className="space-y-3 text-sm">
            <div><dt className="text-xs text-muted">params</dt><dd className="mt-1 flex flex-wrap gap-1">{Object.entries(t.params_json ?? {}).map(([k, v]) => <Badge key={k} className="font-mono">{k}={String(v)}</Badge>)}{!Object.keys(t.params_json ?? {}).length && <span className="text-xs text-muted">defaults</span>}</dd></div>
            <div><dt className="text-xs text-muted">pipeline <span className="font-mono">{t.pipeline_id} v{t.pipeline_version}</span></dt>
              <dd><ol className="mt-1 space-y-1">{t.pipeline_steps.map((s, i) => (
                <li key={i} className="flex items-start gap-2 text-xs"><span className="grid size-4 shrink-0 place-items-center rounded-full bg-panel2 font-mono text-[10px] text-muted">{i + 1}</span><span className="font-mono">{s}</span></li>))}</ol></dd></div>
            {Array.isArray((t.extra_json ?? {}).auto_inserted) && <div className="text-xs text-muted">auto: {((t.extra_json ?? {}).auto_inserted as string[]).join('; ')}</div>}
            <div><dt className="inline text-xs text-muted">fit time </dt><dd className="inline font-mono">{fmt(t.fit_time_s)} s</dd></div>
            {t.extra_json?.error ? <pre className="max-h-40 overflow-auto rounded-lg bg-err/8 p-2 text-xs text-err">{JSON.stringify(t.extra_json.error, null, 1)}</pre> : null}
          </dl>
        </Card>
      </div>
      {related.length > 0 && <div className="stagger grid gap-4 xl:grid-cols-2">{related.map((a, i) => <PlotCard key={a.id} artifact={a} style={{ '--i': i } as CSSProperties} />)}</div>}
    </div>
  )
}
