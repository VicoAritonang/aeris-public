import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useParams } from '@tanstack/react-router'
import { Award, BookOpen, Download, FlaskConical, Gauge, Rocket, Wand2 } from 'lucide-react'
import { useState, type CSSProperties } from 'react'
import { toast } from 'sonner'
import { get, post, toastError } from '@/api/client'
import type { Deployment, ModelVersion } from '@/api/types'
import { Markdown } from '@/components/Markdown'
import { Badge, Bar, Button, Callout, Card, Crumbs, Input, Label, PageHeader, Select, Spinner, Table } from '@/components/ui'
import { cn, fmt } from '@/lib/utils'
import { viridis } from '@/lib/viridis'

export function ModelPage() {
  const { pid, mvid } = useParams({ strict: false }) as { pid: string; mvid: string }
  const qc = useQueryClient()
  const nav = useNavigate()
  const q = useQuery({ queryKey: ['model', mvid], queryFn: () => get<ModelVersion>(`/api/models/${mvid}`) })
  const promote = useMutation({
    mutationFn: (stage: string) => post(`/api/models/${mvid}/promote`, { stage }),
    onSuccess: () => { toast.success('Promoted to production'); qc.invalidateQueries({ queryKey: ['model', mvid] }); qc.invalidateQueries({ queryKey: ['project', pid] }) },
    onError: toastError,
  })
  const [target, setTarget] = useState('local_process')
  const deploy = useMutation({
    mutationFn: () => post<Deployment>(`/api/models/${mvid}/deployments`, { target }),
    onSuccess: (d) => { toast.success(`Deployment ${d.status}`); nav({ to: '/p/$pid/deploy', params: { pid } }) },
    onError: toastError,
  })
  if (!q.data) return <Spinner />
  const m = q.data
  const pm = m.trial?.primary_metric ?? ''
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><Link to="/p/$pid" params={{ pid }}>Project</Link><span>Model</span></Crumbs>}
        title={<>{m.trial?.family} <span className="ml-1 align-middle font-mono text-[13px] font-normal tracking-normal text-faint">{m.id}</span></>}
        meta={<>
          <Badge tone={m.stage === 'production' ? 'ok' : 'neutral'} dot={m.stage === 'production'}>{m.stage}</Badge>
          {m.meta?.onnx?.ok ? <Badge tone="ok">ONNX parity ok</Badge> : <Badge>joblib runtime</Badge>}
          <Link to="/p/$pid/trials/$trid" params={{ pid, trid: m.trial_id }} className="inline-flex items-center gap-1 text-link hover:underline"><FlaskConical className="size-3" />trial {m.trial_id}</Link>
        </>}
        actions={<>
          {m.stage !== 'production' && <Button variant="outline" loading={promote.isPending} onClick={() => promote.mutate('production')}><Award className="size-4" />Promote to production</Button>}
          <div className="flex items-center gap-1 rounded-xl border border-border bg-panel p-1 shadow-sm">
            <Select value={target} onChange={(e) => setTarget(e.target.value)} className="h-8 border-0 shadow-none" aria-label="deployment target"
              options={[{ value: 'local_process', label: 'local process' }, { value: 'docker_build', label: 'docker image' }, { value: 'bundle_zip', label: 'zip bundle' }]} />
            <Button variant="primary" className="h-8" loading={deploy.isPending} onClick={() => deploy.mutate()}><Rocket className="size-4" />Deploy</Button>
          </div>
        </>}
      />
      {m.meta?.selection_reason && <Callout label="Why this model:">{m.meta.selection_reason}</Callout>}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="anim-rise" icon={<Gauge className="size-4" />} title="Performance" hint="holdout = data the model never saw during search">
          <Table head={['Metric', 'CV mean ± std', 'Holdout', 'Holdout 95% CI']}>
            {Object.entries(m.metrics_json ?? {}).filter(([, v]) => v && v.mean !== null).map(([k, v]) => (
              <tr key={k} className={k === pm ? 'bg-accent/[.06] font-[600]' : ''}>
                <td className="px-3 py-1.5">{k}</td>
                <td className="px-3 py-1.5 font-mono text-xs">{fmt(v.mean)} ± {fmt(v.std)}</td>
                <td className="px-3 py-1.5 font-mono text-xs">{fmt(m.holdout_json?.scores?.[k])}</td>
                <td className="px-3 py-1.5 font-mono text-xs text-muted">{m.holdout_json?.ci95?.[k]?.map((x) => fmt(x)).join(' – ') ?? ''}</td>
              </tr>))}
          </Table>
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-border pt-3">
            <span className="text-xs text-muted">Download</span>
            {['joblib', 'onnx', 'model_card', 'signature'].filter((f) => m.paths_json[f]).map((f) => (
              <a key={f} href={`/api/models/${mvid}/download?format=${f}`}><Button size="sm" variant="outline"><Download className="size-3.5" />{f}</Button></a>))}
            <a href={`/api/models/${mvid}/download?format=bundle`}><Button size="sm" variant="outline"><Download className="size-3.5" />all (zip)</Button></a>
          </div>
        </Card>
        <PredictForm m={m} />
      </div>
      {m.model_card && <Card className="anim-rise" icon={<BookOpen className="size-4" />} title="Model card"><Markdown>{m.model_card}</Markdown></Card>}
    </div>
  )
}

function PredictForm({ m }: { m: ModelVersion }) {
  const feats = m.signature_json.features
  const [vals, setVals] = useState<Record<string, string>>(() => Object.fromEntries(feats.map((f) => [f.name, f.example === null || f.example === undefined ? '' : String(f.example)])))
  const pred = useMutation({
    mutationFn: () => post<{ predictions: (string | number)[]; probabilities?: number[][]; classes?: string[] }>(`/api/models/${m.id}/predict`, {
      instances: [Object.fromEntries(feats.map((f) => [f.name, vals[f.name] === '' ? null : f.dtype === 'number' ? Number(vals[f.name]) : vals[f.name]]))],
    }),
    onError: toastError,
  })
  const probs = pred.data?.probabilities?.[0]
  const top = probs ? Math.max(...probs) : 0
  return (
    <Card className="anim-rise" style={{ '--i': 1 } as CSSProperties} icon={<Wand2 className="size-4" />} title="Try it" hint="prefilled with an example row; change any value"
      actions={<Button size="sm" variant="primary" loading={pred.isPending} onClick={() => pred.mutate()}>Predict</Button>}>
      <div className="grid max-h-80 grid-cols-2 gap-x-3 gap-y-2.5 overflow-auto pr-1">
        {feats.map((f) => (
          <div key={f.name}>
            <Label hint={f.dtype === 'number' ? `${fmt(f.min)} … ${fmt(f.max)}` : undefined}><span className="font-mono">{f.name}</span></Label>
            {f.categories?.length ? (
              <Select className="w-full" value={vals[f.name]} onChange={(e) => setVals({ ...vals, [f.name]: e.target.value })} options={[{ value: '', label: '(missing)' }, ...f.categories.slice(0, 200).map((c) => ({ value: c, label: c }))]} />
            ) : (
              <Input className="font-mono" value={vals[f.name]} onChange={(e) => setVals({ ...vals, [f.name]: e.target.value })} />
            )}
          </div>))}
      </div>
      {pred.data && (
        <div key={JSON.stringify(pred.data)} className="anim-pop mt-4 rounded-xl border border-border bg-panel2/60 p-4">
          <div className="text-[12px] text-muted">Prediction</div>
          <div className="display mt-0.5 text-[26px] leading-tight">→ {String(pred.data.predictions[0])}</div>
          {probs && pred.data.classes && (
            <div className="mt-3 space-y-1.5">{pred.data.classes.map((c, i) => (
              <div key={c} className="flex items-center gap-2 text-xs">
                <span className={cn('w-28 truncate', probs[i] === top && 'font-semibold')}>{c}</span>
                <Bar fraction={probs[i] ?? 0} color={viridis(probs[i] ?? 0)} delay={i * 70} />
                <span className="w-12 text-right font-mono tabular-nums">{fmt(probs[i])}</span>
              </div>))}</div>
          )}
        </div>
      )}
    </Card>
  )
}
