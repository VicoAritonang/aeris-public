import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useParams } from '@tanstack/react-router'
import { Activity, ChevronRight, Copy, Rocket, Terminal } from 'lucide-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { get, post, toastError } from '@/api/client'
import type { Deployment } from '@/api/types'
import { Badge, Bar, Button, Card, Crumbs, Empty, PageHeader, Spinner, Table } from '@/components/ui'
import { cn, fmt, shortId, timeAgo } from '@/lib/utils'

export function DeployPage() {
  const { pid } = useParams({ strict: false }) as { pid: string }
  const qc = useQueryClient()
  const [open, setOpen] = useState<string | null>(null)
  const list = useQuery({ queryKey: ['deployments', pid], queryFn: () => get<Deployment[]>(`/api/deployments?project_id=${pid}`), refetchInterval: 5000 })
  const stop = useMutation({ mutationFn: (id: string) => post(`/api/deployments/${id}/stop`), onSuccess: () => qc.invalidateQueries({ queryKey: ['deployments', pid] }), onError: toastError })
  if (!list.data) return <Spinner />
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader crumbs={<Crumbs><span>Project</span><span>Deployments</span></Crumbs>} title="Deployments" meta={<span>Models served as an HTTP API, built as a Docker image or packed as a zip. Click a row for usage and drift.</span>} />
      {!list.data.length ? <Empty title="No deployments">Open a model version and press Deploy. A local process starts in a few seconds.</Empty> : (
        <Card bodyClass="p-0" icon={<Rocket className="size-4" />} title={`${list.data.length} deployments`}>
          <Table head={['Deployment', 'Model', 'Target', 'Status', 'Endpoint', 'Predictions', 'Created', '']}>
            {list.data.map((d) => {
              const live = d.status === 'running'
              return (
                <tr key={d.id} className={cn('cursor-pointer hover:bg-panel2/60', open === d.id && 'bg-accent/[.06]')} onClick={() => setOpen(open === d.id ? null : d.id)}>
                  <td className="px-3 py-2.5"><span className="flex items-center gap-1 font-mono text-xs text-link"><ChevronRight className={cn('size-3.5 transition-transform', open === d.id && 'rotate-90')} />{d.id}</span></td>
                  <td className="px-3 py-2.5 font-mono text-xs">{shortId(d.model_version_id, 8)}</td>
                  <td className="px-3 py-2.5">{d.target}</td>
                  <td className="px-3 py-2.5"><Badge dot={live} tone={live || d.status === 'built' || d.status === 'bundled' ? 'ok' : d.status === 'failed' ? 'err' : 'neutral'}>{d.status}</Badge></td>
                  <td className="px-3 py-2.5 text-xs">{d.url ? <a href={`${d.url}/docs`} target="_blank" rel="noreferrer" onClick={(e) => e.stopPropagation()} className="font-mono text-link hover:underline">{d.url}</a> : <span className="font-mono text-muted">{d.image_tag ?? d.path}</span>}</td>
                  <td className="px-3 py-2.5 font-mono tabular-nums">{d.n_logged_predictions ?? 0}</td>
                  <td className="px-3 py-2.5 text-xs text-muted">{timeAgo(d.created_at)}</td>
                  <td className="px-3 py-2.5">{live && <Button size="sm" variant="danger" onClick={(e) => { e.stopPropagation(); stop.mutate(d.id) }}>Stop</Button>}</td>
                </tr>)
            })}
          </Table>
        </Card>
      )}
      {open && <DeploymentDetail key={open} id={open} />}
    </div>
  )
}

function DeploymentDetail({ id }: { id: string }) {
  const q = useQuery({ queryKey: ['deployment', id], queryFn: () => get<Deployment>(`/api/deployments/${id}`), refetchInterval: 10000 })
  if (!q.data) return <Spinner />
  const d = q.data
  const example = `curl -X POST ${d.url ?? 'http://127.0.0.1:8000'}/predict -H "Content-Type: application/json" -d '{"instances":[{...}]}'`
  const copy = () => navigator.clipboard?.writeText(example).then(() => toast.success('Copied'), () => toast.error('Clipboard unavailable'))
  return (
    <div className="anim-rise grid gap-4 lg:grid-cols-2">
      <Card icon={<Terminal className="size-4" />} title="Usage" actions={<Button size="sm" variant="ghost" onClick={copy}><Copy className="size-3.5" />Copy</Button>}>
        <pre className="overflow-auto rounded-xl border border-white/10 bg-[#0b0d12] p-3.5 font-mono text-[12px] leading-relaxed text-[#cfe3ff]"><span className="text-[#7ab4ff] select-none">$ </span>{example}</pre>
        <div className="mt-2 flex flex-wrap gap-1">{['/health', '/metadata', '/predict', '/predict/batch', '/feedback', '/metrics'].map((e) => <Badge key={e} className="font-mono">{e}</Badge>)}</div>
        {d.log_tail && <pre className="mt-3 max-h-60 overflow-auto rounded-xl border border-border bg-panel2 p-3 font-mono text-[11px] leading-relaxed">{d.log_tail}</pre>}
      </Card>
      <Card icon={<Activity className="size-4" />} title="Drift (PSI per feature)" hint="how far live inputs moved from the training data">
        {!d.drift ? (
          <div className="space-y-2 text-sm text-muted">
            <div>Needs at least 20 logged predictions ({d.n_logged_predictions ?? 0} so far).</div>
            <Bar fraction={(d.n_logged_predictions ?? 0) / 20} />
          </div>
        ) : (
          <>
            <div className="mb-3 flex flex-wrap gap-3 text-xs text-muted">
              <span>n=<b className="font-mono text-fg">{d.drift.n_rows}</b></span>
              <span>prediction PSI <b className="font-mono text-fg">{fmt(d.drift.prediction_psi)}</b></span>
              <span className="flex items-center gap-1"><span className="size-2 rounded-full bg-ok" />&lt; 0.1 stable</span>
              <span className="flex items-center gap-1"><span className="size-2 rounded-full bg-warn" />&gt; 0.1 watch</span>
              <span className="flex items-center gap-1"><span className="size-2 rounded-full bg-err" />&gt; 0.25 alert</span>
            </div>
            <div className="space-y-1.5">{d.drift.features.map((f, i) => (
              <div key={f.feature} className="flex items-center gap-2 text-xs">
                <span className="w-36 truncate font-mono" title={f.feature}>{f.feature}</span>
                <Bar fraction={Math.min(1, f.psi / 0.4)} color={f.status === 'alert' ? 'var(--err)' : f.status === 'warn' ? 'var(--warn)' : 'var(--ok)'} delay={i * 40} />
                <span className="w-12 text-right font-mono tabular-nums">{fmt(f.psi)}</span>
                <Badge tone={f.status === 'alert' ? 'err' : f.status === 'warn' ? 'warn' : 'ok'}>{f.status}</Badge>
              </div>))}</div>
          </>
        )}
      </Card>
    </div>
  )
}
