import type React from 'react'
import { Plot } from '@/components/Plot'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Link, useParams } from '@tanstack/react-router'
import { FlaskConical, GitCompareArrows, SlidersHorizontal } from 'lucide-react'
import { useMemo, useState } from 'react'
import { get, post, toastError } from '@/api/client'
import type { RunInfo, Trial } from '@/api/types'
import { Badge, Button, Card, Crumbs, Empty, PageHeader, Select, Skeleton, Table } from '@/components/ui'
import { cn, fmt, fmtScore, shortId } from '@/lib/utils'
import { goodness, viridis } from '@/lib/viridis'
import { plotTheme } from '@/lib/plotTheme'


interface CompareOut {
  metric: string
  ranking: { trial_id: string; family: string; mean: number; std: number }[]
  pairwise_vs_best: { best: string; other: string; delta: number; p_value: number; meaningfully_better: boolean }[]
  friedman: { applicable: boolean; p_value?: number; critical_difference?: number; avg_ranks?: Record<string, number> }
}

export function ExperimentsPage() {
  const { pid } = useParams({ strict: false }) as { pid: string }
  const [runId, setRunId] = useState('')
  const [family, setFamily] = useState('')
  const [sel, setSel] = useState<string[]>([])
  const runs = useQuery({ queryKey: ['runs', pid], queryFn: () => get<RunInfo[]>(`/api/projects/${pid}/runs?include_manual=true`) })
  const trials = useQuery({ queryKey: ['trials', pid, runId], queryFn: () => get<Trial[]>(`/api/projects/${pid}/trials?sort=cv_desc${runId ? `&run_id=${runId}` : ''}`) })
  const cmp = useMutation({ mutationFn: () => post<CompareOut>(`/api/projects/${pid}/trials/compare`, { trial_ids: sel }), onError: toastError })
  const rows = useMemo(() => (trials.data ?? []).filter((t) => !family || t.family === family), [trials.data, family])
  const okScores = rows.filter((t) => t.status === 'ok' && t.cv_mean !== null && t.cv_mean !== undefined && t.family !== 'dummy').map((t) => t.cv_mean as number)
  const lo = Math.min(...okScores)
  const hi = Math.max(...okScores)
  const families = [...new Set((trials.data ?? []).map((t) => t.family))].sort()
  const toggle = (id: string) => setSel((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))

  const parcoords = useMemo(() => {
    const fam = family || rows.find((t) => t.operator === 'tune')?.family
    const fr = rows.filter((t) => t.family === fam && t.status === 'ok' && t.cv_mean !== null)
    if (fr.length < 3) return null
    const keys = [...new Set(fr.flatMap((t) => Object.keys(t.params_json ?? {})))].filter((k) => fr.every((t) => typeof (t.params_json ?? {})[k] === 'number'))
    if (!keys.length) return null
    return {
      fam,
      data: [{
        type: 'parcoords',
        line: { color: fr.map((t) => t.cv_mean), colorscale: 'Viridis', showscale: true },
        dimensions: [...keys.map((k) => ({ label: k, values: fr.map((t) => (t.params_json ?? {})[k] as number) })), { label: 'cv', values: fr.map((t) => t.cv_mean as number) }],
      }],
    }
  }, [rows, family])

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader crumbs={<Crumbs><span>Project</span><span>Experiments</span></Crumbs>} title="Experiments" meta={<span>Every trial from every run. Tick two or more to test whether one is really better or just lucky on these folds.</span>} />
      <div className="anim-rise flex flex-wrap items-end gap-2" style={{ '--i': 1 } as React.CSSProperties}>
        <Select value={runId} onChange={(e) => setRunId(e.target.value)} options={[{ value: '', label: 'all runs' }, ...(runs.data ?? []).map((r) => ({ value: r.id, label: `${shortId(r.id, 8)} · ${r.goal.slice(0, 40)}` }))]} />
        <Select value={family} onChange={(e) => setFamily(e.target.value)} options={[{ value: '', label: 'all families' }, ...families.map((f) => ({ value: f, label: f }))]} />
        <Button variant="primary" disabled={sel.length < 2} loading={cmp.isPending} onClick={() => cmp.mutate()}><GitCompareArrows className="size-4" />Compare {sel.length} selected</Button>
        {sel.length > 0 && <Button variant="ghost" size="sm" onClick={() => setSel([])}>Clear selection</Button>}
      </div>
      {cmp.data && (
        <Card className="anim-rise" icon={<GitCompareArrows className="size-4" />} title={`Statistical comparison (${cmp.data.metric}, identical folds)`} hint="corrected resampled t-test vs the best">
          <Table head={['Best', 'Other', 'Δ', 'p (corrected t-test)', 'Meaningfully better?']}>
            {cmp.data.pairwise_vs_best.map((p) => (
              <tr key={p.other}>
                <td className="px-3 py-1.5 font-mono text-xs">{shortId(p.best, 8)}</td>
                <td className="px-3 py-1.5 font-mono text-xs">{shortId(p.other, 8)}</td>
                <td className="px-3 py-1.5 tabular-nums">{fmt(p.delta)}</td>
                <td className="px-3 py-1.5 tabular-nums">{fmt(p.p_value)}</td>
                <td className="px-3 py-1.5">{p.meaningfully_better ? <Badge tone="ok">yes, best wins</Badge> : <Badge>tied (within noise)</Badge>}</td>
              </tr>))}
          </Table>
          {cmp.data.friedman.applicable && <div className="mt-2 text-xs text-muted">Friedman p={fmt(cmp.data.friedman.p_value)}, Nemenyi CD={fmt(cmp.data.friedman.critical_difference)}; avg ranks {Object.entries(cmp.data.friedman.avg_ranks ?? {}).map(([k, v]) => `${shortId(k)}:${fmt(v)}`).join(' ')}</div>}
        </Card>
      )}
      {parcoords && (
        <Card className="anim-rise" icon={<SlidersHorizontal className="size-4" />} title={`Hyperparameters vs CV score (${parcoords.fam})`} hint="drag along an axis to filter; yellow lines score best">
          <Plot data={parcoords.data as never} layout={{ height: 320, margin: { l: 60, r: 60, t: 30, b: 20 }, ...plotTheme(10) } as never} useResizeHandler style={{ width: '100%' }} config={{ displaylogo: false }} />
        </Card>
      )}
      <Card bodyClass="p-0" icon={<FlaskConical className="size-4" />} title={`${rows.length} trials`}>
        {!trials.data ? <div className="space-y-2 p-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-8" />)}</div> : !rows.length ? <div className="p-4"><Empty title="No trials">Trials appear here after a run trains its first models.</Empty></div> : (
          <Table className="max-h-[60vh]" head={['', 'Trial', 'Run', 'Family', 'Operator', 'Metric', 'CV', 'Fit s', 'Flags']}>
            {rows.map((t) => (
              <tr key={t.id} className={cn('hover:bg-panel2/60', sel.includes(t.id) && 'bg-accent/6')}>
                <td className="px-3 py-1.5"><input type="checkbox" className="size-4 accent-[var(--accent)]" checked={sel.includes(t.id)} onChange={() => toggle(t.id)} disabled={t.status !== 'ok'} /></td>
                <td className="px-3 py-1.5"><Link to="/p/$pid/trials/$trid" params={{ pid, trid: t.id }} className="font-mono text-xs text-link">{shortId(t.id, 8)}</Link></td>
                <td className="px-3 py-1.5 font-mono text-xs text-muted">{shortId(t.run_id, 6)}</td>
                <td className="px-3 py-1.5">{t.family}</td>
                <td className="px-3 py-1.5 text-xs text-muted">{t.operator}</td>
                <td className="px-3 py-1.5 text-xs">{t.primary_metric}</td>
                <td className="px-3 py-1.5"><span className="flex items-center gap-2 font-mono text-xs whitespace-nowrap"><span className="size-2.5 shrink-0 rounded-sm" style={{ background: t.cv_mean === null || t.cv_mean === undefined ? 'var(--panel2)' : viridis(goodness(t.cv_mean, lo, hi, t.primary_metric ?? undefined)) }} />{fmtScore(t.cv_mean, t.cv_std)}</span></td>
                <td className="px-3 py-1.5 text-xs tabular-nums">{fmt(t.fit_time_s)}</td>
                <td className="px-3 py-1.5">{(t.flags_json ?? []).map((f) => <Badge key={f} className="mr-1">{f}</Badge>)}</td>
              </tr>))}
          </Table>
        )}
      </Card>
    </div>
  )
}
