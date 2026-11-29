import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useParams } from '@tanstack/react-router'
import { AlertTriangle, BarChart3, Binary, Brush, Calendar, ChevronLeft, ChevronRight, Download, GitBranch, Hash, KeyRound, Play, Table2, Target, Type, TriangleAlert } from 'lucide-react'
import { useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import { toast } from 'sonner'
import { api, get, toastError } from '@/api/client'
import type { Artifact, ColumnProfile, DatasetProfile, DatasetVersion } from '@/api/types'
import { JsonEditor } from '@/components/JsonEditor'
import { PlotCard } from '@/components/PlotView'
import { Badge, Bar, Button, Card, CountUp, Crumbs, Empty, Label, PageHeader, Select, Skeleton, Spinner, Table, Tabs } from '@/components/ui'
import { cn, fmt } from '@/lib/utils'
import { viridis } from '@/lib/viridis'

type Tab = 'grid' | 'profile' | 'plots' | 'versions' | 'clean'

export function DatasetPage() {
  const { pid, dsid } = useParams({ strict: false }) as { pid: string; dsid: string }
  const [tab, setTab] = useState<Tab>('grid')
  const ds = useQuery({ queryKey: ['dataset', dsid], queryFn: () => get<DatasetVersion>(`/api/projects/${pid}/datasets/${dsid}`) })
  if (ds.isLoading || !ds.data) return <Spinner />
  const cols = ds.data.columns_json.map((c) => c.name)
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><Link to="/p/$pid" params={{ pid }}>Project</Link><span>Dataset</span></Crumbs>}
        title={<>{ds.data.name} <span className="ml-1 align-middle font-mono text-[13px] font-normal tracking-normal text-faint">{dsid}</span></>}
        meta={<>
          <span className="font-mono tabular-nums">{ds.data.n_rows.toLocaleString()} rows × {ds.data.n_cols} columns</span><span>·</span>
          <span className="font-mono" title={ds.data.sha256}>sha256 {ds.data.sha256.slice(0, 12)}…</span>
        </>}
        actions={<>
          <a href={`/api/projects/${pid}/datasets/${dsid}/download?format=csv`}><Button variant="secondary"><Download className="size-4" />CSV</Button></a>
          <Link to="/p/$pid/runs/new" params={{ pid }} search={{ ds: dsid } as never}><Button variant="primary"><Play className="size-4" />Run AERIS</Button></Link>
        </>}
      />
      <Tabs<Tab> value={tab} onChange={setTab} tabs={[
        { id: 'grid', label: <><Table2 className="size-4" />Grid</> },
        { id: 'profile', label: <><Hash className="size-4" />Profile</> },
        { id: 'plots', label: <><BarChart3 className="size-4" />Plots</> },
        { id: 'versions', label: <><GitBranch className="size-4" />Versions</> },
        { id: 'clean', label: <><Brush className="size-4" />Cleaning</> },
      ]} />
      <div key={tab} className="anim-rise">
        {tab === 'grid' && <DataGrid pid={pid} dsid={dsid} />}
        {tab === 'profile' && <ProfileView pid={pid} dsid={dsid} columns={cols} />}
        {tab === 'plots' && <PlotsTab pid={pid} dsid={dsid} columns={cols} />}
        {tab === 'versions' && <Versions pid={pid} current={dsid} />}
        {tab === 'clean' && <CleanTab pid={pid} dsid={dsid} />}
      </div>
    </div>
  )
}

const NUMERIC = /int|float|double|decimal|number/i

function DataGrid({ pid, dsid }: { pid: string; dsid: string }) {
  const [offset, setOffset] = useState(0)
  const [sort, setSort] = useState<{ col?: string; desc: boolean }>({ desc: false })
  const limit = 100
  const q = useQuery({
    queryKey: ['rows', dsid, offset, sort],
    queryFn: () => get<{ total: number; columns: { name: string; dtype: string }[]; rows: Record<string, unknown>[] }>(
      `/api/projects/${pid}/datasets/${dsid}/rows?offset=${offset}&limit=${limit}${sort.col ? `&sort=${encodeURIComponent(sort.col)}&desc=${sort.desc}` : ''}`),
    placeholderData: (p) => p,
  })
  if (!q.data) return <Skeleton className="h-96" />
  const { total, columns, rows } = q.data
  return (
    <Card bodyClass="p-0" title={`${total} rows`} hint="click a column header to sort" actions={
      <div className="flex items-center gap-1 font-mono text-xs text-muted tabular-nums">
        {offset + 1}–{Math.min(offset + limit, total)}
        <Button size="sm" variant="ghost" aria-label="previous page" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}><ChevronLeft className="size-4" /></Button>
        <Button size="sm" variant="ghost" aria-label="next page" disabled={offset + limit >= total} onClick={() => setOffset(offset + limit)}><ChevronRight className="size-4" /></Button>
      </div>}>
      <Table className={cn('max-h-[65vh] transition-opacity', q.isFetching && 'opacity-60')} head={columns.map((c) => (
        <button key={c.name} className="group text-left normal-case" onClick={() => setSort({ col: c.name, desc: sort.col === c.name ? !sort.desc : false })}>
          <span className="font-[600] tracking-normal text-fg">{c.name}</span>
          <span className="ml-1 text-link">{sort.col === c.name ? (sort.desc ? '↓' : '↑') : ''}</span>
          <span className={cn('mt-1 block w-fit rounded-[5px] px-1.5 py-px font-mono text-[10px] font-normal tracking-normal', NUMERIC.test(c.dtype) ? 'bg-ink2/12 text-ink2' : 'bg-ok/12 text-ok')}>{c.dtype}</span>
        </button>))}>
        {rows.map((r, i) => (
          <tr key={i} className="hover:bg-panel2/60">
            {columns.map((c) => (
              <td key={c.name} className={cn('px-3 py-1 font-mono text-xs whitespace-nowrap', NUMERIC.test(c.dtype) && 'text-right tabular-nums')}>
                {r[c.name] === null ? <span className="rounded bg-err/10 px-1 text-[10px] text-err">null</span> : fmt(r[c.name], 6)}
              </td>))}
          </tr>
        ))}
      </Table>
    </Card>
  )
}

const TYPE_ICON: Record<string, ReactNode> = {
  numeric: <Hash className="size-3.5" />, categorical: <Type className="size-3.5" />, boolean: <Binary className="size-3.5" />,
  datetime: <Calendar className="size-3.5" />, id: <KeyRound className="size-3.5" />, text: <Type className="size-3.5" />,
}

function ProfileView({ pid, dsid, columns }: { pid: string; dsid: string; columns: string[] }) {
  const [target, setTarget] = useState('')
  const q = useQuery({
    queryKey: ['profile', dsid, target],
    queryFn: () => get<{ profile: DatasetProfile }>(`/api/projects/${pid}/datasets/${dsid}/profile${target ? `?target=${encodeURIComponent(target)}` : ''}`),
  })
  const p = q.data?.profile
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <div><Label hint="adds target stats and mutual information">Target</Label>
          <Select value={target} onChange={(e) => setTarget(e.target.value)} options={[{ value: '', label: '(none)' }, ...columns.map((c) => ({ value: c, label: c }))]} /></div>
      </div>
      {!p ? <div className="grid gap-3 md:grid-cols-5">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-16" />)}</div> : (
        <>
          <div className="stagger grid grid-cols-2 gap-3 md:grid-cols-5">
            <Box i={0} label="rows" v={<CountUp value={p.n_rows} />} /><Box i={1} label="columns" v={<CountUp value={p.n_cols} />} />
            <Box i={2} label="duplicate rows" v={<CountUp value={p.duplicate_rows} />} warn={p.duplicate_rows > 0} />
            <Box i={3} label="ordered rows" v={p.ordering.ordered ? 'yes' : 'no'} warn={p.ordering.ordered} title={p.ordering.detail} />
            <Box i={4} label="memory MB" v={<CountUp value={p.memory_mb} />} />
          </div>
          {p.warnings.length > 0 && (
            <div className="anim-rise rounded-xl border border-warn/30 bg-warn/[.07] p-4">
              <div className="mb-2 flex items-center gap-2 text-[13.5px] font-[600] text-warn"><TriangleAlert className="size-4" />{p.warnings.length} things to look at</div>
              <ul className="space-y-1 text-sm">{p.warnings.map((w, i) => <li key={i} className="flex gap-2"><span className="text-warn">›</span>{w}</li>)}</ul>
            </div>
          )}
          {p.target && <TargetCard p={p} />}
          <div className="stagger grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {p.columns.map((c, i) => <ColumnCard key={c.name} c={c} i={i} isTarget={c.name === p.target?.name} />)}
          </div>
        </>
      )}
    </div>
  )
}

function TargetCard({ p }: { p: DatasetProfile }) {
  const t = p.target!
  const counts = Object.entries(t.class_counts ?? {})
  const maxCount = Math.max(1, ...counts.map(([, v]) => v))
  const mi = p.correlations.mutual_info.slice(0, 12)
  const maxMi = mi[0]?.score || 1
  return (
    <Card title={`Target: ${t.name}`} icon={<Target className="size-4" />} actions={<span className="text-xs text-muted">suggested task <Badge tone="accent">{t.suggested_task}</Badge></span>}>
      <div className="grid gap-6 lg:grid-cols-2">
        {counts.length > 0 && (
          <div>
            <div className="mb-2 flex items-baseline justify-between text-xs text-muted">
              <span className="font-medium text-fg">Class balance</span>
              {t.imbalance_ratio && <span>imbalance ratio <b className="font-mono text-fg">{t.imbalance_ratio}</b></span>}
            </div>
            <div className="space-y-1.5">{counts.map(([k, v], i) => (
              <div key={k} className="flex items-center gap-2 text-xs">
                <span className="w-28 truncate" title={k}>{k}</span>
                <Bar fraction={v / maxCount} color={viridis(counts.length > 1 ? i / (counts.length - 1) : 0.5)} delay={i * 60} />
                <span className="w-10 text-right font-mono tabular-nums text-muted">{v}</span>
              </div>))}</div>
          </div>
        )}
        {mi.length > 0 && (
          <div>
            <div className="mb-2 text-xs"><span className="font-medium">Mutual information with the target</span> <span className="text-muted">· how much each feature tells about it</span></div>
            <div className="space-y-1.5">{mi.map((m, i) => (
              <div key={m.feature} className="flex items-center gap-2 text-xs">
                <span className="w-36 truncate" title={m.feature}>{m.feature}</span>
                <Bar fraction={m.score / maxMi} color={viridis(m.score / maxMi)} delay={i * 50} />
                <span className="w-12 text-right font-mono tabular-nums text-muted">{fmt(m.score)}</span>
              </div>))}</div>
          </div>
        )}
      </div>
    </Card>
  )
}

function ColumnCard({ c, i, isTarget }: { c: ColumnProfile; i: number; isTarget: boolean }) {
  const flagged = c.inferred_type === 'id' || c.inferred_type === 'constant'
  return (
    <div style={{ '--i': Math.min(i, 12) } as CSSProperties} className={cn('lift rounded-xl border bg-panel p-4 shadow-sm', isTarget ? 'border-accent/60' : 'border-border')}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1.5">
          <span className="text-muted">{TYPE_ICON[c.inferred_type] ?? <Hash className="size-3.5" />}</span>
          <span className="truncate font-mono text-sm font-medium">{c.name}</span>
          {isTarget && <Badge tone="accent"><Target className="size-3" />target</Badge>}
        </span>
        <Badge tone={flagged ? 'warn' : 'neutral'}>{flagged && <AlertTriangle className="size-3" />}{c.inferred_type}</Badge>
      </div>
      <div className="mt-2.5 grid grid-cols-2 gap-3 text-[11px] text-muted">
        <div>
          <div className="mb-1 flex justify-between"><span>missing</span><span className={cn('font-mono', c.missing_pct > 0 && 'text-warn')}>{c.missing_pct}%</span></div>
          <Bar fraction={c.missing_pct / 100} color="var(--warn)" className="h-1" />
        </div>
        <div>
          <div className="mb-1 flex justify-between"><span>unique</span><span className="font-mono">{c.unique}</span></div>
          <Bar fraction={(c.unique_pct ?? 0) / 100} color="var(--ink2)" className="h-1" />
        </div>
      </div>
      {c.numeric && c.numeric.mean !== null && (
        <dl className="mt-3 grid grid-cols-4 gap-x-2 gap-y-1 border-t border-border pt-2.5 font-mono text-[11px] tabular-nums">
          {([['mean', c.numeric.mean], ['std', c.numeric.std], ['min', c.numeric.min], ['max', c.numeric.max], ['median', c.numeric.p50], ['skew', c.numeric.skew], ['outliers', c.numeric.outliers_iqr], ['zeros %', c.numeric.zeros_pct]] as const).map(([k, v]) => (
            <div key={k}><dt className="text-[10px] text-muted">{k}</dt><dd>{fmt(v)}</dd></div>))}
        </dl>)}
      {c.categorical && c.categorical.top.length > 0 && (
        <div className="mt-3 space-y-1 border-t border-border pt-2.5">
          {c.categorical.top.slice(0, 5).map(([v, n], k) => {
            const max = c.categorical!.top[0][1] || 1
            return (
              <div key={v} className="flex items-center gap-2 text-[11px]">
                <span className="w-24 truncate font-mono" title={v}>{v}</span>
                <Bar fraction={n / max} color={viridis(0.25 + (k / 5) * 0.6)} className="h-1.5" delay={k * 40} />
                <span className="w-8 text-right font-mono text-muted">{n}</span>
              </div>)
          })}
        </div>)}
    </div>
  )
}

function Box({ label, v, i, warn, title }: { label: string; v: ReactNode; i: number; warn?: boolean; title?: string }) {
  return (
    <div style={{ '--i': i } as CSSProperties} title={title} className={cn('rounded-xl border bg-panel px-4 py-3.5 shadow-sm', warn ? 'border-warn/50' : 'border-border')}>
      <div className="text-[12px] text-muted">{label}</div>
      <div className={cn('display mt-1 text-[22px] leading-tight tabular-nums', warn && 'text-warn')}>{v}</div>
    </div>
  )
}

function PlotsTab({ pid, dsid, columns }: { pid: string; dsid: string; columns: string[] }) {
  const qc = useQueryClient()
  const [target, setTarget] = useState('')
  const arts = useQuery({ queryKey: ['artifacts', pid, 'plot'], queryFn: () => get<Artifact[]>(`/api/projects/${pid}/artifacts?kind=plot`) })
  const plots = useMemo(() => (arts.data ?? []).filter((a) => (a.meta_json as Record<string, unknown>)?.dataset_version_id === dsid), [arts.data, dsid])
  const render = useMutation({
    mutationFn: () => api('POST', `/api/projects/${pid}/tools/render_plots`, { dataset_version_id: dsid, target: target || null }),
    onSuccess: () => { toast.success('Plots rendered'); qc.invalidateQueries({ queryKey: ['artifacts', pid, 'plot'] }) },
    onError: toastError,
  })
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-2">
        <div><Label hint="colors plots by class when set">Target</Label><Select value={target} onChange={(e) => setTarget(e.target.value)} options={[{ value: '', label: '(none)' }, ...columns.map((c) => ({ value: c, label: c }))]} /></div>
        <Button variant="primary" onClick={() => render.mutate()} loading={render.isPending}><BarChart3 className="size-4" />Render standard plots</Button>
      </div>
      {render.isPending && <div className="grid gap-4 lg:grid-cols-2">{[0, 1].map((i) => <Skeleton key={i} className="h-80" />)}</div>}
      {plots.length === 0 ? !render.isPending && (
        <Empty title="No plots for this version yet">Render the standard set: distributions, box plots, correlations, pair plot, PCA and target relations.</Empty>
      ) : (
        <div className="stagger grid gap-4 lg:grid-cols-2">{plots.slice().reverse().slice(0, 16).map((a, i) => <PlotCard key={a.id} artifact={a} style={{ '--i': i } as CSSProperties} />)}</div>
      )}
    </div>
  )
}

function Versions({ pid, current }: { pid: string; current: string }) {
  const nav = useNavigate()
  const q = useQuery({ queryKey: ['datasets', pid], queryFn: () => get<DatasetVersion[]>(`/api/projects/${pid}/datasets`) })
  if (!q.data) return <Spinner />
  const byId = Object.fromEntries(q.data.map((d) => [d.id, d]))
  const depth = (d: DatasetVersion): number => (d.parent_id && byId[d.parent_id] ? 1 + depth(byId[d.parent_id]) : 0)
  return (
    <Card title="Lineage" icon={<GitBranch className="size-4" />} hint="versions are immutable; each child records the operations that produced it">
      <ul className="stagger space-y-1.5">
        {q.data.map((d, i) => {
          const dep = depth(d)
          const active = d.id === current
          return (
            <li key={d.id} style={{ paddingLeft: dep * 28, '--i': i } as CSSProperties} className="relative">
              {dep > 0 && <span aria-hidden className="absolute top-0 h-1/2 w-4 rounded-bl-md border-b-2 border-l-2 border-border" style={{ left: dep * 28 - 18 }} />}
              <button onClick={() => nav({ to: '/p/$pid/data/$dsid', params: { pid, dsid: d.id } })}
                className={cn('flex w-full flex-wrap items-center gap-2 rounded-xl border px-3.5 py-2.5 text-left text-sm transition-colors', active ? 'border-accent/50 bg-accent/[.07]' : 'border-border hover:bg-panel2')}>
                <span className={cn('size-2 rounded-full', active ? 'bg-accent anim-ring' : 'bg-border')} />
                <span className={cn('font-mono text-xs', active ? 'font-semibold text-link' : '')}>{d.id}</span>
                <span className="font-mono text-xs text-muted">{d.n_rows}×{d.n_cols}</span>
                {d.ops_json?.map((o, k) => <Badge key={k} className="max-w-xs truncate">{String(o.op)}{o.reason ? `: ${String(o.reason)}` : ''}</Badge>)}
              </button>
            </li>)
        })}
      </ul>
    </Card>
  )
}

const CLEAN_EXAMPLE = { ops: [{ kind: 'drop_duplicates' }], reason: 'remove exact duplicate rows' }
const CLEAN_OPS = ['drop_duplicates', 'drop_columns', 'cast_types', 'replace_values', 'drop_rows_where', 'normalize_case']

function CleanTab({ pid, dsid }: { pid: string; dsid: string }) {
  const qc = useQueryClient()
  const nav = useNavigate()
  const tools = useQuery({ queryKey: ['tools'], queryFn: () => get<{ name: string; input_schema: Record<string, unknown> }[]>('/api/tools') })
  const [val, setVal] = useState<unknown>(CLEAN_EXAMPLE)
  const [valid, setValid] = useState(true)
  const schema = tools.data?.find((t) => t.name === 'clean_dataset')?.input_schema
  const run = useMutation({
    mutationFn: () => api<{ output: { dataset_version_id: string }; summary: string }>('POST', `/api/projects/${pid}/tools/clean_dataset`, { ...(val as object), dataset_version_id: dsid }),
    onSuccess: (r) => {
      toast.success(r.summary)
      qc.invalidateQueries({ queryKey: ['datasets', pid] })
      nav({ to: '/p/$pid/data/$dsid', params: { pid, dsid: r.output.dataset_version_id } })
    },
    onError: toastError,
  })
  return (
    <Card title="Manual cleaning" icon={<Brush className="size-4" />} hint="clean_dataset" actions={<Button variant="primary" disabled={!valid} loading={run.isPending} onClick={() => run.mutate()}>Apply → new version</Button>}>
      <p className="mb-2 text-sm text-muted">Only deterministic, non-learned operations belong here. Learned transforms (imputation, scaling, encoding) go into the prep pipeline so they are fitted inside each CV fold.</p>
      <div className="mb-3 flex flex-wrap gap-1">{CLEAN_OPS.map((o) => <Badge key={o} tone="accent">{o}</Badge>)}</div>
      {schema ? <JsonEditor value={CLEAN_EXAMPLE} schema={schema} onChange={(v, ok) => { setVal(v); setValid(ok) }} /> : <Skeleton className="h-64" />}
    </Card>
  )
}
