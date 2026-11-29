import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate } from '@tanstack/react-router'
import { ArrowUpRight, Flower2, Plus } from 'lucide-react'
import { useState, type CSSProperties } from 'react'
import { get, post, toastError } from '@/api/client'
import type { Project } from '@/api/types'
import { Badge, Button, Crumbs, Empty, Input, PageHeader, Skeleton } from '@/components/ui'
import { timeAgo } from '@/lib/utils'
import { brand, brandText } from '@/lib/brand'

export function ProjectsPage() {
  const qc = useQueryClient()
  const nav = useNavigate()
  const { data, isLoading } = useQuery({ queryKey: ['projects'], queryFn: () => get<Project[]>('/api/projects') })
  const [name, setName] = useState('')
  const create = useMutation({
    mutationFn: () => post<Project>('/api/projects', { name }),
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['projects'] })
      nav({ to: '/p/$pid', params: { pid: p.id } })
    },
    onError: toastError,
  })
  const demo = useMutation({
    mutationFn: async () => {
      const p = await post<Project>('/api/projects', { name: 'Iris demo' })
      await post(`/api/projects/${p.id}/datasets/builtin`, { name: 'iris' })
      return p
    },
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['projects'] })
      nav({ to: '/p/$pid', params: { pid: p.id } })
    },
    onError: toastError,
  })
  return (
    <div className="mx-auto max-w-7xl space-y-8 p-6 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><span>Workspace</span><span>Projects</span></Crumbs>}
        title="Projects"
        meta={<span>One project per question you want answered. It holds the datasets, runs and models.</span>}
        actions={
          <form className="flex w-full max-w-md items-center gap-2" onSubmit={(e) => { e.preventDefault(); if (name.trim()) create.mutate() }}>
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Churn prediction" aria-label="Project name" className="min-w-64" />
            <Button variant="primary" loading={create.isPending} disabled={!name.trim()}><Plus className="size-4" />Create</Button>
          </form>
        }
      />

      {isLoading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-44 rounded-xl" />)}</div>
      ) : !data?.length ? (
        <Empty title="No projects yet" action={
          <Button variant="secondary" loading={demo.isPending} onClick={() => demo.mutate()}><Flower2 className="size-4" />Try it with the Iris dataset</Button>
        }>
          Name a project above and add your own data, or start with Iris: 150 flowers, 4 measurements, 3 species. A full run takes about a minute.
        </Empty>
      ) : (
        <div className="stagger grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {data.map((p, i) => <ProjectCard key={p.id} p={p} i={i} />)}
        </div>
      )}
    </div>
  )
}

function hue(s: string) {
  let h = 0
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) % 997
  return h / 997
}

/** A project card with its progress through data → run → production (brand ramp = how far along). */
function ProjectCard({ p, i }: { p: Project; i: number }) {
  const steps = [
    { label: 'data', done: p.n_datasets > 0 },
    { label: 'run', done: p.n_runs > 0 },
    { label: 'production', done: !!p.production_model_version_id },
  ]
  const reached = steps.filter((s) => s.done).length
  const t = 0.15 + hue(p.id) * 0.7
  return (
    <Link to="/p/$pid" params={{ pid: p.id }} style={{ '--i': i } as CSSProperties}
      className="lift group flex flex-col rounded-xl border border-border bg-panel p-5 shadow-sm hover:border-border-strong">
      <div className="flex items-start gap-3">
        <span className="grid size-10 shrink-0 place-items-center rounded-xl text-[15px] font-[680] shadow-[var(--btn-hi),var(--sh-sm)]"
          style={{ background: `linear-gradient(135deg, ${brand(t - 0.15)}, ${brand(t + 0.15)})`, color: brandText(t + 0.15) }}>
          {p.name.slice(0, 1).toUpperCase()}
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-[15.5px] font-[620] tracking-[-0.016em]">{p.name}</div>
          <div className="mt-0.5 truncate font-mono text-[11.5px] text-faint">{p.slug} · {timeAgo(p.created_at)}</div>
        </div>
        <ArrowUpRight className="size-4 shrink-0 text-faint transition-all duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-fg" />
      </div>
      <dl className="mt-6 grid grid-cols-3 gap-3">
        <div><dt className="text-[12px] text-muted">Datasets</dt><dd className="display mt-0.5 text-[20px] tabular-nums">{p.n_datasets}</dd></div>
        <div><dt className="text-[12px] text-muted">Runs</dt><dd className="display mt-0.5 text-[20px] tabular-nums">{p.n_runs}</dd></div>
        <div><dt className="text-[12px] text-muted">Status</dt><dd className="mt-1.5">{p.production_model_version_id ? <Badge tone="ok" dot>production</Badge> : <Badge>{p.n_runs ? 'exploring' : 'new'}</Badge>}</dd></div>
      </dl>
      <div className="mt-5 flex items-center gap-1.5" title={`Progress: ${steps.map((s) => `${s.label} ${s.done ? '✓' : '·'}`).join('  ')}`}>
        {steps.map((s, k) => (
          <span key={s.label} className="h-1 flex-1 rounded-full transition-colors" style={{ background: s.done ? brand(0.3 + k * 0.35) : 'color-mix(in oklab, var(--fg) 8%, transparent)' }} />
        ))}
        <span className="ml-1.5 font-mono text-[10.5px] text-faint tabular-nums">{reached}/3</span>
      </div>
    </Link>
  )
}
