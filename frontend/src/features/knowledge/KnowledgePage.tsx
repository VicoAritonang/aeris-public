import type React from 'react'
import { useQuery } from '@tanstack/react-query'
import { Background, BackgroundVariant, MarkerType, ReactFlow, type Edge, type Node } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { BookOpen, ExternalLink, Network, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { get } from '@/api/client'
import { Badge, Card, Empty, Input, PageHeader, Spinner, Stat } from '@/components/ui'
import { radialLayout } from '@/lib/graphLayout'
import { cn } from '@/lib/utils'

interface Stats {
  version: string; cards: number; concepts: number; relations: number; chunks: number; sources: number; dense: boolean
  cards_by_discipline: Record<string, number>; licenses: Record<string, number>
}
interface DisciplineOut { id: string; name: string; description: string; overview: string; n_cards: number; phases: string[] }
interface Hit {
  kind: 'card' | 'chunk'; id: string; score: number
  title?: string; guidance?: string; rationale?: string; discipline?: string; severity?: string; conditions?: string[]; origin?: string
  heading?: string; text?: string; url?: string; license?: string
}
interface CardDetail extends Hit { evidence: { id: string; heading: string; text: string; url: string; license: string }[] }
interface GraphOut { seeds: string[]; nodes: { id: string; name: string; kind: string; description: string; depth: number }[]; links: { source: string; target: string; rel: string }[] }

const sevTone = (s?: string) => (s === 'warning' ? 'warn' : s === 'advice' ? 'accent' : 'neutral') as 'warn' | 'accent' | 'neutral'
const KIND_COLOR: Record<string, string> = {
  pitfall: 'var(--err)', technique: 'var(--accent)', metric: 'var(--ok)', model_family: 'var(--link)', principle: 'var(--warn)',
}

/** Knowledge base browser (ADR-0010): what the agent knows about professional data-science practice, with sources. */
export function KnowledgePage() {
  const [q, setQ] = useState('')
  const [term, setTerm] = useState('')
  const [disc, setDisc] = useState<string | null>(null)
  const [open, setOpen] = useState<string | null>(null)
  const stats = useQuery({ queryKey: ['kb-stats'], queryFn: () => get<Stats>('/api/knowledge/stats') })
  const discs = useQuery({ queryKey: ['kb-disc'], queryFn: () => get<DisciplineOut[]>('/api/knowledge/disciplines') })
  const search = useQuery({
    queryKey: ['kb-search', term, disc],
    queryFn: () => get<{ hits: Hit[]; concepts: string[] }>(`/api/knowledge/search?q=${encodeURIComponent(term)}&k=12${disc ? `&discipline=${disc}` : ''}`),
    enabled: term.length >= 2,
  })
  const browse = useQuery({
    queryKey: ['kb-cards', disc],
    queryFn: () => get<Hit[]>(`/api/knowledge/cards?discipline=${disc}&limit=60`),
    enabled: !!disc && term.length < 2,
  })
  const seeds = search.data?.concepts ?? []
  const graph = useQuery({
    queryKey: ['kb-graph', seeds.join(',')],
    queryFn: () => get<GraphOut>(`/api/knowledge/graph?${seeds.map((s) => `concept=${encodeURIComponent(s)}`).join('&')}&depth=1&max_nodes=40`),
  })
  if (!stats.data) return <Spinner />
  const s = stats.data
  const current = discs.data?.find((d) => d.id === disc)
  const hits: Hit[] = term.length >= 2 ? search.data?.hits ?? [] : (browse.data ?? []).map((c) => ({ ...c, kind: 'card' as const }))
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6 lg:p-10">
      <PageHeader title="Knowledge" meta={<span>The professional data-science playbook the agent consults: practice cards, a concept graph and cited source passages.</span>} />
      {s.cards === 0
        ? <Empty title="Knowledge base is empty">Build it with <code className="font-mono">aeris knowledge build --builtin</code> or add your own documents with <code className="font-mono">aeris knowledge add</code>.</Empty>
        : (
          <>
            <div className="anim-rise grid grid-cols-2 gap-2 md:grid-cols-5">
              <Stat label="practice cards" value={s.cards} />
              <Stat label="concepts" value={s.concepts} />
              <Stat label="relations" value={s.relations} />
              <Stat label="source passages" value={s.chunks} sub={`${s.sources} sources`} />
              <Stat label="retrieval" value={s.dense ? 'hybrid' : 'BM25'} sub={`version ${s.version}`} />
            </div>
            <form className="anim-rise relative" onSubmit={(e) => { e.preventDefault(); setTerm(q.trim()) }}>
              <Search className="pointer-events-none absolute top-1/2 left-3.5 size-4 -translate-y-1/2 text-muted" />
              <Input aria-label="search knowledge" className="h-11 rounded-xl pl-10 text-[14px]" placeholder="e.g. validation for grouped customers, threshold for imbalanced fraud, target encoding leakage"
                value={q} onChange={(e) => setQ(e.target.value)} />
            </form>
            <div className="flex flex-wrap gap-1.5">
              {(discs.data ?? []).map((d) => (
                <button key={d.id} onClick={() => setDisc(disc === d.id ? null : d.id)}
                  className={cn('rounded-full border px-3 py-1 text-[12.5px] transition-colors', disc === d.id ? 'border-accent/50 bg-accent/10 font-[560] text-fg' : 'border-border bg-panel text-muted hover:border-border-strong hover:text-fg')}>
                  {d.name} <span className="opacity-60">{d.n_cards}</span>
                </button>))}
            </div>
            {current && term.length < 2 && (
              <Card icon={<BookOpen className="size-4" />} title={current.name} hint={current.phases.join(' · ')}>
                <p className="text-sm leading-relaxed">{current.overview || current.description}</p>
              </Card>)}
            <div className="grid gap-5 lg:grid-cols-[1fr_420px]">
              <div className="space-y-2">
                {search.isFetching && <Spinner />}
                {!hits.length && !search.isFetching && (
                  <Empty title={term ? 'No matches' : 'Search or pick a discipline'}>Cards marked <b>warning</b> are practices whose violation gives wrong or optimistic results.</Empty>)}
                {hits.map((h, i) => h.kind === 'card'
                  ? <CardHit key={h.id} h={h} i={i} open={open === h.id} onToggle={() => setOpen(open === h.id ? null : h.id)} />
                  : <PassageHit key={h.id} h={h} i={i} />)}
              </div>
              <Card icon={<Network className="size-4" />} title="Concept graph" hint={seeds.length ? 'around your search' : 'most connected concepts'} bodyClass="p-0">
                <ConceptGraph data={graph.data} />
              </Card>
            </div>
            <p className="text-xs text-muted">
              Sources: {Object.entries(s.licenses).map(([k, v]) => `${k} (${v})`).join(', ')}. Every passage keeps its URL and license; cards marked synthesized were
              written by the synthesis model from the discipline evidence. Extend it with your own playbooks: <code className="font-mono">aeris knowledge add FILE</code>.
            </p>
          </>)}
    </div>
  )
}

function CardHit({ h, i, open, onToggle }: { h: Hit; i: number; open: boolean; onToggle: () => void }) {
  const detail = useQuery({ queryKey: ['kb-card', h.id], queryFn: () => get<CardDetail>(`/api/knowledge/cards/${h.id}`), enabled: open })
  return (
    <div className="anim-rise rounded-xl border border-border bg-panel p-4 shadow-sm transition-colors hover:border-border-strong" style={{ '--i': i } as React.CSSProperties}>
      <button className="w-full text-left" onClick={onToggle} aria-expanded={open}>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone={sevTone(h.severity)}>{h.severity}</Badge>
          <span className="font-medium">{h.title}</span>
          <span className="text-xs text-muted">{h.discipline?.replaceAll('_', ' ')}</span>
          {h.origin === 'synthesized' && <Badge>synthesized</Badge>}
        </div>
        <p className="mt-1.5 text-sm">{h.guidance}</p>
        {h.rationale && <p className="mt-1 text-xs text-muted">Why: {h.rationale}</p>}
        {!!h.conditions?.length && <div className="mt-1.5 flex flex-wrap gap-1">{h.conditions.map((c) => <Badge key={c}>when {c.replaceAll('_', ' ')}</Badge>)}</div>}
      </button>
      {open && (
        <div className="mt-3 space-y-2 border-t border-border pt-2">
          {!detail.data ? <Spinner /> : detail.data.evidence.length === 0
            ? <div className="text-xs text-muted">No source passage attached.</div>
            : detail.data.evidence.map((e) => <Evidence key={e.id} e={e} />)}
        </div>)}
    </div>
  )
}

function Evidence({ e }: { e: { heading: string; text: string; url: string; license: string } }) {
  return (
    <div className="text-xs">
      <a href={e.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-medium text-link hover:underline">
        {e.heading}<ExternalLink className="size-3" />
      </a>
      <span className="ml-1.5 text-muted">{e.license}</span>
      <p className="mt-1 line-clamp-4 text-muted">{e.text}</p>
    </div>
  )
}

function PassageHit({ h, i }: { h: Hit; i: number }) {
  return (
    <div className="anim-rise rounded-xl border border-dashed border-border-strong p-4" style={{ '--i': i } as React.CSSProperties}>
      <Evidence e={{ heading: h.heading ?? '', text: h.text ?? '', url: h.url ?? '', license: h.license ?? '' }} />
    </div>
  )
}

function ConceptGraph({ data }: { data?: GraphOut }) {
  const { nodes, edges } = useMemo(() => {
    if (!data) return { nodes: [] as Node[], edges: [] as Edge[] }
    const placed = radialLayout(data.nodes)
    const nodes: Node[] = placed.map((n) => ({
      id: n.id, position: { x: n.x, y: n.y },
      data: { label: <div title={n.description} className="text-[11px] leading-tight"><div className="font-medium">{n.name}</div><div className="opacity-60">{n.kind.replaceAll('_', ' ')}</div></div> },
      style: { width: 150, borderRadius: 10, border: '1px solid var(--border)', borderLeft: `3px solid ${KIND_COLOR[n.kind] ?? 'var(--muted)'}`, boxShadow: 'var(--sh-sm)',
        background: n.depth === 0 ? 'var(--panel2)' : 'var(--panel)', color: 'var(--fg)', padding: '5px 7px' },
    }))
    const edges: Edge[] = data.links.map((l, i) => ({
      id: `e${i}`, source: l.source, target: l.target, label: l.rel.replaceAll('_', ' '),
      labelStyle: { fontSize: 9, fill: 'var(--muted)' }, labelBgStyle: { fill: 'var(--panel)' },
      style: { stroke: 'var(--border)', strokeWidth: 1.2 }, markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--muted)' },
    }))
    return { nodes, edges }
  }, [data])
  if (!data) return <div className="p-4"><Spinner /></div>
  if (!data.nodes.length) return <div className="p-4 text-sm text-muted">No concepts linked to this search.</div>
  return (
    <div className="h-[560px]">
      <ReactFlow nodes={nodes} edges={edges} fitView proOptions={{ hideAttribution: true }} nodesConnectable={false}>
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="var(--grid)" />
      </ReactFlow>
    </div>
  )
}
