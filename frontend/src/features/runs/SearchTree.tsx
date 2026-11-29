import { useQuery } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { Background, BackgroundVariant, Controls, MarkerType, ReactFlow, ReactFlowProvider, type Edge, type Node } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useMemo } from 'react'
import { get } from '@/api/client'
import type { SearchNode } from '@/api/types'
import { Empty, Spinner } from '@/components/ui'
import { fmt } from '@/lib/utils'
import { goodness, LOWER_IS_BETTER, robustRange, viridis, viridisText } from '@/lib/viridis'

/** Search tree: node color = CV score on the viridis scale, red border = failed, ★ = best; click opens the trial (docs/12 §2). */
export function SearchTree({ rid, pid, tick }: { rid: string; pid: string; tick: number }) {
  const nav = useNavigate()
  const q = useQuery({
    queryKey: ['tree', rid, tick],
    queryFn: () => get<{ nodes: SearchNode[]; edges: { source: string; target: string; operator: string }[]; best_trial_id?: string; metric?: string }>(`/api/runs/${rid}/tree`),
    placeholderData: (p) => p,
  })
  const flow = useMemo(() => {
    if (!q.data) return { nodes: [] as Node[], edges: [] as Edge[], lo: 0, hi: 0, clipped: false }
    const { nodes, edges, best_trial_id, metric } = q.data
    const ids = new Set(nodes.map((n) => n.trial_id))
    const scores = nodes.filter((n) => n.cv_mean !== null && n.cv_mean !== undefined && n.family !== 'dummy').map((n) => n.cv_mean as number)
    const { lo, hi, clipped } = robustRange(scores, metric)
    const depth: Record<string, number> = {}
    const byId = Object.fromEntries(nodes.map((n) => [n.trial_id, n]))
    const d = (n: SearchNode): number => {
      if (depth[n.trial_id] !== undefined) return depth[n.trial_id]
      const p = n.parent_trial_id && byId[n.parent_trial_id]
      return (depth[n.trial_id] = p && p !== n ? 1 + d(p) : 0)
    }
    const PER_ROW = 6
    const levels: Record<number, number> = {}
    nodes.forEach((n) => { levels[d(n)] = (levels[d(n)] ?? 0) + 1 })
    const levelY: Record<number, number> = {}
    let yAcc = 0
    Object.keys(levels).map(Number).sort((a, b) => a - b).forEach((lv) => { levelY[lv] = yAcc; yAcc += Math.ceil(levels[lv] / PER_ROW) * 95 + 45 })
    const perDepth: Record<number, number> = {}
    const rf: Node[] = nodes.map((n) => {
      const dd = d(n)
      const idx = (perDepth[dd] = (perDepth[dd] ?? -1) + 1)
      const x = idx % PER_ROW
      const row = Math.floor(idx / PER_ROW)
      const ok = n.status === 'ok' && n.cv_mean !== null && n.cv_mean !== undefined
      const good = goodness(n.cv_mean, lo, hi, metric)
      const best = n.trial_id === best_trial_id
      return {
        id: n.trial_id,
        position: { x: x * 190, y: levelY[dd] + row * 95 },
        data: { label: (
          <div className="text-left text-[11px] leading-tight">
            <div className="truncate font-semibold">{best ? '★ ' : ''}{n.family}</div>
            <div className="font-mono">{fmt(n.cv_mean)}{n.cv_std ? ` ±${fmt(n.cv_std, 2)}` : ''}</div>
            <div className="truncate opacity-75">{n.operator}{n.flags.length ? ` · ${n.flags.join(',')}` : ''}</div>
          </div>) },
        style: {
          background: ok ? viridis(good) : 'var(--panel)',
          color: ok ? viridisText(good) : 'var(--muted)',
          border: best ? '2px solid var(--fg)' : n.status === 'ok' ? '1px solid rgb(0 0 0 / .08)' : '2px dashed var(--err)',
          boxShadow: best ? '0 0 0 4px rgb(253 231 37 / .5), 0 12px 28px -10px rgb(0 0 0 / .45)' : 'var(--sh-sm)',
          borderRadius: 12, width: 170, padding: '8px 10px',
        },
      }
    })
    const re: Edge[] = edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => ({
      id: `${e.source}-${e.target}`, source: e.source, target: e.target, label: e.operator,
      markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--muted)' }, style: { stroke: 'var(--muted)', strokeWidth: 1.3 }, labelStyle: { fontSize: 10 },
    }))
    return { nodes: rf, edges: re, lo, hi, clipped }
  }, [q.data])
  if (!q.data) return <Spinner />
  if (!q.data.nodes.length) return <Empty title="No trials yet">Each trained model becomes a node. Children are the edits the agent tried on a parent: tuning, new features, ensembles.</Empty>
  const metric = q.data.metric ?? ''
  const lower = LOWER_IS_BETTER.has(metric)
  return (
    <div className="relative h-[calc(100vh-250px)] min-h-96 overflow-hidden rounded-xl border border-border bg-canvas">
      <ReactFlowProvider>
      <ReactFlow nodes={flow.nodes} edges={flow.edges} fitView nodesDraggable proOptions={{ hideAttribution: true }}
        onNodeClick={(_, n) => nav({ to: '/p/$pid/trials/$trid', params: { pid, trid: n.id } })}>
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="var(--grid)" /><Controls showInteractive={false} />
      </ReactFlow>
      </ReactFlowProvider>
      {flow.hi !== flow.lo && (
        <div className="glass pointer-events-none absolute top-3 right-3 rounded-xl border border-border px-3 py-2.5 text-[11.5px] shadow-md">
          <div className="mb-1.5 font-[560]">CV {metric}</div>
          <div className="viridis-bar h-2 w-40 rounded-full" />
          <div className="mt-0.5 flex justify-between font-mono text-muted"><span>{flow.clipped ? (lower ? '≥' : '≤') : ''}{fmt(lower ? flow.hi : flow.lo)}</span><span>{fmt(lower ? flow.lo : flow.hi)}</span></div>
          {flow.clipped && <div className="text-muted">scale clipped at the worst 10%</div>}
          <div className="mt-1 text-muted">★ best · dashed = failed · click to open</div>
        </div>
      )}
    </div>
  )
}
