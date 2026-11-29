import { useQuery } from '@tanstack/react-query'
import { Background, BackgroundVariant, MarkerType, ReactFlow, ReactFlowProvider, type Edge, type Node } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { get } from '@/api/client'
import { Empty, Spinner } from '@/components/ui'
import { viridis } from '@/lib/viridis'

interface Step {
  kind: string
  method: string
  columns: { mode: string; names?: string[] | null }
  params: { name: string; value: unknown }[]
  applies_to: string
  rationale?: string | null
}

/** Current prep pipeline as a node chain; edges animate the data flowing through; each step shows its rationale (docs/12 §2). */
export function PipelineFlow({ pid, pipelineId }: { pid: string; pipelineId?: string | null }) {
  const q = useQuery({
    queryKey: ['pipeline', pipelineId],
    queryFn: () => get<{ id: string; version: number; steps_json: Step[] }>(`/api/projects/${pid}/pipelines/${pipelineId}`),
    enabled: !!pipelineId,
    refetchInterval: 5000,
  })
  if (!pipelineId) return <Empty title="No pipeline yet">The agent builds it in the PREPARE phase: imputation, encoding, scaling and feature steps, each with its reason.</Empty>
  if (!q.data) return <Spinner />
  const steps = q.data.steps_json ?? []
  const all = [{ kind: 'input', method: 'raw features' }, ...steps, { kind: 'auto', method: 'compiler: impute/encode/scale as needed per model family' }, { kind: 'model', method: 'estimator (per trial)' }]
  const nodes: Node[] = all.map((s, i) => {
    const st = s as Step
    const c = viridis(i / Math.max(1, all.length - 1))
    return {
      id: String(i),
      position: { x: 40, y: i * 110 },
      data: { label: (
        <div className="text-left text-[11px] leading-snug" title={st.rationale ?? ''}>
          <div className="font-mono text-xs font-[600]">{s.kind}{s.method ? <span className="font-normal opacity-80">.{s.method}</span> : ''}</div>
          {st.columns && <div className="opacity-80">on {st.columns.mode === 'names' ? (st.columns.names ?? []).slice(0, 4).join(', ') : st.columns.mode}</div>}
          {st.params?.length ? <div className="font-mono opacity-70">{st.params.map((p) => `${p.name}=${String(p.value)}`).join(', ')}</div> : null}
          {st.applies_to && st.applies_to !== 'all_models' && <div className="opacity-70">only {st.applies_to}</div>}
          {st.rationale && <div className="mt-1 line-clamp-2 italic opacity-60">{st.rationale}</div>}
        </div>) },
      style: { width: 380, borderRadius: 12, border: '1px solid var(--border)', borderLeft: `4px solid ${c}`, background: 'var(--panel)', color: 'var(--fg)', padding: '10px 12px', boxShadow: 'var(--sh-md)' },
    }
  })
  const edges: Edge[] = all.slice(1).map((_, i) => ({
    id: `e${i}`, source: String(i), target: String(i + 1), animated: true,
    style: { stroke: 'var(--accent)', strokeWidth: 1.6 }, markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--accent)' },
  }))
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2 text-[12.5px] text-muted">
        <span className="font-mono">{q.data.id} · v{q.data.version}</span>
        <span>· learned steps are fitted inside each CV fold, so nothing leaks from validation data</span>
      </div>
      <div className="h-[calc(100vh-280px)] min-h-96 overflow-hidden rounded-xl border border-border bg-canvas">
        <ReactFlowProvider>
          <ReactFlow nodes={nodes} edges={edges} fitView proOptions={{ hideAttribution: true }}>
            <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="var(--grid)" />
          </ReactFlow>
        </ReactFlowProvider>
      </div>
    </div>
  )
}
