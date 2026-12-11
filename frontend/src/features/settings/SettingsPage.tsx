import type React from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Cpu, KeyRound, PlugZap, Route } from 'lucide-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { get, post, toastError } from '@/api/client'
import { Badge, Button, Card, Input, Label, PageHeader, Spinner, Table } from '@/components/ui'

interface ProvidersOut {
  preset: string
  effective_preset?: string
  providers: { id: string; base_url: string | null; key_present: boolean; supports_vision: boolean }[]
  routes: Record<string, { model: string; fallbacks: string[] }>
}

interface SystemOut {
  version: string
  python: string
  cpu_count: number
  gpu: string | null
  workspace: string
  workers: number
  libraries: Record<string, string | null>
  model_families: Record<string, boolean>
  native_kernels: { available: boolean; version?: string; threads?: number }
  llm_preset: string
  device?: { backend: string; name: string | null; memory_gb: number | null; gpu: boolean; families: string[]; setting: string }
  knowledge?: { version: string; cards: number; concepts: number; chunks: number; dense: boolean }
}

export function SettingsPage() {
  const sys = useQuery({ queryKey: ['system'], queryFn: () => get<SystemOut>('/api/system') })
  const prov = useQuery({ queryKey: ['providers'], queryFn: () => get<ProvidersOut>('/api/llm/providers') })
  const check = useMutation({ mutationFn: () => post<{ id: string; ok: boolean; latency_ms?: number; n_models?: number; error?: string; configured: boolean }[]>('/api/llm/providers/check'), onError: toastError })
  const [token, setToken] = useState(() => {
    try {
      return localStorage.getItem('aeris_token') ?? ''
    } catch {
      return ''
    }
  })
  if (!sys.data || !prov.data) return <Spinner />
  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6 lg:p-10">
      <PageHeader title="Settings" meta={<span>Which LLMs drive the agent, and what this machine can run.</span>} />
      <Card className="anim-rise" icon={<PlugZap className="size-4" />} title="LLM providers" actions={<Button size="sm" loading={check.isPending} onClick={() => check.mutate()}>Test connections</Button>}>
        <div className="mb-2 text-sm">Preset <Badge tone="accent">{prov.data.preset}</Badge>{prov.data.effective_preset && prov.data.effective_preset !== prov.data.preset && <> → <Badge>{prov.data.effective_preset}</Badge></>} <span className="text-xs text-muted">(AERIS_LLM_PRESET = auto | openai | mini | jev | free | offline; keys come from .env and are never shown)</span></div>
        <Table head={['Provider', 'Key', 'Vision', 'Test']}>
          {prov.data.providers.map((p) => {
            const r = check.data?.find((c) => c.id === p.id)
            return (
              <tr key={p.id}>
                <td className="px-3 py-1.5"><span className="font-medium">{p.id}</span> <span className="font-mono text-[11px] text-muted">{p.base_url}</span></td>
                <td className="px-3 py-1.5">{p.key_present ? <Badge tone="ok">present</Badge> : <Badge>missing</Badge>}</td>
                <td className="px-3 py-1.5">{p.supports_vision ? 'yes' : 'no'}</td>
                <td className="px-3 py-1.5 text-xs">{r ? (r.ok ? <Badge tone="ok" className="anim-pop">{r.n_models} models · {r.latency_ms} ms</Badge> : <span className="text-err">{r.error ?? 'not configured'}</span>) : ''}</td>
              </tr>)
          })}
        </Table>
        <h4 className="mt-6 mb-2 flex items-center gap-1.5 text-[13.5px] font-[600]"><Route className="size-4 text-link" />Role routing <span className="font-normal text-xs text-muted">· planner decides, critic reviews, vision reads plots</span></h4>
        <Table head={['Role', 'Primary', 'Fallbacks']}>
          {Object.entries(prov.data.routes).map(([role, r]) => (
            <tr key={role}><td className="px-3 py-1.5 font-medium">{role}</td><td className="px-3 py-1.5 font-mono text-xs">{r.model || '—'}</td><td className="px-3 py-1.5 font-mono text-xs">{r.fallbacks.join(', ')}</td></tr>))}
        </Table>
        <p className="mt-2 text-xs text-muted">Override per project in aeris.yaml → llm.roles (docs/13).</p>
      </Card>
      <Card className="anim-rise" style={{ '--i': 1 } as React.CSSProperties} icon={<KeyRound className="size-4" />} title="API token" hint="only needed when the server is not bound to localhost">
        <div className="flex items-end gap-2">
          <div className="flex-1"><Label>Bearer token</Label><Input type="password" value={token} onChange={(e) => setToken(e.target.value)} /></div>
          <Button onClick={() => { try { localStorage.setItem('aeris_token', token); toast.dismiss('aeris-auth'); toast.success('Token saved') } catch { toast.error('Browser storage is unavailable') } }}>Save</Button>
        </div>
      </Card>
      <Card className="anim-rise" style={{ '--i': 2 } as React.CSSProperties} icon={<Cpu className="size-4" />} title="System">
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
          {[['AERIS', sys.data.version], ['Python', sys.data.python], ['CPUs · workers', `${sys.data.cpu_count} · ${sys.data.workers}`], ['GPU', sys.data.gpu ?? 'none']].map(([k, v]) => (
            <div key={k} className="rounded-xl border border-border bg-panel2/50 px-3.5 py-2.5"><div className="text-[12px] text-muted">{k}</div><div className="mt-0.5 font-mono text-[13px] font-medium">{v}</div></div>))}
        </div>
        <div className="mt-3 text-xs text-muted">workspace <span className="font-mono text-fg">{sys.data.workspace}</span></div>
        <div className="mt-5 mb-1.5 text-[12.5px] font-[600]">Libraries</div>
        <div className="flex flex-wrap gap-1">{Object.entries(sys.data.libraries).map(([k, v]) => <Badge key={k} tone={v ? 'neutral' : 'warn'}>{k} {v ?? 'missing'}</Badge>)}</div>
        <div className="mt-5 mb-1.5 text-[12.5px] font-[600]">Rust kernels <span className="font-normal text-muted">· profiling, metrics, bootstrap CIs, ensembling, silhouette (ADR-0009)</span></div>
        {sys.data.native_kernels.available
          ? <Badge tone="ok">aeris_native {sys.data.native_kernels.version} · {sys.data.native_kernels.threads} threads</Badge>
          : <Badge tone="warn">NumPy fallback · uv sync --extra native</Badge>}
        <div className="mt-5 mb-1.5 text-[12.5px] font-[600]">GPU acceleration <span className="font-normal text-muted">· AERIS_DEVICE = auto | cpu | gpu (ADR-0011)</span></div>
        {sys.data.device?.gpu
          ? <div className="flex flex-wrap gap-1"><Badge tone="ok">{sys.data.device.backend} · {sys.data.device.name}{sys.data.device.memory_gb ? ` · ${sys.data.device.memory_gb} GB` : ''}</Badge>
              {sys.data.device.families.map((f) => <Badge key={f}>{f}</Badge>)}<Badge>{sys.data.device.setting}</Badge></div>
          : <Badge>CPU only · install a CUDA/ROCm PyTorch build or use an NVIDIA GPU for XGBoost/CatBoost</Badge>}
        {sys.data.knowledge && <>
          <div className="mt-5 mb-1.5 text-[12.5px] font-[600]">Knowledge base <span className="font-normal text-muted">· practice cards the agent consults (ADR-0010)</span></div>
          <Badge tone={sys.data.knowledge.cards ? 'ok' : 'warn'}>{sys.data.knowledge.cards} cards · {sys.data.knowledge.concepts} concepts · {sys.data.knowledge.chunks} passages · {sys.data.knowledge.dense ? 'hybrid' : 'BM25'} · {sys.data.knowledge.version}</Badge>
        </>}
        <div className="mt-5 mb-1.5 text-[12.5px] font-[600]">Model families <span className="font-normal text-muted">· green = available on this machine</span></div>
        <div className="flex flex-wrap gap-1">{Object.entries(sys.data.model_families).map(([k, v]) => <Badge key={k} tone={v ? 'ok' : 'neutral'}>{k}</Badge>)}</div>
      </Card>
    </div>
  )
}
