import { Plot } from '@/components/Plot'
import { useQuery } from '@tanstack/react-query'
import { authUrl, get } from '@/api/client'
import type { Artifact } from '@/api/types'
import type { CSSProperties } from 'react'
import { plotTheme } from '@/lib/plotTheme'
import { Skeleton } from './ui'


/** Renders the Plotly JSON spec of a plot artifact; falls back to the PNG (docs/12 §3). */
export function PlotView({ artifact, height = 380 }: { artifact: Pick<Artifact, 'id' | 'meta_json'>; height?: number }) {
  const hasSpec = !!artifact.meta_json?.plotly_json_path
  const { data, isLoading, isError } = useQuery({
    queryKey: ['plotly', artifact.id],
    queryFn: () => get<{ data: unknown[]; layout: Record<string, unknown> }>(`/api/artifacts/${artifact.id}?format=plotly`),
    enabled: hasSpec,
    staleTime: Infinity,
  })
  if (hasSpec && isLoading) return <Skeleton className="w-full" style={{ height }} />
  if (!hasSpec || isError || !data) {
    return <img src={authUrl(`/api/artifacts/${artifact.id}`)} alt={artifact.meta_json?.kind} className="mx-auto max-h-[480px] rounded-lg" />
  }
  const layout = {
    ...data.layout,
    autosize: true,
    height,
    template: undefined,
    ...plotTheme(),
  }
  return (
    <Plot data={data.data as never} layout={layout as never} useResizeHandler style={{ width: '100%' }}
      config={{ displaylogo: false, responsive: true }} />
  )
}

export function PlotCard({ artifact, style }: { artifact: Artifact; style?: CSSProperties }) {
  return (
    <figure style={style} className="lift overflow-hidden rounded-xl border border-border bg-panel shadow-sm">
      <figcaption className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
        <span className="text-[13.5px] font-[600] capitalize">{artifact.meta_json?.kind?.replace(/_/g, ' ')}</span>
        <span className="font-mono text-[10.5px] text-faint">{artifact.id.slice(-6)}</span>
      </figcaption>
      <div className="p-2"><PlotView artifact={artifact} /></div>
      {artifact.meta_json?.caption && <p className="border-t border-border bg-panel2/50 px-4 py-2.5 text-[12.5px] leading-relaxed text-muted line-clamp-3" title={artifact.meta_json.caption}>{artifact.meta_json.caption}</p>}
    </figure>
  )
}
