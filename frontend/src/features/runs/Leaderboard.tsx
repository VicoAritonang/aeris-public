import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { Star } from 'lucide-react'
import { get } from '@/api/client'
import type { Trial } from '@/api/types'
import { Badge, Empty, Skeleton, Table } from '@/components/ui'
import { cn, fmt, fmtScore, shortId } from '@/lib/utils'
import { goodness, robustRange, viridis } from '@/lib/viridis'

export function Leaderboard({ pid, rid, metric, tick }: { pid: string; rid?: string; metric?: string; tick?: number }) {
  const q = useQuery({
    queryKey: ['trials', pid, rid, tick],
    queryFn: () => get<Trial[]>(`/api/projects/${pid}/trials?sort=cv_desc${rid ? `&run_id=${rid}` : ''}`),
    placeholderData: (p) => p,
  })
  if (!q.data) return <div className="space-y-2">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-9" />)}</div>
  if (!q.data.length) return <Empty title="No trials yet">Models appear here as soon as the agent trains them, ranked by cross-validated score.</Empty>
  const m = metric ?? q.data[0]?.primary_metric ?? ''
  const scored = q.data.filter((t) => t.cv_mean !== null && t.cv_mean !== undefined && t.family !== 'dummy').map((t) => t.cv_mean as number)
  const { lo, hi, clipped } = robustRange(scored, m)
  return (
    <div>
      <div className="mb-3 flex items-center gap-2 text-[12px] text-muted">
        <span>bar = {m} relative to the other trials{clipped ? ' (worst 10% clipped)' : ''}</span>
        <span className="viridis-bar h-1.5 w-20 rounded-full" /><span>worse → better</span>
      </div>
      <div className="overflow-hidden rounded-xl border border-border bg-panel shadow-sm">
      <Table head={['#', 'Trial', 'Family', 'Operator', `${m} CV`, 'Train', 'Fit s', 'Flags', 'Status']}>
        {q.data.map((t, i) => {
          const train = t.train_json?.[m]
          const g = goodness(t.cv_mean, lo, hi, m)
          const ok = t.status === 'ok' && t.cv_mean !== null && t.cv_mean !== undefined
          const best = i === 0 && ok && t.family !== 'dummy' && g >= 0.999
          return (
            <tr key={t.id} className={cn('anim-fade hover:bg-panel2/60', best && 'bg-best/6')}>
              <td className="px-3 py-2 font-mono text-xs text-muted">{best ? <Star className="size-3.5 fill-best text-best" aria-label="best" /> : i + 1}</td>
              <td className="px-3 py-2"><Link to="/p/$pid/trials/$trid" params={{ pid, trid: t.id }} className="font-mono text-xs text-link hover:underline">{shortId(t.id, 8)}</Link></td>
              <td className="px-3 py-2 font-[540]">{t.family}</td>
              <td className="px-3 py-2 text-xs text-muted">{t.operator}</td>
              <td className="px-3 py-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs whitespace-nowrap tabular-nums">{fmtScore(t.cv_mean, t.cv_std)}</span>
                  {ok && <span className="h-1.5 w-12 shrink-0 overflow-hidden rounded-full bg-panel2"><span className="anim-grow block h-full rounded-full" style={{ width: `${10 + g * 90}%`, background: viridis(g) }} /></span>}
                </div>
              </td>
              <td className="px-3 py-2 font-mono text-xs tabular-nums">{fmt(train)}</td>
              <td className="px-3 py-2 font-mono text-xs tabular-nums">{fmt(t.fit_time_s)}</td>
              <td className="px-3 py-2">{(t.flags_json ?? []).map((f) => <Badge key={f} tone={f === 'overfit' || f === 'class_collapse' ? 'warn' : 'neutral'} className="mr-1">{f}</Badge>)}</td>
              <td className="px-3 py-2"><Badge tone={t.status === 'ok' ? 'ok' : 'err'}>{t.status}</Badge></td>
            </tr>
          )
        })}
      </Table>
      </div>
    </div>
  )
}
