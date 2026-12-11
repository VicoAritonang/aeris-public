import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Check, CheckCircle2, ChevronRight, CircleDashed, CircleHelp, Copy, MessageCircleQuestion, Minus, NotebookPen, ShieldCheck, User, X, XCircle } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { post, toastError } from '@/api/client'
import type { CheckStatus, GateInfo, NotebookCell, NotebookSection, QualityCheck } from '@/api/types'
import { JobGlyph } from '@/components/JobGlyph'
import { LogoMark } from '@/components/LogoMark'
import { Markdown } from '@/components/Markdown'
import { Badge, Button, Input } from '@/components/ui'
import { brand } from '@/lib/brand'
import { TOOL_INFO } from '@/lib/glossary'
import { cn, fmt, PHASES, shortId } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'
import { CellOutput } from './outputs'

type Ctx = { pid: string; rid: string }

export function phaseColor(phase: string): string {
  const k = PHASES.indexOf(phase as never)
  return k >= 0 ? brand(k / (PHASES.length - 1)) : 'var(--faint)'
}

/** One phase of the run: a header with its CRISP-DM stage and goal, its cells, and the exit summary. */
export function Section({ s, ctx, active, onRerun }: { s: NotebookSection; ctx: Ctx; active: boolean; onRerun: (c: NotebookCell) => void }) {
  return (
    <section id={`sec-${s.id}`} data-phase={s.phase} className="scroll-mt-4">
      <header className="mb-3 flex items-start gap-3">
        <span className="mt-1.5 size-2.5 shrink-0 rounded-full" style={{ background: phaseColor(s.phase) }} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-[18px] leading-tight">{s.title}</h2>
            {s.crisp_dm && <span className="rounded-full border border-border px-2 py-0.5 text-[11px] text-muted">CRISP-DM · {s.crisp_dm}</span>}
            {active && <Badge tone="accent" dot>in progress</Badge>}
            {s.n_errors > 0 && <Badge tone="warn">{s.n_errors} failed {s.n_errors === 1 ? 'step' : 'steps'}</Badge>}
          </div>
          {s.goal && <p className="mt-1 text-[12.5px] leading-snug text-muted">{s.goal}</p>}
        </div>
      </header>
      <div className="space-y-2.5 border-l border-border pl-4 ml-[4px]">
        {s.cells.map((c) => <Cell key={c.id} c={c} ctx={ctx} onRerun={onRerun} />)}
        {s.cells.length === 0 && <div className="py-2 text-[12.5px] text-faint">No steps yet.</div>}
      </div>
      {s.summary && (
        <div className="mt-3 ml-[4px] flex gap-2 rounded-xl border border-ok/25 bg-ok/[.05] px-3.5 py-2.5 text-[13px] leading-snug">
          <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-ok" />
          <div><span className="font-[600]">Phase summary{s.exit_to ? ` → ${s.exit_to}` : ''}</span> · <span className="text-fg/85">{s.summary}</span></div>
        </div>
      )}
    </section>
  )
}

function Cell({ c, ctx, onRerun }: { c: NotebookCell; ctx: Ctx; onRerun: (c: NotebookCell) => void }) {
  if (c.type === 'tool') return <ToolCell c={c} ctx={ctx} onRerun={onRerun} />
  if (c.type === 'note') {
    const human = c.actor === 'user'
    return (
      <div className={cn('anim-fade rounded-xl border px-4 py-3 text-[13.5px]', human ? 'border-accent/30 bg-accent/[.04]' : 'border-border bg-panel')}>
        <div className="mb-1 flex items-center gap-1.5 text-[11.5px] text-muted">{human ? <User className="size-3.5" /> : <NotebookPen className="size-3.5" />}{human ? 'Your note' : 'Agent note'}</div>
        <Markdown>{c.text ?? ''}</Markdown>
      </div>
    )
  }
  if (c.type === 'message') {
    const human = c.actor === 'user'
    return (
      <div className={cn('anim-fade flex gap-2.5 text-[13.5px] leading-relaxed', human && 'justify-end')}>
        {!human && <span className="grid size-6 shrink-0 place-items-center rounded-full border border-border bg-panel2"><LogoMark className="size-4" /></span>}
        <div className={cn('max-w-[85%] rounded-2xl px-3.5 py-2 whitespace-pre-wrap', human ? 'rounded-br-md border border-border bg-panel2' : 'border border-border bg-panel')}>{c.text}</div>
      </div>
    )
  }
  if (c.type === 'review') {
    const ok = /critic approve/i.test(c.text ?? '')
    return (
      <div className={cn('anim-fade rounded-xl border px-3.5 py-2.5 text-[13px]', ok ? 'border-ok/25 bg-ok/[.04]' : 'border-warn/30 bg-warn/[.05]')}>
        <div className="mb-1 flex items-center gap-1.5 text-[12px] font-[600]"><ShieldCheck className={cn('size-4', ok ? 'text-ok' : 'text-warn')} />Critic review</div>
        <p className="leading-snug text-fg/85">{(c.text ?? '').replace(/^critic \w+:\s*/i, '')}</p>
      </div>
    )
  }
  if (c.type === 'approval') {
    return (
      <div className="anim-fade flex items-center gap-2 rounded-lg border border-accent/30 bg-accent/[.04] px-3 py-2 text-[12.5px]">
        <User className="size-3.5 text-link" /><span className="font-[560]">Reviewer</span><span className="text-fg/85">{c.text}</span>
      </div>
    )
  }
  return (
    <div className={cn('anim-fade flex items-start gap-2 px-1 text-[12.5px] leading-snug', c.text?.startsWith('Waiting for reviewer') ? 'text-link' : 'text-muted')}>
      <Minus className="mt-0.5 size-3.5 shrink-0" />{c.text}
    </div>
  )
}

function ToolCell({ c, ctx, onRerun }: { c: NotebookCell; ctx: Ctx; onRerun: (c: NotebookCell) => void }) {
  const live = useRunStore((s) => s.timeline.find((t) => t.callId === c.call_id))
  const running = c.status === 'running' && live?.status !== 'ok' && live?.status !== 'error'
  const human = c.actor === 'user'
  const [showInput, setShowInput] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  const status = running ? 'running' : live?.status === 'error' || c.status === 'error' ? 'error' : 'ok'
  return (
    <article id={`cell-${c.call_id}`} data-running={running || undefined}
      className={cn('anim-fade group relative scroll-mt-24 rounded-xl border bg-panel shadow-xs transition-[border-color,box-shadow]',
        running ? 'border-accent/55 shadow-[0_0_0_3px_color-mix(in_oklab,var(--accent)_12%,transparent)]' : status === 'error' ? 'border-err/30' : 'border-border')}>
      {running && !human && (
        <span className="absolute -top-2.5 right-3 flex items-center gap-1 rounded-full border border-accent/40 bg-panel px-2 py-0.5 text-[10.5px] font-[600] text-link shadow-sm">
          <span className="anim-blink size-1.5 rounded-full bg-accent" />AERIS is here
        </span>
      )}
      <header className="flex items-start gap-2.5 px-3.5 pt-3 pb-2">
        <span className="mt-0.5 grid size-6 shrink-0 place-items-center rounded-md border border-border bg-panel2">
          {running ? <JobGlyph tool={c.tool} phase={c.phase} size={14} className="text-fg/85" /> : status === 'error' ? <X className="size-3.5 text-err" /> : <Check className="size-3.5 text-ok" />}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-[12.5px] font-[600]">{c.tool}</span>
            {human ? <Badge className="h-[18px] px-1.5 text-[10.5px]" tone="accent">you</Badge> : c.actor !== 'planner' && <Badge className="h-[18px] px-1.5 text-[10.5px]">{c.actor}</Badge>}
            {c.duration_s != null && !running && <span className="font-mono text-[10.5px] text-faint">{fmt(c.duration_s, 2)}s</span>}
            <span className="ml-auto flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
              <IconAct label="Show input" onClick={() => setShowInput(!showInput)}>{'{ }'}</IconAct>
              {c.tool !== 'present' && <IconAct label="Re-run with edits" onClick={() => onRerun(c)}><Copy className="size-3" /></IconAct>}
              <IconAct label={collapsed ? 'Expand' : 'Collapse'} onClick={() => setCollapsed(!collapsed)}><ChevronRight className={cn('size-3.5 transition-transform', !collapsed && 'rotate-90')} /></IconAct>
            </span>
          </div>
          {c.rationale && <p className="mt-0.5 text-[13px] leading-snug text-fg/80">{c.rationale}</p>}
          {!c.rationale && TOOL_INFO[c.tool ?? ''] && <p className="mt-0.5 text-[12.5px] text-muted">{TOOL_INFO[c.tool ?? '']}</p>}
        </div>
      </header>
      {showInput && <pre className="mx-3.5 mb-2 max-h-56 overflow-auto rounded-lg border border-border bg-panel2 p-2.5 font-mono text-[11px] leading-relaxed">{JSON.stringify(c.input ?? {}, null, 1)}</pre>}
      {!collapsed && (
        <div className="border-t border-border px-3.5 py-3">
          {running ? (
            <div className="space-y-2">
              <div className="text-[12.5px] text-muted">{live?.progressMsg ?? 'running…'}</div>
              <div className="h-1 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--fg)_8%,transparent)]">
                <div className={cn('h-full rounded-full bg-accent transition-[width] duration-500', live?.progress === undefined && 'w-1/3 animate-[sweep_1.4s_ease-in-out_infinite]')}
                  style={live?.progress !== undefined ? { width: `${live.progress * 100}%` } : undefined} />
              </div>
            </div>
          ) : status === 'error' ? (
            <div className="text-[12.5px]">
              <div className="text-err">{c.error ? `${c.error.code}: ${c.error.message}` : live?.error ? `${live.error.code}: ${live.error.message}` : c.summary}</div>
              {(c.error?.hint ?? live?.error?.hint) && <div className="mt-1 text-warn">Hint · {c.error?.hint ?? live?.error?.hint}</div>}
            </div>
          ) : (
            <div className="space-y-2.5">
              {c.summary && c.tool !== 'present' && <p className="font-mono text-[11.5px] leading-relaxed text-muted line-clamp-3" title={c.summary}>{c.summary}</p>}
              {c.tool === 'present' && <p className="text-[13px] leading-snug">{String(c.input?.narration ?? '')} <span className="text-[11.5px] text-faint">(opened {String(c.input?.panel)})</span></p>}
              <CellOutput cell={live?.status === 'ok' && c.status === 'running' ? { ...c, status: 'ok', has_full_output: true } : c} ctx={ctx} />
            </div>
          )}
        </div>
      )}
    </article>
  )
}

function IconAct({ label, onClick, children }: { label: string; onClick: () => void; children: ReactNode }) {
  return (
    <button aria-label={label} title={label} onClick={onClick}
      className="grid h-6 min-w-6 place-items-center rounded-md px-1 font-mono text-[10.5px] text-muted transition-colors hover:bg-panel2 hover:text-fg">{children}</button>
  )
}

// ---------------------------------------------------------------------------------------------- quality checks
export const STATUS_META: Record<CheckStatus, { icon: ReactNode; label: string; cls: string }> = {
  pass: { icon: <CheckCircle2 className="size-4" />, label: 'pass', cls: 'text-ok' },
  warn: { icon: <AlertTriangle className="size-4" />, label: 'review', cls: 'text-warn' },
  fail: { icon: <XCircle className="size-4" />, label: 'fail', cls: 'text-err' },
  pending: { icon: <CircleDashed className="size-4" />, label: 'pending', cls: 'text-faint' },
  manual: { icon: <CircleHelp className="size-4" />, label: 'needs a person', cls: 'text-link' },
  na: { icon: <Minus className="size-4" />, label: 'n/a', cls: 'text-faint' },
}

export function CheckRow({ c }: { c: QualityCheck }) {
  const m = STATUS_META[c.status]
  return (
    <li className="flex gap-2.5 py-1.5">
      <span className={cn('mt-0.5 shrink-0', m.cls)} aria-label={m.label} title={m.label}>{m.icon}</span>
      <div className="min-w-0 text-[12.5px] leading-snug">
        <div className="font-[560] text-fg/90">{c.title} <span className={cn('text-[11px] font-[500]', m.cls)}>· {m.label}</span></div>
        <div className="text-muted">{c.evidence}</div>
        <div className="text-[11px] text-faint">{c.refs.join(' · ')}</div>
      </div>
    </li>
  )
}

// ---------------------------------------------------------------------------------------------- review gate
/** A standard checkpoint of assisted mode: the evidence for the phase, then sign off or ask for changes. */
export function GateCard({ g, rid }: { g: GateInfo; rid: string }) {
  const qc = useQueryClient()
  const close = useRunStore((s) => s.closeGate)
  const best = g.candidates?.find((c) => c.is_best)?.trial_id ?? g.candidates?.[0]?.trial_id
  const [pick, setPick] = useState(best)
  const [comment, setComment] = useState('')
  const decide = useMutation({
    mutationFn: (d: 'approve' | 'reject') => {
      const edited = d === 'approve' && g.gate === 'selection' && pick && pick !== best
        ? { trial_id: pick, rationale: `chosen by the reviewer${comment ? `: ${comment}` : ''}` } : null
      return post(`/api/runs/${rid}/approvals/${g.approval_id}`, { decision: edited ? 'edit' : d, edited_input: edited, comment: comment || null })
    },
    onSuccess: () => { close(g.approval_id); qc.invalidateQueries({ queryKey: ['approvals', rid] }); qc.invalidateQueries({ queryKey: ['run', rid] }) },
    onError: toastError,
  })
  const relevant = g.checks.filter((c) => c.status !== 'na')
  const issues = relevant.filter((c) => c.status === 'fail' || c.status === 'warn').length
  return (
    <div id={`gate-${g.approval_id}`} className="anim-pop scroll-mt-24 overflow-hidden rounded-2xl border border-accent/50 bg-panel shadow-md">
      <div className="flex items-center gap-2.5 border-b border-border bg-accent/[.05] px-4 py-3">
        <ShieldCheck className="size-5 text-link" />
        <div className="min-w-0 flex-1">
          <div className="text-[15px] font-[620]">{g.title}</div>
          <div className="text-[12px] text-muted">The agent paused here for your review. {issues ? `${issues} item${issues > 1 ? 's' : ''} need attention.` : 'All automated checks so far look fine.'}</div>
        </div>
        <Badge tone="accent" dot>needs you</Badge>
      </div>
      <div className="space-y-3 px-4 py-3">
        {g.rationale && <p className="text-[13px] leading-snug"><span className="font-[600]">Agent summary · </span>{String(g.input?.summary ?? g.rationale)}</p>}
        <ul className="divide-y divide-border rounded-lg border border-border px-3">{relevant.map((c) => <CheckRow key={c.id} c={c} />)}</ul>
        {g.gate === 'selection' && !!g.candidates?.length && (
          <div>
            <div className="mb-1.5 text-[12.5px] font-[600]">Model to finalize</div>
            <div role="radiogroup" className="space-y-1">
              {g.candidates.map((c) => (
                <label key={c.trial_id} className={cn('flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2 text-[12.5px] transition-colors', pick === c.trial_id ? 'border-accent/60 bg-accent/[.05]' : 'border-border hover:border-border-strong')}>
                  <input type="radio" name={`pick-${g.approval_id}`} checked={pick === c.trial_id} onChange={() => setPick(c.trial_id)} className="accent-[var(--accent)]" />
                  <span className="font-[560]">{c.family}</span>
                  <span className="font-mono text-muted">{fmt(c.cv_mean, 4)} ± {fmt(c.cv_std, 4)}</span>
                  {c.is_best && <Badge tone="accent">selection rule</Badge>}
                  {c.flags.map((f) => <Badge key={f} tone="warn">{f}</Badge>)}
                  <span className="ml-auto font-mono text-[11px] text-faint">{shortId(c.trial_id, 8)}</span>
                </label>
              ))}
            </div>
            <p className="mt-1.5 text-[11.5px] text-muted">The holdout is opened once, right after this choice.</p>
          </div>
        )}
        <Input value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Comment for the agent (required to request changes)" className="h-8 text-[12.5px]" />
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="primary" loading={decide.isPending && decide.variables === 'approve'} onClick={() => decide.mutate('approve')}><Check className="size-3.5" />Sign off and continue</Button>
          <Button size="sm" variant="danger" disabled={!comment.trim()} loading={decide.isPending && decide.variables === 'reject'} onClick={() => decide.mutate('reject')}>Request changes</Button>
        </div>
      </div>
    </div>
  )
}

export function QuestionCard({ q, onAnswer }: { q: { question_id: string; question: string; options?: string[] | null }; onAnswer: (t: string) => void }) {
  const [text, setText] = useState('')
  return (
    <div className="anim-pop rounded-2xl border border-accent/45 bg-panel p-4 shadow-md">
      <div className="flex items-start gap-2 text-[14px] font-[580] leading-snug"><MessageCircleQuestion className="mt-0.5 size-4 shrink-0 text-link" />{q.question}</div>
      {!!q.options?.length && <div className="mt-2.5 flex flex-wrap gap-1.5">{q.options.map((o) => <Button key={o} size="sm" variant="secondary" onClick={() => onAnswer(o)}>{o}</Button>)}</div>}
      <form className="mt-2.5 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (text.trim()) onAnswer(text.trim()) }}>
        <Input value={text} onChange={(e) => setText(e.target.value)} placeholder="Or type your answer" className="h-8 flex-1 text-[12.5px]" />
        <Button size="sm" type="submit" disabled={!text.trim()}>Answer</Button>
      </form>
    </div>
  )
}
