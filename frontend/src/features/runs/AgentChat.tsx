import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowDown, ArrowUp, Check, ChevronRight, Crosshair, MessageCircleQuestion, ShieldCheck, Sparkles, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { get, post, toastError } from '@/api/client'
import type { Approval, RunInfo, ToolInfo } from '@/api/types'
import { JobGlyph } from '@/components/JobGlyph'
import { JsonEditor } from '@/components/JsonEditor'
import { LogoMark } from '@/components/LogoMark'
import { Badge, Button, Input, Kbd } from '@/components/ui'
import { PHASE_INFO, TOOL_INFO } from '@/lib/glossary'
import { cn, PHASES } from '@/lib/utils'
import { brand } from '@/lib/brand'
import { useRunStore, type ChatItem, type TimelineItem } from '@/stores/runStore'

const SUGGESTIONS = ['Why did you pick this metric?', 'Optimize for recall', 'Which features matter most?']

type Entry = { kind: 'chat'; item: ChatItem; key: string } | { kind: 'steps'; items: TimelineItem[]; key: string }

/** Messages and tool calls in arrival order; consecutive tool calls fold into one "steps" block. */
function buildFeed(chat: ChatItem[], timeline: TimelineItem[]): Entry[] {
  const all = [...chat.map((c) => ({ at: c.at, c })), ...timeline.map((t) => ({ at: t.at, t }))].sort((a, b) => a.at - b.at)
  const out: Entry[] = []
  for (const x of all) {
    if ('t' in x) {
      const last = out[out.length - 1]
      if (last?.kind === 'steps') last.items.push(x.t)
      else out.push({ kind: 'steps', items: [x.t], key: `s-${x.t.callId}` })
    } else out.push({ kind: 'chat', item: x.c, key: `c-${x.c.at}` })
  }
  return out
}

/**
 * The agent chat (docs/12 §2): steers the run that the canvas shows. Agent messages, critic reviews and
 * the tool calls behind them form one feed; phase dividers and steps can be located on the canvas.
 */
export function AgentChat({ rid, run, phase, onLocate }: { rid: string; run: RunInfo; phase: string; onLocate: (phase: string) => void }) {
  const chat = useRunStore((s) => s.chat)
  const timeline = useRunStore((s) => s.timeline)
  const proposals = useRunStore((s) => s.proposals)
  const add = useRunStore((s) => s.addUserMessage)
  const addReply = useRunStore((s) => s.addReply)
  const [text, setText] = useState('')
  const scroller = useRef<HTMLDivElement>(null)
  const [pinned, setPinned] = useState(true)
  const approvals = useQuery({ queryKey: ['approvals', rid, proposals.length], queryFn: () => get<Approval[]>(`/api/runs/${rid}/approvals`), enabled: run.mode === 'copilot', refetchInterval: run.mode === 'copilot' ? 3000 : false })
  const send = useMutation({
    mutationFn: (t: string) => post<{ reply?: string; handled_as: string }>(`/api/runs/${rid}/messages`, { text: t }),
    onSuccess: (d) => d.reply && addReply(d.reply),
    onError: toastError,
  })
  const feed = useMemo(() => buildFeed(chat, timeline), [chat, timeline])
  const lastStatus = timeline[timeline.length - 1]?.status
  useLayoutEffect(() => {
    const el = scroller.current
    if (el && pinned) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [feed.length, lastStatus, send.isPending, pinned])
  const submit = (t: string) => {
    if (!t.trim()) return
    add(t.trim())
    send.mutate(t.trim())
    setText('')
    setPinned(true)
  }
  const asked = chat.some((c) => c.who === 'user')
  const questions = run.pending_questions ?? []
  const pending = approvals.data ?? []
  const info = PHASE_INFO[phase]
  const status = run.alive ? `Working · ${info?.title ?? phase}` : run.status === 'paused' ? 'Paused' : phase === 'DONE' ? 'Run complete' : run.phase === 'FAILED' || run.phase === 'CANCELLED' ? 'Stopped' : run.status
  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-[60px] shrink-0 items-center gap-3 border-b border-border px-4">
        <span className="relative grid size-9 place-items-center rounded-full border border-border bg-panel2">
          {run.alive && <span aria-hidden className="anim-ring absolute inset-0 rounded-full" />}
          <LogoMark className="size-6" />
        </span>
        <div className="min-w-0 leading-tight">
          <div className="text-[14px] font-[620]">Agent</div>
          <div className="flex items-center gap-1.5 text-[12px] text-muted">
            <span className={cn('size-1.5 rounded-full', run.alive ? 'anim-blink bg-ok' : phase === 'DONE' ? 'bg-ok' : 'bg-faint')} />
            <span className="truncate">{status}</span>
          </div>
        </div>
        <Badge className="ml-auto">{run.mode}</Badge>
      </header>

      <div className="relative min-h-0 flex-1">
        <div ref={scroller} className="h-full overflow-y-auto px-4 pt-4 pb-6"
          onScroll={(e) => { const el = e.currentTarget; setPinned(el.scrollHeight - el.scrollTop - el.clientHeight < 80) }}>
          {feed.length === 0 && <Welcome onPick={submit} alive={!!run.alive} />}
          <div className="space-y-4">
            {feed.map((e, i) => e.kind === 'steps'
              ? <Steps key={e.key} items={e.items} last={i === feed.length - 1} onLocate={onLocate} />
              : <Message key={e.key} c={e.item} onLocate={onLocate} onOption={submit} />)}
            {send.isPending && (
              <div className="anim-fade flex items-center gap-2.5 text-[12.5px] text-muted">
                <AgentAvatar /><span className="typing flex items-center gap-1 text-muted"><span /><span /><span /></span>
              </div>
            )}
          </div>
        </div>
        {!pinned && (
          <button onClick={() => { setPinned(true); scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: 'smooth' }) }}
            className="anim-pop glass absolute bottom-3 left-1/2 flex h-8 -translate-x-1/2 items-center gap-1.5 rounded-full border border-border px-3 text-[12px] font-[540] shadow-md hover:text-fg">
            <ArrowDown className="size-3.5" />Latest activity
          </button>
        )}
      </div>

      {(questions.length > 0 || pending.length > 0) && (
        <div className="max-h-[45%] shrink-0 space-y-2 overflow-y-auto border-t border-border bg-panel2/40 p-3">
          {pending.map((a) => <ApprovalCard key={a.id} rid={rid} a={a} />)}
          {questions.map((q) => (
            <div key={q.question_id} className="anim-pop rounded-xl border border-accent/35 bg-panel p-3.5 shadow-sm">
              <div className="flex items-start gap-2 text-[13.5px] font-[560] leading-snug"><MessageCircleQuestion className="mt-0.5 size-4 shrink-0 text-link" />{q.question}</div>
              {!!q.options?.length && <div className="mt-2.5 flex flex-wrap gap-1.5">{q.options.map((o) => <Button key={o} size="sm" variant="secondary" onClick={() => submit(o)}>{o}</Button>)}</div>}
            </div>
          ))}
        </div>
      )}

      <div className="shrink-0 px-3 pt-1 pb-3">
        {!asked && feed.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => submit(s)}
                className="shrink-0 rounded-full border border-border bg-panel px-2.5 py-1 text-[12px] text-muted transition-colors hover:border-border-strong hover:text-fg">{s}</button>
            ))}
          </div>
        )}
        <Composer value={text} onChange={setText} onSubmit={() => submit(text)} busy={send.isPending} phase={phase} onLocate={() => onLocate(phase)} />
      </div>
    </div>
  )
}

function Composer({ value, onChange, onSubmit, busy, phase, onLocate }: {
  value: string; onChange: (v: string) => void; onSubmit: () => void; busy: boolean; phase: string; onLocate: () => void
}) {
  const ref = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(160, el.scrollHeight)}px`
  }, [value])
  const onKey = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      onSubmit()
    }
  }
  const k = PHASES.indexOf(phase as never)
  return (
    <form onSubmit={(e) => { e.preventDefault(); onSubmit() }}
      className="rounded-2xl border border-border-strong bg-panel shadow-md transition-[border-color,box-shadow] focus-within:border-accent/60 focus-within:shadow-[0_0_0_4px_color-mix(in_oklab,var(--accent)_14%,transparent),var(--sh-md)]">
      <textarea ref={ref} rows={1} value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={onKey} aria-label="Message the agent"
        placeholder="Ask AERIS, or steer the run…" className="block max-h-40 w-full resize-none bg-transparent px-3.5 pt-3 pb-1 text-[14px] leading-relaxed outline-none placeholder:text-faint" />
      <div className="flex items-center gap-2 px-2 pt-1 pb-2">
        <button type="button" onClick={onLocate} title="Show the current stage on the canvas"
          className="flex h-7 items-center gap-1.5 rounded-lg border border-border px-2 text-[12px] text-muted transition-colors hover:border-border-strong hover:text-fg">
          <span className="size-1.5 rounded-full" style={{ background: k >= 0 ? brand(k / (PHASES.length - 1)) : 'var(--faint)' }} />
          {PHASE_INFO[phase]?.title ?? (phase === 'DONE' ? 'Complete' : phase.charAt(0) + phase.slice(1).toLowerCase())}
          <Crosshair className="size-3" />
        </button>
        <span className="ml-auto hidden items-center gap-1 text-[11px] text-faint sm:flex"><Kbd>↵</Kbd>send <Kbd>⇧↵</Kbd>new line</span>
        <button type="submit" aria-label="send" disabled={!value.trim() || busy}
          className="grid size-8 place-items-center rounded-full bg-accent text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] transition-[transform,opacity] hover:brightness-110 active:scale-95 disabled:opacity-35">
          <ArrowUp className="size-4" strokeWidth={2.4} />
        </button>
      </div>
    </form>
  )
}

function Welcome({ onPick, alive }: { onPick: (t: string) => void; alive: boolean }) {
  return (
    <div className="anim-rise flex flex-col items-center px-2 pt-10 pb-6 text-center">
      <span className="relative grid size-14 place-items-center rounded-2xl border border-border bg-panel2 shadow-sm">
        <LogoMark className="size-9" />
      </span>
      <h2 className="mt-4 text-[18px]">{alive ? 'The agent is starting' : 'Ask about this run'}</h2>
      <p className="mt-1.5 max-w-[30ch] text-[13px] leading-relaxed text-muted">
        Every step it takes appears here and on the canvas. Ask about any decision, or steer it in plain language.
      </p>
      <div className="mt-5 w-full space-y-1.5">
        {SUGGESTIONS.map((s, i) => (
          <button key={s} onClick={() => onPick(s)} style={{ '--i': i + 2 } as CSSProperties}
            className="anim-rise group flex w-full items-center gap-2.5 rounded-xl border border-border bg-panel px-3 py-2.5 text-left text-[13px] transition-colors hover:border-border-strong hover:bg-panel2">
            <Sparkles className="size-3.5 shrink-0 text-link" />{s}
            <ArrowUp className="ml-auto size-3.5 rotate-45 text-faint transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-fg" />
          </button>
        ))}
      </div>
    </div>
  )
}

function AgentAvatar() {
  return <span className="grid size-6 shrink-0 place-items-center rounded-full border border-border bg-panel2"><LogoMark className="size-4" /></span>
}

function Message({ c, onLocate, onOption }: { c: ChatItem; onLocate: (phase: string) => void; onOption: (t: string) => void }) {
  if (c.kind === 'phase') {
    const [head, ...rest] = c.text.split(': ')
    const to = head.split('→')[1]?.trim() ?? ''
    const k = PHASES.indexOf(to as never)
    return (
      <div className="anim-fade py-1">
        <div className="flex items-center gap-3">
          <span className="h-px flex-1 bg-border" />
          <button onClick={() => onLocate(to)} title="Show on the canvas"
            className="flex h-6 items-center gap-1.5 rounded-full border border-border bg-panel px-2.5 text-[11.5px] font-[560] text-fg/85 transition-colors hover:border-border-strong hover:text-fg">
            <span className="size-1.5 rounded-full" style={{ background: k >= 0 ? brand(k / (PHASES.length - 1)) : 'var(--faint)' }} />
            {PHASE_INFO[to]?.title ?? to}
          </button>
          <span className="h-px flex-1 bg-border" />
        </div>
        {rest.length > 0 && <p className="mt-1.5 text-center text-[12px] leading-snug text-muted">{rest.join(': ')}</p>}
      </div>
    )
  }
  if (c.who === 'user') {
    return (
      <div className="anim-pop flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md border border-border bg-panel2 px-3.5 py-2 text-[14px] leading-relaxed whitespace-pre-wrap">{c.text}</div>
      </div>
    )
  }
  if (c.who === 'critic') {
    const ok = c.kind === 'approve'
    const [verdict, ...rest] = c.text.split(': ')
    return (
      <div className={cn('anim-pop rounded-xl border p-3', ok ? 'border-ok/25 bg-ok/[.05]' : 'border-warn/30 bg-warn/[.06]')}>
        <div className="flex items-center gap-2 text-[12.5px]">
          <ShieldCheck className={cn('size-4', ok ? 'text-ok' : 'text-warn')} />
          <span className="font-[600]">Critic review</span>
          <Badge tone={ok ? 'ok' : 'warn'} className="ml-auto">{verdict}</Badge>
        </div>
        <p className="mt-1.5 text-[13px] leading-relaxed text-fg/85">{rest.join(': ')}</p>
      </div>
    )
  }
  return (
    <div className="anim-pop">
      <div className="mb-1.5 flex items-center gap-2">
        <AgentAvatar />
        <span className="text-[12.5px] font-[600]">AERIS</span>
        {c.kind && !['info', 'reply', 'message'].includes(c.kind) && <span className="text-[11.5px] text-faint">{c.kind}</span>}
      </div>
      <div className="pl-8 text-[14px] leading-[1.65] whitespace-pre-wrap text-fg/90">{c.text}</div>
      {!!c.options?.length && (
        <div className="mt-2 flex flex-wrap gap-1.5 pl-8">
          {c.options.map((o) => <Button key={o} size="sm" variant="secondary" onClick={() => onOption(o)}>{o}</Button>)}
        </div>
      )}
    </div>
  )
}

/** A run of tool calls; the running one plays its job animation. Collapses once it is in the past. */
function Steps({ items, last, onLocate }: { items: TimelineItem[]; last: boolean; onLocate: (phase: string) => void }) {
  const running = items.find((t) => t.status === 'running')
  const errors = items.filter((t) => t.status === 'error').length
  const [open, setOpen] = useState<boolean | null>(null)
  const expanded = open ?? (!!running || last)
  return (
    <div className="anim-fade rounded-xl border border-border bg-panel">
      <button onClick={() => setOpen(!expanded)} aria-expanded={expanded}
        className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-left text-[12.5px] transition-colors hover:bg-panel2/60">
        <span className="grid size-5 place-items-center">
          {running ? <JobGlyph tool={running.tool} phase={running.phase} size={16} className="text-fg/85" /> : errors ? <X className="size-3.5 text-err" /> : <Check className="size-3.5 text-ok" />}
        </span>
        <span className="min-w-0 flex-1 truncate">
          {running
            ? <><span className="font-[560]">Working</span> <span className="font-mono text-[11.5px] text-muted">{running.tool}</span></>
            : <><span className="font-[560]">Ran {items.length} {items.length === 1 ? 'step' : 'steps'}</span>{errors > 0 && <span className="text-err"> · {errors} failed</span>}</>}
        </span>
        <span className="font-mono text-[10.5px] text-faint">{items[0].phase.toLowerCase()}</span>
        <ChevronRight className={cn('size-3.5 text-faint transition-transform duration-200', expanded && 'rotate-90')} />
      </button>
      {expanded && (
        <ol className="anim-fade relative border-t border-border px-3 py-2">
          <span aria-hidden className="absolute top-4 bottom-4 left-[21px] w-px bg-border" />
          {items.map((t) => <Step key={t.callId} t={t} onLocate={onLocate} />)}
        </ol>
      )}
    </div>
  )
}

function Step({ t, onLocate }: { t: TimelineItem; onLocate: (phase: string) => void }) {
  const [open, setOpen] = useState(false)
  const about = TOOL_INFO[t.tool]
  return (
    <li className="relative py-1.5">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className="flex w-full items-start gap-2.5 rounded-lg py-0.5 pr-1 text-left">
        <span className="relative z-10 mt-0.5 grid size-[18px] shrink-0 place-items-center rounded-full border border-border bg-panel">
          {t.status === 'running' ? <span className="anim-blink size-1.5 rounded-full bg-accent" /> : t.status === 'ok' ? <Check className="size-2.5 text-ok" strokeWidth={3} /> : <X className="size-2.5 text-err" strokeWidth={3} />}
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-1.5">
            <span className="font-mono text-[12px] text-fg/90">{t.tool}</span>
            {t.actor && t.actor !== 'planner' && <Badge className="h-[17px] px-1.5 text-[10.5px]">{t.actor}</Badge>}
          </span>
          {t.status === 'running' && t.progress !== undefined && (
            <span className="mt-1.5 block h-1 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--fg)_8%,transparent)]">
              <span className="block h-full rounded-full bg-accent transition-[width] duration-500" style={{ width: `${t.progress * 100}%` }} />
            </span>
          )}
          <span className={cn('mt-0.5 block text-[12px] leading-snug', t.status === 'error' ? 'text-err' : 'text-muted', !open && 'line-clamp-2')}>
            {t.status === 'running' ? t.progressMsg ?? about ?? 'running…' : t.error ? `${t.error.code}: ${t.error.message}` : t.summary}
          </span>
        </span>
      </button>
      {open && (
        <div className="anim-fade mt-1.5 ml-7 space-y-1.5 rounded-lg border border-border bg-panel2/50 p-2.5 text-[12px]">
          {about && <div className="text-muted"><span className="font-[560] text-fg">What · </span>{about}</div>}
          {t.rationale && <div><span className="font-[560]">Why · </span>{t.rationale}</div>}
          {t.error?.hint && <div className="text-warn">Hint · {t.error.hint}</div>}
          {t.input && <pre className="max-h-48 overflow-auto rounded-md border border-border bg-panel p-2 font-mono text-[11px] leading-relaxed">{JSON.stringify(t.input, null, 1)}</pre>}
          <button onClick={() => onLocate(t.phase)} className="inline-flex items-center gap-1 text-link hover:underline"><Crosshair className="size-3" />Show on canvas</button>
        </div>
      )}
    </li>
  )
}

export function ApprovalCard({ rid, a }: { rid: string; a: Approval }) {
  const qc = useQueryClient()
  const remove = useRunStore((s) => s.removeProposal)
  const tools = useQuery({ queryKey: ['tools'], queryFn: () => get<ToolInfo[]>('/api/tools'), staleTime: Infinity })
  const [editing, setEditing] = useState(false)
  const [val, setVal] = useState<unknown>(a.input_json)
  const [valid, setValid] = useState(true)
  const [comment, setComment] = useState('')
  const decide = useMutation({
    mutationFn: (d: 'approve' | 'reject' | 'edit') => post(`/api/runs/${rid}/approvals/${a.id}`, { decision: d, edited_input: d === 'edit' ? val : null, comment: comment || null }),
    onSuccess: () => { remove(a.id); qc.invalidateQueries({ queryKey: ['approvals', rid] }) },
    onError: toastError,
  })
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (editing || el?.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el?.tagName ?? '')) return
      if (e.key === 'a') decide.mutate('approve')
      if (e.key === 'r') decide.mutate('reject')
      if (e.key === 'e') setEditing(true)
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [editing, decide])
  const schema = tools.data?.find((t) => t.name === a.tool)?.input_schema
  return (
    <div className="anim-pop overflow-hidden rounded-xl border border-accent/40 bg-panel shadow-md">
      <div className="flex items-center justify-between gap-2 border-b border-border px-3.5 py-2.5">
        <span className="font-mono text-[12.5px] font-[600]">{a.tool}</span>
        <Badge tone="accent" dot>needs approval</Badge>
      </div>
      <div className="space-y-2 p-3.5 text-[13px]">
        {TOOL_INFO[a.tool] && <div className="text-[12.5px] text-muted">{TOOL_INFO[a.tool]}</div>}
        {a.rationale && <div className="text-[12.5px]"><span className="font-[600]">Why · </span>{a.rationale}</div>}
        {editing ? (
          <JsonEditor value={a.input_json} schema={schema} height={200} onChange={(v, ok) => { setVal(v); setValid(ok) }} />
        ) : (
          <pre className="max-h-40 overflow-auto rounded-lg border border-border bg-panel2 p-2.5 font-mono text-[11px] leading-relaxed">{JSON.stringify(a.input_json, null, 1)}</pre>
        )}
        <Input className="h-8 text-[12.5px]" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Comment (optional)" />
        <div className="flex flex-wrap gap-1.5 pt-0.5">
          {editing ? (
            <Button size="sm" variant="primary" disabled={!valid} onClick={() => decide.mutate('edit')}>Approve edited</Button>
          ) : (
            <Button size="sm" variant="primary" onClick={() => decide.mutate('approve')}>Approve <Kbd>a</Kbd></Button>
          )}
          <Button size="sm" onClick={() => setEditing(!editing)}>{editing ? 'Cancel edit' : <>Edit <Kbd>e</Kbd></>}</Button>
          <Button size="sm" variant="danger" onClick={() => decide.mutate('reject')}>Reject <Kbd>r</Kbd></Button>
        </div>
      </div>
    </div>
  )
}
