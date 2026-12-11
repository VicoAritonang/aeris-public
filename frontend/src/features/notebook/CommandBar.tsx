import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowUp, MessageSquare, NotebookPen, Pause, Play, Wand2, Wrench } from 'lucide-react'
import { useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { toast } from 'sonner'
import { get, post, toastError } from '@/api/client'
import type { RunInfo, ToolInfo } from '@/api/types'
import { JsonEditor } from '@/components/JsonEditor'
import { Button, Kbd, Segmented, Select } from '@/components/ui'
import { TOOL_INFO } from '@/lib/glossary'
import { cn } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'

export type Mode = 'instruct' | 'ask' | 'note' | 'tool'
export interface ToolDraft { tool: string; input: Record<string, unknown>; n: number }

const PLACEHOLDER: Record<Exclude<Mode, 'tool'>, string> = {
  instruct: 'Tell the agent what to do differently, e.g. "optimize for recall" or "drop the id columns"…',
  ask: 'Ask about any decision, e.g. "why this metric?"',
  note: 'Write a note for the notebook and the report (markdown)…',
}

/**
 * The notebook's command bar: steer the agent, ask it, write a note, or run a tool cell yourself.
 * Your own tool cells need the agent paused (one writer at a time); a finished run is open for them.
 */
export function CommandBar({ rid, run, mode, onMode, draft, onPause }: {
  rid: string; run: RunInfo; mode: Mode; onMode: (m: Mode) => void; draft?: ToolDraft; onPause: () => void
}) {
  const qc = useQueryClient()
  const add = useRunStore((s) => s.addUserMessage)
  const [text, setText] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(160, el.scrollHeight)}px`
  }, [text])
  const refresh = () => qc.invalidateQueries({ queryKey: ['notebook', rid] })
  const send = useMutation({
    mutationFn: async ({ m, t }: { m: Mode; t: string }) => {
      if (m === 'note') return post(`/api/runs/${rid}/notes`, { text: t })
      add(t)
      return post<{ reply?: string; handled_as: string }>(`/api/runs/${rid}/messages`, { text: m === 'ask' && !t.trim().endsWith('?') ? `${t.trim()}?` : t })
    },
    onSuccess: (_d, v) => { setText(''); refresh(); if (v.m === 'instruct') toast.success('Instruction sent', { description: 'The agent reads it before its next step.' }) },
    onError: toastError,
  })
  const submit = () => text.trim() && mode !== 'tool' && send.mutate({ m: mode, t: text.trim() })
  const onKey = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }
  return (
    <div className="rounded-2xl border border-border-strong bg-panel shadow-md transition-[border-color,box-shadow] focus-within:border-accent/60 focus-within:shadow-[0_0_0_4px_color-mix(in_oklab,var(--accent)_14%,transparent),var(--sh-md)]">
      <div className="flex items-center gap-2 border-b border-border px-2 py-1.5">
        <Segmented<Mode> size="sm" value={mode} onChange={onMode} items={[
          { id: 'instruct', label: <><Wand2 />Instruct</>, title: 'Steer the agent' },
          { id: 'ask', label: <><MessageSquare />Ask</>, title: 'Ask about the run; the answer cites journal steps' },
          { id: 'note', label: <><NotebookPen />Note</>, title: 'Add a markdown note to the notebook and report' },
          { id: 'tool', label: <><Wrench />Tool cell</>, title: 'Run a typed tool yourself' },
        ]} />
        <span className="ml-auto hidden items-center gap-1 text-[11px] text-faint sm:flex">{mode !== 'tool' && <><Kbd>↵</Kbd>send <Kbd>⇧↵</Kbd>new line</>}</span>
      </div>
      {mode === 'tool' ? <ToolCellEditor key={draft?.n ?? 0} rid={rid} run={run} draft={draft} onPause={onPause} onDone={refresh} /> : (
        <form onSubmit={(e) => { e.preventDefault(); submit() }} className="flex items-end gap-2 p-2">
          <textarea ref={ref} rows={1} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={onKey} aria-label="Command"
            placeholder={PLACEHOLDER[mode]} className="block max-h-40 min-h-9 flex-1 resize-none bg-transparent px-1.5 py-1.5 text-[14px] leading-relaxed outline-none placeholder:text-faint" />
          <button type="submit" aria-label="send" disabled={!text.trim() || send.isPending}
            className="grid size-8 shrink-0 place-items-center rounded-full bg-accent text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] transition-[transform,opacity] hover:brightness-110 active:scale-95 disabled:opacity-35">
            <ArrowUp className="size-4" strokeWidth={2.4} />
          </button>
        </form>
      )}
    </div>
  )
}

function ToolCellEditor({ rid, run, draft, onPause, onDone }: { rid: string; run: RunInfo; draft?: ToolDraft; onPause: () => void; onDone: () => void }) {
  const tools = useQuery({ queryKey: ['tools'], queryFn: () => get<ToolInfo[]>('/api/tools'), staleTime: Infinity })
  const [tool, setTool] = useState(draft?.tool ?? 'write_note')
  const [val, setVal] = useState<unknown>(draft?.input ?? {})
  const [valid, setValid] = useState(true)
  const [n, setN] = useState(0)
  const busy = !!run.alive && !['paused', 'awaiting_approval'].includes(run.status)
  const finished = ['DONE', 'FAILED', 'CANCELLED'].includes(run.phase)
  const list = (tools.data ?? []).filter((t) => t.name !== 'finish' && (finished || t.allowed_phases.includes(run.phase)))
  const schema = tools.data?.find((t) => t.name === tool)?.input_schema
  const exec = useMutation({
    mutationFn: () => post<{ call_id: string; summary: string }>(`/api/runs/${rid}/cells`, { tool, input: val, rationale: 'run by a person from the notebook' }),
    onSuccess: (d) => { toast.success(`${tool} ran`, { description: d.summary.slice(0, 160) }); onDone() },
    onError: toastError,
  })
  return (
    <div className="space-y-2 p-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <Select value={tool} onChange={(e) => { setTool(e.target.value); setVal({}); setN(n + 1) }} className="h-8 min-w-52 text-[12.5px]"
          options={(list.some((t) => t.name === tool) ? list : [...list, { name: tool } as ToolInfo]).map((t) => ({ value: t.name, label: t.name }))} />
        <span className="min-w-0 flex-1 truncate text-[12px] text-muted">{TOOL_INFO[tool] ?? tools.data?.find((t) => t.name === tool)?.description}</span>
      </div>
      <JsonEditor key={`${tool}-${n}`} value={val} schema={schema} height={150} onChange={(v, ok) => { setVal(v); setValid(ok) }} />
      <div className={cn('flex flex-wrap items-center gap-2 text-[12px]', busy ? 'text-warn' : 'text-muted')}>
        {busy ? <>The agent is working. Pause it to run your own cell. <Button size="sm" onClick={onPause}><Pause className="size-3.5" />Pause agent</Button></>
          : finished ? 'The run has finished: your cells run in its context, phases not enforced.' : 'Runs inside this run with its guardrails (e.g. the holdout stays sealed).'}
        <Button size="sm" variant="primary" className="ml-auto" disabled={busy || !valid} loading={exec.isPending} onClick={() => exec.mutate()}><Play className="size-3.5" />Run cell</Button>
      </div>
    </div>
  )
}
