import { create } from 'zustand'
import type { Budgets, GateInfo, RunEvent, StagePanel, Usage } from '@/api/types'

export interface TimelineItem {
  callId: string
  seq: number
  tool: string
  actor?: string
  rationale?: string
  input?: Record<string, unknown>
  status: 'running' | 'ok' | 'error'
  summary?: string
  error?: { code: string; message: string; hint?: string }
  progress?: number
  progressMsg?: string
  phase: string
  /** arrival order across timeline and chat, so the chat feed can interleave them */
  at: number
}

export interface ChatItem {
  seq: number
  who: 'agent' | 'critic' | 'system' | 'user'
  text: string
  kind?: string
  options?: string[]
  at: number
}

/** A command from the agent to the workspace (docs/21 §3); `n` makes repeated commands distinct. */
export interface UiCommand {
  n: number
  action: 'open_panel' | 'present' | 'focus_gate' | 'focus_cell'
  panel?: StagePanel
  refId?: string | null
  narration?: string
  callId?: string
  approvalId?: string
}

interface RunStore {
  runId?: string
  lastSeq: number
  /** arrival counter for `at` */
  n: number
  connected: boolean
  phase: string
  timeline: TimelineItem[]
  chat: ChatItem[]
  proposals: Extract<RunEvent, { type: 'tool_call_proposed' }>[]
  used?: Usage
  limits?: Budgets
  finished?: string
  trialTick: number
  llmCost: number
  /** open review gates (assisted mode), keyed by approval id */
  gates: GateInfo[]
  ui?: UiCommand
  /** bumps whenever the notebook document changed server-side */
  bookTick: number
  reset: (runId: string) => void
  push: (e: RunEvent) => void
  setConnected: (c: boolean) => void
  addUserMessage: (text: string) => void
  addReply: (text: string) => void
  removeProposal: (approvalId: string) => void
  closeGate: (approvalId: string) => void
}

const BOOK_EVENTS = new Set(['tool_call_started', 'tool_call_finished', 'phase_changed', 'agent_message', 'critic_review', 'note_added', 'gate_opened', 'gate_closed', 'run_finished'])

export const useRunStore = create<RunStore>((set, get) => ({
  lastSeq: 0,
  n: 0,
  connected: false,
  phase: 'UNDERSTAND',
  timeline: [],
  chat: [],
  proposals: [],
  trialTick: 0,
  llmCost: 0,
  gates: [],
  bookTick: 0,
  reset: (runId) =>
    get().runId === runId
      ? undefined
      : set({ runId, lastSeq: 0, n: 0, timeline: [], chat: [], proposals: [], finished: undefined, phase: 'UNDERSTAND', trialTick: 0, llmCost: 0, gates: [], ui: undefined, bookTick: 0 }),
  setConnected: (connected) => set({ connected }),
  addUserMessage: (text) => set((s) => ({ n: s.n + 1, chat: [...s.chat, { seq: Date.now(), who: 'user', text, at: s.n + 1 }] })),
  addReply: (text) => set((s) => ({ n: s.n + 1, chat: [...s.chat, { seq: Date.now(), who: 'agent', text, kind: 'reply', at: s.n + 1 }] })),
  removeProposal: (id) => set((s) => ({ proposals: s.proposals.filter((p) => p.approval_id !== id) })),
  closeGate: (id) => set((s) => ({ gates: s.gates.filter((g) => g.approval_id !== id), bookTick: s.bookTick + 1 })),
  push: (e) =>
    set((s) => {
      const seq = 'seq' in e && e.seq ? e.seq : 0
      if (seq && seq <= s.lastSeq) return s
      const at = s.n + 1
      const next: Partial<RunStore> = { lastSeq: Math.max(s.lastSeq, seq), n: at }
      if (BOOK_EVENTS.has(e.type)) next.bookTick = s.bookTick + 1
      switch (e.type) {
        case 'gate_opened': {
          const { type: _t, seq: _s, ...g } = e
          next.gates = [...s.gates.filter((x) => x.approval_id !== g.approval_id), g]
          break
        }
        case 'gate_closed':
          next.gates = s.gates.filter((x) => x.approval_id !== e.approval_id)
          break
        case 'ui':
          next.ui = { n: at, action: e.action, panel: e.panel, refId: e.ref_id, narration: e.narration, callId: e.call_id, approvalId: e.approval_id }
          break
        case 'tool_call_started':
          next.timeline = [...s.timeline, { callId: e.call_id, seq, tool: e.tool, actor: e.actor, rationale: e.rationale, input: e.input, status: 'running', phase: s.phase, at }]
          if (e.actor !== 'user') next.ui = { n: at, action: 'focus_cell', callId: e.call_id }
          break
        case 'tool_progress':
          next.timeline = s.timeline.map((t) => (t.callId === e.call_id ? { ...t, progress: e.progress, progressMsg: e.message } : t))
          break
        case 'tool_call_finished':
          next.timeline = s.timeline.some((t) => t.callId === e.call_id)
            ? s.timeline.map((t) => (t.callId === e.call_id ? { ...t, status: e.ok ? 'ok' : 'error', summary: e.output_summary, error: e.error, progress: undefined } : t))
            : [...s.timeline, { callId: e.call_id, seq, tool: e.tool, status: e.ok ? 'ok' : 'error', summary: e.output_summary, error: e.error, phase: s.phase, at }]
          break
        case 'phase_changed':
          next.phase = e.to
          next.chat = [...s.chat, { seq, who: 'system', text: `${e.from} → ${e.to}: ${e.summary}`, kind: 'phase', at }]
          break
        case 'agent_message':
          next.chat = [...s.chat, { seq, who: 'agent', text: e.text, kind: e.kind, options: e.options, at }]
          break
        case 'critic_review':
          next.chat = [...s.chat, { seq, who: 'critic', text: `${e.verdict}: ${e.summary}`, kind: e.verdict, at }]
          break
        case 'tool_call_proposed':
          next.proposals = [...s.proposals, e]
          break
        case 'trial_scored':
          next.trialTick = s.trialTick + 1
          break
        case 'llm_call':
          next.llmCost = s.llmCost + (e.cost_usd ?? 0)
          break
        case 'budget':
          next.used = e.used
          next.limits = e.limits
          break
        case 'run_finished':
          next.finished = e.status
          break
      }
      return { ...s, ...next }
    }),
}))
