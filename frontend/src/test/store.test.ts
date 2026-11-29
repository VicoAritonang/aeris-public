import { describe, expect, it } from 'vitest'
import { fmt, fmtScore } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'

describe('utils', () => {
  it('formats numbers', () => {
    expect(fmt(0.966557)).toBe('0.967')
    expect(fmt(null)).toBe('—')
    expect(fmt(12)).toBe('12')
    expect(fmtScore(0.96, 0.0348)).toBe('0.9600 ± 0.0348')
  })
})

describe('run store', () => {
  it('builds the timeline from events and ignores replays', () => {
    const s = useRunStore.getState()
    s.reset('rn_test')
    s.push({ type: 'tool_call_started', seq: 1, call_id: 'c1', tool: 'profile_dataset', input: {} })
    s.push({ type: 'tool_progress', seq: 2, call_id: 'c1', progress: 0.5, message: 'half' })
    s.push({ type: 'tool_call_finished', seq: 3, call_id: 'c1', tool: 'profile_dataset', ok: true, output_summary: '150 rows' })
    s.push({ type: 'tool_call_finished', seq: 3, call_id: 'c1', tool: 'profile_dataset', ok: false, output_summary: 'dup' })
    s.push({ type: 'phase_changed', seq: 4, from: 'UNDERSTAND', to: 'EDA', summary: 'task defined' })
    const st = useRunStore.getState()
    expect(st.timeline).toHaveLength(1)
    expect(st.timeline[0].status).toBe('ok')
    expect(st.timeline[0].summary).toBe('150 rows')
    expect(st.phase).toBe('EDA')
    expect(st.lastSeq).toBe(4)
    expect(st.chat[0].kind).toBe('phase')
  })
})
