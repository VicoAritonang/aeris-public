import { describe, expect, it } from 'vitest'
import { LINKS, STATION_ORDER, STATIONS, stationOf, stationStates } from '@/features/runs/stations'
import { PHASES } from '@/lib/utils'
import { useRunStore } from '@/stores/runStore'

describe('run canvas stations', () => {
  it('maps every phase to a station and links stations in order', () => {
    for (const p of PHASES) expect(STATION_ORDER).toContain(stationOf(p))
    expect(stationOf('SEARCH')).toBe('models')
    expect(stationOf('REFINE')).toBe('models')
    expect(LINKS.map((l) => [l.source, l.target])).toEqual(STATION_ORDER.slice(1).map((t, i) => [STATION_ORDER[i], t]))
  })

  it('keeps stations from overlapping', () => {
    for (const a of STATIONS) for (const b of STATIONS) {
      if (a.id >= b.id || a.y !== b.y) continue
      expect(a.x + a.w <= b.x || b.x + b.w <= a.x, `${a.id}/${b.id}`).toBe(true)
    }
  })

  it('marks done, active and queued stations from the phase', () => {
    const s = stationStates('PREPARE')
    expect([s.data, s.task, s.explore, s.prepare, s.models, s.report]).toEqual(['done', 'done', 'done', 'active', 'todo', 'todo'])
    expect(Object.values(stationStates('DONE')).every((x) => x === 'done')).toBe(true)
  })

  it('marks the station a failed run stopped at', () => {
    const s = stationStates('FAILED', [{ from: 'UNDERSTAND', to: 'EDA' }, { from: 'EDA', to: 'BASELINE' }, { from: 'BASELINE', to: 'FAILED' }])
    expect(s.models).toBe('failed')
    expect(s.prepare).toBe('done')
    expect(s.final).toBe('todo')
  })
})

describe('chat feed ordering', () => {
  it('stamps timeline and chat items with one arrival counter', () => {
    const s = useRunStore.getState()
    s.reset('rn_feed')
    s.push({ type: 'agent_message', seq: 1, text: 'hello', kind: 'info' })
    s.push({ type: 'tool_call_started', seq: 2, call_id: 'c1', tool: 'profile_dataset', input: {} })
    s.addUserMessage('why?')
    s.addReply('because')
    s.push({ type: 'tool_call_finished', seq: 3, call_id: 'c1', tool: 'profile_dataset', ok: true, output_summary: 'ok' })
    const st = useRunStore.getState()
    expect(st.chat.map((c) => [c.who, c.at])).toEqual([['agent', 1], ['user', 3], ['agent', 4]])
    expect(st.timeline[0].at).toBe(2)
    expect(st.timeline[0].status).toBe('ok')
  })
})
