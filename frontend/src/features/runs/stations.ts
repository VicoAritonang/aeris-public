/**
 * The run canvas (docs/12 §2): a run drawn as stations on a canvas, one per stage of the work. The agent
 * "moves" across them as its phase advances; each station opens the matching inspector view.
 */

export type StationId = 'data' | 'task' | 'explore' | 'prepare' | 'models' | 'final' | 'report'
export type StationState = 'done' | 'active' | 'todo' | 'failed'
export type InspectorTab = 'leaderboard' | 'tree' | 'pipeline' | 'plots' | 'findings' | 'report'

export interface Station {
  id: StationId
  title: string
  /** run phases (docs/06) whose work happens at this station */
  phases: string[]
  /** inspector view a click opens */
  tab?: InspectorTab
  x: number
  y: number
  w: number
}

const ROW2 = 410

/** Two rows read left to right: preparing the data on top, modelling and delivery below. */
export const STATIONS: Station[] = [
  { id: 'data', title: 'Dataset', phases: [], x: 0, y: 0, w: 264 },
  { id: 'task', title: 'Understand', phases: ['UNDERSTAND'], tab: 'findings', x: 316, y: 0, w: 264 },
  { id: 'explore', title: 'Explore', phases: ['EDA'], tab: 'plots', x: 632, y: 0, w: 264 },
  { id: 'prepare', title: 'Prepare', phases: ['PREPARE'], tab: 'pipeline', x: 948, y: 0, w: 264 },
  { id: 'models', title: 'Models', phases: ['BASELINE', 'SEARCH', 'REFINE'], tab: 'leaderboard', x: 0, y: ROW2, w: 580 },
  { id: 'final', title: 'Final model', phases: ['FINALIZE'], tab: 'leaderboard', x: 632, y: ROW2, w: 264 },
  { id: 'report', title: 'Report', phases: ['REPORT'], tab: 'report', x: 948, y: ROW2, w: 264 },
]

export const STATION_ORDER = STATIONS.map((s) => s.id)

/** Edges between consecutive stations; `h` picks the handle sides (r→l in a row, b→t between rows). */
export const LINKS: { source: StationId; target: StationId; h: 'rl' | 'bt' }[] = [
  { source: 'data', target: 'task', h: 'rl' },
  { source: 'task', target: 'explore', h: 'rl' },
  { source: 'explore', target: 'prepare', h: 'rl' },
  { source: 'prepare', target: 'models', h: 'bt' },
  { source: 'models', target: 'final', h: 'rl' },
  { source: 'final', target: 'report', h: 'rl' },
]

const TERMINAL = new Set(['DONE', 'FAILED', 'CANCELLED'])

export function stationOf(phase?: string): StationId {
  return STATIONS.find((s) => phase && s.phases.includes(phase))?.id ?? 'task'
}

export function station(id: StationId): Station {
  return STATIONS.find((s) => s.id === id)!
}

/** State of every station for a run phase; a failed run marks the station it stopped at. */
export function stationStates(phase: string, history?: { from: string; to: string }[]): Record<StationId, StationState> {
  const out = {} as Record<StationId, StationState>
  if (phase === 'DONE') {
    for (const id of STATION_ORDER) out[id] = 'done'
    return out
  }
  const failed = TERMINAL.has(phase)
  const at = failed
    ? [...(history ?? [])].reverse().flatMap((h) => [h.to, h.from]).find((p) => !TERMINAL.has(p)) ?? 'UNDERSTAND'
    : phase
  const idx = STATION_ORDER.indexOf(stationOf(at))
  STATION_ORDER.forEach((id, i) => {
    out[id] = i < idx || id === 'data' ? 'done' : i === idx ? (failed ? 'failed' : 'active') : 'todo'
  })
  return out
}
