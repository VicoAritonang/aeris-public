import type { CSSProperties, ReactNode } from 'react'
import { cn } from '@/lib/utils'
import { sceneFor, type Scene } from '@/lib/scenes'
import { OrbitLoader } from './ui'

/**
 * Job animations: one small looping scene per kind of work the agent does, so a running step shows
 * what it is doing (rows being scanned, a loss curve being drawn, a holdout target being hit…).
 * Pure SVG + CSS keyframes (`.jg-*` in index.css), disabled by prefers-reduced-motion.
 */
const A = 'var(--accent)'
const dim = { opacity: 0.35 }
const delay = (s: number): CSSProperties => ({ animationDelay: `${s}s` })

const SCENES: Record<Exclude<Scene, 'orbit'>, ReactNode> = {
  scan: (
    <>
      {[4, 8, 12, 16, 20].map((y, i) => <rect key={y} x="3" y={y - 0.75} width={[26, 20, 24, 16, 22][i]} height="1.5" rx=".75" fill="currentColor" style={dim} />)}
      <rect className="jg-scan" x="1" y="2" width="30" height="2.5" rx="1" fill={A} opacity=".85" />
    </>
  ),
  plot: (
    <>
      <path d="M2 21.5 H30" stroke="currentColor" strokeWidth="1" style={dim} />
      {[4, 10, 16, 22].map((x, i) => <rect key={x} className="jg-bar" x={x} y="5" width="4.5" height="16" rx="1" fill={i === 2 ? A : 'currentColor'} style={delay(i * 0.15)} />)}
    </>
  ),
  leak: (
    <>
      {[5, 11, 17, 23].map((x) => <rect key={x} x={x} y="3" width="3" height="18" rx="1" fill="currentColor" style={dim} />)}
      <g className="jg-lens">
        <circle cx="7" cy="11" r="4.5" fill="none" stroke={A} strokeWidth="1.6" />
        <path d="M10.2 14.2 L13 17" stroke={A} strokeWidth="1.8" strokeLinecap="round" />
      </g>
    </>
  ),
  split: (
    <>
      {[3, 7, 11, 15, 19].map((x) => <circle key={x} cx={x} cy="12" r="1.8" fill="currentColor" />)}
      <path className="jg-gate" d="M23.5 5 V19" stroke="currentColor" strokeWidth="1" strokeDasharray="1.5 1.5" />
      <g className="jg-split">
        <circle cx="23" cy="12" r="1.8" fill={A} />
        <circle cx="27" cy="12" r="1.8" fill={A} />
      </g>
    </>
  ),
  pipe: (
    <>
      <path d="M8 12 H13 M19 12 H24" stroke="currentColor" strokeWidth="1" style={dim} />
      {[2, 13, 24].map((x) => <rect key={x} x={x} y="9" width="6" height="6" rx="1.2" fill="none" stroke="currentColor" strokeWidth="1.2" />)}
      <circle className="jg-travel" cx="5" cy="12" r="1.6" fill={A} />
    </>
  ),
  train: (
    <>
      <path d="M3 3 V21 H30" fill="none" stroke="currentColor" strokeWidth="1" style={dim} />
      <path className="jg-draw" pathLength={1} d="M5 5 C10 16, 16 18, 29 19" fill="none" stroke={A} strokeWidth="1.6" strokeLinecap="round" />
    </>
  ),
  cluster: (
    <>
      {[[8, 8], [24, 7], [16, 18]].map(([cx, cy], c) => [[-1.5, -1], [1.6, 0.4], [-0.2, 1.7]].map(([ox, oy], k) => (
        <circle key={`${c}${k}`} className="jg-converge" cx={cx + ox} cy={cy + oy} r="1.5" fill={c === 0 ? A : 'currentColor'}
          style={{ '--dx': `${(k - 1) * 6 + (c - 1) * 3}px`, '--dy': `${(c - 1) * -5 + (k - 1) * 3}px`, animationDelay: `${k * 0.1}s` } as CSSProperties} />
      )))}
    </>
  ),
  eval: (
    <>
      <circle cx="16" cy="12" r="8.5" fill="none" stroke="currentColor" strokeWidth="1" style={dim} />
      <circle cx="16" cy="12" r="5" fill="none" stroke="currentColor" strokeWidth="1" />
      <circle className="jg-pulse" cx="16" cy="12" r="9" fill="none" stroke={A} strokeWidth="1.2" />
      <path d="M16 1.5 V5 M16 19 V22.5 M5.5 12 H9 M23 12 H26.5" stroke="currentColor" strokeWidth="1" />
      <circle cx="16" cy="12" r="1.8" fill={A} />
    </>
  ),
  explain: (
    <>
      <path d="M6 2.5 V21.5" stroke="currentColor" strokeWidth="1" style={dim} />
      {[22, 16, 11, 6].map((w, i) => <rect key={i} className="jg-grow" x="6" y={4 + i * 4.6} width={w} height="2.6" rx="1" fill={i === 0 ? A : 'currentColor'} style={delay(i * 0.12)} />)}
    </>
  ),
  ship: (
    <>
      <path d="M9 13 L16 10 L23 13 V20 L16 23 L9 20 Z M9 13 L16 16 L23 13 M16 16 V23" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
      <g className="jg-rise">
        <path d="M16 8 V2 M13 4.5 L16 1.5 L19 4.5" fill="none" stroke={A} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      </g>
    </>
  ),
  report: (
    <>
      <path d="M8 2 H20 L25 7 V22 H8 Z" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" style={dim} />
      {[[8, 12], [12, 13], [16, 10], [20, 7]].map(([y, w], i) => <rect key={y} className="jg-type" x="11" y={y - 0.8} width={w} height="1.6" rx=".8" fill={i === 0 ? A : 'currentColor'} style={delay(i * 0.55)} />)}
    </>
  ),
}

function reducedMotion() {
  try {
    return matchMedia('(prefers-reduced-motion: reduce)').matches
  } catch {
    return false
  }
}

/**
 * An animated scene for a tool or phase. `size` is the rendered height in px (width = 4/3 of it);
 * `still` freezes it (e.g. a phase that is not the current one).
 */
export function JobGlyph({ tool, phase, scene, size = 16, still, className }: { tool?: string; phase?: string; scene?: Scene; size?: number; still?: boolean; className?: string }) {
  const s = scene ?? sceneFor(tool, phase)
  if (s === 'orbit') return <OrbitLoader className={className} />
  return (
    <svg aria-hidden viewBox="0 0 32 24" width={(size * 4) / 3} height={size} className={cn('jg inline-block shrink-0 overflow-visible', still && 'jg-still', className)}>
      {SCENES[s]}
      {s === 'train' && (
        <circle r="1.7" fill={A} cx={still ? 29 : 0} cy={still ? 19 : 0}>
          {!still && !reducedMotion() && <animateMotion dur="2.4s" repeatCount="indefinite" keyPoints="0;1;1" keyTimes="0;0.65;1" calcMode="linear" path="M5 5 C10 16, 16 18, 29 19" />}
        </circle>
      )}
    </svg>
  )
}
