export interface GNode { id: string; depth: number }

/** Concentric layout: seeds on an inner ring, neighbours by depth on outer rings (deterministic, no physics). */
export function radialLayout<T extends GNode>(nodes: T[], ringGap = 230): (T & { x: number; y: number })[] {
  const byDepth = new Map<number, T[]>()
  for (const n of nodes) byDepth.set(n.depth, [...(byDepth.get(n.depth) ?? []), n])
  const out: (T & { x: number; y: number })[] = []
  for (const [depth, ring] of [...byDepth.entries()].sort((a, b) => a[0] - b[0])) {
    const r = ring.length === 1 && depth === 0 ? 0 : (depth + (depth === 0 ? 0.45 : 0.6)) * ringGap
    ring.forEach((n, i) => {
      const a = (2 * Math.PI * i) / ring.length + depth * 0.35
      out.push({ ...n, x: Math.round(r * Math.cos(a)), y: Math.round(r * Math.sin(a)) })
    })
  }
  return out
}
