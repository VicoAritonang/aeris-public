import { describe, expect, it } from 'vitest'
import { radialLayout } from '@/lib/graphLayout'

describe('radialLayout', () => {
  it('puts a single seed at the centre and neighbours on a ring', () => {
    const out = radialLayout([{ id: 'a', depth: 0 }, { id: 'b', depth: 1 }, { id: 'c', depth: 1 }])
    const a = out.find((n) => n.id === 'a')!
    expect([a.x, a.y]).toEqual([0, 0])
    const r = out.filter((n) => n.depth === 1).map((n) => Math.round(Math.hypot(n.x, n.y)))
    expect(r[0]).toBe(r[1])
    expect(r[0]).toBeGreaterThan(0)
  })
  it('is deterministic and keeps every node', () => {
    const nodes = Array.from({ length: 7 }, (_, i) => ({ id: `n${i}`, depth: i % 3 }))
    expect(radialLayout(nodes)).toEqual(radialLayout(nodes))
    expect(radialLayout(nodes)).toHaveLength(7)
  })
})
