import { useEffect, useState } from 'react'

function reducedMotion() {
  try {
    return matchMedia('(prefers-reduced-motion: reduce)').matches
  } catch {
    return true
  }
}

/** Index of the step the signal is on; cycles through `n` steps (stays at -1 under reduced motion). */
export function useCycle(n: number, ms: number) {
  const [i, setI] = useState(() => (reducedMotion() ? -1 : 0))
  const off = i < 0
  useEffect(() => {
    if (off) return
    const t = setInterval(() => setI((k) => (k + 1) % n), ms)
    return () => clearInterval(t)
  }, [n, ms, off])
  return i
}
