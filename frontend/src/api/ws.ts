import { useEffect } from 'react'
import { useRunStore } from '@/stores/runStore'
import type { RunEvent } from './types'

/** Subscribe to /ws/runs/{rid}; reconnects and resumes losslessly with after_seq (docs/11 §9). */
export function useRunEvents(runId: string | undefined) {
  const push = useRunStore((s) => s.push)
  const reset = useRunStore((s) => s.reset)
  const setConnected = useRunStore((s) => s.setConnected)

  useEffect(() => {
    if (!runId) return
    reset(runId)
    let ws: WebSocket | null = null
    let closed = false
    let retry = 0
    let ping: ReturnType<typeof setInterval> | undefined

    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      let tok: string | null = null
      try {
        tok = localStorage.getItem('aeris_token')
      } catch {
        tok = null
      }
      ws = new WebSocket(`${proto}://${location.host}/ws/runs/${runId}${tok ? `?token=${encodeURIComponent(tok)}` : ''}`)
      ws.onopen = () => {
        retry = 0
        setConnected(true)
        ws?.send(JSON.stringify({ type: 'subscribe', after_seq: useRunStore.getState().lastSeq }))
        ping = setInterval(() => ws?.readyState === 1 && ws.send(JSON.stringify({ type: 'ping' })), 20000)
      }
      ws.onmessage = (m) => {
        try {
          push(JSON.parse(m.data) as RunEvent)
        } catch {
          /* ignore malformed frames */
        }
      }
      ws.onclose = () => {
        setConnected(false)
        if (ping) clearInterval(ping)
        if (!closed) setTimeout(connect, Math.min(10000, 500 * 2 ** retry++))
      }
    }
    connect()
    return () => {
      closed = true
      if (ping) clearInterval(ping)
      ws?.close()
    }
  }, [runId, push, reset, setConnected])
}
