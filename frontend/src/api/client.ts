import createClient from 'openapi-fetch'
import { toast } from 'sonner'
import type { paths } from './schema'

/** Typed client generated from the backend OpenAPI document (pnpm gen:api). */
export const client = createClient<paths>({ baseUrl: '' })

export class ApiError extends Error {
  code: string
  hint?: string | null
  status: number
  constructor(status: number, code: string, message: string, hint?: string | null) {
    super(message)
    this.status = status
    this.code = code
    this.hint = hint
  }
}

function token(): string | null {
  try {
    return localStorage.getItem('aeris_token')
  } catch {
    return null
  }
}

/**
 * Thin fetch wrapper for endpoints whose responses are free-form JSON documents
 * (run state, journal, profiles). Request paths still match the generated `paths`.
 */
export async function api<T = unknown>(method: string, path: keyof paths | string, body?: unknown, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {}
  const t = token()
  if (t) headers.Authorization = `Bearer ${t}`
  let payload: BodyInit | undefined
  if (body instanceof FormData) payload = body
  else if (body !== undefined) {
    headers['Content-Type'] = 'application/json'
    payload = JSON.stringify(body)
  }
  const res = await fetch(String(path), { method, headers, body: payload, ...init })
  const ct = res.headers.get('content-type') ?? ''
  const data = ct.includes('application/json') ? await res.json() : await res.text()
  if (!res.ok) {
    const e = (data && (data.error || data.detail?.error || data.detail)) || {}
    const hint = res.status === 401 ? 'Paste AERIS_API_TOKEN in Settings → API token, or open the app once with ?token=<your token>' : e.hint
    // queries swallow errors (an empty list would look like "no projects yet"), so say it once, whichever call hit it
    if (res.status === 401) toast.error('This server needs an API token', { id: 'aeris-auth', description: hint, duration: Infinity, action: { label: 'Settings', onClick: () => location.assign('/settings') } })
    const err = new ApiError(res.status, e.code ?? String(res.status), e.message ?? (typeof data === 'string' ? data : 'request failed'), hint)
    throw err
  }
  return data as T
}

/** URL for an <img>/<a> request, which cannot carry the Authorization header: the token goes in the query. */
export function authUrl(path: string): string {
  const t = token()
  return t ? `${path}${path.includes('?') ? '&' : '?'}token=${encodeURIComponent(t)}` : path
}

export function toastError(e: unknown) {
  if (e instanceof ApiError) toast.error(`${e.code}: ${e.message}`, { description: e.hint ?? undefined })
  else toast.error(String(e))
}

export const get = <T,>(p: string) => api<T>('GET', p)
export const post = <T,>(p: string, b?: unknown) => api<T>('POST', p, b ?? {})
