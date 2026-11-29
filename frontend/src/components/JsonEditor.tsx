import Editor from '@monaco-editor/react'
import Ajv from 'ajv'
import { useMemo, useState } from 'react'

const ajv = new Ajv({ allErrors: true, strict: false })

/** JSON editor validated live against a tool's JSON schema (copilot approvals, manual tool calls). */
export function JsonEditor({ value, onChange, schema, height = 260 }: {
  value: unknown
  onChange: (v: unknown, valid: boolean) => void
  schema?: Record<string, unknown>
  height?: number
}) {
  const [text, setText] = useState(() => JSON.stringify(value ?? {}, null, 2))
  const validate = useMemo(() => {
    if (!schema) return null
    try {
      return ajv.compile(schema)
    } catch {
      return null
    }
  }, [schema])
  const [errors, setErrors] = useState<string[]>([])
  const dark = document.documentElement.classList.contains('dark')

  const handle = (t?: string) => {
    setText(t ?? '')
    try {
      const v = JSON.parse(t ?? '')
      let errs: string[] = []
      if (validate && !validate(v)) errs = (validate.errors ?? []).map((e) => `${e.instancePath || '/'} ${e.message}`)
      setErrors(errs)
      onChange(v, errs.length === 0)
    } catch (e) {
      setErrors([String(e)])
      onChange(null, false)
    }
  }

  return (
    <div>
      <div className="overflow-hidden rounded-md border border-border">
        <Editor height={height} language="json" value={text} onChange={handle} theme={dark ? 'vs-dark' : 'light'}
          options={{ minimap: { enabled: false }, fontSize: 12, scrollBeyondLastLine: false, tabSize: 2 }} />
      </div>
      {errors.length > 0 && (
        <ul className="mt-1 space-y-0.5 text-xs text-err">{errors.slice(0, 6).map((e, i) => <li key={i}>{e}</li>)}</ul>
      )}
    </div>
  )
}
