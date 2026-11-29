import { spawn } from 'node:child_process'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

const backend = path.resolve(import.meta.dirname, '..', '..', 'backend')
const exe = process.platform === 'win32' ? path.join(backend, '.venv', 'Scripts', 'aeris.exe') : path.join(backend, '.venv', 'bin', 'aeris')
const ws = mkdtempSync(path.join(tmpdir(), 'aeris-e2e-'))
const p = spawn(exe, ['serve', '--port', '8766'], {
  cwd: backend, stdio: 'inherit',
  env: { ...process.env, AERIS_WORKSPACE: ws, AERIS_LLM_PRESET: 'offline', AERIS_JOB_MODE: 'thread', PYTHONIOENCODING: 'utf-8' },
})
process.on('SIGTERM', () => p.kill())
process.on('exit', () => p.kill())
