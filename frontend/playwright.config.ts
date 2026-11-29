import { defineConfig } from '@playwright/test'

// E2E against the built UI served by FastAPI, with the offline (heuristic) planner: no network/LLM cost.
export default defineConfig({
  testDir: 'e2e',
  timeout: 600_000,
  expect: { timeout: 30_000 },
  use: { baseURL: 'http://127.0.0.1:8766', viewport: { width: 1500, height: 950 }, screenshot: 'only-on-failure' },
  webServer: {
    command: 'node e2e/start-backend.mjs',
    url: 'http://127.0.0.1:8766/api/health',
    timeout: 120_000,
    reuseExistingServer: false,
  },
})
