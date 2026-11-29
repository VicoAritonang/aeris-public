import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'
import { defineConfig } from 'vite'

const API = process.env.AERIS_API ?? 'http://127.0.0.1:8765'

// Dev: Vite on 5173 proxies /api and /ws to the FastAPI server (ADR-0008).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(__dirname, 'src') } },
  server: {
    port: 5173,
    proxy: {
      '/api': { target: API, changeOrigin: true },
      '/ws': { target: API.replace('http', 'ws'), ws: true },
    },
  },
  build: {
    outDir: '../backend/aeris/web/static',
    emptyOutDir: true,
    chunkSizeWarningLimit: 6000,
  },
  test: { environment: 'jsdom', globals: true, setupFiles: ['./src/test/setup.ts'], exclude: ['e2e/**', 'node_modules/**'] },
} as never)
