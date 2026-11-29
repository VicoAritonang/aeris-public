import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { RouterProvider } from '@tanstack/react-router'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import { router } from './routes'

// `?token=...` (printed for Docker installs, docs/15) is saved once and removed from the address bar
const urlToken = new URLSearchParams(location.search).get('token')
if (urlToken) {
  try {
    localStorage.setItem('aeris_token', urlToken)
  } catch {
    /* storage unavailable */
  }
  const u = new URL(location.href)
  u.searchParams.delete('token')
  history.replaceState(null, '', u)
}

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } })

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
)
