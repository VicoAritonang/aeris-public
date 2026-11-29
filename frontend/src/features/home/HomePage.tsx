import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate } from '@tanstack/react-router'
import { ArrowDown, ArrowRight, ArrowUpRight } from 'lucide-react'
import { lazy, Suspense, type CSSProperties, type ReactNode } from 'react'
import { get, post, toastError } from '@/api/client'
import type { Project } from '@/api/types'
import { HowItWorks } from '@/components/HowItWorks'
import { LogoMark, Wordmark } from '@/components/LogoMark'
import { RunTape } from '@/components/RunTape'
import { Button } from '@/components/ui'
import { GITHUB_URL } from '@/lib/links'
import { cn, timeAgo } from '@/lib/utils'

const ParticleDrift = lazy(() => import('@/components/ParticleDrift'))

const PRINCIPLES = [
  { title: 'Numbers come from the data', text: 'Scores in reports and charts are read from the run records. The LLM writes the explanations, never the figures.' },
  { title: 'The holdout is opened once', text: 'A holdout is split off before any training. Only the final model is scored on it, and only one tool can read it.' },
  { title: 'Everything stays on your machine', text: 'Datasets, models and reports live in a local workspace. Pick an LLM provider, or run the offline planner with no LLM at all.' },
]

/** Landing page: what AERIS does, how a run works, and a way back into recent projects. Always dark. */
export function HomePage() {
  const qc = useQueryClient()
  const nav = useNavigate()
  const projects = useQuery({ queryKey: ['projects'], queryFn: () => get<Project[]>('/api/projects') })
  const demo = useMutation({
    mutationFn: async () => {
      const p = await post<Project>('/api/projects', { name: 'Iris demo' })
      await post(`/api/projects/${p.id}/datasets/builtin`, { name: 'iris' })
      return p
    },
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['projects'] })
      nav({ to: '/p/$pid', params: { pid: p.id } })
    },
    onError: toastError,
  })
  const recent = [...(projects.data ?? [])].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 4)

  return (
    <div className="dark h-full overflow-auto bg-bg text-fg">
      <header className="fixed inset-x-0 top-0 z-30 border-b border-white/5 bg-bg/60 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-5 md:px-8">
          <Link to="/" className="flex items-center gap-2.5">
            <LogoMark className="size-8" />
            <Wordmark className="text-[15px]" />
          </Link>
          <nav className="flex items-center gap-1 text-sm">
            <Link to="/projects" className="hidden rounded-md px-3 py-1.5 text-muted transition-colors hover:text-fg sm:block">Projects</Link>
            <Link to="/settings" className="hidden rounded-md px-3 py-1.5 text-muted transition-colors hover:text-fg sm:block">Settings</Link>
            <a href="/api/docs" className="hidden items-center gap-1 rounded-md px-3 py-1.5 text-muted transition-colors hover:text-fg md:inline-flex">API docs<ArrowUpRight className="size-3.5" /></a>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="hidden items-center gap-1 rounded-md px-3 py-1.5 text-muted transition-colors hover:text-fg md:inline-flex">GitHub<ArrowUpRight className="size-3.5" /></a>
            <Link to="/projects" className="ml-2"><Button size="sm" variant="primary" className="h-8 px-3">Open workspace</Button></Link>
          </nav>
        </div>
      </header>

      {/* hero: the particle net is the dataset; the pointer lights up the points near it */}
      <section className="relative flex min-h-[640px] flex-col overflow-hidden" style={{ height: '100svh' }}>
        <div aria-hidden className="absolute inset-0">
          <Suspense fallback={null}>
            <ParticleDrift background="#0b0c0f" baseColor="#CFE0FF" accentColor="#3CE0F2" density={400} dotSize={6} speed={50} direction={0} hover={200} linkDistance={230} linkThickness={1} />
          </Suspense>
        </div>
        <div aria-hidden className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_70%_60%_at_25%_55%,rgb(11_12_15/0.92),rgb(11_12_15/0.55)_55%,transparent_80%)]" />
        <div aria-hidden className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-b from-transparent to-bg" />

        <div className="relative mx-auto flex w-full max-w-7xl flex-1 flex-col justify-center px-5 pt-20 pb-10 md:px-8">
          <div className="grid items-end gap-12 lg:grid-cols-[1fr_380px]">
            <div>
              <p className="eyebrow anim-rise mb-6 text-muted" style={{ '--i': 0 } as CSSProperties}>
                <Acronym />
              </p>
              <h1 className="text-[clamp(40px,6.4vw,96px)] leading-[0.98] tracking-[-0.045em]">
                <HeadLine i={0}>Raw data in.</HeadLine>
                <HeadLine i={1}>An <span className="relative inline-block">explained<span aria-hidden className="hl-mark brand-grad absolute inset-x-0 -bottom-[0.02em] h-[0.075em] origin-left" /></span></HeadLine>
                <HeadLine i={2}>model out.</HeadLine>
              </h1>
              <p className="anim-rise mt-7 max-w-[56ch] text-[15px] leading-relaxed text-fg/75 md:text-base" style={{ '--i': 5 } as CSSProperties}>
                Tell it what to predict. AERIS profiles your data, reads its plots, trains and tunes 23 model families, checks the winner
                on a holdout it never saw, then hands you a report and a model you can deploy. Each step shows its reason, its evidence and its cost.
              </p>
              <div className="anim-rise mt-8 flex flex-wrap items-center gap-3" style={{ '--i': 6 } as CSSProperties}>
                <Link to="/projects"><Button variant="primary" size="lg" className="group">Start a project<ArrowRight className="size-4 transition-transform group-hover:translate-x-0.5" /></Button></Link>
                <Button variant="outline" size="lg" className="border-white/15 bg-white/[.03] backdrop-blur" loading={demo.isPending} onClick={() => demo.mutate()}>
                  Try it on the Iris dataset
                </Button>
              </div>
            </div>
            <RunTape />
          </div>
        </div>
        <a href="#how" className="relative mx-auto mb-6 flex flex-col items-center gap-2 text-muted transition-colors hover:text-fg">
          <span className="eyebrow">How a run works</span>
          <ArrowDown className="size-4 animate-bounce" />
        </a>
      </section>

      <section id="how" className="relative mx-auto max-w-7xl scroll-mt-14 px-5 py-24 md:px-8">
        <div className="mb-14 grid gap-4 md:grid-cols-[1fr_1.2fr] md:items-end">
          <h2 className="text-[clamp(30px,4.2vw,52px)] leading-[0.98]">Seven phases.<br />One locked holdout.</h2>
          <p className="max-w-[60ch] text-[15px] leading-relaxed text-muted md:justify-self-end">
            The agent works through the same steps a senior data scientist would, in the same order. It cannot skip ahead: each
            phase has exit criteria, and a critic reviews the work before the run moves on.
          </p>
        </div>
        <HowItWorks />
      </section>

      <section className="border-y border-border bg-panel/40">
        <div className="mx-auto grid max-w-7xl md:grid-cols-3">
          {PRINCIPLES.map((p, i) => (
            <div key={p.title} className={cn('px-5 py-12 md:px-8', i > 0 && 'border-t border-border md:border-t-0 md:border-l')}>
              <h3 className="text-[17px] leading-tight font-[620] tracking-[-0.018em]">{p.title}</h3>
              <p className="mt-3 text-sm leading-relaxed text-muted">{p.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-5 py-24 md:px-8">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <h2 className="text-[clamp(26px,3.2vw,40px)] leading-none">{recent.length ? 'Pick up where you left off' : 'Start with a question'}</h2>
          <Link to="/projects" className="inline-flex items-center gap-1.5 text-sm text-link hover:underline">All projects <ArrowRight className="size-4" /></Link>
        </div>
        {recent.length ? (
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {recent.map((p) => (
              <li key={p.id}>
                <Link to="/p/$pid" params={{ pid: p.id }} className="lift group flex h-full flex-col justify-between gap-6 rounded-xl border border-border bg-panel/40 p-5 hover:border-border-strong hover:bg-panel">
                  <span>
                    <span className="block truncate text-[15.5px] font-[620] tracking-[-0.016em]">{p.name}</span>
                    <span className="mt-1 block font-mono text-[11px] text-muted">{p.n_datasets} datasets · {p.n_runs} runs · {timeAgo(p.created_at)}</span>
                  </span>
                  <span className="flex items-center justify-between text-xs text-muted">
                    {p.production_model_version_id ? <span className="flex items-center gap-1.5 text-ok"><span className="size-1.5 rounded-full bg-current" />in production</span> : <span>open</span>}
                    <ArrowRight className="size-4 transition-transform group-hover:translate-x-1 group-hover:text-link" />
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        ) : (
          <p className="max-w-[60ch] text-[15px] leading-relaxed text-muted">
            A project holds one question, its datasets, runs and models. Create one and upload a CSV, Parquet or Excel file, or
            use the Iris demo above: 150 flowers, 4 measurements, 3 species. A full run takes about a minute.
          </p>
        )}
      </section>

      <footer className="border-t border-border">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-5 py-6 text-xs text-muted md:px-8">
          <span className="flex items-center gap-2"><LogoMark className="size-5" /><Wordmark className="text-fg" /><span className="hidden sm:inline">Autonomous Experimentation, Research, Inference &amp; Science</span></span>
          <span className="flex items-center gap-4 font-mono">local workspace · FastAPI · SQLite<a href={GITHUB_URL} target="_blank" rel="noreferrer" className="text-link hover:underline">source on GitHub</a></span>
        </div>
      </footer>
    </div>
  )
}

/** The name spelled out, with the letters that make "AERIS" lit. */
function Acronym() {
  const words = ['Autonomous', 'Experimentation,', 'Research,', 'Inference', '&', 'Science']
  return (
    <>
      {words.map((w, i) => (
        <span key={i}>{w === '&' ? <span className="text-muted/70">&amp;</span> : <><span className="text-link">{w[0]}</span>{w.slice(1)}</>}{i < words.length - 1 && ' '}</span>
      ))}
    </>
  )
}

/** One headline line that slides up out of a mask; `i` staggers the lines. */
function HeadLine({ i, children }: { i: number; children: ReactNode }) {
  return (
    <span className="block overflow-hidden pb-[0.06em]">
      <span className="hl-line block" style={{ animationDelay: `${120 + i * 110}ms` }}>{children}</span>
    </span>
  )
}
