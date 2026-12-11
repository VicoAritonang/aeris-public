import { createRootRoute, createRoute, createRouter, Link, Outlet, useParams, useRouterState } from '@tanstack/react-router'
import { useQuery } from '@tanstack/react-query'
import { BookOpen, Database, FlaskConical, Home, LayoutGrid, Moon, PanelLeftClose, PanelLeftOpen, Rocket, Settings, Sun } from 'lucide-react'
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { Toaster } from 'sonner'
import { get } from '@/api/client'
import type { Project } from '@/api/types'
import { cn } from '@/lib/utils'
import { LogoMark, Wordmark } from '@/components/LogoMark'
import { IconButton, Segmented } from '@/components/ui'
import { DatasetPage } from '@/features/datasets/DatasetPage'
import { DeployPage } from '@/features/deploy/DeployPage'
import { HomePage } from '@/features/home/HomePage'
import { KnowledgePage } from '@/features/knowledge/KnowledgePage'
import { ExperimentsPage } from '@/features/experiments/ExperimentsPage'
import { ModelPage } from '@/features/models/ModelPage'
import { ProjectPage } from '@/features/projects/ProjectPage'
import { ProjectsPage } from '@/features/projects/ProjectsPage'
import { RunNotebook } from '@/features/notebook/RunNotebook'
import { RunWizard } from '@/features/runs/RunWizard'
import { SettingsPage } from '@/features/settings/SettingsPage'
import { TrialPage } from '@/features/experiments/TrialPage'

type ThemeCtx = { dark: boolean; setDark: (v: boolean) => void }
const Theme = createContext<ThemeCtx>({ dark: true, setDark: () => {} })

function useThemeState(): ThemeCtx {
  const [dark, setDark] = useState(() => {
    try {
      const s = localStorage.getItem('aeris_theme')
      return s ? s === 'dark' : !matchMedia('(prefers-color-scheme: light)').matches
    } catch {
      return true
    }
  })
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    try {
      localStorage.setItem('aeris_theme', dark ? 'dark' : 'light')
    } catch {
      /* storage unavailable */
    }
  }, [dark])
  return { dark, setDark }
}

function Root() {
  const theme = useThemeState()
  return (
    <Theme.Provider value={theme}>
      <Outlet />
      <Toaster position="bottom-right" theme={theme.dark ? 'dark' : 'light'} gap={10} offset={20} />
    </Theme.Provider>
  )
}

function readNav(): boolean {
  try {
    return localStorage.getItem('aeris_nav') === 'rail'
  } catch {
    return false
  }
}

type NavProps = { to: string; icon: ReactNode; label: string; hint?: string; rail: boolean; exact?: boolean; params?: Record<string, string> }

function NavItem({ to, icon, label, hint, rail, exact, params }: NavProps) {
  return (
    <Link to={to} params={params as never} activeOptions={{ exact }} data-tip={rail ? label : undefined} title={rail ? undefined : hint}
      className={cn('group relative flex h-8 items-center gap-2.5 rounded-lg text-[13.5px] text-muted transition-colors duration-150 hover:bg-panel2 hover:text-fg [&.active]:bg-panel2 [&.active]:font-[560] [&.active]:text-fg [&>svg]:size-[17px] [&>svg]:shrink-0 [&>svg]:stroke-[1.75]',
        rail ? 'tip tip-side w-9 justify-center' : 'px-2.5')}>
      {icon}
      <span className={cn('truncate', rail && 'sr-only')}>{label}</span>
      <span aria-hidden className="absolute top-2 bottom-2 -left-3 w-[3px] scale-y-0 rounded-r-full bg-accent transition-transform duration-200 group-[.active]:scale-y-100" />
    </Link>
  )
}

function ProjectNav({ rail }: { rail: boolean }) {
  const params = useParams({ strict: false }) as { pid?: string }
  const pid = params.pid
  const { data } = useQuery({ queryKey: ['project', pid], queryFn: () => get<Project>(`/api/projects/${pid}`), enabled: !!pid })
  if (!pid) return null
  const name = data?.name ?? 'Project'
  return (
    <div className="anim-slide mt-5">
      {rail ? <div className="mx-auto mb-2 h-px w-6 bg-border" /> : (
        <div className="mb-1.5 flex items-center gap-2 px-2.5">
          <span className="grid size-[18px] shrink-0 place-items-center rounded-[5px] text-[10px] font-[700] text-white" style={{ background: 'var(--brand)' }}>{name.slice(0, 1).toUpperCase()}</span>
          <span className="truncate text-[12.5px] font-[560] text-fg/85">{name}</span>
        </div>
      )}
      <div className="space-y-0.5">
        <NavItem rail={rail} to="/p/$pid" params={{ pid }} exact icon={<Database />} label="Overview" hint="Datasets, runs and models of this project" />
        <NavItem rail={rail} to="/p/$pid/experiments" params={{ pid }} icon={<FlaskConical />} label="Experiments" hint="Every trained model across runs, with statistical comparison" />
        <NavItem rail={rail} to="/p/$pid/deploy" params={{ pid }} icon={<Rocket />} label="Deployments" hint="Served models, usage and drift" />
      </div>
    </div>
  )
}

function Shell() {
  const { dark, setDark } = useContext(Theme)
  const path = useRouterState({ select: (s) => s.location.pathname })
  const canvas = /^\/p\/[^/]+\/runs\/(?!new$)[^/]+$/.test(path)
  const [pref, setPref] = useState(readNav)
  const rail = canvas || pref
  const toggle = () => {
    setPref(!pref)
    try {
      localStorage.setItem('aeris_nav', pref ? 'open' : 'rail')
    } catch {
      /* storage unavailable */
    }
  }
  return (
    <div className="flex h-full">
      <aside className={cn('flex shrink-0 flex-col border-r border-border bg-panel pt-3 pb-3 transition-[width] duration-300 ease-out', rail ? 'w-[60px] items-center px-0' : 'w-[244px] px-3')}>
        <div className={cn('mb-5 flex h-10 items-center', rail ? 'justify-center' : 'justify-between gap-2 pl-1')}>
          <Link to="/" className="flex min-w-0 items-center gap-2.5" title="AERIS home">
            <LogoMark className="size-8" />
            {!rail && <Wordmark className="text-[14px]" />}
          </Link>
          {!rail && <IconButton aria-label="collapse sidebar" onClick={toggle} className="size-7"><PanelLeftClose className="size-4" /></IconButton>}
        </div>
        {!rail && <div className="eyebrow mb-1.5 px-2.5 text-faint">Workspace</div>}
        <div className="space-y-0.5">
          <NavItem rail={rail} to="/projects" exact icon={<LayoutGrid />} label="Projects" />
          <NavItem rail={rail} to="/knowledge" icon={<BookOpen />} label="Knowledge" hint="The data-science playbook the agent consults" />
        </div>
        <ProjectNav rail={rail} />
        <div className={cn('mt-auto space-y-0.5 pt-3', !rail && 'border-t border-border')}>
          <NavItem rail={rail} to="/" exact icon={<Home />} label="Home" />
          <NavItem rail={rail} to="/settings" icon={<Settings />} label="Settings" />
          {rail ? (
            <>
              <button aria-label="toggle theme" data-tip={dark ? 'Light theme' : 'Dark theme'} onClick={() => setDark(!dark)}
                className="tip tip-side grid size-9 place-items-center rounded-lg text-muted transition-colors hover:bg-panel2 hover:text-fg">
                {dark ? <Sun className="size-[17px]" /> : <Moon className="size-[17px]" />}
              </button>
              {!canvas && (
                <button aria-label="expand sidebar" data-tip="Expand sidebar" onClick={toggle}
                  className="tip tip-side grid size-9 place-items-center rounded-lg text-muted transition-colors hover:bg-panel2 hover:text-fg"><PanelLeftOpen className="size-[17px]" /></button>
              )}
            </>
          ) : (
            <div className="flex items-center justify-between px-2.5 pt-2">
              <span className="text-[12.5px] text-muted">Theme</span>
              <Segmented<'light' | 'dark'> size="sm" value={dark ? 'dark' : 'light'} onChange={(v) => setDark(v === 'dark')}
                items={[{ id: 'light', label: <Sun />, title: 'Light theme' }, { id: 'dark', label: <Moon />, title: 'Dark theme' }]} />
            </div>
          )}
        </div>
      </aside>
      <main className="min-w-0 flex-1 overflow-auto bg-bg">
        <div key={path} className="anim-fade h-full">
          <Outlet />
        </div>
      </main>
    </div>
  )
}

const root = createRootRoute({ component: Root })
const home = createRoute({ getParentRoute: () => root, path: "/", component: HomePage })
const app = createRoute({ getParentRoute: () => root, id: "app", component: Shell })
const route0 = createRoute({ getParentRoute: () => app, path: "/projects", component: ProjectsPage })
const route1 = createRoute({ getParentRoute: () => app, path: "/p/$pid", component: ProjectPage })
const route2 = createRoute({ getParentRoute: () => app, path: "/p/$pid/data/$dsid", component: DatasetPage })
const route3 = createRoute({ getParentRoute: () => app, path: "/p/$pid/runs/new", component: RunWizard })
const route4 = createRoute({ getParentRoute: () => app, path: "/p/$pid/runs/$rid", component: RunNotebook })
const route5 = createRoute({ getParentRoute: () => app, path: "/p/$pid/experiments", component: ExperimentsPage })
const route6 = createRoute({ getParentRoute: () => app, path: "/p/$pid/trials/$trid", component: TrialPage })
const route7 = createRoute({ getParentRoute: () => app, path: "/p/$pid/models/$mvid", component: ModelPage })
const route8 = createRoute({ getParentRoute: () => app, path: "/p/$pid/deploy", component: DeployPage })
const route9 = createRoute({ getParentRoute: () => app, path: "/settings", component: SettingsPage })
const route10 = createRoute({ getParentRoute: () => app, path: "/knowledge", component: KnowledgePage })

const routeTree = root.addChildren([home, app.addChildren([route0, route1, route2, route3, route4, route5, route6, route7, route8, route9, route10])])

export const router = createRouter({ routeTree, defaultPreload: 'intent' })

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router
  }
}
