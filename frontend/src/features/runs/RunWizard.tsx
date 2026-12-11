import { useMutation, useQuery } from '@tanstack/react-query'
import { Link, useNavigate, useParams, useSearch } from '@tanstack/react-router'
import { Bot, Clock, Coins, Cpu, Hand, Hash, Play, ShieldCheck, Sparkles, Target, Users } from 'lucide-react'
import { useEffect, useState, type CSSProperties, type ReactNode } from 'react'
import { get, post, toastError } from '@/api/client'
import type { DatasetProfile, DatasetVersion, RunInfo, RunMode } from '@/api/types'
import { Badge, Button, Card, Crumbs, Input, Label, PageHeader, Select, Spinner, Switch, Textarea } from '@/components/ui'
import { MODE_INFO } from '@/lib/glossary'
import { cn } from '@/lib/utils'

const METRICS: Record<string, string[]> = {
  binary: ['roc_auc', 'pr_auc', 'f1', 'accuracy', 'balanced_accuracy', 'log_loss', 'mcc'],
  multiclass: ['f1_macro', 'accuracy', 'balanced_accuracy', 'f1_weighted', 'log_loss', 'roc_auc_ovr'],
  regression: ['rmse', 'mae', 'r2', 'mape'],
  clustering: ['silhouette', 'davies_bouldin', 'calinski_harabasz'],
}

const GOAL_EXAMPLES = [
  'predict the species',
  'predict which customers will churn; optimize recall',
  'estimate the house price; errors in dollars matter',
  'find natural groups in the data',
]

const PRESETS = [
  { value: '', label: 'Server default', what: 'Project/server setting; "auto" picks OpenAI, OpenRouter or Groq from the keys you have.' },
  { value: 'mini', label: 'GPT-4o mini + Jev', what: 'gpt-4o-mini for every role (tools, vision), Jev router as fallback. Low cost.' },
  { value: 'jev', label: 'Jev Router', what: 'OpenRouter; picks the model and reasoning effort per call.' },
  { value: 'default', label: 'OpenAI', what: 'gpt-5.4-mini planner, gpt-5.5 critic and vision.' },
  { value: 'free', label: 'Free tier', what: 'Groq gpt-oss. No vision, so plots are read as numbers only.' },
  { value: 'offline', label: 'Offline', what: 'Deterministic heuristic planner. No LLM, no cost.' },
]

const MODE_ICON = { auto: <Bot className="size-5" />, assisted: <ShieldCheck className="size-5" />, copilot: <Users className="size-5" />, manual: <Hand className="size-5" /> }

export function RunWizard() {
  const { pid } = useParams({ strict: false }) as { pid: string }
  const search = useSearch({ strict: false }) as { ds?: string }
  const nav = useNavigate()
  const datasets = useQuery({ queryKey: ['datasets', pid], queryFn: () => get<DatasetVersion[]>(`/api/projects/${pid}/datasets`) })
  const [ds, setDs] = useState<string>(search.ds ?? '')
  const [goal, setGoal] = useState('')
  const [mode, setMode] = useState<RunMode>('assisted')
  const [specify, setSpecify] = useState(false)
  const [target, setTarget] = useState('')
  const [task, setTask] = useState('')
  const [metric, setMetric] = useState('')
  const [nClusters, setNClusters] = useState('')
  const [evalLabel, setEvalLabel] = useState('')
  const [budgets, setBudgets] = useState({ max_llm_usd: 1, max_wall_minutes: 30, max_trials: 60 })
  const [allow, setAllow] = useState({ deep_learning: true, tabpfn: false, run_python: false, jev: false })
  const [targetScore, setTargetScore] = useState('')
  const [preset, setPreset] = useState('')

  useEffect(() => {
    if (!ds && datasets.data?.length) setDs(datasets.data[datasets.data.length - 1].id)
  }, [datasets.data, ds])
  const dsRow = datasets.data?.find((d) => d.id === ds)
  const cols = dsRow?.columns_json.map((c) => c.name) ?? []
  const prof = useQuery({
    queryKey: ['profile', ds, target],
    queryFn: () => get<{ profile: DatasetProfile }>(`/api/projects/${pid}/datasets/${ds}/profile${target ? `?target=${target}` : ''}`),
    enabled: !!ds && specify && !!target,
  })
  useEffect(() => {
    const t = prof.data?.profile.target
    if (t && !task) setTask(t.suggested_task)
  }, [prof.data, task])

  const create = useMutation({
    mutationFn: () => post<RunInfo>(`/api/projects/${pid}/runs`, {
      dataset_version_id: ds, goal, mode, budgets, allow, llm_preset: preset || null,
      target_score: targetScore ? Number(targetScore) : null,
      task: specify && task ? {
        target: task === 'clustering' ? null : target || null, task_type: task, primary_metric: metric || null,
        n_clusters: nClusters ? Number(nClusters) : null, evaluation_only_label: evalLabel || null,
      } : null,
    }),
    onSuccess: (r) => nav({ to: '/p/$pid/runs/$rid', params: { pid, rid: r.id } }),
    onError: toastError,
  })
  if (datasets.isLoading) return <Spinner />
  const presetLabel = PRESETS.find((p) => p.value === preset)?.label
  return (
    <div className="flex min-h-full flex-col">
    <div className="mx-auto w-full max-w-4xl flex-1 space-y-5 p-6 pb-10 lg:p-10">
      <PageHeader
        crumbs={<Crumbs><Link to="/p/$pid" params={{ pid }}>Project</Link><span>New run</span></Crumbs>}
        title="New AERIS run"
        meta={<span>Tell the agent what you want. It infers the rest, and you can watch every step live.</span>}
      />

      <Section n={1} title="Data and goal" style={{ '--i': 0 } as CSSProperties}>
        <div className="space-y-4">
          <div><Label>Dataset version</Label>
            <Select value={ds} onChange={(e) => setDs(e.target.value)} className="w-full"
              options={(datasets.data ?? []).map((d) => ({ value: d.id, label: `${d.name} · ${d.id} (${d.n_rows}×${d.n_cols})` }))} /></div>
          <div>
            <Label hint="plain language; the agent infers target and task if you don't specify them">Goal</Label>
            <Textarea rows={3} value={goal} onChange={(e) => setGoal(e.target.value)} placeholder="e.g. predict which customers will churn; optimize recall" className="rounded-xl text-[15px]" />
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <span className="text-xs text-muted">Examples:</span>
              {GOAL_EXAMPLES.map((g) => (
                <button key={g} type="button" onClick={() => setGoal(g)}
                  className="rounded-full border border-border bg-panel px-2.5 py-1 text-[12px] text-muted transition-colors hover:border-border-strong hover:text-fg">{g}</button>))}
            </div>
          </div>
          <Switch checked={specify} onChange={setSpecify} hint="skip this and the agent picks target, task type and metric from your goal">Specify target / task myself</Switch>
          {specify && (
            <div className="anim-rise grid gap-3 rounded-xl border border-border bg-panel2/50 p-4 sm:grid-cols-2">
              <div><Label>Task</Label><Select value={task} onChange={(e) => { setTask(e.target.value); setMetric('') }} className="w-full"
                options={[{ value: '', label: '(infer)' }, ...['binary', 'multiclass', 'regression', 'clustering'].map((t) => ({ value: t, label: t }))]} /></div>
              {task !== 'clustering' ? (
                <div><Label>Target</Label><Select value={target} onChange={(e) => { setTarget(e.target.value); setTask('') }} className="w-full"
                  options={[{ value: '', label: '(choose)' }, ...cols.map((c) => ({ value: c, label: c }))]} /></div>
              ) : (
                <div><Label>Number of clusters (optional)</Label><Input value={nClusters} onChange={(e) => setNClusters(e.target.value)} placeholder="search 2..10" /></div>
              )}
              <div><Label>Primary metric</Label><Select value={metric} onChange={(e) => setMetric(e.target.value)} className="w-full"
                options={[{ value: '', label: '(recommended)' }, ...(METRICS[task] ?? []).map((m) => ({ value: m, label: m }))]} /></div>
              {task === 'clustering' && (
                <div><Label hint="reported only, never a feature">Evaluation-only label</Label><Select value={evalLabel} onChange={(e) => setEvalLabel(e.target.value)} className="w-full"
                  options={[{ value: '', label: '(none)' }, ...cols.map((c) => ({ value: c, label: c }))]} /></div>
              )}
              {prof.data?.profile.target && <div className="flex items-center gap-1.5 text-xs text-muted sm:col-span-2"><Sparkles className="size-3.5 text-link" />suggested: <Badge tone="accent">{prof.data.profile.target.suggested_task}</Badge>
                {prof.data.profile.target.class_counts && ` · ${Object.keys(prof.data.profile.target.class_counts).length} classes`}</div>}
            </div>
          )}
        </div>
      </Section>

      <Section n={2} title="How involved do you want to be?" style={{ '--i': 1 } as CSSProperties}>
        <div role="radiogroup" className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {(['auto', 'assisted', 'copilot', 'manual'] as const).map((m) => (
            <button key={m} role="radio" aria-checked={mode === m} onClick={() => setMode(m)}
              className={cn('lift relative rounded-xl border p-4 text-left transition-[border-color,box-shadow,background-color]', mode === m ? 'border-accent/60 bg-accent/[.05] shadow-[0_0_0_3px_color-mix(in_oklab,var(--accent)_14%,transparent)]' : 'border-border bg-panel hover:border-border-strong')}>
              <span className={cn('mb-3 grid size-9 place-items-center rounded-lg border transition-colors [&>svg]:size-[18px]', mode === m ? 'border-transparent bg-accent text-accent-fg shadow-[var(--btn-hi)]' : 'border-border bg-panel2 text-muted')}>{MODE_ICON[m]}</span>
              <div className="font-[600] capitalize">{m}</div>
              <div className="text-xs leading-snug text-muted">{MODE_INFO[m].what}</div>
            </button>))}
        </div>
      </Section>

      <Section n={3} title="Budgets" hint="the run stops at whichever limit it hits first, and always ends with the best model so far" style={{ '--i': 2 } as CSSProperties}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumField icon={<Coins className="size-3.5" />} label="Max LLM $"><Input type="number" step="0.1" value={budgets.max_llm_usd} onChange={(e) => setBudgets({ ...budgets, max_llm_usd: Number(e.target.value) })} /></NumField>
          <NumField icon={<Clock className="size-3.5" />} label="Max minutes"><Input type="number" value={budgets.max_wall_minutes} onChange={(e) => setBudgets({ ...budgets, max_wall_minutes: Number(e.target.value) })} /></NumField>
          <NumField icon={<Hash className="size-3.5" />} label="Max trials"><Input type="number" value={budgets.max_trials} onChange={(e) => setBudgets({ ...budgets, max_trials: Number(e.target.value) })} /></NumField>
          <NumField icon={<Target className="size-3.5" />} label="Target score"><Input value={targetScore} onChange={(e) => setTargetScore(e.target.value)} placeholder="optional" /></NumField>
        </div>
      </Section>

      <Section n={4} title="Agent LLM" hint="which models drive the planner, critic and vision roles" style={{ '--i': 3 } as CSSProperties}>
        <div role="radiogroup" className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {PRESETS.map((p) => (
            <button key={p.value} role="radio" aria-checked={preset === p.value} onClick={() => setPreset(p.value)}
              className={cn('flex gap-2.5 rounded-xl border p-3.5 text-left transition-[border-color,box-shadow,background-color]', preset === p.value ? 'border-accent/60 bg-accent/[.05] shadow-[0_0_0_3px_color-mix(in_oklab,var(--accent)_14%,transparent)]' : 'border-border hover:border-border-strong')}>
              <span className={cn('mt-0.5 grid size-4 shrink-0 place-items-center rounded-full border-[1.5px]', preset === p.value ? 'border-accent' : 'border-border-strong')}>
                {preset === p.value && <span className="anim-pop size-2 rounded-full bg-accent" />}
              </span>
              <span><span className="block text-[13.5px] font-[600]">{p.label}</span><span className="block text-xs leading-snug text-muted">{p.what}</span></span>
            </button>))}
        </div>
        <div className="mt-5 grid gap-3 border-t border-border pt-4 sm:grid-cols-3">
          <Switch checked={allow.deep_learning} onChange={(v) => setAllow({ ...allow, deep_learning: v })} hint="PyTorch tabular models">deep learning</Switch>
          <Switch checked={allow.tabpfn} onChange={(v) => setAllow({ ...allow, tabpfn: v })} hint="plugin; check its license">TabPFN</Switch>
          <Switch checked={allow.run_python} onChange={(v) => setAllow({ ...allow, run_python: v })} hint="lets the agent run sandboxed code">run_python sandbox</Switch>
          <Switch checked={allow.jev} onChange={(v) => setAllow({ ...allow, jev: v })} hint="System-1 features, labels and augmentation; sends row values to OpenRouter">Jev System-1</Switch>
        </div>
      </Section>

    </div>
      <div className="sticky bottom-0 z-20 border-t border-border bg-[color-mix(in_oklab,var(--panel)_95%,transparent)] backdrop-blur-xl">
        <div className="mx-auto flex max-w-4xl flex-wrap items-center justify-between gap-3 px-6 py-3 lg:px-10">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] text-muted">
            <span className="flex items-center gap-1.5"><Cpu className="size-3.5" /><b className="font-[600] text-fg capitalize">{mode}</b> mode</span>
            <span className="text-faint">·</span>
            <span>{presetLabel}</span>
            <span className="text-faint">·</span>
            <span className="font-mono text-[12px]">≤ ${budgets.max_llm_usd} · {budgets.max_wall_minutes} min · {budgets.max_trials} trials</span>
          </div>
          <Button variant="primary" disabled={!ds || !goal.trim()} loading={create.isPending} onClick={() => create.mutate()}><Play className="size-4" />Start run</Button>
        </div>
      </div>
    </div>
  )
}

function Section({ n, title, hint, children, style }: { n: number; title: string; hint?: string; children: ReactNode; style?: CSSProperties }) {
  return (
    <Card style={style} className="anim-rise" title={<span className="flex items-center gap-2.5"><span className="grid size-6 place-items-center rounded-full border border-border bg-panel2 font-mono text-[11px] text-fg/80">{n}</span>{title}</span>} hint={hint}>
      {children}
    </Card>
  )
}

function NumField({ icon, label, children }: { icon: ReactNode; label: string; children: ReactNode }) {
  return <div><Label><span className="inline-flex items-center gap-1 text-muted">{icon}</span> {label}</Label>{children}</div>
}
