import { ChevronRight } from 'lucide-react'
import { Children, Fragment, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ButtonHTMLAttributes, CSSProperties, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from 'react'
import { cn, fmt } from '@/lib/utils'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline'

export function Button({ variant = 'secondary', size = 'md', loading, className, children, disabled, ...p }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg'; loading?: boolean }) {
  return (
    <button
      {...p}
      disabled={disabled || loading}
      className={cn(
        'relative inline-flex select-none items-center justify-center gap-1.5 rounded-lg font-[540] whitespace-nowrap tracking-[-0.006em]',
        'transition-[background-color,border-color,color,box-shadow,transform,opacity] duration-150 ease-out active:scale-[.98] disabled:pointer-events-none disabled:opacity-45',
        size === 'sm' && 'h-7 gap-1 rounded-md px-2.5 text-[12.5px]',
        size === 'md' && 'h-9 px-3.5 text-[13.5px]',
        size === 'lg' && 'h-11 px-5 text-[15px]',
        variant === 'primary' && 'bg-accent text-accent-fg shadow-[var(--btn-hi),var(--sh-sm)] hover:bg-[color-mix(in_oklab,var(--accent)_88%,white)]',
        variant === 'secondary' && 'border border-border-strong bg-panel text-fg shadow-xs hover:bg-panel2',
        variant === 'outline' && 'border border-border-strong bg-transparent text-fg hover:bg-panel2',
        variant === 'ghost' && 'bg-transparent text-muted hover:bg-panel2 hover:text-fg',
        variant === 'danger' && 'border border-err/35 bg-transparent text-err hover:border-err hover:bg-err hover:text-white',
        className,
      )}
    >
      {loading && <OrbitLoader className="size-3.5" />}
      {children}
    </button>
  )
}

/** Square icon-only button (toolbars, close buttons). Always give it an aria-label. */
export function IconButton({ className, active, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { active?: boolean }) {
  return (
    <button {...p} className={cn('grid size-8 shrink-0 place-items-center rounded-lg text-muted transition-colors duration-150 hover:bg-panel2 hover:text-fg active:scale-95 disabled:pointer-events-none disabled:opacity-40',
      active && 'bg-panel2 text-fg', className)} />
  )
}

export function Kbd({ children, className }: { children: ReactNode; className?: string }) {
  return <kbd className={cn('inline-grid h-[18px] min-w-[18px] place-items-center rounded-[5px] border border-current/20 px-1 font-mono text-[10px] leading-none font-medium opacity-75', className)}>{children}</kbd>
}

export function Card({ title, actions, className, children, bodyClass, icon, hint, style }: {
  title?: ReactNode; actions?: ReactNode; className?: string; children: ReactNode; bodyClass?: string; icon?: ReactNode; hint?: ReactNode; style?: CSSProperties
}) {
  return (
    <section style={style} className={cn('overflow-hidden rounded-xl border border-border bg-panel shadow-sm', className)}>
      {(title || actions) && (
        <header className="flex min-h-12 flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            {icon && <span className="grid size-6 shrink-0 place-items-center rounded-md border border-border bg-panel2 text-muted [&_svg]:size-3.5">{icon}</span>}
            <h3 className="text-[14px] font-[600] text-fg">{title}</h3>
            {hint && <span className="hidden truncate text-[12.5px] text-muted md:inline">{hint}</span>}
          </div>
          <div className="flex items-center gap-2">{actions}</div>
        </header>
      )}
      <div className={cn('p-4', bodyClass)}>{children}</div>
    </section>
  )
}

type Tone = 'neutral' | 'ok' | 'warn' | 'err' | 'accent'

export function Badge({ tone = 'neutral', children, className, dot }: { tone?: Tone; children: ReactNode; className?: string; dot?: boolean }) {
  return (
    <span className={cn('inline-flex h-[20px] items-center gap-1 rounded-full border px-2 text-[11.5px] leading-none font-[540] whitespace-nowrap',
      tone === 'neutral' && 'border-border bg-panel2 text-muted',
      tone === 'ok' && 'border-ok/20 bg-ok/10 text-ok',
      tone === 'warn' && 'border-warn/25 bg-warn/10 text-warn',
      tone === 'err' && 'border-err/25 bg-err/10 text-err',
      tone === 'accent' && 'border-accent/25 bg-accent/10 text-link', className)}>
      {dot && (
        <span className="relative grid size-1.5 place-items-center">
          {tone === 'accent' && <span className="absolute inset-0 rounded-full bg-current" style={{ animation: 'ripple 1.6s ease-out infinite' }} />}
          <span className="size-1.5 rounded-full bg-current" />
        </span>
      )}
      {children}
    </span>
  )
}

const field = 'w-full rounded-lg border border-border-strong bg-panel text-[13.5px] text-fg shadow-xs outline-none transition-[border-color,box-shadow] duration-150 placeholder:text-faint hover:border-[color-mix(in_oklab,var(--border-strong)_60%,var(--fg))] focus:border-accent focus:shadow-[0_0_0_3px_color-mix(in_oklab,var(--accent)_20%,transparent)]'

export function Input(p: InputHTMLAttributes<HTMLInputElement>) {
  return <input {...p} className={cn(field, 'h-9 px-3', p.className)} />
}

export function Textarea(p: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...p} className={cn(field, 'px-3 py-2.5 leading-relaxed', p.className)} />
}

export function Select({ options, ...p }: SelectHTMLAttributes<HTMLSelectElement> & { options: { value: string; label: string }[] }) {
  return (
    <select {...p} className={cn(field, 'h-9 w-auto cursor-pointer appearance-none bg-[length:14px] bg-[right_9px_center] bg-no-repeat pr-8 pl-3', p.className)}
      style={{ backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23888' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m7 10 5 5 5-5'/%3E%3C/svg%3E")`, ...p.style }}>
      {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  )
}

export function Label({ children, hint }: { children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="mb-1.5 block text-[12.5px] font-[540] text-fg/90">
      {children} {hint && <span className="font-normal text-muted">· {hint}</span>}
    </label>
  )
}

/** Checkbox styled as a switch; stays a native checkbox for a11y and tests. */
export function Switch({ checked, onChange, children, hint }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="group flex cursor-pointer items-start gap-3 text-sm">
      <input type="checkbox" className="peer sr-only" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span aria-hidden className={cn('relative mt-0.5 h-5 w-[34px] shrink-0 rounded-full transition-colors duration-200 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent',
        checked ? 'bg-accent' : 'bg-[color-mix(in_oklab,var(--fg)_16%,transparent)]')}>
        <span className={cn('absolute top-[2px] left-[2px] size-4 rounded-full bg-white shadow-[0_1px_3px_rgb(0_0_0/.3)] transition-transform duration-200 ease-out', checked && 'translate-x-[14px]')} />
      </span>
      <span>
        <span className="font-[540]">{children}</span>
        {hint && <span className="mt-0.5 block text-xs leading-snug text-muted">{hint}</span>}
      </span>
    </label>
  )
}

/** Underlined tabs with a sliding indicator. */
export function Tabs<T extends string>({ tabs, value, onChange, className }: { tabs: { id: T; label: ReactNode }[]; value: T; onChange: (v: T) => void; className?: string }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [bar, setBar] = useState({ left: 0, width: 0 })
  useLayoutEffect(() => {
    const el = wrap.current?.querySelector<HTMLElement>(`[data-tab="${value}"]`)
    if (el) setBar({ left: el.offsetLeft, width: el.offsetWidth })
  }, [value, tabs.length])
  return (
    <div ref={wrap} className={cn('relative flex gap-1 overflow-x-auto border-b border-border', className)}>
      {tabs.map((t) => (
        <button key={t.id} data-tab={t.id} aria-pressed={value === t.id} onClick={() => onChange(t.id)}
          className={cn('flex items-center gap-1.5 px-3 py-2.5 text-[13.5px] whitespace-nowrap transition-colors [&_svg]:size-4', value === t.id ? 'font-[560] text-fg' : 'text-muted hover:text-fg')}>
          {t.label}
        </button>
      ))}
      <span aria-hidden className="absolute bottom-0 h-[2px] rounded-full bg-fg transition-all duration-300 ease-out" style={{ left: bar.left + 8, width: Math.max(0, bar.width - 16) }} />
    </div>
  )
}

/** Segmented control: a pill track with a sliding thumb (inspector views, theme toggle). */
export function Segmented<T extends string>({ items, value, onChange, className, size = 'md' }: {
  items: { id: T; label: ReactNode; title?: string }[]; value: T; onChange: (v: T) => void; className?: string; size?: 'sm' | 'md'
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const [thumb, setThumb] = useState({ left: 0, width: 0 })
  useLayoutEffect(() => {
    const el = wrap.current?.querySelector<HTMLElement>(`[data-seg="${value}"]`)
    if (el) setThumb({ left: el.offsetLeft, width: el.offsetWidth })
  }, [value, items.length])
  return (
    <div ref={wrap} role="tablist" className={cn('relative inline-flex items-center gap-0.5 rounded-[10px] border border-border bg-panel2 p-[3px]', className)}>
      <span aria-hidden className="absolute top-[3px] bottom-[3px] rounded-[7px] border border-border bg-panel shadow-sm transition-all duration-300 ease-out" style={{ left: thumb.left, width: thumb.width }} />
      {items.map((it) => (
        <button key={it.id} data-seg={it.id} role="tab" aria-selected={value === it.id} aria-pressed={value === it.id} title={it.title} onClick={() => onChange(it.id)}
          className={cn('relative z-10 flex items-center gap-1.5 rounded-[7px] whitespace-nowrap transition-colors [&_svg]:size-3.5',
            size === 'sm' ? 'h-6 px-2 text-[12px]' : 'h-7 px-2.5 text-[12.5px]', value === it.id ? 'font-[560] text-fg' : 'text-muted hover:text-fg')}>
          {it.label}
        </button>
      ))}
    </div>
  )
}

/** The logo's four-point star, centered in a 24×24 box (radius 4). */
const STAR = 'M12 8 Q12.6 11.4 16 12 Q12.6 12.6 12 16 Q11.4 12.6 8 12 Q11.4 11.4 12 8 Z'

/** Loader: the logo in motion. Points travel the orbit while the star at the center breathes. */
export function OrbitLoader({ className }: { className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 24 24" className={cn('orbit-loader inline-block size-4 shrink-0 overflow-visible', className)}>
      <circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" strokeWidth="1.2" strokeDasharray="5.2 2.3" opacity=".28" />
      <g className="orbit-spin">
        <circle cx="12" cy="2.5" r="2" fill="var(--accent)" />
        <circle cx="20.2" cy="16.75" r="1.5" fill="currentColor" opacity=".8" />
        <circle cx="3.8" cy="16.75" r="1.1" fill="currentColor" opacity=".5" />
      </g>
      <path className="orbit-star" d={STAR} fill="var(--accent)" />
    </svg>
  )
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div role="status" className="anim-fade flex min-h-48 flex-col items-center justify-center gap-3 p-8 text-muted">
      <OrbitLoader className="size-9 text-fg/70" />
      <span className="text-[12.5px]">{label ?? 'Loading'}</span>
    </div>
  )
}

export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) {
  return <div className={cn('skeleton rounded-lg', className)} style={style} />
}

/** Empty state: an orbit with nothing in it yet, plus what to do next. */
export function Empty({ title, children, action, className }: { title: string; children?: ReactNode; action?: ReactNode; className?: string }) {
  return (
    <div className={cn('anim-fade relative flex flex-col items-center justify-center gap-2 overflow-hidden rounded-xl border border-dashed border-border-strong px-8 py-12 text-center', className)}>
      <div aria-hidden className="dot-grid absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black,transparent_70%)]" />
      <div className="relative mb-2 grid size-12 place-items-center rounded-2xl border border-border bg-panel shadow-sm">
        <svg aria-hidden viewBox="0 0 24 24" className="size-7 text-faint">
          <circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" strokeWidth="1" strokeDasharray="1.5 2.5" />
          {[[12, 2.5], [21.5, 12], [12, 21.5], [2.5, 12]].map(([x, y], i) => <circle key={i} cx={x} cy={y} r="1.3" fill="currentColor" />)}
          <path d={STAR} fill="var(--accent)" />
        </svg>
      </div>
      <div className="relative text-[15px] font-[600] tracking-[-0.01em]">{title}</div>
      {children && <div className="relative max-w-md text-[13.5px] leading-relaxed text-muted">{children}</div>}
      {action && <div className="relative mt-3">{action}</div>}
    </div>
  )
}

function prefersReducedMotion() {
  try {
    return matchMedia('(prefers-reduced-motion: reduce)').matches
  } catch {
    return true
  }
}

/** Counts up to a number from data (formatting via `fmt`); non-numbers render as-is. */
export function CountUp({ value, digits = 3 }: { value: unknown; digits?: number }) {
  const target = typeof value === 'number' && Number.isFinite(value) ? value : null
  const [reduce] = useState(prefersReducedMotion)
  const [shown, setShown] = useState<number | null>(() => (reduce || target === null ? target : 0))
  const from = useRef(0)
  useEffect(() => {
    if (target === null || reduce) return
    const start = performance.now()
    const a = from.current
    let raf = 0
    const tick = (now: number) => {
      const k = Math.min(1, (now - start) / 800)
      const e = 1 - Math.pow(1 - k, 3)
      setShown(k >= 1 ? target : a + (target - a) * e)
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    from.current = target
    return () => cancelAnimationFrame(raf)
  }, [target, reduce])
  if (target === null) return <>{fmt(value, digits)}</>
  const v = reduce ? target : shown ?? target
  return <>{Number.isInteger(target) ? Math.round(v) : fmt(v, digits)}</>
}

export function Stat({ label, value, sub, className, style }: { label: string; value: ReactNode; sub?: ReactNode; className?: string; style?: CSSProperties }) {
  return (
    <div style={style} className={cn('rounded-xl border border-border bg-panel px-4 py-3.5 shadow-sm', className)}>
      <div className="text-[12px] font-[500] text-muted">{label}</div>
      <div className="display mt-1 text-[22px] leading-tight tabular-nums">{typeof value === 'number' ? <CountUp value={value} /> : value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted">{sub}</div>}
    </div>
  )
}

/** Horizontal bar that grows in on mount. `fraction` in [0, 1]; color defaults to the accent. */
export function Bar({ fraction, color, className, delay = 0 }: { fraction: number; color?: string; className?: string; delay?: number }) {
  const f = Math.max(0, Math.min(1, Number.isFinite(fraction) ? fraction : 0))
  return (
    <div className={cn('h-1.5 flex-1 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--fg)_8%,transparent)]', className)}>
      <div className="anim-grow h-full rounded-full" style={{ width: `${f * 100}%`, background: color ?? 'var(--accent)', animationDelay: `${delay}ms` }} />
    </div>
  )
}

export function Table({ head, children, className }: { head: ReactNode[]; children: ReactNode; className?: string }) {
  return (
    <div className={cn('overflow-auto', className)}>
      <table className="w-full text-[13.5px]">
        <thead className="sticky top-0 z-10 bg-[color-mix(in_oklab,var(--panel)_92%,transparent)] text-left text-muted backdrop-blur-md">
          <tr className="shadow-[inset_0_-1px_0_var(--border)]">{head.map((h, i) => <th key={i} className="px-3 py-2.5 text-[12px] font-[540] whitespace-nowrap first:pl-4 last:pr-4">{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-border [&>tr]:transition-colors [&>tr>td:first-child]:pl-4 [&>tr>td:last-child]:pr-4">{children}</tbody>
      </table>
    </div>
  )
}

/** Breadcrumb trail: children are the crumbs, separated by chevrons. */
export function Crumbs({ children }: { children: ReactNode }) {
  const items = Children.toArray(children).filter(Boolean)
  return (
    <nav aria-label="breadcrumb" className="flex min-w-0 items-center gap-1 text-[12.5px] text-muted">
      {items.map((c, i) => (
        <Fragment key={i}>
          {i > 0 && <ChevronRight aria-hidden className="size-3.5 shrink-0 text-faint" />}
          <span className={cn('truncate [&_a]:transition-colors [&_a:hover]:text-fg', i === items.length - 1 && 'text-fg/80')}>{c}</span>
        </Fragment>
      ))}
    </nav>
  )
}

/** Page title block: breadcrumb, display title, meta line, actions. */
export function PageHeader({ crumbs, title, meta, actions, children }: { crumbs?: ReactNode; title: ReactNode; meta?: ReactNode; actions?: ReactNode; children?: ReactNode }) {
  return (
    <div className="anim-rise flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="min-w-0">
        {crumbs && <div className="mb-3">{crumbs}</div>}
        <h1 className="truncate text-[28px] leading-[1.1] md:text-[32px]">{title}</h1>
        {meta && <div className="mt-2 flex flex-wrap items-center gap-2 text-[13px] text-muted">{meta}</div>}
        {children}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

/** Small "why" callout used for agent rationales next to decisions. */
export function Callout({ label, children, className }: { label: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={cn('anim-rise relative max-w-3xl overflow-hidden rounded-xl border border-border bg-panel py-3 pr-4 pl-5 text-[13.5px] shadow-sm', className)}>
      <span aria-hidden className="brand-grad absolute top-0 bottom-0 left-0 w-[3px]" />
      <span className="font-[600]">{label} </span><span className="text-muted">{children}</span>
    </div>
  )
}

export function severityTone(s: string): 'neutral' | 'warn' | 'err' {
  return s === 'critical' ? 'err' : s === 'warn' ? 'warn' : 'neutral'
}
