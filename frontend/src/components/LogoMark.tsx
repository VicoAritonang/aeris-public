import { cn } from '@/lib/utils'

/** The AERIS logo (public/logo.png, transparent background). Decorative next to the wordmark. */
export function LogoMark({ className }: { className?: string }) {
  return <img src="/logo.png" alt="" aria-hidden draggable={false} className={cn('inline-block shrink-0 select-none object-contain dark:drop-shadow-[0_0_6px_rgb(18_168_240/0.45)]', className)} />
}

/** "AERIS" set wide in the display face, the way the logo's orbit sets its points apart. */
export function Wordmark({ className }: { className?: string }) {
  return <span className={cn('font-display font-[650] tracking-[0.24em] [font-stretch:125%]', className)}>AERIS</span>
}
