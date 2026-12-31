import { AlertTriangle, Ban, CircleDashed, CircleHelp, Clock3, FileText, Fingerprint, LoaderCircle, Minus } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Run } from '@/lib/api'
import { RESULTS, STATUSES, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'

type Tone = 'signal' | 'unsure' | 'clear' | 'info' | 'gap' | 'wait'

export function toneOf(run: Pick<Run, 'status' | 'interpretation'>): Tone {
  if (run.status === 'queued' || run.status === 'running') return 'wait'
  if (run.status !== 'completed') return 'gap'
  return ({ signals_found: 'signal', inconclusive: 'unsure', no_signals_found: 'clear', informational: 'info' } as const)[run.interpretation!]
}

const STYLES: Record<Tone, string> = {
  signal: 'bg-signal text-white', unsure: 'bg-unsure-tint text-unsure ring-1 ring-inset ring-unsure/35', clear: 'bg-panel text-ink ring-1 ring-inset ring-input',
  info: 'bg-sign-tint text-sign-deep', gap: 'hatch bg-panel text-ink ring-1 ring-inset ring-input', wait: 'bg-sunken text-soft ring-1 ring-inset ring-line',
}

export function MarkIcon({ run, className }: { run: Pick<Run, 'status' | 'interpretation'>; className?: string }) {
  const c = cn('size-3.5 shrink-0', className)
  if (run.status === 'running') return <LoaderCircle className={cn(c, 'animate-spin')} aria-hidden />
  if (run.status === 'queued') return <Clock3 className={c} aria-hidden />
  if (run.status === 'failed') return <AlertTriangle className={c} aria-hidden />
  if (run.status === 'cancelled') return <Ban className={c} aria-hidden />
  if (run.status !== 'completed') return <CircleDashed className={c} aria-hidden />
  if (run.interpretation === 'signals_found') return <Fingerprint className={c} aria-hidden />
  if (run.interpretation === 'inconclusive') return <CircleHelp className={c} aria-hidden />
  if (run.interpretation === 'informational') return <FileText className={c} aria-hidden />
  return <Minus className={c} aria-hidden />
}

export function ResultMark({ run, compact }: { run: Pick<Run, 'status' | 'interpretation' | 'progress'>; compact?: boolean }) {
  const { p } = useLang()
  const text = run.status === 'completed' ? p(RESULTS[run.interpretation!]) : p(STATUSES[run.status])
  return (
    <span className={cn('inline-flex shrink-0 items-center gap-1.5 rounded-md text-xs font-medium whitespace-nowrap', compact ? 'size-6 justify-center' : 'h-6 px-2', STYLES[toneOf(run)])}>
      <MarkIcon run={run} />
      {compact ? <span className="sr-only">{text}</span> : <span className={cn(toneOf(run) === 'gap' && 'rounded-sm bg-panel px-1')}>{text}{run.status === 'running' && run.progress > 0.02 ? ` ${Math.round(run.progress * 100)}%` : ''}</span>}
    </span>
  )
}

/** The address plate: names the exact file and place a statement comes from, and opens it. */
export function Plate({ file, place, onClick, active, tone = 'sign', title }: { file: string; place?: ReactNode; onClick?: () => void; active?: boolean; tone?: 'sign' | 'signal'; title?: string }) {
  const body = (
    <>
      <span className={cn('grid place-items-center px-1.5 font-semibold', tone === 'signal' ? 'bg-signal text-white' : 'bg-sign text-white')}>{file}</span>
      {place && <span className="grid min-w-0 place-items-center truncate px-1.5"><bdi>{place}</bdi></span>}
    </>
  )
  const style = cn('inline-flex h-6 max-w-full items-stretch overflow-hidden rounded-[5px] bg-panel text-xs text-ink ring-1 ring-inset align-middle', tone === 'signal' ? 'ring-signal/60' : 'ring-sign/50', active && 'ring-2')
  if (!onClick) return <span dir="ltr" className={style}>{body}</span>
  return <button type="button" dir="ltr" onClick={onClick} title={title} className={cn(style, 'transition-shadow duration-150 hover:ring-2 active:translate-y-px')}>{body}</button>
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="mx-auto max-w-md px-6 py-14 text-center"><p className="text-lg font-medium">{title}</p>{children && <div className="mt-2 text-sm text-soft">{children}</div>}</div>
}
