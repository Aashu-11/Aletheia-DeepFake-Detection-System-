import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import { useMemo, useRef, type KeyboardEvent, type PointerEvent } from 'react'
import type { Evidence, Run } from '@/lib/api'
import { clock, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'
import { usePlayer } from './player'

gsap.registerPlugin(useGSAP)

const done = (e: Evidence, check: string): Run | undefined => e.runs.find((r) => r.check === check && r.status === 'completed' && r.result)
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches

export function Timeline({ evidence, duration }: { evidence: Evidence; duration: number }) {
  const { t } = useLang()
  const { time, seek } = usePlayer()
  const root = useRef<HTMLDivElement>(null)
  const voice = done(evidence, 'voice'), face = done(evidence, 'face'), speech = done(evidence, 'transcript')
  const x = (s: number) => (Math.min(Math.max(s, 0), duration) / duration) * 100

  useGSAP(() => {
    if (reduced()) return
    gsap.from('[data-develop]', { autoAlpha: 0, filter: 'blur(6px) saturate(0.2)', scaleX: 0.6, duration: 0.9, ease: 'expo.out', stagger: 0.09 })
  }, { scope: root, dependencies: [evidence.id, voice?.id, face?.id] })

  const step = duration > 300 ? 60 : duration > 120 ? 30 : duration > 40 ? 10 : duration > 15 ? 5 : duration > 6 ? 2 : 1
  const ticks = useMemo(() => Array.from({ length: Math.floor(duration / step) + 1 }, (_, i) => i * step), [duration, step])
  const wave = useMemo(() => {
    const peaks = voice?.result?.data.peaks ?? []
    if (!peaks.length) return ''
    const top = Math.max(...peaks, 0.05)
    const line = (sign: number) => peaks.map((v, i) => `${(i / (peaks.length - 1)) * 1000},${20 + sign * Math.max(0.4, (v / top) * 18)}`)
    return `M${line(-1).join('L')}L${line(1).reverse().join('L')}Z`
  }, [voice])

  const at = (e: PointerEvent<HTMLElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    seek(Math.min(duration, Math.max(0, ((e.clientX - box.left) / box.width) * duration)))
  }
  const keys = (e: KeyboardEvent) => {
    const moves: Record<string, number> = { ArrowLeft: -0.1, ArrowRight: 0.1, PageDown: -5, PageUp: 5 }
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? duration : e.key in moves ? time + moves[e.key] * (e.shiftKey ? 10 : 1) : null
    if (next === null) return
    e.preventDefault()
    seek(Math.min(duration, Math.max(0, next)))
  }

  const lane = 'relative h-9 border-b border-line last:border-0'
  const name = 'flex h-9 items-center truncate border-b border-line px-3 text-xs text-soft last:border-0'
  const windows = voice?.result?.data.windows ?? []
  const signalAt = voice?.result?.calibration?.signal_at ?? 0
  const scores = windows.map((w) => w.score)
  const low = Math.min(...scores, signalAt) - 0.5, high = Math.max(...scores, signalAt) + 0.5
  const y = (s: number) => 34 - ((s - low) / (high - low)) * 32
  const people = face?.result?.data.people ?? []
  const faceAt = face?.result?.calibration?.signal_at ?? 0
  const half = 0.5 / (face?.result ? (((face.result.data as { sample_rate?: number }).sample_rate) ?? 4) : 4)
  if (!voice && !face && !speech) return null

  return (
    <div ref={root} dir="ltr" className="grid grid-cols-[7.5rem_1fr] overflow-hidden rounded-lg border bg-panel">
      <div className="border-e border-line bg-sunken" dir={document.documentElement.dir}>
        <div className="flex h-6 items-center px-3 text-xs text-soft">{t('Time', 'الوقت')}</div>
        {voice && <><div className={name}>{t('Sound', 'الصوت')}</div><div className={name}>{t('Voice score', 'درجة الصوت')}</div></>}
        {people.map((p) => <div key={p.face} className={name}>{t(`Face ${p.face}`, `الوجه ${p.face}`)}</div>)}
        {speech && <div className={name}>{t('Speech', 'الكلام')}</div>}
      </div>
      <div className="relative min-w-0 cursor-crosshair touch-none select-none focus-visible:outline-offset-[-2px]" role="slider" tabIndex={0} aria-label={t('Position in the recording', 'الموضع في التسجيل')}
        aria-valuemin={0} aria-valuemax={Math.round(duration * 10) / 10} aria-valuenow={Math.round(time * 10) / 10} aria-valuetext={clock(time)} onKeyDown={keys}
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); at(e) }} onPointerMove={(e) => e.buttons === 1 && at(e)}>
        <div className="relative h-6 bg-sunken">
          {ticks.map((s) => <span key={s} className={cn('absolute top-0 h-full border-s border-line ps-1 text-[0.6875rem] leading-6 text-soft', x(s) > 94 && 'hidden')} style={{ left: `${x(s)}%` }}>{clock(s).replace('.0', '')}</span>)}
        </div>
        {voice && (
          <>
            <div className={lane}>
              {voice.result!.refs.filter((r) => r.type === 'time_range').map((r) => <span key={r.id} data-develop className="absolute inset-y-0 bg-signal/25" style={{ left: `${x(r.start_s!)}%`, width: `${x(r.end_s!) - x(r.start_s!)}%` }} />)}
              <svg viewBox="0 0 1000 40" preserveAspectRatio="none" className="absolute inset-0 size-full"><path d={wave} fill="var(--sign)" /></svg>
            </div>
            <div className={lane}>
              <svg viewBox={`0 0 ${duration} 36`} preserveAspectRatio="none" className="absolute inset-0 size-full">
                <line x1={0} x2={duration} y1={y(signalAt)} y2={y(signalAt)} stroke="var(--signal)" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
                <polyline fill="none" stroke="var(--ink)" strokeWidth={1.75} vectorEffect="non-scaling-stroke" strokeLinejoin="round"
                  points={(windows.length > 1 ? windows.map((w) => [(w.start_s + w.end_s) / 2, w.score]) : windows.flatMap((w) => [[w.start_s, w.score], [w.end_s, w.score]])).map(([a, b]) => `${a},${y(b)}`).join(' ')} />
              </svg>
            </div>
          </>
        )}
        {people.map((p) => (
          <div key={p.face} className={lane}>
            {(p.timeline ?? []).map((s) => (
              <span key={s.frame} data-develop={s.score !== null && s.score >= faceAt ? '' : undefined} title={`${clock(s.t)}: ${s.score ?? t('not examined', 'لم يُفحص')}`} className={cn('absolute rounded-[1px]', s.score === null ? 'hatch inset-y-3 ring-1 ring-inset ring-input' : s.score >= faceAt ? 'inset-y-1.5 bg-signal' : 'inset-y-3 bg-sign/45')}
                style={{ left: `${x(s.t - half * 0.8)}%`, width: `max(2px, ${x(half * 1.6)}%)` }} />
            ))}
          </div>
        ))}
        {speech && (
          <div className={lane}>
            {(speech.result!.data.segments ?? []).map((s) => (
              <span key={s.start_s} dir="auto" title={s.text} className="absolute inset-y-1.5 overflow-hidden rounded-sm bg-sign-tint px-1.5 text-xs leading-6 text-ellipsis whitespace-nowrap text-sign-deep ring-1 ring-panel" style={{ left: `${x(s.start_s)}%`, width: `${x(s.end_s) - x(s.start_s)}%` }}>{s.text}</span>
            ))}
          </div>
        )}
        <span className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-ink" style={{ left: `${x(time)}%` }}><span className="absolute top-0 left-1/2 size-2.5 -translate-x-1/2 rounded-b-full bg-ink" /></span>
      </div>
    </div>
  )
}
