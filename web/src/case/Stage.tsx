import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react'
import { Button } from '@/components/ui/button'
import { artifactUrl, fileUrl, type Entity, type Evidence, type Ref } from '@/lib/api'
import { clock, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'
import { usePlayer } from './player'
import { Timeline } from './Timeline'

const data = (e: Evidence, check: string) => e.runs.find((r) => r.check === check && r.status === 'completed')?.result?.data

function Boxes({ size, boxes }: { size: [number, number]; boxes: { box: number[]; label: string; tone: 'signal' | 'plain'; active?: boolean }[] }) {
  return (
    <svg viewBox={`0 0 ${size[0]} ${size[1]}`} className="pointer-events-none absolute inset-0 size-full">
      {boxes.map((b, i) => {
        const colour = b.tone === 'signal' ? '#ff5fd2' : '#ffffff', unit = Math.max(size[0], size[1]) / 100
        return (
          <g key={i}>
            <rect x={b.box[0]} y={b.box[1]} width={b.box[2] - b.box[0]} height={b.box[3] - b.box[1]} fill={b.active ? `${colour}33` : 'none'} stroke="#10262b" strokeWidth={unit * 0.7} />
            <rect x={b.box[0]} y={b.box[1]} width={b.box[2] - b.box[0]} height={b.box[3] - b.box[1]} fill="none" stroke={colour} strokeWidth={unit * 0.35} />
            {b.label && <text x={b.box[0]} y={Math.max(unit * 2.6, b.box[1] - unit * 0.9)} fontSize={unit * 2.4} fontWeight={600} fill={colour} stroke="#10262b" strokeWidth={unit * 0.5} paintOrder="stroke">{b.label}</text>}
          </g>
        )
      })}
    </svg>
  )
}

function Marked({ text, entities, active, onPick, base = 0 }: { text: string; entities: Entity[]; active?: string; onPick: (ref: string) => void; base?: number }) {
  const parts: React.ReactNode[] = []
  let cursor = 0
  for (const e of [...entities].sort((a, b) => a.start - b.start)) {
    const start = e.start - base, end = e.end - base
    if (start < cursor || end > text.length || start < 0) continue
    parts.push(text.slice(cursor, start))
    parts.push(
      <button key={e.ref} type="button" id={`span-${e.ref}`} onClick={() => onPick(e.ref)} className={cn('rounded-sm px-0.5 text-start underline decoration-2', e.type === 'pressure' ? 'decoration-unsure' : 'decoration-sign', active === e.ref ? 'bg-sign text-white' : 'bg-sign-tint/70 hover:bg-sign-tint')}>{text.slice(start, end)}</button>)
    cursor = end
  }
  parts.push(text.slice(cursor))
  return <>{parts}</>
}

export function Stage({ evidence }: { evidence: Evidence }) {
  const { t } = useLang()
  const { media, time, setTime, target, seek, open } = usePlayer()
  const [playing, setPlaying] = useState(false)
  const [length, setLength] = useState(0)
  const [size, setSize] = useState<[number, number] | null>(null)
  const [broken, setBroken] = useState(false)
  const text = useRef<HTMLDivElement>(null)
  const focus: Ref | undefined = target?.evidenceId === evidence.id ? target.ref : undefined
  const targetRun = evidence.runs.find((r) => r.id === target?.runId)
  const face = evidence.runs.find((r) => r.check === 'face' && r.status === 'completed')
  const faceAt = face?.result?.calibration?.signal_at ?? Infinity
  const meta = data(evidence, 'metadata')?.technical
  const duration = length || Number(meta?.duration_s) || data(evidence, 'voice')?.duration_s || 0
  const fps = Number(meta?.video_fps) || 25

  useEffect(() => { setPlaying(false); setLength(0); setSize(null); setBroken(false) }, [evidence.id])
  useEffect(() => {
    if (focus?.start_s !== undefined) { media.current?.pause(); seek(focus.start_s + (focus.type === 'video_frame' ? 0.001 : 0)) }
    if (focus?.type === 'text_span') text.current?.querySelector(`#span-${CSS.escape(focus.id)}`)?.scrollIntoView({ block: 'center' })
  }, [target?.stamp]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!playing) return
    let frame = 0
    const tick = () => { if (media.current) setTime(media.current.currentTime); frame = requestAnimationFrame(tick) }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, media, setTime])

  const toggle = () => { const m = media.current; if (m) void (m.paused ? m.play().catch(() => setBroken(true)) : m.pause()) }
  const events = {
    onPlay: () => setPlaying(true), onPause: () => setPlaying(false), onEnded: () => setPlaying(false), onError: () => setBroken(true),
    onLoadedMetadata: (e: SyntheticEvent<HTMLMediaElement>) => {
      const m = e.currentTarget
      if (Number.isFinite(m.duration)) setLength(m.duration)
      if (m instanceof HTMLVideoElement) setSize([m.videoWidth, m.videoHeight])
      if (time) m.currentTime = time
    },
  }
  const live = useMemo(() => (face?.result?.data.people ?? []).flatMap((person) => {
    const near = (person.timeline ?? []).reduce<{ d: number; s: { t: number; score: number | null; box: number[] } | null }>((best, s) => { const d = Math.abs(s.t - time); return d < best.d ? { d, s } : best }, { d: 0.3, s: null }).s
    return near ? [{ box: near.box, label: t(`Face ${person.face}`, `الوجه ${person.face}`), tone: (near.score ?? -Infinity) >= faceAt ? 'signal' as const : 'plain' as const }] : []
  }), [face, time, faceAt, t])
  const pick = (check: string) => (ref: string) => { const run = evidence.runs.find((r) => r.check === check); if (run) open(evidence.id, run.id, run.result?.refs.find((r) => r.id === ref)) }
  const speech = data(evidence, 'transcript')

  if (evidence.kind === 'text') {
    const message = data(evidence, 'text')
    return <div ref={text} dir={message?.direction} className="max-w-[72ch] rounded-lg border bg-panel p-6 text-lg leading-loose whitespace-pre-wrap">{message ? <Marked text={message.text!} entities={message.entities!} active={focus?.id} onPick={pick('text')} /> : <span className="text-soft">{t('Reading the message…', 'جارٍ قراءة الرسالة…')}</span>}</div>
  }

  if (evidence.kind === 'image') {
    const ocr = data(evidence, 'ocr')
    const boxes = targetRun?.check === 'ocr' && focus?.box ? [{ box: focus.box, label: '', tone: 'plain' as const, active: true }]
      : (face?.result?.refs ?? []).filter((r) => r.box).map((r) => ({ box: r.box!, label: t(`Face ${r.face}`, `الوجه ${r.face}`), tone: (r.score ?? 0) >= faceAt ? 'signal' as const : 'plain' as const, active: focus?.id === r.id }))
    return (
      <div className="grid gap-4">
        <div className="grid place-items-center rounded-lg bg-sign-deep p-3">
          {broken ? <p className="p-10 text-sm text-white">{t('This browser cannot show this image format. The checks still ran on the original.', 'لا يستطيع المتصفح عرض هذه الصيغة. نُفذت الفحوصات على الملف الأصلي.')}</p> : (
            <div className="relative"><img src={fileUrl(evidence)} alt={evidence.name} onError={() => setBroken(true)} onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} className="max-h-[56vh] max-w-full" />{size && <Boxes size={size} boxes={boxes} />}</div>
          )}
        </div>
        {ocr?.text && <section><h3 className="mb-2 text-sm font-semibold">{t('Text read from the image', 'النص المقروء من الصورة')}</h3><div ref={text} dir={ocr.direction} className="max-h-64 overflow-auto rounded-lg border bg-panel p-4 leading-loose whitespace-pre-wrap" data-lenis-prevent><Marked text={ocr.text} entities={ocr.entities!} active={targetRun?.check === 'ocr' ? focus?.id : undefined} onPick={pick('ocr')} /></div></section>}
      </div>
    )
  }

  return (
    <div className="grid gap-3">
      {evidence.kind === 'video' ? (
        <div className="grid place-items-center rounded-lg bg-sign-deep p-3">
          <div className="relative"><video ref={media as React.RefObject<HTMLVideoElement>} key={evidence.id} src={fileUrl(evidence)} playsInline preload="auto" onClick={toggle} className="max-h-[46vh] max-w-full" {...events} />{size && <Boxes size={size} boxes={live} />}</div>
        </div>
      ) : (
        <>
          <audio ref={media as React.RefObject<HTMLAudioElement>} key={evidence.id} src={fileUrl(evidence)} preload="auto" {...events} />
          {data(evidence, 'voice')?.spectrogram_id && <img src={artifactUrl(data(evidence, 'voice')!.spectrogram_id!)} alt={t('Spectrogram: frequency from low to high, over time', 'المخطط الطيفي: التردد من الأدنى إلى الأعلى عبر الزمن')} className="h-40 w-full rounded-lg object-fill" />}
        </>
      )}
      {broken && <p className="rounded-md border bg-unsure-tint px-3 py-2 text-sm text-unsure">{t('This browser cannot play this format. The checks still ran on the original. Download it to play it in another app.', 'لا يستطيع المتصفح تشغيل هذه الصيغة. نُفذت الفحوصات على الأصل. نزّل الملف لتشغيله في تطبيق آخر.')}</p>}
      <div className="flex flex-wrap items-center gap-2">
        <Button onClick={toggle} disabled={broken} className="w-24">{playing ? <Pause /> : <Play />}{playing ? t('Pause', 'إيقاف') : t('Play', 'تشغيل')}</Button>
        {evidence.kind === 'video' && (
          <div dir="ltr" className="flex gap-1">
            <Button variant="outline" size="icon" aria-label={t('Previous frame', 'الإطار السابق')} onClick={() => { media.current?.pause(); seek(Math.max(0, time - 1 / fps)) }}><ChevronLeft /></Button>
            <Button variant="outline" size="icon" aria-label={t('Next frame', 'الإطار التالي')} onClick={() => { media.current?.pause(); seek(Math.min(duration, time + 1 / fps)) }}><ChevronRight /></Button>
          </div>
        )}
        <span dir="ltr" className="px-1 text-sm">{clock(time)} <span className="text-soft">/ {clock(duration)}</span></span>
      </div>
      {duration > 0 && <Timeline evidence={evidence} duration={duration} />}
      {speech?.segments && (
        <section>
          <h3 className="mt-2 mb-2 text-sm font-semibold">{t('What was said', 'ما قيل في التسجيل')}</h3>
          <div ref={text} data-lenis-prevent className="max-h-72 divide-y divide-line overflow-auto rounded-lg border bg-panel">
            {speech.segments.map((s) => (
              <div key={s.start_s} className={cn('grid grid-cols-[4.5rem_1fr] gap-2 px-3 py-2', time >= s.start_s && time < s.end_s && 'bg-sunken')}>
                <button type="button" dir="ltr" onClick={() => seek(s.start_s)} className="h-6 text-start text-xs text-sign underline">{clock(s.start_s)}</button>
                <p dir="auto" className={cn(s.unsure && 'text-soft')}><Marked text={s.text} base={s.char_start} entities={speech.entities!.filter((e) => e.start >= s.char_start && e.end <= s.char_end)} active={targetRun?.check === 'transcript' ? focus?.id : undefined} onPick={pick('transcript')} />{s.unsure && <span className="ms-2 text-xs">{t('(hard to hear)', '(غير واضح)')}</span>}</p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}
