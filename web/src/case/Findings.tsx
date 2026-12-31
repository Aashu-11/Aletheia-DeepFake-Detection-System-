import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ChevronDown, RotateCw, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { MarkIcon, Plate, ResultMark, toneOf } from '@/components/marks'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { api, artifactUrl, type Case, type Decision, type Evidence, type Me, type Ref, type Run } from '@/lib/api'
import { CHECKS, DECISIONS, clock, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'
import { usePlayer } from './player'

export const placeOf = (r: Ref) => r.type === 'time_range' ? `${clock(r.start_s!)}–${clock(r.end_s!)}` : r.type === 'video_frame' ? clock(r.start_s!) : r.type === 'whole_file' ? '' : r.label

export function ReviewForm({ run, caseId, onDone }: { run: Run; caseId: string; onDone?: () => void }) {
  const { t, p } = useLang()
  const client = useQueryClient()
  const reasonOnly = run.status !== 'completed'
  const [decision, setDecision] = useState<Decision | null>(reasonOnly ? 'reason' : null)
  const [note, setNote] = useState('')
  const save = useMutation({
    mutationFn: () => api.post(`/runs/${run.id}/reviews`, { decision, note }),
    onSuccess: () => { toast.success(reasonOnly ? t('Reason saved', 'حُفظ السبب') : t('Decision saved', 'حُفظ القرار')); setNote(''); void client.invalidateQueries({ queryKey: ['case', caseId] }); onDone?.() },
    onError: (e) => toast.error(e.message),
  })
  return (
    <form className="grid gap-3 rounded-lg bg-sunken p-3" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
      {!reasonOnly && (
        <fieldset>
          <legend className="mb-2 text-sm font-medium">{t('Your decision', 'قرارك')}</legend>
          <div className="grid grid-cols-2 gap-1.5">
            {(['confirmed', 'rejected', 'inconclusive', 'needs_specialist'] as const).map((d) => (
              <label key={d} className={cn('flex min-h-9 cursor-pointer items-center rounded-md border border-input bg-panel px-2.5 py-1 text-sm has-focus-visible:ring-2 has-focus-visible:ring-ring', decision === d && 'border-sign bg-sign text-white')}>
                <input type="radio" name={`d-${run.id}`} className="sr-only" checked={decision === d} onChange={() => setDecision(d)} />{p(DECISIONS[d])}
              </label>
            ))}
          </div>
        </fieldset>
      )}
      <div className="grid gap-1.5">
        <Label htmlFor={`n-${run.id}`}>{reasonOnly ? t('Why it is fine to continue without this check', 'سبب المتابعة دون هذا الفحص') : t('What you saw or heard', 'ما رأيته أو سمعته')}</Label>
        <Textarea id={`n-${run.id}`} dir="auto" value={note} onChange={(e) => setNote(e.target.value)} rows={3} maxLength={5000} className="bg-panel" />
      </div>
      <Button type="submit" className="justify-self-start" disabled={!decision || note.trim().length < 5 || save.isPending}>{reasonOnly ? t('Save reason', 'حفظ السبب') : t('Save decision', 'حفظ القرار')}</Button>
    </form>
  )
}

function Details({ run }: { run: Run }) {
  const { t } = useLang()
  const c = run.result?.calibration, d = run.detector
  const rows: [string, string][] = []
  if (run.result?.scope) rows.push([t('Examined', 'ما فُحص'), run.result.scope])
  if (run.result?.data.stability) rows.push([t('Re-compression test', 'اختبار إعادة الضغط'), run.result.data.stability.stable ? t('Result stayed the same', 'بقيت النتيجة كما هي') : t('Result changed', 'تغيرت النتيجة')])
  if (c) rows.push([t('Decision points', 'نقاط القرار'), t(`Signals at ${c.signal_at} or above, none at ${c.clear_at} or below`, `مؤشرات عند ${c.signal_at} أو أعلى، ولا مؤشرات عند ${c.clear_at} أو أدنى`)])
  for (const m of d?.models ?? []) rows.push([t('Model', 'النموذج'), `${m.name}, ${m.version} (${m.licence})`])
  if (d?.hardware) rows.push([t('Ran on', 'نُفذ على'), d.hardware])
  return (
    <div className="grid gap-3 text-sm">
      {run.result?.score_meaning && <p className="text-soft">{run.result.score_meaning}</p>}
      <dl className="grid grid-cols-[8rem_1fr] gap-x-3 gap-y-1">{rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-soft">{k}</dt><dd className="min-w-0 break-words"><bdi>{v}</bdi></dd></div>)}</dl>
      {!!run.result?.limitations.length && <div><p className="font-medium">{t('Limits of this check', 'حدود هذا الفحص')}</p><ul className="mt-1 list-disc ps-5 text-soft">{run.result.limitations.map((l) => <li key={l}>{l}</li>)}</ul></div>}
    </div>
  )
}

export function Finding({ run, evidence, kase, me }: { run: Run; evidence: Evidence; kase: Case; me: Me }) {
  const { t, p, when } = useLang()
  const { target, open } = usePlayer()
  const client = useQueryClient()
  const box = useRef<HTMLLIElement>(null)
  const [expanded, setExpanded] = useState(run.needs !== null || run.interpretation === 'signals_found')
  const [details, setDetails] = useState(false)
  const [reviewing, setReviewing] = useState(false)
  const chosen = target?.runId === run.id
  useEffect(() => { if (chosen) { setExpanded(true); box.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }) } }, [chosen, target?.stamp])
  const refresh = () => client.invalidateQueries({ queryKey: ['case', kase.id] })
  const act = useMutation({ mutationFn: (what: 'again' | 'cancel') => what === 'again' ? api.post(`/evidence/${evidence.id}/runs`, { check: run.check }) : api.post(`/runs/${run.id}/cancel`), onSuccess: refresh, onError: (e) => toast.error(e.message) })
  const busy = run.status === 'queued' || run.status === 'running'
  const refs = run.result?.refs.filter((r) => r.type !== 'whole_file') ?? []
  const pictures = refs.filter((r) => r.artifact_id)
  const signalAt = run.result?.calibration?.signal_at ?? Infinity
  const plates = run.check === 'transcript' ? refs.filter((r) => r.type === 'text_span') : refs.filter((r) => !r.artifact_id || r.type === 'video_frame')
  const canReview = me.can.includes('review.write') && !busy && (run.needs || (run.status === 'completed' && run.interpretation !== 'informational'))

  return (
    <li ref={box} className="border-b border-line last:border-0">
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)} className="flex w-full items-center gap-2 px-4 py-3 text-start hover:bg-sunken focus-visible:outline-offset-[-2px]">
        <span className="min-w-0 flex-1 truncate font-medium">{p(CHECKS[run.check])}</span>
        {run.needs && <span className="text-xs font-medium text-signal">{run.needs === 'review' ? t('To review', 'بانتظار المراجعة') : t('Needs a reason', 'يلزم ذكر السبب')}</span>}
        <ResultMark run={run} />
        <ChevronDown className={cn('size-4 shrink-0 text-soft transition-transform duration-200', expanded && 'rotate-180')} aria-hidden />
      </button>
      {expanded && (
        <div className="grid gap-3 px-4 pb-4">
          <p dir="auto" className="text-sm">{run.error ?? run.summary}{busy && t('This check has not finished yet.', 'لم ينته هذا الفحص بعد.')}</p>
          {run.result?.warnings.map((w) => <p key={w} className="rounded-md bg-unsure-tint px-2.5 py-1.5 text-sm text-unsure">{w}</p>)}
          {pictures.length > 0 && (
            <ul className="flex flex-wrap gap-2">
              {pictures.slice(0, 9).map((r) => (
                <li key={r.id}><button type="button" onClick={() => open(evidence.id, run.id, r)} className="group grid gap-1 text-start">
                  <span className="relative block size-20 overflow-hidden rounded-md">
                    <img src={artifactUrl(r.artifact_id!)} alt={r.label} loading="lazy" className="size-full object-cover" />
                    {r.heatmap_id && <img src={artifactUrl(r.heatmap_id)} alt="" loading="lazy" className="absolute inset-0 size-full object-cover opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-visible:opacity-100" />}
                  </span>
                  <span className={cn('text-xs', (r.score ?? 0) >= signalAt ? 'font-medium text-signal' : 'text-soft')}>{r.type === 'video_frame' ? <bdi>{clock(r.start_s!)}</bdi> : t(`Face ${r.face}`, `الوجه ${r.face}`)}</span>
                </button></li>
              ))}
            </ul>
          )}
          {pictures.some((r) => r.heatmap_id) && <p className="text-xs text-soft">{t('Hover over a face to see which areas moved the score. This shows what the model reacted to, not where an edit is.', 'مرر المؤشر فوق الوجه لرؤية المناطق التي أثرت في الدرجة. يوضح ذلك ما تفاعل معه النموذج وليس مكان التعديل.')}</p>}
          {plates.length > 0 && <div className="flex flex-wrap gap-1.5">{plates.slice(0, 14).map((r) => <Plate key={r.id} file={evidence.label} place={placeOf(r)} title={r.label} tone={(r.score ?? -Infinity) >= signalAt ? 'signal' : 'sign'} active={chosen && target?.ref?.id === r.id} onClick={() => open(evidence.id, run.id, r)} />)}</div>}
          {run.reviews.map((r) => (
            <div key={r.id} className="rounded-lg bg-settled-tint px-3 py-2 text-sm">
              <p className="font-medium text-settled">{p(DECISIONS[r.decision])}</p>
              <p dir="auto" className="whitespace-pre-wrap">{r.note}</p>
              <p className="mt-1 text-xs text-soft">{r.author}, {when(r.at)}</p>
            </div>
          ))}
          {canReview && (run.needs || reviewing) && <ReviewForm run={run} caseId={kase.id} onDone={() => setReviewing(false)} />}
          {details && <Details run={run} />}
          <div className="flex flex-wrap gap-1">
            {canReview && !run.needs && !reviewing && <Button variant="outline" size="sm" onClick={() => setReviewing(true)}>{run.reviews.length ? t('Add another decision', 'إضافة قرار آخر') : t('Record a decision', 'تسجيل قرار')}</Button>}
            {run.result && <Button variant="ghost" size="sm" aria-expanded={details} onClick={() => setDetails(!details)}>{details ? t('Hide method', 'إخفاء الطريقة') : t('Method and limits', 'الطريقة والحدود')}</Button>}
            {me.can.includes('check.run') && (busy ? <Button variant="ghost" size="sm" disabled={act.isPending} onClick={() => act.mutate('cancel')}><X />{t('Cancel', 'إلغاء')}</Button> : <Button variant="ghost" size="sm" disabled={act.isPending} onClick={() => act.mutate('again')}><RotateCw />{t('Run again', 'إعادة الفحص')}</Button>)}
          </div>
        </div>
      )}
    </li>
  )
}

export function FileRow({ evidence, active, onOpen }: { evidence: Evidence; active: boolean; onOpen: () => void }) {
  const { p } = useLang()
  return (
    <button type="button" aria-current={active} onClick={onOpen} className={cn('grid w-full gap-2 border-b border-line px-3 py-3 text-start focus-visible:outline-offset-[-2px]', active ? 'bg-sign-tint' : 'hover:bg-sunken')}>
      <span className="flex min-w-0 items-center gap-2"><Plate file={evidence.label} /><span className="min-w-0 flex-1 truncate text-sm font-medium" title={evidence.name}><bdi>{evidence.name}</bdi></span></span>
      <span className="flex gap-1">{evidence.runs.map((r) => <span key={r.id} title={p(CHECKS[r.check])} className={cn('relative', r.needs && 'after:absolute after:-top-0.5 after:-right-0.5 after:size-2 after:rounded-full after:bg-signal after:ring-2 after:ring-panel')}><span className="sr-only">{p(CHECKS[r.check])}: </span><ResultMark run={r} compact /></span>)}</span>
    </button>
  )
}

export { MarkIcon, toneOf }
