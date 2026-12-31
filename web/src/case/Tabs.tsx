import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, Equal, GitCompareArrows, ShieldCheck } from 'lucide-react'
import { Fragment, useState } from 'react'
import { toast } from 'sonner'
import { Empty, Plate } from '@/components/marks'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { api, type AuditEntry, type Case, type Me, type Report } from '@/lib/api'
import { CHECKS, OUTCOMES, ROLES, bytes, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'
import { placeOf } from './Findings'
import { locate, usePlayer } from './player'

export function Across({ kase, onOpen }: { kase: Case; onOpen: () => void }) {
  const { t } = useLang()
  const { open } = usePlayer()
  if (!kase.facts.length) return <Empty title={t('No shared details yet', 'لا توجد تفاصيل مشتركة بعد')}>{t('Amounts, accounts, phone numbers and links that appear in more than one file are listed here once the files have been read.', 'تظهر هنا المبالغ والحسابات وأرقام الهواتف والروابط التي ترد في أكثر من ملف بعد قراءة الملفات.')}</Empty>
  return (
    <div className="mx-auto max-w-4xl px-4 py-8">
      <h2 className="text-xl font-semibold">{t('What the files share, and where they differ', 'ما تتفق فيه الملفات وما تختلف')}</h2>
      <p className="mt-1 max-w-[70ch] text-soft">{t('These are details to check. A match or a difference does not show that anything is fake.', 'هذه تفاصيل للتحقق منها. التطابق أو الاختلاف لا يدل على التزييف.')}</p>
      <ul className="mt-6 divide-y divide-line rounded-xl border bg-panel">
        {kase.facts.map((f, i) => (
          <li key={i} className="grid grid-cols-[auto_1fr] gap-3 px-4 py-4">
            {f.type === 'match' ? <Equal className="mt-1 size-4 text-sign" aria-label={t('Match', 'تطابق')} /> : <GitCompareArrows className="mt-1 size-4 text-unsure" aria-label={t('Difference', 'اختلاف')} />}
            <div className="grid gap-2">
              <div><p className="font-medium" dir="auto">{f.title}</p><p className="text-sm text-soft" dir="auto">{f.detail}</p></div>
              <div className="flex flex-wrap gap-1.5">{f.citations.map((c) => { const at = locate(kase, c.run, c.ref); return <Plate key={c.evidence + c.ref} file={c.evidence} place={c.text} onClick={at ? () => { open(at.evidence.id, at.run.id, at.ref); onOpen() } : undefined} title={at?.ref ? placeOf(at.ref) : undefined} /> })}</div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function ReportTab({ kase, me, onOpenRun }: { kase: Case; me: Me; onOpenRun: (runId: string) => void }) {
  const { t, p, when, lang } = useLang()
  const client = useQueryClient()
  const [language, setLanguage] = useState<'en' | 'ar'>(lang)
  const [outcome, setOutcome] = useState(kase.outcome ?? '')
  const [note, setNote] = useState(kase.outcome_note)
  const refresh = () => client.invalidateQueries({ queryKey: ['case', kase.id] })
  const fail = (e: Error) => toast.error(e.message)
  const opinion = useMutation({ mutationFn: () => api.put(`/cases/${kase.id}/outcome`, { outcome, note }), onSuccess: () => { toast.success(t('Opinion saved', 'حُفظ الرأي')); void refresh() }, onError: fail })
  const draft = useMutation({ mutationFn: () => api.post<Report>(`/cases/${kase.id}/reports`, { language }), onSuccess: () => { toast.success(t('Draft ready', 'المسودة جاهزة')); void refresh() }, onError: fail })
  const release = useMutation({ mutationFn: (id: string) => api.post(`/reports/${id}/release`), onSuccess: () => { toast.success(t('Report released', 'اعتُمد التقرير')); void refresh() }, onError: fail })
  const newest = kase.reports[0]
  const canDecide = me.can.includes('case.outcome')

  return (
    <div className="mx-auto grid max-w-5xl gap-8 px-4 py-8 lg:grid-cols-[1fr_20rem]">
      <div className="grid content-start gap-8">
        <section>
          <h2 className="text-xl font-semibold">{t('Overall opinion', 'الرأي العام')}</h2>
          <p className="mt-1 max-w-[70ch] text-soft">{t('Written by a supervisor. The software never fills this in.', 'يكتبه المشرف. لا يملأ البرنامج هذا الحقل أبداً.')}</p>
          {canDecide ? (
            <form className="mt-4 grid gap-3" onSubmit={(e) => { e.preventDefault(); opinion.mutate() }}>
              <div className="grid gap-1.5"><Label htmlFor="outcome">{t('Outcome', 'الخلاصة')}</Label>
                <Select value={outcome} onValueChange={setOutcome}><SelectTrigger id="outcome" className="w-full bg-panel sm:w-96"><SelectValue placeholder={t('Choose an outcome', 'اختر الخلاصة')} /></SelectTrigger><SelectContent>{Object.entries(OUTCOMES).map(([k, v]) => <SelectItem key={k} value={k}>{p(v)}</SelectItem>)}</SelectContent></Select></div>
              <div className="grid gap-1.5"><Label htmlFor="opinion">{t('Reasons', 'الأسباب')}</Label><Textarea id="opinion" dir="auto" rows={5} className="bg-panel" value={note} maxLength={5000} onChange={(e) => setNote(e.target.value)} /></div>
              <Button type="submit" className="justify-self-start" disabled={!outcome || note.trim().length < 10 || opinion.isPending}>{t('Save opinion', 'حفظ الرأي')}</Button>
            </form>
          ) : kase.outcome ? <div className="mt-4 rounded-lg border bg-panel p-4"><p className="font-medium">{p(OUTCOMES[kase.outcome])}</p><p dir="auto" className="whitespace-pre-wrap">{kase.outcome_note}</p></div> : <p className="mt-4 text-sm">{t('Not recorded yet.', 'لم يُسجل بعد.')}</p>}
        </section>
        <section>
          <div className="flex flex-wrap items-end justify-between gap-3">
            <h2 className="text-xl font-semibold">{t('Reports', 'التقارير')}</h2>
            <div className="flex gap-2">
              <Select value={language} onValueChange={(v) => setLanguage(v as 'en' | 'ar')}><SelectTrigger className="w-32 bg-panel" aria-label={t('Report language', 'لغة التقرير')}><SelectValue /></SelectTrigger><SelectContent><SelectItem value="en">English</SelectItem><SelectItem value="ar">العربية</SelectItem></SelectContent></Select>
              <Button onClick={() => draft.mutate()} disabled={draft.isPending || !kase.evidence.length}>{draft.isPending ? t('Preparing…', 'جارٍ الإعداد…') : t('Prepare draft', 'إعداد مسودة')}</Button>
            </div>
          </div>
          {kase.reports.length ? (
            <ul className="mt-4 divide-y divide-line rounded-xl border bg-panel">
              {kase.reports.map((r) => (
                <li key={r.id} className="grid gap-2 px-4 py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium">{t(`Version ${r.version}`, `الإصدار ${r.version}`)}</span>
                    <span className={cn('rounded-md px-2 text-xs leading-6', r.status === 'released' ? 'bg-settled-tint font-medium text-settled' : 'bg-sunken text-soft')}>{{ draft: t('Draft', 'مسودة'), released: t('Released', 'معتمد'), superseded: t('Replaced', 'استُبدل') }[r.status]}</span>
                    <span className="flex-1 text-sm text-soft">{r.released_by ? t(`Released by ${r.released_by}, ${when(r.released_at)}`, `اعتمده ${r.released_by}، ${when(r.released_at)}`) : t(`Prepared by ${r.prepared_by}, ${when(r.created_at)}`, `أعده ${r.prepared_by}، ${when(r.created_at)}`)}</span>
                    {me.can.includes('report.release') && r.status === 'draft' && r.id === newest.id && <Button size="sm" disabled={release.isPending || kase.blockers.length > 0 || !kase.outcome} onClick={() => release.mutate(r.id)}><ShieldCheck />{t('Release', 'اعتماد')}</Button>}
                    <Button asChild size="sm" variant="outline"><a href={`/api/reports/${r.id}/file`} target="_blank" rel="noreferrer"><Download />{t('Open PDF', 'فتح PDF')}</a></Button>
                  </div>
                  <p dir="ltr" className="truncate font-mono text-xs text-soft" title={r.sha256}>SHA-256 {r.sha256}</p>
                </li>
              ))}
            </ul>
          ) : <p className="mt-4 text-sm text-soft">{t('No drafts yet. A draft can be prepared at any time and is marked as preliminary.', 'لا توجد مسودات بعد. يمكن إعداد مسودة في أي وقت وتُوسم بأنها أولية.')}</p>}
        </section>
      </div>
      <aside className="content-start rounded-xl border bg-panel p-4 lg:self-start">
        <h3 className="font-semibold">{t('Before release', 'قبل الاعتماد')}</h3>
        {kase.blockers.length || !kase.outcome ? (
          <ul className="mt-3 grid gap-2 text-sm">
            {kase.blockers.map((b, i) => <li key={i}>{b.run_id ? <button type="button" onClick={() => onOpenRun(b.run_id!)} className="text-start underline decoration-input hover:decoration-sign">{b.text}</button> : b.text}</li>)}
            {!kase.outcome && <li>{t('A supervisor must record the overall opinion.', 'يجب أن يسجل المشرف الرأي العام.')}</li>}
          </ul>
        ) : <p className="mt-2 text-sm text-settled">{t('Everything is reviewed. A supervisor who did not prepare the draft can release it.', 'اكتملت المراجعة. يمكن لمشرف لم يُعد المسودة أن يعتمدها.')}</p>}
      </aside>
    </div>
  )
}

const ACTIONS: Record<string, [string, string]> = {
  'case.created': ['Opened the case', 'فتح القضية'], 'case.member_added': ['Added a team member', 'أضاف عضواً'], 'case.outcome': ['Recorded the overall opinion', 'سجل الرأي العام'], 'evidence.received': ['Added a file', 'أضاف ملفاً'],
  'evidence.rejected': ['Tried to add a file that was refused', 'حاول إضافة ملف رُفض'], 'evidence.downloaded': ['Downloaded an original', 'نزّل ملفاً أصلياً'], 'evidence.verified': ['Compared a file with its fingerprint', 'قارن ملفاً ببصمته'],
  'run.finished': ['Check finished', 'انتهى فحص'], 'run.failed': ['Check failed', 'فشل فحص'], 'run.requested': ['Asked for a check to run again', 'طلب إعادة فحص'], 'run.cancelled': ['Cancelled a check', 'ألغى فحصاً'], 'run.requeued': ['Check restarted after a worker stopped', 'أُعيد تشغيل فحص بعد توقف'],
  'review.recorded': ['Recorded a decision', 'سجل قراراً'], 'assistant.asked': ['Asked the assistant', 'سأل المساعد'], 'report.drafted': ['Prepared a draft report', 'أعد مسودة تقرير'], 'report.released': ['Released the report', 'اعتمد التقرير'], 'report.opened': ['Opened a report', 'فتح تقريراً'],
}

export function Activity({ kase, me }: { kase: Case; me: Me }) {
  const { t, p, when } = useLang()
  const client = useQueryClient()
  const log = useQuery({ queryKey: ['audit', kase.id, kase.updated_at], queryFn: () => api.get<AuditEntry[]>(`/cases/${kase.id}/audit`) })
  const people = useQuery({ queryKey: ['users'], queryFn: () => api.get<{ id: string; name: string; role: keyof typeof ROLES }[]>('/users'), enabled: me.can.includes('case.members') })
  const chain = useMutation({ mutationFn: () => api.get<{ ok: boolean; entries: number; broken_at: number | null }>('/audit/verify'), onError: (e) => toast.error(e.message) })
  const check = useMutation({ mutationFn: (id: string) => api.post<{ matches: boolean }>(`/evidence/${id}/verify`), onSuccess: (r) => { r.matches ? toast.success(t('The file matches its fingerprint', 'الملف مطابق لبصمته')) : toast.error(t('The file does not match its fingerprint. Do not use it.', 'الملف لا يطابق بصمته. لا تستخدمه.')); void log.refetch() }, onError: (e) => toast.error(e.message) })
  const add = useMutation({ mutationFn: (user_id: string) => api.post(`/cases/${kase.id}/members`, { user_id }), onSuccess: () => { void client.invalidateQueries({ queryKey: ['case', kase.id] }); void log.refetch() }, onError: (e) => toast.error(e.message) })
  const others = people.data?.filter((u) => !kase.members.some((m) => m.id === u.id)) ?? []
  return (
    <div className="mx-auto grid max-w-5xl gap-8 px-4 py-8 lg:grid-cols-[1fr_20rem]">
      <div className="grid content-start gap-8">
        <section>
          <h2 className="text-xl font-semibold">{t('Originals', 'الملفات الأصلية')}</h2>
          <ul className="mt-4 divide-y divide-line rounded-xl border bg-panel">
            {kase.evidence.map((e) => (
              <li key={e.id} className="grid gap-1 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2"><Plate file={e.label} /><span className="min-w-0 flex-1 truncate font-medium"><bdi>{e.name}</bdi></span><span className="text-sm text-soft"><bdi>{bytes(e.size)}</bdi></span><Button size="sm" variant="outline" disabled={check.isPending} onClick={() => check.mutate(e.id)}>{t('Compare with fingerprint', 'مقارنة بالبصمة')}</Button><Button asChild size="sm" variant="ghost"><a href={`/api/evidence/${e.id}/file?download=true`}>{t('Download', 'تنزيل')}</a></Button></div>
                <p dir="ltr" className="font-mono text-xs break-all text-soft">{e.sha256}</p>
                <p className="text-sm text-soft">{t(`Added by ${e.uploaded_by}, ${when(e.received_at)}`, `أضافه ${e.uploaded_by}، ${when(e.received_at)}`)}{e.received_from && t(`. Received from ${e.received_from}`, `. مستلم من ${e.received_from}`)}{e.extension_mismatch && t('. The file name ending does not match its content', '. امتداد الاسم لا يطابق المحتوى')}</p>
              </li>
            ))}
          </ul>
        </section>
        <section>
          <div className="flex flex-wrap items-center justify-between gap-2"><h2 className="text-xl font-semibold">{t('Record of actions', 'سجل الإجراءات')}</h2>
            {me.can.includes('audit.verify') && <Button variant="outline" size="sm" disabled={chain.isPending} onClick={() => chain.mutate()}>{t('Check the record', 'التحقق من السجل')}</Button>}</div>
          {chain.data && <p role="status" className={cn('mt-3 rounded-md px-3 py-2 text-sm', chain.data.ok ? 'bg-settled-tint text-settled' : 'bg-destructive text-white')}>{chain.data.ok ? t(`All ${chain.data.entries} entries are intact and in order.`, `جميع الإدخالات (${chain.data.entries}) سليمة ومرتبة.`) : t(`The record was changed at entry ${chain.data.broken_at}.`, `تغيّر السجل عند الإدخال ${chain.data.broken_at}.`)}</p>}
          {log.isLoading ? <Skeleton className="mt-4 h-40" /> : (
            <ol className="mt-4 divide-y divide-line rounded-xl border bg-panel text-sm">
              {log.data?.map((a) => <li key={a.seq} className="grid grid-cols-[1fr_auto] gap-x-4 px-4 py-2"><span><span className="font-medium"><bdi>{a.actor}</bdi></span> <span>{ACTIONS[a.action] ? p(ACTIONS[a.action]) : a.action}</span>{(a.check || a.file || typeof a.detail.name === 'string') && <span className="text-soft">: {[a.file, a.check ? p(CHECKS[a.check]) : typeof a.detail.name === 'string' ? a.detail.name : null].filter(Boolean).map((x, i) => <Fragment key={i}>{i > 0 && ' '}<bdi>{x}</bdi></Fragment>)}</span>}</span><span className="text-soft">{when(a.at)}</span></li>)}
            </ol>
          )}
        </section>
      </div>
      <aside className="rounded-xl border bg-panel p-4 lg:self-start">
        <h3 className="font-semibold">{t('Team', 'الفريق')}</h3>
        <ul className="mt-2 grid gap-1 text-sm">{kase.members.map((m) => <li key={m.id} className="flex justify-between gap-2"><span>{m.name}</span><span className="text-soft">{p(ROLES[m.role])}</span></li>)}</ul>
        {me.can.includes('case.members') && others.length > 0 && <Select value="" onValueChange={(v) => add.mutate(v)}><SelectTrigger className="mt-4 w-full"><SelectValue placeholder={t('Add someone', 'إضافة شخص')} /></SelectTrigger><SelectContent>{others.map((u) => <SelectItem key={u.id} value={u.id}>{u.name}, {p(ROLES[u.role])}</SelectItem>)}</SelectContent></Select>}
      </aside>
    </div>
  )
}
