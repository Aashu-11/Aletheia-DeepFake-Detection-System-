import { useMutation, useQuery } from '@tanstack/react-query'
import { AudioLines, Image, MessageSquareText, Plus, Search, Video } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { toast } from 'sonner'
import { Empty } from '@/components/marks'
import { Shell, useSmoothScroll } from '@/components/Shell'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { api, type CaseSummary, type Kind } from '@/lib/api'
import { CATEGORIES, useLang } from '@/lib/lang'
import { useMe } from '@/lib/session'
import { cn } from '@/lib/utils'

const ICONS: Record<Kind, typeof Image> = { audio: AudioLines, video: Video, image: Image, text: MessageSquareText }

function NewCase() {
  const { t, p } = useLang()
  const go = useNavigate()
  const [category, setCategory] = useState('voice_fraud')
  const make = useMutation({ mutationFn: (body: object) => api.post<{ id: string }>('/cases', body), onSuccess: (c) => void go(`/cases/${c.id}`), onError: (e) => toast.error(e.message) })
  return (
    <Dialog>
      <DialogTrigger asChild><Button size="lg"><Plus />{t('New case', 'قضية جديدة')}</Button></DialogTrigger>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader><DialogTitle>{t('New case', 'قضية جديدة')}</DialogTitle><DialogDescription>{t('You can add files on the next screen.', 'يمكنك إضافة الملفات في الشاشة التالية.')}</DialogDescription></DialogHeader>
        <form className="grid gap-4" onSubmit={(e) => { e.preventDefault(); const f = Object.fromEntries(new FormData(e.currentTarget)); make.mutate({ ...f, category }) }}>
          <div className="grid gap-1.5"><Label htmlFor="title">{t('Title', 'العنوان')}</Label><Input id="title" name="title" dir="auto" required minLength={3} maxLength={200} /></div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="grid gap-1.5"><Label htmlFor="category">{t('Category', 'الفئة')}</Label><Select value={category} onValueChange={setCategory}><SelectTrigger id="category" className="w-full"><SelectValue /></SelectTrigger><SelectContent>{Object.entries(CATEGORIES).map(([k, v]) => <SelectItem key={k} value={k}>{p(v)}</SelectItem>)}</SelectContent></Select></div>
            <div className="grid gap-1.5"><Label htmlFor="reference">{t('Complaint reference', 'مرجع الشكوى')}</Label><Input id="reference" name="reference" dir="auto" maxLength={200} /></div>
          </div>
          <div className="grid gap-1.5"><Label htmlFor="summary">{t('What happened', 'ما الذي حدث')}</Label><Textarea id="summary" name="summary" dir="auto" rows={3} maxLength={5000} /></div>
          <div className="grid gap-1.5"><Label htmlFor="question">{t('What do you need to find out?', 'ما الذي تريد معرفته؟')}</Label><Textarea id="question" name="question" dir="auto" rows={2} maxLength={5000} /></div>
          <Button type="submit" className="justify-self-end" disabled={make.isPending}>{t('Create case', 'إنشاء القضية')}</Button>
        </form>
      </DialogContent>
    </Dialog>
  )
}

export default function Cases() {
  const { t, p, when } = useLang()
  const me = useMe()
  useSmoothScroll()
  const [find, setFind] = useState('')
  const [only, setOnly] = useState<'all' | 'review' | 'done'>('all')
  const cases = useQuery({ queryKey: ['cases'], queryFn: () => api.get<CaseSummary[]>('/cases'), refetchInterval: (q) => q.state.data?.some((c) => c.progress.waiting) ? 3000 : 30000 })
  const shown = useMemo(() => (cases.data ?? []).filter((c) => `${c.label} ${c.title} ${c.reference}`.toLowerCase().includes(find.trim().toLowerCase()) && (only === 'all' || (only === 'review' ? c.progress.to_review + c.progress.to_explain > 0 : c.released))), [cases.data, find, only])

  const state = (c: CaseSummary) => {
    const x = c.progress
    if (!x.total) return { text: t('No files yet', 'لا توجد ملفات بعد'), tone: 'text-soft' }
    if (x.waiting) return { text: t(`${x.total - x.waiting} of ${x.total} checks finished`, `انتهى ${x.total - x.waiting} من ${x.total} فحوصات`), tone: 'text-ink' }
    if (x.to_review) return { text: t(`${x.to_review} to review`, `${x.to_review} بانتظار المراجعة`), tone: 'text-signal font-medium' }
    if (x.to_explain) return { text: t(`${x.to_explain} need a reason`, `${x.to_explain} يلزمها ذكر سبب`), tone: 'text-unsure font-medium' }
    if (c.released) return { text: t('Report released', 'اعتُمد التقرير'), tone: 'text-settled' }
    return { text: t('Reviewed', 'اكتملت المراجعة'), tone: 'text-settled' }
  }

  return (
    <Shell>
      <div className="mx-auto max-w-6xl px-4 py-10">
        <div className="flex flex-wrap items-center justify-between gap-4"><h1 className="text-2xl font-semibold">{t('Cases', 'القضايا')}</h1>{me.can.includes('case.create') && <NewCase />}</div>
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <div className="relative min-w-60 flex-1"><Search className="absolute start-3 top-1/2 size-4 -translate-y-1/2 text-soft" aria-hidden /><Input dir="auto" value={find} onChange={(e) => setFind(e.target.value)} aria-label={t('Search cases', 'البحث في القضايا')} placeholder={t('Search by number, title or reference', 'ابحث بالرقم أو العنوان أو المرجع')} className="bg-panel ps-9" /></div>
          <div role="group" aria-label={t('Show', 'عرض')} className="flex rounded-lg border bg-panel p-1">
            {([['all', t('All', 'الكل')], ['review', t('Needs attention', 'تحتاج إلى إجراء')], ['done', t('Released', 'المعتمدة')]] as const).map(([k, label]) => <button key={k} type="button" aria-pressed={only === k} onClick={() => setOnly(k)} className={cn('rounded-md px-3 py-1 text-sm', only === k ? 'bg-sign text-white' : 'hover:bg-sunken')}>{label}</button>)}
          </div>
        </div>
        {cases.isLoading ? <div className="mt-6 grid gap-2">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-16" />)}</div>
          : cases.isError ? <Empty title={t('Cases could not be loaded', 'تعذر تحميل القضايا')}>{cases.error.message}</Empty>
          : !shown.length ? <Empty title={cases.data!.length ? t('No case matches', 'لا توجد قضية مطابقة') : t('No cases yet', 'لا توجد قضايا بعد')}>{!cases.data!.length && (me.role === 'admin' ? t('Administrators manage people. Officers and examiners open cases.', 'يدير مدير النظام المستخدمين. يفتح الضباط والفاحصون القضايا.') : t('Open a case to add recordings, videos, pictures or messages.', 'افتح قضية لإضافة تسجيلات أو فيديوهات أو صور أو رسائل.'))}</Empty>
          : (
            <ul className="mt-6 divide-y divide-line overflow-hidden rounded-xl border bg-panel">
              {shown.map((c) => {
                const s = state(c)
                return (
                  <li key={c.id}><Link to={`/cases/${c.id}`} className="grid gap-x-6 gap-y-1 px-4 py-4 hover:bg-sunken focus-visible:outline-offset-[-2px] sm:grid-cols-[1fr_auto_12rem] sm:items-center">
                    <span className="min-w-0"><span dir="auto" className="block truncate text-lg font-medium">{c.title}</span><span className="text-sm text-soft"><bdi>{c.label}</bdi>{', '}{p(CATEGORIES[c.category])}{', '}{when(c.created_at, false)}</span></span>
                    <span className="flex gap-1.5 text-sign">{c.evidence.slice(0, 8).map((e) => { const I = ICONS[e.kind]; return <I key={e.label} className="size-4.5" aria-label={e.name} /> })}</span>
                    <span className={cn('text-sm sm:text-end', s.tone)}>{s.text}{c.progress.signals > 0 && <span className="block font-normal text-soft">{t(`Signals in ${c.progress.signals} ${c.progress.signals === 1 ? 'check' : 'checks'}`, `مؤشرات في ${c.progress.signals} من الفحوصات`)}</span>}</span>
                  </Link></li>
                )
              })}
            </ul>
          )}
      </div>
    </Shell>
  )
}
