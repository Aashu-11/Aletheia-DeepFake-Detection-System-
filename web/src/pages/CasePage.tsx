import { useQuery } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useParams } from 'react-router'
import { Activity, Across, ReportTab } from '@/case/Tabs'
import { Assistant } from '@/case/Assistant'
import { FileRow, Finding } from '@/case/Findings'
import { PlayerProvider, locate, usePlayer } from '@/case/player'
import { Stage } from '@/case/Stage'
import { Upload } from '@/case/Upload'
import { Empty } from '@/components/marks'
import { Shell } from '@/components/Shell'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { api, type Case } from '@/lib/api'
import { bytes, useLang } from '@/lib/lang'
import { useMe } from '@/lib/session'
import { cn } from '@/lib/utils'

const tab = 'flex-none px-3 text-soft data-[state=active]:text-ink'

function Workspace({ kase }: { kase: Case }) {
  const { t } = useLang()
  const me = useMe()
  const { target, open } = usePlayer()
  const [section, setSection] = useState('files')
  const [side, setSide] = useState<'findings' | 'assistant'>('findings')
  const [adding, setAdding] = useState(false)
  const current = kase.evidence.find((e) => e.id === target?.evidenceId) ?? kase.evidence[0]
  useEffect(() => { if (!target && kase.evidence.length) open((kase.evidence.find((e) => e.runs.some((r) => r.interpretation === 'signals_found')) ?? kase.evidence[0]).id) }, [kase.evidence.length]) // eslint-disable-line react-hooks/exhaustive-deps
  const x = kase.progress
  const openRun = (id: string) => { const at = locate(kase, id, null); if (at) { open(at.evidence.id, id); setSide('findings'); setSection('files') } }

  if (!kase.evidence.length) return <div className="mx-auto max-w-3xl px-4 py-12"><h1 className="mb-6 text-2xl font-semibold" dir="auto">{kase.title}</h1><Upload caseId={kase.id} onDone={(id) => open(id)} large /></div>

  return (
    <Tabs value={section} onValueChange={setSection} className="h-full gap-0">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line bg-panel px-3">
        <TabsList variant="line" className="h-11!">
          <TabsTrigger className={tab} value="files">{t('Files', 'الملفات')}</TabsTrigger>
          <TabsTrigger className={tab} value="across">{t('Across files', 'بين الملفات')}{kase.facts.length > 0 && <span className="rounded bg-sign-tint px-1.5 text-xs text-sign-deep">{kase.facts.length}</span>}</TabsTrigger>
          <TabsTrigger className={tab} value="report">{t('Report', 'التقرير')}</TabsTrigger>
          <TabsTrigger className={tab} value="activity">{t('Activity', 'النشاط')}</TabsTrigger>
        </TabsList>
        <p role="status" className="ms-auto py-1 text-sm">
          {x.waiting > 0 ? <span className="text-unsure">{t(`${x.total - x.waiting} of ${x.total} checks finished. Results are not complete.`, `انتهى ${x.total - x.waiting} من ${x.total} فحوصات. النتائج غير مكتملة.`)}</span>
            : x.to_review + x.to_explain > 0 ? <span className="text-signal">{t(`${x.to_review + x.to_explain} ${x.to_review + x.to_explain === 1 ? 'result needs' : 'results need'} an examiner`, `${x.to_review + x.to_explain} من النتائج تحتاج إلى فاحص`)}</span>
            : <span className="text-settled">{t('All results reviewed', 'رُوجعت جميع النتائج')}</span>}
        </p>
      </div>
      <TabsContent value="files" className="min-h-0 data-[state=active]:grid lg:grid-cols-[16.5rem_minmax(0,1fr)_25rem]">
        <aside data-lenis-prevent className="border-line bg-panel max-lg:border-b lg:overflow-auto lg:border-e">
          {kase.evidence.map((e) => <FileRow key={e.id} evidence={e} active={e.id === current.id} onOpen={() => open(e.id)} />)}
          {me.can.includes('evidence.add') && (
            <Dialog open={adding} onOpenChange={setAdding}>
              <DialogTrigger asChild><Button variant="ghost" className="m-2"><Plus />{t('Add files', 'إضافة ملفات')}</Button></DialogTrigger>
              <DialogContent className="sm:max-w-2xl"><DialogHeader><DialogTitle>{t('Add files', 'إضافة ملفات')}</DialogTitle><DialogDescription>{t('Say whether each file is the original if you know.', 'اذكر ما إذا كان كل ملف هو الأصل إن كنت تعرف.')}</DialogDescription></DialogHeader><Upload caseId={kase.id} onDone={(id) => { setAdding(false); open(id) }} /></DialogContent>
            </Dialog>
          )}
        </aside>
        <section data-lenis-prevent className="min-w-0 p-4 lg:overflow-auto lg:p-5">
          <div className="mb-3 flex flex-wrap items-baseline gap-x-3"><h1 className="min-w-0 truncate text-lg font-semibold"><bdi>{current.name}</bdi></h1><p className="text-sm text-soft"><bdi>{bytes(current.size)}</bdi>, {{ original: t('original file', 'ملف أصلي'), forwarded: t('forwarded copy', 'نسخة معاد توجيهها'), unknown: t('not known if original', 'غير معروف إن كان أصلياً') }[current.source_type]}</p></div>
          <Stage evidence={current} />
        </section>
        <aside className="flex min-h-0 flex-col border-line bg-panel max-lg:border-t lg:border-s">
          <div role="tablist" className="flex shrink-0 border-b border-line">
            {([['findings', t(`Results for ${current.label}`, `نتائج ${current.label}`)], ['assistant', t('Assistant', 'المساعد')]] as const).map(([k, label]) => <button key={k} role="tab" type="button" aria-selected={side === k} onClick={() => setSide(k)} className={cn('flex-1 px-3 py-2.5 text-sm focus-visible:outline-offset-[-2px]', side === k ? 'font-semibold shadow-[inset_0_-2px_0_var(--sign)]' : 'text-soft hover:text-ink')}>{label}</button>)}
          </div>
          {side === 'findings' ? <ul data-lenis-prevent className="min-h-0 flex-1 lg:overflow-auto">{current.runs.map((r) => <Finding key={r.id + r.status} run={r} evidence={current} kase={kase} me={me} />)}</ul> : <Assistant kase={kase} />}
        </aside>
      </TabsContent>
      <TabsContent value="across" data-lenis-prevent className="min-h-0 overflow-auto"><Across kase={kase} onOpen={() => { setSide('findings'); setSection('files') }} /></TabsContent>
      <TabsContent value="report" data-lenis-prevent className="min-h-0 overflow-auto"><ReportTab kase={kase} me={me} onOpenRun={openRun} /></TabsContent>
      <TabsContent value="activity" data-lenis-prevent className="min-h-0 overflow-auto"><Activity kase={kase} me={me} /></TabsContent>
    </Tabs>
  )
}

export default function CasePage() {
  const { id } = useParams()
  const { t, lang } = useLang()
  const kase = useQuery({ queryKey: ['case', id, lang], queryFn: () => api.get<Case>(`/cases/${id}`), placeholderData: (old) => old, refetchInterval: (q) => q.state.data?.progress.waiting ? 1200 : 20000 })
  return (
    <Shell fixed crumb={kase.data && <span className="flex min-w-0 items-baseline gap-2" title={kase.data.title}><bdi className="shrink-0 text-white/80 max-sm:text-sm">{kase.data.label}</bdi><span dir="auto" className="min-w-0 truncate font-medium max-sm:hidden">{kase.data.title}</span></span>}>
      {kase.isLoading ? <div className="grid gap-4 p-5 lg:grid-cols-[16rem_1fr_24rem]"><Skeleton className="h-64" /><Skeleton className="h-96" /><Skeleton className="h-96" /></div>
        : kase.isError ? <Empty title={t('This case could not be opened', 'تعذر فتح هذه القضية')}>{kase.error.message}</Empty>
        : <PlayerProvider key={id}><Workspace kase={kase.data!} /></PlayerProvider>}
    </Shell>
  )
}
