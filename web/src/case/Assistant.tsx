import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowUp } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { Plate } from '@/components/marks'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { api, type Case, type Chat, type Statement } from '@/lib/api'
import { useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'
import { placeOf } from './Findings'
import { locate, usePlayer } from './player'

function Line({ s, kase }: { s: Statement; kase: Case }) {
  const { t } = useLang()
  const { open } = usePlayer()
  const kind = { D: t('From a check', 'من فحص'), A: t('Suggestion', 'اقتراح'), E: t('From an examiner', 'من فاحص') }[s.kind]
  return (
    <li className="grid gap-1">
      <p dir={s.direction}>{s.text}</p>
      <div className="flex flex-wrap items-center gap-1.5">
        <span className={cn('text-xs', s.kind === 'E' ? 'font-medium text-settled' : 'text-soft')}>{kind}</span>
        {s.cites.map((c) => {
          const found = c.run_id ? locate(kase, c.run_id, c.ref) : null
          const file = kase.evidence.find((e) => e.label === c.evidence)
          if (!file) return null
          return <Plate key={c.id} file={file.label} place={found?.ref ? placeOf(found.ref) || undefined : undefined} title={c.text} onClick={() => open(file.id, c.run_id ?? undefined, found?.ref)} />
        })}
      </div>
    </li>
  )
}

export function Assistant({ kase }: { kase: Case }) {
  const { t } = useLang()
  const client = useQueryClient()
  const [question, setQuestion] = useState('')
  const end = useRef<HTMLDivElement>(null)
  const chat = useQuery({ queryKey: ['chat', kase.id], queryFn: () => api.get<Chat[]>(`/cases/${kase.id}/chat`) })
  const ask = useMutation({
    mutationFn: (q: string) => api.post<Chat>(`/cases/${kase.id}/chat`, { question: q }),
    onSuccess: (m) => { client.setQueryData<Chat[]>(['chat', kase.id], (old) => [...(old ?? []), m]); setQuestion('') },
    onError: (e) => toast.error(e.message),
  })
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [chat.data?.length, ask.isPending])
  const ideas = [t('What should I look at first?', 'بماذا أبدأ؟'), t('Which parts were flagged?', 'أي أجزاء عليها مؤشرات؟'), t('What details match across the files?', 'ما التفاصيل المتطابقة بين الملفات؟'), t('What should I ask for next?', 'ماذا أطلب بعد ذلك؟')]
  const send = (q: string) => q.trim().length > 1 && !ask.isPending && ask.mutate(q.trim())

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div data-lenis-prevent className="min-h-0 flex-1 overflow-auto px-4 py-4">
        {!chat.data?.length && !ask.isPending && (
          <div className="grid gap-3">
            <p className="text-sm text-soft">{t('Ask about this case. Answers come only from what is recorded here, and each one links to its source. The assistant does not decide whether anything is fake.', 'اسأل عن هذه القضية. تأتي الإجابات فقط مما سُجل هنا، ولكل إجابة رابط إلى مصدرها. لا يقرر المساعد ما إذا كان أي ملف مزيفاً.')}</p>
            <div className="grid gap-1.5">{ideas.map((i) => <Button key={i} variant="outline" className="h-auto justify-start py-2 text-start whitespace-normal" onClick={() => send(i)}>{i}</Button>)}</div>
          </div>
        )}
        <div className="grid gap-6">
          {chat.data?.map((m) => (
            <article key={m.id} className="grid gap-3">
              <p dir="auto" className="justify-self-end rounded-xl bg-sign px-3 py-2 text-white">{m.question}</p>
              <ul className="grid gap-3">{m.answer.statements.map((s, i) => <Line key={i} s={s} kase={kase} />)}</ul>
              <p className="text-xs text-soft">
                {m.answer.mode === 'recorded' ? t('Taken directly from recorded results.', 'مأخوذة مباشرة من النتائج المسجلة.') : t(`Written by ${m.engine} on this machine.`, `كتبها ${m.engine} على هذا الجهاز.`)}
                {m.answer.removed.length > 0 && ' ' + t(`${m.answer.removed.length} unsupported ${m.answer.removed.length === 1 ? 'sentence was' : 'sentences were'} removed.`, `حُذفت ${m.answer.removed.length} من الجمل غير المدعومة.`)}
              </p>
            </article>
          ))}
          {ask.isPending && <div className="grid gap-2" role="status"><p dir="auto" className="justify-self-end rounded-xl bg-sign px-3 py-2 text-white">{ask.variables}</p><Skeleton className="h-4 w-4/5" /><Skeleton className="h-4 w-3/5" /><p className="text-xs text-soft">{t('Reading the case. This can take a minute on a computer without a graphics card.', 'جارٍ قراءة القضية. قد يستغرق ذلك دقيقة على جهاز بلا بطاقة رسوميات.')}</p></div>}
        </div>
        <div ref={end} />
      </div>
      <form className="flex items-end gap-2 border-t border-line p-3" onSubmit={(e) => { e.preventDefault(); send(question) }}>
        <Textarea dir="auto" rows={1} value={question} maxLength={1000} aria-label={t('Your question', 'سؤالك')} placeholder={t('Ask about this case', 'اسأل عن هذه القضية')} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(question) } }} className="max-h-40 min-h-9" />
        <Button type="submit" size="icon" aria-label={t('Ask', 'اسأل')} disabled={question.trim().length < 2 || ask.isPending}><ArrowUp /></Button>
      </form>
    </div>
  )
}
