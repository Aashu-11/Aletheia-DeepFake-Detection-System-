import { useQueryClient } from '@tanstack/react-query'
import { UploadCloud } from 'lucide-react'
import { useRef, useState, type DragEvent } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { upload } from '@/lib/api'
import { bytes, useLang } from '@/lib/lang'
import { cn } from '@/lib/utils'

export function Upload({ caseId, onDone, large }: { caseId: string; onDone: (id: string) => void; large?: boolean }) {
  const { t } = useLang()
  const client = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const [files, setFiles] = useState<{ file: File; source: string; share: number; error?: string }[]>([])
  const [from, setFrom] = useState('')
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const add = (list: FileList | null) => list && setFiles((f) => [...f, ...Array.from(list).map((file) => ({ file, source: 'unknown', share: 0 }))])
  const patch = (i: number, change: object) => setFiles((f) => f.map((x, k) => (k === i ? { ...x, ...change } : x)))
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files) }

  const send = async () => {
    setBusy(true)
    let first = ''
    const left: typeof files = []
    for (const [i, item] of files.entries()) {
      try {
        const saved = await upload(caseId, item.file, { source_type: item.source, received_from: from }, (share) => patch(i, { share }))
        first ||= saved.id
      } catch (e) {
        left.push({ ...item, share: 0, error: (e as Error).message })
      }
    }
    setBusy(false)
    setFiles(left)
    await client.invalidateQueries({ queryKey: ['case', caseId] })
    if (first) { toast.success(t('Files added and locked. Checks have started.', 'أُضيفت الملفات وقُفلت. بدأت الفحوصات.')); if (!left.length) onDone(first) }
  }

  return (
    <div className="grid gap-4">
      <div onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={drop} className={cn('grid place-items-center gap-2 rounded-xl border-2 border-dashed border-input bg-sunken px-6 text-center transition-colors', large ? 'py-16' : 'py-8', over && 'border-sign bg-sign-tint')}>
        <UploadCloud className="size-7 text-sign" aria-hidden />
        <p className="font-medium">{t('Drop audio, video, images or messages here', 'أفلت ملفات الصوت أو الفيديو أو الصور أو الرسائل هنا')}</p>
        <p className="max-w-md text-sm text-soft">{t('Each original is fingerprinted and locked before anything reads it.', 'تُسجَّل بصمة كل ملف أصلي ويُقفل قبل أن يقرأه أي فحص.')}</p>
        <input ref={input} type="file" multiple hidden onChange={(e) => { add(e.target.files); e.target.value = '' }} />
        <Button variant="outline" className="mt-1" onClick={() => input.current?.click()}>{t('Choose files', 'اختيار ملفات')}</Button>
      </div>
      {files.length > 0 && (
        <>
          <ul className="divide-y divide-line rounded-lg border bg-panel">
            {files.map((f, i) => (
              <li key={i} className="grid gap-2 px-3 py-2.5 sm:grid-cols-[1fr_auto_auto] sm:items-center">
                <div className="min-w-0"><p className="truncate text-sm font-medium"><bdi>{f.file.name}</bdi> <span className="font-normal text-soft"><bdi>{bytes(f.file.size)}</bdi></span></p>{f.error && <p role="alert" className="text-sm text-destructive">{f.error}</p>}{busy && <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-line"><div className="h-full bg-sign transition-[width]" style={{ width: `${f.share * 100}%` }} /></div>}</div>
                <Select value={f.source} onValueChange={(source) => patch(i, { source })} disabled={busy}>
                  <SelectTrigger size="sm" className="w-44" aria-label={t('Is this the original?', 'هل هذا هو الأصل؟')}><SelectValue /></SelectTrigger>
                  <SelectContent><SelectItem value="unknown">{t('Not known', 'غير معروف')}</SelectItem><SelectItem value="original">{t('Original file', 'ملف أصلي')}</SelectItem><SelectItem value="forwarded">{t('Forwarded copy', 'نسخة معاد توجيهها')}</SelectItem></SelectContent>
                </Select>
                <Button variant="ghost" size="sm" disabled={busy} onClick={() => setFiles((x) => x.filter((_, k) => k !== i))}>{t('Remove', 'إزالة')}</Button>
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap items-end gap-3">
            <div className="grid min-w-60 flex-1 gap-1.5"><Label htmlFor="from">{t('Received from', 'مستلم من')}</Label><Input id="from" dir="auto" value={from} maxLength={200} onChange={(e) => setFrom(e.target.value)} /></div>
            <Button onClick={() => void send()} disabled={busy}>{busy ? t('Adding…', 'جارٍ الإضافة…') : t(`Add ${files.length} ${files.length === 1 ? 'file' : 'files'}`, `إضافة الملفات (${files.length})`)}</Button>
          </div>
        </>
      )}
    </div>
  )
}
