import { createContext, useCallback, useContext, useLayoutEffect, useMemo, useState, type ReactNode } from 'react'
import type { Check, Decision, Interpretation, Role, RunStatus } from './api'

type Lang = 'en' | 'ar'
type Pair = [en: string, ar: string]

export const CHECKS: Record<Check, Pair> = {
  metadata: ['File details', 'تفاصيل الملف'], voice: ['Synthetic voice', 'صوت اصطناعي'], face: ['Face manipulation', 'تلاعب بالوجه'], synthetic: ['Generated image', 'صورة مولّدة'],
  transcript: ['Transcript', 'تفريغ الكلام'], ocr: ['Text in image', 'النص في الصورة'], text: ['Message details', 'تفاصيل الرسالة'],
}
export const RESULTS: Record<Interpretation, Pair> = {
  signals_found: ['Signals found', 'وُجدت مؤشرات'], no_signals_found: ['No signals found', 'لم يُعثر على مؤشرات'], inconclusive: ['Inconclusive', 'غير حاسم'], informational: ['Information', 'للعلم'],
}
export const STATUSES: Record<RunStatus, Pair> = {
  queued: ['Waiting', 'في الانتظار'], running: ['Checking', 'قيد الفحص'], completed: ['Completed', 'مكتمل'], not_applicable: ['Does not apply', 'لا ينطبق'], unsupported: ['Not supported', 'غير مدعوم'], failed: ['Failed', 'فشل'], cancelled: ['Cancelled', 'أُلغي'],
}
export const DECISIONS: Record<Decision, Pair> = {
  confirmed: ['Agree with the result', 'أوافق على النتيجة'], rejected: ['Disagree with the result', 'لا أوافق على النتيجة'], inconclusive: ['Cannot be decided', 'لا يمكن الحسم'], needs_specialist: ['Needs a specialist', 'يحتاج إلى متخصص'], reason: ['Reason recorded', 'سُجل السبب'],
}
export const ROLES: Record<Role, Pair> = { officer: ['Officer', 'ضابط'], examiner: ['Examiner', 'فاحص'], supervisor: ['Supervisor', 'مشرف'], admin: ['Administrator', 'مدير النظام'] }
export const CATEGORIES: Record<string, Pair> = {
  voice_fraud: ['Voice fraud', 'احتيال صوتي'], impersonation: ['Impersonation', 'انتحال شخصية'], payment_fraud: ['Payment fraud', 'احتيال مالي'], extortion: ['Extortion', 'ابتزاز'],
  false_content: ['False content', 'محتوى مضلل'], document_fraud: ['Document fraud', 'تزوير مستندات'], other: ['Other', 'أخرى'],
}
export const OUTCOMES: Record<string, Pair> = {
  manipulation_supported: ['Evidence supports manipulation', 'الأدلة تدعم وجود تلاعب'], manipulation_not_supported: ['Evidence does not support manipulation', 'الأدلة لا تدعم وجود تلاعب'],
  inconclusive: ['Inconclusive, more material needed', 'غير حاسم ويلزم مواد إضافية'], specialist: ['Refer to a specialist laboratory', 'إحالة إلى مختبر متخصص'],
}

interface LangValue { lang: Lang; t: (en: string, ar: string) => string; p: (pair: Pair) => string; setLang: (l: Lang) => void; when: (iso: string | null, withTime?: boolean) => string }
const Context = createContext<LangValue>(null!)

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(() => (localStorage.getItem('aletheia-lang') === 'ar' ? 'ar' : 'en'))
  useLayoutEffect(() => {
    document.documentElement.lang = lang
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr'
    localStorage.setItem('aletheia-lang', lang)
  }, [lang])
  const t = useCallback((en: string, ar: string) => (lang === 'ar' ? ar : en), [lang])
  const value = useMemo<LangValue>(() => ({
    lang, t, setLang, p: (pair) => pair[lang === 'ar' ? 1 : 0],
    when: (iso, withTime = true) => iso ? (lang === 'ar' ? '\u200f' : '') + new Date(iso).toLocaleString(lang === 'ar' ? 'ar-AE-u-nu-latn' : 'en-GB', withTime ? { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' } : { day: 'numeric', month: 'short', year: 'numeric' }) : '',
  }), [lang, t])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export const useLang = () => useContext(Context)

export const clock = (s: number) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`
export const bytes = (n: number) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`)
