import { useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import BlurText from '@/components/bits/BlurText'
import { Waves } from '@/components/Waves'
import { Plate } from '@/components/marks'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { api, setCsrf, type Me } from '@/lib/api'
import { useLang } from '@/lib/lang'

export default function SignIn() {
  const { t, lang, setLang } = useLang()
  const client = useQueryClient()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    setBusy(true)
    setError('')
    try {
      const me = await api.post<Me>('/login', { username: form.get('username'), password: form.get('password') })
      setCsrf(me.csrf)
      client.setQueryData(['me'], me)
    } catch (x) { setError((x as Error).message); setBusy(false) }
  }
  const promise = t('Know exactly where every answer came from.', 'اعرف بدقة من أين جاءت كل إجابة.')
  return (
    <main className="grid min-h-dvh lg:grid-cols-[1.25fr_1fr]">
      <section className="relative isolate flex min-h-72 flex-col justify-between overflow-hidden bg-sign-deep p-8 text-white lg:p-14">
        <Waves className="absolute inset-0 -z-10" />
        <p className="text-xl font-semibold">Aletheia</p>
        <div>
          <h1 className="max-w-[13ch] text-4xl leading-[1.12] font-semibold tracking-[-0.02em] lg:text-6xl"><BlurText key={lang} text={promise} animateBy="words" delay={70} direction="bottom" /></h1>
          <p className="mt-6 max-w-[46ch] text-lg text-white/90">{t('Check recordings, videos, pictures and messages. Each finding opens at the second, frame or line that caused it.', 'افحص التسجيلات والفيديوهات والصور والرسائل. تفتح كل نتيجة عند الثانية أو الإطار أو السطر الذي سببها.')}</p>
          <div className="mt-6 hidden flex-wrap gap-2 sm:flex" aria-hidden><Plate file="E1" place="00:08.2–00:14.6" tone="signal" /><Plate file="E2" place="00:06.0" /><Plate file="E3" place="AED 48,000.00" /></div>
        </div>
      </section>
      <section className="grid content-center bg-panel p-8 lg:p-14">
        <form onSubmit={(e) => void submit(e)} className="mx-auto grid w-full max-w-sm gap-5">
          <h2 className="text-2xl font-semibold">{t('Sign in', 'تسجيل الدخول')}</h2>
          <div className="grid gap-1.5"><Label htmlFor="username">{t('Username', 'اسم المستخدم')}</Label><Input id="username" name="username" dir="ltr" autoComplete="username" autoCapitalize="none" required autoFocus className="h-11" /></div>
          <div className="grid gap-1.5"><Label htmlFor="password">{t('Password', 'كلمة المرور')}</Label><Input id="password" name="password" type="password" dir="ltr" autoComplete="current-password" required className="h-11" /></div>
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <Button type="submit" size="lg" disabled={busy}>{busy ? t('Signing in…', 'جارٍ الدخول…') : t('Sign in', 'تسجيل الدخول')}</Button>
          <Button type="button" variant="link" className="justify-self-start px-0" onClick={() => setLang(lang === 'ar' ? 'en' : 'ar')} lang={lang === 'ar' ? 'en' : 'ar'}>{lang === 'ar' ? 'English' : 'العربية'}</Button>
        </form>
      </section>
    </main>
  )
}
