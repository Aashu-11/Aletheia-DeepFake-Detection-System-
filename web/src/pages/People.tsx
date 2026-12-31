import { useMutation, useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { toast } from 'sonner'
import { Shell, useSmoothScroll } from '@/components/Shell'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { api, type Role } from '@/lib/api'
import { ROLES, useLang } from '@/lib/lang'

export default function People() {
  const { t, p, when } = useLang()
  useSmoothScroll()
  const [role, setRole] = useState<Role>('officer')
  const people = useQuery({ queryKey: ['people'], queryFn: () => api.get<{ id: string; name: string; role: Role; username: string; created_at: string }[]>('/users') })
  const add = useMutation({ mutationFn: (body: object) => api.post('/users', body), onSuccess: () => { toast.success(t('Account created', 'أُنشئ الحساب')); void people.refetch() }, onError: (e) => toast.error(e.message) })
  return (
    <Shell>
      <div className="mx-auto grid max-w-5xl gap-10 px-4 py-10 lg:grid-cols-[1fr_20rem]">
        <section><h1 className="text-2xl font-semibold">{t('People', 'المستخدمون')}</h1>
          <ul className="mt-6 divide-y divide-line rounded-xl border bg-panel">{people.data?.map((u) => <li key={u.id} className="flex flex-wrap justify-between gap-x-4 px-4 py-3"><span className="font-medium">{u.name} <bdi className="font-normal text-soft">{u.username}</bdi></span><span className="text-sm text-soft">{p(ROLES[u.role])}, {when(u.created_at, false)}</span></li>)}</ul></section>
        <form className="grid content-start gap-4" onSubmit={(e) => { e.preventDefault(); const form = e.currentTarget; add.mutate({ ...Object.fromEntries(new FormData(form)), role }, { onSuccess: () => form.reset() }) }}>
          <h2 className="text-xl font-semibold">{t('Add someone', 'إضافة شخص')}</h2>
          <div className="grid gap-1.5"><Label htmlFor="name">{t('Full name', 'الاسم الكامل')}</Label><Input id="name" name="name" dir="auto" required className="bg-panel" /></div>
          <div className="grid gap-1.5"><Label htmlFor="user">{t('Username', 'اسم المستخدم')}</Label><Input id="user" name="username" dir="ltr" required autoCapitalize="none" className="bg-panel" /></div>
          <div className="grid gap-1.5"><Label htmlFor="role">{t('Role', 'الدور')}</Label><Select value={role} onValueChange={(v) => setRole(v as Role)}><SelectTrigger id="role" className="w-full bg-panel"><SelectValue /></SelectTrigger><SelectContent>{(Object.keys(ROLES) as Role[]).map((r) => <SelectItem key={r} value={r}>{p(ROLES[r])}</SelectItem>)}</SelectContent></Select></div>
          <div className="grid gap-1.5"><Label htmlFor="pass">{t('First password, 12 characters or more', 'كلمة المرور الأولى، 12 حرفاً أو أكثر')}</Label><Input id="pass" name="password" type="password" dir="ltr" minLength={12} required autoComplete="new-password" className="bg-panel" /></div>
          <Button type="submit" disabled={add.isPending} className="justify-self-start">{t('Create account', 'إنشاء الحساب')}</Button>
        </form>
      </div>
    </Shell>
  )
}
