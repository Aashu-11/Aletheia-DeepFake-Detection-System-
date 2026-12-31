import Lenis from 'lenis'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import { ChevronRight, LogOut } from 'lucide-react'
import { useEffect, type ReactNode } from 'react'
import { Link, NavLink } from 'react-router'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { ROLES, useLang } from '@/lib/lang'
import { useMe, signOut } from '@/lib/session'
import { cn } from '@/lib/utils'

gsap.registerPlugin(ScrollTrigger)

export function useSmoothScroll() {
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const lenis = new Lenis({ duration: 0.9, smoothWheel: true })
    const tick = (time: number) => lenis.raf(time * 1000)
    lenis.on('scroll', ScrollTrigger.update)
    gsap.ticker.add(tick)
    gsap.ticker.lagSmoothing(0)
    return () => { gsap.ticker.remove(tick); lenis.destroy() }
  }, [])
}

export function Shell({ crumb, children, fixed }: { crumb?: ReactNode; children: ReactNode; fixed?: boolean }) {
  const { t, p, lang, setLang } = useLang()
  const me = useMe()
  const link = ({ isActive }: { isActive: boolean }) => cn('rounded-md px-2.5 py-1 text-sm text-white/85 hover:bg-white/12 hover:text-white', isActive && 'bg-white/14 font-medium text-white')
  return (
    <div className={cn('flex min-h-dvh flex-col', fixed && 'lg:h-dvh')}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-2 focus:rounded-md focus:bg-panel focus:px-3 focus:py-2">{t('Skip to content', 'انتقل إلى المحتوى')}</a>
      <header className="flex h-13 shrink-0 items-center gap-3 bg-sign px-4 text-white max-sm:gap-1.5 max-sm:px-3 [--ring:#ffffff]">
        <Link to="/" className="text-lg font-semibold">Aletheia</Link>
        {crumb ? <><ChevronRight className="size-4 shrink-0 text-white/60 rtl:rotate-180" aria-hidden /><div className="min-w-0 flex-1 truncate">{crumb}</div></> : <span className="flex-1" />}
        <nav className="hidden items-center gap-1 md:flex">
          <NavLink to="/" end className={link}>{t('Cases', 'القضايا')}</NavLink>
          <NavLink to="/methods" className={link}>{t('Methods', 'الطرق')}</NavLink>
          {me.can.includes('users.manage') && <NavLink to="/people" className={link}>{t('People', 'المستخدمون')}</NavLink>}
        </nav>
        <button type="button" lang={lang === 'ar' ? 'en' : 'ar'} onClick={() => setLang(lang === 'ar' ? 'en' : 'ar')} className="rounded-md px-2.5 py-1 text-sm hover:bg-white/12">{lang === 'ar' ? 'English' : 'العربية'}</button>
        <DropdownMenu>
          <DropdownMenuTrigger dir="auto" className="max-w-40 truncate rounded-md px-2.5 max-sm:max-w-20 py-1 text-sm hover:bg-white/12">{me.name}</DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuLabel className="font-normal text-soft">{p(ROLES[me.role])}</DropdownMenuLabel>
            <DropdownMenuItem asChild className="md:hidden"><Link to="/">{t('Cases', 'القضايا')}</Link></DropdownMenuItem>
            <DropdownMenuItem asChild className="md:hidden"><Link to="/methods">{t('Methods', 'الطرق')}</Link></DropdownMenuItem>
            <DropdownMenuItem onSelect={() => void signOut()}><LogOut />{t('Sign out', 'تسجيل الخروج')}</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </header>
      <main id="main" className={cn('flex-1', fixed && 'min-h-0')}>{children}</main>
    </div>
  )
}
