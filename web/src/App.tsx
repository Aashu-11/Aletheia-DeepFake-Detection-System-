import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Direction } from 'radix-ui'
import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { Empty } from '@/components/marks'
import { Toaster } from '@/components/ui/sonner'
import { ApiError } from '@/lib/api'
import { LangProvider, useLang } from '@/lib/lang'
import { MeProvider, useSession } from '@/lib/session'

const SignIn = lazy(() => import('@/pages/SignIn'))
const Cases = lazy(() => import('@/pages/Cases'))
const CasePage = lazy(() => import('@/pages/CasePage'))
const Methods = lazy(() => import('@/pages/Methods'))
const People = lazy(() => import('@/pages/People'))

const expired = (e: Error) => { if (e instanceof ApiError && e.status === 401) client.setQueryData(['me'], null) }
const client: QueryClient = new QueryClient({ queryCache: new QueryCache({ onError: expired }), mutationCache: new MutationCache({ onError: expired }), defaultOptions: { queries: { retry: 1 } } })

function Pages() {
  const { lang, t } = useLang()
  const session = useSession()
  if (session.isLoading) return null
  if (session.isError) return <Empty title={t('Aletheia is not responding', 'أليثيا لا يستجيب')}>{session.error.message}</Empty>
  return (
    <Direction.Provider dir={lang === 'ar' ? 'rtl' : 'ltr'}>
      <Suspense fallback={null}>
        {!session.data ? <SignIn /> : (
          <MeProvider me={session.data}>
            <Routes>
              <Route path="/" element={<Cases />} />
              <Route path="/cases/:id" element={<CasePage />} />
              <Route path="/methods" element={<Methods />} />
              <Route path="/people" element={session.data.can.includes('users.manage') ? <People /> : <Navigate to="/" replace />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </MeProvider>
        )}
      </Suspense>
      <Toaster position="bottom-center" />
    </Direction.Provider>
  )
}

export default function App() {
  return <QueryClientProvider client={client}><LangProvider><BrowserRouter><Pages /></BrowserRouter></LangProvider></QueryClientProvider>
}
