import { useQuery } from '@tanstack/react-query'
import { createContext, useContext, type ReactNode } from 'react'
import { ApiError, api, setCsrf, type Me } from './api'

const Context = createContext<Me>(null!)
export const useMe = () => useContext(Context)

export async function loadMe(): Promise<Me | null> {
  try {
    const me = await api.get<Me>('/me')
    setCsrf(me.csrf)
    return me
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) return null
    throw e
  }
}
export const useSession = () => useQuery({ queryKey: ['me'], queryFn: loadMe, staleTime: Infinity, retry: 1 })
export const MeProvider = ({ me, children }: { me: Me; children: ReactNode }) => <Context.Provider value={me}>{children}</Context.Provider>
export async function signOut() {
  await api.post('/logout').catch(() => undefined)
  location.replace('/')
}
