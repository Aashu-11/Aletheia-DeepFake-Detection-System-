import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import type { Case, Evidence, Ref, Run } from '@/lib/api'

export interface Target { evidenceId: string; runId?: string; ref?: Ref; stamp: number }
interface PlayerValue {
  media: RefObject<HTMLMediaElement | null>
  time: number
  setTime: (t: number) => void
  target: Target | null
  open: (evidenceId: string, runId?: string, ref?: Ref) => void
  seek: (t: number) => void
}
const Context = createContext<PlayerValue>(null!)
export const usePlayer = () => useContext(Context)

export function PlayerProvider({ children }: { children: ReactNode }) {
  const media = useRef<HTMLMediaElement | null>(null)
  const [time, setTime] = useState(0)
  const [target, setTarget] = useState<Target | null>(null)
  const seek = useCallback((t: number) => {
    setTime(t)
    if (media.current) media.current.currentTime = t
  }, [])
  const open = useCallback((evidenceId: string, runId?: string, ref?: Ref) => {
    setTarget((before) => {
      if (before?.evidenceId !== evidenceId) setTime(ref?.start_s ?? 0)
      return { evidenceId, runId, ref, stamp: Date.now() }
    })
  }, [])
  const value = useMemo(() => ({ media, time, setTime, target, open, seek }), [time, target, open, seek])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function locate(kase: Case, runId: string | null, refId: string | null): { evidence: Evidence; run: Run; ref?: Ref } | null {
  for (const evidence of kase.evidence) {
    const run = evidence.runs.find((r) => r.id === runId || r.label === runId)
    if (run) return { evidence, run, ref: run.result?.refs.find((r) => r.id === refId) }
  }
  return null
}
