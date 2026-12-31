import { useEffect, useRef } from 'react'
import type { Light, Scene } from 'three'

interface Effect { destroy: () => void; scene?: Scene }
type Start = (options: object) => Effect

export function Waves({ className }: { className?: string }) {
  const host = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches || matchMedia('(max-width: 767px)').matches) return
    let effect: Effect | undefined
    let live = true
    void Promise.all([import('three'), import('vanta/dist/vanta.waves.min')]).then(([THREE, waves]) => {
      if (!live || !host.current) return
      const start = (waves as unknown as { default: Start | { default: Start } }).default
      effect = (typeof start === 'function' ? start : start.default)({ el: host.current, THREE, mouseControls: true, touchControls: false, gyroControls: false, color: 0x0a3a46, shininess: 22, waveHeight: 13, waveSpeed: 0.45, zoom: 0.85 })
      // Vanta sets its lights for three.js before r155, which had no distance fall-off and was brighter by a factor of pi.
      effect.scene?.traverse((o) => { if ('isLight' in o) { const light = o as Light & { decay?: number }; light.intensity *= Math.PI; if (light.decay !== undefined) light.decay = 0 } })
    }).catch(() => undefined)
    return () => { live = false; effect?.destroy() }
  }, [])
  return <div ref={host} className={className} aria-hidden />
}
