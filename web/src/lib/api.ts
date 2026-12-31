export type Interpretation = 'signals_found' | 'no_signals_found' | 'inconclusive' | 'informational'
export type RunStatus = 'queued' | 'running' | 'completed' | 'not_applicable' | 'unsupported' | 'failed' | 'cancelled'
export type Check = 'metadata' | 'voice' | 'face' | 'synthetic' | 'transcript' | 'ocr' | 'text'
export type Kind = 'audio' | 'video' | 'image' | 'text'
export type Role = 'officer' | 'examiner' | 'supervisor' | 'admin'
export type Decision = 'confirmed' | 'rejected' | 'inconclusive' | 'needs_specialist' | 'reason'

export interface Ref {
  id: string
  type: 'whole_file' | 'time_range' | 'video_frame' | 'image_region' | 'text_span' | 'metadata_field'
  label: string
  start_s?: number
  end_s?: number
  frame?: number
  face?: number
  box?: [number, number, number, number]
  char_start?: number
  char_end?: number
  field?: string
  score?: number
  text?: string
  artifact_id?: string
  heatmap_id?: string
}
export interface Entity { type: string; text: string; value: string; start: number; end: number; valid: boolean | null; ref: string }
export interface Segment { start_s: number; end_s: number; text: string; char_start: number; char_end: number; unsure: boolean }
export interface Person { face: number; result: Interpretation | 'not_examined'; score: number | null; stable: boolean | null; first_s?: number; last_s?: number; samples?: number; timeline?: { t: number; frame: number; score: number | null; box: [number, number, number, number] }[] }
export interface RunData {
  windows?: { start_s: number; end_s: number; score: number }[]
  peaks?: number[]
  duration_s?: number
  offset_s?: number
  spectrogram_id?: string
  measurements?: Record<string, number>
  stability?: { test: string; stable: boolean; score: number | null }
  people?: Person[]
  size?: [number, number]
  text?: string
  direction?: 'ltr' | 'rtl'
  language?: string
  segments?: Segment[]
  lines?: { text: string; box: [number, number, number, number]; score: number }[]
  entities?: Entity[]
  technical?: Record<string, unknown>
  embedded?: Record<string, string>
  facts?: { ref: string; label: string; value: string; important: boolean }[]
  credentials?: { status: string; tool?: string; issuer?: string; signed_at?: string; state?: string; tampered?: boolean; source_types?: string[] }
}
export interface Calibration { signal_at: number; clear_at: number; basis: string; date?: string; held_out?: { set: string; genuine: number; fake: number; auc: number; false_alarms: number; caught: number; missed: number; undecided: number; not_examined: number }[] }
export interface RunResult { scope: string; score_name?: string; score_meaning?: string; calibration?: Calibration; refs: Ref[]; limitations: string[]; warnings: string[]; data: RunData }
export interface Review { id: string; decision: Decision; note: string; author: string; at: string }
export interface Run {
  id: string; label: string; evidence_id: string; evidence_label: string; check: Check; status: RunStatus; interpretation: Interpretation | null; progress: number
  summary: string; error: string | null; attempts: number; started_at: string | null; finished_at: string | null; reviews: Review[]; needs: 'review' | 'reason' | null
  result: RunResult | null
  detector: { model?: string; models?: { name: string; version: string; source: string; revision: string; licence: string; files: Record<string, string> }[]; hardware?: string; check_version: string; app_version: string } | null
}
export interface Evidence { id: string; label: string; name: string; kind: Kind; mime: string; size: number; sha256: string; source_type: 'original' | 'forwarded' | 'unknown'; received_from: string; extension_mismatch: boolean; received_at: string; uploaded_by: string; runs: Run[] }
export interface Fact { type: 'match' | 'difference'; title: string; detail: string; citations: { evidence: string; run: string; ref: string; text: string }[] }
export interface Report { id: string; version: number; status: 'draft' | 'released' | 'superseded'; language: 'en' | 'ar'; sha256: string; prepared_by: string; released_by: string | null; created_at: string; released_at: string | null }
export interface Progress { total: number; waiting: number; signals: number; inconclusive: number; failed: number; to_review: number; to_explain: number }
export interface CaseSummary { id: string; label: string; reference: string; title: string; category: string; status: string; outcome: string | null; created_at: string; updated_at: string; created_by: string; progress: Progress; evidence: { label: string; kind: Kind; name: string }[]; released: boolean }
export interface Case extends Omit<CaseSummary, 'evidence' | 'released'> { summary: string; question: string; outcome_note: string; evidence: Evidence[]; facts: Fact[]; members: { id: string; name: string; role: Role }[]; reports: Report[]; blockers: { text: string; run_id: string | null }[] }
export interface Statement { kind: 'D' | 'A' | 'E'; text: string; direction: 'ltr' | 'rtl'; cites: { id: string; text: string; run_id: string | null; ref: string | null; evidence: string | null }[] }
export interface Chat { id: string; question: string; answer: { statements: Statement[]; removed: string[]; mode: 'model' | 'recorded' }; engine: string; by: string; at: string }
export interface Me { id: string; username: string; name: string; role: Role; csrf: string; can: string[] }
export interface AuditEntry { seq: number; at: string; actor: string; action: string; target: string | null; detail: Record<string, unknown>; hash: string; file: string | null; check: Check | null }
export interface ModelInfo { key: string; name: string; version: string; source: string; licence: string; trained_on: string; limitations: string[]; installed: boolean }
export interface System { version: string; models: ModelInfo[]; calibration: Record<string, Calibration>; assistant: { available: boolean; model: string | null }; max_upload_mb: number }

export class ApiError extends Error {
  status: number
  blockers: { text: string; run_id: string | null }[]
  constructor(status: number, detail: unknown) {
    const body = detail as { message?: string; blockers?: { text: string; run_id: string | null }[] } | string | { msg: string }[] | undefined
    super(typeof body === 'string' ? body : Array.isArray(body) ? body.map((e) => e.msg).join('. ') : body?.message ?? 'The server did not respond. Check that Aletheia is running, then try again.')
    this.status = status
    this.blockers = body && !Array.isArray(body) && typeof body === 'object' ? (body.blockers ?? []) : []
  }
}

let csrf = ''
export const setCsrf = (value: string) => { csrf = value }

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let reply: Response
  try {
    reply = await fetch(`/api${path}`, { method, headers: { 'Accept-Language': document.documentElement.lang, ...(body ? { 'Content-Type': 'application/json' } : {}), ...(method === 'GET' ? {} : { 'X-CSRF-Token': csrf }) }, body: body ? JSON.stringify(body) : undefined })
  } catch {
    throw new ApiError(0, undefined)
  }
  if (!reply.ok) throw new ApiError(reply.status, (await reply.json().catch(() => ({}))).detail)
  return reply.status === 204 ? (undefined as T) : reply.json()
}

export const api = {
  get: <T,>(path: string) => request<T>('GET', path),
  post: <T,>(path: string, body?: unknown) => request<T>('POST', path, body),
  put: <T,>(path: string, body?: unknown) => request<T>('PUT', path, body),
}

export function upload(caseId: string, file: File, fields: Record<string, string>, onProgress: (share: number) => void): Promise<Evidence> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    Object.entries(fields).forEach(([k, v]) => form.append(k, v))
    form.append('file', file)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `/api/cases/${caseId}/evidence`)
    xhr.setRequestHeader('X-CSRF-Token', csrf)
    xhr.setRequestHeader('Accept-Language', document.documentElement.lang)
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onerror = () => reject(new ApiError(0, undefined))
    xhr.onload = () => {
      let body: { detail?: unknown } = {}
      try { body = JSON.parse(xhr.responseText) } catch { body = {} }
      if (xhr.status < 300) resolve(body as unknown as Evidence)
      else reject(new ApiError(xhr.status, body.detail))
    }
    xhr.send(form)
  })
}

export const fileUrl = (evidence: { id: string }) => `/api/evidence/${evidence.id}/file`
export const artifactUrl = (id: string) => `/api/artifacts/${id}`
