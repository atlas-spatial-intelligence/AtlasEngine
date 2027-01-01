export type JobStatus =
  | 'queued'
  | 'extracting'
  | 'extracted'
  | 'training'
  | 'ready'
  | 'failed'

export interface TrainSplitMetrics {
  iteration?: number | null
  l1?: number | null
  psnr?: number | null
  ssim?: number | null
  lpips?: number | null
}

export interface JobMetrics {
  gaussian_count?: number | null
  source?: string | null
  ply_path?: string | null
  train?: TrainSplitMetrics | null
  test?: TrainSplitMetrics | null
}

export type TrainMode =
  | 'v5_instant_11ep_c7'
  | 'v4_hybrid_mcmc_sad5mm'
  | '3dgut_default'
  | '3dgut_mcmc'

export interface Job {
  id: string
  name: string
  status: JobStatus
  stage: string
  progress: number
  error: string | null
  warning: string | null
  created_at: string
  updated_at: string
  input_filename: string | null
  has_ply: boolean
  ply_size_bytes?: number | null
  ply_filename?: string | null
  has_init_cloud?: boolean
  has_raw_cloud?: boolean
  /** 全量点云已用 BA 后视图融合着色，坐标与高斯模型一致 */
  has_colored_raw_cloud?: boolean
  /** 当前高斯版本有流式 LOD 浏览包 */
  has_viewer_lod?: boolean
  thumbnail_version?: string | null
  preview_version?: string | null
  has_mesh?: boolean
  up_axis?: string | null
  metrics?: JobMetrics | null
  /** 最近一次 / 即将使用的训练模式 */
  auto_reconstruct?: boolean
  mesh?: { status: string; stage: string; error?: string; url?: string; quality?: { warnings?: string[] } } | null
  train_mode?: TrainMode | string | null
}

export interface PlyVersion {
  id: string
  filename: string
  created_at: string
  note: string | null
  size_bytes: number
  source: string
  is_current: boolean
}

// 开发环境 BASE_URL 为 `/`，公网构建为 `/scanner/`。所有接口统一使用
// 同源前缀，避免公网页面绕过 Caddy 去直连未开放的 8001 端口。
const APP_BASE = import.meta.env.BASE_URL.replace(/\/$/, '')
const API_BASE = `${APP_BASE}/api`

function apiUrl(path = ''): string {
  return `${API_BASE}${path}`
}

export function thumbnailUrl(job: Job) {
  return job.thumbnail_version
    ? apiUrl(`/jobs/${job.id}/thumbnail.webp?v=${encodeURIComponent(job.thumbnail_version)}`)
    : null
}

export function scenePreviewUrl(jobId: string, version: string, view: number, layer: 'color' | 'normal') {
  return apiUrl(`/jobs/${jobId}/viewer/previews/${encodeURIComponent(version)}/${view}-${layer}.webp`)
}

async function readApiError(res: Response): Promise<string> {
  const text = await res.text()
  try {
    const j = JSON.parse(text) as { detail?: unknown }
    if (j.detail != null) {
      return typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    }
  } catch {
    /* plain text body */
  }
  const trimmed = text.trim()
  if (!trimmed || trimmed === 'Not Found' || res.status === 404) {
    return '接口 404：后端未启动或路由不存在（请确认 :8001 在跑，并已加载最新代码）'
  }
  return trimmed || res.statusText || `HTTP ${res.status}`
}

export interface VersionsList {
  current_version_id: string | null
  versions: PlyVersion[]
}

export async function listJobs(): Promise<Job[]> {
  const res = await fetch(apiUrl('/jobs'), { cache: 'no-store' })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getJob(id: string): Promise<Job> {
  const res = await fetch(apiUrl(`/jobs/${id}`))
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export interface GpuInfo {
  index: number
  name: string
  utilization_gpu: number | null
  memory_used_mb: number | null
  memory_total_mb: number | null
  memory_percent: number | null
  temperature_c: number | null
  power_w: number | null
  is_training_device: boolean
}

export interface GpuStatus {
  ok: boolean
  error: string | null
  configured_device: number
  gpus: GpuInfo[]
}

export async function getGpuStatus(): Promise<GpuStatus> {
  const res = await fetch(apiUrl('/gpu'))
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function retryJob(jobId: string): Promise<Job> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/retry`), { method: 'POST' })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json()
}

export async function startExtract(jobId: string): Promise<Job> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/extract`), { method: 'POST' })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json()
}

export async function startTrain(jobId: string, mode?: TrainMode): Promise<Job> {
  const q = mode ? `?mode=${encodeURIComponent(mode)}` : ''
  const res = await fetch(apiUrl(`/jobs/${jobId}/train${q}`), { method: 'POST' })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json()
}

export async function getHealth(): Promise<{
  ok: boolean
  train_mode?: TrainMode | string
  available_train_modes?: TrainMode[]
  s20_fisheye_profile?: string | null
  cuda_device?: number
}> {
  const res = await fetch(apiUrl('/health'))
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function resetToExtracted(jobId: string): Promise<Job> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/reset_extracted`), { method: 'POST' })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json()
}

export type LogSource = 'extract' | 'train' | 'mesh' | 'auto'

export interface JobLogs {
  source: 'extract' | 'train' | 'mesh' | null
  available: Array<'extract' | 'train' | 'mesh'>
  text: string
  size: number
  truncated: boolean
  mtime: number | null
  curves: TrainingCurvePoint[]
  curve_stride: number
}

export interface TrainingCurvePoint {
  iteration: number
  psnr: number
  gs_num: number
  gs_loss: number
}

export async function getTrainingCurves(jobId: string, signal: AbortSignal): Promise<TrainingCurvePoint[]> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/training-curves`), { signal, cache: 'no-store' })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

export async function getJobLogs(
  jobId: string,
  source: LogSource = 'auto',
  maxBytes = 200_000,
  signal?: AbortSignal,
): Promise<JobLogs> {
  const res = await fetch(
    apiUrl(`/jobs/${jobId}/logs?source=${encodeURIComponent(source)}&max_bytes=${maxBytes}&include_curves=false`),
    { signal, cache: 'no-store' },
  )
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getInitPoints(
  jobId: string,
  limit = 1_000_000,
): Promise<{
  count: number
  total: number
  stride: number
  positions: number[]
  colors: number[]
}> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/init_points?limit=${limit}`))
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

/** Evenly strided preview of the dense colour cloud: float32 xyz then uint8 rgb per point. */
export async function getColoredCloudPreview(
  jobId: string,
  limit = 2_000_000,
): Promise<{ count: number; total: number; positions: Float32Array; colors: Uint8Array }> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/raw_cloud_preview?limit=${limit}`))
  if (!res.ok) throw new Error(await readApiError(res))
  const buf = await res.arrayBuffer()
  const count = Number(res.headers.get('X-Point-Count') ?? buf.byteLength / 15)
  const total = Number(res.headers.get('X-Point-Total') ?? count)
  return {
    count,
    total,
    positions: new Float32Array(buf, 0, count * 3),
    colors: new Uint8Array(buf, count * 12, count * 3),
  }
}

export async function listVersions(jobId: string): Promise<VersionsList> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/versions`))
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function saveVersion(
  jobId: string,
  ply: Blob,
  note?: string,
  onProgress?: (pct: number, loaded: number, total: number) => void,
): Promise<VersionsList> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', apiUrl(`/jobs/${jobId}/versions`))
    xhr.responseType = 'json'
    xhr.upload.onprogress = (ev) => {
      if (!onProgress) return
      const total = ev.lengthComputable ? ev.total : ply.size
      const loaded = ev.loaded
      const pct = total > 0 ? (loaded / total) * 100 : 0
      onProgress(pct, loaded, total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as VersionsList)
      } else {
        const msg =
          typeof xhr.response === 'object' && xhr.response?.detail
            ? String(xhr.response.detail)
            : xhr.statusText
        reject(new Error(msg || `保存失败 (${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new Error('网络错误'))
    const fd = new FormData()
    fd.append('file', ply, 'edit.ply')
    if (note) fd.append('note', note)
    xhr.send(fd)
  })
}

export async function restoreVersion(jobId: string, versionId: string): Promise<VersionsList> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/versions/${versionId}/restore`), {
    method: 'POST',
  })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json()
}

export async function uploadBag(
  file: File,
  name?: string,
  onProgress?: (pct: number, loaded: number, total: number) => void,
  autoReconstruct = true,
): Promise<Job> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    // 默认走同源 API；如部署到独立上传域名，可用 VITE_UPLOAD_URL 显式覆盖。
    const configured = (import.meta as ImportMeta & { env?: Record<string, string> }).env
      ?.VITE_UPLOAD_URL
    const url = configured ? `${configured.replace(/\/$/, '')}/api/jobs` : apiUrl('/jobs')
    xhr.open('POST', url)
    xhr.responseType = 'json'
    xhr.timeout = 0 // 不限制；GB 级上传可能远超默认超时
    xhr.upload.onprogress = (ev) => {
      if (onProgress) {
        const total = ev.lengthComputable ? ev.total : file.size
        const loaded = ev.loaded
        const pct = total > 0 ? (loaded / total) * 100 : 0
        onProgress(pct, loaded, total)
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as Job)
      } else {
        const msg =
          typeof xhr.response === 'object' && xhr.response?.detail
            ? String(xhr.response.detail)
            : xhr.statusText || `HTTP ${xhr.status}`
        reject(new Error(msg || `上传失败 (${xhr.status})`))
      }
    }
    xhr.onerror = () =>
      reject(new Error('上传连接中断，请检查网络后重试。'))
    xhr.ontimeout = () => reject(new Error('上传超时，请检查网络后重试'))
    const fd = new FormData()
    // The server looks for lower-case extensions when it opens the upload.
    fd.append('file', file, file.name.replace(/\.(bag|zip)$/i, ext => ext.toLowerCase()))
    fd.append('auto_reconstruct', String(autoReconstruct))
    if (name) fd.append('name', name)
    xhr.send(fd)
  })
}

export async function downloadWithProgress(
  url: string,
  filename: string,
  onProgress?: (pct: number, loaded: number, total: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('GET', url)
    xhr.responseType = 'blob'
    xhr.onprogress = (ev) => {
      if (!onProgress) return
      if (ev.lengthComputable) {
        onProgress((ev.loaded / ev.total) * 100, ev.loaded, ev.total)
      } else {
        onProgress(0, ev.loaded, 0)
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        const blob = xhr.response as Blob
        onProgress?.(100, blob.size, blob.size)
        const objectUrl = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = objectUrl
        a.download = filename
        a.click()
        URL.revokeObjectURL(objectUrl)
        resolve()
      } else {
        reject(new Error(`下载失败 (${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new Error('网络错误'))
    xhr.send()
  })
}

export async function loadBlobWithProgress(
  url: string,
  onProgress?: (pct: number, loaded: number, total: number) => void,
  signal?: AbortSignal,
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('GET', url)
    xhr.responseType = 'blob'
    xhr.onprogress = (ev) => {
      const total = ev.lengthComputable ? ev.total : 0
      onProgress?.(total > 0 ? (ev.loaded / total) * 100 : 0, ev.loaded, total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        const blob = xhr.response as Blob
        onProgress?.(100, blob.size, blob.size)
        resolve(blob)
      } else {
        reject(new Error(`场景加载失败 (${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new Error('场景加载网络错误'))
    xhr.onabort = () => reject(new DOMException('Aborted', 'AbortError'))
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException('Aborted', 'AbortError'))
        return
      }
      signal.addEventListener('abort', () => xhr.abort(), { once: true })
    }
    xhr.send()
  })
}

export function plyUrl(jobId: string, cacheKey?: string): string {
  // SuperSplat 编辑器通过 URL 后缀识别格式，必须带 .ply
  const base = apiUrl(`/jobs/${jobId}/point_cloud.ply`)
  return cacheKey ? `${base}?v=${encodeURIComponent(cacheKey)}` : base
}

export function initCloudPlyUrl(jobId: string): string {
  return apiUrl(`/jobs/${jobId}/init_cloud.ply`)
}

export function rawCloudPlyUrl(jobId: string, variant: 'colored' | 'original' = 'colored'): string {
  return apiUrl(`/jobs/${jobId}/raw_cloud.ply?variant=${variant}`)
}

/** Stream matching LOD chunks when available. A restored/edited version may only have a PLY. */
export function streamViewerUrl(job: Job, versionId: string | null, original = false): string {
  const viewer = apiUrl(`/jobs/${job.id}/viewer`)
  const useLod = job.has_viewer_lod && !original
  const params = new URLSearchParams({
    content: useLod ? `${viewer}/lod-meta.json` : plyUrl(job.id, versionId ?? undefined),
    settings: `${viewer}/settings.json`,
    noanim: '1',
  })
  if (!useLod) params.set('modelUp', job.up_axis?.endsWith('Z') ? 'Z' : 'Y')
  return `${import.meta.env.BASE_URL}viewer/index.html?${params}`
}

export type OutlierMethod = 'statistical' | 'radius'

export interface OutlierFilterPayload {
  method?: OutlierMethod
  nb_neighbors?: number
  std_ratio?: number
  radius?: number
  min_neighbors?: number
  backup?: boolean
}

export interface OutlierFilterResult {
  method: string
  input_count: number
  output_count: number
  removed: number
  backup_path: string | null
  params: Record<string, number>
}

export async function filterInitOutliers(
  jobId: string,
  body: OutlierFilterPayload = {},
): Promise<OutlierFilterResult> {
  const res = await fetch(apiUrl(`/jobs/${jobId}/init_cloud/filter_outliers`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      method: 'statistical',
      nb_neighbors: 20,
      std_ratio: 2.0,
      radius: 0.15,
      min_neighbors: 5,
      backup: true,
      ...body,
    }),
  })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

export function downloadUrl(jobId: string): string {
  return apiUrl(`/jobs/${jobId}/download`)
}

export function sceneMeshUrl(jobId: string): string {
  return apiUrl(`/jobs/${jobId}/scene_mesh.ply`)
}

export async function prepareMesh(id: string): Promise<Job> {
  const res = await fetch(apiUrl(`/jobs/${id}/mesh`), {method: 'POST'})
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}
