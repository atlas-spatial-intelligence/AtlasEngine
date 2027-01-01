import type { Job } from './api'

// The standalone UI preview has the jobs API, but no processing scripts or editor.
export const previewMode = import.meta.env.VITE_SCANNER_PREVIEW === 'true'
export const editorEnabled = !previewMode && import.meta.env.VITE_SCANNER_EDITOR === 'true'
export const maxUploadBytes = Number(import.meta.env.VITE_MAX_UPLOAD_BYTES) || 20 * 1024 ** 3

export function isCorridorExample(_id: string | undefined) {
  return false
}

export function formatBytes(bytes: number): string {
  const unit = bytes < 1024 ? 0 : Math.min(4, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${Number((bytes / 1024 ** unit).toFixed(2))} ${['B', 'KB', 'MB', 'GB', 'TB'][unit]}`
}

export function viewerLinks(job: Job) {
  const path = `/viewer/${job.id}`
  const links = []
  if (job.has_viewer_lod || (job.status === 'ready' && job.has_ply)) {
    links.push({ path: path + '?mode=stream', label: '查看 3DGS', icon: 'cube' as const })
  }
  if (job.has_init_cloud) links.push({ path: path + '?mode=cloud', label: '查看点云', icon: 'scan' as const })
  if (!links.length && job.has_mesh) links.push({ path: path + '?mode=mesh', label: '查看网格', icon: 'cube' as const })
  return links
}
