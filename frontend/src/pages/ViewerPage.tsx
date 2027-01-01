import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import {
  downloadUrl,
  downloadWithProgress,
  getJob,
  loadBlobWithProgress,
  listJobs,
  listVersions,
  plyUrl,
  streamViewerUrl,
  restoreVersion,
  saveVersion,
  type Job,
  type PlyVersion,
} from '../api'
import AppShell, { BrandMark } from '../components/AppShell'
import { editorEnabled, formatBytes, isCorridorExample, previewMode } from '../scanner'
import PointCloudViewer from '../components/PointCloudViewer'
import MeshViewer from '../components/MeshViewer'
import ProgressBar from '../components/ProgressBar'

/** Jobs with something to show: a trained scene, or at least the extracted point cloud. */
const isViewable = (j: Job) => (j.status === 'ready' && j.has_ply) || Boolean(j.has_init_cloud || j.has_mesh || j.has_viewer_lod)

type ViewMode = 'splat' | 'stream' | 'cloud' | 'mesh'
const readMode = (value: string | null): ViewMode =>
  value === 'cloud' || value === 'mesh' || value === 'splat' ? value : 'stream'

function formatTime(iso: string): string {
  try {
    const d = new Date(iso)
    return d.toLocaleString('zh-CN', { hour12: false })
  } catch {
    return iso
  }
}

function sourceLabel(source: string): string {
  switch (source) {
    case 'training':
      return '训练'
    case 'baseline':
      return '基线'
    case 'user':
      return '编辑'
    case 'restore':
      return '回滚'
    case 'v5_instant_11ep_c7':
      return 'V5 快速融合 (11ep)'
    case 'v4_hybrid_mcmc_sad5mm':
      return 'V4 极致质量 (20ep)'
    case '3dgut_default':
      return '3DGUT + 梯度增密'
    case '3dgut_mcmc':
      return '3DGUT + MCMC'
    default:
      return source
  }
}

function exportPlyFromEditor(iframe: HTMLIFrameElement, timeoutMs = 120_000): Promise<ArrayBuffer> {
  const win = iframe.contentWindow
  if (!win) return Promise.reject(new Error('编辑器尚未就绪'))

  const requestId = `export-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`

  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      window.removeEventListener('message', onMessage)
      reject(new Error('导出超时，请稍后重试'))
    }, timeoutMs)

    function onMessage(event: MessageEvent) {
      const data = event.data
      if (!data || data.type !== 'scanner:export-ply-result' || data.requestId !== requestId) {
        return
      }
      window.clearTimeout(timer)
      window.removeEventListener('message', onMessage)
      if (!data.ok || !data.buffer) {
        reject(new Error(data.error || '导出失败'))
        return
      }
      resolve(data.buffer as ArrayBuffer)
    }

    window.addEventListener('message', onMessage)
    win.postMessage({ type: 'scanner:export-ply', requestId }, '*')
  })
}

export default function ViewerPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const iframeRef = useRef<HTMLIFrameElement>(null)
  const [jobs, setJobs] = useState<Job[]>([])
  const [job, setJob] = useState<Job | null>(null)
  const [versions, setVersions] = useState<PlyVersion[]>([])
  const [currentVersionId, setCurrentVersionId] = useState<string | null>(null)
  const [reloadKey, setReloadKey] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [shotMsg, setShotMsg] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [dlBusy, setDlBusy] = useState(false)
  const [dlPct, setDlPct] = useState(0)
  const [dlLoaded, setDlLoaded] = useState(0)
  const [dlTotal, setDlTotal] = useState(0)
  const [saveBusy, setSaveBusy] = useState(false)
  const [restoreBusy, setRestoreBusy] = useState(false)
  const [transferLabel, setTransferLabel] = useState('下载进度')
  const [sceneObjectUrl, setSceneObjectUrl] = useState('')
  const [sceneFilename, setSceneFilename] = useState('scene.ply')
  const [sceneLoadPhase, setSceneLoadPhase] = useState<
    'idle' | 'downloading' | 'parsing' | 'ready' | 'error'
  >('idle')
  const [sceneLoadPct, setSceneLoadPct] = useState(0)
  const [sceneLoaded, setSceneLoaded] = useState(0)
  const [sceneTotal, setSceneTotal] = useState(0)
  const initialMode = readMode(searchParams.get('mode'))
  const [viewMode, setViewMode] = useState<ViewMode>(initialMode)

  useEffect(() => {
    setViewMode(readMode(searchParams.get('mode')))
  }, [id, searchParams])

  const setMode = (mode: ViewMode) => {
    setViewMode(mode)
    const next = new URLSearchParams(searchParams)
    if (mode !== 'stream') next.set('mode', mode)
    else next.delete('mode')
    setSearchParams(next, { replace: true })
  }

  const applyVersions = useCallback(
    (
      list: { current_version_id: string | null; versions: PlyVersion[] },
      opts?: { remount?: boolean },
    ) => {
      setVersions(list.versions)
      setCurrentVersionId(list.current_version_id)
      const cur = list.versions.find((v) => v.is_current) ?? list.versions[0]
      if (!cur) return
      setReloadKey((prev) => {
        if (opts?.remount === false) {
          return prev || cur.id
        }
        return cur.id
      })
    },
    [],
  )

  const refresh = useCallback(async () => {
    const [all, current] = await Promise.all([
      listJobs(),
      id ? getJob(id) : Promise.resolve(null),
    ])
    setJobs(all.filter(isViewable))
    setJob(current)
    if (id && current?.status === 'ready' && current.has_ply) {
      const vers = await listVersions(id)
      applyVersions(vers, { remount: true })
    } else {
      setVersions([])
      setCurrentVersionId(null)
    }
  }, [id, applyVersions])

  useEffect(() => {
    let alive = true
    setLoading(true)
    refresh()
      .then(() => {
        if (alive) setError(null)
      })
      .catch((e) => {
        if (alive) setError(e instanceof Error ? e.message : String(e))
      })
      .finally(() => {
        if (alive) setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [refresh])

  // Viewer 可能在训练期间保持打开。定时同步任务与版本列表，确保后端
  // 归档新 PLY 后无需手动刷新页面；版本 ID 未变化时不会重新下载模型。
  useEffect(() => {
    let stopped = false
    let timer: number | undefined

    const poll = async () => {
      try {
        await refresh()
        if (!stopped) setError(null)
      } catch (e) {
        if (!stopped) setError(e instanceof Error ? e.message : String(e))
      } finally {
        if (!stopped) timer = window.setTimeout(poll, 5000)
      }
    }

    timer = window.setTimeout(poll, 5000)
    return () => {
      stopped = true
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [refresh])

  const canShowCloud = Boolean(job?.has_init_cloud)
  const canShowMesh = Boolean(job?.has_mesh)
  const canViewScene = Boolean(job?.has_viewer_lod || (job?.status === 'ready' && job.has_ply))
  const original = Boolean(job?.has_ply && (searchParams.get('quality') === 'original' || !job.has_viewer_lod))
  const changeQuality = (value: string) => {
    const next = new URLSearchParams(searchParams)
    if (value === 'original') next.set('quality', 'original')
    else next.delete('quality')
    setSearchParams(next, { replace: true })
  }
  const canEdit = Boolean(editorEnabled && !isCorridorExample(id) && job?.status === 'ready' && job.has_ply && job.mesh?.status !== 'preparing')
  const mode: ViewMode =
    viewMode === 'mesh' && canShowMesh ? 'mesh'
      : viewMode === 'cloud' && canShowCloud ? 'cloud'
        : viewMode === 'splat' && canEdit ? 'splat'
          : canViewScene ? 'stream' : canShowCloud ? 'cloud' : canShowMesh ? 'mesh' : 'stream'
  const currentVersion =
    versions.find((version) => version.id === currentVersionId) ??
    versions.find((version) => version.is_current) ??
    null
  const sceneMetaRef = useRef({
    size: currentVersion?.size_bytes ?? job?.ply_size_bytes ?? 0,
    filename: currentVersion?.filename || job?.ply_filename || `${job?.name ?? id ?? 'scene'}.ply`,
  })
  sceneMetaRef.current = {
    size: currentVersion?.size_bytes ?? job?.ply_size_bytes ?? 0,
    filename: currentVersion?.filename || job?.ply_filename || `${job?.name ?? id ?? 'scene'}.ply`,
  }

  useEffect(() => {
    if (!id || !canEdit || !reloadKey || mode !== 'splat') {
      setSceneObjectUrl('')
      setSceneLoadPhase('idle')
      return
    }

    const controller = new AbortController()
    let objectUrl = ''
    const sceneMeta = sceneMetaRef.current
    setSceneLoadPhase('downloading')
    setSceneLoadPct(0)
    setSceneLoaded(0)
    setSceneTotal(sceneMeta.size)
    setSceneObjectUrl('')
    setSceneFilename(sceneMeta.filename)
    setError(null)

    loadBlobWithProgress(
      plyUrl(id, reloadKey),
      (pct, loaded, total) => {
        setSceneLoadPct(pct)
        setSceneLoaded(loaded)
        setSceneTotal(total || sceneMeta.size)
      },
      controller.signal,
    )
      .then((blob) => {
        if (controller.signal.aborted) return
        objectUrl = URL.createObjectURL(blob)
        setSceneObjectUrl(objectUrl)
        setSceneLoaded(blob.size)
        setSceneTotal(blob.size)
        setSceneLoadPct(100)
        setSceneLoadPhase('parsing')
      })
      .catch((e) => {
        if (e instanceof DOMException && e.name === 'AbortError') return
        setSceneLoadPhase('error')
        setError(e instanceof Error ? e.message : String(e))
      })

    return () => {
      controller.abort()
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [id, canEdit, reloadKey, mode])

  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.source !== iframeRef.current?.contentWindow) return
      if (event.data?.type === 'scanner:scene-ready') {
        setSceneLoadPhase('ready')
      } else if (event.data?.type === 'scanner:scene-load-error') {
        setSceneLoadPhase('error')
        setError(event.data.error || 'SuperSplat 解析场景失败')
      }
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [])

  // 浏览与编辑共用同一 SuperSplat 实例；保存/回滚后用 reloadKey 强制刷新 PLY
  const frameSrc = useMemo(() => {
    if (!id || !canEdit || !sceneObjectUrl) return ''
    const load = encodeURIComponent(sceneObjectUrl)
    const suffix = sceneFilename.endsWith('.compressed.ply') ? '.compressed.ply' : '.ply'
    const filename = encodeURIComponent(`${job?.name ?? id}${suffix}`)
    return `${import.meta.env.BASE_URL}editor/index.html?load=${load}&filename=${filename}`
  }, [id, canEdit, job?.name, sceneFilename, sceneObjectUrl])

  const onSceneChange = (nextId: string) => {
    navigate(`/viewer/${nextId}`)
  }

  const onDownload = async () => {
    if (!id || !job) return
    setDlBusy(true)
    setTransferLabel('下载进度')
    setDlPct(0)
    setDlLoaded(0)
    setDlTotal(0)
    setShotMsg(null)
    try {
      const suffix = currentVersion?.filename.endsWith('.compressed.ply') ? '.compressed.ply' : '.ply'
      await downloadWithProgress(
        downloadUrl(id),
        `${job.name}_point_cloud${suffix}`,
        (p, l, t) => {
          setDlPct(p)
          setDlLoaded(l)
          setDlTotal(t)
        },
      )
      setShotMsg('下载完成')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setDlBusy(false)
    }
  }

  const onSaveToServer = async () => {
    if (!id || !job) return
    const iframe = iframeRef.current
    if (!iframe) {
      setError('编辑器尚未加载')
      return
    }
    setSaveBusy(true)
    setError(null)
    setShotMsg(null)
    setTransferLabel('保存上传')
    setDlPct(0)
    setDlLoaded(0)
    setDlTotal(0)
    try {
      const buffer = await exportPlyFromEditor(iframe)
      const blob = new Blob([new Uint8Array(buffer)], { type: 'application/octet-stream' })
      setDlBusy(true)
      const list = await saveVersion(id, blob, '编辑保存', (p, l, t) => {
        setDlPct(p)
        setDlLoaded(l)
        setDlTotal(t)
      })
      applyVersions(list, { remount: false })
      setShotMsg(`已保存到服务器（${list.versions[0]?.filename ?? '新版本'}）`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setSaveBusy(false)
      setDlBusy(false)
    }
  }

  const onRestore = async (versionId: string) => {
    if (!id || versionId === currentVersionId) return
    if (!window.confirm('回滚到该历史版本？当前编辑器中未保存的修改将丢失。')) return
    setRestoreBusy(true)
    setError(null)
    setShotMsg(null)
    try {
      const list = await restoreVersion(id, versionId)
      applyVersions(list, { remount: true })
      setShotMsg('已回滚到所选版本')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setRestoreBusy(false)
    }
  }

  const onScreenshot = useCallback(() => {
    setShotMsg(null)
    const iframe = iframeRef.current
    if (!iframe) return
    try {
      const doc = iframe.contentDocument || iframe.contentWindow?.document
      if (!doc) {
        setShotMsg('无法访问画布')
        return
      }
      const canvases = Array.from(doc.querySelectorAll('canvas')) as HTMLCanvasElement[]
      const canvas = canvases.sort((a, b) => b.width * b.height - a.width * a.height)[0]
      if (!canvas) {
        setShotMsg('未找到渲染画布，请稍候再试')
        return
      }
      const url = canvas.toDataURL('image/png')
      const a = document.createElement('a')
      a.href = url
      a.download = `${job?.name ?? id}_screenshot.png`
      a.click()
      setShotMsg('截图已下载')
    } catch (e) {
      setShotMsg(e instanceof Error ? e.message : '截图失败')
    }
  }, [job?.name, id])

  // The open job is always listed, so the select never falls back to showing another scene.
  const selectJobs = job && !jobs.some((j) => j.id === job.id) ? [job, ...jobs] : jobs
  const busy = saveBusy || restoreBusy || dlBusy

  return (
    <AppShell bare>
      <div className={mode === 'splat' ? 'viewer-toolbar' : 'viewer-toolbar browse-toolbar'}>
        <Link to="/" className="viewer-brand" aria-label="返回 AtlasEngine 首页">
          <BrandMark compact />
          <span>AtlasEngine</span>
        </Link>

        <label className="field">
          <select
            aria-label="场景"
            value={id ?? ''}
            onChange={(e) => onSceneChange(e.target.value)}
            disabled={selectJobs.length === 0}
          >
            {selectJobs.length === 0 && <option value="">暂无就绪场景</option>}
            {selectJobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.name}
              </option>
            ))}
          </select>
        </label>

        <div className="view-mode-tabs" role="tablist" aria-label="可视化模式">
          <button type="button" role="tab"
            className={mode === 'stream' ? 'active' : ''}
            aria-selected={mode === 'stream'} disabled={!canViewScene}
            title={canViewScene ? '浏览高斯重建场景' : '训练完成后可浏览 3DGS'}
            onClick={() => setMode('stream')}>3DGS</button>
          <button
            type="button"
            role="tab"
            className={mode === 'cloud' ? 'active' : ''}
            aria-selected={mode === 'cloud'}
            disabled={!canShowCloud}
            title={canShowCloud ? '查看解析融合点云' : '该任务无融合点云'}
            onClick={() => setMode('cloud')}
          >
            点云
          </button>
          {canShowMesh && <button type="button" role="tab"
            className={mode === 'mesh' ? 'active' : ''}
            aria-selected={mode === 'mesh'}
            onClick={() => setMode('mesh')}>网格</button>}
          {canEdit && <button type="button" role="tab"
            className={mode === 'splat' ? 'active' : ''}
            aria-selected={mode === 'splat'}
            onClick={() => setMode('splat')}>编辑</button>}
        </div>

        {mode === 'splat' && (
          <label className="field field-history">
            <select
              aria-label="历史版本"
              value={currentVersionId ?? ''}
              onChange={(e) => {
                const vid = e.target.value
                if (vid) void onRestore(vid)
              }}
              disabled={!canEdit || versions.length === 0 || restoreBusy || saveBusy}
            >
              {versions.length === 0 && <option value="">暂无历史</option>}
              {versions.map((v) => (
                <option key={v.id} value={v.id}>
                  {sourceLabel(v.source)} · {formatTime(v.created_at)}
                  {` · ${formatBytes(v.size_bytes)}`}
                  {v.note ? ` · ${v.note}` : ''}
                  {v.is_current ? '（当前）' : ''}
                </option>
              ))}
            </select>
          </label>
        )}

        {mode === 'stream' && job?.has_viewer_lod && job.has_ply && (
          <div className="quality-seg" role="group" aria-label="3DGS 画质">
            <button
              type="button"
              className={!original ? 'active' : ''}
              aria-pressed={!original}
              onClick={() => changeQuality('stream')}
            >
              流式
            </button>
            <button
              type="button"
              className={original ? 'active' : ''}
              aria-pressed={original}
              title={job.ply_size_bytes ? `原始画质加载完整模型（${formatBytes(job.ply_size_bytes)}）` : '加载原始画质'}
              onClick={() => changeQuality('original')}
            >
              原画
            </button>
          </div>
        )}

        {mode === 'splat' && currentVersion && (
          <span className="scene-size-chip" title={currentVersion.filename}>
            {currentVersion.filename.endsWith('.compressed.ply') ? '压缩 PLY' : 'PLY'} ·{' '}
            {formatBytes(currentVersion.size_bytes)}
          </span>
        )}

        <div className="toolbar-actions">
          {id && mode === 'stream' && job?.has_ply && <a className="btn-ghost scene-download" href={plyUrl(id)} download>下载 PLY</a>}
          {id && mode !== 'splat' && <Link to={`/jobs/${id}`} className="btn-primary-sm">任务详情</Link>}
          {mode === 'splat' && (
            <>
              <button
                type="button"
                className="btn-primary-sm"
                onClick={() => void onSaveToServer()}
                disabled={!canEdit || busy}
              >
                {saveBusy ? '保存中…' : '保存到服务器'}
              </button>
              <button type="button" className="btn-ghost" onClick={() => void onDownload()} disabled={!canEdit || busy}>
                {dlBusy && transferLabel === '下载进度' ? '下载中…' : '下载 PLY'}
              </button>
              <button type="button" className="btn-ghost" onClick={onScreenshot} disabled={!canEdit || busy}>
                截图
              </button>
            </>
          )}
        </div>

        {shotMsg && <span className="toast ok">{shotMsg}</span>}
        {error && <span className="toast err">{error}</span>}
      </div>

      {dlBusy && (
        <div className="transfer-bar">
          <ProgressBar
            value={dlPct}
            label={transferLabel}
            detail={
              dlTotal > 0
                ? `${formatBytes(dlLoaded)} / ${formatBytes(dlTotal)}`
                : `${formatBytes(dlLoaded)}`
            }
            indeterminate={dlTotal <= 0 && dlLoaded > 0 && dlPct < 100}
          />
        </div>
      )}

      {mode === 'splat' && (sceneLoadPhase === 'downloading' || sceneLoadPhase === 'parsing') && (
        <div className="transfer-bar scene-load-bar">
          <ProgressBar
            value={sceneLoadPhase === 'downloading' ? sceneLoadPct : 100}
            label={sceneLoadPhase === 'downloading' ? '加载场景文件' : '解析高斯并上传 GPU'}
            detail={
              sceneLoadPhase === 'downloading'
                ? sceneTotal > 0
                  ? `${formatBytes(sceneLoaded)} / ${formatBytes(sceneTotal)}`
                  : formatBytes(sceneLoaded)
                : `${formatBytes(sceneTotal)} · 文件下载完成`
            }
            indeterminate={sceneLoadPhase === 'parsing' || (sceneTotal <= 0 && sceneLoaded > 0)}
          />
        </div>
      )}

      <div className="viewer-frame">
        {loading ? (
          <div className="viewer-placeholder">
            <p>加载中…</p>
          </div>
        ) : !id || !job || job.id !== id || (mode === 'stream' && !canViewScene) || (mode === 'splat' && !canEdit) ? (
          <div className="viewer-placeholder">
            <p>{previewMode ? '该任务暂无可在线浏览的点云或网格。' : '该场景尚未就绪。'}</p>
            <Link to="/jobs">返回任务列表</Link>
          </div>
        ) : mode === 'stream' ? (
          <iframe
            key={`${id}-${original ? 'original' : 'stream'}-${currentVersionId ?? ''}`}
            title="3DGS 场景"
            src={streamViewerUrl(job, currentVersionId, original)}
            allow="fullscreen; xr-spatial-tracking"
          />
        ) : mode === 'mesh' ? (
          <MeshViewer jobId={id} upAxis={job.up_axis === 'Y' || job.up_axis === '+Y' ? 'Y' : 'Z'} />
        ) : mode === 'cloud' ? (
          <PointCloudViewer
            key={id}
            jobId={id}
            readOnly={job.status !== 'extracted'}
            hasRawCloud={job?.has_raw_cloud}
            hasColoredRawCloud={job?.has_colored_raw_cloud}
            variant="fill"
            title="融合点云"
            subtitle="拖动旋转 · 双指或滚轮缩放 · 右键平移"
          />
        ) : !sceneObjectUrl ? (
          <div className="viewer-placeholder">
            <p>{sceneLoadPhase === 'error' ? '场景加载失败' : '正在下载场景文件…'}</p>
          </div>
        ) : (
          <iframe
            key={`${id}-${reloadKey}`}
            ref={iframeRef}
            title="SuperSplat"
            src={frameSrc}
            allow="fullscreen; xr-spatial-tracking"
          />
        )}
      </div>
    </AppShell>
  )
}
