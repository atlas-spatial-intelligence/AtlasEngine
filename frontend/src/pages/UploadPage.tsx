import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { getHealth, listJobs, thumbnailUrl, uploadBag, type Job } from '../api'
import AppShell from '../components/AppShell'
import Icon from '../components/Icon'
import ProgressBar from '../components/ProgressBar'
import { CorridorCover } from '../components/ScenePreview'
import { formatBytes, isCorridorExample, maxUploadBytes, previewMode } from '../scanner'

function fileStem(file: File) {
  return file.name.replace(/\.(bag|zip)$/i, '')
}

type GalleryState = Job['status'] | 'meshing' | 'meshFailed'

const badgeLabels: Record<GalleryState, string> = {
  queued: '排队中',
  extracting: '解析中',
  extracted: '待训练',
  training: '训练中',
  meshing: '网格中',
  ready: '就绪',
  failed: '失败',
  meshFailed: '网格失败',
}

function resolveState(job: Job): GalleryState {
  if (job.status === 'ready' && job.mesh?.status === 'preparing') return 'meshing'
  if (job.status === 'ready' && job.mesh?.status === 'failed') return 'meshFailed'
  return job.status
}

function isRunning(job: Job) {
  return ['queued', 'extracting', 'training'].includes(job.status) || job.mesh?.status === 'preparing'
}

function isViewable(job: Job) {
  return Boolean(job.has_viewer_lod || (job.status === 'ready' && job.has_ply))
}

function GalleryThumb({ job, state }: { job: Job; state: GalleryState }) {
  const [failed, setFailed] = useState(false)
  const url = thumbnailUrl(job)
  if (url && !failed) {
    return (
      <img
        src={url}
        alt={job.name}
        loading="lazy"
        decoding="async"
        width={320}
        height={320}
        onError={() => setFailed(true)}
      />
    )
  }
  if (isCorridorExample(job.id) && previewMode) return <CorridorCover />
  const pct = ['training', 'extracting'].includes(job.status) ? `${Math.round(job.progress * 100)}%` : null
  return (
    <div className="gallery-placeholder">
      {pct ? (
        <>
          <span className="gallery-placeholder-pct">{pct}</span>
          <span className="gallery-placeholder-note">{badgeLabels[state]}</span>
        </>
      ) : (
        <span className="gallery-placeholder-note">{badgeLabels[state]}</span>
      )}
    </div>
  )
}

export default function UploadPage() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const picker = useRef<HTMLInputElement>(null)
  const uploadDialog = useRef<HTMLDialogElement>(null)
  const confirmUpload = useRef<HTMLDialogElement>(null)

  const [file, setFile] = useState<File | null>(null)
  const [customName, setCustomName] = useState<string | null>(null)
  const [auto, setAuto] = useState(true)
  const [transfer, setTransfer] = useState({ pct: 0, loaded: 0, total: 0 })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [s20, setS20] = useState(false)
  const [jobs, setJobs] = useState<Job[] | null>(null)
  const [jobsError, setJobsError] = useState(false)

  const openUploader = useCallback(() => {
    const el = uploadDialog.current
    if (el && !el.open) el.showModal()
  }, [])

  const closeUploader = useCallback(() => {
    if (busy) return
    uploadDialog.current?.close()
  }, [busy])

  useEffect(() => {
    if (searchParams.get('upload') === '1') {
      openUploader()
      const next = new URLSearchParams(searchParams)
      next.delete('upload')
      setSearchParams(next, { replace: true })
    }
  }, [searchParams, setSearchParams, openUploader])

  useEffect(() => {
    if (previewMode) return
    let active = true
    getHealth().then(health => {
      if (active) setS20(Boolean(health.s20_fisheye_profile))
    }).catch(() => { /* ignore */ })
    return () => { active = false }
  }, [])

  useEffect(() => {
    let active = true
    let timer: number | undefined
    async function refresh() {
      try {
        const data = await listJobs()
        if (!active) return
        data.sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
        setJobs(data)
        setJobsError(false)
        timer = window.setTimeout(refresh, data.some(isRunning) ? 3000 : 15000)
      } catch {
        if (!active) return
        setJobsError(true)
        timer = window.setTimeout(refresh, 10000)
      }
    }
    void refresh()
    return () => {
      active = false
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [])

  const name = customName ?? (file ? fileStem(file) : '')

  const selectFile = useCallback((files: FileList | null) => {
    if (busy || !files?.length) return
    const next = files[0]
    setFile(null)
    if (files.length !== 1) return setError('每次只能上传一份扫描数据，请选择一个文件。')
    if (!/\.(bag|zip)$/i.test(next.name)) return setError('请选择 .bag 文件或包含扫描数据的 .zip 压缩包。')
    if (!next.size) return setError('文件为空，请重新选择。')
    if (next.size > maxUploadBytes) return setError(`文件过大，请选择不超过 ${formatBytes(maxUploadBytes)} 的文件。`)
    setError('')
    setFile(next)
    if (!customName?.trim()) setCustomName(null)
  }, [busy, customName])

  // Dropping a scan archive anywhere on the page opens the upload modal automatically.
  useEffect(() => {
    const onDragOver = (e: DragEvent) => {
      if (e.dataTransfer?.types?.includes('Files')) {
        e.preventDefault()
        openUploader()
      }
    }
    const onDrop = (e: DragEvent) => {
      if (e.dataTransfer?.files?.length) {
        e.preventDefault()
        openUploader()
        selectFile(e.dataTransfer.files)
      }
    }
    window.addEventListener('dragover', onDragOver)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragover', onDragOver)
      window.removeEventListener('drop', onDrop)
    }
  }, [openUploader, selectFile])

  async function sendFile() {
    if (!file || busy) return
    confirmUpload.current?.close()
    setError('')
    setBusy(true)
    setTransfer({ pct: 0, loaded: 0, total: file.size })
    try {
      const job = await uploadBag(file, name.trim() || undefined, (pct, loaded, total) => {
        setTransfer({ pct, loaded, total: total || file.size })
      }, auto)
      uploadDialog.current?.close()
      navigate(`/jobs/${job.id}`)
    } catch (err) {
      setError(err instanceof Error ? err.message : '上传失败，请稍后重试。')
    } finally {
      setBusy(false)
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    if (!file || busy) return
    if (previewMode) confirmUpload.current?.showModal()
    else void sendFile()
  }

  const featured = jobs?.slice(0, 10) ?? []

  return (
    <AppShell onUploadClick={openUploader}>
      <main className="home-shell">
        <section className="home-hero">
          <h1>
            将多传感器扫描转化为<span className="home-hero-accent">三维实景</span>
          </h1>
          <p>
            上传 LiDAR-Visual 扫描数据，自动生成 1 cm 稠密彩色点云、高质量 3DGS 场景与实测表面网格
          </p>
          <button type="button" className="btn-primary home-hero-cta" onClick={openUploader}>
            上传扫描数据
          </button>
        </section>

        <section className="gallery-section" aria-label="最近场景">
          <h2 className="gallery-heading">最近场景</h2>
          {jobsError ? (
            <p className="gallery-empty">
              暂时无法连接后端服务，请确认工作台服务已启动。
            </p>
          ) : featured.length > 0 ? (
            <div className="gallery-grid">
              {featured.map(job => {
                const state = resolveState(job)
                const target = isViewable(job) ? `/viewer/${job.id}` : `/jobs/${job.id}`
                return (
                  <Link key={job.id} to={target} className="gallery-card" title={job.name}>
                    <div className="gallery-thumb">
                      <GalleryThumb key={job.thumbnail_version} job={job} state={state} />
                      {state !== 'ready' && (
                        <span className={`gallery-badge status-${state}`}>
                          {badgeLabels[state]}
                        </span>
                      )}
                    </div>
                    <span className="gallery-caption">{job.name}</span>
                  </Link>
                )
              })}
            </div>
          ) : (
            <p className="gallery-empty">
              {jobs === null ? (
                '正在加载场景…'
              ) : (
                <>
                  暂无重建场景，<button type="button" onClick={openUploader}>上传首份扫描数据</button>即可开始。
                </>
              )}
            </p>
          )}
        </section>

        <section className="workflow-steps" aria-label="工作流程">
          <div className="workflow-step">
            <span className="workflow-icon" aria-hidden="true">
              <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
                <circle cx="12" cy="12" r="9" />
                <circle cx="12" cy="12" r="3" fill="#df2a26" stroke="none" />
              </svg>
            </span>
            <strong>数据采集</strong>
            <p>支持 Livox Mid-360、Avia、SHARE S20 及自定义 ROS 标定设备</p>
          </div>
          <div className="workflow-step">
            <span className="workflow-icon" aria-hidden="true">
              <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 16V4m0 0-4 4m4-4 4 4" />
                <path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
              </svg>
            </span>
            <strong>上传与重建</strong>
            <p>自动完成重力对齐、1 cm 彩色点云、LiDAR 先验 BA 与 3DGS 训练</p>
          </div>
          <div className="workflow-step">
            <span className="workflow-icon" aria-hidden="true">
              <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
                <path d="M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3M1 14h6m2-6h6m2 8h6" />
              </svg>
            </span>
            <strong>预览与导出</strong>
            <p>在线流式漫游 3DGS、点云与实测网格，一键下载标准 PLY</p>
          </div>
        </section>

        <section className="feature-columns" aria-label="核心特性">
          <div className="feature-col">
            <h3>设备无关的重建内核</h3>
            <p>基于标准 COLMAP 与逐帧深度接口，换设备只需切换标定模板即可接入。</p>
          </div>
          <div className="feature-col">
            <h3>统一真实米制坐标</h3>
            <p>自动重力调平与地面归零，点云、3DGS 与实测网格共享同一世界坐标系。</p>
          </div>
          <div className="feature-col">
            <h3>全自动端到端管线</h3>
            <p>从原始扫描包到流式 LOD 场景与表面网格全程自动化，无需人工干预。</p>
          </div>
        </section>

        <footer className="home-footer">
          <span>Atlas Spatial Intelligence · AtlasEngine v0.1</span>
        </footer>
      </main>

      {/* Splatica-style Upload Modal */}
      <dialog
        ref={uploadDialog}
        className="upload-dialog"
        aria-labelledby="upload-modal-heading"
        onCancel={e => {
          if (busy) e.preventDefault()
        }}
        onClick={e => {
          if (e.target === uploadDialog.current) closeUploader()
        }}
      >
        <form onSubmit={submit}>
          <div className="upload-dialog-head">
            <div>
              <h2 id="upload-modal-heading">上传扫描数据</h2>
              <p className="upload-dialog-sub">
                支持 .bag 与 .zip，单个文件最大 {formatBytes(maxUploadBytes)}
              </p>
            </div>
            <button
              type="button"
              className="close-dialog"
              aria-label="关闭上传窗口"
              disabled={busy}
              onClick={closeUploader}
            >
              <Icon name="close" size={18} />
            </button>
          </div>

          <div
            className={`dropzone${dragging ? ' dragging' : ''}${file ? ' has-file' : ''}`}
            onDragOver={e => {
              e.preventDefault()
              if (!busy) setDragging(true)
            }}
            onDragLeave={e => {
              if (!(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))) {
                setDragging(false)
              }
            }}
            onDrop={e => {
              e.preventDefault()
              e.stopPropagation()
              setDragging(false)
              selectFile(e.dataTransfer.files)
            }}
          >
            <input
              ref={picker}
              type="file"
              accept=".bag,.zip"
              disabled={busy}
              aria-label={file ? '更换文件' : '选择文件'}
              aria-describedby="format-hint"
              onChange={e => {
                selectFile(e.target.files)
                e.currentTarget.value = ''
              }}
            />
            <span className="picked-icon">
              <Icon name={file ? 'file' : 'upload'} size={26} />
            </span>
            <strong className="drop-title" title={file?.name}>
              {dragging ? '松开鼠标以选择文件' : file?.name || '将扫描文件拖放到这里'}
            </strong>
            <span id="format-hint">
              {file
                ? formatBytes(file.size)
                : '保留原始相机、激光雷达与 IMU 话题数据'}
            </span>
            {!busy && (
              <span className="file-action">
                <Icon name={file ? 'folder' : 'plus'} size={15} />
                {file ? '更换文件' : '选择文件'}
              </span>
            )}
            {file && !busy && (
              <button
                type="button"
                className="clear-file"
                aria-label="移除文件"
                onClick={e => {
                  e.stopPropagation()
                  setFile(null)
                  setError('')
                  picker.current?.focus()
                }}
              >
                <Icon name="close" size={16} />
              </button>
            )}
          </div>

          <div className="upload-options">
            <label className="name-field">
              <span>场景名称 <small>选填</small></span>
              <input
                type="text"
                value={name}
                disabled={busy}
                placeholder="默认使用文件名"
                onChange={e => setCustomName(e.target.value)}
              />
            </label>

            <label className="mode-card">
              <span className="mode-card-text">
                <strong>自动重建</strong>
                <span id="mode-description" aria-live="polite">
                  {auto ? '解析后自动训练 3DGS 与网格' : '仅解析，手动预览点云后训练'}
                </span>
              </span>
              <input
                type="checkbox"
                role="switch"
                aria-label="自动重建"
                aria-describedby="mode-description"
                checked={auto}
                disabled={busy}
                onChange={e => setAuto(e.target.checked)}
              />
            </label>
          </div>

          {error && (
            <p className="form-error" role="alert">
              <Icon name="info" size={16} />
              {error}
            </p>
          )}

          {busy && (
            <div className="upload-progress">
              <ProgressBar
                value={transfer.pct}
                label="正在上传"
                detail={`${formatBytes(transfer.loaded)} / ${formatBytes(transfer.total)}`}
              />
            </div>
          )}

          <div className="upload-modal-footer">
            {s20 && (
              <p className="preview-hint">
                <Icon name="info" size={14} />当前使用 SHARE S20 标定模板
              </p>
            )}
            {previewMode && (
              <p className="preview-hint">
                <Icon name="info" size={14} />预览环境仅接收文件，暂不解析重建
              </p>
            )}
            <button type="submit" className="btn-grad" disabled={!file || busy}>
              {busy ? '正在上传…' : previewMode ? '确认上传信息' : auto ? '开始重建' : '上传并解析'}
              {!busy && <Icon name="arrow" size={16} />}
            </button>
          </div>
        </form>
      </dialog>

      {previewMode && (
        <dialog ref={confirmUpload} className="scanner-dialog" aria-labelledby="confirm-heading">
          <div className="section-heading">
            <h2 id="confirm-heading">确认上传信息</h2>
            <button type="button" className="close-dialog" aria-label="关闭" onClick={() => confirmUpload.current?.close()}>
              <Icon name="close" size={18} />
            </button>
          </div>
          {file && (
            <dl className="upload-summary">
              <dt>场景名称</dt><dd>{name.trim() || fileStem(file)}</dd>
              <dt>扫描文件</dt><dd>{file.name} · {formatBytes(file.size)}</dd>
              <dt>自动重建</dt><dd>{auto ? '已开启' : '已关闭'}</dd>
            </dl>
          )}
          <p className="preview-note">当前服务器只能接收文件。继续上传会保存文件，但任务会因缺少解析服务而失败。</p>
          <div className="modal-actions">
            <button type="button" className="btn-primary" onClick={() => confirmUpload.current?.close()}>返回修改</button>
            <button type="button" className="btn-ghost" onClick={() => void sendFile()}>仍要上传</button>
          </div>
        </dialog>
      )}
    </AppShell>
  )
}
