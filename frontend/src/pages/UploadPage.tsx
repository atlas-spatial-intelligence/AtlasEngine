import { useEffect, useRef, useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { getHealth, uploadBag } from '../api'
import folder from '../assets/upload.svg'
import AppShell from '../components/AppShell'
import Icon from '../components/Icon'
import ProgressBar from '../components/ProgressBar'
import TaskList from '../components/TaskList'
import { formatBytes, maxUploadBytes, previewMode } from '../scanner'

function fileStem(file: File) {
  return file.name.replace(/\.(bag|zip)$/i, '')
}

export default function UploadPage() {
  const navigate = useNavigate()
  const picker = useRef<HTMLInputElement>(null)
  const confirmUpload = useRef<HTMLDialogElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [customName, setCustomName] = useState<string | null>(null)
  const [auto, setAuto] = useState(true)
  const [transfer, setTransfer] = useState({ pct: 0, loaded: 0, total: 0 })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [s20, setS20] = useState(false)
  useEffect(() => {
    if (previewMode) return
    let active = true
    getHealth().then(health => {
      if (active) setS20(Boolean(health.s20_fisheye_profile))
    }).catch(() => { /* The task list shows any connection error. */ })
    return () => { active = false }
  }, [])
  const name = customName ?? (file ? fileStem(file) : '')

  function selectFile(files: FileList | null) {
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
  }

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

  return (
    <AppShell>
      <main className="workspace">
        <div className="workspace-intro">
          <h1>三维重建工作台</h1>
          <p>上传扫描数据，生成可交互的三维场景。</p>
        </div>

        <form className="scene-form" onSubmit={submit}>
          <section className="surface upload-panel" aria-labelledby="upload-heading">
            <h2 id="upload-heading"><Icon name="upload" size={22} />上传扫描数据</h2>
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
                setDragging(false)
                selectFile(e.dataTransfer.files)
              }}
            >
              <input ref={picker} type="file" accept=".bag,.zip" disabled={busy}
                aria-label={file ? '更换文件' : '选择文件'} aria-describedby="format-hint"
                onChange={e => {
                  selectFile(e.currentTarget.files)
                  e.currentTarget.value = ''
                }} />
              {file
                ? <span className="picked-icon"><Icon name="file" size={37} /></span>
                : <img className="folder" src={folder} alt="" draggable="false" />}
              <strong className="drop-title" title={file?.name}>
                {dragging ? '松开鼠标，选择文件' : file?.name || '将扫描文件拖放到这里'}
              </strong>
              <span id="format-hint">
                {file ? formatBytes(file.size) : <>支持 .bag 和 .zip，单个文件最大 <span>{formatBytes(maxUploadBytes)}</span></>}
              </span>
              {!busy && (
                <span className={`file-action ${file ? 'replace' : ''}`}>
                  <Icon name={file ? 'folder' : 'plus'} size={17} />{file ? '更换文件' : '选择文件'}
                </span>
              )}
              {file && !busy && (
                <button type="button" className="clear-file" aria-label="移除文件" onClick={() => {
                  setFile(null)
                  setError('')
                  picker.current?.focus()
                }}><Icon name="close" /></button>
              )}
            </div>
            {error && <p className="form-error" role="alert"><Icon name="info" />{error}</p>}
            {busy && <ProgressBar value={transfer.pct} label="正在上传"
              detail={`${formatBytes(transfer.loaded)} / ${formatBytes(transfer.total)}`} />}
          </section>

          <section className="surface scene-settings" aria-labelledby="settings-heading">
            <h2 id="settings-heading"><Icon name="sliders" size={21} />场景设置</h2>
            <label className="name-field">
              <span>场景名称 <small>选填</small></span>
              <input type="text" value={name} disabled={busy} placeholder="默认使用文件名"
                onChange={e => setCustomName(e.target.value)} />
            </label>
            <label className="mode-field">
              <span>自动重建</span>
              <input type="checkbox" role="switch" aria-label="自动重建" aria-describedby="mode-description"
                checked={auto} disabled={busy} onChange={e => setAuto(e.target.checked)} />
            </label>
            <p id="mode-description" aria-live="polite">{auto
              ? '解析后自动生成 3DGS 场景和网格。'
              : '仅解析数据，可在任务详情中预览点云并手动开始训练。'}</p>
            <div className="submit-area">
              {s20 && <p className="preview-hint"><Icon name="info" size={15} />当前使用 SHARE S20 标定，请上传原始采集包。</p>}
              {previewMode && <p className="preview-hint"><Icon name="info" size={15} />预览环境仅接收文件，暂不解析和重建。</p>}
              <button type="submit" className="btn-primary" disabled={!file || busy}>
                {busy ? '正在上传…' : previewMode ? '确认上传信息' : auto ? '开始重建' : '上传并解析'}
                {!busy && <Icon name="arrow" />}
              </button>
            </div>
          </section>
        </form>
        <TaskList recent />

        {previewMode && <dialog ref={confirmUpload} className="scanner-dialog" aria-labelledby="confirm-heading">
          <div className="section-heading">
            <h2 id="confirm-heading">确认上传信息</h2>
            <button type="button" className="close-dialog" aria-label="关闭" onClick={() => confirmUpload.current?.close()}>
              <Icon name="close" />
            </button>
          </div>
          {file && <dl className="upload-summary">
            <dt>场景名称</dt><dd>{name.trim() || fileStem(file)}</dd>
            <dt>扫描文件</dt><dd>{file.name} · {formatBytes(file.size)}</dd>
            <dt>自动重建</dt><dd>{auto ? '已开启' : '已关闭'}</dd>
          </dl>}
          <p className="preview-note">当前服务器只能接收文件。继续上传会保存文件，但任务会因缺少解析服务而失败。</p>
          <div className="modal-actions">
            <button type="button" className="btn-primary" onClick={() => confirmUpload.current?.close()}>返回修改</button>
            <button type="button" className="btn-ghost" onClick={() => void sendFile()}>仍要上传</button>
          </div>
        </dialog>}
      </main>
    </AppShell>
  )
}
