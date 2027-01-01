import { lazy, memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  getHealth,
  prepareMesh,
  getJob,
  getJobLogs,
  getTrainingCurves,
  plyUrl,
  resetToExtracted,
  retryJob,
  startExtract,
  startTrain,
  type Job,
  type JobLogs,
  type LogSource,
  type TrainingCurvePoint,
  type TrainMode,
} from '../api'
import AppShell from '../components/AppShell'
import GpuMonitorPanel from '../components/GpuMonitorPanel'
import TaskList from '../components/TaskList'
import Icon from '../components/Icon'
import ScenePreview from '../components/ScenePreview'
import { formatBytes, isCorridorExample, viewerLinks, previewMode } from '../scanner'
import ProgressBar from '../components/ProgressBar'

const PointCloudViewer = lazy(() => import('../components/PointCloudViewer'))

function MeshStatus({ job }: { job: Job }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const mesh = job.mesh
  const canGenerate = !previewMode && !isCorridorExample(job.id) && job.status === 'ready' && mesh?.status !== 'preparing'
  if (job.status !== 'ready' || (!mesh && !job.has_mesh && !canGenerate)) return null
  const labels: Record<string, string> = {
    preflight: '检查输入',
    mesh: '正在生成网格',
    ready: '网格已就绪',
    input_quality: '等待生成网格',
  }
  const state = mesh?.status === 'failed' ? '网格生成失败'
    : job.has_mesh ? '网格已就绪' : mesh ? labels[mesh.stage] || mesh.stage : '暂未生成网格'

  async function generate() {
    setBusy(true)
    setError('')
    try {
      await prepareMesh(job.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : '网格请求失败，请稍后重试。')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="mesh-status" aria-label="网格模型">
      <strong>{state}</strong>
      {job.has_mesh && <Link to={`/viewer/${job.id}?mode=mesh`}>查看网格</Link>}
      {canGenerate && <button type="button" className="btn-ghost" disabled={busy} onClick={generate}>
        {busy ? '正在提交…' : job.has_mesh ? '重新生成网格' : '生成网格'}
      </button>}
      {mesh?.error && <p className="error">{mesh.error}</p>}
      {mesh?.quality?.warnings?.map(w => <p className="muted" key={w}>{w}</p>)}
      {error && <p className="error" role="alert">{error}</p>}
    </section>
  )
}

function isTrainMode(v: unknown): v is TrainMode {
  return (
    v === 'v5_instant_11ep_c7' ||
    v === 'v4_hybrid_mcmc_sad5mm' ||
    v === '3dgut_default' ||
    v === '3dgut_mcmc'
  )
}

function statusLabel(s: string, trainMode?: string | null) {
  const trainingLabel =
    trainMode === 'v5_instant_11ep_c7'
      ? 'V5 快速融合训练'
      : trainMode === 'v4_hybrid_mcmc_sad5mm'
        ? 'V4 极致质量训练'
        : trainMode === '3dgut_default'
          ? '3DGUT 梯度增密训练'
          : trainMode === '3dgut_mcmc'
            ? '3DGUT + MCMC 训练'
            : '训练中'
  const map: Record<string, string> = {
    queued: '排队中',
    extracting: '解析中',
    extracted: '解析完成',
    training: trainingLabel,
    ready: '重建完成',
    failed: '失败',
  }
  return map[s] ?? s
}

function trainModeLabel(mode: TrainMode | string | null | undefined): string {
  if (mode === 'v5_instant_11ep_c7') return 'V5 快速融合 · 11 轮'
  if (mode === 'v4_hybrid_mcmc_sad5mm') return 'V4 极致质量 · 20 轮'
  if (mode === '3dgut_default') return '3DGUT + 梯度增密'
  if (mode === '3dgut_mcmc') return '3DGUT + MCMC'
  if (mode === 'edgs') return 'EDGS'
  return mode ?? ''
}

function trainModeDescription(mode: TrainMode): string {
  if (mode === 'v5_instant_11ep_c7') {
    return '推荐默认：InstantGS 多分辨率渐进 (4×→2×→1×) + 真批渲染 C=8→7 + Thin-Shell + LiDAR Planes v2 + Hybrid MCMC（11ep 快速高质量档）。'
  }
  if (mode === 'v4_hybrid_mcmc_sad5mm') {
    return '极致画质与几何档：全分辨率 20ep + Thin-Shell + LiDAR Planes v2 + PPISP/Bilagrid + 两阶段 Hybrid MCMC（SAD 5mm）。'
  }
  if (mode === '3dgut_default') return '经典 3DGUT 渲染，梯度分裂、克隆和剪枝，使用实测 LiDAR 深度监督。'
  return '经典 3DGUT + MCMC，使用实测 LiDAR 深度监督。'
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleString('zh-CN', { hour12: false })
  } catch {
    return iso
  }
}

const stageLabels: Record<string, string> = {
  queued: '等待处理', sensor_preflight: '检查传感器与标定', extracting: '计算轨迹并提取图像',
  dense_cloud: '生成稠密点云', lidar_prior_ba: '优化相机位姿', colmap_pose_refine: '优化相机位姿',
  normalize_coordinates: '对齐场景坐标', colorize_cloud: '点云着色', rebuild_lidar_depths: '计算激光深度',
  dynamic_masks: '过滤动态物体', input_quality: '检查训练数据', train_queued: '等待训练',
  v4_v5_prep: '准备深度与平面数据', viewer_lod: '生成 3DGS 浏览文件',
}

function PipelineSteps({ job }: { job: Job }) {
  const auto = job.auto_reconstruct && job.status !== 'extracted'
  const steps = auto ? ['排队', '解析', '训练 3DGS', '生成网格', '完成'] : ['排队', '解析', '待训练', '训练 3DGS', '完成']
  const meshFailed = job.status === 'ready' && job.mesh?.status === 'failed'
  let curIdx = ['queued', 'extracting', 'extracted', 'training', 'ready'].indexOf(job.status)
  if (auto && job.status === 'training') curIdx = 2
  if (auto && job.status === 'ready' && (meshFailed || job.mesh?.status === 'preparing')) curIdx = 3
  if (job.status === 'failed') {
    if (job.progress >= 0.4 || job.stage === 'training' || job.stage === 'train_queued') curIdx = auto ? 2 : 3
    else if (job.stage === 'extract_done') curIdx = 2
    else if (job.stage.includes('extract') || job.progress >= 0.1) curIdx = 1
    else curIdx = 0
  }

  return (
    <ol className="pipeline-steps pipeline-steps-5" aria-label="处理阶段">
      {steps.map((step, idx) => {
        let state: 'done' | 'active' | 'todo' | 'fail' = 'todo'
        if ((job.status === 'failed' || meshFailed) && idx === curIdx) state = 'fail'
        else if (idx < curIdx) state = 'done'
        else if (idx === curIdx) state = 'active'
        return (
          <li key={step} className={`pipeline-step state-${state}`}>
            <span className="step-dot" />
            <span className="step-label">{step}</span>
          </li>
        )
      })}
    </ol>
  )
}

export function JobsPage() {
  return (
    <AppShell>
      <main className="workspace tasks-page">
        <div className="tasks-intro">
          <h1>任务列表</h1>
          <Link className="btn-primary" to="/"><Icon name="plus" />新建场景</Link>
        </div>
        <TaskList />
      </main>
    </AppShell>
  )
}

type CurveKey = 'psnr' | 'gs_num' | 'gs_loss'

const trendWindow = 30

function formatCurveValue(value: number, key: CurveKey): string {
  if (key === 'gs_num') {
    if (Math.abs(value) >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`
    if (Math.abs(value) >= 1_000) return `${(value / 1_000).toFixed(1)}K`
    return value.toFixed(0)
  }
  return value.toFixed(key === 'psnr' ? 2 : 4)
}

function TrainingCurveChart({
  title,
  metric,
  points,
}: {
  title: string
  metric: CurveKey
  points: TrainingCurvePoint[]
}) {
  const width = 360
  const height = 150
  const left = 50
  const right = 12
  const top = 16
  const bottom = 28
  const latest = points.at(-1)!
  const maxIteration = Math.max(latest.iteration, 1)
  let minValue = Infinity
  let maxValue = -Infinity
  for (const point of points) {
    minValue = Math.min(minValue, point[metric])
    maxValue = Math.max(maxValue, point[metric])
  }
  const padding = maxValue === minValue ? Math.max(Math.abs(maxValue) * 0.05, 0.01) : (maxValue - minValue) * 0.08
  minValue = minValue >= 0 ? Math.max(0, minValue - padding) : minValue - padding
  maxValue += padding
  const x = (iteration: number) => left + (iteration / maxIteration) * (width - left - right)
  const y = (value: number) => top + ((maxValue - value) / (maxValue - minValue)) * (height - top - bottom)

  // Draw the complete series with two SVG paths instead of one DOM node per sample.
  const raw: string[] = []
  const trend: string[] = []
  let sum = 0
  points.forEach((point, i) => {
    sum += point[metric]
    if (i >= trendWindow) sum -= points[i - trendWindow][metric]
    const px = x(point.iteration).toFixed(2)
    raw.push(`${px},${y(point[metric]).toFixed(2)}`)
    trend.push(`${px},${y(sum / Math.min(i + 1, trendWindow)).toFixed(2)}`)
  })

  return (
    <div className="training-curve-card">
      <div className="training-curve-head">
        <strong>{title}</strong>
        <span>
          最近采样 {metric === 'gs_num' ? latest.gs_num.toLocaleString() : formatCurveValue(latest[metric], metric)}
        </span>
      </div>
      <svg
        className="training-curve-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${title} 训练曲线`}
      >
        <line x1={left} y1={top} x2={left} y2={height - bottom} className="curve-axis" />
        <line
          x1={left}
          y1={height - bottom}
          x2={width - right}
          y2={height - bottom}
          className="curve-axis"
        />
        <line x1={left} y1={top} x2={width - right} y2={top} className="curve-grid" />
        <line
          x1={left}
          y1={(top + height - bottom) / 2}
          x2={width - right}
          y2={(top + height - bottom) / 2}
          className="curve-grid"
        />
        <text x={4} y={top + 4} className="curve-label">
          {formatCurveValue(maxValue, metric)}
        </text>
        <text x={4} y={height - bottom + 4} className="curve-label">
          {formatCurveValue(minValue, metric)}
        </text>
        <text x={left} y={height - 7} className="curve-label">
          0
        </text>
        <text x={width - right} y={height - 7} textAnchor="end" className="curve-label">
          {maxIteration.toLocaleString()}
        </text>
        <polyline className="curve-raw" points={raw.join(' ')} fill="none" />
        <polyline className="curve-trend" points={trend.join(' ')} fill="none" strokeLinejoin="round" />
        <circle cx={x(latest.iteration)} cy={y(latest[metric])} r="3.5" fill="currentColor" />
      </svg>
    </div>
  )
}

const TrainingCurvesPanel = memo(function TrainingCurvesPanel({
  jobId, jobStatus,
}: {
  jobId: string
  jobStatus: Job['status']
}) {
  const [points, setPoints] = useState<TrainingCurvePoint[] | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    async function refresh() {
      try {
        const data = await getTrainingCurves(jobId, controller.signal)
        if (controller.signal.aborted) return
        setPoints(data)
        setError(false)
        if (jobStatus === 'training') timer = window.setTimeout(refresh, 2500)
      } catch {
        if (controller.signal.aborted) return
        setError(true)
        timer = window.setTimeout(refresh, 5000)
      }
    }
    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [jobId, jobStatus])

  if (!points?.length && !error && jobStatus !== 'training' && jobStatus !== 'ready') return null
  return (
    <section className="training-curves-panel" aria-label="训练曲线">
      <div className="training-curves-title">
        <strong>训练曲线</strong>
        {points?.length ? <span>
          第 {points[0].iteration.toLocaleString()} – {points.at(-1)!.iteration.toLocaleString()} 步 · {points.length.toLocaleString()} 个采样点
        </span> : null}
      </div>
      {error && <p className="muted" role="status">训练曲线暂时加载失败，正在重试…</p>}
      {points?.length ? (
        <>
          <div className="training-curves-grid">
            <TrainingCurveChart title="PSNR" metric="psnr" points={points} />
            <TrainingCurveChart title="高斯点数" metric="gs_num" points={points} />
            <TrainingCurveChart title="Loss" metric="gs_loss" points={points} />
          </div>
          <div className="curve-legend">
            <span>训练记录</span><span>近 {trendWindow} 个采样点均值</span>
          </div>
        </>
      ) : !error && <span className="muted">
        {points === null ? '正在读取训练记录…' : jobStatus === 'training' ? '等待首条训练记录…' : '暂无可用的训练记录'}
      </span>}
    </section>
  )
})

function LogPanel({
  jobId,
  jobStatus,
  visible,
}: {
  jobId: string
  jobStatus: string
  visible: boolean
}) {
  const [source, setSource] = useState<LogSource>('auto')
  const [logs, setLogs] = useState<JobLogs | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [follow, setFollow] = useState(true)
  const [paused, setPaused] = useState(false)
  const preRef = useRef<HTMLPreElement>(null)
  const stickRef = useRef(true)

  const pollMs = useMemo(() => {
    if (jobStatus === 'ready' || jobStatus === 'failed' || jobStatus === 'extracted') return 4000
    return 1200
  }, [jobStatus])

  const refresh = useCallback(async (signal?: AbortSignal) => {
    if (paused) return
    try {
      const data = await getJobLogs(jobId, source, 200_000, signal)
      if (signal?.aborted) return
      setLogs(data)
      setError(null)
    } catch (e) {
      if (signal?.aborted) return
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [jobId, source, paused])

  useEffect(() => {
    if (!visible || paused) return
    const controller = new AbortController()
    const tick = () => void refresh(controller.signal)
    tick()
    const id = setInterval(tick, pollMs)
    return () => {
      controller.abort()
      clearInterval(id)
    }
  }, [refresh, pollMs, visible, paused])

  useEffect(() => {
    if (!follow || !stickRef.current || !preRef.current) return
    preRef.current.scrollTop = preRef.current.scrollHeight
  }, [logs?.text, follow])

  const onScroll = () => {
    const el = preRef.current
    if (!el) return
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 48
    stickRef.current = atBottom
    if (!atBottom && follow) setFollow(false)
  }

  const lines = logs?.text ? logs.text.split('\n').length : 0
  const activeSource = source === 'auto' ? logs?.source ?? 'auto' : source

  return (
    <section className="log-panel">
      <div className="log-toolbar">
        <div className="log-tabs" role="tablist">
          {(
            [
              ['auto', '自动'],
              ['extract', '解析日志'],
              ['train', '训练日志'],
              ['mesh', '网格重建日志'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              className={source === key ? 'active' : ''}
              onClick={() => setSource(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="log-actions">
          <label className="log-check">
            <input
              type="checkbox"
              checked={follow}
              onChange={(e) => {
                setFollow(e.target.checked)
                stickRef.current = e.target.checked
              }}
            />
            跟随最新
          </label>
          <label className="log-check">
            <input type="checkbox" checked={paused} onChange={(e) => setPaused(e.target.checked)} />
            暂停刷新
          </label>
          <button type="button" className="btn-ghost" onClick={() => void refresh()}>
            刷新
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => {
              if (!logs?.text) return
              void navigator.clipboard.writeText(logs.text)
            }}
            disabled={!logs?.text}
          >
            复制
          </button>
        </div>
      </div>

      <div className="log-meta muted">
        来源: {activeSource ?? '—'}
        {logs?.size != null ? ` · ${formatBytes(logs.size)}` : ''}
        {logs?.truncated ? ' · 仅显示日志末尾' : ''}
        {` · ${lines} 行`}
        {paused ? ' · 已暂停' : ' · 实时'}
      </div>

      {error && <p className="error">{error}</p>}

      <pre ref={preRef} className="log-view" onScroll={onScroll}>
        {logs ? logs.text || '当前阶段暂无日志。' : '加载日志中…'}
      </pre>
    </section>
  )
}

export function JobDetailPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [retryBusy, setRetryBusy] = useState(false)
  const [extractBusy, setExtractBusy] = useState(false)
  const [trainBusy, setTrainBusy] = useState(false)
  const [logsOpen, setLogsOpen] = useState(false)
  const [resetBusy, setResetBusy] = useState(false)
  const [trainMode, setTrainMode] = useState<TrainMode>('v5_instant_11ep_c7')
  const [modes, setModes] = useState<TrainMode[]>([])
  const prevStatus = useRef<string | null>(null)
  const trainSubmitInFlight = useRef(false)
  // 避免轮询用服务端默认模式覆盖用户刚选择的其他训练模式
  const modeLocked = useRef(false)

  useEffect(() => {
    modeLocked.current = false
    prevStatus.current = null
    let alive = true
    getHealth()
      .then((h) => {
        if (!alive) return
        setModes(h.available_train_modes ?? [])
        if (modeLocked.current) return
        if (isTrainMode(h.train_mode)) {
          setTrainMode(h.train_mode)
        }
      })
      .catch(() => {
        /* ignore */
      })
    return () => {
      alive = false
    }
  }, [id])

  useEffect(() => {
    if (!id) return
    let alive = true
    const tick = async () => {
      try {
        const data = await getJob(id)
        if (!alive) return
        setJob(data)
        setError(null)
        const serverMode = isTrainMode(data.train_mode) ? data.train_mode : null
        // 仅首次拉取、或训练结束时同步服务端模式；选择过程中不覆盖
        const trainJustFinished =
          prevStatus.current === 'training' && data.status === 'ready'
        if (serverMode && (!modeLocked.current || trainJustFinished)) {
          setTrainMode(serverMode)
          modeLocked.current = true
        }
        // 训练刚完成 → 自动进入 Viewer
        if (trainJustFinished && data.has_ply && !data.auto_reconstruct) {
          navigate(`/viewer/${data.id}`, { replace: false })
        }
        prevStatus.current = data.status
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e))
      }
    }
    tick()
    const timer = setInterval(tick, 2000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [id, navigate])

  const onRetry = async () => {
    if (!id) return
    setRetryBusy(true)
    setError(null)
    try {
      const data = await retryJob(id)
      setJob(data)
      prevStatus.current = data.status
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setRetryBusy(false)
    }
  }

  const onStartExtract = async () => {
    if (!id) return
    const ok = window.confirm('将复用已上传的 rosbag，从头重新解析。已有模型版本仍会保留。继续？')
    if (!ok) return
    setExtractBusy(true)
    setError(null)
    try {
      const data = await startExtract(id)
      setJob(data)
      prevStatus.current = data.status
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setExtractBusy(false)
    }
  }

  const onStartTrain = async () => {
    if (!id || trainSubmitInFlight.current) return
    if (job?.warning?.includes('points3D')) {
      const ok = window.confirm(
        `${job.warning}\n\n仍要开始训练吗？缺少点云时可能失败。`,
      )
      if (!ok) return
    }
    trainSubmitInFlight.current = true
    setTrainBusy(true)
    setError(null)
    try {
      const data = await startTrain(id, trainMode)
      setJob(data)
      prevStatus.current = data.status
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      trainSubmitInFlight.current = false
      setTrainBusy(false)
    }
  }

  const onResetExtracted = async () => {
    if (!id) return
    const ok = window.confirm(
      '回退到「待训练」后可预览/调整融合点云，再手动点击「开始训练」。旧训练结果仍保留在 versions 中。继续？',
    )
    if (!ok) return
    setResetBusy(true)
    setError(null)
    try {
      const data = await resetToExtracted(id)
      setJob(data)
      prevStatus.current = data.status
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setResetBusy(false)
    }
  }

  const onRetrain = async () => {
    if (!id) return
    const modeLabel = trainModeLabel(trainMode)
    const ok = window.confirm(
      `将使用现有数据重新训练（${modeLabel}）。训练完成后，新模型将成为当前结果，原模型仍会保留。确认开始吗？`,
    )
    if (!ok) return
    await onStartTrain()
  }

  const demo = isCorridorExample(job?.id)
  const hasPreview = job?.preview_version || job?.thumbnail_version || (demo && previewMode)
  // The selected preset belongs to the next run. Only show metrics for the published PLY.
  const metricsMismatch = job?.metrics?.ply_path && job.ply_filename &&
    job.metrics.ply_path.split('/').pop() !== job.ply_filename
  const resultMode = metricsMismatch ? null
    : isTrainMode(job?.metrics?.source) ? job.metrics.source : job?.train_mode
  const retrainLabel = trainMode === 'v5_instant_11ep_c7' ? '用 V5 重新训练'
    : trainMode === 'v4_hybrid_mcmc_sad5mm' ? '用 V4 重新训练' : '重新训练'
  const meshing = job?.status === 'ready' && job.mesh?.status === 'preparing'
  const readOnly = previewMode || demo || meshing
  const running =
    job && (job.status === 'queued' || job.status === 'extracting' || job.status === 'training')
  const canTrain =
    job &&
    (job.status === 'extracted' ||
      (job.status === 'failed' && job.stage === 'extract_done') ||
      (job.status === 'failed' && job.progress >= 0.4 && job.progress < 1))
  const showModePicker =
    job &&
    (job.status === 'extracted' || job.status === 'ready' || job.status === 'failed')

  const pickTrainMode = (mode: TrainMode) => {
    modeLocked.current = true
    setTrainMode(mode)
  }

  const modeToggle = showModePicker ? (
    <div className="train-mode-toggle" role="group" aria-label={job?.status === 'ready' ? '下次训练方案' : '训练模式'}>
      <button
        type="button"
        aria-pressed={trainMode === 'v5_instant_11ep_c7'}
        className={trainMode === 'v5_instant_11ep_c7' ? 'mode-btn active' : 'mode-btn'}
        disabled={trainBusy || resetBusy}
        onClick={() => pickTrainMode('v5_instant_11ep_c7')}
        title="推荐默认：11ep 多分辨率渐进 + 真批渲染 C=8→7 + Thin-Shell + LiDAR Planes v2 + Hybrid MCMC"
      >
        V5 快速融合 (推荐)
      </button>
      <button
        type="button"
        aria-pressed={trainMode === 'v4_hybrid_mcmc_sad5mm'}
        className={trainMode === 'v4_hybrid_mcmc_sad5mm' ? 'mode-btn active' : 'mode-btn'}
        disabled={trainBusy || resetBusy}
        onClick={() => pickTrainMode('v4_hybrid_mcmc_sad5mm')}
        title="极致质量档：20ep 全分辨率 + Thin-Shell + LiDAR Planes v2 + Hybrid MCMC (SAD 5mm)"
      >
        V4 极致质量
      </button>
      {modes.includes('3dgut_default') && <button
        type="button"
        aria-pressed={trainMode === '3dgut_default'}
        className={trainMode === '3dgut_default' ? 'mode-btn active' : 'mode-btn'}
        disabled={trainBusy || resetBusy}
        onClick={() => pickTrainMode('3dgut_default')}
        title="经典 3DGUT 梯度增密 + 实测 LiDAR 深度监督"
      >
        3DGUT
      </button>}
      {modes.includes('3dgut_mcmc') && <button
        type="button"
        aria-pressed={trainMode === '3dgut_mcmc'}
        className={trainMode === '3dgut_mcmc' ? 'mode-btn active' : 'mode-btn'}
        disabled={trainBusy || resetBusy}
        onClick={() => pickTrainMode('3dgut_mcmc')}
        title="经典 3DGUT + MCMC"
      >
        MCMC
      </button>}
    </div>
  ) : null

  return (
    <AppShell>
      <main className="content content-wide">
        <div className="detail-top">
          <div>
            <p className="eyebrow">{demo ? '示例场景' : '任务详情'}</p>
            <h1 className="page-title" title={job?.name}>{job?.name ?? '任务详情'}</h1>
            {job && (
              <p className="muted detail-sub">
                {!demo && <>ID <code>{job.id}</code></>}
                {job.input_filename ? `${demo ? '' : ' · '}${job.input_filename}` : ''}
                {' · 更新 '}
                {formatTime(job.updated_at)}
              </p>
            )}
          </div>
          <div className="detail-actions">
            <Link className="btn-ghost" to="/jobs">
              返回列表
            </Link>
            {job?.has_ply && <a className="btn-ghost" href={plyUrl(job.id)} download>下载场景 PLY</a>}
            {/* extracted: the mode picker and 开始训练 live in the 解析已完成 callout below */}
            {!previewMode && job?.status === 'failed' && modeToggle}
            {!readOnly && job?.status === 'ready' && (
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={extractBusy}
                  onClick={() => void onStartExtract()}
                >
                  {extractBusy ? '正在重新解析…' : '重新解析'}
                </button>
            )}
            {!previewMode && job?.status === 'failed' && (
              <>
                {canTrain && (
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={trainBusy}
                    onClick={() => void onStartTrain()}
                  >
                    {trainBusy ? '正在启动…' : '开始训练'}
                  </button>
                )}
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={resetBusy}
                  onClick={() => void onResetExtracted()}
                >
                  {resetBusy ? '回退中…' : '回退到待训练'}
                </button>
                <button type="button" className="btn-ghost" disabled={retryBusy} onClick={() => void onRetry()}>
                  {retryBusy ? '重新入队…' : '重新入队'}
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={extractBusy}
                  onClick={() => void onStartExtract()}
                >
                  {extractBusy ? '正在重新解析…' : '重新解析'}
                </button>
              </>
            )}
          </div>
        </div>

        {error && <p className="error">{error}</p>}
        {!job && !error && <p className="muted">加载中…</p>}

        {job && (
          <>
            <div className="panel detail detail-wide">
              <div className="job-head">
                <span className={`badge status-${job.status}`}>
                  {meshing ? '生成网格中' : job.status === 'ready' && job.mesh?.status === 'failed' ? '3DGS 已就绪' : statusLabel(job.status, job.train_mode)}
                </span>
                {stageLabels[job.stage] && <span className="muted">{stageLabels[job.stage]}</span>}
                {job.status !== 'ready' && (job.auto_reconstruct === false && ['queued', 'extracting'].includes(job.status)
                  ? <span className="muted">仅解析</span>
                  : <span className="muted">{trainModeLabel(job.train_mode || trainMode)}</span>)}
              </div>

              {(job.status !== 'ready' || (job.auto_reconstruct && (meshing || job.mesh?.status === 'failed'))) && <PipelineSteps job={job} />}

              {job.status !== 'ready' && <ProgressBar
                value={job.progress * 100}
                label="总体进度"
                detail={
                  job.status === 'extracted'
                    ? '解析完成，可查看点云'
                    : running
                      ? '处理中，下方日志实时更新'
                      : statusLabel(job.status, job.train_mode)
                }
                indeterminate={job.status === 'queued'}
              />}

              <MeshStatus job={job} />
              {job.status === 'training' && <GpuMonitorPanel active />}

              {!previewMode && job.status === 'extracted' && (
                <div className="callout-train">
                  <p>
                    查看融合点云后，选择训练模式并点击「开始训练」。
                    <br />
                    <span className="muted">
                      {trainModeDescription(trainMode)}
                    </span>
                  </p>
                  <div className="callout-train-actions">
                    {modeToggle}
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={trainBusy}
                      onClick={() => void onStartTrain()}
                    >
                      {trainBusy ? '正在启动…' : '开始训练'}
                    </button>
                  </div>
                </div>
              )}

              {job.status === 'extracted' && job.has_init_cloud && (
                <Suspense fallback={<p>正在加载点云…</p>}>
                  <PointCloudViewer jobId={job.id} hasRawCloud={job.has_raw_cloud} hasColoredRawCloud={job.has_colored_raw_cloud} />
                </Suspense>
              )}

              {job.status === 'extracted' && !job.has_init_cloud && (
                <p className="warn">未找到融合点云 points3D.ply，训练质量可能较差。</p>
              )}

              {job.status === 'ready' && (
                <div className={hasPreview ? 'scene-result' : 'callout-train callout-ready'}>
                  {hasPreview && (
                    <ScenePreview job={job} key={`${job.id}:${job.preview_version}:${job.thumbnail_version}`} />
                  )}
                  <div className="ready-header">
                    <div className="ready-header-text">
                      <h2 className="ready-title">当前重建结果</h2>
                      {resultMode && <span className="ready-mode-chip">{trainModeLabel(resultMode)}</span>}
                    </div>
                    <div className="result-links">
                      {viewerLinks(job).map((view, index) => (
                        <Link key={view.path} className={index === 0 ? 'btn-primary' : 'btn-ghost'} to={view.path}>
                          {view.label}
                        </Link>
                      ))}
                    </div>
                  </div>

                  {metricsMismatch && <p className="muted">当前模型暂无对应的评估指标。</p>}
                  {job.metrics && !metricsMismatch && (
                    <div className="metrics-panel">
                      <div className="metrics-grid">
                        <div className="metric-card">
                          <span className="metric-label">高斯点数</span>
                          <span className="metric-value">
                            {job.metrics.gaussian_count != null
                              ? job.metrics.gaussian_count.toLocaleString()
                              : '—'}
                          </span>
                        </div>
                        <div className="metric-card">
                          <span className="metric-label">场景文件</span>
                          <span className="metric-value metric-value-small">
                            {job.ply_size_bytes != null ? formatBytes(job.ply_size_bytes) : '—'}
                          </span>
                        </div>
                        <div className="metric-card">
                          <span className="metric-label">PSNR</span>
                          <span className="metric-value">
                            {job.metrics.train?.psnr != null
                              ? job.metrics.train.psnr.toFixed(2)
                              : '—'}
                          </span>
                        </div>
                        <div className="metric-card">
                          <span className="metric-label">SSIM</span>
                          <span className="metric-value">
                            {job.metrics.train?.ssim != null
                              ? job.metrics.train.ssim.toFixed(4)
                              : '—'}
                          </span>
                        </div>
                        <div className="metric-card">
                          <span className="metric-label">LPIPS</span>
                          <span className="metric-value">
                            {job.metrics.train?.lpips != null
                              ? job.metrics.train.lpips.toFixed(4)
                              : '—'}
                          </span>
                        </div>
                      </div>
                      <p className="metrics-note">
                        <span>
                          训练视角评估
                          {job.metrics.train?.iteration != null
                            ? `（第 ${job.metrics.train.iteration.toLocaleString()} 步）`
                            : ''}
                        </span>
                        {job.metrics.test?.psnr != null ? (
                          <span>留出测试 PSNR {job.metrics.test.psnr.toFixed(2)}</span>
                        ) : (
                          <span>无独立测试指标</span>
                        )}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {job.status === 'ready' && !readOnly && (
                <section className="ready-footer">
                  <div className="retrain-heading">
                    <h2>下次训练方案</h2>
                    <span>训练完成后更新上方结果，原模型会保留。</span>
                  </div>
                  {modeToggle}
                  <div className="ready-actions">
                    <button
                      type="button"
                      className="btn-ghost"
                      disabled={resetBusy || trainBusy}
                      onClick={() => void onResetExtracted()}
                    >
                      {resetBusy ? '回退中…' : '回退到待训练'}
                    </button>
                    <button
                      type="button"
                      className="btn-ghost retrain-button"
                      disabled={trainBusy || resetBusy}
                      onClick={() => void onRetrain()}
                    >
                      {trainBusy ? '正在启动…' : retrainLabel}
                    </button>
                  </div>
                </section>
              )}

              {job.warning && (!demo || !job.warning.startsWith('界面预览任务')) && <p className="warn">{job.warning}</p>}
              {job.error && (
                <div className="error-box">
                  <strong>错误</strong>
                  <pre>{job.error}</pre>
                </div>
              )}
            </div>

            {['training', 'ready', 'failed'].includes(job.status) &&
              <TrainingCurvesPanel key={job.id} jobId={job.id} jobStatus={job.status} />}
            <details className="job-logs" open={job.status !== 'ready'} onToggle={e => setLogsOpen(e.currentTarget.open)}>
              <summary>运行日志</summary>
              <LogPanel key={job.id} jobId={job.id} jobStatus={job.status} visible={logsOpen} />
            </details>
          </>
        )}
      </main>
    </AppShell>
  )
}
