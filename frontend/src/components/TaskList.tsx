import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { listJobs, thumbnailUrl, type Job, type JobStatus } from '../api'
import { formatBytes, isCorridorExample, previewMode, viewerLinks } from '../scanner'
import Icon from './Icon'
import { CorridorCover } from './ScenePreview'

type TaskState = JobStatus | 'meshing' | 'meshFailed'
const labels: Record<TaskState, string> = {
  queued: '排队中', extracting: '解析中', extracted: '待训练',
  training: '训练中', meshing: '网格生成中', ready: '重建完成', failed: '处理失败', meshFailed: '网格失败',
}
const updated = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
})

function taskState(job: Job): TaskState {
  if (job.status === 'ready' && job.mesh?.status === 'preparing') return 'meshing'
  if (job.status === 'ready' && job.mesh?.status === 'failed') return 'meshFailed'
  return job.status
}

function isRunning(job: Job) {
  return ['queued', 'extracting', 'training'].includes(job.status) || job.mesh?.status === 'preparing'
}

function SceneThumbnail({ job }: { job: Job }) {
  const [failed, setFailed] = useState(false)
  const url = thumbnailUrl(job)
  if (url && !failed) {
    return <img className="scene-thumbnail" src={url} alt="" loading="lazy" decoding="async"
      width={320} height={220} onError={() => setFailed(true)} />
  }
  if (isCorridorExample(job.id) && previewMode) return <CorridorCover />
  return <span className="thumb-note">{isRunning(job) ? '生成中' : job.status === 'extracted' ? '待训练' : '暂无预览'}</span>
}

function TaskRow({ job }: { job: Job }) {
  const demo = isCorridorExample(job.id)
  const detail = `/jobs/${job.id}`
  const status = taskState(job)
  const percent = ['training', 'extracting'].includes(job.status) ? ` · ${Math.round(job.progress * 100)}%` : ''
  const timestamp = Date.parse(job.updated_at)

  return (
    <li className="task-row">
      <Link to={detail} className="task-name" title={job.name}>
        <span className="task-thumb">
          <SceneThumbnail key={job.thumbnail_version} job={job} />
        </span>
        <span className="task-info">
          <strong>{job.name}</strong>
          <span>{demo ? '示例场景 · ' : ''}{job.input_filename || job.id}</span>
        </span>
      </Link>
      <span className={`task-state status-${status}`}>
        {status === 'ready' && <Icon name="check" size={15} />}
        {labels[status]}{percent}
      </span>
      <span className="task-size">{job.ply_size_bytes ? `PLY · ${formatBytes(job.ply_size_bytes)}` : '—'}</span>
      <time dateTime={job.updated_at}>{Number.isFinite(timestamp) ? updated.format(timestamp) : '—'}</time>
      <div className="task-links">
        {viewerLinks(job).map(view => (
          <Link key={view.path} to={view.path} className={view.icon === 'cube' ? 'scene-link' : undefined}>
            <Icon name={view.icon} size={17} />{view.label}
          </Link>
        ))}
        <Link to={detail}>{job.status === 'extracted' && !previewMode ? '开始训练' : '任务详情'}<Icon name="right" size={15} /></Link>
      </div>
    </li>
  )
}

export default function TaskList({ recent = false }: { recent?: boolean }) {
  const [tasks, setTasks] = useState<Job[] | null>(null)
  const [error, setError] = useState(false)
  const [filter, setFilter] = useState('')
  const [keyword, setKeyword] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true
    let timer: number
    async function refresh() {
      try {
        const data = await listJobs()
        if (!active) return
        data.sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
        setTasks(data)
        setError(false)
        timer = window.setTimeout(refresh, data.some(isRunning) ? 3000 : 15000)
      } catch {
        if (!active) return
        setError(true)
        timer = window.setTimeout(refresh, 10000)
      }
    }
    void refresh()
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [attempt])

  const query = keyword.trim().toLowerCase()
  const displayed = recent ? tasks?.slice(0, 3) : tasks?.filter(job =>
    (!filter || taskState(job) === filter) &&
    [job.name, job.id, job.input_filename].some(value => value?.toLowerCase().includes(query)),
  )

  return (
    <section className="surface tasks-panel" aria-label={recent ? '最近任务' : '任务列表'}>
      {recent ? (
        <div className="section-heading">
          <h2><Icon name="clock" size={21} />最近任务</h2>
          <Link className="all-tasks" to="/jobs">查看全部<Icon name="arrow" size={16} /></Link>
        </div>
      ) : (
        <div className="task-tools">
          <label className="task-search">
            <Icon name="search" />
            <input type="search" aria-label="搜索任务" placeholder="搜索场景或文件"
              value={keyword} onChange={e => setKeyword(e.target.value)} />
          </label>
          <select aria-label="筛选任务状态" value={filter} onChange={e => setFilter(e.target.value)}>
            <option value="">全部状态</option>
            {Object.entries(labels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </div>
      )}
      {error && <p className="empty-state" role="alert">暂时无法刷新任务。<button type="button" onClick={() => {
        setError(false)
        setAttempt(attempt + 1)
      }}>重新加载</button></p>}
      {displayed?.length ? (
        <ul className="task-rows">{displayed.map(job => <TaskRow job={job} key={job.id} />)}</ul>
      ) : !error && (
        <p className="empty-state">{!tasks ? '正在加载任务…' : tasks.length
          ? '没有匹配的任务，请更换关键词或筛选条件。'
          : <>暂无任务。{recent ? '上传数据后，可在这里查看进度。' : <Link to="/">新建场景</Link>}</>}</p>
      )}
    </section>
  )
}
