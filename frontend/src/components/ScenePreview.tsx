import { useState } from 'react'
import { scenePreviewUrl, thumbnailUrl, type Job } from '../api'
import { isCorridorExample, previewMode } from '../scanner'
import fallbackCover from '../assets/point-campus.webp'

const views = ['视角一', '视角二']
const layers = [{ id: 'color', label: '彩色' }, { id: 'normal', label: '表面法线' }] as const

// Only the offline UI sample lacks a model-backed cover.
export function CorridorCover() {
  return <span className="corridor-image"><img src={fallbackCover} alt="" /></span>
}

export default function ScenePreview({ job }: { job: Job }) {
  const [view, setView] = useState(0)
  const [layer, setLayer] = useState<typeof layers[number]>(layers[0])
  const [failed, setFailed] = useState(false)
  const [coverFailed, setCoverFailed] = useState(false)
  const version = !failed && job.preview_version
  const cover = !coverFailed && thumbnailUrl(job)
  return (
    <figure className="scene-preview" aria-label="重建预览">
      {version ? views.map((label, index) => layers.map(item => {
        // Keep the four small images mounted so switching does not start a new download.
        const active = view === index && layer.id === item.id
        const url = scenePreviewUrl(job.id, version, index, item.id)
        return (
          <img key={url} src={url} width={864} height={594} hidden={!active}
            fetchPriority={active ? 'high' : 'low'} alt={`${job.name} · ${label} · ${item.label}`}
            onError={() => setFailed(true)} />
        )
      })) : cover ? (
        <img src={cover} width={320} height={220} alt={`${job.name} · 场景预览`}
          onError={() => setCoverFailed(true)} />
      ) : previewMode && isCorridorExample(job.id) ? <CorridorCover /> : <span>暂时无法加载场景预览</span>}
      {version && (
        <figcaption>
          <div role="group" aria-label="预览视角">
            {views.map((label, index) => (
              <button type="button" key={label} aria-pressed={view === index} onClick={() => setView(index)}>
                {label}
              </button>
            ))}
          </div>
          <div role="group" aria-label="显示内容">
            {layers.map(item => (
              <button type="button" key={item.id} aria-pressed={layer.id === item.id}
                title={item.id === 'normal' ? '根据当前视角的 3DGS 深度估算法线' : '当前视角的 3DGS 彩色渲染'}
                onClick={() => setLayer(item)}>
                {item.label}
              </button>
            ))}
          </div>
        </figcaption>
      )}
    </figure>
  )
}
