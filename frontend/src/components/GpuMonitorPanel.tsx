import { useCallback, useEffect, useState } from 'react'
import { getGpuStatus, type GpuInfo, type GpuStatus } from '../api'

function fmtPct(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return '—'
  return `${Math.round(n)}%`
}

function fmtMem(used: number | null | undefined, total: number | null | undefined): string {
  if (used == null || total == null) return '—'
  const u = used >= 1024 ? `${(used / 1024).toFixed(1)} GiB` : `${Math.round(used)} MiB`
  const t = total >= 1024 ? `${(total / 1024).toFixed(1)} GiB` : `${Math.round(total)} MiB`
  return `${u} / ${t}`
}

function Bar({
  value,
  tone = 'util',
}: {
  value: number | null | undefined
  tone?: 'util' | 'mem'
}) {
  const pct = value == null || Number.isNaN(value) ? 0 : Math.max(0, Math.min(100, value))
  return (
    <div className={`gpu-bar gpu-bar-${tone}`} aria-hidden>
      <div className="gpu-bar-fill" style={{ width: `${pct}%` }} />
    </div>
  )
}

function GpuCard({ gpu, compact }: { gpu: GpuInfo; compact?: boolean }) {
  return (
    <div className={`gpu-card${gpu.is_training_device ? ' gpu-card-active' : ''}`}>
      <div className="gpu-card-head">
        <span className="gpu-card-title">
          GPU {gpu.index}
          {gpu.is_training_device && <span className="gpu-badge">训练卡</span>}
        </span>
        {!compact && <span className="gpu-card-name">{gpu.name}</span>}
      </div>

      <div className="gpu-metric">
        <div className="gpu-metric-row">
          <span>利用率</span>
          <strong>{fmtPct(gpu.utilization_gpu)}</strong>
        </div>
        <Bar value={gpu.utilization_gpu} tone="util" />
      </div>

      <div className="gpu-metric">
        <div className="gpu-metric-row">
          <span>显存</span>
          <strong>
            {fmtPct(gpu.memory_percent)}
            <span className="gpu-mem-detail"> · {fmtMem(gpu.memory_used_mb, gpu.memory_total_mb)}</span>
          </strong>
        </div>
        <Bar value={gpu.memory_percent} tone="mem" />
      </div>

      {(gpu.temperature_c != null || gpu.power_w != null) && (
        <div className="gpu-meta">
          {gpu.temperature_c != null && <span>{Math.round(gpu.temperature_c)}°C</span>}
          {gpu.power_w != null && <span>{gpu.power_w.toFixed(0)} W</span>}
        </div>
      )}
    </div>
  )
}

export default function GpuMonitorPanel({ active }: { active: boolean }) {
  const [data, setData] = useState<GpuStatus | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const next = await getGpuStatus()
      setData(next)
      setError(next.ok ? null : next.error || '无法读取 GPU 状态')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [])

  useEffect(() => {
    if (!active) return
    let alive = true
    const tick = async () => {
      if (!alive) return
      await refresh()
    }
    tick()
    const id = setInterval(tick, 1500)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [active, refresh])

  if (!active) return null

  const training = data?.gpus.find((g) => g.is_training_device)
  const others = data?.gpus.filter((g) => !g.is_training_device) ?? []

  return (
    <section className="gpu-panel">
      <div className="gpu-panel-head">
        <div>
          <h3 className="gpu-panel-title">GPU 监控</h3>
          <p className="gpu-panel-sub">
            训练设备 CUDA:{data?.configured_device ?? '—'}
            {training ? ` · ${training.name}` : ''}
          </p>
        </div>
        <button type="button" className="btn-ghost" onClick={() => void refresh()}>
          刷新
        </button>
      </div>

      {error && !training && <p className="warn">{error}</p>}

      {training && <GpuCard gpu={training} />}

      {others.length > 0 && (
        <details className="gpu-others">
          <summary>其他 GPU（{others.length}）</summary>
          <div className="gpu-others-grid">
            {others.map((g) => (
              <GpuCard key={g.index} gpu={g} compact />
            ))}
          </div>
        </details>
      )}
    </section>
  )
}
