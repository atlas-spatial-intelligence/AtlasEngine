interface ProgressBarProps {
  value: number
  label?: string
  detail?: string
  indeterminate?: boolean
}

/** value: 0–100 */
export default function ProgressBar({
  value,
  label,
  detail,
  indeterminate,
}: ProgressBarProps) {
  const pct = Math.max(0, Math.min(100, value))
  return (
    <div className="progress-block">
      {(label || detail) && (
        <div className="progress-meta">
          {label && <span>{label}</span>}
          {detail && <span className="muted">{detail}</span>}
        </div>
      )}
      <div className={`progress ${indeterminate ? 'indeterminate' : ''}`}>
        <div
          className="bar"
          style={indeterminate ? undefined : { width: `${pct}%` }}
        />
        {!indeterminate && <span>{pct.toFixed(0)}%</span>}
      </div>
    </div>
  )
}
