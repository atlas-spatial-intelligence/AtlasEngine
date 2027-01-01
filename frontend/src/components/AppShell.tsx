import { useRef, type ReactNode } from 'react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import { formatBytes, maxUploadBytes, previewMode } from '../scanner'
import Icon from './Icon'

export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className={compact ? 'brand-cube brand-cube-sm' : 'brand-cube'} aria-hidden="true">
      <svg width={compact ? 14 : 18} height={compact ? 14 : 18} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 2 3 7v10l9 5 9-5V7l-9-5Z" />
        <path d="M12 22V12" />
        <path d="m21 7-9 5-9-5" />
      </svg>
    </span>
  )
}

export default function AppShell({
  children,
  bare = false,
  onUploadClick,
}: {
  children: ReactNode
  bare?: boolean
  onUploadClick?: () => void
}) {
  const help = useRef<HTMLDialogElement>(null)
  const navigate = useNavigate()

  if (bare) {
    return <div className="page page-bare">{children}</div>
  }

  return (
    <div className="page">
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand" aria-label="AtlasEngine 首页">
            <BrandMark />
            AtlasEngine
          </Link>
          <nav className="nav" aria-label="主导航">
            <NavLink to="/" end>场景</NavLink>
            <NavLink to="/jobs">任务</NavLink>
          </nav>
          <div className="topbar-tools">
            {previewMode && <span className="environment">预览环境</span>}
            <button type="button" className="help-trigger" onClick={() => help.current?.showModal()}>
              <Icon name="book" size={16} /><span>使用指南</span>
            </button>
            <button
              type="button"
              className="btn-primary topbar-cta"
              onClick={() => (onUploadClick ? onUploadClick() : navigate('/?upload=1'))}
            >
              新建场景
            </button>
          </div>
        </div>
      </header>
      {children}
      <dialog className="scanner-dialog" ref={help} aria-labelledby="help-heading">
        <div className="section-heading">
          <h2 id="help-heading"><Icon name="book" size={20} />使用指南</h2>
          <button type="button" className="close-dialog" aria-label="关闭指南" onClick={() => help.current?.close()}>
            <Icon name="close" size={18} />
          </button>
        </div>
        {previewMode && <p className="preview-note">这里可以浏览已有成果。预览服务器能接收文件，暂时无法解析和重建新场景。</p>}
        <ol className="guide">
          <li>
            <strong>准备一份扫描数据</strong>
            <p>每次选择一个文件，最大 {formatBytes(maxUploadBytes)}。请保留原始相机、激光雷达和 IMU 数据。</p>
            <p><b>.bag</b> 适用于 ROS 1。SHARE S20 请选用原始的 all_*.bag，保留左右鱼眼和导航相机图像。标定需与服务器配置一致。</p>
            <p><b>.zip</b> 可以打包一份 .bag，或包含 metadata.yaml 和数据文件的完整 ROS 2 目录。多个 .bag 时需有唯一的 all_*.bag 主记录。</p>
          </li>
          <li>
            <strong>设置场景</strong>
            <p>场景名默认取自文件名。开启自动重建后，系统在解析通过后训练 3DGS 场景并生成网格。关闭后可以先查看点云，再手动开始训练。</p>
          </li>
          <li>
            <strong>查看处理结果</strong>
            <p>上传时请保持页面打开。提交后在「任务」查看进度，点击任务名称可查看详情、处理日志和已有成果。</p>
            <p>解析后可查看点云；训练完成后，点击场景卡片可直接浏览 3DGS，并在顶部切换点云、3DGS 与实测网格。</p>
          </li>
        </ol>
      </dialog>
    </div>
  )
}
