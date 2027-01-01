import { useRef, type ReactNode } from 'react'
import { Link, NavLink } from 'react-router-dom'
import logo from '../assets/asi-logo.jpg'
import { formatBytes, maxUploadBytes, previewMode } from '../scanner'
import Icon from './Icon'

export default function AppShell({ children, bare = false }: { children: ReactNode; bare?: boolean }) {
  const help = useRef<HTMLDialogElement>(null)
  return (
    <div className={bare ? 'page page-bare' : 'page'}>
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand" aria-label="ASI Scanner 首页">
            <span className="brand-mark"><img src={logo} alt="" /></span>
            ASI Scanner
          </Link>
          <nav className="nav" aria-label="主导航">
            <NavLink to="/" end><Icon name="cube" />场景重建</NavLink>
            <NavLink to="/jobs"><Icon name="list" />任务列表</NavLink>
          </nav>
          <div className="topbar-tools">
            {previewMode && <span className="environment">预览环境</span>}
            <button type="button" className="help-trigger" onClick={() => help.current?.showModal()}>
              <Icon name="book" />使用指南
            </button>
          </div>
        </div>
      </header>
      {children}
      <dialog className="scanner-dialog" ref={help} aria-labelledby="help-heading">
        <div className="section-heading">
          <h2 id="help-heading"><Icon name="book" size={21} />使用指南</h2>
          <button type="button" className="close-dialog" aria-label="关闭指南" onClick={() => help.current?.close()}>
            <Icon name="close" size={20} />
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
            <p>上传时请保持页面打开。提交后在「任务列表」查看进度，点击任务名称可查看详情、处理日志和已有成果。</p>
            <p>解析后可选择「查看点云」。训练完成后，点「查看 3DGS」浏览实景。也可以在浏览器顶部切换点云、3DGS 和已生成的网格。</p>
          </li>
        </ol>
      </dialog>
    </div>
  )
}
