import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import {
  filterInitOutliers,
  getColoredCloudPreview,
  getInitPoints,
  initCloudPlyUrl,
  rawCloudPlyUrl,
  type OutlierMethod,
} from '../api'

import { isCorridorExample, previewMode } from '../scanner'
import { viewBounds } from './viewBounds'

interface Props {
  jobId: string
  readOnly?: boolean
  hasRawCloud?: boolean
  hasColoredRawCloud?: boolean
  /** panel：任务详情内嵌；fill：Viewer 全幅 */
  variant?: 'panel' | 'fill'
  title?: string
  subtitle?: string
  /** 预览采样上限（后端最大 200 万） */
  pointLimit?: number
}

export default function PointCloudViewer({
  jobId,
  readOnly = false,
  hasRawCloud = false,
  hasColoredRawCloud = false,
  variant = 'panel',
  title = '融合点云预览',
  subtitle = '左键旋转 · 右键平移 · 滚轮缩放 · 可点「居中」复位',
  pointLimit = 1_000_000,
}: Props) {
  const mountRef = useRef<HTMLDivElement>(null)
  const controlsRef = useRef<OrbitControls | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const fitRef = useRef<{ radius: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [info, setInfo] = useState<string>('加载点云…')
  const [ready, setReady] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)
  const [filterBusy, setFilterBusy] = useState(false)
  const [filterMsg, setFilterMsg] = useState<string | null>(null)
  const [method, setMethod] = useState<OutlierMethod>('statistical')
  const [stdRatio, setStdRatio] = useState(2.0)
  const [nbNeighbors, setNbNeighbors] = useState(20)
  const [radius, setRadius] = useState(0.15)
  const [minNeighbors, setMinNeighbors] = useState(5)
  const [showFilter, setShowFilter] = useState(false)
  const example = isCorridorExample(jobId)
  const canFilter = !readOnly && !previewMode && !example
  const canShowDense = hasColoredRawCloud && !example
  const [source, setSource] = useState<'full' | 'init'>(canShowDense ? 'full' : 'init')
  useEffect(() => setSource(canShowDense ? 'full' : 'init'), [canShowDense])

  const fitView = useCallback(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    const fit = fitRef.current
    if (!camera || !controls || !fit) return
    const { radius: r } = fit
    controls.target.set(0, 0, 0)
    const dist = Math.max(r * 1.86 / Math.min(camera.aspect, 1), 2)
    camera.position.set(dist * 0.49, dist * 0.72, dist * 0.49)
    camera.near = Math.max(r / 500, 0.01)
    camera.far = Math.max(r * 80, 200)
    camera.updateProjectionMatrix()
    controls.minDistance = Math.max(r * 0.05, 0.2)
    controls.maxDistance = Math.max(r * 20, 50)
    controls.update()
  }, [])

  const onFilterOutliers = async () => {
    if (filterBusy) return
    const tip =
      method === 'statistical'
        ? `统计滤波：k=${nbNeighbors}, std=${stdRatio}。将写入 points3D.ply 并备份原文件，继续？`
        : `半径滤波：r=${radius}m, minN=${minNeighbors}。将写入 points3D.ply 并备份原文件，继续？`
    if (!window.confirm(tip)) return
    setFilterBusy(true)
    setFilterMsg(null)
    try {
      const result = await filterInitOutliers(jobId, {
        method,
        nb_neighbors: nbNeighbors,
        std_ratio: stdRatio,
        radius,
        min_neighbors: minNeighbors,
        backup: true,
      })
      setFilterMsg(
        `已剔除 ${result.removed.toLocaleString()} 点，剩余 ${result.output_count.toLocaleString()}`,
      )
      setReloadKey((k) => k + 1)
    } catch (e) {
      setFilterMsg(e instanceof Error ? e.message : String(e))
    } finally {
      setFilterBusy(false)
    }
  }

  useEffect(() => {
    const el = mountRef.current
    if (!el) return
    let disposed = false
    let renderer: THREE.WebGLRenderer | null = null
    let raf = 0
    let controls: OrbitControls | null = null
    let pointsObj: THREE.Points | null = null

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x101010)

    const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 5000)
    camera.position.set(8, -12, 6)
    cameraRef.current = camera

    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false })
    } catch {
      setError('当前浏览器无法显示 WebGL 点云。可下载 PLY 文件，或换用支持 WebGL 的浏览器。')
      return
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.touchAction = 'none'
    el.appendChild(renderer.domElement)

    controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.rotateSpeed = 0.85
    controls.panSpeed = 0.9
    controls.zoomSpeed = 1.1
    controls.enablePan = true
    controls.screenSpacePanning = true
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.PAN,
    }
    controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_PAN,
    }
    controlsRef.current = controls

    const grid = new THREE.GridHelper(20, 20, 0x525252, 0x282828)
    grid.position.set(0, 0, 0)
    scene.add(grid)

    const axes = new THREE.AxesHelper(1.5)
    scene.add(axes)

    const light = new THREE.AmbientLight(0xffffff, 0.95)
    scene.add(light)

    const resize = () => {
      if (!renderer || !el) return
      const w = el.clientWidth
      const h = el.clientHeight
      if (w < 2 || h < 2) return
      camera.aspect = w / Math.max(h, 1)
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const animate = () => {
      if (disposed || !renderer) return
      raf = requestAnimationFrame(animate)
      controls?.update()
      renderer.render(scene, camera)
    }
    animate()

    ;(async () => {
      try {
        setReady(false)
        setError(null)
        setInfo('正在加载点云…')
        const data = source === 'full'
          ? await getColoredCloudPreview(jobId, 2_000_000)
          : await getInitPoints(jobId, example ? Math.min(pointLimit, 175000) : pointLimit)
        if (disposed) return

        const positions = new Float32Array(data.positions)
        const colorAttr = data.colors instanceof Uint8Array
          ? new THREE.Uint8BufferAttribute(data.colors, 3, true)
          : new THREE.Float32BufferAttribute(new Float32Array(data.colors), 3)
        const n = data.count
        if (n <= 0) throw new Error('点云为空')

        const [minX, maxX] = viewBounds(positions, 0)
        const [minY, maxY] = viewBounds(positions, 1)
        const [minZ, maxZ] = viewBounds(positions, 2)
        const cx = (minX + maxX) * 0.5
        const cy = (minY + maxY) * 0.5
        const cz = (minZ + maxZ) * 0.5
        for (let i = 0; i < n; i++) {
          positions[i * 3] -= cx
          positions[i * 3 + 1] -= cy
          positions[i * 3 + 2] -= cz
        }

        const dx = maxX - minX
        const dy = maxY - minY
        const dz = maxZ - minZ
        const radiusFit = Math.max(Math.hypot(dx, dy, dz) * 0.5, 1)

        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
        geometry.setAttribute('color', colorAttr)
        geometry.computeBoundingSphere()

        const pointSize = source === 'full' ? 0.012 : Math.min(Math.max(radiusFit / 400, 0.015), 0.08)
        const material = new THREE.PointsMaterial({
          size: pointSize,
          vertexColors: true,
          sizeAttenuation: true,
        })
        pointsObj = new THREE.Points(geometry, material)
        scene.add(pointsObj)

        fitRef.current = { radius: radiusFit }
        grid.scale.setScalar(Math.max(radiusFit / 6, 0.5))
        grid.position.y = minY - cy  // model frame is Y-up with the floor at minY
        axes.scale.setScalar(Math.max(radiusFit / 12, 0.5))
        fitView()

        const shown = data.count.toLocaleString()
        const total = data.total.toLocaleString()
        const label = source === 'full' ? '全量着色' : '降采样'
        const note =
          (data.count < data.total
            ? `显示 ${shown} / ${total} 点（预览采样）`
            : `显示全部 ${total} 点`) + ` · ${label}`
        setInfo(note)
        setError(null)
        setReady(true)
      } catch (e) {
        if (!disposed) {
          setError(e instanceof Error ? e.message : String(e))
          setReady(false)
        }
      }
    })()

    return () => {
      disposed = true
      cancelAnimationFrame(raf)
      ro.disconnect()
      controls?.dispose()
      controlsRef.current = null
      cameraRef.current = null
      fitRef.current = null
      renderer?.dispose()
      if (renderer?.domElement.parentElement === el) {
        el.removeChild(renderer.domElement)
      }
      if (pointsObj) {
        pointsObj.geometry.dispose()
        ;(pointsObj.material as THREE.Material).dispose()
      }
    }
  }, [jobId, pointLimit, fitView, reloadKey, source, example])

  return (
    <section className={`pc-viewer-panel${variant === 'fill' ? ' pc-viewer-fill' : ''}`}>
      <div className="pc-viewer-head">
        <div>
          <h2 className="pc-viewer-title">{title}</h2>
          <p className="muted pc-viewer-sub">{subtitle}</p>
        </div>
        <div className="pc-viewer-actions">
          <span className="pc-viewer-info">{error ? '' : info}</span>
          {canShowDense && (
            <button
              type="button"
              className="btn-ghost pc-viewer-dl"
              title={source === 'full'
                ? '切换到解析导出的降采样点云 points3D.ply（训练初始化用）'
                : '切换到配准后使用多视角图像着色的稠密点云'}
              onClick={() => setSource((s) => (s === 'full' ? 'init' : 'full'))}
            >
              {source === 'full' ? '看降采样点云' : '看全量着色点云'}
            </button>
          )}
          <button type="button" className="btn-ghost pc-viewer-dl" disabled={!ready} onClick={fitView}>
            居中复位
          </button>
          {canFilter && source === 'init' && (
            <button
              type="button"
              className="btn-ghost pc-viewer-dl"
              disabled={!ready || filterBusy}
              onClick={() => setShowFilter((v) => !v)}
            >
              离群点剔除
            </button>
          )}
          <a className="btn-ghost pc-viewer-dl" href={initCloudPlyUrl(jobId)} download>
            下载降采样 PLY
          </a>
          {hasRawCloud && (
            <a
              className="btn-ghost pc-viewer-dl"
              href={rawCloudPlyUrl(jobId)}
              title={example ? '全量点云仅含 XYZ 坐标' : hasColoredRawCloud
                ? '全量点云：全部 LiDAR 扫描 1 cm 合并、去除走动物体、平面去噪与离群点滤波；BA 后多视角融合着色，坐标与高斯模型一致'
                : '完整原始点云，未降采样；保留原始 SLAM 坐标及导航相机颜色'}
              download
            >
              {example ? '下载全量 PLY（无色）' : hasColoredRawCloud ? '下载全量 PLY（鱼眼着色）' : '下载原始 PLY（全量）'}
            </a>
          )}
        </div>
      </div>

      {canFilter && showFilter && source === 'init' && (
        <div className="pc-filter-panel">
          <label className="pc-filter-field">
            <span>方法</span>
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value as OutlierMethod)}
              disabled={filterBusy}
            >
              <option value="statistical">统计滤波 (SOR)</option>
              <option value="radius">半径滤波 (ROR)</option>
            </select>
          </label>
          {method === 'statistical' ? (
            <>
              <label className="pc-filter-field">
                <span>邻居数 k</span>
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={nbNeighbors}
                  disabled={filterBusy}
                  onChange={(e) => setNbNeighbors(Number(e.target.value) || 20)}
                />
              </label>
              <label className="pc-filter-field">
                <span>标准差倍数</span>
                <input
                  type="number"
                  min={0.5}
                  max={8}
                  step={0.1}
                  value={stdRatio}
                  disabled={filterBusy}
                  onChange={(e) => setStdRatio(Number(e.target.value) || 2)}
                />
              </label>
            </>
          ) : (
            <>
              <label className="pc-filter-field">
                <span>半径 (m)</span>
                <input
                  type="number"
                  min={0.01}
                  max={5}
                  step={0.01}
                  value={radius}
                  disabled={filterBusy}
                  onChange={(e) => setRadius(Number(e.target.value) || 0.15)}
                />
              </label>
              <label className="pc-filter-field">
                <span>最少邻居</span>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={minNeighbors}
                  disabled={filterBusy}
                  onChange={(e) => setMinNeighbors(Number(e.target.value) || 5)}
                />
              </label>
            </>
          )}
          <button
            type="button"
            className="btn-primary pc-filter-run"
            disabled={!ready || filterBusy}
            onClick={() => void onFilterOutliers()}
          >
            {filterBusy ? '处理中…' : '执行剔除'}
          </button>
        </div>
      )}

      {filterMsg && <p className={filterMsg.includes('失败') || filterMsg.includes('Error') ? 'error' : 'hint'}>{filterMsg}</p>}
      {error && <p className="error">{error}</p>}
      <div ref={mountRef} className="pc-viewer-canvas" />
    </section>
  )
}
