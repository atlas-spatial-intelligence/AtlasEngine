import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js'
import { loadBlobWithProgress, sceneMeshUrl } from '../api'
import { viewBounds } from './viewBounds'

type CameraMode = 'orbit' | 'fly'

export default function MeshViewer({ jobId, upAxis = 'Z' }: { jobId: string; upAxis?: 'Y' | 'Z' }) {
  const [cameraMode, setCameraMode] = useState<CameraMode>('orbit')
  const modeRef = useRef<((mode: CameraMode) => void) | null>(null)
  const mountRef = useRef<HTMLDivElement>(null)
  const renderRef = useRef<(() => void) | null>(null)
  const fitRef = useRef<(() => void) | null>(null)
  const materialRef = useRef<THREE.MeshStandardMaterial | null>(null)
  const [info, setInfo] = useState('准备加载网格…')
  const [error, setError] = useState('')
  const [ready, setReady] = useState(false)
  const [wireframe, setWireframe] = useState(false)
  const [reload, setReload] = useState(0)

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return
    const abort = new AbortController()
    let renderer: THREE.WebGLRenderer | undefined
    let controls: OrbitControls | undefined
    let geometry: THREE.BufferGeometry | undefined
    let material: THREE.MeshStandardMaterial | undefined
    let observer: ResizeObserver | undefined
    let animation = 0
    let detachKeyboard = () => {}
    setCameraMode('orbit')
    setReady(false)
    setError('')
    setWireframe(false)
    setInfo('正在下载网格…')
    async function load() {
      try {
        const blob = await loadBlobWithProgress(sceneMeshUrl(jobId), (pct, bytes, total) => {
          if (!abort.signal.aborted) setInfo(`下载网格 ${total ? pct.toFixed(0) + '%' : (bytes / 1048576).toFixed(1) + ' MB'}`)
        }, abort.signal)
        if (abort.signal.aborted) return
        setInfo('正在解析三角网格…')
        const buffer = await blob.arrayBuffer()
        if (abort.signal.aborted) return
        geometry = new PLYLoader().parse(buffer)
        // PLY exports may store doubles; WebGL vertex buffers require float32.
        for (const name of ['position', 'normal']) {
          const attribute = geometry.getAttribute(name)
          if (attribute && attribute.array instanceof Float64Array) {
            geometry.setAttribute(name, new THREE.Float32BufferAttribute(attribute.array, attribute.itemSize))
          }
        }
        const positions = geometry.getAttribute('position')
        const faces = (geometry.index?.count ?? 0) / 3
        if (!positions?.count || !faces) throw new Error('文件没有三角面，无法作为网格显示')
        if (!geometry.hasAttribute('normal')) geometry.computeVertexNormals()
        geometry.computeBoundingSphere()
        const sphere = geometry.boundingSphere!
        if (!Number.isFinite(sphere.radius) || sphere.radius <= 0) throw new Error('网格坐标范围无效')
        // Surface reconstruction can leave disconnected patches beyond windows.
        // Frame the main room while keeping the full mesh inside the far plane.
        const bounds = [0, 1, 2].map(axis => viewBounds(positions.array, axis, 0.03))
        const center = new THREE.Vector3().fromArray(bounds.map(([lo, hi]) => (lo + hi) / 2))
        const extent = Math.hypot(...bounds.map(([lo, hi]) => hi - lo)) / 2
        const radius = extent > 0 ? Math.min(extent, sphere.radius) : sphere.radius
        if (!extent) center.copy(sphere.center)
        geometry.translate(-center.x, -center.y, -center.z)
        const scene = new THREE.Scene()
        scene.background = new THREE.Color('#101010')
        const camera = new THREE.PerspectiveCamera(50, 1, 0.01, sphere.radius * 100)
        camera.up.set(0, upAxis === 'Y' ? 1 : 0, upAxis === 'Y' ? 0 : 1)
        renderer = new THREE.WebGLRenderer({ antialias: true })
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
        mount!.appendChild(renderer.domElement)
        controls = new OrbitControls(camera, renderer.domElement)
        controls.enableDamping = true
        const canvas = renderer.domElement
        canvas.tabIndex = 0
        canvas.setAttribute('aria-label', '网格视角：W/S 前后，A/D 左右，Q/E 下降上升')
        const keys = new Set<string>()
        const movementKeys = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight'])
        let mode: CameraMode = 'orbit'
        let dragging = false
        let lookDistance = 1
        const lookDirection = new THREE.Vector3()
        const lookRight = new THREE.Vector3()
        const changeMode = (next: CameraMode) => {
          if (mode === next) return
          keys.clear()
          dragging = false
          if (document.pointerLockElement === canvas) document.exitPointerLock()
          if (next === 'fly') {
            lookDistance = Math.max(camera.position.distanceTo(controls!.target), 0.1)
          }
          // Recreate orbit controls to discard pending damping and drag state.
          const position = camera.position.clone()
          const orientation = camera.quaternion.clone()
          controls!.dispose()
          controls = new OrbitControls(camera, canvas)
          camera.position.copy(position)
          camera.quaternion.copy(orientation)
          controls.enableDamping = true
          controls.enabled = next === 'orbit'
          camera.getWorldDirection(lookDirection)
          controls.target.copy(camera.position).addScaledVector(lookDirection, lookDistance)
          controls.addEventListener('change', () => renderRef.current?.())
          mode = next
          setCameraMode(next)
          renderRef.current?.()
        }
        modeRef.current = changeMode
        const captureMouse = () => {
          if (document.pointerLockElement !== canvas) {
            const pending = canvas.requestPointerLock?.()
            pending?.catch(() => { /* Drag-to-look remains available if capture is denied. */ })
          }
        }
        const clearKeys = () => { keys.clear(); dragging = false }
        const pointerDown = (event: PointerEvent) => {
          if (mode !== 'fly' || event.button !== 0) return
          dragging = true
          captureMouse()
        }
        const pointerUp = () => { dragging = false }
        const pointerMove = (event: PointerEvent) => {
          if (mode !== 'fly' || (document.pointerLockElement !== canvas && !dragging)) return
          camera.getWorldDirection(lookDirection)
          const yaw = -event.movementX * 0.002
          const pitch = -event.movementY * 0.002
          lookDirection.applyAxisAngle(camera.up, yaw)
          lookRight.crossVectors(lookDirection, camera.up).normalize()
          const elevation = Math.asin(THREE.MathUtils.clamp(lookDirection.dot(camera.up), -1, 1))
          const limit = Math.PI / 2 - 0.01
          lookDirection.applyAxisAngle(lookRight, THREE.MathUtils.clamp(elevation + pitch, -limit, limit) - elevation)
          controls!.target.copy(camera.position).addScaledVector(lookDirection, lookDistance)
          camera.lookAt(controls!.target)
          renderRef.current?.()
        }
        const lockChanged = () => {
          if (document.pointerLockElement !== canvas) clearKeys()
        }
        const focusCanvas = () => canvas.focus({ preventScroll: true })
        const onKeyDown = (event: KeyboardEvent) => {
          if (event.ctrlKey || event.metaKey || event.altKey) {
            clearKeys()
            return
          }
          if (event.code === 'Digit1' || event.code === 'Digit2') {
            event.preventDefault()
            changeMode(event.code === 'Digit1' ? 'orbit' : 'fly')
            if (mode === 'fly') captureMouse()
            return
          }
          if (movementKeys.has(event.code)) {
            if (!event.code.startsWith('Shift') && mode === 'orbit') {
              changeMode('fly')
              captureMouse()
            }
            event.preventDefault()
            keys.add(event.code)
          }
        }
        const onKeyUp = (event: KeyboardEvent) => { keys.delete(event.code) }
        canvas.addEventListener('pointerdown', pointerDown)
        window.addEventListener('pointerup', pointerUp)
        document.addEventListener('pointermove', pointerMove)
        document.addEventListener('pointerlockchange', lockChanged)
        canvas.addEventListener('pointerdown', focusCanvas)
        canvas.addEventListener('keydown', onKeyDown)
        window.addEventListener('keyup', onKeyUp)
        canvas.addEventListener('blur', clearKeys)
        window.addEventListener('blur', clearKeys)
        document.addEventListener('visibilitychange', clearKeys)
        detachKeyboard = () => {
          clearKeys()
          if (document.pointerLockElement === canvas) document.exitPointerLock()
          canvas.removeEventListener('pointerdown', pointerDown)
          window.removeEventListener('pointerup', pointerUp)
          document.removeEventListener('pointermove', pointerMove)
          document.removeEventListener('pointerlockchange', lockChanged)
          canvas.removeEventListener('pointerdown', focusCanvas)
          canvas.removeEventListener('keydown', onKeyDown)
          window.removeEventListener('keyup', onKeyUp)
          canvas.removeEventListener('blur', clearKeys)
          window.removeEventListener('blur', clearKeys)
          document.removeEventListener('visibilitychange', clearKeys)
        }
        const forward = new THREE.Vector3()
        const right = new THREE.Vector3()
        const movement = new THREE.Vector3()
        material = new THREE.MeshStandardMaterial({
          vertexColors: geometry.hasAttribute('color'), color: geometry.hasAttribute('color') ? 0xffffff : 0xc5d5da,
          side: THREE.DoubleSide, roughness: 0.9, metalness: 0,
        })
        materialRef.current = material
        scene.add(new THREE.Mesh(geometry, material))
        scene.add(new THREE.HemisphereLight(0xffffff, 0x899ba5, 2))
        const light = new THREE.DirectionalLight(0xffffff, 2)
        light.position.set(0.5, -0.8, 1)
        camera.add(light)
        scene.add(camera)
        const fit = () => {
          changeMode('orbit')
          keys.clear()
          const halfFov = Math.atan(Math.tan(THREE.MathUtils.degToRad(25)) * Math.min(camera.aspect, 1))
          const distance = radius / Math.sin(halfFov)
          camera.position.copy(new THREE.Vector3(1, upAxis === 'Y' ? 0.8 : -1, upAxis === 'Y' ? 1 : 0.8).normalize().multiplyScalar(distance))
          controls!.target.set(0, 0, 0)
          controls!.update()
        }
        fitRef.current = fit
        const resize = () => {
          const width = Math.max(mount!.clientWidth, 1)
          const height = Math.max(mount!.clientHeight, 1)
          renderer!.setSize(width, height)
          camera.aspect = width / height
          camera.updateProjectionMatrix()
          renderRef.current?.()
        }
        observer = new ResizeObserver(resize)
        observer.observe(mount!)
        resize()
        fit()
        const render = () => renderer!.render(scene, camera)
        renderRef.current = render
        controls.addEventListener('change', render)
        render()
        let previousTime = performance.now()
        const animate = (time: number) => {
          const dt = Math.min(Math.max((time - previousTime) / 1000, 0), 0.05)
          previousTime = time
          if (mode === 'fly' && keys.size) {
            camera.getWorldDirection(forward)
            right.setFromMatrixColumn(camera.matrixWorld, 0)
            const axis = (positive: string, negative: string) => Number(keys.has(positive)) - Number(keys.has(negative))
            movement.copy(forward).multiplyScalar(axis('KeyW', 'KeyS'))
              .addScaledVector(right, axis('KeyD', 'KeyA'))
              .addScaledVector(camera.up, axis('KeyE', 'KeyQ'))
            if (movement.lengthSq() > 0) {
              const speed = 4 * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 3 : 1)
              movement.normalize().multiplyScalar(speed * dt)
              // Move the orbit target too, preserving heading and mouse navigation.
              camera.position.add(movement)
              controls!.target.add(movement)
              renderRef.current?.()
            }
          }
          if (mode === 'orbit') controls!.update()
          animation = requestAnimationFrame(animate)
        }
        animation = requestAnimationFrame(animate)
        setInfo(`${positions.count.toLocaleString()} 顶点 · ${faces.toLocaleString()} 三角面`)
        setReady(true)
      } catch (e) {
        if (!abort.signal.aborted) {
          setError(e instanceof Error ? e.message : String(e))
          setInfo('网格加载失败')
        }
      }
    }
    void load()
    return () => {
      abort.abort()
      cancelAnimationFrame(animation)
      detachKeyboard()
      observer?.disconnect()
      controls?.dispose()
      geometry?.dispose()
      material?.dispose()
      renderer?.dispose()
      renderer?.domElement.remove()
      renderRef.current = null
      modeRef.current = null
      fitRef.current = null
      materialRef.current = null
    }
  }, [jobId, reload, upAxis])

  return (
    <section className="pc-viewer-fill">
      <div className="pc-viewer-head">
        <div>
          <strong className="pc-viewer-title">Mesh 网格</strong>
          <div className="pc-viewer-sub">
            {cameraMode === 'orbit'
              ? '环绕：左键绕目标旋转 · 右键平移 · 滚轮缩放；按 WASDQE 进入飞行 · 2 切换飞行'
              : '飞行：点击画面后移动鼠标转头 · W/S 前后 · A/D 左右 · Q/E 升降（Q 下 / E 上）· Shift 加速 · Esc 释放鼠标 · 1 切回环绕'}
          </div>
        </div>
        <div className="pc-viewer-actions">
          <button className="btn btn-ghost" disabled={!ready} aria-pressed={cameraMode === 'orbit'}
            onClick={() => modeRef.current?.('orbit')}>环绕模式</button>
          <button className="btn btn-ghost" disabled={!ready} aria-pressed={cameraMode === 'fly'}
            onClick={() => modeRef.current?.('fly')}>飞行模式</button>
          <button className="btn btn-ghost" disabled={!ready} onClick={() => fitRef.current?.()}>居中</button>
          <button className="btn btn-ghost" disabled={!ready} aria-pressed={wireframe} onClick={() => {
            if (materialRef.current) materialRef.current.wireframe = !wireframe
            renderRef.current?.()
            setWireframe(!wireframe)
          }}>{wireframe ? '显示实体' : '显示线框'}</button>
          <a className="btn btn-ghost" href={sceneMeshUrl(jobId)} download="scene_mesh.ply">下载 Mesh</a>
          {error && <button className="btn btn-ghost" onClick={() => setReload(v => v + 1)}>重试</button>}
        </div>
      </div>
      <div className="pc-viewer-info" role="status">{info}</div>
      {error && <div role="alert">{error}</div>}
      <div ref={mountRef} className="pc-viewer-canvas" aria-label="三角网格查看器" />
    </section>
  )
}
