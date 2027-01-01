"""3DGUT / V4 / V5 3DGS training backend adapter."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time
import subprocess
import shutil
import hashlib
import math
import logging

import numpy as np
from collections import deque

from .config import GUT_TRAIN_MODES, V4_V5_TRAIN_MODES, settings
from .gut_presets import build_v4_v5_train_args, count_colmap_images
from .store import load_meta, JobStatus, add_ply_version, job_dir, update_meta

log = logging.getLogger(__name__)


def cache_arguments(dataset: Path) -> list[str]:
    """Validate optional explicit depth cache against the current dataset."""
    args = []
    directory = settings.gut_depth_cache
    if directory is not None:
        path = Path(directory).resolve()
        manifest = json.loads((path / 'manifest.json').read_text())
        if (manifest.get('schema') != 'scanner_gut_depth_cache_v1' or
                manifest.get('units') != 'meters' or manifest.get('depth_type') != 'camera_z' or
                manifest.get('scale') != settings.gut_scale):
            raise ValueError('3DGUT 深度缓存格式、单位或分辨率不匹配')
        for name in ('images.txt', 'cameras.txt'):
            actual = hashlib.sha256((dataset / 'sparse/0' / name).read_bytes()).hexdigest()
            if manifest.get('inputs', {}).get(name) != actual:
                raise ValueError('3DGUT 深度缓存与当前场景、位姿或相机内参不匹配')
        args += ['--depth-cache', str(path)]
    return args


def _resolve_glass_zones(job_id: str, dataset: Path) -> Path | None:
    root = job_dir(job_id)
    candidates = [
        settings.glass_zones_path,
        root / 'glass-zones.json',
        dataset / 'glass-zones.json',
        dataset / 'info/glass-zones.json',
    ]
    for cand in candidates:
        if cand is None or not Path(cand).is_file():
            continue
        try:
            zones = json.loads(Path(cand).read_text()).get('zones', [])
            if zones:
                return Path(cand).resolve()
        except (OSError, ValueError, TypeError):
            continue
    return None


def _resolve_v4_v5_clouds(job_id: str, dataset: Path) -> tuple[Path, Path]:
    root = job_dir(job_id)
    full_colored = root / 'point_clouds/full_points_colored.ply'
    full_raw = root / 'point_clouds/full_points.ply'
    sparse_ply = dataset / 'sparse/0/points3D.ply'
    dense_cloud = full_colored if full_colored.is_file() else (full_raw if full_raw.is_file() else sparse_ply)
    raw_cloud = full_raw if full_raw.is_file() else dense_cloud
    return dense_cloud, raw_cloud


def validate_dataset(job_id: str, mode: str | None = None) -> Path:
    root = job_dir(job_id)
    meta = load_meta(job_id) if mode is None else None
    resolved_mode = (mode or (meta.train_mode if meta else None) or settings.train_mode).strip().lower()
    dataset = root/'export'
    if resolved_mode in V4_V5_TRAIN_MODES:
        if abs(float(settings.gut_scale) - 1.0) > 1e-6:
            raise ValueError('v5_instant_11ep_c7 / v4_hybrid_mcmc_sad5mm 需要 SCANNER_GUT_SCALE=1.0（多分辨率渐进由训练器内部调度）')
        required = ['images', 'depths', 'sparse/0/cameras.txt', 'sparse/0/images.txt',
                    'sparse/0/depths.txt', 'sparse/0/points3D.ply']
        missing = [p for p in required if not (dataset/p).exists()]
        if missing:
            raise FileNotFoundError(f'V4/V5 3DGS 数据不完整: {", ".join(missing)}')
        for line in (dataset/'sparse/0/cameras.txt').read_text().splitlines():
            if not line.strip() or line.startswith('#'): continue
            fields = line.split()
            if len(fields) < 2 or fields[1] != 'PINHOLE':
                raise ValueError('v5_instant_11ep_c7 / v4_hybrid_mcmc_sad5mm 需要 PINHOLE 虚拟视图标定')
        dense_cloud, _ = _resolve_v4_v5_clouds(job_id, dataset)
        if not dense_cloud.is_file():
            raise FileNotFoundError('V4/V5 3DGS 缺少稠密点云或 sparse/0/points3D.ply')
        quality = root/'export/info/camera_lidar_pose_quality.json'
        if quality.is_file() and not json.loads(quality.read_text()).get('passed', False):
            raise ValueError('相机/LiDAR 位姿质量检查未通过')
        return dataset

    required = ['images', 'depths', 'sparse/0/cameras.txt', 'sparse/0/images.txt',
                'sparse/0/depths.txt', 'sparse/0/points3D.ply']
    missing = [p for p in required if not (dataset/p).exists()]
    if missing:
        raise FileNotFoundError(f'3DGUT 数据不完整: {", ".join(missing)}')
    for line in (dataset/'sparse/0/cameras.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'): continue
        fields = line.split()
        if len(fields) < 2 or fields[1] not in ('PINHOLE', 'OPENCV_FISHEYE'):
            raise ValueError('3DGUT 输入需 PINHOLE 或 OPENCV_FISHEYE 标定，不能把其他畸变模型直接当鱼眼')
    header = (dataset/'sparse/0/depths.txt').read_text()[:2048]
    if settings.gut_depth_weight > 0:
        if not any(s in header for s in ('From FAST-LIVO2 deskewed scans', 'From SLAM live record', 'From FAST-LIVO2 result bag')):
            raise ValueError('3DGUT 默认深度监督要求实测逐帧 LiDAR，不能使用全局地图切片或补全深度')
        if 'From FAST-LIVO2 deskewed scans' in header:
            report = dataset/'info/depth_source.json'
            if not report.is_file(): raise ValueError('实测 LiDAR 缺少 depth_source.json')
            source = json.loads(report.read_text())
            if source.get('schema') != 'scanner_real_depth_v1' or source.get('source') != 'fast_livo_imu_deskewed_packets':
                raise ValueError('实测 LiDAR 来源报告不匹配')
    quality = root/'export/info/camera_lidar_pose_quality.json'
    if quality.is_file() and not json.loads(quality.read_text()).get('passed', False):
        raise ValueError('相机/LiDAR 位姿质量检查未通过')
    cache_arguments(dataset)
    return dataset


def run_logged(cmd, env, log, on_row, label):
    tail = deque(maxlen=15)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, env=env) as process:
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line); log.flush(); tail.append(line)
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(row, dict):
                on_row(row)
        if process.wait():
            raise RuntimeError(label + ' failed: ' + ''.join(tail)[-4000:])


def prepare_dynamic_masks(job_id: str, dataset: Path, env: dict) -> Path | None:
    """Reuse the extraction-time ignore masks, or generate them with the configured categories."""
    if not settings.gut_dynamic_masks:
        return None
    images = sorted(p.name for p in (dataset/'images').iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    output = dataset/'masks'
    manifest = output/'manifest.json'
    categories = [c.strip() for c in settings.mask_categories.split(',') if c.strip()]
    if manifest.is_file():
        previous = json.loads(manifest.read_text())
        if (previous.get('schema') == 'scanner_dynamic_masks_v2' and previous.get('stride') == 1
                and previous.get('categories') == categories
                and previous.get('score_threshold') == settings.gut_dynamic_mask_score
                and sorted(f['image'] for f in previous.get('frames', [])) == images):
            return output
    update_meta(job_id, status=JobStatus.training, stage='dynamic_masks', progress=.34)
    cmd = [str(settings.gut_python), '-u', str(Path(__file__).resolve().parents[2]/'scripts/dynamic_masks.py'),
           '--images', str(dataset/'images'), '--output', str(output), '--score', str(settings.gut_dynamic_mask_score),
           '--categories', ','.join(categories)]
    if {'moving', 'operator'} & set(categories):
        cmd += ['--export', str(dataset)]
    with (job_dir(job_id)/'train.log').open('a') as log:
        run_logged(cmd, env, log, lambda row: None, 'Dynamic masks')
    if not manifest.is_file():
        raise RuntimeError('动态物体掩码生成失败')
    return output


def prepare_v4_v5_caches(job_id: str, dataset: Path, env: dict) -> dict:
    """Build or reuse idempotent V4/V5 upstream geometry, landmark, and plane caches."""
    root = job_dir(job_id)
    prep_dir = root / '3dgut/v4_v5_prep'
    dense_cloud, raw_cloud = _resolve_v4_v5_clouds(job_id, dataset)
    scan_poses = root / 'point_clouds/full_points.scans.txt'
    if not scan_poses.is_file():
        scan_poses = dataset / 'info/deskewed_scans/scans.txt'
    ba_landmarks = dataset / 'ba_landmarks'
    glass_zones = _resolve_glass_zones(job_id, dataset)

    update_meta(job_id, status=JobStatus.training, stage='v4_v5_prep', progress=.4)
    cmd = [
        str(settings.gut_python), '-u',
        str(Path(__file__).resolve().parents[2] / 'scripts/prepare_v4_v5_caches.py'),
        '--export', str(dataset),
        '--dense-cloud', str(dense_cloud),
        '--raw-cloud', str(raw_cloud),
        '--output', str(prep_dir),
        '--scale', str(settings.gut_scale),
        '--workers', str(settings.v4_v5_prep_workers),
    ]
    if scan_poses.is_file():
        cmd += ['--scan-poses', str(scan_poses)]
    if ba_landmarks.is_dir():
        cmd += ['--ba-landmarks', str(ba_landmarks)]
    if glass_zones is not None:
        cmd += ['--glass-zones', str(glass_zones)]

    def on_row(row):
        # Subprocesses also emit local counters for individual images.
        if row.get('stage') == 'v4_v5_prep' and 'completed' in row:
            update_meta(job_id, stage='v4_v5_prep',
                        progress=.4 + .02 * min(1., row['completed'] / max(1, row.get('total', 7))))

    with (root / 'train.log').open('a') as log_f:
        run_logged(cmd, env, log_f, on_row, 'V4/V5 upstream cache preparation')

    manifest_path = prep_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError('V4/V5 上游预处理未生成 manifest.json，训练未启动')
    return json.loads(manifest_path.read_text())


def run(job_id: str) -> None:
    mode = (load_meta(job_id).train_mode or settings.train_mode).strip().lower()
    if mode not in GUT_TRAIN_MODES: raise ValueError(f'Invalid 3DGUT mode: {mode}')
    dataset = validate_dataset(job_id, mode=mode)
    root = job_dir(job_id)
    output = root/'3dgut'/f'run-{time.time_ns()}'
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(settings.cuda_device)
    env.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    prefix = settings.gut_python.resolve().parent.parent
    env['PATH'] = str(prefix/'bin')+os.pathsep+env.get('PATH', '')
    if (prefix/'bin/nvcc').is_file(): env['CUDA_HOME'] = str(prefix)
    env.setdefault('MAX_JOBS', '4')

    if mode in V4_V5_TRAIN_MODES:
        prep_manifest = prepare_v4_v5_caches(job_id, dataset, env)
        num_views = count_colmap_images(Path(prep_manifest['artifacts']['dataset']) / 'sparse/0/images.txt')
        epochs = settings.v4_v5_epochs_fast if mode == 'v5_instant_11ep_c7' else settings.v4_v5_epochs_quality
        preset_args, total_steps = build_v4_v5_train_args(
            mode,
            prep_manifest,
            output,
            num_views=num_views,
            epochs_override=epochs,
            cap_max=settings.v4_v5_cap_max,
            stage1_cap_max=settings.v4_v5_stage1_cap_max,
            preload_workers=settings.v4_v5_preload_workers,
            scale=settings.gut_scale,
        )
        update_meta(job_id, status=JobStatus.training, stage=f'{mode}_training', progress=.42)
        cmd = [str(settings.gut_python), '-u',
               str(Path(__file__).resolve().parents[2]/'scripts/train_3dgut.py'),
               *preset_args]
    else:
        strategy = 'default' if mode == '3dgut_default' else 'mcmc'
        total_steps = settings.gut_steps
        update_meta(job_id, status=JobStatus.training, stage=f'{mode}_training', progress=.42)
        cmd = [str(settings.gut_python), '-u', str(Path(__file__).resolve().parents[2]/'scripts/train_3dgut.py'),
               '--strategy', strategy, '--dataset', str(dataset), '--output', str(output), '--steps', str(settings.gut_steps),
               '--scale', str(settings.gut_scale), '--depth-weight', str(settings.gut_depth_weight),
               '--cap-max', str(settings.gut_cap_max), '--cache-frames', str(settings.gut_cache_frames)]
        cmd += cache_arguments(dataset)
        cmd += ['--ssim-weight', str(settings.gut_ssim_weight)]
        if settings.gut_depth_weight > 0 and settings.gut_depth_weight_final is not None:
            cmd += ['--depth-weight-final', str(settings.gut_depth_weight_final)]
        dense = root/'point_clouds/full_points_colored.ply'
        if settings.gut_dense_init and dense.is_file():
            cmd += ['--init-cloud', str(dense), '--init-voxel', str(settings.gut_init_voxel),
                    '--init-fill-distance', str(settings.gut_init_fill_distance)]
        if strategy == 'default':
            cmd += ['--grow-scale3d', str(settings.gut_grow_scale3d)]
            if settings.gut_reset_stop > 0:
                cmd += ['--reset-stop', str(settings.gut_reset_stop)]
        if settings.gut_appearance != 'none':
            cmd += ['--appearance', settings.gut_appearance]
            if settings.gut_appearance == 'exposure' and settings.gut_exposure_field:
                cmd += ['--appearance-model', 'gain', '--exposure-field', 'pose']
        masks = prepare_dynamic_masks(job_id, dataset, env)
        if masks is not None:
            cmd += ['--mask-dir', str(masks)]
        if settings.gut_background != 'none':
            models = {line.split()[1] for line in (dataset/'sparse/0/cameras.txt').read_text().splitlines()
                      if line.strip() and not line.startswith('#')}
            if models == {'PINHOLE'}:
                cmd += ['--background', settings.gut_background,
                        '--environment-height', str(settings.gut_environment_height)]
            else:
                log.info('environment layer skipped for %s: needs PINHOLE views, got %s', job_id, sorted(models))

    last_update = 0.
    def on_row(row):
        nonlocal last_update
        try:
            step = int(row['step'])
        except (ValueError, KeyError, TypeError):
            return
        if time.monotonic()-last_update >= 2:
            update_meta(job_id, stage=f'{mode}_training',
                        progress=.42+.5*min(1., step/max(1, total_steps)))
            last_update = time.monotonic()
    with (root/'train.log').open('a') as log_f:
        run_logged(cmd, env, log_f, on_row, f'{mode} training')
    finalize(job_id, output, mode)


def finalize(job_id: str, output: Path, requested_mode: str | None = None) -> None:
    frame = job_dir(job_id) / 'export/info/coordinate_frame.json'
    if frame.is_file():
        shutil.copy2(frame, output / 'coordinate_frame.json')
        (job_dir(job_id) / 'model').mkdir(exist_ok=True)
        shutil.copy2(frame, job_dir(job_id) / 'model/coordinate_frame.json')
    result = json.loads((output/'metrics.json').read_text())
    algo = result.get('algorithm')
    if algo not in ('3dgut_default', '3dgut_mcmc', '3dgs_default', '3dgs_mcmc'):
        raise ValueError(f'Unexpected trainer output algorithm: {algo!r}')
    mode = requested_mode if requested_mode in GUT_TRAIN_MODES else algo
    provenance_path = output / 'provenance.json'
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    config = json.loads((output/'config.json').read_text())
    if mode == 'v5_instant_11ep_c7':
        note = 'V5 快速融合 (v5_instant_11ep_c7) · 多分辨率渐进 + Thin-Shell + LiDAR Planes v2 + Hybrid MCMC'
    elif mode == 'v4_hybrid_mcmc_sad5mm':
        note = 'V4 高质融合 (v4_hybrid_mcmc_sad5mm) · Thin-Shell + LiDAR Planes v2 + Hybrid MCMC (SAD 5mm)'
    else:
        label = '梯度增密' if mode == '3dgut_default' else 'MCMC'
        depth_labels = []
        if config['depth_weight'] > 0:
            depth_labels.append('实测 LiDAR 深度' + (' + 全局投影' if provenance.get('depth_cache') else ''))
        depth_label = ' + '.join(depth_labels) or 'RGB 监督'
        note = f'3DGUT + {label} · {depth_label}'
    version = add_ply_version(job_id, output/'model.ply', source=mode, note=note)
    values = result['metrics']
    metrics = dict(source=mode, gaussian_count=result['points'], ply_path=version.filename,
                   train=dict(iteration=result['final_step'], psnr=values['PSNR'], ssim=values['SSIM']))
    (job_dir(job_id)/'model/metrics.json').write_text(json.dumps(metrics, indent=2))
    (job_dir(job_id)/'model/3dgut-run.json').write_text(json.dumps(dict(output=str(output), preset=mode, **result), indent=2))
    warning = export_viewer_bundle(job_id, output, version.id)
    update_meta(job_id, status=JobStatus.ready, stage='ready', progress=1., error=None,
                train_mode=mode, ply_path=version.filename, current_version_id=version.id, metrics=metrics,
                **({'warning': warning} if warning else {}))


def export_viewer_bundle(job_id: str, output: Path, version_id: str) -> str | None:
    """Streamed LOD bundle (+ environment layer) for the browser viewer; failure only warns."""
    if not settings.viewer_lod_enabled:
        return None
    root = job_dir(job_id)
    target = root/'model/viewer'
    environment = output/'environment.ply'
    update_meta(job_id, stage='viewer_lod', progress=.99)
    try:
        cmd = [str(settings.gut_python), str(Path(__file__).resolve().parents[2]/'scripts/export_viewer_lod.py'),
               '--model', str(output/'model.ply'), '--output', str(target), '--levels', settings.viewer_lod_levels,
               '--gpu', settings.viewer_lod_gpu, '--tool', str(settings.viewer_lod_tool)]
        if environment.is_file():
            cmd += ['--environment', str(environment)]
        with (root/'train.log').open('a') as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
        report = json.loads((target/'export.json').read_text())
        report['version_id'] = version_id
        (target/'export.json').write_text(json.dumps(report, indent=2))
        (target/'settings.json').write_text(json.dumps(viewer_settings(root/'export')))
        if (output/'environment.png').is_file():
            shutil.copy2(output/'environment.png', target/'environment.png')
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning('viewer LOD export failed for %s: %s', job_id, exc)
        shutil.rmtree(target, ignore_errors=True)
        return f'流式浏览包生成失败，仍可下载完整 PLY: {exc}'


def _open_view(centers: np.ndarray, cloud: Path, *, centered: bool = False) -> tuple[list[float], list[float]] | None:
    """Choose a captured position with clear sight lines across the whole 75° view."""
    if not cloud.is_file():
        return None
    try:
        from plyfile import PlyData
        vertices = PlyData.read(str(cloud))['vertex'].data
        sample = vertices[::max(1, math.ceil(len(vertices) / 80000))]
        xyz = np.column_stack([sample[key] for key in 'xyz'])
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
    except Exception as exc:  # A missing or unreadable optional cloud must not invalidate the LOD.
        log.warning('Camera preview will use the capture path: %s', exc)
        return None

    # A second preview should look down a corridor, not along its nearest wall.
    weights = np.exp(-np.square(np.arange(-7, 8) / 3)) if centered else None
    best, view = 0., None
    for eye in centers[::max(1, math.ceil(len(centers) / 80))]:
        # Nearest surface in each 5° sector at eye height. Unobserved sectors
        # have no score, so missing data cannot look like a wide open room.
        band = xyz[abs(xyz[:, 1] - eye[1]) < .45]
        dx, dz = band[:, 0] - eye[0], band[:, 2] - eye[2]
        bins = np.floor(np.arctan2(dz, dx) * (36 / np.pi)).astype(int) % 72
        depth = np.full(72, np.inf)
        np.minimum.at(depth, bins, np.hypot(dx, dz))
        depth[~np.isfinite(depth)] = 0.
        arcs = np.lib.stride_tricks.sliding_window_view(np.pad(depth, 7, mode='wrap'), 15)
        scores = np.average(np.log1p(np.minimum(arcs, 12.)), axis=1, weights=weights)
        scores[np.count_nonzero(arcs >= 1., axis=1) < 13] = 0.
        k = int(scores.argmax())
        if scores[k] > best:
            angle = (k + .5) * np.pi / 36
            target = eye + [np.cos(angle), 0., np.sin(angle)]
            best, view = scores[k], (eye.tolist(), target.tolist())
    return view


def _capture_path(images: Path) -> tuple[np.ndarray, np.ndarray]:
    """Distinct capture centers and forward directions from a COLMAP export."""
    from scipy.spatial.transform import Rotation

    path, directions = [], []
    with images.open() as lines:
        for line in lines:
            if not line.strip() or line.startswith('#'):
                continue
            fields = line.split(maxsplit=9)
            if len(fields) != 10:
                continue
            next(lines, None)  # COLMAP's companion POINTS2D row can be very large.
            pose = np.asarray(fields[1:8], dtype=float)
            if not np.isfinite(pose).all() or not np.linalg.norm(pose[:4]):
                continue
            r = Rotation.from_quat(pose[[1, 2, 3, 0]]).as_matrix()
            center = -r.T @ pose[4:]
            # Multiple views of the same exposure and the two lenses share a location.
            if path and np.linalg.norm(center - path[-1]) < .4:
                continue
            path.append(center)
            directions.append(r[2])
    if not path:
        raise ValueError('No valid camera poses')

    return np.asarray(path), np.asarray(directions)


def _viewer_camera(images: Path) -> tuple[list[float], list[float]]:
    """Start at normal scan height, using the path alone if the cloud is sparse."""
    centers, directions = _capture_path(images)
    height = np.median(centers[:, 1])
    view = _open_view(centers[abs(centers[:, 1] - height) <= .3], images.with_name('points3D.ply'))
    if view is not None:
        return view
    # Short/stationary captures use a horizontal camera near the typical scan height.
    i = int(np.argmin(abs(centers[:, 1] - height)))
    eye, forward = centers[i], directions[i].copy()
    forward[1] = 0
    norm = np.linalg.norm(forward)
    forward = forward / norm if norm > 1e-6 else np.array([0., 0., -1.])
    best = 2.
    for i, start in enumerate(centers):
        if abs(start[1] - height) > .3:
            continue
        # Only use sight lines that follow the actual path. A chord across a
        # corner could point straight into a wall even if both ends are valid.
        offsets = centers[i + 1:i + 25] - start
        for n in range(len(offsets) - 1, 0, -1):
            delta = offsets[n].copy()
            delta[1] = 0
            distance = np.linalg.norm(delta)
            if distance <= best:
                continue
            unit = delta / distance
            along = offsets[:n + 1] @ unit
            if np.max(np.diff(np.r_[0., along])) > 1.6 or np.any(along < -.1):
                continue
            if np.max(np.linalg.norm(offsets[:n + 1] - along[:, None] * unit, axis=1)) < .45:
                eye, forward, best = start, unit, distance
                break
    return eye.tolist(), (eye + forward).tolist()


def second_preview_camera(export: Path, model: Path, first: dict) -> dict:
    """Prefer a distant, unobstructed captured position at eye level."""
    eye = np.asarray(first['position'], dtype=float)
    try:
        sparse = export / 'sparse/0'
        centers, _ = _capture_path(sparse / 'images.txt')
        level = centers[abs(centers[:, 1] - eye[1]) <= .3]
        distance = np.linalg.norm(level - eye, axis=1)
        if len(level) and distance.max() >= 1.:
            far = level[distance >= max(1., np.quantile(distance, .6))]
            # Use the trained surfaces. The raw scan can still contain the operator.
            view = _open_view(far, model, centered=True)
            if view is not None:
                return dict(position=view[0], target=view[1], fov=first['fov'])
    except (OSError, ValueError):
        pass
    # With a stationary capture, pan at the known safe position.
    x, y, z = np.asarray(first['target']) - eye
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    return dict(first, target=(eye + [c*x + s*z, y, c*z - s*x]).tolist())


def viewer_settings(export: Path) -> dict:
    """SuperSplat viewer settings for a gravity-aligned (+Y) reconstruction."""
    try:
        position, target = _viewer_camera(export/'sparse/0/images.txt')
    except (OSError, ValueError):
        position, target = [0., 1.5, 0.], [0., 1.5, -1.]
    return dict(version=2, tonemapping='none', highPrecisionRendering=False,
                background=dict(color=[0., 0., 0.]),
                postEffectSettings=dict(sharpness=dict(enabled=False, amount=0), bloom=dict(enabled=False, intensity=1, blurLevel=2),
                                        grading=dict(enabled=False, brightness=0, contrast=1, saturation=1, tint=[1, 1, 1]),
                                        vignette=dict(enabled=False, intensity=.5, inner=.3, outer=.75, curvature=1),
                                        fringing=dict(enabled=False, intensity=.5)),
                animTracks=[], cameras=[dict(initial=dict(position=position, target=target, fov=75))],
                annotations=[], startMode='default')
