#!/usr/bin/env python3
"""Transactional adapter for an optional external pure-CPU LiDAR HBA binary (SCANNER_HBA_BINARY).

Only real, local deskewed LiDAR packets become optimizer scans. Camera poses
are recomputed from the optimized body trajectory via the calibrated rig and
subsequently refined by the backend's LiDAR-prior camera BA.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

try:
    from .export_s20_fisheye import BodyTrajectory, load_calibration, rigid_transform, export_final_poses
    from .export_scan_depths import read_scan_index
except ImportError:
    from export_s20_fisheye import BodyTrajectory, load_calibration, rigid_transform, export_final_poses
    from export_scan_depths import read_scan_index


DEFAULT_BINARY = (Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
                  / 'atlasengine/HBA-build/lidar_hba')
EXPORT_PARTS = ('images', 'sparse', 'depths', 'info')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _xyz(path: Path, count: int | None = None) -> np.ndarray:
    vertices = PlyData.read(str(path))['vertex']
    points = np.column_stack([vertices[k] for k in ('x', 'y', 'z')]).astype(np.float64)
    if count is not None and len(points) != count:
        raise ValueError(f'Scan point count differs from original manifest: {path}')
    if not np.all(np.isfinite(points)):
        raise ValueError(f'Nonfinite points in real scan: {path}')
    return points


def _pcd(path: Path, points: np.ndarray) -> None:
    # Binary XYZ avoids text expansion for production packet sizes.
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
              'FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {len(points)}\nDATA binary\n')
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(np.asarray(points, dtype='<f4').tobytes())


def stage_manifest(export: Path, stage: Path, options: dict, *, calibration_root: Path | None = None) -> Path:
    export, stage = Path(export).resolve(), Path(stage).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    rig_path = export / 'info/camera_rig.json'
    rig = json.loads(rig_path.read_text())
    calibration_path = Path(rig['calibration'])
    if not calibration_path.is_absolute():
        calibration_path = Path(calibration_root or export) / calibration_path
    calibration_path = calibration_path.resolve()
    calibration = load_calibration(calibration_path)
    body_lidar = np.eye(4)
    body_lidar[:3, :3] = np.asarray(calibration['LIDAR_IMU_R']['data']).reshape(3, 3)
    body_lidar[:3, 3] = calibration['LIDAR_IMU_T']
    body_lidar = rigid_transform(body_lidar)
    max_gap = float(options.get('max_pose_gap_sec', .3))
    trajectory = BodyTrajectory(export / 'info/body_trajectory.txt', max_gap)
    scans = read_scan_index(export / 'info/deskewed_scans', float(options.get('max_scan_duration_sec', .3)))
    if len(scans) < 2:
        raise ValueError('LiDAR HBA needs at least two real scan endpoints')
    if np.any(np.diff([s['end'] for s in scans]) > max_gap):
        raise ValueError('Real scan trajectory contains an unsupported interpolation gap')
    body_frames, inputs = [], []
    hashes = {name: sha256(export / name) for name in
              ('info/camera_rig.json', 'info/body_trajectory.txt',
               'info/deskewed_scans/scans.txt', 'sparse/0/images.txt', 'sparse/0/cameras.txt')}
    hashes['calibration'] = sha256(calibration_path)
    (stage / 'scans').mkdir(exist_ok=True)
    for index, scan in enumerate(scans):
        pose = scan['T_world_lidar'] @ np.linalg.inv(body_lidar)
        existing = trajectory.at(scan['end'])
        if existing is None or not np.allclose(existing, pose, atol=2e-4, rtol=0):
            raise ValueError('Real scan body endpoint disagrees with recorded body trajectory')
        body_frames.append({'timestamp': scan['end'], 'T_world_body': pose.tolist()})
        target = stage / 'scans' / f'{index:08d}.pcd'
        _pcd(target, _xyz(scan['path'], scan['points']))
        relative = str(scan['path'].relative_to(export))
        hashes[relative] = sha256(scan['path'])
        inputs.append({'timestamp': scan['end'], 'begin_timestamp': scan['begin'],
                       'path': str(target), 'source_path': relative,
                       'source_sha256': hashes[relative], 'staged_sha256': sha256(target),
                       'point_count': scan['points']})
    source_files = {key: str(calibration_path.resolve() if key == 'calibration' else export / key)
                    for key in hashes}
    manifest = {'version': 'atlas_lidar_hba_v1', 'schema': 'atlas_lidar_hba_v1',
                'source_root': str(export), 'source_files': source_files,
                'body_from_lidar': body_lidar.tolist(), 'body_frames': body_frames,
                'scans': inputs, 'source_hashes': hashes,
                'options': {k: v for k, v in options.items()
                            if k not in ('hba_prepass', 'hba_only', 'require_cuda_sift')}}
    path = stage / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return path


def publish_export(candidate: Path, destination: Path) -> None:
    """Publish a complete export with rollback on a failed directory rename."""
    with tempfile.TemporaryDirectory(prefix='_export-rollback-', dir=destination.parent) as tmp:
        backup = Path(tmp)
        moved_old, published = [], []
        try:
            for name in EXPORT_PARTS:
                target, source = destination / name, candidate / name
                if target.exists() or target.is_symlink():
                    target.rename(backup / name)
                    moved_old.append(name)
                if source.exists():
                    source.rename(target)
                    published.append(name)
        except BaseException:
            for name in reversed(published):
                (destination / name).rename(candidate / name)
            for name in reversed(moved_old):
                (backup / name).rename(destination / name)
            raise


def _fuse(candidate: Path, scans: list[dict], poses: np.ndarray, options: dict) -> dict:
    voxel, budget = float(options.get('fusion_voxel_m', .03)), int(options.get('fusion_max_points', 2_000_000))
    if voxel < 0 or not np.isfinite(voxel) or budget < 1:
        raise ValueError('Invalid HBA fusion voxel or point budget')
    points = np.empty((0, 3))

    def reduce(xyz):
        if voxel:
            _, indices = np.unique(np.floor(xyz / voxel).astype(np.int64), axis=0, return_index=True)
            xyz = xyz[np.sort(indices)]
        if len(xyz) > budget:
            xyz = xyz[np.linspace(0, len(xyz) - 1, budget, dtype=int)]
        return xyz

    for scan, pose in zip(scans, poses):
        xyz = _xyz(scan['path'], scan['points'])
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        points = np.concatenate((points, xyz))
        if len(points) > 2 * budget:
            points = reduce(points)
    points = reduce(points)
    if not len(points):
        raise ValueError('Optimized real scans produced an empty world map')
    vertices = np.zeros(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                           ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                                           ('color_valid', 'u1')])
    for axis, name in enumerate(('x', 'y', 'z')):
        vertices[name] = points[:, axis]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False, byte_order='<').write(
        str(candidate / 'sparse/0/points3D.ply'))
    return {'points': len(points), 'voxel_m': voxel, 'max_points': budget,
            'unobserved_color': 'black, color_valid=0; no navigation index transfer'}


def refine_hba(export: Path, *, binary: Path | None = None, options: dict | None = None,
               runner=None, finalize=None) -> dict:
    """Run pure-CPU LiDAR HBA, rebuild derived data, then publish one candidate.

    ``finalize`` exports measured depths and native colors inside the candidate;
    any exception leaves every existing export file and baseline untouched.
    Solver files remain in a sibling ``<export-name>_hba_runs`` directory,
    independently of candidate publication or temporary staging cleanup.
    """
    export, options = Path(export).resolve(), dict(options or {})
    binary = Path(binary or DEFAULT_BINARY).resolve()
    if runner is None and not binary.is_file():
        raise FileNotFoundError(f'LiDAR HBA binary missing: {binary}. Build HBA (pure CPU, no CUDA needed); '
                                'set SCANNER_HBA_BINARY to the built binary.')
    if (export / 'info/coordinate_frame.json').exists():
        raise ValueError('LiDAR HBA requires an unnormalized raw-world export; re-extract before refining')
    with tempfile.TemporaryDirectory(prefix='_lidar-hba-', dir=export.parent) as tmp:
        stage = Path(tmp)
        candidate = stage / 'candidate'
        candidate.mkdir()
        for name in EXPORT_PARTS:
            if (export / name).is_dir():
                # Dereference existing depth symlinks: candidate writes must never
                # mutate a baseline/source through a shared symbolic link.
                shutil.copytree(export / name, candidate / name, symlinks=False)
        baseline = candidate / 'info/hba_baseline'
        if baseline.exists() or (candidate / 'info/joint_baseline').exists():
            raise ValueError('Export already contains an HBA baseline; re-extract raw LIO before refining again')
        baseline.mkdir()
        for name, source in {'body_trajectory.txt': 'info/body_trajectory.txt',
                             'scans.txt': 'info/deskewed_scans/scans.txt',
                             'images.txt': 'sparse/0/images.txt',
                             'camera_rig.json': 'info/camera_rig.json',
                             'points3D.ply': 'sparse/0/points3D.ply'}.items():
            shutil.copy2(candidate / source, baseline / name)
        if (candidate / 'sparse/0/points3D.txt').is_file():
            shutil.copy2(candidate / 'sparse/0/points3D.txt', baseline / 'points3D.txt')
        shutil.copy2(baseline / 'images.txt', candidate / 'sparse/0/images_lio.txt')
        shutil.copy2(baseline / 'points3D.ply', candidate / 'sparse/0/points3D_navigation.ply')
        manifest_path = stage_manifest(candidate, stage / 'input', options, calibration_root=export)
        # Keep numerical results outside the temporary candidate transaction.
        # The manifest copy records exact input identity; temporary scan paths
        # are an audit of this run, not an automatic-resume contract.
        runs = export.parent / f'{export.name}_hba_runs'
        runs.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix='run-', dir=runs))
        retained_manifest = run / 'input_manifest.json'
        shutil.copy2(manifest_path, retained_manifest)
        manifest_path = retained_manifest
        manifest = json.loads(manifest_path.read_text())
        manifest_hash = sha256(manifest_path)
        output = run / 'output'
        if runner is None:
            try:
                subprocess.run([str(binary), '--manifest', str(manifest_path), '--output', str(output)], check=True)
            except subprocess.CalledProcessError as exc:
                try:
                    failure = json.loads((output / 'hba_summary.json').read_text())
                except (OSError, ValueError):
                    failure = {}
                reason = failure.get('error') or f'backend exited with status {exc.returncode}; see extraction log'
                phase = failure.get('failed_phase', 'backend')
                raise RuntimeError(f'LiDAR HBA failed ({phase}): {reason}; results retained at {run}') from exc
        else:
            runner(manifest_path, output)
        summary = json.loads((output / 'hba_summary.json').read_text())
        summary['run_directory'] = str(run)
        if (summary.get('mode') != 'hba_only'
                or summary.get('solved') is not True
                or summary.get('solution_written') is not True):
            raise ValueError(f'LiDAR HBA did not write a solved result: {summary.get("termination_reason")}')
        if (sha256(manifest_path) != manifest_hash
                or summary.get('input_manifest_sha256') != manifest_hash
                or summary.get('source_hashes') != manifest['source_hashes']):
            raise ValueError('LiDAR HBA input/source provenance hash mismatch')
        # Reject a solver which modified its inputs while claiming success.
        for name, digest in manifest['source_hashes'].items():
            path = Path(manifest['source_files'][name])
            if sha256(path) != digest:
                raise ValueError(f'LiDAR HBA modified source provenance: {name}')
        for scan in manifest['scans']:
            if sha256(Path(scan['path'])) != scan['staged_sha256']:
                raise ValueError('LiDAR HBA modified a staged real scan')
        rows = np.loadtxt(output / 'optimized_body_poses.txt', comments='#', ndmin=2)
        times = np.array([frame['timestamp'] for frame in manifest['body_frames']])
        if rows.shape != (len(times), 8) or not np.all(np.isfinite(rows)):
            raise ValueError('Invalid/nonfinite optimized body pose rows')
        if not np.array_equal(rows[:, 0], times):
            raise ValueError('Optimized body timestamps differ from immutable real scan endpoints')
        if not np.allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1, atol=1e-6, rtol=0):
            raise ValueError('Optimized body quaternion is not unit length')
        np.savetxt(candidate / 'info/body_trajectory.txt', rows, fmt='%.17g',
                   header='HBA (LiDAR only); timestamp tx ty tz qx qy qz qw')
        scans = read_scan_index(candidate / 'info/deskewed_scans', float(options.get('max_scan_duration_sec', .3)))
        body_lidar = np.array(manifest['body_from_lidar'])
        poses, scan_rows = [], []
        for scan, row in zip(scans, rows):
            body = np.eye(4)
            body[:3, :3], body[:3, 3] = Rotation.from_quat(row[4:8]).as_matrix(), row[1:4]
            lidar = body @ body_lidar
            poses.append(lidar)
            values = [scan['begin'], scan['end'], *lidar[:3, 3], *Rotation.from_matrix(lidar[:3, :3]).as_quat()]
            scan_rows.append(' '.join(f'{v:.17g}' for v in values) + f' {scan["points"]} {scan["path"].name}\n')
        (candidate / 'info/deskewed_scans/scans.txt').write_text(
            '# HBA (LiDAR-only) body trajectory; original local scans\n' + ''.join(scan_rows))
        export_final_poses(candidate, body_lidar, max_gap=float(options.get('max_pose_gap_sec', .3)))
        summary['fusion'] = _fuse(candidate, scans, np.asarray(poses), options)
        # The old text model describes the old navigation geometry; PLY is the fused map.
        (candidate / 'sparse/0/points3D.txt').unlink(missing_ok=True)
        # Keep input identity/provenance, with no dangling temporary paths.
        audit = json.loads(json.dumps(manifest))
        audit['source_root'] = '.'
        baseline_sources = {'info/body_trajectory.txt': 'info/hba_baseline/body_trajectory.txt',
                            'info/deskewed_scans/scans.txt': 'info/hba_baseline/scans.txt',
                            'sparse/0/images.txt': 'info/hba_baseline/images.txt',
                            'info/camera_rig.json': 'info/hba_baseline/camera_rig.json'}
        audit['source_files'] = {name: location if name == 'calibration' else baseline_sources.get(name, name)
                                 for name, location in audit['source_files'].items()}
        for scan in audit['scans']:
            scan['path'] = scan['source_path']
        (candidate / 'info/hba_input.json').write_text(json.dumps(audit, indent=2))
        summary['schema'] = 'scanner_lidar_hba_v1'
        summary['world_coordinate_frame'] = 'raw_lio'
        summary['body_trajectory_sha256'] = sha256(candidate / 'info/body_trajectory.txt')
        summary['scan_manifest_sha256'] = sha256(candidate / 'info/deskewed_scans/scans.txt')
        (candidate / 'info/hba_refinement.json').write_text(json.dumps(summary, indent=2))
        if finalize is not None:
            finalize(candidate)
        outputs = ['info/body_trajectory.txt', 'info/deskewed_scans/scans.txt',
                   'info/camera_rig.json', 'sparse/0/images.txt',
                   'sparse/0/points3D.ply', 'sparse/0/depths.txt', 'info/depth_source.json']
        summary['output_hashes'] = {name: sha256(candidate / name) for name in outputs if (candidate / name).is_file()}
        (candidate / 'info/hba_refinement.json').write_text(json.dumps(summary, indent=2))
        publish_export(candidate, export)
        return summary
