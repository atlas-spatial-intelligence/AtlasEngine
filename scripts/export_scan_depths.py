#!/usr/bin/env python3
"""Pair calibrated camera views with real FAST-LIVO2 IMU-deskewed packets.

Input XYZ is in LiDAR coordinates at each LIO endpoint, with an independent
world<-LiDAR pose. Re-express those measured points at the image timestamp;
never synthesize observations from a fused world map or extrapolate a pose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

try:
    from .colmap_io import load_rig_extrinsics, parse_colmap_images_txt, pose_w2c_from_qvec_t
except ImportError:
    from colmap_io import load_rig_extrinsics, parse_colmap_images_txt, pose_w2c_from_qvec_t


SOURCE = 'fast_livo_imu_deskewed_packets'


def read_scan_index(directory: Path, max_duration: float) -> list[dict]:
    manifest = directory / 'scans.txt'
    if not manifest.is_file():
        raise ValueError('Missing deskewed scans.txt; rebuild FAST-LIVO2 and re-extract the raw bag')
    scans = []
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 11:
            raise ValueError(f'Invalid deskewed scan index row: {line}')
        values = np.asarray(fields[:9], dtype=float)
        begin, end = values[:2]
        if not np.all(np.isfinite(values)) or end <= begin or end - begin > max_duration:
            raise ValueError(f'Invalid/excessively long deskewed packet interval: {begin}, {end}')
        path = (directory / fields[10]).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError(f'Missing/invalid deskewed packet: {fields[10]}')
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(values[5:9]).as_matrix()
        pose[:3, 3] = values[2:5]
        scans.append({'begin': begin, 'end': end, 'T_world_lidar': pose,
                      'points': int(fields[9]), 'path': path})
    if not scans or np.any(np.diff([s['end'] for s in scans]) <= 0):
        raise ValueError('Deskewed scan endpoints must be nonempty and strictly increasing')
    return scans


def match_scan(scans: list[dict], stamp: float, max_residual: float) -> dict:
    if not np.isfinite(stamp) or stamp < scans[0]['end'] or stamp > scans[-1]['end']:
        raise ValueError(f'Image timestamp outside deskewed scan trajectory: {stamp}')
    times = np.asarray([scan['end'] for scan in scans])
    index = int(np.searchsorted(times, stamp))
    choices = [j for j in (index - 1, index) if 0 <= j < len(scans)]
    nearest = min(choices, key=lambda j: abs(times[j] - stamp))
    if abs(times[nearest] - stamp) > max_residual:
        raise ValueError(f'No deskewed packet near image {stamp}: nearest residual={abs(times[nearest] - stamp):.6f}s')
    # A missing interval must not be bridged just because one endpoint is close.
    if index < len(scans) and stamp > scans[index]['begin'] + 1e-6:
        pass
    elif index > 0 and abs(stamp - times[index - 1]) <= 1e-6:
        pass
    else:
        raise ValueError(f'Image timestamp falls in an unrecorded scan interval: {stamp}')
    return scans[nearest]


def align_measured_points(points: np.ndarray, T_world_source_lidar: np.ndarray,
                          T_target_lidar_world: np.ndarray) -> np.ndarray:
    relative = T_target_lidar_world @ T_world_source_lidar
    return np.asarray(points) @ relative[:3, :3].T + relative[:3, 3]


def save_binary_xyz(path: Path, points: np.ndarray) -> None:
    vertices = np.empty(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    for axis, name in enumerate(('x', 'y', 'z')):
        vertices[name] = points[:, axis]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False, byte_order='<').write(str(path))


def export_scan_depths(export: Path, *, max_time_residual: float = .11,
                       max_scan_duration: float = .3, min_points: int = 1000,
                       min_range: float = .1, max_range: float = 80.) -> dict:
    if not 0 < max_time_residual <= max_scan_duration or min_points < 2 or not 0 <= min_range < max_range:
        raise ValueError('Invalid real-depth matching or range parameters')
    info = export / 'info'
    rig = json.loads((info / 'camera_rig.json').read_text())
    extrinsics = load_rig_extrinsics(info)
    entries = parse_colmap_images_txt(export / 'sparse/0/images.txt')
    frames = {frame['name']: frame for frame in rig['frames']}
    if not entries or len(frames) != len(entries) or {e['name'] for e in entries} != set(frames):
        raise ValueError('Camera rig timestamps do not match the exported image sequence')
    source_dir = info / 'deskewed_scans'
    scans = read_scan_index(source_dir, max_scan_duration)
    # Validate every timestamp before touching an existing depth export.
    matches = {}
    for entry in entries:
        frame = frames[entry['name']]
        if frame['camera_id'] != entry['camera_id']:
            raise ValueError('Camera rig ID differs from images.txt')
        matches[frame['timestamp']] = match_scan(scans, frame['timestamp'], max_time_residual)

    staging = export / f'_real_depths-{time.time_ns()}'
    staging.mkdir()
    rows, frame_report, cache, counts, residuals = [], [], {}, [], []
    source_cache = {}
    try:
        for index, entry in enumerate(entries, start=1):
            stamp = frames[entry['name']]['timestamp']
            scan = matches[stamp]
            camera_world = pose_w2c_from_qvec_t(entry['qw'], entry['qx'], entry['qy'], entry['qz'],
                                               entry['tx'], entry['ty'], entry['tz'])
            target_world = np.linalg.inv(extrinsics[entry['camera_id']]) @ camera_world
            name = f'{index:05d}.ply'
            if stamp in cache:
                original, original_pose, count = cache[stamp]
                if not np.allclose(target_world, original_pose, atol=1e-7, rtol=0):
                    raise ValueError('Virtual views disagree about the same timestamped LiDAR pose')
                (staging / name).symlink_to(original)
            else:
                source = scan['path']
                if source not in source_cache:
                    vertices = PlyData.read(str(source))['vertex']
                    points = np.c_[vertices['x'], vertices['y'], vertices['z']].astype(np.float64)
                    if len(points) != scan['points']:
                        raise ValueError(f'Deskewed scan point count differs from manifest: {source}')
                    source_cache[source] = points
                measured = source_cache[source]
                valid = np.all(np.isfinite(measured), axis=1)
                ranges = np.linalg.norm(measured, axis=1)
                valid &= (ranges >= min_range) & (ranges <= max_range)
                aligned = align_measured_points(measured[valid], scan['T_world_lidar'], target_world)
                count = len(aligned)
                if count < min_points:
                    raise ValueError(f'Insufficient real LiDAR returns for {entry["name"]}: {count} < {min_points}')
                save_binary_xyz(staging / name, aligned)
                cache[stamp] = (name, target_world, count)
            q = Rotation.from_matrix(target_world[:3, :3]).as_quat()[[3, 0, 1, 2]]
            values = ' '.join(f'{v:.12g}' for v in np.r_[q, target_world[:3, 3]])
            rows.append(f'{index} {values} 1 {name}\n\n')
            residual = abs(stamp - scan['end'])
            counts.append(count)
            residuals.append(residual)
            frame_report.append({'image': entry['name'], 'depth': name, 'image_timestamp': stamp,
                                 'scan_timestamp': scan['end'], 'scan_begin': scan['begin'],
                                 'source_scan': scan['path'].name, 'time_residual_sec': residual,
                                 'points': count})
        report = {'schema': 'scanner_real_depth_v1', 'source': SOURCE, 'required': True,
                  'coordinate_frame': 'LiDAR at image Header timestamp',
                  'motion_compensation': 'FAST-LIVO2 IMU deskew to LIO endpoint; rigid re-expression at image time',
                  'source_manifest_sha256': hashlib.sha256((source_dir / 'scans.txt').read_bytes()).hexdigest(),
                  'images': len(entries), 'unique_capture_times': len(cache),
                  'available_packets': len(scans), 'selected_packets': len(source_cache),
                  'point_count': {'min': min(counts), 'median': float(np.median(counts)), 'max': max(counts)},
                  'time_residual_sec': {'max': max(residuals), 'median': float(np.median(residuals))},
                  'limits': {'max_time_residual_sec': max_time_residual, 'max_scan_duration_sec': max_scan_duration,
                             'min_points': min_points, 'min_range': min_range, 'max_range': max_range},
                  'frames': frame_report}
        text = '# From FAST-LIVO2 deskewed scans\n# Real measured XYZ, LiDAR W2C at image timestamp\n' + ''.join(rows)
        staged_poses = staging / 'depths.txt'
        staged_poses.write_text(text)
        staged_report = staging / 'depth_source.json'
        staged_report.write_text(json.dumps(report, indent=2))
        destination = export / 'depths'
        backup = export / f'_old_depths-{time.time_ns()}'
        had_old = destination.exists() or destination.is_symlink()
        metadata_paths = [export / 'sparse/0/depths.txt', info / 'depth_source.json']
        old_metadata = {path: path.read_bytes() if path.is_file() else None for path in metadata_paths}
        if had_old:
            destination.rename(backup)
        try:
            destination.mkdir()
            for ply in staging.glob('*.ply'):
                ply.rename(destination / ply.name)
            staged_poses.replace(export / 'sparse/0/depths.txt')
            staged_report.replace(info / 'depth_source.json')
        except Exception:
            if destination.exists():
                shutil.rmtree(destination)
            if had_old:
                backup.rename(destination)
            for path, content in old_metadata.items():
                if content is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(content)
            raise
        if had_old:
            if backup.is_symlink():
                backup.unlink()
            else:
                shutil.rmtree(backup)
        return report
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--max-time-residual', type=float, default=.11)
    parser.add_argument('--max-scan-duration', type=float, default=.3)
    parser.add_argument('--min-points', type=int, default=1000)
    args = parser.parse_args()
    report = export_scan_depths(args.export.resolve(), max_time_residual=args.max_time_residual,
                                max_scan_duration=args.max_scan_duration, min_points=args.min_points)
    print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2))


if __name__ == '__main__':
    main()
