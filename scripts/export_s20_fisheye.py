#!/usr/bin/env python3
"""Rectify SHARE POLYFISHEYE streams and attach timestamped LiDAR body poses.

Each physical fisheye becomes several distortion-free pinhole cameras. All
virtual cameras keep their own calibrated rigid transform and COLMAP camera ID.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
import time

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp
import yaml


class CalibrationLoader(yaml.SafeLoader):
    pass


CalibrationLoader.add_constructor(
    'tag:yaml.org,2002:opencv-matrix',
    lambda loader, node: loader.construct_mapping(node, deep=True),
)


def load_calibration(path: Path) -> dict:
    # Read the actual numeric lists: OpenCV FileStorage misreads integer-only
    # lists tagged dt:d in some device files (notably LIDAR_IMU_R).
    text = path.read_text()
    if text.startswith('%YAML:1.0'):
        text = '\n'.join(text.splitlines()[1:])
    return yaml.load(text, Loader=CalibrationLoader)


def rigid_transform(matrix) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float64).reshape(4, 4).copy()
    if not np.all(np.isfinite(result)) or not np.allclose(result[3], [0, 0, 0, 1]):
        raise ValueError('Invalid homogeneous calibration transform')
    u, singular, vt = np.linalg.svd(result[:3, :3])
    if np.max(abs(singular - 1)) > 1e-4 or np.linalg.det(u @ vt) < 0:
        raise ValueError('Calibration rotation is not a proper rigid rotation')
    result[:3, :3] = u @ vt  # Device rotations are rounded to six decimals.
    return result


def project_polynomial(rays: np.ndarray, parameters: dict) -> np.ndarray:
    """r(theta)=theta+k2 theta²+...+k7 theta⁷; native affine pixel map."""
    if parameters.get('p1', 0) != 0 or parameters.get('p2', 0) != 0:
        raise ValueError('Nonzero POLYFISHEYE tangential terms require a model extension')
    rays = np.asarray(rays, dtype=np.float64)
    radius = np.linalg.norm(rays[..., :2], axis=-1)
    theta = np.arctan2(radius, rays[..., 2])
    distorted = theta.copy()
    for order in range(2, 8):
        distorted += float(parameters[f'k{order}']) * theta ** order
    factor = np.divide(distorted, radius, out=np.zeros_like(radius), where=radius > 1e-12)
    x, y = rays[..., 0] * factor, rays[..., 1] * factor
    return np.stack((parameters['A11'] * x + parameters['A12'] * y + parameters['u0'],
                     parameters['A22'] * y + parameters['v0']), axis=-1)


def rectification_maps(camera: dict, rotation_native_virtual: np.ndarray,
                       width: int, height: int, hfov_deg: float) -> tuple:
    """Narrow a view when necessary so every output pixel samples real input."""
    p = camera['projection_parameters']
    if camera.get('model_type') != 'POLYFISHEYE':
        raise ValueError('Expected a POLYFISHEYE calibration')
    if width < 32 or height < 32 or not 0 < hfov_deg < 150:
        raise ValueError('Invalid virtual camera size or field of view')
    cx, cy = (width - 1) / 2, (height - 1) / 2
    base_focal = width / (2 * np.tan(np.deg2rad(hfov_deg / 2)))

    def mapping(focal, sample=False):
        xs = np.linspace(0, width - 1, 65) if sample else np.arange(width)
        ys = np.linspace(0, height - 1, 49) if sample else np.arange(height)
        x, y = np.meshgrid((xs - cx) / focal, (ys - cy) / focal)
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ rotation_native_virtual.T
        uv = project_polynomial(rays, p)
        angle = np.arctan2(np.linalg.norm(rays[..., :2], axis=-1), rays[..., 2])
        valid = ((uv[..., 0] >= 1) & (uv[..., 0] < camera['image_width'] - 2)
                 & (uv[..., 1] >= 1) & (uv[..., 1] < camera['image_height'] - 2)
                 & (angle <= np.deg2rad(p.get('maxIncidentAngle', 120))))
        return uv, valid

    focal = base_focal
    for _ in range(60):
        _, valid = mapping(focal, sample=True)
        if np.all(valid):
            uv, valid = mapping(focal)
            if np.all(valid):
                return (uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32),
                        [float(focal), float(focal), cx, cy])
        focal *= 1.035
    raise ValueError('Virtual view cannot fit in calibrated image support')


class BodyTrajectory:
    def __init__(self, path: Path, max_gap: float = .3):
        rows = np.loadtxt(path, comments='#', ndmin=2)
        if rows.shape[1] != 8 or len(rows) < 2 or not np.all(np.isfinite(rows)):
            raise ValueError('Expected timestamp tx ty tz qx qy qz qw body trajectory')
        if np.any(np.diff(rows[:, 0]) < 0):
            raise ValueError('Body trajectory timestamps run backwards')
        rows = rows[np.r_[True, np.diff(rows[:, 0]) > 0]]
        if len(rows) < 2:
            raise ValueError('Body trajectory has fewer than two unique timestamps')
        self.times, self.positions = rows[:, 0], rows[:, 1:4]
        self.slerp = Slerp(self.times, Rotation.from_quat(rows[:, 4:8]))
        self.max_gap = max_gap

    def at(self, stamp: float) -> np.ndarray | None:
        if stamp < self.times[0] or stamp > self.times[-1]:
            return None  # Never attach an extrapolated/frozen end pose.
        j = min(max(int(np.searchsorted(self.times, stamp)), 1), len(self.times) - 1)
        if self.times[j] - self.times[j - 1] > self.max_gap:
            return None
        pose = np.eye(4)
        pose[:3, :3] = self.slerp([stamp]).as_matrix()[0]
        pose[:3, 3] = [np.interp(stamp, self.times, self.positions[:, axis]) for axis in range(3)]
        return pose


def header_stamp_ns(raw: bytes, ros2: bool) -> int:
    """Read std_msgs/Header.stamp without deserializing the (multi-MB) image payload.

    ROS1: uint32 seq, uint32 sec, uint32 nsec. ROS2 CDR: 4-byte encapsulation
    header (byte 1 odd = little endian), then int32 sec, uint32 nanosec.
    """
    if ros2:
        order = '<' if raw[1] & 1 else '>'
        sec, nsec = struct.unpack_from(order + 'iI', raw, 4)
    else:
        sec, nsec = struct.unpack_from('<II', raw, 4)
    return sec * 10**9 + nsec


def worker_count(requested: int | None = None) -> int:
    if requested is None:
        requested = int(os.environ.get('SCANNER_FISHEYE_WORKERS', 8))
    return max(0, requested)


def ordered_parallel(items, function, workers: int):
    """Yield function(item) in input order with at most 2×workers items in flight."""
    if workers <= 0:
        for item in items:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='fisheye') as pool:
        pending = deque()
        try:
            for item in items:
                pending.append(pool.submit(function, item))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def export_final_poses(export: Path, body_lidar: np.ndarray, *, max_gap: float = .3) -> None:
    """Attach final body poses to existing crops without rectifying images again."""
    path = export / 'info/camera_rig.json'
    rig = json.loads(path.read_text())
    trajectory = BodyTrajectory(export / 'info/body_trajectory.txt', max_gap)
    rows = []
    names = set()
    for index, frame in enumerate(rig['frames'], 1):
        if frame['name'] in names:
            raise ValueError('Duplicate image identity in camera rig')
        names.add(frame['name'])
        camera = rig['cameras'][str(frame['camera_id'])]
        body = trajectory.at(float(frame['timestamp']))
        if body is None:
            raise ValueError('Final body trajectory does not support image Header timestamp')
        camera_world = rigid_transform(camera['T_camera_lidar']) @ np.linalg.inv(body @ body_lidar)
        quaternion = Rotation.from_matrix(camera_world[:3, :3]).as_quat()[[3, 0, 1, 2]]
        values = ' '.join(f'{v:.17g}' for v in np.r_[quaternion, camera_world[:3, 3]])
        rows.append(f'{index} {values} {frame["camera_id"]} {frame["name"]}\n\n')
    (export / 'sparse/0/images.txt').write_text('# HBA optimized body rig, W2C\n' + ''.join(rows))
    rig['pose_source'] = 'LiDAR HBA body trajectory, linear translation + SLERP'
    rig['body_from_lidar'] = np.asarray(body_lidar).tolist()
    path.write_text(json.dumps(rig, indent=2))


def export_fisheye(bag: Path, export: Path, profile_path: Path, workers: int | None = None) -> dict:
    profile = yaml.safe_load(profile_path.read_text())
    calibration_path = Path(profile['calibration'])
    if not calibration_path.is_absolute():
        calibration_path = profile_path.parent / calibration_path
    calibration = load_calibration(calibration_path)
    trajectory = BodyTrajectory(export / 'info/body_trajectory.txt', profile.get('max_pose_gap_sec', .3))
    body_lidar = np.eye(4)
    body_lidar[:3, :3] = np.asarray(calibration['LIDAR_IMU_R']['data']).reshape(3, 3)
    body_lidar[:3, 3] = calibration['LIDAR_IMU_T']
    body_lidar = rigid_transform(body_lidar)
    width, height = int(profile['width']), int(profile['height'])
    cameras, sides = {}, {}
    cv2.setNumThreads(4)
    for side, topic in profile['topics'].items():
        native = calibration['intrinsic'][f'fisheye_{side}']
        native_lidar = rigid_transform(calibration['extrinsic'][f'lidar_{side}camera']['data'])
        sides[topic] = {'side': side, 'native': native, 'cameras': []}
        for view in profile['views']:
            native_virtual = Rotation.from_euler('xy', [view.get('pitch_deg', 0), view.get('yaw_deg', 0)], degrees=True).as_matrix()
            map_x, map_y, intrinsics = rectification_maps(native, native_virtual, width, height, profile['hfov_deg'])
            virtual_native = np.eye(4)
            virtual_native[:3, :3] = native_virtual.T
            camera_id = len(cameras) + 1
            cameras[camera_id] = {'side': side, 'view': view['name'], 'map_x': map_x, 'map_y': map_y,
                                  'intrinsics': intrinsics, 'T_camera_lidar': virtual_native @ native_lidar}
            sides[topic]['cameras'].append(camera_id)

    # Check temporal coverage before decoding hundreds of full-resolution frames.
    counts = {topic: {'input': 0, 'accepted': 0, 'out_of_trajectory': 0} for topic in sides}
    with AnyReader([bag]) as reader:
        connections = [c for c in reader.connections if c.topic in sides]
        if {c.topic for c in connections} != set(sides):
            raise ValueError('Bag does not contain both configured fisheye topics')
        for conn, _, raw in reader.messages(connections=connections):
            ns = header_stamp_ns(raw, reader.is2)
            stamp = (ns // 10**9) + (ns % 10**9) * 1e-9  # Same float as sec + nanosec * 1e-9.
            counts[conn.topic]['input'] += 1
            counts[conn.topic]['accepted' if trajectory.at(stamp) is not None else 'out_of_trajectory'] += 1
    if any(c['input'] == 0 or c['accepted'] / c['input'] < profile.get('min_pose_coverage', .98) for c in counts.values()):
        raise ValueError(f'Incomplete LiDAR trajectory for fisheye capture times: {counts}')

    staging = export / f'_fisheye-{time.time_ns()}'
    (staging / 'images').mkdir(parents=True)
    poses, frames = [], []

    def accepted_messages(reader, connections):
        """Sequential bag read; names/indices are assigned here, so order is fixed."""
        next_index = 1
        for conn, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, conn.msgtype)
            sec, nsec = msg.header.stamp.sec, msg.header.stamp.nanosec
            stamp_ns = sec * 10**9 + nsec
            stamp = sec + nsec * 1e-9
            body_world = trajectory.at(stamp)
            if body_world is None:
                continue
            ids = sides[conn.topic]['cameras']
            names = [f'{next_index + k:06d}_{cameras[c]["side"]}_{cameras[c]["view"]}.jpg' for k, c in enumerate(ids)]
            next_index += len(ids)
            data = np.asarray(msg.data, dtype=np.uint8)
            yield conn.topic, stamp_ns, stamp, body_world, data, list(zip(ids, names))

    def rectify(item):
        """Thread worker: OpenCV releases the GIL in decode, remap and encode."""
        topic, stamp_ns, stamp, body_world, data, views = item
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        native = sides[topic]['native']
        if image is None or image.shape[:2] != (native['image_height'], native['image_width']):
            raise ValueError(f'Invalid native fisheye image dimensions on {topic}')
        for camera_id, name in views:
            camera = cameras[camera_id]
            rectified = cv2.remap(image, camera['map_x'], camera['map_y'], cv2.INTER_LINEAR)
            if not cv2.imwrite(str(staging / 'images' / name), rectified, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f'Cannot write {name}')
        return stamp_ns, stamp, body_world, views

    try:
        with AnyReader([bag]) as reader:
            connections = [c for c in reader.connections if c.topic in sides]
            for stamp_ns, stamp, body_world, views in ordered_parallel(
                    accepted_messages(reader, connections), rectify, worker_count(workers)):
                for camera_id, name in views:
                    camera = cameras[camera_id]
                    index = len(poses) + 1
                    # T_W_B * T_B_L * T_L_V: independently for each camera/time.
                    world_camera = body_world @ body_lidar @ np.linalg.inv(camera['T_camera_lidar'])
                    camera_world = np.linalg.inv(world_camera)
                    qxyzw = Rotation.from_matrix(camera_world[:3, :3]).as_quat()
                    q = qxyzw[[3, 0, 1, 2]]
                    values = ' '.join(f'{v:.12g}' for v in np.r_[q, camera_world[:3, 3]])
                    poses.append(f'{index} {values} {camera_id} {name}\n\n')
                    frames.append({'name': name, 'camera_id': camera_id, 'timestamp': stamp,
                                   'timestamp_ns': stamp_ns, 'capture_id': f'{camera["side"]}:{stamp_ns}'})
                if len(poses) % 100 == 0:
                    print(f'Fisheye: exported {len(poses)} virtual images', flush=True)
        (staging / 'images.txt').write_text('# Timestamp-aligned virtual pinhole views, W2C\n' + ''.join(poses))
        camera_rows = [f'{key} PINHOLE {width} {height} ' + ' '.join(f'{v:.12g}' for v in c['intrinsics']) + '\n' for key, c in cameras.items()]
        (staging / 'cameras.txt').write_text('# Calibrated rectified cameras\n' + ''.join(camera_rows))
        manifest = {'schema': 'scanner_camera_rig_v1', 'calibration': str(calibration_path.resolve()),
                    'trajectory': 'info/body_trajectory.txt', 'pose_source': 'FAST-LIVO2 body trajectory, linear translation + SLERP',
                    'width': width, 'height': height, 'counts': counts, 'frames': frames,
                    'cameras': {str(key): {'side': c['side'], 'view': c['view'],
                                          'T_camera_lidar': c['T_camera_lidar'].tolist(),
                                          'intrinsics': c['intrinsics']} for key, c in cameras.items()}}
        # Publish only after every image was decoded and written successfully.
        sparse, info = export / 'sparse/0', export / 'info'
        for name in ('images.txt', 'cameras.txt'):
            shutil.copy2(sparse / name, info / ('navigation_' + name))
            (staging / name).replace(sparse / name)
        shutil.rmtree(export / 'images')
        (staging / 'images').rename(export / 'images')
        (info / 'camera_rig.json').write_text(json.dumps(manifest, indent=2))
        # Prior depths belong to the navigation camera sequence.
        if (export / 'depths').exists():
            shutil.rmtree(export / 'depths')
        (sparse / 'depths.txt').unlink(missing_ok=True)
        return {'images': len(poses), 'cameras': len(cameras), 'counts': counts}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', type=Path, required=True)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_fisheye(args.bag.resolve(), args.export.resolve(), args.profile.resolve()), indent=2))


if __name__ == '__main__':
    main()
