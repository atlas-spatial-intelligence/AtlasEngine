#!/usr/bin/env python3
"""Color a world-space LiDAR map from timestamped native S20 fisheye images.

Uses the calibrated POLYFISHEYE model and Header-time body trajectory, without
counting virtual pinhole crops as independent observations. Visibility is a
conservative spherical-range z-buffer of the static map, not dynamic masking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from rosbags.highlevel import AnyReader
import yaml

try:
    from .export_s20_fisheye import (BodyTrajectory, load_calibration, ordered_parallel, project_polynomial,
                                     rigid_transform, worker_count)
except ImportError:
    from export_s20_fisheye import (BodyTrajectory, load_calibration, ordered_parallel, project_polynomial,
                                    rigid_transform, worker_count)


class FisheyeCloudColorizer:
    """Keep the best visible native-camera observation for each world point."""

    def __init__(self, xyz: np.ndarray, rgb: np.ndarray, *, zbuffer_cell_px: int = 4,
                 depth_tolerance_m: float = .08, relative_depth_tolerance: float = .01):
        self.xyz = np.asarray(xyz, dtype=np.float64)
        if (self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not len(self.xyz)
                or not np.all(np.isfinite(self.xyz))):
            raise ValueError('Expected nonempty finite world XYZ')
        if np.shape(rgb) != self.xyz.shape:
            raise ValueError('RGB must match world XYZ')
        if (zbuffer_cell_px < 1 or int(zbuffer_cell_px) != zbuffer_cell_px
                or not np.isfinite(depth_tolerance_m) or depth_tolerance_m < 0
                or not np.isfinite(relative_depth_tolerance) or relative_depth_tolerance < 0):
            raise ValueError('Invalid z-buffer parameters')
        self.rgb = np.asarray(rgb, dtype=np.uint8).copy()
        self.score = np.zeros(len(self.xyz))
        self.side = np.full(len(self.xyz), '', dtype='<U5')
        self.cell = int(zbuffer_cell_px)
        self.absolute_tolerance = depth_tolerance_m
        self.relative_tolerance = relative_depth_tolerance

    def observe(self, image_bgr: np.ndarray, camera: dict, T_camera_world: np.ndarray,
                side: str) -> dict:
        return self.apply(self.candidates(image_bgr, camera, T_camera_world, side))

    def candidates(self, image_bgr: np.ndarray, camera: dict, T_camera_world: np.ndarray,
                   side: str) -> dict:
        """Visible points with score and sampled color for one frame; reads no mutable state.

        Safe to run for several frames in parallel; ``apply`` must then be called in
        frame order so ties resolve exactly as in sequential processing.
        """
        if side not in ('left', 'right'):
            raise ValueError('Expected left or right physical camera')
        if camera.get('model_type') != 'POLYFISHEYE':
            raise ValueError('Expected POLYFISHEYE native calibration')
        height, width = camera['image_height'], camera['image_width']
        if image_bgr is None or image_bgr.shape != (height, width, 3):
            raise ValueError(f'Invalid native fisheye image dimensions on {side}')
        transform = rigid_transform(T_camera_world)
        rays = self.xyz @ transform[:3, :3].T + transform[:3, 3]
        ranges = np.linalg.norm(rays, axis=1)
        theta = np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2])
        parameters = camera['projection_parameters']
        max_angle = np.deg2rad(parameters.get('maxIncidentAngle', 120))
        if not 0 < max_angle < np.pi:
            raise ValueError('Invalid fisheye maximum incident angle')
        uv = project_polynomial(rays, parameters)
        valid = (np.all(np.isfinite(uv), axis=1) & (ranges >= .1) & (ranges <= 80)
                 & (theta < max_angle) & (uv[:, 0] >= 1) & (uv[:, 0] < width - 2)
                 & (uv[:, 1] >= 1) & (uv[:, 1] < height - 2))
        indices = np.flatnonzero(valid)
        if not len(indices):
            return {'side': side, 'projected': 0, 'visible': 0, 'indices': indices,
                    'scores': np.zeros(0), 'colors': np.zeros((0, 3), np.uint8)}
        pixels = uv[indices]
        distances = ranges[indices]
        grid_width, grid_height = (width + self.cell - 1) // self.cell, (height + self.cell - 1) // self.cell
        gx, gy = (pixels / self.cell).astype(np.int64).T
        zbuffer = np.full((grid_height, grid_width), np.inf, dtype=np.float32)
        # Fisheye depth uses radial range, including calibrated rays beyond 90°.
        np.minimum.at(zbuffer, (gy, gx), distances)
        # Neighbouring cells guard sparse silhouettes and pixel quantization.
        nearest = cv2.erode(zbuffer, np.ones((3, 3), np.uint8))[gy, gx]
        visible = distances <= nearest + np.maximum(self.absolute_tolerance, self.relative_tolerance * distances)
        indices = indices[visible]
        scores = (1 - (theta[indices] / max_angle) ** 2) ** 2 / np.maximum(ranges[indices], 1) ** 2
        # Bilinear native RGB lookup; avoid remap's 32767 output-axis limit.
        u, v = uv[indices].T
        x, y = np.floor(u).astype(int), np.floor(v).astype(int)
        dx, dy = (u - x)[:, None], (v - y)[:, None]
        samples = ((1 - dy) * ((1 - dx) * image_bgr[y, x] + dx * image_bgr[y, x + 1])
                   + dy * ((1 - dx) * image_bgr[y + 1, x] + dx * image_bgr[y + 1, x + 1]))
        return {'side': side, 'projected': int(np.count_nonzero(valid)), 'visible': int(np.count_nonzero(visible)),
                'indices': indices, 'scores': scores, 'colors': np.rint(samples[:, ::-1]).astype(np.uint8)}

    def apply(self, candidates: dict) -> dict:
        """Keep the strictly better observation per point (first one wins ties)."""
        indices, scores = candidates['indices'], candidates['scores']
        better = scores > self.score[indices]
        selected = indices[better]
        if len(selected):
            self.rgb[selected] = candidates['colors'][better]
            self.score[selected] = scores[better]
            self.side[selected] = candidates['side']
        return {'projected': candidates['projected'], 'visible': candidates['visible'],
                'updated': len(selected)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def colorize_fisheye_cloud(bag: Path, export: Path, profile_path: Path,
                          output: Path | None = None, workers: int | None = None) -> dict:
    """Replace the initialization cloud by default; explicit output leaves it alone.

    Write only after both streams pass trajectory coverage and decoding checks.
    The first successful in-place run saves the original PLY byte-for-byte.
    """
    source = export / 'sparse/0/points3D.ply'
    destination = output if output is not None else source
    destination = Path(destination).absolute()
    in_place = destination == source.absolute()
    backup = source.with_name('points3D_navigation.ply')
    if destination.resolve() == backup.resolve():
        raise ValueError('Output must not overwrite the navigation backup')
    profile = yaml.safe_load(profile_path.read_text())
    if set(profile['topics']) != {'left', 'right'} or len(set(profile['topics'].values())) != 2:
        raise ValueError('Expected two distinct left/right fisheye topics')
    calibration_path = Path(profile['calibration'])
    if not calibration_path.is_absolute():
        calibration_path = profile_path.parent / calibration_path
    calibration = load_calibration(calibration_path)
    trajectory = BodyTrajectory(export / 'info/body_trajectory.txt', profile.get('max_pose_gap_sec', .3))
    body_lidar = np.eye(4)
    body_lidar[:3, :3] = np.asarray(calibration['LIDAR_IMU_R']['data']).reshape(3, 3)
    body_lidar[:3, 3] = calibration['LIDAR_IMU_T']
    lidar_body = np.linalg.inv(rigid_transform(body_lidar))
    cameras = {topic: {'side': side, 'native': calibration['intrinsic']['fisheye_' + side],
                       'T_camera_lidar': rigid_transform(calibration['extrinsic']['lidar_' + side + 'camera']['data'])}
               for side, topic in profile['topics'].items()}
    cloud = PlyData.read(str(source))
    vertices = cloud['vertex'].data
    xyz = np.column_stack([vertices[axis] for axis in ('x', 'y', 'z')]).astype(np.float64)
    # On repeat runs always retain the original navigation colors for unseen points.
    rebuilt = ((export / 'info/hba_refinement.json').is_file()
               or (export / 'info/joint_body_refinement.json').is_file())
    original = (PlyData.read(str(backup))['vertex'].data
                if in_place and backup.is_file() and not rebuilt else vertices)
    if len(original) != len(vertices) or any(not np.array_equal(original[k], vertices[k]) for k in ('x', 'y', 'z')):
        raise ValueError('Navigation backup geometry differs from the current point cloud')
    rgb = (np.column_stack([original[k] for k in ('red', 'green', 'blue')])
           if all(k in original.dtype.names for k in ('red', 'green', 'blue'))
           else np.zeros((len(vertices), 3), dtype=np.uint8))
    colorizer = FisheyeCloudColorizer(xyz, rgb)
    counts = {side: {'input': 0, 'accepted': 0, 'out_of_trajectory': 0, 'duplicates': 0}
              for side in profile['topics']}
    observations, seen = [], set()

    def accepted_frames(reader, connections):
        """Sequential bag read and bookkeeping; heavy work happens in ``project``."""
        for conn, _, raw in reader.messages(connections=connections):
            camera = cameras[conn.topic]
            side = camera['side']
            if conn.msgtype != 'sensor_msgs/msg/CompressedImage':
                raise ValueError('Expected compressed native fisheye images')
            msg = reader.deserialize(raw, conn.msgtype)
            ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if (side, ns) in seen:
                counts[side]['duplicates'] += 1
                continue
            seen.add((side, ns))
            stamp = ns * 1e-9
            counts[side]['input'] += 1
            world_body = trajectory.at(stamp)
            if world_body is None:
                counts[side]['out_of_trajectory'] += 1
                continue
            counts[side]['accepted'] += 1
            camera_world = camera['T_camera_lidar'] @ lidar_body @ np.linalg.inv(world_body)
            yield camera, side, stamp, camera_world, np.asarray(msg.data, dtype=np.uint8)

    def project(item):
        camera, side, stamp, camera_world, data = item
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return stamp, colorizer.candidates(image, camera['native'], camera_world, side)

    with AnyReader([bag]) as reader:
        connections = [c for c in reader.connections if c.topic in cameras]
        if {c.topic for c in connections} != set(cameras):
            raise ValueError('Bag does not contain both configured fisheye topics')
        for stamp, candidates in ordered_parallel(accepted_frames(reader, connections), project,
                                                  worker_count(workers)):
            side = candidates['side']
            stats = colorizer.apply(candidates)
            observations.append({'side': side, 'header_timestamp': stamp, **stats})
            if len(observations) % 25 == 0:
                print(f'Fisheye color: {len(observations)} native frames, '
                      f'{np.count_nonzero(colorizer.score)}/{len(xyz)} points covered', flush=True)
    if any(c['input'] == 0 or c['accepted'] / c['input'] < profile.get('min_pose_coverage', .98)
           for c in counts.values()):
        raise ValueError(f'Incomplete LiDAR trajectory for fisheye coloring: {counts}')
    assigned = colorizer.score > 0
    if not np.any(assigned):
        raise ValueError('No world points have a valid fisheye color observation')
    # Preserve vertex order, XYZ types and other attributes/elements.
    dtype = [(name, vertices.dtype.fields[name][0]) for name in vertices.dtype.names
             if name not in ('red', 'green', 'blue', 'color_valid')] + [(name, 'u1') for name in ('red', 'green', 'blue')]
    if rebuilt or 'color_valid' in vertices.dtype.names:
        dtype.append(('color_valid', 'u1'))
    colored = np.empty(len(vertices), dtype=dtype)
    for name in vertices.dtype.names:
        if name not in ('red', 'green', 'blue', 'color_valid'):
            colored[name] = vertices[name]
    for i, name in enumerate(('red', 'green', 'blue')):
        colored[name] = colorizer.rgb[:, i]
    if 'color_valid' in colored.dtype.names:
        previous_valid = vertices['color_valid'] if 'color_valid' in vertices.dtype.names else np.zeros(len(vertices), bool)
        colored['color_valid'] = assigned | (previous_valid > 0)
    elements = [PlyElement.describe(colored, 'vertex') if e.name == 'vertex' else e for e in cloud.elements]
    report = {'schema': 'scanner_fisheye_color_v1', 'source': str(source.resolve()),
              'bag': str(bag.resolve()), 'profile': str(profile_path.resolve()),
              'calibration': str(calibration_path.resolve()), 'calibration_sha256': _sha256(calibration_path),
              'trajectory_sha256': _sha256(export / 'info/body_trajectory.txt'),
              'source_sha256': _sha256(source), 'output': str(destination),
              'backup': str(backup) if in_place else None,
              'points': len(xyz), 'colored_points': int(np.count_nonzero(assigned)),
              'coverage': float(np.mean(assigned)),
              'retained_navigation_points': 0 if rebuilt else int(np.count_nonzero(~assigned)),
              'unobserved_points': int(np.count_nonzero(~assigned)),
              'fallback_color_source': 'new_geometry' if rebuilt else 'navigation_geometry',
              'assigned_by_side': {s: int(np.count_nonzero(colorizer.side == s)) for s in counts},
              'selection': 'best native observation: incident-angle falloff / max(range_m, 1)^2',
              'visibility': {'source': 'static global map radial-range z-buffer',
                             'cell_px': colorizer.cell, 'neighbourhood': '3x3 minimum',
                             'absolute_tolerance_m': colorizer.absolute_tolerance,
                             'relative_tolerance': colorizer.relative_tolerance},
              'dynamic_object_masking': False, 'counts': counts, 'observations': observations}
    destination.parent.mkdir(parents=True, exist_ok=True)
    report_path = export / 'info/fisheye_colorization.json' if in_place else destination.with_suffix('.colorization.json')
    with tempfile.TemporaryDirectory(prefix='_fisheye_color-', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'colored.ply'
        PlyData(elements, text=False, byte_order='<', comments=cloud.comments,
                obj_info=cloud.obj_info).write(str(staged))
        report['output_sha256'] = _sha256(staged)
        staged_report = Path(temporary) / 'report.json'
        staged_report.write_text(json.dumps(report, indent=2))
        if in_place and not backup.exists():
            import shutil
            original_copy = Path(temporary) / 'navigation.ply'
            shutil.copy2(source, original_copy)
            original_copy.replace(backup)
        # Save old bytes for rollback if publishing the report fails.
        previous = Path(temporary) / 'previous.ply'
        had_output = destination.exists() or destination.is_symlink()
        if had_output:
            destination.rename(previous)
        try:
            staged.replace(destination)
            staged_report.replace(report_path)
        except Exception:
            destination.unlink(missing_ok=True)
            if had_output:
                previous.replace(destination)
            raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--export', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='Separate PLY; omit to update points3D.ply with a navigation backup')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    report = colorize_fisheye_cloud(args.bag.resolve(), args.export.resolve(), args.profile.resolve(), args.output)
    print(json.dumps({k: v for k, v in report.items() if k != 'observations'}, indent=2))


if __name__ == '__main__':
    main()
