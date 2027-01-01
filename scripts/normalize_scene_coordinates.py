#!/usr/bin/env python3
"""Normalize a training export before training: gravity up +Y, dominant floor y=0.

Only world-space data is transformed. Local LiDAR packets, depth values, camera
intrinsics and rig extrinsics remain unchanged. A recoverable journal prevents
double transforms after interruption. Original files are retained for audit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData

SCHEMA = 'scanner_world_y_up_v1'


def transform_w2c(qwxyz, translation, transform):
    rotation = Rotation.from_quat(np.asarray(qwxyz)[[1, 2, 3, 0]]).as_matrix()
    rotated = rotation @ transform[:3, :3].T
    return (Rotation.from_matrix(rotated).as_quat()[[3, 0, 1, 2]],
            np.asarray(translation) - rotated @ transform[:3, 3])


def transform_pose_text(text, transform):
    """COLMAP images/depths text including empty or populated observation lines."""
    output = []
    observation = False
    for line in text.splitlines():
        if line.lstrip().startswith('#'):
            output.append(line)
            continue
        if observation:
            output.append(line)
            observation = False
            continue
        if not line.strip():
            output.append(line)
            continue
        fields = line.split()
        if len(fields) < 10:
            raise ValueError('Invalid COLMAP pose row: ' + line[:120])
        q, t = transform_w2c(np.array(fields[1:5], float), np.array(fields[5:8], float), transform)
        output.append(' '.join([fields[0], *[f'{v:.17g}' for v in np.r_[q, t]], *fields[8:]]))
        observation = True
    return '\n'.join(output) + '\n'


def transform_trajectory(text, transform, scan=False):
    output = []
    first = 2 if scan else 1
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            output.append(line)
            continue
        fields = line.split()
        if len(fields) != (11 if scan else 8):
            raise ValueError('Invalid body/scan trajectory row')
        p = np.array(fields[first:first+3], float)
        q = np.array(fields[first+3:first+7], float)
        p = transform[:3, :3] @ p + transform[:3, 3]
        q = (Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(q)).as_quat()
        fields[first:first+7] = [f'{v:.17g}' for v in np.r_[p, q]]
        output.append(' '.join(fields))
    return '\n'.join(output) + '\n'


def transform_ply(source, target, transform):
    ply = PlyData.read(str(source))
    vertex = ply['vertex']
    if any(n.startswith('rot_') or n.startswith('f_rest_') for n in vertex.data.dtype.names):
        raise ValueError('Normalize before Gaussian training; refusing a partial Gaussian transform')
    xyz = np.c_[vertex['x'], vertex['y'], vertex['z']]
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    for i, key in enumerate(('x', 'y', 'z')):
        vertex[key] = xyz[:, i]
    if all(key in vertex.data.dtype.names for key in ('nx', 'ny', 'nz')):
        normals = np.c_[vertex['nx'], vertex['ny'], vertex['nz']] @ transform[:3, :3].T
        for i, key in enumerate(('nx', 'ny', 'nz')):
            vertex[key] = normals[:, i]
    ply.write(str(target))


def estimate_transform(export, log_path):
    import open3d as o3d
    text = log_path.read_text(errors='replace')
    matches = re.findall(r'IMU Initials: Gravity: ([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)', text)
    if not matches:
        raise ValueError('Missing IMU gravity evidence; cannot normalize scene automatically')
    gravity = np.array(matches[-1], float)
    # FAST-LIVO may itself rotate the complete trajectory/map after initialization.
    tail = text[text.rfind('IMU Initials: Gravity:'):]
    already_up = 'Gravity Alignment Finished' in tail
    up = np.array([0., 0., 1.]) if already_up else -gravity / np.linalg.norm(gravity)
    if not np.isfinite(up).all() or not 8 < np.linalg.norm(gravity) < 12:
        raise ValueError('Invalid initialized gravity')
    rotation = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    pc = o3d.io.read_point_cloud(str(export/'sparse/0/points3D.ply'))
    pc = pc.remove_non_finite_points().voxel_down_sample(.05)
    pc.rotate(rotation, center=(0, 0, 0))
    xyz = np.asarray(pc.points)
    trajectory = export/'info/body_trajectory.txt'
    if not trajectory.is_file():
        raise ValueError('Missing body trajectory for floor selection')
    path = np.atleast_2d(np.loadtxt(trajectory))[:, 1:4] @ rotation.T
    low = pc.select_by_index(np.flatnonzero(xyz[:, 2] < np.median(path[:, 2]) - .5))
    if len(low.points) < 100:
        raise ValueError('Insufficient observed floor points')
    o3d.utility.random.seed(7)
    plane, ids = low.segment_plane(.04, 3, 3000)
    plane = np.array(plane)
    if plane[2] < 0:
        plane = -plane
    angle = float(np.degrees(np.arccos(np.clip(plane[2], -1, 1))))
    if angle > 3 or len(ids) < max(100, .05 * len(low.points)):
        raise ValueError(f'Floor and gravity disagree: angle={angle:.3f}, inliers={len(ids)}')
    floor_z = -plane[3] / plane[2]
    z_up = np.eye(4)
    z_up[:3, :3] = rotation
    z_up[2, 3] = -floor_z
    z_to_y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    transform = z_to_y @ z_up
    ground_n = z_to_y[:3, :3] @ plane[:3]
    ground_d = float(plane[3] - ground_n @ (z_to_y[:3, :3] @ z_up[:3, 3]))
    return dict(schema=SCHEMA, status='complete', up_axis='Y', units='meters',
                gravity_source=str(log_path), initialized_gravity=gravity.tolist(),
                source_already_z_up=already_up, original_to_output=transform.tolist(),
                output_to_original=np.linalg.inv(transform).tolist(),
                floor_gravity_disagreement_degrees=angle, floor_inliers=len(ids),
                floor_height_original_aligned_z_m=float(floor_z),
                ground_plane=dict(normal=ground_n.tolist(), offset=ground_d,
                                  inliers=len(ids), total=len(low.points), tilt_deg=angle),
                ground_zero_definition='dominant measured floor plane intercept at horizontal origin; local slopes retained',
                local_data_unchanged=['depths/*.ply', 'info/deskewed_scans/*.ply', 'camera intrinsics', 'rig extrinsics'])


def normalize(export, log_path):
    export = Path(export)
    info = export/'info'
    marker = info/'coordinate_frame.json'
    journal = info/'coordinate_normalization'
    if marker.is_file():
        report = json.loads(marker.read_text())
        if report.get('schema') != SCHEMA or report.get('status') != 'complete':
            raise ValueError('Unsupported coordinate-frame marker')
        return report
    journal.mkdir(parents=True, exist_ok=True)
    plan_path = journal/'plan.json'
    originals = journal/'original'
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        report, files = plan['report'], plan['files']
    else:
        report = estimate_transform(export, log_path)
        files = {}
        sparse = export/'sparse/0'
        if any(sparse.glob('*.bin')):
            raise ValueError('Binary COLMAP models must be converted to text before normalization')
        for path in sparse.glob('*.ply'):
            files[str(path.relative_to(export))] = 'ply'
        for pattern in ('images*.txt', 'depths*.txt'):
            for path in sparse.glob(pattern):
                files[str(path.relative_to(export))] = 'pose'
        if (sparse/'points3D.txt').is_file():
            files['sparse/0/points3D.txt'] = 'points'
        if (info/'optimized_landmarks.txt').is_file():
            files['info/optimized_landmarks.txt'] = 'points'
        for path in info.glob('*images*.txt'):
            files[str(path.relative_to(export))] = 'pose'
        files['info/body_trajectory.txt'] = 'trajectory'
        if (info/'deskewed_scans/scans.txt').is_file():
            files['info/deskewed_scans/scans.txt'] = 'scans'
        for name in files:
            dest = originals/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(export/name, dest)
        plan = dict(report=report, files=files)
        tmp = plan_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(plan, indent=2))
        tmp.replace(plan_path)
    transform = np.array(report['original_to_output'])
    staged = journal/'staged'
    # Always rebuild from immutable originals, including recovery after interruption.
    for name, kind in files.items():
        source, target = originals/name, staged/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == 'ply':
            transform_ply(source, target, transform)
        elif kind == 'pose':
            target.write_text(transform_pose_text(source.read_text(), transform))
        elif kind in ('trajectory', 'scans'):
            target.write_text(transform_trajectory(source.read_text(), transform, scan=kind == 'scans'))
        elif kind == 'points':
            rows = []
            for line in source.read_text().splitlines():
                if not line.strip() or line.lstrip().startswith('#'):
                    rows.append(line)
                    continue
                fields = line.split()
                p = transform[:3, :3] @ np.array(fields[1:4], float) + transform[:3, 3]
                fields[1:4] = [f'{v:.17g}' for v in p]
                rows.append(' '.join(fields))
            target.write_text('\n'.join(rows)+'\n')
    for name in files:
        (staged/name).replace(export/name)
    source_report = info/'depth_source.json'
    if source_report.is_file():
        depth = json.loads(source_report.read_text())
        scans = info/'deskewed_scans/scans.txt'
        if scans.is_file():
            depth.setdefault('original_source_manifest_sha256', depth.get('source_manifest_sha256'))
            depth['source_manifest_sha256'] = hashlib.sha256(scans.read_bytes()).hexdigest()
        depth['world_coordinate_frame'] = SCHEMA
        source_report.write_text(json.dumps(depth, indent=2))
    color_report = info/'fisheye_colorization.json'
    if color_report.is_file():
        color = json.loads(color_report.read_text())
        color.setdefault('raw_trajectory_sha256', color.get('trajectory_sha256'))
        color.setdefault('raw_output_sha256', color.get('output_sha256'))
        color['trajectory_sha256'] = hashlib.sha256((info/'body_trajectory.txt').read_bytes()).hexdigest()
        color['output_sha256'] = hashlib.sha256((export/'sparse/0/points3D.ply').read_bytes()).hexdigest()
        color['world_coordinate_frame'] = SCHEMA
        color_report.write_text(json.dumps(color, indent=2))
    for refinement_name in ('hba_refinement.json', 'joint_body_refinement.json'):
        refinement_report = info/refinement_name
        if refinement_report.is_file():
            refinement = json.loads(refinement_report.read_text())
            refinement.setdefault('raw_body_trajectory_sha256', refinement.get('body_trajectory_sha256'))
            refinement.setdefault('raw_scan_manifest_sha256', refinement.get('scan_manifest_sha256'))
            refinement['body_trajectory_sha256'] = hashlib.sha256((info/'body_trajectory.txt').read_bytes()).hexdigest()
            refinement['scan_manifest_sha256'] = hashlib.sha256((info/'deskewed_scans/scans.txt').read_bytes()).hexdigest()
            refinement['world_coordinate_frame'] = SCHEMA
            refinement['original_to_output'] = report['original_to_output']
            refinement.setdefault('raw_output_hashes', refinement.get('output_hashes', {}))
            refinement['output_hashes'] = {name: hashlib.sha256((export/name).read_bytes()).hexdigest()
                                           for name in refinement.get('output_hashes', {})
                                           if (export/name).is_file()}
            refinement_report.write_text(json.dumps(refinement, indent=2))
    report['original_files'] = str(originals.relative_to(export))
    tmp = marker.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(marker)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(normalize(args.export, args.log), indent=2))
