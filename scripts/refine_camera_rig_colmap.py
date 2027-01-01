#!/usr/bin/env python3
"""Refine all exported fisheye views with fixed same-native-exposure COLMAP rigs.

Only images.txt is replaced after whole-export quality checks. The original LIO
poses, rig, packet poses, body trajectory and map stay in the LIO world. This is
the validated offline visual BA, not a joint LiDAR/IMU SLAM backend.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def dump(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + '\n')


def poses(path):
    rows, observation = [], False
    for line in Path(path).read_text().splitlines():
        if line.lstrip().startswith('#'):
            continue
        if observation:
            observation = False
            continue
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 10:
            raise ValueError('Invalid COLMAP pose row')
        q = np.array(fields[1:5], float)
        if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5:
            raise ValueError('Invalid pose quaternion')
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        transform[:3, 3] = np.array(fields[5:8], float)
        if not np.isfinite(transform).all():
            raise ValueError('Non-finite camera pose')
        rows.append(dict(id=int(fields[0]), name=fields[9], camera_id=int(fields[8]),
                         w2c=transform.tolist()))
        observation = True
    if not rows or len({r['id'] for r in rows}) != len(rows) or len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate camera poses')
    return rows


def matrix(value):
    result = np.asarray(value, float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError('Invalid rigid transform')
    if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-9) or not np.allclose(
        result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-7
    ) or not np.isclose(np.linalg.det(result[:3, :3]), 1, atol=1e-7):
        raise ValueError('Non-rigid transform')
    return result


def check_native_rigs(rows, rig):
    """Check each eye at its own Header time, without assuming paired exposures."""
    cameras = rig['cameras']
    references = {}
    for cid, camera in cameras.items():
        if camera['side'] not in ('left', 'right'):
            raise ValueError('Unsupported native camera side')
        if camera['view'] == 'front':
            if camera['side'] in references:
                raise ValueError('Duplicate front reference')
            references[camera['side']] = int(cid)
        matrix(camera['T_camera_lidar'])
    if set(references) != {'left', 'right'}:
        raise ValueError('Both native eyes need a front reference view')
    groups = {}
    for row in rows:
        camera = cameras[str(row['camera_id'])]
        key = (camera['side'], row['timestamp'])
        group = groups.setdefault(key, {})
        if row['camera_id'] in group:
            raise ValueError('Duplicate view in native exposure')
        group[row['camera_id']] = row
    for (side, _), group in groups.items():
        expected = {int(cid) for cid, c in cameras.items() if c['side'] == side}
        if set(group) != expected:
            raise ValueError('Incomplete native exposure')
        reference = group[references[side]]
        native = matrix(cameras[str(references[side])]['T_camera_lidar'])
        for cid, row in group.items():
            relative = matrix(cameras[str(cid)]['T_camera_lidar']) @ np.linalg.inv(native)
            # Same optical center is required: visual Sim(3) must not scale a
            # physical baseline inside a fixed rig during alignment.
            if np.linalg.norm(relative[:3, 3]) > 1e-7:
                raise ValueError('Virtual views must share the native optical center')
            if not np.allclose(matrix(row['w2c']), relative @ matrix(reference['w2c']), atol=2e-7):
                raise ValueError('Same-exposure virtual rig constraint violated')
    return groups


def prepare(export, output, pose_file='images_lio.txt'):
    """``pose_file``: initial camera poses in sparse/0 (the LIO baseline; lidar_prior_ba.py passes images.txt)."""
    sparse = export / 'sparse/0'
    rig = json.loads((export / 'info/camera_rig.json').read_text())
    if rig.get('schema') != 'scanner_camera_rig_v1':
        raise ValueError('Unsupported camera rig schema')
    rows = poses(sparse / pose_file)
    frames = {f['name']: f for f in rig['frames']}
    if len(frames) != len(rig['frames']) or set(frames) != {r['name'] for r in rows}:
        raise ValueError('Rig frame manifest and LIO poses differ')
    camera_rows = {}
    for line in (sparse / 'cameras.txt').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            f = line.split()
            if len(f) != 8 or f[1] != 'PINHOLE':
                raise ValueError('BA requires rectified PINHOLE views')
            camera_rows[int(f[0])] = f
    if set(camera_rows) != {int(cid) for cid in rig['cameras']}:
        raise ValueError('Camera file and rig IDs differ')
    for cid, camera in rig['cameras'].items():
        f = camera_rows[int(cid)]
        if [int(f[2]), int(f[3])] != [rig['width'], rig['height']] or not np.allclose(
            np.array(f[4:], float), camera['intrinsics'], rtol=1e-10, atol=1e-8
        ):
            raise ValueError('Camera intrinsics differ from rig')
    labels = [(c['side'], c['view']) for c in rig['cameras'].values()]
    if len(set(labels)) != len(labels):
        raise ValueError('Duplicate native virtual view label')
    timestamps = {side: sorted({float(f['timestamp']) for f in frames.values()
                               if rig['cameras'][str(f['camera_id'])]['side'] == side})
                  for side in ('left', 'right')}
    indices = {side: {t: i for i, t in enumerate(times)} for side, times in timestamps.items()}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'poses').mkdir()
    for row in rows:
        frame = frames[row['name']]
        if row['camera_id'] != frame['camera_id'] or not np.isfinite(frame['timestamp']):
            raise ValueError('Invalid frame camera/time')
        camera = rig['cameras'][str(row['camera_id'])]
        side = camera['side']
        stamp = float(frame['timestamp'])
        row.update(timestamp=stamp, side=side, group=indices[side][stamp], test=False)
        row['sfm_name'] = f"{side}_{camera['view']}/{indices[side][stamp]:08d}.jpg"
        source = (export / 'images' / row['name']).resolve()
        if not source.is_relative_to((export / 'images').resolve()) or not source.is_file():
            raise ValueError('Missing or unsafe RGB path')
        destination = output / 'sfm-images' / row['sfm_name']
        if not destination.resolve().is_relative_to(output.resolve()):
            raise ValueError('Unsafe virtual view name')
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(source, destination)
    check_native_rigs(rows, rig)
    manifest = dict(rows=rows, virtual={cid: c['T_camera_lidar'] for cid, c in rig['cameras'].items()},
                    rig_sha256=sha(export / 'info/camera_rig.json'),
                    calibration_sha256=None, lio_sha256=sha(sparse / pose_file), initial_pose_file=pose_file,
                    camera_file_sha256=sha(sparse / 'cameras.txt'),
                    source_export=str(export.resolve()), selection='all exported views; no subsampling')
    dump(output / 'manifest.json', manifest)
    return manifest, rig


def quality_gate(rows, aligned, rig, report, args):
    if len(aligned) != len(rows) or {(r['id'], r['camera_id'], r['name']) for r in aligned} != {
        (r['id'], r['camera_id'], r['name']) for r in rows
    }:
        raise ValueError('BA lost or changed image identities')
    groups = check_native_rigs(aligned, rig)
    counts = [sum(int(r['observations']) for r in group.values()) for group in groups.values()]
    failures = []
    for key in ('position_m', 'rotation_deg'):
        if not all(np.isfinite(v) for v in report[key].values()):
            failures.append('non_finite_' + key)
    before, after = report['reprojection_error_before_px'], report['reprojection_error_after_px']
    if not np.isfinite([before, after]).all() or before <= 0 or after < 0 or after > args.max_reprojection_error:
        failures.append('reprojection_error')
    if after > before + 1e-6:
        failures.append('reprojection_worsened')
    if report['position_m']['mean'] > args.max_alignment_mean:
        failures.append('mean_position_correction')
    if report['position_m']['maximum'] > args.max_alignment_max:
        failures.append('max_position_correction')
    if report['rotation_deg']['maximum'] > args.max_rotation_correction:
        failures.append('max_rotation_correction')
    if not counts or min(counts) < args.min_native_observations:
        failures.append('underconstrained_native_exposure')
    if report.get('native_graph_components') != 1:
        failures.append('disconnected_native_exposures')
    factor = report['alignment']['scale']
    if not np.isfinite(factor) or factor <= 0:
        failures.append('invalid_alignment_scale')
    if failures:
        raise ValueError('Multi-camera BA quality gate failed: ' + ', '.join(failures))
    return dict(native_exposures=len(groups), min_native_observations=min(counts),
                zero_observation_views=sum(r['observations'] == 0 for r in aligned))


def refine(args, solver=None):
    export = args.export.resolve()
    sparse = export / 'sparse/0'
    images, baseline = sparse / 'images.txt', sparse / 'images_lio.txt'
    report_path = export / 'info/colmap_pose_refinement.json'
    if not baseline.exists():
        atomic_text(baseline, images.read_text())
    protected_paths = [sparse / name for name in ('images_lio.txt', 'cameras.txt', 'depths.txt', 'points3D.ply')]
    protected_paths += [export / 'info' / name for name in ('camera_rig.json', 'body_trajectory.txt',
                                                          'scan_poses.txt', 'depth_source.json')]
    protected = {str(p): sha(p) for p in protected_paths if p.is_file()}
    report = dict(applied=False, status='running', method='colmap_fixed_native_exposure_rig_ba',
                  joint_lidar_imu_ba=False, world_frame='original LIO world',
                  limits={k: getattr(args, k) for k in ('max_reprojection_error', 'max_alignment_mean',
                          'max_alignment_max', 'max_rotation_correction', 'min_native_observations')})
    args.work_dir.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='rig-ba-', dir=args.work_dir.resolve()))
    report['work_dir'] = str(output)
    try:
        dump(report_path, report)
        manifest, rig = prepare(export, output)
        if solver is None:
            from multicamera_colmap import sfm
            solver = sfm
        # The solver writes candidates only inside its attempt directory.
        args.output = output
        aligned, stats = solver(args, manifest, rig)
        report.update(stats)
        report.update(quality_gate(manifest['rows'], aligned, rig, stats, args))
        if any(sha(Path(p)) != checksum for p, checksum in protected.items()):
            raise RuntimeError('BA modified protected LIO geometry')
        from multicamera_colmap import write_poses
        candidate = output / 'candidate.txt'
        write_poses(candidate, aligned)
        content = candidate.read_text()
        # Preserve candidate provenance before publishing the atomic training pose file.
        atomic_text(sparse / 'images_colmap_refined.txt', content)
        report.update(applied=True, status='applied', images=len(aligned),
                      lio_pose_source=str(baseline), lio_sha256=sha(baseline),
                      refined_sha256=sha(candidate), protected_sha256=protected,
                      depth_poses_preserved=True, lidar_map_preserved=True,
                      pose_source='COLMAP multi-camera visual BA, aligned to LIO',
                      solver_notes=f"BA rounds {getattr(args, 'ba_rounds', [100, 100])} max iterations; "
                                   'iteration limit does not certify convergence')
        atomic_text(images, content)
        dump(report_path, report)
        print(json.dumps({k: v for k, v in report.items() if k != 'per_view'}, allow_nan=False), flush=True)
        return report
    except Exception as exc:
        atomic_text(images, baseline.read_text())
        (sparse / 'images_colmap_refined.txt').unlink(missing_ok=True)
        # Do not serialize possibly non-finite failed solver metrics.
        failure = dict(applied=False, status='failed', method='colmap_fixed_native_exposure_rig_ba',
                       reason=str(exc), work_dir=str(output), fallback='images_lio.txt',
                       limits=report['limits'])
        dump(report_path, failure)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--colmap', type=Path, required=True)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--ba-device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='auto: prefer CUDA >=50 images, retry CPU on unavailable/failed GPU solver')
    parser.add_argument('--max-image-size', type=int, default=1600)
    parser.add_argument('--max-reprojection-error', type=float, default=1.5)
    parser.add_argument('--max-alignment-mean', type=float, default=.10)
    parser.add_argument('--max-alignment-max', type=float, default=.30)
    parser.add_argument('--max-rotation-correction', type=float, default=5.)
    parser.add_argument('--min-native-observations', type=int, default=20)
    parser.add_argument('--ba-rounds', type=lambda v: [int(x) for x in v.split(',')], default=[100, 100],
                        help='Max Ceres iterations per explicit BA round, comma separated')
    parser.add_argument('--ba-prefilter', action=argparse.BooleanOptionalAction, default=False,
                        help='Filter >3 px / <1 deg tracks before the first BA round')
    parser.add_argument('--triangulation-refinements', type=int, default=5)
    parser.add_argument('--point-colors', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not args.ba_rounds or min(args.ba_rounds) < 1 or args.triangulation_refinements < 0:
        parser.error('BA rounds need positive iteration counts; triangulation refinements >= 0')
    limits = [args.max_reprojection_error, args.max_alignment_mean, args.max_alignment_max,
              args.max_rotation_correction]
    if not np.isfinite(limits).all() or args.max_image_size < 64 or args.min_native_observations < 1 or min(
        args.max_reprojection_error, args.max_alignment_mean, args.max_alignment_max,
        args.max_rotation_correction
    ) <= 0:
        parser.error('BA limits must be positive; max-image-size >= 64')
    return args


if __name__ == '__main__':
    refine(parse_args())
