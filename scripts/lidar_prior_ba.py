#!/usr/bin/env python3
"""Camera BA with the LiDAR as a fixed prior and reference (default camera BA of S20 exports since 2026-11-26).

  python lidar_prior_ba.py --export EXPORT --work-dir WORK --colmap COLMAP \\
      --map-ply full_points.ply [--map-scans full_points.scans.txt]

After share's SfM: one free pose per native exposure, the LiDAR trajectory as a soft prior and the processed LiDAR
map as a fixed reference; the LiDAR itself is not optimized (no joint LiDAR + camera BA).

1. Features, matches and triangulation with the export's camera poses (``multicamera_colmap.sfm``, COLMAP's own BA
   skipped). The five virtual views of one fisheye image stay one rigid exposure; left and right are separate
   streams; intrinsics are fixed.
2. LiDAR map: the processed cloud of ``build_dense_cloud.py`` (``--map-ply``), 2 cm voxel centroids.
3. Priors: per native exposure its export pose, moved by the per-scan change from the export's scan poses to the
   registered ones (``--map-scans``, written by ``build_dense_cloud.py`` next to the cloud), interpolated in time.
4. Optional FP64 CUDA solver (scripts/build_lidar_prior_ba_gpu.sh) with automatic Ceres fallback
   (scripts/build_lidar_prior_ba.sh). Both use the same stages and quality checks.
   stage 1  reprojection + absolute / relative priors, two rounds, COLMAP's filter (3 px, 1 deg) after each;
   stage 2  three rounds that add a landmark-to-plane term: per landmark the 30 nearest map points (within 0.5 m,
            >= 15), a PCA plane if l3/l2 <= 0.25 and l2/l1 >= 0.1, re-associated every round; distance gate =
            P50 / P75 / P90 of the distances before stage 2, widened per landmark to ``--gate-sigma`` x its
            image-only depth uncertainty along the normal (capped at ``--gate-sigma-max``); plane sigma
            ``--plane-sigma-mm`` x 8 / (8, 12, 15).
5. Quality gate, then ``sparse/0/images.txt`` is replaced (previous poses kept in images_pre_lidar_prior_ba.txt);
   report ``info/lidar_prior_ba.json``; the COLMAP model, ``aligned-rows.json`` and ``pose-comparison.json``
   (identity alignment: the result is already in the LiDAR frame) in the work directory.
On any failure images.txt is restored and the failure report written; the exception propagates.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R, Slerp

try:
    from .refine_camera_rig_colmap import atomic_text, dump, prepare, sha
except ImportError:
    from refine_camera_rig_colmap import atomic_text, dump, prepare, sha

DEFAULT_SOLVER = (Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
                  / 'atlasengine/lidar-prior-ba-build/lidar_prior_ba')
METHOD = 'lidar_prior_camera_ba'


# ---------------------------------------------------------------- LiDAR map
def voxel_centroids(points, size=.02):
    ijk = np.floor(points / size).astype(np.int64) + (1 << 20)
    _, inverse, counts = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True,
                                   return_counts=True)
    return np.stack([np.bincount(inverse, points[:, k], len(counts)) for k in range(3)], 1) / counts[:, None]


def thickness(cloud, radius=.10, sample=20000):
    """Local thickness (sqrt of the smallest PCA eigenvalue within ``radius``) of a sample of map points, mm."""
    tree = cKDTree(cloud)
    index = np.random.default_rng(0).choice(len(cloud), min(sample, len(cloud)), replace=False)
    values = []
    for neighbours in tree.query_ball_point(cloud[index], radius, workers=-1):
        if len(neighbours) >= 15:
            ev = np.linalg.eigvalsh(np.cov(cloud[neighbours].T))
            if ev[1] >= .1 * ev[2]:
                values.append(np.sqrt(max(ev[0], 0)) * 1e3)
    if not values:
        return dict(p50_mm=None, p90_mm=None)
    return dict(p50_mm=float(np.median(values)), p90_mm=float(np.percentile(values, 90)))


PLY_TYPES = dict(char='i1', int8='i1', uchar='u1', uint8='u1', short='i2', int16='i2', ushort='u2', uint16='u2',
                 int='i4', int32='i4', uint='u4', uint32='u4', float='f4', float32='f4', double='f8', float64='f8')


def read_xyz(ply):
    """x, y, z of a PLY's vertices. plyfile when installed; else binary PLY with scalar vertex properties only
    (build_dense_cloud.py's output), so the driver also runs in the COLMAP env that has CUDA pycolmap."""
    try:
        from plyfile import PlyData
    except ImportError:
        PlyData = None
    if PlyData is not None:
        vertex = PlyData.read(str(ply))['vertex'].data
        return np.column_stack([vertex['x'], vertex['y'], vertex['z']]).astype(np.float64)
    with open(ply, 'rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError(f'Not a PLY file: {ply}')
        fmt, count, fields, element = None, 0, [], None
        while True:
            words = stream.readline().decode('ascii').split()
            if not words or words[0] == 'end_header':
                break
            if words[0] == 'format':
                fmt = words[1]
            elif words[0] == 'element':
                element = words[1]
                if element == 'vertex':
                    count = int(words[2])
            elif words[0] == 'property' and element == 'vertex':
                if words[1] == 'list':
                    raise ValueError('List vertex properties need plyfile')
                fields.append((words[2], ('<' if fmt == 'binary_little_endian' else '>') + PLY_TYPES[words[1]]))
        if fmt not in ('binary_little_endian', 'binary_big_endian'):
            raise ValueError(f'ASCII PLY needs plyfile: {ply}')
        vertex = np.fromfile(stream, dtype=np.dtype(fields), count=count)
    return np.column_stack([vertex['x'], vertex['y'], vertex['z']]).astype(np.float64)


def load_map(ply, size=.02):
    xyz = read_xyz(ply)
    xyz = xyz[np.isfinite(xyz).all(1)]
    if len(xyz) < 1000:
        raise ValueError(f'LiDAR map has too few points: {ply}')
    cloud = voxel_centroids(xyz, size)
    return cloud, dict(source=str(ply), source_points=int(len(xyz)), voxel_m=size, points=int(len(cloud)),
                       thickness=thickness(cloud))


def associate(points, cloud, tree, k=30, radius=.5, min_neighbours=15, planarity=.25, linear=.1):
    """share-style local plane per landmark -> (valid, |distance|, plane point, unit normal)."""
    n = len(points)
    valid = np.zeros(n, bool)
    dist = np.full(n, np.nan)
    p0 = np.zeros((n, 3))
    normal = np.zeros((n, 3))
    for start in range(0, n, 200000):
        sl = np.arange(start, min(start + 200000, n))
        d, idx = tree.query(points[sl], k=k, distance_upper_bound=radius, workers=-1)
        ok = (d < np.inf).sum(1) >= min_neighbours
        sl, d, idx = sl[ok], d[ok], idx[ok]
        w = (d < np.inf)[..., None].astype(float)
        nb = cloud[np.where(d < np.inf, idx, 0)]
        c = (nb * w).sum(1) / w.sum(1)
        x = (nb - c[:, None]) * w
        ev, evec = np.linalg.eigh(np.einsum('nki,nkj->nij', x, x) / w.sum(1)[:, :, None])
        good = (ev[:, 0] <= planarity * ev[:, 1]) & (ev[:, 1] >= linear * ev[:, 2])
        sl = sl[good]
        valid[sl] = True
        p0[sl] = c[good]
        normal[sl] = evec[good][:, :, 0]
        dist[sl] = np.abs(((points[sl] - c[good]) * normal[sl]).sum(1))
    return valid, dist, p0, normal


def plane_stats(valid, dist):
    d = dist[valid]
    if not len(d):
        return dict(points=int(len(valid)), matched_pct=0.)
    q = lambda p: float(np.percentile(d, p) * 1e3)
    return dict(points=int(len(valid)), matched_pct=float(valid.mean() * 100), mae_mm=float(d.mean() * 1e3),
                p25_mm=q(25), p50_mm=q(50), p75_mm=q(75), p90_mm=q(90), p95_mm=q(95))


# ---------------------------------------------------------------- priors
def read_scan_poses(path):
    rows = [l.split() for l in Path(path).read_text().splitlines()
            if len(l.split()) == 11 and not l.lstrip().startswith('#')]
    return {r[10]: (float(r[1]), R.from_quat([float(x) for x in r[5:9]]), np.array([float(x) for x in r[2:5]]))
            for r in rows}


def scan_corrections(before_index, after_index):
    """Per-scan world-frame correction (R, t) with T_after = T_corr T_before, and the scan end timestamps."""
    before, after = read_scan_poses(before_index), read_scan_poses(after_index)
    names = sorted(set(before) & set(after), key=lambda n: before[n][0])
    if len(names) < 2 or len(names) < .9 * len(before):
        raise ValueError(f'Registered scan poses cover {len(names)} of {len(before)} scans')
    stamp = np.array([before[n][0] for n in names])
    rot = [after[n][1] * before[n][1].inv() for n in names]
    trans = np.array([after[n][2] - (after[n][1] * before[n][1].inv()).apply(before[n][2]) for n in names])
    return stamp, R.concatenate(rot), trans


def centre(frames):
    return -R.from_quat(frames[:, [1, 2, 3, 0]]).inv().apply(frames[:, 4:])


def correct_priors(priors, stamps, corrections):
    """Apply scan corrections, interpolated at each exposure's timestamp, to rig_from_world priors (qw qx qy qz t)."""
    stamp, rot, trans = corrections
    s = np.clip(stamps, stamp[0], stamp[-1])
    dR = Slerp(stamp, rot)(s)
    dt = np.stack([np.interp(s, stamp, trans[:, k]) for k in range(3)], 1)
    r0 = R.from_quat(priors[:, [1, 2, 3, 0]])
    r1 = r0 * dR.inv()                                       # x_rig = R0 dR^T (x' - dt) + t0
    t1 = priors[:, 4:] - r1.apply(dt)
    q = r1.as_quat()
    out = np.c_[q[:, 3], q[:, :3], t1]
    out[out[:, 0] < 0, :4] *= -1
    shift = np.linalg.norm(centre(out) - centre(priors), axis=1)
    return out, dict(rotation_deg_p50=float(np.degrees(np.median(dR.magnitude()))),
                     rotation_deg_p90=float(np.degrees(np.percentile(dR.magnitude(), 90))),
                     centre_shift_mm_p50=float(np.median(shift) * 1e3),
                     centre_shift_mm_p90=float(np.percentile(shift, 90) * 1e3))


# ---------------------------------------------------------------- COLMAP model <-> arrays
def qt(rigid):
    q = np.asarray(rigid.rotation.quat)  # xyzw
    return np.r_[q[3], q[:3], np.asarray(rigid.translation)]


def to_rigid(v):
    import pycolmap as pc
    return pc.Rigid3d(pc.Rotation3d(np.r_[v[1:4], v[0]]), np.array(v[4:7]))


class Model:
    """Frames (native exposures), sensors (virtual views) and landmarks of a pycolmap reconstruction as arrays."""

    def __init__(self, rec, manifest):
        import pycolmap as pc
        self.rec = rec
        row = {r['sfm_name']: r for r in manifest['rows']}
        meta = {}
        for im in rec.images.values():
            r = row[im.name]
            meta[im.frame_id] = (r['side'], r['group'], r['timestamp'])
        self.frame_ids = sorted(meta)
        self.findex = {f: i for i, f in enumerate(self.frame_ids)}
        self.sides = sorted({m[0] for m in meta.values()})
        self.stream = np.array([self.sides.index(meta[f][0]) for f in self.frame_ids], np.int32)
        self.group = np.array([meta[f][1] for f in self.frame_ids])
        self.stamp = np.array([meta[f][2] for f in self.frame_ids], float)
        self.camera_ids = sorted(rec.cameras)
        sensors = np.zeros((len(self.camera_ids), 11))
        sensors[:, 0] = 1
        for rig in rec.rigs.values():
            for sensor, pose in rig.non_ref_sensors.items():
                sensors[self.camera_ids.index(sensor.id), :7] = qt(pose if pose is not None else rig.sensor_from_rig(sensor))
        for i, cid in enumerate(self.camera_ids):
            cam = rec.cameras[cid]
            if cam.model != pc.CameraModelId.PINHOLE:
                raise ValueError('LiDAR-prior BA needs rectified PINHOLE views')
            sensors[i, 7:] = cam.params
        self.sensors = sensors
        self.priors = self.poses()

    def poses(self):
        return np.array([qt(self.rec.frames[f].rig_from_world) for f in self.frame_ids])

    def observations(self):
        fi, si, pid, xy = [], [], [], []
        cindex = {c: i for i, c in enumerate(self.camera_ids)}
        for iid in sorted(self.rec.images):
            im = self.rec.images[iid]
            pts = im.get_observation_points2D()
            fi += [self.findex[im.frame_id]] * len(pts)
            si += [cindex[im.camera_id]] * len(pts)
            pid += [p.point3D_id for p in pts]
            xy += [p.xy for p in pts]
        pid = np.array(pid, np.int64)
        _, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
        keep = cnt[inv] >= 2
        ids, inv2 = np.unique(pid[keep], return_inverse=True)
        self.point_ids = ids
        obs = np.stack([np.array(fi, np.int32)[keep], np.array(si, np.int32)[keep], inv2.astype(np.int32)], 1)
        return obs, np.array(xy).reshape(-1, 2)[keep], np.array([self.rec.points3D[int(p)].xyz for p in ids]).reshape(-1, 3)

    def write_back(self, frames, points):
        for f, v in zip(self.frame_ids, frames):
            self.rec.frames[f].rig_from_world = to_rigid(v)
        for p, x in zip(self.point_ids, points):
            self.rec.points3D[int(p)].xyz = x
        self.rec.update_point_3d_errors()

    def relative_pairs(self, window=6, max_dist=1.03):
        centres = centre(self.priors)
        pairs = []
        for s in range(len(self.sides)):
            idx = np.nonzero(self.stream == s)[0]
            idx = idx[np.argsort(self.stamp[idx])]
            for a in range(len(idx)):
                for b in range(a + 1, min(a + 1 + window, len(idx))):
                    if np.linalg.norm(centres[idx[a]] - centres[idx[b]]) <= max_dist:
                        pairs.append((idx[a], idx[b]))
        return np.array(pairs, np.int32).reshape(-1, 2)

    def pose_change(self, frames):
        """Per frame: centre shift (m) and rotation (deg) from the prior."""
        shift = np.linalg.norm(centre(frames) - centre(self.priors), axis=1)
        rot = np.degrees((R.from_quat(frames[:, [1, 2, 3, 0]]) * R.from_quat(self.priors[:, [1, 2, 3, 0]]).inv()).magnitude())
        return shift, rot


def normal_sigma(model, frames, obs, points, normal, px_sigma=.5, min_angle_deg=.5):
    """Per landmark: image-only uncertainty of its position along ``normal`` (m) from its viewing geometry:
    mean distance x (px_sigma / f) / sin(triangulation angle), the angle twice the largest angle between a ray and
    the mean ray, projected on the normal with the mean ray direction."""
    # Reuse each exposure/sensor centre for all its observations.
    sensors = model.sensors
    eye = R.from_quat(sensors[:, [1, 2, 3, 0]]).inv().apply(-sensors[:, 4:7])
    rot = R.from_quat(frames[:, [1, 2, 3, 0]]).inv().as_matrix()
    centres = np.einsum('fij,fsj->fsi', rot, eye[None] - frames[:, None, 4:])
    v = points[obs[:, 2]] - centres[obs[:, 0], obs[:, 1]]
    dist = np.linalg.norm(v, axis=1)
    u = v / dist[:, None]
    n = len(points)
    cnt = np.bincount(obs[:, 2], minlength=n).astype(float)
    mean_u = np.zeros((n, 3))
    np.add.at(mean_u, obs[:, 2], u)
    mean_u /= np.maximum(np.linalg.norm(mean_u, axis=1, keepdims=True), 1e-12)
    ang = np.arccos(np.clip((u * mean_u[obs[:, 2]]).sum(1), -1, 1))
    half = np.zeros(n)
    np.maximum.at(half, obs[:, 2], ang)
    alpha = np.maximum(2 * half, np.radians(min_angle_deg))
    depth = np.bincount(obs[:, 2], weights=dist, minlength=n) / np.maximum(cnt, 1)
    focal = np.bincount(obs[:, 2], weights=sensors[obs[:, 1], 7], minlength=n) / np.maximum(cnt, 1)
    return depth * (px_sigma / focal) / np.sin(alpha) * np.abs((mean_u * normal).sum(1))


def plane_gate(gate, sigma_k, sigma, cap):
    """Per-landmark distance gate: the round's percentile gate, widened to k x the image-only uncertainty."""
    if sigma_k <= 0:
        return np.full(len(sigma), gate)
    return np.minimum(np.maximum(gate, sigma_k * sigma), max(gate, cap))


# ---------------------------------------------------------------- solver call
def solve(binary, problem, model, frames, obs, xy, points, rel, corrections, planes=None, **flags):
    problem.mkdir(parents=True, exist_ok=True)
    for name in ('planes.i32', 'planes.f64', 'dists.i32', 'dists.f64', 'report.json'):
        (problem / name).unlink(missing_ok=True)
    frames.astype('<f8').tofile(problem / 'frames.f64')
    model.priors.astype('<f8').tofile(problem / 'priors.f64')
    model.stream.astype('<i4').tofile(problem / 'frame_stream.i32')
    model.sensors.astype('<f8').tofile(problem / 'sensors.f64')
    points.astype('<f8').tofile(problem / 'points.f64')
    obs.astype('<i4').tofile(problem / 'obs.i32')
    xy.astype('<f8').tofile(problem / 'obs.f64')
    rel.astype('<i4').tofile(problem / 'rel.i32')
    corrections.astype('<f8').tofile(problem / 'corrections.f64')
    if planes is not None:
        planes[0].astype('<i4').tofile(problem / 'planes.i32')
        planes[1].astype('<f8').tofile(problem / 'planes.f64')
    command = [str(binary), '--problem', str(problem)]
    for k, v in flags.items():
        command += ['--' + k.replace('_', '-'), str(v)]
    log = problem / 'solver.log'
    with log.open('a') as stream:
        stream.write(' '.join(command) + '\n')
        stream.flush()
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    report_file = problem / 'report.json'
    report = json.loads(report_file.read_text()) if report_file.is_file() else {}
    if code != 0 or not report.get('usable'):
        raise RuntimeError(f'LiDAR-prior BA solver failed (exit {code}), see {log}')
    return (np.fromfile(problem / 'frames_out.f64', '<f8').reshape(-1, 7),
            np.fromfile(problem / 'points_out.f64', '<f8').reshape(-1, 3),
            np.fromfile(problem / 'corrections_out.f64', '<f8'), report)


# ---------------------------------------------------------------- BA
def run_ba(args, work, manifest, cloud, map_stats, corrections=None, log=print, *,
           solve_round=None, read_tracks=None):
    """Stage 1 + plane rounds on <work>/triangulated. Returns (model, frames, report)."""
    import pycolmap as pc
    tree = cKDTree(cloud)
    rec = pc.Reconstruction(str(work / 'triangulated'))
    pc.ObservationManager(rec).filter_observations_with_negative_depth()
    model = Model(rec, manifest)
    solve_round = solve_round or solve

    def observations():
        return read_tracks(model, work) if read_tracks else model.observations()

    report = dict(streams=model.sides, frames=len(model.frame_ids), lidar_map=map_stats, rounds=[])
    if corrections is not None:
        model.priors, report['prior_correction'] = correct_priors(model.priors, model.stamp, corrections)
        log('camera priors moved with the scan corrections:', report['prior_correction'])
    rel = model.relative_pairs(args.rel_window, args.rel_max_dist)
    report['relative_pairs'] = len(rel)
    frames, extrinsic = model.priors.copy(), np.zeros(6 * len(model.sides))
    flags = dict(abs_rot_deg=args.abs_rot_deg, abs_pos_m=args.abs_pos_m, rel_rot_deg=args.rel_rot_deg,
                 rel_trans_m=args.rel_trans_m, threads=args.threads, max_iterations=args.max_iterations)
    problem = work / 'problem'

    def record(tag, solver, points, extra=None):
        valid, dist, p0, normal = associate(points, cloud, tree)
        shift, rot = model.pose_change(frames)
        row = dict(round=tag, points=int(len(points)), landmark_to_plane=plane_stats(valid, dist),
                   reprojection_px=solver.get('reprojection_px_after') if solver else None,
                   prior_shift_mm=dict(p50=float(np.median(shift) * 1e3), p90=float(np.percentile(shift, 90) * 1e3),
                                       max=float(shift.max() * 1e3)),
                   prior_rotation_deg=dict(p50=float(np.median(rot)), max=float(rot.max())),
                   solver={k: solver.get(k) for k in ('termination', 'iterations', 'wall_seconds')} if solver else None,
                   **(extra or {}))
        if solver and 'peak_torch_GiB' in solver:
            row['solver']['peak_torch_GiB'] = solver['peak_torch_GiB']
        report['rounds'].append(row)
        lp, rp = row['landmark_to_plane'], row['reprojection_px']
        log(f"[{tag}] points {len(points):,} | plane " + (f"P50 {lp['p50_mm']:.1f} P90 {lp['p90_mm']:.1f} mm, "
            if 'p50_mm' in lp else '') + f"valid {lp['matched_pct']:.1f}%" +
            (f" | reprojection mean {rp['mean']:.3f} px" if rp else '') +
            (f" | {solver['iterations']} it {solver['wall_seconds']:.0f} s" if solver else ''))
        return valid, dist, p0, normal

    obs, xy, points = observations()
    if not len(points):
        raise ValueError('Triangulation produced no landmarks')
    record('initial (triangulated)', None, points)
    for r in range(args.stage1_rounds):
        frames, points, extrinsic, s = solve_round(
            args.solver, problem, model, frames, obs, xy, points, rel, extrinsic, **flags)
        model.write_back(frames, points)
        record(f'stage1 round {r}', s, points)
        pc.ObservationManager(rec).filter_all_points3D(3., 1.)
        obs, xy, points = observations()
    valid, dist, p0, normal = record('stage1 filtered (3 px, 1 deg)', None, points)
    if valid.sum() < 10:
        raise ValueError('Fewer than 10 landmarks lie on a planar LiDAR patch; map and cameras disagree')
    gates = [float(np.percentile(dist[valid], q)) for q in args.gate_percentiles]
    report['plane_gates_m'] = gates
    for r in range(args.plane_rounds):
        gate = gates[min(r, len(gates) - 1)]
        scale = args.plane_scales[min(r, len(args.plane_scales) - 1)]
        # The last report used exactly these points. Reuse its LiDAR association.
        sigma_i = normal_sigma(model, frames, obs, points, normal) if args.gate_sigma > 0 else np.zeros(len(points))
        gate_i = plane_gate(gate, args.gate_sigma, sigma_i, args.gate_sigma_max)
        use = np.nonzero(valid & (dist <= gate_i))[0]
        planes = (use, np.concatenate([p0[use], normal[use], np.ones((len(use), 1))], 1))
        sigma = args.plane_sigma_mm * 1e-3 * 8. / scale
        frames, points, extrinsic, s = solve_round(
            args.solver, problem, model, frames, obs, xy, points, rel, extrinsic,
            planes=planes, plane_sigma_m=sigma, plane_huber=args.plane_huber, **flags)
        model.write_back(frames, points)
        valid, dist, p0, normal = record(
            f'plane round {r}', s, points,
            dict(gate_mm=gate * 1e3, plane_sigma_mm=sigma * 1e3, constraints=int(len(use))))
    report['extrinsic_correction'] = {side: dict(rotation_deg=float(np.degrees(np.linalg.norm(extrinsic[6 * i:6 * i + 3]))),
                                                 translation_mm=(extrinsic[6 * i + 3:6 * i + 6] * 1e3).tolist())
                                      for i, side in enumerate(model.sides)}
    return model, frames, report


def quality_gate(model, frames, report, args):
    failures = []
    last = report['rounds'][-1]
    if not np.isfinite(frames).all():
        failures.append('non_finite_pose')
    shift, rot = model.pose_change(frames)
    rp = last.get('reprojection_px') or {}
    if not np.isfinite(rp.get('mean', np.nan)) or rp['mean'] > args.max_reprojection_error:
        failures.append('reprojection_error')
    if shift.max() > args.max_position_correction:
        failures.append('max_position_correction')
    if rot.max() > args.max_rotation_correction:
        failures.append('max_rotation_correction')
    if last['landmark_to_plane']['matched_pct'] < args.min_plane_landmarks_pct:
        failures.append('few_landmarks_on_lidar_planes')
    if failures:
        raise ValueError('LiDAR-prior BA quality gate failed: ' + ', '.join(failures))
    return dict(max_position_correction_m=float(shift.max()), max_rotation_correction_deg=float(rot.max()),
                reprojection_mean_px=float(rp['mean']), plane_landmarks_pct=float(last['landmark_to_plane']['matched_pct']))


def write_outputs(work, model, manifest):
    """COLMAP model and the export pose rows of every view (the input rows with the refined w2c)."""
    model_dir = work / 'colmap-model'
    model_dir.mkdir(exist_ok=True)
    model.rec.write(str(model_dir))
    by_name = {im.name: im for im in model.rec.images.values()}
    aligned = []
    for row in manifest['rows']:
        im = by_name[row['sfm_name']]
        w2c = np.eye(4)
        w2c[:3] = im.cam_from_world().matrix()
        aligned.append({**row, 'w2c': w2c.tolist(), 'observations': int(im.num_points3D)})
    (work / 'aligned-rows.json').write_text(json.dumps(aligned, indent=2))
    (work / 'pose-comparison.json').write_text(json.dumps(dict(
        method='camera BA with LiDAR prior and fixed-map point-to-plane (lidar_prior_ba.py); already in the LiDAR frame',
        alignment=dict(scale=1., rotation=np.eye(3).tolist(), translation=[0., 0., 0.]), images=len(aligned),
        native_exposures=len(model.frame_ids), points=model.rec.num_points3D()), indent=2))
    return aligned


def gpu_directory():
    return Path(os.environ.get('SCANNER_LIDAR_PRIOR_BA_GPU_DIR', DEFAULT_SOLVER.parents[1] / 'lidar-prior-ba-gpu'))


def run_gpu(work, options, cloud, map_stats):
    """Isolate CUDA and its Python dependencies. Only a gated model can leave staging."""
    directory = gpu_directory()
    python = os.environ.get('SCANNER_LIDAR_PRIOR_BA_GPU_PYTHON') or (directory / 'python.path').read_text().strip()
    worker = Path(__file__).with_name('lidar_prior_ba_gpu.py')
    with tempfile.TemporaryDirectory(dir=work, prefix='gpu-') as tmp:
        stage = Path(tmp)
        (stage / 'triangulated').symlink_to(work / 'triangulated', target_is_directory=True)
        dump(stage / 'request.json', {'options': options, 'map_stats': map_stats})
        np.save(stage / 'cloud.npy', cloud, allow_pickle=False)
        log = work / 'gpu-ba.log'
        with log.open('w') as stream:
            code = subprocess.run([python, '-u', str(worker), str(stage)], stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            tail = log.read_text(errors='replace').splitlines()
            reason = tail[-1][:300] if tail else f'exit {code}'
            raise RuntimeError(f'{reason} (see {log})')
        result = json.loads((stage / 'result.json').read_text())
        aligned = json.loads((stage / 'aligned-rows.json').read_text())
        if not aligned or not result.get('quality'):
            raise RuntimeError('Incomplete GPU BA result')
        for name in ('colmap-model', 'aligned-rows.json', 'pose-comparison.json'):
            (stage / name).rename(work / name)
        return result, aligned


def solve_and_gate(args, work, manifest, cloud, map_stats, corrections, report, log):
    backend = getattr(args, 'ba_backend', 'auto')
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError(f'Unknown LiDAR BA backend: {backend}')
    if backend != 'cpu':
        try:
            if not all((gpu_directory() / name).is_file() for name in ('schur.so', 'prior.so')):
                raise FileNotFoundError('GPU BA is not installed (scripts/build_lidar_prior_ba_gpu.sh)')
            log('LiDAR BA: starting CUDA FP64 Schur solver')
            result, aligned = run_gpu(work, report['options'], cloud, map_stats)
        except Exception as error:
            if backend == 'gpu':
                raise
            report['ba_fallback_reason'] = str(error)
            log(f'LiDAR BA: {error}. Using Ceres on the original triangulation.')
        else:
            report.update(result, ba_backend='gpu')
            return aligned, None

    model, frames, result = run_ba(args, work, manifest, cloud, map_stats, corrections, log)
    report.update(result, ba_backend='cpu')
    report['quality'] = quality_gate(model, frames, report, args)
    return write_outputs(work, model, manifest), model.rec


def refine(args, triangulate=None):
    """Triangulate, solve, gate and publish. ``triangulate(args, manifest, rig)`` defaults to multicamera_colmap.sfm."""
    started = time.perf_counter()
    export = args.export.resolve()
    sparse = export / 'sparse/0'
    images = sparse / 'images.txt'
    backup = sparse / 'images_pre_lidar_prior_ba.txt'
    report_path = export / 'info/lidar_prior_ba.json'
    if not backup.is_file():
        atomic_text(backup, images.read_text())
    protected_paths = [sparse / name for name in ('images_lio.txt', 'cameras.txt', 'depths.txt', 'points3D.ply')]
    protected_paths += [export / 'info' / name for name in ('camera_rig.json', 'body_trajectory.txt', 'depth_source.json')]
    protected_paths += [export / 'info/deskewed_scans/scans.txt']
    protected = {str(p): sha(p) for p in protected_paths if p.is_file()}
    options = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    report = dict(applied=False, status='running', method=METHOD, options=options, world_frame='export (LiDAR) frame')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='lidar-prior-ba-', dir=args.work_dir.resolve()))
    report['work_dir'] = str(work)
    log = lambda *a: print(*a, flush=True)
    try:
        dump(report_path, report)
        if (getattr(args, 'ba_backend', 'auto') != 'gpu'
                and not Path(args.solver).is_file() and triangulate is None):
            raise FileNotFoundError(f'LiDAR-prior BA solver missing: {args.solver} (scripts/build_lidar_prior_ba.sh)')
        cloud, map_stats = load_map(args.map_ply)
        log(f"LiDAR map: {map_stats['points']:,} points (2 cm voxels of {map_stats['source_points']:,}), "
            f"local thickness P50 {map_stats['thickness']['p50_mm']} mm")
        corrections = scan_corrections(export / 'info/deskewed_scans/scans.txt', args.map_scans) if args.map_scans else None
        manifest, rig = prepare(export, work, pose_file=images.name if images.read_text() == backup.read_text() else backup.name)
        if triangulate is None:
            from multicamera_colmap import sfm as triangulate
        args.output, args.triangulate_only = work, True
        _, sfm_report = triangulate(args, manifest, rig)
        report['triangulation'] = sfm_report
        ba_started = time.perf_counter()
        aligned, rec = solve_and_gate(args, work, manifest, cloud, map_stats, corrections, report, log)
        report['ba_seconds'] = time.perf_counter() - ba_started
        log(f"LiDAR BA: {report['ba_backend']} complete in {report['ba_seconds']:.1f} s")
        if any(sha(Path(p)) != checksum for p, checksum in protected.items()):
            raise RuntimeError('LiDAR-prior BA modified protected LiDAR / calibration files')
        from multicamera_colmap import write_poses
        candidate = work / 'candidate.txt'
        write_poses(candidate, aligned)
        content = candidate.read_text()
        atomic_text(sparse / 'images_lidar_prior_ba.txt', content)
        report.update(applied=True, status='applied', images=len(aligned), initial_pose_file=manifest['initial_pose_file'],
                      refined_sha256=sha(candidate), protected_sha256=protected, depth_poses_preserved=True,
                      lidar_map_preserved=True, seconds=time.perf_counter() - started,
                      pose_source='camera BA with LiDAR priors and a fixed LiDAR map (lidar_prior_ba.py)')
        atomic_text(images, content)
        if getattr(args, 'export_landmarks', True):
            try:
                from export_ba_landmarks import export_ba_landmarks
                lm_report = export_ba_landmarks(
                    export,
                    work / 'colmap-model',
                    export / 'ba_landmarks',
                    aligned_rows=work / 'aligned-rows.json',
                    rec=rec,
                    source_label='lidar_prior_ba',
                )
                report['ba_landmarks'] = dict(
                    directory='ba_landmarks',
                    points_exported=lm_report['points_exported'],
                    depth_pixels=lm_report['depth_pixels'],
                    depth_pixels_per_image_mean=lm_report['depth_pixels_per_image_mean'],
                )
            except Exception as lm_exc:  # noqa: BLE001
                report['ba_landmarks_warning'] = str(lm_exc)
                log(f'warning: BA landmark export skipped: {lm_exc}')
        dump(report_path, report)
        last = report['rounds'][-1]
        log(json.dumps(dict(applied=True, seconds=round(report['seconds']), landmark_to_plane=last['landmark_to_plane'],
                            reprojection_px=last['reprojection_px'], prior_shift_mm=last['prior_shift_mm'])))
        return report
    except Exception as exc:
        atomic_text(images, backup.read_text())
        (sparse / 'images_lidar_prior_ba.txt').unlink(missing_ok=True)
        dump(report_path, dict(applied=False, status='failed', method=METHOD, reason=str(exc), work_dir=str(work),
                               fallback=backup.name, options=options))
        raise
    finally:
        shutil.rmtree(work / 'problem', ignore_errors=True)
        shutil.rmtree(work / 'sfm-images', ignore_errors=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--colmap', type=Path, required=True, help='COLMAP binary (feature matching)')
    p.add_argument('--map-ply', type=Path, required=True, help='processed LiDAR cloud (build_dense_cloud.py)')
    p.add_argument('--map-scans', type=Path, default=None,
                   help='registered scan poses (build_dense_cloud.py <output>.scans.txt): move the priors with them')
    p.add_argument('--solver', type=Path, default=Path(os.environ.get('SCANNER_LIDAR_PRIOR_BA_BINARY', DEFAULT_SOLVER)))
    p.add_argument('--ba-backend', choices=('auto', 'cpu', 'gpu'),
                   default=os.environ.get('SCANNER_LIDAR_PRIOR_BA_BACKEND', 'auto'),
                   help='auto tries CUDA then retries with Ceres. gpu requires CUDA and never retries.')
    p.add_argument('--gpu-index', type=int, default=0)
    p.add_argument('--max-image-size', type=int, default=1600)
    p.add_argument('--triangulation-refinements', type=int, default=1)
    p.add_argument('--point-colors', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--stage1-rounds', type=int, default=2)
    p.add_argument('--plane-rounds', type=int, default=3)
    p.add_argument('--max-iterations', type=int, default=100)
    p.add_argument('--gate-percentiles', type=float, nargs='+', default=[50, 75, 90])
    p.add_argument('--gate-sigma', type=float, default=3.,
                   help='widen the plane gate per landmark to k x its image-only uncertainty along the normal (0 = off)')
    p.add_argument('--gate-sigma-max', type=float, default=.25, help='cap of the per-landmark gate (m)')
    p.add_argument('--plane-scales', type=float, nargs='+', default=[8, 12, 15])
    p.add_argument('--plane-sigma-mm', type=float, default=32., help='plane sigma at scale 8')
    p.add_argument('--plane-huber', type=float, default=1.5)
    p.add_argument('--abs-rot-deg', type=float, default=.5)
    p.add_argument('--abs-pos-m', type=float, default=.03)
    p.add_argument('--rel-rot-deg', type=float, default=.573, help='share: rotation_weight 100 per rad')
    p.add_argument('--rel-trans-m', type=float, default=.02, help='share: translation_weight 50 per m')
    p.add_argument('--rel-window', type=int, default=6)
    p.add_argument('--rel-max-dist', type=float, default=1.03)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--max-reprojection-error', type=float, default=1.5, help='gate: mean reprojection error (px)')
    p.add_argument('--max-position-correction', type=float, default=.30, help='gate: largest camera shift from its prior (m)')
    p.add_argument('--max-rotation-correction', type=float, default=5., help='gate: largest rotation from its prior (deg)')
    p.add_argument('--min-plane-landmarks-pct', type=float, default=20.,
                   help='gate: share of landmarks with a planar LiDAR patch after the last round (%%)')
    p.add_argument('--export-landmarks', action=argparse.BooleanOptionalAction, default=True,
                   help='export BA landmarks PLY + sparse camera-Z depth cache into <export>/ba_landmarks')
    a = p.parse_args(argv)
    if a.stage1_rounds < 1 or a.plane_rounds < 0 or a.max_iterations < 1 or a.plane_sigma_mm <= 0:
        p.error('need >= 1 stage-1 round, >= 0 plane rounds, positive iterations and plane sigma')
    return a


if __name__ == '__main__':
    refine(parse_args())
