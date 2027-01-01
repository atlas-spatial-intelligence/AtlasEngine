#!/usr/bin/env python3
"""Dense, filtered full point cloud from the IMU-deskewed LiDAR scans, in model coordinates.

FAST-LIVO2's saved PCD is already thinned (typically 15–20% of raw scan returns). This builds the
deliverable cloud from every deskewed scan instead:

0. register (``--register-rounds``, default 1) refine every scan's pose against a first-pass map:
           merge, carve and block-plane denoise with the LIO poses, then point-to-plane registration
           of each scan to the planar parts of that map, with a prior towards the LIO pose (see
           register_scan). The scans then go through steps 1-4 with the refined poses, which are
           written next to the output (``<output stem>.scans.txt``, scans.txt format);
1. merge   all scans with their world poses (``info/deskewed_scans/scans.txt``, model frame),
           range 0.5-30 m; one centroid per ``--voxel`` cell (default 1 cm) and the number of scans
           with a return in it, for steps 2 and 2b;
2. carve   remove moving objects: voxels (5 cm) that the rays of at least ``--carve-min-free`` scans
           pass through, more than ``--carve-ratio`` x as many as hit them; a ray stops 20 cm before
           its return and, on a plane, ``--carve-grazing-margin`` from that plane (grazing rays);
2b. tail   drop the voxels hit by a single scan that lie more than ``--tail-margin`` (1 cm) off the
           surface of the multi-scan voxels around them: lone returns of the range-noise tail
           (lone_return_tail);
3. denoise project the returns of the kept voxels onto their local plane. First block planes: the
           plane of the 3 x 3 x 3 ``--block-cell`` cells around a point's cell, then of half that cell
           size. Range noise of ~7 mm fills several 1 cm voxel layers, and a k-nearest neighbourhood of
           such a wall is too small to look planar; a fixed block is not. Then the plane of the
           ``--plane-k`` neighbours (second/third PCA eigenvalue ratio > ``--plane-ratio``), which
           removes the small steps between blocks. A point moves at most ``--max-shift``; edges, relief
           above the noise and clutter stay as is;
3b. grid   one centroid per ``--output-grid`` cell (default 5 mm, as the vendor's LAS). Gridding after
           the projection keeps one layer per surface: projecting 1 cm voxel centroids instead stacked
           the two voxel layers of the noise band onto each surface (2 points per occupied 1 cm cell,
           3 mm apart). ``--output-grid 0`` denoises and outputs the ``--voxel`` centroids as before;
4. outliers statistical outlier removal (``--sor-k`` neighbours, ``--sor-std`` deviations).

Validated against reference SHARE S20 multi-room indoor captures
(docs/pointcloud-color-masks-lod.md): plane thickness 5.6-5.8 mm -> 1.2-1.7 mm, density on par,
full coverage. Block planes added 2026-11-25: the k-neighbour projection alone moved only 55 % of
the reference scan points. Per-scan registration (~4 mm residual) aligns
denoised surfaces undulate by 1-2 mm. Tail filter and raw-return denoise with a 5 mm grid added
Higher effective surface density without double-walled stacking; image landmark coverage
with a planar LiDAR patch 77 -> 83 % (vendor 84 %). Colour is added afterwards by colorize_cloud_views.py.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SCHEMA = 'scanner_dense_cloud_v1'


def scan_index(export: Path) -> list[list[str]]:
    index = export / 'info/deskewed_scans/scans.txt'
    if not index.is_file():
        raise FileNotFoundError(f'Missing deskewed scan index: {index}')
    # A header comment can itself have 11 words ("# LiDAR poses derived from shared body; ...").
    rows = [line.split() for line in index.read_text().splitlines()
            if len(line.split()) == 11 and not line.lstrip().startswith('#')]
    if not rows:
        raise ValueError('No deskewed scans listed')
    return rows


def scan_pose(row: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(rotation, translation) world_from_lidar of a scans.txt row (tx ty tz qx qy qz qw)."""
    return Rotation.from_quat(list(map(float, row[5:9]))).as_matrix(), np.array(list(map(float, row[2:5])))


def load_scan(export: Path, row: list[str], min_range: float, max_range: float) -> np.ndarray:
    v = PlyData.read(str(export / 'info/deskewed_scans' / row[10]))['vertex'].data
    local = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
    r = np.linalg.norm(local, axis=1)
    return local[np.isfinite(r) & (r > min_range) & (r < max_range)]


def read_scans(export: Path, min_range: float, max_range: float, poses=None):
    """World points and origin of every scan; ``poses`` (list of (R, t)) replaces the scans.txt poses."""
    for i, f in enumerate(scan_index(export)):
        R, t = scan_pose(f) if poses is None else poses[i]
        yield load_scan(export, f, min_range, max_range) @ R.T + t, t.copy()


def _voxel_index(points: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """Voxel of every point (index into the sorted occupied voxels) and the point count of each voxel."""
    k = np.floor(points / voxel).astype(np.int64)
    k -= k.min(0)
    span = k.max(0) + 1
    code = (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]
    del k
    _, inverse, counts = np.unique(code, return_inverse=True, return_counts=True)
    return inverse.ravel(), counts


def voxel_centroids(points: np.ndarray, voxel: float) -> np.ndarray:
    if not len(points):
        return points.reshape(0, 3).astype(np.float64)
    inverse, counts = _voxel_index(points, voxel)
    return np.stack([np.bincount(inverse, points[:, a], len(counts)) for a in range(3)], 1) / counts[:, None]


def merge_voxels(chunks: list[np.ndarray], voxel: float):
    """Merge the scans: (all returns, one centroid per voxel, the voxel of every return, the number of distinct
    scans with a return in each voxel)."""
    points = np.concatenate(chunks)
    inverse, counts = _voxel_index(points, voxel)
    centroids = np.stack([np.bincount(inverse, points[:, a], len(counts)) for a in range(3)], 1) / counts[:, None]
    scan = np.repeat(np.arange(len(chunks), dtype=np.int64), [len(c) for c in chunks])
    pairs = np.unique(inverse.astype(np.int64) * len(chunks) + scan)
    del scan
    support = np.bincount(pairs // len(chunks), minlength=len(counts))
    return points, centroids, inverse, support


def lone_return_tail(xyz: np.ndarray, support: np.ndarray, *, margin: float = .01, radius: float = .05,
                     min_neighbours: int = 6, ratio: float = 4., chunk: int = 500_000) -> np.ndarray:
    """Mask of voxels hit by a single scan that lie more than ``margin`` off the surface the multi-scan voxels form
    around them: the plane of the multi-scan voxels within ``radius`` (when their PCA eigenvalue ratio > ``ratio``),
    else the nearest of them. A single-scan voxel with fewer than ``min_neighbours`` multi-scan voxels around it is
    kept: it may be the only coverage of a surface.

    One centroid per voxel turns every lone return of the range-noise tail into a full point. In multi-room indoor captures:
    42 % of the 1 cm voxels are hit by one scan (1.01 returns each, 14 % of the returns) and they hold two thirds of
    the points 1.5-3 cm off the vendor's surfaces; dropping those off the surface raised the share of image
    landmarks with a planar LiDAR patch from 77 to 83 % (vendor cloud 84 %) and removed 3 % of the returns."""
    lone = np.flatnonzero(support < 2)
    multi = xyz[support >= 2]
    drop = np.zeros(len(xyz), bool)
    if not len(lone) or len(multi) < min_neighbours:
        return drop
    tree = cKDTree(multi)
    for s in range(0, len(lone), chunk):
        i = lone[s:s + chunk]
        d, nb = tree.query(xyz[i], k=16, distance_upper_bound=radius, workers=-1)
        ok = d < np.inf
        cnt = ok.sum(1)
        P = multi[np.where(ok, nb, 0)]
        c = (P * ok[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
        Q = (P - c[:, None]) * ok[..., None]
        w, V = np.linalg.eigh(np.einsum('nki,nkj->nij', Q, Q) / np.maximum(cnt, 1)[:, None, None])
        planar = w[:, 1] > ratio * np.maximum(w[:, 0], 1e-12)
        off = np.abs(np.einsum('ni,ni->n', xyz[i] - c, V[:, :, 0]))
        drop[i[(cnt >= min_neighbours) & (np.where(planar, off, d[:, 0]) > margin)]] = True
    return drop


def _voxel_planes(xyz: np.ndarray, point_voxel, occupied, lookup, encode, decode, ratio: float, min_points: int = 10):
    """Block plane of every occupied voxel (moments of the 3 x 3 x 3 voxels around it): unit normal and a flag for
    voxels whose block is planar (second / smallest PCA eigenvalue > ``ratio``)."""
    import torch
    device = occupied.device
    n = torch.zeros(len(occupied), device=device, dtype=torch.float64)
    s1 = torch.zeros(len(occupied), 3, device=device, dtype=torch.float64)
    s2 = torch.zeros(len(occupied), 3, 3, device=device, dtype=torch.float64)
    mean = xyz.mean(0)
    for c in range(0, len(xyz), 2_000_000):
        p = torch.as_tensor(xyz[c:c + 2_000_000] - mean, device=device, dtype=torch.float64)
        v = point_voxel[c:c + 2_000_000]
        n.index_add_(0, v, torch.ones(len(p), device=device, dtype=torch.float64))
        s1.index_add_(0, v, p)
        s2.index_add_(0, v, p[:, :, None] * p[:, None, :])
    keys = decode(occupied)
    N, S1, S2 = torch.zeros_like(n), torch.zeros_like(s1), torch.zeros_like(s2)
    for off in ((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)):
        idx, ok = lookup(encode(keys + torch.as_tensor(off, device=device)))
        N += torch.where(ok, n[idx], 0.)
        S1 += torch.where(ok[:, None], s1[idx], 0.)
        S2 += torch.where(ok[:, None, None], s2[idx], 0.)
    m = S1 / N.clamp_min(1)[:, None]
    cov = (S2 / N.clamp_min(1)[:, None, None] - m[:, :, None] * m[:, None, :]).cpu().numpy()
    ev, evec = np.linalg.eigh(cov)                       # batched GPU eigh refuses ~1M matrices
    planar = (N.cpu().numpy() >= min_points) & (ev[:, 1] > ratio * np.maximum(ev[:, 0], 0))
    return (torch.as_tensor(evec[:, :, 0], device=device, dtype=torch.float32),
            torch.as_tensor(planar, device=device))


def carve(xyz: np.ndarray, scans, *, voxel: float = .05, min_free: int = 5, ratio: float = 2.,
          stop_before: float = .2, grazing_margin: float = .1, plane_ratio: float = 4.,
          device: str | None = None) -> np.ndarray:
    """Boolean mask of points in voxels that rays repeatedly pass through (moving objects).

    A voxel is carved when at least ``min_free`` scans have a ray passing through it and more than ``ratio`` times as
    many as have a return in it. A ray marks voxels free from 0.3 m up to ``stop_before`` before its return. When
    the return lies on a plane (block plane of the 3 x 3 x 3 voxels around it), the ray also stops once it is within
    ``grazing_margin`` of that plane: a ray that skims a floor, ceiling or wall towards a return further along that
    surface runs through the surface's own noise band for 5 cm / sin(incidence), which is no evidence of motion.
    ``grazing_margin`` 0 disables that stop.

    Before this fix, free-space evidence was counted once per 4096-ray chunk (about 5 per scan,
    while hits count once per scan) and grazing rays carved the surfaces they skim; 2.4 % of the 1 cm points were
    carved, 47 % of them ceiling and 12 % floor. Per-scan counting and the plane stop carve 46 % fewer points; 99 %
    of the points in free space (the passer-by) stay carved.
    """
    import torch
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    keys = np.floor(xyz / voxel).astype(np.int64)
    lo = keys.min(0)
    span = keys.max(0) - lo + 1
    lo_t, span_t = torch.as_tensor(lo, device=device), torch.as_tensor(span, device=device)

    def encode(k):
        k = k - lo_t
        inside = ((k >= 0) & (k < span_t)).all(1)
        return torch.where(inside, (k[:, 0] * span_t[1] + k[:, 1]) * span_t[2] + k[:, 2], torch.full_like(k[:, 0], -1))

    def decode(code):
        return torch.stack([code // (span_t[1] * span_t[2]), (code // span_t[2]) % span_t[1], code % span_t[2]], 1) + lo_t

    occupied, point_voxel = torch.unique(encode(torch.as_tensor(keys, device=device)), return_inverse=True)
    free = torch.zeros(len(occupied), device=device)
    hits = torch.zeros(len(occupied), device=device)

    def lookup(k):
        idx = torch.searchsorted(occupied, k).clamp_max(len(occupied) - 1)
        return idx, (occupied[idx] == k) & (k >= 0)

    if grazing_margin > 0:
        normal, planar = _voxel_planes(xyz, point_voxel, occupied, lookup, encode, decode, plane_ratio)
    for world, origin in scans:
        w_all = torch.as_tensor(world, dtype=torch.float32, device=device)
        o = torch.as_tensor(origin, dtype=torch.float32, device=device)
        idx, ok = lookup(encode(torch.floor(w_all / voxel).long()))
        u = torch.unique(idx[ok])
        hits.index_add_(0, u, torch.ones(len(u), device=device))
        if not len(w_all):
            continue
        ranges = (w_all - o).norm(dim=1)
        dirs = (w_all - o) / ranges[:, None].clamp_min(1e-6)
        if grazing_margin > 0:
            on_plane = ok & planar[idx]
            sin_inc = torch.where(on_plane, (dirs * normal[idx]).sum(1).abs(), torch.ones_like(ranges))
        steps = torch.arange(.3, float(ranges.max()), voxel, device=device)
        passed = []
        for c in range(0, len(w_all), 4096):
            r, d = ranges[c:c + 4096], dirs[c:c + 4096]
            left = r[:, None] - steps[None]                       # distance still to go to the return
            valid = left > stop_before
            if grazing_margin > 0:
                valid &= ~on_plane[c:c + 4096, None] | (left * sin_inc[c:c + 4096, None] > grazing_margin)
            samples = (o + d[:, None] * steps[None, :, None])[valid]
            passed.append(torch.unique(encode(torch.floor(samples / voxel).long())))
        idx, ok = lookup(torch.unique(torch.cat(passed)))
        free.index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=device))
    dynamic = (free >= min_free) & (free > ratio * hits)
    return dynamic[point_voxel].cpu().numpy()


_SYM = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def block_plane_project(xyz: np.ndarray, cell: float = .04, ratio: float = 4., max_thickness: float = .012,
                        gate: float = 3., max_shift: float = .02, min_points: int = 30, tail_range: float = 2.5,
                        tail_dominance: float = .9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project points onto the plane of the 3 x 3 x 3 block of ``cell``-sized cells around their cell.

    Moments (count, sum, outer products) are accumulated per cell, so the cost is linear in the
    number of points. A block is planar when second / smallest PCA eigenvalue > ``ratio``, it is not a
    line, and its thickness (sqrt of the smallest eigenvalue) is at most ``max_thickness``. A point
    moves only if it is within ``gate`` x thickness (2 mm to ``max_shift``) of the plane: the cap
    matters where a block also holds part of an object, which inflates its thickness. A point whose
    own block is not planar (within one block of an edge or of clutter) takes the plane of the
    neighbouring cell it is closest to, under the same gate.

    Tails: 1 cm voxel centroids over-represent the far tail of the range noise (a lone return is a
    voxel of its own), so a few percent of a wall's points lie beyond the gate. A point that was not
    moved, lies between the gate and ``tail_range`` x ``max_shift`` from the plane of a block in which
    at least ``tail_dominance`` of the points were on the plane, is flagged as tail; an object in front
    of a wall is a large part of its block and is not flagged.
    Returns (points, moved mask, tail mask)."""
    if len(xyz) < min_points:
        return xyz.copy(), np.zeros(len(xyz), bool), np.zeros(len(xyz), bool)
    ijk = np.floor(xyz / cell).astype(np.int64)
    ijk -= ijk.min(0) - 1                                    # >= 1: neighbour keys stay valid
    span = ijk.max(0) + 2
    key = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    del ijk
    cells, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    n = len(cells)
    mom = np.empty((n, 10))                                  # count, sum (3), xx xy xz yy yz zz
    mom[:, 0] = np.bincount(inv, minlength=n)
    for a in range(3):
        mom[:, 1 + a] = np.bincount(inv, xyz[:, a], n)
    for c, (i, j) in enumerate(_SYM):
        mom[:, 4 + c] = np.bincount(inv, xyz[:, i] * xyz[:, j], n)
    offsets = [(dx * span[1] + dy) * span[2] + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    block = np.zeros_like(mom)
    for d in offsets:
        pos = np.searchsorted(cells, cells + d).clip(max=n - 1)
        found = cells[pos] == cells + d
        block[found] += mom[pos[found]]
    count = block[:, 0]
    mean = block[:, 1:4] / count[:, None]
    cov = np.empty((n, 3, 3))
    for c, (i, j) in enumerate(_SYM):
        cov[:, i, j] = cov[:, j, i] = block[:, 4 + c] / count - mean[:, i] * mean[:, j]
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 0)
    normal = v[:, :, 0]
    planar = ((count >= min_points) & (w[:, 1] > ratio * np.maximum(w[:, 0], 1e-12)) & (w[:, 1] >= .1 * w[:, 2])
              & (w[:, 0] <= max_thickness ** 2))
    limit = np.clip(gate * np.sqrt(w[:, 0]), .002, max_shift)
    offset = np.einsum('ni,ni->n', xyz - mean[inv], normal[inv])
    move = planar[inv] & (np.abs(offset) <= limit[inv])
    out = xyz.copy()
    out[move] -= offset[move, None] * normal[inv][move]
    on_plane = np.bincount(inv[move], minlength=n).astype(np.float64)
    dominant = np.zeros(n)
    for d in offsets:
        pos = np.searchsorted(cells, cells + d).clip(max=n - 1)
        found = cells[pos] == cells + d
        dominant[found] += on_plane[pos[found]]
    dominant = planar & (dominant >= tail_dominance * count)
    rest = np.flatnonzero(~move)
    best = np.full(len(rest), np.inf)
    best_normal = np.zeros((len(rest), 3))
    tail = np.zeros(len(rest), bool)
    for d in offsets:
        other = key[rest] + d
        pos = np.searchsorted(cells, other).clip(max=n - 1)
        valid = cells[pos] == other
        off = np.abs(np.einsum('ni,ni->n', xyz[rest] - mean[pos], normal[pos]))
        tail |= valid & dominant[pos] & (off > limit[pos]) & (off <= tail_range * max_shift)
        if d == 0:
            continue
        better = valid & planar[pos] & (off <= limit[pos]) & (off < np.abs(best))
        best[better] = np.einsum('ni,ni->n', xyz[rest[better]] - mean[pos[better]], normal[pos[better]])
        best_normal[better] = normal[pos[better]]
    took = np.isfinite(best)
    out[rest[took]] -= best[took, None] * best_normal[took]
    move[rest[took]] = True
    tails = np.zeros(len(xyz), bool)
    tails[rest[tail & ~took]] = True
    return out, move, tails


def plane_project(xyz: np.ndarray, k: int = 96, ratio: float = 4., chunk: int = 100_000,
                  max_shift: float | None = None) -> tuple[np.ndarray, float]:
    """Project points onto the local PCA plane where the neighbourhood is planar.

    ``max_shift`` skips points farther than that from their plane: an isolated point whose
    neighbours all lie on a distant surface was otherwise moved onto it (up to >1 m in large open rooms)."""
    if len(xyz) <= k:
        return xyz.copy(), 0.
    tree = cKDTree(xyz)
    out = xyz.copy()
    moved = 0
    for s in range(0, len(xyz), chunk):
        _, nb = tree.query(xyz[s:s + chunk], k=k, workers=-1)
        P = xyz[nb]
        c = P.mean(1)
        Q = P - c[:, None]
        w, V = np.linalg.eigh(np.einsum('nki,nkj->nij', Q, Q) / k)
        n = V[:, :, 0]
        planar = w[:, 1] > ratio * np.maximum(w[:, 0], 1e-12)
        offset = np.einsum('ni,ni->n', xyz[s:s + chunk] - c, n)
        if max_shift is not None:
            planar &= np.abs(offset) <= max_shift
        out[s:s + chunk][planar] -= offset[planar][:, None] * n[planar]
        moved += int(planar.sum())
    return out, moved / len(xyz)


def plane_targets(xyz: np.ndarray, voxel: float = .02, k: int = 24, radius: float = .06,
                  max_thickness: float = .003) -> tuple[np.ndarray, np.ndarray]:
    """Registration targets of a denoised cloud: ``voxel`` centroids whose ``k`` neighbours (within
    ``radius``) are planar and thinner than ``max_thickness``; returns (centroids, unit normals)."""
    cloud = voxel_centroids(xyz, voxel)
    tree = cKDTree(cloud)
    keep, normal, centre = np.zeros(len(cloud), bool), np.zeros((len(cloud), 3)), np.zeros((len(cloud), 3))
    for s in range(0, len(cloud), 200_000):
        d, idx = tree.query(cloud[s:s + 200_000], k=k, distance_upper_bound=radius, workers=-1)
        valid = d < np.inf
        cnt = np.maximum(valid.sum(1), 1)
        w = valid[..., None].astype(float)
        nb = cloud[np.where(valid, idx, 0)]
        c = (nb * w).sum(1) / cnt[:, None]
        q = (nb - c[:, None]) * w
        ev, evec = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q) / cnt[:, None, None])
        keep[s:s + 200_000] = ((valid.sum(1) >= 12) & (ev[:, 0] <= .25 * ev[:, 1]) & (ev[:, 1] >= .1 * ev[:, 2])
                               & (ev[:, 0] <= max_thickness ** 2))
        normal[s:s + 200_000], centre[s:s + 200_000] = evec[:, :, 0], c
    return centre[keep], normal[keep]


def register_scan(local: np.ndarray, R: np.ndarray, t: np.ndarray, R_prior: np.ndarray, t_prior: np.ndarray,
                  tree: cKDTree, centre: np.ndarray, normal: np.ndarray, *, prior_rot_deg: float = .2,
                  prior_trans: float = .02, sigma: float = .005, cauchy: float = .01,
                  match=(.05, .05, .05, .03, .03, .02, .02, .02)) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rigid correction of one scan by point-to-plane Gauss-Newton against fixed targets.

    Rotation about the scan origin and translation; matches within ``match[i]`` at iteration i;
    Cauchy weights (scale ``cauchy``) on residuals of noise ``sigma``; a prior (``prior_rot_deg``,
    ``prior_trans``) on the total correction from the prior pose keeps directions the geometry
    does not constrain (along a plain corridor) at the LIO pose. Returns (R, t, info)."""
    info = dict(points=int(len(local)))
    prior = np.diag([1 / np.radians(prior_rot_deg) ** 2] * 3 + [1 / prior_trans ** 2] * 3)
    R, t = R.copy(), t.copy()
    for it, dmax in enumerate(match):
        x = local @ R.T + t
        d, j = tree.query(x, distance_upper_bound=dmax)
        ok = d < np.inf
        if ok.sum() < 100:
            info['failed'] = f'{int(ok.sum())} matches at iteration {it}'
            return R_prior.copy(), t_prior.copy(), info
        xo, n = x[ok], normal[j[ok]]
        res = ((xo - centre[j[ok]]) * n).sum(1)
        if it == 0:
            info['residual_mad_before_mm'] = float(1.4826 * np.median(np.abs(res)) * 1e3)
        w = 1 / (1 + (res / cauchy) ** 2) / sigma ** 2
        J = np.column_stack([np.cross(xo - t, n), n])
        acc = np.r_[Rotation.from_matrix(R @ R_prior.T).as_rotvec(), t - t_prior]
        delta = -np.linalg.solve((J * w[:, None]).T @ J + prior, (J * w[:, None]).T @ res + prior @ acc)
        R = Rotation.from_rotvec(delta[:3]).as_matrix() @ R
        t = t + delta[3:]
    x = local @ R.T + t
    d, j = tree.query(x, distance_upper_bound=match[-1])
    ok = d < np.inf
    res = ((x[ok] - centre[j[ok]]) * normal[j[ok]]).sum(1)
    info.update(residual_mad_after_mm=float(1.4826 * np.median(np.abs(res)) * 1e3) if ok.any() else None,
                rotation_deg=float(np.degrees(Rotation.from_matrix(R @ R_prior.T).magnitude())),
                translation_mm=float(np.linalg.norm(t - t_prior) * 1e3))
    return R, t, info


_REGISTER: dict = {}


def _register_job(i):
    g = _REGISTER
    local = load_scan(g['export'], g['rows'][i], g['min_range'], g['max_range'])
    return register_scan(local, *g['start'][i], *g['prior'][i], g['tree'], g['centre'], g['normal'], **g['options'])


def register_scans(export: Path, start, prior, centre: np.ndarray, normal: np.ndarray, *, min_range: float = .5,
                   max_range: float = 15., workers: int | None = None, **options) -> tuple[list, dict]:
    """Register every scan of ``export`` (starting at ``start``, pulled towards ``prior``) to the targets."""
    _REGISTER.update(export=export, rows=scan_index(export), start=start, prior=prior, tree=cKDTree(centre),
                     centre=centre, normal=normal, min_range=min_range, max_range=max_range, options=options)
    jobs = range(len(start))
    workers = workers or min(16, os.cpu_count() or 1)
    try:
        if workers > 1 and 'fork' in mp.get_all_start_methods():
            with mp.get_context('fork').Pool(workers) as pool:
                results = pool.map(_register_job, jobs, chunksize=8)
        else:
            results = [_register_job(i) for i in jobs]
    finally:
        _REGISTER.clear()
    infos = [r[2] for r in results]
    good = [i for i in infos if 'failed' not in i]
    pct = lambda key, q: float(np.percentile([i[key] for i in good], q)) if good else None
    summary = dict(scans=len(infos), failed=len(infos) - len(good), targets=int(len(centre)),
                   rotation_deg_p50=pct('rotation_deg', 50), rotation_deg_p90=pct('rotation_deg', 90),
                   translation_mm_p50=pct('translation_mm', 50), translation_mm_p90=pct('translation_mm', 90),
                   residual_mad_before_mm_p50=pct('residual_mad_before_mm', 50),
                   residual_mad_after_mm_p50=pct('residual_mad_after_mm', 50))
    return [(r[0], r[1]) for r in results], summary


def write_scan_index(export: Path, poses, path: Path) -> None:
    lines = ['# deskewed scans with poses refined by build_dense_cloud.py (scan-to-map registration);',
             '# columns as info/deskewed_scans/scans.txt']
    for f, (R, t) in zip(scan_index(export), poses):
        q = Rotation.from_matrix(R).as_quat()
        lines.append(' '.join([f[0], f[1], *(repr(float(v)) for v in (*t, *q)), f[9], f[10]]))
    path.write_text('\n'.join(lines) + '\n')


def denoise(xyz: np.ndarray, report: dict, *, block_cell: float, plane_k: int, plane_ratio: float,
            max_shift: float) -> np.ndarray:
    t = time.perf_counter()
    if block_cell > 0:
        total, moved, tails = len(xyz), np.zeros(len(xyz), bool), 0
        for cell in (block_cell, block_cell / 2):
            xyz, m, tail = block_plane_project(xyz, cell, plane_ratio, max_shift=max_shift)
            moved |= m
            xyz, moved, tails = xyz[~tail], moved[~tail], tails + int(tail.sum())
        report['block_projected_fraction'] = float(moved.sum() / total)
        report['block_tail_removed_points'] = tails
    if plane_k > 0:
        xyz, moved = plane_project(xyz, plane_k, plane_ratio, max_shift=max_shift if block_cell > 0 else None)
        report['plane_projected_fraction'] = moved
    report['denoise_seconds'] = round(time.perf_counter() - t, 1)
    return xyz


def statistical_outliers(xyz: np.ndarray, k: int = 30, std: float = 3.) -> np.ndarray:
    """Boolean mask of points whose mean k-NN distance exceeds mean + std * sd."""
    if len(xyz) <= k:
        return np.zeros(len(xyz), bool)
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    mean = d[:, 1:].mean(1)
    return mean > mean.mean() + std * mean.std()


def merged_cloud(export: Path, poses, report: dict, *, voxel: float, min_range: float, max_range: float,
                 carve_min_free: int, carve_ratio: float, carve_grazing_margin: float, device: str | None,
                 tail_margin: float = 0., raw: bool = False) -> np.ndarray:
    """Merged scans after carving (and the lone-return tail filter when ``tail_margin`` > 0): the ``voxel``
    centroids, or with ``raw`` the returns that fall in the kept voxels."""
    chunks, origins = [], []
    for world, origin in read_scans(export, min_range, max_range, poses):
        chunks.append(world); origins.append(origin)
    points, xyz, inverse, support = merge_voxels(chunks, voxel)
    report['scans'], report['scan_points'] = len(chunks), int(len(points))
    report['voxel_points'] = int(len(xyz))
    report['single_scan_voxel_fraction'] = float(np.mean(support < 2))
    keep = np.ones(len(xyz), bool)
    t = time.perf_counter()
    if carve_min_free > 0:
        dynamic = carve(xyz, zip(chunks, origins), min_free=carve_min_free, ratio=carve_ratio,
                        grazing_margin=carve_grazing_margin, device=device)
        keep &= ~dynamic
        report['carved_points'] = int(dynamic.sum())
    report['carve_seconds'] = round(time.perf_counter() - t, 1)
    del chunks
    if tail_margin > 0:
        t = time.perf_counter()
        tail = np.zeros(len(xyz), bool)
        tail[keep] = lone_return_tail(xyz[keep], support[keep], margin=tail_margin)
        keep &= ~tail
        report['tail_removed_voxels'] = int(tail.sum())
        report['tail_seconds'] = round(time.perf_counter() - t, 1)
    if raw:
        points = points[keep[inverse]]
        report['raw_returns_kept'] = int(len(points))
        return points
    return xyz[keep]


def build(export: Path, output: Path, *, voxel: float = .01, min_range: float = .5, max_range: float = 30.,
          carve_min_free: int = 5, carve_ratio: float = 2., carve_grazing_margin: float = .1,
          plane_k: int = 96, plane_ratio: float = 4.,
          sor_k: int = 30, sor_std: float = 3., block_cell: float = .04, max_shift: float = .02,
          register_rounds: int = 1, register_prior_rot_deg: float = .2, register_prior_trans: float = .02,
          tail_margin: float = .01, output_grid: float = .005,
          device: str | None = None, workers: int | None = None) -> dict:
    started = time.perf_counter()
    report = dict(schema=SCHEMA, export=str(export), frame='model (export/sparse/0 coordinates)', voxel_m=voxel,
                  range_m=[min_range, max_range])
    lio = [scan_pose(f) for f in scan_index(export)]
    poses = lio
    cloud = dict(voxel=voxel, min_range=min_range, max_range=max_range, carve_min_free=carve_min_free,
                 carve_ratio=carve_ratio, carve_grazing_margin=carve_grazing_margin, device=device)
    for r in range(register_rounds):
        t = time.perf_counter()
        first = {}
        xyz = merged_cloud(export, poses, first, **cloud)
        xyz = denoise(xyz, first, block_cell=block_cell, plane_k=0, plane_ratio=plane_ratio, max_shift=max_shift)
        centre, normal = plane_targets(xyz)
        del xyz
        poses, summary = register_scans(export, poses, lio, centre, normal, min_range=min_range,
                                        max_range=min(max_range, 15.), workers=workers,
                                        prior_rot_deg=register_prior_rot_deg, prior_trans=register_prior_trans)
        summary['seconds'] = round(time.perf_counter() - t, 1)
        report.setdefault('registration', []).append(summary)
    xyz = merged_cloud(export, poses, report, tail_margin=tail_margin, raw=output_grid > 0, **cloud)
    xyz = denoise(xyz, report, block_cell=block_cell, plane_k=plane_k, plane_ratio=plane_ratio, max_shift=max_shift)
    if output_grid > 0:
        xyz = voxel_centroids(xyz, output_grid)
        report['grid_points'] = int(len(xyz))
    if sor_k > 0:
        outliers = statistical_outliers(xyz, sor_k, sor_std)
        xyz = xyz[~outliers]
        report['sor_removed_points'] = int(outliers.sum())
    if register_rounds > 0:
        scans_out = output.with_suffix('.scans.txt')
        output.parent.mkdir(parents=True, exist_ok=True)
        write_scan_index(export, poses, scans_out)
        report['refined_scans'] = str(scans_out)
    report.update(points=int(len(xyz)), seconds=round(time.perf_counter() - started, 1),
                  settings=dict(carve_min_free=carve_min_free, carve_ratio=carve_ratio,
                                carve_grazing_margin=carve_grazing_margin, plane_k=plane_k,
                                plane_ratio=plane_ratio, sor_k=sor_k, sor_std=sor_std, block_cell=block_cell,
                                max_shift=max_shift, register_rounds=register_rounds,
                                register_prior_rot_deg=register_prior_rot_deg,
                                register_prior_trans=register_prior_trans, tail_margin=tail_margin,
                                output_grid=output_grid))
    data = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    for i, a in enumerate('xyz'):
        data[a] = xyz[:, i]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.ply', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        PlyData([PlyElement.describe(data, 'vertex')], text=False, byte_order='<').write(str(staged))
        staged.chmod(0o644)
        staged.replace(output)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path)
    p.add_argument('--voxel', type=float, default=.01)
    p.add_argument('--min-range', type=float, default=.5)
    p.add_argument('--max-range', type=float, default=30.)
    p.add_argument('--carve-min-free', type=int, default=5, help='0 disables moving-object carving')
    p.add_argument('--carve-ratio', type=float, default=2.)
    p.add_argument('--carve-grazing-margin', type=float, default=.1,
                   help='a carving ray stops this close to the plane of its own return (m); 0 = no such stop')
    p.add_argument('--plane-k', type=int, default=96, help='0 disables plane projection')
    p.add_argument('--plane-ratio', type=float, default=4.)
    p.add_argument('--block-cell', type=float, default=.04,
                   help='cell of the block-plane projection (m); 0 = k-neighbour projection only, as before 2026-11-25')
    p.add_argument('--max-shift', type=float, default=.02, help='largest distance a point is moved by the denoise (m)')
    p.add_argument('--register-rounds', type=int, default=1,
                   help='scan-to-map registration rounds before the final merge; 0 = LIO poses as before 2026-11-25')
    p.add_argument('--register-prior-rot-deg', type=float, default=.2)
    p.add_argument('--register-prior-trans', type=float, default=.02, help='prior on the scan pose correction (m)')
    p.add_argument('--sor-k', type=int, default=30, help='0 disables statistical outlier removal')
    p.add_argument('--sor-std', type=float, default=3.)
    p.add_argument('--tail-margin', type=float, default=.01,
                   help='drop single-scan voxels farther than this off the multi-scan surface around them (m); 0 = keep')
    p.add_argument('--output-grid', type=float, default=.005,
                   help='denoise the raw returns, then keep one centroid per cell of this size (m); 0 = denoise and '
                        'output the --voxel centroids, as before 2026-11-26')
    a = p.parse_args()
    report = build(a.export.resolve(), a.output.resolve(), voxel=a.voxel, min_range=a.min_range, max_range=a.max_range,
                   carve_min_free=a.carve_min_free, carve_ratio=a.carve_ratio,
                   carve_grazing_margin=a.carve_grazing_margin, plane_k=a.plane_k,
                   plane_ratio=a.plane_ratio, sor_k=a.sor_k, sor_std=a.sor_std, block_cell=a.block_cell,
                   max_shift=a.max_shift, register_rounds=a.register_rounds,
                   register_prior_rot_deg=a.register_prior_rot_deg, register_prior_trans=a.register_prior_trans,
                   tail_margin=a.tail_margin, output_grid=a.output_grid)
    (a.report or a.output.with_suffix('.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
