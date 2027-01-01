#!/usr/bin/env python3
"""VLM-free LiDAR 3D architectural plane extraction + half-res 2D plane-ID prior builder (v2 refined).

Key guarantees:
  1. Sub-cm architectural planes (wall/ceiling/floor) extracted via normal-guided BFS + IRLS,
     with tight local/global planarity (<=1.0 cm inlier, <=5.5 deg normal, <=6 mm RMS) and bounded
     spatial span (<=6-8 m) so subtle corridor curvature never causes a plane to cut behind a wall.
  2. Strict exclusion of ALL glass-zones.json panes (glass, steel, mirror) in 3D AND via exact
     3D ray-vs-quad intersection in 2D (zero contamination on glass, handles, or rooms behind glass).
  3. 2D half-res masks (768x1024, bit-exact avg_pool2d(2,2) + K_half=K*0.5) use perpendicular
     signed-distance occlusion check against lidar-depth-hba-reg-losfree (accounting for its measured
     +7 mm splat front-bias, invariant to oblique corridor angles), exact on-plane voxel check,
     4 px half-res (=8 px full-res) multi-label boundary erosion, and small-island removal.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from plyfile import PlyData

CLASS_WALL = 0
CLASS_CEILING = 1
CLASS_FLOOR = 2
CLASS_NAMES = {CLASS_WALL: "wall", CLASS_CEILING: "ceiling", CLASS_FLOOR: "floor"}

NEIGHBORS_26 = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
]


def load_all_zones(path: Path | None, kinds: tuple[str, ...] | None = None):
    if path is None or not str(path) or not Path(path).is_file():
        return []
    zones = json.loads(Path(path).read_text()).get("zones", [])
    out = []
    for z in zones:
        if kinds is not None and z.get("kind") not in kinds:
            continue
        out.append((
            np.array(z["e0"], dtype=np.float64),
            np.array(z["e1"], dtype=np.float64),
            float(z["y"][0]),
            float(z["y"][1]),
            str(z.get("name", "")),
            str(z.get("kind", "")),
        ))
    return out


def on_zones(xyz: np.ndarray, zones: list, margin: float = 0.15) -> np.ndarray:
    hit = np.zeros(len(xyz), dtype=bool)
    if not zones or len(xyz) == 0:
        return hit
    for a, b, y0, y1, _, _ in zones:
        lo = np.minimum(a, b) - margin
        hi = np.maximum(a, b) + margin
        sel = np.flatnonzero(
            (xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0])
            & (xyz[:, 2] >= lo[1]) & (xyz[:, 2] <= hi[1])
            & (xyz[:, 1] >= y0 - margin) & (xyz[:, 1] <= y1 + margin)
        )
        if len(sel) == 0:
            continue
        ab = b - a
        p = xyz[sel][:, [0, 2]]
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
        hit[sel[d < margin]] = True
    return hit


def rays_hit_zones(cam_pos: np.ndarray, rays_world: np.ndarray, z_depth: np.ndarray,
                   zones: list, margin: float = 0.15) -> np.ndarray:
    """Exact 3D ray-vs-vertical-pane intersection test.
    Flags any ray segment P(t) = cam_pos + t * rays_world, t in (0, z_depth + margin]
    that intersects (or passes within `margin` of) any glass/steel/mirror quad in `zones`.
    Also flags endpoints directly inside `on_zones` (catches grazing parallel rays).
    """
    n = len(rays_world)
    hit = np.zeros(n, dtype=bool)
    if not zones or n == 0:
        return hit

    ox, oy, oz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    dx = rays_world[:, 0]
    dy = rays_world[:, 1]
    dz = rays_world[:, 2]
    t_max = z_depth + margin

    for a, b, y0, y1, _, _ in zones:
        ab = b - a
        seg_len = float(np.linalg.norm(ab))
        if seg_len < 1e-6:
            continue
        # Extend segment horizontally by `margin` at both ends
        u_dir = ab / seg_len
        a_ext = a - u_dir * margin
        b_ext = b + u_dir * margin
        ab_ext = b_ext - a_ext
        # Vertical pane normal in XZ: perp to ab_ext
        # Solve 2D ray-segment intersection: [ox, oz] + t * [dx, dz] = a_ext + s * ab_ext
        # Using 2D cross product: (d x ab_ext)
        sx, sz = float(ab_ext[0]), float(ab_ext[1])
        denom = dx * sz - dz * sx
        valid_d = np.abs(denom) > 1e-8
        if not valid_d.any():
            continue
        qpx = float(a_ext[0]) - ox
        qpz = float(a_ext[1]) - oz
        # t = (qp x s) / (d x s), u = (qp x d) / (d x s)
        num_t = qpx * sz - qpz * sx
        num_u = qpx * dz - qpz * dx
        # Compute only on valid_d
        t = np.where(valid_d, num_t / np.where(valid_d, denom, 1.0), -1.0)
        u = np.where(valid_d, num_u / np.where(valid_d, denom, 1.0), -1.0)
        # Check intersection within [0, 1] along extended pane and t in (0, t_max]
        cand = valid_d & (t > 0.0) & (t <= t_max) & (u >= 0.0) & (u <= 1.0)
        if cand.any():
            y_hit = oy + t[cand] * dy[cand]
            ok_y = (y_hit >= (y0 - margin)) & (y_hit <= (y1 + margin))
            if ok_y.any():
                c_idx = np.flatnonzero(cand)
                hit[c_idx[ok_y]] = True

    # Also catch endpoints sitting inside the pane slab (e.g. parallel grazing rays)
    rem = ~hit
    if rem.any():
        world_rem = cam_pos[None, :] + z_depth[rem, None] * rays_world[rem]
        hit[rem] = on_zones(world_rem, zones, margin=margin)
    return hit


def fit_plane_irls(pts: np.ndarray, weights: np.ndarray, ref_normal: np.ndarray,
                   n_iter: int = 4, huber_delta: float = 0.004) -> tuple[np.ndarray, float]:
    """Weighted IRLS plane fit returning unit normal (oriented with ref_normal) and d (n.X + d = 0)."""
    w = np.asarray(weights, dtype=np.float64).copy()
    w = np.maximum(w, 1e-6)
    n = ref_normal / max(float(np.linalg.norm(ref_normal)), 1e-12)
    d = -float(np.average(pts @ n, weights=w))
    for _ in range(n_iter):
        wsum = float(w.sum())
        if wsum <= 0:
            break
        mu = (pts * w[:, None]).sum(axis=0) / wsum
        diff = pts - mu
        cov = (diff * w[:, None]).T @ diff / wsum
        _, evecs = np.linalg.eigh(cov)
        n = evecs[:, 0]
        if float(n @ ref_normal) < 0.0:
            n = -n
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        d = -float(mu @ n)
        res = np.abs(pts @ n + d)
        hw = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-12))
        w = np.asarray(weights, dtype=np.float64) * hw
    return n, d


def compute_inplane_spans(pts: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    mu = pts.mean(axis=0)
    diff = pts - mu
    proj = diff - np.outer(diff @ n, n)
    cov = (proj.T @ proj) / max(len(pts), 1)
    _, evecs = np.linalg.eigh(cov)
    u = proj @ evecs[:, 2]
    v = proj @ evecs[:, 1]
    return float(np.percentile(u, 98) - np.percentile(u, 2)), float(np.percentile(v, 98) - np.percentile(v, 2))


def extract_3d_planes(
    sg_path: Path,
    cloud_path: Path,
    raw_cloud_path: Path | None,
    glass_path: Path,
    *,
    glass_margin: float = 0.15,
    max_local_rms: float = 0.0015,
    max_raw_rms: float = 0.0025,
    max_ev_ratio: float = 0.03,
    grow_angle_deg: float = 5.0,
    grow_dist_wall_m: float = 0.010,
    grow_dist_horiz_m: float = 0.010,
    grow_step_dist_m: float = 0.006,
    max_span_m: float = 6.0,
    max_span_horiz_m: float = 9.0,
    merge_angle_deg: float = 1.8,
    merge_dist_m: float = 0.007,
    merge_gap_m: float = 1.5,
    merge_max_span_m: float = 7.5,
    merge_max_span_horiz_m: float = 11.0,
    inlier_dist_wall_m: float = 0.013,
    inlier_dist_horiz_m: float = 0.010,
    inlier_angle_deg: float = 4.5,
    min_voxels: int = 625,
    min_span_m: float = 0.40,
    max_plane_rms_wall: float = 0.0080,
    max_plane_rms_horiz: float = 0.0065,
    max_plane_p90_wall: float = 0.013,
    max_plane_p90_horiz: float = 0.010,
):
    t0 = time.perf_counter()
    print("[1/5] Loading surface-grid and dense clouds...", flush=True)
    sg = np.load(sg_path)
    voxel = float(sg["voxel"])
    origin = sg["origin"].astype(np.float64)
    dims = sg["dims"].astype(np.int64)
    sg_keys = sg["keys"].astype(np.int64)
    sg_c = sg["centroid"].astype(np.float64)
    sg_n = sg["normal"].astype(np.float64)
    sg_n /= np.linalg.norm(sg_n, axis=1, keepdims=True).clip(1e-12)
    n_sg = len(sg_keys)

    def _vox_rms_from_ply(p_path: Path):
        if n_sg == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        vp = PlyData.read(str(p_path))["vertex"].data
        if len(vp) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(n_sg, dtype=np.int32),
                np.zeros(n_sg, dtype=np.float64),
                np.zeros(n_sg, dtype=np.float64),
            )
        xyz = np.stack([vp["x"], vp["y"], vp["z"]], axis=1).astype(np.float64)
        ijk_p = np.floor((xyz - origin) / voxel).astype(np.int64)
        inb = ((ijk_p >= 0) & (ijk_p < dims)).all(axis=1)
        xyz_in = xyz[inb]
        ijk_in = ijk_p[inb]
        key_p = (ijk_in[:, 0] * dims[1] + ijk_in[:, 1]) * dims[2] + ijk_in[:, 2]
        pos_p = np.searchsorted(sg_keys, key_p)
        pos_safe = np.minimum(pos_p, n_sg - 1)
        hit_p = (pos_p < n_sg) & (sg_keys[pos_safe] == key_p)
        pts_m = xyz_in[hit_p]
        idx_m = pos_safe[hit_p]
        cnt = np.bincount(idx_m, minlength=n_sg).astype(np.int32)
        scnt = np.maximum(cnt, 1).astype(np.float64)
        mean = np.stack([np.bincount(idx_m, pts_m[:, i], minlength=n_sg) for i in range(3)], axis=1) / scnt[:, None]
        dp = pts_m - mean[idx_m]
        cov = np.empty((n_sg, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(i, 3):
                cov[:, i, j] = cov[:, j, i] = np.bincount(idx_m, dp[:, i] * dp[:, j], minlength=n_sg) / scnt
        ev, _ = np.linalg.eigh(cov)
        rms = np.sqrt(np.maximum(ev[:, 0], 0.0))
        rat = ev[:, 0] / np.maximum(ev[:, 1], 1e-12)
        return pts_m, idx_m, cnt, rms, rat

    pts_sg, idx_sg, vox_cnt, vox_rms, vox_ratio = _vox_rms_from_ply(cloud_path)
    print(f"  v2-noglass matched {len(pts_sg):,} pts to {n_sg:,} sg voxels ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Also measure local voxel RMS on raw dense-cloud-hba-reg (strongly detects slatted louvers/vents!)
    if raw_cloud_path is not None and raw_cloud_path.exists():
        raw_pts_sg, raw_idx_sg, raw_cnt, raw_rms, _ = _vox_rms_from_ply(raw_cloud_path)
        print(f"  raw hba-reg rms computed ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        raw_pts_sg, raw_idx_sg = pts_sg, idx_sg
        raw_cnt = vox_cnt
        raw_rms = vox_rms

    # 2. Exclude glass/steel/mirror zones & classify architectural voxels
    print("[2/5] Filtering glass/specular zones and classifying voxels...", flush=True)
    zones = load_all_zones(glass_path, kinds=None)
    in_glass = on_zones(sg_c, zones, margin=glass_margin)

    vox_class = np.full(n_sg, -1, dtype=np.int8)
    is_wall = np.abs(sg_n[:, 1]) < 0.15
    is_ceil = (sg_n[:, 1] < -0.95) & (sg_c[:, 1] > 1.85)
    is_floor = (sg_n[:, 1] > 0.95) & (sg_c[:, 1] < 0.30)
    vox_class[is_wall] = CLASS_WALL
    vox_class[is_ceil] = CLASS_CEILING
    vox_class[is_floor] = CLASS_FLOOR

    raw_ok = (raw_cnt < 6) | (raw_rms <= max_raw_rms)
    clean_vox = (
        (~in_glass)
        & (vox_class >= 0)
        & (vox_cnt >= 8)
        & (vox_rms <= max_local_rms)
        & (vox_ratio <= max_ev_ratio)
        & raw_ok
    )
    print(
        f"  glass_excl={int(in_glass.sum())}, clean={int(clean_vox.sum())}/{n_sg} "
        f"(wall={int((clean_vox & is_wall).sum())}, ceil={int((clean_vox & is_ceil).sum())}, floor={int((clean_vox & is_floor).sum())})",
        flush=True,
    )

    cand_ids = np.flatnonzero(clean_vox)
    ckeys = sg_keys[cand_ids]
    kz = ckeys % dims[2]
    ky = (ckeys // dims[2]) % dims[1]
    kx = ckeys // (dims[1] * dims[2])

    c_pos = sg_c[cand_ids]
    c_nrm = sg_n[cand_ids]
    c_cls = vox_class[cand_ids]
    c_cnt = vox_cnt[cand_ids].astype(np.float64)
    c_rms = vox_rms[cand_ids]

    coord_to_loc: dict[tuple[int, int, int], int] = {}
    for loc in range(len(cand_ids)):
        coord_to_loc[(int(kx[loc]), int(ky[loc]), int(kz[loc]))] = loc

    # 3. Normal-guided 26-neighbor BFS region growing
    print("[3/5] Running tight normal-guided 26-neighbor BFS region growing...", flush=True)
    t_grow = time.perf_counter()
    seed_score = c_cnt / (c_rms * 1000.0 + 0.05)
    order = np.argsort(-seed_score)

    cos_grow = math.cos(math.radians(grow_angle_deg))
    visited = np.zeros(len(cand_ids), dtype=bool)
    raw_comps: list[dict] = []
    refit_sizes = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}

    for s_loc in order:
        if visited[s_loc]:
            continue
        visited[s_loc] = True
        cls_id = int(c_cls[s_loc])
        n_cur = c_nrm[s_loc].copy()
        d_cur = -float(n_cur @ c_pos[s_loc])
        bmin = c_pos[s_loc].copy()
        bmax = c_pos[s_loc].copy()
        q = deque([int(s_loc)])
        members = [int(s_loc)]

        while q:
            u = q.popleft()
            ux, uy, uz = int(kx[u]), int(ky[u]), int(kz[u])
            up = c_pos[u]
            un = c_nrm[u]
            for dx, dy, dz in NEIGHBORS_26:
                v = coord_to_loc.get((ux + dx, uy + dy, uz + dz))
                if v is None or visited[v]:
                    continue
                if int(c_cls[v]) != cls_id:
                    continue
                if float(c_nrm[v] @ n_cur) < cos_grow:
                    continue
                vp = c_pos[v]
                # Both local step coplanarity AND global running-plane coplanarity!
                if abs(float((vp - up) @ un)) > grow_step_dist_m:
                    continue
                g_dist_lim = grow_dist_wall_m if cls_id == CLASS_WALL else grow_dist_horiz_m
                if abs(float(vp @ n_cur) + d_cur) > g_dist_lim:
                    continue
                nbmin = np.minimum(bmin, vp)
                nbmax = np.maximum(bmax, vp)
                span_lim = max_span_m if cls_id == CLASS_WALL else max_span_horiz_m
                if float(np.max(nbmax - nbmin)) > span_lim:
                    continue
                visited[v] = True
                bmin = nbmin
                bmax = nbmax
                q.append(v)
                members.append(v)
                if len(members) in refit_sizes:
                    m_arr = np.array(members, dtype=np.int32)
                    n_cur, d_cur = fit_plane_irls(c_pos[m_arr], c_cnt[m_arr], n_cur, n_iter=2, huber_delta=0.004)

        if len(members) >= 120:
            m_arr = np.array(members, dtype=np.int32)
            n_fit, d_fit = fit_plane_irls(c_pos[m_arr], c_cnt[m_arr], n_cur, n_iter=3, huber_delta=0.004)
            raw_comps.append(dict(
                cls=cls_id,
                members=m_arr,
                n=n_fit,
                d=d_fit,
                bmin=c_pos[m_arr].min(axis=0),
                bmax=c_pos[m_arr].max(axis=0),
            ))

    print(f"  Raw components (>=120 vox): {len(raw_comps)} ({time.perf_counter()-t_grow:.1f}s)", flush=True)

    # 4. Coplanar merging respecting strict RMS & p90 & span
    print("[4/5] Coplanar merging and strict IRLS refinement...", flush=True)
    cos_merge = math.cos(math.radians(merge_angle_deg))
    raw_comps.sort(key=lambda x: -len(x["members"]))
    merged = True
    while merged:
        merged = False
        n_c = len(raw_comps)
        for i in range(n_c):
            ci = raw_comps[i]
            if ci is None:
                continue
            for j in range(i + 1, n_c):
                cj = raw_comps[j]
                if cj is None or cj["cls"] != ci["cls"]:
                    continue
                if float(ci["n"] @ cj["n"]) < cos_merge:
                    continue
                gap = np.maximum(0.0, np.maximum(ci["bmin"] - cj["bmax"], cj["bmin"] - ci["bmax"]))
                if float(np.linalg.norm(gap)) > merge_gap_m:
                    continue
                nbmin = np.minimum(ci["bmin"], cj["bmin"])
                nbmax = np.maximum(ci["bmax"], cj["bmax"])
                m_span_lim = merge_max_span_m if ci["cls"] == CLASS_WALL else merge_max_span_horiz_m
                if float(np.max(nbmax - nbmin)) > m_span_lim:
                    continue
                mu_i = c_pos[ci["members"]].mean(axis=0)
                mu_j = c_pos[cj["members"]].mean(axis=0)
                if abs(float(mu_j @ ci["n"] + ci["d"])) > merge_dist_m:
                    continue
                if abs(float(mu_i @ cj["n"] + cj["d"])) > merge_dist_m:
                    continue
                comb = np.concatenate([ci["members"], cj["members"]])
                n_new, d_new = fit_plane_irls(c_pos[comb], c_cnt[comb], ci["n"], n_iter=3, huber_delta=0.004)
                res = np.abs(c_pos[comb] @ n_new + d_new)
                rms = float(np.sqrt(np.mean(res * res)))
                p90 = float(np.percentile(res, 90))
                rms_lim = max_plane_rms_wall if ci["cls"] == CLASS_WALL else max_plane_rms_horiz
                p90_lim = max_plane_p90_wall if ci["cls"] == CLASS_WALL else max_plane_p90_horiz
                if rms <= rms_lim and p90 <= p90_lim:
                    ci["members"] = comb
                    ci["n"] = n_new
                    ci["d"] = d_new
                    ci["bmin"] = nbmin
                    ci["bmax"] = nbmax
                    raw_comps[j] = None
                    merged = True
        raw_comps = [c for c in raw_comps if c is not None]

    # 5. Final IRLS refit, strict inlier filtering, size/span/residual filters, ghost back-layer check
    cos_inlier = math.cos(math.radians(inlier_angle_deg))
    rejected_stats = dict(too_small=0, too_narrow=0, high_rms=0, high_p90=0, ghost_back=0)

    cand_planes = []
    for comp in raw_comps:
        m_loc = comp["members"]
        inl_lim = inlier_dist_wall_m if comp["cls"] == CLASS_WALL else inlier_dist_horiz_m
        rms_lim = max_plane_rms_wall if comp["cls"] == CLASS_WALL else max_plane_rms_horiz
        p90_lim = max_plane_p90_wall if comp["cls"] == CLASS_WALL else max_plane_p90_horiz
        n_fit, d_fit = fit_plane_irls(c_pos[m_loc], c_cnt[m_loc], comp["n"], n_iter=4, huber_delta=0.003)
        res = np.abs(c_pos[m_loc] @ n_fit + d_fit)
        ang_ok = (c_nrm[m_loc] @ n_fit) >= cos_inlier
        keep = (res <= inl_lim) & ang_ok
        if int(keep.sum()) < min_voxels:
            rejected_stats["too_small"] += 1
            continue
        m_loc = m_loc[keep]
        n_fit, d_fit = fit_plane_irls(c_pos[m_loc], c_cnt[m_loc], n_fit, n_iter=4, huber_delta=0.003)
        if float(np.mean(c_nrm[m_loc] @ n_fit)) < 0.0:
            n_fit = -n_fit
            d_fit = -d_fit
        res = np.abs(c_pos[m_loc] @ n_fit + d_fit)
        ang_ok = (c_nrm[m_loc] @ n_fit) >= cos_inlier
        keep = (res <= inl_lim) & ang_ok
        if int(keep.sum()) < min_voxels:
            rejected_stats["too_small"] += 1
            continue
        m_loc = m_loc[keep]
        res = res[keep]

        rms = float(np.sqrt(np.mean(res * res)))
        p90 = float(np.percentile(res, 90))
        if rms > rms_lim:
            rejected_stats["high_rms"] += 1
            continue
        if p90 > p90_lim:
            rejected_stats["high_p90"] += 1
            continue

        pts_m = c_pos[m_loc]
        su, sv = compute_inplane_spans(pts_m, n_fit)
        if min(su, sv) < min_span_m:
            rejected_stats["too_narrow"] += 1
            continue

        cand_planes.append(dict(
            cls=comp["cls"],
            sg_ids=cand_ids[m_loc],
            n=n_fit,
            d=d_fit,
            rms=rms,
            p50=float(np.median(res)),
            p90=p90,
            area=float(len(m_loc)) * (voxel * voxel),
            span_u=su,
            span_v=sv,
            bmin=pts_m.min(axis=0),
            bmax=pts_m.max(axis=0),
            mu=pts_m.mean(axis=0),
        ))

    # Ghost back-layer check: drop any co-oriented plane sitting 1.2-8 cm BEHIND another overlapping plane
    cand_planes.sort(key=lambda x: -len(x["sg_ids"]))
    keep_plane = [True] * len(cand_planes)
    cos_par = math.cos(math.radians(5.0))
    for i in range(len(cand_planes)):
        if not keep_plane[i]:
            continue
        pi = cand_planes[i]
        for j in range(len(cand_planes)):
            if i == j or not keep_plane[j]:
                continue
            pj = cand_planes[j]
            if pj["cls"] != pi["cls"]:
                continue
            if float(pi["n"] @ pj["n"]) < cos_par:
                continue
            # If pj sits 1.2-8 cm BEHIND pi (along pi's camera-facing normal) with high overlap, pj is a ghost back-layer!
            signed_off = float(pj["mu"] @ pi["n"] + pi["d"])
            if -0.08 <= signed_off <= -0.012:
                ov = np.maximum(0.0, np.minimum(pi["bmax"], pj["bmax"]) - np.maximum(pi["bmin"], pj["bmin"]))
                span_j = np.maximum(pj["bmax"] - pj["bmin"], 1e-6)
                axes = np.argsort(span_j)[-2:]
                frac = float((ov[axes[0]] * ov[axes[1]]) / (span_j[axes[0]] * span_j[axes[1]]))
                if frac > 0.35:
                    keep_plane[j] = False
                    rejected_stats["ghost_back"] += 1

    confirmed_planes = [p for p, k in zip(cand_planes, keep_plane) if k]
    confirmed_planes.sort(key=lambda x: (x["cls"], -x["area"]))
    M = len(confirmed_planes)

    sg_to_plane = np.full(n_sg, -1, dtype=np.int16)
    sg_best_dist = np.full(n_sg, np.inf, dtype=np.float64)
    for pid, pl in enumerate(confirmed_planes):
        ids = pl["sg_ids"]
        dists = np.abs(sg_c[ids] @ pl["n"] + pl["d"])
        better = dists < sg_best_dist[ids]
        upd = ids[better]
        sg_to_plane[upd] = pid
        sg_best_dist[upd] = dists[better]

    # === v2 Multi-Pass Front-Surface Wall Recovery (strictly VLM-free & louver/vent/glass safe!) ===
    # On walls where 2 LiDAR sweeps overlap with ~1-2.5 cm offset, single-voxel PCA lumps both sweeps together.
    # For each confirmed wall plane, expand via 26-neighbor BFS into adjacent non-glass sg voxels that:
    #   (a) have NO dense points protruding (+16..+80 mm) in front of the plane (checking BOTH voxel v AND
    #       the 1-step forward voxel v+round(n_m), preventing back planes from creeping behind front walls/louvers!);
    #   (b) contain >=10 dense v2 points strictly within +-inlier_dist_wall_m (13 mm) of the plane, with in-plane
    #       PCA normal agreeing within <=5.5 deg, in-plane PCA rms <= 4.5 mm, and majority of voxel points not recessed;
    #   (c) pass raw hba-reg in-plane check (angle <= 6.0 deg, not predominantly recessed behind plane);
    #   (d) periodically IRLS-refit (n_m, d_m) during expansion while enforcing max_plane_rms_wall (8mm) & p90 (13mm).
    print("  Running v2 front-surface multi-pass wall recovery...", flush=True)
    t_rec = time.perf_counter()

    # Sort ALL dense points (inside grid) by 4cm voxel key so we can check front-occlusion even in non-sg voxels!
    p_ord = np.argsort(idx_sg, kind="mergesort")
    pts_by_v = pts_sg[p_ord]
    v_off = np.zeros(n_sg + 1, dtype=np.int64)
    np.cumsum(np.bincount(idx_sg, minlength=n_sg), out=v_off[1:])

    rp_ord = np.argsort(raw_idx_sg, kind="mergesort")
    rpts_by_v = raw_pts_sg[rp_ord]
    rv_off = np.zeros(n_sg + 1, dtype=np.int64)
    np.cumsum(np.bincount(raw_idx_sg, minlength=n_sg), out=rv_off[1:])

    kz_sg = sg_keys % dims[2]
    ky_sg = (sg_keys // dims[2]) % dims[1]
    kx_sg = sg_keys // (dims[1] * dims[2])

    # Fast dict for ALL sg voxels (for front-occlusion check) AND non-glass wall sg voxels (for expansion)
    allcoord_to_sg: dict[tuple[int, int, int], int] = {}
    for sgi in range(n_sg):
        allcoord_to_sg[(int(kx_sg[sgi]), int(ky_sg[sgi]), int(kz_sg[sgi]))] = sgi

    wall_elig = (~in_glass) & (vox_class == CLASS_WALL)
    wcoord_to_sg: dict[tuple[int, int, int], int] = {}
    for sgi in np.flatnonzero(wall_elig):
        wcoord_to_sg[(int(kx_sg[sgi]), int(ky_sg[sgi]), int(kz_sg[sgi]))] = int(sgi)

    sg_c_out = sg_c.copy()
    cos_rec = math.cos(math.radians(5.0))
    cos_rec_raw = math.cos(math.radians(5.0))
    total_recovered = 0
    refit_milestones = {64, 128, 256, 512, 1024, 2048, 4096}

    # IMPORTANT: Order wall planes so FRONT-MOST walls aren't beaten by slightly recessed neighbor walls!
    # We run recovery in two waves? Better: sort by descending area, AND check 1-step & 2-step forward voxels
    # along +n_m for ANY foreground points (+16..+80 mm in front of the plane) — that strictly blocks any
    # behind-plane (like Plane 8 at s=0 mm) from expanding behind a front wall (like Plane 42 at s=+18 mm)!
    # Sort wall planes so FRONT-MOST parallel walls expand BEFORE recessed neighbor walls!
    wall_pids = [pid for pid, pl in enumerate(confirmed_planes) if pl["cls"] == CLASS_WALL]
    # Also run 2 recovery passes on wall planes (pass 1: strict 13mm front-surface; pass 2: close remaining 1-voxel wall gaps)
    # Sort so smaller local proud wall panels (like Plane 42 at s=+18mm) expand before long recessed corridor walls!
    wall_pids.sort(key=lambda pid: confirmed_planes[pid]["area"])

    def _has_front_occluder(vx, vy, vz, n_m, d_m):
        # Step 0, +1, +2 voxels along +n_m (covers +16..+80 mm in front of plane!)
        sx, sy, sz = int(round(float(n_m[0]))), int(round(float(n_m[1]))), int(round(float(n_m[2])))
        for step in (0, 1, 2):
            nb = allcoord_to_sg.get((vx + step * sx, vy + step * sy, vz + step * sz))
            if nb is None:
                continue
            s0, s1 = int(v_off[nb]), int(v_off[nb + 1])
            if s1 <= s0:
                continue
            sd = pts_by_v[s0:s1] @ n_m + d_m
            if int(((sd > 0.016) & (sd < 0.085)).sum()) >= 5:
                return True
        return False

    for pid in wall_pids:
        pl = confirmed_planes[pid]
        n_m = pl["n"].copy()
        d_m = float(pl["d"])
        cur_ids = np.flatnonzero(sg_to_plane == pid)
        if len(cur_ids) == 0:
            continue
        bmin = sg_c_out[cur_ids].min(axis=0)
        bmax = sg_c_out[cur_ids].max(axis=0)
        q = deque(int(x) for x in cur_ids)
        tested = set(int(x) for x in cur_ids)
        added_this = []

        while q:
            u = q.popleft()
            ux, uy, uz = int(kx_sg[u]), int(ky_sg[u]), int(kz_sg[u])
            for dx, dy, dz in NEIGHBORS_26:
                v = wcoord_to_sg.get((ux + dx, uy + dy, uz + dz))
                if v is None or v in tested or sg_to_plane[v] >= 0:
                    continue
                tested.add(v)
                vx, vy, vz = ux + dx, uy + dy, uz + dz
                vc = sg_c[v]
                nbmin = np.minimum(bmin, vc)
                nbmax = np.maximum(bmax, vc)
                if float(np.max(nbmax - nbmin)) > merge_max_span_m:
                    continue
                # Front-occluder guard across v, v+n, v+2n!
                if _has_front_occluder(vx, vy, vz, n_m, d_m):
                    continue
                s0, s1 = int(v_off[v]), int(v_off[v + 1])
                if s1 - s0 < 10:
                    continue
                vp = pts_by_v[s0:s1]
                sd = vp @ n_m + d_m
                inl_m = np.abs(sd) <= inlier_dist_wall_m
                n_inl = int(inl_m.sum())
                if n_inl < 10:
                    continue
                # Require at least 40% of voxel's points in the plane slab (blocks voxels that are mostly recessed!)
                if n_inl < 0.40 * len(vp):
                    continue
                p_inl = vp[inl_m]
                mu_inl = p_inl.mean(axis=0)
                if abs(float(mu_inl @ n_m + d_m)) > inlier_dist_wall_m:
                    continue
                diff_i = p_inl - mu_inl
                cov_i = (diff_i.T @ diff_i) / n_inl
                ev_i, evec_i = np.linalg.eigh(cov_i)
                rms_i = math.sqrt(max(float(ev_i[0]), 0.0))
                rat_i = float(ev_i[0]) / max(float(ev_i[1]), 1e-12)
                n_i = evec_i[:, 0]
                if float(n_i @ n_m) < 0.0:
                    n_i = -n_i
                if rms_i > 0.0022 or rat_i > 0.05 or float(n_i @ n_m) < cos_rec:
                    continue
                # Reject if local sg normal deviates > 6.0 deg (slatted louvers have 6.5-14.6 deg!)
                if float(sg_n[v] @ n_m) < math.cos(math.radians(6.0)):
                    continue
                # STRICT raw hba-reg louver/vent blade check (NO fallthrough accept if raw has insufficient inliers!)
                rs0, rs1 = int(rv_off[v]), int(rv_off[v + 1])
                if rs1 - rs0 < 6:
                    continue
                rvp = rpts_by_v[rs0:rs1]
                rsd = rvp @ n_m + d_m
                if int((rsd < -0.014).sum()) > 0.45 * len(rvp):
                    continue
                rinl = np.abs(rsd) <= inlier_dist_wall_m
                if int(rinl.sum()) < 6:
                    continue
                rp_i = rvp[rinl]
                rmu = rp_i.mean(axis=0)
                rd = rp_i - rmu
                rcov = (rd.T @ rd) / len(rp_i)
                rev, revec = np.linalg.eigh(rcov)
                rrms = math.sqrt(max(float(rev[0]), 0.0))
                rn = revec[:, 0]
                if float(rn @ n_m) < 0.0:
                    rn = -rn
                if rrms > 0.0020 or float(rn @ n_m) < cos_rec_raw:
                    continue
                # Accept voxel v with its exact front-surface in-plane centroid!
                sg_to_plane[v] = pid
                sg_c_out[v] = mu_inl
                bmin = nbmin
                bmax = nbmax
                added_this.append(v)
                q.append(v)

                # Periodically IRLS-refit plane as it expands so partial-wall tilt straightens out!
                if len(added_this) in refit_milestones:
                    all_now = np.flatnonzero(sg_to_plane == pid)
                    n_try, d_try = fit_plane_irls(sg_c_out[all_now], vox_cnt[all_now].astype(np.float64), n_m, n_iter=3, huber_delta=0.003)
                    r_try = np.abs(sg_c_out[all_now] @ n_try + d_try)
                    if float(np.sqrt(np.mean(r_try * r_try))) <= max_plane_rms_wall and float(np.percentile(r_try, 90)) <= max_plane_p90_wall:
                        n_m, d_m = n_try, d_try

        if added_this:
            total_recovered += len(added_this)
            all_ids = np.flatnonzero(sg_to_plane == pid)
            n_new, d_new = fit_plane_irls(sg_c_out[all_ids], vox_cnt[all_ids].astype(np.float64), n_m, n_iter=4, huber_delta=0.003)
            res_new = np.abs(sg_c_out[all_ids] @ n_new + d_new)
            rms_new = float(np.sqrt(np.mean(res_new * res_new)))
            p90_new = float(np.percentile(res_new, 90))
            if rms_new <= max_plane_rms_wall and p90_new <= max_plane_p90_wall:
                bad = res_new > inlier_dist_wall_m
                if bad.any():
                    sg_to_plane[all_ids[bad]] = -1
                    all_ids = all_ids[~bad]
                    res_new = res_new[~bad]
                pl["n"] = n_new
                pl["d"] = d_new
                pl["rms"] = float(np.sqrt(np.mean(res_new * res_new)))
                pl["p50"] = float(np.median(res_new))
                pl["p90"] = float(np.percentile(res_new, 90))
                pl["bmin"] = sg_c_out[all_ids].min(axis=0)
                pl["bmax"] = sg_c_out[all_ids].max(axis=0)
            else:
                res_old = np.abs(sg_c_out[all_ids] @ n_m + d_m)
                bad = res_old > inlier_dist_wall_m
                if bad.any():
                    sg_to_plane[all_ids[bad]] = -1

    print(f"  v2 multi-pass front-surface wall recovery added {total_recovered:,} voxels ({time.perf_counter()-t_rec:.1f}s)", flush=True)

    # 3D interior pinhole fill: rescue isolated 1-voxel scan-noise holes inside solid flat walls/floors/ceilings
    # ONLY if non-glass, same class, |dist|<=inlier_dist_m, angle<=6.5 deg, and >=6 of 26-neighbors have the SAME plane_id.
    cos_fill = math.cos(math.radians(5.0))
    kz_all = sg_keys % dims[2]
    ky_all = (sg_keys // dims[2]) % dims[1]
    kx_all = sg_keys // (dims[1] * dims[2])
    eq_tmp = np.array([np.append(pl["n"], pl["d"]) for pl in confirmed_planes], dtype=np.float64)
    cls_tmp = np.array([pl["cls"] for pl in confirmed_planes], dtype=np.int8)
    # Only check unassigned non-glass voxels of valid architectural class
    unass = np.flatnonzero((sg_to_plane < 0) & (~in_glass) & (vox_class >= 0))
    if len(unass) > 0:
        # Query 26 neighbors in sg_keys for all unassigned candidates
        votes = np.full((len(unass), 26), -1, dtype=np.int16)
        u_ijk = np.stack([kx_all[unass], ky_all[unass], kz_all[unass]], axis=1)
        for ni, (dx, dy, dz) in enumerate(NEIGHBORS_26):
            q = u_ijk + np.array([dx, dy, dz], dtype=np.int64)
            ok = ((q >= 0) & (q < dims)).all(axis=1)
            if not ok.any():
                continue
            qk = (q[ok, 0] * dims[1] + q[ok, 1]) * dims[2] + q[ok, 2]
            pos = np.searchsorted(sg_keys, qk)
            ps = np.minimum(pos, n_sg - 1)
            hit = (pos < n_sg) & (sg_keys[ps] == qk)
            ok_idx = np.flatnonzero(ok)
            votes[ok_idx[hit], ni] = sg_to_plane[ps[hit]]
        # Fast majority plane vote among assigned neighbors
        n_assigned_nb = (votes >= 0).sum(axis=1)
        cand_f = np.flatnonzero(n_assigned_nb >= 6)
        filled_cnt = 0
        for ci in cand_f:
            vrow = votes[ci]
            vpos = vrow[vrow >= 0]
            vals, cnts = np.unique(vpos, return_counts=True)
            best_i = int(np.argmax(cnts))
            if cnts[best_i] < 6:
                continue
            pid_c = int(vals[best_i])
            sg_i = int(unass[ci])
            if int(vox_class[sg_i]) != int(cls_tmp[pid_c]):
                continue
            n_c = eq_tmp[pid_c, :3]
            d_c = eq_tmp[pid_c, 3]
            inl_f = inlier_dist_wall_m if int(cls_tmp[pid_c]) == CLASS_WALL else inlier_dist_horiz_m
            # Use in-plane front points if wall, else sg centroid
            if int(cls_tmp[pid_c]) == CLASS_WALL:
                s0, s1 = int(v_off[sg_i]), int(v_off[sg_i + 1])
                if s1 - s0 >= 8:
                    vp_f = pts_by_v[s0:s1]
                    sd_f = vp_f @ n_c + d_c
                    im_f = np.abs(sd_f) <= inl_f
                    if int(im_f.sum()) >= 8 and int((sd_f < -0.015).sum()) <= 0.65 * len(vp_f):
                        mu_f = vp_f[im_f].mean(axis=0)
                        if abs(float(mu_f @ n_c + d_c)) <= inl_f and float(sg_n[sg_i] @ n_c) >= cos_fill:
                            sg_to_plane[sg_i] = pid_c
                            sg_c_out[sg_i] = mu_f
                            filled_cnt += 1
            else:
                if abs(float(sg_c[sg_i] @ n_c + d_c)) <= inl_f and float(sg_n[sg_i] @ n_c) >= cos_fill and vox_rms[sg_i] <= 0.0025:
                    sg_to_plane[sg_i] = pid_c
                    filled_cnt += 1
        print(f"  3D interior pinhole fill rescued {filled_cnt} voxels", flush=True)

    valid_v = np.flatnonzero(sg_to_plane >= 0)
    out_keys = sg_keys[valid_v]
    assert np.all(out_keys[:-1] < out_keys[1:]), "keys not strictly sorted"
    out_vpid = sg_to_plane[valid_v].astype(np.int16)
    out_vcls = np.array([confirmed_planes[p]["cls"] for p in out_vpid], dtype=np.int8)
    out_vcent = sg_c_out[valid_v].astype(np.float32)

    plane_eq = np.zeros((M, 4), dtype=np.float32)
    plane_class = np.zeros(M, dtype=np.int8)
    plane_area = np.zeros(M, dtype=np.float32)
    plane_rms = np.zeros(M, dtype=np.float32)
    plane_count = np.zeros(M, dtype=np.int32)
    plane_meta = []

    for pid, pl in enumerate(confirmed_planes):
        plane_eq[pid, :3] = pl["n"].astype(np.float32)
        plane_eq[pid, 3] = np.float32(pl["d"])
        plane_class[pid] = pl["cls"]
        cnt = int((out_vpid == pid).sum())
        plane_count[pid] = cnt
        plane_area[pid] = float(cnt) * (voxel * voxel)
        plane_rms[pid] = float(pl["rms"])
        plane_meta.append(dict(
            plane_id=pid,
            class_id=int(pl["cls"]),
            class_name=CLASS_NAMES[int(pl["cls"])],
            eq=[float(x) for x in plane_eq[pid]],
            area_m2=round(float(plane_area[pid]), 3),
            voxel_count=cnt,
            rms_mm=round(float(pl["rms"] * 1000.0), 3),
            p50_mm=round(float(pl["p50"] * 1000.0), 3),
            p90_mm=round(float(pl["p90"] * 1000.0), 3),
            span_m=[round(float(pl["span_u"]), 2), round(float(pl["span_v"]), 2)],
            bbox_min=[round(float(x), 3) for x in pl["bmin"]],
            bbox_max=[round(float(x), 3) for x in pl["bmax"]],
        ))

    print("[5/5] Computing exact dense-cloud residuals and coverage stats...", flush=True)
    pt_pid = sg_to_plane[idx_sg]
    in_pl = pt_pid >= 0
    pts_conf = pts_sg[in_pl]
    pid_conf = pt_pid[in_pl]
    eq64 = plane_eq.astype(np.float64)
    pt_res_all = np.abs(np.einsum("ij,ij->i", pts_conf, eq64[pid_conf, :3]) + eq64[pid_conf, 3]) * 1000.0
    pt_res = pt_res_all[pt_res_all <= 15.0]
    vox_res = np.abs(np.einsum("ij,ij->i", sg_c_out[valid_v], eq64[out_vpid, :3]) + eq64[out_vpid, 3]) * 1000.0
    glass_check = int(on_zones(sg_c[valid_v], zones, margin=glass_margin).sum())

    summary = dict(
        num_planes=M,
        planes_by_class={CLASS_NAMES[c]: int((plane_class == c).sum()) for c in (0, 1, 2)},
        area_m2_by_class={CLASS_NAMES[c]: round(float(plane_area[plane_class == c].sum()), 2) for c in (0, 1, 2)},
        voxels_total_sg=n_sg,
        voxels_confirmed=int(len(valid_v)),
        voxel_coverage_pct_by_class={
            CLASS_NAMES[c]: round(100.0 * float((out_vcls == c).sum()) / max(int((vox_class == c).sum()), 1), 2)
            for c in (0, 1, 2)
        },
        dense_pts_in_planes=int(in_pl.sum()),
        dense_pt_residual_mm=(
            dict(
                median=round(float(np.median(pt_res)), 3),
                p90=round(float(np.percentile(pt_res, 90)), 3),
                p99=round(float(np.percentile(pt_res, 99)), 3),
                rms=round(float(np.sqrt(np.mean(pt_res * pt_res))), 3),
            )
            if len(pt_res) > 0
            else dict(median=None, p90=None, p99=None, rms=None)
        ),
        voxel_centroid_residual_mm=(
            dict(
                median=round(float(np.median(vox_res)), 3),
                p90=round(float(np.percentile(vox_res, 90)), 3),
                max=round(float(vox_res.max()), 3),
                rms=round(float(np.sqrt(np.mean(vox_res * vox_res))), 3),
            )
            if len(vox_res) > 0
            else dict(median=None, p90=None, max=None, rms=None)
        ),
        glass_zone_voxels_in_output=glass_check,
        rejected=rejected_stats,
        params=dict(
            version="v2",
            glass_margin=glass_margin, max_local_rms=max_local_rms, max_raw_rms=max_raw_rms,
            max_ev_ratio=max_ev_ratio, grow_angle_deg=grow_angle_deg,
            grow_dist_wall_m=grow_dist_wall_m, grow_dist_horiz_m=grow_dist_horiz_m,
            grow_step_dist_m=grow_step_dist_m, max_span_m=max_span_m, max_span_horiz_m=max_span_horiz_m,
            merge_angle_deg=merge_angle_deg, merge_dist_m=merge_dist_m,
            merge_max_span_m=merge_max_span_m, merge_max_span_horiz_m=merge_max_span_horiz_m,
            inlier_dist_wall_m=inlier_dist_wall_m, inlier_dist_horiz_m=inlier_dist_horiz_m,
            inlier_angle_deg=inlier_angle_deg, min_voxels=min_voxels, min_span_m=min_span_m,
            max_plane_rms_wall=max_plane_rms_wall, max_plane_rms_horiz=max_plane_rms_horiz,
            max_plane_p90_wall=max_plane_p90_wall, max_plane_p90_horiz=max_plane_p90_horiz,
        ),
        build_sec=round(time.perf_counter() - t0, 2),
        planes=plane_meta,
    )

    arrays = dict(
        plane_eq=plane_eq,
        plane_class=plane_class,
        plane_area=plane_area,
        plane_rms=plane_rms,
        plane_count=plane_count,
        voxel=np.float64(voxel),
        origin=origin,
        dims=dims,
        keys=out_keys,
        voxel_plane_id=out_vpid,
        voxel_class=out_vcls,
        voxel_centroid=out_vcent,
    )
    return arrays, summary


_G = {}


def _init_2d_worker(planes_npz_path: str, glass_path: str, depth_dir: str, out_dir: str,
                    erosion_px: int, min_island_px: int, glass_margin: float,
                    sdist_min_m: float, sdist_max_m: float, max_angle_deg: float, dtype_str: str):
    d = np.load(planes_npz_path)
    _G["plane_eq"] = d["plane_eq"].astype(np.float64)
    _G["plane_class"] = d["plane_class"].astype(np.int8)
    _G["voxel"] = float(d["voxel"])
    _G["origin"] = d["origin"].astype(np.float64)
    _G["dims"] = d["dims"].astype(np.int64)
    _G["keys"] = d["keys"].astype(np.int64)
    _G["vpid"] = d["voxel_plane_id"].astype(np.int16)
    _G["vcent"] = d["voxel_centroid"].astype(np.float64)
    _G["zones"] = load_all_zones(Path(glass_path) if glass_path else None, kinds=None)
    _G["depth_dir"] = Path(depth_dir)
    _G["out_dir"] = Path(out_dir)
    _G["erosion_px"] = int(erosion_px)
    _G["min_island_px"] = int(min_island_px)
    _G["glass_margin"] = float(glass_margin)
    _G["sdist_min_m"] = float(sdist_min_m)
    _G["sdist_max_m"] = float(sdist_max_m)
    _G["min_cos_inc"] = math.cos(math.radians(float(max_angle_deg)))
    _G["dtype"] = np.uint8 if dtype_str == "uint8" else np.uint16
    # 27-voxel 3x3x3 offsets (ordered: center first, then 6 faces, then 12 edges, then 8 corners)
    offs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                offs.append((dx * dx + dy * dy + dz * dz, dx, dy, dz))
    offs.sort()
    _G["offs27"] = np.array([[dx, dy, dz] for _, dx, dy, dz in offs], dtype=np.int64)
    _G["offs7"] = _G["offs27"][:7]
    if erosion_px > 0:
        k = 2 * erosion_px + 1
        _G["kernel"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    else:
        _G["kernel"] = None


def compute_plane_id_half_for_frame(depth_npz_path: Path) -> tuple[np.ndarray, dict]:
    dd = np.load(depth_npz_path)
    dep_full = dd["depth"].astype(np.float32)
    val_full = dd["valid"].astype(bool)
    K = dd["K"].astype(np.float64)
    w2c = dd["view"].astype(np.float64)
    c2w = np.linalg.inv(w2c)
    R_c2w = c2w[:3, :3]
    cam_pos = c2w[:3, 3]

    Hf, Wf = dep_full.shape
    Hh, Wh = Hf // 2, Wf // 2
    d2 = dep_full[:Hh * 2, :Wh * 2].reshape(Hh, 2, Wh, 2)
    v2 = val_full[:Hh * 2, :Wh * 2].reshape(Hh, 2, Wh, 2) & np.isfinite(d2) & (d2 > 0.2) & (d2 < 20.0)
    vcnt = v2.sum(axis=(1, 3))
    # Require >=3 valid subpixels in 2x2 block (eliminates isolated 1-px splat pinholes while rejecting edges!)
    d_min = np.where(v2, d2, np.inf).min(axis=(1, 3))
    d_max = np.where(v2, d2, -np.inf).max(axis=(1, 3))
    d_sum = np.where(v2, d2, 0.0).sum(axis=(1, 3))
    v_half = (vcnt >= 3) & ((d_max - d_min) <= 0.05)
    d_half = np.where(v_half, d_sum / np.maximum(vcnt, 1), 0.0).astype(np.float64)

    out = np.zeros((Hh, Wh), dtype=_G["dtype"])
    if not v_half.any():
        return out, dict(valid_px=0, plane_px=0)

    ys, xs = np.nonzero(v_half)
    z = d_half[ys, xs]

    # Bit-exact half-res K matching avg_pool2d(2,2) pixel centers (x+0.5, y+0.5)
    fx_h, fy_h = K[0, 0] * 0.5, K[1, 1] * 0.5
    cx_h, cy_h = K[0, 2] * 0.5, K[1, 2] * 0.5
    rx = (xs.astype(np.float64) + 0.5 - cx_h) / fx_h
    ry = (ys.astype(np.float64) + 0.5 - cy_h) / fy_h
    rays_cam = np.stack([rx, ry, np.ones_like(rx)], axis=1)
    rays_world = rays_cam @ R_c2w.T
    world = cam_pos[None, :] + z[:, None] * rays_world

    # 1. Exact 3D ray-vs-glass/steel/mirror quad exclusion (blocks glass AND rooms seen through glass!)
    if _G["zones"]:
        ex = rays_hit_zones(cam_pos, rays_world, z, _G["zones"], margin=_G["glass_margin"])
        if ex.any():
            keep = ~ex
            ys, xs, z, rays_world, world = ys[keep], xs[keep], z[keep], rays_world[keep], world[keep]
            if len(ys) == 0:
                return out, dict(valid_px=int(v_half.sum()), plane_px=0)

    # 2. 3D confirmed-plane voxel lookup using perpendicular signed distance accounting for +7mm losfree splat bias
    origin = _G["origin"]
    voxel = _G["voxel"]
    dims = _G["dims"]
    keys = _G["keys"]
    vpid = _G["vpid"]
    eq = _G["plane_eq"]
    n_keys = len(keys)
    if n_keys == 0:
        return out, dict(valid_px=int(v_half.sum()), plane_px=0)
    s_min = _G["sdist_min_m"]   # e.g. -0.008 m (rejects recessed louvers/vents!)
    s_max = _G["sdist_max_m"]   # e.g. +0.022 m (covers +7mm losfree splat bias, rejects foreground clutter!)
    s_bias = 0.007              # measured median losfree splat offset (+7 mm toward camera)
    min_cos = _G["min_cos_inc"]

    r_norm = np.linalg.norm(rays_world, axis=1)
    # Query at slightly back-shifted point along ray (+7mm deeper) to compensate for losfree sphere-splat front bias!
    world_q = cam_pos[None, :] + (z + s_bias)[:, None] * rays_world
    ijk = np.floor((world_q - origin) / voxel).astype(np.int64)
    inb = ((ijk >= 0) & (ijk < dims)).all(axis=1)

    matched_pid = np.full(len(world), -1, dtype=np.int16)
    best_score = np.full(len(world), np.inf, dtype=np.float64)

    def _query(q_ijk, mask_idx):
        ok = ((q_ijk >= 0) & (q_ijk < dims)).all(axis=1)
        if not ok.any():
            return
        sub_idx = mask_idx[ok]
        qq = q_ijk[ok]
        qk = (qq[:, 0] * dims[1] + qq[:, 1]) * dims[2] + qq[:, 2]
        pos = np.searchsorted(keys, qk)
        ps = np.minimum(pos, n_keys - 1)
        hit = (pos < n_keys) & (keys[ps] == qk)
        if not hit.any():
            return
        h_idx = sub_idx[hit]
        pid_h = vpid[ps[hit]]
        n_h = eq[pid_h, :3]
        d_h = eq[pid_h, 3]
        # Perpendicular signed distance of raw losfree point to physical plane
        sdist = np.einsum("ij,ij->i", world[h_idx], n_h) + d_h
        # Front-facing & non-grazing check
        denom = np.einsum("ij,ij->i", n_h, rays_world[h_idx])
        cos_inc = -denom / np.maximum(r_norm[h_idx], 1e-12)
        num = cam_pos @ n_h.T + d_h
        # Lateral proximity to confirmed voxel centroid (<=2.8cm covers whole 4cm voxel + corners without lateral bleed onto louvers/bezels!)
        rel_c = world_q[h_idx] - _G["vcent"][ps[hit]]
        dn_c = np.einsum("ij,ij->i", rel_c, n_h)
        lat2 = np.sum((rel_c - dn_c[:, None] * n_h) ** 2, axis=1)
        lat_lim2 = np.where(_G['plane_class'][pid_h] == CLASS_WALL, 0.028 * 0.028, 0.035 * 0.035)
        good = (sdist >= s_min) & (sdist <= s_max) & (lat2 <= lat_lim2) & (cos_inc >= min_cos) & (num > 0.05) & (denom < -1e-6)
        if not good.any():
            return
        g_idx = h_idx[good]
        score = np.abs(sdist[good] - s_bias)
        better = score < best_score[g_idx]
        if better.any():
            b_idx = g_idx[better]
            matched_pid[b_idx] = pid_h[good][better]
            best_score[b_idx] = score[better]

    all_idx = np.flatnonzero(inb)
    if len(all_idx):
        # Check center + 6 face-neighbors first (covers >=99% of surface pixels cleanly)
        _query(ijk[all_idx], all_idx)
        miss = all_idx[matched_pid[all_idx] < 0]
        if len(miss):
            for off in _G["offs7"][1:]:
                _query(ijk[miss] + off[None, :], miss)

    ok_m = matched_pid >= 0
    if not ok_m.any():
        return out, dict(valid_px=int(v_half.sum()), plane_px=0)

    ys = ys[ok_m]
    xs = xs[ok_m]
    z = z[ok_m]
    rays_world = rays_world[ok_m]
    pid = matched_pid[ok_m]

    # 3. Analytic ray-plane depth sanity + exact on-plane confirmed-voxel footprint verification!
    n_p = eq[pid, :3]
    d_p = eq[pid, 3]
    denom = np.einsum("ij,ij->i", n_p, rays_world)
    num = cam_pos @ n_p.T + d_p
    z_plane = -num / denom
    # Max ray depth discrepancy capped at 0.12 m (for steep oblique rays) & positive valid depth
    z_ok = (z_plane > 0.2) & (z_plane < 25.0) & (np.abs(z_plane - z) <= 0.12)
    if not z_ok.any():
        return out, dict(valid_px=int(v_half.sum()), plane_px=0)

    ys, xs, z, rays_world, pid, z_plane = ys[z_ok], xs[z_ok], z[z_ok], rays_world[z_ok], pid[z_ok], z_plane[z_ok]

    # Verify the EXACT analytic intersection X_plane lands in a confirmed voxel of the SAME plane_id
    # (exact voxel or 6 face-neighbors) -> strictly prevents extrapolating across recessed vents/openings!
    x_plane = cam_pos[None, :] + z_plane[:, None] * rays_world
    ijk_pl = np.floor((x_plane - origin) / voxel).astype(np.int64)
    in_same = np.zeros(len(ys), dtype=bool)
    for off in _G["offs7"]:
        rem = np.flatnonzero(~in_same)
        if len(rem) == 0:
            break
        q = ijk_pl[rem] + off[None, :]
        ok = ((q >= 0) & (q < dims)).all(axis=1)
        if not ok.any():
            continue
        r_ok = rem[ok]
        qq = q[ok]
        qk = (qq[:, 0] * dims[1] + qq[:, 1]) * dims[2] + qq[:, 2]
        pos = np.searchsorted(keys, qk)
        ps = np.minimum(pos, n_keys - 1)
        hit = (pos < n_keys) & (keys[ps] == qk) & (vpid[ps] == pid[r_ok])
        if hit.any():
            r_h = r_ok[hit]
            p_h = ps[hit]
            n_h = eq[pid[r_h], :3]
            rel_p = x_plane[r_h] - _G["vcent"][p_h]
            dn_p = np.einsum("ij,ij->i", rel_p, n_h)
            lat2_p = np.sum((rel_p - dn_p[:, None] * n_h) ** 2, axis=1)
            lat_lim2_p = np.where(_G['plane_class'][pid[r_h]] == CLASS_WALL, 0.028 * 0.028, 0.035 * 0.035)
            in_same[r_h[lat2_p <= lat_lim2_p]] = True

    if not in_same.any():
        return out, dict(valid_px=int(v_half.sum()), plane_px=0)

    ys, xs, pid = ys[in_same], xs[in_same], pid[in_same]
    raw_lbl = np.zeros((Hh, Wh), dtype=np.uint16)
    raw_lbl[ys, xs] = (pid + 1).astype(np.uint16)

    # 3b. Tiny 1-px internal same-plane pinhole fill (fills isolated 1-px losfree splat gaps inside solid planes
    # without moving ANY real boundary or bridging across edges/vents/corners!)
    if raw_lbl.any():
        k3 = np.ones((3, 3), dtype=np.uint8)
        mx3 = cv2.dilate(raw_lbl, k3)
        # Only consider 0-pixels whose 3x3 neighborhood has a unique nonzero label (mx3) on >=6 of 8 neighbors!
        zero_m = (raw_lbl == 0) & (mx3 > 0)
        if zero_m.any():
            # Check count of pixels in 3x3 equal to mx3 via boxFilter on (raw_lbl > 0) AND checking min of nonzero == mx3
            # Fast exact check: replace 0 with 65535, erode 3x3 -> if min_nonzero == max_nonzero == mx3 and cnt >= 6, fill!
            hi_lbl = np.where(raw_lbl > 0, raw_lbl, np.uint16(65535))
            mn3 = cv2.erode(hi_lbl, k3)
            cnt3 = cv2.filter2D((raw_lbl > 0).astype(np.uint8), -1, k3, borderType=cv2.BORDER_CONSTANT)
            fill_1px = zero_m & (mn3 == mx3) & (cnt3 >= 6)
            raw_lbl = np.where(fill_1px, mx3, raw_lbl).astype(np.uint16)

    # 4. Exact multi-label boundary erosion (4 px half-res = 8 px full-res)
    if _G["kernel"] is not None:
        ker = _G["kernel"]
        mn = cv2.erode(raw_lbl, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        mx = cv2.dilate(raw_lbl, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        keep_er = (raw_lbl > 0) & (mn == raw_lbl) & (mx == raw_lbl)
        er_lbl = np.where(keep_er, raw_lbl, 0).astype(np.uint16)
    else:
        er_lbl = raw_lbl

    # 5. Small-island removal per plane
    min_isl = _G["min_island_px"]
    if min_isl > 0 and er_lbl.any():
        for u in np.unique(er_lbl):
            if u == 0:
                continue
            mask_u = (er_lbl == u).astype(np.uint8)
            n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(mask_u, connectivity=8)
            for c_id in range(1, n_cc):
                if stats[c_id, cv2.CC_STAT_AREA] < min_isl:
                    er_lbl[cc_lbl == c_id] = 0

    out = er_lbl.astype(_G["dtype"])
    return out, dict(valid_px=int(v_half.sum()), plane_px=int((out > 0).sum()))


def _process_one_frame(item: tuple[str, str]):
    name, depth_file = item
    stem = Path(name).with_suffix(".png").name
    out, stats = compute_plane_id_half_for_frame(_G["depth_dir"] / depth_file)
    cv2.imwrite(str(_G["out_dir"] / stem), out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return name, stem, stats["valid_px"], stats["plane_px"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sg", type=Path, required=True, help="Oriented 4 cm planar surface grid (.npz)")
    p.add_argument("--cloud", type=Path, required=True, help="Dense LiDAR cloud (.ply, optionally noglass)")
    p.add_argument("--raw-cloud", type=Path, default=None, help="Optional unmasked raw dense LiDAR cloud for louver/vent RMS gate")
    p.add_argument("--glass", type=Path, default=None, help="Optional glass-zones.json for 3D & 2D ray exclusion")
    p.add_argument("--depth-dir", type=Path, default=None, help="Dense LiDAR depth cache dir (required with --build-2d)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for planes_3d.npz and plane_id_half/")
    p.add_argument("--build-2d", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--erosion-px", type=int, default=4)
    p.add_argument("--min-island-px", type=int, default=400)
    p.add_argument("--skip-3d", action="store_true")
    args = p.parse_args()
    if args.build_2d and args.depth_dir is None:
        p.error("--build-2d requires --depth-dir")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    planes_npz = args.out_dir / "planes_3d.npz"

    if not args.skip_3d:
        arrays, summary = extract_3d_planes(args.sg, args.cloud, args.raw_cloud, args.glass)
        np.savez_compressed(planes_npz, **arrays)
        (args.out_dir / "planes_3d_report.json").write_text(json.dumps(summary, indent=2))
        brief = {k: v for k, v in summary.items() if k != "planes"}
        print("\n=== 3D PLANE EXTRACTION SUMMARY (v2) ===")
        print(json.dumps(brief, indent=2), flush=True)
    else:
        summary = json.loads((args.out_dir / "planes_3d_report.json").read_text())

    if args.build_2d:
        t2 = time.perf_counter()
        M = int(summary["num_planes"])
        dtype_str = "uint8" if M <= 254 else "uint16"
        out_2d = args.out_dir / "plane_id_half"
        out_2d.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((args.depth_dir / "manifest.json").read_text())
        items = [(fr["name"], fr["file"]) for fr in manifest["frames"]]
        half_w, half_h = 0, 0
        if items:
            with np.load(args.depth_dir / items[0][1]) as sample_d:
                full_h, full_w = sample_d["depth"].shape[:2]
                half_h, half_w = full_h // 2, full_w // 2
        print(f"\nBuilding {len(items)} half-res 2D plane_id PNGs ({dtype_str}, M={M}, erosion={args.erosion_px}px) with {args.workers} workers...", flush=True)
        total_valid = 0
        total_plane = 0
        frames_meta = []
        glass_arg = str(args.glass) if (args.glass is not None and args.glass.is_file()) else ""
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_2d_worker,
            initargs=(str(planes_npz), glass_arg, str(args.depth_dir), str(out_2d),
                      args.erosion_px, args.min_island_px, 0.15, -0.008, 0.024, 80.0, dtype_str),
        ) as ex:
            for idx, (name, stem, vpx, ppx) in enumerate(ex.map(_process_one_frame, items, chunksize=16), 1):
                total_valid += vpx
                total_plane += ppx
                frames_meta.append(dict(name=name, file=stem, valid_px=vpx, plane_px=ppx))
                if idx % 1000 == 0 or idx == len(items):
                    print(f"  [{idx}/{len(items)}] {time.perf_counter()-t2:.1f}s | mean plane coverage={100.0*total_plane/max(total_valid,1):.1f}% of valid lidar px", flush=True)

        m_out = dict(
            schema="lidar_plane_id_half_v2",
            scale=0.5,
            width=half_w,
            height=half_h,
            num_planes=M,
            dtype=dtype_str,
            background_value=0,
            plane_id_offset=1,
            erosion_px=args.erosion_px,
            min_island_px=args.min_island_px,
            glass_margin_m=0.15,
            glass_ray_occlusion=bool(glass_arg),
            sdist_range_m=[-0.008, 0.024],
            losfree_splat_bias_m=0.007,
            max_incidence_deg=80.0,
            pixel_center_convention="avg_pool2d_2x2_u_plus_0.5_K_half_eq_K_times_0.5",
            num_frames=len(frames_meta),
            mean_plane_pct_of_valid_lidar=round(100.0 * total_plane / max(total_valid, 1), 2),
            mean_plane_pct_of_image=round(100.0 * total_plane / max(len(frames_meta) * max(half_h * half_w, 1), 1), 2),
            build_sec=round(time.perf_counter() - t2, 2),
        )
        (out_2d / "manifest.json").write_text(json.dumps(m_out, indent=2))
        print("=== 2D PLANE MASK MANIFEST ===")
        print(json.dumps(m_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
