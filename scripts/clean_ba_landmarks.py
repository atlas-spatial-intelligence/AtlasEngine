#!/usr/bin/env python3
"""Plan A+ BA landmark cleaning and sparse depth-cache filtering for V4/V5 3DGS training.

Generalizes the validated Plan A+ cleaning rule (2026-12-09) to any metric +Y-up export:
  1. Classify every BA landmark vs the dense LiDAR cloud, local FloorField, and dense LiDAR
     camera-Z maps into: on surface (<=5 cm), near (5-10 cm), under floor (>0.3 m below floor),
     behind (>margin behind LiDAR), in front (>margin in front of LiDAR), no LiDAR, mixed.
  2. Keep on surface, near, and mixed; drop under floor and behind.
  3. On `no LiDAR` (blue) + `in front` (yellow) landmarks, voxelize at 2 cm and run outlier-robust
     plane search (+-3 cm slab) + tubular RANSAC line search (3 cm tube) + connected components;
     keep verified plane/line members for both classes.
  4. For remaining `no LiDAR` landmarks: keep those within --near-m (default 4 cm) of a fitted
     LiDAR plane (reach 1.5 m) or fitted blue plane (reach 0.5 m) AND outside LiDAR free space.
  5. For remaining `in front` landmarks: if --glass-zones is provided, rescue those inside a glass
     zone (margin 15 cm) and within --near-m of a fitted plane.
  6. Write cleaned `points3D.ply`, filtered `depth-cache/` (exact scanner_gut_depth_cache_v1
     manifest), `landmark-keep.npz`, and `report.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

from colmap_io import _camera_c2w, parse_colmap_images_txt
import gut_floor_cut
from train_3dgut import read_cameras

CLASSES = ["on surface", "near (5-10 cm)", "under floor", "behind", "in front", "no LiDAR", "mixed"]
BLUE_BASE_VOX = 0.04
LINE_MIN_VOXELS = 10
LINE_MIN_LENGTH = 0.30


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_ply_xyz(path: Path) -> np.ndarray:
    v = PlyData.read(str(path))["vertex"].data
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def _lidar_planes(L: np.ndarray, cell: float = 0.3, min_cells: int = 11):
    """Fit planar 30 cm cells on 2 cm voxelized LiDAR cloud and merge coplanar components."""
    if len(L) < 20:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            dict(cells=0, planar_cells=0, plane_cells=0, planes=0),
        )
    key = np.floor(L / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    nc = len(uk)
    X = L - uk[inv] * cell
    cnt = np.bincount(inv, minlength=nc).astype(np.float64)
    s1 = np.stack([np.bincount(inv, X[:, i], nc) for i in range(3)], 1) / cnt[:, None]
    s2 = (
        np.stack([np.bincount(inv, X[:, i] * X[:, j], nc) for i in range(3) for j in range(3)], 1).reshape(nc, 3, 3)
        / cnt[:, None, None]
    )
    w, V = np.linalg.eigh(s2 - s1[:, :, None] * s1[:, None, :])
    c = s1 + uk * cell
    n = V[:, :, 0]
    planar = (cnt >= 20) & (np.sqrt(w[:, 0].clip(0)) < 0.015) & (np.sqrt(w[:, 1].clip(0)) > 0.03)
    if not planar.any():
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            dict(cells=int(nc), planar_cells=0, plane_cells=0, planes=0),
        )
    B = 1 << 20
    code = ((uk[:, 0] + B // 2) * B + (uk[:, 1] + B // 2)) * B + (uk[:, 2] + B // 2)
    order = np.argsort(code)
    sc = code[order]
    I, J = [], []
    cos_thr = np.cos(np.radians(10.0))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                t = code + (dx * B + dy) * B + dz
                pos = np.searchsorted(sc, t).clip(0, nc - 1)
                hit = sc[pos] == t
                i = np.flatnonzero(hit)
                j = order[pos[hit]]
                ok = planar[i] & planar[j]
                i, j = i[ok], j[ok]
                if len(i) == 0:
                    continue
                ang = np.abs(np.einsum("ij,ij->i", n[i], n[j])) > cos_thr
                off = (np.abs(np.einsum("ij,ij->i", c[j] - c[i], n[i])) < 0.03) & (
                    np.abs(np.einsum("ij,ij->i", c[i] - c[j], n[j])) < 0.03
                )
                sel = ang & off
                if sel.any():
                    I.append(i[sel])
                    J.append(j[sel])
    if I:
        Ii, Jj = np.concatenate(I), np.concatenate(J)
        _, lab = connected_components(coo_matrix((np.ones(len(Ii)), (Ii, Jj)), shape=(nc, nc)), directed=False)
    else:
        lab = np.arange(nc)
    size = np.bincount(lab[planar], minlength=int(lab.max()) + 1)
    keep = planar & (size[lab] >= min_cells)
    stats = dict(
        cells=int(nc),
        planar_cells=int(planar.sum()),
        plane_cells=int(keep.sum()),
        planes=int(len(np.unique(lab[keep]))) if keep.any() else 0,
        cell_m=cell,
        min_cells=min_cells,
    )
    return c[keep], n[keep], stats


def _local_pairs(C: np.ndarray, r: float = 0.3, k: int = 64, workers: int = 8) -> np.ndarray:
    kk = min(k, len(C))
    if kk < 2:
        return np.zeros((0, 2), dtype=np.int64)
    d, nbr = cKDTree(C).query(C, k=kk, distance_upper_bound=r, workers=workers)
    has = np.isfinite(d)
    nbr = np.where(has, nbr, np.arange(len(C))[:, None])
    i = np.repeat(np.arange(len(C)), kk)[has.ravel()]
    j = nbr.ravel()[has.ravel()]
    mask = i != j
    if not mask.any():
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.sort(np.stack([i[mask], j[mask]], 1), axis=1), axis=0)


def _line_search(
    C: np.ndarray,
    k: int,
    r: float = 0.25,
    t: float = 0.03,
    dmin: float = 0.04,
    min_in: int = 8,
    min_ext: float = 0.15,
    aniso: float = 2.5,
    workers: int = 8,
):
    n = len(C)
    kk = min(k, n)
    if kk < min_in:
        return np.zeros(n, dtype=bool), np.zeros((n, 3), dtype=np.float64)
    d, nbr = cKDTree(C).query(C, k=kk, distance_upper_bound=r, workers=workers)
    has = np.isfinite(d)
    nbr = np.where(has, nbr, np.arange(n)[:, None])
    best = np.zeros(n, np.int32)
    perp = np.zeros(n, np.int32)
    ext = np.zeros(n, np.float64)
    dirs = np.zeros((n, 3), np.float64)
    chunk = max(16, int(4e6 // max(kk * kk, 1)))
    for a in range(0, n, chunk):
        b = slice(a, min(a + chunk, n))
        m = b.stop - b.start
        ar = np.arange(m)
        X = (C[nbr[b]] - C[b][:, None]) * has[b][..., None]
        L2 = (X ** 2).sum(-1)
        cand = has[b] & (L2 > dmin * dmin)
        D = X / np.sqrt(L2).clip(1e-9)[..., None]
        P = np.einsum("mic,mjc->mij", X, D)
        inl = ((L2[:, :, None] - P ** 2) < t * t) & has[b][:, :, None]
        cnt = inl.sum(1) * cand
        jb = cnt.argmax(1)
        best[b] = cnt[ar, jb]
        dirs[b] = D[ar, jb]
        cosang = np.abs(np.einsum("mjc,mc->mj", D, dirs[b]))
        perp[b] = np.where(cand & (cosang < 0.5), cnt, 0).max(1)
        pr = np.where(inl[ar, :, jb], P[ar, :, jb], np.nan)
        with np.errstate(all="ignore"):
            ext[b] = np.nan_to_num(np.nanmax(pr, 1) - np.nanmin(pr, 1))
    is_line = (best >= min_in) & (ext >= min_ext) & (best >= aniso * np.maximum(perp, 1))
    return is_line, dirs


def _plane_search(
    C: np.ndarray,
    k: int,
    r: float = 0.25,
    t: float = 0.03,
    dmin: float = 0.04,
    ncand: int = 96,
    min_in: int = 10,
    min_share: float = 0.4,
    min_spread: float = 0.05,
    seed: int = 0,
    workers: int = 8,
):
    n = len(C)
    kk = min(k, n)
    if kk < min_in:
        return np.zeros(n, dtype=bool), np.zeros((n, 3), dtype=np.float64)
    d, nbr = cKDTree(C).query(C, k=kk, distance_upper_bound=r, workers=workers)
    has = np.isfinite(d)
    nbr = np.where(has, nbr, np.arange(n)[:, None])
    nh = has.sum(1)
    best = np.zeros(n, np.int32)
    spread = np.zeros(n, np.float64)
    normals = np.zeros((n, 3), np.float64)
    rng = np.random.default_rng(seed)
    chunk = max(16, int(4e6 // max(kk * ncand, 1)))
    for a in range(0, n, chunk):
        b = slice(a, min(a + chunk, n))
        m = b.stop - b.start
        ar = np.arange(m)
        X = (C[nbr[b]] - C[b][:, None]) * has[b][..., None]
        L2 = (X ** 2).sum(-1)
        far = has[b] & (L2 > dmin * dmin)
        ia = (rng.random((m, ncand)) * nh[b][:, None]).astype(int).clip(0, kk - 1)
        ib = (rng.random((m, ncand)) * nh[b][:, None]).astype(int).clip(0, kk - 1)
        Xa, Xb = X[ar[:, None], ia], X[ar[:, None], ib]
        N = np.cross(Xa, Xb)
        nn = np.linalg.norm(N, axis=-1)
        sin_a = nn / np.sqrt(L2[ar[:, None], ia] * L2[ar[:, None], ib]).clip(1e-12)
        cand = far[ar[:, None], ia] & far[ar[:, None], ib] & (sin_a > 0.3)
        N = N / nn.clip(1e-12)[..., None]
        inl = (np.abs(np.einsum("mic,mjc->mij", X, N)) < t) & has[b][:, :, None]
        cnt = inl.sum(1) * cand
        jb = cnt.argmax(1)
        best[b] = cnt[ar, jb]
        normals[b] = N[ar, jb]
        w = inl[ar, :, jb].astype(np.float64)
        nw = w.sum(1).clip(1.0)
        Xi = X * w[..., None]
        mu = Xi.sum(1) / nw[:, None]
        cov = np.einsum("mki,mkj->mij", Xi, X) / nw[:, None, None] - mu[:, :, None] * mu[:, None, :]
        spread[b] = np.sqrt(np.linalg.eigvalsh(cov)[:, 1].clip(0))
    share = best / np.maximum(nh, 1)
    is_plane = (best >= min_in) & (share >= min_share) & (spread >= min_spread)
    return is_plane, normals


def _in_free_space(P: np.ndarray, free_space_path: Path | None) -> np.ndarray:
    if free_space_path is None or not free_space_path.is_file() or len(P) == 0:
        return np.zeros(len(P), dtype=bool)
    fs = np.load(free_space_path)
    bits, shape, origin, vox = fs["bits"], fs["shape"], fs["origin"], float(fs["voxel"])
    ijk = np.floor((P - origin) / vox).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
    idx = ((ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]).clip(0, int(np.prod(shape)) - 1)
    return ok & ((bits[idx // 8] >> (7 - idx % 8)) & 1).astype(bool)


def _in_glass_zones(P: np.ndarray, glass_zones_path: Path | None, margin: float = 0.15) -> np.ndarray:
    hit = np.zeros(len(P), dtype=bool)
    if glass_zones_path is None or not glass_zones_path.is_file() or len(P) == 0:
        return hit
    zones = json.loads(glass_zones_path.read_text()).get("zones", [])
    for z in zones:
        a = np.array(z["e0"], dtype=np.float64)
        b = np.array(z["e1"], dtype=np.float64)
        y0, y1 = float(z["y"][0]), float(z["y"][1])
        lo = np.minimum(a, b) - margin
        hi = np.maximum(a, b) + margin
        sel = np.flatnonzero(
            (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0])
            & (P[:, 2] >= lo[1]) & (P[:, 2] <= hi[1])
            & (P[:, 1] >= y0 - margin) & (P[:, 1] <= y1 + margin)
        )
        if len(sel) == 0:
            continue
        ab = b - a
        p = P[sel][:, [0, 2]]
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
        hit[sel[d < margin]] = True
    return hit


def classify_landmarks(
    export: Path,
    lm_xyz: np.ndarray,
    depth_cache: Path,
    lidar_xyz: np.ndarray,
    lidar_depth_dir: Path,
    *,
    off_surface_m: float = 0.10,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify each BA landmark against LiDAR cloud, floor field, and LiDAR depth maps."""
    n = len(lm_xyz)
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)

    try:
        field = gut_floor_cut.FloorField.from_cloud(lidar_xyz.astype(np.float32), device="cpu")
        hrel = -field.depth_below(torch.from_numpy(lm_xyz.astype(np.float32))).numpy().astype(np.float64)
    except (IndexError, ValueError):
        hrel = np.full(n, np.nan, dtype=np.float64)
    d_lidar = cKDTree(lidar_xyz).query(lm_xyz, workers=workers)[0]

    lm_tree = cKDTree(lm_xyz)
    sparse = export / "sparse/0"
    cams = read_cameras(sparse / "cameras.txt", 1.0)
    ents = parse_colmap_images_txt(sparse / "images.txt")
    dman = {r["name"]: r for r in json.loads((depth_cache / "manifest.json").read_text())["frames"]}
    lman = {r["name"]: r for r in json.loads((lidar_depth_dir / "manifest.json").read_text())["frames"]}

    n_obs = np.zeros(n, dtype=np.int32)
    n_val = np.zeros(n, dtype=np.int32)
    n_beh = np.zeros(n, dtype=np.int32)
    n_fr = np.zeros(n, dtype=np.int32)

    for e in ents:
        nm = e["name"]
        if nm not in dman or nm not in lman:
            continue
        c = cams[e["camera_id"]]
        K = c["K"].astype(np.float64)
        w = c["w"]
        c2w = _camera_c2w(e)
        with np.load(depth_cache / dman[nm]["file"]) as zf:
            ids = zf["ids"].astype(np.int64)
            zz = zf["z"].astype(np.float64)
        if len(ids) == 0:
            continue
        u = (ids % w).astype(np.float64)
        v = (ids // w).astype(np.float64)
        pw = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], 1) @ c2w[:3, :3].T + c2w[:3, 3]
        dist, li = lm_tree.query(pw)
        ok = dist < np.maximum(0.02, 0.005 * zz)
        if not ok.any():
            continue
        li_ok = li[ok]
        zz_ok = zz[ok]
        ids_ok = ids[ok]

        with np.load(lidar_depth_dir / lman[nm]["file"]) as lf:
            ld, lv = lf["depth"], lf["valid"]
        lh, lw = ld.shape
        if (lh, lw) == (c["h"], w):
            rr, cc = ids_ok // w, ids_ok % w
        else:
            rr = np.clip((ids_ok // w) * lh // c["h"], 0, lh - 1)
            cc = np.clip((ids_ok % w) * lw // w, 0, lw - 1)
        zli = np.where(lv[rr, cc], ld[rr, cc].astype(np.float64), np.nan)
        valid = np.isfinite(zli)
        margin = np.maximum(0.15, 0.10 * np.nan_to_num(zli, nan=0.0))
        behind = valid & (zz_ok > zli + margin)
        front = valid & (zz_ok < zli - margin)

        np.add.at(n_obs, li_ok, 1)
        if valid.any():
            np.add.at(n_val, li_ok[valid], 1)
        if behind.any():
            np.add.at(n_beh, li_ok[behind], 1)
        if front.any():
            np.add.at(n_fr, li_ok[front], 1)

    cid = np.full(n, CLASSES.index("mixed"), dtype=np.int32)
    cid[d_lidar <= 0.05] = CLASSES.index("on surface")
    cid[(d_lidar > 0.05) & (d_lidar <= off_surface_m)] = CLASSES.index("near (5-10 cm)")
    off = d_lidar > off_surface_m
    uf = off & np.isfinite(hrel) & (hrel < -0.3)
    cid[uf] = CLASSES.index("under floor")
    rest = off & ~uf
    cid[rest & (n_val > 0) & (n_beh * 2 > n_val)] = CLASSES.index("behind")
    cid[rest & (n_val > 0) & (n_fr * 2 > n_val)] = CLASSES.index("in front")
    cid[rest & (n_val == 0)] = CLASSES.index("no LiDAR")
    return cid, d_lidar, n_obs


def compute_plan_a_plus_keep(
    lm_xyz: np.ndarray,
    cid: np.ndarray,
    lidar_xyz: np.ndarray,
    *,
    free_space_path: Path | None = None,
    glass_zones_path: Path | None = None,
    voxel_m: float = 0.02,
    plane_slab_m: float = 0.03,
    near_m: float = 0.04,
    lidar_reach_m: float = 1.5,
    fit_reach_m: float = 0.5,
    workers: int = 8,
) -> tuple[np.ndarray, dict]:
    """Compute Plan A+ boolean keep mask over all BA landmarks."""
    n = len(lm_xyz)
    if n == 0:
        return np.zeros(0, dtype=bool), dict(landmarks=0, kept=0)

    # 2 cm voxelized LiDAR cloud for LiDAR plane fitting
    _, linv, lcnt = np.unique(np.floor(lidar_xyz / 0.02).astype(np.int32), axis=0, return_inverse=True, return_counts=True)
    linv = linv.ravel()
    L = np.stack([np.bincount(linv, lidar_xyz[:, i]) for i in range(3)], 1) / lcnt[:, None]

    idx_blue = CLASSES.index("no LiDAR")
    idx_yellow = CLASSES.index("in front")
    idx_uf = CLASSES.index("under floor")
    idx_beh = CLASSES.index("behind")

    fit_idx = np.flatnonzero((cid == idx_blue) | (cid == idx_yellow))
    drop = (cid == idx_uf) | (cid == idx_beh)
    keep = ~drop

    detail = dict(
        landmarks=int(n),
        fit_candidates=int(len(fit_idx)),
        blue_candidates=int((cid == idx_blue).sum()),
        yellow_candidates=int((cid == idx_yellow).sum()),
    )

    if len(fit_idx) == 0:
        detail["kept"] = int(keep.sum())
        detail["kept_pct"] = round(float(keep.mean() * 100.0), 2)
        return keep, detail

    Q = lm_xyz[fit_idx]
    is_yellow = cid[fit_idx] == idx_yellow
    nb = len(Q)

    f2 = (BLUE_BASE_VOX / voxel_m) ** 2
    k = int(round(64 * f2))
    min_plane = int(round(15 * f2))

    _, vi = np.unique(np.floor(Q / voxel_m).astype(np.int64), axis=0, return_inverse=True)
    vi = vi.ravel()
    nv = int(vi.max()) + 1
    vc = np.bincount(vi, minlength=nv)
    C = np.stack([np.bincount(vi, Q[:, a], nv) for a in range(3)], 1) / vc[:, None]

    pairs = _local_pairs(C, r=0.3, k=k, workers=workers)

    # Robust plane search (+-plane_slab_m)
    pl, pnrm = _plane_search(C, k=k, t=plane_slab_m, dmin=2 * voxel_m, workers=workers)
    def to_plane(P, v):
        return np.abs(np.einsum("ij,ij->i", P - C[v], pnrm[v]))

    if len(pairs) and pl.any():
        i, j = pairs[:, 0], pairs[:, 1]
        sel = (
            pl[i] & pl[j]
            & (np.abs(np.einsum("ij,ij->i", pnrm[i], pnrm[j])) > np.cos(np.radians(15.0)))
            & (to_plane(C[j], i) < 0.03)
            & (to_plane(C[i], j) < 0.03)
        )
        _, plab = connected_components(coo_matrix((np.ones(int(sel.sum())), (i[sel], j[sel])), shape=(nv, nv)), directed=False)
        psize = np.bincount(plab[pl], minlength=int(plab.max()) + 1)
        pv = pl & (psize[plab] >= min_plane)
    else:
        pv = np.zeros(nv, dtype=bool)

    # Tubular RANSAC line search
    ln, ldir = _line_search(C, k=k, dmin=2 * voxel_m, workers=workers)
    def to_line(P, v):
        o = P - C[v]
        return np.linalg.norm(o - np.einsum("ij,ij->i", o, ldir[v])[:, None] * ldir[v], axis=1)

    lv = np.zeros(nv, dtype=bool)
    if len(pairs) and ln.any():
        i, j = pairs[:, 0], pairs[:, 1]
        sel = (
            ln[i] & ln[j]
            & (np.abs(np.einsum("ij,ij->i", ldir[i], ldir[j])) > np.cos(np.radians(15.0)))
            & (to_line(C[j], i) < 0.03)
            & (to_line(C[i], j) < 0.03)
        )
        _, llab = connected_components(coo_matrix((np.ones(int(sel.sum())), (i[sel], j[sel])), shape=(nv, nv)), directed=False)
        for comp in np.unique(llab[ln]):
            mv = np.flatnonzero(ln & (llab == comp))
            if len(mv) < LINE_MIN_VOXELS:
                continue
            u = np.linalg.svd(C[mv] - C[mv].mean(0), full_matrices=False)[2][0]
            pr = (C[mv] - C[mv].mean(0)) @ u
            if pr.max() - pr.min() >= LINE_MIN_LENGTH:
                lv[mv] = True

    pmem = pv[vi] & (to_plane(Q, vi) <= 0.03)
    lmem = (~pmem) & lv[vi] & (to_line(Q, vi) <= 0.03)
    member = pmem | lmem

    # Near-plane distance to LiDAR planes and fitted planes
    lc, lnorm, lstats = _lidar_planes(L)
    if len(lc):
        kk_l = min(128, len(lc))
        d3, idx_l = cKDTree(lc).query(Q, k=kk_l, distance_upper_bound=lidar_reach_m, workers=workers)
        if kk_l == 1:
            d3 = d3[:, None]
            idx_l = idx_l[:, None]
        okl = np.isfinite(d3)
        idx_l = np.where(okl, idx_l, 0)
        d_lidar_plane = np.where(okl, np.abs(np.einsum("nkj,nkj->nk", Q[:, None] - lc[idx_l], lnorm[idx_l])), np.inf).min(1)
    else:
        d_lidar_plane = np.full(nb, np.inf)

    pi = np.flatnonzero(pv)
    if len(pi):
        kk_b = min(64, len(pi))
        d3b, idxb = cKDTree(C[pi]).query(Q, k=kk_b, distance_upper_bound=fit_reach_m, workers=workers)
        if kk_b == 1:
            d3b = d3b[:, None]
            idxb = idxb[:, None]
        okb = np.isfinite(d3b)
        idxb = np.where(okb, idxb, 0)
        d_fit_plane = np.where(
            okb, np.abs(np.einsum("nkj,nkj->nk", Q[:, None] - C[pi][idxb], pnrm[pi][idxb])), np.inf
        ).min(1)
    else:
        d_fit_plane = np.full(nb, np.inf)

    in_free = _in_free_space(Q, free_space_path)
    in_glass = _in_glass_zones(Q, glass_zones_path)

    # Plan A+:
    # - plane/line members kept for both blue and yellow
    # - blue near-plane (<near_m) kept only outside LiDAR free space
    # - yellow near-plane (<near_m) rescued inside glass zones
    near_any = (d_lidar_plane < near_m) | (d_fit_plane < near_m)
    keep_blue_near = (~member) & (~is_yellow) & near_any & (~in_free)
    keep_yellow_glass = (~member) & is_yellow & near_any & in_glass
    keep_fit = member | keep_blue_near | keep_yellow_glass

    keep[fit_idx[~keep_fit]] = False
    detail.update(
        plane_members=int(pmem.sum()),
        line_members=int(lmem.sum()),
        blue_near_kept=int(keep_blue_near.sum()),
        yellow_glass_rescued=int(keep_yellow_glass.sum()),
        fit_kept=int(keep_fit.sum()),
        fit_removed=int((~keep_fit).sum()),
        lidar_planes=lstats,
        kept=int(keep.sum()),
        kept_pct=round(float(keep.mean() * 100.0), 2),
        kept_by_class={name: int((cid[keep] == i).sum()) for i, name in enumerate(CLASSES)},
    )
    return keep, detail


def clean_ba_landmarks(
    export: Path,
    landmarks_ply: Path,
    depth_cache: Path,
    lidar_cloud: Path,
    lidar_depth_dir: Path,
    output: Path,
    *,
    free_space_path: Path | None = None,
    glass_zones_path: Path | None = None,
    voxel_m: float = 0.02,
    plane_slab_m: float = 0.03,
    near_m: float = 0.04,
    workers: int = 8,
) -> dict:
    """Clean BA landmarks and filter sparse depth cache atomically into ``output``."""
    started = time.perf_counter()
    export = export.resolve()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    ply = PlyData.read(str(landmarks_ply))
    v = ply["vertex"].data
    lm_xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    lidar_xyz = _read_ply_xyz(lidar_cloud)

    cid, d_lidar, _ = classify_landmarks(export, lm_xyz, depth_cache, lidar_xyz, lidar_depth_dir, workers=workers)
    keep, detail = compute_plan_a_plus_keep(
        lm_xyz,
        cid,
        lidar_xyz,
        free_space_path=free_space_path,
        glass_zones_path=glass_zones_path,
        voxel_m=voxel_m,
        plane_slab_m=plane_slab_m,
        near_m=near_m,
        workers=workers,
    )

    tmp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        out_cache = tmp / "depth-cache"
        out_cache.mkdir(parents=True)
        out_ply = tmp / "points3D.ply"
        PlyData([PlyElement.describe(v[keep], "vertex")], text=False).write(str(out_ply))
        np.savez_compressed(
            tmp / "landmark-keep.npz",
            keep=keep,
            class_id=cid.astype(np.int8),
            classes=np.array(CLASSES),
            dist_lidar_m=d_lidar.astype(np.float32),
        )

        # Filter sparse depth-cache targets matching dropped landmarks
        lm_tree = cKDTree(lm_xyz) if len(lm_xyz) else None
        sparse = export / "sparse/0"
        cams = read_cameras(sparse / "cameras.txt", 1.0)
        ents = {e["name"]: e for e in parse_colmap_images_txt(sparse / "images.txt")}
        man = json.loads((depth_cache / "manifest.json").read_text())

        frames_out = []
        tot = dict(targets=0, targets_kept=0, unmatched=0, views_emptied=0)
        for fr in man["frames"]:
            e = ents[fr["name"]]
            c = cams[e["camera_id"]]
            K = c["K"].astype(np.float64)
            w = c["w"]
            c2w = _camera_c2w(e)
            with np.load(depth_cache / fr["file"]) as zf:
                arrs = {k: zf[k] for k in zf.files}
            ids = arrs["ids"]
            zz = arrs["z"].astype(np.float64)
            if len(ids) and lm_tree is not None:
                u = (ids % w).astype(np.float64)
                vv = (ids // w).astype(np.float64)
                pw = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (vv - K[1, 2]) / K[1, 1] * zz, zz], 1) @ c2w[:3, :3].T + c2w[:3, 3]
                dist, li = lm_tree.query(pw)
                matched = dist < np.maximum(0.02, 0.005 * zz)
                k_mask = (~matched) | keep[li]
                tot["targets"] += int(len(ids))
                tot["targets_kept"] += int(k_mask.sum())
                tot["unmatched"] += int((~matched).sum())
                tot["views_emptied"] += int(k_mask.sum() == 0)
                arrs["ids"] = ids[k_mask]
                arrs["z"] = arrs["z"][k_mask]
            out_npz = out_cache / fr["file"]
            np.savez(out_npz, **arrs)
            frames_out.append(dict(fr, sha256=_sha256(out_npz), pixels=int(len(arrs["ids"]))))

        report = dict(
            schema="scanner_lmclean_plan_a_plus_v1",
            source_landmarks=str(landmarks_ply),
            source_depth_cache=str(depth_cache),
            lidar_cloud=str(lidar_cloud),
            lidar_depth=str(lidar_depth_dir),
            free_space=str(free_space_path) if free_space_path else None,
            glass_zones=str(glass_zones_path) if glass_zones_path else None,
            params=dict(voxel_m=voxel_m, plane_slab_m=plane_slab_m, near_m=near_m),
            **detail,
            **tot,
            seconds=round(time.perf_counter() - started, 2),
        )
        man_out = dict(man, frames=frames_out, landmark_filter=report)
        (out_cache / "manifest.json").write_text(json.dumps(man_out, indent=1, ensure_ascii=False) + "\n")
        (tmp / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

        if output.exists():
            shutil.rmtree(output)
        tmp.rename(output)
        return report
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--landmarks-ply", type=Path, required=True)
    p.add_argument("--depth-cache", type=Path, required=True)
    p.add_argument("--lidar-cloud", type=Path, required=True)
    p.add_argument("--lidar-depth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--free-space", type=Path, default=None)
    p.add_argument("--glass-zones", type=Path, default=None)
    p.add_argument("--voxel-m", type=float, default=0.02)
    p.add_argument("--plane-slab-m", type=float, default=0.03)
    p.add_argument("--near-m", type=float, default=0.04)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    report = clean_ba_landmarks(
        args.export,
        args.landmarks_ply,
        args.depth_cache,
        args.lidar_cloud,
        args.lidar_depth,
        args.output,
        free_space_path=args.free_space,
        glass_zones_path=args.glass_zones,
        voxel_m=args.voxel_m,
        plane_slab_m=args.plane_slab_m,
        near_m=args.near_m,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
