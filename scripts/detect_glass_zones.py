#!/usr/bin/env python3
"""Offline LiDAR ray see-through detector for glass / specular candidate zones.

Finds 5 cm voxels in a dense LiDAR cloud where multiple scans return points AND many other
rays pass steeply through the voxel plane (<60 deg incidence, ending >30 cm beyond). Groups
dense columns of see-through voxels into vertical plan segments, saves preview JPEGs for
inspection, and writes:
  <output>/see-through.npz
  <output>/candidates.json      all candidate segments with best preview view
  <output>/candidates/<id>.jpg  visual audit thumbnails (when export images are available)
  <output>/glass-zones.json     ready-to-curate glass-zones.json (filter/edit before placing
                                in <job>/glass-zones.json or setting SCANNER_GLASS_ZONES_PATH)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

import build_dense_cloud as D
from colmap_io import _camera_c2w, parse_colmap_images_txt
from train_3dgut import read_cameras


def detect_glass_zones(
    export: Path,
    poses_path: Path,
    cloud_path: Path,
    output: Path,
    *,
    voxel: float = 0.05,
    min_free: int = 5,
    min_steep: int = 5,
    min_ratio: float = 2.0,
    min_col_voxels: int = 8,
    min_length_m: float = 0.4,
    y_min: float = 0.1,
    y_max: float = 2.4,
    device: str | None = None,
) -> dict:
    export = export.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    v = PlyData.read(str(cloud_path))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    keys = np.floor(xyz / voxel).astype(np.int64)
    lo = keys.min(0)
    span = keys.max(0) - lo + 1
    code = ((keys[:, 0] - lo[0]) * span[1] + keys[:, 1] - lo[1]) * span[2] + keys[:, 2] - lo[2]
    occ, inv, npts = np.unique(code, return_inverse=True, return_counts=True)

    mean = np.zeros((len(occ), 3), dtype=np.float64)
    np.add.at(mean, inv, xyz)
    mean /= npts[:, None]
    q = xyz - mean[inv]
    cov = np.zeros((len(occ), 3, 3), dtype=np.float64)
    np.add.at(cov, inv, q[:, :, None] * q[:, None, :])
    cov /= npts[:, None, None]
    w_eig, vec = np.linalg.eigh(cov)
    normal = vec[:, :, 0]
    planar = (npts >= 6) & (w_eig[:, 1] > 4.0 * w_eig[:, 0])

    occ_t = torch.as_tensor(occ, device=dev)
    lo_t = torch.as_tensor(lo, device=dev)
    span_t = torch.as_tensor(span, device=dev)
    nrm_t = torch.as_tensor(normal, dtype=torch.float32, device=dev)
    has_n = torch.as_tensor(planar, device=dev)

    def encode(k_t):
        k_t = k_t - lo_t
        inside = ((k_t >= 0) & (k_t < span_t)).all(1)
        return torch.where(
            inside,
            (k_t[:, 0] * span_t[1] + k_t[:, 1]) * span_t[2] + k_t[:, 2],
            torch.full_like(k_t[:, 0], -1),
        )

    def lookup(code_t):
        idx = torch.searchsorted(occ_t, code_t).clamp_max(max(len(occ_t) - 1, 0))
        return idx, (occ_t[idx] == code_t) & (code_t >= 0)

    poses = _load_aligned_scan_poses(export, poses_path)
    hits = torch.zeros(len(occ), device=dev)
    free = torch.zeros(len(occ), device=dev)
    steep = torch.zeros(len(occ), device=dev)
    for world, origin in D.read_scans(export, 0.5, 30.0, poses):
        w_all = torch.as_tensor(world, dtype=torch.float32, device=dev)
        o = torch.as_tensor(origin, dtype=torch.float32, device=dev)
        idx, ok = lookup(encode(torch.floor(w_all / voxel).long()))
        u = torch.unique(idx[ok])
        hits.index_add_(0, u, torch.ones(len(u), device=dev))
        r_all = (w_all - o).norm(dim=1)
        if len(r_all) == 0:
            continue
        steps = torch.arange(0.3, float(r_all.max()), voxel, device=dev)
        for c0 in range(0, len(w_all), 4096):
            ww, rr = w_all[c0 : c0 + 4096], r_all[c0 : c0 + 4096]
            dd_base = (ww - o) / rr[:, None].clamp_min(1e-6)
            valid = steps[None] < (rr[:, None] - 0.2)
            if not valid.any():
                continue
            rem = (rr[:, None] - steps[None])[valid]
            dd = dd_base[:, None, :].expand(-1, len(steps), -1)[valid]
            pts_ray = (o + dd_base[:, None] * steps[None, :, None])[valid]
            idx, ok = lookup(encode(torch.floor(pts_ray / voxel).long()))
            u = torch.unique(idx[ok])
            free.index_add_(0, u, torch.ones(len(u), device=dev))
            cosang = (dd * nrm_t[idx]).sum(1).abs()
            s = ok & (rem > 0.3) & (~has_n[idx] | (cosang > 0.5))
            u = torch.unique(idx[s])
            steep.index_add_(0, u, torch.ones(len(u), device=dev))

    centre = (np.stack(np.unravel_index(occ, span), axis=1) + lo + 0.5) * voxel
    hits_np = hits.cpu().numpy().astype(np.uint16)
    free_np = free.cpu().numpy().astype(np.uint16)
    steep_np = steep.cpu().numpy().astype(np.uint16)
    np.savez_compressed(
        output / "see-through.npz",
        centre=centre.astype(np.float32),
        mean=mean.astype(np.float32),
        normal=normal.astype(np.float32),
        planar=planar,
        npts=npts.astype(np.uint16),
        hits=hits_np,
        free=free_np,
        steep=steep_np,
    )

    st = (
        (free_np >= min_free)
        & (steep_np >= min_steep)
        & (steep_np > min_ratio * hits_np)
        & (centre[:, 1] > y_min)
        & (centre[:, 1] < y_max)
    )
    candidates = []
    zones = []
    if st.any():
        cols, _, cnt = np.unique(np.round(centre[st][:, [0, 2]] / voxel).astype(int), axis=0, return_inverse=True, return_counts=True)
        dark = cnt >= min_col_voxels
        P = cols[dark] * voxel
        if len(P) >= 4:
            pairs = cKDTree(P).query_pairs(0.16, output_type="ndarray")
            if len(pairs):
                A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
                n_comp, lab = connected_components(A, directed=False)
            else:
                n_comp, lab = len(P), np.arange(len(P))

            cams = read_cameras(export / "sparse/0/cameras.txt", 1.0)
            entries = parse_colmap_images_txt(export / "sparse/0/images.txt")
            (output / "candidates").mkdir(exist_ok=True)
            stv = centre[st]

            for k in range(n_comp):
                q_pts = P[lab == k]
                if len(q_pts) < 4:
                    continue
                m = q_pts.mean(0)
                _, _, vt = np.linalg.svd(q_pts - m)
                along = (q_pts - m) @ vt[0]
                length = float(along.max() - along.min() + voxel)
                if length < min_length_m:
                    continue
                e0 = m + vt[0] * along.min()
                e1 = m + vt[0] * along.max()
                nrm = np.array([-vt[0][1], vt[0][0]])
                d2 = np.abs((stv[:, [0, 2]] - m) @ nrm)
                a2 = (stv[:, [0, 2]] - m) @ vt[0]
                sel = (d2 < 0.1) & (a2 > along.min() - voxel) & (a2 < along.max() + voxel)
                X = stv[sel]
                y0 = float(np.percentile(X[:, 1], 2)) - 0.1 if len(X) else y_min
                y1 = float(np.percentile(X[:, 1], 98)) + 0.1 if len(X) else y_max

                centre3 = np.array([m[0], 0.5 * (y0 + y1), m[1]])
                best = None
                for e in entries:
                    c = cams[e["camera_id"]]
                    if c["model"] != "pinhole":
                        continue
                    w2c = np.linalg.inv(_camera_c2w(e))
                    pc = w2c[:3, :3] @ centre3 + w2c[:3, 3]
                    if not (1.0 < pc[2] < 5.0):
                        continue
                    K = c["K"]
                    uu = K[0, 0] * pc[0] / pc[2] + K[0, 2]
                    vv = K[1, 1] * pc[1] / pc[2] + K[1, 2]
                    if not (0.15 * c["w"] < uu < 0.85 * c["w"] and 0.15 * c["h"] < vv < 0.85 * c["h"]):
                        continue
                    view_dir = -w2c[:3, :3].T[:, 2]
                    vd2 = np.linalg.norm(view_dir[[0, 2]])
                    if vd2 < 1e-6:
                        continue
                    frontal = abs(view_dir[[0, 2]] @ nrm) / vd2
                    score = frontal - abs(uu - c["w"] / 2.0) / c["w"] - abs(pc[2] - 2.5) / 5.0
                    if best is None or score > best[0]:
                        best = (score, e["name"], w2c, K)

                cid = len(candidates)
                rec = dict(
                    id=cid,
                    length_m=round(length, 2),
                    e0=e0.round(3).tolist(),
                    e1=e1.round(3).tolist(),
                    y=[round(y0, 3), round(y1, 3)],
                    voxels=int(sel.sum()),
                    columns=int(len(q_pts)),
                    view=best[1] if best else None,
                )
                candidates.append(rec)
                zones.append(
                    dict(name=f"candidate_{cid}", kind="glass", candidate=cid, e0=rec["e0"], e1=rec["e1"], y=rec["y"], view=rec["view"])
                )
                if best:
                    _, name, w2c, K = best
                    img_path = export / "images" / name
                    if img_path.is_file():
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            pc = X @ w2c[:3, :3].T + w2c[:3, 3]
                            ok = pc[:, 2] > 0.2
                            for px, py in zip(K[0, 0] * pc[ok, 0] / pc[ok, 2] + K[0, 2], K[1, 1] * pc[ok, 1] / pc[ok, 2] + K[1, 2]):
                                cv2.circle(img, (int(px), int(py)), 6, (0, 0, 255), -1)
                            cv2.putText(img, f"#{cid} {name} L={length:.2f}m", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                            cv2.imwrite(str(output / "candidates" / f"{cid:02d}.jpg"), cv2.resize(img, (512, 384)))

    (output / "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (output / "glass-zones.json").write_text(
        json.dumps(
            dict(
                schema="scanner_glass_zones_v1",
                note="Auto-detected LiDAR see-through candidates; review candidates/*.jpg before enabling in production.",
                zones=zones,
            ),
            indent=2,
        )
        + "\n"
    )
    return dict(voxels=int(len(occ)), see_through_voxels=int(st.sum()), candidates=len(candidates))


def _load_aligned_scan_poses(export: Path, poses_path: Path | None) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Return scan poses as an ordered list of ``(R, t)`` matching ``build_dense_cloud.scan_index(export)``."""
    if poses_path is None:
        return None
    base_rows = D.scan_index(export)
    pose_rows = [
        line.split()
        for line in poses_path.read_text().splitlines()
        if len(line.split()) == 11 and not line.lstrip().startswith("#")
    ]
    if not pose_rows:
        raise ValueError(f"No 11-column scan pose rows found in {poses_path}")
    by_file = {row[10]: D.scan_pose(row) for row in pose_rows}
    ordered: list[tuple[np.ndarray, np.ndarray]] = []
    missing = []
    for row in base_rows:
        pose = by_file.get(row[10])
        if pose is None:
            missing.append(row[10])
        else:
            ordered.append(pose)
    if missing:
        raise ValueError(
            f"Scan poses file {poses_path} is missing {len(missing)} scans from {export / 'info/deskewed_scans/scans.txt'} "
            f"(first missing: {missing[0]})"
        )
    return ordered


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--poses", type=Path, required=True, help="Registered scan poses (scans.txt format)")
    p.add_argument("--cloud", type=Path, required=True, help="Dense LiDAR cloud (.ply)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voxel", type=float, default=0.05)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    rep = detect_glass_zones(args.export, args.poses, args.cloud, args.output, voxel=args.voxel, device=args.device)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
