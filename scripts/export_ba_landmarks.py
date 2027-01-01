#!/usr/bin/env python3
"""Export BA 3D landmarks and per-view sparse camera-Z depth cache from a COLMAP reconstruction.

Consumes the refined COLMAP model written by ``scripts/lidar_prior_ba.py`` (already in the
export/LiDAR metric frame) and the published ``export/sparse/0/{cameras,images}.txt``, and writes:
  <output>/points3D.ply              binary PLY of BA landmarks with >=1 observation, mean view RGB
  <output>/depth-cache/manifest.json scanner_gut_depth_cache_v1 (sparse camera-Z per image)
  <output>/depth-cache/<stem>.npz    per-image K, view (w2c), ids (flat pixel idx), z (float32)
  <output>/report.json               point / target counts and reprojection statistics

Does not modify ``export/sparse/0/points3D.ply`` (the LiDAR map), keeping mesh export and
legacy 3DGUT paths untouched.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np

from colmap_io import _camera_c2w, parse_colmap_images_txt


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_cameras(path: Path) -> dict[int, dict]:
    cams: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cid, model, sw, sh, *p = line.split()
        if model != "PINHOLE" or len(p) != 4:
            # Non-pinhole models are skipped for pinhole pixel projection; preserve basic dims.
            fx, fy, cx, cy = map(float, p[:4])
        else:
            fx, fy, cx, cy = map(float, p)
        cams[int(cid)] = dict(
            id=int(cid),
            model=model,
            w=int(sw),
            h=int(sh),
            K=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32),
        )
    return cams


def _write_points3d_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    rec = np.zeros(
        len(xyz),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    if len(xyz):
        rec["x"], rec["y"], rec["z"] = xyz.astype(np.float32).T
        rec["red"], rec["green"], rec["blue"] = np.clip(np.round(rgb), 0, 255).astype(np.uint8).T
    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    path.write_bytes(hdr.encode("ascii") + rec.tobytes())


def export_ba_landmarks(
    export: Path,
    model_dir: Path,
    output: Path,
    *,
    aligned_rows: Path | None = None,
    rec=None,
    source_label: str = "lidar_prior_ba",
) -> dict:
    """Export BA landmarks PLY + sparse depth-cache atomically into ``output``."""
    started = time.perf_counter()
    export = export.resolve()
    sparse = export / "sparse/0"
    cameras = _read_cameras(sparse / "cameras.txt")
    entries = parse_colmap_images_txt(sparse / "images.txt")
    if not entries:
        raise ValueError(f"No images found in {sparse / 'images.txt'}")

    if rec is None:
        import pycolmap
        rec = pycolmap.Reconstruction(str(model_dir))

    # Map SfM image name -> export image name
    sfm_to_export: dict[str, str] = {}
    if aligned_rows is not None and aligned_rows.is_file():
        for row in json.loads(aligned_rows.read_text()):
            sfm_to_export[row["sfm_name"]] = row["name"]
    export_names = {e["name"] for e in entries}

    # Build dense array of 3D point coordinates and per-image observation lists
    point_ids = sorted(rec.points3D.keys())
    pid_to_idx = {int(pid): i for i, pid in enumerate(point_ids)}
    xyz = (
        np.array([rec.points3D[pid].xyz for pid in point_ids], dtype=np.float64)
        if point_ids
        else np.zeros((0, 3), dtype=np.float64)
    )
    n_pts = len(xyz)

    # Determine image scale from SfM camera vs export camera (e.g. max_image_size resize during SIFT)
    per_image_obs: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    all_observations = 0
    for im in rec.images.values():
        ename = sfm_to_export.get(im.name, im.name)
        if ename not in export_names:
            continue
        sfm_cam = rec.cameras[im.camera_id]
        sx_scale = 1.0
        sy_scale = 1.0
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            idx = pid_to_idx.get(int(p2d.point3D_id))
            if idx is None:
                continue
            per_image_obs[ename].append((idx, float(p2d.xy[0]), float(p2d.xy[1])))
            all_observations += 1
        # Store scale factor metadata per image once
        if per_image_obs[ename]:
            per_image_obs[ename] = (per_image_obs[ename], float(sfm_cam.width), float(sfm_cam.height))

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        depth_dir = tmp / "depth-cache"
        depth_dir.mkdir(parents=True)

        acc_rgb = np.zeros((n_pts, 3), dtype=np.float64)
        cnt_rgb = np.zeros(n_pts, dtype=np.int32)
        n_obs = np.zeros(n_pts, dtype=np.int32)
        reproj_errs: list[np.ndarray] = []
        frames_meta = []
        total_depth_pixels = 0

        for e in entries:
            name = e["name"]
            c = cameras[e["camera_id"]]
            w, h, K = c["w"], c["h"], c["K"]
            w2c = np.linalg.inv(_camera_c2w(e)).astype(np.float32)

            obs_pack = per_image_obs.get(name)
            if obs_pack:
                obs_list, sw, sh = obs_pack
                sx = w / max(sw, 1.0)
                sy = h / max(sh, 1.0)
                pidx = np.fromiter((o[0] for o in obs_list), dtype=np.int64, count=len(obs_list))
                u_obs = np.fromiter((o[1] for o in obs_list), dtype=np.float64, count=len(obs_list)) * sx
                v_obs = np.fromiter((o[2] for o in obs_list), dtype=np.float64, count=len(obs_list)) * sy

                pw = xyz[pidx]
                pc = pw @ w2c[:3, :3].T + w2c[:3, 3]
                z = pc[:, 2]
                valid = np.isfinite(pc).all(axis=1) & (z > 0.1) & (z < 80.0)
                if valid.any():
                    pidx = pidx[valid]
                    pc = pc[valid]
                    z = z[valid]
                    u_obs = u_obs[valid]
                    v_obs = v_obs[valid]
                    proj = pc @ K.astype(np.float64).T
                    u_proj = proj[:, 0] / proj[:, 2]
                    v_proj = proj[:, 1] / proj[:, 2]
                    ui = np.floor(u_proj + 0.5).astype(np.int64)
                    vi = np.floor(v_proj + 0.5).astype(np.int64)
                    in_bounds = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
                    pidx = pidx[in_bounds]
                    z = z[in_bounds]
                    ui = ui[in_bounds]
                    vi = vi[in_bounds]
                    u_proj = u_proj[in_bounds]
                    v_proj = v_proj[in_bounds]
                    u_obs = u_obs[in_bounds]
                    v_obs = v_obs[in_bounds]
                    if len(pidx):
                        reproj_errs.append(np.hypot(u_proj - u_obs, v_proj - v_obs))
                        np.add.at(n_obs, pidx, 1)
                        # Sample RGB from export image if readable
                        img_path = export / "images" / name
                        img = cv2.imread(str(img_path)) if img_path.is_file() else None
                        if img is not None:
                            if img.shape[1] != w or img.shape[0] != h:
                                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                            bgr = img[vi, ui]
                            rgb_sample = bgr[:, ::-1].astype(np.float64)
                            np.add.at(acc_rgb, pidx, rgb_sample)
                            np.add.at(cnt_rgb, pidx, 1)
                        # Keep nearest z per flat pixel id
                        flat = vi * w + ui
                        order = np.argsort(z)
                        flat_s = flat[order]
                        z_s = z[order]
                        uniq_flat, first_idx = np.unique(flat_s, return_index=True)
                        ids_out = uniq_flat.astype(np.int64)
                        z_out = z_s[first_idx].astype(np.float32)
                    else:
                        ids_out = np.empty(0, dtype=np.int64)
                        z_out = np.empty(0, dtype=np.float32)
                else:
                    ids_out = np.empty(0, dtype=np.int64)
                    z_out = np.empty(0, dtype=np.float32)
            else:
                ids_out = np.empty(0, dtype=np.int64)
                z_out = np.empty(0, dtype=np.float32)

            stem = Path(name).stem
            npz_path = depth_dir / f"{stem}.npz"
            np.savez(npz_path, K=K, view=w2c, ids=ids_out, z=z_out)
            frames_meta.append(
                dict(name=name, file=npz_path.name, sha256=_sha256(npz_path), pixels=int(len(ids_out)))
            )
            total_depth_pixels += int(len(ids_out))

        keep = n_obs > 0
        rgb = np.where(cnt_rgb[:, None] > 0, acc_rgb / np.maximum(cnt_rgb, 1)[:, None], 127.0)
        _write_points3d_ply(tmp / "points3D.ply", xyz[keep], rgb[keep])

        manifest = dict(
            schema="scanner_gut_depth_cache_v1",
            units="meters",
            depth_type="camera_z",
            scale=1.0,
            kind=f"{source_label}_track_points",
            inputs={n: _sha256(sparse / n) for n in ("images.txt", "cameras.txt")},
            frames=frames_meta,
            source=source_label,
        )
        (depth_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

        rp = np.concatenate(reproj_errs) if reproj_errs else np.zeros(1, dtype=np.float64)
        report = dict(
            schema="scanner_ba_landmarks_v1",
            source=source_label,
            points_total=int(n_pts),
            points_exported=int(keep.sum()),
            observations_exported=int(n_obs.sum()),
            all_observations=int(all_observations),
            images=len(entries),
            depth_pixels=int(total_depth_pixels),
            depth_pixels_per_image_mean=float(total_depth_pixels / max(1, len(entries))),
            reprojection_px=dict(
                mean=float(rp.mean()),
                p50=float(np.median(rp)),
                p95=float(np.percentile(rp, 95)),
            ),
            points_ply_sha256=_sha256(tmp / "points3D.ply"),
            depth_cache_manifest_sha256=_sha256(depth_dir / "manifest.json"),
            seconds=round(time.perf_counter() - started, 2),
        )
        (tmp / "report.json").write_text(json.dumps(report, indent=2) + "\n")

        if output.exists():
            shutil.rmtree(output)
        tmp.rename(output)
        return report
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True, help="Export directory containing sparse/0 and images/")
    p.add_argument("--colmap-model", type=Path, required=True, help="Refined COLMAP model directory")
    p.add_argument("--aligned-rows", type=Path, default=None, help="aligned-rows.json mapping sfm_name -> export name")
    p.add_argument("--output", type=Path, default=None, help="Output directory (default: <export>/ba_landmarks)")
    p.add_argument("--source", default="lidar_prior_ba")
    args = p.parse_args()
    out = args.output or (args.export.resolve() / "ba_landmarks")
    report = export_ba_landmarks(
        args.export, args.colmap_model, out, aligned_rows=args.aligned_rows, source_label=args.source
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
