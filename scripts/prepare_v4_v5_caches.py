#!/usr/bin/env python3
"""Idempotent upstream geometry & landmark cache builder for V4 / V5 3DGS presets.

Produces all auxiliary caches consumed by `v5_instant_11ep_c7` and `v4_hybrid_mcmc_sad5mm`
into `<output>/`, skipping regeneration when input fingerprints match `<output>/manifest.json`:
  1. free-space.npz                   (gut_free_space.py, when deskewed_scans + poses exist)
  2. surface-grid-4cm-oriented.npz    (build_surface_grid.py --voxel 0.04 --cameras images.txt)
  3. distance-grid-5cm.npz            (build_distance_grid.py --voxel 0.05)
  4. Optional glass-zone masking      (apply_glass_zones.py, only when --glass-zones has >=1 zone)
  5. lidar-depth/ -> lidar-depth-losfree/  (build_lidar_depth.py + filter_lidar_seethrough.py)
  6. lmclean/ + dataset/              (clean_ba_landmarks.py Plan A+ when ba_landmarks exist)
  7. lidar-planes-v2/                 (build_lidar_planes_v2.py --build-2d)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parent


def _emit(row: dict) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_sig(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    st = path.stat()
    if st.st_size <= 8 * 1024 * 1024:
        return dict(path=str(path.resolve()), size=st.st_size, sha256=_sha256(path))
    return dict(path=str(path.resolve()), size=st.st_size, mtime_ns=st.st_mtime_ns)


def _run_py(script: str, args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-u", str(SCRIPTS / script), *args]
    _emit(dict(stage="v4_v5_prep_cmd", script=script, cmd=" ".join(cmd)))
    subprocess.run(cmd, check=True, env=env)


def _has_active_glass_zones(glass_zones: Path | None) -> bool:
    if glass_zones is None or not glass_zones.is_file():
        return False
    try:
        zones = json.loads(glass_zones.read_text()).get("zones", [])
        return bool(zones)
    except (OSError, ValueError, TypeError):
        return False


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _build_dataset_view(export: Path, cleaned_ply: Path, dst: Path) -> None:
    """Create a lightweight COLMAP dataset directory pairing export views with cleaned BA landmarks."""
    sparse_dst = dst / "sparse/0"
    sparse_dst.mkdir(parents=True, exist_ok=True)
    for name in ("images", "depths", "info"):
        src_item = export / name
        if src_item.exists():
            _symlink_or_copy(src_item, dst / name)
    for name in ("cameras.txt", "images.txt", "depths.txt"):
        src_txt = export / "sparse/0" / name
        if src_txt.is_file():
            shutil.copy2(src_txt, sparse_dst / name)
    shutil.copy2(cleaned_ply, sparse_dst / "points3D.ply")


def compute_fingerprint(
    export: Path,
    dense_cloud: Path,
    *,
    raw_cloud: Path | None,
    scan_poses: Path | None,
    ba_landmarks: Path | None,
    glass_zones: Path | None,
    scale: float,
) -> dict:
    sparse = export / "sparse/0"
    return dict(
        schema="scanner_v4_v5_prep_v1",
        scale=float(scale),
        images_txt=_file_sig(sparse / "images.txt"),
        cameras_txt=_file_sig(sparse / "cameras.txt"),
        dense_cloud=_file_sig(dense_cloud),
        raw_cloud=_file_sig(raw_cloud),
        scan_poses=_file_sig(scan_poses),
        ba_landmarks_ply=_file_sig(ba_landmarks / "points3D.ply") if ba_landmarks else None,
        ba_landmarks_cache=_file_sig(ba_landmarks / "depth-cache/manifest.json") if ba_landmarks else None,
        glass_zones=_file_sig(glass_zones) if _has_active_glass_zones(glass_zones) else None,
    )


def _manifest_outputs_valid(manifest: dict) -> bool:
    artifacts = manifest.get("artifacts") or {}
    ds = artifacts.get("dataset")
    if not ds or not (Path(ds) / "sparse/0/images.txt").is_file() or not (Path(ds) / "sparse/0/cameras.txt").is_file():
        return False
    for file_key in ("init_cloud", "surface_grid"):
        val = artifacts.get(file_key)
        if not val or not Path(val).is_file():
            return False
    ld = artifacts.get("lidar_depth")
    if not ld or not (Path(ld) / "manifest.json").is_file():
        return False
    dc = artifacts.get("depth_cache")
    if dc and not (Path(dc) / "manifest.json").is_file():
        return False
    for opt_file_key in ("free_space", "glass_zones"):
        val = artifacts.get(opt_file_key)
        if val and not Path(val).is_file():
            return False
    planes_val = artifacts.get("lidar_planes_dir")
    if not planes_val:
        return False
    planes_dir = Path(planes_val)
    if not (planes_dir / "planes_3d.npz").is_file():
        return False
    if not (planes_dir / "plane_id_half/manifest.json").is_file():
        return False
    return True


def prepare_v4_v5_caches(
    export: Path,
    dense_cloud: Path,
    output: Path,
    *,
    raw_cloud: Path | None = None,
    scan_poses: Path | None = None,
    ba_landmarks: Path | None = None,
    glass_zones: Path | None = None,
    scale: float = 1.0,
    workers: int = 8,
    force: bool = False,
) -> dict:
    started = time.perf_counter()
    if abs(float(scale) - 1.0) > 1e-6:
        raise ValueError(
            f"V4/V5 upstream caches require scale=1.0 (got {scale}); progressive multi-resolution is handled inside train_3dgut.py"
        )
    export = export.resolve()
    dense_cloud = dense_cloud.resolve()
    output = output.resolve()
    raw_cloud = raw_cloud.resolve() if (raw_cloud is not None and raw_cloud.is_file()) else dense_cloud
    scan_poses = scan_poses.resolve() if (scan_poses is not None and scan_poses.is_file()) else None
    ba_landmarks = ba_landmarks.resolve() if (ba_landmarks is not None and ba_landmarks.is_dir()) else None
    active_glass = glass_zones.resolve() if _has_active_glass_zones(glass_zones) else None

    if not dense_cloud.is_file():
        raise FileNotFoundError(f"Dense cloud not found: {dense_cloud}")

    fp = compute_fingerprint(
        export,
        dense_cloud,
        raw_cloud=raw_cloud,
        scan_poses=scan_poses,
        ba_landmarks=ba_landmarks,
        glass_zones=active_glass,
        scale=scale,
    )
    manifest_path = output / "manifest.json"
    if not force and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text())
            if existing.get("fingerprint") == fp and _manifest_outputs_valid(existing):
                _emit(dict(stage="v4_v5_prep", step="cached", progress=1.0, manifest=str(manifest_path)))
                return existing
        except (OSError, ValueError, TypeError):
            pass

    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCRIPTS) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    timings: dict[str, float] = {}
    images_txt = export / "sparse/0/images.txt"

    # 1. Free space (requires deskewed scans + scan poses)
    free_space_path: Path | None = None
    deskewed_dir = export / "info/deskewed_scans"
    effective_poses = scan_poses or (deskewed_dir / "scans.txt" if (deskewed_dir / "scans.txt").is_file() else None)
    if deskewed_dir.is_dir() and effective_poses is not None and effective_poses.is_file():
        t0 = time.perf_counter()
        _emit(dict(stage="v4_v5_prep", step="free_space", completed=0, total=7))
        fs_out = output / "free-space.npz"
        _run_py(
            "gut_free_space.py",
            ["--export", str(export), "--poses", str(effective_poses), "--cloud", str(raw_cloud), "--output", str(fs_out)],
            env,
        )
        free_space_path = fs_out
        timings["free_space_sec"] = round(time.perf_counter() - t0, 2)

    # 2. Oriented 4 cm planar surface grid
    t0 = time.perf_counter()
    _emit(dict(stage="v4_v5_prep", step="surface_grid", completed=1, total=7))
    sg_out = output / "surface-grid-4cm-oriented.npz"
    _run_py(
        "build_surface_grid.py",
        [str(dense_cloud), str(sg_out), "--voxel", "0.04", "--cameras", str(images_txt)],
        env,
    )
    timings["surface_grid_sec"] = round(time.perf_counter() - t0, 2)

    # 3. 5 cm distance grid (used by see-through LiDAR depth filter)
    t0 = time.perf_counter()
    _emit(dict(stage="v4_v5_prep", step="distance_grid", completed=2, total=7))
    dg_out = output / "distance-grid-5cm.npz"
    _run_py("build_distance_grid.py", [str(dense_cloud), str(dg_out), "--voxel", "0.05"], env)
    timings["distance_grid_sec"] = round(time.perf_counter() - t0, 2)

    # 4. Optional glass-zone masking
    cloud_for_planes = dense_cloud
    sg_active = sg_out
    fs_active = free_space_path
    if active_glass is not None:
        t0 = time.perf_counter()
        _emit(dict(stage="v4_v5_prep", step="apply_glass_zones", completed=3, total=7))
        glass_args = ["--zones", str(active_glass), "--output-dir", str(output), "--cloud", str(dense_cloud), "--surface-grid", str(sg_out)]
        if free_space_path is not None:
            glass_args += ["--free-space", str(free_space_path)]
        _run_py("apply_glass_zones.py", glass_args, env)
        if (output / "dense-cloud-noglass.ply").is_file():
            cloud_for_planes = output / "dense-cloud-noglass.ply"
        if (output / "surface-grid-4cm-oriented-noglass.npz").is_file():
            sg_active = output / "surface-grid-4cm-oriented-noglass.npz"
        if (output / "free-space-noglass.npz").is_file():
            fs_active = output / "free-space-noglass.npz"
        timings["glass_zones_sec"] = round(time.perf_counter() - t0, 2)

    # 5. Dense LiDAR camera-Z cache + see-through LoS filter
    t0 = time.perf_counter()
    _emit(dict(stage="v4_v5_prep", step="lidar_depth", completed=4, total=7))
    lidar_depth_raw = output / "lidar-depth"
    for stale_dir in [lidar_depth_raw, *output.glob(f".{lidar_depth_raw.name}.staging*")]:
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    _run_py(
        "build_lidar_depth.py",
        ["--dataset", str(export), "--cloud", str(raw_cloud), "--output", str(lidar_depth_raw), "--scale", str(scale)],
        env,
    )
    lidar_depth_active = lidar_depth_raw
    if free_space_path is not None and dg_out.is_file():
        lidar_depth_losfree = output / "lidar-depth-losfree"
        for stale_dir in [lidar_depth_losfree, *output.glob(f"{lidar_depth_losfree.name}.partial*")]:
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        _run_py(
            "filter_lidar_seethrough.py",
            [
                "--dataset", str(export),
                "--cache", str(lidar_depth_raw),
                "--free-space", str(free_space_path),
                "--distance-grid", str(dg_out),
                "--output", str(lidar_depth_losfree),
            ],
            env,
        )
        lidar_depth_active = lidar_depth_losfree
    timings["lidar_depth_sec"] = round(time.perf_counter() - t0, 2)

    # 6. Plan A+ BA landmark cleaning (when BA landmarks + sparse depth-cache exist)
    dataset_active = export
    depth_cache_active: Path | None = None
    lmclean_report: dict | None = None
    if ba_landmarks is not None and (ba_landmarks / "points3D.ply").is_file() and (ba_landmarks / "depth-cache/manifest.json").is_file():
        t0 = time.perf_counter()
        _emit(dict(stage="v4_v5_prep", step="clean_ba_landmarks", completed=5, total=7))
        lmclean_dir = output / "lmclean"
        clean_args = [
            "--export", str(export),
            "--landmarks-ply", str(ba_landmarks / "points3D.ply"),
            "--depth-cache", str(ba_landmarks / "depth-cache"),
            "--lidar-cloud", str(raw_cloud),
            "--lidar-depth", str(lidar_depth_raw),
            "--output", str(lmclean_dir),
            "--workers", str(workers),
        ]
        if free_space_path is not None:
            clean_args += ["--free-space", str(free_space_path)]
        if active_glass is not None:
            clean_args += ["--glass-zones", str(active_glass)]
        _run_py("clean_ba_landmarks.py", clean_args, env)
        dataset_view = output / "dataset"
        _build_dataset_view(export, lmclean_dir / "points3D.ply", dataset_view)
        dataset_active = dataset_view
        depth_cache_active = lmclean_dir / "depth-cache"
        if (lmclean_dir / "report.json").is_file():
            lmclean_report = json.loads((lmclean_dir / "report.json").read_text())
        timings["lmclean_sec"] = round(time.perf_counter() - t0, 2)

    # 7. LiDAR architectural planes v2 (3D + half-res 2D plane IDs)
    t0 = time.perf_counter()
    _emit(dict(stage="v4_v5_prep", step="lidar_planes_v2", completed=6, total=7))
    planes_dir = output / "lidar-planes-v2"
    if planes_dir.exists():
        shutil.rmtree(planes_dir)
    plane_args = [
        "--sg", str(sg_active),
        "--cloud", str(cloud_for_planes),
        "--raw-cloud", str(raw_cloud),
        "--depth-dir", str(lidar_depth_active),
        "--out-dir", str(planes_dir),
        "--build-2d",
        "--workers", str(workers),
    ]
    if active_glass is not None:
        plane_args += ["--glass", str(active_glass)]
    _run_py("build_lidar_planes_v2.py", plane_args, env)
    timings["lidar_planes_v2_sec"] = round(time.perf_counter() - t0, 2)

    manifest = dict(
        schema="scanner_v4_v5_prep_v1",
        fingerprint=fp,
        artifacts=dict(
            dataset=str(dataset_active),
            init_cloud=str(raw_cloud),
            depth_cache=str(depth_cache_active) if depth_cache_active else None,
            lidar_depth=str(lidar_depth_active),
            lidar_depth_raw=str(lidar_depth_raw),
            surface_grid=str(sg_active),
            distance_grid=str(dg_out),
            free_space=str(fs_active) if fs_active else None,
            glass_zones=str(active_glass) if active_glass else None,
            lidar_planes_dir=str(planes_dir),
        ),
        has_ba_landmarks=depth_cache_active is not None,
        has_free_space=fs_active is not None,
        has_glass_zones=active_glass is not None,
        lmclean_summary=(
            {k: lmclean_report.get(k) for k in ("landmarks", "kept", "kept_pct", "targets", "unmatched")}
            if lmclean_report
            else None
        ),
        timings=timings,
        total_seconds=round(time.perf_counter() - started, 2),
    )
    tmp_man = manifest_path.with_suffix(".tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    tmp_man.replace(manifest_path)
    _emit(dict(stage="v4_v5_prep", step="done", completed=7, total=7, manifest=str(manifest_path), total_seconds=manifest["total_seconds"]))
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--dense-cloud", type=Path, required=True, help="Colored or denoised dense LiDAR cloud (.ply)")
    p.add_argument("--output", type=Path, required=True, help="Cache output directory")
    p.add_argument("--raw-cloud", type=Path, default=None, help="Full registered dense cloud before unobserved drop")
    p.add_argument("--scan-poses", type=Path, default=None, help="Registered scan poses (.scans.txt)")
    p.add_argument("--ba-landmarks", type=Path, default=None, help="BA landmarks dir (default: <export>/ba_landmarks if present)")
    p.add_argument("--glass-zones", type=Path, default=None, help="Optional glass-zones.json")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    ba_lm = args.ba_landmarks or (args.export / "ba_landmarks" if (args.export / "ba_landmarks").is_dir() else None)
    prepare_v4_v5_caches(
        args.export,
        args.dense_cloud,
        args.output,
        raw_cloud=args.raw_cloud,
        scan_poses=args.scan_poses,
        ba_landmarks=ba_lm,
        glass_zones=args.glass_zones,
        scale=args.scale,
        workers=args.workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
