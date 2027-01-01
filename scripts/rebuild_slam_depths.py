#!/usr/bin/env python3
"""Rebuild per-image LiDAR depths from recorded world clouds and final camera poses."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--extract-script", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=80000)
    return parser.parse_args()


def load_extract_module(path: Path):
    spec = importlib.util.spec_from_file_location("scanner_extract_to_share", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载解析模块: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    export = args.export.resolve()
    frames = export / "_fast_livo_work" / "slam_frames"
    calibration = export / "info" / "calibration.yaml"
    images_txt = export / "sparse" / "0" / "images.txt"
    lio_images_txt = export / "sparse" / "0" / "images_lio.txt"
    if not frames.is_dir() or not any(frames.glob("*.db3")):
        print("没有 slam_frames，跳过 depth 重建")
        return
    for required in (calibration, images_txt):
        if not required.is_file():
            raise FileNotFoundError(required)

    extract = load_extract_module(args.extract_script.resolve())
    calib = extract.load_calibration(calibration)
    entries = extract.parse_colmap_images_txt(images_txt)
    lio_entries = (
        extract.parse_colmap_images_txt(lio_images_txt)
        if lio_images_txt.is_file()
        else entries
    )
    timestamps = extract.read_export_image_timestamps(export)
    if len(entries) != len(timestamps):
        raise RuntimeError(
            f"相机位姿/时间戳数量不一致: poses={len(entries)}, timestamps={len(timestamps)}"
        )
    if len(lio_entries) != len(entries):
        raise RuntimeError(
            f"LIO/最终相机位姿数量不一致: lio={len(lio_entries)}, final={len(entries)}"
        )
    T_B_L, _T_B_C = extract.calibration_body_extrinsics(calib)
    # Scanner calibration stores lidar_leftcamera as T_L_C (lidar <- camera),
    # while export_slam_depths_from_bag expects T_C_L (camera <- lidar).
    # The camera/LiDAR quality report calls this the
    # ``inverse_calibration_matrix`` convention.
    T_L_C = extract.matrix_from_opencv_yaml(
        calib["extrinsic"]["lidar_leftcamera"]
    )
    T_C_L = np.linalg.inv(T_L_C)
    # /cloud_registered is expressed in the original LIO world. Recover the
    # physical scan in the LiDAR sensor frame with the immutable LIO camera pose.
    # Applying a repaired camera pose directly to those world points would mix
    # two world frames and can discard most of the scan as out-of-range.
    count = extract.export_slam_depths_from_bag(
        frames,
        export,
        T_B_L=T_B_L,
        time_tol=0.05,
        max_points=args.max_points,
        target_timestamps=timestamps,
        target_time_offset=float(calib.get("IMG_time_offset", 0.0)),
        camera_entries=lio_entries,
        T_C_L=T_C_L,
    )
    if count != len(entries):
        raise RuntimeError(
            f"逐帧 LiDAR 点数量不足: depths={count}, camera_poses={len(entries)}"
        )

    # The local PLY coordinates above remain the real LiDAR measurements. Only
    # rewrite their W2L poses so camera and LiDAR share the repaired body motion:
    # T_C_L = T_C_W @ inverse(T_L_W), hence T_L_W = inverse(T_C_L) @ T_C_W.
    depth_lines = [
        "# Depth list with two lines of data per depth:",
        "#   DEPTH_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   (empty line)",
        f"# Number of depths: {count}",
        "# Local points recovered with original LIO; poses follow repaired camera motion",
        "# Poses: lidar world-to-sensor (COLMAP W2C)",
    ]
    for index, entry in enumerate(entries, start=1):
        T_C_W = np.eye(4, dtype=np.float64)
        T_C_W[:3, :3] = extract._qvec_to_rotmat(
            entry["qw"], entry["qx"], entry["qy"], entry["qz"]
        )
        T_C_W[:3, 3] = [entry["tx"], entry["ty"], entry["tz"]]
        T_L_W = np.linalg.inv(T_C_L) @ T_C_W
        q = extract._rotmat_to_qvec(T_L_W[:3, :3])
        t = T_L_W[:3, 3]
        depth_lines.append(
            f"{index} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
            f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 {index:05d}.ply"
        )
        depth_lines.append("")
    (export / "sparse" / "0" / "depths.txt").write_text(
        "\n".join(depth_lines) + "\n", encoding="utf-8"
    )
    print(f"按最终相机位姿重建 depth 完成: {count} 帧")


if __name__ == "__main__":
    main()
