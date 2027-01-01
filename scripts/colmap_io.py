#!/usr/bin/env python3
"""COLMAP pose, camera-rig extrinsic, and measured-depth validation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qx * qz + 2 * qw * qy],
            [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
            [2 * qx * qz - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Shepperd method -> [qw, qx, qy, qz]."""
    R = R[:3, :3]
    trace = float(np.trace(R))
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if q[0] < 0:
        q = -q
    return q


def pose_w2c_from_qvec_t(qw, qx, qy, qz, tx, ty, tz) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = qvec_to_rotmat(qw, qx, qy, qz)
    T[:3, 3] = [tx, ty, tz]
    return T


def c2w_to_w2c_qvec_t(T_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T_w2c = np.linalg.inv(T_c2w)
    q = rotmat_to_qvec(T_w2c[:3, :3])
    t = T_w2c[:3, 3]
    return q, t


def _camera_c2w(entry: dict) -> np.ndarray:
    return np.linalg.inv(
        pose_w2c_from_qvec_t(
            entry["qw"],
            entry["qx"],
            entry["qy"],
            entry["qz"],
            entry["tx"],
            entry["ty"],
            entry["tz"],
        )
    )


def parse_colmap_images_txt(path: Path) -> list[dict]:
    """Parse COLMAP images.txt (or depths.txt) entries."""
    entries: list[dict] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        try:
            image_id = int(parts[0])
        except ValueError:
            continue
        entries.append(
            {
                "id": image_id,
                "qw": float(parts[1]),
                "qx": float(parts[2]),
                "qy": float(parts[3]),
                "qz": float(parts[4]),
                "tx": float(parts[5]),
                "ty": float(parts[6]),
                "tz": float(parts[7]),
                "camera_id": int(parts[8]),
                "name": parts[9],
            }
        )
        if i < len(lines):
            nxt = lines[i].strip()
            if not nxt:
                i += 1
            else:
                head = nxt.split()[0]
                if not head.isdigit():
                    i += 1
    return entries


def load_rig_extrinsics(info: Path) -> dict[int, np.ndarray]:
    path = info / "camera_rig.json"
    if not path.is_file():
        return {}
    rig = json.loads(path.read_text())
    if rig.get("schema") != "scanner_camera_rig_v1":
        raise ValueError("Unsupported camera rig schema")
    result = {}
    for camera_id, camera in rig["cameras"].items():
        transform = np.asarray(camera["T_camera_lidar"], dtype=np.float64)
        if (
            transform.shape != (4, 4)
            or not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(transform[:3, :3]) < 0
        ):
            raise ValueError(f"Invalid rig extrinsic for camera {camera_id}")
        result[int(camera_id)] = transform
    if not result:
        raise ValueError("Camera rig contains no calibrated cameras")
    return result


def validate_required_depths(export: Path) -> dict | None:
    """Fail closed for exports that explicitly require measured scan depths."""
    path = export / "info/depth_source.json"
    extraction = export / "info/extraction.json"
    required = (
        extraction.is_file()
        and json.loads(extraction.read_text()).get("depth_source") == "fast_livo_imu_deskewed_packets"
    )
    poses = export / "sparse/0/depths.txt"
    if poses.is_file():
        with poses.open() as stream:
            required = required or "From FAST-LIVO2 deskewed scans" in stream.read(2048)
    if not path.is_file():
        if required:
            raise ValueError("Required real-depth source report is missing; re-extract the bag")
        return None
    report = json.loads(path.read_text())
    if not report.get("required") and not required:
        return None
    if report.get("schema") != "scanner_real_depth_v1" or report.get("source") != "fast_livo_imu_deskewed_packets":
        raise ValueError("Invalid required real-depth source report")
    images = parse_colmap_images_txt(export / "sparse/0/images.txt")
    depths = parse_colmap_images_txt(export / "sparse/0/depths.txt")
    frames = report.get("frames", [])
    if not images or len(images) != len(depths) or len(frames) != len(images) or report.get("images") != len(images):
        raise ValueError("Required real depths are incomplete; map-slice fallback is disabled")
    for image, depth, frame in zip(images, depths, frames):
        depth_path = export / "depths" / depth["name"]
        if frame["image"] != image["name"] or frame["depth"] != depth["name"] or not depth_path.is_file():
            raise ValueError("Required real-depth frame/file mismatch; map-slice fallback is disabled")
        if (
            frame["points"] < report["limits"]["min_points"]
            or frame["time_residual_sec"] > report["limits"]["max_time_residual_sec"]
        ):
            raise ValueError("Required real-depth quality limits were exceeded")
        with depth_path.open("rb") as stream:
            header = stream.read(1024).decode("ascii", errors="ignore")
        if f"element vertex {frame['points']}\n" not in header:
            raise ValueError(f"Real-depth point count disagrees with report: {depth_path}")
    return report
