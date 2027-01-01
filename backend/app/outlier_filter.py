"""融合点云离群点剔除（统计 / 半径）。"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

Method = Literal["statistical", "radius"]


def _parse_ascii_xyzrgb(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """读取 ascii PLY 的 xyz(+可选法线)+rgb。返回 positions(N,3), extras(N,K), prop_names, header_prefix。"""
    raw = path.read_bytes()
    header_end = raw.find(b"end_header\n")
    eol = b"\n"
    if header_end < 0:
        header_end = raw.find(b"end_header\r\n")
        if header_end < 0:
            raise ValueError("invalid PLY")
        eol = b"\r\n"
        data_offset = header_end + len(b"end_header\r\n")
    else:
        data_offset = header_end + len(b"end_header\n")

    header = raw[:data_offset].decode("ascii", errors="replace")
    if "format ascii" not in header:
        raise ValueError("离群点剔除目前仅支持 ascii PLY（融合点云 points3D.ply）")

    props: list[str] = []
    vertex_count = 0
    in_vertex = False
    for line in header.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "element" and parts[1] == "vertex":
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts[0] == "element":
            in_vertex = False
        elif parts[0] == "property" and in_vertex and parts[1] != "list":
            props.append(parts[2])

    try:
        ix, iy, iz = props.index("x"), props.index("y"), props.index("z")
    except ValueError as exc:
        raise ValueError("PLY 缺少 x/y/z") from exc

    body = raw[data_offset:].decode("utf-8", errors="replace").splitlines()
    rows: list[list[float]] = []
    for line in body:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < len(props):
            continue
        try:
            rows.append([float(p) for p in parts[: len(props)]])
        except ValueError:
            continue
        if len(rows) >= vertex_count:
            break

    if not rows:
        raise ValueError("PLY 无有效顶点")

    arr = np.asarray(rows, dtype=np.float64)
    xyz = arr[:, [ix, iy, iz]]
    other_idx = [i for i in range(len(props)) if i not in (ix, iy, iz)]
    extras = arr[:, other_idx] if other_idx else np.zeros((len(arr), 0), dtype=np.float64)
    other_names = [props[i] for i in other_idx]
    return xyz, extras, other_names, header


def _write_ascii_xyzrgb(
    path: Path,
    xyz: np.ndarray,
    extras: np.ndarray,
    extra_names: list[str],
) -> None:
    n = len(xyz)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        for name in extra_names:
            # 法线用 float，颜色用 uchar
            if name in ("red", "green", "blue"):
                f.write(f"property uchar {name}\n")
            else:
                f.write(f"property float {name}\n")
        f.write("end_header\n")
        color_idx = {name: i for i, name in enumerate(extra_names) if name in ("red", "green", "blue")}
        for i in range(n):
            x, y, z = xyz[i]
            parts = [f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"]
            for j, name in enumerate(extra_names):
                val = extras[i, j]
                if name in color_idx:
                    parts.append(str(int(np.clip(round(val), 0, 255))))
                else:
                    parts.append(f"{val:.6f}")
            f.write(" ".join(parts) + "\n")


def statistical_outlier_mask(
    xyz: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> np.ndarray:
    """返回 keep mask。使用 kNN 平均距离 + 均值/标准差阈值。"""
    from scipy.spatial import cKDTree

    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=bool)
    k = int(max(1, min(nb_neighbors, n - 1)))
    if n <= k + 1:
        return np.ones(n, dtype=bool)

    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=k + 1, workers=-1)
    # dists[:, 0] 是自身距离 0
    mean_dist = dists[:, 1:].mean(axis=1)
    global_mean = float(mean_dist.mean())
    global_std = float(mean_dist.std())
    thresh = global_mean + float(std_ratio) * global_std
    return mean_dist <= thresh


def radius_outlier_mask(
    xyz: np.ndarray,
    radius: float = 0.15,
    min_neighbors: int = 5,
) -> np.ndarray:
    """半径内邻居数不足则剔除。"""
    from scipy.spatial import cKDTree

    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if radius <= 0:
        raise ValueError("radius 必须 > 0")
    tree = cKDTree(xyz)
    counts = tree.query_ball_point(xyz, r=float(radius), return_length=True, workers=-1)
    # counts 含自身，所以阈值用 min_neighbors+1
    return np.asarray(counts, dtype=np.int32) >= (int(min_neighbors) + 1)


def filter_init_cloud_outliers(
    ply_path: Path,
    *,
    method: Method = "statistical",
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    radius: float = 0.15,
    min_neighbors: int = 5,
    backup: bool = True,
) -> dict[str, Any]:
    """原地过滤 points3D.ply，返回统计信息。"""
    if not ply_path.is_file():
        raise FileNotFoundError(str(ply_path))

    xyz, extras, extra_names, _header = _parse_ascii_xyzrgb(ply_path)
    input_count = int(len(xyz))

    if method == "statistical":
        keep = statistical_outlier_mask(xyz, nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    elif method == "radius":
        keep = radius_outlier_mask(xyz, radius=radius, min_neighbors=min_neighbors)
    else:
        raise ValueError(f"未知 method: {method}")

    removed = int((~keep).sum())
    kept = int(keep.sum())
    if kept == 0:
        raise RuntimeError("剔除后无剩余点，请放宽参数")

    backup_path: str | None = None
    if backup:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_file = ply_path.with_name(f"points3D_before_outlier_{stamp}.ply")
        shutil.copy2(ply_path, backup_file)
        backup_path = str(backup_file)

    _write_ascii_xyzrgb(ply_path, xyz[keep], extras[keep], extra_names)

    return {
        "method": method,
        "input_count": input_count,
        "output_count": kept,
        "removed": removed,
        "backup_path": backup_path,
        "params": {
            "nb_neighbors": nb_neighbors,
            "std_ratio": std_ratio,
            "radius": radius,
            "min_neighbors": min_neighbors,
        },
    }
