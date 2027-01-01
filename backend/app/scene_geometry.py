"""场景几何：实测场景网格定位与地面平面拟合。

FAST-LIVO2 的 ``gravity_align_en`` 是关闭的，所以 LIO 世界系的上方向取决于设备
开机时的姿态，不保证竖直。任何要把重建结果摆进真实世界的下游（Avatar 站位、
物理碰撞、场景摆平）都需要先知道地面在哪、朝哪，这里把这件事算出来。

只依赖 numpy，不引入新的后端依赖。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: 候选地面平面的法线与 LIO ``+Z`` 的最大夹角。MID360 通常大致水平安装，
#: 因此地面法线不会偏离 ``±Z`` 太多；这个约束能防止把大面积的墙面误判成地面。
MAX_GROUND_TILT_DEG = 45.0


class SceneGeometryError(RuntimeError):
    """点云或网格无法解析。"""


# --------------------------------------------------------------------------
# PCD
# --------------------------------------------------------------------------

_PCD_NUMPY_TYPE = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("U", 1): "<u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("I", 1): "<i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
}


def read_pcd_xyz(path: Path, max_points: int | None = None) -> np.ndarray:
    """读取 PCD 的 xyz，返回 ``(N, 3) float32``。

    只支持 FAST-LIVO2 实际写出的两种排布：``DATA binary`` 与 ``DATA ascii``。
    压缩格式（binary_compressed）会显式报错而不是给出错误的坐标。
    """
    with path.open("rb") as handle:
        header: dict[str, str] = {}
        while True:
            raw = handle.readline()
            if not raw:
                raise SceneGeometryError(f"PCD 头部不完整: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition(" ")
            header[key.upper()] = value.strip()
            if key.upper() == "DATA":
                break

        fields = header.get("FIELDS", "").split()
        sizes = [int(v) for v in header.get("SIZE", "").split()]
        types = header.get("TYPE", "").split()
        counts = [int(v) for v in header.get("COUNT", "").split()] or [1] * len(fields)
        layout = header.get("DATA", "").lower()
        total = int(header.get("POINTS") or 0) or (
            int(header.get("WIDTH", 0)) * int(header.get("HEIGHT", 1))
        )

        if not {"x", "y", "z"} <= set(fields):
            raise SceneGeometryError(f"PCD 缺少 xyz 字段: {path}")
        if layout == "binary_compressed":
            raise SceneGeometryError(f"不支持 binary_compressed 的 PCD: {path}")

        if layout == "ascii":
            columns = [fields.index(axis) for axis in ("x", "y", "z")]
            rows = np.loadtxt(handle, usecols=columns, dtype=np.float32, max_rows=total or None)
            points = np.atleast_2d(rows)
        elif layout == "binary":
            dtype_fields = []
            for name, size, kind, count in zip(fields, sizes, types, counts):
                key = (kind.upper(), size)
                if key not in _PCD_NUMPY_TYPE:
                    raise SceneGeometryError(f"PCD 字段类型不支持: {name} {kind}{size}")
                dtype_fields.append((name, _PCD_NUMPY_TYPE[key], (count,) if count > 1 else ()))
            record = np.dtype(dtype_fields)
            buffer = np.frombuffer(handle.read(record.itemsize * total), dtype=record, count=total)
            points = np.stack(
                [buffer["x"].astype(np.float32).reshape(-1),
                 buffer["y"].astype(np.float32).reshape(-1),
                 buffer["z"].astype(np.float32).reshape(-1)],
                axis=1,
            )
        else:
            raise SceneGeometryError(f"未知的 PCD DATA 布局: {layout!r}")

    points = points[np.isfinite(points).all(axis=1)]
    if points.size == 0:
        raise SceneGeometryError(f"PCD 中没有有效点: {path}")
    if max_points is not None and len(points) > max_points:
        stride = len(points) // max_points + 1
        points = points[::stride]
    return np.ascontiguousarray(points, dtype=np.float32)


# --------------------------------------------------------------------------
# 地面平面
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundPlane:
    """地面平面。满足 ``normal · x + offset = 0``，``normal`` 指向场景内部（上方）。"""

    normal: tuple[float, float, float]
    offset: float
    inliers: int
    total: int
    tilt_deg: float

    @property
    def inlier_ratio(self) -> float:
        return self.inliers / self.total if self.total else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "normal": list(self.normal),
            "offset": self.offset,
            "inliers": self.inliers,
            "total": self.total,
            "inlier_ratio": self.inlier_ratio,
            "tilt_deg": self.tilt_deg,
        }


def _refine_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """对内点做最小二乘平面拟合，返回单位法线与偏移。"""
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vh[-1]
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        raise SceneGeometryError("平面拟合退化")
    normal = normal / norm
    return normal, float(-normal @ centroid)


def lowest_point_candidates(
    points: np.ndarray,
    cell_size: float = 1.0,
    percentile: float = 5.0,
) -> np.ndarray:
    """按 XY 栅格取每格的最低点，作为地面候选。

    直接对整片点云做 RANSAC 在大场景里不可靠：屋顶、树冠、墙面上部都是大面积
    平面，内点数可能超过真正的地面。先按栅格取最低点，把候选集压到贴地的那一层，
    再拟合就稳定得多。这是地面提取的标准做法。

    每格取 ``percentile`` 分位而不是严格最小值，避免被单个下穿的噪声点带偏。
    """
    if cell_size <= 0:
        raise SceneGeometryError("cell_size 必须为正")
    keys = np.floor(points[:, :2] / cell_size).astype(np.int64)
    # 把二维格坐标压成一维键，再按 (键, 高度) 排序，每个键的头部即该格最低点。
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.lexsort((points[:, 2], inverse))
    sorted_cells = inverse[order]
    boundaries = np.flatnonzero(np.diff(sorted_cells)) + 1
    groups = np.split(order, boundaries)

    picked: list[int] = []
    for group in groups:
        if group.size == 0:
            continue
        index = min(int(group.size * percentile / 100.0), group.size - 1)
        picked.append(int(group[index]))
    if len(picked) < 3:
        raise SceneGeometryError("地面候选点不足，场景可能过小或点云过稀")
    return points[np.asarray(picked, dtype=np.int64)]


def fit_ground_plane(
    points: np.ndarray,
    distance_threshold: float = 0.05,
    iterations: int = 600,
    max_tilt_deg: float = MAX_GROUND_TILT_DEG,
    cell_size: float = 1.0,
    seed: int = 0,
) -> GroundPlane:
    """RANSAC 拟合地面平面。

    ``distance_threshold`` 默认 5cm，与 scanner 解析阶段的点云体素尺寸同量级。

    只接受法线与 LIO ``±Z`` 夹角在 ``max_tilt_deg`` 以内的平面。注意
    ``gravity_align_en`` 关闭时 LIO ``+Z`` 只是设备开机时的上方向，真实地面相对
    它可以有明显倾角，所以这个上限放得比较宽，只用来排除墙面。

    返回的 ``inliers`` / ``total`` 是相对地面候选点集统计的，不是整片点云；
    ``inlier_ratio`` 偏低说明候选层本身不平（多层地面、坡地、植被），此时应人工
    确认结果。
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    if len(points) < 3:
        raise SceneGeometryError("点数不足，无法拟合平面")

    candidates = lowest_point_candidates(points, cell_size=cell_size)
    rng = np.random.default_rng(seed)
    cos_limit = np.cos(np.deg2rad(max_tilt_deg))
    best: tuple[int, float, np.ndarray, float] | None = None

    for _ in range(iterations):
        sample = candidates[rng.choice(len(candidates), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        if abs(normal[2]) < cos_limit:
            continue
        offset = float(-normal @ sample[0])
        mask = np.abs(candidates @ normal + offset) <= distance_threshold
        inliers = int(mask.sum())
        if inliers < 3:
            continue
        height = float(candidates[mask].mean(axis=0)[2])
        if best is None or (inliers, -height) > (best[0], -best[1]):
            best = (inliers, height, normal, offset)

    if best is None:
        raise SceneGeometryError(
            f"未找到法线与 ±Z 夹角在 {max_tilt_deg}° 内的平面，"
            "场景可能没有可见地面，或设备开机姿态过于倾斜"
        )

    _, _, normal, offset = best
    # 用内点重新拟合一次，RANSAC 的三点解噪声较大。
    mask = np.abs(candidates @ normal + offset) <= distance_threshold
    normal, offset = _refine_plane(candidates[mask])

    # 法线朝向：地面之上才有点，因此让多数点落在法线正侧。整片点云比候选集更可靠。
    if float(np.sum(points @ normal + offset > 0)) < len(points) / 2:
        normal, offset = -normal, -offset

    inliers = int((np.abs(candidates @ normal + offset) <= distance_threshold).sum())
    tilt = float(np.rad2deg(np.arccos(np.clip(abs(normal[2]), -1.0, 1.0))))
    return GroundPlane(
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        offset=float(offset),
        inliers=inliers,
        total=len(candidates),
        tilt_deg=tilt,
    )


def resolve_scene_mesh(job_root: Path) -> Path | None:
    """定位显式导出的实测场景三角网格。"""
    exported = job_root / "model" / "mesh" / "scene_mesh.ply"
    if exported.is_file():
        return exported
    return None


def resolve_ground_cloud(job_root: Path) -> Path | None:
    """定位用于拟合地面的点云，优先下采样点云。"""
    for name in ("all_downsampled_points.pcd", "all_raw_points.pcd"):
        candidate = job_root / "point_clouds" / name
        if candidate.is_file():
            return candidate
    return None
