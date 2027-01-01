"""Export task-local FAST-LIVO2 raw XYZ/RGB to full-resolution, uncompressed PLY."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np


def resolve_raw_cloud(job_root: Path) -> Path | None:
    # Never use the shared FAST-LIVO Log/PCD directory or a downsampled fallback.
    source = job_root / "point_clouds/all_raw_points.pcd"
    return source if source.is_file() and source.stat().st_size > 0 else None


def resolve_colored_raw_cloud(job_root: Path) -> Path | None:
    """Full cloud coloured from the final views, in model coordinates.

    Prefers the dense filtered cloud built from every deskewed scan (build_dense_cloud.py),
    then the coloured FAST-LIVO2 PCD (colorize_cloud_views.py).
    """
    for name in ("full_points_colored.ply", "raw_points_colored.ply"):
        source = job_root / "point_clouds" / name
        if source.is_file() and source.stat().st_size > 0:
            return source
    return None


def export_raw_cloud_ply(source: Path) -> Path:
    """Repack every XYZ/RGB record without sampling, quantization or transforms.

    FAST-LIVO2 archives PCL binary PointXYZRGB. PCL's rgb may be declared as a
    packed float or uint32; its bits, rather than numeric value, encode RGB.
    Cache by source size/mtime and publish atomically for concurrent downloads.
    """
    stat = source.stat()
    cache = source.parent / ".raw-ply-cache"
    destination = cache / f"v1-{stat.st_size}-{stat.st_mtime_ns}.ply"
    if destination.is_file():
        return destination
    with source.open("rb") as stream:
        header = {}
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError("原始 PCD 头部不完整")
            line = raw.decode("ascii").strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition(" ")
            header[key.upper()] = value.strip()
            if key.upper() == "DATA":
                break
        offset = stream.tell()
    fields = header.get("FIELDS", "").split()
    sizes = header.get("SIZE", "").split()
    types = header.get("TYPE", "").split()
    counts = header.get("COUNT", "1 1 1 1").split()
    if (header.get("DATA") != "binary" or len(fields) != 4
            or set(fields) != {"x", "y", "z", "rgb"}
            or sizes != ["4"] * 4 or counts != ["1"] * 4 or len(types) != 4
            or any(kind not in (("F", "U") if field == "rgb" else ("F",))
                   for field, kind in zip(fields, types))):
        raise ValueError("原始点云导出仅支持 FAST-LIVO2 binary XYZ/RGB PCD")
    total = int(header.get("POINTS", "0"))
    if total <= 0 or stat.st_size - offset != total * 16:
        raise ValueError("原始 PCD 点数与文件长度不一致")
    source_dtype = np.dtype([(name, "<f4" if kind == "F" else "<u4")
                             for name, kind in zip(fields, types)])
    output_dtype = np.dtype([(name, "<f4") for name in ("x", "y", "z")]
                            + [(name, "u1") for name in ("red", "green", "blue")])
    cache.mkdir(exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write((
                "ply\nformat binary_little_endian 1.0\n"
                "comment Full-resolution FAST-LIVO2 raw cloud; original SLAM coordinates\n"
                f"element vertex {total}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii"))
            with source.open("rb") as input_stream:
                input_stream.seek(offset)
                remaining = total
                while remaining:
                    count = min(remaining, 100_000)
                    records = np.fromfile(input_stream, dtype=source_dtype, count=count)
                    if len(records) != count:
                        raise ValueError("读取原始 PCD 时文件被截断")
                    vertices = np.empty(count, dtype=output_dtype)
                    for name in ("x", "y", "z"):
                        vertices[name] = records[name]
                    rgb = records["rgb"].copy().view("<u4")
                    for name, shift in (("red", 16), ("green", 8), ("blue", 0)):
                        vertices[name] = (rgb >> shift) & 255
                    stream.write(vertices.tobytes())
                    remaining -= count
        current = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError("原始点云正在更新，请稍后重试")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


_PLY_TYPES = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1", "short": "<i2", "ushort": "<u2",
              "int16": "<i2", "uint16": "<u2", "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
              "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


def sample_colored_cloud(path: Path, limit: int = 2_000_000) -> tuple[bytes, int, int]:
    """Evenly strided preview of a binary little-endian xyz+rgb PLY.

    Returns ``(payload, count, total)``: ``count`` float32 xyz triplets followed by ``count`` uint8
    rgb triplets, compact enough to stream millions of points to the browser.
    """
    limit = max(1000, min(limit, 5_000_000))
    with path.open("rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("invalid PLY header")
            header += line
    lines = header.decode("ascii", errors="replace").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("only binary little-endian PLY is supported")
    total, fields, in_vertex = 0, [], False
    for line in lines:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            total, in_vertex = int(parts[2]), True
        elif parts and parts[0] == "element":
            in_vertex = False
        elif in_vertex and parts and parts[0] == "property":
            if parts[1] == "list":
                raise ValueError("list properties are not supported")
            fields.append((parts[2], _PLY_TYPES[parts[1]]))
    names = [n for n, _ in fields]
    if not {"x", "y", "z", "red", "green", "blue"} <= set(names):
        raise ValueError("PLY needs x/y/z and red/green/blue")
    if total <= 0:
        raise ValueError("empty PLY")
    v = np.memmap(path, dtype=np.dtype(fields), mode="r", offset=len(header), shape=(total,))
    v = v[:: max(1, -(-total // limit))]
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype("<f4")
    rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)
    return xyz.tobytes() + rgb.tobytes(), len(xyz), total
