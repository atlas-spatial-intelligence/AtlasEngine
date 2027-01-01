"""读取解析阶段导出的 COLMAP points3D.ply（多为 ascii）。"""

from __future__ import annotations

from pathlib import Path


def resolve_init_cloud(job_root: Path) -> Path | None:
    ply = job_root / "export" / "sparse" / "0" / "points3D.ply"
    if ply.is_file() and ply.stat().st_size > 200:
        return ply
    return None


def sample_xyzrgb(path: Path, limit: int = 120_000) -> dict:
    """采样 xyz + rgb，返回供前端 Three.js 使用的扁平数组。"""
    limit = max(1000, min(limit, 2_000_000))
    raw = path.read_bytes()
    # ascii or binary
    header_end = raw.find(b"end_header\n")
    if header_end < 0:
        header_end = raw.find(b"end_header\r\n")
        if header_end < 0:
            raise ValueError("invalid PLY")
        data_offset = header_end + len(b"end_header\r\n")
    else:
        data_offset = header_end + len(b"end_header\n")

    header = raw[:data_offset].decode("ascii", errors="replace")
    props: list[str] = []
    vertex_count = 0
    in_vertex = False
    is_ascii = "format ascii" in header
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

    if vertex_count <= 0:
        raise ValueError("empty PLY")

    try:
        ix, iy, iz = props.index("x"), props.index("y"), props.index("z")
    except ValueError as exc:
        raise ValueError("PLY 缺少 x/y/z") from exc

    has_rgb = all(n in props for n in ("red", "green", "blue"))
    ir = props.index("red") if has_rgb else -1
    ig = props.index("green") if has_rgb else -1
    ib = props.index("blue") if has_rgb else -1

    step = max(1, vertex_count // limit)
    positions: list[float] = []
    colors: list[float] = []
    sampled = 0

    if is_ascii:
        text = raw[data_offset:].decode("utf-8", errors="replace")
        for i, line in enumerate(text.splitlines()):
            if i % step != 0:
                continue
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                x, y, z = float(parts[ix]), float(parts[iy]), float(parts[iz])
            except (ValueError, IndexError):
                continue
            positions.extend((x, y, z))
            if has_rgb and len(parts) > max(ir, ig, ib):
                try:
                    r = float(parts[ir]) / 255.0
                    g = float(parts[ig]) / 255.0
                    b = float(parts[ib]) / 255.0
                except (ValueError, IndexError):
                    r = g = b = 0.7
            else:
                r = g = b = 0.7
            colors.extend((r, g, b))
            sampled += 1
            if sampled >= limit:
                break
    else:
        # binary_little_endian：仅支持常见 float xyz + uchar rgb
        import struct

        type_size = {
            "char": 1,
            "uchar": 1,
            "short": 2,
            "ushort": 2,
            "int": 4,
            "uint": 4,
            "float": 4,
            "double": 8,
        }
        # re-parse types
        prop_types: list[tuple[str, str]] = []
        in_vertex = False
        for line in header.splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "element" and parts[1] == "vertex":
                in_vertex = True
            elif parts[0] == "element":
                in_vertex = False
            elif parts[0] == "property" and in_vertex and parts[1] != "list":
                prop_types.append((parts[1], parts[2]))
        stride = sum(type_size[t] for t, _ in prop_types)
        names = [n for _, n in prop_types]
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        offs: list[int] = []
        off = 0
        for t, _ in prop_types:
            offs.append(off)
            off += type_size[t]
        ox, oy, oz = offs[ix], offs[iy], offs[iz]
        has_rgb = all(n in names for n in ("red", "green", "blue"))
        or_, og, ob = (offs[names.index(n)] for n in ("red", "green", "blue")) if has_rgb else (0, 0, 0)
        data = memoryview(raw)[data_offset:]
        for i in range(0, vertex_count, step):
            base = i * stride
            x = struct.unpack_from("<f", data, base + ox)[0]
            y = struct.unpack_from("<f", data, base + oy)[0]
            z = struct.unpack_from("<f", data, base + oz)[0]
            positions.extend((x, y, z))
            if has_rgb:
                r = data[base + or_] / 255.0
                g = data[base + og] / 255.0
                b = data[base + ob] / 255.0
            else:
                r = g = b = 0.7
            colors.extend((r, g, b))
            sampled += 1
            if sampled >= limit:
                break

    return {
        "count": sampled,
        "total": vertex_count,
        "stride": step,
        "positions": positions,
        "colors": colors,
    }
