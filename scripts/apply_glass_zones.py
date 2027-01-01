#!/usr/bin/env python3
"""Apply optional glass / specular exemption zones (`glass-zones.json`) to V4/V5 LiDAR caches.

Each zone is a vertical slab defined by 2D plan endpoints `e0`, `e1` (+margin at ends),
`+-half_thickness` along its horizontal normal, and height range `y = [y0, y1]`.
Outputs (only generated for inputs that exist):
  <output-dir>/dense-cloud-noglass.ply
  <output-dir>/free-space-noglass.npz
  <output-dir>/surface-grid-4cm-oriented-noglass.npz
  <output-dir>/glass-zones-applied.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def inside_zone(xyz: np.ndarray, zone: dict, half: float = 0.12, margin: float = 0.05) -> np.ndarray:
    e0 = np.array(zone["e0"], dtype=np.float64)
    e1 = np.array(zone["e1"], dtype=np.float64)
    u = e1 - e0
    length = float(np.linalg.norm(u))
    if length < 1e-9:
        return np.zeros(len(xyz), dtype=bool)
    u = u / length
    nrm = np.array([-u[1], u[0]])
    q = xyz[:, [0, 2]] - e0
    t = q @ u
    d = q @ nrm
    return (
        (t > -margin)
        & (t < length + margin)
        & (np.abs(d) < half)
        & (xyz[:, 1] > float(zone["y"][0]))
        & (xyz[:, 1] < float(zone["y"][1]))
    )


def apply_glass_zones(
    zones_path: Path,
    output_dir: Path,
    *,
    cloud_path: Path | None = None,
    free_space_path: Path | None = None,
    surface_grid_path: Path | None = None,
    half_thickness: float = 0.12,
    margin: float = 0.05,
) -> dict:
    data = json.loads(zones_path.read_text())
    zones = data.get("zones", [])
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = dict(
        schema="scanner_glass_zones_applied_v1",
        source=str(zones_path),
        zones_count=len(zones),
        half_thickness=half_thickness,
        margin=margin,
    )

    if cloud_path is not None and cloud_path.is_file():
        v = PlyData.read(str(cloud_path))["vertex"].data
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
        drop = np.zeros(len(xyz), dtype=bool)
        for z in zones:
            drop |= inside_zone(xyz, z, half=half_thickness, margin=margin)
        out_cloud = output_dir / "dense-cloud-noglass.ply"
        PlyData([PlyElement.describe(v[~drop], "vertex")], text=False).write(str(out_cloud))
        report["cloud_points_removed"] = int(drop.sum())
        report["cloud_points_kept"] = int((~drop).sum())
        report["cloud_noglass"] = str(out_cloud)

    if free_space_path is not None and free_space_path.is_file():
        f = np.load(free_space_path)
        shape = f["shape"]
        n_vox = int(np.prod(shape))
        bits = np.unpackbits(f["bits"])[:n_vox].astype(bool)
        origin = f["origin"].astype(np.float64)
        voxel = float(f["voxel"])
        idx = np.nonzero(bits)[0]
        if len(idx) and zones:
            centres = origin + (np.stack(np.unravel_index(idx, tuple(shape)), axis=1) + 0.5) * voxel
            clear = np.zeros(len(idx), dtype=bool)
            for z in zones:
                clear |= inside_zone(centres, z, half=half_thickness, margin=margin)
            bits[idx[clear]] = False
            cleared = int(clear.sum())
        else:
            cleared = 0
        manifest = json.loads(str(f["manifest"])) if "manifest" in f.files else {}
        manifest["glass_zones"] = len(zones)
        manifest["prunable"] = int(bits.sum())
        out_fs = output_dir / "free-space-noglass.npz"
        np.savez_compressed(
            out_fs,
            bits=np.packbits(bits),
            origin=f["origin"],
            shape=shape,
            voxel=f["voxel"],
            manifest=json.dumps(manifest),
        )
        report["free_voxels_cleared"] = cleared
        report["free_space_noglass"] = str(out_fs)

    if surface_grid_path is not None and surface_grid_path.is_file():
        g = {k: v for k, v in np.load(surface_grid_path).items()}
        centres = g["centroid"].astype(np.float64)
        gm = np.zeros(len(centres), dtype=bool)
        for z in zones:
            gm |= inside_zone(centres, z, half=half_thickness, margin=margin)
        for k in ("keys", "centroid", "normal"):
            g[k] = g[k][~gm]
        out_sg = output_dir / "surface-grid-4cm-oriented-noglass.npz"
        np.savez_compressed(out_sg, **g)
        report["grid_voxels_removed"] = int(gm.sum())
        report["surface_grid_noglass"] = str(out_sg)

    (output_dir / "glass-zones-applied.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zones", type=Path, required=True, help="glass-zones.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cloud", type=Path, default=None)
    p.add_argument("--free-space", type=Path, default=None)
    p.add_argument("--surface-grid", type=Path, default=None)
    p.add_argument("--half-thickness", type=float, default=0.12)
    p.add_argument("--margin", type=float, default=0.05)
    args = p.parse_args()
    rep = apply_glass_zones(
        args.zones,
        args.output_dir,
        cloud_path=args.cloud,
        free_space_path=args.free_space,
        surface_grid_path=args.surface_grid,
        half_thickness=args.half_thickness,
        margin=args.margin,
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
