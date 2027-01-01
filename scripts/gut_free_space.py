"""LiDAR free space for pruning Gaussians (code-v16, 2026-11-30).

User (2026-11-30): "训练中按激光的空旷区域剪枝：激光射线穿过的空间是确定没有东西的，中心落在里面的高斯直接删掉".
Why: our models keep Gaussians hovering 3-40 cm above the uniform floor, off every scanned surface (7x 赛尔's count);
from an eye near the floor they add up to a fog (densify-ablation/NOTES.md, 2026-11-30). Nothing in the image loss
removes them: from the training height they look like floor.

Grid (build): voxels of --voxel m over the dense cloud's bounding box + --margin.
  occupied   voxels with a point of the dense (denoised, carved) cloud;
  free       voxels that rays of at least --min-scans different scans pass through. A ray is sampled every --step m
             from --start m to --stop-before m short of its return and ends at the first occupied voxel it enters: a
             return behind a known surface (mirror image in the glossy floor, range noise, a pose error) does not make
             the space behind that surface free, and rays skimming a surface stop in its voxels;
  prunable   free and not within --protect voxels (26-neighbourhood, repeated) of an occupied voxel: Gaussians of a
             surface sit within a few cm of its LiDAR points and are never touched.
Clear glass is free space by this rule where the LiDAR saw through it (the dense cloud has no points there); what is
seen behind it stays, because it lies behind or on scanned surfaces. Space the LiDAR never crossed (rooms seen only
by the cameras, everything under the floor) is not free.

  python gut_free_space.py --export EXPORT --poses dense-cloud.scans.txt --cloud dense-cloud.ply --output free-space.npz
The trainer reads it with --free-space free-space.npz (FreeSpace.inside).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

SCHEMA = 'scanner_free_space_v1'


def _scan_rows(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()
            if len(line.split()) == 11 and not line.lstrip().startswith('#')]
    if not rows:
        raise ValueError(f'No scans listed in {path}')
    return rows


def _scans(export, poses, min_range, max_range):
    """(world points float32 [N,3], origin [3]) per scan; poses file in info/deskewed_scans/scans.txt format."""
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    for row in _scan_rows(poses):
        v = PlyData.read(str(Path(export) / 'info/deskewed_scans' / row[10]))['vertex'].data
        local = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
        r = np.linalg.norm(local, axis=1)
        local = local[np.isfinite(r) & (r > min_range) & (r < max_range)]
        R = Rotation.from_quat(list(map(float, row[5:9]))).as_matrix()
        t = np.array(list(map(float, row[2:5])))
        yield (local @ R.T + t).astype(np.float32), t.astype(np.float32)


def _dilate(mask):
    """26-neighbourhood dilation of a [X,Y,Z] bool tensor (no wrap-around)."""
    out = mask.clone()
    for axis in range(3):
        grown = out.clone()
        lo = [slice(None)] * 3; hi = [slice(None)] * 3
        lo[axis] = slice(None, -1); hi[axis] = slice(1, None)
        grown[tuple(lo)] |= out[tuple(hi)]
        grown[tuple(hi)] |= out[tuple(lo)]
        out = grown
    return out


@torch.no_grad()
def build(export, poses, cloud, output, *, voxel=.02, step=.02, start=.3, stop_before=.03, min_scans=5, protect=1,
          margin=.5, min_range=.5, max_range=30., chunk=8192, device=None, scans=None, cloud_xyz=None):
    """Write the prunable-space grid; `scans` / `cloud_xyz` replace the files (tests)."""
    if not (voxel > 0 and step > 0 and start >= 0 and stop_before >= 0 and min_scans >= 1 and protect >= 0):
        raise ValueError('Invalid free-space settings')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    started = time.time()
    if cloud_xyz is None:
        from plyfile import PlyData
        v = PlyData.read(str(cloud))['vertex'].data
        cloud_xyz = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float32)
    lo = np.floor((cloud_xyz.min(0) - margin) / voxel) * voxel
    shape = np.ceil((cloud_xyz.max(0) + margin - lo) / voxel).astype(np.int64)
    lo_t = torch.tensor(lo, dtype=torch.float32, device=device)
    shape_t = torch.tensor(shape, device=device)
    n = int(shape.prod())

    def linear(points):
        ijk = torch.floor((points - lo_t) / voxel).long()
        inside = ((ijk >= 0) & (ijk < shape_t)).all(-1)
        return ((ijk[..., 0] * shape_t[1] + ijk[..., 1]) * shape_t[2] + ijk[..., 2]).clamp(0, n - 1), inside

    occupied = torch.zeros(n, dtype=torch.bool, device=device)
    for c in range(0, len(cloud_xyz), 4_000_000):
        idx, inside = linear(torch.as_tensor(cloud_xyz[c:c + 4_000_000], device=device))
        occupied[idx[inside]] = True
    count = torch.zeros(n, dtype=torch.int16, device=device)
    rays = samples = n_scans = 0
    for world, origin in (scans if scans is not None else _scans(export, poses, min_range, max_range)):
        n_scans += 1
        if not len(world):
            continue
        w = torch.as_tensor(world, device=device); o = torch.as_tensor(origin, device=device)
        r = (w - o).norm(dim=1)
        order = torch.argsort(r)                      # similar ranges per chunk: fewer wasted samples
        r = r[order]; d = (w[order] - o) / r[:, None].clamp_min(1e-6)
        seen = []
        for c in range(0, len(r), chunk):
            rc, dc = r[c:c + chunk], d[c:c + chunk]
            t = torch.arange(start, float(rc.max()) - stop_before, step, device=device)
            if not len(t):
                continue
            idx, inside = linear(o + dc[:, None, :] * t[None, :, None])
            blocked = (occupied[idx] & inside).cumsum(1) > 0
            keep = inside & ~blocked & (t[None] < (rc[:, None] - stop_before))
            seen.append(torch.unique(idx[keep]))
            samples += int(keep.sum())
        rays += len(r)
        if seen:
            count[torch.unique(torch.cat(seen))] += 1
    free = count >= min_scans
    protected = occupied.view(*shape.tolist())
    for _ in range(protect):
        protected = _dilate(protected)
    prunable = free & ~protected.reshape(-1)
    stats = dict(schema=SCHEMA, voxel_m=voxel, step_m=step, start_m=start, stop_before_m=stop_before, min_scans=min_scans,
                 protect_voxels=protect, margin_m=margin, range_m=[min_range, max_range], origin=lo.tolist(),
                 shape=shape.tolist(), scans=n_scans, rays=rays, ray_samples=samples, voxels=n,
                 occupied=int(occupied.sum()), protected=int(protected.sum()), free=int(free.sum()),
                 free_and_occupied=int((free & occupied).sum()), prunable=int(prunable.sum()),
                 prunable_volume_m3=float(prunable.sum()) * voxel ** 3,
                 export=str(export), poses=str(poses), cloud=str(cloud), seconds=time.time() - started)
    if output is not None:
        np.savez_compressed(output, bits=np.packbits(prunable.cpu().numpy()), origin=lo.astype(np.float32),
                            shape=shape, voxel=np.float32(voxel), manifest=json.dumps(stats))
    return prunable.view(*shape.tolist()), stats


class FreeSpace:
    """The prunable-space grid on the training device."""

    def __init__(self, path, device='cuda'):
        z = np.load(path)
        self.manifest = json.loads(str(z['manifest']))
        if self.manifest.get('schema') != SCHEMA:
            raise ValueError(f'Not a {SCHEMA} file: {path}')
        self.shape = torch.tensor(z['shape'], device=device)
        n = int(z['shape'].prod())
        self.grid = torch.as_tensor(np.unpackbits(z['bits'])[:n].astype(bool), device=device)
        self.origin = torch.tensor(z['origin'], dtype=torch.float32, device=device)
        self.voxel = float(z['voxel'])
        self.path = str(path)

    @torch.no_grad()
    def inside(self, means):
        """Bool mask of the centres in prunable free space (outside the grid: False)."""
        ijk = torch.floor((means.detach() - self.origin) / self.voxel).long()
        ok = ((ijk >= 0) & (ijk < self.shape)).all(-1)
        idx = ((ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]).clamp(0, len(self.grid) - 1)
        return self.grid[idx] & ok

    @torch.no_grad()
    def inside_eroded(self, means, radius=1):
        """Exact 26-neighborhood eroded free-space check with 0 MB extra grid VRAM (evaluates only base candidates)."""
        base = self.inside(means)
        if radius <= 0 or not bool(base.any()):
            return base
        cand = torch.nonzero(base, as_tuple=False).squeeze(-1)
        ijk = torch.floor((means.detach()[cand] - self.origin) / self.voxel).long()
        s0, s1, s2 = int(self.shape[0]), int(self.shape[1]), int(self.shape[2])
        keep = torch.ones(len(cand), dtype=torch.bool, device=means.device)
        offs = range(-int(radius), int(radius) + 1)
        for dx in offs:
            x = ijk[:, 0] + dx
            okx = (x >= 0) & (x < s0)
            xc = x.clamp(0, s0 - 1)
            for dy in offs:
                y = ijk[:, 1] + dy
                oky = okx & (y >= 0) & (y < s1)
                yc = y.clamp(0, s1 - 1)
                for dz in offs:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    z = ijk[:, 2] + dz
                    okz = oky & (z >= 0) & (z < s2)
                    idx = (xc * s1 + yc) * s2 + z.clamp(0, s2 - 1)
                    keep &= okz & self.grid[idx]
                    if not bool(keep.any()):
                        break
                if not bool(keep.any()):
                    break
            if not bool(keep.any()):
                break
        out = torch.zeros_like(base)
        out[cand[keep]] = True
        return out

    @torch.no_grad()
    def inside_guarded(self, means, *, erode_radius=0, floor_field=None, floor_margin=0.04, zones_gpu=None, zone_margin=0.20):
        """Free-space mask with optional 26-neighbor erosion, under-floor exclusion, and glass-zone exclusion."""
        m = self.inside_eroded(means, radius=erode_radius) if erode_radius > 0 else self.inside(means)
        if not bool(m.any()):
            return m
        cand = torch.nonzero(m, as_tuple=False).squeeze(-1)
        xyz = means.detach()[cand]
        keep = torch.ones(len(cand), dtype=torch.bool, device=means.device)
        if floor_field is not None:
            keep &= ~(floor_field.depth_below_extrap(xyz) > float(floor_margin))
        if zones_gpu is not None and len(zones_gpu) > 0 and bool(keep.any()):
            # zones_gpu: [Z, 6] float32 tensor of (ax, az, bx, bz, y0, y1)
            z_hit = torch.zeros(len(cand), dtype=torch.bool, device=means.device)
            px = xyz[:, 0]; py = xyz[:, 1]; pz = xyz[:, 2]
            mg = float(zone_margin)
            mg2 = mg * mg
            for zrow in zones_gpu:
                ax, az, bx, bz, y0, y1 = zrow[0], zrow[1], zrow[2], zrow[3], zrow[4], zrow[5]
                in_y = (py >= y0 - mg) & (py <= y1 + mg)
                if not bool(in_y.any()):
                    continue
                abx = bx - ax; abz = bz - az
                ab2 = (abx * abx + abz * abz).clamp_min(1e-9)
                t = (((px - ax) * abx + (pz - az) * abz) / ab2).clamp(0.0, 1.0)
                dx = px - (ax + t * abx)
                dz = pz - (az + t * abz)
                z_hit |= in_y & ((dx * dx + dz * dz) < mg2)
            keep &= ~z_hit
        out = torch.zeros_like(m)
        out[cand[keep]] = True
        return out


@torch.no_grad()
def prune_free_space(params, optimizers, state, free_space, scene=None):
    """Remove the Gaussians whose centre lies in prunable free space; never the whole model. Returns a record."""
    from gsplat.strategy.ops import remove
    mask = free_space.inside(params['means'])
    n = len(mask); count = int(mask.sum())
    record = dict(before=n, removed=0)
    if count and count < n:
        alpha = params['opacities'].detach().sigmoid()[mask]
        record.update(removed=count, removed_opacity_p50=float(alpha.median()), removed_opaque_ge_0_5=int((alpha >= .5).sum()))
        remove(params=params, optimizers=optimizers, state=state, mask=mask, scene=scene)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', type=Path, required=True, help='export with info/deskewed_scans/*.ply')
    p.add_argument('--poses', type=Path, required=True, help='scan poses, scans.txt format, in the frame of --cloud')
    p.add_argument('--cloud', type=Path, required=True, help='dense cloud (dataset frame)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--voxel', type=float, default=.02)
    p.add_argument('--step', type=float, default=.02)
    p.add_argument('--start', type=float, default=.3)
    p.add_argument('--stop-before', type=float, default=.03)
    p.add_argument('--min-scans', type=int, default=5)
    p.add_argument('--protect', type=int, default=1)
    p.add_argument('--margin', type=float, default=.5)
    a = p.parse_args()
    _, stats = build(a.export, a.poses, a.cloud, a.output, voxel=a.voxel, step=a.step, start=a.start,
                     stop_before=a.stop_before, min_scans=a.min_scans, protect=a.protect, margin=a.margin)
    a.output.with_suffix('.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
