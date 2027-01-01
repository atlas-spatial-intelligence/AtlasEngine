"""Planar LiDAR surface grid for train_3dgut.py --surface-thickness (exp/share-parity trainer-v23, 2026-11-30).

Voxelises a dense LiDAR cloud (dataset frame) and fits a plane per voxel (centroid + PCA normal). Only planar voxels are
kept (enough points, smallest eigenvalue < PLANAR x the middle one). Output npz: voxel, origin, dims (grid size), keys
(sorted int64 voxel keys), centroid (float32 [M,3]), normal (float32 [M,3]).
  python build_surface_grid.py CLOUD.ply OUT.npz [--voxel 0.04] [--min-points 8] [--planar 0.15] [--cameras images.txt]
--cameras (trainer-v24): turn every normal towards the nearest camera centre of a COLMAP images.txt, so the sign of
(x - centroid) . normal says on which side of the surface a point lies (+ = the side the cameras see)."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cloud', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--voxel', type=float, default=.04)
    p.add_argument('--min-points', type=int, default=8)
    p.add_argument('--planar', type=float, default=.15)
    p.add_argument('--cameras', type=Path, help='COLMAP images.txt: orient the normals towards the nearest camera centre')
    a = p.parse_args()
    v = PlyData.read(str(a.cloud))['vertex'].data
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    origin = xyz.min(0) - a.voxel
    ijk = np.floor((xyz - origin) / a.voxel).astype(np.int64)
    dims = ijk.max(0) + 2
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    keys, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    m = len(keys)
    mean = np.stack([np.bincount(inv, xyz[:, i], m) for i in range(3)], 1) / count[:, None]
    d = xyz - mean[inv]
    cov = np.empty((m, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(inv, d[:, i] * d[:, j], m) / count
    ev, evec = np.linalg.eigh(cov)                       # ascending
    ok = (count >= a.min_points) & (ev[:, 0] < a.planar * ev[:, 1])
    normal = evec[:, :, 0]
    if a.cameras:
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation
        centres = []
        for line in a.cameras.read_text().splitlines():
            q = line.split()
            if len(q) == 10 and q[0].isdigit():
                w, x, y, z = map(float, q[1:5]); t = np.array(list(map(float, q[5:8])))
                centres.append(-Rotation.from_quat([x, y, z, w]).as_matrix().T @ t)
        centres = np.array(centres)
        near = centres[cKDTree(centres).query(mean, workers=-1)[1]]
        flip = ((near - mean) * normal).sum(1) < 0
        normal[flip] *= -1
    np.savez_compressed(a.out, voxel=a.voxel, origin=origin, dims=dims, keys=keys[ok],
                        centroid=mean[ok].astype(np.float32), normal=normal[ok].astype(np.float32))
    report = dict(points=len(xyz), voxels=int(m), planar_voxels=int(ok.sum()), voxel=a.voxel, min_points=a.min_points,
                  planar=a.planar, cloud=str(a.cloud), oriented=bool(a.cameras))
    a.out.with_suffix('.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
