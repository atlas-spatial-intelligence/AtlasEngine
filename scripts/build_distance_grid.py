"""Distance-to-LiDAR grid for train_3dgut.py --far-opacity-reg (exp/share-parity trainer-v26, 2026-12-01).

Occupancy of a dense LiDAR cloud on VOXEL cells over its bounding box (+ MARGIN), then the Euclidean distance of every
cell to the nearest occupied cell (scipy distance_transform_edt), stored in centimetres as uint8 (clipped at 255 cm).
Cells outside the grid count as far (255 cm) in the trainer.
  python build_distance_grid.py CLOUD.ply OUT.npz [--voxel 0.05] [--margin 1.0]"""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy import ndimage


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cloud', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--voxel', type=float, default=.05)
    p.add_argument('--margin', type=float, default=1.)
    a = p.parse_args()
    v = PlyData.read(str(a.cloud))['vertex'].data
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    origin = xyz.min(0) - a.margin
    shape = np.ceil((xyz.max(0) + a.margin - origin) / a.voxel).astype(np.int64) + 1
    ijk = np.floor((xyz - origin) / a.voxel).astype(np.int64)
    occ = np.zeros(tuple(shape), bool)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    dist = ndimage.distance_transform_edt(~occ) * a.voxel          # metres to the nearest occupied cell centre
    dist_cm = np.clip(np.round(dist * 100), 0, 255).astype(np.uint8)
    np.savez_compressed(a.out, dist_cm=dist_cm, origin=origin.astype(np.float32), voxel=np.float32(a.voxel), shape=shape)
    report = dict(points=len(xyz), shape=shape.tolist(), voxel=a.voxel, margin=a.margin, occupied=int(occ.sum()),
                  cells_over_20cm=float((dist > .2).mean()), cloud=str(a.cloud))
    a.out.with_suffix('.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
