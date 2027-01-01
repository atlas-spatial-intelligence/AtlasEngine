"""Tests of gut_free_space.py on a small synthetic room (CPU)."""
import numpy as np
import torch

import gut_free_space as FS


def room():
    """Floor y = 0 (2 x 2 m) and a wall x = 1 (2 m wide, 1 m high), 1 cm points; 8 scans from 1 m above the floor."""
    g = np.arange(-1, 1.0001, .01, dtype=np.float32)
    fx, fz = np.meshgrid(g, g, indexing='ij')
    floor = np.stack([fx.ravel(), np.zeros(fx.size, np.float32), fz.ravel()], 1)
    h = np.arange(0, 1.0001, .01, dtype=np.float32)
    wy, wz = np.meshgrid(h, g, indexing='ij')
    wall = np.stack([np.ones(wy.size, np.float32), wy.ravel(), wz.ravel()], 1)
    cloud = np.concatenate([floor, wall])
    scans = []
    for i in range(8):
        origin = np.array([-.5 + .02 * i, 1., 0.], np.float32)
        scans.append((cloud[::7].copy(), origin))
    return cloud, scans


def grid(**kw):
    cloud, scans = room()
    settings = dict(voxel=.02, step=.01, start=.1, stop_before=.03, min_scans=5, protect=1, margin=.3, device='cpu',
                    scans=scans, cloud_xyz=cloud)
    settings.update(kw)
    prunable, stats = FS.build(None, None, None, None, **settings)
    return prunable, stats


def lookup(prunable, stats, points):
    f = FS.FreeSpace.__new__(FS.FreeSpace)
    f.shape = torch.tensor(stats['shape']); f.grid = prunable.reshape(-1)
    f.origin = torch.tensor(stats['origin'], dtype=torch.float32); f.voxel = stats['voxel_m']
    return f.inside(torch.tensor(points, dtype=torch.float32)).tolist()


def test_open_space_is_prunable_and_surfaces_are_not():
    prunable, stats = grid()
    pts = [[0., .5, 0.],     # mid air between the scanner and the floor
           [0., .10, 0.],    # 10 cm above the floor
           [0., .01, 0.],    # on the floor
           [0., -.10, 0.],   # under the floor
           [.99, .5, 0.],    # on the wall
           [1.2, .5, 0.],    # behind the wall
           [5., 5., 5.]]     # outside the grid
    assert lookup(prunable, stats, pts) == [True, True, False, False, False, False, False]


def test_protection_band_grows_with_protect():
    p1, s1 = grid(protect=1); p3, s3 = grid(protect=3)
    assert lookup(p1, s1, [[0., .05, 0.]]) == [True]
    assert lookup(p3, s3, [[0., .05, 0.]]) == [False]
    assert s3['prunable'] < s1['prunable']


def test_return_behind_a_surface_does_not_free_the_space_behind():
    cloud, scans = room()
    mirror = np.array([[0., -.5, 0.]], np.float32)            # mirror return under the floor
    scans = [(np.concatenate([w, mirror]), o) for w, o in scans]
    prunable, stats = grid(scans=scans)
    assert lookup(prunable, stats, [[0., -.25, 0.], [-.2, -.3, 0.]]) == [False, False]


def test_min_scans():
    cloud, scans = room()
    prunable, stats = grid(scans=scans[:4], min_scans=5)
    assert stats['prunable'] == 0


def test_file_round_trip(tmp_path):
    cloud, scans = room()
    out = tmp_path / 'free.npz'
    prunable, stats = FS.build('e', 'p', 'c', out, voxel=.02, step=.01, start=.1, min_scans=5, margin=.3, device='cpu',
                               scans=scans, cloud_xyz=cloud)
    f = FS.FreeSpace(out, device='cpu')
    assert f.manifest['prunable'] == int(prunable.sum()) == int(f.grid.sum())
    assert f.inside(torch.tensor([[0., .5, 0.], [0., .01, 0.]])).tolist() == [True, False]
