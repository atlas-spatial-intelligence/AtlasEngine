from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_dense_cloud import (block_plane_project, build, carve, lone_return_tail, merge_voxels,  # noqa: E402
                               plane_project, plane_targets, register_scan, scan_index, scan_pose,
                               statistical_outliers, voxel_centroids)
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def write_scan(path, pts):
    data = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    for i, a in enumerate('xyz'):
        data[a] = pts[:, i]
    PlyData([PlyElement.describe(data, 'vertex')]).write(str(path))


def wall(rng, n, noise=0.):
    # Wall at z = 4 m in front of a sensor at the origin.
    return np.c_[rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), 4 + rng.normal(0, noise, n)]


def test_plane_projection_flattens_noise_but_keeps_edges():
    rng = np.random.default_rng(0)
    noisy = wall(rng, 4000, .006)
    out, moved = plane_project(noisy, k=48, ratio=4.)
    assert moved > .9
    assert np.std(out[:, 2]) < .3 * np.std(noisy[:, 2])
    corner = np.r_[np.c_[rng.uniform(0, 1, 1500), rng.uniform(-1, 1, 1500), np.zeros(1500)],
                   np.c_[np.zeros(1500), rng.uniform(-1, 1, 1500), rng.uniform(0, 1, 1500)]]
    out, _ = plane_project(corner, k=48, ratio=4.)
    assert np.abs(out - corner).max() < .05


def thick_wall(rng, n, noise=.007, step_at=None, step=0.):
    # 1 m x 1 m wall at z = 0 whose range noise fills several 1 cm voxel layers, as real scans do.
    x = rng.uniform(0, 1, n)
    z = rng.normal(0, noise, n) + (step if step_at is None else np.where(x > step_at, step, 0.))
    return np.c_[x, rng.uniform(0, 1, n), z]


def test_block_projection_reaches_a_wall_the_neighbour_projection_cannot():
    rng = np.random.default_rng(4)
    cloud = voxel_centroids(thick_wall(rng, 300_000), .01)
    _, moved = plane_project(cloud, k=96, ratio=4.)
    assert moved < .2                                    # 96 neighbours of a 7 mm thick wall are not planar
    out, moved, tails = block_plane_project(cloud, .04)
    assert moved.mean() > .9 and (moved | tails).mean() > .98      # the rest of a wall is its noise tail
    inner = (np.abs(cloud[:, :2] - .5) < .4).all(1)
    assert np.std(out[inner & ~tails, 2]) < .0015 < .005 < np.std(cloud[inner, 2])
    assert np.abs(out - cloud).max() <= .02 + 1e-9


def test_block_projection_keeps_steps_and_objects():
    rng = np.random.default_rng(5)
    for step in (.03, .01):                              # a frame on a wall
        cloud = voxel_centroids(thick_wall(rng, 300_000, step_at=.5, step=step), .01)
        out, _, tails = block_plane_project(cloud, .04)
        keep = ~tails
        low = out[keep & (cloud[:, 0] > .2) & (cloud[:, 0] < .4), 2]
        high = out[keep & (cloud[:, 0] > .6) & (cloud[:, 0] < .8), 2]
        assert abs(np.median(high) - np.median(low) - step) < .002
        assert np.std(low) < .0015 and np.std(high) < .0015
    box = np.c_[rng.uniform(.45, .55, 15_000), rng.uniform(.45, .55, 15_000), .04 + rng.normal(0, .007, 15_000)]
    cloud = voxel_centroids(np.r_[thick_wall(rng, 300_000), box], .01)
    out, _, tails = block_plane_project(cloud, .04)
    on_box = (cloud[:, 2] > .025) & (np.abs(cloud[:, :2] - .5) < .05).all(1)
    assert (out[on_box, 2] < .02).mean() < .01           # a 4 cm object is not pulled into the wall
    assert tails[on_box].mean() < .05                    # ... and not removed as noise tail


def test_block_projection_does_not_mix_the_two_walls_of_a_corner():
    rng = np.random.default_rng(6)
    n = 200_000
    a = np.c_[rng.uniform(0, .6, n), rng.uniform(0, .6, n), rng.normal(0, .007, n)]
    b = np.c_[rng.normal(0, .007, n), rng.uniform(0, .6, n), rng.uniform(0, .6, n)]
    cloud = voxel_centroids(np.r_[a, b], .01)
    out, moved, tails = block_plane_project(cloud, .04)
    assert moved.mean() > .85

    def to_surface(p):                                    # distance to the L-shaped surface
        return np.minimum(np.abs(p[:, 2]) + np.maximum(-p[:, 0], 0), np.abs(p[:, 0]) + np.maximum(-p[:, 2], 0))

    assert np.sqrt(np.mean(to_surface(out[~tails]) ** 2)) < .4 * np.sqrt(np.mean(to_surface(cloud) ** 2))


def test_neighbour_projection_shift_cap():
    rng = np.random.default_rng(7)
    pts = np.r_[wall(rng, 4000), [[0, 0, 3.95]]]           # one point 5 cm in front of a wall
    out, _ = plane_project(pts, k=48, ratio=4.)
    assert abs(out[-1, 2] - 4.) < .01                      # uncapped: it jumps onto the wall
    out, _ = plane_project(pts, k=48, ratio=4., max_shift=.02)
    assert abs(out[-1, 2] - 3.95) < 1e-9


def test_statistical_outliers_flags_isolated_points():
    rng = np.random.default_rng(1)
    pts = np.r_[wall(rng, 3000), [[0, 0, 9.], [3, 3, 3.]]]
    flagged = statistical_outliers(pts, k=20, std=3.)
    assert flagged[-2:].all() and flagged[:-2].mean() < .01


def test_carving_removes_object_that_later_rays_pass_through():
    rng = np.random.default_rng(2)
    box = np.c_[rng.uniform(-.2, .2, 200), rng.uniform(-.2, .2, 200), rng.uniform(1.9, 2.1, 200)]
    scans = [(np.r_[wall(rng, 800), box], np.zeros(3))]            # person present once
    scans += [(wall(rng, 800), np.zeros(3)) for _ in range(8)]      # then gone: rays reach the wall
    xyz = np.concatenate([s[0] for s in scans])
    dynamic = carve(xyz, scans, device='cpu')
    in_box = np.abs(xyz[:, 2] - 2) < .2
    assert dynamic[in_box].mean() > .9
    assert dynamic[~in_box].mean() < .02


def test_carving_spares_a_floor_seen_at_grazing_angles():
    # A scanner 1.45 m above a noisy floor sees it out to 20 m; the far returns come in at a few degrees, and
    # each ray runs through the floor's noise band for 5 cm / sin(incidence) before its return.
    rng = np.random.default_rng(5)
    scans = []
    for i in range(12):
        o = np.array([.3 * i, 0., 1.45])
        scans.append((np.c_[o[0] + rng.uniform(1, 20, 4000), rng.uniform(-1, 1, 4000), rng.normal(0, .007, 4000)], o))
    xyz = voxel_centroids(np.concatenate([s[0] for s in scans]), .01)
    old = carve(xyz, scans, grazing_margin=0, device='cpu')
    new = carve(xyz, scans, device='cpu')
    assert old.mean() > .02
    assert new.mean() < .002


def test_merge_voxels_counts_scans_not_returns():
    a = np.array([[.001, .001, .001], [.002, .002, .002], [.5, .5, .5]])
    b = np.array([[.003, .003, .003]])
    points, centroids, inverse, support = merge_voxels([a, b], .01)
    assert len(points) == 4 and len(centroids) == 2
    assert sorted(support.tolist()) == [1, 2]                # first voxel: 3 returns from 2 scans
    assert np.allclose(centroids[inverse[0]], [.002, .002, .002])


def test_lone_return_tail_drops_off_surface_singletons_only():
    rng = np.random.default_rng(4)
    xy = np.mgrid[0:1:.01, 0:1:.01].reshape(2, -1).T
    wall = np.c_[xy, rng.normal(0, .002, len(xy))]                 # multi-scan voxels of a wall at z = 0
    off = np.c_[rng.uniform(.2, .8, (200, 2)), rng.choice([-1, 1], 200) * rng.uniform(.015, .03, 200)]
    on = np.c_[rng.uniform(.2, .8, (200, 2)), rng.normal(0, .003, 200)]
    alone = np.c_[rng.uniform(0, .3, (100, 2)), np.full(100, .5)]  # a surface only one scan saw
    xyz = np.r_[wall, off, on, alone]
    support = np.r_[np.full(len(wall), 3), np.ones(500, int)]
    drop = lone_return_tail(xyz, support, margin=.01)
    n = len(wall)
    assert not drop[:n].any()
    assert drop[n:n + 200].mean() > .95                            # range-noise tail 1.5-3 cm off: dropped
    assert drop[n + 200:n + 400].mean() < .02                      # lone returns on the surface: kept
    assert not drop[n + 400:].any()                                # sole coverage: kept


def test_grid_after_projection_keeps_one_layer(tmp_path):
    rng = np.random.default_rng(5)
    scans = tmp_path / 'info/deskewed_scans'
    scans.mkdir(parents=True)
    rows = []
    for i in range(4):
        name = f'{i}.ply'
        write_scan(scans / name, wall(rng, 40_000, .007))           # noise band thicker than a 1 cm voxel
        rows.append(f'{i} {i + .1} 0 0 0 0 0 0 1 40000 {name}')
    (scans / 'scans.txt').write_text('\n'.join(rows) + '\n')
    out = {}
    for grid in (0., .01):
        report = build(tmp_path, tmp_path / f'g{grid}.ply', voxel=.01, plane_k=48, device='cpu', register_rounds=0,
                       carve_min_free=0, output_grid=grid)
        v = PlyData.read(str(tmp_path / f'g{grid}.ply'))['vertex'].data
        out[grid] = np.column_stack([v['x'], v['y'], v['z']])
    cells = lambda p: len(np.unique(np.floor(p[:, :2] / .01).astype(int), axis=0))
    assert len(out[0.]) > 1.5 * cells(out[0.])                     # voxel centroids projected: stacked layers
    assert len(out[.01]) < 1.1 * cells(out[.01])                   # projected first, then gridded: one layer
    assert abs(cells(out[.01]) - cells(out[0.])) < .02 * cells(out[0.])   # same coverage
    assert np.std(out[.01][:, 2]) < .003


def test_build_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    scans = tmp_path / 'info/deskewed_scans'
    scans.mkdir(parents=True)
    rows = []
    for i in range(6):
        name = f'{i}.ply'
        write_scan(scans / name, wall(rng, 3000, .005))
        rows.append(f'{i} {i + .1} 0 0 0 0 0 0 1 3000 {name}')
    (scans / 'scans.txt').write_text('\n'.join(rows) + '\n')
    report = build(tmp_path, tmp_path / 'full.ply', voxel=.01, plane_k=48, device='cpu')
    v = PlyData.read(str(tmp_path / 'full.ply'))['vertex'].data
    assert report['scan_points'] == 18000 and report['points'] == len(v) > 0
    assert report['voxel_points'] < 18000
    assert np.std(v['z']) < .003


def room(rng, n, noise=0.):
    # Points on the six faces of a 4 m x 6 m x 2.5 m room, with an even density.
    size = np.array([4., 6., 2.5])
    faces = [(a, side) for a in range(3) for side in (0., 1.)]
    area = np.array([np.prod(np.delete(size, a)) for a, _ in faces])
    pts = []
    for (a, side), m in zip(faces, rng.multinomial(n, area / area.sum())):
        p = rng.uniform(0, 1, (m, 3)) * size
        p[:, a] = side * size[a] + rng.normal(0, noise, m)
        pts.append(p)
    return np.concatenate(pts) - [2., 3., 0.]


def to_surface(p):
    # Distance to the nearest face of the room.
    lo, hi = np.array([-2., -3., 0.]), np.array([2., 3., 2.5])
    return np.minimum(np.abs(p - lo), np.abs(p - hi)).min(1)


def test_scan_registration_recovers_a_pose_error():
    rng = np.random.default_rng(8)
    centre, normal = plane_targets(room(rng, 600_000))
    R_true, t_true = Rotation.from_euler('z', 30, degrees=True).as_matrix(), np.array([.3, -.5, 1.2])
    local = (room(rng, 60_000, .004) - t_true) @ R_true
    R0 = Rotation.from_rotvec(np.radians(.15) * np.array([.6, -.48, .64])).as_matrix() @ R_true
    t0 = t_true + [.008, -.005, .004]
    R, t, info = register_scan(local, R0, t0, R0, t0, cKDTree(centre), centre, normal)
    assert 'failed' not in info
    assert np.linalg.norm(t - t_true) < 5e-4
    assert np.degrees(Rotation.from_matrix(R @ R_true.T).magnitude()) < .01


def face_residual(p):
    # RMS over the six faces of the spread about a plane fitted to the face, away from its edges.
    lo, hi = np.array([-2., -3., 0.]), np.array([2., 3., 2.5])
    d = np.minimum(np.abs(p - lo), np.abs(p - hi))
    nearest, second = np.argmin(d, 1), np.sort(d, 1)[:, 1]
    out = []
    for a in range(3):
        for bound in (lo, hi):
            q = p[(nearest == a) & (np.abs(p[:, a] - bound[a]) < .05) & (second > .15)]
            c = q.mean(0)
            n = np.linalg.eigh(np.cov((q - c).T))[1][:, 0]
            out.append(np.std((q - c) @ n))
    return np.sqrt(np.mean(np.square(out)))


def test_build_registers_scans_with_pose_errors(tmp_path):
    rng = np.random.default_rng(9)
    scans = tmp_path / 'info/deskewed_scans'
    scans.mkdir(parents=True)
    rows, truth = [], []
    for i, x in enumerate(np.linspace(-1.2, 1.2, 6)):
        R, t = Rotation.from_euler('z', 15 * i, degrees=True).as_matrix(), np.array([x, .4 * (i % 2), 1.1])
        write_scan(scans / f'{i}.ply', (room(rng, 40_000, .004) - t) @ R)
        # listed (LIO-like) pose: ~1 cm / 0.15 deg off, differently for every scan
        listed_R = Rotation.from_rotvec(np.radians(.15) * rng.normal(size=3) / np.sqrt(3)).as_matrix() @ R
        listed_t = t + rng.normal(0, .006, 3)
        q = Rotation.from_matrix(listed_R).as_quat()
        rows.append(' '.join(map(str, [i, i + .1, *listed_t, *q, 40_000, f'{i}.ply'])))
        truth.append(t)
    (scans / 'scans.txt').write_text('# header line with eleven words: like the real scans.txt index file\n'
                                     + '\n'.join(rows) + '\n')
    assert len(scan_index(tmp_path)) == 6
    spread, error = {}, {}
    for rounds in (0, 1):
        out = tmp_path / f'full-{rounds}.ply'
        report = build(tmp_path, out, voxel=.01, plane_k=48, device='cpu', register_rounds=rounds, workers=2)
        v = PlyData.read(str(out))['vertex'].data
        spread[rounds] = face_residual(np.column_stack([v['x'], v['y'], v['z']]))
        index = tmp_path / 'info/deskewed_scans/scans.txt' if rounds == 0 else out.with_suffix('.scans.txt')
        rows = [line.split() for line in index.read_text().splitlines() if not line.startswith('#')]
        e = np.array([scan_pose(r)[1] - t for r, t in zip(rows, truth)])
        error[rounds] = np.linalg.norm(e - e.mean(0), axis=1).max()    # consistency, not the common shift
    assert report['registration'][0]['failed'] == 0
    assert spread[1] < .7 * spread[0]
    assert error[1] < .002 < .005 < error[0]
