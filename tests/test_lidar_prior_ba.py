import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lidar_prior_ba as L  # noqa: E402


def scans_txt(path, poses):
    lines = ['# begin end tx ty tz qx qy qz qw points file']
    for i, (rot, t) in enumerate(poses):
        q = rot.as_quat()
        lines.append(' '.join(repr(float(v)) for v in [i - .1, i, *t, *q]) + f' 100 {i:06d}.ply')
    Path(path).write_text('\n'.join(lines) + '\n')


def rig_from_world(rotation, centre):
    """qw qx qy qz t of a frame looking along +z of the world (rotation = world_from_rig)."""
    r = rotation.inv()
    q = r.as_quat()
    return np.r_[q[3], q[:3], -r.apply(centre)]


class ScanCorrectionTests(unittest.TestCase):
    def test_priors_follow_the_scan_correction(self):
        correction = (R.from_euler('z', 1, degrees=True), np.array([.01, -.02, .005]))
        before = [(R.from_euler('z', 5 * i, degrees=True), np.array([i * .5, 0, 1.5])) for i in range(5)]
        after = [(correction[0] * r, correction[0].apply(t) + correction[1]) for r, t in before]
        with tempfile.TemporaryDirectory() as tmp:
            scans_txt(Path(tmp) / 'a.txt', before)
            scans_txt(Path(tmp) / 'b.txt', after)
            corrections = L.scan_corrections(Path(tmp) / 'a.txt', Path(tmp) / 'b.txt')
        centres = np.array([[.3, .2, 1.4], [1.1, -.1, 1.6]])
        priors = np.array([rig_from_world(R.from_euler('y', 10, degrees=True), c) for c in centres])
        moved, stats = L.correct_priors(priors, np.array([.5, 2.5]), corrections)
        np.testing.assert_allclose(L.centre(moved), correction[0].apply(centres) + correction[1], atol=1e-9)
        rot = R.from_quat(moved[:, [1, 2, 3, 0]]).inv()      # world_from_rig after
        np.testing.assert_allclose((rot * (correction[0] * R.from_euler('y', 10, degrees=True)).inv()).magnitude(), 0, atol=1e-9)
        self.assertAlmostEqual(stats['rotation_deg_p50'], 1, places=6)

    def test_too_few_registered_scans_is_an_error(self):
        before = [(R.identity(), np.array([i, 0., 0.])) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            scans_txt(Path(tmp) / 'a.txt', before)
            scans_txt(Path(tmp) / 'b.txt', before[:5])
            with self.assertRaises(ValueError):
                L.scan_corrections(Path(tmp) / 'a.txt', Path(tmp) / 'b.txt')


class MapReaderTests(unittest.TestCase):
    def test_fallback_reader_matches_plyfile(self):
        from unittest.mock import patch
        from plyfile import PlyData, PlyElement
        v = np.zeros(5, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('n', '<f8')])
        v['x'], v['y'], v['z'] = np.arange(5), np.arange(5) * 2, np.arange(5) * 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'c.ply'
            PlyData([PlyElement.describe(v, 'vertex')], text=False, byte_order='<').write(str(path))
            expected = L.read_xyz(path)
            with patch.dict(sys.modules, {'plyfile': None}):
                np.testing.assert_array_equal(L.read_xyz(path), expected)
        np.testing.assert_array_equal(expected[:, 2], np.arange(5) * 3)


class PlaneTests(unittest.TestCase):
    def test_plane_association_on_a_wall_and_not_in_free_space(self):
        g = np.arange(-1, 1, .02)
        cloud = np.stack(np.meshgrid(g, g, [0.]), -1).reshape(-1, 3)
        points = np.array([[.1, .1, .005], [.3, -.2, -.012], [.1, .1, 2.]])
        valid, dist, p0, normal = L.associate(points, cloud, cKDTree(cloud))
        np.testing.assert_array_equal(valid, [True, True, False])
        np.testing.assert_allclose(dist[:2], [.005, .012], atol=1e-9)
        np.testing.assert_allclose(np.abs(normal[:2, 2]), 1, atol=1e-9)

    def test_gate_widens_per_landmark_and_is_capped(self):
        gate = L.plane_gate(.02, 3, np.array([.001, .01, .5]), .25)
        np.testing.assert_allclose(gate, [.02, .03, .25])
        np.testing.assert_allclose(L.plane_gate(.02, 0, np.array([.5]), .25), [.02])

    def test_narrow_baseline_means_larger_depth_uncertainty(self):
        def sigma(baseline):
            frames = np.array([rig_from_world(R.identity(), np.array([x, 0., 0.])) for x in (0., baseline)])
            model = SimpleNamespace(sensors=np.array([[1, 0, 0, 0, 0, 0, 0, 1000, 1000, 500, 500.]]))
            obs = np.array([[0, 0, 0], [1, 0, 0]], np.int32)
            return L.normal_sigma(model, frames, obs, np.array([[0., 0., 5.]]), np.array([[0., 0., 1.]]))[0]
        self.assertGreater(sigma(.05), 5 * sigma(.5))


@unittest.skipUnless(Path(os.environ.get('SCANNER_LIDAR_PRIOR_BA_BINARY', L.DEFAULT_SOLVER)).is_file(),
                     'solver not built (scripts/build_lidar_prior_ba.sh)')
class SolverContractTests(unittest.TestCase):
    def test_plane_term_pulls_noisy_landmarks_onto_the_wall(self):
        rng = np.random.default_rng(0)
        centres = np.array([[x, 0., 0.] for x in np.arange(0, 2, .25)])
        frames = np.array([rig_from_world(R.identity(), c) for c in centres])
        points = np.c_[rng.uniform(-1, 3, 200), rng.uniform(-1, 1, 200), np.full(200, 4.)]
        f, c = 800., 400.
        obs, xy = [], []
        for i, ctr in enumerate(centres):
            for j, p in enumerate(points):
                v = p - ctr
                u = f * v[:2] / v[2] + c
                if (0 <= u).all() and (u < 2 * c).all():
                    obs.append((i, 0, j)); xy.append(u)
        model = SimpleNamespace(priors=frames, stream=np.zeros(len(frames), np.int32),
                                sensors=np.array([[1, 0, 0, 0, 0, 0, 0, f, f, c, c]]))
        noisy = points + np.c_[np.zeros((200, 2)), rng.normal(0, .03, 200)]
        rel = np.array([(i, i + 1) for i in range(len(frames) - 1)], np.int32)
        planes = (np.arange(200, dtype=np.int32), np.c_[np.tile([0, 0, 4.], (200, 1)), np.tile([0, 0, 1.], (200, 1)), np.ones(200)])
        with tempfile.TemporaryDirectory() as tmp:
            out_frames, out_points, _, report = L.solve(
                Path(os.environ.get('SCANNER_LIDAR_PRIOR_BA_BINARY', L.DEFAULT_SOLVER)), Path(tmp) / 'problem', model,
                frames.copy(), np.array(obs, np.int32), np.array(xy), noisy, rel, np.zeros(6), planes=planes,
                plane_sigma_m=.004, plane_huber=1.5, max_iterations=50, threads=2)
        self.assertTrue(report['usable'])
        self.assertLess(np.abs(out_points[:, 2] - 4).max(), .005)
        self.assertLess(np.abs(L.centre(out_frames) - centres).max(), .01)


if __name__ == '__main__':
    unittest.main()
