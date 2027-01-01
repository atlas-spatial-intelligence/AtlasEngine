"""Dispatch, isolation and numerical checks for the optional LiDAR BA backend."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lidar_prior_ba as ba


class BackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.triangulated = self.work / "triangulated"
        self.triangulated.mkdir()
        (self.triangulated / "original").write_text("intact")
        self.report = {"options": {}}
        env = patch.dict(os.environ, {"SCANNER_LIDAR_PRIOR_BA_GPU_DIR": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def install_stub(self):
        for name in ("prior.so", "schur.so"):
            (self.work / name).touch()

    def dispatch(self, mode="auto"):
        args = SimpleNamespace(ba_backend=mode)
        return ba.solve_and_gate(
            args, self.work, {}, np.zeros((1, 3)), {}, None, self.report, lambda *_: None
        )

    def test_automatic_gpu_selection(self):
        self.install_stub()
        with (
            patch.object(ba, "run_gpu", return_value=({"quality": {"ok": True}}, [1])),
            patch.object(ba, "run_ba", side_effect=AssertionError("unexpected CPU solve")),
        ):
            self.assertEqual(self.dispatch(), ([1], None))
        self.assertEqual(self.report["ba_backend"], "gpu")

    def test_worker_failure_retries_original_triangulation(self):
        self.install_stub()
        # The stub exits after creating a partial model in the GPU staging area.
        worker = self.work / "failed-worker"
        worker.write_text('#!/bin/sh\nmkdir "$3/colmap-model"\necho "GPU failed" >&2\nexit 1\n')
        worker.chmod(0o700)
        with (
            patch.dict(os.environ, {"SCANNER_LIDAR_PRIOR_BA_GPU_PYTHON": str(worker)}),
            patch.object(ba, "run_ba", return_value=(SimpleNamespace(rec=23), [], {})) as cpu,
            patch.object(ba, "quality_gate", return_value={"ok": True}) as gate,
            patch.object(ba, "write_outputs", return_value=[2]),
        ):
            self.assertEqual(self.dispatch(), ([2], 23))
            cpu.assert_called_once()
            gate.assert_called_once()
            self.assertEqual(cpu.call_args.args[1], self.work)
            self.assertFalse((self.work / "colmap-model").exists())
            self.assertEqual((self.triangulated / "original").read_text(), "intact")
            self.assertIn("GPU failed", self.report["ba_fallback_reason"])
            self.assertEqual(self.report["ba_backend"], "cpu")

    def test_forced_gpu_never_silently_retries(self):
        with patch.object(ba, "run_ba") as cpu, self.assertRaises(FileNotFoundError):
            self.dispatch("gpu")
        cpu.assert_not_called()

    def test_forced_cpu_and_uninstalled_auto_need_no_torch(self):
        for mode in ("auto", "cpu"):
            if mode == "cpu":
                self.install_stub()
            with (
                patch.object(ba, "run_gpu") as gpu,
                patch.object(ba, "run_ba", side_effect=ValueError("CPU reached")),
                self.assertRaisesRegex(ValueError, "CPU reached"),
            ):
                self.dispatch(mode)
            gpu.assert_not_called()


@unittest.skipUnless(os.environ.get("RUN_LIDAR_GPU_TESTS") == "1", "requires built CUDA backend and torch")
class GpuSolveTests(unittest.TestCase):
    def test_stereo_rig_and_plane_fit(self):
        import lidar_prior_ba_gpu as gpu

        g = np.random.default_rng(7)
        pts = g.normal(size=(300, 3)) * 0.4 + [0, 0, 3.0]
        F = 8
        q = np.zeros((F, 7))
        q[:, 0] = 1
        q[:, 4] = np.linspace(-0.5, 0.5, F)
        s = np.zeros((2, 11))
        s[:, 0] = 1
        s[:, 7:] = [700, 700, 640, 480]
        s[1, :4] = R.from_rotvec([0.02, 0.1, 0.05]).as_quat()[[3, 0, 1, 2]]
        s[1, 5] = 0.02
        model = SimpleNamespace(stream=np.arange(F) % 2, sensors=s, priors=q.copy())
        obs = np.array([[f, (f + k) % 2, k] for f in range(F) for k in range(len(pts))], np.int32)
        f, i, k = obs.T
        p = R.from_quat(s[i][:, [1, 2, 3, 0]]).apply(pts[k] + q[f, 4:]) + s[i, 4:7]
        xy = p[:, :2] / p[:, 2:] * 700 + [640, 480]
        rel = np.array([[i, i + 2] for i in range(F - 2)], np.int32)
        planes = (np.arange(len(pts)), np.c_[pts, np.tile([0, 0, 1, 1], (len(pts), 1))])
        noise = g.normal(size=pts.shape) * 0.012
        q[:, 5:] += g.normal(size=(F, 2)) * 0.005
        q[:, :4] = R.from_rotvec(g.normal(size=(F, 3)) * 0.001).as_quat()[:, [3, 0, 1, 2]]
        _, x, _, r = gpu.solve(
            None,
            None,
            model,
            q,
            obs,
            xy,
            pts + noise,
            rel,
            np.zeros(12),
            planes,
            plane_sigma_m=0.015,
            abs_rot_deg=0.5,
            abs_pos_m=0.03,
            rel_rot_deg=0.573,
            rel_trans_m=0.02,
            max_iterations=40,
        )
        self.assertLess(np.max(np.abs(x - pts)), 1e-6)
        self.assertLess(r["final_cost"], 1e-8)
        with self.assertRaises(ValueError):
            gpu.check_rig(model, np.zeros((801, 7)))
        model.stream[:] = 0
        with self.assertRaises(ValueError):
            gpu.check_rig(model, q)
