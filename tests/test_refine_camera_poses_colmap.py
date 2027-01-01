from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "refine_camera_poses_colmap.py"
SPEC = importlib.util.spec_from_file_location("refine_camera_poses_colmap", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
refine = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(refine)


class PoseMathTests(unittest.TestCase):
    def test_parses_colmap_observation_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "images.txt"
            path.write_text(
                "1 1 0 0 0 0 0 0 1 left_00001.jpg\n"
                "10 20 3 11 21 -1\n\n"
                "2 1 0 0 0 0 0 0 1 left_00002.jpg\n\n",
                encoding="utf-8",
            )
            self.assertEqual(
                refine.parse_image_observation_counts(path),
                {"left_00001.jpg": 2, "left_00002.jpg": 0},
            )

    def test_pose_correction_interpolation_endpoints_and_midpoint(self) -> None:
        first = (np.eye(3), np.asarray([0.0, 0.0, 0.0]))
        second_rotation = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
        second = (second_rotation, np.asarray([2.0, 4.0, 6.0]))

        rotation0, position0 = refine.interpolate_pose_correction(first, second, 0.0)
        rotation1, position1 = refine.interpolate_pose_correction(first, second, 1.0)
        rotation_half, position_half = refine.interpolate_pose_correction(first, second, 0.5)

        np.testing.assert_allclose(rotation0, first[0], atol=1e-12)
        np.testing.assert_allclose(position0, first[1], atol=1e-12)
        np.testing.assert_allclose(rotation1, second[0], atol=1e-12)
        np.testing.assert_allclose(position1, second[1], atol=1e-12)
        self.assertAlmostEqual(
            refine.rotation_angle_deg(rotation_half), 45.0, places=10
        )
        np.testing.assert_allclose(position_half, [1.0, 2.0, 3.0], atol=1e-12)

    def test_colmap_pose_conversion_round_trip(self) -> None:
        camera_to_world = Rotation.from_euler(
            "xyz", [12.0, -7.0, 31.0], degrees=True
        ).as_matrix()
        center = np.asarray([1.2, -0.4, 3.8])
        qvec, translation = refine.c2w_to_qvec_t(camera_to_world, center)
        restored_rotation, restored_center = refine.entry_to_c2w(
            {"q": qvec, "t": translation}
        )
        np.testing.assert_allclose(restored_rotation, camera_to_world, atol=1e-12)
        np.testing.assert_allclose(restored_center, center, atol=1e-12)


class FailureRecoveryTests(unittest.TestCase):
    def test_main_restores_lio_pose_and_preserves_depths_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / "export"
            sparse = export / "sparse" / "0"
            sparse.mkdir(parents=True)
            images = sparse / "images.txt"
            backup = sparse / "images_lio.txt"
            depths = sparse / "depths.txt"
            images.write_text("previous refined pose\n", encoding="utf-8")
            backup.write_text("original lio pose\n", encoding="utf-8")
            depths.write_bytes(b"lidar-depth-pose-data")
            depth_hash = refine.file_sha256(depths)
            args = argparse.Namespace(
                export=export,
                work_dir=Path(temporary) / "work",
                colmap=Path(temporary) / "colmap",
            )

            def fail_after_corruption(_args: argparse.Namespace) -> None:
                images.write_text("partial colmap pose\n", encoding="utf-8")
                raise RuntimeError("quality gate failed")

            with mock.patch.object(refine, "parse_args", return_value=args), mock.patch.object(
                refine, "refine", side_effect=fail_after_corruption
            ):
                with self.assertRaisesRegex(RuntimeError, "quality gate failed"):
                    refine.main()

            self.assertEqual(images.read_text(encoding="utf-8"), "original lio pose\n")
            self.assertEqual(refine.file_sha256(depths), depth_hash)


if __name__ == "__main__":
    unittest.main()
