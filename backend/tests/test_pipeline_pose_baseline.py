from __future__ import annotations

import tempfile
import json
import unittest
from unittest.mock import patch
from pathlib import Path

from app.pipeline import (
    _archive_fast_livo_point_clouds,
    _estimate_image_rate_hz,
    _lidar_prior_camera_ba,
    _refresh_lio_pose_baseline,
    _refine_multicamera_poses,
)


class PoseBaselineTests(unittest.TestCase):
    def test_lidar_prior_ba_builds_the_cloud_first_and_passes_its_scan_poses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            seen = []
            def completed(command, **kwargs):
                seen.append(Path(command[2]).name)
                if command[2].endswith('build_dense_cloud.py'):
                    output = Path(command[command.index('--output') + 1])
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text('cloud')
                    output.with_suffix('.scans.txt').write_text('scans')
                else:
                    self.assertEqual(command[command.index('--map-ply') + 1], str(root / 'point_clouds/full_points.ply'))
                    self.assertEqual(command[command.index('--map-scans') + 1], str(root / 'point_clouds/full_points.scans.txt'))
                    self.assertEqual(command[command.index('--gate-sigma') + 1], '3.0')
                    (export / 'info/lidar_prior_ba.json').write_text('{"applied":true}')
            with patch('app.pipeline.settings.colmap_bin', Path('/bin/true')), patch('app.pipeline.update_meta'), patch(
                'app.pipeline._run', side_effect=completed
            ):
                self.assertEqual(_lidar_prior_camera_ba('fixture', export, root, root/'log'), (None, True))
            self.assertEqual(seen, ['build_dense_cloud.py', 'lidar_prior_ba.py'])
            report = json.loads((export / 'info/colmap_pose_refinement.json').read_text())
            self.assertEqual(report['reason'], 's20_lidar_prior_ba')

    def test_lidar_prior_ba_failure_warns_and_keeps_the_cloud(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            def run(command, **kwargs):
                if command[2].endswith('build_dense_cloud.py'):
                    output = Path(command[command.index('--output') + 1])
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text('cloud')
                    return
                (export / 'info/lidar_prior_ba.json').write_text('{"applied":false,"reason":"gate"}')
                raise RuntimeError('LiDAR-prior BA quality gate failed: reprojection_error')
            with patch('app.pipeline.settings.colmap_bin', Path('/bin/true')), patch('app.pipeline.update_meta'), patch(
                'app.pipeline._run', side_effect=run
            ):
                warning, built = _lidar_prior_camera_ba('fixture', export, root, root/'log')
            self.assertIn('reprojection_error', warning)
            self.assertTrue(built)
            self.assertEqual(json.loads((export / 'info/colmap_pose_refinement.json').read_text())['status'], 'failed')

    def test_lidar_prior_ba_without_cloud_skips_the_ba(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            calls = []
            def failed(command, **kwargs):
                calls.append(command[2])
                raise RuntimeError('out of memory')
            with patch('app.pipeline.update_meta'), patch('app.pipeline._run', side_effect=failed):
                warning, built = _lidar_prior_camera_ba('fixture', export, root, root/'log')
            self.assertEqual(len(calls), 1)
            self.assertFalse(built)
            self.assertIn('out of memory', warning)

    def test_rig_ba_routes_to_dedicated_solver_with_quality_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            def completed(command, **kwargs):
                self.assertIn('refine_camera_rig_colmap.py', command[1])
                self.assertIn('--min-native-observations', command)
                self.assertIn('--max-rotation-correction', command)
                self.assertEqual(command[command.index('--ba-device') + 1], 'auto')
                (export / 'info/colmap_pose_refinement.json').write_text('{"applied":true}')
            with patch('app.pipeline.settings.colmap_rig_ba_enabled', True), patch(
                'app.pipeline.settings.colmap_bin', Path('/bin/true')
            ), patch('app.pipeline.update_meta'), patch('app.pipeline._run', side_effect=completed):
                self.assertIsNone(_refine_multicamera_poses('fixture', export, root, root/'log'))

    def test_rig_ba_subprocess_interruption_restores_lio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            sparse = export / 'sparse/0'
            sparse.mkdir(parents=True)
            (sparse/'images_lio.txt').write_text('complete LIO poses')
            (sparse/'images.txt').write_text('old poses')
            def interrupted(*args, **kwargs):
                (sparse/'images.txt').write_text('partially published BA poses')
                (sparse/'images_colmap_refined.txt').write_text('stale candidate')
                raise RuntimeError('process terminated')
            with patch('app.pipeline.settings.colmap_rig_ba_enabled', True), patch(
                'app.pipeline.settings.colmap_bin', Path('/bin/true')
            ), patch('app.pipeline.update_meta'), patch('app.pipeline._run', side_effect=interrupted):
                warning = _refine_multicamera_poses('fixture', export, root, root/'log')
            self.assertIn('process terminated', warning)
            self.assertEqual((sparse/'images.txt').read_text(), 'complete LIO poses')
            self.assertFalse((sparse/'images_colmap_refined.txt').exists())
            self.assertFalse(json.loads((export/'info/colmap_pose_refinement.json').read_text())['applied'])

    def test_rig_ba_resolves_colmap_command_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            (export / 'info').mkdir(parents=True)
            seen = {}
            def completed(command, **kwargs):
                seen['colmap'] = command[command.index('--colmap') + 1]
                (export / 'info/colmap_pose_refinement.json').write_text('{"applied":true}')
            with patch('app.pipeline.settings.colmap_rig_ba_enabled', True), patch(
                'app.pipeline.settings.colmap_bin', Path('true')
            ), patch('app.pipeline.update_meta'), patch('app.pipeline._run', side_effect=completed):
                self.assertIsNone(_refine_multicamera_poses('fixture', export, root, root/'log'))
            self.assertTrue(Path(seen['colmap']).is_absolute())

    def test_rig_ba_missing_colmap_keeps_lio_poses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / 'export'
            sparse = export / 'sparse/0'
            sparse.mkdir(parents=True)
            (export / 'info').mkdir(parents=True)
            (sparse/'images_lio.txt').write_text('complete LIO poses')
            with patch('app.pipeline.settings.colmap_rig_ba_enabled', True), patch(
                'app.pipeline.settings.colmap_bin', Path('colmap-not-installed-fixture')
            ), patch('app.pipeline.update_meta'), patch('app.pipeline._run') as run:
                warning = _refine_multicamera_poses('fixture', export, root, root/'log')
                run.assert_not_called()
            self.assertIn('LIO', warning)
            self.assertEqual((sparse/'images.txt').read_text(), 'complete LIO poses')

    def test_rig_ba_can_be_disabled_without_changing_poses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root/'export'
            (export/'info').mkdir(parents=True)
            with patch('app.pipeline.settings.colmap_rig_ba_enabled', False), patch('app.pipeline._run') as run:
                self.assertIsNone(_refine_multicamera_poses('fixture', export, root, root/'log'))
                run.assert_not_called()
            report = json.loads((export/'info/colmap_pose_refinement.json').read_text())
            self.assertEqual(report['reason'], 'multi_camera_ba_disabled')

    def test_result_bag_uses_task_local_lidar_without_shared_pcd(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "export/info").mkdir(parents=True)
            (root / "export/sparse/0").mkdir(parents=True)
            (root / "export/depths").mkdir()
            (root / "export/info/extraction.json").write_text(
                '{"adapter":"upstream-ros1","processed_bag":true}'
            )
            (root / "export/sparse/0/points3D.ply").write_bytes(b"recorded map")
            (root / "export/depths/00001.ply").write_bytes(b"recorded scan")
            with patch("app.pipeline.settings.fast_livo_pcd_dir", root / "missing"):
                manifest = _archive_fast_livo_point_clouds(root)
            self.assertEqual(manifest["source"], "processed_bag")
            self.assertEqual(manifest["depths_dir"], "export/depths")
            self.assertTrue((root / "point_clouds/manifest.json").is_file())

    def test_estimates_low_image_rate_from_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / "export"
            timestamps = export / "images" / "left" / "leftImgTime.txt"
            timestamps.parent.mkdir(parents=True)
            timestamps.write_text(
                "1 100.0\n2 102.0\n3 104.0\n4 106.0\n", encoding="utf-8"
            )
            self.assertAlmostEqual(_estimate_image_rate_hz(export) or 0.0, 0.5)

    def test_refreshes_lio_backup_and_removes_stale_refinement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / "export"
            sparse = export / "sparse" / "0"
            info = export / "info"
            sparse.mkdir(parents=True)
            info.mkdir()
            (sparse / "images.txt").write_text("new extraction\n", encoding="utf-8")
            (sparse / "images_lio.txt").write_text("old extraction\n", encoding="utf-8")
            (sparse / "images_colmap_refined.txt").write_text(
                "stale refined\n", encoding="utf-8"
            )
            (info / "colmap_pose_refinement.json").write_text(
                "{}\n", encoding="utf-8"
            )

            backup = _refresh_lio_pose_baseline(export)

            self.assertEqual(backup.read_text(encoding="utf-8"), "new extraction\n")
            self.assertFalse((sparse / "images_colmap_refined.txt").exists())
            self.assertFalse((info / "colmap_pose_refinement.json").exists())

    def test_hba_export_preserves_lio_baseline_and_uses_hba_settings(self) -> None:
        from app.config import settings

        # External GPLv2 HBA binary is opt-in in the open-source distribution.
        self.assertFalse(settings.hba_enabled)
        self.assertEqual(settings.hba_binary.name, "lidar_hba")
        self.assertEqual(settings.hba_binary.parent.name, "HBA-build")

        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / "export"
            sparse = export / "sparse" / "0"
            info = export / "info"
            sparse.mkdir(parents=True)
            info.mkdir()
            (sparse / "images.txt").write_text("hba poses\n", encoding="utf-8")
            (sparse / "images_lio.txt").write_text("original lio poses\n", encoding="utf-8")
            (info / "hba_refinement.json").write_text('{"mode":"hba_only"}\n', encoding="utf-8")

            backup = _refresh_lio_pose_baseline(export)
            self.assertEqual(backup.read_text(encoding="utf-8"), "original lio poses\n")

            (sparse / "images_lio.txt").unlink()
            with self.assertRaisesRegex(ValueError, "LIO camera baseline"):
                _refresh_lio_pose_baseline(export)

    def test_archives_raw_and_downsampled_fast_livo_clouds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "shared_pcd"
            source.mkdir()
            raw = b"raw-cloud" * 256
            downsampled = b"downsampled-cloud" * 128
            (source / "all_raw_points.pcd").write_bytes(raw)
            (source / "all_downsampled_points.pcd").write_bytes(downsampled)
            root = base / "job"
            root.mkdir()

            with patch("app.pipeline.settings.fast_livo_pcd_dir", source):
                manifest = _archive_fast_livo_point_clouds(root)

            self.assertEqual((root / "point_clouds" / "all_raw_points.pcd").read_bytes(), raw)
            self.assertEqual(
                (root / "point_clouds" / "all_downsampled_points.pcd").read_bytes(),
                downsampled,
            )
            self.assertIn("raw", manifest["files"])
            self.assertTrue((root / "point_clouds" / "manifest.json").is_file())

    def test_rejects_stale_raw_cloud(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "shared_pcd"
            source.mkdir()
            raw_path = source / "all_raw_points.pcd"
            raw_path.write_bytes(b"raw-cloud" * 256)
            root = base / "job"
            root.mkdir()

            with patch("app.pipeline.settings.fast_livo_pcd_dir", source):
                with self.assertRaisesRegex(RuntimeError, "原始全局点云未能归档"):
                    _archive_fast_livo_point_clouds(
                        root,
                        extraction_started_ns=raw_path.stat().st_mtime_ns + 10_000_000_000,
                    )


if __name__ == "__main__":
    unittest.main()
