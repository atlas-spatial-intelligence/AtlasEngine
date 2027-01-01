import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

from scripts.export_scan_depths import (export_scan_depths,
                                        match_scan, save_binary_xyz)
from scripts.export_s20_fisheye import export_fisheye
from scripts.colmap_io import _camera_c2w, parse_colmap_images_txt, validate_required_depths
from tests import test_s20_fisheye


class ScanDepthTests(unittest.TestCase):
    def prepare(self, root):
        bag, export, profile = test_s20_fisheye.FisheyeTests().fixture(root)
        export_fisheye(bag, export, profile)
        directory = export / 'info/deskewed_scans'
        directory.mkdir()
        world = np.array([[1, 2, 3], [-2, 1, 4], [3, -1, 2.]])
        rows = []
        for index, end in enumerate(np.arange(100.1, 101.51, .1)):
            rotation = Rotation.from_euler('z', (end - 100) * 30, degrees=True)
            translation = np.array([end - 100, 0, 0]) + rotation.apply([.02, -.01, .03])
            points = (world - translation) @ rotation.as_matrix()
            name = f'{index}.ply'
            save_binary_xyz(directory / name, points)
            rows.append(' '.join(map(str, [end - .1, end, *translation, *rotation.as_quat(), len(points), name])))
        (directory / 'scans.txt').write_text('\n'.join(rows))
        return export, world

    def test_real_packets_preserve_static_world_and_share_multiview_depths(self):
        with tempfile.TemporaryDirectory() as temporary:
            export, world = self.prepare(Path(temporary))
            report = export_scan_depths(export, min_points=2)
            self.assertEqual(report['images'], 24)
            self.assertEqual(report['unique_capture_times'], 6)
            depths = parse_colmap_images_txt(export / 'sparse/0/depths.txt')
            for depth in depths:
                path = export / 'depths' / depth['name']
                vertices = PlyData.read(str(path))['vertex']
                points = np.c_[vertices['x'], vertices['y'], vertices['z']]
                pose = _camera_c2w(depth)
                np.testing.assert_allclose(points @ pose[:3, :3].T + pose[:3, 3], world, atol=1e-6)
            self.assertEqual(sum(p.is_symlink() for p in (export / 'depths').glob('*.ply')), 18)
            self.assertEqual(validate_required_depths(export)['source'], report['source'])
            (export / 'depths' / depths[-1]['name']).unlink()
            with self.assertRaisesRegex(ValueError, 'fallback is disabled'):
                validate_required_depths(export)

    def test_missing_timing_and_insufficient_returns_preserve_previous_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            export, _ = self.prepare(Path(temporary))
            export_scan_depths(export, min_points=2)
            original = (export / 'sparse/0/depths.txt').read_bytes()
            with self.assertRaisesRegex(ValueError, 'Insufficient real'):
                export_scan_depths(export, min_points=10)
            self.assertEqual((export / 'sparse/0/depths.txt').read_bytes(), original)
            manifest = export / 'info/deskewed_scans/scans.txt'
            manifest.write_text('\n'.join(manifest.read_text().splitlines()[:3]))
            with self.assertRaisesRegex(ValueError, 'outside deskewed'):
                export_scan_depths(export, min_points=2)
            self.assertEqual((export / 'sparse/0/depths.txt').read_bytes(), original)

    def test_manifest_count_and_disagreeing_rig_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            export, _ = self.prepare(Path(temporary))
            rig_path = export / 'info/camera_rig.json'
            rig = json.loads(rig_path.read_text())
            rig['cameras']['2']['T_camera_lidar'][0][3] += .2
            rig_path.write_text(json.dumps(rig))
            with self.assertRaisesRegex(ValueError, 'Virtual views disagree'):
                export_scan_depths(export, min_points=2)
        with tempfile.TemporaryDirectory() as temporary:
            export, _ = self.prepare(Path(temporary))
            manifest = export / 'info/deskewed_scans/scans.txt'
            rows = manifest.read_text().splitlines()
            rows = [row.rsplit(' ', 2)[0] + ' 999 ' + row.rsplit(' ', 1)[1] for row in rows]
            manifest.write_text('\n'.join(rows))
            with self.assertRaisesRegex(ValueError, 'count differs'):
                export_scan_depths(export, min_points=2)

    def test_scan_gap_and_far_endpoint_rejected(self):
        scans = [{'begin': 1., 'end': 1.2}, {'begin': 1.4, 'end': 1.6}]
        with self.assertRaisesRegex(ValueError, 'unrecorded'):
            match_scan(scans, 1.25, .11)
        with self.assertRaisesRegex(ValueError, 'nearest residual'):
            match_scan(scans, 1.4, .11)
        self.assertIs(match_scan(scans, 1.2, .11), scans[0])

    def test_invalid_xyz_filtered_and_failed_publish_rolls_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            export, _ = self.prepare(Path(temporary))
            export_scan_depths(export, min_points=2)
            poses = export / 'sparse/0/depths.txt'
            report = export / 'info/depth_source.json'
            original_poses, original_report = poses.read_bytes(), report.read_bytes()
            replace = Path.replace

            def fail_report(path, target):
                if path.name == 'depth_source.json':
                    raise OSError('injected publish failure')
                return replace(path, target)

            with patch.object(Path, 'replace', fail_report):
                with self.assertRaisesRegex(OSError, 'injected'):
                    export_scan_depths(export, min_points=2)
            self.assertEqual(poses.read_bytes(), original_poses)
            self.assertEqual(report.read_bytes(), original_report)
            self.assertEqual(validate_required_depths(export)['images'], 24)
            for ply in (export / 'info/deskewed_scans').glob('*.ply'):
                save_binary_xyz(ply, np.array([[np.nan, 0, 0], [1000., 0, 0], [0., 0, 1]]))
            with self.assertRaisesRegex(ValueError, 'Insufficient real'):
                export_scan_depths(export, min_points=2)
