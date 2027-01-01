from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from scripts.hba_refinement import DEFAULT_BINARY, refine_hba, sha256, stage_manifest
from scripts.normalize_scene_coordinates import SCHEMA as COORD_SCHEMA, normalize


def _write_ply(path: Path, xyz: np.ndarray) -> None:
    vertices = np.zeros(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    for axis, name in enumerate(('x', 'y', 'z')):
        vertices[name] = xyz[:, axis]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False, byte_order='<').write(str(path))


def _make_s20_export(root: Path, n_scans: int = 12) -> tuple[Path, Path]:
    export = root / 'export'
    (export / 'images').mkdir(parents=True)
    (export / 'sparse/0').mkdir(parents=True)
    (export / 'depths').mkdir(parents=True)
    (export / 'info/deskewed_scans').mkdir(parents=True)

    calib = root / 'calibration.yaml'
    calib.write_text(
        '%YAML:1.0\n'
        'LIDAR_IMU_R:\n'
        '  rows: 3\n'
        '  cols: 3\n'
        '  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]\n'
        'LIDAR_IMU_T: [0.05, -0.02, 0.10]\n'
    )

    body_lidar = np.eye(4)
    body_lidar[:3, 3] = [0.05, -0.02, 0.10]

    body_rows = []
    scan_rows = ['# begin end tx ty tz qx qy qz qw points file\n']
    # Build a flat floor plane below sensor height z=1.5 so normalize_scene_coordinates
    # finds a valid horizontal floor (>= 100 points at z < median(path_z) - 0.5).
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 16), np.linspace(-2.5, 2.5, 16))
    base_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.6)])
    for i in range(n_scans):
        t0 = 100.0 + i * 0.1
        t1 = t0 + 0.08
        tx, ty, tz = float(i) * 0.15, 0.0, 1.5
        body = np.eye(4)
        body[:3, 3] = [tx, ty, tz]
        body_rows.append([t1, tx, ty, tz, 0.0, 0.0, 0.0, 1.0])
        lidar = body @ body_lidar
        q_xyzw = Rotation.from_matrix(lidar[:3, :3]).as_quat()
        scan_name = f'{i:06d}.ply'
        _write_ply(export / 'info/deskewed_scans' / scan_name, base_pts)
        vals = [t0, t1, *lidar[:3, 3], *q_xyzw]
        scan_rows.append(' '.join(f'{v:.17g}' for v in vals) + f' {len(base_pts)} {scan_name}\n')

    np.savetxt(
        export / 'info/body_trajectory.txt',
        np.asarray(body_rows),
        fmt='%.17g',
        header='timestamp tx ty tz qx qy qz qw',
    )
    (export / 'info/deskewed_scans/scans.txt').write_text(''.join(scan_rows))
    (export / 'sparse/0/cameras.txt').write_text('1 PINHOLE 640 480 500 500 320 240\n')
    (export / 'sparse/0/images.txt').write_text('# raw LIO\n1 1 0 0 0 0 0 0 1 000001_left_front.jpg\n\n')
    _write_ply(export / 'sparse/0/points3D.ply', base_pts)
    (export / 'images/000001_left_front.jpg').write_bytes(b'dummy-jpeg')
    (export / 'info/camera_rig.json').write_text(json.dumps({
        'calibration': str(calib),
        'width': 640,
        'height': 480,
        'cameras': {
            '1': {
                'side': 'left',
                'view': 'front',
                'intrinsics': [500.0, 500.0, 320.0, 240.0],
                'T_camera_lidar': np.eye(4).tolist(),
            }
        },
        'frames': [
            {'name': '000001_left_front.jpg', 'camera_id': 1, 'timestamp': 100.28},
            {'name': '000002_left_front.jpg', 'camera_id': 1, 'timestamp': 100.58},
        ],
    }, indent=2))
    return export, calib


class HbaRefinementTests(unittest.TestCase):
    def test_default_binary_uses_hba_build(self) -> None:
        self.assertEqual(DEFAULT_BINARY.name, 'lidar_hba')
        self.assertEqual(DEFAULT_BINARY.parent.name, 'HBA-build')

    def test_stage_manifest_is_lidar_only_without_image_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export, _ = _make_s20_export(root, n_scans=12)
            # Note frame 000002_left_front.jpg does not even exist on disk: HBA manifest
            # must not read or hash camera images.
            manifest_path = stage_manifest(
                export,
                root / 'stage',
                {'max_pose_gap_sec': 0.3, 'hba_prepass': True, 'hba_only': True},
            )
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest['schema'], 'atlas_lidar_hba_v1')
            self.assertNotIn('cameras', manifest)
            self.assertNotIn('images', manifest)
            self.assertNotIn('require_cuda_sift', manifest['options'])
            self.assertNotIn('hba_prepass', manifest['options'])
            self.assertNotIn('hba_only', manifest['options'])
            self.assertEqual(len(manifest['body_frames']), 12)
            self.assertEqual(len(manifest['scans']), 12)
            self.assertFalse(any(k.startswith('images/') for k in manifest['source_hashes']))

    def test_refine_hba_publishes_hba_artifacts_and_normalizes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export, _ = _make_s20_export(root, n_scans=12)

            def fake_runner(manifest_path: Path, output_dir: Path) -> None:
                manifest = json.loads(manifest_path.read_text())
                output_dir.mkdir(parents=True, exist_ok=True)
                rows = []
                for frame in manifest['body_frames']:
                    T = np.asarray(frame['T_world_body'], dtype=np.float64)
                    t = T[:3, 3] + np.array([0.01, -0.02, 0.03])
                    q = Rotation.from_matrix(T[:3, :3]).as_quat()
                    rows.append([frame['timestamp'], *t, *q])
                np.savetxt(output_dir / 'optimized_body_poses.txt', np.asarray(rows), fmt='%.17g')
                (output_dir / 'hba_summary.json').write_text(json.dumps({
                    'mode': 'hba_only',
                    'solved': True,
                    'solution_written': True,
                    'termination_reason': 'hba_only',
                    'body_pose_count': len(rows),
                    'input_manifest_sha256': sha256(manifest_path),
                    'source_hashes': manifest['source_hashes'],
                }, indent=2))

            summary = refine_hba(export, options={'fusion_voxel_m': 0.03}, runner=fake_runner)
            self.assertEqual(summary['schema'], 'scanner_lidar_hba_v1')
            self.assertEqual(summary['mode'], 'hba_only')
            self.assertTrue((export / 'info/hba_refinement.json').is_file())
            self.assertTrue((export / 'info/hba_input.json').is_file())
            self.assertTrue((export / 'info/hba_baseline/body_trajectory.txt').is_file())
            self.assertTrue((export / 'sparse/0/images_lio.txt').is_file())
            self.assertFalse((export / 'info/optimized_landmarks.txt').exists())
            self.assertFalse((export / 'info/joint_body_refinement.json').exists())
            self.assertTrue(Path(summary['run_directory']).is_dir())
            self.assertEqual(Path(summary['run_directory']).parent.name, 'export_hba_runs')

            # Coordinate normalization should update info/hba_refinement.json hashes cleanly.
            log_path = root / 'extract.log'
            log_path.write_text('IMU Initials: Gravity: 0.0 0.0 -9.81\n')
            normalize(export, log_path)
            updated = json.loads((export / 'info/hba_refinement.json').read_text())
            self.assertEqual(updated['world_coordinate_frame'], COORD_SCHEMA)
            self.assertEqual(
                updated['body_trajectory_sha256'],
                sha256(export / 'info/body_trajectory.txt'),
            )

    def test_refine_hba_failure_leaves_original_export_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export, _ = _make_s20_export(root, n_scans=12)
            original_traj = (export / 'info/body_trajectory.txt').read_bytes()

            def failing_runner(manifest_path: Path, output_dir: Path) -> None:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / 'hba_summary.json').write_text(json.dumps({
                    'mode': 'hba_only',
                    'solved': False,
                    'solution_written': False,
                    'termination_reason': 'hba_error',
                }))

            with self.assertRaisesRegex(ValueError, 'did not write a solved result'):
                refine_hba(export, runner=failing_runner)

            self.assertEqual((export / 'info/body_trajectory.txt').read_bytes(), original_traj)
            self.assertFalse((export / 'info/hba_refinement.json').exists())
            self.assertFalse((export / 'info/hba_baseline').exists())


if __name__ == '__main__':
    unittest.main()
