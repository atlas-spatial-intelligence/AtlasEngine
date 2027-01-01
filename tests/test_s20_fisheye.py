import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation
import yaml

from scripts.export_s20_fisheye import BodyTrajectory, export_fisheye, project_polynomial
from scripts.colorize_fisheye_cloud import colorize_fisheye_cloud
from plyfile import PlyData, PlyElement
from scripts.colmap_io import _camera_c2w, parse_colmap_images_txt


class FisheyeTests(unittest.TestCase):
    def test_cloud_colorization_preserves_geometry_backup_and_repeatability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag, export, profile = self.fixture(root)
            source = export / 'sparse/0/points3D.ply'
            vertices = PlyData.read(str(source))['vertex'].data
            enriched = np.empty(len(vertices), dtype=[('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
                                                      ('intensity', 'f4'), ('red', 'u1'),
                                                      ('green', 'u1'), ('blue', 'u1')])
            for axis in ('x', 'y', 'z'):
                enriched[axis] = vertices[axis]
            enriched['intensity'] = np.arange(len(vertices))
            for name in ('red', 'green', 'blue'):
                enriched[name] = 23
            PlyData([PlyElement.describe(enriched, 'vertex')], comments=['original']).write(str(source))
            original = source.read_bytes()
            before = PlyData.read(str(source))['vertex'].data.copy()
            report = colorize_fisheye_cloud(bag, export, profile)
            self.assertGreater(report['colored_points'], 0)
            self.assertEqual(report['counts']['left']['accepted'], 6)
            self.assertEqual(report['counts']['right']['accepted'], 6)
            self.assertEqual(source.with_name('points3D_navigation.ply').read_bytes(), original)
            after = PlyData.read(str(source))['vertex'].data
            for axis in ('x', 'y', 'z'):
                np.testing.assert_array_equal(before[axis], after[axis])
                self.assertEqual(before.dtype[axis], after.dtype[axis])
            np.testing.assert_array_equal(before['intensity'], after['intensity'])
            self.assertEqual(PlyData.read(str(source)).comments, ['original'])
            first = source.read_bytes()
            colorize_fisheye_cloud(bag, export, profile)
            self.assertEqual(first, source.read_bytes())
            self.assertEqual(source.with_name('points3D_navigation.ply').read_bytes(), original)

    def test_separate_color_output_and_failed_coverage_do_not_change_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag, export, profile = self.fixture(root)
            source = export / 'sparse/0/points3D.ply'
            original = source.read_bytes()
            output = root / 'colored.ply'
            colorize_fisheye_cloud(bag, export, profile, output)
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix('.colorization.json').is_file())
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(source.with_name('points3D_navigation.ply').exists())
            trajectory = export / 'info/body_trajectory.txt'
            np.savetxt(trajectory, np.loadtxt(trajectory)[:5])
            with self.assertRaisesRegex(ValueError, 'Incomplete LiDAR trajectory'):
                colorize_fisheye_cloud(bag, export, profile)
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(source.with_name('points3D_navigation.ply').exists())

    def test_failed_color_report_publish_restores_previous_cloud_and_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            bag, export, profile = self.fixture(Path(temporary))
            colorize_fisheye_cloud(bag, export, profile)
            source = export / 'sparse/0/points3D.ply'
            report = export / 'info/fisheye_colorization.json'
            original, original_report = source.read_bytes(), report.read_bytes()
            replace = Path.replace

            def fail_report(path, target):
                if path.name == 'report.json':
                    raise OSError('injected color report failure')
                return replace(path, target)

            with patch.object(Path, 'replace', fail_report):
                with self.assertRaisesRegex(OSError, 'injected color report'):
                    colorize_fisheye_cloud(bag, export, profile)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(report.read_bytes(), original_report)

    def test_polynomial_projection_handles_axis_skew_and_back_hemisphere(self):
        p = {f'k{i}': 0.0 for i in range(2, 8)}
        p.update(A11=100., A12=2., A22=120., u0=50., v0=60., k2=.1)
        rays = np.array([[0, 0, 1], [0, 1, 1], [1, 0, -1]])
        uv = project_polynomial(rays, p)
        np.testing.assert_allclose(uv[0], [50, 60])
        rho = np.pi / 4 + .1 * (np.pi / 4) ** 2
        np.testing.assert_allclose(uv[1], [50 + 2 * rho, 60 + 120 * rho])
        theta = 3 * np.pi / 4
        np.testing.assert_allclose(uv[2], [50 + 100 * (theta + .1 * theta**2), 60])

    def fixture(self, root):
        bag, export = root / 's20.bag', root / 'export'
        (export / 'images').mkdir(parents=True)
        (export / 'sparse/0').mkdir(parents=True)
        (export / 'info').mkdir()
        for name in ('images.txt', 'cameras.txt'):
            (export / 'sparse/0' / name).write_text('# navigation\n')
        (export / 'info/extrinsics.txt').write_text('lidar_leftcamera:\n' + '\n'.join(' '.join(map(str, row)) for row in np.eye(4)))
        (export / 'sparse/0/points3D.ply').write_text(
            'ply\nformat ascii 1.0\nelement vertex 100\nproperty float x\nproperty float y\nproperty float z\nend_header\n'
            + ''.join(f'{i / 10} 0 2\n' for i in range(100)))
        times = np.linspace(100, 102, 21)
        positions = np.c_[times - 100, np.zeros((len(times), 2))]
        quats = Rotation.from_euler('z', (times - 100) * 30, degrees=True).as_quat()
        np.savetxt(export / 'info/body_trajectory.txt', np.c_[times, positions, quats])
        calibration = {'intrinsic': {}, 'extrinsic': {}, 'LIDAR_IMU_T': [.02, -.01, .03],
                       'LIDAR_IMU_R': {'data': np.eye(3).ravel().tolist()}}
        topics = {'left': '/left/compressed', 'right': '/right/compressed'}
        p = {f'k{i}': 0.0 for i in range(2, 8)}
        p.update(A11=20., A12=.1, A22=20., u0=32., v0=48.)
        for side, offset in [('left', .05), ('right', -.05)]:
            calibration['intrinsic']['fisheye_' + side] = {
                'model_type': 'POLYFISHEYE', 'image_width': 64, 'image_height': 96,
                'projection_parameters': p}
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler('z', offset * 100, degrees=True).as_matrix()
            transform[0, 3] = offset
            calibration['extrinsic']['lidar_' + side + 'camera'] = {'data': transform.ravel().tolist()}
        (root / 'calibration.yaml').write_text(yaml.safe_dump(calibration))
        profile = {'calibration': 'calibration.yaml', 'topics': topics, 'width': 64, 'height': 48,
                   'hfov_deg': 90, 'views': [{'name': 'front'}, {'name': 'up', 'pitch_deg': 45}]}
        profile_path = root / 'fisheye.yaml'
        profile_path.write_text(yaml.safe_dump(profile))
        store = get_typestore(Stores.ROS1_NOETIC)
        types = store.types
        with Writer(bag) as writer:
            connections = {side: writer.add_connection(topic, 'sensor_msgs/msg/CompressedImage', typestore=store)
                           for side, topic in topics.items()}
            encoded = cv2.imencode('.jpg', np.full((96, 64, 3), 100, np.uint8))[1]
            for index in range(6):
                ns = 100_200_000_000 + index * 200_000_000
                for side in topics:
                    header = types['std_msgs/msg/Header'](index, types['builtin_interfaces/msg/Time'](ns // 10**9, ns % 10**9), side)
                    msg = types['sensor_msgs/msg/CompressedImage'](header, 'jpeg', encoded)
                    writer.write(connections[side], ns, store.serialize_ros1(msg, msg.__msgtype__))
        return bag, export, profile_path

    def test_rig_export_preserves_each_capture_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag, export, profile = self.fixture(root)
            report = export_fisheye(bag, export, profile)
            self.assertEqual(report['images'], 24)
            self.assertEqual(report['cameras'], 4)
            rig = json.loads((export / 'info/camera_rig.json').read_text())
            for entry, frame in zip(parse_colmap_images_txt(export / 'sparse/0/images.txt'), rig['frames']):
                camera = rig['cameras'][str(entry['camera_id'])]
                world_lidar = _camera_c2w(entry) @ np.asarray(camera['T_camera_lidar'])
                expected_body = np.eye(4)
                expected_body[:3, :3] = Rotation.from_euler('z', (frame['timestamp'] - 100) * 30, degrees=True).as_matrix()
                expected_body[0, 3] = frame['timestamp'] - 100
                body_lidar = np.eye(4)
                body_lidar[:3, 3] = [.02, -.01, .03]
                np.testing.assert_allclose(world_lidar, expected_body @ body_lidar, atol=1e-9)
                image = cv2.imread(str(export / 'images' / entry['name']))
                self.assertEqual(image.shape, (48, 64, 3))
                self.assertGreater(image.min(), 95)

    def test_truncated_trajectory_is_rejected_before_replacing_navigation_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag, export, profile = self.fixture(root)
            path = export / 'info/body_trajectory.txt'
            rows = np.loadtxt(path)
            np.savetxt(path, rows[:5])
            sentinel = export / 'images/navigation.jpg'
            sentinel.write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'Incomplete LiDAR trajectory'):
                export_fisheye(bag, export, profile)
            self.assertEqual(sentinel.read_bytes(), b'original')

    def test_trajectory_slerp_and_unsupported_gap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'poses.txt'
            path.write_text('100 0 0 0 0 0 0 1\n101 2 0 0 0 0 1 0\n')
            trajectory = BodyTrajectory(path, max_gap=1.1)
            pose = trajectory.at(100.5)
            np.testing.assert_allclose(pose[:3, 3], [1, 0, 0])
            np.testing.assert_allclose(pose[:3, :3], Rotation.from_euler('z', 90, degrees=True).as_matrix(), atol=1e-12)
            self.assertIsNone(trajectory.at(99))
            self.assertIsNone(BodyTrajectory(path).at(100.5))
