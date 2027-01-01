import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.extract_rosbag import normalize_export
from scripts.navigation_image import navigation_crop


class NavigationImageTests(unittest.TestCase):
    def test_s20_crop_preserves_intrinsics_and_requires_matching_profile(self):
        camera = dict(cam_width=640, cam_height=480)
        with self.assertRaises(ValueError):
            navigation_crop(camera, 1280, 800, True)
        camera['compressed_center_crop_from'] = [1280, 800]
        self.assertEqual(navigation_crop(camera, 1280, 800, True), (320, 160, 640, 480))
        self.assertIsNone(navigation_crop(camera, 640, 480, True))
        with self.assertRaises(ValueError):
            navigation_crop(camera, 1280, 800, False)
        with self.assertRaises(ValueError):
            navigation_crop(camera, 1280, 720, True)


class NormalizeExportTests(unittest.TestCase):
    def test_converts_images_and_preserves_two_line_colmap_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'images').mkdir()
            sparse = root / 'sparse/0'
            sparse.mkdir(parents=True)
            cv2.imwrite(str(root / 'images/00001.png'), np.zeros((8, 8, 3), np.uint8))
            cv2.imwrite(str(root / 'images/00002.png'), np.zeros((8, 8, 3), np.uint8))
            poses = sparse / 'images.txt'
            poses.write_text('# poses\n1 1 0 0 0 0 0 0 1 00001.png\n\n'
                             '2 1 0 0 0 1 0 0 1 00002.png\n0.0 0.0 -1\n')
            (sparse / 'points3D.txt').write_text('# points\n1 1 2 3 255 128 64 0\n')
            normalize_export(root)
            self.assertEqual(poses.read_text(), '# poses\n1 1 0 0 0 0 0 0 1 00001.jpg\n\n'
                             '2 1 0 0 0 1 0 0 1 00002.jpg\n0.0 0.0 -1\n')
            self.assertTrue((root / 'images/00001.jpg').is_file())
            self.assertFalse((root / 'images/00001.png').exists())
            self.assertIn('1.000000 2.000000 3.000000 255 128 64',
                          (sparse / 'points3D.ply').read_text())

    def test_preserves_recorded_lidar_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'images').mkdir()
            sparse = root / 'sparse/0'
            sparse.mkdir(parents=True)
            (sparse / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 scene.jpg\n\n')
            ply = sparse / 'points3D.ply'
            original = b'ply\noriginal lidar data'
            ply.write_bytes(original)
            normalize_export(root)
            self.assertEqual(ply.read_bytes(), original)
