import unittest

import numpy as np

from scripts.colorize_fisheye_cloud import FisheyeCloudColorizer


def camera():
    p = {f'k{i}': 0. for i in range(2, 8)}
    p.update(A11=40., A12=0., A22=40., u0=100., v0=100., maxIncidentAngle=100.)
    return {'model_type': 'POLYFISHEYE', 'image_width': 200, 'image_height': 200,
            'projection_parameters': p}


class CloudColorTests(unittest.TestCase):
    def test_header_pose_projection_bilinear_rgb_and_unseen_fallback(self):
        # Translation puts world [1, 0, 2] on the optical axis at (100, 100).
        transform = np.eye(4)
        transform[0, 3] = -1
        xyz = np.array([[1, 0, 2], [1, 0, -2], [1, 0, 0], [1, 0, 81.]])
        original = np.full((4, 3), 17, np.uint8)
        c = FisheyeCloudColorizer(xyz, original)
        image = np.zeros((200, 200, 3), np.uint8)
        image[100, 100] = [20, 60, 230]
        result = c.observe(image, camera(), transform, 'left')
        self.assertEqual(result['updated'], 1)
        np.testing.assert_array_equal(c.rgb[0], [230, 60, 20])
        np.testing.assert_array_equal(c.rgb[1:], original[1:])
        np.testing.assert_array_equal(c.xyz, xyz)
        np.testing.assert_array_equal(original, np.full((4, 3), 17))

    def test_occluded_point_does_not_receive_foreground_color(self):
        c = FisheyeCloudColorizer(np.array([[0, 0, 2.], [0, 0, 5.], [.01, 0, 5.]]),
                                  np.full((3, 3), 13, np.uint8))
        result = c.observe(np.full((200, 200, 3), [10, 80, 200], np.uint8), camera(), np.eye(4), 'left')
        self.assertEqual(result['projected'], 3)
        self.assertEqual(result['visible'], 1)
        np.testing.assert_array_equal(c.rgb[1:], np.full((2, 3), 13))

    def test_better_independent_camera_wins_without_virtual_view_averaging(self):
        c = FisheyeCloudColorizer(np.array([[0., 0, 4]]), np.zeros((1, 3), np.uint8))
        red = np.full((200, 200, 3), [0, 0, 200], np.uint8)
        blue = np.full((200, 200, 3), [200, 0, 0], np.uint8)
        c.observe(red, camera(), np.eye(4), 'left')
        closer = np.eye(4)
        closer[2, 3] = -2
        c.observe(blue, camera(), closer, 'right')
        # An identical repeated capture cannot alter the best color.
        c.observe(red, camera(), closer, 'right')
        np.testing.assert_array_equal(c.rgb[0], [0, 0, 200])
        self.assertEqual(c.side[0], 'right')

    def test_bilinear_sampling_and_more_than_opencv_remap_axis_limit(self):
        native = camera()
        native['projection_parameters']['u0'] = 100.5
        count = 40000
        c = FisheyeCloudColorizer(np.tile([0., 0, 2.], (count, 1)), np.zeros((count, 3), np.uint8))
        image = np.zeros((200, 200, 3), np.uint8)
        image[100, 100], image[100, 101] = [0, 20, 100], [0, 40, 200]
        c.observe(image, native, np.eye(4), 'left')
        np.testing.assert_array_equal(c.rgb, np.tile([150, 30, 0], (count, 1)))

    def test_invalid_image_and_nonfinite_geometry_rejected(self):
        with self.assertRaisesRegex(ValueError, 'finite world XYZ'):
            FisheyeCloudColorizer(np.array([[np.nan, 0, 0]]), np.zeros((1, 3)))
        c = FisheyeCloudColorizer(np.array([[0., 0, 2.]]), np.zeros((1, 3)))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            c.observe(np.zeros((10, 10, 3), np.uint8), camera(), np.eye(4), 'left')
