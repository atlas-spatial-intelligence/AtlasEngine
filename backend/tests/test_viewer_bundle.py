import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app.api.jobs import get_raw_cloud_ply, get_viewer_file
from app.gut import viewer_settings


class ViewerBundleTests(unittest.TestCase):
    def _bundle(self, root: Path, version: str) -> None:
        viewer = root / 'model/viewer'
        (viewer / '0_0').mkdir(parents=True)
        (viewer / 'lod-meta.json').write_text('{}')
        (viewer / '0_0/meta.json').write_text('{}')
        (viewer / 'export.json').write_text(json.dumps(dict(version_id=version)))
        (root / 'secret.txt').write_text('x')

    def test_serves_bundle_of_current_version_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._bundle(root, 'v1')
            meta = SimpleNamespace(current_version_id='v1')
            with patch('app.api.jobs.load_meta', return_value=meta), patch('app.api.jobs.job_dir', return_value=root):
                self.assertTrue(str(get_viewer_file('job', '0_0/meta.json').path).endswith('0_0/meta.json'))
                with self.assertRaises(HTTPException):
                    get_viewer_file('job', '../../secret.txt')
            meta.current_version_id = 'v2'                      # edited / restored another version
            with patch('app.api.jobs.load_meta', return_value=meta), patch('app.api.jobs.job_dir', return_value=root):
                with self.assertRaises(HTTPException):
                    get_viewer_file('job', 'lod-meta.json')

    def test_full_cloud_prefers_coloured_model_frame_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'point_clouds').mkdir()
            (root / 'point_clouds/raw_points_colored.ply').write_bytes(b'ply\n')
            meta = SimpleNamespace(name='scan')
            with patch('app.api.jobs.load_meta', return_value=meta), patch('app.api.jobs.job_dir', return_value=root):
                response = get_raw_cloud_ply('job')
                self.assertTrue(str(response.path).endswith('raw_points_colored.ply'))
                with self.assertRaises(HTTPException):        # no original archive in this fixture
                    get_raw_cloud_ply('job', variant='original')

    def test_direct_ply_can_request_settings_without_a_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._bundle(root, 'old')
            meta = SimpleNamespace(current_version_id='new')
            with patch('app.api.jobs.load_meta', return_value=meta), patch('app.api.jobs.job_dir', return_value=root), \
                    patch('app.api.jobs.resolve_ply', return_value=root / 'scene.ply'):
                response = get_viewer_file('job', 'settings.json')
                self.assertEqual(json.loads(response.body)['version'], 2)
                with self.assertRaises(HTTPException):
                    get_viewer_file('job', '0_0/meta.json')

    def test_viewer_follows_path_after_low_initial_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp)
            (export / 'sparse/0').mkdir(parents=True)
            poses = '1 1 0 0 0 0 -0.2 0 1 low.jpg\n\n'
            poses += ''.join(f'{i+2} 1 0 0 0 {-i} -1.4 0 1 {i}.jpg\n\n' for i in range(7))
            (export / 'sparse/0/images.txt').write_text(poses)
            camera = viewer_settings(export)['cameras'][0]['initial']
            self.assertEqual(camera['position'], [0, 1.4, 0])
            self.assertEqual(camera['target'], [1, 1.4, 0])

    def test_opening_view_avoids_nearby_wall_and_unknown_directions(self):
        import math
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp)
            sparse = export / 'sparse/0'
            sparse.mkdir(parents=True)
            (sparse / 'images.txt').write_text('1 1 0 0 0 0 -1.5 0 1 a.jpg\n\n')
            # A wall just ahead (+Z), a clear opening across zero azimuth (+X).
            rows = []
            for start, distance in ((-7, 5.), (11, .4)):
                for i in range(start, start + 15):
                    angle = math.radians((i + .5) * 5)
                    rows.append(f'{distance * math.cos(angle)} 1.5 {distance * math.sin(angle)}\n')
            (sparse / 'points3D.ply').write_text(
                f'ply\nformat ascii 1.0\nelement vertex {len(rows)}\n'
                'property float x\nproperty float y\nproperty float z\nend_header\n' + ''.join(rows))
            camera = viewer_settings(export)['cameras'][0]['initial']
            self.assertEqual(camera['position'], [0, 1.5, 0])
            self.assertGreater(camera['target'][0], .99)
            self.assertEqual(camera['target'][1], 1.5)

    def test_viewer_settings_start_at_first_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp)
            (export / 'sparse/0').mkdir(parents=True)
            # Identity rotation, camera centre at (1, 2, 3): t = -R c.
            (export / 'sparse/0/images.txt').write_text('1 1 0 0 0 -1 -2 -3 1 a.jpg\n\n')
            settings = viewer_settings(export)
            camera = settings['cameras'][0]['initial']
            self.assertEqual(settings['version'], 2)
            self.assertEqual([round(v, 6) for v in camera['position']], [1, 2, 3])
            self.assertEqual([round(v, 6) for v in camera['target']], [1, 2, 4])
