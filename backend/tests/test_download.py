import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote

from app.api.jobs import download_ply


class DownloadTests(unittest.TestCase):
    def test_unicode_scene_name_uses_encoded_download_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            ply = Path(temporary) / 'scene.ply'
            ply.write_bytes(b'ply\n')
            with patch('app.api.jobs.load_meta', return_value=SimpleNamespace(name='扫描场景')), \
                 patch('app.api.jobs.resolve_ply', return_value=ply):
                response = download_ply('job')
            disposition = response.headers['content-disposition']
            self.assertTrue(disposition.startswith("attachment; filename*=utf-8''"))
            self.assertEqual(unquote(disposition.split("''", 1)[1]), '扫描场景_point_cloud.ply')
