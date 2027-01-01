import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app.pipeline import prepare_input


class PrepareInputTests(unittest.TestCase):
    def test_share_project_selects_sensor_bag_over_info_bag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'input').mkdir()
            with zipfile.ZipFile(root / 'input/sample.zip', 'w') as archive:
                archive.writestr('sample/info/info_recording.bag', b'metadata')
                archive.writestr('sample/all_recording.bag', b'sensors')
            with patch('app.pipeline.job_dir', return_value=root):
                kind, bag = prepare_input('sample')
            self.assertEqual(kind, 'ros1')
            self.assertEqual(bag.name, 'all_recording.bag')

    def test_ambiguous_archive_requires_explicit_bag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'input').mkdir()
            with zipfile.ZipFile(root / 'input/multiple.zip', 'w') as archive:
                archive.writestr('first.bag', b'first')
                archive.writestr('second.bag', b'second')
            with patch('app.pipeline.job_dir', return_value=root):
                with self.assertRaisesRegex(ValueError, '多个 .bag'):
                    prepare_input('multiple')
