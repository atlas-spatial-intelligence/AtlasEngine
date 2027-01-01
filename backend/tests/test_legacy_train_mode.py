import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.api.jobs import start_train
from app.pipeline import run_train_job
from app.store import JobStatus


def _job(root: Path, mode: str) -> SimpleNamespace:
    sparse = root / 'export/sparse/0'
    sparse.mkdir(parents=True)
    for name in ('images.txt', 'cameras.txt'):
        (sparse / name).write_text('')
    (sparse / 'points3D.ply').write_bytes(b'0' * 2048)
    return SimpleNamespace(status=JobStatus.ready, train_mode=mode, warning=None)


class LegacyTrainModeTests(unittest.TestCase):
    def test_retraining_legacy_job_uses_server_default(self) -> None:
        for legacy in ('edgs', 'vanilla'):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                meta = _job(root, legacy)
                with patch('app.api.jobs.load_meta', return_value=meta), \
                     patch('app.api.jobs.job_dir', return_value=root), \
                     patch('app.api.jobs.worker') as worker, \
                     patch('app.api.jobs.settings.train_mode', '3dgut_default'), \
                     patch('app.gut.validate_dataset'), \
                     patch('app.api.jobs.update_meta') as update, \
                     patch('app.api.jobs.to_out'):
                    worker.is_active.return_value = False
                    worker.enqueue.return_value = True
                    start_train('job')
                self.assertEqual(update.call_args.kwargs['train_mode'], '3dgut_default')

    def test_queued_legacy_job_trains_with_server_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'export/info').mkdir(parents=True)
            (root / 'export/info/coordinate_frame.json').write_text('{}')
            meta = SimpleNamespace(train_mode='edgs', auto_reconstruct=False)
            with patch('app.store.load_meta', return_value=meta), \
                 patch('app.pipeline.job_dir', return_value=root), \
                 patch('app.pipeline.settings.train_mode', '3dgut_default'), \
                 patch('app.pipeline.update_meta') as update, \
                 patch('app.gut.run') as run_gut:
                run_train_job('job')
            run_gut.assert_called_once_with('job')
            update.assert_any_call('job', train_mode='3dgut_default')
