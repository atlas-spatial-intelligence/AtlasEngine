from app.worker import JobWorker


def test_enqueue_rejects_duplicate_job_across_actions() -> None:
    worker = JobWorker()

    assert worker.enqueue("job-1", "train") is True
    assert worker.enqueue("job-1", "train") is False
    assert worker.enqueue("job-1", "extract") is False
    assert worker.enqueue("job-2", "extract") is True

    assert worker.is_active("job-1") is True
    assert worker.is_active("job-2") is True
    assert worker._q.qsize() == 2
