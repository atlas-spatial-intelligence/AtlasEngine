"""单机串行任务队列。"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Literal

from .pipeline import run_job, run_train_job
from .thumbnails import ensure_scene_images

log = logging.getLogger("scanner.worker")

JobAction = Literal["extract", "train", "mesh"]


class JobWorker:
    def __init__(self) -> None:
        self._q: queue.Queue[tuple[str, JobAction | Literal["thumbnail"]]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="scanner-worker", daemon=True)
        self._started = False
        self._active_jobs: set[str] = set()
        self._active_lock = threading.Lock()

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread.start()
        log.info("job worker started")

    def enqueue(self, job_id: str, action: JobAction = "extract") -> bool:
        """Queue one action per job at most, including the currently running action."""
        with self._active_lock:
            if job_id in self._active_jobs:
                log.warning(
                    "ignored duplicate submission job %s action=%s",
                    job_id,
                    action,
                )
                return False
            self._active_jobs.add(job_id)
        self._q.put((job_id, action))
        log.info("enqueued job %s action=%s (queue size ~%s)", job_id, action, self._q.qsize())
        return True

    def is_active(self, job_id: str) -> bool:
        with self._active_lock:
            return job_id in self._active_jobs

    def enqueue_thumbnail(self, job_id: str) -> None:
        # Keep GPU work serial without blocking submissions for this scene.
        self._q.put((job_id, "thumbnail"))

    def _loop(self) -> None:
        while True:
            job_id, action = self._q.get()
            try:
                log.info("processing job %s action=%s", job_id, action)
                if action == "thumbnail":
                    ensure_scene_images(job_id)
                elif action == "mesh":
                    from .mesh import run_mesh
                    run_mesh(job_id)
                elif action == "train":
                    run_train_job(job_id)
                else:
                    run_job(job_id)
                log.info("finished job %s action=%s", job_id, action)
            except Exception:  # noqa: BLE001
                log.exception("unhandled error in job %s action=%s", job_id, action)
            finally:
                if action != "thumbnail":
                    with self._active_lock:
                        self._active_jobs.discard(job_id)
                self._q.task_done()


worker = JobWorker()
