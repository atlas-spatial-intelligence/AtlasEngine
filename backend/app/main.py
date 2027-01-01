"""Scanner FastAPI 入口。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.jobs import router as jobs_router
from .config import GUT_TRAIN_MODES, settings
from .gpu import query_gpus
from .worker import worker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    # Process-local queues cannot survive a restart. Never leave a task appearing
    # to run forever, and preserve trained models for mesh-only retries.
    from .store import list_jobs, resolve_ply, update_meta, JobStatus
    from .thumbnails import previews_ready, thumbnail_path
    for meta in list_jobs():
        if meta.status in (JobStatus.queued, JobStatus.extracting, JobStatus.training):
            update_meta(meta.id, status=JobStatus.failed, stage="interrupted",
                        error="后端重启中断了任务，请重新入队继续处理")
        if meta.mesh and meta.mesh.get("status") == "preparing":
            update_meta(meta.id, mesh={**meta.mesh, "status":"failed",
                        "error":"后端重启中断网格重建，可单独重试，无需重训"})
        if meta.status == JobStatus.ready:
            cover = thumbnail_path(meta, resolve_ply(meta.id))
            if cover and (not cover.is_file() or not previews_ready(cover)):
                worker.enqueue_thumbnail(meta.id)
    worker.start()
    yield


app = FastAPI(title="AtlasEngine", version="0.1", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(jobs_router)


@app.get("/api/health")
def health() -> dict:
    modes = list(GUT_TRAIN_MODES)
    return {
        "ok": True,
        "default_calib": str(settings.default_calib),
        "jobs_dir": str(settings.jobs_dir),
        "cuda_device": settings.cuda_device,
        "train_mode": settings.train_mode,
        "available_train_modes": modes,
        "v4_v5": {
            "cap_max": settings.v4_v5_cap_max,
            "stage1_cap_max": settings.v4_v5_stage1_cap_max,
            "epochs_fast": settings.v4_v5_epochs_fast,
            "epochs_quality": settings.v4_v5_epochs_quality,
            "glass_zones_path": str(settings.glass_zones_path) if settings.glass_zones_path else None,
        },
        "pose_refinement": {
            "enabled": settings.colmap_pose_refine_enabled,
            "multi_camera_ba": settings.colmap_pose_refine_enabled and settings.colmap_rig_ba_enabled,
            "ba_device": settings.colmap_rig_ba_device,
            "fallback": "lio",
        },
        "gut_supervision": {
            "depth_weight": settings.gut_depth_weight,
            "global_projection": settings.gut_depth_cache is not None,
        },
        "s20_fisheye_profile": str(settings.s20_fisheye_profile) if settings.s20_fisheye_profile else None,
    }


@app.get("/api/gpu")
def gpu_status() -> dict:
    """当前 GPU 利用率 / 显存（训练卡由 SCANNER_CUDA_DEVICE 指定）。"""
    return query_gpus()
