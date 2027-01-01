"""Jobs API：上传、列表、状态、PLY 产物、裁剪。"""

from __future__ import annotations

import shutil
import json
import math
import uuid
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ..config import GUT_TRAIN_MODES, LEGACY_TRAIN_MODES, TrainMode, settings
from ..init_cloud import resolve_init_cloud, sample_xyzrgb
from ..raw_cloud import export_raw_cloud_ply, resolve_colored_raw_cloud, resolve_raw_cloud, sample_colored_cloud
from ..outlier_filter import filter_init_cloud_outliers
from ..scene_geometry import (
    SceneGeometryError,
    fit_ground_plane,
    read_pcd_xyz,
    resolve_ground_cloud,
    resolve_scene_mesh,
)
from ..store import (
    JobMeta,
    JobStatus,
    add_ply_version,
    create_job,
    ensure_baseline_version,
    find_version,
    job_dir,
    list_jobs,
    load_meta,
    resolve_ply,
    restore_ply_version,
    update_meta,
    versions_dir,
)
from ..train_metrics import persist_train_metrics
from ..thumbnails import PREVIEW_FILES, preview_dir, previews_ready, thumbnail_path
from ..worker import worker

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class TrainSplitMetrics(BaseModel):
    iteration: int | None = None
    l1: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    lpips: float | None = None


class JobMetrics(BaseModel):
    gaussian_count: int | None = None
    source: str | None = None
    ply_path: str | None = None
    train: TrainSplitMetrics | None = None
    test: TrainSplitMetrics | None = None


class JobOut(BaseModel):
    id: str
    name: str
    status: JobStatus
    stage: str
    progress: float
    error: str | None = None
    warning: str | None = None
    created_at: str
    updated_at: str
    input_filename: str | None = None
    has_ply: bool = False
    ply_size_bytes: int | None = None
    ply_filename: str | None = None
    has_init_cloud: bool = False
    has_raw_cloud: bool = False
    has_colored_raw_cloud: bool = False
    has_viewer_lod: bool = False
    thumbnail_version: str | None = None
    preview_version: str | None = None
    has_mesh: bool = False
    up_axis: str | None = None
    metrics: JobMetrics | None = None
    train_mode: str | None = None
    auto_reconstruct: bool = False
    mesh: dict[str, Any] | None = None


def _ensure_metrics(meta: JobMeta) -> dict[str, Any] | None:
    """已有 metrics 直接返回；ready 且缺失时从日志/PLY 回填。"""
    if meta.metrics:
        return meta.metrics
    if meta.status != JobStatus.ready:
        return None
    metrics = persist_train_metrics(meta.id)
    if metrics is not None:
        update_meta(meta.id, metrics=metrics)
    return metrics


def to_out(meta: JobMeta) -> JobOut:
    ply = resolve_ply(meta.id)
    cover = thumbnail_path(meta, ply)
    init_cloud = resolve_init_cloud(job_dir(meta.id))
    frame_path = job_dir(meta.id) / "export/info/coordinate_frame.json"
    frame = json.loads(frame_path.read_text()) if frame_path.is_file() else {}
    metrics = _ensure_metrics(meta)
    train_mode = meta.train_mode or settings.train_mode
    return JobOut(
        id=meta.id,
        name=meta.name,
        status=meta.status,
        stage=meta.stage,
        progress=meta.progress,
        error=meta.error,
        warning=meta.warning,
        created_at=meta.created_at,
        updated_at=meta.updated_at,
        input_filename=meta.input_filename,
        has_ply=ply is not None,
        ply_size_bytes=ply.stat().st_size if ply is not None else None,
        ply_filename=ply.name if ply is not None else None,
        has_init_cloud=init_cloud is not None,
        has_raw_cloud=resolve_raw_cloud(job_dir(meta.id)) is not None or resolve_colored_raw_cloud(job_dir(meta.id)) is not None,
        has_colored_raw_cloud=resolve_colored_raw_cloud(job_dir(meta.id)) is not None,
        has_viewer_lod=_viewer_bundle(meta.id, meta) is not None,
        thumbnail_version=cover.stem if cover and cover.is_file() else None,
        preview_version=cover.stem if cover and previews_ready(cover) else None,
        has_mesh=resolve_scene_mesh(job_dir(meta.id)) is not None,
        up_axis=frame.get("up_axis"),
        metrics=JobMetrics.model_validate(metrics) if metrics else None,
        train_mode=train_mode,
        auto_reconstruct=meta.auto_reconstruct,
        mesh=meta.mesh,
    )


@router.get("", response_model=list[JobOut])
def get_jobs(response: Response) -> list[JobOut]:
    # 任务状态会持续变化，禁止浏览器/中间代理复用旧的空列表或旧进度。
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return [to_out(m) for m in list_jobs()]


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str) -> JobOut:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    return to_out(meta)


@router.post("/{job_id}/retry", response_model=JobOut)
def retry_job(job_id: str) -> JobOut:
    """失败任务重新入队：若已有 export 则重训，否则重新解析。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if worker.is_active(job_id):
        raise HTTPException(409, "该任务已在排队或处理中，请勿重复提交")
    if meta.status in (JobStatus.extracting, JobStatus.training):
        raise HTTPException(400, f"任务正在处理中（{meta.status}），无法重新入队")
    bags = list((job_dir(job_id) / "input").glob("*.bag"))
    zips = list((job_dir(job_id) / "input").glob("*.zip"))
    if not bags and not zips and not list((job_dir(job_id) / "input").rglob("metadata.yaml")):
        raise HTTPException(400, "input/ 下无可用 bag，无法重试")

    export = job_dir(job_id) / "export"
    images_txt = export / "sparse" / "0" / "images.txt"
    cameras_txt = export / "sparse" / "0" / "cameras.txt"
    can_retrain = images_txt.is_file() and cameras_txt.is_file()

    if can_retrain and meta.status in (JobStatus.failed, JobStatus.extracted, JobStatus.ready):
        # 失败发生在训练阶段或已解析：重新训练
        update_meta(
            job_id,
            status=JobStatus.training,
            stage="train_queued",
            progress=0.4,
            error=None,
        )
        if not worker.enqueue(job_id, "train"):
            raise HTTPException(409, "该任务已在排队或处理中，请勿重复提交")
    else:
        update_meta(
            job_id,
            status=JobStatus.extracting,
            stage="queued",
            progress=0.0,
            error=None,
            warning=None,
        )
        if not worker.enqueue(job_id, "extract"):
            raise HTTPException(409, "该任务已在排队或处理中，请勿重复提交")

    meta = load_meta(job_id)
    assert meta is not None
    return to_out(meta)


@router.post("/{job_id}/reset_extracted", response_model=JobOut)
def reset_to_extracted(job_id: str) -> JobOut:
    """手动回退到待训练（extracted），不立即开训。便于改点云后再训。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if meta.status in (JobStatus.extracting, JobStatus.training):
        raise HTTPException(400, f"任务正在处理中（{meta.status}），无法回退")
    if meta.status not in (JobStatus.ready, JobStatus.failed, JobStatus.extracted):
        raise HTTPException(400, f"当前状态 {meta.status} 不可回退到待训练")

    export = job_dir(job_id) / "export"
    images_txt = export / "sparse" / "0" / "images.txt"
    cameras_txt = export / "sparse" / "0" / "cameras.txt"
    if not images_txt.is_file() or not cameras_txt.is_file():
        raise HTTPException(400, "导出不完整（缺少 images.txt / cameras.txt），请先重新解析")

    points = export / "sparse" / "0" / "points3D.ply"
    warning = None
    if not points.is_file():
        warning = "points3D.ply 缺失，训练可能失败或质量较差"
    elif points.stat().st_size < 1024:
        warning = "points3D.ply 过小，训练质量可能较差"

    update_meta(
        job_id,
        status=JobStatus.extracted,
        stage="extract_done",
        progress=0.4,
        error=None,
        warning=warning,
        metrics=None,
    )
    meta = load_meta(job_id)
    assert meta is not None
    return to_out(meta)


@router.post("/{job_id}/train", response_model=JobOut)
def start_train(
    job_id: str,
    mode: TrainMode | None = None,
) -> JobOut:
    """解析完成后手动开始训练（也支持从 ready 重新训练）。

    mode: v5_instant_11ep_c7（默认快速档）、v4_hybrid_mcmc_sad5mm（极致质量档）、
    3dgut_default 或 3dgut_mcmc。缺省沿用任务上次的模式；旧记录改用服务器 SCANNER_TRAIN_MODE。
    """
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if worker.is_active(job_id):
        raise HTTPException(409, "该任务已在排队或训练中，请勿重复提交")
    if meta.status == JobStatus.training:
        raise HTTPException(400, "训练已在进行中")
    if meta.status == JobStatus.extracting:
        raise HTTPException(400, "仍在解析中，请等待解析完成")
    if meta.status not in (JobStatus.extracted, JobStatus.failed, JobStatus.ready):
        raise HTTPException(400, f"当前状态 {meta.status} 不可开始训练（需先完成解析）")

    export = job_dir(job_id) / "export"
    images_txt = export / "sparse" / "0" / "images.txt"
    cameras_txt = export / "sparse" / "0" / "cameras.txt"
    if not images_txt.is_file() or not cameras_txt.is_file():
        raise HTTPException(400, "导出不完整（缺少 images.txt / cameras.txt），请重新解析")

    points = export / "sparse" / "0" / "points3D.ply"
    warning = meta.warning
    if not points.is_file():
        warning = "points3D.ply 缺失，训练可能失败或质量较差"
    elif points.stat().st_size < 1024:
        warning = "points3D.ply 过小，训练质量可能较差"

    previous = (meta.train_mode or "").strip().lower()
    if previous in LEGACY_TRAIN_MODES:
        previous = ""
    train_mode = (mode or previous or settings.train_mode or "v5_instant_11ep_c7").strip().lower()
    if train_mode not in GUT_TRAIN_MODES:
        raise HTTPException(400, "mode 只能是 v5_instant_11ep_c7、v4_hybrid_mcmc_sad5mm、3dgut_default 或 3dgut_mcmc")

    from ..gut import validate_dataset
    try:
        validate_dataset(job_id, mode=train_mode)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc

    update_meta(
        job_id,
        status=JobStatus.training,
        stage="train_queued",
        progress=0.4,
        error=None,
        warning=warning,
        metrics=None,
        train_mode=train_mode,
    )
    if not worker.enqueue(job_id, "train"):
        raise HTTPException(409, "该任务已在排队或训练中，请勿重复提交")
    meta = load_meta(job_id)
    assert meta is not None
    return to_out(meta)


@router.post("/{job_id}/extract", response_model=JobOut)
def start_extract(job_id: str) -> JobOut:
    """重新解析 rosbag（复用已有 input，不重新上传）。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if worker.is_active(job_id):
        raise HTTPException(409, "该任务已在排队或处理中，请勿重复提交")
    if meta.status in (JobStatus.extracting, JobStatus.training):
        raise HTTPException(400, f"任务正在处理中（{meta.status}），无法重新解析")
    bags = list((job_dir(job_id) / "input").glob("*.bag"))
    zips = list((job_dir(job_id) / "input").glob("*.zip"))
    if not bags and not zips and not list((job_dir(job_id) / "input").rglob("metadata.yaml")):
        raise HTTPException(400, "input/ 下无可用 bag，无法解析")
    update_meta(
        job_id,
        status=JobStatus.extracting,
        stage="queued",
        progress=0.0,
        error=None,
        warning=None,
        ply_path=None,
        current_version_id=None,
    )
    if not worker.enqueue(job_id, "extract"):
        raise HTTPException(409, "该任务已在排队或处理中，请勿重复提交")
    meta = load_meta(job_id)
    assert meta is not None
    return to_out(meta)


class TrainingCurvePoint(BaseModel):
    iteration: int
    psnr: float
    gs_num: float
    gs_loss: float


class JobLogsOut(BaseModel):
    source: Literal["extract", "train", "mesh"] | None = None
    available: list[Literal["extract", "train", "mesh"]] = Field(default_factory=list)
    text: str = ""
    size: int = 0
    truncated: bool = False
    mtime: float | None = None
    curves: list[TrainingCurvePoint] = Field(default_factory=list)
    curve_stride: int = 10


def _curve_sample(line: str) -> TrainingCurvePoint | None:
    """Ignore progress messages, incomplete writes and non-finite loss values."""
    if "psnr" not in line:
        return None
    try:
        row = json.loads(line)
        step = int(row["step"])
        values = [float(row[key]) for key in ("psnr", "points", "loss")]
    except (ValueError, KeyError, TypeError, OverflowError):
        return None
    if step < 0 or not all(math.isfinite(value) for value in values):
        return None
    return TrainingCurvePoint(iteration=step, psnr=values[0], gs_num=values[1], gs_loss=values[2])


@lru_cache(maxsize=8)
def _read_training_curves(
    path: Path, size: int, mtime_ns: int,
) -> tuple[TrainingCurvePoint, ...]:
    del size, mtime_ns  # Invalidate the cache when the log grows or is replaced.
    samples: list[TrainingCurvePoint] = []
    last = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            point = _curve_sample(line)
            if point is None:
                continue
            if last and point.iteration < last.iteration:
                samples.clear()
            if samples and point.iteration == samples[-1].iteration:
                samples[-1] = point
            else:
                samples.append(point)
            last = point
    return tuple(samples)


def _training_curves(meta: JobMeta) -> list[TrainingCurvePoint]:
    path = job_dir(meta.id) / "train.log"
    try:
        stat = path.stat()
        return list(_read_training_curves(path, stat.st_size, stat.st_mtime_ns))
    except FileNotFoundError:
        return []


@router.get("/{job_id}/training-curves", response_model=list[TrainingCurvePoint])
def get_training_curves(job_id: str) -> list[TrainingCurvePoint]:
    """Read the current training run independently of log tabs and byte limits."""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    return _training_curves(meta)


def _tail_text(path: Path, max_bytes: int) -> tuple[str, int, bool, float]:
    size = path.stat().st_size
    mtime = path.stat().st_mtime
    if size == 0:
        return "", 0, False, mtime
    max_bytes = max(4_096, min(max_bytes, 2_000_000))
    truncated = size > max_bytes
    with path.open("rb") as f:
        if truncated:
            f.seek(size - max_bytes)
            data = f.read()
            # 丢弃可能被截断的首行半截
            nl = data.find(b"\n")
            if nl >= 0 and nl < len(data) - 1:
                data = data[nl + 1 :]
        else:
            data = f.read()
    text = data.decode("utf-8", errors="replace")
    return text, size, truncated, mtime


@router.get("/{job_id}/logs", response_model=JobLogsOut)
def get_job_logs(
    job_id: str,
    source: Literal["extract", "train", "mesh", "auto"] = "auto",
    max_bytes: int = 200_000,
    include_curves: bool = True,
) -> JobLogsOut:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")

    root = job_dir(job_id)
    extract_log = root / "extract.log"
    train_log = root / "train.log"
    mesh_log = root / "mesh.log"
    available: list[Literal["extract", "train", "mesh"]] = []
    if extract_log.is_file() and extract_log.stat().st_size > 0:
        available.append("extract")
    if train_log.is_file() and train_log.stat().st_size > 0:
        available.append("train")
    if mesh_log.is_file() and mesh_log.stat().st_size > 0:
        available.append("mesh")

    chosen: Literal["extract", "train", "mesh"] | None
    if source == "auto":
        if meta.mesh and meta.mesh.get("status") in ("preparing", "failed", "ready") and "mesh" in available:
            chosen = "mesh"
        elif meta.status == JobStatus.training and "train" in available:
            chosen = "train"
        elif meta.status in (
            JobStatus.extracting,
            JobStatus.queued,
            JobStatus.extracted,
        ) and "extract" in available:
            chosen = "extract"
        elif "train" in available:
            chosen = "train"
        elif "extract" in available:
            chosen = "extract"
        else:
            chosen = None
    else:
        chosen = source

    if chosen is None:
        return JobLogsOut(source=None, available=available, text="（暂无日志，等待任务开始…）")

    path = {
        "extract": extract_log,
        "train": train_log,
        "mesh": mesh_log,
    }[chosen]
    if not path.is_file():
        return JobLogsOut(
            source=chosen,
            available=available,
            text=f"（{chosen}.log 尚不存在）",
        )

    text, size, truncated, mtime = _tail_text(path, max_bytes)
    prefix = f"…（已截断，仅显示末尾 {max_bytes // 1024} KiB）\n\n" if truncated else ""
    curves = _training_curves(meta) if include_curves and source in ("auto", "train") else []
    return JobLogsOut(
        source=chosen,
        available=available,
        text=prefix + text,
        size=size,
        truncated=truncated,
        mtime=mtime,
        curves=curves,
        curve_stride=10,
    )


@router.post("", response_model=JobOut)
async def create_job_upload(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    auto_reconstruct: bool = Form(True),
) -> JobOut:
    filename = Path(file.filename or "upload.bag").name
    lower = filename.lower()
    if not (lower.endswith(".bag") or lower.endswith(".zip")):
        raise HTTPException(400, "仅支持 .bag 或 ROS2 bag 的 .zip")

    # 流式写入，避免整文件进内存
    meta = create_job(name=name or Path(filename).stem, input_filename=filename)
    dest = job_dir(meta.id) / "input" / filename
    written = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(8 * 1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > settings.max_upload_bytes:
                    raise HTTPException(413, "文件超过上传大小限制")
                out.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir(meta.id), ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(job_dir(meta.id), ignore_errors=True)
        raise HTTPException(500, f"保存上传失败: {exc}") from exc
    finally:
        await file.close()

    if written == 0:
        shutil.rmtree(job_dir(meta.id), ignore_errors=True)
        raise HTTPException(400, "空文件")

    update_meta(meta.id, auto_reconstruct=auto_reconstruct, train_mode=settings.train_mode)
    worker.enqueue(meta.id)
    meta = load_meta(meta.id)
    assert meta is not None
    return to_out(meta)


@router.get("/{job_id}/ply")
@router.get("/{job_id}/point_cloud.ply")
def get_ply(job_id: str) -> FileResponse:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    ply = resolve_ply(job_id)
    if ply is None:
        raise HTTPException(404, "PLY 尚未就绪")
    return FileResponse(
        ply,
        media_type="application/octet-stream",
        filename=f"{meta.name}{'.compressed.ply' if ply.name.endswith('.compressed.ply') else '.ply'}",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{job_id}/init_cloud.ply")
def get_init_cloud_ply(job_id: str) -> FileResponse:
    """解析阶段导出的融合点云 points3D.ply。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    ply = resolve_init_cloud(job_dir(job_id))
    if ply is None:
        raise HTTPException(404, "融合点云尚未就绪")
    return FileResponse(
        ply,
        media_type="application/octet-stream",
        filename=f"{meta.name}_points3D.ply",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{job_id}/raw_cloud.ply")
def get_raw_cloud_ply(job_id: str, variant: Literal["colored", "original"] = "colored") -> FileResponse:
    """全量点云（未降采样）。

    colored（默认，若已生成）：BA 后用全部视图融合着色，坐标与高斯模型一致（米制、Y 向上）。
    original：FAST-LIVO2 原始记录，保留原始 SLAM 坐标与导航相机颜色。
    """
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    colored = resolve_colored_raw_cloud(job_dir(job_id)) if variant == "colored" else None
    if colored is not None:
        return FileResponse(colored, media_type="application/octet-stream",
                            filename=f"{meta.name}_full_points_colored.ply", headers={"Cache-Control": "no-cache"})
    source = resolve_raw_cloud(job_dir(job_id))
    if source is None:
        raise HTTPException(404, "此任务未归档全量原始点云")
    try:
        ply = export_raw_cloud_ply(source)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, f"导出原始点云失败: {exc}") from exc
    return FileResponse(
        ply,
        media_type="application/octet-stream",
        filename=f"{meta.name}_raw_points.ply",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{job_id}/raw_cloud_preview")
def get_raw_cloud_preview(job_id: str, limit: int = 2_000_000) -> Response:
    """全量着色点云的均匀抽样预览（二进制：count×3 float32 xyz，随后 count×3 uint8 rgb）。"""
    if load_meta(job_id) is None:
        raise HTTPException(404, "job not found")
    cloud = resolve_colored_raw_cloud(job_dir(job_id))
    if cloud is None:
        raise HTTPException(404, "全量着色点云尚未生成")
    try:
        payload, count, total = sample_colored_cloud(cloud, limit)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, f"读取全量着色点云失败: {exc}") from exc
    return Response(payload, media_type="application/octet-stream",
                    headers={"X-Point-Count": str(count), "X-Point-Total": str(total),
                             "Access-Control-Expose-Headers": "X-Point-Count, X-Point-Total",
                             "Cache-Control": "no-cache"})


def _viewer_bundle(job_id: str, meta: JobMeta) -> Path | None:
    """Current streamed LOD bundle, only if it was built from the current Gaussian version."""
    root = job_dir(job_id) / "model/viewer"
    try:
        report = json.loads((root / "export.json").read_text())
    except (OSError, ValueError):
        return None
    if not (root / "lod-meta.json").is_file() or report.get("version_id") != meta.current_version_id:
        return None
    return root


@router.get("/{job_id}/thumbnail.webp")
def get_thumbnail(job_id: str, v: str | None = None) -> FileResponse:
    meta = load_meta(job_id)
    cover = thumbnail_path(meta, resolve_ply(job_id)) if meta else None
    if not cover or (v is not None and v != cover.stem) or not cover.is_file():
        raise HTTPException(404, "当前模型暂无缩略图")
    policy = "private, max-age=31536000, immutable" if v else "no-cache"
    return FileResponse(cover, media_type="image/webp", headers={"Cache-Control": policy})


@router.get("/{job_id}/viewer/{path:path}")
def get_viewer_file(job_id: str, path: str) -> Response:
    """Serve the current model's paired previews even if no LOD is available."""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if path.startswith("previews/"):
        cover = thumbnail_path(meta, resolve_ply(job_id))
        name = path.rsplit("/", 1)[-1]
        if (not cover or name not in PREVIEW_FILES or
                path != f"previews/{cover.stem}/{name}" or not previews_ready(cover)):
            raise HTTPException(404, "当前模型暂无对应视角的预览")
        return FileResponse(preview_dir(cover) / name, media_type="image/webp",
                            headers={"Cache-Control": "private, max-age=31536000, immutable"})
    root = _viewer_bundle(job_id, meta)
    if path == "settings.json" and (root is None or not (root / path).is_file()):
        # A restored or edited PLY may have no matching LOD. Keep the capture pose,
        # but never return the previous version's chunks.
        if resolve_ply(job_id) is not None:
            from ..gut import viewer_settings
            return JSONResponse(viewer_settings(job_dir(job_id) / "export"), headers={"Cache-Control": "no-store"})
    if root is None:
        raise HTTPException(404, "当前版本没有流式浏览包")
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise HTTPException(404, "文件不存在")
    media = {".json": "application/json", ".webp": "image/webp", ".png": "image/png"}.get(target.suffix, "application/octet-stream")
    return FileResponse(target, media_type=media, headers={"Cache-Control": "no-cache"})


@router.get("/{job_id}/scene_mesh.ply")
def get_scene_mesh(job_id: str) -> FileResponse:
    """场景三角网格，与当前 PLY 同处 LIO 世界系。

    支持显式导出的实测 LiDAR 场景三角网格。
    """
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    mesh = resolve_scene_mesh(job_dir(job_id))
    if mesh is None:
        raise HTTPException(
            404,
            "场景网格尚未就绪。请导出 LiDAR 表面网格，"
            "或从最终 SDF checkpoint 提取网格",
        )
    return FileResponse(
        mesh,
        media_type="application/octet-stream",
        filename=f"{meta.name}_mesh.ply",
        headers={"Cache-Control": "no-cache"},
    )


class GroundPlaneOut(BaseModel):
    """LIO 世界系下的地面平面，满足 normal · x + offset = 0，normal 指向上方。"""

    normal: list[float]
    offset: float
    inliers: int
    total: int
    inlier_ratio: float
    tilt_deg: float
    source: str


@router.get("/{job_id}/ground_plane", response_model=GroundPlaneOut)
def get_ground_plane(
    job_id: str,
    distance_threshold: float = 0.05,
    max_points: int = 200000,
) -> GroundPlaneOut:
    """拟合地面平面。

    FAST-LIVO2 的 gravity_align_en 是关闭的，LIO 世界的上方向取决于设备开机
    姿态，因此想把场景摆平、或把物体放到地面上，都要先解出这个平面。
    """
    if load_meta(job_id) is None:
        raise HTTPException(404, "job not found")
    frame_path = job_dir(job_id) / "export/info/coordinate_frame.json"
    if frame_path.is_file():
        frame = json.loads(frame_path.read_text())
        plane = frame["ground_plane"]
        return GroundPlaneOut(**plane, inlier_ratio=plane["inliers"] / plane["total"],
                              source="coordinate_frame.json")
    cloud = resolve_ground_cloud(job_dir(job_id))
    if cloud is None:
        raise HTTPException(404, "点云尚未就绪，无法拟合地面")
    try:
        points = read_pcd_xyz(cloud, max_points=max_points)
        plane = fit_ground_plane(points, distance_threshold=distance_threshold)
    except SceneGeometryError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"拟合地面失败: {exc}") from exc
    return GroundPlaneOut(**plane.as_dict(), source=cloud.name)


class InitPointsOut(BaseModel):
    count: int
    total: int
    stride: int
    positions: list[float]
    colors: list[float]


@router.get("/{job_id}/init_points", response_model=InitPointsOut)
def get_init_points(job_id: str, limit: int = 120000) -> InitPointsOut:
    """采样解析点云 xyz+rgb，供待训练阶段预览。"""
    if load_meta(job_id) is None:
        raise HTTPException(404, "job not found")
    ply = resolve_init_cloud(job_dir(job_id))
    if ply is None:
        raise HTTPException(404, "融合点云尚未就绪")
    try:
        return InitPointsOut(**sample_xyzrgb(ply, limit=limit))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"读取融合点云失败: {exc}") from exc


class OutlierFilterRequest(BaseModel):
    method: Literal["statistical", "radius"] = "statistical"
    nb_neighbors: int = Field(20, ge=5, le=100)
    std_ratio: float = Field(2.0, ge=0.5, le=8.0)
    radius: float = Field(0.15, gt=0.0, le=5.0)
    min_neighbors: int = Field(5, ge=1, le=100)
    backup: bool = True


class OutlierFilterResult(BaseModel):
    method: str
    input_count: int
    output_count: int
    removed: int
    backup_path: str | None = None
    params: dict


@router.post("/{job_id}/init_cloud/filter_outliers", response_model=OutlierFilterResult)
def post_filter_init_outliers(job_id: str, body: OutlierFilterRequest) -> OutlierFilterResult:
    """对融合点云 points3D.ply 做离群点剔除（默认统计滤波）。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if meta.status in (JobStatus.extracting, JobStatus.training):
        raise HTTPException(400, f"任务正在 {meta.status}，无法修改点云")
    ply = resolve_init_cloud(job_dir(job_id))
    if ply is None:
        raise HTTPException(404, "融合点云尚未就绪")
    try:
        result = filter_init_cloud_outliers(
            ply,
            method=body.method,
            nb_neighbors=body.nb_neighbors,
            std_ratio=body.std_ratio,
            radius=body.radius,
            min_neighbors=body.min_neighbors,
            backup=body.backup,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"离群点剔除失败: {exc}") from exc

    update_meta(job_id, stage="outlier_filtered", warning=None)
    return OutlierFilterResult(**result)


@router.get("/{job_id}/download")
def download_ply(job_id: str) -> FileResponse:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    ply = resolve_ply(job_id)
    if ply is None:
        raise HTTPException(404, "PLY 尚未就绪")
    suffix = ".compressed.ply" if ply.name.endswith(".compressed.ply") else ".ply"
    filename = f"{meta.name}_point_cloud{suffix}"
    return FileResponse(
        ply,
        media_type="application/octet-stream",
        filename=filename,
    )


class VersionOut(BaseModel):
    id: str
    filename: str
    created_at: str
    note: str | None = None
    size_bytes: int = 0
    source: str = "user"
    is_current: bool = False


class VersionsListOut(BaseModel):
    current_version_id: str | None = None
    versions: list[VersionOut]


def _versions_out(meta: JobMeta) -> VersionsListOut:
    current = meta.current_version_id
    # 若未登记 current，但 ply_path 指向某版本文件，则推导
    if current is None and meta.ply_path:
        for v in meta.versions:
            if v.filename == meta.ply_path or meta.ply_path.endswith(v.filename):
                current = v.id
                break
    items = [
        VersionOut(
            id=v.id,
            filename=Path(v.filename).name,
            created_at=v.created_at,
            note=v.note,
            size_bytes=v.size_bytes,
            source=v.source,
            is_current=v.id == current,
        )
        for v in reversed(meta.versions)
    ]
    return VersionsListOut(current_version_id=current, versions=items)


@router.get("/{job_id}/versions", response_model=VersionsListOut)
def list_versions(job_id: str) -> VersionsListOut:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    return _versions_out(meta)


@router.post("/{job_id}/versions", response_model=VersionsListOut)
async def upload_version(
    job_id: str,
    file: UploadFile = File(...),
    note: str | None = Form(None),
) -> VersionsListOut:
    """保存编辑后的 PLY 为新版本（新文件名），并设为当前。"""
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if meta.status != JobStatus.ready:
        raise HTTPException(400, "仅 ready 状态可保存版本")

    filename = file.filename or "edit.ply"
    if not filename.lower().endswith(".ply"):
        raise HTTPException(400, "仅支持 .ply 文件")

    try:
        ensure_baseline_version(job_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"归档当前版本失败: {exc}") from exc

    # 先写入临时文件再入库，保证版本文件名统一
    tmp = versions_dir(job_id) / f".upload_{uuid.uuid4().hex}.ply"
    written = 0
    try:
        with tmp.open("wb") as out:
            while True:
                chunk = await file.read(8 * 1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > settings.max_upload_bytes:
                    raise HTTPException(413, "文件超过上传大小限制")
                out.write(chunk)
    except HTTPException:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise HTTPException(500, f"保存失败: {exc}") from exc
    finally:
        await file.close()

    if written == 0:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, "空文件")

    try:
        add_ply_version(
            job_id,
            tmp,
            source="user",
            note=note or "编辑保存",
            make_current=True,
            copy=False,
        )
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise HTTPException(500, f"写入版本失败: {exc}") from exc

    worker.enqueue_thumbnail(job_id)

    meta = load_meta(job_id)
    assert meta is not None
    return _versions_out(meta)


@router.post("/{job_id}/versions/{version_id}/restore", response_model=VersionsListOut)
def restore_version(job_id: str, version_id: str) -> VersionsListOut:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    try:
        restore_ply_version(job_id, version_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, f"版本文件缺失: {exc}") from exc
    worker.enqueue_thumbnail(job_id)
    meta = load_meta(job_id)
    assert meta is not None
    return _versions_out(meta)


@router.get("/{job_id}/versions/{version_id}/download")
def download_version(job_id: str, version_id: str) -> FileResponse:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    version = find_version(job_id, version_id)
    if version is None:
        raise HTTPException(404, "version not found")
    path = job_dir(job_id) / version.filename
    if not path.is_file():
        raise HTTPException(404, "版本文件缺失")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=Path(version.filename).name,
        headers={"Content-Disposition": f'attachment; filename="{Path(version.filename).name}"'},
    )


@router.post("/{job_id}/mesh", response_model=JobOut)
def prepare_mesh(job_id: str) -> JobOut:
    meta = load_meta(job_id)
    if meta is None:
        raise HTTPException(404, "job not found")
    if worker.is_active(job_id):
        raise HTTPException(409, "任务处理中，请等待完成")
    if resolve_ply(job_id) is None:
        raise HTTPException(400, "请先完成高斯训练")
    if not worker.enqueue(job_id, "mesh"):
        raise HTTPException(409, "任务已入队")
    return to_out(load_meta(job_id))
