"""任务元数据读写（每个 job 一个 meta.json）。"""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .config import settings


class JobStatus(str, Enum):
    queued = "queued"
    extracting = "extracting"
    extracted = "extracted"  # 解析完成，等待手动开始训练
    training = "training"
    ready = "ready"
    failed = "failed"


class PlyVersion(BaseModel):
    id: str
    filename: str  # relative to job dir, under model/versions/
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    note: str | None = None
    size_bytes: int = 0
    source: str = "user"  # training | baseline | user | restore


class JobMeta(BaseModel):
    id: str
    name: str
    status: JobStatus = JobStatus.queued
    stage: str = "queued"
    progress: float = 0.0
    error: str | None = None
    warning: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    input_filename: str | None = None
    ply_path: str | None = None  # relative to job dir, or absolute under job
    versions: list[PlyVersion] = Field(default_factory=list)
    current_version_id: str | None = None
    # 训练完成后的 3DGS 数量与视角质量指标（PSNR/SSIM/LPIPS）
    metrics: dict[str, Any] | None = None
    # 下次/最近一次训练模式：v5_instant_11ep_c7 | v4_hybrid_mcmc_sad5mm | 3dgut_default | 3dgut_mcmc
    train_mode: str | None = None
    # FAST-LIVO2 原始/降采样全局点云的任务内归档信息。
    point_clouds: dict[str, Any] | None = None

    auto_reconstruct: bool = False
    mesh: dict[str, Any] | None = None

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()


_lock = threading.Lock()


def job_dir(job_id: str) -> Path:
    return settings.jobs_dir / job_id


def meta_path(job_id: str) -> Path:
    return job_dir(job_id) / "meta.json"


def ensure_job_dirs(job_id: str) -> Path:
    root = job_dir(job_id)
    (root / "input").mkdir(parents=True, exist_ok=True)
    (root / "export").mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(parents=True, exist_ok=True)
    (root / "model" / "versions").mkdir(parents=True, exist_ok=True)
    return root


def versions_dir(job_id: str) -> Path:
    path = job_dir(job_id) / "model" / "versions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _version_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def add_ply_version(
    job_id: str,
    source_file: Path,
    *,
    source: str = "user",
    note: str | None = None,
    make_current: bool = True,
    copy: bool = True,
) -> PlyVersion:
    """将 PLY 存入 versions/（不同文件名），并可选设为当前版本。"""
    meta = load_meta(job_id)
    if meta is None:
        raise KeyError(f"job not found: {job_id}")
    if not source_file.is_file():
        raise FileNotFoundError(str(source_file))

    ver_id = uuid.uuid4().hex[:10]
    stamp = _version_stamp()
    lower_name = source_file.name.lower()
    if lower_name.endswith(".compressed.ply"):
        suffix = ".compressed.ply"
    else:
        suffix = source_file.suffix or ".ply"
    filename = f"{source}_{stamp}_{ver_id}{suffix}"
    dest = versions_dir(job_id) / filename
    if copy:
        shutil.copy2(source_file, dest)
    else:
        # 调用方已写入临时文件，移入正式版本名
        if source_file.resolve() != dest.resolve():
            shutil.move(str(source_file), str(dest))

    version = PlyVersion(
        id=ver_id,
        filename=str(dest.relative_to(job_dir(job_id))),
        note=note,
        size_bytes=dest.stat().st_size,
        source=source,
    )
    meta.versions.append(version)
    if make_current:
        meta.ply_path = version.filename
        meta.current_version_id = version.id
    save_meta(meta)
    return version


def ensure_baseline_version(job_id: str) -> PlyVersion | None:
    """首次保存前，若尚无版本记录，把当前 PLY 归档为 baseline。"""
    meta = load_meta(job_id)
    if meta is None:
        return None
    if meta.versions:
        return None
    ply = resolve_ply(job_id)
    if ply is None:
        return None
    return add_ply_version(
        job_id,
        ply,
        source="baseline",
        note="保存前的服务器版本",
        make_current=False,
    )


def find_version(job_id: str, version_id: str) -> PlyVersion | None:
    meta = load_meta(job_id)
    if meta is None:
        return None
    for v in meta.versions:
        if v.id == version_id:
            return v
    return None


def restore_ply_version(job_id: str, version_id: str) -> PlyVersion:
    meta = load_meta(job_id)
    if meta is None:
        raise KeyError(f"job not found: {job_id}")
    version = find_version(job_id, version_id)
    if version is None:
        raise KeyError(f"version not found: {version_id}")
    path = job_dir(job_id) / version.filename
    if not path.is_file():
        raise FileNotFoundError(version.filename)
    update_meta(
        job_id,
        ply_path=version.filename,
        current_version_id=version.id,
        stage="restored",
    )
    return version


def save_meta(meta: JobMeta) -> None:
    meta.touch()
    path = meta_path(meta.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        pending = path.with_suffix(".tmp")
        pending.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        pending.replace(path)


def load_meta(job_id: str) -> JobMeta | None:
    path = meta_path(job_id)
    if not path.exists():
        return None
    with _lock:
        data = json.loads(path.read_text(encoding="utf-8"))
    return JobMeta.model_validate(data)


def update_meta(job_id: str, **kwargs: Any) -> JobMeta:
    meta = load_meta(job_id)
    if meta is None:
        raise KeyError(f"job not found: {job_id}")
    for key, value in kwargs.items():
        setattr(meta, key, value)
    save_meta(meta)
    return meta


def list_jobs() -> list[JobMeta]:
    jobs: list[JobMeta] = []
    if not settings.jobs_dir.exists():
        return jobs
    for child in sorted(settings.jobs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir():
            continue
        meta = load_meta(child.name)
        if meta is not None:
            jobs.append(meta)
    return jobs


def create_job(name: str, input_filename: str) -> JobMeta:
    job_id = uuid.uuid4().hex[:12]
    ensure_job_dirs(job_id)
    meta = JobMeta(id=job_id, name=name, input_filename=input_filename)
    save_meta(meta)
    return meta


def resolve_ply(job_id: str) -> Path | None:
    """返回当前展示用的 PLY：优先 meta.ply_path，否则最新 iteration。"""
    meta = load_meta(job_id)
    if meta and meta.ply_path:
        p = Path(meta.ply_path)
        if not p.is_absolute():
            p = job_dir(job_id) / p
        if p.is_file():
            return p
    return resolve_latest_iteration_ply(job_id)


def resolve_latest_iteration_ply(job_id: str) -> Path | None:
    """返回 model/point_cloud/iteration_*/point_cloud.ply 中最新一次。"""
    model = job_dir(job_id) / "model" / "point_cloud"
    if not model.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for d in model.iterdir():
        if not d.is_dir() or not d.name.startswith("iteration_"):
            continue
        try:
            it = int(d.name.split("_", 1)[1])
        except ValueError:
            continue
        ply = d / "point_cloud.ply"
        if ply.is_file():
            candidates.append((it, ply))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]
