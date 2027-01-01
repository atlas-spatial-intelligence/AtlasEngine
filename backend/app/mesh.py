"""Generate measured LiDAR mesh independently of Gaussian training status."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from .config import settings
from .input_quality import check_export
from .store import job_dir, load_meta, update_meta


def run_mesh(job_id: str) -> None:
    root = job_dir(job_id)
    state = {"status": "preparing", "stage": "preflight", "error": None}
    previous = load_meta(job_id).mesh or {}
    if previous.get("quality"):
        state["quality"] = previous["quality"]
    update_meta(job_id, mesh=dict(state))
    try:
        if not settings.mesh_enabled:
            raise ValueError("服务器未启用实测网格重建")
        state["quality"] = check_export(root, require_preflight=load_meta(job_id).auto_reconstruct)
        state["stage"] = "mesh"
        update_meta(job_id, mesh=dict(state))
        script = Path(__file__).resolve().parents[2] / "scripts/export_lidar_mesh.py"
        command = [str(settings.extract_python), str(script), "--job", str(root)]
        log = root / "mesh.log"
        with log.open("a") as stream:
            stream.write("\n" + repr(command) + "\n")
            stream.flush()
            result = subprocess.run(
                command, env=dict(os.environ, OMP_NUM_THREADS="8"),
                stdout=stream, stderr=subprocess.STDOUT,
                timeout=settings.mesh_build_timeout_sec,
            )
        if result.returncode:
            raise RuntimeError("实测网格生成失败：" + log.read_text(errors="replace")[-2500:])
        from .scene_geometry import resolve_scene_mesh
        if resolve_scene_mesh(root) is None:
            raise RuntimeError("网格进程未发布 scene_mesh.ply")
        state.update(status="ready", stage="ready")
    except Exception as exc:
        state.update(status="failed", error=str(exc))
    # A mesh failure must preserve the trained Gaussian model and ready status.
    update_meta(job_id, mesh=state)
