"""Versioned list covers and paired detail views of the actual Gaussian model."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import tempfile

from .config import settings
from .store import JobMeta, JobStatus, job_dir, load_meta, resolve_ply

log = logging.getLogger(__name__)

PREVIEW_FILES = tuple(f'{i}-{layer}.webp' for i in range(2) for layer in ('color', 'normal'))


def thumbnail_path(meta: JobMeta, ply: Path | None) -> Path | None:
    """Resolve the current cover without opening the PLY or invoking the renderer."""
    if meta.status != JobStatus.ready or ply is None:
        return None
    try:
        stat = ply.stat()
    except OSError:
        return None
    # Older runs may not have a version ID. Mesh/log updates must not change the URL.
    source = f'{meta.current_version_id}:{ply.name}:{stat.st_size}:{stat.st_mtime_ns}'
    key = hashlib.sha256(source.encode()).hexdigest()[:20]
    return job_dir(meta.id) / 'model' / 'thumbnails' / f'{key}.webp'


def preview_dir(cover: Path) -> Path:
    return cover.parent.parent / 'viewer' / 'previews' / cover.stem


def previews_ready(cover: Path) -> bool:
    root = preview_dir(cover)
    return all((root / name).is_file() for name in PREVIEW_FILES)


def _check_webp(path: Path) -> None:
    with path.open('rb') as stream:
        header = stream.read(12)
    if header[:4] != b'RIFF' or header[8:12] != b'WEBP':
        raise ValueError(f'Invalid WebP output: {path.name}')


def _camera(meta: JobMeta) -> dict:
    root = job_dir(meta.id)
    viewer = root / 'model' / 'viewer'
    try:
        report = json.loads((viewer / 'export.json').read_text())
        if report.get('version_id') == meta.current_version_id:
            return json.loads((viewer / 'settings.json').read_text())['cameras'][0]['initial']
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass
    # An edited PLY or a deployment without LOD still has the capture poses.
    from .gut import viewer_settings
    return viewer_settings(root / 'export')['cameras'][0]['initial']


def ensure_thumbnail(job_id: str) -> None:
    """Run on the serial GPU worker. A missing cover must never fail reconstruction."""
    try:
        meta = load_meta(job_id)
        if not meta or meta.status != JobStatus.ready:
            return
        ply = resolve_ply(job_id)
        target = thumbnail_path(meta, ply)
        if not target or target.is_file() or not settings.viewer_lod_tool.is_file():
            return
        camera = _camera(meta)
        width, height = 320, 220
        # The viewer uses a horizontal FOV in landscape; the CLI expects vertical.
        fov = 2 * math.atan(math.tan(math.radians(camera['fov']) / 2) * height / width)
        env = dict(os.environ, PATH=str(settings.gut_python.parent) + os.pathsep + os.environ.get('PATH', ''))
        target.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            image = Path(tmp) / 'scene.webp'
            # Same Y-up convention as export_viewer_lod.py. Render from the full PLY.
            cmd = [str(settings.viewer_lod_tool), '--no-tty', '-q', '-g', settings.viewer_lod_gpu,
                   str(ply), '-r', '0,0,180', str(image),
                   '--camera-pos', ','.join(map(str, camera['position'])),
                   '--camera-target', ','.join(map(str, camera['target'])),
                   '--camera-fov', str(math.degrees(fov)), '--camera-near', '0.05',
                   '--resolution', f'{width}x{height}']
            result = subprocess.run(cmd, env=env, capture_output=True, timeout=90)
            if result.returncode:
                raise RuntimeError(result.stderr[-500:].decode(errors='replace'))
            _check_webp(image)
            image.replace(target)
    except Exception:
        log.exception('Could not generate 3DGS thumbnail for %s', job_id)


def ensure_scene_images(job_id: str) -> None:
    """Render off the request path. A missing detail preview must not block mesh export."""
    ensure_thumbnail(job_id)
    try:
        from .gut import second_preview_camera
        meta = load_meta(job_id)
        if not meta or meta.status != JobStatus.ready:
            return
        ply = resolve_ply(job_id)
        cover = thumbnail_path(meta, ply)
        if not ply or not cover or previews_ready(cover):
            return
        first = _camera(meta)
        second = second_preview_camera(job_dir(job_id) / 'export', ply, first)
        target = preview_dir(cover)
        target.parent.mkdir(exist_ok=True, parents=True)
        script = Path(__file__).resolve().parents[2] / 'scripts/render_scene_previews.py'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(settings.cuda_device),
                   PATH=str(settings.gut_python.parent) + os.pathsep + os.environ.get('PATH', ''))
        with tempfile.TemporaryDirectory(dir=cover.parent.parent) as tmp:
            cmd = [str(settings.gut_python), str(script), '--model', str(ply),
                   '--cameras', json.dumps([first, second]), '--output', tmp]
            result = subprocess.run(cmd, env=env, capture_output=True, timeout=150)
            if result.returncode:
                raise RuntimeError(result.stderr[-1200:].decode(errors='replace'))
            for name in PREVIEW_FILES:
                _check_webp(Path(tmp) / name)
            # Publish only complete pairs. Also repair interrupted earlier renders.
            target.mkdir(exist_ok=True)
            for name in PREVIEW_FILES:
                (Path(tmp) / name).replace(target / name)
    except Exception:
        log.exception('Could not render 3DGS preview pairs for %s', job_id)
