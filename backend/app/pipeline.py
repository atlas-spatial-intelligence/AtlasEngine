"""Orchestrate rosbag extraction, Gaussian training, and measured-LiDAR mesh export."""

from __future__ import annotations

import logging
import os
import json
import hashlib
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from .config import LEGACY_TRAIN_MODES, settings
from .thumbnails import ensure_scene_images
from .store import (
    JobStatus,
    add_ply_version,
    job_dir,
    resolve_ply,
    update_meta,
)

log = logging.getLogger("scanner.pipeline")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_fast_livo_point_clouds(
    root: Path,
    *,
    extraction_started_ns: int | None = None,
) -> dict[str, object]:
    """Copy shared FAST-LIVO2 PCD outputs into one task atomically.

    ``Log/PCD`` is shared by every FAST-LIVO2 run.  Keeping only
    ``export/sparse/0/points3D.ply`` loses the full-resolution raw cloud and
    allows the next task to overwrite the source PCD.  Archive both variants
    before COLMAP refinement or training starts.
    """
    source_dir = settings.fast_livo_pcd_dir.resolve()
    archive_dir = root / "point_clouds"
    archive_dir.mkdir(parents=True, exist_ok=True)
    # Result bags already contain task-local LiDAR scans and an integrated map.
    # They do not run FAST-LIVO2 or produce shared PCD files on this machine.
    extraction_info = root / "export/info/extraction.json"
    if extraction_info.is_file():
        info = json.loads(extraction_info.read_text(encoding="utf-8"))
        if info.get("adapter") == "upstream-ros1" and info.get("processed_bag"):
            cloud = root / "export/sparse/0/points3D.ply"
            depths = root / "export/depths"
            if not cloud.is_file() or not any(depths.glob("*.ply")):
                raise RuntimeError("FAST-LIVO2 结果 bag 缺少任务内融合点云或逐帧 LiDAR")
            manifest = {
                "source": "processed_bag",
                "files": {
                    "registered": {
                        "path": str(cloud.relative_to(root)),
                        "filename": cloud.name,
                        "size_bytes": cloud.stat().st_size,
                        "sha256": _sha256_file(cloud),
                    }
                },
                "depths_dir": str(depths.relative_to(root)),
            }
            (archive_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            return manifest
    files = {
        "raw": "all_raw_points.pcd",
        "downsampled": "all_downsampled_points.pcd",
    }
    archived: dict[str, dict[str, object]] = {}
    missing: list[str] = []
    stale: list[str] = []
    # Allow coarse filesystem timestamp resolution and small clock skew while
    # still rejecting a PCD left by an earlier task.
    freshness_tolerance_ns = 5_000_000_000

    for kind, filename in files.items():
        source = source_dir / filename
        if not source.is_file() or source.stat().st_size <= 1000:
            missing.append(filename)
            continue
        source_stat = source.stat()
        if (
            extraction_started_ns is not None
            and source_stat.st_mtime_ns + freshness_tolerance_ns < extraction_started_ns
        ):
            stale.append(filename)
            continue
        destination = archive_dir / filename
        temporary = archive_dir / f".{filename}.copying"
        temporary.unlink(missing_ok=True)
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
        archived[kind] = {
            "path": str(destination.relative_to(root)),
            "filename": filename,
            "size_bytes": destination.stat().st_size,
            "sha256": _sha256_file(destination),
            "source": str(source),
        }

    if settings.archive_raw_point_cloud and "raw" not in archived:
        reason = []
        if missing:
            reason.append(f"缺失: {', '.join(missing)}")
        if stale:
            reason.append(f"疑似上一个任务遗留: {', '.join(stale)}")
        raise RuntimeError(
            "FAST-LIVO2 原始全局点云未能归档到任务目录"
            + (f"（{'; '.join(reason)}）" if reason else "")
        )

    manifest: dict[str, object] = {
        "source_dir": str(source_dir),
        "archive_dir": str(archive_dir.relative_to(root)),
        "files": archived,
        "missing": missing,
        "stale": stale,
    }
    manifest_path = archive_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def _estimate_image_rate_hz(export: Path) -> float | None:
    timestamps = export / "images" / "left" / "leftImgTime.txt"
    if not timestamps.is_file():
        return None
    values: list[float] = []
    for line in timestamps.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            values.append(float(fields[1]))
        except ValueError:
            continue
    deltas = sorted(
        second - first
        for first, second in zip(values, values[1:])
        if second > first
    )
    if not deltas:
        return None
    median = deltas[len(deltas) // 2]
    return 1.0 / median if median > 0 else None


def _estimate_rosbag_image_lidar_offset(
    bag_path: Path,
    root: Path,
    extract_python: Path,
) -> tuple[float, dict[str, object]] | None:
    """Estimate the FAST-LIVO2 image timestamp correction for one task.

    FAST-LIVO2 applies ``image_header + img_time_offset`` when synchronizing
    sensors.  The estimator returns the correction with that sign convention
    (LiDAR timestamp minus image timestamp), and keeps the raw diagnostics in
    the task directory.  A failed estimate is non-fatal: the configured
    profile is then used unchanged.
    """
    if bag_path.suffix.lower() != ".bag" or not extract_python.is_file():
        return None
    estimator = Path(__file__).resolve().parents[2] / "scripts" / "estimate_sensor_time_offset.py"
    if not estimator.is_file():
        return None
    try:
        result = subprocess.run(
            [str(extract_python), str(estimator), "--bag", str(bag_path)],
            check=True,
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        # The helper prints one JSON object.  Ignore incidental library output
        # and parse the last JSON-looking line for robustness.
        payload: dict[str, object] | None = None
        for line in reversed(result.stdout.splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and "offset" in candidate:
                payload = candidate
                break
        if payload is None:
            raise RuntimeError("offset estimator returned no JSON result")
        offset = float(payload["offset"])
        if not (-0.5 <= offset <= 0.5):
            raise RuntimeError(f"estimated offset is outside safe range: {offset}s")
        payload["bag"] = str(bag_path)
        report = root / "time_offset_calibration.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return offset, payload
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        log.warning("自动校准图像-LiDAR 时间偏移失败，沿用 profile 配置: %s", exc)
        return None


def _make_time_calibrated_profiles(root: Path, offset: float) -> tuple[Path, Path, Path, Path]:
    """Copy the supported FAST-LIVO profiles and override img_time_offset.

    Profiles are task-local so a calibration for one bag cannot silently
    change another running task or the global device defaults.
    """
    profile_root = root / "fast_livo_time_calibrated_profiles"
    profile_root.mkdir(parents=True, exist_ok=True)
    sources = (
        (
            settings.fast_livo_pinhole_camera_config,
            settings.fast_livo_pinhole_lidar_config,
            "pinhole",
        ),
        (
            settings.fast_livo_640x512_profile / "camera.yaml",
            # The 640x512 bag is the four-line Livox profile.  Reuse the
            # validated pinhole/Avia LiDAR extrinsics rather than the older
            # six-line profile that was previously selected for this size.
            settings.fast_livo_pinhole_lidar_config,
            "640x512",
        ),
    )
    output_pairs: dict[str, tuple[Path, Path]] = {}
    for camera_source, lidar_source, name in sources:
        if not camera_source.is_file() or not lidar_source.is_file():
            continue
        target_dir = profile_root / name
        target_dir.mkdir(parents=True, exist_ok=True)
        camera_target = target_dir / "camera.yaml"
        lidar_target = target_dir / "lidar.yaml"
        shutil.copy2(camera_source, camera_target)
        lidar_text = lidar_source.read_text(encoding="utf-8")
        lidar_text, replacements = re.subn(
            r"(img_time_offset:\s*)[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?",
            lambda match: f"{match.group(1)}{offset:.9f}",
            lidar_text,
            count=1,
        )
        if replacements == 0:
            raise RuntimeError(f"profile 缺少 img_time_offset: {lidar_source}")
        lidar_target.write_text(lidar_text, encoding="utf-8")
        output_pairs[name] = (camera_target, lidar_target)

    if "pinhole" not in output_pairs or "640x512" not in output_pairs:
        raise FileNotFoundError("无法生成完整的 task-local FAST-LIVO profile")
    pinhole_camera, pinhole_lidar = output_pairs["pinhole"]
    profile_640 = profile_root / "640x512"
    return pinhole_camera, pinhole_lidar, profile_640, profile_root


def _refresh_lio_pose_baseline(export: Path) -> Path:
    """Record poses produced by the current extraction and remove stale results."""
    sparse = export / "sparse" / "0"
    images_txt = sparse / "images.txt"
    images_lio_txt = sparse / "images_lio.txt"
    if (export / 'info/hba_refinement.json').is_file() or (export / 'info/joint_body_refinement.json').is_file():
        if not images_lio_txt.is_file():
            raise ValueError('S20 HBA export is missing its original LIO camera baseline')
    else:
        shutil.copy2(images_txt, images_lio_txt)
    for stale in (
        sparse / "images_colmap_refined.txt",
        export / "info" / "colmap_pose_refinement.json",
    ):
        stale.unlink(missing_ok=True)
    return images_lio_txt


def _resolve_colmap() -> str | None:
    """Accept an absolute COLMAP path or a command name on PATH."""
    binary = settings.colmap_bin
    if binary.is_file():
        return str(binary)
    return shutil.which(str(binary))


def _refine_multicamera_poses(job_id: str, export: Path, root: Path, log_file: Path) -> str | None:
    """Apply the offline rig solver, or preserve the complete LIO pose baseline."""
    report_path = export / "info/colmap_pose_refinement.json"
    if not settings.colmap_rig_ba_enabled:
        report_path.write_text(json.dumps({"applied": False, "status": "skipped",
                                          "reason": "multi_camera_ba_disabled"}, indent=2))
        return None
    script = Path(__file__).resolve().parents[2] / "scripts/refine_camera_rig_colmap.py"
    try:
        colmap = _resolve_colmap()
        if not script.is_file() or colmap is None:
            raise FileNotFoundError(f"多相机 BA 依赖缺失: {script}, {settings.colmap_bin}")
        update_meta(job_id, stage="colmap_pose_refine", progress=0.30)
        _run([
            str(settings.extract_python), str(script), "--export", str(export),
            "--work-dir", str(root / "pose_refinement"), "--colmap", colmap,
            "--gpu-index", str(settings.colmap_gpu_index),
            "--ba-device", settings.colmap_rig_ba_device,
            "--max-image-size", str(settings.colmap_rig_ba_max_image_size),
            "--max-reprojection-error", str(settings.colmap_max_reprojection_error_px),
            "--max-alignment-mean", str(settings.colmap_max_alignment_mean_m),
            "--max-alignment-max", str(settings.colmap_max_alignment_max_m),
            "--max-rotation-correction", str(settings.colmap_rig_ba_max_rotation_correction_deg),
            "--min-native-observations", str(settings.colmap_rig_ba_min_native_observations),
            "--ba-rounds", settings.colmap_rig_ba_rounds,
            "--triangulation-refinements", str(settings.colmap_rig_ba_triangulation_refinements),
            "--point-colors" if settings.colmap_rig_ba_point_colors else "--no-point-colors",
        ], log_file=log_file)
        # A zero process exit alone does not mean poses were accepted.
        report = json.loads(report_path.read_text())
        if not report.get("applied"):
            raise RuntimeError(f"多相机 BA 未发布位姿: {report.get('reason', 'missing applied status')}")
        return None
    except Exception as exc:  # noqa: BLE001
        sparse = export / "sparse/0"
        baseline = sparse / "images_lio.txt"
        # Also recover if the subprocess was interrupted after publishing poses.
        if not baseline.is_file():
            raise RuntimeError("多相机 BA 失败且缺少 LIO 备份，停止训练") from exc
        temporary = sparse / ".images_lio_restore.tmp"
        shutil.copyfile(baseline, temporary)
        temporary.replace(sparse / "images.txt")
        (sparse / "images_colmap_refined.txt").unlink(missing_ok=True)
        failure = {"applied": False, "status": "failed", "reason": str(exc),
                   "method": "colmap_fixed_native_exposure_rig_ba", "fallback": "images_lio.txt"}
        # Keep the solver's detailed rejection report if it exists.
        try:
            previous = json.loads(report_path.read_text())
            if previous.get("status") == "failed":
                failure = {**previous, "pipeline_error": str(exc)}
        except (OSError, ValueError):
            pass
        report_path.write_text(json.dumps(failure, ensure_ascii=False, indent=2))
        message = f"多相机 COLMAP BA 未通过，已保留完整 LIO 相机位姿: {exc}"
        log.warning(message)
        return message


def _lidar_prior_camera_ba(job_id: str, export: Path, root: Path, log_file: Path) -> tuple[str | None, bool]:
    """S20 after LiDAR HBA (HBA/lidar_hba): dense cloud (scan registration on the HBA poses), then the camera BA
    with LiDAR priors and that cloud as fixed point-to-plane reference (scripts/lidar_prior_ba.py).

    Returns (warning, dense cloud built). A failed BA keeps the HBA camera poses (lidar_prior_ba.py restores
    images.txt); the cloud, if built, is reused by _post_ba_colour.
    """
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    clouds = root / "point_clouds"
    dense = clouds / "full_points.ply"
    report_path = export / "info/colmap_pose_refinement.json"
    skipped = {"applied": False, "status": "skipped", "reason": "s20_lidar_prior_ba",
               "detail": "S20: LiDAR HBA + camera BA with LiDAR priors, see info/lidar_prior_ba.json"}
    for stale in (dense, dense.with_suffix(".json"), dense.with_suffix(".scans.txt")):
        stale.unlink(missing_ok=True)
    try:
        update_meta(job_id, stage="dense_cloud", progress=0.30)
        _run([str(settings.gut_python), "-u", str(scripts / "build_dense_cloud.py"), "--export", str(export),
              "--output", str(dense), "--report", str(dense.with_suffix(".json")),
              "--voxel", str(settings.dense_cloud_voxel), "--max-range", str(settings.dense_cloud_max_range)],
             log_file=log_file)
    except Exception as exc:  # noqa: BLE001
        report_path.write_text(json.dumps({**skipped, "status": "failed", "reason": f"dense cloud: {exc}"},
                                          ensure_ascii=False, indent=2))
        return f"密集点云生成失败，相机保留 HBA 位姿: {exc}", False
    try:
        colmap = _resolve_colmap()
        if colmap is None:
            raise FileNotFoundError(f"COLMAP 不存在: {settings.colmap_bin}")
        update_meta(job_id, stage="lidar_prior_ba", progress=0.32)
        scans = dense.with_suffix(".scans.txt")
        _run([str(settings.lidar_prior_ba_python or settings.extract_python), "-u", str(scripts / "lidar_prior_ba.py"),
              "--export", str(export),
              "--work-dir", str(root / "pose_refinement"), "--colmap", colmap,
              "--map-ply", str(dense), *(["--map-scans", str(scans)] if scans.is_file() else []),
              "--solver", str(settings.lidar_prior_ba_binary), "--gpu-index", str(settings.colmap_gpu_index),
              "--max-image-size", str(settings.colmap_rig_ba_max_image_size),
              "--gate-sigma", str(settings.lidar_prior_ba_gate_sigma),
              "--plane-sigma-mm", str(settings.lidar_prior_ba_plane_sigma_mm),
              "--threads", str(settings.lidar_prior_ba_threads)], log_file=log_file)
        report = json.loads((export / "info/lidar_prior_ba.json").read_text())
        if not report.get("applied"):
            raise RuntimeError(f"LiDAR 先验 BA 未发布位姿: {report.get('reason', 'missing applied status')}")
        report_path.write_text(json.dumps(skipped, ensure_ascii=False, indent=2))
        if report.get("ba_landmarks_warning"):
            return f"相机位姿已优化，但 BA 路标点导出失败：{report['ba_landmarks_warning']}", True
        return None, True
    except Exception as exc:  # noqa: BLE001
        report_path.write_text(json.dumps({**skipped, "status": "failed", "reason": str(exc)},
                                          ensure_ascii=False, indent=2))
        message = f"LiDAR 先验相机 BA 未通过，相机保留 HBA 位姿: {exc}"
        log.warning(message)
        return message, True


def _post_ba_colour(job_id: str, export: Path, root: Path, log_file: Path, dense_built: bool = False) -> str | None:
    """Ignore masks, then point-cloud colours from the final camera poses.

    Runs after BA and coordinate normalization so colours, masks and the coloured full cloud
    share the model frame. A failure keeps the extraction-time colours and returns a warning.
    ``dense_built``: point_clouds/full_points.ply was already built in the model frame for the
    LiDAR-prior BA of this extraction (S20 exports are normalized during extraction); reuse it.
    """
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    warnings = []
    # Never serve a coloured full cloud from an earlier extraction.
    for stale in ("raw_points_colored.ply", "full_points_colored.ply"):
        (root / "point_clouds" / stale).unlink(missing_ok=True)
    masks = export / "masks"
    if settings.masks_enabled:
        try:
            update_meta(job_id, stage="dynamic_masks", progress=0.346)
            shutil.rmtree(masks, ignore_errors=True)
            _run([str(settings.gut_python), "-u", str(scripts / "dynamic_masks.py"),
                  "--images", str(export / "images"), "--output", str(masks), "--export", str(export),
                  "--categories", settings.mask_categories, "--score", str(settings.gut_dynamic_mask_score)],
                 log_file=log_file)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(masks, ignore_errors=True)
            warnings.append(f"掩码生成失败，着色与训练不使用掩码: {exc}")
    if not settings.view_colorize_enabled:
        return "; ".join(warnings) or None
    mask_args = ["--mask-dir", str(masks)] if (masks / "manifest.json").is_file() else []
    update_meta(job_id, stage="colorize_cloud", progress=0.348)
    points = export / "sparse/0/points3D.ply"
    try:
        backup = points.with_name("points3D_extraction_color.ply")
        if not backup.exists():
            shutil.copy2(points, backup)
        _run([str(settings.gut_python), "-u", str(scripts / "colorize_cloud_views.py"), "--export", str(export),
              "--input", str(backup), "--output", str(points),
              "--report", str(export / "info/view_colorization.json"), *mask_args], log_file=log_file)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"BA 后点云着色失败，保留解析阶段颜色: {exc}")
    if settings.dense_cloud_enabled and (export / "info/deskewed_scans/scans.txt").is_file():
        dense = root / "point_clouds/full_points.ply"
        try:
            if not (dense_built and dense.is_file()):
                update_meta(job_id, stage="dense_cloud", progress=0.349)
                _run([str(settings.gut_python), "-u", str(scripts / "build_dense_cloud.py"), "--export", str(export),
                      "--output", str(dense), "--report", str(root / "point_clouds/full_points.json"),
                      "--voxel", str(settings.dense_cloud_voxel), "--max-range", str(settings.dense_cloud_max_range)],
                     log_file=log_file)
            _run([str(settings.gut_python), "-u", str(scripts / "colorize_cloud_views.py"), "--export", str(export),
                  "--input", str(dense), "--output", str(root / "point_clouds/full_points_colored.ply"),
                  "--report", str(root / "point_clouds/full_points_colored.json"), "--drop-unobserved", *mask_args],
                 log_file=log_file)
            # Keep point_clouds/full_points.ply (un-dropped registered cloud) for V4/V5 upstream
            # geometry caches (free-space, dense LiDAR depth, Plan A+ landmark cleaning, init cloud).
        except Exception as exc:  # noqa: BLE001
            (root / "point_clouds/full_points_colored.ply").unlink(missing_ok=True)
            warnings.append(f"密集全量点云生成失败，下载提供 FAST-LIVO2 全量点云: {exc}")
    raw = root / "point_clouds/all_raw_points.pcd"
    if settings.view_colorize_raw_cloud and raw.is_file() and not (root / "point_clouds/full_points_colored.ply").is_file():
        try:
            transform = ["--transform", "coordinate_frame"] if (export / "info/coordinate_frame.json").is_file() else []
            _run([str(settings.gut_python), "-u", str(scripts / "colorize_cloud_views.py"), "--export", str(export),
                  "--input", str(raw), "--output", str(root / "point_clouds/raw_points_colored.ply"),
                  "--report", str(root / "point_clouds/raw_points_colored.json"), *transform, *mask_args],
                 log_file=log_file)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"全量点云着色失败，下载仍提供原始导航相机颜色: {exc}")
    return "; ".join(warnings) or None


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    log_file: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    log.info("run: %s", " ".join(cmd))
    stdout = None
    log_start = 0
    try:
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_start = log_file.stat().st_size if log_file.exists() else 0
            stdout = open(log_file, "ab")  # noqa: SIM115
            subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                check=True,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                env=env,
            )
        else:
            subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True, env=env)
    except subprocess.CalledProcessError as exc:
        # subprocess 的默认异常只有退出码，前端看不到真实原因。
        # 从日志尾部提取脚本最后的 RuntimeError，同时保留完整日志供诊断。
        if log_file is not None and log_file.is_file():
            with log_file.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(log_start, size - 65536))
                tail = fh.read().decode("utf-8", errors="replace")
            for line in reversed(tail.splitlines()):
                if "RuntimeError:" in line:
                    message = line.split("RuntimeError:", 1)[1].strip()
                    if message:
                        raise RuntimeError(message) from exc
            # 非 RuntimeError（例如 ValueError/OSError）也显示当次 traceback 的最后一行。
            for line in reversed(tail.splitlines()):
                if re.match(r"^[A-Za-z_][\w.]*Error:\s+", line):
                    raise RuntimeError(line.strip()) from exc
        raise
    finally:
        if stdout is not None:
            stdout.close()


def prepare_input(job_id: str) -> tuple[str, Path]:
    """返回 (kind, path)。

    kind:
      - \"ros1\": Path 指向 .bag
      - \"ros2\": Path 指向含 metadata.yaml 的目录
    """
    input_dir = job_dir(job_id) / "input"
    bags = sorted(input_dir.glob("*.bag"))
    if bags:
        return "ros1", bags[0]

    zips = sorted(input_dir.glob("*.zip"))
    if zips:
        extract_to = input_dir / "unpacked"
        if extract_to.exists():
            shutil.rmtree(extract_to)
        extract_to.mkdir(parents=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(extract_to)

        meta = list(extract_to.rglob("metadata.yaml"))
        if meta:
            return "ros2", meta[0].parent

        nested_bags = sorted(extract_to.rglob("*.bag"))
        if nested_bags:
            # SHARE projects include info/info_*.bag with metadata only.
            recordings = [bag for bag in nested_bags if bag.name.startswith("all_")]
            if len(recordings) == 1:
                return "ros1", recordings[0]
            if len(nested_bags) > 1:
                raise ValueError("zip 中存在多个 .bag，无法唯一确定传感器数据；请单独上传目标 bag")
            return "ros1", nested_bags[0]

        raise FileNotFoundError("zip 中未找到 .bag 或 ROS2 bag (metadata.yaml)")

    meta_direct = list(input_dir.rglob("metadata.yaml"))
    if meta_direct:
        return "ros2", meta_direct[0].parent

    raise FileNotFoundError("input/ 下未找到 .bag 或 .zip")


def run_extract(job_id: str) -> None:
    update_meta(job_id, status=JobStatus.extracting, stage="extracting", progress=0.1, error=None)
    from .store import load_meta
    if load_meta(job_id).auto_reconstruct:
        update_meta(job_id, mesh={"status":"waiting_extraction", "stage":"sensor_preflight"})
    elif load_meta(job_id).mesh:
        update_meta(job_id, mesh={"status":"stale", "stage":"需重新生成网格"})
    root = job_dir(job_id)
    export = root / "export"
    export.mkdir(parents=True, exist_ok=True)
    log_file = root / "extract.log"
    # Codex/容器运行时用户 home 可能只读；ROS2 默认写 ~/.ros/log，失败后
    # ros2 launch / ros2 bag play 会直接退出甚至崩溃。每个任务使用独立可写目录。
    ros_home = root / "ros_home"
    ros_log_dir = root / "ros_logs"
    ros_home.mkdir(parents=True, exist_ok=True)
    ros_log_dir.mkdir(parents=True, exist_ok=True)
    extract_env = os.environ.copy()
    extract_env["ROS_HOME"] = str(ros_home)
    extract_env["ROS_LOG_DIR"] = str(ros_log_dir)
    extract_env["SCANNER_ROS_PREFIX"] = str(settings.ros_prefix)
    extract_env["SCANNER_FAST_LIVO_WORKSPACE"] = str(settings.fast_livo_workspace)

    kind, bag_path = prepare_input(job_id)

    # Calibrate the timestamp correction before FAST-LIVO2 starts.  The
    # correction is task-local and is applied through copied profiles below;
    # global calibration files remain untouched.
    calibrated_profiles: tuple[Path, Path, Path, Path] | None = None
    # S20 uses calibrated navigation timing and a timestamped body trajectory.
    # The legacy estimator assumes /left_camera/image and must not apply a
    # nearest-scan offset to an unrelated navigation/fisheye stream.
    offset_result = None if settings.s20_fisheye_profile else _estimate_rosbag_image_lidar_offset(
        bag_path, root, settings.extract_python,
    )
    if offset_result is not None:
        estimated_offset, offset_report = offset_result
        try:
            calibrated_profiles = _make_time_calibrated_profiles(root, estimated_offset)
            log.info(
                "task %s image/LiDAR offset calibrated: %.9fs "
                "(matched=%s, p95=%.6fs)",
                job_id,
                estimated_offset,
                offset_report.get("matched_count", "?"),
                float(offset_report.get("p95_abs_residual", 0.0)),
            )
        except (OSError, RuntimeError, FileNotFoundError) as exc:
            log.warning("无法生成 task-local FAST-LIVO profiles，沿用默认 profile: %s", exc)
            calibrated_profiles = None

    # --dataset 仅作占位（脚本会读 project_info.json，可缺省）
    if calibrated_profiles is not None:
        pinhole_camera, pinhole_lidar, profile_640, _profile_root = calibrated_profiles
        camera_config = pinhole_camera
        lidar_config = pinhole_lidar
    else:
        camera_config = settings.fast_livo_pinhole_camera_config
        lidar_config = settings.fast_livo_pinhole_lidar_config

    cmd = [
        str(settings.extract_python),
        str(settings.extract_script),
        "--dataset",
        str(root / "input"),
        "--calibration",
        str(settings.default_calib),
        "--output",
        str(export),
        f"--filter-size-pcd={settings.extract_filter_size_pcd}",
        f"--points-source={settings.extract_points_source}",
        f"--ply-voxel={settings.extract_ply_voxel}",
        "--alternate-camera-config",
        str(camera_config),
        "--alternate-lidar-config",
        str(lidar_config),
        "--additional-profile",
        str(calibrated_profiles[2] if calibrated_profiles is not None else settings.fast_livo_640x512_profile),
    ]

    # Keep the original profile as a final fallback for formats not covered by
    # the two built-in task-local profiles.
    if calibrated_profiles is not None:
        cmd.extend(["--additional-profile", str(settings.fast_livo_640x512_profile)])
    if settings.s20_fisheye_profile is not None:
        cmd.extend(["--fisheye-profile", str(settings.s20_fisheye_profile)])
        cmd.extend(["--hba-binary", str(settings.hba_binary)])
        if settings.normalize_scene_coordinates:
            # The S20 candidate is normalized before replacing the last export.
            cmd.extend(["--normalize-coordinate-log", str(log_file)])
        if not settings.hba_enabled:
            cmd.append("--no-hba")

    if kind == "ros1":
        cmd.extend(
            [
                "--bag",
                str(bag_path),
                "--image-bag",
                str(bag_path),
            ]
        )
    else:
        # ROS2 目录：--bag 与 --image-bag 都指向该目录（脚本支持 dir 解码）
        cmd.extend(
            [
                "--bag",
                str(bag_path),
                "--image-bag",
                str(bag_path),
                "--ros2-bag",
                str(bag_path),
                "--skip-bag-convert",
            ]
        )

    # Re-extraction creates a new raw world; never reuse its predecessor's transform.
    for name in ("coordinate_frame.json", "coordinate_normalization"):
        prior = export / "info" / name
        if prior.exists():
            archive = root / "coordinate_history" / str(time.time_ns())
            archive.mkdir(parents=True, exist_ok=True)
            if prior.is_dir():
                shutil.copytree(prior, archive / name)
            else:
                shutil.copy2(prior, archive / name)

    from .store import load_meta
    if load_meta(job_id).auto_reconstruct:
        update_meta(job_id, stage="sensor_preflight", progress=.08)
        preflight = [str(settings.extract_python), str(Path(__file__).resolve().parents[2]/"scripts/check_sensor_input.py"),
                     "--bag", str(bag_path), "--camera", str(camera_config), "--lidar", str(lidar_config),
                     "--output", str(root/"sensor_preflight.json")]
        if settings.s20_fisheye_profile:
            preflight.extend(["--fisheye", str(settings.s20_fisheye_profile)])
        _run(preflight, log_file=log_file, env=extract_env)
        update_meta(job_id, stage="extracting", progress=.1)

    extraction_started_ns = time.time_ns()
    _run(cmd, log_file=log_file, env=extract_env)
    preflight_report = root/"sensor_preflight.json"
    if preflight_report.is_file():
        shutil.copy2(preflight_report, export/"info/sensor_preflight.json")
    point_clouds = _archive_fast_livo_point_clouds(
        root,
        extraction_started_ns=extraction_started_ns,
    )

    points = export / "sparse" / "0" / "points3D.ply"
    images_txt = export / "sparse" / "0" / "images.txt"
    cameras_txt = export / "sparse" / "0" / "cameras.txt"
    missing = [p.name for p in (images_txt, cameras_txt) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"导出缺少必需文件: {missing}")

    # S20 joint exports already retain their original LIO camera baseline.
    # Other adapters refresh it before entering independent camera refinement.
    _refresh_lio_pose_baseline(export)

    warning = None
    if not points.is_file():
        warning = "points3D.ply 缺失，训练可能失败或质量较差"
    elif points.stat().st_size < 1024:
        warning = "points3D.ply 过小，训练质量可能较差"

    info_dir = export / "info"
    has_rig = (info_dir / "camera_rig.json").is_file()
    hba_report = info_dir / "hba_refinement.json"
    legacy_joint_report = info_dir / "joint_body_refinement.json"
    refinement_report = hba_report if hba_report.is_file() else legacy_joint_report
    hba_refined = refinement_report.is_file()
    extraction_info = info_dir / "extraction.json"
    extraction_meta = (
        json.loads(extraction_info.read_text(encoding="utf-8"))
        if extraction_info.is_file()
        else {}
    )
    # S20 also records the HBA flag when explicitly exporting the LIO baseline.
    s20_export = hba_refined or (
        has_rig and ("hba_refinement" in extraction_meta or "joint_body_refinement" in extraction_meta)
    )

    # Camera-only BA is for exports whose cameras are not finalized by the S20 adapter.
    pose_refine_script = (
        Path(__file__).resolve().parents[2] / "scripts" / "refine_camera_poses_colmap.py"
    )
    dense_built = False
    refinement_mode = (
        json.loads(refinement_report.read_text(encoding="utf-8")).get("mode")
        if hba_refined
        else None
    )
    if s20_export and refinement_mode == "hba_only" and settings.lidar_prior_ba_enabled:
        # Default S20 path: LiDAR HBA (extraction) -> dense cloud with scan registration -> LiDAR-prior camera BA.
        msg, dense_built = _lidar_prior_camera_ba(job_id, export, root, log_file)
        if msg:
            warning = f"{warning}; {msg}" if warning else msg
    elif s20_export:
        if refinement_mode == "hba_only":
            msg = "S20 已完成 HBA，LiDAR 先验相机 BA 已关闭，相机沿用 HBA 轨迹与标定 rig"
            warning = f"{warning}; {msg}" if warning else msg
        elif hba_refined:
            msg = "S20 已完成历史共享 body LiDAR–视觉 BA"
        else:
            msg = "S20 LiDAR HBA 已显式关闭，沿用标定 rig 与 LIO 位姿"
            warning = f"{warning}; {msg}" if warning else msg
        log.info(msg)
        (info_dir / "colmap_pose_refinement.json").write_text(
            json.dumps({
                "applied": False,
                "status": "skipped",
                "reason": ("s20_hba_only" if refinement_mode == "hba_only" else
                           "s20_joint_body_refinement" if hba_refined else "s20_lio_baseline"),
                "detail": msg,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    elif settings.colmap_pose_refine_enabled:
        if has_rig:
            msg = _refine_multicamera_poses(job_id, export, root, log_file)
            if msg:
                warning = f"{warning}; {msg}" if warning else msg
        elif not pose_refine_script.is_file():
            msg = f"COLMAP 位姿精修脚本不存在: {pose_refine_script}"
            log.warning(msg)
            warning = f"{warning}; {msg}" if warning else msg
        elif not settings.colmap_bin.is_file():
            msg = f"COLMAP 不存在，保留 LIO 相机位姿: {settings.colmap_bin}"
            log.warning(msg)
            warning = f"{warning}; {msg}" if warning else msg
        else:
            try:
                image_rate_hz = _estimate_image_rate_hz(export)
                min_registration_ratio = settings.colmap_min_registration_ratio
                if (
                    image_rate_hz is not None
                    and image_rate_hz < settings.colmap_low_rate_threshold_hz
                ):
                    min_registration_ratio = min(
                        min_registration_ratio,
                        settings.colmap_low_rate_min_registration_ratio,
                    )
                    log.info(
                        "low-rate camera %.3fHz: COLMAP registration gate %.3f",
                        image_rate_hz,
                        min_registration_ratio,
                    )
                update_meta(job_id, stage="colmap_pose_refine", progress=0.30)
                _run(
                    [
                        str(settings.extract_python),
                        str(pose_refine_script),
                        "--export",
                        str(export),
                        "--work-dir",
                        str(root / "pose_refinement"),
                        "--colmap",
                        str(settings.colmap_bin),
                        "--gpu-index",
                        str(settings.colmap_gpu_index),
                        "--sequential-overlap",
                        str(settings.colmap_sequential_overlap),
                        "--min-registration-ratio",
                        str(min_registration_ratio),
                        "--max-reprojection-error",
                        str(settings.colmap_max_reprojection_error_px),
                        "--max-alignment-mean",
                        str(settings.colmap_max_alignment_mean_m),
                        "--max-alignment-max",
                        str(settings.colmap_max_alignment_max_m),
                        "--photometric-preprocess",
                        settings.colmap_photometric_preprocess,
                        "--lio-ba-enabled",
                        "1" if settings.colmap_lio_ba_enabled else "0",
                        "--lio-ba-max-reprojection-error",
                        str(settings.colmap_lio_ba_max_reprojection_error_px),
                        "--lio-ba-max-position-correction",
                        str(settings.colmap_lio_ba_max_position_correction_m),
                        "--lio-ba-max-rotation-correction",
                        str(settings.colmap_lio_ba_max_rotation_correction_deg),
                        "--lio-ba-min-observations",
                        str(settings.colmap_lio_ba_min_observations),
                    ],
                    log_file=log_file,
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"COLMAP 位姿精修未通过，已保留 LIO 位姿: {exc}"
                log.warning(msg)
                warning = f"{warning}; {msg}" if warning else msg

    # 相机位姿若被 COLMAP/BA 修改，LiDAR depth 也必须用同一最终轨迹重建，
    # 否则固定 T_C_L 外参会被人为破坏，投影和质量门槛都会失败。
    rebuild_depths_script = (
        Path(__file__).resolve().parents[2] / "scripts" / "rebuild_slam_depths.py"
    )
    if not has_rig and rebuild_depths_script.is_file() and (
        export / "_fast_livo_work" / "slam_frames"
    ).is_dir():
        try:
            update_meta(job_id, stage="rebuild_lidar_depths", progress=0.34)
            _run(
                [
                    str(settings.extract_python),
                    str(rebuild_depths_script),
                    "--export",
                    str(export),
                    "--extract-script",
                    str(settings.extract_script),
                    "--max-points",
                    "80000",
                ],
                log_file=log_file,
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"最终位姿 depth 重建失败: {exc}"
            log.warning(msg)
            warning = f"{warning}; {msg}" if warning else msg

    if settings.normalize_scene_coordinates:
        update_meta(job_id, stage="normalize_coordinates", progress=0.345)
        _run([
            str(settings.extract_python),
            str(Path(__file__).resolve().parents[2] / "scripts/normalize_scene_coordinates.py"),
            "--export", str(export), "--log", str(log_file),
        ], log_file=log_file)

    msg = _post_ba_colour(job_id, export, root, log_file, dense_built=dense_built)
    if msg:
        warning = f"{warning}; {msg}" if warning else msg

    update_meta(
        job_id,
        status=JobStatus.extracted,
        stage="extract_done",
        progress=0.4,
        warning=warning,
        point_clouds=point_clouds,
        error=None,
    )


def run_job(job_id: str) -> None:
    """Extract, optionally continue automatically through training and measured mesh export."""
    try:
        run_extract(job_id)
        from .store import load_meta
        if load_meta(job_id).auto_reconstruct:
            run_train_job(job_id)
    except Exception as exc:  # noqa: BLE001 — 记入 meta 供前端展示
        log.exception("job %s extract failed", job_id)
        update_meta(
            job_id,
            status=JobStatus.failed,
            stage="failed",
            error=str(exc),
        )


def run_train_job(job_id: str) -> None:
    try:
        from .store import load_meta

        meta = load_meta(job_id)
        mode = (meta.train_mode if meta else None) or settings.train_mode
        if mode in LEGACY_TRAIN_MODES:
            mode = settings.train_mode
            update_meta(job_id, train_mode=mode)
        # Existing raw exports also enter the canonical pipeline on a new training
        # request. Re-extract rather than rotating an old checkpoint or stale depth cache.
        frame = job_dir(job_id) / "export/info/coordinate_frame.json"
        if settings.normalize_scene_coordinates and not frame.is_file():
            run_extract(job_id)
        if meta and getattr(meta, "auto_reconstruct", False):
            from .input_quality import check_export
            update_meta(job_id, stage="input_quality", progress=.4)
            report = check_export(job_dir(job_id), require_preflight=True)
            update_meta(job_id, mesh={"status":"waiting_training", "stage":"input_quality", "quality":report})
        from .gut import run as run_gut
        run_gut(job_id)
        ensure_scene_images(job_id)
        if meta and getattr(meta, "auto_reconstruct", False):
            from .mesh import run_mesh
            run_mesh(job_id)
    except Exception as exc:  # noqa: BLE001
        log.exception("job %s train failed", job_id)
        update_meta(
            job_id,
            status=JobStatus.failed,
            stage="failed",
            error=str(exc),
        )
