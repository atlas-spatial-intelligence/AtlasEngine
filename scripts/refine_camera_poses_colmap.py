#!/usr/bin/env python3
"""Refine Scanner LIO camera poses with COLMAP while preserving LiDAR poses.

The COLMAP trajectory is similarity-aligned to the LIO world frame. Missing
frames receive an interpolated COLMAP-to-LIO correction instead of a hard LIO
fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--colmap", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--sequential-overlap", type=int, default=10)
    parser.add_argument("--min-registration-ratio", type=float, default=0.95)
    parser.add_argument("--max-reprojection-error", type=float, default=1.5)
    parser.add_argument("--max-alignment-mean", type=float, default=0.10)
    parser.add_argument("--max-alignment-max", type=float, default=0.30)
    parser.add_argument(
        "--photometric-preprocess",
        choices=("none", "clahe"),
        default="none",
        help="Preprocess feature-matching images only; downstream 3DGS keeps original RGB",
    )
    parser.add_argument("--lio-ba-enabled", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lio-ba-max-reprojection-error", type=float, default=2.0)
    parser.add_argument("--lio-ba-max-position-correction", type=float, default=0.15)
    parser.add_argument("--lio-ba-max-rotation-correction", type=float, default=5.0)
    parser.add_argument("--lio-ba-min-observations", type=int, default=20)
    return parser.parse_args()


def run(command: list[str], *, capture: bool = False, summary: bool = False) -> str:
    print("COLMAP:", " ".join(command), flush=True)
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture or summary else None,
        stderr=subprocess.STDOUT,
    )
    output = result.stdout or ""
    if result.returncode != 0:
        if output:
            print("\n".join(output.splitlines()[-80:]), flush=True)
        raise subprocess.CalledProcessError(result.returncode, command, output=output)
    if summary and output:
        interesting = (
            "Creating SIFT GPU",
            "Elapsed time:",
            "Total time:",
        )
        for line in output.splitlines():
            if any(marker in line for marker in interesting):
                print(line, flush=True)
        print(f"COLMAP step completed ({len(output.splitlines())} raw log lines suppressed)", flush=True)
    elif output:
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
    return output


def parse_images(path: Path) -> list[dict]:
    entries: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if len(fields) < 10:
            continue
        try:
            image_id = int(fields[0])
        except ValueError:
            continue
        entries.append(
            {
                "id": image_id,
                "q": np.asarray([float(value) for value in fields[1:5]], dtype=np.float64),
                "t": np.asarray([float(value) for value in fields[5:8]], dtype=np.float64),
                "camera_id": int(fields[8]),
                "name": fields[9],
            }
        )
    return entries


def qvec_to_rotation(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec / np.linalg.norm(qvec)
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


def rotation_to_qvec(matrix: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = Rotation.from_matrix(matrix).as_quat()
    qvec = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    return -qvec if qvec[0] < 0 else qvec


def entry_to_c2w(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    world_to_camera = qvec_to_rotation(entry["q"])
    camera_to_world = world_to_camera.T
    center = -camera_to_world @ entry["t"]
    return camera_to_world, center


def c2w_to_qvec_t(camera_to_world: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    world_to_camera = camera_to_world.T
    return rotation_to_qvec(world_to_camera), -world_to_camera @ center


def rotation_angle_deg(matrix: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(matrix).magnitude()))


def interpolate_rotation(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    rotations = Rotation.from_matrix(np.stack([first, second]))
    return Slerp([0.0, 1.0], rotations)([float(alpha)]).as_matrix()[0]


def interpolate_pose_correction(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a COLMAP-to-LIO SE(3) correction between two frames."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    rotation = interpolate_rotation(first[0], second[0], alpha)
    position = (1.0 - alpha) * first[1] + alpha * second[1]
    return rotation, position


def atomic_copy(source: Path, destination: Path) -> None:
    """Copy a pose file without exposing a partially written images.txt."""
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_feature_images(
    source: Path,
    destination: Path,
    entries: list[dict],
    mode: str,
) -> Path:
    """Create matching-only images while preserving original training RGB."""
    if mode == "none":
        return source
    import cv2

    destination.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for entry in entries:
        name = Path(entry["name"]).name
        image = cv2.imread(str(source / name), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read image for photometric preprocessing: {name}")
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if not cv2.imwrite(str(destination / name), processed, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Cannot write preprocessed image: {name}")
    print(f"Prepared {len(entries)} CLAHE images for feature matching only", flush=True)
    return destination


def write_lio_text_model(
    destination: Path,
    cameras_path: Path,
    entries: list[dict],
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cameras_path, destination / "cameras.txt")
    (destination / "points3D.txt").write_text("", encoding="utf-8")
    lines = [
        "# All-frame LIO initialization for COLMAP triangulation and global BA",
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
    ]
    for entry in entries:
        qvec, translation = entry["q"], entry["t"]
        lines.append(
            f'{entry["id"]} {qvec[0]:.12g} {qvec[1]:.12g} {qvec[2]:.12g} '
            f'{qvec[3]:.12g} {translation[0]:.12g} {translation[1]:.12g} '
            f'{translation[2]:.12g} {entry["camera_id"]} {Path(entry["name"]).name}'
        )
        lines.append("")
    (destination / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_image_observation_counts(path: Path) -> dict[str, int]:
    """Return the number of triangulated POINTS2D observations per image."""
    lines = path.read_text(encoding="utf-8").splitlines()
    counts: dict[str, int] = {}
    index = 0
    while index < len(lines):
        fields = lines[index].strip().split()
        index += 1
        if len(fields) < 10:
            continue
        try:
            int(fields[0])
        except ValueError:
            continue
        name = Path(fields[9]).name
        observations = 0
        if index < len(lines):
            point_fields = lines[index].strip().split()
            if point_fields and len(point_fields) % 3 == 0:
                observations = len(point_fields) // 3
                index += 1
        counts[name] = observations
    return counts


def camera_spec(path: Path) -> tuple[str, int, int, list[float]]:
    rows = [line for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    if len(rows) > 1:
        raise RuntimeError('Single-camera COLMAP refinement cannot refine a calibrated multi-camera rig')
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) < 8:
            raise RuntimeError(f"Unsupported cameras.txt row: {line}")
        return fields[1], int(fields[2]), int(fields[3]), [float(value) for value in fields[4:]]
    raise RuntimeError("cameras.txt has no camera")


def model_stats(colmap: Path, model: Path) -> dict:
    output = run([str(colmap), "model_analyzer", "--path", str(model)], capture=True)
    patterns = {
        "registered": r"Registered images:\s+(\d+)",
        "points": r"Points:\s+(\d+)",
        "reprojection_error": r"Mean reprojection error:\s+([\d.eE+-]+)px",
    }
    result: dict[str, int | float] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match is None:
            raise RuntimeError(f"Cannot parse COLMAP model statistic: {key}")
        result[key] = int(match.group(1)) if key != "reprojection_error" else float(match.group(1))
    return result


def convert_model(colmap: Path, source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    run(
        [
            str(colmap),
            "model_converter",
            "--input_path",
            str(source),
            "--output_path",
            str(destination),
            "--output_type",
            "TXT",
        ]
    )


def refine(args: argparse.Namespace) -> None:
    export = args.export.resolve()
    work = args.work_dir.resolve()
    sparse = export / "sparse" / "0"
    images_path = sparse / "images.txt"
    backup = sparse / "images_lio.txt"
    cameras_path = sparse / "cameras.txt"
    image_root = export / "images" / "left"
    if not image_root.is_dir():
        image_root = export / "images"  # Official FAST-LIVO2 export layout.
    report_path = export / "info" / "colmap_pose_refinement.json"
    for required in (images_path, cameras_path, image_root, args.colmap):
        if not required.exists():
            raise FileNotFoundError(required)

    # images.txt is replaced on success, therefore all repeated refinements must
    # use the immutable LIO backup rather than feeding refined poses back in.
    if not backup.is_file():
        atomic_copy(images_path, backup)
    lio_entries = parse_images(backup)
    if len(lio_entries) < 3:
        raise RuntimeError("Not enough LIO camera poses for COLMAP refinement")

    depths_path = sparse / "depths.txt"
    depths_sha256_before = file_sha256(depths_path)

    original_by_name = {Path(entry["name"]).name: entry for entry in lio_entries}
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    database = work / "database.db"
    image_list = work / "image_list.txt"
    image_list.write_text(
        "\n".join(Path(entry["name"]).name for entry in lio_entries) + "\n",
        encoding="utf-8",
    )
    mapper_output = work / "mapper"
    mapper_output.mkdir()
    model, width, height, params = camera_spec(cameras_path)
    print(
        f"Refining {len(lio_entries)} frames: {model} {width}x{height}, GPU={args.gpu_index}",
        flush=True,
    )
    feature_image_root = prepare_feature_images(
        image_root,
        work / "feature_images",
        lio_entries,
        args.photometric_preprocess,
    )

    common_reader = [
        "--ImageReader.camera_model",
        model,
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_params",
        ",".join(f"{value:.12g}" for value in params),
    ]
    run(
        [
            str(args.colmap),
            "feature_extractor",
            "--database_path",
            str(database),
            "--image_path",
            str(feature_image_root),
            "--image_list_path",
            str(image_list),
            *common_reader,
            "--SiftExtraction.use_gpu",
            "1",
            "--SiftExtraction.gpu_index",
            str(args.gpu_index),
            "--SiftExtraction.max_image_size",
            str(max(width, height)),
            "--SiftExtraction.max_num_features",
            "8192",
        ],
        summary=True,
    )
    run(
        [
            str(args.colmap),
            "sequential_matcher",
            "--database_path",
            str(database),
            "--SiftMatching.use_gpu",
            "1",
            "--SiftMatching.gpu_index",
            str(args.gpu_index),
            "--SiftMatching.guided_matching",
            "1",
            "--SequentialMatching.overlap",
            str(args.sequential_overlap),
            "--SequentialMatching.quadratic_overlap",
            "1",
        ],
        summary=True,
    )
    fixed_ba = [
        "--Mapper.ba_refine_focal_length",
        "0",
        "--Mapper.ba_refine_principal_point",
        "0",
        "--Mapper.ba_refine_extra_params",
        "0",
        "--Mapper.ba_use_gpu",
        "0",
    ]
    run(
        [
            str(args.colmap),
            "mapper",
            "--database_path",
            str(database),
            "--image_path",
            str(image_root),
            "--output_path",
            str(mapper_output),
            "--Mapper.multiple_models",
            "0",
            "--Mapper.num_threads",
            "-1",
            *fixed_ba,
        ]
    )
    models = [path for path in mapper_output.iterdir() if path.is_dir()]
    if not models:
        raise RuntimeError("COLMAP mapper produced no model")
    scored_models = [(model_stats(args.colmap, path), path) for path in models]
    best_stats, best_model = max(scored_models, key=lambda item: int(item[0]["registered"]))

    registered_output = work / "registered"
    registered_output.mkdir()
    try:
        run(
            [
                str(args.colmap),
                "image_registrator",
                "--database_path",
                str(database),
                "--input_path",
                str(best_model),
                "--output_path",
                str(registered_output),
                "--Mapper.abs_pose_min_num_inliers",
                "15",
                "--Mapper.abs_pose_min_inlier_ratio",
                "0.1",
                "--Mapper.abs_pose_max_error",
                "16",
                "--Mapper.max_reg_trials",
                "10",
                *fixed_ba,
            ]
        )
        registered_stats = model_stats(args.colmap, registered_output)
        if int(registered_stats["registered"]) >= int(best_stats["registered"]):
            best_model, best_stats = registered_output, registered_stats
    except subprocess.CalledProcessError:
        print("Supplemental image registration failed; using mapper model", flush=True)

    references = work / "lio_camera_centers.txt"
    reference_lines = []
    for entry in lio_entries:
        _, center = entry_to_c2w(entry)
        reference_lines.append(
            f'{Path(entry["name"]).name} {center[0]:.12g} {center[1]:.12g} {center[2]:.12g}'
        )
    references.write_text("\n".join(reference_lines) + "\n", encoding="utf-8")

    aligned_model = work / "aligned"
    aligned_model.mkdir()
    run(
        [
            str(args.colmap),
            "model_aligner",
            "--input_path",
            str(best_model),
            "--output_path",
            str(aligned_model),
            "--ref_images_path",
            str(references),
            "--ref_is_gps",
            "0",
            "--alignment_type",
            "custom",
            "--alignment_max_error",
            "1.0",
        ]
    )
    aligned_text = work / "aligned_text"
    convert_model(args.colmap, aligned_model, aligned_text)
    refined_entries = parse_images(aligned_text / "images.txt")
    refined_by_name = {Path(entry["name"]).name: entry for entry in refined_entries}

    # Incremental SfM may drop a long low-rate tail. Triangulate from all LIO
    # poses and run fixed-intrinsics global BA, then use only well-constrained
    # missing frames as a secondary visual refinement source.
    lio_ba_by_name: dict[str, dict] = {}
    lio_ba_observations: dict[str, int] = {}
    lio_ba_stats: dict[str, int | float] | None = None
    if args.lio_ba_enabled:
        try:
            lio_ba_input = work / "lio_ba_input"
            lio_ba_model = work / "lio_ba_model"
            lio_ba_model.mkdir()
            write_lio_text_model(lio_ba_input, cameras_path, lio_entries)
            run(
                [
                    str(args.colmap),
                    "point_triangulator",
                    "--database_path",
                    str(database),
                    "--image_path",
                    str(image_root),
                    "--input_path",
                    str(lio_ba_input),
                    "--output_path",
                    str(lio_ba_model),
                    "--clear_points",
                    "1",
                    "--refine_intrinsics",
                    "0",
                    "--Mapper.ba_refine_focal_length",
                    "0",
                    "--Mapper.ba_refine_principal_point",
                    "0",
                    "--Mapper.ba_refine_extra_params",
                    "0",
                    "--Mapper.tri_min_angle",
                    "0.5",
                ],
                summary=True,
            )
            lio_ba_stats = model_stats(args.colmap, lio_ba_model)
            lio_ba_text = work / "lio_ba_text"
            convert_model(args.colmap, lio_ba_model, lio_ba_text)
            lio_ba_entries = parse_images(lio_ba_text / "images.txt")
            lio_ba_by_name = {
                Path(entry["name"]).name: entry for entry in lio_ba_entries
            }
            lio_ba_observations = parse_image_observation_counts(
                lio_ba_text / "images.txt"
            )
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"LIO-seeded global BA failed; continuing with incremental SfM: {exc}", flush=True)
            lio_ba_by_name = {}
            lio_ba_observations = {}
            lio_ba_stats = None

    common_names = sorted(set(original_by_name) & set(refined_by_name))
    position_error_by_name: dict[str, float] = {}
    rotation_corrections: list[float] = []
    all_corrections: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in common_names:
        lio_rotation, lio_center = entry_to_c2w(original_by_name[name])
        refined_rotation, refined_center = entry_to_c2w(refined_by_name[name])
        delta_rotation = refined_rotation @ lio_rotation.T
        delta_position = refined_center - lio_center
        all_corrections[name] = (delta_rotation, delta_position)
        position_error_by_name[name] = float(np.linalg.norm(delta_position))
        rotation_corrections.append(rotation_angle_deg(delta_rotation))

    registration_ratio = len(common_names) / len(lio_entries)
    rejected_names = sorted(
        name
        for name, error in position_error_by_name.items()
        if error > args.max_alignment_max
    )
    rejected_set = set(rejected_names)
    corrections = {
        name: correction
        for name, correction in all_corrections.items()
        if name not in rejected_set
    }

    lio_ba_accepted: dict[str, dict] = {}
    lio_ba_rejected: dict[str, str] = {}
    if lio_ba_stats is not None:
        reprojection = float(lio_ba_stats["reprojection_error"])
        for name, candidate in lio_ba_by_name.items():
            if name in corrections or name not in original_by_name:
                continue
            lio_rotation, lio_center = entry_to_c2w(original_by_name[name])
            ba_rotation, ba_center = entry_to_c2w(candidate)
            position_delta = float(np.linalg.norm(ba_center - lio_center))
            rotation_delta = rotation_angle_deg(ba_rotation @ lio_rotation.T)
            observations = lio_ba_observations.get(name, 0)
            reason = None
            if reprojection > args.lio_ba_max_reprojection_error:
                reason = "model_reprojection"
            elif observations < args.lio_ba_min_observations:
                reason = "insufficient_observations"
            elif position_delta > args.lio_ba_max_position_correction:
                reason = "position_correction"
            elif rotation_delta > args.lio_ba_max_rotation_correction:
                reason = "rotation_correction"
            if reason is None:
                lio_ba_accepted[name] = candidate
            else:
                lio_ba_rejected[name] = reason
    accepted_position_errors = [position_error_by_name[name] for name in corrections]
    usable_registration_ratio = len(corrections) / len(lio_entries)
    if not accepted_position_errors:
        raise RuntimeError("All COLMAP poses were rejected as alignment outliers")
    quality = {
        "total_frames": len(lio_entries),
        "registered_frames": len(common_names),
        "registration_ratio": registration_ratio,
        "usable_registered_frames": len(corrections),
        "usable_registration_ratio": usable_registration_ratio,
        "alignment_outlier_frames": len(rejected_names),
        "alignment_outlier_names": rejected_names,
        "reprojection_error_px": float(best_stats["reprojection_error"]),
        "alignment_mean_m": float(np.mean(accepted_position_errors)),
        "alignment_median_m": float(np.median(accepted_position_errors)),
        "alignment_max_m": float(np.max(accepted_position_errors)),
        "alignment_raw_max_m": float(max(position_error_by_name.values())),
        "lio_ba_reprojection_error_px": (
            float(lio_ba_stats["reprojection_error"]) if lio_ba_stats else None
        ),
        "lio_ba_accepted_frames": len(lio_ba_accepted),
        "lio_ba_rejected_frames": len(lio_ba_rejected),
        "rotation_correction_mean_deg": float(np.mean(rotation_corrections)),
        "rotation_correction_p90_deg": float(np.percentile(rotation_corrections, 90)),
        "rotation_correction_max_deg": float(np.max(rotation_corrections)),
    }
    failures = []
    if usable_registration_ratio < args.min_registration_ratio:
        failures.append("registration_ratio")
    if float(best_stats["reprojection_error"]) > args.max_reprojection_error:
        failures.append("reprojection_error")
    if quality["alignment_mean_m"] > args.max_alignment_mean:
        failures.append("alignment_mean")
    if failures:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"applied": False, "failures": failures, **quality}, indent=2),
            encoding="utf-8",
        )
        raise RuntimeError(f"COLMAP pose quality gate failed: {', '.join(failures)}")

    registered_indices = [
        index
        for index, entry in enumerate(lio_entries)
        if Path(entry["name"]).name in corrections
    ]
    if not registered_indices:
        raise RuntimeError("No common COLMAP/LIO frames after alignment")

    pose_sources: dict[str, str] = {}
    output_lines = [
        "# Camera poses: COLMAP fixed-intrinsics BA aligned to LIO world frame",
        "# Missing COLMAP frames use interpolated COLMAP-to-LIO correction",
    ]
    fallback_names: list[str] = []
    for index, original in enumerate(lio_entries):
        basename = Path(original["name"]).name
        if basename in corrections:
            output_entry = refined_by_name[basename]
            qvec, translation = output_entry["q"], output_entry["t"]
            pose_sources[basename] = "colmap"
        elif basename in lio_ba_accepted:
            output_entry = lio_ba_accepted[basename]
            qvec, translation = output_entry["q"], output_entry["t"]
            pose_sources[basename] = "lio_seeded_global_ba"
        else:
            fallback_names.append(basename)
            before = max((item for item in registered_indices if item < index), default=None)
            after = min((item for item in registered_indices if item > index), default=None)
            if before is None:
                before = after
            if after is None:
                after = before
            assert before is not None and after is not None
            before_name = Path(lio_entries[before]["name"]).name
            after_name = Path(lio_entries[after]["name"]).name
            alpha = 0.0 if before == after else (index - before) / (after - before)
            delta_rotation, delta_position = interpolate_pose_correction(
                corrections[before_name], corrections[after_name], alpha
            )
            lio_rotation, lio_center = entry_to_c2w(original)
            qvec, translation = c2w_to_qvec_t(
                delta_rotation @ lio_rotation,
                lio_center + delta_position,
            )
            pose_sources[basename] = (
                "interpolated_alignment_outlier"
                if basename in rejected_set
                else "interpolated_colmap_correction"
            )

        output_lines.append(
            f'{original["id"]} {qvec[0]:.10f} {qvec[1]:.10f} {qvec[2]:.10f} '
            f'{qvec[3]:.10f} {translation[0]:.10f} {translation[1]:.10f} '
            f'{translation[2]:.10f} {original["camera_id"]} {original["name"]}'
        )
        output_lines.append("")

    temporary = sparse / "images_colmap_refined.tmp"
    temporary.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    temporary.replace(images_path)
    (sparse / "images_colmap_refined.txt").write_text(
        "\n".join(output_lines) + "\n", encoding="utf-8"
    )
    report = {
        "applied": True,
        **quality,
        "lio_pose_source": str(backup),
        "interpolated_frames": len(fallback_names),
        "interpolated_names": fallback_names,
        "lio_ba_accepted_names": sorted(lio_ba_accepted),
        "lio_ba_rejected": lio_ba_rejected,
        "pose_sources": pose_sources,
        "depth_poses_preserved": file_sha256(depths_path) == depths_sha256_before,
        "depths_sha256": depths_sha256_before,
    }
    if not report["depth_poses_preserved"]:
        raise RuntimeError("depths.txt changed during camera pose refinement")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "COLMAP refinement applied: "
        f"registered={report['registered_frames']}/{report['total_frames']}, "
        f"reprojection={report['reprojection_error_px']:.4f}px, "
        f"alignment_mean={report['alignment_mean_m']:.4f}m, "
        f"interpolated={report['interpolated_frames']}; report={report_path}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    sparse = args.export.resolve() / "sparse" / "0"
    images_path = sparse / "images.txt"
    backup = sparse / "images_lio.txt"
    try:
        refine(args)
    except Exception:
        # Quality-gate and COLMAP failures are non-destructive: the caller can
        # continue training with the original LIO camera trajectory.
        if backup.is_file():
            atomic_copy(backup, images_path)
        raise


if __name__ == "__main__":
    main()
