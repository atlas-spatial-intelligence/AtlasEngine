"""Exact CLI preset builders for the validated V5 (`v5_instant_11ep_c7`) and V4 (`v4_hybrid_mcmc_sad5mm`) 3DGS modes.

Both presets run on `scripts/train_3dgut.py` and scale epoch-based schedules proportionally to the
dataset view count `N`, relative to a reference 5,660-view multi-camera capture.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REF_EPOCH_VIEWS = 5660


def count_colmap_images(images_txt: Path) -> int:
    """Count image entries in a COLMAP `images.txt` (every valid pose line has >=10 fields)."""
    count = 0
    lines = images_txt.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        fields = line.split()
        if len(fields) >= 10:
            count += 1
            i += 2  # skip the companion 2D keypoints line
        else:
            i += 1
    return max(count, 1)


def _scale_steps(ref_steps: int, num_views: int, *, minimum: int = 1) -> int:
    if num_views == REF_EPOCH_VIEWS:
        return int(ref_steps)
    return max(int(minimum), int(round(ref_steps * (num_views / float(REF_EPOCH_VIEWS)))))


def _has_usable_surface_grid(sg_path: Path | None) -> bool:
    if sg_path is None or not sg_path.is_file() or sg_path.stat().st_size == 0:
        return False
    try:
        import numpy as np
        with np.load(sg_path, allow_pickle=False) as d:
            return "keys" in d.files and int(len(d["keys"])) > 0
    except Exception:  # noqa: BLE001
        return False


def _has_usable_planes(planes_dir: Path | None) -> bool:
    if planes_dir is None or not planes_dir.is_dir():
        return False
    report = planes_dir / "planes_3d_report.json"
    if not (planes_dir / "planes_3d.npz").is_file() or not (planes_dir / "plane_id_half/manifest.json").is_file():
        return False
    if report.is_file():
        try:
            return int(json.loads(report.read_text()).get("num_planes", 0)) > 0
        except (OSError, ValueError, TypeError):
            return False
    return True


def build_v4_v5_train_args(
    mode: str,
    prep_manifest: dict[str, Any],
    output: Path,
    *,
    num_views: int,
    epochs_override: int | None = None,
    cap_max: int = 1_900_000,
    stage1_cap_max: int = 1_850_000,
    preload_workers: int = 24,
    seed: int = 0,
    scale: float = 1.0,
) -> tuple[list[str], int]:
    """Return ``(cli_args, total_steps)`` for ``scripts/train_3dgut.py``.

    ``prep_manifest`` is the JSON dict written by ``scripts/prepare_v4_v5_caches.py``.
    """
    if mode not in ("v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm"):
        raise ValueError(f"Unsupported V4/V5 preset mode: {mode}")
    if abs(float(scale) - 1.0) > 1e-6:
        raise ValueError(f"{mode} requires scale=1.0 (got {scale})")

    is_v5 = mode == "v5_instant_11ep_c7"
    epoch = int(num_views)
    if epoch < 32:
        raise ValueError(f"{mode} requires at least 32 training views (got {epoch})")
    epochs = int(epochs_override) if epochs_override is not None else (11 if is_v5 else 20)
    if epochs < (4 if is_v5 else 5):
        raise ValueError(f"{mode} requires at least {4 if is_v5 else 5} epochs (got {epochs})")
    steps = epochs * epoch
    cap_max = max(int(cap_max), 1000)
    stage1_cap_max = min(int(stage1_cap_max), cap_max)

    artifacts = prep_manifest.get("artifacts") or {}
    dataset = Path(artifacts["dataset"])
    init_cloud = Path(artifacts["init_cloud"])
    lidar_depth = Path(artifacts["lidar_depth"])
    surface_grid = Path(artifacts["surface_grid"]) if artifacts.get("surface_grid") else None
    has_surface_grid = _has_usable_surface_grid(surface_grid)
    depth_cache = Path(artifacts["depth_cache"]) if artifacts.get("depth_cache") else None
    free_space = Path(artifacts["free_space"]) if artifacts.get("free_space") else None
    glass_zones = Path(artifacts["glass_zones"]) if artifacts.get("glass_zones") else None
    planes_dir = Path(artifacts["lidar_planes_dir"]) if artifacts.get("lidar_planes_dir") else None

    if glass_zones is not None and not glass_zones.is_file():
        glass_zones = None
    if depth_cache is not None and not (depth_cache / "manifest.json").is_file():
        depth_cache = None
    if free_space is not None and not free_space.is_file():
        free_space = None

    cache_frames = max(6000, epoch + 64) if epoch >= 5000 else max(epoch + 64, 128)
    reset_every = 200_000 if steps < 200_000 else steps * 2

    # Coupled scaling: at canonical N=5660, V5 has absgs_every=189 & refine_every=5*189=945,
    # V4 has absgs_every=378 & refine_every=5*378=1890. Defining refine_every = 5 * absgs_every
    # preserves reference schedule parity AND guarantees refine_every % absgs_every == 0 for every N.
    if is_v5:
        absgs_every = _scale_steps(189, epoch, minimum=10)
        refine_every = 5 * absgs_every
        size_prune_start = epoch
        refine_stop = int(round((epochs - 1.5) * epoch))
        refine_stop = max(2 * refine_every + 1, min(steps - 1, refine_stop))
        refine_start = min(500, refine_every - 1)
        zorder_every = _scale_steps(1132, epoch, minimum=50)
        ppisp_warmup = epoch
        ppisp_ramp = max(1, int(round(0.5 * epoch)))
        bilagrid_warmup = 2 * epoch
        bilagrid_recenter = max(1, int(round(0.5 * epoch)))
        lp2d_start = epoch
        lp2d_ramp = max(1, int(round(0.5 * epoch)))
        hybrid_dead_after = epoch
        hybrid_stage2_start = int(round(4.5 * epoch))
        hybrid_stage2_start = max(refine_every + 1, min(refine_stop - 1, hybrid_stage2_start))
        hybrid_refine_every = _scale_steps(1085, epoch, minimum=50)
        ckpt_every = steps
        ckpt_at = steps
        batch_sched_until = min(steps - 1, 3 * epoch)
        res_until_4 = min(steps - 2, epoch)
        res_until_2 = min(steps - 1, max(res_until_4 + 1, 3 * epoch))
    else:
        absgs_every = _scale_steps(378, epoch, minimum=10)
        refine_every = 5 * absgs_every
        size_prune_start = 2 * epoch
        refine_stop = (epochs - 3) * epoch
        refine_stop = max(2 * refine_every + 1, min(steps - 1, refine_stop))
        refine_start = min(500, refine_every - 1)
        zorder_every = refine_every
        ppisp_warmup = max(1, int(round(0.5 * epoch)))
        ppisp_ramp = max(1, int(round(0.5 * epoch)))
        bilagrid_warmup = epoch
        bilagrid_recenter = max(1, int(round(0.5 * epoch)))
        lp2d_start = _scale_steps(1500, epoch, minimum=50)
        lp2d_ramp = _scale_steps(2000, epoch, minimum=50)
        hybrid_dead_after = 2 * epoch
        hybrid_stage2_start = _scale_steps(34020, epoch, minimum=refine_every + 1)
        hybrid_stage2_start = max(refine_every + 1, min(refine_stop - 1, hybrid_stage2_start))
        hybrid_refine_every = refine_every
        ckpt_every = max(1, (epochs // 2) * epoch)
        ckpt_at = ckpt_every

    lp3d_start = _scale_steps(1000, epoch, minimum=50)
    lp3d_ramp = _scale_steps(2000, epoch, minimum=50)
    los_start = min(500, max(1, steps // 10))

    args: list[str] = [
        "--seed", str(seed),
        "--steps", str(steps),
        "--scale", str(scale),
        "--means-lr-scale", "0.2",
    ]
    if depth_cache is not None:
        args += ["--depth-cache", str(depth_cache), "--no-packet-depth", "--depth-weight", "0.1"]
    else:
        # Without BA landmark depth cache, keep packet_depth enabled (train_3dgut.py forbids
        # --no-packet-depth without --depth-cache) with zero weight; dense LiDAR supervision
        # runs through --completion-cache, --los-cache, --surface-thickness, and --lidar-planes-dir.
        args += ["--depth-weight", "0"]

    args += [
        "--checkpoint-every", str(ckpt_every),
        "--checkpoint-at", str(ckpt_at),
    ]
    if is_v5:
        args += [
            "--preload-workers", str(max(0, int(preload_workers))),
            "--prefetch-workers", "0",
            "--prefetch-depth", "8",
        ]
    else:
        args += [
            "--prefetch-workers", "8",
            "--prefetch-depth", "8",
        ]

    args += [
        "--cache-frames", str(cache_frames),
        "--no-save-renders",
        "--appearance", "none",
        "--exposure-field", "none",
        "--prune-inactive",
        "--renderer", "classic",
        "--rasterize-mode", "classic",
        "--depth-plane", "center",
        "--init-cloud", str(init_cloud),
        "--init-voxel", "0.05",
    ]
    if depth_cache is not None:
        args += ["--init-fill-distance", "0.000001", "--init-fill-voxel", "0.01"]

    args += [
        "--completion-cache", str(lidar_depth),
        "--completion-weight", "0.1",
        "--completion-pixels", "8192",
        "--erank-mode", "ratio",
        "--erank-ratio", "6",
        "--erank-reg", "0.01",
    ]
    if has_surface_grid and surface_grid is not None:
        args += [
            "--surface-thickness", str(surface_grid),
            "--surface-thickness-max", "0.01",
            "--surface-thickness-reg", "0.05",
            "--surface-front-reg", "0.05",
            "--surface-front-max", "0.01",
        ]
    args += [
        "--min-width", "0.001",
        "--min-thickness", "0.0008",
        "--size-prune-scale", "0.0367",
        "--size-prune-every", str(refine_every),
        "--size-prune-start", str(size_prune_start),
        "--strategy", "default",
        "--audit-refinement",
        "--cap-max", str(cap_max),
        "--hybrid-stage1-cap-max", str(stage1_cap_max),
        "--grow-grad2d", "0.0002",
        "--grow-scale3d", "0.0011",
        "--refine-start", str(refine_start),
        "--refine-every", str(refine_every),
        "--refine-stop", str(refine_stop),
        "--reset-every", str(reset_every),
        "--refine-pause-after-reset", "0",
        "--grow-limit", "0",
        "--error-densify", "100000000",
        "--error-select", "fixable",
        "--error-highpass", "4",
        "--error-noise-k", "5",
        "--error-strikes", "1",
        "--split-footprint", "2",
        "--split-mode", "structure",
        "--structure-max-k", "4",
        "--split-size-rule", "scene",
        "--staged-densify-cache", str(lidar_depth),
        "--densify-detail-epoch", "0",
        "--densify-grad-fraction", "0",
        "--densify-coverage-fraction", "0",
        "--densify-coverage-voxel", "0.05",
        "--densify-reference-views", "16",
        "--opacity-reg", "0",
        "--late-prune=",
        "--ssim-boost-frac", "0.0",
    ]
    if has_surface_grid and surface_grid is not None:
        args += [
            "--surface-reach", "0.5",
            "--surface-reach-lateral", "0.12",
            "--surface-reach-cell", "0.08",
            "--surface-behind-reg", "0.05",
            "--surface-behind-max", "0.02",
        ]
    args += [
        "--los-cache", str(lidar_depth),
        "--los-weight", "0.1",
        "--los-eps", "0.3",
        "--los-window", "5",
        "--los-scale", "0.5",
        *([] if los_start == 500 else ["--los-start", str(los_start)]),
    ]
    if glass_zones is not None:
        args += ["--los-zones", str(glass_zones)]

    args += [
        "--detail-select", "sad",
        "--sad-coverage",
        "--sad-per-axis",
        "--sad-split-grad", "1e-5",
        "--sad-clone-size", "0.005",
        "--absgs-every", str(absgs_every),
        "--absgs-split-grad", "0.0004",
    ]
    if free_space is not None:
        args += [
            "--free-space-faint", str(free_space),
            "--free-space-faint-opacity", "0.15",
            "--free-space-opacity-decay", "0.005",
            "--free-space-erode", "1",
        ]
        if glass_zones is not None:
            args += ["--free-space-zones", str(glass_zones)]

    args += [
        "--optimizer", "selective-bc",
        "--spirula-lr-preset", "v2",
        "--non-means-lr-decay", "0.25",
        "--reset-guard-steps", "0",
        "--sh-optim-8bit",
        "--ssim-blur-tolerant",
    ]
    if is_v5:
        args += ["--blur-ssim-from-res", "1"]

    args += [
        "--projective-depth-lr", "0.005",
        "--projective-depth-lr-final", "0.0001",
        "--lidar-hole-alpha-weight", "0.05",
        *(["--fused-geo-regs"] if (has_surface_grid and surface_grid is not None) else []),
        "--async-step",
        "--zorder-every", str(zorder_every),
    ]
    if is_v5:
        args += [
            "--batched-views",
            "--batch-views", "8",
            "--batch-schedule", "8", "7",
            "--batch-schedule-until-views", str(batch_sched_until),
            "--batch-lr-scale", "2.0",
            "--res-downscales", "4", "2",
            "--res-downscale-until-views", str(res_until_4), str(res_until_2),
            "--los-subbatch", "2",
            "--los-from-res", "2",
            "--lp2d-subbatch", "2",
            "--structure-every-views", "14",
            "--adam-beta1", "0.9",
            "--early-l2-weight", "0.0",
            "--tail-ema-decay", "0.0",
        ]
    else:
        args += [
            "--batch-views", "7",
            "--batch-lr-scale", "2.0",
        ]

    args += [
        "--spirula-appearance",
        "--ppisp-lr", "0.05",
        "--bilagrid-lr", "0.025",
        "--bilagrid-tv", "10.0",
        "--ppisp-warmup", str(ppisp_warmup),
        "--ppisp-ramp", str(ppisp_ramp),
        "--bilagrid-warmup", str(bilagrid_warmup),
        "--bilagrid-recenter-every", str(bilagrid_recenter),
        "--bilagrid-id-reg", "0.25",
        "--bilagrid-spatial-mean-reg", "0.5",
        "--ppisp-reg-grp", "0.15",
        "--ppisp-exp-clamp", "0.35",
        "--bilagrid-clamp", "0.25",
        "--sh-reg", "0.025",
    ]

    if _has_usable_planes(planes_dir):
        args += [
            "--lidar-planes-dir", str(planes_dir),
            "--lidar-plane-classes", "wall,ceiling,floor",
            "--lidar-plane-2d-classes", "wall,ceiling,floor",
            "--lidar-plane-3d-start", str(lp3d_start),
            "--lidar-plane-3d-ramp", str(lp3d_ramp),
            "--lidar-plane-every", "100",
            "--lidar-plane-max-dist", "0.035",
            "--lidar-plane-lateral", "0.025",
            "--lidar-plane-dist-sigma", "0.025",
            "--lidar-plane-normal-reg", "0.05",
            "--lidar-plane-flat-reg", "0.02",
            "--lidar-plane-flat-ratio", "0.14",
            "--lidar-plane-center-reg", "0.01",
            "--lidar-plane-center-beta", "0.01",
            "--lidar-plane-center-deadzone", "0.005",
            "--lidar-plane-max-scale", "0.085",
            "--lidar-plane-max-scale-reg", "0.02",
            "--lidar-plane-size-gate-min", "0.010",
            "--lidar-plane-size-gate-span", "0.010",
            "--lidar-plane-size-gate-min-floor", "0.008",
            "--lidar-plane-size-gate-span-floor", "0.012",
            "--lidar-plane-tex-scale", "0.025",
            "--lidar-plane-tex-ema-decay", "0.95",
            "--lidar-plane-tex-depth-tol", "0.10",
            "--lidar-plane-2d-start", str(lp2d_start),
            "--lidar-plane-2d-ramp", str(lp2d_ramp),
            "--lidar-plane-depth-weight", "0.06",
            "--lidar-plane-depth-beta", "0.02",
            "--lidar-plane-depth-decay", "0.3",
            "--lidar-plane-nrm2d-weight", "0.025",
            "--lidar-plane-rade-weight", "0.03",
            "--lidar-plane-rade-pixels", "2048",
            "--lidar-plane-grad-scale", "0.06",
            "--lidar-plane-region-kernel", "25",
            "--lidar-plane-region-gain", "2.5",
            "--lidar-plane-occ-thresh", "0.15",
        ]

    args += [
        "--hybrid-score-every", "5",
        "--hybrid-score-power", "1.0",
        "--hybrid-growth-factor", "1.03",
        "--hybrid-dead-opacity", "0.005",
        "--hybrid-solid-opacity", "0.15",
        "--hybrid-voxel-size", "0.04",
        "--hybrid-min-vox-total", "4",
        "--hybrid-min-vox-solid", "2",
        "--hybrid-min-vox-keep", "3",
        "--hybrid-donor-err-quantile", "0.75",
        "--hybrid-min-obs-weight", "2",
        "--hybrid-dead-after-steps", str(hybrid_dead_after),
        "--hybrid-min-split-scale", "0.0025",
        "--hybrid-min-split-opacity", "0.05",
        "--hybrid-oversize-frac", "0.15",
        "--hybrid-oversize-scale", "0.03",
        "--hybrid-opacity-k-start", "0.85",
        "--hybrid-opacity-k-end", "0.90",
        "--hybrid-noise-lr-init", "0.0",
        "--hybrid-noise-lr-final", "0.0",
        "--hybrid-stage2-start", str(hybrid_stage2_start),
        "--hybrid-refine-every", str(hybrid_refine_every),
        "--hybrid-donor-max-opacity", "0.08",
        "--hybrid-donor-min-weight", "0.035",
        "--hybrid-max-reloc-frac", "0.025",
        "--hybrid-redundant-op-decay", "0.0015",
        "--dataset", str(dataset),
        "--output", str(output),
    ]
    return args, steps
