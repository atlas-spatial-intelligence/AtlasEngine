"""Scanner 后端配置；路径可通过环境变量覆盖。"""

from __future__ import annotations

from pathlib import Path
import os
import sys
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

TrainMode = Literal[
    "v5_instant_11ep_c7",
    "v4_hybrid_mcmc_sad5mm",
    "3dgut_default",
    "3dgut_mcmc",
]
V4_V5_TRAIN_MODES = ("v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm")
GUT_TRAIN_MODES = ("v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm", "3dgut_default", "3dgut_mcmc")
# Modes from older job records; retraining them uses the server default instead.
LEGACY_TRAIN_MODES = ("edgs", "vanilla", "gs_sdf")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SCANNER_", env_file=".env", extra="ignore")

    # 数据根目录
    data_root: Path = Path(__file__).resolve().parents[2] / "data"

    # 默认 SHARE 标定
    default_calib: Path = Path(__file__).resolve().parents[2] / "config/fast_livo_mid360_pinhole/lidar.yaml"
    fast_livo_pinhole_camera_config: Path = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "fast_livo_mid360_pinhole"
        / "camera.yaml"
    )
    fast_livo_pinhole_lidar_config: Path = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "fast_livo_mid360_pinhole"
        / "lidar.yaml"
    )
    # 640x512 相机：原始标定为 1280x1024，FAST-LIVO2 scale=0.5。
    fast_livo_640x512_profile: Path = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "fast_livo_mid360_640x512"
    )
    # Optional calibrated SHARE S20 left/right fisheye export after navigation SLAM.
    s20_fisheye_profile: Path | None = None

    # Rosbag → COLMAP 导出脚本
    extract_script: Path = Path(__file__).resolve().parents[2] / "scripts/extract_rosbag.py"
    # 需同时包含 rosbags 与 OpenCV；FAST-LIVO 图像存在畸变时必须实际去畸变。
    extract_python: Path = Path(sys.executable)
    ros_prefix: Path = Path(sys.prefix).parent / "scanner-ros"
    fast_livo_workspace: Path = Path(__file__).resolve().parents[2] / "data/fast_livo_ws"

    # Canonical outputs: meters, gravity +Y, dominant floor at y=0.
    normalize_scene_coordinates: bool = True

    mesh_enabled: bool = True
    mesh_build_timeout_sec: int = 3600

    # 训练模式：
    # - v5_instant_11ep_c7: V5 InstantGS 融合快速高质量档（默认，11ep）
    # - v4_hybrid_mcmc_sad5mm: V4 极致质量档（20ep）
    # - 3dgut_default / 3dgut_mcmc: 经典 3DGUT 梯度增密 / MCMC 模式
    train_mode: TrainMode = "v5_instant_11ep_c7"

    # V4 / V5 统一管线配置（Thin-Shell + LiDAR Planes v2 + PPISP/Bilagrid + Hybrid MCMC）
    v4_v5_cap_max: int = 1900000
    v4_v5_stage1_cap_max: int = 1850000
    v4_v5_epochs_fast: int = 11
    v4_v5_epochs_quality: int = 20
    v4_v5_preload_workers: int = 24
    v4_v5_prep_workers: int = 8
    # 可选玻璃/反光豁免区 JSON（默认空，不自动开启以避免误检；若任务目录存在 glass-zones.json 也会自动生效）
    glass_zones_path: Path | None = None

    # 3DGUT: measured LiDAR depth supervision.
    gut_python: Path = Path(sys.executable)
    gut_steps: int = 60000
    gut_scale: float = 1.0
    # Measured LiDAR depth weight, annealed linearly to gut_depth_weight_final over the run.
    gut_depth_weight: float = 0.3
    gut_depth_weight_final: float | None = 0.03
    gut_depth_cache: Path | None = None
    gut_cap_max: int = 2000000
    # Initialise from the job's dense coloured cloud (point_clouds/full_points_colored.ply, export
    # frame) plus sparse points it does not cover; falls back to sparse/0/points3D.ply when absent.
    gut_dense_init: bool = True
    gut_init_voxel: float = 0.02
    gut_init_fill_distance: float = 0.1
    # Gradient densification: stop opacity resets early and split (not clone) above ~2 cm.
    gut_reset_stop: int = 15000
    gut_grow_scale3d: float = 0.003
    gut_ssim_weight: float = 0.4
    gut_environment_height: int = 256
    gut_cache_frames: int = 24
    # Opt-in training extras (scripts/train_3dgut.py --appearance / --mask-dir / --background).
    # "exposure": one RGB gain per native exposure, so auto-exposure is not baked into the
    # Gaussians. With gut_exposure_field the gains are stored with their camera poses in the final
    # checkpoint and train_3dgut.render() predicts the exposure of any view; model.ply and the
    # viewer show the mean-exposure model.
    gut_appearance: Literal["none", "exposure", "image"] = "exposure"
    gut_exposure_field: bool = True
    # Train with the ignore masks in export/masks (generated during extraction when masks_enabled).
    gut_dynamic_masks: bool = False
    gut_dynamic_mask_score: float = 0.5
    # Far-field environment layer behind the Gaussians (exported as environment.png / .ply).
    # Needs PINHOLE views; native fisheye datasets train without it.
    gut_background: Literal["none", "environment"] = "environment"
    # Streamed LOD bundle for the browser viewer after training (scripts/export_viewer_lod.py).
    viewer_lod_enabled: bool = True
    viewer_lod_levels: str = "0.4,0.15"
    # splat-transform >= 3.10 (pinned in frontend/package.json) for decimation and streamed LOD.
    viewer_lod_tool: Path = Path(__file__).resolve().parents[2] / "frontend/node_modules/.bin/splat-transform"
    viewer_lod_gpu: str = "0"

    # Ignore masks generated after BA (scripts/dynamic_masks.py): used for point-cloud colouring
    # and, with gut_dynamic_masks, for training. Categories: moving, operator, glass, dynamic.
    masks_enabled: bool = False
    mask_categories: str = "moving,operator"
    # Point-cloud colours from the final (post-BA) virtual views, all-view weighted mean with
    # exposure normalization (scripts/colorize_cloud_views.py).
    view_colorize_enabled: bool = True
    # Also colour the full-resolution FAST-LIVO2 cloud and store it in model coordinates.
    view_colorize_raw_cloud: bool = True
    # Deliverable full cloud built from every deskewed scan (scripts/build_dense_cloud.py): 1 cm
    # voxels, moving-object carving, plane-projection denoise, statistical outlier removal.
    # Replaces the FAST-LIVO2 PCD (already thinned) as the downloaded full cloud when it succeeds.
    dense_cloud_enabled: bool = True
    dense_cloud_voxel: float = 0.01
    dense_cloud_max_range: float = 30.0

    # 训练使用的物理 GPU 编号（映射为进程内 cuda:0）
    cuda_device: int = 0

    # 点云导出：默认用 FAST-LIVO 下采样点云做 3DGS 初始化（不用设备 PCD 合并）
    extract_filter_size_pcd: float = 0.05
    extract_ply_voxel: float = 0.03
    extract_points_source: str = "downsampled"  # downsampled | raw | colmap | auto
    # FAST-LIVO2 writes PCDs to a shared Log directory.  The pipeline copies
    # both files into each task immediately after extraction so a later run
    # cannot overwrite the only full-resolution point cloud.
    fast_livo_pcd_dir: Path = Path(__file__).resolve().parents[2] / "vendor/FAST-LIVO2/Log/pcd"
    archive_raw_point_cloud: bool = True

    # Optional external pure-CPU LiDAR HBA binary (GPLv2 upstream, not bundled).
    hba_enabled: bool = False
    hba_binary: Path = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "atlasengine/HBA-build/lidar_hba"
    )
    # S20 exports (config/fast_livo_s20/fisheye.yaml): build the dense cloud first (scan registration
    # on refined body poses), then run camera BA with LiDAR priors and that cloud as a fixed
    # point-to-plane reference (scripts/lidar_prior_ba.py, docs/lidar-prior-pipeline.md).
    lidar_prior_ba_enabled: bool = True
    lidar_prior_ba_binary: Path = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "atlasengine/lidar-prior-ba-build/lidar_prior_ba"
    )
    # Python with pycolmap built with CUDA (GPU SIFT), e.g. the colmap-cuda conda env; None = extract_python.
    lidar_prior_ba_python: Path | None = None
    lidar_prior_ba_gate_sigma: float = 3.0
    lidar_prior_ba_plane_sigma_mm: float = 32.0
    lidar_prior_ba_threads: int = 8

    # 相机位姿离线精修：GPU SIFT + 固定内参 COLMAP BA，再对齐回 LIO 世界坐标。
    colmap_pose_refine_enabled: bool = True
    # Camera-only BA for other calibrated rigs, with fixed native-exposure geometry.
    colmap_rig_ba_enabled: bool = True
    colmap_rig_ba_device: Literal["auto", "cpu", "cuda"] = "auto"
    colmap_rig_ba_max_image_size: int = 1600
    # Speed knobs for scripts/refine_camera_rig_colmap.py.
    colmap_rig_ba_rounds: str = "100,25"
    colmap_rig_ba_triangulation_refinements: int = 1
    colmap_rig_ba_point_colors: bool = False
    colmap_rig_ba_min_native_observations: int = 20
    colmap_rig_ba_max_rotation_correction_deg: float = 5.0
    colmap_bin: Path = Path("colmap")
    colmap_gpu_index: int = 0
    colmap_sequential_overlap: int = 20
    colmap_min_registration_ratio: float = 0.95
    colmap_low_rate_threshold_hz: float = 1.0
    colmap_low_rate_min_registration_ratio: float = 0.80
    colmap_photometric_preprocess: str = "clahe"
    colmap_max_reprojection_error_px: float = 1.5
    colmap_max_alignment_mean_m: float = 0.10
    colmap_max_alignment_max_m: float = 0.30
    colmap_lio_ba_enabled: bool = True
    # 全局 BA 误差明显高于增量 COLMAP 时，补注册位姿容易降低 3DGS 泛化质量。
    # jing A/B 测试中 1.685 px 的 LIO-BA 使 Test PSNR 下降 0.059 dB，
    # 因此默认收紧到 1.2 px；仍可通过环境变量按场景覆盖。
    colmap_lio_ba_max_reprojection_error_px: float = 1.2
    colmap_lio_ba_max_position_correction_m: float = 0.15
    colmap_lio_ba_max_rotation_correction_deg: float = 5.0
    colmap_lio_ba_min_observations: int = 20

    # 上传限制（字节），默认 20 GiB
    max_upload_bytes: int = 20 * 1024 * 1024 * 1024

    @field_validator("train_mode", mode="before")
    @classmethod
    def _normalize_train_mode(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @property
    def jobs_dir(self) -> Path:
        return self.data_root / "jobs"


settings = Settings()
settings.jobs_dir.mkdir(parents=True, exist_ok=True)
