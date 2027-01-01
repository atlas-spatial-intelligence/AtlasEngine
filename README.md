# AtlasEngine (v0.1)

**General-Purpose LiDAR-Visual 3D Reconstruction Engine**

Try it on website: [engine.atlas3d.cn](https://engine.atlas3d.cn) *(coming soon — currently for users in China only)*

English | [中文](README_ZH.md)

[![Release: v0.1](https://img.shields.io/badge/Release-v0.1-blue.svg)](https://github.com/atlas-spatial-intelligence/AtlasEngine/releases/tag/v0.1)
[![Tech Report](https://img.shields.io/badge/Tech%20Report-v0.1-7c3aed.svg)](docs/technical-report.md)
[![Platform: Ubuntu Linux](https://img.shields.io/badge/Platform-Ubuntu%20Linux-E95420.svg)](#quick-start)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](requirements-reconstruction.txt)
[![Frontend: React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61dafb.svg)](frontend/package.json)

> **AtlasEngine** is built for multi-sensor LiDAR-IMU-Camera captures. It turns raw scan bags into **1 cm dense colored point clouds, high-fidelity 3D Gaussian Splatting (`V5` / `V4` / `3DGUT`), streaming LODs, and measured Poisson surface meshes**.

---

## Reconstruction Showcase

End-to-end outputs aligned in the same canonical metric world frame (measured point cloud, AtlasEngine 3DGS render, and measured Poisson mesh from the exact same camera pose):

![AtlasEngine Tri-View Showcase](docs/assets/showcase-triview.png)

<p align="center">
  <img src="docs/assets/demo-3dgs-walkthrough.gif" alt="AtlasEngine 3DGS Free-Viewpoint Walkthrough" width="760" />
  <br />
  <sub>Free-viewpoint 3DGS walkthrough rendered directly from an AtlasEngine-reconstructed scene</sub>
</p>

---

## Architecture

![AtlasEngine Pipeline](docs/assets/atlas-pipeline-en.svg)

## Key Features

- **Hardware-Agnostic Core**: Geometry registration, coordinate normalization, LiDAR-prior BA, V5/V4/3DGUT training, and measured mesh export all operate on a clean COLMAP + per-frame depth interface; supporting new scanners requires only a calibration profile or lightweight input adapter.
- **Canonical Metric Frame**: Automatic gravity alignment (`+Y` up, dominant floor at `y = 0`, true metric scale) applied before training so point clouds, 3DGS PLYs, and meshes share one world frame ([docs/coordinate-frame.md](docs/coordinate-frame.md)).
- **1 cm Dense Colored Cloud & LiDAR-Prior BA**: Per-scan registration, free-space moving-object carving, plane-projection denoising, exposure-normalized multi-view coloring, and custom C++/CUDA camera BA ([native/lidar_prior_ba/](native/lidar_prior_ba/README.md)).
- **Production 3DGS Presets**:
  - `v5_instant_11ep_c7` *(default fast high-quality)*: Progressive multi-resolution (`4x -> 2x -> 1x`), batched multi-view rasterization, Thin-Shell regularization, LiDAR Planes v2, zero-mean PPISP/Bilagrid appearance, and Hybrid MCMC.
  - `v4_hybrid_mcmc_sad5mm` *(maximum quality)*: Full-resolution 20-epoch Thin-Shell + two-stage Hybrid MCMC.
  - `3dgut_default` / `3dgut_mcmc`: Classic 3DGUT (Unscented Transform + 3D eval via `gsplat`) with measured LiDAR depth supervision.
- **Measured Mesh & Streaming Viewer**: Automated Poisson surface mesh export, browser streaming LOD generation (`splat-transform`), built-in SuperSplat Viewer, and Three.js point-cloud/mesh inspection.

---

## Supported Scanners & Roadmap

**Bundled profiles in `v0.1`** (see [config/](config/) — community calibration PRs for additional rigs are welcome):

| Profile (`--profile`) | Target Hardware | Status |
|---|---|---|
| `s20` | SHARE SLAM S20 dual-fisheye + navigation rig ([profile notes](config/fast_livo_s20/README.md)) | **End-to-end verified** |
| `mid360_pinhole` | Livox Mid-360 + generic pinhole camera (ROS1) | Reference profile |
| `mid360_640x512` | Livox Mid-360 + 640×512 industrial camera (ROS1) | Reference profile |
| `avia_cbd` | Livox Avia + pinhole camera (ROS1) | Reference profile |
| Custom ROS1 Rig | Add a `camera.yaml` + `lidar.yaml` profile — zero code changes required | Extensible |

**`v0.2` Roadmap**:
- **Generic `export.zip` (COLMAP + per-frame depth) direct import**, enabling any handheld, mobile, or robotic LiDAR scanner to enter reconstruction and training without FAST-LIVO2;
- Native **ROS2 (`.db3` / `.mcap`)** ingestion and expanded multi-camera fisheye/panoramic projection models.

---

## Web Workbench & REST API

> **Hosted Web Portal ([engine.atlas3d.cn](https://engine.atlas3d.cn)) — Coming Soon**: Our online workbench will be released soon (currently supported for users in China only). In the meantime, the full frontend and backend are open-source and ready to run on your local or LAN GPU workstation, with interactive OpenAPI/Swagger documentation automatically served at `/docs`.

| Scene Workbench | Drag-and-Drop Scan Upload |
| :---: | :---: |
| ![AtlasEngine Web Workbench](docs/assets/web-workbench.png) | ![AtlasEngine Upload Modal](docs/assets/web-upload-modal.png) |

**Web Workbench Capabilities**: drag-and-drop upload, job queue and preset selection, live GPU telemetry, real-time PSNR / loss / Gaussian count charts, streaming 3DGS preview, point-cloud & mesh inspection, PLY version management, and artifact downloads.

**Core REST API Endpoints** (default base URL `http://127.0.0.1:8000`):

| Endpoints | Description |
|---|---|
| `GET /api/health`<br>`GET /api/gpu` | **System & GPU**: Service health, available presets, live GPU metrics |
| `POST /api/jobs`<br>`GET /api/jobs` · `/{job_id}` | **Jobs**: Upload `.bag` / `.zip` to create a job; list or inspect status |
| `POST /api/jobs/{job_id}/extract`<br>`.../train` · `.../mesh` · `.../retry` | **Pipeline Control**: Trigger extraction, training, mesh export, or retry |
| `GET /api/jobs/{job_id}/logs`<br>`.../training-curves` | **Live Monitoring**: Per-stage logs (`extract` / `train` / `mesh`) & curves |
| `GET /api/jobs/{job_id}/ply`<br>`.../raw_cloud.ply` · `.../scene_mesh.ply` · `.../viewer/{path}` | **Assets & Streaming**: 3DGS PLY, dense cloud, mesh & streaming LOD |
| `GET /api/jobs/{job_id}/versions`<br>`POST .../versions` · `POST .../restore` | **Versioning**: List, snapshot, download, or restore historical PLY versions |

---

## Quick Start

Requirements: **Ubuntu Linux (x86_64, 22.04 / 24.04)** + NVIDIA GPU (CUDA 12.x, Python 3.10/3.11, Node.js 20 recommended). *Windows and macOS are not supported in `v0.1`.*

### 1. Core Python Dependencies & CUDA Extensions

```bash
conda create -n atlas-engine python=3.10 -y && conda activate atlas-engine

# Install CUDA-compatible PyTorch first, then pipeline requirements
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-reconstruction.txt

# Install pinned gsplat and fused-ssim (see upstream-pins.json)
git clone https://github.com/nerfstudio-project/gsplat.git vendor/gsplat
git -C vendor/gsplat checkout 512d366b67073d77ca099ede742683c165dfc23b
pip install --no-build-isolation -e vendor/gsplat

git clone https://github.com/rahul-goel/fused-ssim.git vendor/fused-ssim
git -C vendor/fused-ssim checkout a7c48d6
pip install --no-build-isolation -e vendor/fused-ssim

# Build custom CUDA kernels (RaDe depth, fused shape, selective optimizer)
bash scripts/build_3dgut_extensions.sh
```

### 2. Optional Native & Upstream Components

- **FAST-LIVO2 (required for raw ROS1 `.bag` SLAM)**: `conda env create -f environment-ros.yml && bash scripts/build_fast_livo.sh`
- **LiDAR-Prior Camera BA (recommended for multi-camera rigs)**: `bash scripts/build_lidar_prior_ba.sh` (see [native/lidar_prior_ba/README.md](native/lidar_prior_ba/README.md) for GPU solver)
- **External LiDAR HBA (optional, GPLv2 upstream — not bundled)**: enable via `SCANNER_HBA_ENABLED=true` and `SCANNER_HBA_BINARY=/path/to/lidar_hba`

### 3. Pick a Device Profile & Launch Workbench

```bash
# Generate local config (writes backend/.env; profiles: mid360_pinhole | mid360_640x512 | avia_cbd | s20)
python scripts/configure_local.py --profile mid360_pinhole

# Install frontend packages
cd frontend && npm ci && cd ..

# Start backend (:8000) and frontend (:5173), or use bash scripts/tmux_start.sh
bash scripts/start_backend.sh
bash scripts/start_frontend.sh
```

### 4. Sample Data

A public outdoor multi-sensor sample `.bag` and reference reconstruction outputs are being packaged for GitHub Releases so developers without a scanner can test the full pipeline end-to-end. Feel free to open an Issue to request priority support for additional scanner rigs.

---

## Repository Layout

```text
AtlasEngine/
├── backend/                # FastAPI server, job queue, pipeline orchestration & unit tests
├── frontend/               # React 19 + Vite + Three.js + SuperSplat Viewer workbench
├── scripts/                # Extraction, dense cloud, BA, V4/V5/3DGUT trainer, CUDA kernels & mesh
├── native/lidar_prior_ba/  # C++17 / CUDA LiDAR-prior camera BA solver
├── config/                 # Multi-scanner calibration profiles (Mid-360, Avia, SHARE S20, etc.)
├── patches/                # Minimal compatibility patches for optional upstream tools
├── docs/                   # Technical report, coordinate frame convention & diagrams
└── tests/                  # Core pipeline unit tests
```

---

## Citation

If AtlasEngine is useful for your research or engineering workflow, please consider citing:

```bibtex
@software{atlasengine2026,
  title  = {AtlasEngine: General-Purpose LiDAR-Visual 3D Reconstruction Engine and Web Workbench},
  author = {{Atlas Spatial Intelligence (ASI)}},
  year   = {2026},
  url    = {https://github.com/atlas-spatial-intelligence/AtlasEngine}
}
```

---

## License & Security

- Original code by ASI is licensed under **MIT + No Capture License (`MITNC-1.1`)**, synced verbatim from [the-shop/mitnc (`v1.1`)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). See [LICENSE](LICENSE).
- All third-party dependencies and optional external tools remain under their respective upstream licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for contribution and deployment guidelines.
