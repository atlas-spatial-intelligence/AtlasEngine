# AtlasEngine (v0.1)

**Spatial 3D Reconstruction Engine & Web Workbench for SHARE SLAM S20 and ROS1 LiDAR-Visual Captures**

[![Version: v0.1](https://img.shields.io/badge/Release-v0.1-blue.svg)](https://github.com/atlas-spatial-intelligence/AtlasEngine/releases/tag/v0.1)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](requirements-reconstruction.txt)
[![Frontend: React + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61dafb.svg)](frontend/package.json)

**AtlasEngine** is the open-source spatial intelligence engine by **Atlas Spatial Intelligence (ASI)**.

> **What is included in `v0.1`?**
> `v0.1` is our initial public release focused specifically on **high-precision 3D scene reconstruction** (not a game or physics simulation engine). It provides an end-to-end pipeline and interactive web workbench for turning raw **SHARE SLAM S20** captures (`.bag` or project `.zip`) and standard ROS1 LiDAR-IMU-Camera bags into:
> - **1 cm dense colored point clouds** (scan-registered, free-space carved, denoised, and exposure-normalized),
> - **High-fidelity 3D Gaussian Splatting (`V5` / `V4` / `3DGUT`)** with browser streaming LODs, and
> - **Measured Poisson surface meshes** in a single canonical gravity-aligned metric coordinate frame (`+Y` up).

---

## Pipeline Overview

![SHARE S20 LiDAR-Prior 3DGS Pipeline](docs/assets/s20-lidar-prior-pipeline.svg)

```mermaid
flowchart LR
  A["Raw Capture<br/>SHARE S20 .bag / .zip"] --> B["FAST-LIVO2 SLAM<br/>+ Dual-Fisheye Projection"]
  B --> C["Optional External HBA<br/>+ Coordinate Normalization (+Y up)"]
  C --> D["Dense Cloud (1 cm)<br/>Free-Space Carving & Denoise"]
  D --> E["LiDAR-Prior Camera BA<br/>(CUDA / Ceres) + View Coloring"]
  E --> F["V4/V5 Geometry & Plane Caches<br/>(LoS Depth, Surface Grid, Planes v2)"]
  F --> G["3DGS Training<br/>V5 Fast (11ep) / V4 Quality (20ep) / 3DGUT"]
  G --> H["Web Workbench<br/>Streaming LOD · PLY Versions · Measured Mesh"]
```

### Key Features

- **SHARE SLAM S20 Native Support**: Out-of-the-box calibration profile (`config/fast_livo_s20/`) for navigation camera + LiDAR + high-resolution dual-fisheye cameras (5 rectified pinhole virtual views per fisheye exposure) with real IMU-deskewed per-frame scan depths.
- **Canonical Metric Coordinate Frame**: Automatic gravity alignment (`+Y` up, dominant floor at `y = 0`, metric scale preserved) applied before training so point clouds, 3DGS PLYs, streaming LODs, and meshes share one exact world frame — see [docs/coordinate-frame.md](docs/coordinate-frame.md).
- **1 cm Deliverable Dense Point Cloud**: Built from every deskewed scan (`scripts/build_dense_cloud.py`) with per-scan registration, moving-object free-space carving, plane-projection denoising, statistical outlier removal, and exposure-normalized multi-view coloring.
- **LiDAR-Prior Camera BA (`native/lidar_prior_ba`)**: Custom C++ / CUDA dense Schur & Ceres bundle adjustment locking camera poses and visual landmarks against the fixed LiDAR surface reference.
- **High-Quality 3DGS Presets (`scripts/train_3dgut.py`)**:
  - `v5_instant_11ep_c7` *(default)*: Progressive multi-resolution (`4x -> 2x -> 1x`) + batched multi-view rasterization + Thin-Shell regularization + LiDAR Planes v2 + zero-mean PPISP/Bilagrid appearance + Hybrid MCMC.
  - `v4_hybrid_mcmc_sad5mm`: Full-resolution 20-epoch Thin-Shell + two-stage Hybrid MCMC (SAD 5 mm) for maximum detail.
  - `3dgut_default` / `3dgut_mcmc`: Classic 3DGUT (Unscented Transform + 3D evaluation via `gsplat`) with annealed measured LiDAR depth supervision.
- **Measured Poisson Mesh**: Automatic watertight/open-surface triangle mesh built from measured point geometry (`scripts/export_lidar_mesh.py`).
- **Interactive Web Workbench (`backend/` + `frontend/`)**:
  - Drag-and-drop upload, task queue, real-time GPU telemetry, and live PSNR / loss / Gaussian count curves.
  - Built-in **SuperSplat Viewer** with streaming LOD chunks (`splat-transform`), Three.js point cloud & mesh inspection, PLY version history, and optional SuperSplat editor integration.

---

## Repository Structure

```text
AtlasEngine/
├── backend/                  # FastAPI backend API, job queue, pipeline orchestration & unit tests
├── frontend/                 # React 19 + Vite + Three.js + SuperSplat Viewer web workbench
├── scripts/                  # Extraction, dense cloud, BA, V4/V5/3DGUT trainer, CUDA kernels & mesh export
├── native/lidar_prior_ba/    # C++17 / CUDA LiDAR-prior camera bundle adjustment solver
├── config/                   # Device calibration profiles (SHARE S20, Mid-360, Avia)
├── patches/                  # Minimal compatibility patches for optional upstream tools
├── tests/                    # Pipeline & algorithm unit tests
├── docs/                     # Coordinate frame spec & pipeline diagrams
├── LICENSE                   # MIT + No Capture License (MITNC-1.1)
└── THIRD_PARTY_LICENSES.md   # Upstream license boundaries & acknowledgments
```

---

## Quick Start

### 1. Python Environment & Core Dependencies

AtlasEngine runs on Linux with an NVIDIA GPU (CUDA 12.x, PyTorch 2.x recommended).

```bash
# 1. Create Python environment (Python 3.10 or 3.11)
conda create -n atlas-engine python=3.10 -y
conda activate atlas-engine

# 2. Install CUDA-compatible PyTorch first (adjust index URL for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install pipeline & backend Python dependencies
pip install -r requirements-reconstruction.txt

# 4. Install pinned gsplat & fused-ssim from source (see upstream-pins.json)
git clone https://github.com/nerfstudio-project/gsplat.git vendor/gsplat
git -C vendor/gsplat checkout 512d366b67073d77ca099ede742683c165dfc23b
pip install --no-build-isolation -e vendor/gsplat

git clone https://github.com/rahul-goel/fused-ssim.git vendor/fused-ssim
git -C vendor/fused-ssim checkout a7c48d6
pip install --no-build-isolation -e vendor/fused-ssim

# 5. Build custom CUDA extensions (RaDe depth, fused shape, selective optimizer)
bash scripts/build_3dgut_extensions.sh
```

### 2. Optional Native & Upstream Components

- **FAST-LIVO2 (required for raw ROS1 `.bag` SLAM extraction)**:
  Create the ROS1 conda environment (`environment-ros.yml`) and build upstream FAST-LIVO2 + `rpg_vikit` with our patches:
  ```bash
  conda env create -f environment-ros.yml
  bash scripts/build_fast_livo.sh
  ```
- **LiDAR-Prior Camera BA (recommended for SHARE S20)**:
  See [native/lidar_prior_ba/README.md](native/lidar_prior_ba/README.md) to compile CPU (Ceres) and GPU (CUDA Schur) solvers:
  ```bash
  bash scripts/build_lidar_prior_ba.sh
  bash scripts/build_lidar_prior_ba_gpu.sh
  ```
- **External LiDAR HBA (optional, GPLv2 upstream — not bundled)**:
  If you use an external `lidar_hba` binary built from upstream [hku-mars/HBA](https://github.com/hku-mars/HBA), enable it via `SCANNER_HBA_ENABLED=true` and `SCANNER_HBA_BINARY=/path/to/lidar_hba`.
- **Optional SuperSplat Editor**:
  The streaming SuperSplat Viewer works out of the box via `npm install`. To enable the optional in-browser splat editor, clone upstream `playcanvas/supersplat` at the pinned commit in [upstream-pins.json](upstream-pins.json), apply `patches/supersplat-local.patch`, and run `bash scripts/sync_editor.sh`.

### 3. Generate Local Configuration

```bash
# Configure for SHARE SLAM S20 (writes backend/.env)
python scripts/configure_local.py --profile s20
```

You can inspect or customize all `SCANNER_*` environment variables in [backend/.env.example](backend/.env.example) (for example `SCANNER_CUDA_DEVICE=0`, `SCANNER_TRAIN_MODE=v5_instant_11ep_c7`).

### 4. Start the Workbench

```bash
# Install frontend packages & sync SuperSplat Viewer assets
cd frontend && npm ci && cd ..

# Terminal 1: FastAPI backend (default http://127.0.0.1:8000)
bash scripts/start_backend.sh

# Terminal 2: Vite frontend (default http://127.0.0.1:5173)
bash scripts/start_frontend.sh
```

Or launch both in a tmux session via `bash scripts/tmux_start.sh` (stop with `bash scripts/tmux_stop.sh`).

---

## Running Tests & Verification

```bash
# Backend unit tests
PYTHONPATH=backend pytest backend/tests/ -q

# Frontend type-check & production build
cd frontend && npm run build
```

---

## License

AtlasEngine's original code is released under the **MIT + No Capture License (`MITNC-1.1`, `LicenseRef-MITNC-1.1`)**, synced verbatim from [the-shop/mitnc (`v1.1`)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). See [LICENSE](LICENSE) for full terms.

- Permissive MIT-style use, modification, and distribution for all non-Excluded parties under `MITNC-1.1`.
- All third-party dependencies, upstream tools, and optional copyleft external binaries remain governed exclusively by their own upstream licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

---

## Security & Deployment

The workbench is intended for local workstations or trusted LAN servers. Please review [SECURITY.md](SECURITY.md) before exposing any service ports on shared networks.
