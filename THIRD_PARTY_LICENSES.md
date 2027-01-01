# Third-Party Licenses & Attribution

This repository's original source code by **Atlas Spatial Intelligence (ASI)** is licensed under the **MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`)** — see [LICENSE](LICENSE) (synced from [the-shop/mitnc](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)).

Third-party libraries, upstream repositories, and optional external binaries remain under their own licenses. Nothing in `LICENSE` modifies, supersedes, or adds restrictions to any third-party license.

---

## 1. Runtime & Build Dependencies (Not Bundled in Source)

Pinned upstream commits for source-built components are recorded in [upstream-pins.json](upstream-pins.json).

| Component | Upstream Repository / Project | License | How Used |
|---|---|---|---|
| **gsplat** | [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | Differentiable 3DGS / 3DGUT rasterization & ops |
| **fused-ssim** | [rahul-goel/fused-ssim](https://github.com/rahul-goel/fused-ssim) | MIT | Fast CUDA SSIM loss during 3DGS training |
| **SuperSplat Viewer** | [playcanvas/supersplat-viewer](https://github.com/playcanvas/supersplat-viewer) | MIT | Built-in WebGL/WebGPU streaming Gaussian viewer (npm dependency) |
| **splat-transform** | [playcanvas/splat-transform](https://github.com/playcanvas/splat-transform) | MIT | Splat decimation & streaming LOD generation (npm devDependency) |
| **SuperSplat Editor** *(optional)* | [playcanvas/supersplat](https://github.com/playcanvas/supersplat) | MIT | Optional iframe editor; patched via `patches/supersplat-local.patch` |
| **Open3D** | [isl-org/Open3D](https://github.com/isl-org/Open3D) | MIT | Point-cloud I/O and measured Poisson surface reconstruction |
| **COLMAP / pycolmap** | [colmap/colmap](https://github.com/colmap/colmap) | BSD-3-Clause | Feature extraction, matching, triangulation, and camera BA |
| **Ceres Solver** | [ceres-solver/ceres-solver](https://github.com/ceres-solver/ceres-solver) | BSD-3-Clause | CPU nonlinear least-squares solver for `native/lidar_prior_ba` |
| **Eigen** | [libeigen/eigen](https://gitlab.com/libeigen/eigen) | MPL-2.0 | Linear algebra for `native/lidar_prior_ba` |
| **FastAPI / Uvicorn / Pydantic** | Python ecosystem | MIT / BSD-3 | Workbench backend API server |
| **React / Vite / Three.js** | JavaScript ecosystem | MIT | Workbench frontend UI, point-cloud & mesh viewers |
| **torchvision Mask R-CNN** *(optional)* | PyTorch / torchvision | BSD-3-Clause | Optional dynamic-object ignore masks (`scripts/dynamic_masks.py`, off by default) |

---

## 2. Optional External Copyleft Tools (Not Bundled)

To preserve strict license separation, **no GPL-licensed source code is bundled in this repository**. The following upstream tools are invoked exclusively as external subprocesses when installed by the user:

| Component | Upstream Repository | License | Integration Boundary |
|---|---|---|---|
| **FAST-LIVO2** | [hku-mars/FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) | GPL-2.0 | Cloned and built locally via `scripts/build_fast_livo.sh` + patches in `patches/fast-livo-*.patch`; invoked via ROS1 subprocess. |
| **rpg_vikit** | [xuankuzcr/rpg_vikit](https://github.com/xuankuzcr/rpg_vikit) | GPL-3.0 | Required by FAST-LIVO2; built via `scripts/build_fast_livo.sh` + `patches/vikit-*.patch`. |
| **Sophus** | [strasdat/Sophus](https://github.com/strasdat/Sophus) | MIT | Required by FAST-LIVO2; fetched by `scripts/build_fast_livo.sh`. |
| **LiDAR HBA / BALM2** *(optional)* | [hku-mars/HBA](https://github.com/hku-mars/HBA) | GPL-2.0 | Optional trajectory refinement binary configured via `SCANNER_HBA_ENABLED=true` and `SCANNER_HBA_BINARY=/path/to/lidar_hba`. Disabled by default; invoked strictly as an external CLI process. |

---

## 3. Algorithmic & Research Acknowledgments

Our original training scripts and CUDA kernels in `scripts/gut_*.py` and `scripts/gut_*.cu` implement and combine ideas from the open 3D Gaussian Splatting literature, including:

- **3D Gaussian Splatting** (Kerbl et al., SIGGRAPH 2023)
- **3DGUT** (Wu et al., NVIDIA, 2024 — accessed via Apache-2.0 `gsplat` `with_ut=True, with_eval3d=True`)
- **3DGS-MCMC** (Kheradmand et al., NeurIPS 2024)
- **AbsGS** (Ye et al., ACM MM 2024) & **SAD-GS** (gradient-guided scale-aware densification)
- **RaDe-GS** (Zhang et al., 2024 — perspective-exact tangent-plane depth rasterization)
- **EFA-GS / LFCF** (Wang et al., 2025 — low-frequency-first growth)
- **InstantGS / Spirula** (progressive multi-resolution training, blur-tolerant SSIM, zero-mean PPISP & bilateral grid appearance modeling)
