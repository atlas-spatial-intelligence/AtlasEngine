# AtlasEngine (v0.1)

**通用 LiDAR-Visual 三维重建引擎**

在线体验：[engine.atlas3d.cn](https://engine.atlas3d.cn) *（即将上线，目前仅支持中国用户）*

[English](README.md) | 中文

[![Release: v0.1](https://img.shields.io/badge/Release-v0.1-blue.svg)](https://github.com/atlas-spatial-intelligence/AtlasEngine/releases/tag/v0.1)
[![Tech Report](https://img.shields.io/badge/Tech%20Report-v0.1-7c3aed.svg)](docs/technical-report.md)
[![Platform: Ubuntu Linux](https://img.shields.io/badge/Platform-Ubuntu%20Linux-E95420.svg)](#快速开始)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](requirements-reconstruction.txt)
[![Frontend: React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61dafb.svg)](frontend/package.json)

> **AtlasEngine** 面向多传感器 LiDAR-IMU-Camera 采集数据，将原始扫描包转化为 **1 cm 稠密彩色点云、高质量 3DGS（`V5` / `V4` / `3DGUT`）、流式 LOD 与实测 Poisson 表面网格**。

---

## 重建效果展示

同一真实米制世界坐标系下的端到端输出（实测点云 / AtlasEngine 3DGS / 实测 Poisson 表面网格严格同视角对齐）：

![AtlasEngine Tri-View Showcase](docs/assets/showcase-triview.png)

<p align="center">
  <img src="docs/assets/demo-3dgs-walkthrough.gif" alt="AtlasEngine 3DGS Free-Viewpoint Walkthrough" width="760" />
  <br />
  <sub>AtlasEngine 自训 3DGS 实景自由漫游渲染（无实拍视频叠加，真实米制重力坐标系）</sub>
</p>

---

## 整体架构

![AtlasEngine Pipeline](docs/assets/atlas-pipeline-zh.svg)

## 核心特性

- **设备无关的重建内核**：几何配准、坐标归一化、LiDAR 先验 BA、V5/V4/3DGUT 3DGS 与实测网格导出均基于标准 COLMAP + 逐帧深度接口，换设备只需切换或新增前端标定模板。
- **统一米制重力坐标系**：训练前自动完成重力对齐（`+Y` 向上、主地面归零、保持真实米制尺度），点云、3DGS 与实测 Mesh 共用同一世界系（见 [docs/coordinate-frame.md](docs/coordinate-frame.md)）。
- **1 cm 稠密彩色点云 & LiDAR 先验 BA**：逐帧扫描配准、动态物体自由空间雕刻、平面投影去噪、多视角曝光归一赋色，并配备原创 C++/CUDA 相机 BA 求解器（[native/lidar_prior_ba/](native/lidar_prior_ba/README.md)）。
- **生产级 3DGS 训练预设**：
  - `v5_instant_11ep_c7`（默认快速高质档）：多分辨率渐进（4×→2×→1×）+ 真批渲染 + Thin-Shell + LiDAR Planes v2 + 零均值 PPISP/Bilagrid + Hybrid MCMC。
  - `v4_hybrid_mcmc_sad5mm`（极致质量档）：全分辨率 20 轮 Thin-Shell + 两阶段 Hybrid MCMC。
  - `3dgut_default` / `3dgut_mcmc`：经典 3DGUT（无迹变换投影 + 3D 高斯响应）配实测 LiDAR 深度监督。
- **实测表面网格 & 流式预览**：自动导出实测点云 Poisson Mesh，生成 Web 流式 LOD 分块，内置 SuperSplat Viewer 与 Three.js 点云/网格检视器。

---

## 支持的扫描设备与演进规划

**`v0.1` 内置配置模板**（位于 [config/](config/)，欢迎社区提交其他硬件的标定模板 PR）：

| 配置名（`--profile`） | 适用硬件 | 验证状态 |
|---|---|---|
| `s20` | SHARE SLAM S20 双鱼眼 + 导航相机（[配置说明](config/fast_livo_s20/README.md)） | **全流程实测验证** |
| `mid360_pinhole` | Livox Mid-360 + 通用针孔相机（ROS1） | 参考模板 |
| `mid360_640x512` | Livox Mid-360 + 640×512 工业相机（ROS1） | 参考模板 |
| `avia_cbd` | Livox Avia + 针孔相机（ROS1） | 参考模板 |
| 自定义 ROS1 设备 | 新增 `camera.yaml` + `lidar.yaml` 标定模板即可零代码接入 | 可扩展 |

**`v0.2` 演进方向（Roadmap）**：
- 开放**标准 `export.zip`（COLMAP + 逐帧深度）直传入口**，让任意品牌手持/车载/机器人扫描仪无需依赖 FAST-LIVO2 即可一键接入重建与训练；
- 原生支持 **ROS2（`.db3` / `.mcap`）** 采集包与更多多相机鱼眼/全景标定模型。

---

## Web 工作台与 API 接口

> **公网在线工作台（[engine.atlas3d.cn](https://engine.atlas3d.cn)）即将上线**：托管体验版即将发布（目前仅支持中国用户）；当前已完整开源前端与后端代码，在本地或内网 GPU 工作站部署后即可直接使用全部 Web 功能与 REST API（后端启动后可访问 `/docs` 查看完整 OpenAPI/Swagger 文档）。

| 场景工作台 | 拖拽上传扫描包 |
| :---: | :---: |
| ![AtlasEngine Web Workbench](docs/assets/web-workbench.png) | ![AtlasEngine Upload Modal](docs/assets/web-upload-modal.png) |

**Web 端主要能力**：拖拽上传采集包、任务队列与模式切换、GPU 显存/利用率实时监控、PSNR / Loss / 高斯数实时曲线、3DGS 流式浏览、彩色点云/网格检视、模型版本管理与一键下载。

**核心 REST API 概览**（默认前缀 `http://127.0.0.1:8000`）：

| 接口 | 说明 |
|---|---|
| `GET /api/health`<br>`GET /api/gpu` | **系统与硬件**：服务健康状态、可用训练模式、GPU 实时遥测 |
| `POST /api/jobs`<br>`GET /api/jobs` · `/{job_id}` | **任务管理**：上传 `.bag` / `.zip` 创建任务，查询列表与详情 |
| `POST /api/jobs/{job_id}/extract`<br>`.../train` · `.../mesh` · `.../retry` | **流程控制**：按阶段触发解析、训练、网格导出或失败重试 |
| `GET /api/jobs/{job_id}/logs`<br>`.../training-curves` | **实时监控**：分阶段日志流（解析 / 训练 / 网格）与训练曲线 |
| `GET /api/jobs/{job_id}/ply`<br>`.../raw_cloud.ply` · `.../scene_mesh.ply` · `.../viewer/{path}` | **资产获取**：3DGS PLY、稠密彩色点云、实测网格与流式 LOD |
| `GET /api/jobs/{job_id}/versions`<br>`POST .../versions` · `POST .../restore` | **版本管理**：查询、保存或回滚历史 3DGS 模型版本 |

---

## 快速开始

运行环境：**Ubuntu Linux（x86_64，22.04 / 24.04）** + NVIDIA GPU（推荐 CUDA 12.x、Python 3.10/3.11、Node.js 20）。*`v0.1` 暂不支持 Windows 与 macOS。*

### 1. 安装核心依赖与 CUDA 扩展

```bash
conda create -n atlas-engine python=3.10 -y && conda activate atlas-engine

# 安装与本机 CUDA 匹配的 PyTorch，再安装管线依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-reconstruction.txt

# 安装固定版本的 gsplat 与 fused-ssim（版本锁定见 upstream-pins.json）
git clone https://github.com/nerfstudio-project/gsplat.git vendor/gsplat
git -C vendor/gsplat checkout 512d366b67073d77ca099ede742683c165dfc23b
pip install --no-build-isolation -e vendor/gsplat

git clone https://github.com/rahul-goel/fused-ssim.git vendor/fused-ssim
git -C vendor/fused-ssim checkout a7c48d6
pip install --no-build-isolation -e vendor/fused-ssim

# 编译自定义 CUDA 算子（RaDe 深度、形状约束、选择性优化器）
bash scripts/build_3dgut_extensions.sh
```

### 2. 可选原生与上游组件

- **FAST-LIVO2（原始 ROS1 `.bag` SLAM 解析必需）**：`conda env create -f environment-ros.yml && bash scripts/build_fast_livo.sh`
- **LiDAR 先验相机 BA（推荐用于多相机刚体扫描仪）**：`bash scripts/build_lidar_prior_ba.sh`（GPU 加速见 [native/lidar_prior_ba/README.md](native/lidar_prior_ba/README.md)）
- **外部 LiDAR HBA（可选，GPLv2 上游，不随本仓库分发）**：配置 `SCANNER_HBA_ENABLED=true` 与 `SCANNER_HBA_BINARY=/path/to/lidar_hba`

### 3. 选择设备模板并启动工作台

```bash
# 按设备生成本地配置（写入 backend/.env，可选 mid360_pinhole / mid360_640x512 / avia_cbd / s20）
python scripts/configure_local.py --profile mid360_pinhole

# 安装前端依赖
cd frontend && npm ci && cd ..

# 启动后端（:8000）与前端（:5173），也可用 bash scripts/tmux_start.sh 一键后台启动
bash scripts/start_backend.sh
bash scripts/start_frontend.sh
```

### 4. 示例数据（Sample Data）

公开室外多传感器测试样例（`.bag`）与对应重建参考结果正在整理打包，将发布于 GitHub Releases，便于无采集设备的开发者直接体验完整管线；也欢迎在 Issues 中反馈你希望优先支持的硬件型号。

---

## 目录结构

```text
AtlasEngine/
├── backend/                # FastAPI 后端、任务队列、管线编排与单元测试
├── frontend/               # React 19 + Vite + Three.js + SuperSplat Viewer 工作台
├── scripts/                # 解析、稠密点云、BA、V4/V5/3DGUT 训练、CUDA 算子与网格导出
├── native/lidar_prior_ba/  # C++17 / CUDA LiDAR 先验相机 BA 求解器
├── config/                 # 多设备参考标定模板（Mid-360、Avia、SHARE S20 等）
├── patches/                # 可选上游组件兼容补丁
├── docs/                   # 技术报告、坐标系规范与架构图示
└── tests/                  # 管线核心单元测试
```

---

## 引用（Citation）

如果 AtlasEngine 对你的研究或工程项目有帮助，欢迎按以下格式引用：

```bibtex
@software{atlasengine2026,
  title  = {AtlasEngine: General-Purpose LiDAR-Visual 3D Reconstruction Engine and Web Workbench},
  author = {{Atlas Spatial Intelligence (ASI)}},
  year   = {2026},
  url    = {https://github.com/atlas-spatial-intelligence/AtlasEngine}
}
```

---

## 开源协议与安全

- 本仓库 ASI 原创代码采用 **MIT + No Capture License（`MITNC-1.1`）**，原文同步自 [the-shop/mitnc (`v1.1`)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)，详见 [LICENSE](LICENSE)。
- 所有第三方依赖与可选外部工具均严格遵循各自上游许可，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
- 贡献指南与安全部署说明请参见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)。
