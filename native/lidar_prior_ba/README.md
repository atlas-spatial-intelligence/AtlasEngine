# SHARE S20 的 LiDAR 先验相机 BA

COLMAP 负责特征提取、匹配和三角化。随后 `scripts/lidar_prior_ba.py` 优化相机位姿和路标点，LiDAR 地图保持固定。默认流程先做两轮重投影和位姿优化，再做三轮带平面约束的优化。CUDA 和 Ceres 共用位姿先验、过滤规则与质量检查。

## 在 Linux 上构建

在仓库根目录执行。需要 Ceres、Eigen、glog 和 C++17 编译器。启用 GPU 时还需要 nvcc 和能使用 CUDA 的 PyTorch，工作进程的 Python 环境须包含 NumPy、SciPy 和与前端兼容的 pycolmap。

```bash
export SCANNER_CERES_PREFIX=/path/to/colmap-env
export SCANNER_LIDAR_PRIOR_BA_GPU_PYTHON=/path/to/torch-env/bin/python
bash scripts/build_lidar_prior_ba.sh
bash scripts/build_lidar_prior_ba_gpu.sh
RUN_LIDAR_GPU_TESTS=1 "$SCANNER_LIDAR_PRIOR_BA_GPU_PYTHON" -m unittest discover -s tests -p 'test_lidar_prior_ba*.py'
```

GPU 构建脚本默认检测当前显卡架构，在用户缓存目录下保存两个动态库和工作进程的 Python 路径。跨用户部署时，可在构建和运行时设置同一个 `SCANNER_LIDAR_PRIOR_BA_GPU_DIR`。使用 `--gpu-index` 选择 `CUDA_VISIBLE_DEVICES` 中的逻辑设备，默认值为 0。

## 选择求解器

通过进程环境变量 `SCANNER_LIDAR_PRIOR_BA_BACKEND` 或命令行选项 `--ba-backend` 选择。命令行优先。

| 模式 | 行为 |
| --- | --- |
| `auto`（默认） | 优先使用 GPU。未安装、超出支持范围、显存不足、求解失败或质量检查未通过时，从原三角化结果重新执行 Ceres BA。需保留 CPU 求解器。 |
| `cpu` | 直接使用 Ceres。 |
| `gpu` | 强制 GPU，失败时退出并由脚本恢复原位姿，适合验证。 |

GPU 版本采用双精度稠密 Schur 求解，当前支持左右两路、固定内参的 PINHOLE 虚拟相机，最多 800 个原生曝光帧。每个鱼眼曝光拆出的多个虚拟视图只算一帧。GPU 子进程只写临时结果，主进程检查通过后再发布位姿。

在 `export/info/lidar_prior_ba.json` 中查看实际使用的 `ba_backend`、回退原因 `ba_fallback_reason`、阶段耗时 `ba_seconds` 和质量指标 `quality`。阶段耗时从三角化结束计至位姿和 COLMAP 模型准备完毕，不包括后续路标与深度缓存导出。GPU 迭代日志保存在本次工作目录的 `gpu-ba.log`。
