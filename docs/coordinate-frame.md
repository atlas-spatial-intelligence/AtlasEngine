# 默认输出坐标系

新解析任务默认启用 SCANNER_NORMALIZE_SCENE_COORDINATES=true：米制单位，重力反方向为 +Y，主地面拟合平面在水平原点处的高度为 0。保留局部坡度/地面漂移，不强行把整片场景压成平面。

执行顺序：SLAM → 相机精修/逐帧深度准备 → 坐标归一化 → 3DGS/3DGUT 训练。先变换训练数据，因此高斯中心、协方差朝向和球谐外观在同一世界系下训练，无需事后不完整地旋转 PLY。不改变尺度。

归一化同步变换：
- 全局 points3D PLY/TXT、点法线；
- COLMAP 相机与 LiDAR world-to-sensor 位姿，包括 LIO 备份和导航相机；
- body_trajectory 的位置和姿态、去畸变 scan 索引的 world-to-LiDAR 关联位姿。

LiDAR 局部坐标的 depths/*.ply、去畸变包本体、相机内参、传感器外参不变；物理相机投影和 Z 深度保持不变。point_clouds/ 是明确保留的原始 SLAM 审计归档，用户查看/下载的融合点云来自已对齐的 export/sparse/0/points3D.ply。

## 证据、留档与失败处理

使用 extract.log 的 FAST-LIVO2 IMU 初始化重力；若日志显示 SLAM 已完成重力对齐，不重复旋转。再用低于轨迹的实测地面点拟合平面，要求与重力垂直方向偏差不超过 3°且有足够支持点。缺少重力/轨迹、缺少可靠地面或不支持的二进制 COLMAP 模型时，任务明确失败，不把任意墙面当作地面。

export/info/coordinate_frame.json 保存正逆 4×4 变换、坐标约定、地面拟合和证据。原文件在 export/info/coordinate_normalization/original 留档，发生中断可从原文件恢复执行，重复执行不会重复变换。重新解析会把旧归一化记录移到 coordinate_history/，采用新的 SLAM 结果重新计算。

新模型在 model/coordinate_frame.json 保存坐标记录。历史已训练结果不会批量旋转；旧任务发起新的后台训练且尚未对齐时，会先重新解析，再按新默认训练。旧 checkpoint 不应与新坐标数据混用；3DGUT 的数据哈希检查会拒绝这种续训。

## Mesh

实测 LiDAR Poisson mesh 使用统一入口：

```bash
python scripts/export_lidar_mesh.py --job data/jobs/JOB_ID
```

该脚本要求任务已完成坐标归一化，输出 model/mesh/scene_mesh.ply、OBJ 和坐标记录。不要再使用旧任务目录内的一次性 export_mesh.py。坐标对齐与网格水密性/碰撞修复是不同工作，后者不会由坐标变换自动解决。
