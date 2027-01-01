"""Evidence-based input gates, distinct from an accuracy/ground-truth certificate."""
import json
from pathlib import Path
import numpy as np


def check_export(root: Path, require_preflight: bool = False):
    export=root/'export';info=export/'info';checks={};warnings=[]
    try:
        frame=json.loads((info/'coordinate_frame.json').read_text())
        if frame.get('schema')!='scanner_world_y_up_v1' or frame.get('status')!='complete':
            raise ValueError('坐标归一化未完成')
        checks['coordinates']='Y up, meters, dominant floor zero'
        preflight=root/'sensor_preflight.json'
        if not preflight.is_file():preflight=info/'sensor_preflight.json'
        if require_preflight and not preflight.is_file():raise ValueError('缺少传感器/标定预检报告')
        if preflight.is_file():
            sensors=json.loads(preflight.read_text())
            if not sensors.get('passed'):raise ValueError('传感器/标定预检未通过')
            checks['sensors']=sensors['checks']
        cameras={}
        for row in (export/'sparse/0/cameras.txt').read_text().splitlines():
            if not row.strip() or row.startswith('#'):continue
            f=row.split();params=np.asarray(f[2:],float)
            if not np.isfinite(params).all() or min(params[:4])<=0:raise ValueError('相机内参非法')
            cameras[f[0]]=f
        count=0;observation=False
        for row in (export/'sparse/0/images.txt').read_text().splitlines():
            if row.startswith('#'):continue
            if observation:observation=False;continue
            if not row.strip():continue
            f=row.split();pose=np.asarray(f[1:8],float)
            if len(f)<10 or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[:4])-1)>.01:
                raise ValueError('相机位姿无效')
            if f[8] not in cameras or not (export/'images'/f[9]).is_file():raise ValueError('图像/标定/位姿对应不完整')
            count+=1;observation=True
        if count<10:raise ValueError('有效训练图像少于 10 张')
        checks['images_with_pose']=count
        trajectory=np.atleast_2d(np.loadtxt(info/'body_trajectory.txt'))
        dt=np.diff(trajectory[:,0]);distance=np.linalg.norm(np.diff(trajectory[:,1:4],axis=0),axis=1)
        if len(dt)<2 or not np.isfinite(trajectory).all() or np.any(dt<=0):raise ValueError('SLAM 轨迹非有限或时间戳不递增')
        speed=distance/dt
        if np.max(speed)>10:raise ValueError(f'SLAM 轨迹突跳，最大速度 {np.max(speed):.2f} m/s')
        checks['max_body_speed_m_s']=float(np.max(speed))
        depth_path=info/'depth_source.json'
        if not depth_path.is_file():raise ValueError('缺少实测深度来源/同步报告')
        depth=json.loads(depth_path.read_text())
        if depth.get('source')!='fast_livo_imu_deskewed_packets':raise ValueError('自动重建要求 IMU 去畸变的实测 LiDAR')
        residual=depth.get('time_residual_sec',{}).get('max')
        if residual is None or not np.isfinite(residual) or residual>.11:raise ValueError('图像/LiDAR 最大时间匹配残差超过 110 ms 或未记录')
        checks['max_image_scan_residual_sec']=residual
        if depth.get('images',0)<count*.98:raise ValueError('实测深度覆盖不足 98%')
        rig=info/'camera_rig.json'
        if rig.is_file():
            d=json.loads(rig.read_text())
            for values in d['counts'].values():
                if values['accepted']/max(1,values['input'])<.98:raise ValueError('相机时间戳的 SLAM 位姿覆盖不足 98%')
            checks['calibration']=d['calibration']
        quality=info/'camera_lidar_pose_quality.json'
        if quality.is_file() and not json.loads(quality.read_text()).get('passed'):raise ValueError('相机/LiDAR 位姿质量检查失败')
        warnings.append('时间戳覆盖/匹配检查通过不代表 IMU 动态同步精度或位姿真值精度已认证。')
        report={'passed':True,'checks':checks,'warnings':warnings}
    except Exception as exc:
        report={'passed':False,'checks':checks,'warnings':warnings,'error':str(exc)}
    info.mkdir(exist_ok=True,parents=True)
    (info/'input_quality.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if not report['passed']:raise ValueError('输入质量检查失败：'+report['error'])
    return report
