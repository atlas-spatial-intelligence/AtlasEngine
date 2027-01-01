"""Validate sensor/calibration compatibility before expensive SLAM execution."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np,yaml
from rosbags.highlevel import AnyReader
from export_s20_fisheye import load_calibration
from navigation_image import navigation_crop


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bag',type=Path,required=True);ap.add_argument('--camera',type=Path,required=True)
    ap.add_argument('--lidar',type=Path,required=True);ap.add_argument('--fisheye',type=Path);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();checks={};report={'passed':False,'checks':checks,'warnings':['标定适配与时间覆盖检查不等于运动同步精度认证。']}
    try:
        camera=yaml.safe_load(args.camera.read_text());lidar=yaml.safe_load(args.lidar.read_text())
        paths=[args.camera,args.lidar];topic_names={k:lidar['common'][k] for k in ('img_topic','lid_topic','imu_topic')}
        R=np.asarray(lidar['extrin_calib']['Rcl']).reshape(3,3)
        if not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=.02) or np.linalg.det(R)<.98:raise ValueError('LiDAR/相机外参旋转无效')
        if args.fisheye:
            profile=yaml.safe_load(args.fisheye.read_text());paths.append(args.fisheye)
            rigpath=Path(profile['calibration']);rigpath=rigpath if rigpath.is_absolute() else args.fisheye.parent/rigpath
            rig=load_calibration(rigpath);paths.append(rigpath)
            calibrated_shift=float(rig['IMU_time_offset'])
            applied_offset=float(lidar.get('time_offset',{}).get('imu_time_offset',0))
            if not np.isclose(-applied_offset,calibrated_shift,atol=1e-7):
                raise ValueError('IMU 时间偏移符号/量值与标定不符：FAST-LIVO 执行 raw - offset')
            checks['imu_time_correction']={'operation':'raw - configured_offset',
                'configured_offset_sec':applied_offset,'effective_shift_sec':-applied_offset,
                'calibrated_shift_sec':calibrated_shift}
            topic_names.update({f'fisheye_{k}':v for k,v in profile['topics'].items()})
            bundled=list(args.bag.parent.glob('info/calibration.yaml'))
            original=args.fisheye.parent/'calibration.yaml'
            if bundled and (not original.is_file() or load_calibration(bundled[0])!=load_calibration(original)):
                raise ValueError('上传数据的标定与当前设备 profile 不一致，请配置该设备标定后重试；不会套用其他设备外参')
            checks['bundled_calibration_matches']=bool(bundled)
        checks['calibration_files']=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
        with AnyReader([args.bag]) as reader:
            by_topic={c.topic:c for c in reader.connections};duration=reader.duration/1e9
            missing=[v for v in topic_names.values() if v not in by_topic and v+'/compressed' not in by_topic]
            if missing:raise ValueError('缺少当前标定对应的传感器 topic：'+', '.join(missing))
            checks['duration_sec']=duration
            checks['sensor_rates_hz']={k:by_topic.get(v,by_topic.get(v+'/compressed')).msgcount/max(duration,.001) for k,v in topic_names.items()}
            if checks['sensor_rates_hz']['imu_topic']<50 or checks['sensor_rates_hz']['lid_topic']<1:raise ValueError('IMU/LiDAR 频率异常或数据过短')
            c=by_topic.get(topic_names['img_topic'],by_topic.get(topic_names['img_topic']+'/compressed'))
            first=next(reader.messages(connections=[c]),None)
            if first is None:raise ValueError('导航图像为空')
            msg=reader.deserialize(first[2],c.msgtype)
            if c.msgtype.endswith('/CompressedImage'):
                image=cv2.imdecode(np.asarray(msg.data,dtype=np.uint8),cv2.IMREAD_COLOR)
                if image is None:raise ValueError('导航图像解码失败')
                h,w=image.shape[:2]
            else:h,w=msg.height,msg.width
            crop = navigation_crop(camera, w, h, c.topic == topic_names['img_topic'] + '/compressed'
                                   and c.msgtype.endswith('/CompressedImage'))
            if crop:
                checks['navigation_crop_xywh'] = crop
            checks['navigation_resolution']=[w,h]
        report['passed']=True
    except Exception as exc:report['error']=str(exc)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if not report['passed']:raise ValueError(report['error'])

if __name__=='__main__':main()
