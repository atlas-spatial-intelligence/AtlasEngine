#!/usr/bin/env python3
"""Scanner adapter for upstream ROS1 FAST-LIVO2 and COLMAP/depth export.

Raw bags use FAST-LIVO2's COLMAP export. Processed bags must contain separate
camera and LiDAR odometry topics. ROS2 inputs are
converted with rosbags first. Sensor calibration comes from the selected YAML
profiles; it must match the recording device.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import time

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
import yaml

if __package__:
    from .navigation_image import navigation_crop
else:
    from navigation_image import navigation_crop

ROOT = Path(__file__).resolve().parents[1]


def ros_environment(workspace: Path, prefix: Path) -> dict[str, str]:
    base = prefix.parent.parent
    command = (
        f'source {shlex.quote(str(base / "etc/profile.d/conda.sh"))} && '
        f'conda activate {shlex.quote(str(prefix))} && '
        f'source {shlex.quote(str(workspace / "devel/setup.bash"))} && env -0'
    )
    result = subprocess.run(['bash', '-c', command], check=True, stdout=subprocess.PIPE)
    return dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item)


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)


def normalize_export(export: Path) -> None:
    """Use JPEG names consistently with Scanner's COLMAP export configuration."""
    images = export / 'images'
    sparse = export / 'sparse/0'
    replacements = {}
    for image in sorted(images.rglob('*.png')):
        rgb = cv2.imread(str(image))
        if rgb is None:
            raise ValueError(f'Cannot decode image: {image}')
        target = image.with_suffix('.jpg')
        if not cv2.imwrite(str(target), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'Cannot write image: {target}')
        replacements[image.relative_to(images).as_posix()] = target.relative_to(images).as_posix()
        image.unlink()
    poses = sparse / 'images.txt'
    lines = []
    pose_line = True
    for line in poses.read_text().splitlines():
        if line.startswith('#'):
            lines.append(line)
            continue
        if pose_line and line.strip():
            fields = line.split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError(f'Invalid COLMAP image pose: {line}')
            fields[9] = replacements.get(fields[9], fields[9])
            line = ' '.join(fields)
        lines.append(line)
        pose_line = not pose_line
    poses.write_text('\n'.join(lines) + '\n')
    ply = sparse / 'points3D.ply'
    if not ply.exists():
        points = np.loadtxt(sparse / 'points3D.txt', comments='#', ndmin=2)
        if points.shape[0] == 0 or points.shape[1] < 7:
            raise ValueError('FAST-LIVO2 exported no colored map points')
        with ply.open('w') as output:
            output.write('ply\nformat ascii 1.0\nelement vertex ' + str(len(points)) + '\n')
            output.write('property float x\nproperty float y\nproperty float z\n')
            output.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
            np.savetxt(output, points[:, 1:7], fmt=['%.6f'] * 3 + ['%d'] * 3)


def run_raw(bag: Path, export: Path, camera: Path, lidar: Path,
            env: dict[str, str], fast_root: Path, duration: float,
            compressed_only: bool, playback_rate: float = 1.0,
            max_image_rate: float = 0.0, crop: tuple[int, ...] | None = None) -> None:
    # Keep each extraction on its own ROS master, separate from other projects.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = {**env, 'ROS_MASTER_URI': f'http://127.0.0.1:{port}', 'ROS_HOSTNAME': '127.0.0.1'}
    processes = []
    try:
        processes.append(subprocess.Popen(['roscore', '-p', str(port)], env=env))
        import xmlrpc.client
        master = xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(100):
            try:
                if master.getPid('/scanner')[0] == 1:
                    break
            except OSError:
                pass
            time.sleep(.1)
        else:
            raise RuntimeError('ROS master did not start')
        for command in [
            ['rosparam', 'set', '/use_sim_time', 'true'],
            ['rosparam', 'load', str(lidar)],
            ['rosparam', 'load', str(camera), '/laserMapping'],
            ['rosparam', 'set', '/pcd_save/pcd_save_en', 'true'],
            ['rosparam', 'set', '/pcd_save/colmap_output_en', 'true'],
            ['rosparam', 'set', '/pcd_save/scanner_scan_dir', str((export / 'info/deskewed_scans').resolve())],
        ]:
            subprocess.run(command, check=True, env=env)
        processes.append(subprocess.Popen(
            ['rosrun', 'fast_livo', 'fastlivo_mapping', '__name:=laserMapping'], env=env))
        profile = yaml.safe_load(lidar.read_text())
        topic = profile['common']['img_topic']
        if compressed_only:
            processes.append(subprocess.Popen([
                str(Path(env['CONDA_PREFIX']) / 'bin/python'),
                str(ROOT / 'scripts/republish_compressed_image.py'), topic,
                str(max_image_rate), *map(str, crop or ())], env=env))
        time.sleep(3)
        if processes[1].poll() is not None:
            raise RuntimeError('FAST-LIVO2 exited before playback')
        if compressed_only and processes[-1].poll() is not None:
            raise RuntimeError('Compressed image decoder exited before playback')
        subprocess.run(['rosbag', 'play', '--clock', '--delay=2', '--rate', str(playback_rate), str(bag)],
                       check=True, env=env, timeout=max(120, duration / playback_rate * 3 + 60))
        time.sleep(3)
        if processes[1].poll() is not None:
            raise RuntimeError('FAST-LIVO2 failed during playback')
        stop(processes[1])  # Flush the global map before copying its export.
        source = fast_root / 'Log/Colmap'
        if not (source / 'sparse/0/images.txt').is_file() or not list((source / 'images').glob('*.png')):
            raise RuntimeError('FAST-LIVO2 produced no images; check topics and calibration')
        shutil.copytree(source, export, dirs_exist_ok=True)
        trajectory = fast_root / 'Log/pcd/lidar_poses.txt'
        if trajectory.is_file():
            (export / 'info').mkdir(exist_ok=True)
            shutil.copy2(trajectory, export / 'info/body_trajectory.txt')
    finally:
        for process in reversed(processes):
            stop(process)



def publish_candidate(candidate: Path, destination: Path, normalization_log: Path | None = None) -> None:
    """Finish the world transform before making a generated export visible."""
    if normalization_log is not None:
        try:
            from .normalize_scene_coordinates import normalize
        except ImportError:
            from normalize_scene_coordinates import normalize
        print(json.dumps(normalize(candidate, normalization_log), indent=2))
    try:
        from .hba_refinement import publish_export
    except ImportError:
        from hba_refinement import publish_export
    destination.mkdir(parents=True, exist_ok=True)
    publish_export(candidate, destination)
    candidate.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--alternate-camera-config', required=True, type=Path)
    parser.add_argument('--alternate-lidar-config', required=True, type=Path)
    parser.add_argument('--additional-profile', action='append', default=[], type=Path)
    parser.add_argument('--fisheye-profile', type=Path)
    parser.add_argument('--hba-binary', type=Path)
    parser.add_argument('--normalize-coordinate-log', type=Path,
                        help='Normalize using gravity in this FAST-LIVO log before publishing')
    parser.add_argument('--no-hba', action='store_true',
                        help='Explicitly export the unrefined LIO baseline (S20 defaults to LiDAR HBA)')
    parser.add_argument('--playback-rate', type=float, default=1.0)
    parser.add_argument('--max-image-rate', type=float, default=0.0)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--image-bag', type=Path)
    parser.add_argument('--ros2-bag', type=Path)
    parser.add_argument('--skip-bag-convert', action='store_true')
    parser.add_argument('--filter-size-pcd', type=float, default=.05)
    parser.add_argument('--points-source', choices=['downsampled', 'raw', 'colmap', 'auto'], default='downsampled')
    parser.add_argument('--ply-voxel', type=float, default=.03)
    args = parser.parse_args()
    if args.playback_rate <= 0 or args.max_image_rate < 0:
        parser.error('playback rate must be positive and max image rate nonnegative')
    if args.fisheye_profile:
        fisheye = yaml.safe_load(args.fisheye_profile.read_text())
        args.playback_rate = float(fisheye.get('navigation_playback_rate', args.playback_rate))
        args.max_image_rate = float(fisheye.get('navigation_max_image_rate', args.max_image_rate))
    if args.points_source == 'raw':
        parser.error('This upstream adapter exports the COLMAP downsampled map; raw points are not supported')
    if args.calibration:
        calibration = yaml.safe_load(args.calibration.read_text())
        if not isinstance(calibration, dict) or 'extrin_calib' not in calibration:
            parser.error('--calibration must be a FAST-LIVO2 LiDAR YAML containing extrin_calib')
    camera_path = args.alternate_camera_config
    lidar_path = args.alternate_lidar_config
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    work = destination / '_upstream_fast_livo'
    work.mkdir(exist_ok=True)
    export = work / f'result-{time.time_ns()}'
    export.mkdir()
    bag = args.bag.resolve()
    if bag.is_dir():
        converted = work / f'converted-{time.time_ns()}.bag'
        subprocess.run(['rosbags-convert', '--src', str(bag), '--dst', str(converted)], check=True)
        bag = converted
    with AnyReader([bag]) as reader:
        topics = {c.topic for c in reader.connections}
        duration = reader.duration / 1e9
        image_connections = [c for c in reader.connections if c.msgtype in (
            'sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage')]
        if not image_connections:
            raise ValueError('Bag has no sensor_msgs/Image or CompressedImage')
        # Choose a profile using the dimensions of its configured image topic.
        profiles = [(camera_path, lidar_path)] + [
            (p / 'camera.yaml', p / 'lidar.yaml') for p in args.additional_profile]
        matched = False
        for candidate_camera, candidate_lidar in profiles:
            if not candidate_camera.is_file() or not candidate_lidar.is_file():
                continue
            camera = yaml.safe_load(candidate_camera.read_text())
            lidar = yaml.safe_load(candidate_lidar.read_text())
            topic = lidar['common']['img_topic']
            choices = [c for c in image_connections if c.topic in (topic, topic + '/compressed', '/origin_img', '/origin_img/compressed')]
            first = next(reader.messages(connections=choices), None) if choices else None
            if first is None:
                continue
            conn, _, raw = first
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.msgtype.endswith('/CompressedImage'):
                image = cv2.imdecode(np.asarray(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                height, width = image.shape[:2]
            else:
                height, width = msg.height, msg.width
            try:
                crop = navigation_crop(camera, width, height, topic not in topics
                                       and conn.topic == topic + '/compressed'
                                       and conn.msgtype.endswith('/CompressedImage'))
            except ValueError:
                continue
            if crop:
                width, height = crop[2:]
            camera_path, lidar_path = candidate_camera, candidate_lidar
            scale = width / camera['cam_width']
            matched = True
            break
        if not matched:
            raise ValueError('No calibration profile matches the image topic and dimensions; configure the camera and LiDAR YAML files')
    ros_prefix = Path(os.environ.get('SCANNER_ROS_PREFIX', Path.home() / 'miniconda3/envs/scanner-ros'))
    workspace = Path(os.environ.get('SCANNER_FAST_LIVO_WORKSPACE', ROOT / 'data/fast_livo_ws'))
    fast_root = workspace / 'src/FAST-LIVO2'
    env = ros_environment(workspace, ros_prefix)
    if args.calibration:
        lidar = yaml.safe_load(lidar_path.read_text())
        lidar['extrin_calib'] = calibration['extrin_calib']
        calibrated_lidar = work / 'calibrated-lidar.yaml'
        calibrated_lidar.write_text(yaml.safe_dump(lidar))
        lidar_path = calibrated_lidar
    processed = '/cloud_registered_body' in topics
    if processed and args.fisheye_profile:
        raise ValueError('Fisheye rig export requires a raw S20 bag and timestamped body trajectory')
    if processed:
        raise ValueError(
            'Pre-processed FAST-LIVO2 bags are not supported directly; pass the raw ROS1 sensor bag instead'
        )
    else:
        lidar = yaml.safe_load(lidar_path.read_text())
        if not {lidar['common']['lid_topic'], lidar['common']['imu_topic']} <= topics:
            raise ValueError('Raw bag does not contain the configured LiDAR and IMU topics')
        lidar.setdefault('pcd_save', {})['filter_size_pcd'] = args.filter_size_pcd
        local_lidar = work / 'lidar.yaml'
        local_lidar.write_text(yaml.safe_dump(lidar))
        run_raw(bag, export, camera_path, local_lidar, env, fast_root, duration,
                lidar['common']['img_topic'] not in topics,
                playback_rate=args.playback_rate, max_image_rate=args.max_image_rate, crop=crop)
    normalize_export(export)
    lidar = yaml.safe_load(lidar_path.read_text())
    extrinsic = lidar['extrin_calib']
    t_c_l = np.eye(4)
    t_c_l[:3, :3] = np.array(extrinsic['Rcl']).reshape(3, 3)
    t_c_l[:3, 3] = extrinsic['Pcl']
    info = export / 'info'
    info.mkdir(exist_ok=True)
    with (info / 'extrinsics.txt').open('w') as f:
        f.write('lidar_leftcamera:\n')
        np.savetxt(f, np.linalg.inv(t_c_l), fmt='%.12f')
    (info / 'extraction.json').write_text(json.dumps({
        'adapter': 'upstream-ros1', 'processed_bag': processed,
        'camera_profile': str(camera_path), 'lidar_profile': str(lidar_path),
        'depth_source': 'recorded' if processed else 'global_map_slices',
    }, indent=2))
    if args.fisheye_profile:
        try:
            from .export_s20_fisheye import export_fisheye
        except ImportError:
            from export_s20_fisheye import export_fisheye
        print(json.dumps(export_fisheye(bag, export, args.fisheye_profile.resolve()), indent=2))
        try:
            from .export_scan_depths import export_scan_depths, SOURCE
        except ImportError:
            from export_scan_depths import export_scan_depths, SOURCE
        profile = yaml.safe_load(args.fisheye_profile.read_text())
        if profile.get('depth_source', 'real_scans') != 'real_scans':
            raise ValueError('Fisheye export requires depth_source: real_scans')
        try:
            from .colorize_fisheye_cloud import colorize_fisheye_cloud
            from .hba_refinement import refine_hba
        except ImportError:
            from colorize_fisheye_cloud import colorize_fisheye_cloud
            from hba_refinement import refine_hba

        def finish_fisheye(candidate):
            report = export_scan_depths(
                candidate, max_time_residual=profile.get('max_scan_time_residual_sec', .11),
                max_scan_duration=profile.get('max_scan_duration_sec', .3),
                min_points=profile.get('min_depth_points', 1000))
            metadata = json.loads((candidate / 'info/extraction.json').read_text())
            metadata['depth_source'] = SOURCE
            print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2))
            color_report = colorize_fisheye_cloud(bag, candidate, args.fisheye_profile.resolve())
            # Record final paths, never paths into the temporary candidate.
            for key in ('source', 'output', 'backup'):
                if color_report.get(key):
                    color_report[key] = str(destination / Path(color_report[key]).relative_to(candidate))
            (candidate / 'info/fisheye_colorization.json').write_text(json.dumps(color_report, indent=2))
            metadata['color_source'] = 'timestamped_native_left_right_fisheye'
            metadata['fisheye_color_coverage'] = color_report['coverage']
            metadata['hba_refinement'] = (candidate / 'info/hba_refinement.json').is_file()
            (candidate / 'info/extraction.json').write_text(json.dumps(metadata, indent=2))
            print(json.dumps({k: v for k, v in color_report.items() if k != 'observations'}, indent=2))

        hba = profile.get('hba', {})
        hba = {'enabled': hba} if isinstance(hba, bool) else dict(hba)
        enabled = hba.pop('enabled', True) and not args.no_hba
        if enabled:
            hba.setdefault('max_pose_gap_sec', profile.get('max_pose_gap_sec', .3))
            hba.setdefault('max_scan_duration_sec', profile.get('max_scan_duration_sec', .3))
            hba.setdefault('fusion_voxel_m', args.ply_voxel)
            binary = args.hba_binary or os.environ.get('SCANNER_HBA_BINARY')
            refine_hba(export, binary=Path(binary) if binary else None,
                       options=hba, finalize=finish_fisheye)
        else:
            finish_fisheye(export)
    # Publish only a successful export, replacing earlier generated files so a
    # retry with fewer matched frames cannot retain obsolete images/depths.
    publish_candidate(export, destination, args.normalize_coordinate_log)


if __name__ == '__main__':
    main()
