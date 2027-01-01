#!/usr/bin/env python3
"""Write a portable local configuration without changing device calibration."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--profile',
        choices=('mid360_pinhole', 'mid360_640x512', 'avia_cbd', 's20'),
        default='mid360_pinhole',
    )
    parser.add_argument(
        '--train-mode',
        choices=('v5_instant_11ep_c7', 'v4_hybrid_mcmc_sad5mm', '3dgut_default', '3dgut_mcmc'),
        default='v5_instant_11ep_c7',
    )
    parser.add_argument(
        '--glass-zones',
        type=Path,
        default=None,
        help='Optional glass-zones.json for V4/V5 glass/specular exemption',
    )
    parser.add_argument('--colmap', default=shutil.which('colmap'))
    parser.add_argument(
        '--hba-binary',
        type=Path,
        default=None,
        help='Optional external pure-CPU LiDAR HBA binary (GPLv2 upstream; disabled if omitted)',
    )
    parser.add_argument(
        '--lidar-prior-ba-binary',
        type=Path,
        default=Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
        / 'atlasengine/lidar-prior-ba-build/lidar_prior_ba',
    )
    parser.add_argument(
        '--lidar-prior-ba-python',
        type=Path,
        default=None,
        help='Python with CUDA pycolmap for the S20 camera BA (default: this Python)',
    )
    parser.add_argument('--ros-prefix', type=Path, default=Path(sys.prefix).parent / 'scanner-ros')
    parser.add_argument('--output', type=Path, default=root / 'backend/.env')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f'{args.output} already exists; inspect it before using --overwrite')
    profile = root / 'config' / f'fast_livo_{args.profile}'
    values = dict(
        SCANNER_DATA_ROOT=root / 'data',
        SCANNER_TRAIN_MODE=args.train_mode,
        SCANNER_EXTRACT_PYTHON=sys.executable,
        SCANNER_GUT_PYTHON=sys.executable,
        SCANNER_ROS_PREFIX=args.ros_prefix.resolve(),
        SCANNER_FAST_LIVO_WORKSPACE=root / 'data/fast_livo_ws',
        SCANNER_FAST_LIVO_PCD_DIR=root / 'vendor/FAST-LIVO2/Log/pcd',
        SCANNER_DEFAULT_CALIB=profile / 'lidar.yaml',
        SCANNER_FAST_LIVO_PINHOLE_CAMERA_CONFIG=profile / 'camera.yaml',
        SCANNER_FAST_LIVO_PINHOLE_LIDAR_CONFIG=profile / 'lidar.yaml',
        SCANNER_GUT_STEPS=60000,
        SCANNER_GUT_SCALE=1.0,
        SCANNER_GUT_DEPTH_WEIGHT=0.3,
        SCANNER_GUT_DEPTH_WEIGHT_FINAL=0.03,
        SCANNER_NORMALIZE_SCENE_COORDINATES='true',
        SCANNER_MESH_ENABLED='true',
        SCANNER_COLMAP_POSE_REFINE_ENABLED='true' if args.colmap else 'false',
    )
    if args.glass_zones is not None:
        values['SCANNER_GLASS_ZONES_PATH'] = args.glass_zones.resolve()
    if args.profile == 's20':
        values['SCANNER_S20_FISHEYE_PROFILE'] = profile / 'fisheye.yaml'
        values['SCANNER_HBA_ENABLED'] = 'true' if args.hba_binary else 'false'
        if args.hba_binary:
            values['SCANNER_HBA_BINARY'] = args.hba_binary.resolve()
        values['SCANNER_LIDAR_PRIOR_BA_BINARY'] = args.lidar_prior_ba_binary.resolve()
        if args.lidar_prior_ba_python:
            values['SCANNER_LIDAR_PRIOR_BA_PYTHON'] = args.lidar_prior_ba_python
    if args.colmap:
        binary = shutil.which(args.colmap) or args.colmap
        values['SCANNER_COLMAP_BIN'] = Path(binary).resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        '# Local machine settings; excluded from Git.\n'
        + ''.join(f'{k}={json.dumps(str(v))}\n' for k, v in values.items())
    )
    print(f'Wrote {args.output}; selected calibration: {profile}')
    print('The bundled calibrations describe specific devices; verify compatibility before processing a new capture.')


if __name__ == '__main__':
    main()
