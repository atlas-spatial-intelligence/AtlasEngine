# SHARE SLAM S20 Calibration Profile

This directory holds the default calibration profile for the **SHARE SLAM S20** handheld scanner (navigation middle camera + LiDAR + left/right high-resolution dual fisheye cameras).

## Files

- `camera.yaml`: Navigation middle camera intrinsics (640x480 Pinhole, center-cropped from larger JPEG frames when recorded).
- `lidar.yaml`: FAST-LIVO2 LiDAR/IMU/navigation-camera extrinsics and timing parameters.
- `calibration.yaml`: Factory dual-fisheye + LiDAR calibration parameters.
- `calibration.rig-refined.yaml`: Stereo-refined dual-fisheye rig calibration (referenced by `fisheye.yaml`).
- `fisheye.yaml`: Virtual pinhole view projection profile (5 views per fisheye exposure at 2048x1536, HFOV 90 deg), real deskewed scan depth export settings, and optional external LiDAR HBA settings.

## Usage

Generate `backend/.env` with this profile:

```bash
python scripts/configure_local.py --profile s20
```

> **Note:** Verify that your device's factory calibration matches before reconstructing a new scanner unit, and update `calibration.yaml` / `lidar.yaml` as needed.
