#!/usr/bin/env python3
"""Estimate the image-to-LiDAR timestamp offset in a ROS bag.

The value returned as ``offset`` is the value FAST-LIVO2 should add to the
image header timestamp: ``image_stamp + offset ~= lidar_stamp``.  ROS1 bags
are handled using the message header.  For bags where a custom LiDAR message
cannot be deserialized, the first ROS1 serialized Header fields are decoded
directly (Livox CustomMsg starts with std_msgs/Header).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader as Reader1


def _header_stamp_ros1(raw: bytes) -> float:
    # std_msgs/Header in ROS1: seq:uint32, stamp.sec:uint32,
    # stamp.nsec:uint32, frame_id:string.  Livox CustomMsg embeds Header
    # as its first field, so this also works for the custom message.
    if len(raw) < 12:
        raise ValueError("ROS1 message is shorter than std_msgs/Header")
    _seq, sec, nsec = struct.unpack_from("<III", raw, 0)
    return float(sec) + float(nsec) * 1e-9


def _image_header_stamp_ros1(raw: bytes, msgtype: str) -> float:
    # sensor_msgs/Image and CompressedImage both begin with Header.
    del msgtype
    return _header_stamp_ros1(raw)


def _nearest_differences(
    images: np.ndarray,
    lidar_headers: np.ndarray,
    lidar_targets: np.ndarray,
) -> np.ndarray:
    if images.size == 0 or lidar_headers.size == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(lidar_headers)
    headers = lidar_headers[order]
    targets = lidar_targets[order]
    indices = np.searchsorted(headers, images)
    differences: list[float] = []
    for image_stamp, index in zip(images, indices, strict=True):
        candidates = [
            (headers[j] - image_stamp, targets[j] - image_stamp)
            for j in (int(index) - 1, int(index))
            if 0 <= j < headers.size
        ]
        if candidates:
            differences.append(min(candidates, key=lambda pair: abs(pair[0]))[1])
    return np.asarray(differences, dtype=np.float64)


def estimate_ros1(bag: Path, image_topic: str, lidar_topic: str) -> dict[str, object]:
    images: list[float] = []
    lidar_headers: list[float] = []
    lidar_ends: list[float] = []
    with Reader1(bag) as reader:
        for connection, _bag_stamp, raw in reader.messages():
            if connection.topic == image_topic:
                try:
                    images.append(_image_header_stamp_ros1(raw, connection.msgtype))
                except ValueError:
                    continue
            elif connection.topic == lidar_topic:
                try:
                    header = _header_stamp_ros1(raw)
                    # Livox CustomMsg layout after Header:
                    # uint64 timebase, uint32 point_num, uint8 lidar_id,
                    # uint8[3] rsvd, then CustomPoint records.  The first
                    # uint32 in each point is offset_time in nanoseconds.
                    frame_id_len = struct.unpack_from("<I", raw, 12)[0]
                    point_num_pos = 16 + frame_id_len + 8
                    point_num = struct.unpack_from("<I", raw, point_num_pos)[0]
                    # CustomPoint[] is a ROS variable-length array and has
                    # its own uint32 sequence length after lidar_id/rsvd.
                    # In valid bags it equals point_num.
                    sequence_length_pos = point_num_pos + 8
                    sequence_length = struct.unpack_from("<I", raw, sequence_length_pos)[0]
                    point_num = min(point_num, sequence_length)
                    point_pos = sequence_length_pos + 4
                    last_offset_ns = 0
                    for _ in range(point_num):
                        if point_pos + 19 > len(raw):
                            break
                        last_offset_ns = struct.unpack_from("<I", raw, point_pos)[0]
                        point_pos += 19
                    lidar_headers.append(header)
                    lidar_ends.append(header + last_offset_ns * 1e-9)
                except ValueError:
                    continue
                except (IndexError, struct.error):
                    continue

    image_array = np.asarray(images, dtype=np.float64)
    lidar_header_array = np.asarray(lidar_headers, dtype=np.float64)
    lidar_end_array = np.asarray(lidar_ends, dtype=np.float64)
    differences = _nearest_differences(image_array, lidar_header_array, lidar_end_array)
    if differences.size == 0:
        raise RuntimeError(
            f"无法从 ROS1 bag 估计 offset: image={len(images)}, lidar={len(lidar_headers)}"
        )

    # Exclude grossly unmatched frames (e.g. a dropped/duplicated first
    # image) before taking the robust median.  The normal Livox/image period
    # is around 0.1 s, so 0.5 s is deliberately conservative.
    inlier = differences[np.abs(differences) <= 0.5]
    if inlier.size == 0:
        inlier = differences
    median = float(np.median(inlier))
    residual = inlier - median
    return {
        "offset": round(median, 9),
        "image_count": int(image_array.size),
        "lidar_count": int(lidar_header_array.size),
        "matched_count": int(inlier.size),
        "header_offset": round(
            float(np.median(_nearest_differences(image_array, lidar_header_array, lidar_header_array))),
            9,
        ),
        "median_scan_duration": round(
            float(np.median(lidar_end_array - lidar_header_array)),
            9,
        ),
        "median_abs_residual": float(np.median(np.abs(residual))),
        "p95_abs_residual": float(np.percentile(np.abs(residual), 95)),
        "max_abs_residual": float(np.max(np.abs(residual))),
        "image_topic": image_topic,
        "lidar_topic": lidar_topic,
        "method": "ROS1 serialized Header + Livox last point offset",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--image-topic", default="/left_camera/image")
    parser.add_argument("--lidar-topic", default="/livox/lidar")
    args = parser.parse_args()
    result = estimate_ros1(args.bag, args.image_topic, args.lidar_topic)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
