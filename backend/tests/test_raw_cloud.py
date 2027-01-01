import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from app.api.jobs import router
from app.raw_cloud import export_raw_cloud_ply, resolve_raw_cloud


def write_pcd(path, count=100_003, rgb_kind="U"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(count, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    rows["x"] = np.arange(count) * 0.001
    rows["y"] = -2.5
    rows["z"] = 7.25
    rows["rgb"] = np.arange(count, dtype=np.uint32) * 137
    rows["x"][0] = np.nan  # No implicit removal of records.
    with path.open("wb") as stream:
        stream.write((f"VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F {rgb_kind}\n"
                      f"COUNT 1 1 1 1\nWIDTH {count}\nHEIGHT 1\nPOINTS {count}\nDATA binary\n").encode())
        stream.write(rows.tobytes())
    return rows


def read_ply(path):
    header, body = path.read_bytes().split(b"end_header\n", 1)
    vertices = np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                         ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    return header, vertices


class RawCloudTests(unittest.TestCase):
    def test_every_coordinate_and_color_survives_chunk_boundary_for_both_rgb_types(self):
        for kind in ("F", "U"):
            with self.subTest(rgb_kind=kind), tempfile.TemporaryDirectory() as temporary:
                source = Path(temporary)/"raw.pcd"
                original = write_pcd(source, rgb_kind=kind)
                before = source.read_bytes()
                ply = export_raw_cloud_ply(source)
                header, output = read_ply(ply)
                self.assertIn(b"format binary_little_endian 1.0", header)
                self.assertIn(b"element vertex 100003", header)
                self.assertEqual(len(output), len(original))
                for axis in ("x", "y", "z"):
                    self.assertEqual(output[axis].tobytes(), original[axis].tobytes())
                for color, shift in (("red", 16), ("green", 8), ("blue", 0)):
                    np.testing.assert_array_equal(output[color], (original["rgb"] >> shift) & 255)
                self.assertEqual(source.read_bytes(), before)
                self.assertEqual(export_raw_cloud_ply(source), ply)
                write_pcd(source, count=7)
                updated = export_raw_cloud_ply(source)
                self.assertNotEqual(updated, ply)
                self.assertEqual(len(read_ply(updated)[1]), 7)

    def test_truncated_source_does_not_publish_a_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/"raw.pcd"
            write_pcd(source, count=2)
            source.write_bytes(source.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "长度"):
                export_raw_cloud_ply(source)
            self.assertFalse(list(Path(temporary).rglob("*.ply")))

    def test_download_is_an_attachment_and_never_falls_back_to_sampled_cloud(self):
        app = FastAPI()
        app.include_router(router)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/"point_clouds/all_raw_points.pcd"
            write_pcd(source, count=7)
            with patch("app.api.jobs.load_meta", return_value=SimpleNamespace(name="扫描场景")), \
                 patch("app.api.jobs.job_dir", return_value=root), TestClient(app) as client:
                response = client.get("/api/jobs/job/raw_cloud.ply")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, export_raw_cloud_ply(source).read_bytes())
                disposition = response.headers["content-disposition"]
                self.assertEqual(unquote(disposition.split("''", 1)[1]), "扫描场景_raw_points.ply")
                source.unlink()
                sampled = root/"export/sparse/0/points3D.ply"
                sampled.parent.mkdir(parents=True)
                sampled.write_bytes(response.content)
                self.assertIsNone(resolve_raw_cloud(root))
                self.assertEqual(client.get("/api/jobs/job/raw_cloud.ply").status_code, 404)
            with patch("app.api.jobs.load_meta", return_value=None), TestClient(app) as client:
                self.assertEqual(client.get("/api/jobs/missing/raw_cloud.ply").status_code, 404)
