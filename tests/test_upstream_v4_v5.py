"""Unit tests for the V4/V5 upstream preprocessing scripts (zero external dataset dependencies)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from plyfile import PlyData, PlyElement

import apply_glass_zones
import build_dense_cloud
import build_lidar_planes_v2
import clean_ba_landmarks
import detect_glass_zones
import export_ba_landmarks
import prepare_v4_v5_caches


def _write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    if rgb is None:
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    rec = np.zeros(
        len(xyz),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    rec["x"], rec["y"], rec["z"] = xyz.astype(np.float32).T
    rec["red"], rec["green"], rec["blue"] = rgb.astype(np.uint8).T
    PlyData([PlyElement.describe(rec, "vertex")], text=False).write(str(path))


def test_build_lidar_planes_v2_optional_glass_zones(tmp_path):
    assert build_lidar_planes_v2.load_all_zones(None) == []
    assert build_lidar_planes_v2.load_all_zones(tmp_path / "missing.json") == []
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"zones": []}))
    assert build_lidar_planes_v2.load_all_zones(empty) == []


def test_build_lidar_planes_v2_empty_and_zero_plane_scenes(tmp_path):
    """Empty surface grids and tiny scenes (<min_voxels) must emit valid empty 3D/2D artifacts without IndexError."""
    cloud_path = tmp_path / "cloud.ply"
    pts = np.array([[0.0, 0.5, 2.0], [0.04, 0.5, 2.0], [0.08, 0.5, 2.0], [0.12, 0.5, 2.0]], dtype=np.float32)
    _write_ply(cloud_path, pts)

    # Case 1: completely empty surface grid with non-empty cloud
    sg_empty = tmp_path / "sg_empty.npz"
    np.savez_compressed(
        sg_empty,
        voxel=0.04,
        origin=np.array([-1.0, -1.0, -1.0], dtype=np.float64),
        dims=np.array([100, 100, 100], dtype=np.int64),
        keys=np.zeros(0, dtype=np.int64),
        centroid=np.zeros((0, 3), dtype=np.float32),
        normal=np.zeros((0, 3), dtype=np.float32),
    )
    arr0, sum0 = build_lidar_planes_v2.extract_3d_planes(sg_empty, cloud_path, None, None)
    assert sum0["num_planes"] == 0
    assert arr0["keys"].shape == (0,)
    assert sum0["dense_pt_residual_mm"]["median"] is None
    assert sum0["voxel_centroid_residual_mm"]["max"] is None

    # Case 2: 4 valid surface voxels (< min_voxels=625) -> 0 confirmed planes
    sg_tiny = tmp_path / "sg_tiny.npz"
    np.savez_compressed(
        sg_tiny,
        voxel=0.04,
        origin=np.array([-1.0, -1.0, -1.0], dtype=np.float64),
        dims=np.array([100, 100, 100], dtype=np.int64),
        keys=np.array([10, 20, 30, 40], dtype=np.int64),
        centroid=pts,
        normal=np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (4, 1)),
    )
    arr1, sum1 = build_lidar_planes_v2.extract_3d_planes(sg_tiny, cloud_path, None, None)
    assert sum1["num_planes"] == 0
    assert arr1["plane_eq"].shape == (0, 4)

    # Case 3: 2D plane_id_half lookup with empty planes_3d.npz and a 4x4 valid depth frame
    planes_dir = tmp_path / "planes_zero"
    planes_dir.mkdir()
    planes_npz = planes_dir / "planes_3d.npz"
    np.savez_compressed(planes_npz, **arr1)
    (planes_dir / "planes_3d_report.json").write_text(json.dumps(sum1))
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    K = np.array([[40.0, 0.0, 2.0], [0.0, 40.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    np.savez(
        depth_dir / "f0.npz",
        depth=np.full((4, 4), 2.0, dtype=np.float16),
        valid=np.ones((4, 4), dtype=bool),
        K=K,
        view=np.eye(4, dtype=np.float32),
    )
    out_2d = planes_dir / "plane_id_half"
    out_2d.mkdir()
    build_lidar_planes_v2._init_2d_worker(
        str(planes_npz), "", str(depth_dir), str(out_2d), 4, 400, 0.15, -0.008, 0.024, 80.0, "uint8"
    )
    mask, stats = build_lidar_planes_v2.compute_plane_id_half_for_frame(depth_dir / "f0.npz")
    assert mask.shape == (2, 2) and int(mask.sum()) == 0
    assert stats["valid_px"] == 4 and stats["plane_px"] == 0
    (out_2d / "manifest.json").write_text(json.dumps({"num_planes": 0}))

    # Verify backend _has_usable_planes cleanly skips 0-plane dir!
    import sys
    backend_dir = str(Path(__file__).resolve().parents[1] / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.gut_presets import _has_usable_planes
    assert not _has_usable_planes(planes_dir)


def test_apply_glass_zones_masks_cloud_freespace_and_surface_grid(tmp_path):
    zones_path = tmp_path / "glass-zones.json"
    zones_path.write_text(
        json.dumps(
            {
                "zones": [
                    {"name": "pane0", "kind": "glass", "e0": [0.0, 2.0], "e1": [2.0, 2.0], "y": [0.0, 2.5]}
                ]
            }
        )
    )
    pts = np.array([[1.0, 1.0, 2.0], [5.0, 1.0, 5.0]], dtype=np.float32)
    cloud_path = tmp_path / "cloud.ply"
    _write_ply(cloud_path, pts)

    # Free space grid covering [0..6, 0..3, 0..6] at 0.5 m voxel
    shape = np.array([12, 6, 12], dtype=np.int64)
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    bits = np.zeros(int(np.prod(shape)), dtype=bool)
    ijk_in = np.array([2, 2, 4])   # centre (1.25, 1.25, 2.25) -> wait z=2.0 -> k=4 -> 2.25 (>0.12); use 0.1m grid
    shape = np.array([60, 30, 60], dtype=np.int64)
    bits = np.zeros(int(np.prod(shape)), dtype=bool)
    idx_in = (10 * 30 + 10) * 60 + 20    # (1.05, 1.05, 2.05) -> inside pane0
    idx_out = (50 * 30 + 10) * 60 + 50   # (5.05, 1.05, 5.05) -> outside
    bits[idx_in] = True
    bits[idx_out] = True
    fs_path = tmp_path / "free-space.npz"
    np.savez_compressed(
        fs_path,
        bits=np.packbits(bits),
        origin=origin,
        shape=shape,
        voxel=np.float32(0.1),
        manifest=json.dumps({"prunable": 2}),
    )

    sg_path = tmp_path / "sg.npz"
    np.savez_compressed(
        sg_path,
        voxel=0.04,
        origin=origin,
        dims=np.array([100, 100, 100], dtype=np.int64),
        keys=np.array([1, 2], dtype=np.int64),
        centroid=pts,
        normal=np.array([[0, 0, -1], [0, 1, 0]], dtype=np.float32),
    )

    out_dir = tmp_path / "out"
    rep = apply_glass_zones.apply_glass_zones(
        zones_path,
        out_dir,
        cloud_path=cloud_path,
        free_space_path=fs_path,
        surface_grid_path=sg_path,
    )
    assert rep["cloud_points_removed"] == 1
    assert rep["cloud_points_kept"] == 1
    assert rep["free_voxels_cleared"] == 1
    assert rep["grid_voxels_removed"] == 1

    sg_after = np.load(out_dir / "surface-grid-4cm-oriented-noglass.npz")
    assert len(sg_after["keys"]) == 1 and int(sg_after["keys"][0]) == 2


def test_export_ba_landmarks_synthetic(tmp_path):
    export = tmp_path / "export"
    (export / "sparse/0").mkdir(parents=True)
    (export / "images").mkdir()
    (export / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
    (export / "sparse/0/images.txt").write_text("1 1 0 0 0 0 0 0 1 000001.jpg\n\n")

    # Minimal mock pycolmap reconstruction
    p2d = SimpleNamespace(has_point3D=lambda: True, point3D_id=10, xy=np.array([32.0, 32.0]))
    im = SimpleNamespace(name="000001.jpg", camera_id=1, points2D=[p2d])
    cam = SimpleNamespace(width=64, height=64)
    rec = SimpleNamespace(
        points3D={10: SimpleNamespace(xyz=np.array([0.0, 0.0, 2.0])), 11: SimpleNamespace(xyz=np.array([1.0, 0.0, 2.0]))},
        images={1: im},
        cameras={1: cam},
    )

    out = export / "ba_landmarks"
    rep = export_ba_landmarks.export_ba_landmarks(export, tmp_path / "unused", out, rec=rec)
    assert rep["points_exported"] == 1
    assert rep["depth_pixels"] == 1
    assert (out / "points3D.ply").is_file()
    man = json.loads((out / "depth-cache/manifest.json").read_text())
    assert man["schema"] == "scanner_gut_depth_cache_v1"
    assert man["frames"][0]["pixels"] == 1


def test_export_and_clean_ba_landmarks_roundtrip_drops_under_floor_and_behind(tmp_path):
    """Chain real export_ba_landmarks -> clean_ba_landmarks at fx=40 and verify zero pixel-offset drift."""
    export = tmp_path / "export"
    (export / "sparse/0").mkdir(parents=True)
    (export / "images").mkdir()
    (export / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
    # Camera at (0, 1.0, 0) looking along +Z (w2c t = (0, -1, 0))
    (export / "sparse/0/images.txt").write_text("1 1 0 0 0 0 -1 0 1 000001.jpg\n\n")

    # Dense LiDAR floor at y=0 (2 cm spacing -> ~150 pts per 25 cm cell for FloorField) + wall at z=3.0
    xs, zs = np.meshgrid(np.linspace(-1.5, 1.5, 151), np.linspace(0.5, 3.5, 151))
    floor_pts = np.stack([xs.ravel(), np.zeros_like(xs.ravel()), zs.ravel()], axis=1)
    wx, wy = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(0.0, 2.0, 21))
    wall_pts = np.stack([wx.ravel(), wy.ravel(), np.full_like(wx.ravel(), 3.0)], axis=1)
    lidar_xyz = np.concatenate([floor_pts, wall_pts], axis=0)
    lidar_ply = tmp_path / "lidar.ply"
    _write_ply(lidar_ply, lidar_xyz)

    # 3 BA landmarks exported via REAL export_ba_landmarks (no hand-crafted pixel IDs):
    #  10: on wall surface (0, 1.0, 3.0) -> projects to (32, 32) -> KEEP
    #  11: deep under floor (0, -0.6, 2.0) -> projects to (32, 0) -> DROP (under floor)
    #  12: far behind wall (0.1125, 1.0, 4.5) -> projects to (33, 32) -> DROP (behind LiDAR z=3.0)
    p2ds = [
        SimpleNamespace(has_point3D=lambda: True, point3D_id=10, xy=np.array([32.0, 32.0])),
        SimpleNamespace(has_point3D=lambda: True, point3D_id=11, xy=np.array([32.0, 0.0])),
        SimpleNamespace(has_point3D=lambda: True, point3D_id=12, xy=np.array([33.0, 32.0])),
    ]
    rec = SimpleNamespace(
        points3D={
            10: SimpleNamespace(xyz=np.array([0.0, 1.0, 3.0])),
            11: SimpleNamespace(xyz=np.array([0.0, -0.6, 2.0])),
            12: SimpleNamespace(xyz=np.array([0.1125, 1.0, 4.5])),
        },
        images={1: SimpleNamespace(name="000001.jpg", camera_id=1, points2D=p2ds)},
        cameras={1: SimpleNamespace(width=64, height=64)},
    )
    exported = tmp_path / "ba_landmarks"
    exp_rep = export_ba_landmarks.export_ba_landmarks(export, tmp_path / "unused", exported, rec=rec)
    assert exp_rep["points_exported"] == 3
    assert exp_rep["depth_pixels"] == 3

    K = np.array([[40.0, 0.0, 32.0], [0.0, 40.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[1, 3] = -1.0
    ldepth = tmp_path / "lidar_depth"
    ldepth.mkdir()
    dep = np.full((64, 64), 3.0, dtype=np.float16)
    val = np.ones((64, 64), dtype=bool)
    np.savez(ldepth / "000001.npz", depth=dep, valid=val, K=K, view=w2c)
    (ldepth / "manifest.json").write_text(
        json.dumps(
            dict(
                schema="scanner_gut_depth_cache_v1",
                frames=[dict(name="000001.jpg", file="000001.npz")],
            )
        )
    )

    out = tmp_path / "lmclean"
    rep = clean_ba_landmarks.clean_ba_landmarks(
        export, exported / "points3D.ply", exported / "depth-cache", lidar_ply, ldepth, out, workers=1
    )
    assert rep["landmarks"] == 3
    assert rep["kept"] == 1
    assert rep["targets"] == 3
    assert rep["targets_kept"] == 1
    assert rep["unmatched"] == 0
    with np.load(out / "depth-cache/000001.npz") as f:
        assert len(f["ids"]) == 1
        assert int(f["ids"][0]) == 32 * 64 + 32


def test_prepare_v4_v5_glass_helper(tmp_path):
    assert not prepare_v4_v5_caches._has_active_glass_zones(None)
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"zones": []}))
    assert not prepare_v4_v5_caches._has_active_glass_zones(p)
    p.write_text(json.dumps({"zones": [{"name": "a"}]}))
    assert prepare_v4_v5_caches._has_active_glass_zones(p)


def test_detect_glass_zones_11col_scans_order(tmp_path):
    """Verify _load_aligned_scan_poses reuses build_dense_cloud.scan_pose and aligns order for read_scans."""
    export = tmp_path / "export"
    scans_dir = export / "info/deskewed_scans"
    scans_dir.mkdir(parents=True)
    _write_ply(scans_dir / "scan_0001.ply", np.array([[0.0, 0.0, 2.0]], dtype=np.float32))
    _write_ply(scans_dir / "scan_0002.ply", np.array([[0.0, 0.0, 3.0]], dtype=np.float32))
    # Original scans.txt in order scan_0001, scan_0002
    (scans_dir / "scans.txt").write_text(
        "# id stamp tx ty tz qx qy qz qw count file\n"
        "0 1.0 0 0 0 0 0 0 1 1 scan_0001.ply\n"
        "1 2.0 0 0 0 0 0 0 1 1 scan_0002.ply\n"
    )
    # Refined poses file listed in REVERSED order with distinct translations
    refined = tmp_path / "refined.scans.txt"
    refined.write_text(
        "# refined poses\n"
        "1 2.0 10.0 0.0 0.0 0 0 0 1 1 scan_0002.ply\n"
        "0 1.0 5.0 0.0 0.0 0 0 0 1 1 scan_0001.ply\n"
    )
    poses = detect_glass_zones._load_aligned_scan_poses(export, refined)
    assert poses is not None and len(poses) == 2
    assert np.allclose(poses[0][1], [5.0, 0.0, 0.0])
    assert np.allclose(poses[1][1], [10.0, 0.0, 0.0])
    # Must work directly with build_dense_cloud.read_scans without KeyError(0)
    scans_out = list(build_dense_cloud.read_scans(export, 0.5, 30.0, poses))
    assert len(scans_out) == 2
    assert np.allclose(scans_out[0][0][0], [5.0, 0.0, 2.0])
    assert np.allclose(scans_out[1][0][0], [10.0, 0.0, 3.0])


def test_prepare_v4_v5_caches_invokes_real_filter_seethrough_cli(tmp_path, monkeypatch):
    """From an empty cache with leftover staging/partial dirs, verify prepare_v4_v5_caches cleans retries and passes flags accepted by real filter_lidar_seethrough.main()."""
    import sys
    import filter_lidar_seethrough

    export = tmp_path / "export"
    (export / "sparse/0").mkdir(parents=True)
    (export / "info/deskewed_scans").mkdir(parents=True)
    (export / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
    (export / "sparse/0/images.txt").write_text("1 1 0 0 0 0 0 0 1 000001.jpg\n\n")
    (export / "info/deskewed_scans/scans.txt").write_text("0 1.0 0 0 0 0 0 0 1 1 scan_0001.ply\n")
    dense = tmp_path / "dense.ply"
    _write_ply(dense, np.array([[0.0, 0.0, 2.0]], dtype=np.float32))

    out_dir = tmp_path / "prep"
    # Pre-create stale staging & partial directories simulating an interrupted prior attempt
    (out_dir / ".lidar-depth.staging").mkdir(parents=True)
    (out_dir / ".lidar-depth.staging/stale.txt").write_text("stale")
    (out_dir / "lidar-depth-losfree.partial").mkdir(parents=True)
    (out_dir / "lidar-depth-losfree.partial/stale.txt").write_text("stale")

    called: list[tuple[str, list[str]]] = []

    class _FilterArgsParsed(Exception):
        pass

    def fake_run_py(script: str, args: list[str], env: dict[str, str]) -> None:
        called.append((script, list(args)))
        if script == "gut_free_space.py":
            Path(args[args.index("--output") + 1]).touch()
        elif script == "build_surface_grid.py":
            Path(args[1]).touch()
        elif script == "build_distance_grid.py":
            Path(args[1]).touch()
        elif script == "build_lidar_depth.py":
            assert not (out_dir / ".lidar-depth.staging").exists()
            out_d = Path(args[args.index("--output") + 1])
            out_d.mkdir(parents=True, exist_ok=True)
            (out_d / "manifest.json").write_text("{}")
        elif script == "filter_lidar_seethrough.py":
            assert not (out_dir / "lidar-depth-losfree.partial").exists()
            # Exercise the REAL filter_lidar_seethrough.main() parser up to read_cameras()
            monkeypatch.setattr(sys, "argv", ["filter_lidar_seethrough.py", *args])
            monkeypatch.setattr(
                filter_lidar_seethrough,
                "read_cameras",
                lambda *a, **kw: (_ for _ in ()).throw(_FilterArgsParsed()),
            )
            try:
                filter_lidar_seethrough.main()
                assert False, "filter_lidar_seethrough.main() should have reached read_cameras()"
            except _FilterArgsParsed:
                pass
            out_d = Path(args[args.index("--output") + 1])
            out_d.mkdir(parents=True, exist_ok=True)
            (out_d / "manifest.json").write_text("{}")
        elif script == "build_lidar_planes_v2.py":
            out_d = Path(args[args.index("--out-dir") + 1])
            (out_d / "plane_id_half").mkdir(parents=True, exist_ok=True)
            (out_d / "planes_3d.npz").touch()
            (out_d / "plane_id_half/manifest.json").write_text("{}")

    monkeypatch.setattr(prepare_v4_v5_caches, "_run_py", fake_run_py)
    manifest = prepare_v4_v5_caches.prepare_v4_v5_caches(export, dense, out_dir, scale=1.0, workers=4)
    assert manifest["artifacts"]["lidar_depth"].endswith("lidar-depth-losfree")
    assert any(s == "filter_lidar_seethrough.py" for s, _ in called)
    assert prepare_v4_v5_caches._manifest_outputs_valid(manifest)

    # Deleting ONLY lidar_depth/manifest.json must invalidate the cache and trigger a rebuild
    (out_dir / "lidar-depth-losfree/manifest.json").unlink()
    assert not prepare_v4_v5_caches._manifest_outputs_valid(manifest)
    prev_calls = len(called)
    manifest2 = prepare_v4_v5_caches.prepare_v4_v5_caches(export, dense, out_dir, scale=1.0, workers=4)
    assert len(called) > prev_calls
    assert prepare_v4_v5_caches._manifest_outputs_valid(manifest2)

    # Also ensure non-1.0 scale is rejected upfront
    try:
        prepare_v4_v5_caches.prepare_v4_v5_caches(export, dense, tmp_path / "prep_bad", scale=0.5)
        assert False, "expected ValueError for scale != 1.0"
    except ValueError as exc:
        assert "scale=1.0" in str(exc)


def test_filter_seethrough_isolated_temp_dir_and_cleanup_on_retry(tmp_path, monkeypatch):
    """Direct retry of filter_lidar_seethrough.main() must not fail with FileExistsError when legacy .partial exists, and must clean its temp dir on failure."""
    import sys
    import filter_lidar_seethrough

    export = tmp_path / "export"
    (export / "sparse/0").mkdir(parents=True)
    (export / "sparse/0/cameras.txt").write_text("1 PINHOLE 4 4 4 4 2 2\n")
    (export / "sparse/0/images.txt").write_text("1 1 0 0 0 0 0 0 1 000001.jpg\n\n")
    cache = tmp_path / "lidar-depth"
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"frames": []}))
    fs = tmp_path / "fs.npz"
    dg = tmp_path / "dg.npz"
    fs.touch()
    dg.touch()
    out = tmp_path / "lidar-depth-losfree"
    # Pre-existing legacy .partial directory must NOT block a retry
    (tmp_path / "lidar-depth-losfree.partial").mkdir()

    class _AbortAfterTmp(Exception):
        pass

    seen_tmps: list[Path] = []

    def fake_run_filter(args, dev, cams, entries, cache_obj, G, tmp):
        seen_tmps.append(tmp)
        assert tmp.is_dir() and tmp != tmp_path / "lidar-depth-losfree.partial"
        raise _AbortAfterTmp()

    monkeypatch.setattr(filter_lidar_seethrough, "DepthCache", lambda *a, **kw: SimpleNamespace(manifest={"frames": []}))
    monkeypatch.setattr(filter_lidar_seethrough, "grids", lambda *a, **kw: {})
    monkeypatch.setattr(filter_lidar_seethrough, "_run_filter", fake_run_filter)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "filter_lidar_seethrough.py",
            "--dataset", str(export),
            "--cache", str(cache),
            "--free-space", str(fs),
            "--distance-grid", str(dg),
            "--output", str(out),
        ],
    )
    try:
        filter_lidar_seethrough.main()
        assert False, "expected _AbortAfterTmp"
    except _AbortAfterTmp:
        pass
    assert len(seen_tmps) == 1 and not seen_tmps[0].exists()
