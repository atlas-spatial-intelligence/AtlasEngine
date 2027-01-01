"""Unit tests for V5 (`v5_instant_11ep_c7`) and V4 (`v4_hybrid_mcmc_sad5mm`) backend integration."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import gut, main as app_main, store
from app.api import jobs
from app.gut_presets import build_v4_v5_train_args, count_colmap_images


def _make_prep_manifest(tmp_path: Path, *, with_glass: bool = True, with_ba: bool = True, with_fs: bool = True, with_planes: bool = True) -> dict:
    ds = tmp_path / "prep/dataset"
    (ds / "sparse/0").mkdir(parents=True)
    (ds / "sparse/0/images.txt").write_text("# header\n1 1 0 0 0 0 0 0 1 000001.jpg\n\n")
    init_cloud = tmp_path / "full_points.ply"
    init_cloud.touch()
    lidar_depth = tmp_path / "prep/lidar-depth-losfree"
    lidar_depth.mkdir(parents=True)
    (lidar_depth / "manifest.json").write_text("{}")
    sg = tmp_path / "prep/surface-grid.npz"
    import numpy as np
    np.savez(sg, keys=np.array([1], dtype=np.int64))

    depth_cache = None
    if with_ba:
        depth_cache = tmp_path / "prep/lmclean/depth-cache"
        depth_cache.mkdir(parents=True)
        (depth_cache / "manifest.json").write_text("{}")

    free_space = None
    if with_fs:
        free_space = tmp_path / "prep/free-space.npz"
        free_space.touch()

    glass_zones = None
    if with_glass:
        glass_zones = tmp_path / "glass-zones.json"
        glass_zones.write_text(json.dumps({"zones": [{"name": "g0", "kind": "glass", "e0": [0, 0], "e1": [1, 0], "y": [0, 2]}]}))

    planes_dir = None
    if with_planes:
        planes_dir = tmp_path / "prep/lidar-planes-v2"
        (planes_dir / "plane_id_half").mkdir(parents=True)
        (planes_dir / "planes_3d.npz").touch()
        (planes_dir / "plane_id_half/manifest.json").write_text("{}")
        (planes_dir / "planes_3d_report.json").write_text(json.dumps({"num_planes": 12}))

    return dict(
        schema="scanner_v4_v5_prep_v1",
        artifacts=dict(
            dataset=str(ds),
            init_cloud=str(init_cloud),
            depth_cache=str(depth_cache) if depth_cache else None,
            lidar_depth=str(lidar_depth),
            surface_grid=str(sg),
            free_space=str(free_space) if free_space else None,
            glass_zones=str(glass_zones) if glass_zones else None,
            lidar_planes_dir=str(planes_dir) if planes_dir else None,
        ),
    )


def _flag_val(args: list[str], flag: str) -> str:
    idx = args.index(flag)
    return args[idx + 1]


def _flag_vals(args: list[str], flag: str, count: int) -> list[str]:
    idx = args.index(flag)
    return args[idx + 1 : idx + 1 + count]


def test_v5_instant_11ep_c7_exact_reference_parity(tmp_path):
    manifest = _make_prep_manifest(tmp_path)
    out = tmp_path / "out_v5"
    args, steps = build_v4_v5_train_args("v5_instant_11ep_c7", manifest, out, num_views=5660)

    assert steps == 62260
    assert _flag_val(args, "--steps") == "62260"
    assert _flag_val(args, "--checkpoint-every") == "62260"
    assert _flag_val(args, "--checkpoint-at") == "62260"
    assert _flag_val(args, "--preload-workers") == "24"
    assert _flag_val(args, "--prefetch-workers") == "0"
    assert _flag_val(args, "--cache-frames") == "6000"
    assert _flag_val(args, "--size-prune-start") == "5660"
    assert _flag_val(args, "--size-prune-every") == "945"
    assert _flag_val(args, "--refine-every") == "945"
    assert _flag_val(args, "--refine-stop") == "53770"
    assert _flag_val(args, "--absgs-every") == "189"
    assert _flag_val(args, "--sad-clone-size") == "0.005"
    assert _flag_val(args, "--zorder-every") == "1132"
    assert "--batched-views" in args
    assert _flag_val(args, "--batch-views") == "8"
    assert _flag_vals(args, "--batch-schedule", 2) == ["8", "7"]
    assert _flag_val(args, "--batch-schedule-until-views") == "16980"
    assert _flag_vals(args, "--res-downscales", 2) == ["4", "2"]
    assert _flag_vals(args, "--res-downscale-until-views", 2) == ["5660", "16980"]
    assert _flag_val(args, "--blur-ssim-from-res") == "1"
    assert _flag_val(args, "--los-subbatch") == "2"
    assert _flag_val(args, "--los-from-res") == "2"
    assert _flag_val(args, "--lp2d-subbatch") == "2"
    assert _flag_val(args, "--structure-every-views") == "14"
    assert _flag_val(args, "--ppisp-warmup") == "5660"
    assert _flag_val(args, "--ppisp-ramp") == "2830"
    assert _flag_val(args, "--bilagrid-warmup") == "11320"
    assert _flag_val(args, "--lidar-plane-2d-start") == "5660"
    assert _flag_val(args, "--lidar-plane-2d-ramp") == "2830"
    assert _flag_val(args, "--hybrid-dead-after-steps") == "5660"
    assert _flag_val(args, "--hybrid-stage2-start") == "25470"
    assert _flag_val(args, "--hybrid-refine-every") == "1085"
    assert _flag_val(args, "--cap-max") == "1900000"
    assert _flag_val(args, "--hybrid-stage1-cap-max") == "1850000"
    assert "--los-zones" in args and "--free-space-zones" in args


def test_v4_hybrid_mcmc_sad5mm_exact_reference_parity(tmp_path):
    manifest = _make_prep_manifest(tmp_path)
    out = tmp_path / "out_v4"
    args, steps = build_v4_v5_train_args("v4_hybrid_mcmc_sad5mm", manifest, out, num_views=5660)

    assert steps == 113200
    assert _flag_val(args, "--steps") == "113200"
    assert _flag_val(args, "--checkpoint-every") == "56600"
    assert _flag_val(args, "--checkpoint-at") == "56600"
    assert "--preload-workers" not in args
    assert _flag_val(args, "--prefetch-workers") == "8"
    assert _flag_val(args, "--size-prune-start") == "11320"
    assert _flag_val(args, "--size-prune-every") == "1890"
    assert _flag_val(args, "--refine-every") == "1890"
    assert _flag_val(args, "--refine-stop") == "96220"
    assert _flag_val(args, "--reset-every") == "200000"
    assert _flag_val(args, "--absgs-every") == "378"
    assert _flag_val(args, "--sad-clone-size") == "0.005"
    assert _flag_val(args, "--zorder-every") == "1890"
    assert "--batched-views" not in args
    assert "--res-downscales" not in args
    assert _flag_val(args, "--batch-views") == "7"
    assert _flag_val(args, "--ppisp-warmup") == "2830"
    assert _flag_val(args, "--ppisp-ramp") == "2830"
    assert _flag_val(args, "--bilagrid-warmup") == "5660"
    assert _flag_val(args, "--lidar-plane-2d-start") == "1500"
    assert _flag_val(args, "--lidar-plane-2d-ramp") == "2000"
    assert _flag_val(args, "--hybrid-dead-after-steps") == "11320"
    assert _flag_val(args, "--hybrid-stage2-start") == "34020"
    assert _flag_val(args, "--hybrid-refine-every") == "1890"


def test_presets_handle_missing_optional_caches_and_small_scenes(tmp_path):
    manifest = _make_prep_manifest(tmp_path, with_glass=False, with_ba=False, with_fs=False, with_planes=False)
    args, steps = build_v4_v5_train_args("v5_instant_11ep_c7", manifest, tmp_path / "out", num_views=500)
    assert steps == 5500
    assert "--los-zones" not in args
    assert "--free-space-zones" not in args
    assert "--free-space-faint" not in args
    assert "--depth-cache" not in args
    assert "--no-packet-depth" not in args
    assert _flag_val(args, "--depth-weight") == "0"
    assert "--lidar-planes-dir" not in args

    with pytest.raises(ValueError, match="at least 32"):
        build_v4_v5_train_args("v4_hybrid_mcmc_sad5mm", manifest, tmp_path / "out16", num_views=16)
    with pytest.raises(ValueError, match="scale=1.0"):
        build_v4_v5_train_args("v5_instant_11ep_c7", manifest, tmp_path / "out_half", num_views=5660, scale=0.5)


@pytest.mark.parametrize("mode", ["v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm"])
def test_empty_surface_grid_disables_surface_thickness_and_reach_cleanly(tmp_path, monkeypatch, mode):
    """Distinguish empty surface-grid (0 planar voxels) from 0 architectural planes and validate via train_3dgut."""
    import sys
    import numpy as np

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_3dgut

    manifest = _make_prep_manifest(tmp_path, with_glass=False, with_ba=False, with_fs=False, with_planes=False)
    empty_sg = Path(manifest["artifacts"]["surface_grid"])
    np.savez_compressed(
        empty_sg,
        voxel=0.04,
        origin=np.zeros(3, dtype=np.float64),
        dims=np.array([10, 10, 10], dtype=np.int64),
        keys=np.zeros(0, dtype=np.int64),
        centroid=np.zeros((0, 3), dtype=np.float32),
        normal=np.zeros((0, 3), dtype=np.float32),
    )
    args, _ = build_v4_v5_train_args(mode, manifest, tmp_path / f"out_empty_sg_{mode}", num_views=200)
    assert "--surface-thickness" not in args
    assert "--surface-reach" not in args
    assert "--surface-front-reg" not in args
    assert "--surface-behind-reg" not in args
    assert "--fused-geo-regs" not in args

    # Capture parsed args via real train_3dgut.main() and verify train_3dgut.py:2612-2614 guard too
    captured = {}
    orig_parse = train_3dgut.argparse.ArgumentParser.parse_args

    def spy_parse(self, *a, **kw):
        ns = orig_parse(self, *a, **kw)
        captured["ns"] = ns
        return ns

    monkeypatch.setattr(train_3dgut.argparse.ArgumentParser, "parse_args", spy_parse)
    monkeypatch.setattr(sys, "argv", ["train_3dgut.py", *args])
    monkeypatch.setattr(train_3dgut, "configure_runtime", lambda: (_ for _ in ()).throw(_ValidationPassed()))
    with pytest.raises(_ValidationPassed):
        train_3dgut.main()

    ns = captured["ns"]
    assert ns.surface_thickness is None
    assert ns.surface_reach == 0
    assert not ns.fused_geo_regs
    use_fused_geo = bool(ns.fused_geo_regs and ns.erank_mode == "ratio" and ns.surface_thickness is not None)
    assert not (ns.fused_geo_regs and not use_fused_geo)


class _ValidationPassed(Exception):
    """Sentinel raised right after train_3dgut.main() completes all CLI validation."""


@pytest.mark.parametrize("mode", ["v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm"])
@pytest.mark.parametrize("num_views", [5660, 2520, 2020, 500, 32])
@pytest.mark.parametrize("with_ba", [True, False])
def test_real_trainer_cli_validation_matrix(tmp_path, monkeypatch, mode, num_views, with_ba):
    """Run train_3dgut.py's actual argparse + validation checks across view counts & missing-BA."""
    import sys
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_3dgut

    manifest = _make_prep_manifest(tmp_path, with_glass=True, with_ba=with_ba, with_fs=True, with_planes=True)
    args, steps = build_v4_v5_train_args(mode, manifest, tmp_path / f"run-{mode}-{num_views}-{with_ba}", num_views=num_views)
    # Check invariants explicitly
    refine_every = int(_flag_val(args, "--refine-every"))
    absgs_every = int(_flag_val(args, "--absgs-every"))
    refine_start = int(_flag_val(args, "--refine-start"))
    refine_stop = int(_flag_val(args, "--refine-stop"))
    stage2_start = int(_flag_val(args, "--hybrid-stage2-start"))
    assert refine_every % absgs_every == 0
    assert refine_start < refine_every < stage2_start < refine_stop < steps

    # Execute train_3dgut.main() through its complete CLI validator up to configure_runtime()
    monkeypatch.setattr(sys, "argv", ["train_3dgut.py", *args])
    monkeypatch.setattr(train_3dgut, "configure_runtime", lambda: (_ for _ in ()).throw(_ValidationPassed()))
    with pytest.raises(_ValidationPassed):
        train_3dgut.main()


def test_count_colmap_images(tmp_path):
    img_txt = tmp_path / "images.txt"
    img_txt.write_text(
        "# Comment line\n"
        "1 1 0 0 0 0 0 0 1 a.jpg\n"
        "10.0 20.0 -1\n"
        "2 1 0 0 0 1 0 0 1 b.jpg\n"
        "\n"
    )
    assert count_colmap_images(img_txt) == 2


def test_v5_validation_requires_depths_and_scale_one(tmp_path, monkeypatch):
    monkeypatch.setattr(gut, "job_dir", lambda _: tmp_path)
    d = tmp_path / "export"
    (d / "sparse/0").mkdir(parents=True)
    (d / "images").mkdir()
    (d / "depths").mkdir()
    (d / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
    lines = ["# header"]
    for i in range(1, 35):
        lines.append(f"{i} 1 0 0 0 0 0 0 1 {i:06d}.jpg")
        lines.append("")
    (d / "sparse/0/images.txt").write_text("\n".join(lines) + "\n")
    (d / "sparse/0/points3D.ply").touch()
    # Missing depths.txt must be rejected upfront
    with pytest.raises(FileNotFoundError, match="depths.txt"):
        gut.validate_dataset("job", mode="v5_instant_11ep_c7")
    (d / "sparse/0/depths.txt").write_text("# From FAST-LIVO2 deskewed scans\n")

    # Non-1.0 scale must be rejected upfront
    monkeypatch.setattr(gut.settings, "gut_scale", 0.5)
    with pytest.raises(ValueError, match="SCANNER_GUT_SCALE=1.0"):
        gut.validate_dataset("job", mode="v5_instant_11ep_c7")
    monkeypatch.setattr(gut.settings, "gut_scale", 1.0)
    monkeypatch.setattr(gut, "load_meta", lambda _: SimpleNamespace(train_mode="v5_instant_11ep_c7"))
    monkeypatch.setattr(gut, "update_meta", lambda *a, **kw: None)

    assert gut.validate_dataset("job", mode="v5_instant_11ep_c7") == d

    prep_manifest = _make_prep_manifest(tmp_path, with_glass=False)
    (Path(prep_manifest["artifacts"]["dataset"]) / "sparse/0/images.txt").write_text("\n".join(lines) + "\n")
    calls = []
    published = []
    monkeypatch.setattr(gut, "finalize", lambda *a: published.append(a))

    def fake_run_logged(cmd, env, log_f, on_row, label):
        calls.append((label, cmd))
        if "prep" in label.lower():
            prep_dir = tmp_path / "3dgut/v4_v5_prep"
            prep_dir.mkdir(parents=True, exist_ok=True)
            (prep_dir / "manifest.json").write_text(json.dumps(prep_manifest))
            on_row(dict(completed=7, total=7))
        else:
            on_row(dict(step=11))

    monkeypatch.setattr(gut, "run_logged", fake_run_logged)
    gut.run("job")
    assert len(calls) == 2
    assert calls[0][1][2].endswith("prepare_v4_v5_caches.py")
    assert calls[1][1][2].endswith("train_3dgut.py")
    assert "--batched-views" in calls[1][1]
    assert published and published[0][2] == "v5_instant_11ep_c7"


@pytest.mark.parametrize("mode", ["v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm"])
def test_finalize_accepts_3dgs_default_and_publishes_ready_with_lod(tmp_path, monkeypatch, mode):
    """Real V4/V5 runs write algorithm='3dgs_default' in metrics.json; verify finalize -> ready + LOD."""
    monkeypatch.setattr(store.settings, "data_root", tmp_path)
    monkeypatch.setattr(gut, "job_dir", store.job_dir)
    monkeypatch.setattr(gut.settings, "viewer_lod_enabled", True)

    meta = store.create_job(name=f"fin-{mode}", input_filename="scan.bag")
    root = store.job_dir(meta.id)
    (root / "export/sparse/0").mkdir(parents=True)
    (root / "export/info").mkdir(parents=True)
    (root / "export/sparse/0/images.txt").write_text("1 1 0 0 0 0 0 0 1 000001.jpg\n\n")
    (root / "export/info/coordinate_frame.json").write_text(json.dumps({"up": "+Y"}))

    output = root / "3dgut/run-1"
    output.mkdir(parents=True)
    (output / "model.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nend_header\n")
    (output / "config.json").write_text(json.dumps(dict(depth_weight=0.1, completion_weight=0.1)))
    (output / "metrics.json").write_text(
        json.dumps(
            dict(
                algorithm="3dgs_default",
                points=1895000,
                final_step=62260 if mode == "v5_instant_11ep_c7" else 113200,
                metrics=dict(PSNR=34.83, SSIM=0.9731),
            )
        )
    )

    lod_called = []

    def fake_lod(cmd, check=True, stdout=None, stderr=None):
        lod_called.append(cmd)
        target = Path(cmd[cmd.index("--output") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "lod-meta.json").write_text("{}")
        (target / "export.json").write_text(json.dumps({"schema": "scanner_viewer_lod_v1"}))

    monkeypatch.setattr(gut.subprocess, "run", fake_lod)
    gut.finalize(meta.id, output, mode)

    updated = store.load_meta(meta.id)
    assert updated is not None
    assert updated.status == store.JobStatus.ready
    assert updated.train_mode == mode
    assert updated.ply_path is not None
    assert updated.metrics["source"] == mode
    assert updated.metrics["gaussian_count"] == 1895000
    assert lod_called and lod_called[0][1].endswith("export_viewer_lod.py")
    assert (root / "model/viewer/lod-meta.json").is_file()
    assert (root / "model/viewer/settings.json").is_file()


def test_default_mode_and_health_and_api_accept_v4_v5(tmp_path, monkeypatch):
    monkeypatch.setattr(store.settings, "data_root", tmp_path)
    monkeypatch.setattr(gut, "job_dir", store.job_dir)
    monkeypatch.setattr(jobs, "job_dir", store.job_dir)
    monkeypatch.setattr(jobs.worker, "is_active", lambda _: False)
    enqueued = []
    monkeypatch.setattr(jobs.worker, "enqueue", lambda jid, act="full": (enqueued.append((jid, act)), True)[1])

    h = app_main.health()
    assert h["train_mode"] == "v5_instant_11ep_c7"
    assert "v5_instant_11ep_c7" in h["available_train_modes"]
    assert "v4_hybrid_mcmc_sad5mm" in h["available_train_modes"]

    for mode in ("v5_instant_11ep_c7", "v4_hybrid_mcmc_sad5mm"):
        meta = store.create_job(name=f"test-{mode}", input_filename="a.bag")
        store.update_meta(meta.id, status=store.JobStatus.extracted)
        d = store.job_dir(meta.id) / "export"
        (d / "sparse/0").mkdir(parents=True)
        (d / "images").mkdir()
        (d / "depths").mkdir()
        (d / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
        (d / "sparse/0/images.txt").write_text("1 1 0 0 0 0 0 0 1 000001.jpg\n\n")
        (d / "sparse/0/depths.txt").write_text("# From FAST-LIVO2 deskewed scans\n")
        (d / "sparse/0/points3D.ply").write_bytes(b"x" * 2048)

        out = jobs.start_train(meta.id, mode=mode)
        assert out.train_mode == mode

        (store.job_dir(meta.id) / "train.log").write_text(
            json.dumps(dict(step=24, psnr=33.5, points=1800000, loss=0.04)) + "\n"
        )
        logs = jobs.get_job_logs(meta.id)
        assert logs.source == "train"
        assert len(logs.curves) == 1
        assert logs.curves[0].iteration == 24
        assert logs.curves[0].psnr == pytest.approx(33.5)
