import hashlib
import json
from types import SimpleNamespace
import pytest
from app import gut, pipeline


@pytest.fixture(autouse=True)
def gut_defaults(monkeypatch):
    for name, value in dict(
        train_mode="3dgut_default",
        gut_depth_weight=0.3,
        gut_depth_weight_final=0.03,
        gut_depth_cache=None,
    ).items():
        monkeypatch.setattr(gut.settings, name, value)


def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(gut, "job_dir", lambda _: tmp_path)
    d = tmp_path / "export"
    (d / "sparse/0").mkdir(parents=True)
    (d / "images").mkdir()
    (d / "depths").mkdir()
    (d / "info").mkdir()
    (d / "sparse/0/cameras.txt").write_text("1 PINHOLE 64 64 40 40 32 32\n")
    for name in ["images.txt", "points3D.ply"]:
        (d / "sparse/0" / name).touch()
    (d / "sparse/0/depths.txt").write_text("# From FAST-LIVO2 deskewed scans\n")
    (d / "info/depth_source.json").write_text(
        json.dumps(dict(schema="scanner_real_depth_v1", source="fast_livo_imu_deskewed_packets"))
    )
    return d


def test_validation_rejects_synthetic_depths(tmp_path, monkeypatch):
    d = dataset(tmp_path, monkeypatch)
    assert gut.validate_dataset("job") == d
    (d / "sparse/0/depths.txt").write_text("# Synthetic map slices\n")
    with pytest.raises(ValueError, match="实测"):
        gut.validate_dataset("job")


def test_failed_pose_report_is_not_bypassed(tmp_path, monkeypatch):
    d = dataset(tmp_path, monkeypatch)
    (d / "info/camera_lidar_pose_quality.json").write_text('{"passed":false}')
    with pytest.raises(ValueError, match="位姿"):
        gut.validate_dataset("job")


def test_opt_in_depth_cache_rejects_different_scene_and_scale(tmp_path, monkeypatch):
    d = dataset(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    manifest = dict(
        schema="scanner_gut_depth_cache_v1",
        units="meters",
        depth_type="camera_z",
        scale=0.5,
        inputs={
            n: hashlib.sha256((d / "sparse/0" / n).read_bytes()).hexdigest()
            for n in ("images.txt", "cameras.txt")
        },
    )
    (cache / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(gut.settings, "gut_scale", 0.5)
    monkeypatch.setattr(gut.settings, "gut_depth_cache", cache)
    args = gut.cache_arguments(d)
    assert "--depth-cache" in args
    (d / "sparse/0/images.txt").write_text("different camera poses")
    with pytest.raises(ValueError, match="位姿"):
        gut.validate_dataset("job")
    monkeypatch.setattr(gut.settings, "gut_scale", 1.0)
    with pytest.raises(ValueError, match="分辨率"):
        gut.cache_arguments(d)


def test_worker_runs_3dgut_with_measured_lidar_depth(tmp_path, monkeypatch):
    d = dataset(tmp_path, monkeypatch)
    monkeypatch.setattr(gut, "load_meta", lambda _: SimpleNamespace(train_mode="3dgut_default"))
    monkeypatch.setattr(gut, "update_meta", lambda *a, **kw: None)
    published = []
    monkeypatch.setattr(gut, "finalize", lambda *a: published.append(a))
    calls = []

    def run_logged(cmd, env, log, on_row, label):
        calls.append(cmd)
        on_row(dict(step=1))

    monkeypatch.setattr(gut, "run_logged", run_logged)
    gut.run("job")
    assert len(calls) == 1
    train = calls[0]
    assert train[2].endswith("train_3dgut.py")
    assert "--depth-cache" not in train
    assert train[train.index("--depth-weight") + 1] == "0.3"
    assert train[train.index("--depth-weight-final") + 1] == "0.03"
    assert train[train.index("--reset-stop") + 1] == "15000"
    assert train[train.index("--grow-scale3d") + 1] == "0.003"
    assert train[train.index("--exposure-field") + 1] == "pose"
    assert train[train.index("--ssim-weight") + 1] == "0.4"
    assert train[train.index("--environment-height") + 1] == "256"
    assert len(published) == 1

    # Dense coloured cloud initialises the Gaussians when present.
    (tmp_path / "point_clouds").mkdir()
    (tmp_path / "point_clouds/full_points_colored.ply").touch()
    calls.clear()
    published.clear()
    gut.run("job")
    train = calls[-1]
    assert train[train.index("--init-cloud") + 1].endswith("point_clouds/full_points_colored.ply")
    assert train[train.index("--init-fill-distance") + 1] == "0.1"


def test_settings_defaults():
    from app.config import Settings

    defaults = Settings(_env_file=None)
    assert defaults.train_mode == "v5_instant_11ep_c7"
    assert defaults.gut_depth_cache is None
    assert defaults.gut_depth_weight == 0.3 and defaults.gut_depth_weight_final == 0.03


@pytest.mark.parametrize(
    "depth_weight,expected,absent",
    [
        (0.3, "实测 LiDAR 深度", "RGB 监督"),
        (0.0, "RGB 监督", "实测 LiDAR 深度"),
    ],
)
def test_published_label_matches_actual_loss(tmp_path, monkeypatch, depth_weight, expected, absent):
    monkeypatch.setattr(gut, "job_dir", lambda _: tmp_path)
    output = tmp_path / "run"
    output.mkdir()
    (tmp_path / "model").mkdir()
    (output / "metrics.json").write_text(
        json.dumps(dict(algorithm="3dgut_default", points=10, final_step=550, metrics=dict(PSNR=20.0, SSIM=0.8)))
    )
    (output / "config.json").write_text(json.dumps(dict(depth_weight=depth_weight)))
    (output / "provenance.json").write_text(json.dumps(dict(depth_cache=False)))
    labels = []

    def add_version(*args, **kwargs):
        labels.append(kwargs["note"])
        return SimpleNamespace(filename="model/model.ply", id="version")

    monkeypatch.setattr(gut, "add_ply_version", add_version)
    monkeypatch.setattr(gut, "update_meta", lambda *a, **kw: None)
    gut.finalize("job", output)
    assert expected in labels[0] and absent not in labels[0]


@pytest.mark.parametrize("mode", ["3dgut_mcmc", "3dgut_default"])
def test_dispatch_uses_gut(monkeypatch, mode):
    from app import store

    monkeypatch.setattr(store, "load_meta", lambda _: SimpleNamespace(train_mode=mode))
    calls = []
    monkeypatch.setattr(pipeline, "run_extract", lambda job: None)
    monkeypatch.setattr(gut, "run", lambda job: calls.append(job))
    monkeypatch.setattr(pipeline, "ensure_scene_images", lambda job: None)
    pipeline.run_train_job("job")
    assert calls == ["job"]


@pytest.mark.parametrize("mode", ["3dgut_mcmc", "3dgut_default"])
def test_api_accepts_3dgut_and_queues_correct_mode(tmp_path, monkeypatch, mode):
    from app.api import jobs
    from app import store

    monkeypatch.setattr(store.settings, "data_root", tmp_path)
    meta = store.create_job("test", "test.bag")
    root = store.job_dir(meta.id)
    sparse = root / "export/sparse/0"
    sparse.mkdir(parents=True)
    for name in ["images.txt", "cameras.txt", "points3D.ply"]:
        (sparse / name).write_text("test")
    store.update_meta(meta.id, status=store.JobStatus.extracted)
    monkeypatch.setattr(jobs.worker, "is_active", lambda _: False)
    monkeypatch.setattr(gut, "validate_dataset", lambda *_, **__: root / "export")
    calls = []
    monkeypatch.setattr(jobs.worker, "enqueue", lambda *args: calls.append(args) or True)
    result = jobs.start_train(meta.id, mode=mode)
    assert result.train_mode == mode and calls == [(meta.id, "train")]
