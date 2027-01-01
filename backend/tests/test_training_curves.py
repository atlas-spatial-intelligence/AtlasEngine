"""The chart reads the whole training run without changing the selected log tab."""
import json

import pytest
from fastapi.testclient import TestClient

from app import store
from app.main import app


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(store.settings, "data_root", tmp_path)
    job = store.create_job("room", "room.bag")
    store.update_meta(job.id, status=store.JobStatus.ready, train_mode="v5_instant_11ep_c7")
    return TestClient(app), f"/api/jobs/{job.id}", store.job_dir(job.id)


def sample(step, psnr=25):
    return json.dumps(dict(step=step, points=12345, psnr=psnr, loss=0.05)) + "\n"


@pytest.mark.parametrize("mesh_state", ["preparing", "ready", "failed"])
def test_full_curve_independent_of_mesh_and_text_limit(scene, mesh_state):
    client, url, root = scene
    store.update_meta(root.name, mesh={"status": mesh_state})
    (root / "mesh.log").write_text("mesh output\n")
    (root / "train.log").write_text(sample(8) + "progress\n" * 230000 + sample(17050))

    curves = client.get(url + "/training-curves").json()
    assert [p["iteration"] for p in curves] == [8, 17050]
    assert curves[0] == dict(iteration=8, gs_num=12345, psnr=25, gs_loss=0.05)
    auto = client.get(url + "/logs?source=auto").json()
    assert auto["source"] == "mesh" and auto["text"] == "mesh output\n"
    assert auto["curves"] == curves
    train = client.get(url + "/logs?source=train&max_bytes=2000000").json()
    assert train["truncated"] and sample(8) not in train["text"] and train["curves"] == curves
    text_only = client.get(url + "/logs?source=train&include_curves=false").json()
    assert not text_only["curves"] and sample(17050) in text_only["text"]
    assert client.get(url + "/logs?source=mesh").json()["curves"] == []


def test_retraining_ignores_previous_run_and_refreshes_appended_samples(scene):
    client, url, root = scene
    store.update_meta(root.name, train_mode="v4_hybrid_mcmc_sad5mm", status=store.JobStatus.training)
    path = root / "train.log"
    path.write_text(sample(8) + sample(17050))
    assert len(client.get(url + "/training-curves").json()) == 2
    with path.open("a") as stream:
        stream.write(sample(4) + sample(4, 26) + sample(12, float("nan")) + sample(16) + '{"psnr":')
    data = client.get(url + "/training-curves").json()
    assert [(p["iteration"], p["psnr"]) for p in data] == [(4, 26), (16, 25)]


def test_missing_history_never_invents_a_curve(scene):
    client, url, root = scene
    (root / "mesh.log").write_text(sample(23))
    assert client.get(url + "/training-curves").json() == []
    assert client.get("/api/jobs/missing/training-curves").status_code == 404
