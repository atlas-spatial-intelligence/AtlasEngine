import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from app import store, pipeline, mesh
from app.input_quality import check_export


def test_extract_only_and_auto_continue(monkeypatch):
    calls=[]
    monkeypatch.setattr(pipeline,'run_extract',lambda x:calls.append('extract'))
    monkeypatch.setattr(pipeline,'run_train_job',lambda x:calls.append('train'))
    monkeypatch.setattr(store,'load_meta',lambda _:SimpleNamespace(auto_reconstruct=False))
    pipeline.run_job('job');assert calls==['extract']
    calls.clear();monkeypatch.setattr(store,'load_meta',lambda _:SimpleNamespace(auto_reconstruct=True))
    pipeline.run_job('job');assert calls==['extract','train']


def test_mesh_failure_preserves_reconstruction(tmp_path,monkeypatch):
    monkeypatch.setattr(store.settings,'data_root',tmp_path)
    meta=store.create_job('test','a.bag');store.update_meta(meta.id,status=store.JobStatus.ready)
    mesh.run_mesh(meta.id)
    result=store.load_meta(meta.id)
    assert result.status==store.JobStatus.ready
    assert result.mesh['status']=='failed'
    assert '坐标' in result.mesh['error'] or 'coordinate_frame' in result.mesh['error']


def export_fixture(tmp_path):
    d=tmp_path/'export';s=d/'sparse/0';s.mkdir(parents=True)
    (d/'images').mkdir();i=d/'info';i.mkdir()
    (i/'coordinate_frame.json').write_text('{"schema":"scanner_world_y_up_v1","status":"complete"}')
    (s/'cameras.txt').write_text('1 PINHOLE 640 480 320 320 320 240\n')
    poses=[]
    for k in range(10):
        (d/'images'/f'{k}.jpg').touch();poses.append(f'{k} 1 0 0 0 0 0 0 1 {k}.jpg\n\n')
    (s/'images.txt').write_text(''.join(poses))
    np.savetxt(i/'body_trajectory.txt',[[k,k*.1,1,0,0,0,0,1] for k in range(10)])
    (i/'depth_source.json').write_text(json.dumps({'source':'fast_livo_imu_deskewed_packets','images':10,'time_residual_sec':{'max':.04}}))
    return d


def test_quality_checks_correspondence_and_clock(tmp_path):
    d=export_fixture(tmp_path)
    assert check_export(tmp_path)['passed']
    (d/'images/3.jpg').unlink()
    with pytest.raises(ValueError,match='对应'):check_export(tmp_path)
    (d/'images/3.jpg').touch()
    p=d/'info/depth_source.json';r=json.loads(p.read_text());r['time_residual_sec']['max']=.2;p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='时间'):check_export(tmp_path)
    assert not json.loads((d/'info/input_quality.json').read_text())['passed']


def test_upload_persists_opt_out_and_default_auto(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import jobs
    monkeypatch.setattr(store.settings,'data_root',tmp_path)
    calls=[];monkeypatch.setattr(jobs.worker,'enqueue',lambda *x:calls.append(x) or True)
    client=TestClient(app)
    auto=client.post('/api/jobs',files={'file':('test.bag',b'bag')})
    assert auto.status_code==200 and auto.json()['auto_reconstruct'] is True
    manual=client.post('/api/jobs',files={'file':('test.bag',b'bag')},data={'auto_reconstruct':'false'})
    assert manual.status_code==200 and manual.json()['auto_reconstruct'] is False
    assert len(calls)==2


def test_auto_quality_requires_retained_preflight(tmp_path):
    export_fixture(tmp_path)
    with pytest.raises(ValueError,match='预检'):check_export(tmp_path,require_preflight=True)
    (tmp_path/'sensor_preflight.json').write_text('{"passed":true,"checks":{"imu_time_correction":"checked"}}')
    report=check_export(tmp_path,require_preflight=True)
    assert report['checks']['sensors']['imu_time_correction']=='checked'


@pytest.mark.parametrize('publishes_output', [False, True])
def test_mesh_subprocess_must_publish_output_and_preserve_gaussians(tmp_path, monkeypatch, publishes_output):
    monkeypatch.setattr(store.settings, 'data_root', tmp_path)
    meta = store.create_job('mesh', 'a.bag')
    root = store.job_dir(meta.id)
    export_fixture(root)
    model = root/'model/model.ply'
    model.write_text('trained Gaussian model')
    store.update_meta(meta.id, status=store.JobStatus.ready, ply_path='model/model.ply')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if publishes_output:
            output = root/'model/mesh/scene_mesh.ply'
            output.parent.mkdir(parents=True)
            output.touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(mesh.subprocess, 'run', run)
    mesh.run_mesh(meta.id)
    result = store.load_meta(meta.id)
    assert len(calls) == 1 and calls[0][1].endswith('scripts/export_lidar_mesh.py')
    assert result.status == store.JobStatus.ready
    assert model.read_text() == 'trained Gaussian model'
    assert result.mesh['status'] == ('ready' if publishes_output else 'failed')


def test_mesh_retry_requires_model_and_uses_shared_queue(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import jobs
    monkeypatch.setattr(store.settings, 'data_root', tmp_path)
    monkeypatch.setattr(jobs.worker, 'is_active', lambda _: False)
    calls = []
    monkeypatch.setattr(jobs.worker, 'enqueue', lambda *args: calls.append(args) or True)
    meta = store.create_job('mesh', 'a.bag')
    client = TestClient(app)
    assert client.post(f'/api/jobs/{meta.id}/mesh').status_code == 400
    (store.job_dir(meta.id)/'model/model.ply').touch()
    store.update_meta(meta.id, status=store.JobStatus.ready, ply_path='model/model.ply')
    assert client.post(f'/api/jobs/{meta.id}/mesh').status_code == 200
    assert calls == [(meta.id, 'mesh')]
