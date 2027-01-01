import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import store, thumbnails
from app.api.jobs import get_thumbnail, get_viewer_file, to_out


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(store.settings, 'data_root', tmp_path)
    tool = tmp_path / 'splat-transform'
    tool.touch()
    monkeypatch.setattr(store.settings, 'viewer_lod_tool', tool)
    job = store.create_job('Room', 'sample.bag')
    model = tmp_path / 'model.ply'
    model.write_bytes(b'ply')
    first = store.add_ply_version(job.id, model)
    store.update_meta(job.id, status=store.JobStatus.ready, metrics={'gaussian_count': 10})
    root = store.job_dir(job.id) / 'model' / 'viewer'
    root.mkdir()
    (root / 'export.json').write_text(json.dumps({'version_id': first.id}))
    camera = dict(position=[1, 2, 3], target=[1, 2, 2], fov=75)
    (root / 'settings.json').write_text(json.dumps({'cameras': [{'initial': camera}]}))
    return job.id, model, first


def test_model_cover_is_cached_versioned_and_restorable(scene, monkeypatch):
    job_id, model, first = scene
    calls = []

    def render(cmd, **kwargs):
        calls.append(cmd)
        Path(next(x for x in cmd if x.endswith('.webp'))).write_bytes(b'RIFF....WEBPtest')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thumbnails.subprocess, 'run', render)
    assert not to_out(store.load_meta(job_id)).thumbnail_version
    with pytest.raises(HTTPException):
        get_thumbnail(job_id)
    assert not calls
    thumbnails.ensure_thumbnail(job_id)
    token = to_out(store.load_meta(job_id)).thumbnail_version
    assert token and get_thumbnail(job_id, token).media_type == 'image/webp'
    assert 'immutable' in get_thumbnail(job_id, token).headers['Cache-Control']
    assert '1,2,3' in calls[0] and str(store.resolve_ply(job_id)) in calls[0]
    store.update_meta(job_id, mesh={'status': 'ready'})
    thumbnails.ensure_thumbnail(job_id)
    assert len(calls) == 1

    store.add_ply_version(job_id, model)
    assert not to_out(store.load_meta(job_id)).thumbnail_version
    thumbnails.ensure_thumbnail(job_id)
    assert len(calls) == 2 and '1,2,3' not in calls[1]
    assert to_out(store.load_meta(job_id)).thumbnail_version != token
    with pytest.raises(HTTPException) as exc:
        get_thumbnail(job_id, token)
    assert exc.value.status_code == 404
    store.restore_ply_version(job_id, first.id)
    assert to_out(store.load_meta(job_id)).thumbnail_version == token


def test_renderer_failure_and_retraining_do_not_publish_stale_cover(scene, monkeypatch):
    job_id, _, _ = scene
    def fail(*args, **kwargs):
        raise OSError('GPU unavailable')
    monkeypatch.setattr(thumbnails.subprocess, 'run', fail)
    thumbnails.ensure_thumbnail(job_id)
    meta = store.load_meta(job_id)
    assert meta.status == store.JobStatus.ready
    assert not to_out(meta).thumbnail_version
    assert not list((store.job_dir(job_id) / 'model' / 'thumbnails').iterdir())
    store.update_meta(job_id, status=store.JobStatus.training)
    assert thumbnails.thumbnail_path(store.load_meta(job_id), store.resolve_ply(job_id)) is None


def test_preview_pairs_follow_the_ply_even_without_lod(scene, monkeypatch):
    job_id, model, first = scene
    cameras = []

    def render(cmd, **kwargs):
        if '--cameras' in cmd:
            cameras.extend(json.loads(cmd[cmd.index('--cameras') + 1]))
            output = Path(cmd[cmd.index('--output') + 1])
            for name in thumbnails.PREVIEW_FILES:
                (output / name).write_bytes(b'RIFF....WEBP' + name.encode())
        else:
            Path(next(x for x in cmd if x.endswith('.webp'))).write_bytes(b'RIFF....WEBPtest')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thumbnails.subprocess, 'run', render)
    thumbnails.ensure_thumbnail(job_id)
    assert not to_out(store.load_meta(job_id)).preview_version
    thumbnails.ensure_scene_images(job_id)
    thumbnails.ensure_scene_images(job_id)
    result = to_out(store.load_meta(job_id))
    assert result.preview_version and not result.has_viewer_lod
    assert len(cameras) == 2 and cameras[0]['target'] != cameras[1]['target']
    prefix = f'previews/{result.preview_version}/'
    for name in ['0-color.webp', '0-normal.webp', '1-color.webp', '1-normal.webp']:
        image = get_viewer_file(job_id, prefix + name)
        assert image.media_type == 'image/webp' and Path(image.path).read_bytes().endswith(name.encode())
    with pytest.raises(HTTPException):
        get_viewer_file(job_id, prefix + '../0-color.webp')

    store.add_ply_version(job_id, model)
    assert not to_out(store.load_meta(job_id)).preview_version
    with pytest.raises(HTTPException):
        get_viewer_file(job_id, prefix + '0-normal.webp')
    store.restore_ply_version(job_id, first.id)
    assert to_out(store.load_meta(job_id)).preview_version == result.preview_version


def test_incomplete_preview_does_not_replace_cover_or_expose_a_partial_pair(scene, monkeypatch):
    job_id, _, _ = scene
    cover = thumbnails.thumbnail_path(store.load_meta(job_id), store.resolve_ply(job_id))
    cover.parent.mkdir(parents=True, exist_ok=True)
    cover.write_bytes(b'RIFF....WEBPcover')

    def incomplete(cmd, **kwargs):
        output = Path(cmd[cmd.index('--output') + 1])
        (output / '0-color.webp').write_bytes(b'RIFF....WEBPtest')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thumbnails.subprocess, 'run', incomplete)
    thumbnails.ensure_scene_images(job_id)
    result = to_out(store.load_meta(job_id))
    assert result.status == store.JobStatus.ready and result.thumbnail_version
    assert not result.preview_version
    assert not thumbnails.preview_dir(cover).exists()


def test_preview_camera_and_normals_use_camera_z(monkeypatch):
    import numpy as np
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts'))
    from render_scene_previews import camera_matrices, surface_normals

    camera = dict(position=[1, 2, 3], target=[1, 2, 2], fov=75)
    view, k = camera_matrices(camera, 100, 80)
    np.testing.assert_allclose(view @ [1, 2, 2, 1], [0, 0, 1, 1])
    np.testing.assert_allclose(view @ [2, 3, 2, 1], [1, -1, 1, 1])
    alpha = np.ones((80, 100), np.float32)
    alpha[20, 20] = 0
    flat = surface_normals(np.full_like(alpha, 3.), alpha, k)
    np.testing.assert_array_equal(flat[40, 50], [128, 128, 255])
    assert not flat[20, 20].any()
    # A tilted plane has affine inverse depth and a constant camera-space normal.
    x = (np.arange(100) + .5 - k[0, 2]) / k[0, 0]
    slope = surface_normals(3. / (1 - .4 * x[None, :]) * np.ones_like(alpha), alpha, k)
    expected = (np.array([.4, 0., 1.]) / np.hypot(.4, 1.) + 1) * 127.5
    np.testing.assert_allclose(slope[40, 40], expected, atol=2)
    np.testing.assert_allclose(slope[40, 70], expected, atol=2)


def test_second_preview_uses_distant_captured_position_at_eye_level(tmp_path, monkeypatch):
    from app import gut
    sparse = tmp_path / 'sparse/0'
    sparse.mkdir(parents=True)
    (sparse / 'images.txt').write_text(''.join(
        f'{i} 1 0 0 0 {-x} {-y} 0 1 {i}.jpg\n\n'
        for i, (x, y) in enumerate([(0, 1.5), (3, 1.5), (9, 1.5), (15, .3)], start=1)))
    model = tmp_path / 'result.ply'

    def look(centers, cloud, *, centered):
        assert cloud == model and centered
        assert centers.tolist() == [[9., 1.5, 0.]]
        return centers[0].tolist(), [8., 1.5, 0.]

    monkeypatch.setattr(gut, '_open_view', look)
    first = dict(position=[0, 1.5, 0], target=[1, 1.5, 0], fov=75)
    second = gut.second_preview_camera(tmp_path, model, first)
    assert second == dict(position=[9., 1.5, 0.], target=[8., 1.5, 0.], fov=75)
