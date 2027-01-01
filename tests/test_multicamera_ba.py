"""Production rig BA: exposure geometry, all-view coverage and publication safety."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import refine_camera_rig_colmap as ba
from multicamera_colmap import similarity, write_poses


def fixture(tmp_path):
    export = tmp_path / 'export'
    (export / 'info').mkdir(parents=True)
    (export / 'images').mkdir()
    (export / 'sparse/0').mkdir(parents=True)
    cameras, frames, rows = {}, [], []
    for side, ids in [('left', [11, 12, 13]), ('right', [21, 22, 23])]:
        for index, cid in enumerate(ids):
            pose = np.eye(4)
            native = np.eye(4)
            native[0, 3] = 0 if side == 'left' else -.1
            pose[:3, :3] = Rotation.from_euler('x', index * 30, degrees=True).as_matrix()
            cameras[str(cid)] = dict(side=side, view=['front', 'up', 'down'][index],
                                    intrinsics=[100, 100, 31.5, 31.5],
                                    T_camera_lidar=(pose @ native).tolist())
    for group in range(3):
        for cid, camera in cameras.items():
            stamp = 100 + group + (0 if camera['side'] == 'left' else .006)
            body = np.eye(4)
            body[:3, 3] = [stamp - 100, group**2 * .2, .1 * group]
            row = dict(id=len(rows)+1, camera_id=int(cid), name=f'{group}_{cid}.jpg',
                       w2c=(np.array(camera['T_camera_lidar']) @ np.linalg.inv(body)).tolist())
            rows.append(row)
            frames.append(dict(name=row['name'], camera_id=int(cid), timestamp=stamp))
            (export / 'images' / row['name']).write_bytes(b'RGB bytes ' + row['name'].encode())
    rig = dict(schema='scanner_camera_rig_v1', width=64, height=64, cameras=cameras, frames=frames)
    (export / 'info/camera_rig.json').write_text(json.dumps(rig))
    write_poses(export / 'sparse/0/images.txt', rows)
    (export / 'sparse/0/cameras.txt').write_text('\n'.join(
        f'{cid} PINHOLE 64 64 100 100 31.5 31.5' for cid in cameras))
    for name in ('depths.txt', 'points3D.ply'):
        (export / 'sparse/0' / name).write_bytes(b'protected ' + name.encode())
    (export / 'info/body_trajectory.txt').write_bytes(b'protected trajectory')
    args = SimpleNamespace(export=export, work_dir=tmp_path/'work', colmap=Path('/bin/true'),
                           gpu_index=0, max_image_size=1600, max_reprojection_error=1.5,
                           max_alignment_mean=.1, max_alignment_max=.3,
                           max_rotation_correction=5., min_native_observations=20)
    return args, rows, rig


def solver(args, manifest, rig):
    rows = copy.deepcopy(manifest['rows'])
    # All non-front virtual views may lack features; native exposure is constrained.
    for row in rows:
        row['observations'] = 30 if rig['cameras'][str(row['camera_id'])]['view'] == 'front' else 0
    report = dict(position_m=dict(mean=.01, maximum=.02), rotation_deg=dict(mean=.1, maximum=.2),
                  reprojection_error_before_px=1.2, reprojection_error_after_px=.5,
                  alignment=dict(scale=1.), native_graph_components=1)
    return rows, report


def test_all_views_keep_async_headers_and_nonstandard_camera_ids(tmp_path):
    args, rows, rig = fixture(tmp_path)
    ba.atomic_text(args.export/'sparse/0/images_lio.txt', (args.export/'sparse/0/images.txt').read_text())
    manifest, _ = ba.prepare(args.export, tmp_path/'attempt')
    assert len(manifest['rows']) == 18
    groups = ba.check_native_rigs(manifest['rows'], rig)
    assert len(groups) == 6
    assert ('left', 100.) in groups and ('right', 100.006) in groups
    for row in manifest['rows']:
        target = tmp_path/'attempt/sfm-images'/row['sfm_name']
        assert not target.is_symlink()
        assert target.read_bytes() == (args.export/'images'/row['name']).read_bytes()


def test_success_preserves_lidar_and_rerun_uses_original_baseline(tmp_path):
    args, rows, rig = fixture(tmp_path)
    original = {str(p.relative_to(args.export)): p.read_bytes() for p in args.export.rglob('*') if p.is_file()}
    first = ba.refine(args, solver)
    assert first['applied'] and first['native_exposures'] == 6
    assert first['zero_observation_views'] == 12
    assert len(ba.poses(args.export/'sparse/0/images.txt')) == 18
    baseline = args.export/'sparse/0/images_lio.txt'
    assert baseline.read_bytes() == original['sparse/0/images.txt']
    # Corrupt the active poses: rerun must still start from LIO, not feed BA back in.
    (args.export/'sparse/0/images.txt').write_text('not the original pose')
    second = ba.refine(args, solver)
    assert second['applied'] and second['work_dir'] != first['work_dir']
    for path, content in original.items():
        if path != 'sparse/0/images.txt':
            assert (args.export/path).read_bytes() == content


@pytest.mark.parametrize('failure', ['reprojection', 'position', 'rotation', 'observations', 'nan', 'lost_view', 'rig', 'disconnected'])
def test_rejection_restores_complete_lio_without_touching_depth(tmp_path, failure):
    args, rows, rig = fixture(tmp_path)
    source = (args.export/'sparse/0/images.txt').read_bytes()
    depth = (args.export/'sparse/0/depths.txt').read_bytes()
    def bad_solver(*a):
        aligned, report = solver(*a)
        if failure == 'reprojection': report['reprojection_error_after_px'] = 2.
        if failure == 'position': report['position_m']['maximum'] = .31
        if failure == 'rotation': report['rotation_deg']['maximum'] = 5.1
        if failure == 'observations':
            for row in aligned: row['observations'] = 0
        if failure == 'nan': aligned[0]['w2c'][0][3] = float('nan')
        if failure == 'lost_view': aligned.pop()
        if failure == 'rig': aligned[0]['w2c'][0][3] += .01
        if failure == 'disconnected': report['native_graph_components'] = 2
        return aligned, report
    with pytest.raises(ValueError):
        ba.refine(args, bad_solver)
    assert (args.export/'sparse/0/images.txt').read_bytes() == source
    assert (args.export/'sparse/0/depths.txt').read_bytes() == depth
    assert not (args.export/'sparse/0/images_colmap_refined.txt').exists()
    report = json.loads((args.export/'info/colmap_pose_refinement.json').read_text())
    assert report['status'] == 'failed' and report['fallback'] == 'images_lio.txt'


def test_missing_virtual_view_is_rejected_before_solver(tmp_path):
    args, rows, rig = fixture(tmp_path)
    rows.pop()
    rig['frames'].pop()
    write_poses(args.export/'sparse/0/images.txt', rows)
    (args.export/'info/camera_rig.json').write_text(json.dumps(rig))
    with pytest.raises(ValueError, match='Incomplete native exposure'):
        ba.refine(args, lambda *a: pytest.fail('Must not run BA'))


def test_duplicate_virtual_view_label_cannot_overwrite_hardlinked_rgb(tmp_path):
    args, rows, rig = fixture(tmp_path)
    rig['cameras']['12']['view'] = 'front'
    (args.export/'info/camera_rig.json').write_text(json.dumps(rig))
    before = {p.name: p.read_bytes() for p in (args.export/'images').iterdir()}
    with pytest.raises(ValueError, match='Duplicate native virtual view label'):
        ba.refine(args, lambda *a: pytest.fail('Must not run BA'))
    assert before == {p.name: p.read_bytes() for p in (args.export/'images').iterdir()}


def test_similarity_rejects_stationary_or_collinear_camera_path():
    for points in [np.zeros((10, 3)), np.c_[np.arange(10), np.zeros((10, 2))]]:
        with pytest.raises(ValueError, match='Degenerate'):
            similarity(points, points)
