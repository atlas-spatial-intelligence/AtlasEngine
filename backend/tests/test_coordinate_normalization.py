from pathlib import Path
import importlib.util
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from plyfile import PlyData, PlyElement

spec=importlib.util.spec_from_file_location('normalize_coordinates',Path(__file__).resolve().parents[2]/'scripts/normalize_scene_coordinates.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_world_change_preserves_camera_projection_and_lidar_extrinsics():
    rng=np.random.default_rng(12)
    transform=np.eye(4);transform[:3,:3]=Rotation.from_euler('xyz',[.4,.6,1.3]).as_matrix();transform[:3,3]=[2,4,-1]
    camera=np.eye(4);camera[:3,:3]=Rotation.random(random_state=rng).as_matrix();camera[:3,3]=[1,2,3]
    rig=np.eye(4);rig[:3,:3]=Rotation.from_euler('x',.8).as_matrix();rig[:3,3]=[.1,.2,.3]
    lidar=np.linalg.inv(rig)@camera
    def change(pose):
        q=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
        q,t=module.transform_w2c(q,pose[:3,3],transform)
        result=np.eye(4);result[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();result[:3,3]=t
        return result
    points=rng.normal(size=(40,3))
    moved=points@transform[:3,:3].T+transform[:3,3]
    changed=change(camera)
    np.testing.assert_allclose(moved@changed[:3,:3].T+changed[:3,3],points@camera[:3,:3].T+camera[:3,3],atol=1e-12)
    np.testing.assert_allclose(changed@np.linalg.inv(change(lidar)),rig,atol=1e-12)
    row='1 1 0 0 0 1 2 3 4 img.png\n25 42 7\n'
    text=module.transform_pose_text(row,transform)
    assert text.splitlines()[1]=='25 42 7'


def test_normalization_recovery_and_no_double_transform(tmp_path,monkeypatch):
    export=tmp_path/'export';sparse=export/'sparse/0';sparse.mkdir(parents=True)
    (export/'info').mkdir()
    vertices=np.array([(1.,2.,3.,0.,0.,1.,42)],dtype=[(k,'f4') for k in ['x','y','z','nx','ny','nz']]+[('red','u1')])
    PlyData([PlyElement.describe(vertices,'vertex')]).write(str(sparse/'points3D.ply'))
    (sparse/'images.txt').write_text('1 1 0 0 0 0 0 0 1 a.png\n\n')
    (export/'info/body_trajectory.txt').write_text('10 1 2 3 0 0 0 1\n')
    (export/'depths').mkdir();(export/'depths/local.ply').write_bytes(b'local depth stays unchanged')
    T=np.array([[1,0,0,0],[0,0,1,2],[0,-1,0,0],[0,0,0,1]],float)
    report={'schema':module.SCHEMA,'status':'complete','original_to_output':T.tolist()}
    monkeypatch.setattr(module,'estimate_transform',lambda *_:report.copy())
    replace=Path.replace
    triggered=False
    def fail_mid_commit(path,target):
        nonlocal triggered
        if path.name=='images.txt' and 'staged' in path.parts and not triggered:
            triggered=True
            raise OSError('simulated interruption')
        return replace(path,target)
    monkeypatch.setattr(Path,'replace',fail_mid_commit)
    with pytest.raises(OSError):module.normalize(export,tmp_path/'log')
    assert not (export/'info/coordinate_frame.json').exists()
    module.normalize(export,tmp_path/'log')
    vertex=PlyData.read(str(sparse/'points3D.ply'))['vertex']
    np.testing.assert_allclose([vertex[k][0] for k in ['x','y','z']],[1,5,-2])
    np.testing.assert_allclose([vertex[k][0] for k in ['nx','ny','nz']],[0,1,0])
    assert vertex['red'][0]==42
    before=(sparse/'points3D.ply').read_bytes()
    module.normalize(export,tmp_path/'log')
    assert before==(sparse/'points3D.ply').read_bytes()
    assert (export/'depths/local.ply').read_bytes()==b'local depth stays unchanged'
    assert json.loads((export/'info/coordinate_frame.json').read_text())['status']=='complete'


def test_missing_gravity_fails_before_mutation(tmp_path):
    log=tmp_path/'extract.log';log.write_text('no IMU evidence')
    with pytest.raises(ValueError,match='Missing IMU gravity'):
        module.estimate_transform(tmp_path,log)
