import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from scripts.export_s20_fisheye import load_calibration, project_polynomial, rigid_transform
from scripts.fit_fisheye_diagnostics import DiagnosticFit
from scripts.refine_fisheye_rig import replace_right_matrix, solve_rig, unseen_captures
from scripts.test_fisheye_rig_optimality import CachedRigResidual, solve


def test_validation_excludes_either_reused_camera_capture():
    training = SimpleNamespace(groups=[dict(left_timestamp=10., right_timestamp=10.006)])
    validation = SimpleNamespace(a=np.zeros((9, 2)), slices=[slice(0,3), slice(3,6), slice(6,9)],
                                 groups=[dict(left_timestamp=10., right_timestamp=10.05),
                                         dict(left_timestamp=9.96, right_timestamp=10.006),
                                         dict(left_timestamp=11., right_timestamp=11.006)])
    np.testing.assert_array_equal(unseen_captures(training, validation), [False]*6+[True]*3)


def test_matrix_replacement_preserves_other_calibration_bytes():
    source = ('%YAML:1.0\n---\nintrinsic: {value: 7}\nextrinsic:\n'
              '   lidar_rightcamera: !!opencv-matrix\n      rows: 4\n      cols: 4\n'
              '      dt: d\n      data: [ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 ]\n'
              'other: {value: 9}\n')
    right = np.eye(4)
    right[:3,:3] = Rotation.from_rotvec([.002, -.003, .001]).as_matrix()
    right[:3,3] = [-.1,.005,.003]
    result = replace_right_matrix(source, right)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'calibration.yaml'
        path.write_text(result)
        cal = load_calibration(path)
    np.testing.assert_allclose(rigid_transform(cal['extrinsic']['lidar_rightcamera']['data']), right, atol=1e-14)
    assert result.split('data: [')[0] == source.split('data: [')[0]
    assert result.split(']')[-1] == source.split(']')[-1]
    assert cal['intrinsic'] == {'value': 7}
    assert cal['other'] == {'value': 9}


def test_recovers_known_rig_perturbation_with_motion_and_fixed_baseline():
    rng = np.random.default_rng(20261027)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        matches = root/'matches'
        matches.mkdir()
        (root/'info').mkdir()
        p = dict(A11=800., A12=.2, A22=801., u0=600., v0=500., maxIncidentAngle=120.,
                 **{f'k{i}': 0. for i in range(2,8)})
        right = np.eye(4)
        right[:3,:3] = Rotation.from_rotvec([0,.2,0]).as_matrix()
        right[:3,3] = [-.1,.005,0]
        cal = {'intrinsic': {f'fisheye_{s}': {'projection_parameters': p} for s in ('left','right')},
               'extrinsic': {'lidar_leftcamera': {'data': np.eye(4).ravel().tolist()},
                             'lidar_rightcamera': {'data': right.ravel().tolist()}},
               'LIDAR_IMU_R': {'data': np.eye(3).ravel().tolist()}, 'LIDAR_IMU_T': [0,0,0]}
        path = root/'calibration.yaml'
        path.write_text(yaml.safe_dump(cal))
        times = np.linspace(100,101,21)
        positions = np.c_[.1*np.sin(times), .1*np.cos(times), np.zeros(len(times))]
        quats = Rotation.from_euler('y', .1*np.sin(2*times)).as_quat()
        np.savetxt(root/'info/body_trajectory.txt', np.c_[times,positions,quats])
        for i in range(8):
            uv = np.column_stack([rng.uniform(300,900,40),rng.uniform(250,750,40)])
            np.savez(matches/f'matches-{i:02d}.npz', left_uv=uv, right_uv=uv,
                     left_timestamp=100.1+i*.1, right_timestamp=100.106+i*.1)
        fit = DiagnosticFit(matches,path,root)
        known = np.array([.002,-.003,.001,.04,-.03])
        relative, _, _, _ = fit.unpack(known, 'rig')
        from scripts.check_fisheye_calibration import unproject
        rays, _ = unproject(fit.a,p)
        for group, region in zip(fit.groups,fit.slices):
            wl = fit.trajectory.at(group['left_timestamp'])
            wr = fit.trajectory.at(group['right_timestamp'])
            moving = relative @ np.linalg.inv(wr) @ wl
            xyz = rays[region]*rng.uniform(2,8,(group['count'],1))
            fit.b[region] = project_polynomial(xyz@moving[:3,:3].T+moving[:3,3],p)
        solved = solve_rig(fit)
        assert solved.success
        np.testing.assert_allclose(solved.x,known,atol=1e-6)
        recovered, _, _, _ = fit.unpack(solved.x,'rig')
        np.testing.assert_allclose(np.linalg.norm(recovered[:3,3]),fit.baseline,atol=1e-14)
        assert np.max(abs(fit.residuals(solved.x,'rig'))) < 1e-4
        cached = CachedRigResidual(fit)
        for x in (np.zeros(5), known, solved.x):
            np.testing.assert_allclose(cached(x),fit.residuals(x,'rig'),atol=1e-8,rtol=0)
        # A distant starting point should recover the same known transform.
        restarted = solve(cached,np.arange(len(fit.a)),initial=np.array([-.01,.01,-.01,-.08,.07]))
        assert restarted.success
        np.testing.assert_allclose(restarted.x,known,atol=1e-6)
