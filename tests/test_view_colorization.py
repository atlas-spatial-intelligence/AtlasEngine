import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from colorize_cloud_views import ViewColorizer, colorize  # noqa: E402

CAM = dict(w=64, h=48, fx=40., fy=40., cx=31.5, cy=23.5)


def w2c_looking_down_z(cx=0.):
    T = np.eye(4)
    T[0, 3] = -cx
    return T


def plane(n=400, z=3.):
    rng = np.random.default_rng(0)
    return np.c_[rng.uniform(-1, 1, n), rng.uniform(-.8, .8, n), np.full(n, z)]


def image(color):
    return np.full((CAM['h'], CAM['w'], 3), color, np.uint8)


def test_weighted_mean_of_views_and_gain():
    xyz = plane()
    c = ViewColorizer(xyz, device='cpu')
    c.observe(image((100, 100, 100)), CAM, w2c_looking_down_z(), 0)
    c.observe(image((200, 200, 200)), CAM, w2c_looking_down_z(), 1)
    rgb, observed = c.fuse()
    assert observed.all()
    assert np.all(np.abs(rgb.astype(int) - 150) <= 1)
    c2 = ViewColorizer(xyz, device='cpu')
    c2.observe(image((100, 100, 100)), CAM, w2c_looking_down_z(), 0, gain=np.full(3, 2.))
    assert np.all(np.abs(c2.fuse()[0].astype(int) - 200) <= 1)


def test_occluded_points_are_not_coloured():
    front = plane(300, 2.)
    back = np.array([[0., 0., 5.]])
    c = ViewColorizer(np.r_[front, back], device='cpu', cell_px=2)
    c.observe(image((50, 60, 70)), CAM, w2c_looking_down_z(), 0)
    _, observed = c.fuse()
    assert observed[:-1].mean() > .95
    assert not observed[-1]


def test_masked_pixels_are_never_sampled():
    xyz = plane()
    mask = np.zeros((CAM['h'], CAM['w']), bool)
    mask[:, :32] = True
    c = ViewColorizer(xyz, device='cpu')
    c.observe(image((10, 20, 30)), CAM, w2c_looking_down_z(), 0, mask)
    _, observed = c.fuse()
    u = 40 * xyz[:, 0] / 3 + 31.5
    assert not observed[u < 31].any() and observed[u > 33].all()


def test_top_k_robust_fusion_drops_outlier():
    xyz = plane(50)
    c = ViewColorizer(xyz, top_k=3, device='cpu')
    for i, value in enumerate((100, 102, 250)):
        c.observe(image((value,) * 3), CAM, w2c_looking_down_z(), i)
    rgb, _ = c.fuse(outlier_tolerance=20)
    assert np.all(np.abs(rgb.astype(int) - 101) <= 2)


def test_colorize_export_with_exposure_groups(tmp_path):
    (tmp_path / 'sparse/0').mkdir(parents=True)
    (tmp_path / 'images').mkdir()
    (tmp_path / 'info').mkdir()
    (tmp_path / 'sparse/0/cameras.txt').write_text(
        f"1 PINHOLE {CAM['w']} {CAM['h']} {CAM['fx']} {CAM['fy']} {CAM['cx']} {CAM['cy']}\n")
    rows, frames = [], []
    for i, (value, t) in enumerate(((90, 1.), (110, 2.))):
        name = f'{i:06d}_left_front.jpg'
        cv2.imwrite(str(tmp_path / 'images' / name), image((value,) * 3))
        rows.append(f'{i + 1} 1 0 0 0 0 0 0 1 {name}\n\n')
        frames.append(dict(image=name, image_timestamp=t))
    (tmp_path / 'sparse/0/images.txt').write_text(''.join(rows))
    (tmp_path / 'info/depth_source.json').write_text(json.dumps(dict(frames=frames)))
    result = colorize(tmp_path, plane(), device='cpu', workers=1, progress=False)
    assert result['report']['native_exposures'] == 2
    lo, hi = result['report']['exposure_gain_range']
    assert lo < 1 < hi                       # darker exposure brightened, brighter one darkened
    assert np.all(np.abs(result['rgb'].astype(int) - 100) <= 3)


def test_rejects_non_pinhole(tmp_path):
    from colorize_cloud_views import read_cameras
    p = tmp_path / 'cameras.txt'
    p.write_text('1 OPENCV_FISHEYE 10 10 1 1 1 1 0 0 0 0\n')
    with pytest.raises(ValueError):
        read_cameras(p)


def test_environment_direction_convention():
    from gut_environment import EnvironmentMap
    env = EnvironmentMap(8)
    with torch.no_grad():
        env.texture.fill_(-10)
        # Top rows = +Y (up) become bright.
        env.texture[..., :2, :] = 10
    up = env.lookup(torch.tensor([[0., 1., 0.]]))
    down = env.lookup(torch.tensor([[0., -1., 0.]]))
    assert up.min() > .9 and down.max() < .1
    K = torch.tensor([[10., 0, 4.5], [0, 10., 4.5], [0, 0, 1]])
    view = torch.eye(4)
    rays = env.rays(K, view, 10, 10)
    assert torch.allclose(rays[5, 5], torch.tensor([0.1, 0.1, 1.]) / torch.tensor([0.1, 0.1, 1.]).norm(), atol=1e-4)
    shell = env.shell(np.zeros(3), 30., 500)
    assert shell['means'].shape == (500, 3) and np.allclose(np.linalg.norm(shell['means'], axis=1), 30, atol=1e-3)
