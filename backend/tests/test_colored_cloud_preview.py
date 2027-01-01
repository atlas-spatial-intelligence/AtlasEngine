import numpy as np
from plyfile import PlyData, PlyElement

from app.raw_cloud import sample_colored_cloud


def test_sample_colored_cloud_strides_and_packs(tmp_path):
    n = 10_000
    data = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    data['x'] = np.arange(n); data['y'] = 1; data['z'] = 2
    data['red'] = np.arange(n) % 256; data['green'] = 7; data['blue'] = 9
    path = tmp_path / 'c.ply'
    PlyData([PlyElement.describe(data, 'vertex')], byte_order='<').write(str(path))
    payload, count, total = sample_colored_cloud(path, limit=2500)
    assert total == n and count == 2500 and len(payload) == count * 15
    xyz = np.frombuffer(payload, '<f4', count * 3).reshape(-1, 3)
    rgb = np.frombuffer(payload, np.uint8, count * 3, offset=count * 12).reshape(-1, 3)
    assert xyz[1, 0] == 4 and (xyz[:, 1:] == [1, 2]).all()
    assert rgb[1, 0] == 4 and (rgb[:, 1:] == [7, 9]).all()
