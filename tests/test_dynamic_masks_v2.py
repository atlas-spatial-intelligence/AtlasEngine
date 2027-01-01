from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from dynamic_masks import classify, confirm_operator, generate  # noqa: E402


def inst(image, t, center, operator=False, mask=None):
    m = np.zeros((48, 64), bool) if mask is None else mask
    return dict(image=image, time=t, center=center, operator=operator, mask=m, label='person', fraction=float(m.mean()))


def test_person_seen_at_same_place_at_other_times_is_static():
    seated = [inst('a', 0., [1, 0, 1]), inst('b', 10., [1.1, 0, 1])]
    walker = [inst('c', 0., [5, 0, 5]), inst('d', 1., [5.6, 0, 5]), inst('e', 2., [6.2, 0, 5])]
    unlocated = [inst('f', 3., None)]
    all_ = seated + walker + unlocated
    classify(all_, static_radius=.5, static_gap=3.)
    assert all(i['static'] for i in seated)
    assert not any(i['static'] for i in walker)
    assert not unlocated[0]['static']                    # conservative: masked as moving


def test_operator_must_recur_in_the_same_image_region():
    lower_right = np.zeros((48, 64), bool); lower_right[30:, 40:] = True
    elsewhere = np.zeros((48, 64), bool); elsewhere[:10, :10] = True
    w2c = {f'v{i}': (np.eye(4), 1) for i in range(40)}
    lidar = SimpleNamespace(w2c=w2c)
    candidates = [inst(f'v{i}', i, None, True, lower_right) for i in range(10)] + [inst('v20', 20, None, True, elsewhere)]
    confirm_operator(candidates, lidar, min_frequency=.1)
    assert all(c['operator'] for c in candidates[:10])
    assert not candidates[-1]['operator']


def test_moving_and_operator_need_export(tmp_path):
    (tmp_path / 'images').mkdir()
    (tmp_path / 'images/a.jpg').write_bytes(b'')
    with pytest.raises(ValueError, match='export'):
        generate(tmp_path / 'images', tmp_path / 'out', categories=['moving'])
    with pytest.raises(ValueError, match='Unknown'):
        generate(tmp_path / 'images', tmp_path / 'out', categories=['sky'])
