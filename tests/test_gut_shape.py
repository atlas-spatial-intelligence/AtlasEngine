import math
import pytest
import torch
from gut_shape import check_shape, elongation_summary, project_scales


def test_checks():
    assert check_shape(0, 0) is None and check_shape(5, .0005) is None
    assert 'elongation' in check_shape(.5, 0) and 'thickness' in check_shape(0, -1)


def test_off_is_a_no_op():
    x = torch.randn(100, 3)
    y = x.clone()
    assert project_scales(y, 0, 0) == (0, 0) and torch.equal(x, y)


def test_elongation_cap_shortens_only_the_long_axis_on_any_axis_order():
    s = torch.tensor([[.05, .002, .001], [.001, .002, .05], [.002, .05, .001], [.01, .009, .008]]).log()
    original = s.clone()
    shortened, thickened = project_scales(s, 5., 0.)
    e = s.exp()
    assert shortened == 3 and thickened == 0
    for row in range(3):                       # the long axis is wherever it was, now 5 x the middle one
        long_axis = int(original[row].argmax())
        assert e[row, long_axis] == pytest.approx(5 * .002, rel=1e-5)
        others = [k for k in range(3) if k != long_axis]
        assert torch.equal(s[row, others], original[row, others])
    assert torch.equal(s[3], original[3])      # already round: untouched


def test_min_thickness_raises_the_thin_axes():
    s = torch.tensor([[.05, .01, 1e-6], [.03, .02, .01], [.05, 1e-5, 1e-6]]).log()
    original = s.clone()
    assert project_scales(s, 0., .0005) == (0, 2)
    assert s[0, 2].exp() == pytest.approx(.0005, rel=1e-5) and torch.equal(s[0, :2], original[0, :2])
    assert torch.equal(s[1], original[1])
    assert torch.allclose(s[2, 1:].exp(), torch.tensor([.0005, .0005]), rtol=1e-5) and s[2, 0] == original[2, 0]


def test_both_and_summary():
    torch.manual_seed(0)
    s = (torch.rand(20000, 3) * 6 - 9)
    project_scales(s, 5., .0005)
    v = s.sort(1, descending=True).values
    assert float((v[:, 0] - v[:, 1]).exp().max()) <= 5 * (1 + 1e-5)
    assert float(v[:, 2].exp().min()) >= .0005 * (1 - 1e-5)
    summary = elongation_summary(s)
    assert 1 <= summary['elongation_p50'] <= summary['elongation_p99']


def test_max_size_and_min_width():
    s = torch.tensor([[.50, .02, .001], [.03, .0002, .0001], [.0004, .0003, .0002], [.05, .01, .002]]).log()
    original = s.clone()
    shortened, thickened = project_scales(s, 0., 0., max_size=.10, min_width=.001)
    e = s.exp()
    assert shortened == 1 and thickened == 2
    assert e[0].tolist() == pytest.approx([.10, .02, .001], rel=1e-5)          # only the long axis cut
    assert e[1].tolist() == pytest.approx([.03, .001, .0001], rel=1e-5)        # needle widened, thin axis left
    assert e[2].tolist() == pytest.approx([.001, .001, .0002], rel=1e-5)       # tiny: two largest raised to the width
    assert torch.equal(s[3], original[3])


def test_max_size_keeps_axis_positions():
    s = torch.tensor([[.001, .02, .50]]).log()
    project_scales(s, 0., 0., max_size=.10)
    assert s.exp()[0].tolist() == pytest.approx([.001, .02, .10], rel=1e-5)


def test_new_checks():
    assert check_shape(0, 0, .1, .001) is None
    assert 'max-size' in check_shape(0, 0, -1, 0) and 'below' in check_shape(0, 0, .0005, .001)
