"""Tests (CPU) of the floor height field cut and the deep-layer opacity penalty (trainer-staged-v15, gut_floor_cut.py)."""
import numpy as np
import torch

import gut_densification as D
import gut_floor_cut as F
from gut_bounds import maintenance_prune
from test_gut_lfcf import make


def field():
    # 2 x 2 cells of 1 m from (0, 0): floor at y = 0 except cell (1, 0) at y = -0.1; cell (1, 1) unknown
    return F.FloorField(dict(origin=np.array([0., 0.], np.float32), cell=1.,
                             heights=np.array([[0., 0.], [-.1, np.nan]], np.float32)), device='cpu')


def test_depth_below_and_unknown_cells():
    f = field()
    m = torch.tensor([[.5, -.5, .5], [1.5, -.5, .5], [1.5, -.5, 1.5], [5., -2., 5.], [.5, .2, 1.5]])
    d = f.depth_below(m)
    assert torch.allclose(d[:2], torch.tensor([.5, .4])) and torch.isnan(d[2]) and torch.isnan(d[3])
    assert abs(float(d[4]) + .2) < 1e-6
    # Legacy extrap=False leaves unknown / out-of-grid cells untouched (NaN -> False)
    assert f.below(m, .45, extrap=False).tolist() == [True, False, False, False, False]
    # v23 default extrap=True provides zero-NaN extrapolated floor depth everywhere
    d_ext = f.depth_below_extrap(m)
    assert torch.isfinite(d_ext).all()
    assert abs(float(d_ext[3]) - 2.0) < 1e-6
    assert f.below(m, .35).tolist() == [True, True, True, True, False]


def test_refinement_prune_removes_deep_gaussians():
    params, optim = make(4)
    with torch.no_grad():
        params['means'].copy_(torch.tensor([[.5, -.5, .5], [.5, -.2, .5], [1.5, -.5, 1.5], [1.5, -.45, .5]]))
        params['opacities'].fill_(3.)
    s = D.GutDefaultStrategy(cap_max=100, grow_grad2d=2e-4, grow_scale3d=.01, gradient='means2d', refine_start_iter=10,
                             refine_stop_iter=110, refine_every=10, reset_every=1000, verbose=False)
    s.events = []
    st = s.initialize_state(scene_scale=10.); st['grad2d'] = torch.zeros(4); st['count'] = torch.zeros(4)
    s.floor_cut = (field(), .3)
    # With v23 zero-NaN extrapolated floor_cut, 0.5 m, 0.4-0.5 m (extrapolated cell (1,1)), and 0.35 m below are pruned; 0.2 m stays
    assert s._prune_gs(params, optim, st, 20) == 3
    assert torch.allclose(params['means'][:, 1], torch.tensor([-.2])) and s.floor_removed == 3
    assert s.events == [dict(event='floor_cut', step=20, removed=3, depth_m=.3)]


def test_maintenance_prune_extra_mask():
    params, optim = make(3)
    st = {'grad2d': torch.zeros(3), 'count': torch.zeros(3)}
    rec = maintenance_prune(params, optim, st, None, None, torch.tensor([True, False, True]))
    assert rec['flagged'] == 2 and rec['removed'] == 2 and len(params['means']) == 1


def test_deep_opacity_penalty():
    logits = torch.zeros(4, requires_grad=True)                   # opacity 0.5
    depth = torch.tensor([.2, .35, .5, float('nan')])
    visible = torch.tensor([True, True, True, False])
    loss = F.deep_opacity_penalty(logits, depth, visible, .3, .1)
    assert abs(float(loss.detach()) - (.5 * .5 + .5 * 1.) / 3) < 1e-6      # ramp weights 0, 0.5, 1; the hidden one does not count
    loss.backward()
    assert logits.grad[0] == 0 and logits.grad[3] == 0 and logits.grad[2] > logits.grad[1] > 0


class _Grid:
    """Stand-in for gut_free_space.FreeSpace: x < 0 is free space."""
    def inside(self, means):
        return means[:, 0] < 0


def test_faint_free_prune_keeps_opaque_and_occupied():
    params, optim = make(4)
    with torch.no_grad():
        params['means'].copy_(torch.tensor([[-1., 0, 0], [-1., 0, 0], [1., 0, 0], [1., 0, 0]]))
        params['opacities'].copy_(torch.tensor([-3., 3., -3., 3.]))   # 0.05, 0.95, 0.05, 0.95
    s = D.GutDefaultStrategy(cap_max=100, grow_grad2d=2e-4, grow_scale3d=.01, gradient='means2d', refine_start_iter=10,
                             refine_stop_iter=110, refine_every=10, reset_every=1000, verbose=False, prune_opa=.001)
    st = s.initialize_state(scene_scale=10.); st['grad2d'] = torch.zeros(4); st['count'] = torch.zeros(4)
    s.faint_free = (_Grid(), .1)
    assert s.faint_free_mask(params).tolist() == [True, False, False, False]
    assert s._prune_gs(params, optim, st, 20) == 1 and s.faint_free_removed == 1 and len(params['means']) == 3
