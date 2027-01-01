"""Tests of gut_lfcf.py (CPU): masks, factors, a full LFCF round, the unconditional split and the screen prune."""
import math

import pytest
import torch

import gut_lfcf as L


def make(n=6, scales=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    params = torch.nn.ParameterDict(dict(
        means=torch.nn.Parameter(torch.randn(n, 3, generator=g)),
        scales=torch.nn.Parameter(torch.log(torch.tensor(scales if scales is not None else [[.01, .02, .04]] * n))),
        quats=torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1)),
        opacities=torch.nn.Parameter(torch.zeros(n)),
        sh0=torch.nn.Parameter(torch.zeros(n, 1, 3)), shN=torch.nn.Parameter(torch.zeros(n, 15, 3))))
    optim = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}
    return params, optim


def strategy(**kw):
    base = dict(cap_max=100, grow_grad2d=2e-4, grow_scale3d=.01, gradient='means2d', refine_start_iter=10, refine_stop_iter=110,
                refine_every=10, reset_every=40, lfcf_every=2, verbose=False)
    base.update(kw)
    return L.LfcfStrategy(**base)


def state_for(s, params, n):
    st = s.initialize_state(scene_scale=1.)
    st['grad2d'] = torch.zeros(n); st['count'] = torch.zeros(n)
    s._rows(params, st)
    return st


def test_masks_follow_the_reference():
    cur = torch.tensor([1e-4, 3e-4, 3e-4, 3e-4, 3e-4])
    prev = torch.tensor([9e-4, 0., 5e-4, 3.05e-4, 2e-4])
    prev_sel = torch.tensor([True, False, True, True, True])
    expand, shrink, selected = L.lfcf_masks(cur, prev, prev_sel, 2e-4, 1e-5)
    assert selected.tolist() == [False, True, True, True, True]
    # not selected -> nothing; new -> expand; fell clearly -> shrink; fell by less than the tolerance -> expand; rose -> expand
    assert expand.tolist() == [False, True, False, True, True]
    assert shrink.tolist() == [False, False, True, False, False]


def test_depth_theta_and_weights():
    theta = L.depth_theta(torch.tensor([1., 10., 100., float('inf')]))
    assert torch.allclose(theta, torch.tensor([0., .5, 1., 1.]), atol=1e-6)
    e, s = L.scale_weights(torch.log(torch.tensor([[.04, .01, .02]])), True)
    assert torch.allclose(e, torch.tensor([[-2 / 3, 1., -1 / 3]])) and torch.allclose(s, torch.tensor([[1., 0., .5]]))
    assert abs(float(e.sum())) < 1e-6                                        # volume kept
    e, s = L.scale_weights(torch.zeros(1, 3), False)
    assert e.tolist() == [[1., 1., 1.]] and s.tolist() == [[1., 1., 1.]]


def test_lfcf_round_expands_shrinks_and_adds_a_child():
    params, optim = make(4)
    s = strategy(lfcf_cmax=1.5, lfcf_cmin=1.)
    st = state_for(s, params, 4)
    st['lfcf_grad'] = torch.tensor([3e-4, 3e-4, 1e-5, 3e-4]); st['lfcf_count'] = torch.ones(4)
    st['lfcf_prev'] = torch.tensor([0., 9e-4, 9e-4, 9e-4]); st['lfcf_prev_sel'] = torch.tensor([0., 1., 1., 1.])
    st['lfcf_depth'] = torch.tensor([1., 1., 1., 1.])                        # equal depths: theta = 0, factor = c_max
    before = params['scales'].data.exp().clone()
    dup, children = s._lfcf_round(params, optim, st, step=10)                # progress 0: full factor, child chance 1
    after = params['scales'].data.exp()
    f = 1.5
    assert torch.allclose(after[0], before[0] * torch.tensor([f, f ** (-1 / 3), f ** (-2 / 3)]), rtol=1e-5)   # expanded
    assert torch.allclose(after[2], before[2])                                                                 # untouched
    shrunk = before[1] * torch.tensor([1., (2 * f) ** -.25, (2 * f) ** -.5])
    assert torch.allclose(after[1], shrunk, rtol=1e-5) and torch.allclose(after[3], shrunk, rtol=1e-5)
    assert (dup, children) == (0, 2) and len(params['means']) == 6
    assert torch.allclose(params['scales'].data.exp()[4:], shrunk.repeat(2, 1), rtol=1e-5)       # children copy the shrunken parent
    assert not torch.allclose(params['means'].data[4:], params['means'].data[[1, 3]])            # and are displaced
    assert st['lfcf_prev'].tolist() == pytest.approx([3e-4, 3e-4, 1e-5, 3e-4, 0., 0.])
    assert st['lfcf_prev_sel'].tolist() == [1., 1., 0., 1., 1., 1.]
    assert float(st['lfcf_grad'].sum()) == 0 and all(len(v) == 6 for k, v in st.items() if isinstance(v, torch.Tensor) and v.dim())
    for o in optim.values():
        o.zero_grad()
    (params['means'].sum() + params['scales'].sum()).backward()
    for o in optim.values():
        o.step()


def test_factor_decays_to_one_at_the_end_of_the_window():
    params, optim = make(2)
    s = strategy()
    st = state_for(s, params, 2)
    st['lfcf_grad'] = torch.tensor([3e-4, 3e-4]); st['lfcf_count'] = torch.ones(2)
    st['lfcf_prev_sel'] = torch.zeros(2); st['lfcf_depth'] = torch.ones(2)
    before = params['scales'].data.clone()
    s._lfcf_round(params, optim, st, step=110)
    assert torch.allclose(params['scales'].data, before)


def test_children_respect_the_cap():
    params, optim = make(4)
    s = strategy(cap_max=5)
    st = state_for(s, params, 4)
    st['lfcf_grad'] = torch.tensor([3e-4, 4e-4, 5e-4, 6e-4]); st['lfcf_count'] = torch.ones(4)
    st['lfcf_prev'] = torch.full((4,), 9e-4); st['lfcf_depth'] = torch.ones(4)
    _, children = s._lfcf_round(params, optim, st, step=10)
    assert children == 1 and len(params['means']) == 5


def test_split_large_ignores_the_gradient_and_resets_history():
    params, optim = make(3, scales=[[.001, .001, .005], [.001, .002, .03], [.001, .001, .009]])
    s = strategy(split_large=True, lfcf_every=0)
    st = state_for(s, params, 3)
    st['lfcf_prev'] = torch.tensor([1., 2., 3.]); st['lfcf_prev_sel'] = torch.zeros(3)
    k = s._split_large(params, optim, st, step=20)                           # limit 0.01 x scene scale 1 = 1 cm
    assert k == 1 and len(params['means']) == 4
    assert float(params['scales'].data.exp().amax(-1).max()) < .03
    assert st['lfcf_prev'].tolist() == [1., 3., 0., 0.] and st['lfcf_prev_sel'].tolist() == [0., 0., 1., 1.]


def test_classic_round_marks_only_the_new_gaussians():
    params, optim = make(3, scales=[[.001, .001, .005], [.001, .002, .03], [.001, .001, .004]])
    s = strategy(lfcf_every=2)
    st = state_for(s, params, 3)
    st['grad2d'] = torch.tensor([9e-4, 9e-4, 0.]); st['count'] = torch.ones(3)
    st['lfcf_prev'] = torch.tensor([1., 2., 3.]); st['lfcf_prev_sel'] = torch.zeros(3)
    dup, split = s._grow_gs(params, optim, st, step=30)                      # 30 % (2 x 10) != 0: classic round
    assert (dup, split) == (1, 1) and len(params['means']) == 5              # clone of 0, split of 1
    assert st['lfcf_prev'].tolist() == [1., 3., 0., 0., 0.]                  # clone parent keeps its history
    assert st['lfcf_count'].tolist() == [1., 1., 0., 0., 0.]


def test_screen_prune_only_after_the_first_reset():
    params, optim = make(3)
    s = strategy(prune_screen_px=20., lfcf_every=0)
    st = state_for(s, params, 3)
    st['radii_px'] = torch.tensor([5., 50., 10.])
    assert s._prune_gs(params, optim, st, step=40) == 0 and len(params['means']) == 3
    st['radii_px'] = torch.tensor([5., 50., 10.])
    assert s._prune_gs(params, optim, st, step=50) == 1 and len(params['means']) == 2
    assert float(st['radii_px'].sum()) == 0


def test_needs_the_classic_gradient():
    with pytest.raises(ValueError):
        strategy(gradient='world')
    with pytest.raises(ValueError):
        strategy(lfcf_cmin=.5)


def test_split_large_leaves_giants_to_the_world_size_prune():
    params, optim = make(2, scales=[[.001, .002, .03], [.001, .002, .5]])      # limits: 1 cm ... 10 cm x scene scale 1
    s = strategy(split_large=True, lfcf_every=0)
    st = state_for(s, params, 2)
    assert s._split_large(params, optim, st, step=20) == 1 and len(params['means']) == 3
    assert float(params['scales'].data.exp().amax()) == pytest.approx(.5)
