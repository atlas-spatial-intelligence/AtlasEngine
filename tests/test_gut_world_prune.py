"""Tests (CPU) of the world-size prune (--size-prune-start) and the clone/split size rule (--split-size-rule)."""
import torch

import gut_densification as D
from test_gut_lfcf import make


def strategy(**kw):
    base = dict(cap_max=100, grow_grad2d=2e-4, grow_scale3d=.01, gradient='means2d', refine_start_iter=10, refine_stop_iter=110,
                refine_every=10, reset_every=1000, verbose=False)
    base.update(kw)
    return D.GutDefaultStrategy(**base)


def test_world_prune_removes_large_gaussians_from_its_start_step():
    scales = [[.01, .02, .04], [.01, .02, .60], [.01, .02, .49], [.7, .02, .04]]
    params, optim = make(4, scales)
    with torch.no_grad():
        params['opacities'].fill_(3.)                       # opaque: the opacity prune keeps all of them
    s = strategy(); s.events = []
    st = s.initialize_state(scene_scale=10.)                # gsplat's own rule (0.1 x 10 m, after the first reset) stays silent
    st['grad2d'] = torch.zeros(4); st['count'] = torch.zeros(4)
    s.world_prune = (30, .5)
    assert s._prune_gs(params, optim, st, 20) == 0 and len(params['means']) == 4      # before the start step
    assert s._prune_gs(params, optim, st, 30) == 2
    assert torch.allclose(params['scales'].exp().amax(-1), torch.tensor([.04, .49]))
    assert len(st['grad2d']) == 2 and s.world_removed == 2
    assert s.events == [dict(event='world_prune', step=30, removed=2, limit_m=.5)]
    assert s._prune_gs(params, optim, st, 40) == 0


def test_world_prune_is_off_by_default_and_keeps_one_gaussian():
    params, optim = make(2, [[.01, .02, .9], [.01, .02, .8]])
    with torch.no_grad():
        params['opacities'].fill_(3.)
    s = strategy()
    st = s.initialize_state(scene_scale=10.); st['grad2d'] = torch.zeros(2); st['count'] = torch.zeros(2)
    assert s._prune_gs(params, optim, st, 50) == 0
    s.world_prune = (0, .5)                                  # every Gaussian is too large: nothing is removed
    assert s._prune_gs(params, optim, st, 50) == 0 and len(params['means']) == 2


def test_split_size_rule():
    params, _ = make(3, [[.01, .02, .04], [.01, .02, .20], [.01, .02, .05]])
    s = strategy(split_footprint=2.)
    st = s.initialize_state(scene_scale=10.)                # 1 % of the scene scale = 10 cm
    st['footprint'] = torch.tensor([30., 1., 0.])
    assert s._small_mask(params, st).tolist() == [False, True, True]                  # footprint <= 2 px -> clone
    for rule in ('scene', 'mixed'):
        s.split_size_rule = rule
        assert s._small_mask(params, st).tolist() == [True, False, True]              # longest axis <= 10 cm -> clone
    assert strategy()._small_mask(params, st).tolist() == [True, False, True]         # no footprint tracking: scene rule as before
