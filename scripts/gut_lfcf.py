"""EFA-GS growth for the default strategy (trainer-efa-v1, user 2026-12-01: "可以使用这个论文里的方法，不使用高频误差增密").

"Low-Frequency First: Eliminating Floating Artifacts in 3D Gaussian Splatting" (Wang et al., Cyberworlds 2025,
arXiv 2508.02493); numbers and control flow from the authors' code (github.com/jcwang-gh/EFA-GS, master, 3DGS/), which
differs from the printed formulas in places (annealing direction, depth normalisation).

Every `lfcf_every`-th refinement round is an LFCF round, the others are the unchanged clone / split rounds:
  selected   = mean screen gradient over the rounds since the last LFCF round >= grow_grad2d
  new, or not selected at the previous LFCF round          -> EXPAND
  selected again and gradient fell by more than tolerance  -> SHRINK, and with a probability add one child
  selected again, gradient did not fall                    -> EXPAND
  factor   coef**p, coef = theta*c_min + (1-theta)*c_max, theta = min-max of log(nearest camera depth) over all
           Gaussians (near -> c_max), p = (1 - progress of the refinement window)**pow
  expand   diffscale: shortest axis x f, middle x f**(-1/3), longest x f**(-2/3) (volume kept); else all axes x f
  shrink   diffscale: longest / sqrt(2f), middle / (2f)**(1/4), shortest unchanged; else all axes / sqrt(2f)
  child    probability theta*(1-lb)+lb, lb = 1 - progress; sampled from the shrunken parent, which stays
Scales are written in place (Adam moments kept, as in the reference); children start with zero moments.

Also here, both opt-in:
  split_large       every round, split every Gaussian whose longest axis exceeds grow_scale3d x scene_scale whatever its
                    gradient (user: "超过场景尺度 1% 就分裂"; the classic rule needs the gradient too), up to the
                    world-size prune limit prune_scale3d x scene_scale (those are removed by that prune instead).
  prune_screen_px   after the first opacity reset, remove Gaussians whose screen radius exceeded this many pixels in the
                    round. Off by default: in the reference code (and upstream 3DGS, issue #123) the radii are zeroed
                    before the prune mask is built, so this prune never fires there.
The world-size prune (> prune_scale3d x scene_scale after the first reset) is gsplat's DefaultStrategy prune, unchanged.
"""
import math

import torch
import torch.nn.functional as F
from gsplat.strategy.ops import duplicate, remove
from gsplat.utils import normalized_quat_to_rotmat

from gut_refinement import AuditedGutStrategy

ROWS = ('lfcf_grad', 'lfcf_count', 'lfcf_prev', 'lfcf_prev_sel', 'lfcf_depth', 'radii_px')


def lfcf_masks(cur, prev, prev_selected, threshold, tolerance):
    """(expand, shrink) masks of one LFCF round, as densify_lff of the reference."""
    selected = cur >= threshold
    again = selected & prev_selected
    decent = again & (cur <= (prev - tolerance).abs())
    return selected & ~decent, decent, selected


def depth_theta(depth):
    """Min-max of log depth over the Gaussians seen since the last LFCF round; unseen ones count as the farthest."""
    seen = torch.isfinite(depth)
    if not bool(seen.any()):
        return torch.ones_like(depth)
    log_depth = torch.where(seen, depth, depth[seen].max()).log()
    lo, hi = log_depth.min(), log_depth.max()
    return (log_depth - lo) / (hi - lo).clamp_min(1e-12)


def scale_weights(log_scales, diffscale):
    """Per-axis multipliers of the log-factor for expanding and for shrinking."""
    if not diffscale:
        one = torch.ones_like(log_scales)
        return one, one
    rank = log_scales.argsort(dim=1).argsort(dim=1)                      # 0 = shortest axis ... 2 = longest
    expand = torch.tensor([1., -1 / 3, -2 / 3], device=log_scales.device)[rank]
    shrink = torch.tensor([0., .5, 1.], device=log_scales.device)[rank]
    return expand, shrink


class LfcfStrategy(AuditedGutStrategy):
    def __init__(self, *, lfcf_every=0, lfcf_cmax=1.5, lfcf_cmin=1., lfcf_diffscale=True, lfcf_tolerance=1e-5,
                 lfcf_pow=1., lfcf_near=.2, split_large=False, prune_screen_px=0., lfcf_seed=0, **kwargs):
        super().__init__(**kwargs)
        if lfcf_every < 0 or not lfcf_cmax >= lfcf_cmin >= 1 or lfcf_tolerance < 0 or not lfcf_pow > 0 or prune_screen_px < 0:
            raise ValueError('LFCF needs lfcf_every >= 0, c_max >= c_min >= 1, tolerance >= 0, pow > 0, prune_screen_px >= 0')
        if lfcf_every and self.gradient != 'means2d':
            raise ValueError('LFCF uses the classic screen-space gradient (renderer classic)')
        self.lfcf_every = int(lfcf_every)
        self.lfcf_cmax, self.lfcf_cmin = float(lfcf_cmax), float(lfcf_cmin)
        self.lfcf_diffscale = bool(lfcf_diffscale)
        self.lfcf_tolerance, self.lfcf_pow, self.lfcf_near = float(lfcf_tolerance), float(lfcf_pow), float(lfcf_near)
        self.split_large = bool(split_large)
        self.prune_screen_px = float(prune_screen_px)
        self.lfcf_seed = int(lfcf_seed)
        self._lfcf_generator = None

    # ---- per-Gaussian rows (gsplat ops carry every tensor in `state` through duplicate / split / remove) ----
    def _rows(self, params, state):
        n, device = len(params['means']), params['means'].device
        if not isinstance(state.get('lfcf_grad'), torch.Tensor):
            for key in ROWS:
                state[key] = torch.zeros(n, device=device)
            state['lfcf_prev_sel'].fill_(1.)        # reference: everything counts as selected before the first round
            state['lfcf_depth'].fill_(float('inf'))

    def _progress(self, step):
        span = max(1, self.refine_stop_iter - self.refine_start_iter)
        return min(1., max(0., (step - self.refine_start_iter) / span))

    @torch.no_grad()
    def _update_state(self, params, state, info, packed=False):
        super()._update_state(params, state, info, packed)
        if packed:
            raise ValueError('LfcfStrategy supports packed=False only')
        self._rows(params, state)
        on_screen = (info['radii'] > 0).all(-1)                                  # [C, N]
        ids = torch.where(on_screen)[1]
        radius = info['radii'][on_screen].amax(-1).float()
        state['radii_px'].scatter_reduce_(0, ids, radius, 'amax', include_self=True)
        if self.lfcf_every:
            depth = info['depths'][on_screen]
            near = depth > self.lfcf_near
            state['lfcf_depth'].scatter_reduce_(0, ids[near], depth[near].float(), 'amin', include_self=True)

    @staticmethod
    def _new_rows(params, uid, old_means):
        """Rows created by growth: every row except the unchanged first copy of each former Gaussian."""
        n = len(uid)
        idx = torch.arange(n, device=uid.device)
        first = torch.full((len(old_means),), n, device=uid.device, dtype=torch.long).scatter_reduce(0, uid, idx, 'amin')
        unchanged = (params['means'].detach() == old_means[uid]).all(-1)
        return ~(unchanged & (idx == first[uid]))

    def _fresh(self, state, new):
        """A new Gaussian has no history: it is expanded the first time it is selected (reference: prev = 0)."""
        state['lfcf_prev'][new] = 0.
        state['lfcf_prev_sel'][new] = 1.
        state['lfcf_grad'][new] = 0.
        state['lfcf_count'][new] = 0.

    def _tracked(self, params, state, grow):
        """Run a growth function and reset the LFCF history of the Gaussians it created."""
        n = len(params['means'])
        old_means = params['means'].detach().clone()
        state['lfcf_uid'] = torch.arange(n, device=old_means.device)
        try:
            out = grow()
        finally:
            uid = state.pop('lfcf_uid')
        self._fresh(state, self._new_rows(params, uid, old_means))
        return out

    @torch.no_grad()
    def _lfcf_round(self, params, optimizers, state, step, scene=None):
        n, device = len(params['means']), params['means'].device
        cur = torch.nan_to_num(state['lfcf_grad'] / state['lfcf_count'], nan=0., posinf=0., neginf=0.)
        expand, shrink, selected = lfcf_masks(cur, state['lfcf_prev'], state['lfcf_prev_sel'] > .5, self.grow_grad2d, self.lfcf_tolerance)
        theta = depth_theta(state['lfcf_depth'])
        remaining = 1. - self._progress(step)
        log_factor = (theta * self.lfcf_cmin + (1 - theta) * self.lfcf_cmax).log() * remaining ** self.lfcf_pow
        scales = params['scales'].data
        w_expand, w_shrink = scale_weights(scales, self.lfcf_diffscale)
        scales[expand] += log_factor[expand, None] * w_expand[expand]
        scales[shrink] -= .5 * (log_factor[shrink, None] + math.log(2.)) * w_shrink[shrink]
        if self._lfcf_generator is None:
            self._lfcf_generator = torch.Generator(device=device).manual_seed(self.lfcf_seed)
        chance = theta * (1. - remaining) + remaining                       # theta*(ub-lb)+lb with ub = 1, lb = remaining
        make = shrink & (torch.rand(n, device=device, generator=self._lfcf_generator) <= chance)
        budget = self._budget(state, step, n)
        ids = make.nonzero(as_tuple=True)[0]
        if len(ids) > budget:
            ids = ids[torch.topk(cur[ids], budget).indices] if budget else ids[:0]
            make = torch.zeros_like(make); make[ids] = True
        children = int(make.sum())
        state['lfcf_prev'].copy_(cur)
        state['lfcf_prev_sel'].copy_(selected.float())
        if children:
            duplicate(params=params, optimizers=optimizers, state=state, mask=make, scene=scene)
            new = torch.arange(n, n + children, device=device)
            sigma = params['scales'].data[new].exp()
            rot = normalized_quat_to_rotmat(F.normalize(params['quats'].data[new], dim=-1))
            noise = torch.randn(children, 3, device=device, generator=self._lfcf_generator) * sigma
            params['means'].data[new] += torch.einsum('nij,nj->ni', rot, noise)
            fresh = torch.zeros(n + children, dtype=torch.bool, device=device); fresh[new] = True
            self._fresh(state, fresh)
        state['lfcf_grad'].zero_(); state['lfcf_count'].zero_()
        state['lfcf_depth'].fill_(float('inf'))
        self._reset_footprint(state)
        q = torch.tensor([.1, .5, .9], device=device)
        self.events.append(dict(event='lfcf', step=step, before=n, selected=int(selected.sum()), expanded=int(expand.sum()),
                                shrunk=int(shrink.sum()), children=children, budget=budget, remaining=remaining,
                                factor_q=(log_factor[selected].exp().quantile(q).tolist() if bool(selected.any()) else None),
                                theta_q=theta.quantile(q).tolist(), gradient_q=cur[cur > 0].quantile(q).tolist() if bool((cur > 0).any()) else None))
        return 0, children

    @torch.no_grad()
    def _split_large(self, params, optimizers, state, step, scene=None):
        n = len(params['means'])
        size = params['scales'].detach().exp().amax(-1)
        # Above the world-size prune limit a Gaussian is left for that prune (after the first reset), as in the reference;
        # splitting it would scatter thousands of children over its extent.
        large = (size > self.grow_scale3d * state['scene_scale']) & (size <= self.prune_scale3d * state['scene_scale'])
        room = max(0, self._cap(state, step, n) - n)                         # the per-round grow_limit does not apply
        ids = large.nonzero(as_tuple=True)[0]
        candidates = len(ids)
        if len(ids) > room:
            ids = ids[torch.topk(size[ids], room).indices] if room else ids[:0]
            large = torch.zeros_like(large); large[ids] = True
        k = int(large.sum())
        if k:
            self._tracked(params, state, lambda: self._split(params, optimizers, state, large, scene=scene))
        self.events.append(dict(event='split_large', step=step, before=n, splits=k, candidates=candidates,
                                limit_m=float(self.grow_scale3d * state['scene_scale'])))
        return k

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, scene=None):
        self._rows(params, state)
        if self.lfcf_every:
            state['lfcf_grad'] += state['grad2d']
            state['lfcf_count'] += state['count']
        if self.lfcf_every and step % (self.lfcf_every * self.refine_every) == 0:
            n_dup, n_split = self._lfcf_round(params, optimizers, state, step, scene=scene)
        else:
            n_dup, n_split = self._tracked(params, state, lambda: super(LfcfStrategy, self)._grow_gs(params, optimizers, state, step, scene=scene))
        if self.split_large:
            n_split += self._split_large(params, optimizers, state, step, scene=scene)
        return n_dup, n_split

    @torch.no_grad()
    def _prune_gs(self, params, optimizers, state, step, scene=None):
        self._rows(params, state)
        removed = 0
        if self.prune_screen_px and step > self.reset_every:
            big = state['radii_px'] > self.prune_screen_px
            if bool(big.any()) and not bool(big.all()):
                removed = int(big.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=big, scene=scene)
            self.events.append(dict(event='prune_screen', step=step, removed=removed, limit_px=self.prune_screen_px))
        removed += super()._prune_gs(params, optimizers, state, step, scene=scene)
        state['radii_px'].zero_()
        return removed
