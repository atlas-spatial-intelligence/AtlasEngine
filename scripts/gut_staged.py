"""Coarse-to-fine density control for the LiDAR-backed pinhole/EWA trainer."""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from gsplat.strategy.ops import _update_param_with_optimizer, duplicate

from gut_bounds import outside_torch, surface_alpha_samples
from gut_densification import GutDefaultStrategy
from gut_refinement import AuditedGutStrategy, accumulate_error_pair, detail_deficit


REFERENCE_TILE = 16
NEW_SURFACE_ALPHA = .1
COVERAGE_TARGET = .9


def detail_boundary(epochs, views, refine_every):
    """Last coverage round. The next round consumes a full window of detail statistics."""
    return math.ceil(epochs * views / refine_every) * refine_every


def lidar_pixels(cached, camera, name, seed, mask, maximum=2048):
    depth = np.asarray(cached['depth'], dtype=np.float32)
    if depth.shape != (camera['h'], camera['w']):
        raise ValueError('Densification LiDAR cache resolution mismatch')
    valid = np.asarray(cached['valid'], dtype=bool)
    if valid.shape != depth.shape:
        raise ValueError('Densification LiDAR cache validity shape mismatch')
    valid = valid & np.isfinite(depth) & (depth > .1) & (depth < 80)
    if mask is not None:
        valid &= ~mask
    ids = surface_alpha_samples({'valid': valid}, camera, name, seed, maximum)
    return ids, depth.ravel()[ids]


def depth_tolerance(depth):
    return (depth * .02).clamp_min(.05)


def backproject(frame, ids, depths):
    """COLMAP intrinsics and gsplat pixel centres, metric camera Z."""
    width = frame['camera']['w']
    row, col = ids // width, ids % width
    intrinsics, view = frame['K'][0], frame['view'][0]
    x = (col + .5 - intrinsics[0, 2]) * depths / intrinsics[0, 0]
    y = (row + .5 - intrinsics[1, 2]) * depths / intrinsics[1, 1]
    rotation = view[:3, :3]
    centre = -view[:3, 3] @ rotation
    return torch.stack((x, y, depths), dim=-1) @ rotation + centre, centre


@torch.no_grad()
def surface_weights(info, ids, total_alpha, target_z):
    """Upper bounds on the blend weight near and in front of each LiDAR sample."""
    from gsplat.cuda._wrapper import (
        build_sparse_tile_layout,
        isect_tiles_sparse,
        rasterize_top_contributing_gaussian_ids_sparse,
    )

    width, height = info['width'], info['height']
    # Small sparse tiles keep the top-32 contributor kernel within shared
    # memory limits even when the RGB pass used larger tiles.
    tile = 4
    tw, th = math.ceil(width / tile), math.ceil(height / tile)
    pixels = torch.stack((ids // width, ids % width), dim=-1).int()
    image_ids = torch.zeros_like(ids, dtype=torch.int32)
    active, mask, pixel_mask, cumsum, order = build_sparse_tile_layout(pixels, image_ids, 1, tile, tw, th)
    offsets, flatten = isect_tiles_sparse(
        info['means2d'], info['radii'], info['depths'], mask, active, 1, tile, tw, th,
    )
    contributors, weights = rasterize_top_contributing_gaussian_ids_sparse(
        info['means2d'], info['conics'], info['opacities'], active, offsets, flatten, pixel_mask, cumsum, order,
        width, height, tile, tw, th, 32,
    )
    weight = weights.masked_fill(contributors < 0, 0)
    dz = info['depths'][0, contributors.clamp_min(0).long()] - target_z[:, None]
    tolerance = depth_tolerance(target_z)[:, None]
    # All contributors beyond the top 32 might be on the surface or occlude it.
    # Count that uncertainty against adding a point in either test.
    omitted = (total_alpha - weight.sum(dim=1)).clamp_min(0)
    near = (weight * (dz.abs() <= tolerance)).sum(dim=1)
    front = (weight * (dz < -tolerance)).sum(dim=1)
    return near + omitted, front + omitted


def take_best(scores, allowed, limit):
    if not limit:
        return allowed.new_empty(0, dtype=torch.long)
    ids = allowed.nonzero(as_tuple=True)[0]
    if len(ids) > limit:
        ids = ids[torch.topk(scores[ids], limit).indices]
    return ids


def best_per_cell(scores, groups, num_cells):
    strongest = scores.new_full((num_cells,), -torch.inf).scatter_reduce_(0, groups, scores, 'amax')
    ids = torch.arange(len(scores), device=scores.device)
    tied = torch.where(scores == strongest[groups], ids, len(ids))
    return groups.new_full((num_cells,), len(ids)).scatter_reduce_(0, groups, tied, 'amin')


@torch.no_grad()
def coverage_observation(frame, target, alpha, info, voxel, colour_transform=None):
    ids, depth = frame['densify_ids'], frame['densify_z']
    if not len(ids):
        return None
    near, front = surface_weights(info, ids, alpha.reshape(-1)[ids], depth)
    valid = (near < COVERAGE_TARGET) & (front < .2)
    if not bool(valid.any()):
        return None
    ids, depth = ids[valid], depth[valid]
    xyz, centre = backproject(frame, ids, depth)
    rgb = target.reshape(-1, 3)[ids]
    if colour_transform is not None:
        if colour_transform.ndim == 2:  # undo the view's affine colour transform for SH initialization
            rgb = (rgb - colour_transform[:, 3]) @ torch.linalg.pinv(colour_transform[:, :3]).T
        else:
            rgb = rgb / colour_transform.clamp_min(.1)
    score = COVERAGE_TARGET - near[valid]
    cells, groups = torch.unique((xyz / voxel).floor().long(), dim=0, return_inverse=True)
    picked = best_per_cell(score, groups, len(cells))
    if len(picked) > 256:
        picked = picked[torch.topk(score[picked], 256).indices]
    return torch.cat((xyz[picked], rgb[picked].clamp(0, 1), score[picked, None],
                      centre.expand(len(picked), 3)), dim=-1).cpu()


def occupied_cells(cells, means, voxel):
    lo, hi = cells.amin(dim=0), cells.amax(dim=0)
    size = hi - lo + 1

    def key(c):
        shifted = c - lo
        return (shifted[:, 0] * size[1] + shifted[:, 1]) * size[2] + shifted[:, 2]

    other = (means / voxel).floor().long()
    within = (other >= lo).all(dim=1) & (other <= hi).all(dim=1)
    occupied = torch.sort(key(other[within])).values
    if not len(occupied):
        return torch.zeros(len(cells), dtype=torch.bool, device=cells.device)
    query = key(cells)
    position = torch.searchsorted(occupied, query).clamp_max(len(occupied) - 1)
    return occupied[position] == query


@torch.no_grad()
def select_surface_seeds(packets, means, voxel, limit, keep=None, relax=None, stats=None):
    """relax (trainer-staged-v8 --coverage-relax-surfaces): xyz -> bool; a cell it accepts may get a seed although it
    already holds a Gaussian centre (the two-position confirmation of too little surface weight still applies)."""
    if not packets or not limit:
        return means.new_empty((0, 6)), 0
    rows = torch.cat(packets).to(means.device)
    cells, groups = torch.unique((rows[:, :3] / voxel).floor().long(), dim=0, return_inverse=True)
    origins = rows[:, 7:].contiguous()
    destinations = groups[:, None].expand_as(origins)
    lo = rows.new_full(cells.shape, torch.inf).scatter_reduce_(0, destinations, origins, 'amin')
    hi = rows.new_full(cells.shape, -torch.inf).scatter_reduce_(0, destinations, origins, 'amax')
    # Two different images from effectively the same pose cannot confirm a hole.
    eligible = (hi - lo).norm(dim=1) >= .03
    best = best_per_cell(rows[:, 6], groups, len(cells))
    occupied = occupied_cells(cells, means, voxel)
    if relax is not None:
        relaxed = occupied & eligible & relax(rows[best, :3])
        if stats is not None:
            stats['coverage_relaxed'] = int(relaxed.sum())
        occupied &= ~relaxed
    eligible &= ~occupied
    if keep is not None:
        eligible &= keep(rows[best, :3])
    chosen = take_best(rows[best, 6], eligible, limit)
    return rows[best[chosen], :6], int(eligible.sum())


def reference_view(frame, pred, target, alpha, rendered_z, sigma):
    """One fixed camera and its tile errors, independent of splat identity."""
    valid = (alpha >= .5) & (rendered_z > .1) & torch.isfinite(rendered_z)
    if frame.get('mask') is not None:
        valid &= ~frame['mask']

    def pool(image):
        return F.avg_pool2d(image[None, None], REFERENCE_TILE, ceil_mode=True, count_include_pad=False)[0, 0]

    support = pool(valid.float())
    depth = pool(torch.where(valid, rendered_z, 0)) / support.clamp_min(1e-6)
    deficit = detail_deficit(torch.where(valid[..., None], pred, target), target, sigma).clamp_min(0)
    score = pool(deficit * valid) / support.clamp_min(1e-6)
    return frame['view'][0], frame['K'][0], frame['camera']['w'], frame['camera']['h'], score, depth.masked_fill(support < .75, 0)


def reference_tiles(views, xyz):
    """Pick the two strongest valid fixed tiles for each parent before growth."""
    if len(views) < 2:
        return xyz.new_full((len(xyz), 2), -1, dtype=torch.int32), xyz.new_zeros((len(xyz), 2)), xyz.new_zeros((len(xyz), 2))
    keys, values, depths = [], [], []
    offset = 0
    for view, intrinsics, width, height, score, depth in views:
        camera_xyz = xyz @ view[:3, :3].T + view[:3, 3]
        projected = camera_xyz @ intrinsics.T
        z = camera_xyz[:, 2]
        u, v = (projected[:, :2] / z.clamp_min(.1)[:, None]).T
        h, w = score.shape
        tiles = (v / REFERENCE_TILE).floor().long().clamp(0, h - 1) * w
        tiles += (u / REFERENCE_TILE).floor().long().clamp(0, w - 1)
        tile_z = depth.flatten()[tiles]
        valid = ((z > .1) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
                 & (tile_z > 0) & ((tile_z - z).abs() <= depth_tolerance(z)))
        keys.append(torch.where(valid, tiles + offset, -1).int())
        values.append(torch.where(valid, score.flatten()[tiles], -torch.inf))
        depths.append(z)
        offset += score.numel()
    errors, order = torch.stack(values, dim=1).topk(2, dim=1)
    return (torch.stack(keys, dim=1).gather(1, order),
            errors.masked_fill(~torch.isfinite(errors), 0),
            torch.stack(depths, dim=1).gather(1, order))


def matched_progress(views, keys, before, expected_z):
    key = keys.clamp_min(0).long()
    error = torch.cat([view[-2].flatten() for view in views])[key]
    depth = torch.cat([view[-1].flatten() for view in views])[key]
    comparable = ((keys >= 0) & (depth > 0) & ((depth - expected_z).abs() <= depth_tolerance(expected_z))).all(dim=1)
    previous = before.mean(dim=1)
    improved = previous - error.mean(dim=1) > (previous * .05).clamp_min(.001)
    return comparable, improved


@torch.no_grad()
def append_surface_seeds(params, optimizers, state, rows, voxel):
    count = len(rows)
    quats = rows.new_zeros((count, 4))
    quats[:, 0] = 1
    initial = {
        'means': rows[:, :3],
        'quats': quats,
        'scales': rows.new_full((count, 3), math.log(voxel * .6)),
        'opacities': rows.new_full((count, *params['opacities'].shape[1:]),
                                   math.log(NEW_SURFACE_ALPHA / (1 - NEW_SURFACE_ALPHA))),
        'sh0': ((rows[:, 3:6] - .5) / .28209479177387814)[:, None, :],
        'shN': rows.new_zeros((count, *params['shN'].shape[1:])),
    }

    def append(name, param):
        return torch.nn.Parameter(torch.cat((param, initial[name].to(param))), requires_grad=param.requires_grad)

    _update_param_with_optimizer(
        append, lambda _, tensor: torch.cat((tensor, tensor.new_zeros((count, *tensor.shape[1:])))),
        params, optimizers,
    )
    for key, tensor in state.items():
        if isinstance(tensor, torch.Tensor):
            new = tensor.new_full((count, *tensor.shape[1:]), -1 if key == 'staged_reference' else 0)
            state[key] = torch.cat((tensor, new))


class StagedGutStrategy(AuditedGutStrategy):
    """Grow LiDAR coverage first, then allocate a shared budget to detail, gradients and coverage."""

    def __init__(self, *, detail_after, coverage_voxel, grad_fraction, coverage_fraction, audit_steps=(), **kwargs):
        super().__init__(**kwargs)
        self.detail_after = detail_after
        self.coverage_voxel = coverage_voxel
        self.grad_fraction = grad_fraction
        self.coverage_fraction = coverage_fraction
        self.coverage_every = min(16, max(1, self.refine_every // 64))
        self.audit_steps = frozenset(audit_steps)
        self.reference_renderer = None
        self.free_space = None
        self.last_round = None
        # trainer-staged-v2 --large-split: a share of every round for one more choice rule (set by the trainer)
        self.large_rule = 'none'
        self.large_fraction = 0.
        self.large_threshold = 0.
        # trainer-staged-v3: --large-split-plane-only (callable xyz -> bool, set by the trainer: a LiDAR plane found by the
        # 27-voxel lookup or by SurfaceReach) and --large-split-round (s1/s2 below it -> 3DGS split, all axes / 1.6)
        self.plane_lookup = None
        self.round_ratio = 0.
        # trainer-staged-v4: round split on the plane (plane_info: xyz -> (normals, centroids, has), set by the trainer)
        self.plane_info = None
        self.round_inplane = False
        self.round_revised = False
        self.round_snap = 0.
        # trainer-staged-v8: --detail-select frequency (detail-phase choice by the second-largest per-view max_k eta,
        # > 1, instead of the error score) and --coverage-relax-surfaces (coverage_relax: xyz -> bool, floor / wall
        # cells where a seed may join existing centres)
        self.detail_select = 'error'
        self.coverage_relax = None
        # trainer-staged-v10 --detail-select sad: SADGS view-ratio rule (split / prune ratio, prune opacity)
        self.sad_split_ratio, self.sad_prune_ratio, self.sad_prune_opacity = .8, .8, .1
        # trainer-staged-v11 --sad-coverage: the SAD-GS rule (and its eta prune) also in the coverage phase, where it
        # replaces the gradient choice; LiDAR coverage seeds stay
        self.sad_coverage = False
        # trainer-staged-v12: --sad-per-axis (split / prune shares per axis, paper Sec. 3.4) and --sad-split-grad (SADGS
        # code: a split also needs the window's mean screen gradient >= this, 1e-5)
        self.sad_per_axis = False
        self.sad_split_grad = 0.
        # trainer-staged-v13 --sad-clone-size: a row chosen by the SAD-GS rule is cloned when its longest axis is at most
        # this (m; SADGS code: dense 0.001 x camera extent), split otherwise - instead of the 2 px footprint test
        self.sad_clone_size = 0.
        # trainer-staged-v14, the rest of the SADGS code: at every SAD-GS round prune opacity < sad_opacity_prune and
        # (after the first opacity reset) screen radius > sad_screen_px, then clamp opacities to <= sad_opacity_clamp;
        # absgs_every > 0: an AbsGS densification between the rounds (clone grad >= grow_grad2d below the clone size,
        # 3DGS split absgrad >= absgs_split_grad above it, prune < prune_opa, gradient statistics reset)
        self.sad_opacity_prune = 0.
        self.sad_opacity_clamp = 0.
        self.sad_screen_px = 0.
        self.absgs_every = 0
        self.absgs_split_grad = 4e-4
        # trainer-staged-v23: lightweight 0.5x SSIM-CS residual split boost
        self.ssim_boost_start = 0
        self.ssim_boost_frac = 0.0
        self.ssim_boost_quantile = 0.90
        self.ssim_boost_min_scale = 0.003
        self._ssim_kernel_cache = {}

    def is_detail(self, step):
        return step > self.detail_after

    def _update_state(self, params, state, info, packed=False):
        GutDefaultStrategy._update_state(self, params, state, info, packed)
        if self.large_rule == 'pixelgs':
            self._accumulate_pixel_gradient(params, state, info, packed)
        window = state.setdefault('staged_window', {})
        if info.get('staged_coverage') is not None:
            window.setdefault('coverage', []).append(info['staged_coverage'])
        if 'error_score' in info:
            accumulate_error_pair(state, info['error_score'], info['staged_view_index'])
            sigma = info['error_sigma']
            window['noise_total'] = window.get('noise_total', sigma.new_zeros(())).to(sigma) + sigma
            window['noise_count'] = window.get('noise_count', 0) + 1

    @torch.no_grad()
    def _accumulate_pixel_gradient(self, params, state, info, packed=False):
        """Pixel-GS (arXiv 2403.15530) gradient: sum_k pix_k |g_k| / sum_k pix_k over the views of the round, pix_k = the
        pixels the Gaussian covers in view k, so views that see it large count more and a large Gaussian whose few
        pixels pull hard in one view is not averaged away by views that barely see it. pix_k is approximated by the
        projected ellipse pi * rx * ry from gsplat's radii (3-sigma extents); the official code counts rendered pixels
        in a modified rasterizer. g_k as gsplat's grad2d (normalised to [-1, 1] screen space)."""
        if packed:
            raise ValueError('Pixel-GS accumulation supports packed=False only')
        grads = info[self.key_for_gradient].grad.clone()
        grads[..., 0] *= info['width'] / 2. * info['n_cameras']
        grads[..., 1] *= info['height'] / 2. * info['n_cameras']
        radii = info['radii']
        sel = (radii > 0).all(-1)
        ids = torch.where(sel)[1]
        pix = math.pi * radii[sel][..., 0].float() * radii[sel][..., 1].float()
        n = len(params['means'])
        if state.get('pixgs_num') is None:
            state['pixgs_num'] = params['means'].new_zeros(n)
            state['pixgs_den'] = params['means'].new_zeros(n)
        state['pixgs_num'].index_add_(0, ids, pix * grads[sel].norm(dim=-1))
        state['pixgs_den'].index_add_(0, ids, pix)

    @torch.no_grad()
    def _large_candidates(self, state, n, device):
        """(eligible, score) of the --large-split rule. screen: the round's largest 1-sigma footprint (px, the split
        footprint statistic) above the threshold. absgs: mean AbsGS homodirectional gradient. pixelgs: pixel-weighted
        gradient."""
        if self.large_rule == 'screen':
            score = state['footprint']
        elif self.large_rule == 'absgs':
            score = state['grad2d_abs'] / state['count'].clamp_min(1)
        elif self.large_rule == 'pixelgs':
            score = (state['pixgs_num'] / state['pixgs_den'].clamp_min(1e-12)) if state.get('pixgs_num') is not None \
                else torch.zeros(n, device=device)
        else:
            raise ValueError(f'Unknown large split rule {self.large_rule}')
        return score > self.large_threshold, score

    def _clear_round_statistics(self, state, step):
        super()._clear_round_statistics(state, step)
        self._clear_window(state)

    def observe_ssim_boost(self, params, state, frame, pred_fit, gt, rasterize_mode='classic'):
        """Backproject 0.5x (1 - SSIM_CS)^2 residual map into state['ssim_err_sum'/'ssim_err_cnt'] (zero grad to params)."""
        n = int(params['means'].shape[0])
        dev = params['means'].device
        if state.get('ssim_err_sum') is None or len(state['ssim_err_sum']) != n:
            state['ssim_err_sum'] = torch.zeros((n,), dtype=torch.float32, device=dev)
            state['ssim_err_cnt'] = torch.zeros((n,), dtype=torch.float32, device=dev)
        with torch.no_grad():
            x = pred_fit.detach().clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
            y = gt.detach().clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
            x2 = F.avg_pool2d(x, 2, 2)
            y2 = F.avg_pool2d(y, 2, 2)
            key = (dev, x2.dtype)
            kv = self._ssim_kernel_cache.get(key)
            if kv is None:
                r = 5
                gx = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
                k1 = torch.exp(-0.5 * (gx / 1.5) ** 2)
                k1 = (k1 / k1.sum()).to(dtype=x2.dtype)
                kv = (k1.view(1, 1, 1, -1), k1.view(1, 1, -1, 1))
                self._ssim_kernel_cache[key] = kv
            kh, k_v = kv
            def _sb(t):
                c = t.shape[1]
                out = F.conv2d(F.pad(t, (5, 5, 0, 0), mode='replicate'), kh.expand(c, -1, -1, -1), groups=c)
                return F.conv2d(F.pad(out, (0, 0, 5, 5), mode='replicate'), k_v.expand(c, -1, -1, -1), groups=c)
            mu_x = _sb(x2); mu_y = _sb(y2)
            sig_x2 = (_sb(x2 * x2) - mu_x * mu_x).clamp_min(0.0)
            sig_y2 = (_sb(y2 * y2) - mu_y * mu_y).clamp_min(0.0)
            sig_xy = _sb(x2 * y2) - mu_x * mu_y
            c2 = 0.03 ** 2
            cs = (2.0 * sig_xy + c2) / (sig_x2 + sig_y2 + c2)
            err_map = (1.0 - cs).clamp_min(0.0).mean(dim=1)[0].pow(2.0)  # [H/2, W/2]
        feat = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        feat[:, :2] = 1.0
        feat.requires_grad_(True)
        cc = frame['camera']
        K2 = frame['K'].clone()
        K2[:, :2] *= 0.5
        from gsplat import rasterization
        with torch.enable_grad():
            img = rasterization(
                params['means'].detach(), F.normalize(params['quats'].detach(), dim=-1),
                params['scales'].detach().exp(), params['opacities'].detach().sigmoid(),
                feat, frame['view'], K2, cc['w'] // 2, cc['h'] // 2,
                sh_degree=None, packed=False, render_mode='RGB', near_plane=.1, far_plane=80.,
                rasterize_mode=rasterize_mode,
            )[0]
            (img[0, ..., 0] * err_map + img[0, ..., 1]).sum().backward()
        with torch.no_grad():
            g = feat.grad
            if g is not None:
                vis = g[:, 1] > 1e-4
                if bool(vis.any()):
                    state['ssim_err_sum'][vis] += g[vis, 0] / g[vis, 1].clamp_min(1e-4)
                    state['ssim_err_cnt'][vis] += 1.0

    def _clear_window(self, state):
        state['staged_window'] = {}
        for key in ('error_s1', 'error_s2', 'pixgs_num', 'pixgs_den', 'sad_eta', 'sad_top2', 'sad_ntotal', 'sad_nhigh', 'sad_nlow',
                    'sad_nhigh3', 'sad_nlow3', 'ssim_err_sum', 'ssim_err_cnt'):
            if key in state:
                state[key].zero_()
        if 'staged_top_view' in state:
            state['staged_top_view'].fill_(-1)

    def opacity_reset(self, state, step):
        GutDefaultStrategy._clear_round_statistics(self, state, step)
        self._clear_window(state)
        if 'staged_reference' in state:
            state['staged_reference'].fill_(-1)
            state['staged_strikes'].zero_()

    def _step_post_backward(self, params, optimizers, state, step, info, packed=False, scene=None):
        super()._step_post_backward(params, optimizers, state, step, info, packed, scene)
        did_reset = (0 < step < self.refine_stop_iter and step % self.reset_every == 0
                     and (self.reset_stop is None or step < self.reset_stop))
        if did_reset:
            self.opacity_reset(state, step)
        if (self.absgs_every and self.refine_start_iter < step < self.refine_stop_iter and step % self.absgs_every == 0
                and step % self.refine_every != 0 and step % self.reset_every >= self.pause_refine_after_reset):
            self._absgs_step(params, optimizers, state, step, scene)

    @torch.no_grad()
    def _absgs_step(self, params, optimizers, state, step, scene=None):
        """trainer-staged-v14 --absgs-every: SADGS's AbsGS densification between the structure steps
        (gaussian_model.densify_and_prune): clone grad >= grow_grad2d at or below grow_scale3d x scene_scale, 3DGS split
        (two children from N(mean, Sigma), scales / 1.6) absgrad >= absgs_split_grad above it, prune opacity < prune_opa,
        then the gradient statistics restart (3DGS densification_postfix); the eta / error windows keep accumulating."""
        from gsplat.strategy.ops import duplicate, remove, split
        if state.get('grad2d') is None or state.get('count') is None:
            return
        n = len(params['means'])
        count = state['count'].clamp_min(1)
        grads = state['grad2d'] / count
        absg = state['grad2d_abs'] / count if state.get('grad2d_abs') is not None else torch.zeros_like(grads)
        small = params['scales'].detach().exp().amax(-1) <= self.grow_scale3d * state['scene_scale']
        clones = (grads >= self.grow_grad2d) & small
        splits = (absg >= self.absgs_split_grad) & ~small
        blocked = self.faint_free_mask(params)
        if blocked is not None:
            clones = clones & ~blocked
            splits = splits & ~blocked
        room = max(0, int(self.cap_max) - n)
        if int(clones.sum()) + int(splits.sum()) > room:
            if room <= 0:
                clones = torch.zeros_like(clones)
                splits = torch.zeros_like(splits)
            else:
                comb = clones | splits
                comb_score = torch.where(clones, grads / max(self.grow_grad2d, 1e-12), absg / max(self.absgs_split_grad, 1e-12))
                ids = take_best(comb_score, comb, room)
                keep_m = torch.zeros_like(clones)
                keep_m[ids] = True
                clones = clones & keep_m
                splits = splits & keep_m
        nd, ns = int(clones.sum()), int(splits.sum())
        if nd:
            duplicate(params=params, optimizers=optimizers, state=state, mask=clones, scene=scene)
        if ns:
            split(params=params, optimizers=optimizers, state=state, mask=F.pad(splits, (0, nd), value=False),
                  revised_opacity=False, scene=scene)
        faint = torch.sigmoid(params['opacities'].detach().view(-1)) < self.prune_opa
        pruned = int(faint.sum())
        if pruned:
            remove(params=params, optimizers=optimizers, state=state, mask=faint, scene=scene)
        for key in ('grad2d', 'count', 'grad2d_abs'):
            if state.get(key) is not None:
                state[key].zero_()
        self.events.append(dict(event='absgs', step=step, before=n, clones=nd, splits=ns, pruned=pruned, after=len(params['means'])))

    def _keep_surface(self, xyz):
        keep = torch.ones(len(xyz), dtype=torch.bool, device=xyz.device)
        if self.free_space is not None:
            keep &= ~self.free_space.inside(xyz)
        if self.scene_box is not None:
            keep &= ~outside_torch(xyz, self.scene_box)
        return keep

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, scene=None):
        means = params['means']
        n = len(means)
        detail = self.is_detail(step)
        budget = self._budget(state, step, n)
        if not detail:
            # Keep 20% of the initial growth headroom for the detail phase.
            early_cap = state.setdefault('staged_early_cap', min(self.cap_max, n + int(.8 * max(0, self.cap_max - n))))
            budget = min(budget, max(0, early_cap - n))
        if 'staged_birth' not in state:
            state.update(staged_birth=means.new_full((n,), -1, dtype=torch.int32),
                         staged_reference=means.new_full((n, 2), -1, dtype=torch.int32),
                         staged_before=means.new_zeros((n, 2)), staged_depth=means.new_zeros((n, 2)),
                         staged_strikes=means.new_zeros((n,), dtype=torch.int16))
        small = self._small_mask(params, state)
        gradient = self._growth_gradient(state, small)
        grad_ok = gradient > self.grow_grad2d
        sad_now = self.detail_select == 'sad' and (detail or self.sad_coverage)
        if sad_now and not detail:
            grad_ok = torch.zeros_like(grad_ok)
        if detail and self.grad_fraction == 0:
            # trainer-staged-v18: a zero gradient share means no gradient picks at all; before, spare budget (unlimited
            # with --grow-limit 0) was still handed to them below
            grad_ok = torch.zeros_like(grad_ok)
        grad_reserve = min(int(grad_ok.sum()), int(budget * self.grad_fraction))
        window = state.get('staged_window', {})
        coverage_limit = int(budget * self.coverage_fraction) if detail else budget - grad_reserve
        seeds, coverage_candidates = select_surface_seeds(
            window.get('coverage', ()), means, self.coverage_voxel, coverage_limit, self._keep_surface,
            relax=self.coverage_relax, stats=window,
        )
        remaining = budget - len(seeds)
        large_chosen = torch.zeros_like(grad_ok)
        large_candidates = 0
        if self.large_rule != 'none' and remaining > 0:
            large_ok, large_score = self._large_candidates(state, n, means.device)
            if self.plane_lookup is not None:
                large_ok &= self.plane_lookup(means.detach())
            large_candidates = int(large_ok.sum())
            large_chosen[take_best(large_score, large_ok, min(remaining, int(budget * self.large_fraction)))] = True
            remaining -= int(large_chosen.sum())
            grad_ok = grad_ok & ~large_chosen
            grad_reserve = min(grad_reserve, int(grad_ok.sum()))
        detail_ok = torch.zeros_like(grad_ok)
        score = gradient.new_zeros(n)
        references = []
        compared = stalled = 0
        frequency_candidates = 0
        if sad_now:
            # trainer-staged-v10: SADGS (arXiv 2604.28016 Sec. 3.4): split when the share of active views with
            # max_k eta > 1 exceeds the split ratio; ranked by that share (then by the count) for our budget
            total, high = state.get('sad_ntotal'), state.get('sad_nhigh')
            if total is None or len(total) != n:
                total = high = gradient.new_zeros(n)
            ratio = high / total.clamp_min(1)
            score = ratio + 1e-6 * high
            detail_ok = (total > 0) & (ratio > self.sad_split_ratio)
            high3 = state.get('sad_nhigh3')
            if self.sad_per_axis and high3 is not None and len(high3) == n:
                ratio3 = high3 / total.clamp_min(1)[:, None]          # a Gaussian splits if one of its axes qualifies
                score = ratio3.amax(-1) + 1e-6 * high3.amax(-1)
                detail_ok = (total > 0) & (ratio3 > self.sad_split_ratio).any(-1)
            if self.sad_split_grad:
                detail_ok &= state['grad2d'] / state['count'].clamp_min(1) >= self.sad_split_grad
            detail_ok &= (state['staged_birth'] < 0) | (step - state['staged_birth'] >= self.refine_every)
            detail_ok &= ~large_chosen
            frequency_candidates = int(detail_ok.sum())
        elif detail and self.detail_select == 'frequency':
            top2 = state.get('sad_top2')
            score = top2[:, 1] if top2 is not None and len(top2) == n else gradient.new_zeros(n)
            detail_ok = (score > 1) & ((state['staged_birth'] < 0) | (step - state['staged_birth'] >= self.refine_every))
            detail_ok &= ~large_chosen
            frequency_candidates = int(detail_ok.sum())
        elif detail and window.get('noise_count'):
            score = state['error_s2']
            threshold = max(self.VISIBLE, float(window['noise_total'] / window['noise_count']))
            # The second score is evidence from a second frame after the last
            # clear. Child rows cannot enter again before a full new window.
            detail_ok = ((score > threshold) & (state['footprint'] > self.NYQUIST_PX)
                         & ((state['staged_birth'] < 0) | (step - state['staged_birth'] >= self.refine_every)))
            if remaining and self.reference_renderer is not None and bool((detail_ok | grad_ok).any()):
                references = list(self.reference_renderer(params, step))
            pending = (detail_ok & (state['staged_reference'] >= 0).all(dim=1)).nonzero(as_tuple=True)[0]
            if references and len(pending):
                valid, improved = matched_progress(
                    references, state['staged_reference'][pending], state['staged_before'][pending], state['staged_depth'][pending],
                )
                measured = pending[valid]
                strikes = state['staged_strikes'][measured]
                state['staged_strikes'][measured] = torch.where(improved[valid], 0, strikes + 1)
                state['staged_reference'][measured] = -1
                compared, stalled = len(measured), int((valid & ~improved).sum())
            detail_ok &= state['staged_strikes'] < max(2, self.error_strikes)
            detail_ok &= ~large_chosen
        blocked = self.faint_free_mask(params)
        if blocked is not None:
            # trainer-staged-v16 --free-space-faint: the prune rule also bars growth (no clone / split of faint free-space rows)
            self.faint_free_blocked = getattr(self, 'faint_free_blocked', 0) + int((blocked & (grad_ok | detail_ok | large_chosen)).sum())
            grad_ok = grad_ok & ~blocked; detail_ok = detail_ok & ~blocked; large_chosen = large_chosen & ~blocked
        ssim_boost_added = 0
        if self.ssim_boost_frac > 0.0 and step >= self.ssim_boost_start and state.get('ssim_err_cnt') is not None and len(state['ssim_err_cnt']) == n:
            scnt = state['ssim_err_cnt']
            s_max_cur = params['scales'].detach().exp().amax(-1)
            opa_cur = torch.sigmoid(params['opacities'].detach().view(-1))
            s_elig = ((scnt >= 2.0) & (s_max_cur > self.ssim_boost_min_scale) & (opa_cur > 0.05)
                      & ~large_chosen & ~detail_ok
                      & ((state['staged_birth'] < 0) | (step - state['staged_birth'] >= self.refine_every)))
            if blocked is not None:
                s_elig = s_elig & ~blocked
            if bool(s_elig.any()):
                serr = state['ssim_err_sum'] / scnt.clamp_min(1.0)
                q_vals = serr[s_elig]
                q_thr = torch.quantile(q_vals, min(max(self.ssim_boost_quantile, 0.0), 0.999))
                s_hi = s_elig & (serr >= q_thr) & (serr > 1e-5)
                k_lim = max(1, int(n * self.ssim_boost_frac))
                s_ids = take_best(serr, s_hi, k_lim)
                if len(s_ids) > 0:
                    detail_ok = detail_ok.clone()
                    score = score.clone()
                    detail_ok[s_ids] = True
                    base_hi = float(score[detail_ok].amax()) if bool(detail_ok.any()) else 1.0
                    s_norm = serr[s_ids] / serr[s_ids].amax().clamp_min(1e-8)
                    score[s_ids] = torch.maximum(score[s_ids], torch.full_like(s_norm, max(base_hi, 1.0)) + s_norm)
                    ssim_boost_added = len(s_ids)
        ranked_detail = torch.where(state['staged_strikes'] > 0, score * .5, score)
        if self.split_mode == 'structure':
            # trainer-staged-v7: a structure split adds n_x n_y n_z - 1 Gaussians; budget and error_densify count new
            # Gaussians, so a chosen row costs that (a clone 1). Error-chosen rows use the footprint test, the others
            # the 3DGS size test (as --split-size-rule mixed below).
            from gut_structure import take_best_cost
            grown = (self.structure_counts(params, state).prod(-1) - 1).to(gradient.dtype)
            cost_detail = torch.where(state['footprint'] <= self.split_footprint, torch.ones_like(grown), grown) \
                if self.split_size_rule == 'mixed' else torch.where(small, torch.ones_like(grown), grown)
            if sad_now and self.sad_clone_size:
                cost_detail = torch.where(params['scales'].detach().exp().amax(-1) <= self.sad_clone_size, torch.ones_like(grown), grown)
            cost_grad = torch.where(small, torch.ones_like(grown), grown)
            pick = lambda sc, ok, lim, cost: take_best_cost(sc, ok, lim, cost)
        else:
            cost_detail = cost_grad = torch.ones_like(gradient)
            pick = lambda sc, ok, lim, cost: take_best(sc, ok, lim)
        used = lambda ids, cost: int(cost[ids].sum())
        detail_ids = pick(ranked_detail, detail_ok, min(max(0, remaining - grad_reserve), self.error_densify), cost_detail)
        detail_chosen = torch.zeros_like(grad_ok)
        detail_chosen[detail_ids] = True
        grad_ids = pick(gradient, grad_ok & ~detail_chosen,
                        min(remaining - used(detail_ids, cost_detail), grad_reserve) if detail else remaining, cost_grad)
        grad_chosen = torch.zeros_like(grad_ok)
        grad_chosen[grad_ids] = True
        spare = remaining - used(grad_ids, cost_grad) - used(detail_ids, cost_detail)
        if spare > 0:
            extra = pick(ranked_detail, detail_ok & ~(grad_chosen | detail_chosen),
                         min(spare, self.error_densify - used(detail_ids, cost_detail)), cost_detail)
            detail_chosen[extra] = True
            grad_chosen[pick(gradient, grad_ok & ~(grad_chosen | detail_chosen), spare - used(extra, cost_detail), cost_grad)] = True
        chosen = grad_chosen | detail_chosen | large_chosen
        if self.split_size_rule == 'mixed':  # error-chosen Gaussians keep the footprint test, the others the 3DGS size test
            small = torch.where(detail_chosen, state['footprint'] <= self.split_footprint, small)
        if sad_now and self.sad_clone_size:     # trainer-staged-v13: SAD-GS picks by world size
            small = torch.where(detail_chosen, params['scales'].detach().exp().amax(-1) <= self.sad_clone_size, small)
        if self.large_rule != 'none':  # --large-split choices always use the footprint test
            small = torch.where(large_chosen, state['footprint'] <= self.split_footprint, small)
        longest = params['scales'].exp().amax(-1)
        round_split = torch.zeros_like(large_chosen)
        if self.round_ratio:
            top2 = params['scales'].detach().topk(2, dim=-1).values
            round_split = large_chosen & ~small & ((top2[:, 0] - top2[:, 1]).exp() < self.round_ratio)
        clones, splits = chosen & small, chosen & ~small
        nd, ns = int(clones.sum()), int(splits.sum())
        structure_stats = {}
        if self.split_mode == 'structure' and ns:
            raw = self.structure_counts(params, state, raw=True)[splits]
            structure_stats = dict(structure_fallback=int((raw.prod(-1) == 1).sum()),
                                   structure_children=int(self.structure_counts(params, state)[splits].prod(-1).sum()))
        high_and_grad = chosen & detail_ok & grad_ok
        self.events.append(dict(
            event='grow', step=step, phase='detail' if detail else 'coverage', before=n, budget=budget,
            coverage_candidates=coverage_candidates, coverage_seeds=len(seeds),
            error_candidates=int(detail_ok.sum()), grad_candidates=int(grad_ok.sum()),
            error_executed=int(detail_chosen.sum()), grad_executed=int(grad_chosen.sum()),
            error_only=int((chosen & detail_ok & ~grad_ok).sum()), error_and_grad=int(high_and_grad.sum()),
            error_clones=int((detail_chosen & small).sum()), error_splits=int((detail_chosen & ~small).sum()),
            grad_only=int((chosen & ~detail_ok & grad_ok).sum()), duplicates=nd, splits=ns,
            matched_regions=compared, stalled_regions=stalled,
            large_candidates=large_candidates, large_executed=int(large_chosen.sum()), large_round_splits=int(round_split.sum()),
            large_round_snapped=0, large_splits=int((large_chosen & ~small).sum()), large_over_10cm=int((large_chosen & (longest > .105)).sum()),
            detail_select=self.detail_select, frequency_candidates=frequency_candidates,
            coverage_relaxed=int(window.get('coverage_relaxed', 0)),
            chosen_over_10cm=int((chosen & (longest > .105)).sum()), all_over_10cm=int((longest > .105).sum()),
            ssim_boost_added=ssim_boost_added,
            **structure_stats,
        ))
        if self.audit_path and step in self.audit_steps:
            np.savez_compressed(
                self.audit_path.with_name(f'densification-{step:06d}.npz'),
                parent_xyz=means[chosen].detach().cpu().numpy(),
                error_score=score[chosen].cpu().numpy(), gradient=gradient[chosen].cpu().numpy(),
                error_eligible=detail_ok[chosen].cpu().numpy(), gradient_eligible=grad_ok[chosen].cpu().numpy(),
                selected_by_detail=detail_chosen[chosen].cpu().numpy(), split=splits[chosen].cpu().numpy(),
                seed_xyz=seeds[:, :3].cpu().numpy(),
            )
        if nd + ns:
            if detail and references:
                keys, errors, depths = reference_tiles(references, means[chosen])
                state['staged_reference'][chosen] = keys
                state['staged_before'][chosen] = errors
                state['staged_depth'][chosen] = depths
            if nd:
                duplicate(params=params, optimizers=optimizers, state=state, mask=clones, scene=scene)
            if ns:
                self.events[-1]['large_round_snapped'] = self._split_mixed(
                    params, optimizers, state, F.pad(splits, (0, nd), value=False), F.pad(round_split, (0, nd), value=False), scene=scene)
        if len(seeds):
            append_surface_seeds(params, optimizers, state, seeds, self.coverage_voxel)
        # Both existing split implementations keep unsplit rows first, then
        # append children. A split replaces one parent with two children.
        state['staged_birth'][n - ns:] = step
        if sad_now:
            # SADGS prune: the share of active views with max_k eta < 0.1 above the prune ratio and opacity below the
            # prune opacity (paper; its code has no opacity term); rows born in this round are kept
            from gsplat.strategy.ops import remove
            total, low = state.get('sad_ntotal'), state.get('sad_nlow')
            m = len(params['means'])
            drop = torch.zeros(m, dtype=torch.bool, device=params['means'].device)
            if total is not None and len(total) == m:
                low3 = state.get('sad_nlow3')
                if self.sad_per_axis and low3 is not None and len(low3) == len(total):
                    low = (low3 / total.clamp_min(1)[:, None]).amin(-1) * total   # every axis low-frequency
                drop = ((total > 0) & (low / total.clamp_min(1) > self.sad_prune_ratio)
                        & (torch.sigmoid(params['opacities'].detach().view(-1)) < self.sad_prune_opacity)
                        & (state['staged_birth'] != step))
            self.events[-1]['sad_pruned'] = int(drop.sum())
            if self.sad_opacity_prune:      # trainer-staged-v14: SADGS densify_and_prune_structgs(min_opacity=0.1)
                faint = torch.sigmoid(params['opacities'].detach().view(-1)) < self.sad_opacity_prune
                self.events[-1]['sad_opacity_pruned'] = int((faint & ~drop).sum())
                drop |= faint
            if self.sad_screen_px and step > self.reset_every and state.get('footprint') is not None:
                # SADGS max_radii2D > 20 px after the first opacity reset (radius = 3 sigma; footprint = largest sigma in
                # px over the round); children of this round only inherit their parent's footprint and are kept
                big = (state['footprint'] * 3 > self.sad_screen_px) & (state['staged_birth'] != step)
                self.events[-1]['sad_screen_pruned'] = int((big & ~drop).sum())
                drop |= big
            if bool(drop.any()):
                remove(params=params, optimizers=optimizers, state=state, mask=drop)
            if self.sad_opacity_clamp:      # SADGS: opacities clamped to <= 0.8 after every structure step
                from gsplat.strategy.ops import reset_opa
                reset_opa(params=params, optimizers=optimizers, state=state, value=self.sad_opacity_clamp)
        self._reset_footprint(state)
        self._clear_window(state)
        self.last_round = step
        return nd, ns

    def _split_mixed(self, params, optimizers, state, splits, round_split, scene=None):
        """Split `splits`; the `round_split` rows (near-round Gaussians chosen by --large-split) with the 3DGS rule
        (two children drawn from the parent, all axes / 1.6), the rest with the configured split. Why: the long-axis
        split shrinks a round Gaussian's new longest axis only to 0.893 x its middle one (all-data/NOTES.md 'Why the
        screen-split proxy (P3) has bigger outer Gaussians'). Both ops keep the unsplit rows first and append the
        children, so after the two calls every child is at the end."""
        from gsplat.strategy.ops import split
        first = splits & ~round_split
        if bool(first.any()):
            keep = ~first
            before = len(params['means'])
            self._split(params, optimizers, state, first, scene=scene)
            appended = len(params['means']) - (before - int(first.sum()))   # 2 per parent, or n_x n_y n_z (structure)
            round_split = torch.cat((round_split[keep], round_split.new_zeros(appended)))
        if not bool(round_split.any()):
            return 0
        if self.plane_info is not None and (self.round_inplane or self.round_revised or self.round_snap):
            from gut_densification import plane_round_split
            normals, centroids, has = self.plane_info(params['means'].detach()[round_split])
            normals = normals * has[:, None].to(normals.dtype)
            return plane_round_split(params, optimizers, state, round_split, normals, centroids, inplane=self.round_inplane,
                                     revised_opacity=self.round_revised, snap_k=self.round_snap, scene=scene)
        split(params=params, optimizers=optimizers, state=state, mask=round_split, revised_opacity=self.revised_opacity, scene=scene)
        return 0

    def finish_round(self, state, step):
        if self.last_round == step and self.audit_path:
            birth = state['staged_birth']
            with self.audit_path.open('a') as stream:
                stream.write(json.dumps(dict(event='retained', step=step, surviving_children=int((birth == step).sum()),
                                             points_after_prune=len(birth))) + '\n')
