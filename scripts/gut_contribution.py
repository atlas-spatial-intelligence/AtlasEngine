"""Opt-in late pruning by contribution rank (train_3dgut.py --late-prune STEP:K,...).

The periodic pruning of the default strategy only removes dead Gaussians (opacity below 0.005). Compaction methods
prune once or twice after densification by what each Gaussian contributes to the training views instead
(Mini-Splatting arXiv 2403.14166 keeps the Gaussians that are the strongest contributor of some pixel; RadSplat arXiv
2403.13806 thresholds the largest ray contribution). Here a Gaussian is kept if, in at least one training view, it is
among the K strongest contributors (blending weight T * alpha) of at least one pixel; K = 1 is Mini-Splatting's
"intersection preserving", larger K is more conservative.

Empirical observations on multi-room indoor captures:
K = 4 removes 23-36% for -0.08 dB held-out with text and floor seams unchanged, K = 2 removes 34-49% for -0.33 dB.
The same removed share costs 0.27-0.45 dB by opacity threshold, and the summed blending weight (Mini-Splatting
importance) keeps PSNR but removes the small Gaussians that draw lettering.

The ranks come from gsplat's top-K contributor rasteriser, which evaluates the projected 2D Gaussians (with gsplat's
0.3 px dilation), not the per-ray 3D response of 3DGUT: Gaussians thinner than a pixel are over-credited, i.e. kept.
"""
import math
import time

import torch
import torch.nn.functional as F


def parse_late_prune(text):
    """'72480:4,95130:2' -> ((72480, 4), (95130, 2))."""
    pairs = []
    for item in str(text).split(','):
        if not item.strip():
            continue
        step, _, keep = item.partition(':')
        pairs.append((int(step), int(keep)))
    return tuple(pairs)


def check_late_prune(pairs, refine_stop, steps, topk):
    """Message describing what is wrong with a --late-prune schedule, or None."""
    if not pairs:
        return None
    if not 1 <= topk <= 64:
        return '--late-prune-topk must be within 1..64'
    stops = [step for step, _ in pairs]
    if stops != sorted(set(stops)):
        return '--late-prune steps must be strictly increasing'
    if stops[0] < refine_stop or stops[-1] >= steps:
        return '--late-prune steps must lie within [--refine-stop, --steps): densification has to be over'
    if any(not 1 <= keep <= topk for _, keep in pairs):
        return '--late-prune K must be within 1..--late-prune-topk'
    return None


def resume_matches(saved_pairs, pairs, step):
    """A checkpoint written at `step` has applied exactly the prunes scheduled before `step` (a prune runs at the
    start of its step). Those must match; later ones may differ, so one checkpoint can branch into several arms."""
    done = lambda items: [tuple(p) for p in items or () if p[0] < step]
    return done(saved_pairs) == done(pairs)


def contributor_tiles(meta, width, height):
    """Tile intersections for the contributor rasteriser, which supports tile sizes 4 and 16 only (the 3DGUT kernel
    uses 8 below 1080p): reuse the render's tiles when compatible, otherwise rebuild them at 16."""
    if meta['tile_size'] in (4, 16):
        return meta['tile_size'], meta['isect_offsets'], meta['flatten_ids']
    from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles
    tile = 16
    tile_width, tile_height = math.ceil(width / tile), math.ceil(height / tile)
    _, isect_ids, flatten = isect_tiles(meta['means2d'], meta['radii'], meta['depths'], tile, tile_width, tile_height,
                                        packed=False, n_images=1)
    return tile, isect_offset_encode(isect_ids, 1, tile_width, tile_height).reshape(1, tile_height, tile_width), flatten


@torch.no_grad()
def view_contributor_rank(params, frame, options, topk, colours=None):
    """Best rank (0 = strongest) each Gaussian reaches among the contributors of any pixel of one view; topk where it
    is never among the topk strongest. `options` are the renderer keyword arguments of the training render."""
    from gsplat import rasterization, rasterize_top_contributing_gaussian_ids
    c = frame['camera']
    n = len(params['means'])
    device = params['means'].device
    if colours is None:
        colours = torch.ones(n, 3, device=device)
    _, _, meta = rasterization(
        params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(), params['opacities'].sigmoid(),
        colours, frame['view'], frame['K'], c['w'], c['h'], sh_degree=None, packed=False, camera_model=c['model'],
        render_mode='RGB', near_plane=.1, far_plane=80, **options)
    tile, offsets, flatten = contributor_tiles(meta, c['w'], c['h'])
    ids, weights = rasterize_top_contributing_gaussian_ids(
        meta['means2d'], meta['conics'], meta['opacities'], offsets, flatten, c['w'], c['h'], tile, topk)
    ids = ids.reshape(-1, topk).long()
    weights = weights.reshape(-1, topk).float()
    valid = (ids >= 0) & (weights > 0)
    ids = ids % n  # dense inputs are flattened as camera * N + gaussian; one camera here
    # The K entries of a pixel are in front-to-back order: rank them by weight.
    order = weights.masked_fill(~valid, -1.).argsort(1, descending=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(topk, device=device).expand_as(order))
    return torch.full((n,), float(topk), device=device).scatter_reduce_(0, ids[valid], ranks[valid].float(), 'amin',
                                                                         include_self=True)


@torch.no_grad()
def best_contributor_rank(params, frames, options, topk):
    """Minimum of view_contributor_rank over `frames` (an iterable of pose frames: camera, view, K, distortion).
    `options(frame)` returns the renderer keyword arguments. Returns (rank [N], number of views)."""
    n = len(params['means'])
    device = params['means'].device
    rank = torch.full((n,), float(topk), device=device)
    colours = torch.ones(n, 3, device=device)
    views = 0
    for frame in frames:
        torch.minimum(rank, view_contributor_rank(params, frame, options(frame), topk, colours), out=rank)
        views += 1
    return rank, views


@torch.no_grad()
def prune_below_rank(params, optimizers, state, rank, keep_top):
    """Remove the Gaussians that never reach rank < keep_top; optimizer and strategy state rows follow. At least
    one Gaussian is kept. Returns the number removed."""
    from gsplat.strategy.ops import remove
    mask = rank >= keep_top
    if mask.all():
        mask[rank.argmin()] = False
    count = int(mask.sum())
    if count:
        remove(params=params, optimizers=optimizers, state=state, mask=mask)
    return count


@torch.no_grad()
def late_prune(params, optimizers, state, frames, options, keep_top, topk):
    """One late-pruning event: score all `frames`, prune, and return a JSON-serialisable record."""
    started = time.time()
    before = len(params['means'])
    alpha = params['opacities'].sigmoid()
    rank, views = best_contributor_rank(params, frames, options, topk)
    if not views:
        raise ValueError('Late pruning needs at least one training view')
    histogram = {('never' if k == topk else str(k + 1)): float((rank == k).float().mean() * 100) for k in range(topk + 1)}
    doomed = rank >= keep_top
    record = dict(event='late_prune', keep_top=int(keep_top), topk=int(topk), views=views, before=before,
                  best_rank_pct=histogram,
                  opacity_median_removed=float(alpha[doomed].median()) if bool(doomed.any()) else None,
                  opacity_median_kept=float(alpha[~doomed].median()) if bool((~doomed).any()) else None,
                  opacity_below_0_05_pct_before=float((alpha < .05).float().mean() * 100),
                  opacity_below_0_05_pct_kept=float((alpha[~doomed] < .05).float().mean() * 100) if bool((~doomed).any()) else None)
    removed = prune_below_rank(params, optimizers, state, rank, keep_top)
    record.update(removed=removed, remaining=len(params['means']), removed_pct=100 * removed / max(before, 1),
                  seconds=time.time() - started)
    return record


@torch.no_grad()
def behind_prune(params, optimizers, state, frames, options, candidates, keep_top, topk):
    """trainer-staged-v3 --behind-prune: like late_prune, but only `candidates` (Gaussians deep behind their LiDAR plane,
    chosen by the trainer) can be removed: those that are never among the `keep_top` strongest contributors of a pixel
    in the scored training views. Why (all-data/NOTES.md 'Gaussians behind the LiDAR surfaces'): about half of the
    deep-behind Gaussians are never seen by the training cameras (mostly above the ceiling) and only show from outside
    or from new views; the visible ones (reflections, through-glass content) are kept."""
    from gsplat.strategy.ops import remove
    started = time.time()
    before = len(params['means'])
    rank, views = best_contributor_rank(params, frames, options, topk)
    if not views:
        raise ValueError('Behind pruning needs at least one training view')
    doomed = candidates & (rank >= keep_top)
    if bool(doomed.all()):
        doomed[rank.argmin()] = False
    removed = int(doomed.sum())
    alpha = params['opacities'].sigmoid()
    record = dict(event='behind_prune', keep_top=int(keep_top), topk=int(topk), views=views, before=before,
                  candidates=int(candidates.sum()), removed=removed,
                  opacity_median_removed=float(alpha[doomed].median()) if removed else None,
                  longest_cm_median_removed=float(params['scales'][doomed].exp().amax(-1).median() * 100) if removed else None)
    if removed:
        remove(params=params, optimizers=optimizers, state=state, mask=doomed)
    record.update(remaining=len(params['means']), seconds=time.time() - started)
    return record
