"""Scene bounding box and size limit that stay active for the whole training (code-v10, 2026-11-25).

gsplat's DefaultStrategy removes Gaussians larger than prune_scale3d x scene_scale only at refinement steps after the
first opacity reset and before --refine-stop. With a long post-refinement phase (half of a long training schedule) and a
late prune that keeps the strongest contributors, a few hundred fully opaque Gaussians of 1.4-14 m grew there and
wrap the building ("blob" seen from outside in SuperSplat; analysis/densify-ablation/NOTES.md, 2026-11-24).

- size limit: after --refine-stop, every --size-prune-every steps remove Gaussians whose largest axis exceeds
  --size-prune-scale x scene_scale (the same rule and threshold gsplat applies during refinement).
- scene box (--scene-box x0,y0,z0,x1,y1,z1, dataset frame): initial points outside are dropped; Gaussians whose centre
  leaves the box are removed at every refinement prune and at every --size-prune-every step after --refine-stop.
  Content beyond the box is meant for the far-field layer (--background environment).
- surface alpha (2026-11-26, --surface-alpha-cache / -weight / -pixels / -start): the far-field layer showed through
  walls (sizeprune-box-env -0.34 dB, alpha < 0.99 on 17 % of the worst views' pixels). Where a LiDAR depth cache
  (build_lidar_depth.py) is valid a surface lies within range, so mean(1 - alpha) over fixed sampled pixels of each
  training image is added to the loss from --surface-alpha-start (default --refine-stop) on.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch


def parse_box(text):
    """'x0,y0,z0,x1,y1,z1' -> (lo, hi) float64 arrays, or None for an empty value."""
    if not text:
        return None
    values = [float(v) for v in str(text).split(',')]
    if len(values) != 6 or not np.isfinite(values).all():
        raise ValueError('scene box needs six finite numbers x0,y0,z0,x1,y1,z1')
    lo, hi = np.array(values[:3]), np.array(values[3:])
    if not (lo < hi).all():
        raise ValueError('scene box needs x0 < x1, y0 < y1, z0 < z1')
    return lo, hi


def outside_numpy(xyz, box):
    lo, hi = box
    return np.any((xyz < lo) | (xyz > hi), axis=1)


def outside_torch(means, box):
    lo = torch.as_tensor(box[0], dtype=means.dtype, device=means.device)
    hi = torch.as_tensor(box[1], dtype=means.dtype, device=means.device)
    return ((means < lo) | (means > hi)).any(-1)


@torch.no_grad()
def maintenance_prune(params, optimizers, state, max_scale, box, extra=None):
    """Remove Gaussians larger than max_scale (largest axis, m; None = no size test), outside box (None = no box) or
    flagged by `extra` (bool mask, e.g. trainer-staged-v15 --floor-cut). At least one Gaussian is kept.
    Returns a JSON-serialisable record."""
    from gsplat.strategy.ops import remove
    started = time.time()
    before = len(params['means'])
    s1 = params['scales'].exp().amax(-1)
    big = s1 > max_scale if max_scale is not None else torch.zeros_like(s1, dtype=torch.bool)
    out = outside_torch(params['means'], box) if box is not None else torch.zeros_like(big)
    flagged = extra if extra is not None else torch.zeros_like(big)
    mask = big | out | flagged
    if mask.all():
        mask[s1.argmin()] = False
    alpha = params['opacities'].sigmoid()
    record = dict(event='maintenance_prune', before=before, too_big=int(big.sum()), outside_box=int(out.sum()),
                  flagged=int(flagged.sum()),
                  removed=int(mask.sum()), max_scale_m=max_scale,
                  largest_removed_m=float(s1[mask].max()) if bool(mask.any()) else None,
                  opacity_median_removed=float(alpha[mask].median()) if bool(mask.any()) else None,
                  largest_kept_m=float(s1[~mask].max()))
    if mask.any():
        remove(params=params, optimizers=optimizers, state=state, mask=mask)
    record.update(remaining=len(params['means']), seconds=time.time() - started)
    return record


def surface_alpha_samples(cached, camera, name, seed, maximum):
    """Fixed pixel ids (flat, sorted) of one training image where the LiDAR cache sees a surface; at most `maximum`,
    drawn with a per-image generator so other random streams (init, densification, schedule) are unchanged."""
    valid = np.asarray(cached['valid']).astype(bool)
    if valid.shape != (camera['h'], camera['w']):
        raise ValueError('Surface-alpha cache resolution mismatch')
    ids = np.flatnonzero(valid)
    if len(ids) > maximum:
        sample_seed = int.from_bytes(hashlib.sha256(f'{seed}:surface-alpha:{name}'.encode()).digest()[:8], 'little')
        ids = np.sort(np.random.default_rng(sample_seed).choice(ids, maximum, replace=False))
    return ids
