"""trainer-staged-v5 --los-weight (2026-12-03): LiDAR line-of-sight loss.

Why (all-data/NOTES.md "Outer layer of P2 vs 赛尔"): seen from outside our model is wrapped in Gaussians far behind the
LiDAR surfaces (30.7k more than 50 cm from the cloud, opacity ~0.5; 赛尔 keeps its behind-surface Gaussians within
~30 cm). None of the plane terms reaches them: the plane lookup covers ~4-8 cm, the reach rule and the behind penalty
only Gaussians whose ellipsoid still touches the plane. Following the line-of-sight idea of Urban Radiance Fields
(Rematas et al. 2022: along a LiDAR ray the weight beyond the return should vanish), this loss penalises the part of the
image drawn by Gaussians whose centre lies more than `eps` behind the LiDAR surface seen at its pixel:

  flag_i = z_i > Z(u_i) + eps            (z_i camera depth of the centre, Z the LiDAR camera-Z at its projected pixel)
  W_b    = sum_i T_i alpha_i flag_i      (rendered like a colour channel, at --los-scale resolution)
  loss   = mean of W_b over the pixels with a LiDAR surface

The flag is a per-view decision without gradient: a Gaussian seen through a doorway in one view is not penalised there,
only where it shows through a scanned surface. The gradient lowers the flagged Gaussians' opacity (or moves them out of
those pixels) and raises the opacity of what lies in front (less transmittance reaches the back layer).

Z is made conservative per frame (CPU, `los_depth_map`): pixels without a LiDAR surface (openings, out of range) and
pixels whose LiDAR point lies on an exempt pane (glass-zones.json, kind glass: the room behind is real) count as
infinitely far, and Z is the maximum over a `window` x `window` neighbourhood, so a Gaussian next to an opening or an
edge is not flagged.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage


def load_zones(path, kinds=('glass',)):
    """Vertical panes of glass-zones.json of the given kinds: (e0 xz, e1 xz, y0, y1) in the dataset frame (+Y up)."""
    if path is None:
        return []
    zones = json.loads(Path(path).read_text())['zones']
    return [(np.array(z['e0'], np.float64), np.array(z['e1'], np.float64), float(z['y'][0]), float(z['y'][1]))
            for z in zones if z.get('kind') in kinds]


def on_zones(xyz, zones, margin=.1):
    """Points within `margin` (horizontal) of a pane segment and within its height range (+- margin)."""
    hit = np.zeros(len(xyz), bool)
    for a, b, y0, y1 in zones:
        lo, hi = np.minimum(a, b) - margin, np.maximum(a, b) + margin
        sel = np.flatnonzero((xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 2] >= lo[1]) & (xyz[:, 2] <= hi[1])
                             & (xyz[:, 1] >= y0 - margin) & (xyz[:, 1] <= y1 + margin))
        if not len(sel):
            continue
        ab = b - a; p = xyz[sel][:, [0, 2]]
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        hit[sel[np.linalg.norm(p - (a + t[:, None] * ab), axis=1) < margin]] = True
    return hit


def los_depth_map(depth, valid, K, c2w, scale=.5, window=5, zones=(), margin=.1, coarse=4):
    """Per frame, on the CPU: (Z, loss pixels, K) at the penalty resolution. Z = max over the window of the LiDAR
    camera-Z with +inf where there is no LiDAR surface or the surface is an exempt pane; loss pixels = LiDAR surface,
    not exempt. `depth` / `valid` are the full-resolution lidar-render cache arrays. The pane test runs on every
    `coarse`-th penalty pixel and is dilated by one coarse cell (0.7 s -> ~0.05 s per frame at coarse 4)."""
    step = int(round(1 / scale))
    if step < 1 or abs(1 / step - scale) > 1e-6:
        raise ValueError('--los-scale must be 1 / integer')
    d = np.asarray(depth, np.float32)[::step, ::step]
    v = np.asarray(valid, bool)[::step, ::step] & np.isfinite(d) & (d > .1) & (d < 80)
    if len(zones) and v.any():
        h, w = v.shape
        vc = v[::coarse, ::coarse]
        ys, xs = np.nonzero(vc)
        z = d[::coarse, ::coarse][ys, xs].astype(np.float64)
        u, r = (xs * coarse + .5) * step, (ys * coarse + .5) * step     # full-resolution pixel coordinates
        cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (r - K[1, 2]) / K[1, 1] * z, z], 1)
        world = cam @ np.asarray(c2w, np.float64)[:3, :3].T + np.asarray(c2w, np.float64)[:3, 3]
        exempt = np.zeros(vc.shape, np.uint8)
        exempt[ys, xs] = on_zones(world, zones, margin)
        if coarse > 1:
            exempt = cv2.dilate(exempt, np.ones((3, 3), np.uint8))
        v &= ~np.repeat(np.repeat(exempt.astype(bool), coarse, 0), coarse, 1)[:h, :w]
    far = np.where(v, d, np.inf).astype(np.float32)
    if window > 1:
        far = ndimage.maximum_filter(far, size=window, mode='nearest')
    Ks = np.asarray(K, np.float32).copy()
    Ks[:2] /= step
    return far, v, Ks


def behind_flags(means, view, K, far, eps=.3, near=.1):
    """Gaussians whose centre is more than eps behind the (window-max) LiDAR surface at its projected pixel.
    means [N, 3] world, view [4, 4] world-to-camera, K [3, 3] and far [H, W] at the penalty resolution."""
    p = means @ view[:3, :3].T + view[:3, 3]
    z = p[:, 2]
    zs = z.clamp_min(near)
    u = torch.floor(K[0, 0] * p[:, 0] / zs + K[0, 2]).long()
    v = torch.floor(K[1, 1] * p[:, 1] / zs + K[1, 2]).long()
    h, w = far.shape
    inside = (z > near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    lidar = torch.full_like(z, float('inf'))
    lidar[inside] = far[v[inside], u[inside]].to(z.dtype)
    return inside & (z > lidar + eps)


def behind_weight(means, quats, scales, opacities, flags, view, K, width, height, rasterize_mode='classic'):
    """Per-pixel blend weight of the flagged Gaussians (matching the training render's rasterize_mode), [H, W]."""
    from gsplat import rasterization
    img = rasterization(means, quats, scales, opacities, flags.to(means.dtype)[:, None], view[None], K[None], width, height,
                        sh_degree=None, packed=False, render_mode='RGB', near_plane=.1, far_plane=80,
                        rasterize_mode=rasterize_mode)[0]
    return img[0, ..., 0]


def los_loss(weight, pixels):
    """Mean behind weight over the loss pixels (branchless, zero GPU->CPU sync)."""
    pm = pixels.to(weight.dtype)
    return (weight * pm).sum() / pm.sum().clamp_min(1.0)


def behind_and_floor_weights(means, quats, scales, opacities, flags_3ch, view, K, width, height, rasterize_mode='classic'):
    """Single 0.5x rasterization rendering 3 channels simultaneously:
      ch0: non-floor behind weight (z_i > far + eps)
      ch1: floor under-floor weight (depth_below_extrap > 0.04 m, closing 4-30 cm dead zone)
      ch2: physical floor-slab weight (|depth_below_extrap| <= 0.04 m)
    flags_3ch: [N, 3] float32. Returns [H, W, 3]."""
    from gsplat import rasterization
    img = rasterization(means, quats, scales, opacities, flags_3ch.to(means.dtype), view[None], K[None], width, height,
                        sh_degree=None, packed=False, render_mode='RGB', near_plane=.1, far_plane=80,
                        rasterize_mode=rasterize_mode)[0]
    return img[0]


def floor_reflect_los_loss(weights_3ch, los_pixels, floor_pixels, *, r_max=0.48, alpha_phys_min=0.48):
    """Guardrail #1: non_floor_los_pixels = los_pixels & ~floor_pixels (zero double-penalty on floor).
    Returns (loss_wall_los, loss_floor_hinge, loss_floor_slab)."""
    import torch.nn.functional as F
    dt = weights_3ch.dtype
    non_floor = (los_pixels & ~floor_pixels).to(dt)
    fl = (los_pixels & floor_pixels).to(dt)
    loss_wall = (weights_3ch[..., 0] * non_floor).sum() / non_floor.sum().clamp_min(1.0)
    fl_denom = fl.sum().clamp_min(1.0)
    loss_fl_hinge = (F.relu(weights_3ch[..., 1] - float(r_max)) * fl).sum() / fl_denom
    loss_fl_slab = (F.relu(float(alpha_phys_min) - weights_3ch[..., 2]).square() * fl).sum() / fl_denom
    return loss_wall, loss_fl_hinge, loss_fl_slab


def downsample_los_maps(far, pixels, los_K, target_h, target_w):
    """Conservatively downsample half-res LOS maps to a smaller render resolution (e.g. 4x 384x512)."""
    import torch.nn.functional as F
    lh, lw = int(far.shape[-2]), int(far.shape[-1])
    if (lh, lw) == (target_h, target_w) or target_h >= lh:
        return far, pixels, los_K
    sh, sw = lh // target_h, lw // target_w
    big = 1e6
    if far.ndim == 2:
        f_fin = torch.where(torch.isfinite(far), far, far.new_full((), big))
        f_ds = F.max_pool2d(f_fin[None, None], kernel_size=(sh, sw), stride=(sh, sw))[0, 0]
        f_ds = torch.where(f_ds >= big * 0.5, far.new_full((), float("inf")), f_ds)
        p_ds = F.avg_pool2d(pixels.float()[None, None], kernel_size=(sh, sw), stride=(sh, sw))[0, 0] > 0.99
        K_ds = los_K.clone()
        K_ds[0] /= float(sw)
        K_ds[1] /= float(sh)
        return f_ds, p_ds, K_ds
    f_fin = torch.where(torch.isfinite(far), far, far.new_full((), big))
    f_ds = F.max_pool2d(f_fin[:, None], kernel_size=(sh, sw), stride=(sh, sw))[:, 0]
    f_ds = torch.where(f_ds >= big * 0.5, far.new_full((), float("inf")), f_ds)
    p_ds = F.avg_pool2d(pixels.float()[:, None], kernel_size=(sh, sw), stride=(sh, sw))[:, 0] > 0.99
    K_ds = los_K.clone()
    K_ds[:, 0] /= float(sw)
    K_ds[:, 1] /= float(sh)
    return f_ds, p_ds, K_ds


def behind_flags_batch(means, views_c, Ks_c, fars_c, eps=.3, near=.1):
    """Batched behind_flags over C cameras: returns [C, N] bool."""
    flags = [behind_flags(means, views_c[i], Ks_c[i], fars_c[i], eps=eps, near=near) for i in range(int(views_c.shape[0]))]
    return torch.stack(flags, dim=0)


def behind_weight_batch(means, quats_n, scales_e, opacities_s, flags_cn, views_c, Ks_c, width, height, rasterize_mode="classic"):
    """Single batched rasterization over C cameras with per-view [C, N, 1] flags -> [C, H, W]."""
    from gsplat import rasterization
    img = rasterization(
        means, quats_n, scales_e, opacities_s,
        flags_cn.to(means.dtype).unsqueeze(-1),
        views_c, Ks_c, int(width), int(height),
        sh_degree=None, packed=False, render_mode="RGB",
        near_plane=.1, far_plane=80, rasterize_mode=rasterize_mode,
    )[0]
    return img[..., 0]


def los_loss_batch(weights_chw, pixels_chw):
    """Mean over batch of per-view mean behind weight (matches serial (1/C)*sum los_i)."""
    pm = pixels_chw.to(weights_chw.dtype)
    per_view = (weights_chw * pm).sum(dim=(1, 2)) / pm.sum(dim=(1, 2)).clamp_min(1.0)
    return per_view.mean()
