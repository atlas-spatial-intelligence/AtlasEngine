"""Shape limits for Gaussians (train_3dgut.py --max-elongation / --min-thickness), 2026-11-27.

Why (user, viewer screenshots): our floor seams turn into diagonal streaks from viewpoints off the capture path, 赛尔's do
not. Measured (analysis/densify-ablation/NOTES.md, "Diagonal streaks across the floor tiles"): our seams are drawn by
opaque needle Gaussians; per needle the orientation is as in 赛尔's model, the difference is how many there are
(visible elongation > 10: 92.9k vs 2.6k) and their opacity. The trainer had no limit on elongation or thickness (thin
axis down to e^-15.9; 赛尔 clamps it at e^-10), and the earlier opacity / scale regularisers made Gaussians MORE
needle-like (anisotropy 31 / 39), so this is a hard projection, not a loss term.

After every optimiser step (and after densification / relocation) each Gaussian's log-scales are sorted (s1 >= s2 >= s3):
  - max_elongation R > 0: s1 <= R * s2, by shortening the long axis (the width stays, so lines stay sharp; the error-
    driven densification or MCMC adds Gaussians to cover the length)
  - min_thickness t > 0: every axis >= t (metres), by raising the thin ones (applied before the cap)
code-v17 (user 2026-11-30: "加上高斯尺寸限制避免大高斯和非常小的针状高斯"), applied between the two above:
  - min_width w > 0: s2 >= w (metres): a needle is at least this wide (赛尔: no Gaussian has s2 below ~0.9 mm; ours
    go down to 0.1 mm, 10k visible ones under 1 mm in the all-data control against 9 in 赛尔's model)
  - max_size m > 0: s1 <= m (metres) (赛尔: 1.3 % of the Gaussians above 10 cm, ours 4.5-12 %; our floor is drawn by
    large Gaussians that reach above it and haze the view from near the floor with the EWA rasterizer)
The projection acts on the parameter tensor in place; the Adam moments are left as they are.
"""
import math

import torch


def check_shape(max_elongation, min_thickness, max_size=0., min_width=0.):
    """Message describing what is wrong with the settings, or None."""
    if not (max_elongation == 0 or max_elongation >= 1) or not math.isfinite(max_elongation):
        return '--max-elongation must be 0 (off) or >= 1'
    if not (min_thickness >= 0) or not math.isfinite(min_thickness):
        return '--min-thickness must be >= 0'
    if not (max_size >= 0 and min_width >= 0) or not math.isfinite(max_size) or not math.isfinite(min_width):
        return '--max-size and --min-width must be >= 0'
    if max_size and max_size < max(min_width, min_thickness):
        return '--max-size must not be below --min-width / --min-thickness'
    return None


@torch.no_grad()
def project_scales(log_scales, max_elongation, min_thickness, max_size=0., min_width=0., return_counts=True):
    """Apply the limits to log_scales [N, 3] in place. Returns (number shortened, number thickened): Gaussians whose
    long axis was shortened (size or elongation limit) and Gaussians with an axis raised (thickness or width)."""
    if not max_elongation and not min_thickness and not max_size and not min_width:
        return 0, 0
    if not return_counts:
        values, order = log_scales.sort(dim=1, descending=True)
        if min_thickness:
            values = values.clamp_min(math.log(min_thickness))
        if min_width:
            floor = math.log(min_width)
            values[:, :2] = values[:, :2].clamp_min(floor)
        if max_size:
            values = values.clamp_max(math.log(max_size))
        if max_elongation:
            values[:, 0] = torch.minimum(values[:, 0], values[:, 1] + math.log(max_elongation))
        log_scales.scatter_(1, order, values)
        return 0, 0
    values, order = log_scales.sort(dim=1, descending=True)
    raised = torch.zeros(len(values), dtype=torch.bool, device=values.device)
    cut = torch.zeros_like(raised)
    if min_thickness:   # first: no axis thinner than t (so the cap below compares against a floored middle axis)
        floor = math.log(min_thickness)
        under = values < floor
        raised |= under.any(1)
        values = torch.where(under, values.new_full((), floor), values)
    if min_width:       # the middle axis (and with it the long one) is at least w
        floor = math.log(min_width)
        under = values[:, 1] < floor
        raised |= under
        values[:, :2] = torch.where(under[:, None], values[:, :2].clamp_min(floor), values[:, :2])
    if max_size:        # no axis longer than m
        top = math.log(max_size)
        cut |= values[:, 0] > top
        values = values.clamp_max(top)
    if max_elongation:
        cap = values[:, 1] + math.log(max_elongation)
        over = values[:, 0] > cap
        cut |= over
        values[:, 0] = torch.where(over, cap, values[:, 0])
    shortened, thickened = int(cut.sum()), int(raised.sum())
    log_scales.scatter_(1, order, values)
    return shortened, thickened


def elongation_summary(log_scales):
    """p50 / p99 of s1 / s2 and the share above 5 and 10 (for training.jsonl)."""
    with torch.no_grad():
        values = log_scales.sort(dim=1, descending=True).values
        ratio = (values[:, 0] - values[:, 1]).exp()
        sample = ratio if len(ratio) <= 1_000_000 else ratio[torch.randint(len(ratio), (1_000_000,), device=ratio.device)]
        q = torch.quantile(sample.float(), torch.tensor([.5, .99], device=ratio.device))
        return dict(elongation_p50=float(q[0]), elongation_p99=float(q[1]),
                    elongation_over_5_pct=float((ratio > 5).float().mean() * 100),
                    elongation_over_10_pct=float((ratio > 10).float().mean() * 100))


def erank_penalty(log_scales, visible=None, eps=1e-2):
    """Effective-rank regulariser (exp/share-parity, 2026-11-30; Hyung et al., NeurIPS 2024, "Effective Rank Analysis and
    Regularization for Enhanced 3D Gaussian Splatting"): mean over the (visible) Gaussians of
        max(-log(erank - 1 + eps), 0),   erank = exp(entropy(q)),   q_i = s_i^2 / sum_j s_j^2.
    erank is ~1 for a needle (one axis dominates), ~2 for a flat disc and 3 for a ball, so the term pushes needles towards
    discs and is zero for anything at erank >= 2 - eps: surfaces stay thin, only the in-plane ratio s1 / s2 is penalised.
    Why: our models carry 50x 赛尔's needles (visible s1 / s2 > 10 per 100k: 7-8k against 139) and they are there already
    at epoch 10 (2.3-2.7k per 100k; 赛尔's epoch-10 model has s1 / s2 p99 5.5 against our 18-21); the hard elongation cap
    (--max-elongation 5) turned floor seams into dashes, a soft term lets growth fill them with rounder pieces."""
    logq = (2 * log_scales).log_softmax(dim=1)         # q_i = s_i^2 / sum s_j^2, computed stably
    erank = (-(logq.exp() * logq).sum(1)).exp()
    penalty = (-(erank - 1 + eps).log()).clamp_min(0)
    if visible is None:
        return penalty.mean()
    # Masked mean without boolean indexing: indexing would sync the GPU every step (trainer-v18 ran at half speed).
    weight = visible.to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


def ratio_penalty(log_scales, visible=None, ratio=6.):
    """Hinge on the in-plane elongation (exp/share-parity trainer-v20, 2026-11-30): mean over the (visible) Gaussians of
    relu(log(s1 / s2) - log(ratio))^2, s1 >= s2 the two largest scales. Free below `ratio`, so the thin line Gaussians
    of tile seams and letter strokes keep their shape; needles beyond it are pushed back. Why: erank 0.01 rounds every
    Gaussian (s1/s2 p99 2.6, 赛尔 10) and draws the 2-3 mm floor seams as thick dark smudges from low views."""
    top = log_scales.topk(2, dim=1).values
    penalty = (top[:, 0] - top[:, 1] - math.log(ratio)).clamp_min(0).square()
    if visible is None:
        return penalty.mean()
    weight = visible.to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


def flat_penalty(log_scales, visible=None, ratio=.25):
    """Flatness hinge (trainer-v21, 2026-11-30): mean over the (visible) Gaussians of relu(log(s3 / s2) - log(ratio))^2,
    s3 the thinnest and s2 the middle axis. Why: with the needles gone our surfaces are still 1.5x 赛尔's thickness
    (sigma_n p50 2.2-2.5 vs 1.4-1.6 cm) and our wall Gaussians are less flat (s3/s2 p50 0.5 vs 赛尔 0.27)."""
    values = log_scales.sort(dim=1, descending=True).values
    # only the thin axis moves (s2 detached): flatten, do not widen
    penalty = (values[:, 2] - values[:, 1].detach() - math.log(ratio)).clamp_min(0).square()
    if visible is None:
        return penalty.mean()
    weight = visible.to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


class SurfaceGrid:
    """Planar LiDAR voxels (build_surface_grid.py) on the GPU, trainer-v23 --surface-thickness (2026-11-30). lookup()
    gives each point the normal of the nearest voxel plane (by distance along that plane's normal) among the 27 voxels
    around it, and whether one lies within max_dist."""

    def __init__(self, path, device):
        import numpy as np
        d = np.load(path)
        self.voxel = float(d['voxel'])
        self.origin = torch.tensor(d['origin'], dtype=torch.float32, device=device)
        self.dims = torch.tensor(d['dims'], dtype=torch.long, device=device)
        self.keys = torch.tensor(d['keys'], dtype=torch.long, device=device)
        self.centroid = torch.tensor(d['centroid'], dtype=torch.float32, device=device)
        self.normal = torch.nn.functional.normalize(torch.tensor(d['normal'], dtype=torch.float32, device=device), dim=1)
        r = torch.arange(-1, 2, device=device)
        self.offsets = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)

    @torch.no_grad()
    def lookup(self, xyz, max_dist=.12):
        ijk = torch.floor((xyz - self.origin) / self.voxel).long()
        best = torch.full((len(xyz),), float('inf'), device=xyz.device)
        index = torch.zeros(len(xyz), dtype=torch.long, device=xyz.device)
        for off in self.offsets:
            q = ijk + off
            inside = ((q >= 0) & (q < self.dims)).all(1)
            key = (q[:, 0] * self.dims[1] + q[:, 1]) * self.dims[2] + q[:, 2]
            pos = torch.searchsorted(self.keys, key).clamp_max(len(self.keys) - 1)
            hit = inside & (self.keys[pos] == key)
            dist = ((xyz - self.centroid[pos]) * self.normal[pos]).sum(1).abs()
            better = hit & (dist < best)
            best = torch.where(better, dist, best)
            index = torch.where(better, pos, index)
        return self.normal[index], best < max_dist, self.centroid[index]


def normal_thickness_penalty(log_scales, quats, normals, found, visible, tmax=.01):
    """Hinge on the extent along the LiDAR surface normal (trainer-v23): mean over visible Gaussians that have a LiDAR plane
    nearby of relu(log(sigma_n / tmax))^2, sigma_n = sqrt(n' Sigma n). Why: with needles and mirror images gone our
    surfaces are still ~1.4x 赛尔's thickness at the median (sigma_n 1.9-2.3 vs 1.4-1.6 cm) and neither a size cap (only
    the tail) nor a flatness hinge (discs tilt) changed that; this acts on the quantity itself (scales and rotation)."""
    from gsplat.utils import normalized_quat_to_rotmat
    rot = normalized_quat_to_rotmat(torch.nn.functional.normalize(quats, dim=-1))   # columns = local axes
    proj = torch.einsum('ni,nij->nj', normals, rot)
    sigma = (proj.square() * (2 * log_scales).exp()).sum(1).clamp_min(1e-16).sqrt()
    penalty = (sigma / tmax).log().clamp_min(0).square()
    weight = (found & visible).to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


def front_penalty(means, centroids, normals, found, visible, tmax=.01):
    """trainer-v24 --surface-front-reg: mean over visible Gaussians near a LiDAR plane of (relu(d - tmax) / 1 cm)^2,
    d = signed distance of the centre in front of the plane (normals oriented towards the cameras, build_surface_grid.py
    --cameras). Why: after the thickness penalty, the fog seen from 5 cm above the floor is still 2x 赛尔's and the
    Gaussians floating near the path 1.4x: material sitting a few cm in front of floors and walls."""
    d = ((means - centroids) * normals).sum(1)
    penalty = ((d - tmax).clamp_min(0) / .01).square()
    weight = (found & visible).to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


class SurfaceReach:
    """trainer-staged-v2 --surface-reach (2026-12-02): the nearest planar LiDAR voxel of a SurfaceGrid within max_dist, for
    Gaussians that SurfaceGrid.lookup misses. Why (all-data/NOTES.md 'Big Gaussians (> 10 cm)'): lookup searches only the
    3x3x3 voxels around the centre (reach ~4-8 cm), so 65-70 % of the Gaussians above 10 cm - flat discs centred ~10 cm
    behind the floor / walls / ceiling, tilted through the surface - got no thickness penalty and made the surfaces thick.
    A nearest-planar-cell field on a coarse grid (Euclidean distance transform, built once) gives each centre one
    voxel plane; it counts if the centre is within max_dist along that plane's normal and within `lateral` of the voxel
    centroid across it (so a doorway or a room behind an opening is not matched to the wall beside it)."""

    def __init__(self, grid, max_dist=.5, lateral=.12, cell=.08):
        import numpy as np
        from scipy import ndimage
        centroid = grid.centroid.cpu().numpy().astype(np.float64)
        pad = max_dist + cell
        origin = grid.origin.cpu().numpy().astype(np.float64) - pad
        extent = grid.dims.cpu().numpy() * grid.voxel + 2 * pad
        dims = np.ceil(extent / cell).astype(np.int64) + 1
        ijk = np.floor((centroid - origin) / cell).astype(np.int64)
        key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        # one representative voxel per cell: the one whose centroid is closest to the cell centre
        off = np.linalg.norm(centroid - (origin + (ijk + .5) * cell), axis=1)
        order = np.lexsort((off, key))
        first = np.r_[True, key[order][1:] != key[order][:-1]]
        rep = np.full(int(np.prod(dims)), -1, dtype=np.int32)
        rep[key[order][first]] = order[first]
        occupied = (rep >= 0).reshape(dims)
        dist, nearest = ndimage.distance_transform_edt(~occupied, sampling=cell, return_indices=True)
        field = rep.reshape(dims)[nearest[0], nearest[1], nearest[2]]
        field[dist > max_dist + cell] = -1
        del nearest, dist
        device = grid.centroid.device
        self.field = torch.tensor(field.reshape(-1), dtype=torch.int32, device=device)
        self.dims = torch.tensor(dims, dtype=torch.long, device=device)
        self.origin = torch.tensor(origin, dtype=torch.float32, device=device)
        self.cell, self.max_dist, self.lateral = float(cell), float(max_dist), float(lateral)
        self.centroid, self.normal = grid.centroid, grid.normal

    @torch.no_grad()
    def lookup(self, xyz):
        """(normal, centroid, matched) per point; unmatched rows carry voxel 0 and must be masked."""
        ijk = torch.floor((xyz - self.origin) / self.cell).long()
        inside = ((ijk >= 0) & (ijk < self.dims)).all(1)
        flat = ((ijk[:, 0] * self.dims[1] + ijk[:, 1]) * self.dims[2] + ijk[:, 2]).clamp(0, len(self.field) - 1)
        v = torch.where(inside, self.field[flat].long(), torch.full_like(flat, -1))
        hit = v >= 0
        v = v.clamp_min(0)
        rel = xyz - self.centroid[v]
        d = (rel * self.normal[v]).sum(1)
        lateral = (rel - d[:, None] * self.normal[v]).norm(dim=1)
        return self.normal[v], self.centroid[v], hit & (d.abs() <= self.max_dist) & (lateral <= self.lateral)


def sigma_along(log_scales, quats, normals):
    """Extent of each Gaussian along a unit direction: sqrt(n' Sigma n)."""
    from gsplat.utils import normalized_quat_to_rotmat
    rot = normalized_quat_to_rotmat(torch.nn.functional.normalize(quats, dim=-1))
    proj = torch.einsum('ni,nij->nj', normals, rot)
    return (proj.square() * (2 * log_scales).exp()).sum(1).clamp_min(1e-16).sqrt()


def reach_planes(means, log_scales, quats, near, reach, reach_k=3.):
    """Combine the 27-voxel lookup (near = normals, found, centroids) with SurfaceReach (reach = normals, centroids,
    matched): a Gaussian not found nearby takes the reach plane if its ellipsoid gets there, |d| <= reach_k x sigma_n
    (decided without gradient). Returns normals, centroids, mask, added (the reach-only rows)."""
    n_near, found, c_near = near
    n_far, c_far, matched = reach
    with torch.no_grad():
        d = ((means - c_far) * n_far).sum(1)
        added = matched & ~found & (d.abs() <= reach_k * sigma_along(log_scales, quats, n_far))
    use = added[:, None]
    return torch.where(use, n_far, n_near), torch.where(use, c_far, c_near), found | added, added


def behind_penalty(means, log_scales, quats, centroids, normals, mask, visible, tmax=.02, reach_k=3.):
    """trainer-staged-v2 --surface-behind-reg: mean over visible Gaussians with a plane (mask) of
    (relu(-d - tmax) / 1 cm)^2 for those whose ellipsoid still reaches the plane (-d <= reach_k x sigma_n, no gradient
    through the test), d = signed centre distance (+ = the side the cameras see). Why: the thick-surface discs sit ~10 cm
    behind the plane and paint it where they cross it; one that does not reach the plane (e.g. a floor reflection deep
    below) is left alone. Mirror of front_penalty."""
    d = ((means - centroids) * normals).sum(1)
    with torch.no_grad():
        crossing = (-d <= reach_k * sigma_along(log_scales, quats, normals)) & (d < -tmax)
    penalty = ((-d - tmax).clamp_min(0) / .01).square() * crossing
    weight = (mask & visible).to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


def elongation_opacity_penalty(log_scales, opacity_logits, visible, ratio=3.):
    """trainer-v25 --elong-opacity-reg: mean over visible Gaussians of sigmoid(opacity) * relu(log(s1/s2) - log ratio),
    with the elongation factor detached, so only the opacity moves: elongated Gaussians fade instead of being made round.
    Why: 赛尔's s1/s2 distribution is like ours (p90 4.75) but its elongated Gaussians are mostly faint (opacity p50 0.40
    vs our 0.77); ours are opaque, ~3.5x 赛尔's visible s1/s2 > 3."""
    top = log_scales.detach().topk(2, dim=1).values
    excess = (top[:, 0] - top[:, 1] - math.log(ratio)).clamp_min(0)
    penalty = opacity_logits.sigmoid() * excess
    weight = visible.to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1)


class DistanceGrid:
    """Distance to the nearest LiDAR point (build_distance_grid.py) on the GPU, trainer-v26 --far-opacity-reg."""

    def __init__(self, path, device):
        import numpy as np
        d = np.load(path)
        self.dist = torch.tensor(d['dist_cm'].reshape(-1), dtype=torch.uint8, device=device)
        self.shape = torch.tensor(d['shape'], dtype=torch.long, device=device)
        self.origin = torch.tensor(d['origin'], dtype=torch.float32, device=device)
        self.voxel = float(d['voxel'])

    @torch.no_grad()
    def lookup(self, xyz):
        """Distance in metres (outside the grid: 2.55)."""
        ijk = torch.floor((xyz - self.origin) / self.voxel).long()
        ok = ((ijk >= 0) & (ijk < self.shape)).all(1)
        idx = ((ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]).clamp(0, len(self.dist) - 1)
        return torch.where(ok, self.dist[idx].float() / 100, torch.full_like(idx, 255, dtype=torch.float32) / 100)


def far_opacity_penalty(opacity_logits, distance, visible, start=.2, ramp=.3):
    """trainer-v26 --far-opacity-reg: mean over visible Gaussians of sigmoid(opacity) x clamp((d - start) / ramp, 0, 1),
    d = distance of the centre to the LiDAR cloud. Why (all-data/NOTES.md 'Does 赛尔 treat cloud and landmarks
    separately'): beyond 50 cm from the cloud r10 has 3x 赛尔's Gaussians and 8x the opaque ones; 赛尔's far ones are
    mostly translucent. They are what the model shows from outside; only opacity moves here, so what the cameras need
    resists through the image loss and the rest fades (no box: rooms seen through glass stay)."""
    weight = ((distance - start) / ramp).clamp(0, 1) * visible.to(distance.dtype)
    return (opacity_logits.sigmoid() * weight).sum() / visible.to(distance.dtype).sum().clamp_min(1)
