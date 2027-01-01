"""trainer-staged-v7 --split-mode structure (2026-12-03): structure-aware split of "Faster 3D Gaussian Splatting
Convergence via Structure-Aware Densification" (SAD-GS, Lyu et al., arXiv 2604.28016, code github.com/LinjieLyu/SADGS,
MIT), replacing the long-axis split.

From the paper / its code (utils/loss_utils.py get_multiscale_structure_tensor_v1, utils/freq_utils.py
update_freq_stats_online, scene/gaussian_model.py densify_and_split_structgs):
- a multi-scale structure tensor of the training photo (Di Zenzo over RGB, Sobel; levels sigma_l = 1.5^l, l < 4,
  integration rho_l = 3 sigma_l, per-level orientation-normalised tensors weighted by band energy^3 and freq_l^2 =
  1.5^-2l), whose largest eigenvalue gives the local texture wavelength Lambda = 1 / sqrt(lambda_1) (pixels);
- per Gaussian, per view, at a point drawn from its 2D footprint: eta_k = |projected axis k| / Lambda, k = 1..3
  (axis = R s_k e_k projected with the perspective Jacobian), kept as the maximum over views;
- a split puts n_k = ceil(sqrt(eta_k)) children on axis k (a regular n_x x n_y x n_z grid, centred, spacing
  sqrt(12) s_k / n_k), child scales s / n^power, rotation, opacity and colour of the parent; parent removed; if no
  axis needs it (all n = 1) the longest axis gets 2 (the code's fallback).
Here: which Gaussians grow is still decided by our staged growth (error / gradient / coverage, same budget, counted in
new Gaussians), only HOW a chosen Gaussian is split changes; n_k is capped at max_k.
"""
import math

import torch
import torch.nn.functional as F
from gsplat.strategy.ops import _update_param_with_optimizer
from gsplat.utils import normalized_quat_to_rotmat


def _kernel(sigma, size, device):
    x = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
    k = torch.exp(-.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur_exact(img, size, sigma):
    size = min(size, (img.shape[-2] - 1) * 2 - 1, (img.shape[-1] - 1) * 2 - 1)
    if size < 3:
        return img
    size |= 1
    k = _kernel(sigma, size, img.device)
    c = img.shape[1]
    pad = size // 2
    out = F.conv2d(F.pad(img, (pad, pad, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(out, (0, 0, pad, pad), mode='reflect'), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def gaussian_blur(img, sigma, size=None):
    """SADGS fast_gaussian_blur: exact up to sigma 2, larger sigmas blurred at 1/int(sigma) resolution and upsampled."""
    if sigma < .01:
        return img
    _, _, h, w = img.shape
    if sigma > max(h, w):
        return img.mean(dim=(2, 3), keepdim=True).expand_as(img)
    if size is None:
        size = int(2 * 4 * sigma + 1) | 1
    if sigma <= 2.:
        return _blur_exact(img, size, sigma)
    scale = min(int(sigma), h // 4, w // 4)
    if scale <= 1:
        return _blur_exact(img, size, sigma)
    th, tw = max(2, h // scale), max(2, w // scale)
    down = F.interpolate(img, size=(th, tw), mode='bilinear', align_corners=False)
    sd = sigma / (h / th)
    down = _blur_exact(down, int(2 * 4 * sd + 1) | 1, sd)
    return F.interpolate(down, size=(h, w), mode='bilinear', align_corners=False)


def structure_tensor(img, sigma=1., rho=1.):
    """Di Zenzo structure tensor (Sxx, Sxy, Syy) of an RGB batch [B, C, H, W], Sobel derivatives."""
    c = img.shape[1]
    smooth = gaussian_blur(img, sigma, int(2 * 4 * sigma + 1) | 1)
    sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img.device).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    sy = sx.transpose(-1, -2).contiguous()
    ix = F.conv2d(smooth, sx, padding=1, groups=c)
    iy = F.conv2d(smooth, sy, padding=1, groups=c)
    t = torch.cat([(ix * ix).sum(1, keepdim=True), (ix * iy).sum(1, keepdim=True), (iy * iy).sum(1, keepdim=True)], 1)
    return gaussian_blur(t, rho, int(2 * 4 * rho + 1) | 1)


@torch.no_grad()
def multiscale_structure_tensor(img, levels=4, base_sigma=1., octave_step=1.5, power=3.):
    """SADGS get_multiscale_structure_tensor_v1 (its default): [B, 3, H, W] tensor whose trace ~ the dominant squared
    frequency (cycles / pixel)."""
    base = structure_tensor(img, base_sigma, 1.)
    current, sigma_acc = img, 0.
    acc = torch.zeros_like(base)
    weight = torch.zeros_like(base[:, :1])
    for i in range(levels):
        freq = 1. / octave_step ** i
        sigma = base_sigma * octave_step ** i
        nxt = gaussian_blur(current, math.sqrt(max(1e-6, sigma ** 2 - sigma_acc ** 2)))
        band = (current - nxt).pow(2).sum(1, keepdim=True).sqrt()
        if i > 0:
            band = gaussian_blur(band, sigma * 2.)
        rho = sigma * 3.
        s = gaussian_blur(base, rho, int(2 * 4 * rho + 1) | 1)
        s = s / (s[:, :1] + s[:, 2:] + 1e-6)
        w = band.pow(power)
        acc += s * w * freq ** 2
        weight += w
        current, sigma_acc = nxt, sigma
    return acc / (weight + 1e-6)


@torch.no_grad()
@torch.no_grad()
def blend_weight(params, view, K, width, height):
    """trainer-staged-v10: per-Gaussian blend weight (pixels x weight) of one view, classic EWA, no gradient to the
    parameters (gradient of the rendered sum w.r.t. a constant per-Gaussian feature). K / size of the wanted resolution."""
    from gsplat import rasterization
    means = params['means'].detach()
    feat = torch.ones(len(means), 1, device=means.device, requires_grad=True)
    with torch.enable_grad():
        img = rasterization(means, F.normalize(params['quats'].detach(), dim=-1), params['scales'].detach().exp(),
                            torch.sigmoid(params['opacities'].detach().view(len(means))), feat, view[None], K[None], width, height,
                            sh_degree=None, packed=False, near_plane=.1, far_plane=80, rasterize_mode='classic')[0]
        img.sum().backward()
    return feat.grad[:, 0]


def update_eta(state, params, view, K, st_map, visible, opacity_min=.05, weight=None, weight_scale=.5,
               transmittance_min=0., grad=None, grad_min=0., counts=False):
    """Running per-axis maximum of eta = |projected 1-sigma axis| / local wavelength over views (state['sad_eta'],
    [N, 3]). view [4, 4] world-to-camera, K [3, 3], st_map [1, 3, H, W] of this view, visible [N] bool.
    trainer-staged-v10 (--detail-select sad, the SADGS 'active' view): weight = blend_weight at weight_scale x the
    resolution; a Gaussian counts in this view only if its mean transmittance weight / (opacity x footprint area) >
    transmittance_min (SADGS: max transmittance from its rasteriser, T&T config 0.8) and |grad| (3DGS units) > grad_min;
    counts=True also adds this view to state['sad_ntotal'], ['sad_nhigh'] (max_k eta > 1), ['sad_nlow'] (< 0.1)."""
    n = len(params['means'])
    if state.get('sad_eta') is None or len(state['sad_eta']) != n:
        state['sad_eta'] = params['means'].new_zeros((n, 3))
    ok = visible & (torch.sigmoid(params['opacities'].detach().view(n)) > opacity_min)
    if grad is not None:
        ok &= grad > grad_min
    ids = ok.nonzero(as_tuple=True)[0]
    if not len(ids):
        return 0
    p = params['means'].detach()[ids] @ view[:3, :3].T + view[:3, 3]
    z = p[:, 2]
    front = z > .1
    ids, p, z = ids[front], p[front], z[front]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    J = torch.zeros((len(ids), 2, 3), device=p.device)
    J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * p[:, 0] / z ** 2
    J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * p[:, 1] / z ** 2
    rot = normalized_quat_to_rotmat(F.normalize(params['quats'].detach()[ids], dim=-1))
    axes = view[:3, :3] @ rot * torch.exp(params['scales'].detach()[ids])[:, None, :]   # columns = camera-frame axes
    v = J @ axes                                                                          # [M, 2, 3] pixels
    if weight is not None:
        cov = (v * weight_scale) @ (v * weight_scale).transpose(1, 2) + .3 * torch.eye(2, device=v.device)   # gsplat eps2d
        area = 2 * math.pi * torch.sqrt(torch.linalg.det(cov).clamp_min(1e-12))
        alpha = torch.sigmoid(params['opacities'].detach().view(n)[ids])
        keep = weight[ids] / (alpha * area).clamp_min(1e-12) > transmittance_min
        ids, p, z, v = ids[keep], p[keep], z[keep], v[keep]
        if not len(ids):
            return 0
    centre = torch.stack([fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy], -1)
    sample = centre + (v @ torch.randn((len(ids), 3, 1), device=p.device))[..., 0]       # one draw from the footprint
    h, w = st_map.shape[-2:]
    grid = torch.stack([sample[:, 0] / (w - 1) * 2 - 1, sample[:, 1] / (h - 1) * 2 - 1], -1).view(1, 1, -1, 2)
    s = F.grid_sample(st_map, grid, align_corners=True)[0, :, 0].T                        # [M, 3]
    trace, det = s[:, 0] + s[:, 2], s[:, 0] * s[:, 2] - s[:, 1] ** 2
    lam = trace / 2 + torch.sqrt(torch.clamp((trace / 2) ** 2 - det, min=0.))
    eta = v.norm(dim=1) * (torch.sqrt(lam.clamp_min(0)) + 1e-5)[:, None]                  # |v| / wavelength
    state['sad_eta'][ids] = torch.maximum(state['sad_eta'][ids], eta)
    # trainer-staged-v8 --detail-select frequency: the two largest per-view max_k eta_k of the window ("two-view support")
    if state.get('sad_top2') is None or len(state['sad_top2']) != n:
        state['sad_top2'] = params['means'].new_zeros((n, 2))
    m = eta.amax(-1); top = state['sad_top2'][ids]
    state['sad_top2'][ids] = torch.stack([torch.maximum(top[:, 0], m), torch.maximum(top[:, 1], torch.minimum(top[:, 0], m))], -1)
    if counts:
        for key, add in (('sad_ntotal', torch.ones_like(m)), ('sad_nhigh', (m > 1).float()), ('sad_nlow', (m < .1).float())):
            if state.get(key) is None or len(state[key]) != n:
                state[key] = params['means'].new_zeros(n)
            state[key].index_add_(0, ids, add)
        # trainer-staged-v12 --sad-per-axis: the same counts per axis (paper Sec. 3.4)
        for key, add in (('sad_nhigh3', (eta > 1).float()), ('sad_nlow3', (eta < .1).float())):
            if state.get(key) is None or len(state[key]) != n:
                state[key] = params['means'].new_zeros((n, 3))
            state[key].index_add_(0, ids, add)
    return len(ids)


def raw_counts(eta, max_k=4):
    """n_k = ceil(sqrt(eta_k)) in [1, max_k], before the fallback."""
    return torch.sqrt(eta.clamp_min(1.)).ceil().clamp(1, max_k).long()


def normal_axes(log_scales, quats, normals, has):
    """trainer-staged-v9 --structure-normal-single: per row the local axis along the surface normal - the axis most
    aligned with its LiDAR plane normal where it has a plane (27-voxel lookup or --surface-reach), else its shortest."""
    rot = normalized_quat_to_rotmat(F.normalize(quats, dim=-1))          # columns = local axes
    by_plane = (rot * normals[:, :, None]).sum(1).abs().argmax(-1)
    return torch.where(has, by_plane, log_scales.argmin(-1))


def counts_before_fallback(eta, max_k=4, normal_axis=None):
    """raw_counts with the normal axis (if given) kept at one child."""
    ks = raw_counts(eta, max_k)
    if normal_axis is not None:
        ks = ks.scatter(1, normal_axis[:, None], 1)
    return ks


def split_counts(eta, log_scales, max_k=4, normal_axis=None):
    """n_k = ceil(sqrt(eta_k)) in [1, max_k]; rows needing no split get 2 on the longest axis (SADGS fallback);
    with normal_axis (trainer-staged-v9) that axis keeps one child and the fallback takes the longest other axis."""
    ks = counts_before_fallback(eta, max_k, normal_axis)
    none = ks.prod(-1) == 1
    if bool(none.any()):
        logs = log_scales[none].clone()
        if normal_axis is not None:
            logs = logs.scatter(1, normal_axis[none][:, None], -torch.inf)
        ks[none] = ks[none].scatter(1, logs.argmax(-1)[:, None], 2)
    return ks


@torch.no_grad()
def structure_split(params, optimizers, state, mask, ks, scale_power=1., scene=None, opacity='parent'):
    """Split the `mask` rows into ks[:, 0] x ks[:, 1] x ks[:, 2] children (ks = split_counts of those rows, in mask
    order). Bookkeeping as gsplat split: kept rows first, children appended, zero Adam moments, strategy-state rows
    copied from the parent. opacity: 'parent' (SADGS) or 'revised' (trainer-staged-v9: 1 - (1 - a)^(1/N), N = the
    parent's children; N = 2 gives gsplat's revised opacity 1 - sqrt(1 - a), arXiv 2404.06109)."""
    if opacity not in ('parent', 'revised'):
        raise ValueError("opacity must be 'parent' or 'revised'")
    if scene is not None:
        raise ValueError('--split-mode structure does not support a scene hook')
    device = mask.device
    sel = torch.where(mask)[0]; rest = torch.where(~mask)[0]
    count = ks.prod(-1)
    parent = torch.repeat_interleave(torch.arange(len(sel), device=device), count)
    start = torch.cumsum(count, 0) - count
    local = torch.arange(int(count.sum()), device=device) - start[parent]
    k = ks[parent]
    iz = local % k[:, 2]; iy = (local // k[:, 2]) % k[:, 1]; ix = local // (k[:, 1] * k[:, 2])
    grid = torch.stack([ix, iy, iz], -1).float() - (k.float() - 1) / 2
    scales = torch.exp(params['scales'][sel])[parent]
    rot = normalized_quat_to_rotmat(F.normalize(params['quats'][sel], dim=-1))[parent]
    offset = (rot @ (scales / k.float() * math.sqrt(12.) * grid)[..., None])[..., 0]
    child_scales = torch.log(scales / k.float() ** scale_power)
    src = sel[parent]
    child_opacity = None
    if opacity == 'revised':
        a = torch.sigmoid(params['opacities'][sel].float())
        a = 1 - (1 - a) ** (1 / count.float().view(-1, *([1] * (a.dim() - 1))))
        child_opacity = torch.logit(a.clamp(1e-6, 1 - 1e-6)).to(params['opacities'].dtype)[parent]

    def param_fn(name, p):
        if name == 'means':
            new = p[src] + offset
        elif name == 'scales':
            new = child_scales
        elif name == 'opacities' and child_opacity is not None:
            new = child_opacity
        else:
            new = p[src]
        return torch.nn.Parameter(torch.cat([p[rest], new]), requires_grad=p.requires_grad)

    def optimizer_fn(key, v):
        return torch.cat([v[rest], torch.zeros((len(src), *v.shape[1:]), device=device)])

    _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)
    for key, v in state.items():
        if isinstance(v, torch.Tensor):
            state[key] = torch.cat((v[rest], v[src]))
    return int(count.sum())


def take_best_cost(scores, allowed, limit, cost):
    """take_best with per-row costs: the best-scoring allowed rows whose summed cost stays within limit."""
    ids = allowed.nonzero(as_tuple=True)[0]
    if not limit or not len(ids):
        return ids[:0]
    ids = ids[torch.argsort(scores[ids], descending=True)]
    keep = torch.cumsum(cost[ids], 0) <= limit
    return ids[keep]
