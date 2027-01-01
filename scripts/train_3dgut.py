#!/usr/bin/env python3
"""3DGUT (gsplat UT + eval3d) with gradient densification or MCMC and measured LiDAR camera-Z supervision.

Consumes the existing COLMAP images/cameras/depths layout. PINHOLE and calibrated
OPENCV_FISHEYE are supported. Completed depth is opt-in and separately weighted.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from colmap_io import parse_colmap_images_txt, _camera_c2w
from gut_io import save_ply, training_schedule, means_learning_rate


@lru_cache(maxsize=1)
def configure_runtime():
    """Isolate JIT artifacts from other editable gsplat consumers on this host."""
    if not os.environ.get('CUDA_HOME') and (Path(sys.prefix)/'bin/nvcc').is_file():
        os.environ['CUDA_HOME'] = sys.prefix
    # pip PyTorch distributes CUDA math headers outside the conda nvcc prefix.
    import site
    includes = [str(p) for root in site.getsitepackages() for p in Path(root).glob('nvidia/*/include') if p.is_dir()]
    existing = os.environ.get('CPATH', '').split(os.pathsep)
    os.environ['CPATH'] = os.pathsep.join(dict.fromkeys(includes+[p for p in existing if p]))
    os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(Path(__file__).resolve().parents[1]/'data/cache/3dgut-extensions'))
    for key, value in dict(BUILD_2DGS='0', BUILD_3DGS='1', BUILD_3DGUT='1', BUILD_RELOC='1',
                           NUM_CHANNELS='3,4', MAX_JOBS='8').items():
        os.environ.setdefault(key, value)


def read_cameras(path, scale=1.):
    cameras = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        cid, model, sw, sh, *p = line.split()
        if model not in ('PINHOLE', 'OPENCV_FISHEYE') or len(p) != (4 if model == 'PINHOLE' else 8):
            raise ValueError(f'Unsupported camera {cid}: {model}; export calibrated PINHOLE or OPENCV_FISHEYE')
        p = np.asarray(p, np.float32)
        w, h = max(1, round(int(sw)*scale)), max(1, round(int(sh)*scale))
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]], np.float32)
        K[0] *= w/int(sw); K[1] *= h/int(sh)
        if not np.isfinite(p).all() or min(p[:2]) <= 0:
            raise ValueError(f'Invalid calibration: {cid}')
        cameras[int(cid)] = dict(id=int(cid), w=w, h=h, K=K, model='pinhole' if model == 'PINHOLE' else 'fisheye',
                                 distortion=None if model == 'PINHOLE' else p[4:])
    return cameras


def project_lidar(points, lidar_c2w, camera_w2c, camera):
    """Z-buffer actual returns; same camera projection as renderer, camera-Z not range."""
    transform = camera_w2c @ lidar_c2w
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > .1) & (xyz[:, 2] < 80)]
    if camera['model'] == 'fisheye':
        uv = cv2.fisheye.projectPoints(xyz.reshape(1, -1, 3).astype(np.float64), np.zeros(3),
                                      np.zeros(3), camera['K'].astype(np.float64),
                                      camera['distortion'].astype(np.float64))[0].reshape(-1, 2) if len(xyz) else np.empty((0, 2))
    else:
        uv = xyz @ camera['K'].T
        uv = uv[:, :2]/uv[:, 2:]
    uv = np.floor(uv+.5).astype(np.int64)
    w, h = camera['w'], camera['h']
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, z = uv[valid], xyz[valid, 2]
    buf = np.full(w*h, np.inf, np.float32)
    np.minimum.at(buf, uv[:, 1]*w+uv[:, 0], z)
    near = cv2.erode(buf.reshape(h, w), np.ones((3, 3), np.uint8)).ravel()
    ids = np.flatnonzero(np.isfinite(buf) & (buf <= np.minimum(near, 80)*1.1+.03))
    return ids, buf[ids]


class FramePrefetcher:
    """Read frames for upcoming positions of a fixed index sequence on background threads.

    ``read`` must be a pure function of the frame index, so prefetching only changes
    when a frame is read, never what is read; the training result is unchanged.
    """

    def __init__(self, read, sequence, start=0, workers=4, depth=8):
        self.read, self.sequence = read, sequence
        self.depth = max(0, depth) if workers > 0 else 0
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='frame-prefetch') if self.depth else None
        self.pending, self.next = {}, start
        self.wait_seconds = 0.

    def get(self, position):
        started = time.perf_counter()
        if self.pool is None:
            frame = self.read(int(self.sequence[position]))
        else:
            self.next = max(self.next, position)
            end = min(len(self.sequence), position + 1 + self.depth)
            while self.next < end:
                self.pending[self.next] = self.pool.submit(self.read, int(self.sequence[self.next]))
                self.next += 1
            frame = self.pending.pop(position).result()
        self.wait_seconds += time.perf_counter() - started
        return frame

    def close(self):
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def ssim(x, y):
    """11x11 Gaussian-window SSIM, valid image interior."""
    # An [H, W, 3] tensor permuted to NCHW is a channels-last view; cuDNN then runs the grouped convolutions in NHWC,
    # whose backward is 4x slower (32 ms vs 8 ms at 2048x1536, measured 2026-11-23). The raw render is not such a view
    # (sliced from 4 channels), but any op on it creates one: --appearance, --mask-dir. Same values either way.
    x, y = x.contiguous(memory_format=torch.contiguous_format), y.contiguous(memory_format=torch.contiguous_format)
    if x.is_cuda and x.dtype == torch.float32:
        # code-v12 (2026-11-27): fused-ssim (rahul-goel/fused-ssim a7c48d6), same window, constants and valid interior;
        # value within 1e-5 and gradient within 2e-5 relative of the convolution version below, fwd+bwd 0.8 vs 6.3 ms
        # at 2048x1536 (asi-gpu0). Built into $X/pylib-fused-ssim (put it on PYTHONPATH).
        try:
            from fused_ssim import fused_ssim
        except ImportError:
            fused_ssim = None
        if fused_ssim is not None:
            return fused_ssim(x, y, padding='valid')
    t = torch.arange(11, device=x.device, dtype=x.dtype)-5
    g = torch.exp(-t.square()/(2*1.5**2)); g = g/g.sum()
    kernel = (g[:, None]*g[None, :])[None, None].expand(3, 1, 11, 11).contiguous()
    conv = lambda a: F.conv2d(a, kernel, groups=3)
    mx, my = conv(x), conv(y)
    vx, vy, cov = conv(x*x)-mx*mx, conv(y*y)-my*my, conv(x*y)-mx*my
    return (((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean()


def world_noise_lr(noise_lr, scene_scale):
    """Covariance scales as s² and position LR as s: divide noise multiplier by s².

    This gives the same world-space perturbation as running in normalized scene
    coordinates and transforming the displacement back, without moving LiDAR.
    """
    return noise_lr / scene_scale**2


def opacity_reg_weight(opacity_reg, step, start):
    """Weight of the mean-opacity penalty at a 0-based training step.

    start=0 keeps the legacy always-on penalty. Under the default strategy every
    opacity reset leaves alpha at 2x the prune threshold, and Adam rescales the
    tiny mean-normalized gradient to near the full opacity learning rate for any
    Gaussian without photometric gradient in that step, so an always-on penalty
    prunes most Gaussians after each reset. Starting at --refine-stop applies it
    only after densification, resets and pruning have ended.
    """
    return opacity_reg if step >= start else 0.


def lpips_due(weight, every, start, step):
    """--lpips-weight schedule: the 0-based steps start, start + every, ... (never when weight is 0)."""
    return weight > 0 and step >= start and (step - start) % every == 0


def visibility_mask(info, n):
    """--optimizer selective update mask: Gaussians drawn in any rendered camera (gsplat radii [..., C, N, 2] or
    [..., C, N] > 0; outside the frustum, behind the near plane or culled -> 0)."""
    radii = info['radii']
    visible = (radii > 0).all(-1) if radii.dim() >= 3 and radii.shape[-1] == 2 else radii > 0
    visible = visible.reshape(-1, visible.shape[-1]).any(0)
    if visible.numel() != n:
        raise ValueError(f'Visibility mask has {visible.numel()} entries for {n} Gaussians')
    return visible


def neighbourhood_planes(xyz, k=16, chunk=500_000):
    """PCA of each point's k nearest neighbours (the point itself excluded, so an outlier cannot tilt its own plane).
    Returns centroids [N,3], eigenvalues [N,3] ascending (variance along the normal first) and eigenvectors [N,3,3]
    (columns, matching the eigenvalues)."""
    xyz = np.asarray(xyz, np.float64)
    _, index = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    centroids, values, vectors = np.empty((len(xyz), 3)), np.empty((len(xyz), 3)), np.empty((len(xyz), 3, 3))
    for s in range(0, len(xyz), chunk):
        nb = xyz[index[s:s + chunk, 1:]]
        c = nb.mean(1); d = nb - c[:, None]
        w, v = np.linalg.eigh(np.einsum('nki,nkj->nij', d, d) / k)
        centroids[s:s + chunk], values[s:s + chunk], vectors[s:s + chunk] = c, np.clip(w, 0, None), v
    return centroids, values, vectors


def plane_outliers(xyz, k=16, sigma=3., floor=.02):
    """Points farther from their neighbourhood plane than max(sigma * neighbour RMS plane residual, floor metres).
    Edges/corners have a large residual and so a large tolerance; an isolated point hovering off a surface does not."""
    centroids, values, vectors = neighbourhood_planes(xyz, k)
    distance = np.abs(np.einsum('ni,ni->n', np.asarray(xyz, np.float64) - centroids, vectors[:, :, 0]))
    return distance > np.maximum(sigma * np.sqrt(values[:, 0]), floor), distance


def surfel_frames(xyz, k=16, planarity=.25):
    """Orientation (wxyz quaternions) whose local x, y span the neighbourhood plane and local z is its normal, and a
    planar mask (normal variance < planarity x minor in-plane variance). Non-planar points keep identity."""
    from scipy.spatial.transform import Rotation
    _, values, vectors = neighbourhood_planes(xyz, k)
    frame = np.stack((vectors[:, :, 2], vectors[:, :, 1], vectors[:, :, 0]), -1)  # major, minor, normal
    frame[np.linalg.det(frame) < 0, :, 1] *= -1
    xyzw = Rotation.from_matrix(frame).as_quat()
    quats = np.concatenate((xyzw[:, 3:], xyzw[:, :3]), 1)
    planar = values[:, 0] < planarity * values[:, 1]
    quats[~planar] = [1., 0., 0., 0.]
    return quats, planar, values


def multi_step_views(schedule, step):
    """Views averaged per optimizer step at this step for a ((start, N), ...) Multi-step Update schedule."""
    views = 1
    for start, size in schedule:
        if step >= start: views = size
    return views


RENDERERS = ('3dgut', 'classic')


def renderer_options(frame, renderer, absgrad=False, rasterize_mode='classic'):
    """3dgut: unscented-transform projection with per-ray 3D evaluation (distortion-aware, no
    differentiable 2D means). classic: EWA splatting of projected 2D Gaussians (pinhole only), whose
    differentiable means2d also provides gsplat's AbsGS homodirectional gradient when absgrad=True.
    rasterize_mode='antialiased' enables Mip-Splatting's 2D opacity compensation filter."""
    if renderer == '3dgut':
        if absgrad: raise ValueError('absgrad needs the classic renderer (eval3d has no 2D-mean gradient)')
        if rasterize_mode != 'classic': raise ValueError('3dgut renderer only supports rasterize_mode=classic')
        return dict(with_ut=True, with_eval3d=True, global_z_order=True, radial_coeffs=frame['distortion'])
    if renderer != 'classic': raise ValueError(f'Unknown renderer {renderer}')
    if frame['camera']['model'] != 'pinhole' or frame['distortion'] is not None:
        raise ValueError('The classic renderer supports undistorted pinhole cameras only')
    return dict(rasterize_mode=rasterize_mode, absgrad=absgrad)


def sh_degree_at(step, interval, degree, start_deg=0):
    """SH degree used at `step`: starts at `start_deg`, adds one band every `interval` steps up to `degree`."""
    return min(int(start_deg) + max(0, int(step)) // int(interval), int(degree))


def render(params, frame, degree, renderer='3dgut', absgrad=False, sh_keep=None, opacity_keep=None, render_mode='RGB+ED', rasterize_mode='classic'):
    """sh_keep: optional multiplier [N, coefficients, 1] for shN (training-only SH dropout, gut_sh_dropout.py);
    opacity_keep: optional multiplier [N] for the opacities (training-only anchor dropout, gut_anchor_dropout.py)."""
    configure_runtime()
    from gsplat import rasterization
    c = frame['camera']
    out = rasterization(params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(),
                         params['opacities'].sigmoid() if opacity_keep is None else params['opacities'].sigmoid()*opacity_keep,
                         torch.cat([params['sh0'], params['shN'] if sh_keep is None else params['shN']*sh_keep], 1),
                         frame['view'], frame['K'], c['w'], c['h'], sh_degree=degree, packed=False,
                         camera_model=c['model'], render_mode=render_mode, near_plane=.1, far_plane=80,
                         **renderer_options(frame, renderer, absgrad, rasterize_mode=rasterize_mode))
    if params.get('exposure_table') is not None and c.get('id') is not None:
        gain = exposure_gain(params, c['id'], frame['view'][0])
        out = (torch.cat([out[0][..., :3]*gain, out[0][..., 3:]], -1),) + tuple(out[1:])
    return out


def exposure_gain(params, camera_id, view):
    """Pose-conditioned exposure (--exposure-field pose): kernel average of the learned per-exposure training
    gains of the same physical camera, weighted by camera-centre distance (sigma, m) and viewing-direction
    agreement (tau). Table rows: centre(3), forward(3), physical camera index, gain(3). Applied to the
    Gaussian colour only (not the background layer); depth is unchanged."""
    table, sigma, tau = params['exposure_table'], params['exposure_kernel'][0], params['exposure_kernel'][1]
    centre, forward = -view[:3, :3].T @ view[:3, 3], view[2, :3]
    logw = -(table[:, :3]-centre).square().sum(-1)/(2*sigma**2) + (table[:, 3:6] @ forward - 1)/tau
    logw = torch.where(table[:, 6] == params['exposure_cam_group'][camera_id], logw, torch.full_like(logw, -torch.inf))
    return torch.softmax(logw, 0) @ table[:, 7:10]


def render_features(params, frame, features, renderer='3dgut', rasterize_mode='classic'):
    """Render per-Gaussian [N,3] features with the training camera and renderer settings."""
    configure_runtime()
    from gsplat import rasterization
    c = frame['camera']
    return rasterization(params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(),
                         params['opacities'].sigmoid(), features, frame['view'], frame['K'], c['w'], c['h'],
                         sh_degree=None, packed=False, camera_model=c['model'], render_mode='RGB',
                         near_plane=.1, far_plane=80, **renderer_options(frame, renderer, rasterize_mode=rasterize_mode))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', choices=['default', 'mcmc', 'spirula-mcmc'], default='default')
    parser.add_argument('--renderer', choices=RENDERERS, default='3dgut',
                        help='3dgut: UT projection + 3D evaluation (distortion-aware). classic: standard 3DGS EWA '
                             'rasterization (undistorted pinhole only), densified from its own 2D-mean gradient; evaluation '
                             'uses the same renderer')
    parser.add_argument('--grow-grad2d', type=float, default=.0002)
    parser.add_argument('--absgs-grad2d', type=float, default=0.,
                        help='Opt-in AbsGS (arXiv 2404.10484; official default 0.0004): large Gaussians split when their '
                             'mean homodirectional gradient exceeds this, small ones still clone by --grow-grad2d. '
                             'Needs --renderer classic and the default strategy; 0 disables')
    parser.add_argument('--split-mode', choices=['random', 'long_axis', 'structure'], default='random',
                        help="random: gsplat split (children ~ N(mean, Sigma), full opacity). long_axis: ImprovedGS "
                             "Long-Axis Split (arXiv 2508.12313): children at +-offset*L0 on the longest axis, inside the parent. "
                             "structure (trainer-staged-v7, gut_structure.py): SAD-GS structure-aware split (arXiv 2604.28016): "
                             "ceil(sqrt(eta)) children per axis on a grid, eta = projected axis / local texture wavelength")
    parser.add_argument('--structure-max-k', type=int, default=4, help='--split-mode structure: most children per axis')
    parser.add_argument('--structure-scale-power', type=float, default=1., help='--split-mode structure: child scale = s / n^power (paper 1.0)')
    parser.add_argument('--structure-every', type=int, default=10, help='--split-mode structure: steps between eta updates (paper code 10)')
    parser.add_argument('--structure-levels', type=int, default=4, help='--split-mode structure: structure-tensor levels (paper 4)')
    parser.add_argument('--structure-normal-single', action='store_true',
                        help='trainer-staged-v9, --split-mode structure: one child along the surface normal (the local axis most '
                             'aligned with the LiDAR plane normal, else the shortest axis); the fallback 2-split takes the longest other axis')
    parser.add_argument('--structure-opacity', choices=('parent', 'revised'), default='parent',
                        help="trainer-staged-v9, --split-mode structure: children keep the parent's opacity (SAD-GS) or get "
                             "1 - (1 - a)^(1/N), N = children (N = 2: gsplat's revised opacity, arXiv 2404.06109)")
    parser.add_argument('--sad-split-ratio', type=float, default=.8, help='--detail-select sad: share of active views with eta > 1 to split (paper 0.8)')
    parser.add_argument('--sad-prune-ratio', type=float, default=.8, help='--detail-select sad: share of active views with eta < 0.1 to prune (paper 0.8)')
    parser.add_argument('--sad-prune-opacity', type=float, default=.1, help='--detail-select sad: prune only below this opacity (paper 0.1)')
    parser.add_argument('--sad-transmittance', type=float, default=.8, help='--detail-select sad: active view needs mean transmittance above this (SADGS T&T 0.8)')
    parser.add_argument('--sad-opacity', type=float, default=.05, help='--detail-select sad: active view needs opacity above this (SADGS 0.05)')
    parser.add_argument('--sad-grad', type=float, default=2e-5, help='--detail-select sad: active view needs |screen gradient| (3DGS units) above this (SADGS 2e-5)')
    parser.add_argument('--sad-per-axis', action='store_true',
                        help='trainer-staged-v12, --detail-select sad: split / prune shares counted per axis (paper Sec. 3.4); a '
                             'Gaussian splits if one axis qualifies and only qualifying axes get more than one child; prune needs every axis')
    parser.add_argument('--sad-split-grad', type=float, default=0.,
                        help="trainer-staged-v12, --detail-select sad: a split also needs the window's mean screen gradient (3DGS "
                             "units) >= this (SADGS code 1e-5); 0 = off")
    parser.add_argument('--sad-clone-size', type=float, default=0.,
                        help='trainer-staged-v13, --detail-select sad: a row chosen by the SAD-GS rule is cloned if its longest axis '
                             '<= this (m), split otherwise (SADGS code: 0.001 x camera extent, e.g. ~0.015); 0 = the footprint test')
    parser.add_argument('--sad-opacity-prune', type=float, default=0.,
                        help='trainer-staged-v14, --detail-select sad: at every SAD-GS round prune opacity below this (SADGS code 0.1); 0 = off')
    parser.add_argument('--sad-opacity-clamp', type=float, default=0.,
                        help='trainer-staged-v14, --detail-select sad: after every SAD-GS round clamp opacities to <= this, Adam moments '
                             'of the opacities reset (SADGS code 0.8); 0 = off')
    parser.add_argument('--sad-screen-px', type=float, default=0.,
                        help='trainer-staged-v14, --detail-select sad: after the first opacity reset, at every SAD-GS round prune '
                             'Gaussians whose screen radius (3 sigma) exceeded this in the round (SADGS 20 px at ~1,300 px width; '
                             'its code never applies it, see NOTES); children of the round are kept; 0 = off')
    parser.add_argument('--absgs-every', type=int, default=0,
                        help='trainer-staged-v14, staged growth: an AbsGS densification every N steps between the rounds '
                             '(SADGS: every 100 iterations, rounds every 500); 0 = off')
    parser.add_argument('--absgs-split-grad', type=float, default=4e-4, help='--absgs-every: absgrad threshold of the 3DGS split (SADGS 4e-4)')
    parser.add_argument('--sad-coverage', action='store_true',
                        help='trainer-staged-v11, with --detail-select sad: the SAD-GS rule and its eta prune also in the coverage '
                             'phase (from the first growth round), replacing the gradient choice there; LiDAR coverage seeds stay')
    parser.add_argument('--detail-select', choices=('error', 'frequency', 'sad'), default='error',
                        help='trainer-staged-v8, staged growth: detail-phase choice by the error score (default) or by the SAD-GS '
                             'frequency ratio: the second-largest per-view max_k eta of the round window (two-view support), > 1')
    parser.add_argument('--coverage-relax-surfaces', action='store_true',
                        help='trainer-staged-v8, staged growth: LiDAR coverage seeds may also go into floor / wall cells that already '
                             'hold a Gaussian centre (two camera positions still have to show too little surface weight)')
    parser.add_argument('--branch-change', default='',
                        help='trainer-staged-v8 with --resume: comma-separated config keys that may differ from the checkpoint '
                             '(densification rules only: split_mode, structure_*, detail_select, coverage_relax_surfaces); '
                             'one checkpoint branches into several arms')
    parser.add_argument('--split-offset', type=float, default=.45, help='long_axis: child offset / longest scale (paper 0.45)')
    parser.add_argument('--split-opacity', type=float, default=.6, help='long_axis: child opacity / parent opacity (paper 0.6)')
    parser.add_argument('--recovery-prune-steps', type=lambda s: tuple(int(x) for x in s.split(',') if x), default=(),
                        help='ImprovedGS Recovery-Aware Pruning steps, comma separated (paper: 3300,6300)')
    parser.add_argument('--recovery-prune-frac', type=float, default=0., help='Lowest-opacity fraction removed at those steps (paper 0.2)')
    parser.add_argument('--growth-curve', choices=['none', 'sqrt'], default='none',
                        help='sqrt: ImprovedGS Growth Control, cap rises from the first-refinement count to --cap-max as sqrt of refine progress')
    parser.add_argument('--multi-step', type=lambda s: tuple(tuple(int(v) for v in x.split(':')) for x in s.split(',') if x), default=(),
                        help='ImprovedGS Multi-step Update after densification: "start:N,..." accumulates N views per '
                             'optimizer step from each start (paper: 15000:5,22500:20); starts must be >= --refine-stop')
    parser.add_argument('--opacity-reduce-every', type=int, default=0,
                        help='Opt-in AbsGS floater removal (official 500): every N steps cap opacity at 0.8 and reset '
                             'its Adam moments, over the whole run except the final step; 0 disables')
    parser.add_argument('--reset-every', type=int, default=3000)
    parser.add_argument('--reset-stop', type=int, help='Exclusive stop for opacity resets, independent of refinement')
    parser.add_argument('--refine-pause-after-reset', type=int, default=0,
                        help='Default strategy: no refinement for this many steps after the start and after every opacity '
                             'reset, and the statistics gathered meanwhile are discarded (one epoch = number of training '
                             'images); the first refinement follows a full --refine-every window. 0 = legacy')
    parser.add_argument('--grow-limit', type=int, default=0,
                        help='Default strategy: at most this many new Gaussians per refinement, all growth sources '
                             'together (--error-densify only limits the error-selected ones); 0 = only --cap-max limits')
    parser.add_argument('--late-prune', type=str, default='',
                        help='Opt-in late pruning by contribution rank, "STEP:K,..." with steps in [--refine-stop, --steps): '
                             'at the start of STEP every training view is scored and a Gaussian is kept only if it is among '
                             'the K strongest contributors of some pixel in some view (K=1: Mini-Splatting intersection '
                             'preserving; gut_contribution.py). A checkpoint of the unpruned model is written first')
    parser.add_argument('--grow-fraction', type=float, default=0.,
                        help='code-v14: at most this fraction of the current Gaussian count is added per refinement (0.05 = '
                             '+5%%, as 3DGS-MCMC); with --grow-limit and --cap-max the smallest limit wins; 0 = off')
    parser.add_argument('--max-elongation', type=float, default=0.,
                        help='code-v14 (gut_shape.py): after every step shorten each Gaussian\'s long axis to at most this '
                             'times its middle axis (0 = off); against opaque needles that show as streaks off the path')
    parser.add_argument('--min-thickness', type=float, default=0.,
                        help='code-v14 (gut_shape.py): after every step raise each Gaussian\'s thinnest axis to at least this '
                             'many metres (0 = off)')
    parser.add_argument('--max-size', type=float, default=0.,
                        help='code-v17 (gut_shape.py): after every step shorten each Gaussian\'s axes to at most this many '
                             'metres (0 = off)')
    parser.add_argument('--min-width', type=float, default=0.,
                        help='code-v17 (gut_shape.py): after every step raise each Gaussian\'s middle axis (a needle\'s '
                             'width) to at least this many metres (0 = off)')
    parser.add_argument('--erank-reg', type=float, default=0.,
                        help='exp/share-parity (gut_shape.erank_penalty): weight of the effective-rank regulariser on the '
                             'Gaussians visible in the view (pushes needles towards discs; 0 = off)')
    parser.add_argument('--erank-start', type=int, default=0, help='First step of --erank-reg')
    parser.add_argument('--erank-eps', type=float, default=1e-2, help='epsilon of --erank-reg (penalty at a perfect needle = -log eps)')
    parser.add_argument('--erank-mode', choices=['erank', 'ratio'], default='erank',
                        help='trainer-v20: erank = effective-rank penalty (rounds every Gaussian); ratio = hinge '
                             'relu(log(s1/s2) - log(--erank-ratio))^2, free below the ratio (keeps thin seam / stroke Gaussians)')
    parser.add_argument('--erank-ratio', type=float, default=6., help='--erank-mode ratio: largest s1/s2 that is not penalised')
    parser.add_argument('--flat-reg', type=float, default=0., help='trainer-v21: weight of the flatness hinge relu(log(s3/s2) - log(--flat-ratio))^2 on the visible Gaussians (0 = off)')
    parser.add_argument('--flat-ratio', type=float, default=.25, help='--flat-reg: largest s3/s2 that is not penalised')
    parser.add_argument('--surface-thickness', type=Path,
                        help='trainer-v23: planar LiDAR voxel grid (build_surface_grid.py) for --surface-thickness-reg')
    parser.add_argument('--surface-thickness-reg', type=float, default=0.,
                        help='weight of relu(log(sigma_n / --surface-thickness-max))^2, sigma_n = extent along the nearest LiDAR '
                             'plane normal, on visible Gaussians within --surface-thickness-dist of a plane')
    parser.add_argument('--surface-thickness-max', type=float, default=.01, help='sigma_n (m) that is not penalised')
    parser.add_argument('--surface-thickness-dist', type=float, default=.12, help='plane search distance (m)')
    parser.add_argument('--surface-thickness-every', type=int, default=100, help='steps between normal lookups (and after every topology change)')
    parser.add_argument('--surface-front-reg', type=float, default=0.,
                        help='trainer-v24: weight of (relu(d - --surface-front-max) / 1 cm)^2, d = distance of a Gaussian centre in front '
                             'of the nearest LiDAR plane (needs a --surface-thickness grid built with --cameras)')
    parser.add_argument('--surface-front-max', type=float, default=.01, help='distance in front of the plane (m) that is not penalised')
    parser.add_argument('--surface-reach', type=float, default=0.,
                        help='trainer-staged-v2: also give the --surface-thickness-reg (and --surface-behind-reg) plane to Gaussians '
                             'the 27-voxel lookup misses, if a planar voxel lies within this distance (m) along its normal and the '
                             'ellipsoid reaches it (|d| <= 3 sigma_n); gut_shape.SurfaceReach. The front penalty keeps the near lookup. 0 = off')
    parser.add_argument('--surface-reach-lateral', type=float, default=.12, help='--surface-reach: largest distance across the plane from the voxel centroid (m)')
    parser.add_argument('--surface-reach-cell', type=float, default=.08, help='--surface-reach: cell of the nearest-plane field (m)')
    parser.add_argument('--surface-behind-reg', type=float, default=0.,
                        help='trainer-staged-v2: weight of (relu(-d - --surface-behind-max) / 1 cm)^2 for Gaussians centred behind their '
                             'LiDAR plane whose ellipsoid still reaches it (needs --surface-thickness)')
    parser.add_argument('--surface-behind-max', type=float, default=.02, help='distance behind the plane (m) that is not penalised')
    parser.add_argument('--behind-prune', type=lambda s: tuple(int(x) for x in s.split(',') if x), default=(),
                        help='trainer-staged-v3: at the start of these steps remove the Gaussians deeper than --behind-prune-depth behind '
                             'their LiDAR plane (27-voxel lookup, else --surface-reach) whose ellipsoid does not reach it (-d > 3 sigma_n) '
                             'and that are never among the --behind-prune-keep strongest contributors of a pixel in the scored training views')
    parser.add_argument('--behind-prune-depth', type=float, default=.05, help='--behind-prune: depth behind the plane (m)')
    parser.add_argument('--behind-prune-keep', type=int, default=4, help='--behind-prune: kept if among this many strongest contributors')
    parser.add_argument('--behind-prune-stride', type=int, default=2, help='--behind-prune: score every n-th training view')
    parser.add_argument('--large-split-plane-only', action='store_true',
                        help='trainer-staged-v3: --large-split only for Gaussians with a LiDAR plane (27-voxel lookup or --surface-reach)')
    parser.add_argument('--large-split-round', type=float, default=0.,
                        help='trainer-staged-v3: --large-split choices with s1/s2 below this are split by the 3DGS rule (children drawn '
                             'from the parent, all axes / 1.6) instead of --split-mode; 0 = off')
    parser.add_argument('--large-split-round-inplane', action='store_true',
                        help='trainer-staged-v4: --large-split-round children drawn in the LiDAR plane (normal component removed)')
    parser.add_argument('--large-split-round-revised', action='store_true',
                        help='trainer-staged-v4: --large-split-round children get opacity 1 - sqrt(1 - a) (arXiv 2404.06109) instead of a')
    parser.add_argument('--large-split-round-snap', type=float, default=0.,
                        help='trainer-staged-v4: children of --large-split-round parents whose ellipsoid reaches the plane '
                             '(|d| <= this x extent along the normal) are put on the plane; 0 = off')
    parser.add_argument('--elong-opacity-reg', type=float, default=0.,
                        help='trainer-v25: weight of sigmoid(opacity) x relu(log(s1/s2) - log(--elong-opacity-ratio)) on visible Gaussians '
                             '(elongation detached: elongated Gaussians fade, as in 赛尔\'s model)')
    parser.add_argument('--elong-opacity-ratio', type=float, default=3., help='s1/s2 above which --elong-opacity-reg acts')
    parser.add_argument('--grad-densify', type=int, default=0,
                        help='trainer-v27: extra growth slots per refinement (on top of --error-densify / --grow-limit, within --cap-max) '
                             'for the highest screen-gradient candidates (> --grow-grad2d; AbsGS gradient with --absgs-grad2d) not picked by the error rule')
    parser.add_argument('--lfcf-every', type=int, default=0,
                        help='trainer-efa-v1: EFA-GS (arXiv 2508.02493) Low-Frequency-Come-First round on every N-th refinement '
                             '(the reference uses 2), the other rounds stay clone / split; 0 disables. Classic renderer only')
    parser.add_argument('--lfcf-cmax', type=float, default=1.5, help='LFCF scale factor for the nearest Gaussians (reference run scripts: 1.5)')
    parser.add_argument('--lfcf-cmin', type=float, default=1., help='LFCF scale factor for the farthest Gaussians')
    parser.add_argument('--lfcf-diffscale', action=argparse.BooleanOptionalAction, default=True,
                        help='LFCF: volume-preserving per-axis factors (reference run scripts) instead of one factor for all axes')
    parser.add_argument('--lfcf-tolerance', type=float, default=1e-5, help='LFCF: a gradient counts as fallen when it is below the previous one by more than this')
    parser.add_argument('--lfcf-pow', type=float, default=1., help='LFCF: exponent of the decay of the factor over the refinement window')
    parser.add_argument('--split-large', action=argparse.BooleanOptionalAction, default=False,
                        help='trainer-efa-v1: at every refinement split every Gaussian whose longest axis exceeds --grow-scale3d x scene scale, '
                             'whatever its gradient (within --cap-max)')
    parser.add_argument('--prune-screen-px', type=float, default=0.,
                        help='trainer-efa-v1: after the first opacity reset remove Gaussians whose screen radius exceeded this many pixels '
                             'in the round; 0 disables (the 3DGS / EFA-GS reference code never applies its 20 px rule, issue #123)')
    parser.add_argument('--init-fill-voxel', type=float, default=0.,
                        help='trainer-efa-v1: voxel size (m) for the sparse points added by --init-fill-distance; 0 = --init-voxel')
    parser.add_argument('--large-split', choices=('none', 'screen', 'absgs', 'pixelgs'), default='none',
                        help='trainer-staged-v2 (staged growth only): up to --large-split-fraction of every round goes to Gaussians '
                             'chosen by one more rule, cloned / split by the --split-footprint test. screen: largest 1-sigma footprint '
                             'of the round > threshold px; absgs: mean AbsGS homodirectional gradient > threshold; pixelgs: '
                             'Pixel-GS pixel-weighted gradient > threshold. Ranked by the same score')
    parser.add_argument('--large-split-fraction', type=float, default=.2, help='--large-split: largest share of a round budget')
    parser.add_argument('--large-split-threshold', type=float, default=0.,
                        help='--large-split threshold (0 = default: screen 50 px, absgs 0.0008, pixelgs 0.0002)')
    parser.add_argument('--split-size-rule', choices=('footprint', 'scene', 'mixed'), default='footprint',
                        help='trainer-staged-v1: clone-or-split test with --split-footprint > 0. footprint: clone iff the footprint is at most '
                             '--split-footprint px (as before); scene: the 3DGS rule, clone iff the longest axis <= --grow-scale3d x scene scale; '
                             'mixed (staged growth only): scene for gradient-chosen, footprint for error-chosen Gaussians')
    parser.add_argument('--size-prune-start', type=int, default=0,
                        help='trainer-staged-v1: from this step every refinement prune also removes Gaussians whose longest axis exceeds '
                             '--size-prune-scale x scene scale (3DGS: 0.1 x extent after 3000 of 30000 steps); 0 = off. '
                             'After --refine-stop use --size-prune-every')
    parser.add_argument('--staged-densify-cache', type=Path,
                        help='Enable coverage-first, detail-second densification with a build_lidar_depth.py cache (classic PINHOLE)')
    parser.add_argument('--densify-detail-epoch', type=float, default=5.,
                        help='End the coverage phase at this epoch, rounded up to a refinement boundary; 0 = no coverage phase (trainer-staged-v16)')
    parser.add_argument('--densify-grad-fraction', type=float, default=.1,
                        help='Reserve this fraction of each staged round budget for qualifying screen gradients')
    parser.add_argument('--densify-coverage-fraction', type=float, default=.1,
                        help='Maximum fraction of the detail phase budget still available for LiDAR surface seeds')
    parser.add_argument('--densify-coverage-voxel', type=float, default=.05,
                        help='World-space voxel size in metres for staged LiDAR coverage votes and seeding')
    parser.add_argument('--densify-reference-views', type=int, default=16,
                        help='Number of fixed training views available for matched split progress measurements')
    parser.add_argument('--far-grid', type=Path, help='trainer-v26: distance-to-LiDAR grid (build_distance_grid.py) for --far-opacity-reg')
    parser.add_argument('--far-opacity-reg', type=float, default=0.,
                        help='weight of sigmoid(opacity) x clamp((d - --far-start) / --far-ramp, 0, 1), d = centre distance to the LiDAR cloud')
    parser.add_argument('--far-start', type=float, default=.2, help='distance (m) where --far-opacity-reg starts')
    parser.add_argument('--far-ramp', type=float, default=.3, help='distance (m) over which --far-opacity-reg reaches full weight')
    parser.add_argument('--floor-cloud', type=Path,
                        help='trainer-staged-v15 (gut_floor_cut.py): LiDAR cloud (+Y up) giving the floor height field of '
                             '--floor-cut / --floor-deep-opacity-reg (gut_mirror.floor_grid, as the floor mirror)')
    parser.add_argument('--floor-cut', type=float, default=0.,
                        help='remove initial points and Gaussians whose centre is more than this many metres below the floor, '
                             'at every refinement prune and every --size-prune-every step; 0 = off')
    parser.add_argument('--floor-deep-opacity-reg', type=float, default=0.,
                        help='weight of mean_visible(sigmoid(opacity) x clamp((depth below floor - --floor-deep-depth) / '
                             '--floor-deep-ramp, 0, 1)): fades the mirror world under the floor instead of removing it')
    parser.add_argument('--floor-deep-depth', type=float, default=.3, help='depth below the floor (m) where --floor-deep-opacity-reg starts')
    parser.add_argument('--floor-deep-ramp', type=float, default=.1, help='depth (m) over which --floor-deep-opacity-reg reaches full weight')
    parser.add_argument('--stop-after', type=int, default=0,
                        help='exp/share-parity: write a checkpoint after this many steps and stop (proxy runs on the full '
                             'schedule; no model.ply, no final prunes); 0 = off')
    parser.add_argument('--free-space', type=Path,
                        help='code-v16 (gut_free_space.py): prunable LiDAR free-space grid (npz). Gaussians whose centre lies '
                             'in space that LiDAR rays crossed, away from every scanned surface, are removed every '
                             '--free-space-every steps (after that step\'s refinement) and once after the last step')
    parser.add_argument('--free-space-faint', type=Path,
                        help='trainer-staged-v16: free-space grid (npz); Gaussians whose centre lies in it AND whose opacity is '
                             'below --free-space-faint-opacity are removed at every refinement prune and are never chosen for '
                             'clone / split (gradient, error, SAD-GS, large-split picks)')
    parser.add_argument('--free-space-faint-opacity', type=float, default=.1, help='opacity limit of --free-space-faint')
    parser.add_argument('--free-space-every', type=int, default=0, help='Steps between free-space prunes (default: --refine-every)')
    parser.add_argument('--error-aggregate', choices=['max', 'coverage'], default='max',
                        help='code-v16, --error-select topk: how a Gaussian\'s per-view error scores of a refinement window are '
                             'combined. max: the worst view (Revising Densification). coverage: mean weighted by the pixels it '
                             'covers in each view, sum_k c_k s_k / sum_k c_k with c_k = its summed blend weight (Pixel-GS '
                             'averaging: views that see it large count more, one odd view counts little)')
    parser.add_argument('--error-near', type=float, default=0.,
                        help='code-v16, --error-select topk: scale a view\'s error score by clip(z / this, 0, 1)^2, z = camera '
                             'depth of the Gaussian in metres (Pixel-GS: less growth right in front of a camera); 0 = off')
    parser.add_argument('--size-prune-every', type=int, default=0,
                        help='After --refine-stop, every N steps remove Gaussians larger than --size-prune-scale x scene_scale '
                             '(gsplat applies this only at refinement steps between the first reset and --refine-stop) and, with '
                             '--scene-box, those whose centre is outside the box. 0 = off (gut_bounds.py)')
    parser.add_argument('--size-prune-scale', type=float, default=.1,
                        help='Largest-axis limit of --size-prune-every as a fraction of scene_scale (gsplat prune_scale3d)')
    parser.add_argument('--scene-box', type=str, default='',
                        help='x0,y0,z0,x1,y1,z1 in the dataset frame: initial points outside are dropped and Gaussians whose '
                             'centre leaves it are removed at every refinement prune and every --size-prune-every step; far '
                             'content is left to --background environment')
    parser.add_argument('--late-prune-topk', type=int, default=8, help='Contributors ranked per pixel (K <= this)')
    parser.add_argument('--late-prune-stride', type=int, default=1, help='Score every n-th training view')
    parser.add_argument('--checkpoint-at', type=lambda s: tuple(int(x) for x in s.split(',') if x), default=(),
                        help='Extra checkpoint steps, comma separated (in addition to --checkpoint-every)')
    parser.add_argument('--optimizer', choices=['adam', 'selective', 'selective-bc'], default='adam',
                        help='selective: gsplat SelectiveAdam (Taming 3DGS): each step updates only the Gaussians visible in '
                             'the rendered view (projected radius > 0), so regularizer gradients (e.g. --opacity-reg) act '
                             'only when the photometric loss also sees the Gaussian. Note the gsplat kernel has no Adam '
                             'bias correction')
    parser.add_argument('--means-lr-scale', type=float, default=1.,
                        help='Multiply the position learning rate (0.00016 x scene scale, same decay) by this factor')
    parser.add_argument('--lpips-weight', type=float, default=0.,
                        help='Add weight x LPIPS(render, photo) to the loss every --lpips-every steps from --lpips-start '
                             '(default: --refine-stop, i.e. after densification); 0 disables')
    parser.add_argument('--lpips-every', type=int, default=10)
    parser.add_argument('--lpips-start', type=int, help='First step of the LPIPS term (default --refine-stop)')
    parser.add_argument('--lpips-net', choices=['vgg', 'alex'], default='vgg', help='LPIPS backbone (v0.1 linear heads)')
    parser.add_argument('--detail-radius', type=float, default=0., help='Opt-in residual-guided split radius in pixels; 0 disables')
    parser.add_argument('--detail-residual', type=float, default=.04)
    parser.add_argument('--split-footprint', type=float, default=0.,
                        help='Opt-in clone/split rule: split a chosen Gaussian when its largest std dev projects to more '
                             'than this many pixels in its best-resolved view; 0 keeps the scene-scale rule')
    parser.add_argument('--error-densify', type=int, default=0,
                        help='Opt-in: each refinement also grows the top-K Gaussians by blend-weighted RGB error mass '
                             '(worst view since last refinement); 0 disables. Costs one extra feature render per step')
    parser.add_argument('--error-floor', type=float, default=.05, help='Per-pixel mean |RGB residual| ignored by error densification')
    parser.add_argument('--error-min', type=float, default=10., help='Minimum error score for error densification (units depend on --error-score)')
    parser.add_argument('--error-highpass', type=float, default=0.,
                        help='Gaussian sigma in pixels; subtract the blurred RGB residual so only edge/texture error counts; 0 disables')
    parser.add_argument('--error-select', choices=['topk', 'fixable'], default='topk',
                        help='topk: grow the --error-densify largest worst-view scores above --error-min (legacy). '
                             'fixable: grow every Gaussian whose detail deficit (photo minus render high-pass energy) is a robust outlier in >=2 views, with a footprint above '
                             '1 px, stalled optimization and (at the split-footprint limit) progress since its lineage was last grown; --error-densify is only a safety '
                             'limit and --error-floor/--error-min/--error-score are unused (gut_refinement.AuditedGutStrategy)')
    parser.add_argument('--error-noise-k', type=float, default=3.,
                        help='fixable only: per-view detail-deficit outlier threshold, in robust (MAD) sigmas above the median')
    parser.add_argument('--error-strikes', type=int, default=2,
                        help='fixable only: consecutive growths without progress a lineage may make above the split '
                             'limit before it is blocked (thin edges need several splits before their error drops)')
    parser.add_argument('--error-score', choices=['mass', 'line'], default='mass',
                        help='mass: sum of weight x error (favors large Gaussians); line: mass/sqrt(coverage), size-independent for thin edges')
    parser.add_argument('--random-split', type=int, default=0,
                        help='Opt-in Random Splitting (arXiv 2607.17965): each refinement also splits this many uniformly '
                             'sampled large Gaussians regardless of gradient, budget reserved first; 0 disables')
    parser.add_argument('--random-split-every', type=int, default=0,
                        help='0: random split at refinement events; K>0: every K training steps within the refine window (ExploreGS official: 1)')
    parser.add_argument('--random-split-weight', choices=['uniform-large', 'scale'], default='uniform-large',
                        help='uniform-large: uniform over sigma_max > grow_scale3d*scene_scale; scale: multinomial weighted by mean scale over all')
    parser.add_argument('--random-split-reset', action='store_true',
                        help='Clear accumulated gradient statistics after each random split (as ExploreGS densification_postfix)')
    parser.add_argument('--audit-refinement', action='store_true')
    parser.add_argument('--prune-inactive', action=argparse.BooleanOptionalAction, default=True,
                        help='At completion remove Gaussians below native alpha cutoff (1/255), preserving optimizer state')
    parser.add_argument('--save-renders', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--surface-weight', type=float, default=0.)
    parser.add_argument('--normal-weight', type=float, default=0.)
    parser.add_argument('--thickness-weight', type=float, default=0.)
    parser.add_argument('--contribution-weight', type=float, default=0.)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--sh-degree', type=int, choices=range(4), default=3,
                        help='Training and exported SH degree (0 = DC only; 3 recommended for view-dependent specular highlights)')
    parser.add_argument('--sh-degree-interval', type=int, default=1000,
                        help='Steps per SH band during warm-up: degree = min(step // INTERVAL, --sh-degree). 1000 is the '
                             '3DGS value (there 3-7 epochs); with 4530 images per epoch 4530 = one band per epoch')
    parser.add_argument('--sh-dropout', type=float, default=0.,
                        help='Opt-in SH dropout (DropAnSH-GS arXiv 2602.20933, gut_sh_dropout.py): in every training step '
                             'this share of the Gaussians is rendered without the SH bands above a scheduled degree; '
                             '0 disables (paper: 0.2)')
    parser.add_argument('--sh-dropout-schedule', type=str, default='',
                        help='"STEP:DEGREE,...": highest SH degree the dropped Gaussians keep from STEP on, no dropout '
                             'before the first STEP; default is the paper schedule, degree 0 / 1 / 2 from 20 / 40 / 60 '
                             'percent of --steps')
    parser.add_argument('--anchor-dropout', type=float, default=0.,
                        help='Opt-in anchor dropout (DropAnSH-GS arXiv 2602.20933, gut_anchor_dropout.py): final share of '
                             'the Gaussians drawn as anchors per training step; each anchor is rendered with zero opacity '
                             'together with its nearest neighbours. Grows linearly from 0; 0 disables (paper: 0.02)')
    parser.add_argument('--anchor-dropout-k', type=int, default=10, help='Neighbours dropped with every anchor (paper: 10)')
    parser.add_argument('--anchor-dropout-start', type=int, default=0, help='Step at which the linear growth starts')
    parser.add_argument('--anchor-dropout-refresh', type=int, default=2000,
                        help='Rebuild the neighbour index after this many steps (and whenever the Gaussian set changes)')
    parser.add_argument('--scale', type=float, default=1.)
    parser.add_argument('--depth-weight', type=float, default=.1)
    parser.add_argument('--depth-weight-final', type=float, default=None,
                        help='Linearly anneal --depth-weight to this value at the last step (default: constant)')
    parser.add_argument('--depth-cache', type=Path, help='Opt-in fused camera-Z cache; original measured pixels retain priority')
    parser.add_argument('--packet-depth', action=argparse.BooleanOptionalAction, default=True,
                        help='Include the paired LiDAR packet projection in direct depth supervision; '
                             '--no-packet-depth supervises only the --depth-cache pixels')
    parser.add_argument('--completion-cache', type=Path, help='Optional external dense camera-Z completion cache')
    parser.add_argument('--completion-weight', type=float, default=0.)
    parser.add_argument('--completion-pixels', type=int, default=8192)
    parser.add_argument('--surface-alpha-cache', type=Path,
                        help='LiDAR camera-Z cache (build_lidar_depth.py): its valid pixels see a surface within range, so the '
                             'accumulated alpha is pushed to 1 there (keeps --background environment from showing through walls)')
    parser.add_argument('--surface-alpha-weight', type=float, default=0., help='Weight of mean(1 - alpha) on those pixels')
    parser.add_argument('--surface-alpha-pixels', type=int, default=16384, help='Fixed sampled pixels per training image')
    parser.add_argument('--surface-alpha-start', type=int, help='First step of the term (default: --refine-stop, after the opacity resets)')
    parser.add_argument('--los-cache', type=Path,
                        help='trainer-staged-v5 (gut_line_of_sight.py): dense LiDAR-render camera-Z cache for the line-of-sight '
                             'loss: the image weight of Gaussians centred more than --los-eps behind the LiDAR surface of '
                             'their pixel is penalised (classic renderer, pinhole)')
    parser.add_argument('--los-weight', type=float, default=0., help='Weight of the mean behind weight over LiDAR-surface pixels')
    parser.add_argument('--los-eps', type=float, default=.3, help='Depth behind the LiDAR surface (m) that is not penalised')
    parser.add_argument('--los-window', type=int, default=5, help='Odd window (penalty-resolution pixels) of the max over the LiDAR depth')
    parser.add_argument('--los-scale', type=float, default=.5, help='Resolution of the behind-weight pass relative to the image (1/integer)')
    parser.add_argument('--los-start', type=int, default=500, help='First step of the loss')
    parser.add_argument('--los-zones', type=Path, help='glass-zones.json: LiDAR points on panes of --los-exempt-kinds count as no surface')
    parser.add_argument('--los-exempt-kinds', default='glass', help='Comma-separated zone kinds exempt from the loss')
    parser.add_argument('--rasterize-mode', choices=['classic', 'antialiased'], default='classic',
                        help='gsplat rasterize_mode for classic pinhole renderer: classic or antialiased (Mip-Splatting 2D filter)')
    parser.add_argument('--depth-plane', choices=['center', 'rade'], default='center',
                        help='gut_rade_depth.py: center = gsplat RGB+ED centre depth; '
                             'rade = RaDe-GS perspective-exact tangent-plane depth at supervised pixels (classic renderer)')
    parser.add_argument('--depth-beta', type=float, default=.1,
                        help='Smooth-L1 beta in log-depth space for --depth-cache and --completion-cache (default 0.1)')
    parser.add_argument('--lidar-planes-dir', type=Path, default=None,
                        help='trainer-staged-v22 (gut_lidar_plane.py): directory containing planes_3d.npz and optional plane_id_half/')
    parser.add_argument('--lidar-plane-classes', default='wall,ceiling',
                        help='Comma-separated plane classes to constrain: subset of wall,ceiling,floor (default: wall,ceiling)')
    parser.add_argument('--lidar-plane-3d-start', type=int, default=1000, help='Module A (3D) start step')
    parser.add_argument('--lidar-plane-3d-ramp', type=int, default=2000, help='Module A (3D) linear warmup ramp steps')
    parser.add_argument('--lidar-plane-every', type=int, default=100, help='Refresh 3D plane voxel lookup every N steps')
    parser.add_argument('--lidar-plane-max-dist', type=float, default=.035, help='Strict point-to-plane lookup max distance (m)')
    parser.add_argument('--lidar-plane-lateral', type=float, default=.025, help='Strict lateral voxel centroid margin (m)')
    parser.add_argument('--lidar-plane-dist-sigma', type=float, default=.025, help='Gaussian distance decay sigma (m) for normal/flat weights')
    parser.add_argument('--lidar-plane-normal-reg', type=float, default=0., help='Module A: 3D shortest-axis normal alignment weight')
    parser.add_argument('--lidar-plane-flat-reg', type=float, default=0., help='Module A: 3D plane-selective controlled flatness weight')
    parser.add_argument('--lidar-plane-flat-ratio', type=float, default=.12, help='Module A: target s_min/s_mid flatness ratio tau')
    parser.add_argument('--lidar-plane-center-reg', type=float, default=0., help='Module A: 3D Huber point-to-plane center anchor weight')
    parser.add_argument('--lidar-plane-center-beta', type=float, default=.01, help='Module A: center anchor Huber beta (m)')
    parser.add_argument('--lidar-plane-center-deadzone', type=float, default=.002, help='Module A: center anchor deadzone (m)')
    parser.add_argument('--lidar-plane-max-scale', type=float, default=.075, help='Module A: in-plane max scale ceiling on planes (m)')
    parser.add_argument('--lidar-plane-max-scale-reg', type=float, default=0., help='Module A: in-plane max scale guard weight')
    parser.add_argument('--lidar-plane-size-gate-min', type=float, default=0., help='Module A: s_max threshold (m) below which center/flat are gated off (0 = disabled)')
    parser.add_argument('--lidar-plane-size-gate-span', type=float, default=.012, help='Module A: s_max ramp width (m) for size gate (default 0.012)')
    parser.add_argument('--lidar-plane-2d-start', type=int, default=1500, help='Module B (2D) start step')
    parser.add_argument('--lidar-plane-2d-ramp', type=int, default=2000, help='Module B (2D) linear warmup ramp steps')
    parser.add_argument('--lidar-plane-depth-weight', type=float, default=0., help='Module B: 2D RGB+ED planar depth Huber loss weight')
    parser.add_argument('--lidar-plane-depth-beta', type=float, default=.02, help='Module B: 2D planar depth Huber beta (m)')
    parser.add_argument('--lidar-plane-depth-decay', type=float, default=.3, help='Module B: late-epoch final multiplier for 2D depth weight')
    parser.add_argument('--lidar-plane-nrm2d-weight', type=float, default=0., help='Module B: 2D depth-derived normal alignment weight')
    parser.add_argument('--lidar-plane-rade-weight', type=float, default=0., help='Module B: optional sparse RaDe tangent-plane depth weight')
    parser.add_argument('--lidar-plane-rade-pixels', type=int, default=2048, help='Module B: max planar pixels per view for sparse RaDe depth')
    parser.add_argument('--lidar-plane-grad-scale', type=float, default=.15, help='Module B: edge scale for (1-grad)^2 gate')
    parser.add_argument('--lidar-plane-occ-thresh', type=float, default=.15, help='Module B: online foreground occlusion safety threshold (m)')
    parser.add_argument('--floor-mirror', type=Path,
                        help='code-v11 (gut_mirror.py): LiDAR cloud (dataset frame, +Y up) giving the floor; the glossy-floor '
                             'reflection is rendered from the scene mirrored in the local floor plane and blended with a '
                             'learned reflectance texture instead of being drawn by Gaussians below the floor (PINHOLE only)')
    parser.add_argument('--mirror-scale', type=float, default=.5, help='Resolution of the mirror pass relative to the image')
    parser.add_argument('--mirror-band', type=float, default=.05, help='Only Gaussians this far above the floor plane are reflected (m)')
    parser.add_argument('--mirror-blur', type=float, default=2., help='Initial blur sigma of the reflection (pixels of the mirror pass)')
    parser.add_argument('--mirror-lr', type=float, default=1e-2, help='Adam learning rate of the reflectance texture and blur')
    parser.add_argument('--mirror-cell', type=float, default=.1, help='Reflectance texture cell on the floor (m)')
    parser.add_argument('--mirror-min-floor', type=float, default=.002,
                        help='Skip the mirror pass when fewer than this share of the pixels show the floor')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cap-max', type=int, default=1000000)
    parser.add_argument('--init-voxel', type=float, default=.04)
    parser.add_argument('--init-cloud', type=Path, help='Alternative initialization cloud in the dataset frame (default: sparse/0/points3D.ply)')
    parser.add_argument('--init-fill-distance', type=float, default=0., help='With --init-cloud: also keep sparse/0/points3D.ply points farther than this (m) from it; 0 disables')
    parser.add_argument('--grow-scale3d', type=float, default=.01, help='Default strategy: clone below this 3D scale (fraction of scene scale), split above')
    parser.add_argument('--init-scale', type=float, default=None, help='Nearest-neighbor scale multiplier (default strategy: 1, MCMC: 0.1)')
    parser.add_argument('--init-opacity', type=float, default=None, help='Initial opacity (default strategy: 0.1, MCMC: 0.5)')
    parser.add_argument('--init-shape', choices=['sphere', 'surfel'], default='sphere',
                        help='sphere: isotropic NN-spacing Gaussians (legacy). surfel: PCA of the --init-pca-k neighbours gives '
                             'the local surface; planar points start as flat discs (in-plane std = NN spacing, normal std = '
                             '--init-flatness x it) oriented to the surface')
    parser.add_argument('--init-pca-k', type=int, default=16, help='Neighbours for the local plane fit (surfel / outliers)')
    parser.add_argument('--init-flatness', type=float, default=.1, help='surfel: normal std / in-plane std')
    parser.add_argument('--init-planarity', type=float, default=.25,
                        help='surfel: a point is planar when its normal variance < this x the minor in-plane variance; others stay spheres')
    parser.add_argument('--init-outlier-sigma', type=float, default=0.,
                        help='Remove initialization points farther from their neighbourhood plane than max(this x the neighbours\' '
                             'RMS plane residual, --init-outlier-floor); 0 disables')
    parser.add_argument('--init-outlier-floor', type=float, default=.02, help='Minimum plane distance (m) treated as an outlier')
    parser.add_argument('--max-frames', type=int, default=0, help='Evenly spaced smoke-test subset; 0 = all')
    parser.add_argument('--cache-frames', type=int, default=24, help='Decoded RGB/depth cache capacity; use all frames when host RAM permits')
    parser.add_argument('--prefetch-workers', type=int, default=4, help='Background frame reader threads; 0 reads synchronously')
    parser.add_argument('--prefetch-depth', type=int, default=8, help='Frames read ahead of the current training step')
    parser.add_argument('--appearance', choices=['none', 'exposure', 'image'], default='none',
                        help='Opt-in learned 3x4 color affine on the render during training: one per native exposure '
                             '(virtual views of one capture share it) or per image. Not applied at evaluation/export.')
    parser.add_argument('--appearance-model', choices=['gain', 'scalar', 'affine'], default='gain',
                        help='gain: per-channel multiplicative exposure/white balance (3 params per group); '
                             'scalar: one brightness gain per group shared by R, G and B (exposure only; '
                             'per-channel gains added a colour cast that does not carry over to other views); '
                             'affine: full 3x4 color transform (12 params; can over-absorb view-specific content)')
    parser.add_argument('--appearance-lr', type=float, default=1e-3)
    parser.add_argument('--appearance-reg', type=float, default=1e-2, help='Weight of ||A - [I|0]||^2 per step')
    parser.add_argument('--background', choices=['none', 'environment', 'gaussian-env'], default='none',
                        help='environment: learn a far-field equirectangular layer behind the Gaussians (PINHOLE only); exported as environment.png/.ply. '
                             'gaussian-env (trainer-staged-v3): a separate far-field model of --environment-count Gaussians on a sphere of '
                             '--environment-radius m around the training cameras (like 赛尔\'s *_env model), composited the same way; exported '
                             'as model_env.ply')
    parser.add_argument('--environment-count', type=int, default=5000, help='gaussian-env: number of far-field Gaussians')
    parser.add_argument('--environment-radius', type=float, default=80., help='gaussian-env: sphere radius (m)')
    parser.add_argument('--environment-height', type=int, default=64)
    parser.add_argument('--environment-lr', type=float, default=1e-2)
    parser.add_argument('--mask-dir', type=Path, help='Opt-in dynamic-object masks: <name>.png per image, 255 = ignore pixel')
    parser.add_argument('--refine-start', type=int, default=500)
    parser.add_argument('--refine-stop', type=int, default=None, help='Stop densification and periodic opacity resets at this step (default: 25000)')
    parser.add_argument('--refine-every', type=int, default=100)
    parser.add_argument('--noise-lr', type=float, default=5e5)
    parser.add_argument('--noise-units', choices=['scene', 'world'], default='scene', help='scene compensates for metric scene scale; world reproduces legacy unscaled perturbations')
    parser.add_argument('--opacity-reg', type=float, default=None)
    parser.add_argument('--opacity-reg-start', type=int, default=0,
                        help='First training step of --opacity-reg (0 = from the start, legacy). Use the --refine-stop '
                             'value to regularize only after densification, opacity resets and pruning have ended')
    parser.add_argument('--scale-reg', type=float, default=None)
    parser.add_argument('--checkpoint-every', type=int, default=5000)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--ssim-weight', type=float, default=.2, help='RGB loss = (1-w) L1 + w (1-SSIM)')
    parser.add_argument('--ssim-blur-tolerant', action='store_true', help='Spirula blur-tolerant SSIM (sigma=1.5px, lse t=50)')
    parser.add_argument('--ssim-blur-sigma', type=float, default=1.5)
    parser.add_argument('--ssim-blur-temp', type=float, default=50.0)
    parser.add_argument('--sh-optim-8bit', action='store_true', help='Per-splat 8-bit dynamic-range Adam states for shN (requires selective-bc)')
    parser.add_argument('--no-bias-correction', action='store_true', help='Disable per-splat bias correction inside selective-bc (keeps 8-bit shN)')
    parser.add_argument('--spirula-lr-cal', action='store_true', help='Legacy v1 calibrated LRs for bias-corrected Adam')
    parser.add_argument('--spirula-lr-preset', choices=['none', 'v1', 'v1b', 'v2', 'clean-m1', 'clean-m15'], default='none',
                        help='Calibrated LR preset for selective-bc (v2 pairs with --non-means-lr-decay)')
    parser.add_argument('--non-means-lr-decay', type=float, default=1.0,
                        help='Exponential final multiplier at horizon for scales/quats/opacities/sh0/shN LRs (1.0 = constant)')
    parser.add_argument('--reset-guard-steps', type=int, default=0,
                        help='Steps after each opacity reset during which hole_alpha/depth_pearson/pdepth pause and opacities recover without BC')
    parser.add_argument('--opacity-reduce-stop', type=int, default=0,
                        help='Exclusive step stop for --opacity-reduce-every (0 = args.steps)')
    parser.add_argument('--projective-depth-lr', type=float, default=0.0, help='Spirula projective-depth ray-coordinate LR (0 = off)')
    parser.add_argument('--projective-depth-lr-final', type=float, default=0.0001)
    parser.add_argument('--depth-pearson-weight', type=float, default=0.0, help='Dense 0.5x log-Pearson depth correlation auxiliary weight')
    parser.add_argument('--lidar-hole-alpha-weight', type=float, default=0.0, help='Quadratic wall-hole alpha fill weight on non-glass los_pixels')
    parser.add_argument('--lidar-hole-alpha-thresh', type=float, default=0.9)
    parser.add_argument('--fused-geo-regs', action='store_true', help='Use visible-only fused CUDA kernel for ratio/reach/thickness/behind/front regularizers')
    parser.add_argument('--async-step', action='store_true', help='Zero-loss Step-2 speedup: skip unused capture_error under non-error detail-select, eliminate per-step GPU->CPU syncs, and pin los/frame H2D transfers')
    parser.add_argument('--zorder-every', type=int, default=0, help='Faster-GS Morton Z-order spatial reordering interval in steps (0 = off; e.g. 2830 = every refine round)')
    parser.add_argument('--spirula-appearance', action='store_true', help='Spirula PPISP (no_crf_no_vig) + 16x16x8 Bilateral Grid (ppisp type) with AdaGrad')
    parser.add_argument('--ppisp-lr', type=float, default=0.1)
    parser.add_argument('--bilagrid-lr', type=float, default=0.04)
    parser.add_argument('--bilagrid-tv', type=float, default=10.0)
    parser.add_argument('--ppisp-warmup', type=int, default=2830)
    parser.add_argument('--bilagrid-warmup', type=int, default=5660)
    parser.add_argument('--ppisp-ramp', type=int, default=2830)
    parser.add_argument('--bilagrid-id-reg', type=float, default=0.25)
    parser.add_argument('--bilagrid-spatial-mean-reg', type=float, default=0.5)
    parser.add_argument('--bilagrid-recenter-every', type=int, default=2830)
    parser.add_argument('--spirula-score-every', type=int, default=4)
    parser.add_argument('--spirula-opacity-reg', type=float, default=0.0)
    parser.add_argument('--sh-reg', type=float, default=0.0, help='Rendered-only mean-normalized shN L2 regularizer weight: w * mean_{vis,k,c}(shN^2) (v23 fixes 45x bug)')
    parser.add_argument('--sh-reg-raw-legacy', action='store_true', help='Legacy v22 unnormalized sum-over-45 sh_reg behavior (45x stronger)')
    parser.add_argument('--ppisp-reg-grp', type=float, default=0.05, help='PPISP per-group exposure/WB L2 reg weight (v23: 0.15)')
    parser.add_argument('--ppisp-exp-clamp', type=float, default=0.5, help='PPISP exposure clamp in stops (v23: 0.35)')
    parser.add_argument('--bilagrid-clamp', type=float, default=0.35, help='Bilateral grid log-gain clamp (v23: 0.25)')
    parser.add_argument('--lidar-plane-2d-classes', type=str, default=None, help='Optional 2D plane classes override (defaults to --lidar-plane-classes)')
    parser.add_argument('--lidar-plane-region-kernel', type=int, default=0, help='Half-res avg_pool regional texture kernel for LidarPlane2D (v23: 15)')
    parser.add_argument('--lidar-plane-region-gain', type=float, default=2.5, help='Multiplier on regional texture envelope g_region')
    parser.add_argument('--lidar-plane-size-gate-min-floor', type=float, default=-1.0, help='Floor-specific 3D size_gate_min in m (-1 = inherit --lidar-plane-size-gate-min)')
    parser.add_argument('--lidar-plane-size-gate-span-floor', type=float, default=-1.0, help='Floor-specific 3D size_gate_span in m (-1 = inherit --lidar-plane-size-gate-span)')
    parser.add_argument('--lidar-plane-tex-scale', type=float, default=0.0, help='Per-Gaussian tex_ema gate scale for LidarPlane3D (0=off, v23: 0.03)')
    parser.add_argument('--lidar-plane-tex-ema-decay', type=float, default=0.95, help='EMA decay for per-Gaussian lp_tex_ema')
    parser.add_argument('--lidar-plane-tex-depth-tol', type=float, default=0.10, help='Guardrail #2 depth tolerance (m) for tex_ema update: z_i <= D_ED + tol')
    parser.add_argument('--free-space-opacity-decay', type=float, default=0.0, help='Eroded free-space-ONLY opacity decay (never touches surfaces; v23 noreset: 0.005)')
    parser.add_argument('--free-space-erode', type=int, default=0, help='Extra 26-neighbor erosion voxels for free-space opacity decay (v23: 1)')
    parser.add_argument('--free-space-zones', type=Path, default=None, help='glass-zones.json excluding all labeled zones from free-space faint/decay')
    parser.add_argument('--ssim-boost-start', type=int, default=0, help='Step to begin SSIM-CS residual observation & splitting (v23: 11320 = ep 2.0)')
    parser.add_argument('--ssim-boost-every', type=int, default=0, help='Observe 0.5x SSIM-CS residual map every N views while densifying (v23: 10)')
    parser.add_argument('--ssim-boost-frac', type=float, default=0.0, help='Fraction of N added from top SSIM-CS residual splats per refine round (v23: 0.015)')
    parser.add_argument('--ssim-boost-quantile', type=float, default=0.90)
    parser.add_argument('--ssim-boost-min-scale', type=float, default=0.003)
    parser.add_argument('--floor-reflect-mode', action='store_true', help='Option B Rev-2: bounded under-floor virtual reflection layer with 3-ch Hinge-LOS + slab bound')
    parser.add_argument('--floor-reflect-rmax', type=float, default=0.48, help='Max under-floor (>4cm) weight allowed by floor Hinge-LOS')
    parser.add_argument('--floor-reflect-slab-min', type=float, default=0.48, help='Minimum physical floor-slab (|d|<=4cm) weight W_slab')
    parser.add_argument('--floor-reflect-slab-weight', type=float, default=0.10, help='Weight on quadratic physical floor-slab lower bound ReLU(min - W_slab)^2')
    parser.add_argument('--underfloor-max-scale', type=float, default=0.0, help='Soft max-scale cap (m) on under-floor (>4cm) Gaussians (v23: 0.32)')
    parser.add_argument('--underfloor-max-scale-reg', type=float, default=0.0, help='Weight on under-floor soft max-scale cap (v23: 0.05)')
    parser.add_argument('--underfloor-hard-max-scale', type=float, default=0.45, help='Hard prune scale cap (m) on under-floor (>4cm) Gaussians')
    parser.add_argument('--underfloor-xz-pad', type=float, default=0.6, help='Corridor X-Z footprint pad (m) for under-floor reflection Gaussians')
    parser.add_argument('--init-underfloor-cloud', type=Path, default=None, help='Optional pre-lmclean points3D.ply to restore under-floor (0.05..2.6m) BA landmarks')
    parser.add_argument('--init-underfloor-mirror-voxel', type=float, default=0.0, help='Optional voxel size (m) for sparse mirrored above-floor seed under floor (v23: 0.09)')
    parser.add_argument('--init-underfloor-opacity', type=float, default=0.08, help='Initial opacity for under-floor reflection seeds')
    # trainer-staged-v24-hybrid-mcmc: Two-Stage Hybrid Densification (Stage 1 SAD+AbsGS -> Stage 2 ssim_cs safe MCMC)
    parser.add_argument('--hybrid-stage2-start', type=int, default=0, help='Step to switch from Stage-1 SAD+AbsGS to Stage-2 ssim_cs safe MCMC (0 = OFF, bit-identical to v23)')
    parser.add_argument('--hybrid-stage1-cap-max', type=int, default=0, help='Optional Stage-1 Gaussian cap (e.g. 1850000) to leave headroom for Stage 2; 0 = use --cap-max')
    parser.add_argument('--hybrid-refine-every', type=int, default=2268, help='Stage-2 relocation/split interval in views')
    parser.add_argument('--hybrid-score-every', type=int, default=5, help='Stage-2 0.5x ssim_cs error backprojection interval (coprime with --batch-views 7)')
    parser.add_argument('--hybrid-score-power', type=float, default=1.0, help='Power p in visibility-normalized mean(splat_err^p) target score (1.0 = exact unbiased mean)')
    parser.add_argument('--hybrid-growth-factor', type=float, default=1.03, help='Max per-round growth factor while N < --cap-max in Stage 2')
    parser.add_argument('--hybrid-dead-opacity', type=float, default=0.005, help='Tier-1 unconditional dead opacity threshold')
    parser.add_argument('--hybrid-donor-max-opacity', type=float, default=0.05, help='Tier-2 voxel-guarded faint donor opacity limit (Arm A: 0.05, Arm B: 0.08)')
    parser.add_argument('--hybrid-donor-min-weight', type=float, default=0.025, help='Tier-2 voxel-guarded verified low peak pixel weight limit')
    parser.add_argument('--hybrid-solid-opacity', type=float, default=0.15, help='Solid surface anchor threshold: splats >= this are NEVER harvested in Tier 2/3')
    parser.add_argument('--hybrid-voxel-size', type=float, default=0.04, help='Spatial voxel size (m) for thin-shell coverage guard')
    parser.add_argument('--hybrid-min-vox-total', type=int, default=4, help='Minimum remaining splats in a voxel before Tier-2 harvesting')
    parser.add_argument('--hybrid-min-vox-solid', type=int, default=2, help='Minimum solid (>=solid-opacity) anchors required in a voxel for Tier-2 harvesting')
    parser.add_argument('--hybrid-min-vox-keep', type=int, default=3, help='Hard per-voxel floor: Tier 2 never leaves fewer than this many splats in any voxel')
    parser.add_argument('--hybrid-donor-err-quantile', type=float, default=0.75, help='Tier-2 donors must have ssim_cs error below this quantile')
    parser.add_argument('--no-hybrid-tier3', action='store_true', help='Disable Tier-3 redundant smooth-plane overflow donors')
    parser.add_argument('--hybrid-max-reloc-frac', type=float, default=0.015, help='Max fraction of N relocated per Stage-2 round (Arm A: 0.015, Arm B: 0.025)')
    parser.add_argument('--hybrid-min-split-scale', type=float, default=0.0025, help='Minimum s_max (m) for Stage-2 target splitting (2.5mm lets poster/notice split 11->5.5->2.75mm)')
    parser.add_argument('--hybrid-min-split-opacity', type=float, default=0.05, help='Minimum opacity for Stage-2 target splitting')
    parser.add_argument('--hybrid-oversize-frac', type=float, default=0.15, help='Fraction of Stage-2 splits reserved for oversize (>oversize-scale) high-error splats')
    parser.add_argument('--hybrid-oversize-scale', type=float, default=0.03, help='Scale threshold (m) for Stage-2 oversize split bucket')
    parser.add_argument('--hybrid-opacity-k-start', type=float, default=0.85, help='Initial Stage-2 child opacity multiplier k_0 (elongated; round uses 0.85*k)')
    parser.add_argument('--hybrid-opacity-k-end', type=float, default=0.90, help='Final Stage-2 child opacity multiplier k_1 (elongated; round uses 0.85*k)')
    parser.add_argument('--hybrid-noise-lr-init', type=float, default=0.0, help='Stage-2 MCMC position noise lr init (0.0 = off, keeps thin shell locked)')
    parser.add_argument('--hybrid-noise-lr-final', type=float, default=0.0, help='Stage-2 MCMC position noise lr final')
    parser.add_argument('--hybrid-redundant-op-decay', type=float, default=0.0, help='Optional strictly redundancy-only opacity decay on vox>=6 & strong>=3 & low-err & low-tex splats (0.0 = off)')
    parser.add_argument('--hybrid-min-obs-weight', type=int, default=2, help='Min observe_view sightings in current window before low-weight donor rule activates')
    parser.add_argument('--hybrid-weight-warmup', type=int, default=0, help='Steps after stage2-start before low-weight donor rule activates')
    parser.add_argument('--hybrid-dead-after-steps', type=int, default=11320, help='Unseen step horizon (with voxel guard) in Stage 2')
    parser.add_argument('--vis-opacity-reg', type=float, default=0.0, help='Rendered-only linear-decay opacity regularizer weight: w * (1 - step/horizon) * mean_vis(sigmoid(opa))')
    parser.add_argument('--vis-scale-reg', type=float, default=0.0, help='Rendered-only 0.4-power-decay scale regularizer weight: w * (1 - step/horizon)^0.4 * mean_vis(sum_d(exp(s)))')
    parser.add_argument('--batch-views', type=int, default=1, help='Multi-view gradient accumulation per optimizer step (1 = standard single view)')
    parser.add_argument('--batch-lr-scale', type=float, default=1.0, help='LR multiplier applied when --batch-views > 1')
    parser.add_argument('--exposure-field', choices=['none', 'pose'], default='none',
                        help='pose: store the learned per-exposure gains (needs --appearance exposure --appearance-model gain or scalar) '
                             'with their training camera poses in the final checkpoint params; render() then predicts the '
                             'exposure of any view of a known camera id from its pose. model.ply stays canonical (no gain)')
    parser.add_argument('--exposure-sigma', type=float, default=.2, help='Camera-centre kernel width in metres')
    parser.add_argument('--exposure-tau', type=float, default=.1, help='Viewing-direction kernel temperature (1 - cos)')
    # v25 InstantGS-fusion opt-in acceleration & convergence flags (100% backward-compatible with v4)
    parser.add_argument('--preload-workers', type=int, default=0,
                        help='Upfront parallel CPU workers to preload all frames into RAM before step 0 (0 = lazy/prefetch)')
    parser.add_argument('--batched-views', action='store_true',
                        help='True batched multi-view gsplat (packed=False) + shared activations + vectorized losses/PPISP')
    parser.add_argument('--res-downscales', type=int, nargs='*', default=[],
                        help='Progressive multi-res downscale factors (e.g. 4 2), paired with --res-downscale-until-views')
    parser.add_argument('--res-downscale-until-views', type=int, nargs='*', default=[],
                        help='Exclusive view-step cutoffs for --res-downscales (e.g. 11320 22640; after last cutoff -> 1x)')
    parser.add_argument('--batch-schedule', type=int, nargs='*', default=[],
                        help='Dynamic multi-view batch sizes (e.g. 8 4), paired with --batch-schedule-until-views')
    parser.add_argument('--batch-schedule-until-views', type=int, nargs='*', default=[],
                        help='Exclusive view-step cutoffs for --batch-schedule (len N-1 holds last size; len N falls back to --batch-views)')
    parser.add_argument('--blur-ssim-from-res', type=int, default=0,
                        help='Only enable --ssim-blur-tolerant when downscale <= this (e.g. 1 = plain fused_ssim at 4x/2x; 0 = all res)')
    parser.add_argument('--los-subbatch', type=int, default=0,
                        help='Views per batch evaluated by batched LOS raster (0 = all C views in batch)')
    parser.add_argument('--los-from-res', type=int, default=0,
                        help='Only enable LOS loss when downscale <= this (e.g. 2 = skip LOS at 4x; 0 = all res)')
    parser.add_argument('--lp2d-subbatch', type=int, default=0,
                        help='Views per batch evaluated by lidar_plane_2d (0 = all C views; auto-skipped when render_h < plane_id_half)')
    parser.add_argument('--structure-every-views', type=int, default=0,
                        help='View-step cadence for SAD-GS structure tensor update in batched mode (0 = --structure-every; auto-skipped at 4x)')
    parser.add_argument('--adam-beta1', type=float, default=0.9, help='Adam beta1 (InstantGS compressed schedules: 0.6-0.7)')
    parser.add_argument('--adam-beta2', type=float, default=0.999, help='Adam beta2 (default 0.999)')
    parser.add_argument('--scales-lr-init', type=float, default=None, help='Explicit initial scales LR (overrides preset)')
    parser.add_argument('--scales-lr-final', type=float, default=None, help='Explicit final scales LR (exponential decay over horizon)')
    parser.add_argument('--quats-lr-init', type=float, default=None, help='Explicit initial quats LR (overrides preset)')
    parser.add_argument('--quats-lr-final', type=float, default=None, help='Explicit final quats LR (exponential decay over horizon)')
    parser.add_argument('--early-l2-weight', type=float, default=0.0,
                        help='InstantGS early photometric L2 auxiliary weight on pred_fit (linearly annealed to 0)')
    parser.add_argument('--early-l2-until-views', type=int, default=0,
                        help='View-step where --early-l2-weight finishes annealing to 0')
    parser.add_argument('--tail-ema-decay', type=float, default=0.0,
                        help='InstantGS tail EMA decay for scales & opacities (e.g. 0.98; 0 = off)')
    parser.add_argument('--tail-ema-start', type=int, default=None,
                        help='View-step to begin tail EMA averaging (default: 85%% of --steps)')
    parser.add_argument('--init-gs-ply', type=Path, default=None,
                        help='Warm-start full 3DGS parameters (means/scales/quats/opacities/sh0/shN) from a standard FP32 3DGS .ply')
    parser.add_argument('--init-gs-max-scale', type=float, default=0.0,
                        help='Optional max scale clamp in metres when loading --init-gs-ply (0 = disabled)')
    parser.add_argument('--sh-degree-start', type=int, default=0,
                        help='Starting SH degree at step 0 (e.g. 3 when warm-starting from SH-3 PLY)')
    args = parser.parse_args()
    defaults = dict(init_scale=1., init_opacity=.1, refine_stop=25000, opacity_reg=0., scale_reg=0.) if args.strategy in ('default', 'spirula-mcmc') else dict(init_scale=.1, init_opacity=.5, refine_stop=25000, opacity_reg=.01, scale_reg=.01)
    for key, value in defaults.items():
        if getattr(args, key) is None: setattr(args, key, value)
    if args.lpips_weight and args.lpips_start is None: args.lpips_start = args.refine_stop
    algorithm = ('3dgut_' if args.renderer == '3dgut' else '3dgs_') + args.strategy
    if args.reset_every < 1 or args.grow_grad2d <= 0: parser.error('Invalid densification settings')
    if not args.absgs_grad2d >= 0 or args.opacity_reduce_every < 0: parser.error('Invalid AbsGS settings')
    if args.absgs_grad2d and (args.renderer != 'classic' or args.strategy != 'default'):
        parser.error('--absgs-grad2d needs --renderer classic and --strategy default')
    if args.opacity_reduce_every and args.strategy != 'default':
        parser.error('--opacity-reduce-every needs --strategy default')
    improved = args.split_mode != 'random' or args.recovery_prune_steps or args.recovery_prune_frac or args.growth_curve != 'none'
    if improved and args.strategy != 'default':
        parser.error('--split-mode/--recovery-prune-*/--growth-curve need --strategy default')
    if not 0 < args.split_offset <= .5 or not 0 < args.split_opacity <= 1:
        parser.error('--split-offset must be in (0, 0.5] and --split-opacity in (0, 1]')
    if not 0 <= args.recovery_prune_frac < 1 or bool(args.recovery_prune_frac) != bool(args.recovery_prune_steps):
        parser.error('--recovery-prune-steps and --recovery-prune-frac (0, 1) go together')
    if any(len(m) != 2 or m[1] < 1 for m in args.multi_step) or list(args.multi_step) != sorted(args.multi_step):
        parser.error('--multi-step must be increasing start:N pairs with N >= 1')
    if args.multi_step and (args.strategy != 'default' or args.multi_step[0][0] < args.refine_stop or args.opacity_reduce_every):
        # Densification statistics, MCMC relocation/noise and opacity reduction all act on single-step gradients/params.
        parser.error('--multi-step needs the default strategy, starts >= --refine-stop and no --opacity-reduce-every')
    if args.reset_stop is not None and args.reset_stop < 1: parser.error('reset-stop must be positive')
    if args.refine_pause_after_reset < 0 or (args.refine_pause_after_reset and (
            args.strategy != 'default' or args.reset_stop is not None
            or args.refine_pause_after_reset + args.refine_every >= args.reset_every)):
        parser.error('--refine-pause-after-reset needs --strategy default, no --reset-stop and pause + --refine-every < --reset-every')
    from gut_contribution import check_late_prune, parse_late_prune, resume_matches
    try:
        args.late_prune = parse_late_prune(args.late_prune)
    except ValueError:
        parser.error('--late-prune must be STEP:K pairs, e.g. 72480:4,95130:2')
    problem = check_late_prune(args.late_prune, args.refine_stop, args.steps, args.late_prune_topk)
    if problem: parser.error(problem)
    from gut_bounds import parse_box
    try:
        box = parse_box(args.scene_box)
    except ValueError as error:
        parser.error(f'--scene-box: {error}')
    args.scene_box = None if box is None else [float(v) for v in (*box[0], *box[1])]  # JSON-friendly in config.json
    if args.size_prune_every < 0 or not args.size_prune_scale > 0:
        parser.error('--size-prune-every must be >= 0 and --size-prune-scale > 0')
    if (args.size_prune_every or args.scene_box is not None) and (args.strategy not in ('default', 'spirula-mcmc') or args.multi_step or args.contribution_weight):
        parser.error('--size-prune-every / --scene-box need --strategy default, no --multi-step and no --contribution-weight')
    if args.scene_box is not None and not args.size_prune_every and args.refine_stop < args.steps:
        parser.error('--scene-box needs --size-prune-every so the box also holds after --refine-stop')
    if args.late_prune and (args.strategy != 'default' or args.multi_step or args.contribution_weight or args.late_prune_stride < 1):
        # Pruning replaces the parameters: no accumulated multi-view gradients or per-Gaussian contribution state.
        parser.error('--late-prune needs --strategy default, no --multi-step, no --contribution-weight and a stride >= 1')
    if args.grow_limit < 0 or (args.grow_limit and args.strategy != 'default'):
        parser.error('--grow-limit must be nonnegative and needs --strategy default')
    if not 0 <= args.grow_fraction < 1 or (args.grow_fraction and args.strategy != 'default'):
        parser.error('--grow-fraction must lie within [0, 1) and needs --strategy default')
    if args.free_space_faint is not None and (not args.free_space_faint.is_file() or not 0 < args.free_space_faint_opacity <= 1
                                              or args.strategy not in ('default', 'spirula-mcmc')):
        parser.error('--free-space-faint needs an existing grid, 0 < --free-space-faint-opacity <= 1 and --strategy default')
    if args.free_space_every < 0 or (args.free_space is not None and (args.strategy != 'default' or args.multi_step or args.contribution_weight)):
        parser.error('--free-space needs --strategy default, no --multi-step, no --contribution-weight; --free-space-every >= 0')
    if args.error_near < 0 or ((args.error_aggregate != 'max' or args.error_near) and (not args.error_densify or args.error_select != 'topk')):
        parser.error('--error-aggregate coverage / --error-near need --error-densify with --error-select topk; --error-near >= 0')
    if args.sh_degree_interval < 1:
        parser.error('--sh-degree-interval must be positive')
    import gut_shape
    problem = gut_shape.check_shape(args.max_elongation, args.min_thickness, args.max_size, args.min_width)
    if problem: parser.error(problem)
    import gut_sh_dropout
    try:
        args.sh_dropout_schedule = gut_sh_dropout.parse_schedule(args.sh_dropout_schedule)
    except ValueError:
        parser.error('--sh-dropout-schedule must be STEP:DEGREE pairs, e.g. 27180:0,54360:1,81540:2')
    if args.sh_dropout and not args.sh_dropout_schedule:
        args.sh_dropout_schedule = gut_sh_dropout.default_schedule(args.steps, args.sh_degree)
    problem = gut_sh_dropout.check_sh_dropout(args.sh_dropout, args.sh_dropout_schedule, args.steps, args.sh_degree)
    if problem: parser.error(problem)
    import gut_anchor_dropout
    problem = gut_anchor_dropout.check_anchor_dropout(args.anchor_dropout, args.anchor_dropout_k, args.anchor_dropout_start,
                                                      args.anchor_dropout_refresh, args.steps)
    if problem: parser.error(problem)
    if args.anchor_dropout and (args.strategy != 'default' or args.multi_step):
        parser.error('--anchor-dropout needs --strategy default and no --multi-step')
    if any(not 0 < s <= args.steps for s in args.checkpoint_at): parser.error('--checkpoint-at steps must lie within (0, --steps]')
    if bool(args.surface_thickness) != bool(args.surface_thickness_reg) or args.surface_thickness_reg < 0 or not args.surface_thickness_max > 0 \
            or not args.surface_thickness_dist > 0 or args.surface_thickness_every < 1 or (args.surface_thickness and not args.surface_thickness.exists()):
        parser.error('--surface-thickness needs an existing grid and a positive --surface-thickness-reg (and the reverse)')
    if bool(args.far_grid) != bool(args.far_opacity_reg) or args.far_opacity_reg < 0 or args.far_start < 0 or not args.far_ramp > 0 \
            or (args.far_grid and not args.far_grid.exists()):
        parser.error('--far-opacity-reg needs an existing --far-grid (and the reverse); --far-start >= 0, --far-ramp > 0')
    if args.elong_opacity_reg < 0 or args.elong_opacity_ratio < 1:
        parser.error('--elong-opacity-reg must be >= 0 and --elong-opacity-ratio >= 1')
    if bool(args.floor_cloud) != (args.floor_cut > 0 or args.floor_deep_opacity_reg > 0) or args.floor_cut < 0 \
            or args.floor_deep_opacity_reg < 0 or args.floor_deep_depth < 0 or not args.floor_deep_ramp > 0 \
            or (args.floor_cloud and not args.floor_cloud.is_file()) or (args.floor_cut and args.strategy != 'default'):
        parser.error('--floor-cut / --floor-deep-opacity-reg need an existing --floor-cloud (and the reverse), values >= 0, '
                     '--floor-deep-ramp > 0; --floor-cut needs --strategy default')
    if args.surface_front_reg < 0 or (args.surface_front_reg and not args.surface_thickness):
        parser.error('--surface-front-reg needs --surface-thickness (an oriented grid) and must be >= 0')
    if args.behind_prune and (not args.surface_thickness or any(not 0 < x < args.steps for x in args.behind_prune)
                              or not args.behind_prune_depth > 0 or not 0 < args.behind_prune_keep <= args.late_prune_topk
                              or args.behind_prune_stride < 1 or args.strategy != 'default'):
        parser.error('--behind-prune needs --surface-thickness, --strategy default, steps in (0, --steps), depth > 0, '
                     '0 < keep <= --late-prune-topk, stride >= 1')
    if (args.large_split_plane_only and (args.large_split == 'none' or not args.surface_thickness)) or args.large_split_round < 0 \
            or (args.large_split_round and args.large_split == 'none'):
        parser.error('--large-split-plane-only needs --large-split and --surface-thickness; --large-split-round needs --large-split, >= 0')
    if (args.large_split_round_inplane or args.large_split_round_revised or args.large_split_round_snap) \
            and not (args.large_split_round and args.large_split_plane_only) or args.large_split_round_snap < 0:
        parser.error('--large-split-round-inplane / -revised / -snap need --large-split-round and --large-split-plane-only; snap >= 0')
    if args.surface_reach < 0 or args.surface_behind_reg < 0 or ((args.surface_reach or args.surface_behind_reg) and not args.surface_thickness) \
            or not args.surface_reach_lateral > 0 or not args.surface_reach_cell > 0 or not args.surface_behind_max >= 0:
        parser.error('--surface-reach / --surface-behind-reg need --surface-thickness and must be >= 0; lateral, cell > 0')
    if not 0 < args.flat_ratio <= 1 or args.flat_reg < 0 or args.erank_ratio < 1 or args.erank_reg < 0 or not 0 < args.erank_eps < 1 or args.erank_start < 0 or not 0 <= args.stop_after <= args.steps:
        parser.error('--erank-reg >= 0, 0 < --erank-eps < 1, --erank-start >= 0, 0 <= --stop-after <= --steps')
    if args.batch_views < 1 or not args.batch_lr_scale > 0 or args.spirula_score_every < 1 or args.spirula_opacity_reg < 0:
        parser.error('Invalid batch-views / batch-lr-scale / spirula-score-every / spirula-opacity-reg')
    if args.sh_reg < 0 or args.vis_opacity_reg < 0 or args.vis_scale_reg < 0:
        parser.error('--sh-reg, --vis-opacity-reg, --vis-scale-reg must be >= 0')
    if args.spirula_appearance and args.appearance != 'none':
        parser.error('--spirula-appearance replaces --appearance; pass --appearance none')
    if args.zorder_every < 0:
        parser.error('--zorder-every must be >= 0')
    if args.hybrid_stage2_start < 0:
        parser.error('--hybrid-stage2-start must be >= 0')
    if args.hybrid_stage2_start > 0:
        if args.strategy != 'default':
            parser.error('--hybrid-stage2-start requires --strategy default')
        if args.hybrid_stage2_start >= args.refine_stop:
            parser.error('--hybrid-stage2-start must be < --refine-stop')
        if args.hybrid_solid_opacity <= args.hybrid_donor_max_opacity:
            parser.error('--hybrid-solid-opacity must be > --hybrid-donor-max-opacity')
        if args.hybrid_min_vox_keep < args.hybrid_min_vox_solid:
            parser.error('--hybrid-min-vox-keep must be >= --hybrid-min-vox-solid')
        if args.hybrid_refine_every < 1 or args.hybrid_score_every < 1 or args.hybrid_redundant_op_decay < 0:
            parser.error('Invalid --hybrid-refine-every / --hybrid-score-every / --hybrid-redundant-op-decay')
    if args.lpips_weight < 0 or args.lpips_every < 1 or not args.means_lr_scale > 0:
        parser.error('--lpips-weight must be >= 0, --lpips-every >= 1 and --means-lr-scale > 0')
    if args.optimizer in ('selective', 'selective-bc') and args.multi_step:
        parser.error('--optimizer selective takes one view per step (no --multi-step)')
    if not np.isfinite([args.detail_radius, args.detail_residual]).all() or args.detail_radius < 0 or args.detail_residual <= 0:
        parser.error('Invalid detail refinement settings')
    if not np.isfinite(args.split_footprint) or args.split_footprint < 0:
        parser.error('split-footprint must be finite and nonnegative')
    if args.error_densify < 0 or not 0 <= args.error_floor < 1 or not args.error_min > 0 or not args.error_highpass >= 0:
        parser.error('Invalid error densification settings')
    if args.error_strikes < 0: parser.error('--error-strikes must be nonnegative')
    if args.error_select == 'fixable' and not (args.error_densify and args.split_footprint and args.error_highpass):
        parser.error('--error-select fixable needs --error-densify (safety limit), --split-footprint and --error-highpass')
    if args.size_prune_start < 0 or (args.size_prune_start and args.strategy not in ('default', 'spirula-mcmc')):
        parser.error('--size-prune-start must be >= 0 and needs --strategy default')
    if args.split_size_rule != 'footprint' and not args.split_footprint:
        parser.error('--split-size-rule scene / mixed only matters with --split-footprint > 0 (without it the scene rule already applies)')
    if args.large_split != 'none':
        if args.staged_densify_cache is None or not args.split_footprint or not 0 < args.large_split_fraction <= 1 or args.large_split_threshold < 0:
            parser.error('--large-split needs --staged-densify-cache, --split-footprint > 0, 0 < --large-split-fraction <= 1, threshold >= 0')
        if args.large_split in ('absgs', 'pixelgs') and args.renderer != 'classic':
            parser.error('--large-split absgs / pixelgs need --renderer classic (2D-mean gradient)')
        if not args.large_split_threshold:
            args.large_split_threshold = {'screen': 50., 'absgs': 8e-4, 'pixelgs': 2e-4}[args.large_split]
    if args.split_size_rule == 'mixed' and args.staged_densify_cache is None:
        parser.error('--split-size-rule mixed needs --staged-densify-cache')
    if args.staged_densify_cache is not None and (args.lfcf_every or args.split_large or args.prune_screen_px):
        parser.error('--staged-densify-cache cannot be combined with --lfcf-every / --split-large / --prune-screen-px')
    if args.staged_densify_cache is not None:
        if args.strategy != 'default' or args.renderer != 'classic' or args.error_select != 'fixable':
            parser.error('--staged-densify-cache needs --strategy default --renderer classic --error-select fixable')
        if args.grad_densify or args.detail_radius or args.random_split or args.sh_dropout or args.anchor_dropout:
            parser.error('Staged densification has its own shared budget and requires the complete training render; '
                         'disable grad-densify, detail-radius, random-split and SH/anchor dropout')
        if (not np.isfinite([args.densify_detail_epoch, args.densify_coverage_voxel]).all()
                or args.densify_detail_epoch < 0 or args.densify_coverage_voxel <= 0
                or not 0 <= args.densify_grad_fraction < 1 or not 0 <= args.densify_coverage_fraction < 1
                or args.densify_grad_fraction + args.densify_coverage_fraction >= 1
                or args.densify_reference_views < 2):
            parser.error('Invalid staged densification boundary, budget fractions, coverage voxel or reference view count')
    if args.random_split < 0 or args.random_split_every < 0: parser.error('random-split settings must be nonnegative')
    if args.strategy != 'default' and (args.reset_stop is not None or args.detail_radius or args.audit_refinement or args.split_footprint or args.error_densify or args.random_split):
        parser.error('Refinement controls require default strategy')
    if args.depth_weight_final is not None and not (args.depth_weight_final >= 0 and args.depth_weight > 0):
        parser.error('--depth-weight-final must be nonnegative and requires a positive --depth-weight')
    if args.steps < 1 or not 0 < args.scale <= 1 or args.cap_max < 4 or args.depth_weight < 0:
        parser.error('Invalid steps/scale/cap/depth weight')
    if not 0 <= args.opacity_reg_start < args.steps or args.opacity_reg < 0:
        parser.error('opacity-reg must be nonnegative and opacity-reg-start within [0, steps)')
    if args.refine_every < 1 or args.init_voxel <= 0 or args.max_frames < 0 or args.cache_frames < 0 or args.prefetch_workers < 0 or args.prefetch_depth < 0:
        parser.error('Invalid refinement/initialization parameters')
    if args.init_fill_voxel < 0 or (args.init_fill_voxel and not args.init_fill_distance):
        parser.error('--init-fill-voxel needs --init-fill-distance')
    if args.lfcf_every < 0 or (args.lfcf_every and (args.strategy != 'default' or args.renderer != 'classic')):
        parser.error('--lfcf-every needs --strategy default and --renderer classic')
    if (args.split_large or args.prune_screen_px) and args.strategy != 'default':
        parser.error('--split-large / --prune-screen-px need --strategy default')
    if args.init_fill_distance < 0 or (args.init_fill_distance and not args.init_cloud) or not args.grow_scale3d > 0:
        parser.error('Invalid init-fill-distance/grow-scale3d')
    if args.init_cloud is not None and not args.init_cloud.is_file():
        parser.error('--init-cloud must be an existing point cloud file')
    if args.init_scale <= 0 or not 0 < args.init_opacity < 1:
        parser.error('Invalid initial scale/opacity')
    if args.init_pca_k < 3 or not 0 < args.init_flatness <= 1 or not 0 < args.init_planarity <= 1 \
            or args.init_outlier_sigma < 0 or args.init_outlier_floor < 0:
        parser.error('Invalid surface initialization settings')
    if not args.appearance_lr > 0 or args.appearance_reg < 0:
        parser.error('Appearance learning rate must be positive and regularization nonnegative')
    if args.exposure_field != 'none' and (args.appearance != 'exposure' or args.appearance_model not in ('gain', 'scalar')):
        parser.error('--exposure-field pose requires --appearance exposure --appearance-model gain or scalar')
    if args.mask_dir is not None and not args.mask_dir.is_dir():
        parser.error('--mask-dir must be an existing directory')
    if args.completion_weight < 0 or args.completion_pixels < 1 or bool(args.completion_cache) != (args.completion_weight > 0):
        parser.error('Completion requires both a cache and positive weight; pixels must be positive')
    if args.surface_alpha_weight < 0 or args.surface_alpha_pixels < 1 or bool(args.surface_alpha_cache) != (args.surface_alpha_weight > 0):
        parser.error('--surface-alpha-* requires both a cache and positive weight; pixels must be positive')
    if args.surface_alpha_start is not None and not 0 <= args.surface_alpha_start < args.steps:
        parser.error('--surface-alpha-start must lie within [0, --steps)')
    if args.los_weight < 0 or bool(args.los_cache) != (args.los_weight > 0):
        parser.error('--los-* requires both --los-cache and a positive --los-weight')
    if args.los_cache and (args.renderer != 'classic' or not args.los_eps > 0 or args.los_window < 1 or args.los_window % 2 == 0
                           or not 0 < args.los_scale <= 1 or abs(1 / round(1 / args.los_scale) - args.los_scale) > 1e-6
                           or not 0 <= args.los_start < args.steps or (args.los_zones is not None and not args.los_zones.is_file())):
        parser.error('--los-cache needs --renderer classic, --los-eps > 0, an odd --los-window >= 1, --los-scale = 1/integer, '
                     '--los-start in [0, --steps) and an existing --los-zones file')
    BRANCHABLE = {'split_mode', 'structure_max_k', 'structure_scale_power', 'structure_every', 'structure_levels',
                  'detail_select', 'coverage_relax_surfaces', 'structure_normal_single', 'structure_opacity',
                  'sad_split_ratio', 'sad_prune_ratio', 'sad_prune_opacity', 'sad_transmittance', 'sad_opacity', 'sad_grad'}
    branch_keys = {k for k in args.branch_change.split(',') if k}
    if branch_keys and (not args.resume or not branch_keys <= BRANCHABLE):
        parser.error(f'--branch-change needs --resume and keys from {sorted(BRANCHABLE)}')
    if (args.detail_select != 'error' or args.coverage_relax_surfaces) and (
            args.strategy != 'default' or args.renderer != 'classic' or not args.staged_densify_cache
            or (args.coverage_relax_surfaces and not args.surface_thickness)):
        parser.error('--detail-select frequency / --coverage-relax-surfaces need staged growth (--staged-densify-cache), '
                     '--renderer classic and (relax) --surface-thickness')
    if (args.structure_normal_single or args.structure_opacity != 'parent') and (args.split_mode != 'structure'
                                                                                 or (args.structure_normal_single and not args.surface_thickness)):
        parser.error('--structure-normal-single / --structure-opacity need --split-mode structure (normal-single: and --surface-thickness)')
    if (args.sad_coverage or args.sad_per_axis or args.sad_split_grad or args.sad_clone_size) and args.detail_select != 'sad':
        parser.error('--sad-coverage / --sad-per-axis / --sad-split-grad / --sad-clone-size need --detail-select sad')
    if (args.sad_opacity_prune or args.sad_opacity_clamp or args.sad_screen_px) and args.detail_select != 'sad':
        parser.error('--sad-opacity-prune / --sad-opacity-clamp / --sad-screen-px need --detail-select sad')
    if not 0 <= args.sad_opacity_prune < 1 or not 0 <= args.sad_opacity_clamp < 1 or args.sad_screen_px < 0 or args.absgs_every < 0:
        parser.error('--sad-opacity-prune / --sad-opacity-clamp in [0, 1), --sad-screen-px >= 0, --absgs-every >= 0')
    if args.absgs_every and (not args.staged_densify_cache or args.renderer != 'classic' or args.refine_every % args.absgs_every):
        parser.error('--absgs-every needs staged growth, --renderer classic and a divisor of --refine-every')
    if args.sad_split_grad < 0 or args.sad_clone_size < 0:
        parser.error('--sad-split-grad and --sad-clone-size must be >= 0')
    if args.split_mode == 'structure' and (args.strategy != 'default' or args.renderer != 'classic' or args.structure_max_k < 1
                                           or not args.structure_scale_power > 0 or args.structure_every < 1 or args.structure_levels < 1
                                           or args.large_split != 'none'):
        parser.error('--split-mode structure needs --strategy default, --renderer classic (pinhole), no --large-split, '
                     '--structure-max-k >= 1, --structure-scale-power > 0, --structure-every >= 1, --structure-levels >= 1')
    if args.floor_mirror is not None and (args.sh_dropout or args.anchor_dropout):
        parser.error('--floor-mirror is not combined with SH / anchor dropout (the mirror pass renders the full model)')
    if args.floor_mirror is not None and (not args.floor_mirror.is_file() or not 0 < args.mirror_scale <= 1
                                          or args.mirror_band < 0 or not args.mirror_blur > 0 or not args.mirror_lr > 0
                                          or not args.mirror_cell > 0):
        # trainer-staged-v5: the classic renderer is allowed too (the virtual camera is an undistorted pinhole camera)
        parser.error('--floor-mirror needs an existing cloud, 0 < --mirror-scale <= 1 and positive blur / lr / cell')
    if not args.packet_depth and not args.depth_cache:
        parser.error('--no-packet-depth requires --depth-cache')
    if args.rasterize_mode != 'classic' and args.renderer != 'classic':
        parser.error('--rasterize-mode antialiased needs --renderer classic (pinhole)')
    if args.depth_plane == 'rade' and args.renderer != 'classic':
        parser.error('--depth-plane rade needs --renderer classic (pinhole)')
    if not args.depth_beta > 0:
        parser.error('--depth-beta must be positive')
    _lp_3d_any = any(w > 0 for w in (args.lidar_plane_normal_reg, args.lidar_plane_flat_reg, args.lidar_plane_center_reg, args.lidar_plane_max_scale_reg))
    _lp_2d_any = any(w > 0 for w in (args.lidar_plane_depth_weight, args.lidar_plane_nrm2d_weight, args.lidar_plane_rade_weight))
    if (_lp_3d_any or _lp_2d_any) and args.lidar_planes_dir is None:
        parser.error('LiDAR plane loss weights require --lidar-planes-dir')
    if args.lidar_planes_dir is not None:
        import gut_lidar_plane
        try:
            gut_lidar_plane.parse_plane_classes(args.lidar_plane_classes)
        except ValueError as _exc:
            parser.error(str(_exc))
        if not (args.lidar_planes_dir / 'planes_3d.npz').is_file():
            parser.error(f'Missing {args.lidar_planes_dir / "planes_3d.npz"}')
        if _lp_2d_any and args.renderer != 'classic':
            parser.error('2D LiDAR plane losses require --renderer classic (pinhole)')
    if any(w < 0 for w in (args.lidar_plane_normal_reg, args.lidar_plane_flat_reg, args.lidar_plane_center_reg,
                           args.lidar_plane_max_scale_reg, args.lidar_plane_depth_weight, args.lidar_plane_nrm2d_weight,
                           args.lidar_plane_rade_weight, args.lidar_plane_center_deadzone)) \
            or not (0 < args.lidar_plane_flat_ratio <= 1) or not args.lidar_plane_max_dist > 0 \
            or not args.lidar_plane_lateral > 0 or not args.lidar_plane_dist_sigma > 0 \
            or not args.lidar_plane_center_beta > 0 or not args.lidar_plane_max_scale > 0 \
            or not args.lidar_plane_depth_beta > 0 or not (0 <= args.lidar_plane_depth_decay <= 1) \
            or not args.lidar_plane_grad_scale > 0 or not args.lidar_plane_occ_thresh > 0 \
            or args.lidar_plane_size_gate_min < 0 or not args.lidar_plane_size_gate_span > 0 \
            or args.lidar_plane_every < 1 or args.lidar_plane_rade_pixels < 64:
        parser.error('Invalid --lidar-plane-* hyperparameter values')
    if not np.isfinite([args.surface_weight,args.normal_weight,args.thickness_weight,args.contribution_weight]).all() or min(args.surface_weight,args.normal_weight,args.thickness_weight,args.contribution_weight)<0:
        parser.error('Regularizer weights must be finite and nonnegative')
    if args.preload_workers < 0:
        parser.error('--preload-workers must be >= 0')
    if not (0.0 <= args.adam_beta1 < 1.0 and 0.0 < args.adam_beta2 < 1.0):
        parser.error('Invalid --adam-beta1 / --adam-beta2')
    if any(x is not None and x <= 0.0 for x in (args.scales_lr_init, args.scales_lr_final, args.quats_lr_init, args.quats_lr_final)):
        parser.error('--scales-lr-* and --quats-lr-* must be positive')
    if args.early_l2_weight < 0.0 or args.early_l2_until_views < 0:
        parser.error('--early-l2-weight and --early-l2-until-views must be >= 0')
    if args.early_l2_weight > 0.0 and args.early_l2_until_views <= 0:
        parser.error('--early-l2-weight > 0 requires --early-l2-until-views > 0')
    if not (0.0 <= args.tail_ema_decay < 1.0):
        parser.error('--tail-ema-decay must lie in [0, 1)')
    if args.tail_ema_start is not None and args.tail_ema_start < 0:
        parser.error('--tail-ema-start must be >= 0')
    if not (0 <= args.sh_degree_start <= args.sh_degree):
        parser.error('--sh-degree-start must lie in [0, --sh-degree]')
    if args.init_gs_ply is not None:
        if not args.init_gs_ply.is_file():
            parser.error('--init-gs-ply must be an existing .ply file')
        if args.resume is not None:
            parser.error('--init-gs-ply cannot be combined with --resume')
        if args.init_cloud is not None:
            parser.error('--init-gs-ply cannot be combined with --init-cloud')
        if args.init_gs_max_scale < 0.0:
            parser.error('--init-gs-max-scale must be >= 0')
    if args.los_subbatch < 0 or args.lp2d_subbatch < 0 or args.los_from_res < 0 or args.blur_ssim_from_res < 0 or args.structure_every_views < 0:
        parser.error('Sub-batch / res gate / structure-every-views flags must be >= 0')
    if len(args.res_downscales) != len(args.res_downscale_until_views):
        parser.error('--res-downscales and --res-downscale-until-views must have equal length')
    if args.res_downscales:
        if not args.batched_views:
            parser.error('--res-downscales requires --batched-views')
        if any(d < 1 for d in args.res_downscales):
            parser.error('--res-downscales values must be >= 1')
        if any(u <= 0 for u in args.res_downscale_until_views) or list(args.res_downscale_until_views) != sorted(set(args.res_downscale_until_views)):
            parser.error('--res-downscale-until-views must be strictly increasing positive integers')
    if args.batch_schedule:
        if not args.batched_views:
            parser.error('--batch-schedule requires --batched-views')
        if any(b < 1 for b in args.batch_schedule):
            parser.error('--batch-schedule values must be >= 1')
        if len(args.batch_schedule_until_views) not in (len(args.batch_schedule) - 1, len(args.batch_schedule)):
            parser.error('--batch-schedule-until-views must have length len(--batch-schedule)-1 or len(--batch-schedule)')
        if any(u <= 0 for u in args.batch_schedule_until_views) or list(args.batch_schedule_until_views) != sorted(set(args.batch_schedule_until_views)):
            parser.error('--batch-schedule-until-views must be strictly increasing positive integers')
    elif args.batch_schedule_until_views:
        parser.error('--batch-schedule-until-views requires --batch-schedule')
    if args.batched_views:
        if args.renderer != 'classic' or args.strategy != 'default':
            parser.error('--batched-views requires --renderer classic and --strategy default')
        if args.floor_mirror is not None or args.sh_dropout or args.anchor_dropout or args.multi_step or args.appearance != 'none':
            parser.error('--batched-views does not support --floor-mirror, --sh-dropout, --anchor-dropout, --multi-step, or legacy --appearance (use --spirula-appearance)')
    # Conda CUDA needs its own prefix even when the backend was started without CUDA_HOME.
    if not os.environ.get('CUDA_HOME') and (Path(sys.prefix)/'bin/nvcc').is_file():
        os.environ['CUDA_HOME'] = sys.prefix
    configure_runtime()
    import gsplat
    from gsplat.strategy import MCMCStrategy
    from gsplat.strategy.ops import reset_opa
    import open3d as o3d
    torch.set_num_threads(4); cv2.setNumThreads(0 if args.preload_workers > 0 else 2)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    args.dataset = args.dataset.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    # JSON round trip: tuple-valued flags become lists, so the checkpoint config equals config.json (adapter check).
    config = json.loads(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}))
    if (args.output/'config.json').exists():
        raise FileExistsError('Use a fresh output directory, also when resuming')
    sparse = args.dataset/'sparse/0'
    inputs = {name: hashlib.sha256((sparse/name).read_bytes()).hexdigest()
              for name in ('images.txt', 'cameras.txt', 'depths.txt', 'points3D.ply')}
    if args.init_cloud is not None:
        inputs['init_cloud'] = hashlib.sha256(args.init_cloud.read_bytes()).hexdigest()
    if args.init_gs_ply is not None:
        inputs['init_gs_ply'] = hashlib.sha256(args.init_gs_ply.read_bytes()).hexdigest()
    if args.floor_mirror is not None:
        inputs['floor_mirror_cloud'] = hashlib.sha256(args.floor_mirror.read_bytes()).hexdigest()
    floor_field = None
    if args.floor_cloud is not None:
        inputs['floor_cloud'] = hashlib.sha256(args.floor_cloud.read_bytes()).hexdigest()
    cameras = read_cameras(sparse/'cameras.txt', args.scale)
    if args.renderer == 'classic' and any(c['model'] != 'pinhole' for c in cameras.values()):
        raise ValueError('--renderer classic needs undistorted PINHOLE cameras; use 3dgut for fisheye')
    if (args.surface_weight or args.normal_weight or args.thickness_weight or args.contribution_weight) and any(c['model']!='pinhole' for c in cameras.values()):
        raise ValueError('Experimental surface/contribution constraints currently require pinhole cameras')
    entries = parse_colmap_images_txt(sparse/'images.txt')
    if args.max_frames:
        entries = [entries[i] for i in np.linspace(0, len(entries)-1, min(args.max_frames, len(entries)), dtype=int)]
    depths = {e['id']: e for e in parse_colmap_images_txt(sparse/'depths.txt')}
    if not entries or any(e['id'] not in depths for e in entries):
        raise ValueError('Every training image needs a matching measured LiDAR pose')
    from gut_depth_cache import DepthCache, checked_sparse, completion_samples, sparse_log_z_loss
    depth_cache = DepthCache(args.depth_cache, args.dataset, entries, args.scale) if args.depth_cache else None
    completion_cache = DepthCache(args.completion_cache, args.dataset, entries, args.scale) if args.completion_cache else None
    alpha_cache = DepthCache(args.surface_alpha_cache, args.dataset, entries, args.scale) if args.surface_alpha_cache else None
    los_cache = DepthCache(args.los_cache, args.dataset, entries, args.scale) if args.los_cache else None
    if los_cache is not None:
        import gut_line_of_sight
        if los_cache.manifest.get('kind') != 'lidar-render':
            raise ValueError('--los-cache needs a dense LiDAR-render depth cache')
        los_zones = gut_line_of_sight.load_zones(args.los_zones, tuple(k for k in args.los_exempt_kinds.split(',') if k))
    staged_cache = None
    detail_after = None
    if args.staged_densify_cache is not None:
        import gut_staged
        staged_cache = DepthCache(args.staged_densify_cache, args.dataset, entries, args.scale)
        if staged_cache.manifest.get('kind') != 'lidar-render':
            raise ValueError('Staged densification needs a dense LiDAR-render depth cache')
        detail_after = gut_staged.detail_boundary(args.densify_detail_epoch, len(entries), args.refine_every)
        pause = args.refine_pause_after_reset
        rounds = [s for s in range(args.refine_every, min(args.refine_stop, args.steps), args.refine_every)
                  if s > args.refine_start and (not pause or s % args.reset_every >= pause + args.refine_every)]
        # trainer-staged-v16: --densify-detail-epoch 0 = no coverage phase (every round is a detail round), for the
        # SAD-GS-only arm without our two phases (with --densify-grad-fraction 0 --densify-coverage-fraction 0)
        if len(entries) < 2 or (args.densify_detail_epoch > 0 and not any(s <= detail_after for s in rounds)) \
                or not any(s > detail_after for s in rounds):
            raise ValueError('Staged densification needs at least two views and a refinement round in each phase')
    surface_alpha_start = args.refine_stop if args.surface_alpha_start is None else args.surface_alpha_start
    lidar_plane_2d_cache = None
    _floor_pid_np = None
    if args.lidar_planes_dir is not None and (
        args.floor_reflect_mode
        or any(w > 0 for w in (args.lidar_plane_depth_weight, args.lidar_plane_nrm2d_weight, args.lidar_plane_rade_weight))
    ):
        import gut_lidar_plane
        lidar_plane_2d_cache = gut_lidar_plane.LidarPlane2DCache(args.lidar_planes_dir, entries)
        if args.floor_reflect_mode:
            with np.load(args.lidar_planes_dir / 'planes_3d.npz', allow_pickle=False) as _pd:
                _pcls = np.asarray(_pd['plane_class'], dtype=np.int64)
            _floor_pid_np = np.concatenate([[False], (_pcls == 2)])
        inputs['lidar_planes_manifest'] = lidar_plane_2d_cache.manifest_sha256
    for label, cache in (('depth_cache', depth_cache), ('completion_cache', completion_cache),
                         ('surface_alpha_cache', alpha_cache), ('staged_densify_cache', staged_cache), ('los_cache', los_cache)):
        if cache:
            inputs[label + '_manifest'] = cache.manifest_sha256
    frames = []
    for e in entries:
        c = cameras[e['camera_id']]
        # Load RGB lazily: high-resolution multi-view RGB alone can exceed 24 GB.
        image_path = args.dataset/'images'/e['name']
        depth_path = args.dataset/'depths'/depths[e['id']]['name']
        if not image_path.is_file() or not depth_path.is_file():
            raise FileNotFoundError(f'Missing input for {e["name"]}')
        frames.append(dict(name=e['name'], entry=e, camera=c, image_path=image_path, depth_path=depth_path))
    appearance_keys = []
    if args.appearance != 'none' or args.spirula_appearance:
        stamps = {}
        source = args.dataset/'info/depth_source.json'
        if (args.appearance == 'exposure' or args.spirula_appearance) and source.is_file():
            stamps = {fr['image']: fr.get('image_timestamp') for fr in json.loads(source.read_text()).get('frames', [])}
        group_of = {}
        for f in frames:
            stamp = stamps.get(f['name'])
            side = next((s for s in ('left', 'right') if f'_{s}_' in f['name']), '')
            # Virtual views cut from one native exposure share its exposure/white balance.
            key = f'{side}@{stamp:.6f}' if stamp is not None else f['name']
            if key not in group_of:
                group_of[key] = len(appearance_keys); appearance_keys.append(key)
            f['appearance_group'] = group_of[key]
        print(json.dumps(dict(appearance=args.appearance, groups=len(appearance_keys), images=len(frames))), flush=True)

    _extra_downscales = sorted({int(d) for d in args.res_downscales if int(d) > 1})

    def _read_frame_raw(index):
        """CPU-only and thread/fork-safe: decode RGB (+ multi-res), load depth/plane/LOS caches."""
        c = frames[index]['camera']; e = frames[index]['entry']; f = dict(frames[index])
        raw = cv2.imread(str(f['image_path']))
        if raw is None:
            raise ValueError(f'Cannot read {f["image_path"]}')
        if raw.shape[:2] != (c['h'], c['w']):
            raw = cv2.resize(raw, (c['w'], c['h']), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        for _d in _extra_downscales:
            f[f'image_d{_d}'] = cv2.resize(rgb, (c['w'] // _d, c['h'] // _d), interpolation=cv2.INTER_AREA)
        w2c = np.linalg.inv(_camera_c2w(e)).astype(np.float32)
        if args.packet_depth or not depth_cache:
            pts = np.asarray(o3d.io.read_point_cloud(str(f['depth_path'])).points)
            ids, z = project_lidar(pts, _camera_c2w(depths[e['id']]), w2c, c)
            measured_ids, measured_z = ids.copy(), z.copy()
        else:
            measured_ids = np.empty(0, dtype=np.int64)
            measured_z = np.empty(0, dtype=np.float32)
            ids, z = measured_ids, measured_z
        if depth_cache:
            cached = depth_cache.load(e['name'], c, w2c)
            ids, z = checked_sparse(cached['ids'], cached['z'], c)
            if args.packet_depth:
                # Preserve the actual local packet even if a cache contains a
                # conflicting map observation at the same pixel.
                buffer = np.full(c['w'] * c['h'], np.nan, np.float32)
                buffer[ids] = z
                buffer[measured_ids] = measured_z
                ids = np.flatnonzero(np.isfinite(buffer)); z = buffer[ids]
            elif len(ids) > 1:
                _ord = np.argsort(ids)
                ids, z = ids[_ord], z[_ord]
        mask = None
        if args.mask_dir is not None:
            path = args.mask_dir/Path(e['name']).with_suffix('.png')
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f'Missing dynamic mask {path}')
            if mask.shape != (c['h'], c['w']):
                mask = cv2.resize(mask, (c['w'], c['h']), interpolation=cv2.INTER_NEAREST)
            mask = mask > 127
            if not mask.any():
                mask = None
            else:
                for _d in _extra_downscales:
                    f[f'mask_d{_d}'] = cv2.resize(mask.astype(np.uint8), (c['w'] // _d, c['h'] // _d), interpolation=cv2.INTER_NEAREST) > 0
        _lp_id_arr = None
        _is_fl_half = None
        if lidar_plane_2d_cache is not None:
            _lp_id_arr = lidar_plane_2d_cache.load(e['name'], c, mask)
            if args.floor_reflect_mode and _floor_pid_np is not None:
                _is_fl_half = _floor_pid_np[np.clip(_lp_id_arr, 0, len(_floor_pid_np) - 1)]
        completion_map = None
        if completion_cache:
            completion_map = completion_cache.load(e['name'], c, w2c)
            cids, cz = completion_samples(completion_map, c, measured_ids, ids, e['name'], args.seed, args.completion_pixels)
            if mask is not None:  # depth on a moving object is not static-scene supervision
                keep = ~mask.ravel()[cids]; cids, cz = cids[keep], cz[keep]
            if _is_fl_half is not None and len(cids):
                _hh, _hw = _is_fl_half.shape
                _vy = np.clip((cids // c['w']) // 2, 0, _hh - 1)
                _ux = np.clip((cids % c['w']) // 2, 0, _hw - 1)
                _keep_nf = ~_is_fl_half[_vy, _ux]
                cids, cz = cids[_keep_nf], cz[_keep_nf]
            f.update(completion_ids=cids, completion_z=cz)
        alpha_map = None
        if alpha_cache:
            from gut_bounds import surface_alpha_samples
            alpha_map = (completion_map if completion_cache and alpha_cache.directory == completion_cache.directory
                         else alpha_cache.load(e['name'], c, w2c))
            sids = surface_alpha_samples(alpha_map, c, e['name'], args.seed, args.surface_alpha_pixels)
            if mask is not None:  # moving objects may hide the static surface
                sids = sids[~mask.ravel()[sids]]
            f['surface_ids'] = sids
        if los_cache:
            same = lambda cache: cache and los_cache.directory == cache.directory
            los_map = (completion_map if same(completion_cache) else alpha_map if same(alpha_cache)
                       else los_cache.load(e['name'], c, w2c))
            far, pixels, los_K = gut_line_of_sight.los_depth_map(los_map['depth'], los_map['valid'], c['K'], np.linalg.inv(w2c),
                                                                 args.los_scale, args.los_window, los_zones)
            if mask is not None:  # moving objects may hide the static surface
                step_px = int(round(1 / args.los_scale)); pixels &= ~mask[::step_px, ::step_px]
            f.update(los_far=far, los_pixels=pixels, los_K=los_K)
            if args.depth_pearson_weight > 0:
                from gut_spirula_losses import downsample_lidar_depth
                pd_d, pd_v = downsample_lidar_depth(los_map['depth'], los_map['valid'], args.los_scale)
                pd_v &= pixels  # also exclude glass-zones.json & moving masks so dense Pearson never pulls glass panes through
                f.update(pearson_depth=pd_d, pearson_valid=pd_v)
        if staged_cache:
            if alpha_cache and staged_cache.directory == alpha_cache.directory:
                coverage_map = alpha_map
            elif completion_cache and staged_cache.directory == completion_cache.directory:
                coverage_map = completion_map
            else:
                coverage_map = staged_cache.load(e['name'], c, w2c)
            f['densify_ids'], f['densify_z'] = gut_staged.lidar_pixels(coverage_map, c, e['name'], args.seed, mask)
            f['densify_view_index'] = index
        if _lp_id_arr is not None:
            f['lidar_plane_id'] = _lp_id_arr
        if mask is not None:
            keep = ~mask.ravel()[ids]; ids, z = ids[keep], z[keep]
        if _is_fl_half is not None and len(ids):
            _hh, _hw = _is_fl_half.shape
            _vy = np.clip((ids // c['w']) // 2, 0, _hh - 1)
            _ux = np.clip((ids % c['w']) // 2, 0, _hw - 1)
            _keep_nf = ~_is_fl_half[_vy, _ux]
            ids, z = ids[_keep_nf], z[_keep_nf]
        cam_center = -(w2c[:3, :3].T @ w2c[:3, 3]).astype(np.float32)
        f.update(image=rgb, view=w2c, cam_center=cam_center, ids=ids, z=z, mask=mask, frame_index=index)
        return f

    read_frame = lru_cache(maxsize=args.cache_frames)(_read_frame_raw)

    _preloaded_frames = None
    _preloaded_mmaps = []
    if args.preload_workers > 0:
        import mmap
        import multiprocessing as mp
        import queue as _queue
        _pl_t0 = time.perf_counter()
        _n_fr = len(frames)
        _uniform_hw = len({(fr['camera']['h'], fr['camera']['w']) for fr in frames}) == 1
        _use_fork = (not torch.cuda.is_initialized()) and _uniform_hw and _n_fr > 1
        _total_mmap_bytes = 0
        if _use_fork:
            _H0, _W0 = int(frames[0]['camera']['h']), int(frames[0]['camera']['w'])
            _specs = {'image': ((_H0, _W0, 3), np.uint8)}
            for _d in _extra_downscales:
                _specs[f'image_d{_d}'] = ((_H0 // _d, _W0 // _d, 3), np.uint8)
            if los_cache is not None:
                _step_los = int(round(1.0 / args.los_scale))
                _lh, _lw = _H0 // _step_los, _W0 // _step_los
                _specs['los_far'] = ((_lh, _lw), np.float32)
                _specs['los_pixels'] = ((_lh, _lw), np.bool_)
                if args.depth_pearson_weight > 0:
                    _specs['pearson_depth'] = ((_lh, _lw), np.float32)
                    _specs['pearson_valid'] = ((_lh, _lw), np.bool_)
            if lidar_plane_2d_cache is not None:
                _specs['lidar_plane_id'] = ((_H0 // 2, _W0 // 2), np.uint8)
            _static_keys = {'name', 'entry', 'camera', 'image_path', 'depth_path', 'appearance_group'}
            _mmap_views = {}
            for _bk, (_shp, _dt) in _specs.items():
                _nbytes = int(_n_fr) * int(np.prod(_shp)) * np.dtype(_dt).itemsize
                _mm = mmap.mmap(-1, _nbytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                _preloaded_mmaps.append(_mm)
                _total_mmap_bytes += _nbytes
                _mmap_views[_bk] = np.frombuffer(_mm, dtype=_dt).reshape((_n_fr, *_shp))
            _preloaded_frames = [None] * _n_fr
            _n_wk = min(int(args.preload_workers), _n_fr)
            _ctx = mp.get_context('fork')
            _q = _ctx.Queue()

            def _pl_worker(wid, stride, q_out):
                try:
                    cv2.setNumThreads(0)
                    batch_out = []
                    for idx in range(wid, _n_fr, stride):
                        fr = _read_frame_raw(idx)
                        small = {}
                        for k, v in fr.items():
                            if k in _mmap_views:
                                _mmap_views[k][idx] = v
                            elif k not in _static_keys:
                                small[k] = v
                        batch_out.append((idx, small))
                        if len(batch_out) >= 64:
                            q_out.put(('DATA', batch_out))
                            batch_out = []
                    if batch_out:
                        q_out.put(('DATA', batch_out))
                    q_out.put(('DONE', wid))
                except BaseException as exc:
                    q_out.put(('ERR', f'worker {wid}: {type(exc).__name__}: {exc}'))

            _procs = [_ctx.Process(target=_pl_worker, args=(wid, _n_wk, _q)) for wid in range(_n_wk)]
            for _p in _procs:
                _p.start()
            _done_wk = 0
            try:
                while _done_wk < _n_wk:
                    try:
                        _tag, _payload = _q.get(timeout=2.0)
                    except _queue.Empty:
                        if any(_p.exitcode not in (None, 0) for _p in _procs):
                            raise RuntimeError(f'Preload worker crashed: {[p.exitcode for p in _procs]}')
                        continue
                    if _tag == 'DONE':
                        _done_wk += 1
                    elif _tag == 'ERR':
                        raise RuntimeError(f'Preload worker error: {_payload}')
                    elif _tag == 'DATA':
                        for _idx, _small in _payload:
                            _fr = dict(frames[_idx])
                            _fr.update(_small)
                            for _bk in _specs:
                                _fr[_bk] = _mmap_views[_bk][_idx]
                            _preloaded_frames[_idx] = _fr
            except BaseException:
                for _p in _procs:
                    if _p.is_alive():
                        _p.terminate()
                raise
            finally:
                for _p in _procs:
                    _p.join()
                _q.close()
                _q.join_thread()
            cv2.setNumThreads(2)
            _pl_mode = 'fork_mmap'
        else:
            with ThreadPoolExecutor(max_workers=int(args.preload_workers)) as _tp:
                _preloaded_frames = list(_tp.map(_read_frame_raw, range(_n_fr)))
            _pl_mode = 'thread'
        _pl_dt = time.perf_counter() - _pl_t0
        print(json.dumps(dict(event='preload', frames=_n_fr, workers=int(args.preload_workers),
                              mode=_pl_mode, seconds=round(_pl_dt, 2),
                              mmap_gib=round(_total_mmap_bytes / (1024 ** 3), 2))), flush=True)

    # Now safe to initialize CUDA resources (fork preloader has already completed)
    if args.floor_cloud is not None:
        import gut_floor_cut
        _p3d = (args.lidar_planes_dir / 'planes_3d.npz') if (args.lidar_planes_dir is not None and (args.lidar_planes_dir / 'planes_3d.npz').is_file()) else None
        floor_field = gut_floor_cut.FloorField.from_cloud(np.asarray(o3d.io.read_point_cloud(str(args.floor_cloud)).points), planes_3d_path=_p3d)
        (args.output/'floor-field.json').write_text(json.dumps(floor_field.report, indent=2))
        print(json.dumps(dict(floor_field=floor_field.report)), flush=True)

    _pinned_pool = {}
    _pinned_slot = 0
    _slot_events = [torch.cuda.Event(), torch.cuda.Event()] if torch.cuda.is_available() else None

    def _pin_upload(key, src_t, slot_idx):
        slots = _pinned_pool.get(key)
        if slots is None:
            slots = [
                torch.empty(src_t.shape, dtype=src_t.dtype, pin_memory=True)
                for _ in range(2)
            ]
            _pinned_pool[key] = slots
        buf = slots[slot_idx]
        buf.copy_(src_t)
        return buf.to('cuda', non_blocking=True)

    def _pin_upload_nd(name, arr, slot_idx):
        src_t = torch.from_numpy(np.ascontiguousarray(arr))
        return _pin_upload((name, tuple(src_t.shape), src_t.dtype), src_t, slot_idx)

    def _pin_upload_1d(name, arr, slot_idx):
        src_t = torch.from_numpy(np.ascontiguousarray(arr))
        n = int(src_t.numel())
        if n == 0:
            return torch.empty(0, dtype=src_t.dtype, device='cuda')
        key = ('1d', name, src_t.dtype)
        slots = _pinned_pool.get(key)
        if slots is None:
            cap = max(n, 8192)
            slots = [torch.empty(cap, dtype=src_t.dtype, pin_memory=True) for _ in range(2)]
            _pinned_pool[key] = slots
        elif slots[slot_idx].numel() < n:
            cap = max(n, slots[slot_idx].numel() * 2)
            slots[slot_idx] = torch.empty(cap, dtype=src_t.dtype, pin_memory=True)
        buf = slots[slot_idx][:n]
        buf.copy_(src_t)
        return buf.to('cuda', non_blocking=True)

    def _pin_upload_stack(name, arrays, slot_idx):
        c_cnt = len(arrays)
        a0 = arrays[0]
        t0 = a0 if isinstance(a0, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a0))
        shape = (c_cnt, *t0.shape)
        key = ('stack', name, shape, t0.dtype)
        slots = _pinned_pool.get(key)
        if slots is None:
            slots = [torch.empty(shape, dtype=t0.dtype, pin_memory=True) for _ in range(2)]
            _pinned_pool[key] = slots
        buf = slots[slot_idx]
        for i, a in enumerate(arrays):
            ti = a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))
            buf[i].copy_(ti)
        return buf.to('cuda', non_blocking=True)

    def _get_cpu_frame(index):
        return _preloaded_frames[index] if _preloaded_frames is not None else read_frame(index)

    def prepare_frame(index):
        """Worker side: cached/preloaded CPU read (zero per-step cudaHostAlloc)."""
        f = dict(_get_cpu_frame(index))
        f['image'] = torch.from_numpy(f['image'])
        return f

    def to_device(f, *, densify_coverage=False):
        """Main thread: double-buffered pinned staging upload with CUDA event safety."""
        nonlocal _pinned_slot
        c = f['camera']; f = dict(f)
        img_cpu = f['image']
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            slot_idx = _pinned_slot & 1
            _pinned_slot += 1
            _slot_events[slot_idx].synchronize()
            img_gpu = _pin_upload(('image', tuple(img_cpu.shape), img_cpu.dtype), img_cpu, slot_idx)
        else:
            slot_idx = 0
            img_gpu = img_cpu
        if args.async_step and has_cuda:
            f.update(image=img_gpu,
                     view=_pin_upload_nd('view', f['view'], slot_idx)[None],
                     K=_pin_upload_nd('K', c['K'], slot_idx)[None],
                     distortion=None if c['distortion'] is None else _pin_upload_nd('distortion', c['distortion'], slot_idx)[None],
                     ids=_pin_upload_1d('ids', f['ids'], slot_idx),
                     z=_pin_upload_1d('z', f['z'], slot_idx))
            if 'completion_ids' in f:
                f.update(completion_ids=_pin_upload_1d('completion_ids', f['completion_ids'], slot_idx),
                         completion_z=_pin_upload_1d('completion_z', f['completion_z'], slot_idx))
            if 'surface_ids' in f:
                f['surface_ids'] = _pin_upload_1d('surface_ids', f['surface_ids'], slot_idx)
            if 'los_far' in f:
                f.update(los_far=_pin_upload_nd('los_far', f['los_far'], slot_idx),
                         los_pixels=_pin_upload_nd('los_pixels', f['los_pixels'], slot_idx),
                         los_K=_pin_upload_nd('los_K', f['los_K'], slot_idx))
            if 'pearson_depth' in f:
                f.update(pearson_depth=_pin_upload_nd('pearson_depth', f['pearson_depth'], slot_idx),
                         pearson_valid=_pin_upload_nd('pearson_valid', f['pearson_valid'], slot_idx))
            if densify_coverage:
                f['densify_ids'] = _pin_upload_1d('densify_ids', f['densify_ids'], slot_idx)
                f['densify_z'] = _pin_upload_1d('densify_z', f['densify_z'], slot_idx)
            if 'lidar_plane_id' in f:
                f['lidar_plane_id'] = _pin_upload_nd('lidar_plane_id', f['lidar_plane_id'], slot_idx)
            if f.get('mask') is not None:
                f['mask'] = _pin_upload_nd('mask', f['mask'], slot_idx)
        else:
            f.update(image=img_gpu, view=torch.tensor(f['view'], device='cuda')[None],
                     K=torch.tensor(c['K'], device='cuda')[None],
                     distortion=None if c['distortion'] is None else torch.tensor(c['distortion'], device='cuda')[None],
                     ids=torch.tensor(f['ids'], device='cuda'), z=torch.tensor(f['z'], device='cuda'))
            if 'completion_ids' in f:
                f.update(completion_ids=torch.tensor(f['completion_ids'], device='cuda'),
                         completion_z=torch.tensor(f['completion_z'], device='cuda'))
            if 'surface_ids' in f:
                f['surface_ids'] = torch.tensor(f['surface_ids'], device='cuda')
            if 'los_far' in f:
                f.update(los_far=torch.from_numpy(f['los_far']).to('cuda', non_blocking=True),
                         los_pixels=torch.from_numpy(f['los_pixels']).to('cuda', non_blocking=True),
                         los_K=torch.tensor(f['los_K'], device='cuda'))
            if 'pearson_depth' in f:
                f.update(pearson_depth=torch.from_numpy(f['pearson_depth']).to('cuda', non_blocking=True),
                         pearson_valid=torch.from_numpy(f['pearson_valid']).to('cuda', non_blocking=True))
            if densify_coverage:
                f['densify_ids'] = torch.tensor(f['densify_ids'], device='cuda')
                f['densify_z'] = torch.tensor(f['densify_z'], device='cuda')
            if 'lidar_plane_id' in f:
                f['lidar_plane_id'] = torch.from_numpy(f['lidar_plane_id']).to('cuda', non_blocking=True)
            if f.get('mask') is not None:
                f['mask'] = torch.from_numpy(f['mask']).to('cuda')
        if has_cuda:
            _slot_events[slot_idx].record()
        return f

    def prefetcher(sequence, start=0):
        _w = 0 if _preloaded_frames is not None else args.prefetch_workers
        return FramePrefetcher(prepare_frame, sequence, start, _w, args.prefetch_depth)

    saved = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    if saved:
        for key in ('surface_weight','normal_weight','thickness_weight','contribution_weight'):
            if saved['config'].get(key,0.) != config[key]:raise ValueError(f'Checkpoint config mismatch: {key}')
        if saved['config'].get('sh_degree', 3) != args.sh_degree:
            raise ValueError('Checkpoint SH degree mismatch; start fresh to change appearance capacity')
        if saved['config'].get('sh_degree_interval', 1000) != args.sh_degree_interval:
            raise ValueError('Checkpoint SH warm-up mismatch: --sh-degree-interval must match the checkpoint')
        if saved.get('algorithm') != algorithm or saved['inputs'] != inputs:
            raise ValueError('Checkpoint algorithm or dataset mismatch')
        if args.strategy == 'default':
            for k in ('grow_grad2d', 'reset_every'):
                if saved['config'].get(k) != config[k]: raise ValueError(f'Checkpoint config mismatch: {k}')
            for k, default in [('reset_stop', None), ('detail_radius', 0.), ('detail_residual', .04), ('grow_scale3d', .01), ('split_footprint', 0.),
                                ('error_densify', 0), ('error_floor', .05), ('error_min', 10.),
                                ('error_highpass', 0.), ('error_score', 'mass'), ('error_select', 'topk'), ('error_strikes', 2), ('error_noise_k', 3.), ('random_split', 0), ('random_split_every', 0), ('random_split_weight', 'uniform-large'), ('random_split_reset', False), ('grow_limit', 0),
                                ('size_prune_every', 0), ('size_prune_scale', .1), ('scene_box', None)]:
                if saved['config'].get(k, default) != config[k]: raise ValueError(f'Checkpoint config mismatch: {k}')
        for k in ('scale', 'seed', 'depth_weight', 'depth_weight_final', 'max_frames', 'cap_max', 'refine_start', 'refine_stop',
                  'refine_every', 'noise_lr', 'opacity_reg', 'scale_reg', 'init_voxel',
                  'depth_cache', 'completion_cache', 'completion_weight', 'completion_pixels'):
            if saved['config'].get(k, {'depth_cache': None, 'completion_cache': None, 'completion_weight': 0., 'completion_pixels': 8192}.get(k)) != config[k]:
                raise ValueError(f'Checkpoint config mismatch: {k}')
        for k, legacy_default in (('init_scale', 1.), ('init_opacity', .1)):
            if saved['config'].get(k, legacy_default) != config[k]:
                raise ValueError(f'Checkpoint config mismatch: {k}; old checkpoints require explicit legacy initialization flags')
        for k, default in (('appearance', 'none'), ('appearance_model', 'gain'), ('appearance_lr', 1e-3),
                           ('appearance_reg', 1e-2), ('mask_dir', None), ('packet_depth', True), ('opacity_reg_start', 0),
                           ('renderer', '3dgut'), ('absgs_grad2d', 0.), ('opacity_reduce_every', 0),
                           ('split_mode', 'random'), ('split_offset', .45), ('split_opacity', .6), ('structure_max_k', 4),
                           ('structure_scale_power', 1.), ('structure_every', 10), ('structure_levels', 4),
                           ('detail_select', 'error'), ('coverage_relax_surfaces', False), ('structure_normal_single', False),
                           ('structure_opacity', 'parent'), ('sad_split_ratio', .8), ('sad_prune_ratio', .8), ('sad_prune_opacity', .1),
                           ('sad_transmittance', .8), ('sad_opacity', .05), ('sad_grad', 2e-5), ('sad_coverage', False), ('sad_per_axis', False), ('sad_split_grad', 0.), ('sad_clone_size', 0.), ('sad_opacity_prune', 0.), ('sad_opacity_clamp', 0.), ('sad_screen_px', 0.),
                           ('absgs_every', 0), ('absgs_split_grad', 4e-4),
                           ('recovery_prune_steps', []), ('recovery_prune_frac', 0.), ('growth_curve', 'none'),
                           ('multi_step', []), ('init_shape', 'sphere'), ('init_pca_k', 16), ('init_flatness', .1),
                           ('init_planarity', .25), ('init_outlier_sigma', 0.), ('init_outlier_floor', .02),
                           ('background', 'none'), ('environment_height', 64), ('environment_lr', 1e-2),
                           ('environment_count', 5000), ('environment_radius', 80.),
                           ('ssim_weight', .2), ('exposure_field', 'none'), ('init_fill_distance', 0.),
                           ('refine_pause_after_reset', 0), ('optimizer', 'adam'),
                           ('means_lr_scale', 1.), ('lpips_weight', 0.), ('lpips_every', 10), ('lpips_start', None),
                           ('lpips_net', 'vgg'), ('late_prune_topk', 8), ('late_prune_stride', 1),
                           ('surface_alpha_cache', None), ('surface_alpha_weight', 0.), ('surface_alpha_pixels', 16384),
                           ('surface_alpha_start', None), ('los_cache', None), ('los_weight', 0.), ('los_eps', .3), ('los_window', 5),
                           ('los_scale', .5), ('los_start', 500), ('los_zones', None), ('los_exempt_kinds', 'glass'), ('rasterize_mode', 'classic'), ('depth_plane', 'center'), ('depth_beta', .1), ('floor_mirror', None), ('mirror_scale', .5), ('mirror_band', .05),
                           ('mirror_blur', 2.), ('mirror_lr', 1e-2), ('mirror_cell', .1), ('mirror_min_floor', .002),
                           ('max_elongation', 0.), ('min_thickness', 0.), ('grow_fraction', 0.), ('max_size', 0.), ('min_width', 0.),
                           ('free_space', None), ('free_space_every', 0), ('free_space_faint', None), ('free_space_faint_opacity', .1), ('error_aggregate', 'max'), ('error_near', 0.),
                           ('erank_reg', 0.), ('erank_start', 0), ('erank_eps', 1e-2), ('erank_mode', 'erank'), ('erank_ratio', 6.), ('flat_reg', 0.), ('flat_ratio', .25), ('surface_thickness', None), ('surface_thickness_reg', 0.),
                           ('surface_thickness_max', .01), ('surface_thickness_dist', .12), ('surface_thickness_every', 100),
                           ('surface_front_reg', 0.), ('surface_front_max', .01), ('surface_reach', 0.), ('surface_reach_lateral', .12),
                           ('surface_reach_cell', .08), ('surface_behind_reg', 0.), ('surface_behind_max', .02),
                           ('behind_prune', ()), ('behind_prune_depth', .05), ('behind_prune_keep', 4), ('behind_prune_stride', 2),
                           ('large_split_plane_only', False), ('large_split_round', 0.),
                           ('large_split_round_inplane', False), ('large_split_round_revised', False), ('large_split_round_snap', 0.), ('elong_opacity_reg', 0.), ('elong_opacity_ratio', 3.), ('far_grid', None), ('far_opacity_reg', 0.),
                           ('far_start', .2), ('far_ramp', .3), ('floor_cloud', None), ('floor_cut', 0.), ('floor_deep_opacity_reg', 0.),
                           ('floor_deep_depth', .3), ('floor_deep_ramp', .1), ('grad_densify', 0),
                           ('lfcf_every', 0), ('lfcf_cmax', 1.5), ('lfcf_cmin', 1.), ('lfcf_diffscale', True), ('lfcf_tolerance', 1e-5),
                           ('lfcf_pow', 1.), ('split_large', False), ('prune_screen_px', 0.), ('init_fill_voxel', 0.),
                           ('split_size_rule', 'footprint'), ('size_prune_start', 0),
                           ('large_split', 'none'), ('large_split_fraction', .2), ('large_split_threshold', 0.),
                           ('staged_densify_cache', None), ('densify_detail_epoch', 5.),
                           ('densify_grad_fraction', .1), ('densify_coverage_fraction', .1),
                           ('densify_coverage_voxel', .05), ('densify_reference_views', 16),
                           ('sh_reg', 0.), ('vis_opacity_reg', 0.), ('vis_scale_reg', 0.),
                           ('lidar_planes_dir', None), ('lidar_plane_classes', 'wall,ceiling'),
                           ('lidar_plane_3d_start', 1000), ('lidar_plane_3d_ramp', 2000), ('lidar_plane_every', 100),
                           ('lidar_plane_max_dist', .035), ('lidar_plane_lateral', .025), ('lidar_plane_dist_sigma', .025),
                           ('lidar_plane_normal_reg', 0.), ('lidar_plane_flat_reg', 0.), ('lidar_plane_flat_ratio', .12),
                           ('lidar_plane_center_reg', 0.), ('lidar_plane_center_beta', .01), ('lidar_plane_center_deadzone', .002),
                           ('lidar_plane_max_scale', .075), ('lidar_plane_max_scale_reg', 0.),
                           ('lidar_plane_size_gate_min', 0.), ('lidar_plane_size_gate_span', .012),
                           ('lidar_plane_2d_start', 1500), ('lidar_plane_2d_ramp', 2000),
                           ('lidar_plane_depth_weight', 0.), ('lidar_plane_depth_beta', .02), ('lidar_plane_depth_decay', .3),
                           ('lidar_plane_nrm2d_weight', 0.), ('lidar_plane_rade_weight', 0.), ('lidar_plane_rade_pixels', 2048),
                           ('lidar_plane_grad_scale', .15), ('lidar_plane_occ_thresh', .15)):
            if saved['config'].get(k, default) != config[k] and k not in branch_keys:
                raise ValueError(f'Checkpoint config mismatch: {k}')
        if not resume_matches(saved['config'].get('late_prune'), args.late_prune, saved['step']):
            # Prunes scheduled at or after the checkpoint step may differ: one checkpoint can branch into several arms.
            raise ValueError('Checkpoint config mismatch: late_prune entries before the checkpoint step')
        if not gut_sh_dropout.resume_matches(saved['config'].get('sh_dropout', 0.), saved['config'].get('sh_dropout_schedule'),
                                             args.sh_dropout, args.sh_dropout_schedule, saved['step']):
            # As for late pruning: only the dropout already applied before the checkpoint step has to agree.
            raise ValueError('Checkpoint config mismatch: SH dropout before the checkpoint step')
        anchor_of = lambda c: (c.get('anchor_dropout', 0.), c.get('anchor_dropout_k', 10), c.get('anchor_dropout_start', 0))
        if not gut_anchor_dropout.resume_matches(anchor_of(saved['config']), anchor_of(config), saved['step']):
            raise ValueError('Checkpoint config mismatch: anchor dropout before the checkpoint step')
        if saved['config'].get('noise_units', 'world') != args.noise_units:
            raise ValueError('Checkpoint noise units mismatch; cannot silently change MCMC perturbations on resume')
        if not 0 < saved['step'] < args.steps:
            raise ValueError('Resume steps must exceed checkpoint step')
        # exposure_* entries are the render-time exposure field of a finished run, not Gaussians.
        initial = {k: v for k, v in saved['params'].items() if not k.startswith('exposure_')}
        scene_scale = saved['scene_scale']
    elif args.init_gs_ply is not None:
        from plyfile import PlyData
        _ply = PlyData.read(str(args.init_gs_ply))['vertex']
        xyz = np.stack([np.asarray(_ply['x'], np.float32), np.asarray(_ply['y'], np.float32), np.asarray(_ply['z'], np.float32)], axis=1)
        scales = np.stack([np.asarray(_ply['scale_0'], np.float32), np.asarray(_ply['scale_1'], np.float32), np.asarray(_ply['scale_2'], np.float32)], axis=1)
        quats = np.stack([np.asarray(_ply['rot_0'], np.float32), np.asarray(_ply['rot_1'], np.float32), np.asarray(_ply['rot_2'], np.float32), np.asarray(_ply['rot_3'], np.float32)], axis=1)
        opas = np.asarray(_ply['opacity'], np.float32).reshape(-1)
        sh0 = np.stack([np.asarray(_ply['f_dc_0'], np.float32), np.asarray(_ply['f_dc_1'], np.float32), np.asarray(_ply['f_dc_2'], np.float32)], axis=1)[:, None, :]
        _prop_names = list(_ply.data.dtype.names)
        _f_rest_names = sorted([nm for nm in _prop_names if nm.startswith('f_rest_')], key=lambda nm: int(nm.split('_')[-1]))
        _k_target = (args.sh_degree + 1) ** 2 - 1
        shN = np.zeros((len(xyz), _k_target, 3), dtype=np.float32)
        _k_copied = 0
        if _f_rest_names:
            _k_src = len(_f_rest_names) // 3
            _rest_flat = np.stack([np.asarray(_ply[nm], np.float32) for nm in _f_rest_names[:3 * _k_src]], axis=1)
            # Standard Inria / save_ply layout: [N, 3, K] flattened channel-major -> transpose to gsplat [N, K, 3]
            _src_shN = _rest_flat.reshape(len(xyz), 3, _k_src).transpose(0, 2, 1)
            _k_copied = min(_k_src, _k_target)
            if _k_copied > 0:
                shN[:, :_k_copied, :] = _src_shN[:, :_k_copied, :]
        _fin = (np.isfinite(xyz).all(1) & np.isfinite(scales).all(1) & np.isfinite(quats).all(1)
                & np.isfinite(opas) & np.isfinite(sh0).all((1, 2)) & np.isfinite(shN).all((1, 2)))
        _nonfin_dropped = int((~_fin).sum())
        if _nonfin_dropped:
            xyz, scales, quats, opas, sh0, shN = xyz[_fin], scales[_fin], quats[_fin], opas[_fin], sh0[_fin], shN[_fin]
        _qnorm = np.linalg.norm(quats, axis=1, keepdims=True)
        quats = np.where(_qnorm > 1e-8, quats / np.maximum(_qnorm, 1e-8), np.array([[1., 0., 0., 0.]], dtype=np.float32))
        box_dropped = 0
        if args.scene_box is not None:
            from gut_bounds import outside_numpy
            outside = outside_numpy(xyz, (np.array(args.scene_box[:3]), np.array(args.scene_box[3:])))
            box_dropped = int(outside.sum())
            if box_dropped:
                xyz, scales, quats, opas, sh0, shN = xyz[~outside], scales[~outside], quats[~outside], opas[~outside], sh0[~outside], shN[~outside]
        floor_dropped = 0
        if args.floor_cut:
            deep = floor_field.below(torch.from_numpy(np.ascontiguousarray(xyz)).cuda(), args.floor_cut, extrap=True).cpu().numpy()
            floor_dropped = int(deep.sum())
            if floor_dropped:
                xyz, scales, quats, opas, sh0, shN = xyz[~deep], scales[~deep], quats[~deep], opas[~deep], sh0[~deep], shN[~deep]
        if args.init_gs_max_scale > 0.0:
            scales = np.minimum(scales, np.float32(math.log(args.init_gs_max_scale)))
        if len(xyz) < 4:
            raise ValueError('Need >=4 finite Gaussians after filtering --init-gs-ply')
        _cap_dropped = 0
        if len(xyz) > args.cap_max:
            _keep_idx = np.argpartition(opas, -args.cap_max)[-args.cap_max:]
            _cap_dropped = len(xyz) - args.cap_max
            xyz, scales, quats, opas, sh0, shN = xyz[_keep_idx], scales[_keep_idx], quats[_keep_idx], opas[_keep_idx], sh0[_keep_idx], shN[_keep_idx]
        scene_scale = max(float(np.linalg.norm(np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)) / 2), .1)
        init_report = dict(source='init_gs_ply', path=str(args.init_gs_ply), gaussians=int(len(xyz)),
                           sh_rest_copied=int(_k_copied), sh_degree_start=int(args.sh_degree_start),
                           nonfinite_dropped=_nonfin_dropped, outside_box_dropped=box_dropped,
                           below_floor_dropped=floor_dropped, cap_dropped=_cap_dropped,
                           init_gs_max_scale=float(args.init_gs_max_scale), scene_scale=float(scene_scale))
        (args.output/'initialization.json').write_text(json.dumps(init_report, indent=2))
        print(json.dumps(dict(initialization=init_report)), flush=True)
        initial = dict(means=xyz, scales=scales, quats=quats, opacities=opas, sh0=sh0, shN=shN)
    else:
        cloud = o3d.io.read_point_cloud(str(args.init_cloud or sparse/'points3D.ply')).voxel_down_sample(args.init_voxel)
        xyz = np.asarray(cloud.points).astype(np.float32)
        rgb = np.asarray(cloud.colors).astype(np.float32) if cloud.has_colors() else np.full_like(xyz, .5)
        if args.init_fill_distance:
            # Keep sparse points the alternative cloud does not cover (e.g. far range it cropped).
            fill = o3d.io.read_point_cloud(str(sparse/'points3D.ply')).voxel_down_sample(args.init_fill_voxel or args.init_voxel)
            fxyz = np.asarray(fill.points).astype(np.float32)
            frgb = np.asarray(fill.colors).astype(np.float32) if fill.has_colors() else np.full_like(fxyz, .5)
            far = cKDTree(xyz).query(fxyz)[0] > args.init_fill_distance
            xyz, rgb = np.concatenate([xyz, fxyz[far]]), np.concatenate([rgb, frgb[far]])
            print(json.dumps(dict(init_points=len(xyz), init_fill_points=int(far.sum()))), flush=True)
        box_dropped = 0
        if args.scene_box is not None:
            from gut_bounds import outside_numpy
            outside = outside_numpy(xyz, (np.array(args.scene_box[:3]), np.array(args.scene_box[3:])))
            box_dropped = int(outside.sum()); xyz, rgb = xyz[~outside], rgb[~outside]
        init_opa_per_pt = np.full(len(xyz), args.init_opacity, dtype=np.float32)
        floor_dropped = 0
        if args.floor_cut:
            deep = floor_field.below(torch.from_numpy(np.ascontiguousarray(xyz)).cuda(), args.floor_cut, extrap=True).cpu().numpy()
            floor_dropped = int(deep.sum()); xyz, rgb, init_opa_per_pt = xyz[~deep], rgb[~deep], init_opa_per_pt[~deep]
        uf_lm_added = 0
        uf_mir_added = 0
        if floor_field is not None and (args.init_underfloor_cloud is not None or args.init_underfloor_mirror_voxel > 0):
            _extra_xyz = []
            _extra_rgb = []
            if args.init_underfloor_cloud is not None:
                _uf_pcd = o3d.io.read_point_cloud(str(args.init_underfloor_cloud))
                _uxyz = np.asarray(_uf_pcd.points, dtype=np.float32)
                _urgb = np.asarray(_uf_pcd.colors, dtype=np.float32) if _uf_pcd.has_colors() else np.full_like(_uxyz, .5)
                _ut = torch.from_numpy(np.ascontiguousarray(_uxyz)).cuda()
                _ud = floor_field.depth_below_extrap(_ut)
                _uc = floor_field.in_corridor_xz(_ut, pad_m=0.5)
                _um = ((_ud > 0.05) & (_ud <= 2.60) & _uc).cpu().numpy()
                if _um.any():
                    _extra_xyz.append(_uxyz[_um]); _extra_rgb.append(_urgb[_um])
                    uf_lm_added = int(_um.sum())
            if args.init_underfloor_mirror_voxel > 0:
                _src_pcd = o3d.io.read_point_cloud(str(args.init_cloud if args.init_cloud is not None else sparse/'points3D.ply'))
                _src_pcd = _src_pcd.voxel_down_sample(args.init_underfloor_mirror_voxel)
                _mxyz = np.asarray(_src_pcd.points, dtype=np.float32)
                _mrgb = np.asarray(_src_pcd.colors, dtype=np.float32) if _src_pcd.has_colors() else np.full_like(_mxyz, .5)
                _mt = torch.from_numpy(np.ascontiguousarray(_mxyz)).cuda()
                _mfy = floor_field.floor_y_extrap(_mt)
                _md_above = _mt[:, 1] - _mfy
                _mc = floor_field.in_corridor_xz(_mt, pad_m=0.3)
                _mm = ((_md_above > 0.10) & (_md_above <= 2.60) & _mc)
                if bool(_mm.any()):
                    _ref_xyz = _mxyz[_mm.cpu().numpy()].copy()
                    _ref_xyz[:, 1] = (2.0 * _mfy[_mm] - _mt[_mm, 1]).cpu().numpy()
                    _extra_xyz.append(_ref_xyz); _extra_rgb.append(_mrgb[_mm.cpu().numpy()])
                    uf_mir_added = int(_mm.sum())
            if _extra_xyz:
                _ex = np.concatenate(_extra_xyz, axis=0)
                _er = np.concatenate(_extra_rgb, axis=0)
                _eo = np.full(len(_ex), args.init_underfloor_opacity, dtype=np.float32)
                xyz = np.concatenate([xyz, _ex], axis=0)
                rgb = np.concatenate([rgb, _er], axis=0)
                init_opa_per_pt = np.concatenate([init_opa_per_pt, _eo], axis=0)
                print(json.dumps(dict(underfloor_seed_lm=uf_lm_added, underfloor_seed_mirror=uf_mir_added, total_init=len(xyz))), flush=True)
        if len(xyz) < 4 or not np.isfinite(xyz).all():
            raise ValueError('Need >=4 finite initialization points')
        if len(xyz) > args.cap_max:
            selected = rng.choice(len(xyz), args.cap_max, replace=False)
            xyz, rgb, init_opa_per_pt = xyz[selected], rgb[selected], init_opa_per_pt[selected]
        init_report = dict(points=len(xyz), voxel=args.init_voxel, shape=args.init_shape,
                           underfloor_seed_lm=uf_lm_added, underfloor_seed_mirror=uf_mir_added)
        if args.scene_box is not None:
            init_report.update(scene_box=args.scene_box, outside_box_dropped=box_dropped)
        if args.floor_cut:
            init_report.update(floor_cut_m=args.floor_cut, below_floor_dropped=floor_dropped)
        if args.init_outlier_sigma:
            outlier, plane_distance = plane_outliers(xyz, args.init_pca_k, args.init_outlier_sigma, args.init_outlier_floor)
            init_report.update(outliers_removed=int(outlier.sum()), outlier_pct=float(outlier.mean()*100),
                               removed_plane_distance_m_p50_p90=np.quantile(plane_distance[outlier], [.5, .9]).tolist() if outlier.any() else None,
                               kept_plane_distance_m_p50_p99=np.quantile(plane_distance[~outlier], [.5, .99]).tolist(),
                               sigma=args.init_outlier_sigma, floor_m=args.init_outlier_floor, k=args.init_pca_k)
            xyz, rgb, init_opa_per_pt = xyz[~outlier], rgb[~outlier], init_opa_per_pt[~outlier]
        n = len(xyz)
        distances = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
        spacing = np.sqrt(np.mean(distances**2, axis=1))*args.init_scale
        scales = np.log(np.maximum(np.repeat(spacing[:, None], 3, 1), 1e-7))
        quats = np.tile([1., 0., 0., 0.], (n, 1))
        if args.init_shape == 'surfel':
            # Flat disc in the neighbourhood plane: in-plane std = the usual NN spacing, normal std = flatness x it.
            quats, planar, values = surfel_frames(xyz, args.init_pca_k, args.init_planarity)
            scales[planar, 2] = np.log(np.maximum(spacing[planar]*args.init_flatness, 1e-4))
            init_report.update(planar_pct=float(planar.mean()*100), flatness=args.init_flatness, planarity=args.init_planarity,
                               normal_std_m_p50=float(np.median(np.sqrt(values[planar, 0]))) if planar.any() else None,
                               spacing_m_p50=float(np.median(spacing)))
        init_report['gaussians'] = n
        scene_scale = max(float(np.linalg.norm(np.percentile(xyz, 95, axis=0)-np.percentile(xyz, 5, axis=0))/2), .1)
        (args.output/'initialization.json').write_text(json.dumps(init_report, indent=2))
        print(json.dumps(dict(initialization=init_report)), flush=True)
        initial = dict(means=xyz, scales=scales, quats=quats,
                       opacities=np.log(np.clip(init_opa_per_pt, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(init_opa_per_pt, 1e-4, 1.0 - 1e-4))), sh0=((rgb-.5)/.28209479177387814)[:, None], shN=np.zeros((n, (args.sh_degree+1)**2-1, 3)))
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.as_tensor(v, dtype=torch.float32, device='cuda')) for k, v in initial.items()})
    if args.init_gs_ply is not None and (args.max_elongation or args.min_thickness or args.max_size or args.min_width):
        gut_shape.project_scales(params['scales'].data, args.max_elongation, args.min_thickness, args.max_size, args.min_width, return_counts=False)
    rates = dict(means=.00016*scene_scale*args.means_lr_scale, scales=.005, quats=.001, opacities=.05, sh0=.0025, shN=.0025/20)
    _adam_betas = (float(args.adam_beta1), float(args.adam_beta2))
    if args.optimizer == 'selective':
        from gsplat.optimizers import SelectiveAdam
        if args.scales_lr_init is not None: rates['scales'] = float(args.scales_lr_init)
        if args.quats_lr_init is not None: rates['quats'] = float(args.quats_lr_init)
        optim = {k: SelectiveAdam([dict(params=[v], lr=rates[k])], eps=1e-15, betas=_adam_betas) for k, v in params.items()}
    elif args.optimizer == 'selective-bc':
        from gut_spirula_optim import SelectiveAdamBC
        _preset = 'v1' if (args.spirula_lr_cal and args.spirula_lr_preset == 'none') else args.spirula_lr_preset
        if _preset == 'v1':
            rates = dict(rates, scales=rates['scales']*2.5, sh0=rates['sh0']*2.0, shN=rates['shN']*2.0,
                         quats=rates['quats']*1.5, opacities=rates['opacities']*1.5)
        elif _preset == 'v1b':
            rates = dict(rates, scales=rates['scales']*1.8, sh0=rates['sh0']*2.0, shN=rates['shN']*2.0,
                         quats=rates['quats']*1.5, opacities=rates['opacities']*1.4)
        elif _preset == 'v2':
            rates = dict(rates, scales=rates['scales']*1.5, sh0=rates['sh0']*1.5, shN=rates['shN']*1.5,
                         quats=rates['quats']*1.4, opacities=rates['opacities']*1.4)
        elif _preset == 'clean-m1':
            rates = dict(rates, sh0=rates['sh0']*2.0, shN=rates['shN']*2.0,
                         quats=rates['quats']*1.5, opacities=rates['opacities']*1.25)
        elif _preset == 'clean-m15':
            rates = dict(rates, means=rates['means']*1.5, sh0=rates['sh0']*2.0, shN=rates['shN']*2.0,
                         quats=rates['quats']*1.5, opacities=rates['opacities']*1.25)
        if args.batch_lr_scale != 1.0:
            rates = {k: v * args.batch_lr_scale for k, v in rates.items()}
        if args.scales_lr_init is not None: rates['scales'] = float(args.scales_lr_init)
        if args.quats_lr_init is not None: rates['quats'] = float(args.quats_lr_init)
        optim = {
            k: SelectiveAdamBC([dict(params=[v], lr=rates[k])], eps=1e-15, betas=_adam_betas,
                               quantize_8bit=(args.sh_optim_8bit and k == 'shN'),
                               bias_correction=(not args.no_bias_correction))
            for k, v in params.items()
        }
    else:
        if args.scales_lr_init is not None: rates['scales'] = float(args.scales_lr_init)
        if args.quats_lr_init is not None: rates['quats'] = float(args.quats_lr_init)
        optim = {k: torch.optim.Adam([v], lr=rates[k], eps=1e-15, betas=_adam_betas) for k, v in params.items()}
    pdepth_stepper = None
    if args.projective_depth_lr > 0:
        from gut_spirula_optim import ProjectiveDepthStepper
        pdepth_stepper = ProjectiveDepthStepper(args.projective_depth_lr, args.projective_depth_lr_final)
    if args.ssim_blur_tolerant or args.depth_pearson_weight > 0 or args.lidar_hole_alpha_weight > 0:
        import gut_spirula_losses
    perceptual = None
    if args.lpips_weight:
        import lpips
        perceptual = lpips.LPIPS(net=args.lpips_net, version='0.1', verbose=False).eval().cuda().requires_grad_(False)
    effective_noise_lr = world_noise_lr(args.noise_lr, scene_scale) if args.noise_units == 'scene' else args.noise_lr
    if args.strategy == 'mcmc':
        strategy = MCMCStrategy(cap_max=args.cap_max, noise_lr=effective_noise_lr, refine_start_iter=args.refine_start,
                                refine_stop_iter=args.refine_stop, refine_every=args.refine_every, verbose=True)
        state = strategy.initialize_state()
    elif args.strategy == 'spirula-mcmc':
        from gut_spirula_mcmc import SpirulaMcmcStrategy
        strategy = SpirulaMcmcStrategy(
            cap_max=args.cap_max, refine_start_iter=args.refine_start, refine_stop_iter=args.refine_stop,
            refine_every=args.refine_every, score_every=args.spirula_score_every,
            dead_after_steps=2 * len(frames), weight_decay_halflife=len(frames),
            long_axis_opacity_k=(0.50, 0.55, args.refine_stop),
            audit_path=args.output/'refinement.jsonl', verbose=True,
        )
        state = strategy.initialize_state(scene_scale=scene_scale)
        if args.free_space_faint is not None:
            from gut_free_space import FreeSpace
            strategy.faint_free = (FreeSpace(args.free_space_faint), args.free_space_faint_opacity)
    else:
        from gut_densification import GutDefaultStrategy
        strategy_type = GutDefaultStrategy
        extra = {}
        if args.reset_stop is not None or args.detail_radius or args.audit_refinement or args.error_densify or args.random_split or args.lfcf_every or args.split_large or args.prune_screen_px:
            from gut_refinement import AuditedGutStrategy
            strategy_type = AuditedGutStrategy
            extra = dict(reset_stop=args.reset_stop, detail_radius=args.detail_radius,
                         detail_residual=args.detail_residual, error_densify=args.error_densify,
                         error_floor=args.error_floor, error_min=args.error_min,
                         error_highpass=args.error_highpass, error_score=args.error_score, error_select=args.error_select, error_strikes=args.error_strikes, error_noise_k=args.error_noise_k,
                         error_aggregate=args.error_aggregate, error_near=args.error_near, grad_densify=args.grad_densify,
                         random_split=args.random_split, random_split_seed=args.seed,
                         random_split_every=args.random_split_every, random_split_weight=args.random_split_weight,
                         random_split_reset=args.random_split_reset,
                         audit_path=args.output/'refinement.jsonl' if args.audit_refinement or staged_cache else None)
        if args.lfcf_every or args.split_large or args.prune_screen_px:
            from gut_lfcf import LfcfStrategy
            strategy_type = LfcfStrategy
            extra.update(lfcf_every=args.lfcf_every, lfcf_cmax=args.lfcf_cmax, lfcf_cmin=args.lfcf_cmin, lfcf_diffscale=args.lfcf_diffscale,
                         lfcf_tolerance=args.lfcf_tolerance, lfcf_pow=args.lfcf_pow, split_large=args.split_large,
                         prune_screen_px=args.prune_screen_px, lfcf_seed=args.seed)
        if staged_cache:
            strategy_type = gut_staged.StagedGutStrategy
            extra.update(detail_after=detail_after, coverage_voxel=args.densify_coverage_voxel,
                         grad_fraction=args.densify_grad_fraction, coverage_fraction=args.densify_coverage_fraction,
                         audit_steps=args.checkpoint_at)
        strategy = strategy_type(cap_max=args.cap_max, grow_grad2d=args.grow_grad2d, grow_scale3d=args.grow_scale3d,
                                      split_footprint=args.split_footprint,
                                      gradient='world' if args.renderer == '3dgut' else 'means2d', absgs_grad2d=args.absgs_grad2d,
                                      split_mode=args.split_mode, split_offset=args.split_offset, split_opacity=args.split_opacity,
                                      recovery_prune_steps=args.recovery_prune_steps, recovery_prune_frac=args.recovery_prune_frac,
                                      growth_curve=args.growth_curve,
                                      refine_start_iter=args.refine_start, refine_stop_iter=args.refine_stop,
                                      refine_every=args.refine_every, reset_every=args.reset_every,
                                      refine_pause=args.refine_pause_after_reset, grow_limit=args.grow_limit,
                                      grow_fraction=args.grow_fraction,
                                      verbose=True, **extra)
        state = strategy.initialize_state(scene_scale=scene_scale)
        strategy.structure_max_k, strategy.structure_power = args.structure_max_k, args.structure_scale_power
        strategy.structure_normal_single, strategy.structure_opacity = args.structure_normal_single, args.structure_opacity
        if staged_cache:
            strategy.detail_select = args.detail_select
            strategy.sad_split_ratio, strategy.sad_prune_ratio = args.sad_split_ratio, args.sad_prune_ratio
            strategy.sad_prune_opacity = args.sad_prune_opacity
            strategy.sad_coverage = args.sad_coverage
            strategy.sad_per_axis, strategy.sad_split_grad = args.sad_per_axis, args.sad_split_grad
            strategy.sad_clone_size = args.sad_clone_size
            strategy.sad_opacity_prune, strategy.sad_opacity_clamp = args.sad_opacity_prune, args.sad_opacity_clamp
            strategy.sad_screen_px = args.sad_screen_px
            strategy.absgs_every, strategy.absgs_split_grad = args.absgs_every, args.absgs_split_grad
            if args.absgs_every:
                strategy.collect_absgrad = True
        # Read by GutDefaultStrategy._prune_gs: the box also holds at every refinement prune (gut_bounds.py).
        strategy.scene_box = None if args.scene_box is None else (np.array(args.scene_box[:3]), np.array(args.scene_box[3:]))
        strategy.split_size_rule = args.split_size_rule
        # Read by GutDefaultStrategy._prune_gs: Gaussians deeper than --floor-cut under the floor go at every refinement prune.
        strategy.floor_cut = (floor_field, args.floor_cut) if args.floor_cut else None
        fs_zones_gpu = None
        if args.free_space_zones is not None:
            import gut_line_of_sight as _glos
            _all_z = _glos.load_zones(args.free_space_zones, ('glass', 'steel', 'steel elevator door', 'mirror'))
            if _all_z:
                fs_zones_gpu = torch.tensor([[a[0], a[1], b[0], b[1], y0, y1] for a, b, y0, y1 in _all_z],
                                            dtype=torch.float32, device='cuda')
        if args.free_space_faint is not None:
            # trainer-staged-v16/v23: read by GutDefaultStrategy._prune_gs and StagedGutStrategy._grow_gs
            from gut_free_space import FreeSpace
            strategy.faint_free = (FreeSpace(args.free_space_faint), args.free_space_faint_opacity)
            if args.floor_reflect_mode or fs_zones_gpu is not None:
                strategy.faint_free_guard = dict(
                    erode_radius=0,
                    floor_field=(floor_field if args.floor_reflect_mode else None),
                    floor_margin=0.04,
                    zones_gpu=fs_zones_gpu,
                    zone_margin=0.20,
                )
        if args.floor_reflect_mode and floor_field is not None:
            strategy.underfloor_prune = (floor_field, args.underfloor_hard_max_scale, args.underfloor_xz_pad)
        if staged_cache and args.ssim_boost_frac > 0:
            strategy.ssim_boost_start = args.ssim_boost_start
            strategy.ssim_boost_frac = args.ssim_boost_frac
            strategy.ssim_boost_quantile = args.ssim_boost_quantile
            strategy.ssim_boost_min_scale = args.ssim_boost_min_scale
        if args.large_split != 'none':
            strategy.large_rule, strategy.large_fraction = args.large_split, args.large_split_fraction
            strategy.large_threshold = args.large_split_threshold
            strategy.collect_absgrad = args.large_split == 'absgs'
        if args.size_prune_start:
            strategy.world_prune = (args.size_prune_start, args.size_prune_scale*scene_scale)
        effective_noise_lr = 0.
    if args.async_step and hasattr(strategy, 'async_update'):
        strategy.async_update = True
    strategy.check_sanity(params, optim)
    hybrid_stage2 = None
    hybrid_decay_cache = [None, -1, None]
    if args.hybrid_stage2_start > 0:
        from gut_hybrid_mcmc import HybridStage2Mcmc
        if args.hybrid_stage1_cap_max > 0:
            strategy.cap_max = min(args.cap_max, args.hybrid_stage1_cap_max)
        hybrid_stage2 = HybridStage2Mcmc(
            stage2_start=args.hybrid_stage2_start,
            refine_stop_iter=args.refine_stop,
            refine_every=args.hybrid_refine_every,
            score_every=args.hybrid_score_every,
            cap_max=args.cap_max,
            growth_factor=args.hybrid_growth_factor,
            score_power=args.hybrid_score_power,
            dead_opacity=args.hybrid_dead_opacity,
            donor_max_opacity=args.hybrid_donor_max_opacity,
            donor_min_weight=args.hybrid_donor_min_weight,
            solid_opacity_thresh=args.hybrid_solid_opacity,
            voxel_size=args.hybrid_voxel_size,
            min_vox_total=args.hybrid_min_vox_total,
            min_vox_solid=args.hybrid_min_vox_solid,
            min_vox_keep=args.hybrid_min_vox_keep,
            donor_err_quantile=args.hybrid_donor_err_quantile,
            tier3_enable=(not args.no_hybrid_tier3),
            max_reloc_fraction=args.hybrid_max_reloc_frac,
            min_split_opacity=args.hybrid_min_split_opacity,
            min_split_scale=args.hybrid_min_split_scale,
            oversize_fraction=args.hybrid_oversize_frac,
            oversize_scale_thresh=args.hybrid_oversize_scale,
            long_axis_opacity_k=(args.hybrid_opacity_k_start, args.hybrid_opacity_k_end),
            noise_lr_init=args.hybrid_noise_lr_init,
            noise_lr_final=args.hybrid_noise_lr_final,
            redundant_op_decay=args.hybrid_redundant_op_decay,
            min_obs_for_weight=args.hybrid_min_obs_weight,
            weight_warmup_steps=args.hybrid_weight_warmup,
            dead_after_steps=args.hybrid_dead_after_steps,
            shape_limits=(args.max_elongation, args.min_thickness, args.max_size, args.min_width),
            audit_path=(args.output/'refinement.jsonl' if args.audit_refinement or staged_cache else None),
            verbose=True,
        )
        hybrid_stage2.faint_free = getattr(strategy, 'faint_free', None)
        hybrid_stage2.faint_free_guard = getattr(strategy, 'faint_free_guard', None)
        hybrid_stage2.scene_box = getattr(strategy, 'scene_box', None)
        hybrid_stage2.floor_cut = getattr(strategy, 'floor_cut', None)
        hybrid_stage2.underfloor_prune = getattr(strategy, 'underfloor_prune', None)
        hybrid_stage2.world_prune = getattr(strategy, 'world_prune', None)
        hybrid_stage2.underfloor_exempt_field = (floor_field if args.floor_reflect_mode else None)
    appearance = appearance_optim = None
    if appearance_keys and args.appearance != 'none':
        identity34 = torch.zeros(3, 4, device='cuda'); identity34[:, :3] = torch.eye(3, device='cuda')
        if args.appearance_model == 'affine':
            appearance = torch.nn.Parameter(identity34.repeat(len(appearance_keys), 1, 1))
        else:
            appearance = torch.nn.Parameter(torch.ones(len(appearance_keys), 1 if args.appearance_model == 'scalar' else 3, device='cuda'))
        appearance_optim = torch.optim.Adam([appearance], lr=args.appearance_lr, eps=1e-15)
        if saved:
            appearance.data.copy_(saved['appearance'].to('cuda'))
            appearance_optim.load_state_dict(saved['appearance_optimizer'])
    if 'fs_zones_gpu' not in locals(): fs_zones_gpu = None
    spirula_app = None
    if args.spirula_appearance:
        import gut_spirula_appearance
        spirula_app = gut_spirula_appearance.SpirulaAppearance(
            len(frames), max(len(appearance_keys), 1),
            ppisp_lr=args.ppisp_lr, bilagrid_lr=args.bilagrid_lr, tv_weight=args.bilagrid_tv,
            ppisp_warmup=args.ppisp_warmup, bilagrid_warmup=args.bilagrid_warmup,
            ramp_steps=args.ppisp_ramp, bilagrid_id_reg=args.bilagrid_id_reg,
            bilagrid_spatial_mean_reg=args.bilagrid_spatial_mean_reg,
            bilagrid_recenter_every=args.bilagrid_recenter_every,
            exp_clamp=args.ppisp_exp_clamp,
            bg_clamp=args.bilagrid_clamp,
            reg_grp=args.ppisp_reg_grp,
            device='cuda',
        )
        if saved and saved.get('spirula_appearance') is not None:
            spirula_app.load_state_dict_full(saved['spirula_appearance'])
        print(json.dumps(dict(spirula_appearance=True, frames=len(frames), groups=len(appearance_keys),
                              ppisp_lr=args.ppisp_lr, bilagrid_lr=args.bilagrid_lr, tv_weight=args.bilagrid_tv,
                              ppisp_warmup=args.ppisp_warmup, bilagrid_warmup=args.bilagrid_warmup,
                              ppisp_ramp=args.ppisp_ramp, bilagrid_id_reg=args.bilagrid_id_reg,
                              bilagrid_spatial_mean_reg=args.bilagrid_spatial_mean_reg,
                              bilagrid_recenter_every=args.bilagrid_recenter_every)), flush=True)
    environment = environment_optim = None
    if args.background in ('environment', 'gaussian-env'):
        if any(c['model'] != 'pinhole' for c in cameras.values()):
            raise ValueError('--background environment supports PINHOLE cameras only')
        from gut_environment import EnvironmentMap, GaussianEnvironment
        if args.background == 'gaussian-env':
            centres = np.array([_camera_c2w(fr['entry'])[:3, 3] for fr in frames])
            environment = GaussianEnvironment(args.environment_count, args.environment_radius, centres.mean(0)).cuda()
        else:
            environment = EnvironmentMap(args.environment_height).cuda()
        environment_optim = torch.optim.Adam(environment.parameters(), lr=args.environment_lr, eps=1e-15)
        if saved:
            environment.load_state_dict(saved['environment'])
            environment_optim.load_state_dict(saved['environment_optimizer'])

    mirror = mirror_optim = None
    if args.floor_mirror is not None:
        if any(c['model'] != 'pinhole' for c in cameras.values()):
            raise ValueError('--floor-mirror supports PINHOLE cameras only')
        import gut_mirror
        if saved and saved.get('mirror_grid') is not None:
            grid = saved['mirror_grid']
        else:
            cloud_xyz = np.asarray(o3d.io.read_point_cloud(str(args.floor_mirror)).points)
            grid = gut_mirror.floor_grid(cloud_xyz)
            del cloud_xyz
            (args.output/'floor-mirror.json').write_text(json.dumps(grid['report'], indent=2))
            print(json.dumps(dict(floor_mirror=grid['report'])), flush=True)
        if args.scene_box is not None:
            extent = (args.scene_box[0], args.scene_box[2], args.scene_box[3], args.scene_box[5])
        else:
            h = grid['heights']
            extent = (float(grid['origin'][0]), float(grid['origin'][1]),
                      float(grid['origin'][0] + h.shape[0]*grid['cell']), float(grid['origin'][1] + h.shape[1]*grid['cell']))
        mirror = gut_mirror.FloorMirror(grid, extent, cell=args.mirror_cell, band=args.mirror_band,
                                        mirror_scale=args.mirror_scale, blur_px=args.mirror_blur).cuda()
        mirror_optim = torch.optim.Adam(mirror.parameters(), lr=args.mirror_lr, eps=1e-15)
        if saved:
            mirror.load_state_dict(saved['mirror'])
            mirror_optim.load_state_dict(saved['mirror_optimizer'])

    exposure_extra = {}  # final-checkpoint-only params of the pose exposure field

    def composite(r, alpha, f):
        rgb = r[0, ..., :3]
        if environment is None:
            return rgb
        c = f['camera']
        return rgb + (1 - alpha[0]) * environment(f['K'][0], f['view'][0], c['w'], c['h'])

    def reflect(pred, r, alpha, f, degree):
        """--floor-mirror: blend the floor reflection into the composited prediction. Returns (pred, mirror info or
        None, stats)."""
        if mirror is None:
            return pred, None, None
        plane = mirror.local_plane(f['view'][0])
        beta, floor = mirror.beta(f, plane, r[0, ..., 3].detach(), alpha[0, ..., 0].detach())
        share = float(floor.float().mean())
        if share < args.mirror_min_floor:
            return pred, None, dict(floor=share, beta=0.)
        image, minfo, _ = gut_mirror.mirror_pass(mirror, partial(render, renderer=args.renderer, rasterize_mode=args.rasterize_mode), params, f, degree,
                                                 plane, environment)
        return (1 - beta)*pred + beta*image, minfo, dict(floor=share, beta=float(beta.detach()[floor].mean()))

    start, horizon = 0, args.steps
    if saved:
        for k, optimizer in optim.items(): optimizer.load_state_dict(saved['optimizers'][k])
        state = {k: v.to('cuda') if isinstance(v, torch.Tensor) else v for k, v in saved['strategy_state'].items()}
        start = saved['step']; horizon = saved['lr_horizon']
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        rng.bit_generator.state = saved['numpy_rng']
    schedule = training_schedule(rng, len(frames), args.steps, saved['schedule'] if saved else None)
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    provenance = dict(algorithm=algorithm, gsplat=gsplat.__version__, gsplat_file=gsplat.__file__,
                      branch=dict(resume=str(args.resume), changed=sorted(branch_keys)) if branch_keys else None,
                      torch=torch.__version__, cuda=torch.version.cuda, inputs=inputs,
                      trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      renderer=(dict(name='3dgut', with_ut=True, with_eval3d=True, packed=False, global_z_order=True, depth='expected_camera_z')
                                if args.renderer == '3dgut' else
                                dict(name='classic', rasterize_mode=args.rasterize_mode, with_ut=False, with_eval3d=False, packed=False,
                                     absgrad_in_training=bool(args.absgs_grad2d),
                                     depth=('rade_tangent_plane' if args.depth_plane == 'rade' else 'expected_camera_z'))),
                      cameras=sorted({c['model'] for c in cameras.values()}), images=len(frames), split='train',
                      strategy=type(strategy).__name__, completion=bool(completion_cache),
                      completion_weight=args.completion_weight, depth_cache=bool(depth_cache),
                      depth_cache_helper_sha256=hashlib.sha256(Path(__file__).with_name('gut_depth_cache.py').read_bytes()).hexdigest(),
                      densification_gradient=(None if args.strategy != 'default' else 'camera_xy_tangent_from_world_gradient'
                                              if args.renderer == '3dgut' else 'means2d_clone+absgrad_split' if args.absgs_grad2d
                                              else 'means2d'),
                      opacity_reduce=dict(every=args.opacity_reduce_every, cap=.8) if args.opacity_reduce_every else None,
                      improvedgs=dict(split_mode=args.split_mode, split_offset=args.split_offset, split_opacity=args.split_opacity,
                                      recovery_prune_steps=list(args.recovery_prune_steps), recovery_prune_frac=args.recovery_prune_frac,
                                      growth_curve=args.growth_curve, multi_step=[list(m) for m in args.multi_step]),
                      scene_scale=scene_scale, effective_noise_lr=effective_noise_lr, noise_units=args.noise_units,
                      grow_limit=args.grow_limit, grow_fraction=args.grow_fraction,
                      late_prune=dict(schedule=[list(p) for p in args.late_prune], topk=args.late_prune_topk,
                                      stride=args.late_prune_stride,
                                      criterion='kept if among the K strongest contributors of a pixel in a training view') if args.late_prune else None,
                      sh_dropout=dict(probability=args.sh_dropout, schedule=[list(p) for p in args.sh_dropout_schedule],
                                      rule='training renders only; per Gaussian, redrawn every step; bands above the '
                                           'scheduled degree zeroed (DropAnSH-GS arXiv 2602.20933 Eq. 5)') if args.sh_dropout else None)
    if args.anchor_dropout:
        helper = Path(__file__).with_name('gut_anchor_dropout.py')
        provenance['anchor_dropout'] = dict(
            final_rate=args.anchor_dropout, neighbours=args.anchor_dropout_k, start=args.anchor_dropout_start,
            refresh=args.anchor_dropout_refresh, depth_tolerance=gut_anchor_dropout.DEPTH_TOLERANCE,
            rule='training renders only; anchors drawn per step with a rate growing linearly to final_rate, dropped with their '
                 'neighbours (DropAnSH-GS arXiv 2602.20933 Eq. 2-3); cached k-NN; error statistics from a second render of the '
                 'complete model; depth samples whose rendered depth the dropout changed are skipped')
        provenance['anchor_dropout_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_anchor_dropout_snapshot.py').write_text(helper.read_text())
    rade_depth_mod = None
    if args.depth_plane == 'rade':
        import gut_rade_depth as rade_depth_mod
        for fname in ('gut_rade_depth.py', 'gut_rade_depth_kernel.cu'):
            helper = Path(__file__).with_name(fname)
            provenance[fname.replace('.', '_') + '_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
            (args.output/(helper.stem + '_snapshot' + helper.suffix)).write_text(helper.read_text())
        provenance['depth_plane'] = dict(mode=args.depth_plane, beta=args.depth_beta)
    if args.sh_dropout:
        helper = Path(__file__).with_name('gut_sh_dropout.py')
        provenance['sh_dropout_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_sh_dropout_snapshot.py').write_text(helper.read_text())
    if args.late_prune:
        helper = Path(__file__).with_name('gut_contribution.py')
        provenance['contribution_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_contribution_snapshot.py').write_text(helper.read_text())
    if args.strategy == 'default':
        helper = Path(__file__).with_name('gut_densification.py')
        provenance['densification_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_densification_snapshot.py').write_text(helper.read_text())
        if extra or args.prune_inactive:
            helper = Path(__file__).with_name('gut_refinement.py')
            provenance['refinement_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
            (args.output/'gut_refinement_snapshot.py').write_text(helper.read_text())
        if args.lfcf_every or args.split_large or args.prune_screen_px:
            helper = Path(__file__).with_name('gut_lfcf.py')
            provenance['lfcf_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
            (args.output/'gut_lfcf_snapshot.py').write_text(helper.read_text())
        if staged_cache:
            helper = Path(__file__).with_name('gut_staged.py')
            provenance['staged_densification'] = dict(coverage_through_step=detail_after,
                                                      sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
            (args.output/'gut_staged_snapshot.py').write_text(helper.read_text())
    elif args.prune_inactive:
        helper = Path(__file__).with_name('gut_refinement.py')
        provenance['refinement_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_refinement_snapshot.py').write_text(helper.read_text())
    if args.max_elongation or args.min_thickness or args.max_size or args.min_width or args.erank_reg or args.flat_reg or args.surface_thickness:
        helper = Path(__file__).with_name('gut_shape.py')
        provenance['shape_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_shape_snapshot.py').write_text(helper.read_text())
    if args.free_space is not None:
        helper = Path(__file__).with_name('gut_free_space.py')
        provenance['free_space_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        provenance['free_space_grid_sha256'] = hashlib.sha256(args.free_space.read_bytes()).hexdigest()
        (args.output/'gut_free_space_snapshot.py').write_text(helper.read_text())
    if mirror is not None:
        helper = Path(__file__).with_name('gut_mirror.py')
        provenance['mirror_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_mirror_snapshot.py').write_text(helper.read_text())
    if args.lidar_planes_dir is not None:
        helper = Path(__file__).with_name('gut_lidar_plane.py')
        provenance['lidar_plane_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_lidar_plane_snapshot.py').write_text(helper.read_text())
    if hybrid_stage2 is not None:
        helper = Path(__file__).with_name('gut_hybrid_mcmc.py')
        provenance['hybrid_mcmc_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
        (args.output/'gut_hybrid_mcmc_snapshot.py').write_text(helper.read_text())
    gsplat_root = Path(gsplat.__file__).parent
    provenance['gsplat_source_sha256'] = {
        str(p.relative_to(gsplat_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in gsplat_root.rglob('*') if p.is_file() and p.suffix in ('.py', '.cu', '.cuh', '.cpp', '.h')
    }
    (args.output/'provenance.json').write_text(json.dumps(provenance, indent=2))
    (args.output/'trainer_snapshot.py').write_text(Path(__file__).read_text())
    surface_constraint = contribution_constraint = None
    if args.surface_weight or args.normal_weight or args.thickness_weight:
        from gut_surface_loss import SurfaceConstraint
        surface_constraint = SurfaceConstraint(sparse/'points3D.ply')
    if args.contribution_weight:
        from gut_surface_loss import ContributionConstraint
        contribution_constraint = ContributionConstraint()
        if saved and saved.get('contribution_state'):
            contribution_constraint.maximum=saved['contribution_state']['maximum'].to('cuda')
            contribution_constraint.opportunities=saved['contribution_state']['opportunities'].to('cuda')
    if surface_constraint or contribution_constraint:
        helper=Path(__file__).with_name('gut_surface_loss.py')
        (args.output/'gut_surface_loss_snapshot.py').write_text(helper.read_text())
    started = time.time()

    def checkpoint(step):
        dest = args.output/'checkpoints'/f'step-{step:06d}.pt'; dest.parent.mkdir(exist_ok=True)
        torch.save(dict(algorithm=algorithm, config=config, inputs=inputs, step=step,
                        params={k: v.detach().cpu() for k, v in {**params, **exposure_extra}.items()},
                        optimizers={k: v.state_dict() for k, v in optim.items()}, strategy_state=state,
                        contribution_state=dict(maximum=contribution_constraint.maximum.cpu(), opportunities=contribution_constraint.opportunities.cpu()) if contribution_constraint and contribution_constraint.maximum is not None else None,
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                        numpy_rng=rng.bit_generator.state, schedule=schedule, scene_scale=scene_scale,
                        lr_horizon=horizon,
                        appearance=appearance.detach().cpu() if appearance is not None else None,
                        appearance_optimizer=appearance_optim.state_dict() if appearance_optim is not None else None,
                        appearance_keys=appearance_keys,
                        spirula_appearance=spirula_app.state_dict_full() if spirula_app is not None else None,
                        environment=environment.state_dict() if environment is not None else None,
                        environment_optimizer=environment_optim.state_dict() if environment_optim is not None else None,
                        mirror=mirror.state_dict() if mirror is not None else None,
                        mirror_grid=mirror.grid_state() if mirror is not None else None,
                        mirror_optimizer=mirror_optim.state_dict() if mirror_optim is not None else None),
                   dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)

    @torch.no_grad()
    def evaluate(step, indices, save=False):
        rows = []
        indices = np.asarray(list(indices), dtype=np.int64)
        with prefetcher(indices) as reader:
            for position in range(len(indices)):
                f = to_device(reader.get(position)); gt = f['image'].float()/255
                degree = sh_degree_at(step-1, args.sh_degree_interval, args.sh_degree, args.sh_degree_start)
                r, alpha, _ = render(params, f, degree, renderer=args.renderer, rasterize_mode=args.rasterize_mode)
                pred = (reflect(composite(r, alpha, f), r, alpha, f, degree)[0].clamp(0, 1)*255).round()/255
                mse = (pred-gt).square().mean().clamp_min(1e-12)
                row = dict(name=f['name'], PSNR=float(-10*torch.log10(mse)),
                           SSIM=float(ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
                if f['ids'].numel():
                    row['depth_mae_m'] = float((r[0, ..., 3].reshape(-1)[f['ids']]-f['z']).abs().mean())
                if save:
                    dest = args.output/'renders'/Path(f['name']).with_suffix('.png'); dest.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dest), cv2.cvtColor((pred.cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                rows.append(row)
        return rows

    views_per_update = partial(multi_step_views, args.multi_step)
    pending_views = 0
    late_prune_at = dict(args.late_prune)
    sh_generator = None
    if args.sh_dropout:
        # Own generator: the draws do not shift the global random stream shared with the run without dropout.
        sh_generator = torch.Generator(device='cuda'); sh_generator.manual_seed(args.seed*1000003+start)
    anchor_generator = anchor_index = anchor_means = None
    anchor_refreshed, anchor_seconds = -1, 0.
    if args.anchor_dropout:
        anchor_generator = torch.Generator(device='cuda'); anchor_generator.manual_seed(args.seed*1000003+start+7919)

    def pose_frame(index):
        """Camera of a training view without its image (late pruning scores poses only)."""
        c = frames[index]['camera']; w2c = np.linalg.inv(_camera_c2w(frames[index]['entry'])).astype(np.float32)
        return dict(camera=c, view=torch.tensor(w2c, device='cuda')[None], K=torch.tensor(c['K'], device='cuda')[None],
                    distortion=None if c['distortion'] is None else torch.tensor(c['distortion'], device='cuda')[None])

    free_space = None
    if args.free_space is not None:
        # code-v16: Gaussians in LiDAR free space are removed after the refinement of every free_every-th step.
        from gut_free_space import FreeSpace, prune_free_space
        free_space = FreeSpace(args.free_space)
        free_every = args.free_space_every or args.refine_every
        print(json.dumps(dict(event='free_space', grid=str(args.free_space), every=free_every, voxel_m=free_space.voxel,
                              prunable_m3=free_space.manifest['prunable_volume_m3'])), flush=True)

    def free_space_prune(step, final=False):
        record = prune_free_space(params, optim, state, free_space)
        record.update(step=step, final=final)
        with (args.output/'free-space-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
        if final or step % (10*free_every) == 0: print(json.dumps(dict(event='free_space_prune', **record)), flush=True)

    surface_grid = gut_shape.SurfaceGrid(args.surface_thickness, 'cuda') if args.surface_thickness else None
    lidar_plane_grid = lidar_plane_3d = lidar_plane_2d = None
    if args.lidar_planes_dir is not None:
        import gut_lidar_plane
        _lp_cls = gut_lidar_plane.parse_plane_classes(args.lidar_plane_classes)
        _lp_cls_2d = gut_lidar_plane.parse_plane_classes(args.lidar_plane_2d_classes) if args.lidar_plane_2d_classes else _lp_cls
        lidar_plane_grid = gut_lidar_plane.LidarPlaneGrid(args.lidar_planes_dir / 'planes_3d.npz', _lp_cls, device='cuda', allowed_classes_2d=_lp_cls_2d)
        _lp3 = gut_lidar_plane.LidarPlane3DConstraint(
            lidar_plane_grid,
            start=args.lidar_plane_3d_start, ramp=args.lidar_plane_3d_ramp, every=args.lidar_plane_every,
            max_dist=args.lidar_plane_max_dist, lateral=args.lidar_plane_lateral, dist_sigma=args.lidar_plane_dist_sigma,
            w_normal=args.lidar_plane_normal_reg, w_flat=args.lidar_plane_flat_reg, flat_ratio=args.lidar_plane_flat_ratio,
            min_thickness=args.min_thickness or 0.0008,
            w_center=args.lidar_plane_center_reg, center_beta=args.lidar_plane_center_beta,
            center_deadzone=args.lidar_plane_center_deadzone,
            max_scale=args.lidar_plane_max_scale, w_max_scale=args.lidar_plane_max_scale_reg,
            size_gate_min=args.lidar_plane_size_gate_min, size_gate_span=args.lidar_plane_size_gate_span,
            size_gate_min_floor=args.lidar_plane_size_gate_min_floor, size_gate_span_floor=args.lidar_plane_size_gate_span_floor,
            tex_scale=args.lidar_plane_tex_scale,
        )
        if _lp3.enabled:
            lidar_plane_3d = _lp3
        _lp2 = gut_lidar_plane.LidarPlane2DConstraint(
            lidar_plane_grid,
            start=args.lidar_plane_2d_start, ramp=args.lidar_plane_2d_ramp,
            w_depth=args.lidar_plane_depth_weight, depth_beta=args.lidar_plane_depth_beta,
            depth_decay=args.lidar_plane_depth_decay,
            w_nrm2d=args.lidar_plane_nrm2d_weight,
            w_rade=args.lidar_plane_rade_weight, rade_pixels=args.lidar_plane_rade_pixels,
            grad_scale=args.lidar_plane_grad_scale,
            region_kernel=args.lidar_plane_region_kernel, region_gain=args.lidar_plane_region_gain,
            occ_thresh=args.lidar_plane_occ_thresh,
            seed=args.seed, device='cuda',
        )
        if _lp2.enabled or args.floor_reflect_mode:
            lidar_plane_2d = _lp2
        print(json.dumps(dict(
            event='lidar_planes', dir=str(args.lidar_planes_dir), classes=args.lidar_plane_classes,
            planes_total=lidar_plane_grid.num_planes, planes_allowed=lidar_plane_grid.num_allowed_planes,
            voxels_total=lidar_plane_grid.num_voxels_total, voxels_allowed=lidar_plane_grid.num_voxels_allowed,
            mod3d=bool(lidar_plane_3d is not None), mod2d=bool(lidar_plane_2d is not None),
        )), flush=True)
    if args.coverage_relax_surfaces:
        def floor_or_wall(xyz):
            """trainer-staged-v8 --coverage-relax-surfaces: a planar LiDAR voxel nearby whose normal is up (floor) or
            horizontal (wall); ceilings and slanted surfaces keep the occupied-cell rule."""
            normal, found, _ = surface_grid.lookup(xyz.float(), args.surface_thickness_dist)
            return found & ((normal[:, 1] > .95) | (normal[:, 1].abs() < .3))
        strategy.coverage_relax = floor_or_wall
    far_grid = gut_shape.DistanceGrid(args.far_grid, 'cuda') if args.far_grid else None
    thick_cache = [None, -10**9, None, None, None, None]   # means tensor, step, normals, found, plane centroids, reach lookup
    fs_decay_cache = [None, -10**9, None]                  # means tensor, step, bool mask of eroded guarded free-space
    front_loss = behind_loss = None
    reach_added = 0.
    surface_reach = None
    if args.surface_reach:
        tic = time.time()
        surface_reach = gut_shape.SurfaceReach(surface_grid, args.surface_reach, args.surface_reach_lateral, args.surface_reach_cell)
        print(json.dumps(dict(event='surface_reach', max_dist=args.surface_reach, lateral=args.surface_reach_lateral,
                              cell=args.surface_reach_cell, cells=len(surface_reach.field),
                              reachable=float((surface_reach.field >= 0).float().mean()), seconds=round(time.time()-tic, 1))), flush=True)

    def plane_of(means):
        """(normals, centroids, has plane): the 27-voxel lookup, else --surface-reach (trainer-staged-v3)."""
        n_near, found, c_near = surface_grid.lookup(means, args.surface_thickness_dist)
        if surface_reach is None:
            return n_near, c_near, found
        n_far, c_far, matched = surface_reach.lookup(means)
        use = (~found & matched)[:, None]
        return torch.where(use, n_far, n_near), torch.where(use, c_far, c_near), found | matched

    if args.structure_normal_single:
        strategy.structure_plane = plane_of
    if args.large_split_plane_only:
        strategy.plane_lookup = lambda means: plane_of(means)[2]
    if args.large_split_round:
        strategy.round_ratio = args.large_split_round
    if args.large_split_round_inplane or args.large_split_round_revised or args.large_split_round_snap:
        strategy.plane_info = plane_of
        strategy.round_inplane = args.large_split_round_inplane
        strategy.round_revised = args.large_split_round_revised
        strategy.round_snap = args.large_split_round_snap
    if staged_cache:
        # Fixed for the entire run and across resume. Each rendered view supplies
        # comparisons for many Gaussians at once.
        indices = sorted(range(len(frames)), key=lambda i: frames[i]['name'])
        reference_indices = [indices[i] for i in np.linspace(
            0, len(indices) - 1, min(args.densify_reference_views, len(indices)), dtype=int,
        )]

        @torch.no_grad()
        def staged_reference_views(params, step):
            degree = sh_degree_at(step, args.sh_degree_interval, args.sh_degree, args.sh_degree_start)
            for index in reference_indices:
                f = to_device(prepare_frame(index))
                target = f['image'].float() / 255
                rendered, alpha, _ = render(params, f, degree, renderer=args.renderer, rasterize_mode=args.rasterize_mode)
                pred = composite(rendered, alpha, f)
                if appearance is not None:
                    colour = appearance[f['appearance_group']]
                    pred = pred @ colour[:, :3].T + colour[:, 3] if args.appearance_model == 'affine' else pred * colour
                yield gut_staged.reference_view(f, pred, target, alpha[0, ..., 0], rendered[0, ..., 3], args.error_highpass)

        strategy.reference_renderer = staged_reference_views
        strategy.free_space = free_space
    use_fused_geo = bool(args.fused_geo_regs and args.erank_mode == 'ratio' and surface_grid is not None)
    if args.fused_geo_regs and not use_fused_geo:
        raise ValueError('--fused-geo-regs requires --erank-mode ratio and --surface-thickness')
    if use_fused_geo:
        import gut_shape_fused
    if args.zorder_every > 0:
        import gut_zorder
        if start == 0:
            gut_zorder.reorder_gaussians(params, optim, state)
            thick_cache[0] = None
            if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()
            anchor_means = None
    def update_lrs(completed):
        _t = min(1.0, float(completed) / float(max(horizon, 1)))
        optim['means'].param_groups[0]['lr'] = means_learning_rate(rates['means'], completed, horizon)
        if args.non_means_lr_decay != 1.0:
            _nm_mult = args.non_means_lr_decay ** _t
            for _k in ('scales', 'quats', 'opacities', 'sh0', 'shN'):
                if _k in optim:
                    optim[_k].param_groups[0]['lr'] = rates[_k] * _nm_mult
        elif args.reset_guard_steps > 0 and 'opacities' in optim:
            optim['opacities'].param_groups[0]['lr'] = rates['opacities']
        if args.scales_lr_final is not None and 'scales' in optim:
            optim['scales'].param_groups[0]['lr'] = rates['scales'] * ((float(args.scales_lr_final) / max(rates['scales'], 1e-12)) ** _t)
        if args.quats_lr_final is not None and 'quats' in optim:
            optim['quats'].param_groups[0]['lr'] = rates['quats'] * ((float(args.quats_lr_final) / max(rates['quats'], 1e-12)) ** _t)

    _tail_ema_start = (int(0.85 * args.steps) if args.tail_ema_start is None else int(args.tail_ema_start))
    _tail_ema_updates = 0

    @torch.no_grad()
    def update_tail_ema(completed):
        nonlocal _tail_ema_updates
        if args.tail_ema_decay <= 0.0 or completed < _tail_ema_start:
            return
        n_cur = int(params['scales'].shape[0])
        es = state.get('tail_ema_scales')
        eo = state.get('tail_ema_opacities')
        if es is None or eo is None or es.shape[0] != n_cur or eo.shape[0] != n_cur:
            state['tail_ema_scales'] = params['scales'].detach().clone()
            state['tail_ema_opacities'] = params['opacities'].detach().clone()
        else:
            _a = 1.0 - float(args.tail_ema_decay)
            es.lerp_(params['scales'].detach(), _a)
            eo.lerp_(params['opacities'].detach(), _a)
        _tail_ema_updates += 1

    def res_downscale_at(vstep):
        for _d, _u in zip(args.res_downscales, args.res_downscale_until_views):
            if vstep < _u:
                return int(_d)
        return 1

    def batch_size_at(vstep):
        if args.batch_schedule:
            for _i, _u in enumerate(args.batch_schedule_until_views):
                if vstep < _u:
                    return int(args.batch_schedule[_i])
            if len(args.batch_schedule_until_views) == len(args.batch_schedule) - 1:
                return int(args.batch_schedule[-1])
        return int(args.batch_views)

    def _next_batch_size(vstep):
        c_tgt = batch_size_at(vstep)
        end_lim = args.steps
        if args.stop_after and args.stop_after > vstep:
            end_lim = min(end_lim, args.stop_after)
        for _u in args.res_downscale_until_views:
            if _u > vstep:
                end_lim = min(end_lim, _u)
        for _u in args.batch_schedule_until_views:
            if _u > vstep:
                end_lim = min(end_lim, _u)
        for _b in (args.refine_stop, args.hybrid_stage2_start):
            if _b > vstep:
                end_lim = min(end_lim, _b)
        for _ck in args.checkpoint_at:
            if _ck > vstep:
                end_lim = min(end_lim, _ck)
        if args.checkpoint_every:
            _next_ck = ((vstep // args.checkpoint_every) + 1) * args.checkpoint_every
            if _next_ck > vstep:
                end_lim = min(end_lim, _next_ck)
        if args.eval_every:
            _next_ev = ((vstep // args.eval_every) + 1) * args.eval_every
            if _next_ev > vstep:
                end_lim = min(end_lim, _next_ev)
        # Start-of-step events must start cleanly on a batch boundary
        if args.size_prune_every and vstep >= args.refine_stop:
            _next_sp = ((vstep // args.size_prune_every) + 1) * args.size_prune_every
            if _next_sp > vstep and _next_sp > args.refine_stop:
                end_lim = min(end_lim, _next_sp)
        for _s_ev in (*args.behind_prune, *late_prune_at.keys()):
            if _s_ev > vstep:
                end_lim = min(end_lim, _s_ev)
        c_max = max(1, min(c_tgt, end_lim - vstep))
        # End-of-step densification / reset / Stage-2 MCMC triggers must land exactly on last_step
        _in_s2 = bool(hybrid_stage2 is not None and hybrid_stage2.is_active(vstep))
        _in_s1 = bool(vstep < args.refine_stop and (hybrid_stage2 is None or vstep < args.hybrid_stage2_start))
        for offset in range(c_max):
            s_cur = vstep + offset
            if _in_s1 and s_cur > args.refine_start and (
                (s_cur % args.refine_every == 0)
                or (s_cur % args.reset_every == 0)
                or (args.absgs_every and s_cur % args.absgs_every == 0)
                or (args.refine_pause_after_reset and (s_cur % args.reset_every == args.refine_pause_after_reset))
            ):
                return offset + 1
            if _in_s1 and args.recovery_prune_steps and s_cur in args.recovery_prune_steps:
                return offset + 1
            if _in_s2 and hybrid_stage2.is_refine_step(s_cur):
                return offset + 1
        return c_max

    def _remap_sparse_ids(ids_np, w0, d, w_s, z_np=None):
        if d <= 1 or len(ids_np) == 0:
            return (ids_np, z_np) if z_np is not None else ids_np
        rem = ((ids_np // w0) // d) * w_s + ((ids_np % w0) // d)
        uniq, first_idx = np.unique(rem, return_index=True)
        if z_np is not None:
            return uniq, z_np[first_idx]
        return uniq

    def _scaled_camera(cam, d):
        if d <= 1:
            return cam
        K_s = cam['K'].copy()
        K_s[0] /= float(d)
        K_s[1] /= float(d)
        return dict(id=cam['id'], w=cam['w'] // d, h=cam['h'] // d, K=K_s, model=cam['model'], distortion=cam['distortion'])

    batch_vis = None
    with (args.output/'training.jsonl').open('w') as log, prefetcher(schedule, start) as reader:
        if args.batched_views:
            step = start
            _batch_idx = 0
            while step < args.steps:
                if args.size_prune_every and step > args.refine_stop and step % args.size_prune_every == 0:
                    from gut_bounds import maintenance_prune
                    record = maintenance_prune(
                        params, optim, state, args.size_prune_scale * scene_scale,
                        None if args.scene_box is None else (np.array(args.scene_box[:3]), np.array(args.scene_box[3:])),
                        ((floor_field.below(params['means'], args.floor_cut, extrap=True) if args.floor_cut else torch.zeros(len(params['means']), dtype=torch.bool, device='cuda')) | ((floor_field.depth_below_extrap(params['means']) > 0.04) & ((params['scales'].detach().exp().amax(-1) > args.underfloor_hard_max_scale) | (~floor_field.in_corridor_xz(params['means'], pad_m=args.underfloor_xz_pad))) if (args.floor_reflect_mode and floor_field is not None) else False)) if (args.floor_cut or (args.floor_reflect_mode and floor_field is not None)) else None,
                    )
                    record['step'] = step
                    with (args.output/'maintenance-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                    if record['removed']: print(json.dumps(record), flush=True)
                if step in args.behind_prune:
                    from gut_contribution import behind_prune
                    with torch.no_grad():
                        normals, centroids, has = plane_of(params['means'].detach())
                        d_pl = ((params['means'].detach() - centroids) * normals).sum(1)
                        sigma = gut_shape.sigma_along(params['scales'].detach(), params['quats'].detach(), normals)
                        candidates = has & (d_pl < -args.behind_prune_depth) & (-d_pl > 3 * sigma)
                    record = behind_prune(params, optim, state, (pose_frame(i) for i in range(0, len(frames), args.behind_prune_stride)),
                                          partial(renderer_options, renderer=args.renderer, rasterize_mode=args.rasterize_mode), candidates, args.behind_prune_keep, args.late_prune_topk)
                    record['step'] = step
                    with (args.output/'behind-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                    print(json.dumps(record), flush=True)
                if step in late_prune_at:
                    from gut_contribution import late_prune
                    if not (args.checkpoint_every and step % args.checkpoint_every == 0) and step not in args.checkpoint_at and step != start:
                        checkpoint(step)
                    record = late_prune(params, optim, state, (pose_frame(i) for i in range(0, len(frames), args.late_prune_stride)),
                                        partial(renderer_options, renderer=args.renderer, rasterize_mode=args.rasterize_mode), late_prune_at[step], args.late_prune_topk)
                    record['step'] = step
                    with (args.output/'late-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                    print(json.dumps(record), flush=True)

                C = _next_batch_size(step)
                last_step = step + C - 1
                batch_end = step + C
                d_res = res_downscale_at(step)
                in_stage2 = bool(hybrid_stage2 is not None and hybrid_stage2.is_active(step))
                in_stage1_densify = bool(step < args.refine_stop and (hybrid_stage2 is None or step < args.hybrid_stage2_start))
                _log_step = (step == start) or ((last_step // 10) != ((step - 1) // 10)) or (batch_end == args.steps) or (args.stop_after and batch_end == args.stop_after)
                _bt0 = time.perf_counter()

                # Gather C CPU frames (zero-overhead from preloaded RAM or prefetcher)
                cpu_frames = [reader.get(step + ci) for ci in range(C)]
                c0 = cpu_frames[0]['camera']
                W0, H0 = int(c0['w']), int(c0['h'])
                W_s, H_s = W0 // d_res, H0 // d_res
                scaled_cams = [_scaled_camera(fr['camera'], d_res) for fr in cpu_frames]
                Ks_cpu = [sc['K'] for sc in scaled_cams]

                # Determine active sub-batches for heavy 2D aux losses
                in_reset_recovery = False
                if args.reset_guard_steps > 0 and args.reset_every > 0 and args.reset_every < args.refine_stop:
                    if last_step > args.reset_every:
                        _k_last = min((last_step - 1) // args.reset_every, (args.refine_stop - 1) // args.reset_every)
                        if _k_last >= 1 and (last_step - _k_last * args.reset_every) <= args.reset_guard_steps:
                            in_reset_recovery = True

                _los_now = args.los_weight if (los_cache and step >= args.los_start and (args.los_from_res == 0 or d_res <= args.los_from_res)) else 0.0
                if _los_now > 0.0:
                    _k_los = C if args.los_subbatch <= 0 else min(C, int(args.los_subbatch))
                    _los_idx = [(_batch_idx * _k_los + j) % C for j in range(_k_los)]
                else:
                    _los_idx = []

                _lp2d_active = bool(lidar_plane_2d is not None and 'lidar_plane_id' in cpu_frames[0] and H_s >= int(cpu_frames[0]['lidar_plane_id'].shape[0]))
                if _lp2d_active:
                    _k_lp = C if args.lp2d_subbatch <= 0 else min(C, int(args.lp2d_subbatch))
                    _lp_idx = [(_batch_idx * _k_lp + j) % C for j in range(_k_lp)]
                else:
                    _lp_idx = []

                # Coverage check (staged_cache)
                _cov_ci = -1
                if staged_cache and in_stage1_densify and (args.densify_coverage_fraction > 0 or not strategy.is_detail(step)):
                    for _ci in range(C):
                        if (step + _ci) % strategy.coverage_every == 0:
                            _cov_ci = _ci
                            break

                # Single double-buffered pinned DMA upload for the whole batch!
                _slot_idx = _pinned_slot & 1
                _pinned_slot += 1
                _slot_events[_slot_idx].synchronize()
                _img_key = 'image' if d_res == 1 else f'image_d{d_res}'
                imgs_u8 = _pin_upload_stack(_img_key, [fr[_img_key] for fr in cpu_frames], _slot_idx)
                views_c = _pin_upload_stack('views', [fr['view'] for fr in cpu_frames], _slot_idx)
                Ks_c = _pin_upload_stack(f'Ks_d{d_res}', Ks_cpu, _slot_idx)

                masks_c = None
                _mask_key = 'mask' if d_res == 1 else f'mask_d{d_res}'
                if any(fr.get(_mask_key) is not None for fr in cpu_frames):
                    _m_list = [fr[_mask_key] if fr.get(_mask_key) is not None else np.zeros((H_s, W_s), dtype=bool) for fr in cpu_frames]
                    masks_c = _pin_upload_stack(_mask_key, _m_list, _slot_idx)

                # Sparse depth IDs/z concatenated for 1 DMA upload (deduplicated when d_res > 1)
                _d_pairs = [_remap_sparse_ids(fr['ids'], W0, d_res, W_s, fr['z']) for fr in cpu_frames]
                _d_lens = [len(x[0]) for x in _d_pairs]
                if sum(_d_lens) > 0:
                    _d_ids_np = np.concatenate([x[0] for x in _d_pairs if len(x[0])])
                    _d_z_np = np.concatenate([x[1] for x in _d_pairs if len(x[0])])
                    d_ids_all = _pin_upload_1d('b_ids', _d_ids_np, _slot_idx)
                    d_z_all = _pin_upload_1d('b_z', _d_z_np, _slot_idx)
                else:
                    d_ids_all = torch.empty(0, dtype=torch.int64, device='cuda')
                    d_z_all = torch.empty(0, dtype=torch.float32, device='cuda')

                if completion_cache:
                    _c_pairs = [_remap_sparse_ids(fr['completion_ids'], W0, d_res, W_s, fr['completion_z']) for fr in cpu_frames]
                    _c_lens = [len(x[0]) for x in _c_pairs]
                else:
                    _c_pairs = []
                    _c_lens = [0] * C
                if completion_cache and sum(_c_lens) > 0:
                    _c_ids_np = np.concatenate([x[0] for x in _c_pairs if len(x[0])])
                    _c_z_np = np.concatenate([x[1] for x in _c_pairs if len(x[0])])
                    c_ids_all = _pin_upload_1d('b_cids', _c_ids_np, _slot_idx)
                    c_z_all = _pin_upload_1d('b_cz', _c_z_np, _slot_idx)
                else:
                    c_ids_all = torch.empty(0, dtype=torch.int64, device='cuda')
                    c_z_all = torch.empty(0, dtype=torch.float32, device='cuda')

                if alpha_cache:
                    _sa_list = [_remap_sparse_ids(fr['surface_ids'], W0, d_res, W_s) for fr in cpu_frames]
                    _sa_lens = [len(x) for x in _sa_list]
                else:
                    _sa_list = []
                    _sa_lens = [0] * C
                if alpha_cache and sum(_sa_lens) > 0:
                    _sa_ids_np = np.concatenate([x for x in _sa_list if len(x)])
                    sa_ids_all = _pin_upload_1d('b_sids', _sa_ids_np, _slot_idx)
                else:
                    sa_ids_all = torch.empty(0, dtype=torch.int64, device='cuda')

                los_pix_all = None
                if args.lidar_hole_alpha_weight > 0 and 'los_pixels' in cpu_frames[0] and not in_reset_recovery:
                    los_pix_all = _pin_upload_stack('los_pixels_all', [fr['los_pixels'] for fr in cpu_frames], _slot_idx)

                los_fars_k = los_pix_k = los_Ks_k = None
                if _los_idx:
                    los_fars_k = _pin_upload_stack('los_far_k', [cpu_frames[ci]['los_far'] for ci in _los_idx], _slot_idx)
                    los_Ks_k = _pin_upload_stack('los_K_k', [cpu_frames[ci]['los_K'] for ci in _los_idx], _slot_idx)
                    if los_pix_all is not None:
                        los_pix_k = los_pix_all[_los_idx]
                    else:
                        los_pix_k = _pin_upload_stack('los_pix_k', [cpu_frames[ci]['los_pixels'] for ci in _los_idx], _slot_idx)

                lp_ids_k = None
                if _lp_idx:
                    lp_ids_k = _pin_upload_stack('lp_id_k', [cpu_frames[ci]['lidar_plane_id'] for ci in _lp_idx], _slot_idx)

                pearson_d_c = pearson_v_c = None
                if args.depth_pearson_weight > 0 and 'pearson_depth' in cpu_frames[0] and not in_reset_recovery:
                    pearson_d_c = _pin_upload_stack('pearson_d', [fr['pearson_depth'] for fr in cpu_frames], _slot_idx)
                    pearson_v_c = _pin_upload_stack('pearson_v', [fr['pearson_valid'] for fr in cpu_frames], _slot_idx)

                cov_ids_g = cov_z_g = None
                if _cov_ci >= 0:
                    _cid_np, _cz_np = _remap_sparse_ids(cpu_frames[_cov_ci]['densify_ids'], W0, d_res, W_s, cpu_frames[_cov_ci]['densify_z'])
                    cov_ids_g = _pin_upload_1d('b_cov_ids', _cid_np, _slot_idx)
                    cov_z_g = _pin_upload_1d('b_cov_z', _cz_np, _slot_idx)

                _slot_events[_slot_idx].record()

                gt_bhwc = imgs_u8.float() * (1.0 / 255.0)

                # Shared Gaussian parameter activations ONCE per batch
                quats_n = F.normalize(params['quats'], dim=-1)
                scales_e = params['scales'].exp()
                opacities_s = params['opacities'].sigmoid()
                colors_sh = torch.cat([params['sh0'], params['shN']], dim=1)

                degree = sh_degree_at(step, args.sh_degree_interval, args.sh_degree, args.sh_degree_start)
                train_rm = 'RGB' if (rade_depth_mod is not None and not (args.depth_pearson_weight > 0) and lidar_plane_2d is None and not args.floor_reflect_mode and args.lidar_plane_tex_scale <= 0) else 'RGB+ED'
                use_absgrad = bool(args.absgs_grad2d or args.large_split == 'absgs' or args.absgs_every) and in_stage1_densify
                r, alpha, info = gsplat.rasterization(
                    params['means'], quats_n, scales_e, opacities_s, colors_sh,
                    views_c, Ks_c, W_s, H_s,
                    sh_degree=degree, packed=False, camera_model='pinhole',
                    render_mode=train_rm, near_plane=.1, far_plane=80,
                    rasterize_mode=args.rasterize_mode, absgrad=use_absgrad,
                )

                if environment is None:
                    pred_bhwc = r[..., :3]
                else:
                    pred_bhwc = torch.stack([r[ci, ..., :3] + (1.0 - alpha[ci]) * environment(Ks_c[ci], views_c[ci], W_s, H_s) for ci in range(C)], dim=0)

                pred_fit = pred_bhwc
                if spirula_app is not None:
                    pred_fit = spirula_app.forward_batch(
                        pred_bhwc,
                        [fr['frame_index'] for fr in cpu_frames],
                        [fr['appearance_group'] for fr in cpu_frames],
                        step=step,
                    )
                if masks_c is not None:
                    pred_fit = torch.where(masks_c[..., None], gt_bhwc, pred_fit)

                _use_blur_ssim = bool(args.ssim_blur_tolerant and (args.blur_ssim_from_res == 0 or d_res <= args.blur_ssim_from_res))
                _pf_bchw = pred_fit.permute(0, 3, 1, 2)
                _gt_bchw = gt_bhwc.permute(0, 3, 1, 2)
                _ssim_val = (gut_spirula_losses.ssim_blur_tolerant(_pf_bchw, _gt_bchw, args.ssim_blur_sigma, args.ssim_blur_temp)
                             if _use_blur_ssim else ssim(_pf_bchw, _gt_bchw))
                rgb_loss = (1.0 - args.ssim_weight) * (pred_fit - gt_bhwc).abs().mean() + args.ssim_weight * (1.0 - _ssim_val)
                if args.early_l2_weight > 0.0 and args.early_l2_until_views > 0 and step < args.early_l2_until_views:
                    _l2_w = args.early_l2_weight * max(0.0, 1.0 - float(step) / float(args.early_l2_until_views))
                    rgb_loss = rgb_loss + _l2_w * (pred_fit - gt_bhwc).square().mean()

                # Depth & completion losses (exact batch mean of per-view losses)
                _cam_starts = None
                _d_off = 0
                _c_off = 0
                depth_loss = r.new_zeros(())
                completion_loss = r.new_zeros(())
                completion_count = 0
                depth_valid_total = 0
                if rade_depth_mod is not None:
                    if C > 1:
                        _cam_starts = info['isect_offsets'][:, 0, 0].tolist()
                    for ci in range(C):
                        n_d = _d_lens[ci] if args.depth_weight else 0
                        n_c = _c_lens[ci] if completion_cache else 0
                        d_sl_ids = d_ids_all[_d_off:_d_off + _d_lens[ci]]
                        d_sl_z = d_z_all[_d_off:_d_off + _d_lens[ci]]
                        _d_off += _d_lens[ci]
                        c_sl_ids = c_ids_all[_c_off:_c_off + _c_lens[ci]]
                        c_sl_z = c_z_all[_c_off:_c_off + _c_lens[ci]]
                        _c_off += _c_lens[ci]
                        if n_d + n_c > 0:
                            all_ids = torch.cat([d_sl_ids, c_sl_ids]) if (n_d and n_c) else (d_sl_ids if n_d else c_sl_ids)
                            rade_z, rade_a = rade_depth_mod.render_sparse_plane_depth(
                                params['means'], quats_n, scales_e, opacities_s, info,
                                dict(camera=scaled_cams[ci], K=Ks_c[ci:ci+1], view=views_c[ci:ci+1]),
                                all_ids, cam_idx=ci, cam_starts=_cam_starts, K_override=Ks_cpu[ci], view_override=views_c[ci],
                            )
                            if n_d:
                                z_d = rade_z[:n_d]
                                v_d = (rade_a[:n_d].detach() > .5) & (z_d.detach() > .1)
                                _sz = torch.where(v_d, z_d, z_d.new_ones(()))
                                _sfz = torch.where(v_d, d_sl_z, d_sl_z.new_ones(()))
                                _de = F.smooth_l1_loss(_sz.log(), _sfz.log(), beta=args.depth_beta, reduction='none')
                                _vm = v_d.to(_de.dtype)
                                depth_loss = depth_loss + (_de * _vm).sum() / _vm.sum().clamp_min(1.0)
                                if _log_step: depth_valid_total += int(v_d.sum())
                            if n_c:
                                cz, ca = rade_z[n_d:], rade_a[n_d:]
                                cv_m = (ca.detach() > .5) & (cz.detach() > .1)
                                _scz = torch.where(cv_m, cz, cz.new_ones(()))
                                _sct = torch.where(cv_m, c_sl_z, c_sl_z.new_ones(()))
                                _ce = F.smooth_l1_loss(_scz.log(), _sct.log(), beta=args.depth_beta, reduction='none')
                                _cvm = cv_m.to(_ce.dtype)
                                _cc = _cvm.sum()
                                completion_loss = completion_loss + (_ce * _cvm).sum() / _cc.clamp_min(1.0)
                                if _log_step: completion_count += int(_cc)
                else:
                    for ci in range(C):
                        n_d = _d_lens[ci]
                        d_sl_ids = d_ids_all[_d_off:_d_off + n_d]
                        d_sl_z = d_z_all[_d_off:_d_off + n_d]
                        _d_off += n_d
                        if args.depth_weight and n_d > 0:
                            z_d = r[ci, ..., 3].reshape(-1)[d_sl_ids]
                            v_d = (alpha[ci, ..., 0].reshape(-1)[d_sl_ids].detach() > .5) & (z_d.detach() > .1)
                            _sz = torch.where(v_d, z_d, z_d.new_ones(()))
                            _sfz = torch.where(v_d, d_sl_z, d_sl_z.new_ones(()))
                            _de = F.smooth_l1_loss(_sz.log(), _sfz.log(), beta=args.depth_beta, reduction='none')
                            _vm = v_d.to(_de.dtype)
                            depth_loss = depth_loss + (_de * _vm).sum() / _vm.sum().clamp_min(1.0)
                            if _log_step: depth_valid_total += int(v_d.sum())
                        n_c = _c_lens[ci]
                        c_sl_ids = c_ids_all[_c_off:_c_off + n_c]
                        c_sl_z = c_z_all[_c_off:_c_off + n_c]
                        _c_off += n_c
                        if completion_cache and n_c > 0:
                            _cl, _cc = sparse_log_z_loss(r[ci, ..., 3], alpha[ci, ..., 0], c_sl_ids, c_sl_z, return_count=_log_step, beta=args.depth_beta)
                            completion_loss = completion_loss + _cl
                            completion_count += _cc
                if C > 1:
                    depth_loss = depth_loss * (1.0 / float(C))
                    completion_loss = completion_loss * (1.0 / float(C))

                # Visibility masks (sync-free)
                _vis_per_view = (info['radii'] > 0).all(dim=-1)  # [C, N]
                _vis_batch = _vis_per_view.any(dim=0)            # [N]
                _vis_0 = _vis_per_view[0]

                # Parameter regularizers (computed ONCE per batch with _vis_batch)
                _opa_reg_w = opacity_reg_weight(args.opacity_reg, step, args.opacity_reg_start)
                regularizer = r.new_zeros(())
                if _opa_reg_w:
                    regularizer = regularizer + _opa_reg_w * params['opacities'].sigmoid().mean()
                if args.scale_reg:
                    regularizer = regularizer + args.scale_reg * params['scales'].exp().mean()
                erank_loss = r.new_zeros(())
                thick_loss = r.new_zeros(())
                behind_loss = r.new_zeros(())
                front_loss = r.new_zeros(())
                reach_added = 0.0
                if use_fused_geo:
                    if (thick_cache[0] is not params['means'] or step - thick_cache[1] >= args.surface_thickness_every):
                        normals, found, centroids = surface_grid.lookup(params['means'].detach(), args.surface_thickness_dist)
                        far_sr = surface_reach.lookup(params['means'].detach()) if surface_reach is not None else None
                        thick_cache[:] = [params['means'], step, normals, found, centroids, far_sr]
                else:
                    if args.erank_reg and step >= args.erank_start:
                        erank_loss = (gut_shape.erank_penalty(params['scales'], _vis_batch, args.erank_eps)
                                      if args.erank_mode == 'erank' else
                                      gut_shape.ratio_penalty(params['scales'], _vis_batch, args.erank_ratio))
                        regularizer = regularizer + args.erank_reg * erank_loss
                    if surface_grid is not None:
                        if (thick_cache[0] is not params['means'] or step - thick_cache[1] >= args.surface_thickness_every):
                            normals, found, centroids = surface_grid.lookup(params['means'].detach(), args.surface_thickness_dist)
                            far_sr = surface_reach.lookup(params['means'].detach()) if surface_reach is not None else None
                            thick_cache[:] = [params['means'], step, normals, found, centroids, far_sr]
                        plane_normals, plane_centroids, plane_mask = thick_cache[2], thick_cache[4], thick_cache[3]
                        if surface_reach is not None:
                            plane_normals, plane_centroids, plane_mask, added = gut_shape.reach_planes(
                                params['means'].detach(), params['scales'].detach(), params['quats'].detach(),
                                (thick_cache[2], thick_cache[3], thick_cache[4]), thick_cache[5])
                            reach_added = added
                        thick_loss = gut_shape.normal_thickness_penalty(params['scales'], params['quats'], plane_normals, plane_mask,
                                                                        _vis_batch, args.surface_thickness_max)
                        regularizer = regularizer + args.surface_thickness_reg * thick_loss
                        if args.surface_behind_reg:
                            behind_loss = gut_shape.behind_penalty(params['means'], params['scales'], params['quats'], plane_centroids, plane_normals,
                                                                   plane_mask, _vis_batch, args.surface_behind_max)
                            regularizer = regularizer + args.surface_behind_reg * behind_loss
                        if args.surface_front_reg:
                            front_loss = gut_shape.front_penalty(params['means'], thick_cache[4], thick_cache[2], thick_cache[3],
                                                                 _vis_batch, args.surface_front_max)
                            regularizer = regularizer + args.surface_front_reg * front_loss
                far_loss = r.new_zeros(())
                if far_grid is not None:
                    far_loss = gut_shape.far_opacity_penalty(params['opacities'], far_grid.lookup(params['means'].detach()),
                                                             _vis_batch, args.far_start, args.far_ramp)
                    regularizer = regularizer + args.far_opacity_reg * far_loss
                deep_loss = r.new_zeros(())
                if args.floor_deep_opacity_reg:
                    deep_loss = gut_floor_cut.deep_opacity_penalty(
                        params['opacities'],
                        floor_field.depth_below_extrap(params['means']) if args.floor_reflect_mode else floor_field.depth_below(params['means']),
                        _vis_batch, args.floor_deep_depth, args.floor_deep_ramp,
                    )
                    regularizer = regularizer + args.floor_deep_opacity_reg * deep_loss
                elong_loss = r.new_zeros(())
                if args.elong_opacity_reg:
                    elong_loss = gut_shape.elongation_opacity_penalty(params['scales'], params['opacities'], _vis_batch, args.elong_opacity_ratio)
                    regularizer = regularizer + args.elong_opacity_reg * elong_loss
                flat_loss = r.new_zeros(())
                if args.flat_reg and step >= args.erank_start:
                    flat_loss = gut_shape.flat_penalty(params['scales'], _vis_batch, args.flat_ratio)
                    regularizer = regularizer + args.flat_reg * flat_loss

                _step_mid = step + 0.5 * (C - 1)
                _ramp_500 = min(1.0, (_step_mid + 1.0) / 500.0)
                depth_now = args.depth_weight if args.depth_weight_final is None else \
                    args.depth_weight + (args.depth_weight_final - args.depth_weight) * _step_mid / max(1, args.steps - 1)
                data_loss = rgb_loss + depth_now * _ramp_500 * depth_loss

                pearson_loss = r.new_zeros(())
                if pearson_d_c is not None:
                    for ci in range(C):
                        _pl, _ = gut_spirula_losses.dense_log_pearson_depth_loss(r[ci, ..., 3], pearson_d_c[ci], pearson_v_c[ci])
                        pearson_loss = pearson_loss + _pl
                    if C > 1:
                        pearson_loss = pearson_loss * (1.0 / float(C))
                    data_loss = data_loss + args.depth_pearson_weight * _ramp_500 * pearson_loss

                hole_alpha_loss = r.new_zeros(())
                if los_pix_all is not None:
                    hole_alpha_loss = gut_spirula_losses.lidar_hole_alpha_loss(alpha[..., 0], los_pix_all, args.lidar_hole_alpha_thresh)
                    data_loss = data_loss + args.lidar_hole_alpha_weight * _ramp_500 * hole_alpha_loss

                loss = data_loss
                if completion_cache:
                    loss = loss + args.completion_weight * _ramp_500 * completion_loss

                # Sub-batched 2D LiDAR plane loss (auto-skipped at 4x where H_s < plane_id_half)
                lp2d_stats = {}
                _lp2d_g_regions = []
                if _lp_idx:
                    if args.lidar_plane_rade_weight > 0 and _cam_starts is None and C > 1:
                        _cam_starts = info['isect_offsets'][:, 0, 0].tolist()
                    _lp_total = r.new_zeros(())
                    for j, ci in enumerate(_lp_idx):
                        lidar_plane_2d.last_g_region = None
                        _lp_rade_ctx = None
                        if args.lidar_plane_rade_weight > 0:
                            _lp_rade_ctx = dict(
                                means=params['means'], quats=quats_n, scales=scales_e, opacities=opacities_s,
                                info=info, frame=dict(camera=scaled_cams[ci], K=Ks_c[ci:ci+1], view=views_c[ci:ci+1]),
                                cam_idx=ci, cam_starts=_cam_starts,
                            )
                        _lp_i, _st_i = lidar_plane_2d.compute(
                            r[ci, ..., 3], alpha[ci, ..., 0], gt_bhwc[ci], lp_ids_k[j],
                            Ks_c[ci], views_c[ci], scaled_cams[ci]['id'], last_step, args.steps,
                            in_reset_recovery=in_reset_recovery, rade_ctx=_lp_rade_ctx, K_cpu=Ks_cpu[ci],
                            record_stats=(_log_step and j == 0),
                        )
                        _lp_total = _lp_total + _lp_i
                        if j == 0 and _st_i:
                            lp2d_stats = _st_i
                        if lidar_plane_2d.last_g_region is not None:
                            _lp2d_g_regions.append((ci, lidar_plane_2d.last_g_region))
                    loss = loss + _lp_total * (1.0 / float(len(_lp_idx)))

                surface_alpha_loss = r.new_zeros(())
                surface_alpha_now = args.surface_alpha_weight if alpha_cache and step >= surface_alpha_start else 0.0
                if surface_alpha_now and sum(_sa_lens) > 0:
                    _sa_off = 0
                    _sa_cnt = 0
                    for ci in range(C):
                        n_sa = _sa_lens[ci]
                        if n_sa > 0:
                            surface_alpha_loss = surface_alpha_loss + (1.0 - alpha[ci, ..., 0].reshape(-1)[sa_ids_all[_sa_off:_sa_off + n_sa]]).mean()
                            _sa_cnt += 1
                        _sa_off += n_sa
                    if _sa_cnt > 1:
                        surface_alpha_loss = surface_alpha_loss * (1.0 / float(_sa_cnt))
                    loss = loss + surface_alpha_now * surface_alpha_loss

                # Sub-batched batched-raster LOS loss (reuses shared activations!)
                los_value, los_flagged = r.new_zeros(()), 0
                los_fl_hinge = r.new_zeros(())
                los_fl_slab = r.new_zeros(())
                if _los_idx:
                    _lf_use, _lp_use, _lk_use = los_fars_k, los_pix_k, los_Ks_k
                    if H_s < int(_lf_use.shape[1]):
                        _lf_use, _lp_use, _lk_use = gut_line_of_sight.downsample_los_maps(_lf_use, _lp_use, _lk_use, H_s, W_s)
                    _los_idx_t = torch.tensor(_los_idx, dtype=torch.long, device='cuda')
                    _los_views = views_c[_los_idx_t]
                    if args.floor_reflect_mode and floor_field is not None and lidar_plane_2d is not None and _lp2d_active:
                        _d_blw = floor_field.depth_below_extrap(params['means'])
                        _ch1 = (_d_blw > 0.04).float()
                        _ch2 = (_d_blw.abs() <= 0.04).float()
                        for j, ci in enumerate(_los_idx):
                            _lf_i = gut_line_of_sight.behind_flags(params['means'].detach(), _los_views[j], _lk_use[j], _lf_use[j], args.los_eps)
                            _pid_ci = lp_ids_k[_lp_idx.index(ci)] if ci in _lp_idx else torch.from_numpy(cpu_frames[ci]['lidar_plane_id']).to('cuda')
                            _fl_pix = lidar_plane_2d.floor_mask_half(r[ci, ..., 3], alpha[ci, ..., 0], _pid_ci, Ks_c[ci], views_c[ci], scaled_cams[ci]['id'], K_cpu=Ks_cpu[ci])
                            _w3 = gut_line_of_sight.behind_and_floor_weights(
                                params['means'], quats_n, scales_e, opacities_s,
                                torch.stack((_lf_i.float(), _ch1, _ch2), dim=-1),
                                _los_views[j], _lk_use[j], int(_lf_use.shape[2]), int(_lf_use.shape[1]), rasterize_mode=args.rasterize_mode)
                            _lw, _lfh, _lfs = gut_line_of_sight.floor_reflect_los_loss(_w3, _lp_use[j], _fl_pix, r_max=args.floor_reflect_rmax, alpha_phys_min=args.floor_reflect_slab_min)
                            los_value = los_value + (_lw + _lfh)
                            los_fl_hinge = los_fl_hinge + _lfh
                            los_fl_slab = los_fl_slab + _lfs
                            if _log_step and j == 0: los_flagged = int(_lf_i.sum())
                        _inv_kl = 1.0 / float(len(_los_idx))
                        los_value = los_value * _inv_kl
                        los_fl_hinge = los_fl_hinge * _inv_kl
                        los_fl_slab = los_fl_slab * _inv_kl
                        loss = loss + _los_now * los_value
                        if args.floor_reflect_slab_weight > 0 and not in_reset_recovery:
                            loss = loss + args.floor_reflect_slab_weight * _ramp_500 * los_fl_slab
                    else:
                        _flags_kn = gut_line_of_sight.behind_flags_batch(params['means'].detach(), _los_views, _lk_use, _lf_use, args.los_eps)
                        _behind_w = gut_line_of_sight.behind_weight_batch(
                            params['means'], quats_n, scales_e, opacities_s, _flags_kn,
                            _los_views, _lk_use, int(_lf_use.shape[2]), int(_lf_use.shape[1]),
                            rasterize_mode=args.rasterize_mode,
                        )
                        los_value = gut_line_of_sight.los_loss_batch(_behind_w, _lp_use)
                        loss = loss + _los_now * los_value
                        if _log_step:
                            los_flagged = int(_flags_kn[0].sum())

                appearance_penalty = r.new_zeros(())
                if spirula_app is not None:
                    appearance_penalty = spirula_app.reg_loss_batch([fr['appearance_group'] for fr in cpu_frames], step=step)
                    loss = loss + appearance_penalty

                perceptual_loss = r.new_zeros(())
                if perceptual is not None and any(lpips_due(args.lpips_weight, args.lpips_every, args.lpips_start, step + ci) for ci in range(C)):
                    perceptual_loss = perceptual(pred_fit[0].clamp(0, 1).permute(2, 0, 1)[None], gt_bhwc[0].permute(2, 0, 1)[None], normalize=True).mean()
                    loss = loss + args.lpips_weight * perceptual_loss

                if (not args.async_step or _log_step) and not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss at {step+1}')
                if (not args.async_step or _log_step) and not torch.isfinite(regularizer):
                    raise RuntimeError(f'Nonfinite regularizer at {step+1}')

                if in_stage1_densify:
                    strategy.step_pre_backward(params, optim, state, last_step, info)

                # Pure data-loss backward first for projective-depth conditioning
                if pdepth_stepper is not None and not in_reset_recovery:
                    loss.backward()
                    pdepth_change = pdepth_stepper.prepare(params, optim, state, _vis_0, cpu_frames[0]['cam_center'], step, horizon)
                    if regularizer.requires_grad:
                        regularizer.backward()
                else:
                    pdepth_change = None
                    (loss + regularizer).backward()

                # Amortized 3D fused geometric & LiDAR plane regularizers
                if use_fused_geo:
                    _w_ratio = args.erank_reg if (args.erank_reg and step >= args.erank_start) else 0.0
                    _geo_sums, _geo_cnts = gut_shape_fused.apply_grads(
                        params, _vis_batch,
                        (thick_cache[2], thick_cache[3], thick_cache[4]),
                        thick_cache[5],
                        w_ratio=_w_ratio, erank_ratio=args.erank_ratio,
                        w_thick=args.surface_thickness_reg, thick_max=args.surface_thickness_max,
                        w_behind=args.surface_behind_reg, behind_max=args.surface_behind_max,
                        w_front=args.surface_front_reg, front_max=args.surface_front_max,
                        inv_views=1.0,
                        record_losses=_log_step,
                        exempt_floor_behind=args.floor_reflect_mode,
                    )
                    if _log_step:
                        _gs = _geo_sums.detach().cpu().tolist()
                        _gc = _geo_cnts.detach().cpu().tolist()
                        _d_vis, _d_fnd, _d_msk = max(_gc[0], 1), max(_gc[1], 1), max(_gc[2], 1)
                        erank_loss = r.new_tensor(_gs[0] / _d_vis)
                        thick_loss = r.new_tensor(_gs[1] / _d_msk)
                        behind_loss = r.new_tensor(_gs[2] / _d_msk)
                        front_loss = r.new_tensor(_gs[3] / _d_fnd)
                        if surface_reach is not None:
                            reach_added = _gc[3] / _d_vis

                if lidar_plane_3d is not None and args.lidar_plane_tex_scale > 0 and train_rm == 'RGB+ED' and d_res <= 2:
                    if _lp2d_g_regions:
                        for ci, _g_reg in _lp2d_g_regions:
                            gut_lidar_plane.update_tex_ema(
                                state, params['means'], views_c[ci], Ks_c[ci], r[ci, ..., 3], _g_reg, _vis_per_view[ci],
                                ema_decay=args.lidar_plane_tex_ema_decay, depth_tol=args.lidar_plane_tex_depth_tol, K_cpu=Ks_cpu[ci],
                            )
                    else:
                        _g_reg0 = gut_lidar_plane.compute_region_texture_map(gt_bhwc[0], region_kernel=max(args.lidar_plane_region_kernel, 15))
                        gut_lidar_plane.update_tex_ema(
                            state, params['means'], views_c[0], Ks_c[0], r[0, ..., 3], _g_reg0, _vis_0,
                            ema_decay=args.lidar_plane_tex_ema_decay, depth_tol=args.lidar_plane_tex_depth_tol, K_cpu=Ks_cpu[0],
                        )

                lp3d_loss_val = r.new_zeros(())
                lp3d_stats = {}
                if lidar_plane_3d is not None:
                    _lp3d, lp3d_stats = lidar_plane_3d.compute(
                        params['means'], params['scales'], params['quats'], _vis_batch, last_step,
                        tex_ema=state.get('lp_tex_ema') if args.lidar_plane_tex_scale > 0 else None,
                        record_stats=_log_step,
                    )
                    if _lp3d is not None and _lp3d.requires_grad:
                        _lp3d.backward()
                        lp3d_loss_val = _lp3d.detach()

                # Stage-2 Hybrid MCMC view error scoring
                if in_stage2:
                    _s2_ci = next((_ci for _ci in range(C) if hybrid_stage2.is_score_step(step + _ci)), -1)
                    if _s2_ci >= 0:
                        def _rf_half(p_d, fr, feat):
                            cc = fr['camera']; K2 = fr['K'].clone(); K2[:, :2] *= 0.5
                            return gsplat.rasterization(
                                p_d['means'], F.normalize(p_d['quats'], dim=-1), p_d['scales'].exp(),
                                p_d['opacities'].sigmoid(), feat, fr['view'], K2, cc['w'] // 2, cc['h'] // 2,
                                sh_degree=None, packed=False, render_mode='RGB', near_plane=.1, far_plane=80.,
                                rasterize_mode=args.rasterize_mode,
                            )[0]
                        _fr_s2 = dict(camera=scaled_cams[_s2_ci], view=views_c[_s2_ci:_s2_ci+1], K=Ks_c[_s2_ci:_s2_ci+1])
                        _info_s2 = dict(radii=info['radii'][_s2_ci:_s2_ci+1])
                        hybrid_stage2.observe_view(params, state, _fr_s2, pred_fit[_s2_ci], gt_bhwc[_s2_ci], _info_s2, step + _s2_ci, _rf_half)

                # Stage-1 gradient capture, SAD-GS structure tensor, and coverage
                if in_stage1_densify:
                    # NOTE: NO .mul_(C) on means2d.grad/absgrad! Under C>1 batched gsplat,
                    # info['n_cameras'] == C already cancels the 1/C batch-mean factor inside _update_state.
                    _scaled_fr_list = [dict(camera=scaled_cams[ci], view=views_c[ci:ci+1], K=Ks_c[ci:ci+1]) for ci in range(C)]
                    strategy.capture_gradient(params, _scaled_fr_list, info)
                    if staged_cache and args.ssim_boost_every > 0 and args.ssim_boost_frac > 0:
                        _sb_ci = next((_ci for _ci in range(C) if (step + _ci) >= args.ssim_boost_start and ((step + _ci) % args.ssim_boost_every == 0)), -1)
                        if _sb_ci >= 0:
                            strategy.observe_ssim_boost(params, state, _scaled_fr_list[_sb_ci], pred_fit[_sb_ci], gt_bhwc[_sb_ci], rasterize_mode=args.rasterize_mode)
                    if (args.split_mode == 'structure' or args.detail_select != 'error') and d_res < 4:
                        _sev = args.structure_every_views if args.structure_every_views > 0 else args.structure_every
                        _st_ci = next((_ci for _ci in range(C) if (step + _ci) % _sev == 0), -1)
                        if _st_ci >= 0:
                            import gut_structure
                            st_map = gut_structure.multiscale_structure_tensor(gt_bhwc[_st_ci].permute(2, 0, 1)[None], args.structure_levels)
                            vis_st = _vis_per_view[_st_ci]
                            if args.detail_select == 'sad':
                                K2 = Ks_c[_st_ci].clone(); K2[:2] *= .5
                                w2, h2 = W_s // 2, H_s // 2
                                weight = gut_structure.blend_weight(params, views_c[_st_ci], K2, w2, h2)
                                # Multiply by C because means2d.grad[_st_ci] carries the 1/C batch mean
                                g_st = info['means2d'].grad[_st_ci] * torch.tensor([W_s / 2.0 * C, H_s / 2.0 * C], device=K2.device)
                                gut_structure.update_eta(state, params, views_c[_st_ci], Ks_c[_st_ci], st_map, vis_st, args.sad_opacity,
                                                         weight=weight, weight_scale=.5, transmittance_min=args.sad_transmittance,
                                                         grad=g_st.norm(dim=-1), grad_min=args.sad_grad, counts=True)
                            else:
                                gut_structure.update_eta(state, params, views_c[_st_ci], Ks_c[_st_ci], st_map, vis_st)
                    if args.error_densify and (not staged_cache or (strategy.is_detail(step) and (not args.async_step or args.detail_select == 'error'))):
                        _info_e0 = dict(width=W_s, height=H_s, radii=info['radii'][:1], means2d=info['means2d'][:1])
                        strategy.capture_error(params, _scaled_fr_list[0], _info_e0, pred_fit[0], gt_bhwc[0], partial(render_features, renderer=args.renderer, rasterize_mode=args.rasterize_mode))
                        if staged_cache:
                            info['staged_view_index'] = cpu_frames[0]['densify_view_index']
                    if _cov_ci >= 0:
                        _fr_cov = dict(camera=scaled_cams[_cov_ci], view=views_c[_cov_ci:_cov_ci+1], K=Ks_c[_cov_ci:_cov_ci+1],
                                       densify_ids=cov_ids_g, densify_z=cov_z_g)
                        _info_cov = dict(
                            width=W_s, height=H_s,
                            means2d=info['means2d'][_cov_ci:_cov_ci+1].detach(),
                            radii=info['radii'][_cov_ci:_cov_ci+1],
                            depths=info['depths'][_cov_ci:_cov_ci+1],
                            conics=info['conics'][_cov_ci:_cov_ci+1],
                            opacities=info['opacities'][_cov_ci:_cov_ci+1],
                        )
                        info['staged_coverage'] = gut_staged.coverage_observation(_fr_cov, gt_bhwc[_cov_ci], alpha[_cov_ci:_cov_ci+1], _info_cov, args.densify_coverage_voxel, None)

                # Amortized in-place gradient regularizers (once per batch)
                if (args.sh_reg > 0 or args.vis_opacity_reg > 0 or args.vis_scale_reg > 0
                        or args.free_space_opacity_decay > 0 or (args.underfloor_max_scale > 0 and args.underfloor_max_scale_reg > 0)
                        or (in_stage2 and args.hybrid_redundant_op_decay > 0)):
                    with torch.no_grad():
                        _vis_f = _vis_batch.to(params['opacities'].dtype)
                        _vis_inv = _vis_f * _vis_f.sum().clamp_min(1.0).reciprocal()
                        _rem = max(0.0, 1.0 - last_step / max(horizon, 1))
                        if args.sh_reg > 0 and params['shN'].grad is not None:
                            _sh_div = 1.0 if args.sh_reg_raw_legacy else float(max(params['shN'].shape[1] * params['shN'].shape[2], 1))
                            params['shN'].grad.addcmul_(params['shN'].detach(), _vis_inv.view(-1, 1, 1), value=2.0 * args.sh_reg / _sh_div)
                        if args.free_space_opacity_decay > 0 and not in_reset_recovery and getattr(strategy, 'faint_free', None) is not None and params['opacities'].grad is not None:
                            if fs_decay_cache[0] is not params['means'] or (last_step - fs_decay_cache[1]) >= 100:
                                fs_decay_cache[:] = [
                                    params['means'], last_step,
                                    strategy.faint_free[0].inside_guarded(
                                        params['means'], erode_radius=args.free_space_erode,
                                        floor_field=(floor_field if args.floor_reflect_mode else None),
                                        floor_margin=0.04, zones_gpu=fs_zones_gpu, zone_margin=0.20,
                                    ),
                                ]
                            _fs_m = fs_decay_cache[2] & _vis_batch
                            _p_op_fs = params['opacities'].detach().sigmoid()
                            _fs_w = _fs_m.to(_p_op_fs.dtype) * _vis_f.sum().clamp_min(1.0).reciprocal()
                            params['opacities'].grad.addcmul_(_p_op_fs * (1.0 - _p_op_fs), _fs_w.view_as(_p_op_fs), value=args.free_space_opacity_decay)
                        if in_stage2 and args.hybrid_redundant_op_decay > 0 and params['opacities'].grad is not None:
                            hybrid_stage2.apply_redundant_opacity_decay(params, state, _vis_batch, last_step, hybrid_decay_cache)
                        if args.underfloor_max_scale > 0 and args.underfloor_max_scale_reg > 0 and floor_field is not None and params['scales'].grad is not None:
                            _uf_m = _vis_batch & (floor_field.depth_below_extrap(params['means']) > 0.04)
                            _s_det = params['scales'].detach()
                            _idx_max = _s_det.argmax(dim=1)
                            _s_max = _s_det.gather(1, _idx_max[:, None]).squeeze(1)
                            _uf_f = _uf_m.to(_s_det.dtype)
                            _exc = F.relu(_s_max - math.log(args.underfloor_max_scale)) * _uf_f
                            _g_uf = (2.0 * args.underfloor_max_scale_reg * _exc) / _uf_f.sum().clamp_min(1.0)
                            params['scales'].grad.scatter_add_(1, _idx_max[:, None], _g_uf[:, None])
                        if args.vis_opacity_reg > 0 and not in_reset_recovery and params['opacities'].grad is not None:
                            _p_op = params['opacities'].detach().sigmoid()
                            params['opacities'].grad.addcmul_(_p_op * (1.0 - _p_op), _vis_inv.view_as(_p_op), value=args.vis_opacity_reg * _rem)
                        if args.vis_scale_reg > 0 and params['scales'].grad is not None:
                            params['scales'].grad.addcmul_(params['scales'].detach().exp(), _vis_inv.view(-1, 1), value=args.vis_scale_reg * (_rem ** 0.4))

                # Optimizer step
                if args.optimizer in ('selective', 'selective-bc'):
                    if args.optimizer == 'selective-bc' and args.reset_guard_steps > 0:
                        optim['opacities'].bias_correction = (False if in_reset_recovery else (not args.no_bias_correction))
                        if in_reset_recovery:
                            optim['opacities'].param_groups[0]['lr'] = 0.05
                    for opt in optim.values():
                        opt.step(_vis_batch); opt.zero_grad(set_to_none=True)
                else:
                    for opt in optim.values():
                        opt.step(); opt.zero_grad(set_to_none=True)

                if pdepth_stepper is not None and pdepth_change is not None:
                    pdepth_stepper.apply(params, state, pdepth_change)
                    pdepth_change = None
                if spirula_app is not None:
                    spirula_app.step_and_zero(step=last_step)
                if environment_optim is not None:
                    environment_optim.step(); environment_optim.zero_grad(set_to_none=True)

                # Post-backward densification / Stage-2 MCMC
                if in_stage2:
                    _hm_chg = hybrid_stage2.step_post_backward(params, optim, state, last_step, info, lr=optim['means'].param_groups[0]['lr'], horizon=horizon)
                    if _hm_chg:
                        thick_cache[0] = None
                        fs_decay_cache[0] = None
                        hybrid_decay_cache[0] = None
                        if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()
                        torch.cuda.empty_cache()
                else:
                    strategy.step_post_backward(params, optim, state, last_step, info, packed=False)

                if free_space is not None and any((s % free_every == 0) for s in range(step, batch_end)):
                    free_space_prune(last_step)
                if staged_cache and not in_stage2:
                    strategy.finish_round(state, last_step)

                shape_counts = gut_shape.project_scales(params['scales'].data, args.max_elongation, args.min_thickness, args.max_size, args.min_width, return_counts=(_log_step if args.async_step else True))
                update_tail_ema(batch_end)

                _opa_red_stop = args.opacity_reduce_stop if args.opacity_reduce_stop > 0 else args.steps
                if args.opacity_reduce_every and any(((s + 1) % args.opacity_reduce_every == 0 and (s + 1) < _opa_red_stop) for s in range(step, batch_end)):
                    reset_opa(params=params, optimizers=optim, state=state, value=.8)
                    if staged_cache and step < args.refine_stop:
                        strategy.opacity_reset(state, last_step)

                if args.sh_optim_8bit:
                    for _opt in optim.values():
                        if hasattr(_opt, 'ensure_state_dtypes'):
                            _opt.ensure_state_dtypes()
                    _ec_mod = max(1, min(args.refine_every, args.absgs_every or args.refine_every))
                    if any(((s + 1) % _ec_mod == 0) for s in range(step, batch_end)):
                        torch.cuda.empty_cache()

                if args.zorder_every > 0 and step > 0 and any((s > 0 and (s % args.zorder_every == 0 or s == args.refine_stop)) for s in range(step, batch_end)):
                    _extra = [contribution_constraint.maximum] if (contribution_constraint is not None and contribution_constraint.maximum is not None) else None
                    gut_zorder.reorder_gaussians(params, optim, state, extra_tensors=_extra)
                    thick_cache[0] = None
                    fs_decay_cache[0] = None
                    hybrid_decay_cache[0] = None
                    if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()

                update_lrs(batch_end)

                if _log_step:
                    _b_ms_vw = (time.perf_counter() - _bt0) * 1000.0 / float(C)
                    row = dict(
                        step=batch_end,
                        psnr=float(-10 * torch.log10((pred_bhwc.detach().clamp(0, 1) - gt_bhwc).square().mean().clamp_min(1e-12))),
                        loss=float((loss + regularizer + (args.erank_reg * erank_loss if (use_fused_geo and args.erank_reg and step >= args.erank_start) else 0) + (args.surface_thickness_reg * thick_loss if use_fused_geo else 0) + (args.surface_behind_reg * behind_loss if (use_fused_geo and args.surface_behind_reg) else 0) + (args.surface_front_reg * front_loss if (use_fused_geo and args.surface_front_reg) else 0) + lp3d_loss_val).detach()),
                        rgb=float(rgb_loss.detach()), depth=float(depth_loss.detach()),
                        depth_pixels=depth_valid_total, lidar_weight=depth_now * _ramp_500,
                        points=len(params['means']), seconds=time.time() - started,
                        loader_wait_seconds=reader.wait_seconds,
                        res_downscale=d_res, batch_c=C, ms_per_view=round(_b_ms_vw, 2),
                    )
                    if pred_fit is not pred_bhwc:
                        row.update(
                            psnr_fit=float(-10 * torch.log10((pred_fit.detach().clamp(0, 1) - gt_bhwc).square().mean().clamp_min(1e-12))),
                            appearance_penalty=float(appearance_penalty.detach()),
                            masked_fraction=float(masks_c.float().mean()) if masks_c is not None else 0.,
                        )
                    row['gpu_mem_alloc_mb'] = round(torch.cuda.memory_allocated() / 1e6, 1)
                    row['gpu_mem_peak_mb'] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
                    row['gpu_mem_reserved_mb'] = round(torch.cuda.memory_reserved() / 1e6, 1)
                    if args.depth_pearson_weight > 0: row['depth_pearson'] = float(pearson_loss.detach())
                    if args.lidar_hole_alpha_weight > 0: row['hole_alpha'] = float(hole_alpha_loss.detach())
                    if lp3d_stats: row.update(lp3d_stats)
                    if lp2d_stats: row.update(lp2d_stats)
                    if args.erank_reg: row['erank'] = float(erank_loss.detach())
                    if args.flat_reg: row['flat'] = float(flat_loss.detach())
                    if args.elong_opacity_reg: row['elong_opacity'] = float(elong_loss.detach())
                    if far_grid is not None: row['far_opacity'] = float(far_loss.detach())
                    if args.floor_deep_opacity_reg: row['floor_deep_opacity'] = float(deep_loss.detach())
                    if args.floor_cut: row['floor_cut_removed'] = int(getattr(strategy, 'floor_removed', 0))
                    if args.free_space_faint is not None:
                        row['faint_free_removed'] = int(getattr(strategy, 'faint_free_removed', 0)) + (int(hybrid_stage2.faint_free_removed) if hybrid_stage2 is not None else 0)
                        row['faint_free_blocked'] = int(getattr(strategy, 'faint_free_blocked', 0))
                    if hybrid_stage2 is not None:
                        row['hybrid_stage2_active'] = int(in_stage2)
                        row['hybrid_stage2_relocated'] = int(hybrid_stage2.total_relocated)
                        row['hybrid_stage2_added'] = int(hybrid_stage2.total_added)
                    if surface_grid is not None:
                        row['thickness_n'] = float(thick_loss.detach()); row['thickness_found'] = float(thick_cache[3].float().mean())
                        if surface_reach is not None: row['thickness_reach_added'] = float(reach_added) if isinstance(reach_added, float) else float(reach_added.float().mean())
                        if args.surface_behind_reg: row['behind'] = float(behind_loss.detach())
                        if args.surface_front_reg: row['front'] = float(front_loss.detach())
                    if args.max_elongation or args.min_thickness or args.max_size or args.min_width:
                        row.update(shape_shortened=shape_counts[0], shape_thickened=shape_counts[1])
                        if batch_end == args.steps or any((s % 1000 == 0) for s in range(step, batch_end)):
                            row.update(gut_shape.elongation_summary(params['scales'].data))
                    if perceptual is not None: row['lpips'] = float(perceptual_loss.detach())
                    row.update(completion=float(completion_loss.detach()), completion_pixels=completion_count,
                               completion_weight=args.completion_weight * _ramp_500)
                    if alpha_cache:
                        row.update(surface_alpha=float(surface_alpha_loss.detach()), surface_alpha_weight=surface_alpha_now)
                    if los_cache:
                        row.update(los=float(los_value.detach()), los_fl_hinge=float(los_fl_hinge.detach()), los_fl_slab=float(los_fl_slab.detach()), los_weight=_los_now, los_flagged=los_flagged)
                    log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row), flush=True)

                if args.eval_every and batch_end % args.eval_every == 0:
                    rows = evaluate(batch_end, np.linspace(0, len(frames)-1, min(16, len(frames)), dtype=int))
                    with (args.output/'progress.jsonl').open('a') as p_f:
                        p_f.write(json.dumps(dict(step=batch_end, PSNR=float(np.mean([x['PSNR'] for x in rows])), split='fixed_train_sample'))+'\n')
                if (args.checkpoint_every and batch_end % args.checkpoint_every == 0) or batch_end in args.checkpoint_at:
                    checkpoint(batch_end)
                if args.stop_after and batch_end == args.stop_after:
                    if not ((args.checkpoint_every and batch_end % args.checkpoint_every == 0) or batch_end in args.checkpoint_at):
                        checkpoint(batch_end)
                    print(json.dumps(dict(event='stop_after', step=batch_end)), flush=True)
                    return

                step = batch_end
                _batch_idx += 1
        else:
          for step in range(start, args.steps):
              if args.size_prune_every and step > args.refine_stop and step % args.size_prune_every == 0:
                  # Size limit (and scene box) after refinement: gsplat's own too-big prune stops with --refine-stop.
                  from gut_bounds import maintenance_prune
                  record = maintenance_prune(params, optim, state, args.size_prune_scale*scene_scale,
                                             None if args.scene_box is None else (np.array(args.scene_box[:3]), np.array(args.scene_box[3:])),
                                             ((floor_field.below(params['means'], args.floor_cut, extrap=True) if args.floor_cut else torch.zeros(len(params['means']), dtype=torch.bool, device='cuda')) | ((floor_field.depth_below_extrap(params['means']) > 0.04) & ((params['scales'].detach().exp().amax(-1) > args.underfloor_hard_max_scale) | (~floor_field.in_corridor_xz(params['means'], pad_m=args.underfloor_xz_pad))) if (args.floor_reflect_mode and floor_field is not None) else False)) if (args.floor_cut or (args.floor_reflect_mode and floor_field is not None)) else None)
                  record['step'] = step
                  with (args.output/'maintenance-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                  if record['removed']: print(json.dumps(record), flush=True)
              if step in args.behind_prune:
                  from gut_contribution import behind_prune
                  with torch.no_grad():
                      normals, centroids, has = plane_of(params['means'].detach())
                      d = ((params['means'].detach() - centroids) * normals).sum(1)
                      sigma = gut_shape.sigma_along(params['scales'].detach(), params['quats'].detach(), normals)
                      candidates = has & (d < -args.behind_prune_depth) & (-d > 3 * sigma)
                  record = behind_prune(params, optim, state, (pose_frame(i) for i in range(0, len(frames), args.behind_prune_stride)),
                                        partial(renderer_options, renderer=args.renderer, rasterize_mode=args.rasterize_mode), candidates, args.behind_prune_keep, args.late_prune_topk)
                  record['step'] = step
                  with (args.output/'behind-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                  print(json.dumps(record), flush=True)
              if step in late_prune_at:
                  # At the start of the step, so a checkpoint of this step (written here unless --checkpoint-every or the
                  # resumed checkpoint already holds it) is the unpruned model and resuming from it prunes again.
                  from gut_contribution import late_prune
                  if not (args.checkpoint_every and step % args.checkpoint_every == 0) and step not in args.checkpoint_at and step != start:
                      checkpoint(step)
                  record = late_prune(params, optim, state, (pose_frame(i) for i in range(0, len(frames), args.late_prune_stride)),
                                      partial(renderer_options, renderer=args.renderer, rasterize_mode=args.rasterize_mode), late_prune_at[step], args.late_prune_topk)
                  record['step'] = step
                  with (args.output/'late-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
                  print(json.dumps(record), flush=True)
              densifying = args.strategy in ('default', 'spirula-mcmc') and step < args.refine_stop
              in_stage2 = bool(hybrid_stage2 is not None and hybrid_stage2.is_active(step))
              in_stage1_densify = bool(densifying and args.strategy == 'default' and (hybrid_stage2 is None or step < args.hybrid_stage2_start))
              measure_coverage = bool(staged_cache and in_stage1_densify and step % strategy.coverage_every == 0
                                      and (args.densify_coverage_fraction > 0 or not strategy.is_detail(step)))
              f = to_device(reader.get(step), densify_coverage=measure_coverage); gt = f['image'].float()/255
              sh_retained = gut_sh_dropout.max_retained_degree(args.sh_dropout_schedule, step) if args.sh_dropout else None
              sh_keep = None if sh_retained is None else gut_sh_dropout.keep_mask(
                  len(params['means']), params['shN'].shape[1], args.sh_dropout, sh_retained, sh_generator)
              dropped = whole = None
              anchor_rate = gut_anchor_dropout.sampling_rate(step, args.steps, args.anchor_dropout, args.anchor_dropout_start)
              if anchor_rate > 0:
                  # Refinement and pruning replace the parameter tensors, so identity tells when the index is stale.
                  if (anchor_means is not params['means'] or len(anchor_index) != len(params['means'])
                          or step-anchor_refreshed >= args.anchor_dropout_refresh):
                      tic = time.time()
                      anchor_index = gut_anchor_dropout.neighbour_index(params['means'], args.anchor_dropout_k)
                      anchor_means, anchor_refreshed = params['means'], step; anchor_seconds += time.time()-tic
                  dropped = gut_anchor_dropout.drop_mask(anchor_index, anchor_rate, anchor_generator)
              degree = sh_degree_at(step, args.sh_degree_interval, args.sh_degree, args.sh_degree_start)
              train_rm = 'RGB' if (rade_depth_mod is not None and mirror is None and not (args.depth_pearson_weight > 0) and lidar_plane_2d is None and not args.floor_reflect_mode and args.lidar_plane_tex_scale <= 0) else 'RGB+ED'
              r, alpha, info = render(params, f, degree, renderer=args.renderer,
                                      absgrad=bool(args.absgs_grad2d or args.large_split == 'absgs' or args.absgs_every) and in_stage1_densify, sh_keep=sh_keep,
                                      opacity_keep=None if dropped is None else (~dropped).float(),
                                      render_mode=train_rm, rasterize_mode=args.rasterize_mode)
              if dropped is not None:
                  # The complete model as well, without gradient: a dropped patch is not an error of the model, so the
                  # error statistics of the densification use this render, and depth samples it changed are skipped.
                  with torch.no_grad():
                      whole, whole_alpha, _ = render(params, f, sh_degree_at(step, args.sh_degree_interval, args.sh_degree, args.sh_degree_start), renderer=args.renderer, rasterize_mode=args.rasterize_mode)
              pred = composite(r, alpha, f)
              # Floor reflection (code-v11). Not combined with SH / anchor dropout: the mirror pass renders the full model.
              pred, mirror_info, mirror_stats = reflect(pred, r, alpha, f, degree)
              pred_fit = pred
              if appearance is not None:
                  color = appearance[f['appearance_group']]
                  if args.appearance_model == 'scalar': color = color.expand(3)  # same penalty as three equal channel gains
                  pred_fit = pred @ color[:, :3].T + color[:, 3] if args.appearance_model == 'affine' else pred * color
              elif spirula_app is not None:
                  pred_fit = spirula_app(pred, f['frame_index'], f['appearance_group'], step=step)
              if f.get('mask') is not None:  # no photometric gradient from dynamic-object pixels
                  pred_fit = torch.where(f['mask'][..., None], gt, pred_fit)
              _ssim_val = (gut_spirula_losses.ssim_blur_tolerant(pred_fit.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], args.ssim_blur_sigma, args.ssim_blur_temp)
                           if args.ssim_blur_tolerant else ssim(pred_fit.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
              rgb_loss = (1-args.ssim_weight)*(pred_fit-gt).abs().mean()+args.ssim_weight*(1-_ssim_val)
              if args.early_l2_weight > 0.0 and args.early_l2_until_views > 0 and step < args.early_l2_until_views:
                  rgb_loss = rgb_loss + (args.early_l2_weight * max(0.0, 1.0 - float(step) / float(args.early_l2_until_views))) * (pred_fit - gt).square().mean()
              _log_step = (step % 10 == 0 or step + 1 == args.steps)
              if rade_depth_mod is not None:
                  d_ids = f['ids'] if args.depth_weight else f['ids'][:0]
                  c_ids = f['completion_ids'] if completion_cache else f['ids'][:0]
                  n_d, n_c = len(d_ids), len(c_ids)
                  if n_d + n_c > 0:
                      all_ids = torch.cat([d_ids, c_ids]) if (n_d and n_c) else (d_ids if n_d else c_ids)
                      eff_opac = params['opacities'].sigmoid() if dropped is None else params['opacities'].sigmoid() * (~dropped).float()
                      rade_z, rade_a = rade_depth_mod.render_sparse_plane_depth(
                          params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(), eff_opac, info, f, all_ids)
                      if n_d:
                          z = rade_z[:n_d]
                          valid = (rade_a[:n_d].detach() > .5) & (z.detach() > .1)
                          if whole is not None:
                              anchor_depth_samples = int(valid.sum())
                              valid = valid & gut_anchor_dropout.depth_unchanged(z.detach(), whole[0, ..., 3].reshape(-1)[d_ids])
                          if args.async_step:
                              _safe_z = torch.where(valid, z, z.new_ones(()))
                              _safe_fz = torch.where(valid, f['z'], f['z'].new_ones(()))
                              _delem = F.smooth_l1_loss(_safe_z.log(), _safe_fz.log(), beta=args.depth_beta, reduction='none')
                              _dvm = valid.to(_delem.dtype)
                              depth_loss = (_delem * _dvm).sum() / _dvm.sum().clamp_min(1.)
                          else:
                              depth_loss = F.smooth_l1_loss(z[valid].log(), f['z'][valid].log(), beta=args.depth_beta) if valid.any() else r.new_zeros(())
                      else:
                          valid = d_ids.bool()
                          depth_loss = r.new_zeros(())
                      if n_c:
                          cz, ca = rade_z[n_d:], rade_a[n_d:]
                          cvalid = (ca.detach() > .5) & (cz.detach() > .1)
                          if args.async_step:
                              _safe_cz = torch.where(cvalid, cz, cz.new_ones(()))
                              _safe_ct = torch.where(cvalid, f['completion_z'], f['completion_z'].new_ones(()))
                              _celem = F.smooth_l1_loss(_safe_cz.log(), _safe_ct.log(), beta=args.depth_beta, reduction='none')
                              _cvm = cvalid.to(_celem.dtype)
                              _ccnt = _cvm.sum()
                              completion_loss = (_celem * _cvm).sum() / _ccnt.clamp_min(1.)
                              completion_count = int(_ccnt) if _log_step else 0
                          else:
                              completion_loss = F.smooth_l1_loss(cz[cvalid].log(), f['completion_z'][cvalid].log(), beta=args.depth_beta) if cvalid.any() else r.new_zeros(())
                              completion_count = int(cvalid.sum())
                      else:
                          completion_loss, completion_count = r.new_zeros(()), 0
                  else:
                      valid = d_ids.bool()
                      depth_loss = r.new_zeros(())
                      completion_loss, completion_count = r.new_zeros(()), 0
              else:
                  z = r[0, ..., 3].reshape(-1)[f['ids']]
                  valid = (alpha[0, ..., 0].reshape(-1)[f['ids']].detach() > .5) & (z.detach() > .1)
                  if whole is not None:
                      anchor_depth_samples = int(valid.sum())
                      valid = valid & gut_anchor_dropout.depth_unchanged(z.detach(), whole[0, ..., 3].reshape(-1)[f['ids']])
                  if args.async_step:
                      if args.depth_weight:
                          _safe_z = torch.where(valid, z, z.new_ones(()))
                          _safe_fz = torch.where(valid, f['z'], f['z'].new_ones(()))
                          _delem = F.smooth_l1_loss(_safe_z.log(), _safe_fz.log(), beta=args.depth_beta, reduction='none')
                          _dvm = valid.to(_delem.dtype)
                          depth_loss = (_delem * _dvm).sum() / _dvm.sum().clamp_min(1.)
                      else:
                          depth_loss = r.new_zeros(())
                  else:
                      depth_loss = F.smooth_l1_loss(z[valid].log(), f['z'][valid].log(), beta=args.depth_beta) if args.depth_weight and valid.any() else r.new_zeros(())
                  completion_loss, completion_count = (sparse_log_z_loss(r[0, ..., 3], alpha[0, ..., 0], f['completion_ids'], f['completion_z'], return_count=(_log_step if args.async_step else True), beta=args.depth_beta)
                                                        if completion_cache else (r.new_zeros(()), 0))
              _opa_reg_w = opacity_reg_weight(args.opacity_reg, step, args.opacity_reg_start)
              regularizer = r.new_zeros(())
              if _opa_reg_w:
                  regularizer = regularizer + _opa_reg_w * params['opacities'].sigmoid().mean()
              if args.scale_reg:
                  regularizer = regularizer + args.scale_reg * params['scales'].exp().mean()
              erank_loss = r.new_zeros(())
              thick_loss = r.new_zeros(())
              behind_loss = r.new_zeros(())
              front_loss = r.new_zeros(())
              reach_added = 0.0
              if use_fused_geo:
                  if (thick_cache[0] is not params['means'] or step - thick_cache[1] >= args.surface_thickness_every):
                      normals, found, centroids = surface_grid.lookup(params['means'].detach(), args.surface_thickness_dist)
                      far = surface_reach.lookup(params['means'].detach()) if surface_reach is not None else None
                      thick_cache[:] = [params['means'], step, normals, found, centroids, far]
              else:
                  if args.erank_reg and step >= args.erank_start:
                      erank_loss = (gut_shape.erank_penalty(params['scales'], visibility_mask(info, len(params['means'])), args.erank_eps)
                                    if args.erank_mode == 'erank' else
                                    gut_shape.ratio_penalty(params['scales'], visibility_mask(info, len(params['means'])), args.erank_ratio))
                      regularizer = regularizer + args.erank_reg*erank_loss
                  if surface_grid is not None:
                      if (thick_cache[0] is not params['means'] or step - thick_cache[1] >= args.surface_thickness_every):
                          normals, found, centroids = surface_grid.lookup(params['means'].detach(), args.surface_thickness_dist)
                          far = surface_reach.lookup(params['means'].detach()) if surface_reach is not None else None
                          thick_cache[:] = [params['means'], step, normals, found, centroids, far]
                      plane_normals, plane_centroids, plane_mask = thick_cache[2], thick_cache[4], thick_cache[3]
                      if surface_reach is not None:
                          plane_normals, plane_centroids, plane_mask, added = gut_shape.reach_planes(
                              params['means'].detach(), params['scales'].detach(), params['quats'].detach(),
                              (thick_cache[2], thick_cache[3], thick_cache[4]), thick_cache[5])
                          reach_added = added
                      thick_loss = gut_shape.normal_thickness_penalty(params['scales'], params['quats'], plane_normals, plane_mask,
                                                                      visibility_mask(info, len(params['means'])), args.surface_thickness_max)
                      regularizer = regularizer + args.surface_thickness_reg*thick_loss
                      if args.surface_behind_reg:
                          behind_loss = gut_shape.behind_penalty(params['means'], params['scales'], params['quats'], plane_centroids, plane_normals,
                                                                 plane_mask, visibility_mask(info, len(params['means'])), args.surface_behind_max)
                          regularizer = regularizer + args.surface_behind_reg*behind_loss
                      if args.surface_front_reg:
                          front_loss = gut_shape.front_penalty(params['means'], thick_cache[4], thick_cache[2], thick_cache[3],
                                                               visibility_mask(info, len(params['means'])), args.surface_front_max)
                          regularizer = regularizer + args.surface_front_reg*front_loss
              far_loss = r.new_zeros(())
              if far_grid is not None:
                  far_loss = gut_shape.far_opacity_penalty(params['opacities'], far_grid.lookup(params['means'].detach()),
                                                           visibility_mask(info, len(params['means'])), args.far_start, args.far_ramp)
                  regularizer = regularizer + args.far_opacity_reg*far_loss
              deep_loss = r.new_zeros(())
              if args.floor_deep_opacity_reg:
                  deep_loss = gut_floor_cut.deep_opacity_penalty(params['opacities'], floor_field.depth_below_extrap(params['means']) if args.floor_reflect_mode else floor_field.depth_below(params['means']),
                                                                 visibility_mask(info, len(params['means'])), args.floor_deep_depth,
                                                                 args.floor_deep_ramp)
                  regularizer = regularizer + args.floor_deep_opacity_reg*deep_loss
              elong_loss = r.new_zeros(())
              if args.elong_opacity_reg:
                  elong_loss = gut_shape.elongation_opacity_penalty(params['scales'], params['opacities'],
                                                                    visibility_mask(info, len(params['means'])), args.elong_opacity_ratio)
                  regularizer = regularizer + args.elong_opacity_reg*elong_loss
              flat_loss = r.new_zeros(())
              if args.flat_reg and step >= args.erank_start:
                  flat_loss = gut_shape.flat_penalty(params['scales'], visibility_mask(info, len(params['means'])), args.flat_ratio)
                  regularizer = regularizer + args.flat_reg*flat_loss
              depth_now = args.depth_weight if args.depth_weight_final is None else \
                  args.depth_weight+(args.depth_weight_final-args.depth_weight)*step/max(1, args.steps-1)
              data_loss = rgb_loss+depth_now*min(1., (step+1)/500)*depth_loss
              in_reset_recovery = False
              if args.reset_guard_steps > 0 and args.reset_every > 0 and args.reset_every < args.refine_stop:
                  if step > args.reset_every:
                      _k_last = min((step - 1) // args.reset_every, (args.refine_stop - 1) // args.reset_every)
                      if _k_last >= 1 and (step - _k_last * args.reset_every) <= args.reset_guard_steps:
                          in_reset_recovery = True
              pearson_loss = r.new_zeros(())
              if args.depth_pearson_weight > 0 and 'pearson_depth' in f and not in_reset_recovery:
                  pearson_loss, _ = gut_spirula_losses.dense_log_pearson_depth_loss(r[0, ..., 3], f['pearson_depth'], f['pearson_valid'])
                  data_loss = data_loss + args.depth_pearson_weight*min(1., (step+1)/500)*pearson_loss
              hole_alpha_loss = r.new_zeros(())
              if args.lidar_hole_alpha_weight > 0 and 'los_pixels' in f and not in_reset_recovery:
                  hole_alpha_loss = gut_spirula_losses.lidar_hole_alpha_loss(alpha[0, ..., 0], f['los_pixels'], args.lidar_hole_alpha_thresh)
                  data_loss = data_loss + args.lidar_hole_alpha_weight*min(1., (step+1)/500)*hole_alpha_loss
              loss = data_loss  # regularizer kept separate until backward so projective-depth sees pure data gradients
              if completion_cache:
                  loss = loss + args.completion_weight*min(1., (step+1)/500)*completion_loss
              lp2d_stats = {}
              if lidar_plane_2d is not None and 'lidar_plane_id' in f:
                  _lp_rade_ctx = None
                  if args.lidar_plane_rade_weight > 0:
                      _eff_op = params['opacities'].sigmoid() if dropped is None else params['opacities'].sigmoid() * (~dropped).float()
                      _lp_rade_ctx = dict(
                          means=params['means'], quats=F.normalize(params['quats'], dim=-1),
                          scales=params['scales'].exp(), opacities=_eff_op, info=info, frame=f,
                      )
                  lp2d_loss, lp2d_stats = lidar_plane_2d.compute(
                      r[0, ..., 3], alpha[0, ..., 0], gt, f['lidar_plane_id'],
                      f['K'][0], f['view'][0], f['camera']['id'], step, args.steps,
                      in_reset_recovery=in_reset_recovery, rade_ctx=_lp_rade_ctx, K_cpu=f['camera']['K'], record_stats=_log_step,
                  )
                  loss = loss + lp2d_loss
              # Surface alpha (2026-11-26): where the LiDAR sees a surface the scene must be opaque, so the far-field
              # layer cannot be blended into walls (sizeprune-box-env: alpha < 0.99 on 17 % of the worst views' pixels).
              surface_alpha_loss = ((1 - alpha[0, ..., 0].reshape(-1)[f['surface_ids']]).mean()
                                    if alpha_cache and len(f['surface_ids']) else r.new_zeros(()))
              surface_alpha_now = args.surface_alpha_weight if alpha_cache and step >= surface_alpha_start else 0.
              if surface_alpha_now:
                  loss = loss + surface_alpha_now*surface_alpha_loss
              # LiDAR line of sight (trainer-staged-v5, gut_line_of_sight.py): image weight drawn from more than
              # --los-eps behind the LiDAR surface of the pixel.
              los_value, los_flagged = r.new_zeros(()), 0
              los_fl_hinge = r.new_zeros(())
              los_fl_slab = r.new_zeros(())
              los_now = args.los_weight if los_cache and step >= args.los_start else 0.
              if los_now:
                  los_flags = gut_line_of_sight.behind_flags(params['means'].detach(), f['view'][0], f['los_K'], f['los_far'], args.los_eps)
                  if args.floor_reflect_mode and floor_field is not None and lidar_plane_2d is not None and 'lidar_plane_id' in f:
                      fl_pix = lidar_plane_2d.floor_mask_half(
                          r[0, ..., 3], alpha[0, ..., 0], f['lidar_plane_id'],
                          f['K'][0], f['view'][0], f['camera']['id'], K_cpu=f['camera']['K'],
                      )
                      d_blw = floor_field.depth_below_extrap(params['means'])
                      flags_3ch = torch.stack((
                          los_flags.float(),
                          (d_blw > 0.04).float(),
                          (d_blw.abs() <= 0.04).float(),
                      ), dim=-1)
                      w3 = gut_line_of_sight.behind_and_floor_weights(
                          params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(), params['opacities'].sigmoid(),
                          flags_3ch, f['view'][0], f['los_K'], f['los_far'].shape[1], f['los_far'].shape[0], rasterize_mode=args.rasterize_mode)
                      los_wall, los_fl_hinge, los_fl_slab = gut_line_of_sight.floor_reflect_los_loss(
                          w3, f['los_pixels'], fl_pix, r_max=args.floor_reflect_rmax, alpha_phys_min=args.floor_reflect_slab_min)
                      los_value = los_wall + los_fl_hinge
                      loss = loss + los_now * los_value
                      if args.floor_reflect_slab_weight > 0 and not in_reset_recovery:
                          loss = loss + args.floor_reflect_slab_weight * min(1., (step + 1) / 500) * los_fl_slab
                      los_flagged = int(los_flags.sum()) if _log_step else 0
                  elif args.async_step:
                      behind_w = gut_line_of_sight.behind_weight(
                          params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(), params['opacities'].sigmoid(),
                          los_flags, f['view'][0], f['los_K'], f['los_far'].shape[1], f['los_far'].shape[0], rasterize_mode=args.rasterize_mode)
                      los_value = gut_line_of_sight.los_loss(behind_w, f['los_pixels'])
                      loss = loss + los_now*los_value
                      los_flagged = int(los_flags.sum()) if _log_step else 0
                  else:
                      los_flagged = int(los_flags.sum())
                      if los_flagged:
                          behind_w = gut_line_of_sight.behind_weight(
                              params['means'], F.normalize(params['quats'], dim=-1), params['scales'].exp(), params['opacities'].sigmoid(),
                              los_flags, f['view'][0], f['los_K'], f['los_far'].shape[1], f['los_far'].shape[0], rasterize_mode=args.rasterize_mode)
                          los_value = gut_line_of_sight.los_loss(behind_w, f['los_pixels'])
                          loss = loss + los_now*los_value
              appearance_penalty = r.new_zeros(())
              if appearance is not None:
                  appearance_penalty = (color - (identity34 if args.appearance_model == 'affine' else 1.)).square().sum()
                  loss = loss + args.appearance_reg*appearance_penalty
              elif spirula_app is not None:
                  appearance_penalty = spirula_app.reg_loss(f['frame_index'], f['appearance_group'], step=step)
                  loss = loss + appearance_penalty
              perceptual_loss = r.new_zeros(())
              if perceptual is not None and lpips_due(args.lpips_weight, args.lpips_every, args.lpips_start, step):
                  perceptual_loss = perceptual(pred_fit.clamp(0, 1).permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None],
                                               normalize=True).mean()
                  loss = loss + args.lpips_weight*perceptual_loss
              if (not args.async_step or _log_step) and not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at {step+1}')
              geometry_terms=[r.new_zeros(())]*3;geometry_points=0
              if surface_constraint and step>=2000 and step%5==0:
                  geometry_terms,geometry_points=surface_constraint(params,info,step)
                  ramp=min(1.,(step-2000)/3000)
                  loss=loss+5*ramp*sum(w*x for w,x in zip([args.surface_weight,args.normal_weight,args.thickness_weight],geometry_terms))
              contribution_loss=r.new_zeros(())
              if contribution_constraint and step>=args.refine_stop:
                  if step%25==0:contribution_constraint.observe(params,f)
                  contribution_loss=contribution_constraint.loss(params)
                  loss=loss+args.contribution_weight*min(1.,(step-args.refine_stop)/500)*contribution_loss
              if (not args.async_step or _log_step) and not torch.isfinite(loss):raise RuntimeError(f'Nonfinite regularized loss at {step+1}')
              if in_stage1_densify:  # classic: retain the 2D-mean gradient; 3dgut: no-op (world-gradient bridge)
                  strategy.step_pre_backward(params, optim, state, step, info)
              views = args.batch_views if args.batch_views > 1 else views_per_update(step)
              if (not args.async_step or _log_step) and not torch.isfinite(regularizer): raise RuntimeError(f'Nonfinite regularizer at {step+1}')
              _vis_now = visibility_mask(info, len(params['means']))
              if mirror_info is not None:
                  _vis_now = _vis_now | visibility_mask(mirror_info, len(params['means']))
              if dropped is not None:
                  _vis_now = _vis_now & ~dropped
              if batch_vis is None or len(batch_vis) != len(_vis_now):
                  batch_vis = _vis_now
              else:
                  batch_vis = batch_vis | _vis_now
              if args.strategy == 'spirula-mcmc' and args.spirula_opacity_reg > 0:
                  _vf_op = _vis_now.to(params['opacities'].dtype)
                  _op_dec = max(0.0, 1.0 - step / max(horizon, 1))
                  _op_mean = (params['opacities'].sigmoid().view(-1) * _vf_op).sum() / _vf_op.sum().clamp_min(1.0)
                  regularizer = regularizer + args.spirula_opacity_reg * _op_dec * _op_mean
              _do_pdepth_prep = (pdepth_stepper is not None and not in_reset_recovery and (views == 1 or pending_views == 0))
              if _do_pdepth_prep:
                  # Pure data-loss backward first so projective-depth sees only photometric+depth+LOS gradients, never parameter regularizers
                  (loss/views if views > 1 else loss).backward()
                  pdepth_change = pdepth_stepper.prepare(params, optim, state, _vis_now, f['cam_center'], step, horizon)
                  if regularizer.requires_grad:
                      (regularizer/views if views > 1 else regularizer).backward()
              else:
                  if views == 1 or pending_views == 0:
                      pdepth_change = None
                  _tot = loss + regularizer
                  (_tot/views if views > 1 else _tot).backward()
              _flush_now = (
                  (pending_views + 1 >= views)
                  or (step + 1 == args.steps)
                  or (in_stage1_densify and step > args.refine_start and (
                      (step % args.refine_every == 0)
                      or (step % args.reset_every == 0)
                      or (args.absgs_every and step % args.absgs_every == 0)
                  ))
                  or (densifying and args.strategy == 'spirula-mcmc' and step > args.refine_start and step % args.refine_every == 0)
                  or (in_stage2 and hybrid_stage2.is_refine_step(step))
              )
              if use_fused_geo and (views == 1 or _flush_now):
                  _vis_geo = batch_vis if views > 1 else _vis_now
                  _w_ratio = args.erank_reg if (args.erank_reg and step >= args.erank_start) else 0.0
                  _geo_sums, _geo_cnts = gut_shape_fused.apply_grads(
                      params, _vis_geo,
                      (thick_cache[2], thick_cache[3], thick_cache[4]),
                      thick_cache[5],
                      w_ratio=_w_ratio, erank_ratio=args.erank_ratio,
                      w_thick=args.surface_thickness_reg, thick_max=args.surface_thickness_max,
                      w_behind=args.surface_behind_reg, behind_max=args.surface_behind_max,
                      w_front=args.surface_front_reg, front_max=args.surface_front_max,
                      inv_views=1.0,
                      record_losses=_log_step,
                      exempt_floor_behind=args.floor_reflect_mode,
                  )
                  if _log_step:
                      _gs = _geo_sums.detach().cpu().tolist()
                      _gc = _geo_cnts.detach().cpu().tolist()
                      _d_vis, _d_fnd, _d_msk = max(_gc[0], 1), max(_gc[1], 1), max(_gc[2], 1)
                      erank_loss = r.new_tensor(_gs[0] / _d_vis)
                      thick_loss = r.new_tensor(_gs[1] / _d_msk)
                      behind_loss = r.new_tensor(_gs[2] / _d_msk)
                      front_loss = r.new_tensor(_gs[3] / _d_fnd)
                      if surface_reach is not None:
                          reach_added = _gc[3] / _d_vis
              if lidar_plane_3d is not None and args.lidar_plane_tex_scale > 0 and train_rm == 'RGB+ED':
                  _g_reg = (lidar_plane_2d.last_g_region if (lidar_plane_2d is not None and lidar_plane_2d.last_g_region is not None)
                            else gut_lidar_plane.compute_region_texture_map(gt, region_kernel=max(args.lidar_plane_region_kernel, 15)))
                  gut_lidar_plane.update_tex_ema(
                      state, params['means'], f['view'][0], f['K'][0], r[0, ..., 3], _g_reg, _vis_now,
                      ema_decay=args.lidar_plane_tex_ema_decay, depth_tol=args.lidar_plane_tex_depth_tol,
                      K_cpu=f['camera']['K'],
                  )
              lp3d_loss_val = r.new_zeros(())
              lp3d_stats = {}
              if lidar_plane_3d is not None and (views == 1 or _flush_now):
                  _vis_lp = batch_vis if views > 1 else _vis_now
                  _lp3d, lp3d_stats = lidar_plane_3d.compute(
                      params['means'], params['scales'], params['quats'], _vis_lp, step,
                      tex_ema=state.get('lp_tex_ema') if args.lidar_plane_tex_scale > 0 else None,
                      record_stats=_log_step,
                  )
                  if _lp3d is not None and _lp3d.requires_grad:
                      _lp3d.backward()
                      lp3d_loss_val = _lp3d.detach()
              if (densifying and args.strategy == 'spirula-mcmc' and step % args.spirula_score_every == 0) or (in_stage2 and hybrid_stage2.is_score_step(step)):
                  def _rf_half(p_d, fr, feat):
                      cc = fr['camera']; K2 = fr['K'].clone(); K2[:, :2] *= 0.5
                      from gsplat import rasterization
                      return rasterization(p_d['means'], F.normalize(p_d['quats'], dim=-1), p_d['scales'].exp(),
                                           p_d['opacities'].sigmoid(), feat, fr['view'], K2, cc['w']//2, cc['h']//2,
                                           sh_degree=None, packed=False, render_mode='RGB', near_plane=.1, far_plane=80.,
                                           rasterize_mode=args.rasterize_mode)[0]
                  if in_stage2:
                      hybrid_stage2.observe_view(params, state, f, pred_fit, gt, info, step, _rf_half)
                  else:
                      strategy.observe_view(params, state, f, pred_fit, gt, info, step, _rf_half)
              if in_stage1_densify:
                  if views > 1:
                      _m2d = info.get('means2d')
                      if _m2d is not None:
                          if _m2d.grad is not None:
                              _m2d.grad.mul_(views)
                          if getattr(_m2d, 'absgrad', None) is not None:
                              _m2d.absgrad.mul_(views)
                  strategy.capture_gradient(params, f, info)
                  if staged_cache and args.ssim_boost_every > 0 and args.ssim_boost_frac > 0 and step >= args.ssim_boost_start and (step % args.ssim_boost_every == 0):
                      strategy.observe_ssim_boost(params, state, f, pred_fit, gt, rasterize_mode=args.rasterize_mode)
                  if (args.split_mode == 'structure' or args.detail_select != 'error') and step % args.structure_every == 0:
                      # trainer-staged-v7: per-axis eta (projected axis / local wavelength) of this view, max over views
                      import gut_structure
                      st_map = gut_structure.multiscale_structure_tensor(gt.permute(2, 0, 1)[None], args.structure_levels)
                      visible = (info['radii'][0] > 0).all(-1)
                      if args.detail_select == 'sad':
                          # trainer-staged-v10: SADGS active views (transmittance, opacity, gradient) and view counts
                          c = f['camera']; K2 = f['K'][0].clone(); K2[:2] *= .5
                          w2, h2 = c['w'] // 2, c['h'] // 2
                          weight = gut_structure.blend_weight(params, f['view'][0], K2, w2, h2)
                          g = info['means2d'].grad[0] * torch.tensor([c['w'] / 2, c['h'] / 2], device=K2.device)
                          gut_structure.update_eta(state, params, f['view'][0], f['K'][0], st_map, visible, args.sad_opacity,
                                                   weight=weight, weight_scale=.5, transmittance_min=args.sad_transmittance,
                                                   grad=g.norm(dim=-1), grad_min=args.sad_grad, counts=True)
                      else:
                          gut_structure.update_eta(state, params, f['view'][0], f['K'][0], st_map, visible)
                  seen = pred_fit
                  if whole is not None:  # same colour model and mask as pred_fit, on the complete render
                      seen = composite(whole, whole_alpha, f)
                      if appearance is not None:
                          seen = (seen @ color[:, :3].T + color[:, 3] if args.appearance_model == 'affine' else seen * color).detach()
                      if f.get('mask') is not None:
                          seen = torch.where(f['mask'][..., None], gt, seen)
                  if args.detail_radius:
                      strategy.capture_residual(params, f, info, seen, gt)
                  if args.error_densify and (not staged_cache or (strategy.is_detail(step) and (not args.async_step or args.detail_select == 'error'))):
                      strategy.capture_error(params, f, info, seen, gt, partial(render_features, renderer=args.renderer, rasterize_mode=args.rasterize_mode))
                      if staged_cache:
                          info['staged_view_index'] = f['densify_view_index']
                  if measure_coverage:
                      info['staged_coverage'] = gut_staged.coverage_observation(
                          f, gt, alpha, info, args.densify_coverage_voxel, color if appearance is not None else None,
                      )
              pending_views += 1
              _did_flush = _flush_now
              if _did_flush:
                  if (args.sh_reg > 0 or args.vis_opacity_reg > 0 or args.vis_scale_reg > 0
                          or args.free_space_opacity_decay > 0 or (args.underfloor_max_scale > 0 and args.underfloor_max_scale_reg > 0)
                          or (in_stage2 and args.hybrid_redundant_op_decay > 0)):
                      with torch.no_grad():
                          _vis_reg = batch_vis if views > 1 else _vis_now
                          _vis_f = _vis_reg.to(params['opacities'].dtype)
                          _vis_inv = _vis_f * _vis_f.sum().clamp_min(1.0).reciprocal()
                          _rem = max(0.0, 1.0 - step / max(horizon, 1))
                          if args.sh_reg > 0 and params['shN'].grad is not None:
                              _sh_div = 1.0 if args.sh_reg_raw_legacy else float(max(params['shN'].shape[1] * params['shN'].shape[2], 1))
                              params['shN'].grad.addcmul_(params['shN'].detach(), _vis_inv.view(-1, 1, 1), value=2.0 * args.sh_reg / _sh_div)
                          if args.free_space_opacity_decay > 0 and not in_reset_recovery and getattr(strategy, 'faint_free', None) is not None and params['opacities'].grad is not None:
                              if fs_decay_cache[0] is not params['means'] or (step - fs_decay_cache[1]) >= 100:
                                  fs_decay_cache[:] = [
                                      params['means'],
                                      step,
                                      strategy.faint_free[0].inside_guarded(
                                          params['means'],
                                          erode_radius=args.free_space_erode,
                                          floor_field=(floor_field if args.floor_reflect_mode else None),
                                          floor_margin=0.04,
                                          zones_gpu=fs_zones_gpu,
                                          zone_margin=0.20,
                                      ),
                                  ]
                              _fs_m = fs_decay_cache[2] & _vis_reg
                              _p_op_fs = params['opacities'].detach().sigmoid()
                              _fs_w = _fs_m.to(_p_op_fs.dtype) * _vis_f.sum().clamp_min(1.0).reciprocal()
                              params['opacities'].grad.addcmul_(_p_op_fs * (1.0 - _p_op_fs), _fs_w.view_as(_p_op_fs), value=args.free_space_opacity_decay)
                          if in_stage2 and args.hybrid_redundant_op_decay > 0 and params['opacities'].grad is not None:
                              hybrid_stage2.apply_redundant_opacity_decay(params, state, _vis_reg, step, hybrid_decay_cache)
                          if args.underfloor_max_scale > 0 and args.underfloor_max_scale_reg > 0 and floor_field is not None and params['scales'].grad is not None:
                              _uf_m = _vis_reg & (floor_field.depth_below_extrap(params['means']) > 0.04)
                              _s_det = params['scales'].detach()
                              _idx_max = _s_det.argmax(dim=1)
                              _s_max = _s_det.gather(1, _idx_max[:, None]).squeeze(1)
                              _uf_f = _uf_m.to(_s_det.dtype)
                              _exc = F.relu(_s_max - math.log(args.underfloor_max_scale)) * _uf_f
                              _g_uf = (2.0 * args.underfloor_max_scale_reg * _exc) / _uf_f.sum().clamp_min(1.0)
                              params['scales'].grad.scatter_add_(1, _idx_max[:, None], _g_uf[:, None])
                          if args.vis_opacity_reg > 0 and not in_reset_recovery and params['opacities'].grad is not None:
                              _p_op = params['opacities'].detach().sigmoid()
                              params['opacities'].grad.addcmul_(_p_op * (1.0 - _p_op), _vis_inv.view_as(_p_op), value=args.vis_opacity_reg * _rem)
                          if args.vis_scale_reg > 0 and params['scales'].grad is not None:
                              params['scales'].grad.addcmul_(params['scales'].detach().exp(), _vis_inv.view(-1, 1), value=args.vis_scale_reg * (_rem ** 0.4))
                  if args.optimizer in ('selective', 'selective-bc'):
                      visible = batch_vis if views > 1 else _vis_now
                      if args.optimizer == 'selective-bc' and args.reset_guard_steps > 0:
                          optim['opacities'].bias_correction = (False if in_reset_recovery else (not args.no_bias_correction))
                          if in_reset_recovery:
                              optim['opacities'].param_groups[0]['lr'] = 0.05
                      for opt in optim.values(): opt.step(visible); opt.zero_grad(set_to_none=True)
                  else:
                      for opt in optim.values(): opt.step(); opt.zero_grad(set_to_none=True)
                  if pdepth_stepper is not None and pdepth_change is not None:
                      pdepth_stepper.apply(params, state, pdepth_change)
                      pdepth_change = None
                  if appearance_optim is not None:
                      appearance_optim.step(); appearance_optim.zero_grad(set_to_none=True)
                  if spirula_app is not None:
                      spirula_app.step_and_zero(step=step)
                  if environment_optim is not None:
                      environment_optim.step()
                      environment_optim.zero_grad(set_to_none=True)
                  if mirror_optim is not None:
                      mirror_optim.step()
                      mirror_optim.zero_grad(set_to_none=True)
                  pending_views = 0
                  batch_vis = None
              if args.strategy == 'mcmc':
                  strategy.step_post_backward(params, optim, state, step, info, lr=optim['means'].param_groups[0]['lr'])
              elif args.strategy == 'spirula-mcmc':
                  _sm_chg = strategy.step_post_backward(params, optim, state, step, info, lr=optim['means'].param_groups[0]['lr'], horizon=horizon)
                  if _sm_chg:
                      thick_cache[0] = None
                      fs_decay_cache[0] = None
                      if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()
                      anchor_means = None
              elif in_stage2:
                  _hm_chg = hybrid_stage2.step_post_backward(params, optim, state, step, info, lr=optim['means'].param_groups[0]['lr'], horizon=horizon)
                  if _hm_chg:
                      thick_cache[0] = None
                      fs_decay_cache[0] = None
                      hybrid_decay_cache[0] = None
                      if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()
                      anchor_means = None
                      torch.cuda.empty_cache()
              else:
                  strategy.step_post_backward(params, optim, state, step, info, packed=False)
              if free_space is not None and step % free_every == 0:
                  free_space_prune(step)  # after this step's refinement: children born in free space go at once
              if staged_cache and not in_stage2:
                  strategy.finish_round(state, step)
              # code-v14: shape limits after the update and after densification / relocation (gut_shape.py).
              if _did_flush:
                  shape_counts = gut_shape.project_scales(params['scales'].data, args.max_elongation, args.min_thickness, args.max_size, args.min_width, return_counts=(_log_step if args.async_step else True))
                  update_tail_ema(step + 1)
              else:
                  shape_counts = (0, 0)
              _opa_red_stop = args.opacity_reduce_stop if args.opacity_reduce_stop > 0 else args.steps
              if args.opacity_reduce_every and (step+1) % args.opacity_reduce_every == 0 and step+1 < _opa_red_stop:
                  reset_opa(params=params, optimizers=optim, state=state, value=.8)  # AbsGS reduce_opacity
                  if staged_cache and densifying:
                      strategy.opacity_reset(state, step)
              if args.sh_optim_8bit:
                  _had_upcast = False
                  for _opt in optim.values():
                      if hasattr(_opt, 'ensure_state_dtypes'):
                          _opt.ensure_state_dtypes()
                  if (step + 1) % max(1, min(args.refine_every, args.absgs_every or args.refine_every)) == 0:
                      torch.cuda.empty_cache()
              if args.zorder_every > 0 and step > 0 and (step % args.zorder_every == 0 or step == args.refine_stop):
                  _extra = [contribution_constraint.maximum] if (contribution_constraint is not None and contribution_constraint.maximum is not None) else None
                  gut_zorder.reorder_gaussians(params, optim, state, extra_tensors=_extra)
                  thick_cache[0] = None
                  fs_decay_cache[0] = None
                  hybrid_decay_cache[0] = None
                  if lidar_plane_3d is not None: lidar_plane_3d.invalidate_cache()
                  anchor_means = None
              update_lrs(step + 1)
              if step % 10 == 0 or step+1 == args.steps:
                  row = dict(step=step+1, psnr=float(-10*torch.log10((pred.detach().clamp(0, 1)-gt).square().mean().clamp_min(1e-12))), loss=float((loss + regularizer + (args.erank_reg*erank_loss if (use_fused_geo and args.erank_reg and step >= args.erank_start) else 0) + (args.surface_thickness_reg*thick_loss if use_fused_geo else 0) + (args.surface_behind_reg*behind_loss if (use_fused_geo and args.surface_behind_reg) else 0) + (args.surface_front_reg*front_loss if (use_fused_geo and args.surface_front_reg) else 0) + lp3d_loss_val).detach()), rgb=float(rgb_loss.detach()), depth=float(depth_loss.detach()),
                             depth_pixels=int(valid.sum()), lidar_weight=depth_now*min(1., (step+1)/500),
                             points=len(params['means']), seconds=time.time()-started,
                             loader_wait_seconds=reader.wait_seconds)
                  if pred_fit is not pred:
                      row.update(psnr_fit=float(-10*torch.log10((pred_fit.detach().clamp(0, 1)-gt).square().mean().clamp_min(1e-12))),
                                 appearance_penalty=float(appearance_penalty.detach()),
                                 masked_fraction=float(f['mask'].float().mean()) if f.get('mask') is not None else 0.)
                  row.update(surface=float(geometry_terms[0].detach()),normal=float(geometry_terms[1].detach()),thickness=float(geometry_terms[2].detach()),geometry_points=geometry_points,contribution=float(contribution_loss.detach()))
                  if args.multi_step: row['views_per_update'] = views
                  row['gpu_mem_alloc_mb'] = round(torch.cuda.memory_allocated() / 1e6, 1)
                  row['gpu_mem_peak_mb'] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
                  row['gpu_mem_reserved_mb'] = round(torch.cuda.memory_reserved() / 1e6, 1)
                  if args.depth_pearson_weight > 0: row['depth_pearson'] = float(pearson_loss.detach())
                  if args.lidar_hole_alpha_weight > 0: row['hole_alpha'] = float(hole_alpha_loss.detach())
                  if lp3d_stats: row.update(lp3d_stats)
                  if lp2d_stats: row.update(lp2d_stats)
                  if args.erank_reg: row['erank'] = float(erank_loss.detach())
                  if args.flat_reg: row['flat'] = float(flat_loss.detach())
                  if args.elong_opacity_reg: row['elong_opacity'] = float(elong_loss.detach())
                  if far_grid is not None: row['far_opacity'] = float(far_loss.detach())
                  if args.floor_deep_opacity_reg: row['floor_deep_opacity'] = float(deep_loss.detach())
                  if args.floor_cut: row['floor_cut_removed'] = int(getattr(strategy, 'floor_removed', 0))
                  if args.free_space_faint is not None:
                      row['faint_free_removed'] = int(getattr(strategy, 'faint_free_removed', 0)) + (int(hybrid_stage2.faint_free_removed) if hybrid_stage2 is not None else 0)
                      row['faint_free_blocked'] = int(getattr(strategy, 'faint_free_blocked', 0))
                  if hybrid_stage2 is not None:
                      row['hybrid_stage2_active'] = int(in_stage2)
                      row['hybrid_stage2_relocated'] = int(hybrid_stage2.total_relocated)
                      row['hybrid_stage2_added'] = int(hybrid_stage2.total_added)
                  if surface_grid is not None:
                      row['thickness_n'] = float(thick_loss.detach()); row['thickness_found'] = float(thick_cache[3].float().mean())
                      if surface_reach is not None: row['thickness_reach_added'] = float(reach_added) if isinstance(reach_added, float) else float(reach_added.float().mean())
                      if args.surface_behind_reg: row['behind'] = float(behind_loss.detach())
                      if args.surface_front_reg: row['front'] = float(front_loss.detach())
                  if args.max_elongation or args.min_thickness or args.max_size or args.min_width:
                      row.update(shape_shortened=shape_counts[0], shape_thickened=shape_counts[1])
                      if step % 1000 == 0 or step+1 == args.steps:
                          row.update(gut_shape.elongation_summary(params['scales'].data))
                  if sh_retained is not None: row['sh_dropout_degree'] = sh_retained  # psnr above is of the dropped render
                  if dropped is not None:
                      row.update(anchor_rate=anchor_rate, anchor_dropped_pct=float(dropped.float().mean()*100),
                                 anchor_depth_samples=anchor_depth_samples, anchor_index_seconds=anchor_seconds)  # depth_pixels = samples kept
                  if perceptual is not None: row['lpips'] = float(perceptual_loss.detach())
                  row.update(completion=float(completion_loss.detach()), completion_pixels=completion_count,
                             completion_weight=args.completion_weight*min(1., (step+1)/500))
                  if alpha_cache:
                      row.update(surface_alpha=float(surface_alpha_loss.detach()), surface_alpha_weight=surface_alpha_now)
                  if los_cache:
                      row.update(los=float(los_value.detach()), los_fl_hinge=float(los_fl_hinge.detach()), los_fl_slab=float(los_fl_slab.detach()), los_weight=los_now, los_flagged=los_flagged)
                  if mirror_stats is not None:
                      row.update(mirror_floor=mirror_stats['floor'], mirror_beta=mirror_stats['beta'],
                                 mirror_blur=float(mirror.log_blur.detach().exp()))
                  log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row), flush=True)
              if args.eval_every and (step+1) % args.eval_every == 0:
                  rows = evaluate(step+1, np.linspace(0, len(frames)-1, min(16, len(frames)), dtype=int))
                  with (args.output/'progress.jsonl').open('a') as p:
                      p.write(json.dumps(dict(step=step+1, PSNR=float(np.mean([x['PSNR'] for x in rows])), split='fixed_train_sample'))+'\n')
              if (args.checkpoint_every and (step+1) % args.checkpoint_every == 0) or (step+1) in args.checkpoint_at: checkpoint(step+1)
              if args.stop_after and step+1 == args.stop_after:
                  if not ((args.checkpoint_every and (step+1) % args.checkpoint_every == 0) or (step+1) in args.checkpoint_at):
                      checkpoint(step+1)
                  print(json.dumps(dict(event='stop_after', step=step+1)), flush=True)
                  return
    if args.tail_ema_decay > 0.0 and 'tail_ema_scales' in state and 'tail_ema_opacities' in state:
        if state['tail_ema_scales'].shape[0] == len(params['scales']):
            with torch.no_grad():
                params['scales'].data.copy_(state.pop('tail_ema_scales'))
                params['opacities'].data.copy_(state.pop('tail_ema_opacities'))
                if args.max_elongation or args.min_thickness or args.max_size or args.min_width:
                    gut_shape.project_scales(params['scales'].data, args.max_elongation, args.min_thickness, args.max_size, args.min_width, return_counts=False)
            print(json.dumps(dict(event='tail_ema_commit', decay=args.tail_ema_decay, start=_tail_ema_start, updates=_tail_ema_updates)), flush=True)
    if args.size_prune_every and args.steps > args.refine_stop:
        # Once more after the last step (2026-11-26): the in-loop prune runs at the start of every size_prune_every-th
        # step, so Gaussians could regrow past the limit in the last interval (58 / 27 > 1.36 m in the first two runs).
        from gut_bounds import maintenance_prune
        record = maintenance_prune(params, optim, state, args.size_prune_scale*scene_scale,
                                   None if args.scene_box is None else (np.array(args.scene_box[:3]), np.array(args.scene_box[3:])),
                                   ((floor_field.below(params['means'], args.floor_cut, extrap=True) if args.floor_cut else torch.zeros(len(params['means']), dtype=torch.bool, device='cuda')) | ((floor_field.depth_below_extrap(params['means']) > 0.04) & ((params['scales'].detach().exp().amax(-1) > args.underfloor_hard_max_scale) | (~floor_field.in_corridor_xz(params['means'], pad_m=args.underfloor_xz_pad))) if (args.floor_reflect_mode and floor_field is not None) else False)) if (args.floor_cut or (args.floor_reflect_mode and floor_field is not None)) else None)
        record.update(step=args.steps, final=True)
        with (args.output/'maintenance-pruning.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
    if free_space is not None:
        free_space_prune(args.steps, final=True)
    if args.prune_inactive:
        from gut_refinement import prune_inactive_gaussians
        before = len(params['means'])
        contribution_keep=params['opacities'].detach().sigmoid()>=(1/255-1e-7) if contribution_constraint and contribution_constraint.maximum is not None else None
        if contribution_keep is not None and not contribution_keep.any():
            contribution_keep[params['opacities'].detach().argmax()]=True
        # MCMC's state holds a fixed binomial table, not per-Gaussian rows: gsplat's remove() would index it (code-v14 fix).
        removed = prune_inactive_gaussians(params, optim, {} if args.strategy == 'mcmc' else state)
        if contribution_keep is not None:
            contribution_constraint.maximum=contribution_constraint.maximum[contribution_keep]
            contribution_constraint.opportunities=contribution_constraint.opportunities[contribution_keep]
        (args.output/'inactive-pruning.json').write_text(json.dumps(dict(
            before=before, removed=removed, remaining=len(params['means']),
            alpha_cutoff=1/255, numerical_guard=1e-7,
            reason='Native Gaussian response <= 1; per-ray alpha below 1/255 is skipped'), indent=2))
    if args.exposure_field == 'pose':
        side_of = lambda name: next((s for s in ('left', 'right') if f'_{s}_' in name), 'unknown')
        sides = sorted({side_of(f['name']) for f in frames})
        cam_group = torch.full((max(cameras)+1,), -1., device='cuda')
        rows = []
        for f in frames:
            c2w = _camera_c2w(f['entry']); group = sides.index(side_of(f['name']))
            cam_group[f['camera']['id']] = group  # virtual camera ids are cut from one physical camera
            rows.append(np.concatenate([c2w[:3, 3], c2w[:3, 2], [group]]))
        gains = appearance.detach()[[f['appearance_group'] for f in frames]].expand(-1, 3)  # scalar model: one value, three columns
        exposure_extra.update(exposure_table=torch.cat([torch.tensor(np.stack(rows), dtype=torch.float32, device='cuda'), gains], 1),
                              exposure_cam_group=cam_group,
                              exposure_kernel=torch.tensor([args.exposure_sigma, args.exposure_tau], device='cuda'))
    checkpoint(args.steps)
    with torch.no_grad():
        params['quats'].data.copy_(F.normalize(params['quats'].data, dim=-1))
    save_ply(params, args.output/'model.ply')
    if environment is not None:
        from gut_environment import write_shell_ply
        cv2.imwrite(str(args.output/'environment.png'), cv2.cvtColor(environment.image(), cv2.COLOR_RGB2BGR))
        center = params['means'].detach().mean(0).cpu().numpy()
        radius = float(max(30., 5*scene_scale))
        if args.background == 'gaussian-env':
            center, radius = environment.center.cpu().numpy(), float(environment.radius)
            write_shell_ply(args.output/'model_env.ply', environment.shell())
        write_shell_ply(args.output/'environment.ply', environment.shell(center, radius))
        (args.output/'environment.json').write_text(json.dumps(dict(
            schema='scanner_environment_v1', texture='environment.png', shell='environment.ply',
            projection='equirectangular; u = atan2(x, z) (lon, -pi..pi left->right), v top = +Y',
            center=center.round(4).tolist(), radius_m=radius, height=args.environment_height), indent=2))
    if mirror is not None:
        report = json.loads((args.output/'floor-mirror.json').read_text()) if (args.output/'floor-mirror.json').is_file() else {}
        report.update(final=mirror.summary(), texture='floor-reflectance.png',
                      texture_note='base reflectance s(b0) x 255, rows = z from extent z0, columns = x from extent x0')
        (args.output/'floor-mirror.json').write_text(json.dumps(report, indent=2))
        b0 = mirror.texture.detach()[0, 0].sigmoid().cpu().numpy()
        cv2.imwrite(str(args.output/'floor-reflectance.png'), (b0.clip(0, 1)*255).round().astype(np.uint8))
    if appearance is not None:
        matrices = appearance.detach().cpu().numpy()
        if matrices.ndim == 2:  # gain / scalar model: express as diagonal 3x4 for one report format
            gains = np.broadcast_to(matrices, (len(matrices), 3)).copy(); matrices = np.concatenate([np.stack([np.diag(g) for g in gains]), np.zeros((len(gains), 3, 1))], 2)
        else:
            gains = np.diagonal(matrices[:, :, :3], axis1=1, axis2=2)
        (args.output/'appearance.json').write_text(json.dumps(dict(
            mode=args.appearance, model=args.appearance_model, groups=len(appearance_keys), keys=appearance_keys, matrices=matrices.round(6).tolist(),
            gain_mean=gains.mean(0).tolist(), gain_std=gains.std(0).tolist(), bias_std=matrices[:, :, 3].std(0).tolist(),
            note='Training-only correction; model.ply and all evaluation renders are uncorrected.'), indent=2))
    rows = evaluate(args.steps, range(len(frames)), save=args.save_renders)
    metrics = {k: float(np.mean([r[k] for r in rows if k in r])) for k in ('PSNR', 'SSIM', 'depth_mae_m') if any(k in r for r in rows)}
    if not all(np.isfinite(v) for v in metrics.values()): raise RuntimeError('Nonfinite final metrics')
    result = dict(algorithm=algorithm, evaluation_split='train', metrics=metrics, per_view=rows,
                  points=len(params['means']), final_step=args.steps, images=len(frames), seconds=time.time()-started,
                  peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
    (args.output/'metrics.json').write_text(json.dumps(result, indent=2)); print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
