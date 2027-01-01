"""Planar floor reflection (code-v11, 2026-11-27, user: "做地面镜像原型").

Why: the glossy floor tiles reflect the ceiling lamps. Without a reflection model 3DGS draws them with a mirror world of
Gaussians below a semi-transparent floor; the scene box (and dense depth) removes that world and the reflections with it
(down views -1.4 dB, analysis/densify-ablation/NOTES.md "Where the box and the dense depth lose"). Here the floor
stays an opaque surface and the reflection is rendered from the scene itself, as in MirrorGaussian (ECCV 2024) /
TR-Gaussians (2025): the Gaussians above the floor are seen from the camera mirrored in the floor plane.

Pieces
- Floor height field: LiDAR points within 25 cm of the global floor plane, 25 cm cells, a low percentile per cell
  (objects on the floor sit above it). Per frame a local plane is fitted to the cells within `radius` m of the
  floor point the camera looks at (large indoor floors can slope by 6-12 cm across wings, so one global plane would shift
  the reflections by twice that).
- Mirror pass: the camera reflected in the plane and made right-handed by negating its x axis, so the original Gaussians
  are rasterized from below; the image is flipped left-right afterwards (with cx' = W - cx the flip is an exact column
  reversal under gsplat's pixel-centre convention u = j + 0.5). Only Gaussians more than `band` above the plane take
  part (the floor itself and anything below it are not reflected). View-dependent colour is right without changes:
  gsplat evaluates SH along (mean - virtual camera centre), the direction the light leaves the Gaussian towards the
  mirror point. Rendered at `mirror_scale` resolution, blurred with a learned isotropic Gaussian (glossy tiles show a
  blurred reflection), upsampled to full size.
- Reflectance: a texture on the floor (x-z grid, `cell` m) with two logits per cell, base b0 and grazing gain g; at a
  pixel whose ray meets the floor at angle theta, beta = s(b0) + (1 - s(b0)) s(g) (1 - cos theta)^5 (Schlick form).
  Applied only where nothing opaque is rendered in front of the floor (expected depth >= ray-plane distance minus
  max(5 cm, 3 %); tested on the detached render, so the mask itself carries no gradient).
- Output: pred = (1 - beta) * pred_scene + beta * mirror (both composited with the far-field layer if present).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def fit_plane(points: np.ndarray) -> np.ndarray:
    """Least-squares plane (n, d) with n . x + d = 0 and n_y > 0."""
    centre = points.mean(0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    n = vt[2] * np.sign(vt[2][1])
    return np.r_[n, -n @ centre]


def floor_grid(xyz: np.ndarray, cell: float = .25, band: float = .25, seed: int = 0):
    """Global floor plane by RANSAC on the densest low layer, then a height field y(x, z) of the floor.
    Returns dict(plane=(4,), origin=(x0, z0), cell, heights=(nx, nz) with NaN where unknown, report)."""
    y = xyz[:, 1]
    hist, edges = np.histogram(y, bins=np.arange(np.percentile(y, .05) - .05, np.percentile(y, 50), .02))
    guess = edges[np.argmax(hist)] + .01
    near = xyz[np.abs(y - guess) < .1]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(300):
        a, b, c = near[rng.choice(len(near), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n) * np.sign(n[1] or 1.)
        if n[1] < .99:
            continue
        count = int((np.abs(near @ n - n @ a) < .01).sum())
        if best is None or count > best[0]:
            best = (count, n, -n @ a)
    _, n, d = best
    plane = fit_plane(near[np.abs(near @ n + d) < .02])
    s = xyz @ plane[:3] + plane[3]
    pts = xyz[(s > -band) & (s < .06)]
    x0, z0 = pts[:, 0].min(), pts[:, 2].min()
    ix = ((pts[:, 0] - x0) / cell).astype(int)
    iz = ((pts[:, 2] - z0) / cell).astype(int)
    nx, nz = ix.max() + 1, iz.max() + 1
    heights = np.full((nx, nz), np.nan, np.float32)
    key = ix * nz + iz
    order = np.argsort(key)
    key, ys = key[order], pts[order, 1]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    for a, b in zip(starts, ends):
        if b - a >= 30:
            heights.flat[key[a]] = np.percentile(ys[a:b], 30)
    known = np.argwhere(np.isfinite(heights))
    cx, cz = x0 + (known[:, 0] + .5) * cell, z0 + (known[:, 1] + .5) * cell
    on_plane = -(plane[3] + plane[0] * cx + plane[2] * cz) / plane[1]
    offset = heights[known[:, 0], known[:, 1]] - on_plane
    report = dict(global_plane=plane.round(6).tolist(), tilt_deg=float(np.degrees(np.arccos(plane[1]))),
                  cells=len(known), cell_m=cell,
                  height_offset_m_p1_p5_p50_p95_p99=np.percentile(offset, [1, 5, 50, 95, 99]).round(4).tolist())
    return dict(plane=plane.astype(np.float32), origin=np.array([x0, z0], np.float32), cell=cell, heights=heights,
                report=report)


class FloorMirror(torch.nn.Module):
    def __init__(self, grid: dict, extent: tuple[float, float, float, float], cell: float = .1,
                 radius: float = 3., band: float = .05, mirror_scale: float = .5, blur_px: float = 2.,
                 beta0: float = .05, grazing: float = .5):
        """grid: floor_grid() output (also restored from a checkpoint); extent: x0, z0, x1, z1 of the reflectance texture."""
        super().__init__()
        self.radius, self.band, self.mirror_scale = float(radius), float(band), float(mirror_scale)
        self.max_tilt_deg = 1.
        self.register_buffer('plane', torch.as_tensor(grid['plane'], dtype=torch.float32))
        self.register_buffer('grid_origin', torch.as_tensor(grid['origin'], dtype=torch.float32))
        self.register_buffer('grid_cell', torch.tensor(float(grid['cell'])))
        heights = torch.as_tensor(grid['heights'], dtype=torch.float32)
        self.register_buffer('heights', heights)
        ii, kk = torch.meshgrid(torch.arange(heights.shape[0]), torch.arange(heights.shape[1]), indexing='ij')
        ok = torch.isfinite(heights)
        cells = torch.stack([grid['origin'][0] + (ii[ok] + .5) * grid['cell'], heights[ok],
                             grid['origin'][1] + (kk[ok] + .5) * grid['cell']], -1)
        self.register_buffer('cells', cells.float())
        self.register_buffer('extent', torch.tensor(extent, dtype=torch.float32))
        nx = max(2, int(math.ceil((extent[2] - extent[0]) / cell)))
        nz = max(2, int(math.ceil((extent[3] - extent[1]) / cell)))
        logit = lambda p: math.log(p / (1 - p))
        # texture[0, 0] = base reflectance logit, texture[0, 1] = grazing gain logit; rows = z, columns = x (grid_sample)
        self.texture = torch.nn.Parameter(torch.stack([torch.full((nz, nx), logit(beta0)),
                                                       torch.full((nz, nx), logit(grazing))])[None])
        self.log_blur = torch.nn.Parameter(torch.tensor(math.log(blur_px)))

    # ---- geometry -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def local_plane(self, view: torch.Tensor) -> torch.Tensor:
        """(4,) plane n . x + d = 0 fitted to the floor cells near where the camera looks at the floor."""
        R, t = view[:3, :3], view[:3, 3]
        centre = -R.T @ t
        forward = R[2]
        g = self.plane
        # Where the optical axis meets the global floor, else the point below the camera; at most 4 m ahead.
        denom = g[:3] @ forward
        dist = -(g[:3] @ centre + g[3]) / denom if denom < -1e-3 else torch.zeros((), device=view.device)
        target = centre + forward * dist.clamp(0, 4.)
        near = ((self.cells[:, [0, 2]] - target[[0, 2]]).square().sum(-1) < self.radius ** 2)
        if near.sum() < 12:
            return g.clone()
        pts = self.cells[near]
        # Offset of each cell from the global plane; the local floor = global normal at the median offset, tilted to the
        # least-squares fit only when that stays within max_tilt of the global normal (stair cells pull the fit).
        offset = pts @ g[:3] + g[3]
        median = offset.median()
        flat = torch.cat([g[:3], (g[3] - median)[None]])
        inner = pts[(offset - median).abs() < .03]
        if len(inner) < 12:
            return flat
        A = torch.stack([inner[:, 0], inner[:, 2], torch.ones_like(inner[:, 0])], -1)
        sol = torch.linalg.lstsq(A, inner[:, 1:2]).solution[:, 0]  # y = a x + b z + c
        n = torch.stack([-sol[0], torch.ones_like(sol[0]), -sol[1]])
        norm = n.norm()
        fitted = torch.cat([n / norm, (-sol[2] / norm)[None]])
        return fitted if float(fitted[:3] @ g[:3]) > math.cos(math.radians(self.max_tilt_deg)) else flat

    @staticmethod
    def reflection(plane: torch.Tensor) -> torch.Tensor:
        """4x4 world reflection in the plane (its own inverse)."""
        n, d = plane[:3], plane[3]
        M = torch.eye(4, device=plane.device)
        M[:3, :3] -= 2 * torch.outer(n, n)
        M[:3, 3] = -2 * d * n
        return M

    def virtual_frame(self, frame: dict, plane: torch.Tensor) -> dict:
        """Camera mirrored in the plane, x axis negated (proper rotation), at mirror_scale resolution, no exposure id."""
        c = frame['camera']
        flip = torch.diag(torch.tensor([-1., 1., 1., 1.], device=plane.device))
        view = flip @ frame['view'][0] @ self.reflection(plane)
        s = self.mirror_scale
        w, h = int(round(c['w'] * s)), int(round(c['h'] * s))
        K = frame['K'][0].clone()
        K[0, 0] *= w / c['w']; K[1, 1] *= h / c['h']; K[1, 2] *= h / c['h']
        K[0, 2] = w - K[0, 2] * w / c['w']
        camera = dict(c, w=w, h=h, id=None)
        return dict(camera=camera, view=view[None], K=K[None], distortion=None)

    def floor_hits(self, frame: dict, plane: torch.Tensor):
        """Per pixel (full resolution): camera z of the ray-plane hit (inf if none), world hit point, |cos| to normal."""
        c = frame['camera']
        K, view = frame['K'][0], frame['view'][0]
        v, u = torch.meshgrid(torch.arange(c['h'], device=K.device, dtype=torch.float32) + .5,
                              torch.arange(c['w'], device=K.device, dtype=torch.float32) + .5, indexing='ij')
        d_cam = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
        R, t = view[:3, :3], view[:3, 3]
        centre = -R.T @ t
        d_world = d_cam @ R  # R^T d
        n, dd = plane[:3], plane[3]
        denom = d_world @ n
        z = -(n @ centre + dd) / denom  # camera z, since d_cam has z = 1
        z = torch.where((denom < -1e-6) & (z > 0), z, torch.full_like(z, float('inf')))
        hit = centre + d_world * torch.where(torch.isfinite(z), z, torch.zeros_like(z))[..., None]
        cos = (denom.abs() / d_world.norm(dim=-1)).clamp(0, 1)
        return z, hit, cos

    # ---- appearance -----------------------------------------------------------------------------------------------
    def beta(self, frame: dict, plane: torch.Tensor, depth: torch.Tensor, alpha: torch.Tensor):
        """Per-pixel reflection weight [H, W, 1] and the floor mask [H, W] (no gradient through the mask)."""
        z, hit, cos = self.floor_hits(frame, plane)
        with torch.no_grad():
            # One-sided: nothing opaque in front of the floor. Content drawn behind the floor (a mirror world the
            # model may still hold) must not switch the reflection off, or the floor could never stop needing it.
            mask = torch.isfinite(z) & (alpha > .5) & (depth > z - torch.clamp(.03 * z, min=.05))
        x0, z0, x1, z1 = self.extent
        gx = (hit[..., 0] - x0) / (x1 - x0) * 2 - 1
        gz = (hit[..., 2] - z0) / (z1 - z0) * 2 - 1
        tex = F.grid_sample(self.texture, torch.stack([gx, gz], -1)[None], mode='bilinear', padding_mode='border',
                            align_corners=False)[0]
        b0, g = tex[0].sigmoid(), tex[1].sigmoid()
        beta = b0 + (1 - b0) * g * (1 - cos) ** 5
        return torch.where(mask, beta, torch.zeros_like(beta))[..., None], mask

    def blur(self, image: torch.Tensor) -> torch.Tensor:
        """Separable Gaussian blur of an [H, W, 3] image with the learned sigma (pixels of the mirror render)."""
        sigma = self.log_blur.exp().clamp(.3, 24.)
        radius = int(math.ceil(3 * float(sigma.detach())))
        x = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
        k = torch.exp(-.5 * (x / sigma) ** 2)
        k = k / k.sum()
        img = image.permute(2, 0, 1)[:, None]  # [3, 1, H, W]
        img = F.conv2d(F.pad(img, (radius, radius, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
        img = F.conv2d(F.pad(img, (0, 0, radius, radius), mode='replicate'), k.view(1, 1, -1, 1))
        return img[:, 0].permute(1, 2, 0)

    def finish(self, mirror_rgb: torch.Tensor, width: int, height: int) -> torch.Tensor:
        """Flip the virtual render left-right, blur, upsample to the camera resolution."""
        img = self.blur(torch.flip(mirror_rgb, dims=[1]))
        if img.shape[:2] != (height, width):
            img = F.interpolate(img.permute(2, 0, 1)[None], size=(height, width), mode='bilinear',
                                align_corners=False)[0].permute(1, 2, 0)
        return img

    def keep(self, means: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
        """Opacity multiplier for the mirror pass: only Gaussians more than `band` above the plane."""
        return ((means.detach() @ plane[:3] + plane[3]) > self.band).float()

    def grid_state(self) -> dict:
        return dict(plane=self.plane.cpu().numpy(), origin=self.grid_origin.cpu().numpy(),
                    cell=float(self.grid_cell), heights=self.heights.cpu().numpy())

    def summary(self) -> dict:
        with torch.no_grad():
            b0 = self.texture[0, 0].sigmoid()
            return dict(blur_px_mirror_res=float(self.log_blur.exp()), beta0_p10_p50_p90=torch.quantile(
                b0.flatten(), torch.tensor([.1, .5, .9], device=b0.device)).tolist(),
                grazing_p50=float(self.texture[0, 1].sigmoid().median()))


def mirror_pass(mirror: FloorMirror, render_fn, params, frame: dict, degree: int, plane: torch.Tensor = None,
                environment=None, **render_kwargs):
    """Render the reflection for `frame`: returns (image [H, W, 3] at full resolution before blending, info, plane).
    render_fn = train_3dgut.render (the virtual camera has no id, so no exposure gain is applied inside);
    environment = gut_environment.EnvironmentMap or None; plane defaults to mirror.local_plane of the frame."""
    if plane is None:
        plane = mirror.local_plane(frame['view'][0])
    vf = mirror.virtual_frame(frame, plane)
    r, alpha, info = render_fn(params, vf, degree, opacity_keep=mirror.keep(params['means'], plane), **render_kwargs)
    rgb = r[0, ..., :3]
    if environment is not None:
        c = vf['camera']
        rgb = rgb + (1 - alpha[0]) * environment(vf['K'][0], vf['view'][0], c['w'], c['h'])
    c = frame['camera']
    return mirror.finish(rgb, c['w'], c['h']), info, plane
