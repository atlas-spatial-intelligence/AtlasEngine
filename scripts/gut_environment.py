"""Far-field background layer for 3DGUT training and export.

Pixels that the Gaussians do not cover (alpha < 1) are completed with an equirectangular
environment texture looked up by the world-space ray direction:

    rgb = rgb_gaussians + (1 - alpha) * env(direction)

so distant content (the view through windows, sky) no longer has to be explained by floaters
at the scene boundary. The world frame is the exported one: +Y up. The texture is exported as

- ``environment.png``  equirectangular image (longitude across, +Y up at the top row);
- ``environment.ply``  a shell of opaque Gaussians on a far sphere around the scene, the same
                       "environment layer" idea as splat viewers that stream the scene and a
                       separate background.

Only PINHOLE cameras are supported (the exported virtual views).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class EnvironmentMap(torch.nn.Module):
    def __init__(self, height: int = 64, init: float = .5):
        super().__init__()
        if height < 4:
            raise ValueError('Environment height must be >= 4')
        logit = math.log(init / (1 - init))
        self.texture = torch.nn.Parameter(torch.full((1, 3, height, 2 * height), logit))
        self._grids: dict[tuple, torch.Tensor] = {}

    def rays(self, K: torch.Tensor, view: torch.Tensor, width: int, height: int) -> torch.Tensor:
        """World-space unit directions (H, W, 3) for a pinhole camera; view is world-to-camera."""
        key = (width, height, tuple(K.reshape(-1).tolist()))
        if key not in self._grids:
            v, u = torch.meshgrid(torch.arange(height, device=K.device, dtype=torch.float32) + .5,
                                  torch.arange(width, device=K.device, dtype=torch.float32) + .5, indexing='ij')
            x = (u - K[0, 2]) / K[0, 0]
            y = (v - K[1, 2]) / K[1, 1]
            self._grids[key] = torch.stack([x, y, torch.ones_like(x)], -1)
        d = self._grids[key] @ view[:3, :3]          # camera -> world: R^T d  ==  d @ R
        return F.normalize(d, dim=-1)

    def lookup(self, directions: torch.Tensor) -> torch.Tensor:
        lon = torch.atan2(directions[..., 0], directions[..., 2])
        lat = torch.asin(directions[..., 1].clamp(-1, 1))
        shape = directions.shape[:-1]
        grid = torch.stack([lon / math.pi, -lat / (math.pi / 2)], -1).reshape(1, 1, -1, 2)
        out = F.grid_sample(torch.sigmoid(self.texture), grid, mode='bilinear', padding_mode='border', align_corners=False)
        return out[0, :, 0].T.reshape(*shape, 3)

    def forward(self, K: torch.Tensor, view: torch.Tensor, width: int, height: int) -> torch.Tensor:
        return self.lookup(self.rays(K, view, width, height))

    @torch.no_grad()
    def image(self) -> np.ndarray:
        """Equirectangular RGB uint8 (H, 2H, 3), top row = +Y (up)."""
        return (torch.sigmoid(self.texture)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)

    @torch.no_grad()
    def shell(self, center: np.ndarray, radius: float, count: int = 20000) -> dict[str, np.ndarray]:
        """Opaque Gaussians on a Fibonacci sphere carrying the texture colours (3DGS PLY fields)."""
        i = np.arange(count) + .5
        y = 1 - 2 * i / count
        r = np.sqrt(1 - y * y)
        phi = math.pi * (3 - math.sqrt(5)) * i
        d = np.stack([r * np.sin(phi), y, r * np.cos(phi)], 1)
        colors = self.lookup(torch.as_tensor(d, dtype=torch.float32, device=self.texture.device)).cpu().numpy()
        spacing = radius * math.sqrt(4 * math.pi / count)
        # Orient each disc to face the centre: local z-axis along -d.
        z = -d
        up = np.where(np.abs(z[:, 1:2]) < .9, [[0, 1, 0]], [[1, 0, 0]])
        x = np.cross(up, z); x /= np.linalg.norm(x, axis=1, keepdims=True)
        yy = np.cross(z, x)
        rot = np.stack([x, yy, z], 2)
        q = _matrix_to_wxyz(rot)
        sh_c0 = .28209479177387814
        return dict(means=(center + radius * d).astype(np.float32),
                    sh0=((colors - .5) / sh_c0).astype(np.float32),
                    scales=np.log(np.tile([spacing * .9, spacing * .9, spacing * .02], (count, 1))).astype(np.float32),
                    quats=q.astype(np.float32),
                    opacities=np.full(count, 6., np.float32))


class GaussianEnvironment(torch.nn.Module):
    """trainer-staged-v3 --background gaussian-env (2026-12-02): the far-field layer as a separate set of Gaussians, as
    赛尔 ships one (`*_env_40.ply`: 5,213 Gaussians about 87 m out). `count` discs on a Fibonacci sphere of `radius`
    around `center`, facing it; centres and orientations fixed, colour (RGB, no SH), opacity and the two in-plane
    scales trained. Rendered on their own (classic EWA) and composited behind the scene exactly like EnvironmentMap,
    rgb + (1 - alpha) * env, so the trainer, the evaluation and the export use the same interface. Unlike the
    direction-only texture it has parallax (it sits at a distance, like 赛尔's)."""

    def __init__(self, count: int = 5000, radius: float = 80., center=(0., 0., 0.), init: float = .5):
        super().__init__()
        i = np.arange(count) + .5
        y = 1 - 2 * i / count
        r = np.sqrt(1 - y * y)
        phi = math.pi * (3 - math.sqrt(5)) * i
        d = np.stack([r * np.sin(phi), y, r * np.cos(phi)], 1)
        spacing = radius * math.sqrt(4 * math.pi / count)
        z = -d
        up = np.where(np.abs(z[:, 1:2]) < .9, [[0, 1, 0]], [[1, 0, 0]])
        x = np.cross(up, z); x /= np.linalg.norm(x, axis=1, keepdims=True)
        yy = np.cross(z, x)
        q = _matrix_to_wxyz(np.stack([x, yy, z], 2))
        self.register_buffer('directions', torch.tensor(d, dtype=torch.float32))
        self.register_buffer('center', torch.tensor(np.asarray(center, dtype=np.float32)))
        self.register_buffer('radius', torch.tensor(float(radius)))
        self.register_buffer('quats', torch.tensor(q, dtype=torch.float32))
        self.register_buffer('thickness', torch.tensor(math.log(spacing * .02)))
        self.colour = torch.nn.Parameter(torch.full((count, 3), math.log(init / (1 - init))))
        self.opacity = torch.nn.Parameter(torch.full((count,), 4.))
        self.log_scale = torch.nn.Parameter(torch.full((count, 2), math.log(spacing * .9)))

    def gaussians(self):
        means = self.center + self.radius * self.directions
        scales = torch.cat((self.log_scale, self.thickness.expand(len(self.log_scale), 1)), 1).exp()
        return means, self.quats, scales, torch.sigmoid(self.opacity), torch.sigmoid(self.colour)

    def forward(self, K: torch.Tensor, view: torch.Tensor, width: int, height: int) -> torch.Tensor:
        from gsplat import rasterization
        means, quats, scales, opacity, colour = self.gaussians()
        img = rasterization(means, quats, scales, opacity, colour, view[None], K[None], width, height, packed=False,
                            near_plane=.05, far_plane=1e4, rasterize_mode='classic')[0]
        return img[0, ..., :3]

    @torch.no_grad()
    def image(self, height: int = 64) -> np.ndarray:
        """Equirectangular preview (H, 2H, 3), nearest disc per direction, top row = +Y."""
        v, u = np.meshgrid((np.arange(height) + .5) / height, (np.arange(2 * height) + .5) / (2 * height), indexing='ij')
        lat, lon = (.5 - v) * math.pi, (u * 2 - 1) * math.pi
        d = torch.tensor(np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1).reshape(-1, 3),
                         dtype=torch.float32, device=self.directions.device)
        nearest = (d @ self.directions.T).argmax(1)
        rgb = torch.sigmoid(self.colour)[nearest] * torch.sigmoid(self.opacity)[nearest, None]
        return (rgb.reshape(height, 2 * height, 3).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)

    @torch.no_grad()
    def shell(self, center=None, radius=None) -> dict[str, np.ndarray]:
        """Its own Gaussians in 3DGS PLY fields (center / radius of the call are ignored: they are part of the model)."""
        means, quats, scales, opacity, colour = self.gaussians()
        sh_c0 = .28209479177387814
        return dict(means=means.cpu().numpy(), sh0=((colour.cpu().numpy() - .5) / sh_c0).astype(np.float32),
                    scales=scales.log().cpu().numpy(), quats=quats.cpu().numpy(),
                    opacities=self.opacity.detach().cpu().numpy())


def _matrix_to_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.concatenate([xyzw[:, 3:], xyzw[:, :3]], 1)


def write_shell_ply(path: Path, shell: dict[str, np.ndarray]) -> None:
    from plyfile import PlyData, PlyElement
    n = len(shell['means'])
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
             'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.zeros(n, dtype=[(k, '<f4') for k in names])
    for i, a in enumerate('xyz'):
        data[a] = shell['means'][:, i]
    for i in range(3):
        data[f'f_dc_{i}'] = shell['sh0'][:, i]
        data[f'scale_{i}'] = shell['scales'][:, i]
    for i in range(4):
        data[f'rot_{i}'] = shell['quats'][:, i]
    data['opacity'] = shell['opacities']
    PlyData([PlyElement.describe(data, 'vertex')], text=False, byte_order='<').write(str(path))
