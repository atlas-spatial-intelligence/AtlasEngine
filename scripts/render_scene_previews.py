"""Render paired RGB and view-space surface normals from a trained Gaussian PLY."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def camera_matrices(camera, width, height):
    """Y-up viewer camera -> gsplat's world-to-camera transform (X right, Y down)."""
    eye = np.asarray(camera['position'], dtype=np.float64)
    forward = np.asarray(camera['target']) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    view[:3, 3] = -view[:3, :3] @ eye
    f = width / (2 * math.tan(math.radians(camera['fov']) / 2))
    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float32)
    return view, k


def surface_normals(depth, alpha, k):
    """Normals of the visible expected-depth surface, encoded as right/up/toward eye."""
    valid = np.isfinite(depth) & (depth > .05) & (alpha > .5)
    # Smooth relative depth noise without blurring across large depth discontinuities.
    z = np.log(np.where(valid, depth, 1.e-4)).astype(np.float32)
    z = cv2.bilateralFilter(z, 11, .04, 3.5)
    dx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=5, scale=1 / 128)
    dy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=5, scale=1 / 128)
    v, u = np.indices(z.shape, dtype=np.float32) + .5
    # Cross product of the backprojected pixel tangents, divided by z²/(fx*fy).
    n = np.stack([k[0, 0] * dx, -k[1, 1] * dy,
                  1 + (u - k[0, 2]) * dx + (v - k[1, 2]) * dy], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1.e-8)
    rgb = np.rint((n + 1) * 127.5).clip(0, 255).astype(np.uint8)
    rgb[cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0] = 0
    return rgb


def load_splats(path):
    import torch
    from plyfile import PlyData

    vertices = PlyData.read(str(path))['vertex'].data

    def fields(names):
        return torch.as_tensor(np.column_stack([vertices[n] for n in names]), device='cuda', dtype=torch.float32)

    xyz = fields('xyz')
    quat = torch.nn.functional.normalize(fields(f'rot_{i}' for i in range(4)))
    scale = fields(f'scale_{i}' for i in range(3)).exp()
    opacity = fields(['opacity']).flatten().sigmoid()
    colors = fields(f'f_dc_{i}' for i in range(3))[:, None, :]
    rest = sorted((n for n in vertices.dtype.names if n.startswith('f_rest_')), key=lambda n: int(n[7:]))
    if rest:
        # Standard Gaussian PLY stores the non-DC SH coefficients channel first.
        sh = fields(rest).reshape(len(vertices), 3, -1).transpose(1, 2)
        colors = torch.cat((colors, sh), dim=1)
    return xyz, quat, scale, opacity, colors


def render(model, cameras, output):
    import torch
    from train_3dgut import configure_runtime
    configure_runtime()
    import gsplat

    width, height = 864, 594
    with torch.inference_mode():
        splats = load_splats(model)
        degree = math.isqrt(splats[-1].shape[1]) - 1
        for index, camera in enumerate(cameras):
            view, k = camera_matrices(camera, width, height)
            # A single rasterization supplies both layers. Never mix camera poses.
            frame, alpha, _ = gsplat.rasterization(
                *splats, viewmats=torch.from_numpy(view[None]).cuda(), Ks=torch.from_numpy(k[None]).cuda(),
                width=width, height=height, sh_degree=degree, packed=False, near_plane=.05, render_mode='RGB+ED')
            rgbd = frame[0].cpu().numpy()
            color = np.rint(rgbd[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
            normal = surface_normals(rgbd[:, :, 3], alpha[0, :, :, 0].cpu().numpy(), k)
            if not normal.any():
                raise ValueError(f'No visible surface in preview {index}')
            for layer, image in [('color', color), ('normal', normal)]:
                path = output / f'{index}-{layer}.webp'
                if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 91]):
                    raise OSError(f'Could not save {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cameras', type=json.loads, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.model, args.cameras, args.output)
