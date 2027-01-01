"""Dense camera-Z cache rendered from a fused LiDAR cloud, for 3DGUT's completion-depth loss (code-v10, 2026-11-25).

User (2026-11-25): supervise depth densely from LiDAR. Our depth supervision so far is the COLMAP landmark cache (~400-570
pixels per image); 赛尔's rendered depth sits ~2 cm from the LiDAR everywhere, ours 4-15 cm (NOTES.md).

Per training view the cloud (e.g. the BA's 1 cm dense map) is rendered with gsplat as tiny isotropic Gaussians
(sigma = --sigma-factor x --spacing, opacity --opacity) so neighbouring points close the surface and nearer surfaces
occlude farther ones - a per-pixel z-buffer of points would let far walls leak through the gaps between points.
Three channels are accumulated: sum w z, sum w z^2, sum w. Kept pixels (`valid`):
- coverage: sum w >= --min-alpha;
- one layer: depth spread sqrt(E[z^2] - E[z]^2) <= max(--max-std, --max-std-rel x z) - rejects silhouettes / depth
  jumps (fore- and background mixed in one pixel), glass with returns from both sides, thin clutter;
- range: --min-depth < z < --max-depth (far content is left to the background layer);
- then eroded by --erode pixels (edge safety).
Output: a `scanner_gut_depth_cache_v1` directory (manifest.json + one npz per image with depth float16, valid, K, view)
readable by train_3dgut.py --completion-cache / --completion-weight / --completion-pixels.

  python build_lidar_depth.py --dataset DS/train --cloud cloud.ply --output DS/lidar-depth
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from colmap_io import parse_colmap_images_txt, _camera_c2w
from train_3dgut import configure_runtime, read_cameras


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='Training split (sparse/0/{images,cameras}.txt)')
    p.add_argument('--cloud', type=Path, required=True, help='Fused LiDAR cloud in the dataset frame (PLY)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scale', type=float, default=1.)
    p.add_argument('--spacing', type=float, default=.01, help='Point spacing of the cloud (m)')
    p.add_argument('--sigma-factor', type=float, default=.7)
    p.add_argument('--opacity', type=float, default=.99)
    p.add_argument('--min-alpha', type=float, default=.95)
    p.add_argument('--max-std', type=float, default=.02, help='Absolute depth-spread limit (m)')
    p.add_argument('--max-std-rel', type=float, default=.01, help='Relative depth-spread limit (x z)')
    p.add_argument('--min-depth', type=float, default=.2)
    p.add_argument('--max-depth', type=float, default=20.)
    p.add_argument('--erode', type=int, default=2)
    p.add_argument('--limit', type=int, default=0, help='Only the first N images (test)')
    args = p.parse_args()
    configure_runtime()
    from gsplat import rasterization
    from plyfile import PlyData

    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{args.output.name}.staging.', dir=str(args.output.parent)))
    try:
        _build_lidar_depth(args, staging, rasterization, PlyData)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _build_lidar_depth(args, staging, rasterization, PlyData):
    entries = parse_colmap_images_txt(args.dataset / 'sparse/0/images.txt')
    if args.limit:
        entries = entries[:args.limit]
    cameras = read_cameras(args.dataset / 'sparse/0/cameras.txt', args.scale)
    v = PlyData.read(str(args.cloud))['vertex'].data
    means = torch.tensor(np.stack([v[a] for a in 'xyz'], 1), dtype=torch.float32, device='cuda')
    n = len(means)
    quats = torch.zeros(n, 4, device='cuda'); quats[:, 0] = 1
    scales = torch.full((n, 3), args.spacing * args.sigma_factor, device='cuda')
    opac = torch.full((n,), args.opacity, device='cuda')
    identity = dict(cloud=str(args.cloud.resolve()), cloud_sha256=sha(args.cloud), points=n,
                    **{k: getattr(args, k) for k in ('spacing', 'sigma_factor', 'opacity', 'min_alpha', 'max_std', 'max_std_rel',
                                                       'min_depth', 'max_depth', 'erode')})
    print(json.dumps(dict(stage='start', images=len(entries), **identity)), flush=True)
    kernel = np.ones((3, 3), np.uint8)
    frames, futures, started = [], [], time.monotonic()

    def save(i, e, depth, valid, K, view):
        path = staging / f'{i:08d}.npz'
        np.savez_compressed(path, depth=depth, valid=valid, K=K, view=view)
        return dict(name=e['name'], file=path.name, sha256=sha(path), pixels=int(valid.sum()))

    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        for i, e in enumerate(entries):
            c = cameras[e['camera_id']]
            view = np.linalg.inv(_camera_c2w(e)).astype(np.float32)
            V = torch.tensor(view, device='cuda')
            z = means @ V[2, :3] + V[2, 3]
            colors = torch.stack([z, z * z, torch.ones_like(z)], 1)
            img, alpha, _ = rasterization(means, quats, scales, opac, colors, V[None],
                                          torch.tensor(c['K'], dtype=torch.float32, device='cuda')[None], c['w'], c['h'],
                                          sh_degree=None, packed=False, near_plane=args.min_depth, far_plane=200.,
                                          rasterize_mode='classic')
            img, a = img[0], alpha[0, ..., 0]
            safe = a.clamp_min(1e-6)
            ez, ez2 = img[..., 0] / safe, img[..., 1] / safe
            std = (ez2 - ez * ez).clamp_min(0).sqrt()
            ok = ((a >= args.min_alpha) & (ez > args.min_depth) & (ez < args.max_depth)
                  & (std <= torch.clamp(ez * args.max_std_rel, min=args.max_std)))
            valid = ok.cpu().numpy().astype(np.uint8)
            if args.erode:
                valid = cv2.erode(valid, kernel, iterations=args.erode)
            valid = valid.astype(bool)
            depth = np.where(valid, ez.cpu().numpy(), 0).astype(np.float16)
            futures.append(pool.submit(save, i, e, depth, valid, np.asarray(c['K']), view))
            if i % 100 == 0 or i + 1 == len(entries):
                print(json.dumps(dict(stage='render', completed=i + 1, total=len(entries), valid_pct=float(valid.mean() * 100),
                                      seconds=time.monotonic() - started)), flush=True)
        frames = [f.result() for f in futures]
    manifest = dict(schema='scanner_gut_depth_cache_v1', units='meters', depth_type='camera_z', kind='lidar-render',
                    scale=args.scale,
                    inputs={name: sha(args.dataset / 'sparse/0' / name) for name in ('images.txt', 'cameras.txt')},
                    identity=identity, frames=frames,
                    valid_pct_mean=float(np.mean([f['pixels'] for f in frames]) / (cameras[entries[0]['camera_id']]['w'] * cameras[entries[0]['camera_id']]['h']) * 100))
    (staging / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    staging.rename(args.output)
    print(json.dumps(dict(stage='done', output=str(args.output), images=len(frames), valid_pct_mean=manifest['valid_pct_mean'],
                          seconds=time.monotonic() - started)), flush=True)


if __name__ == '__main__':
    main()
