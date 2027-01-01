#!/usr/bin/env python3
"""Colour a point cloud from the exported virtual views using the final (post-BA) camera poses.

Replaces the pre-BA single-observation fisheye colouring for production:

- Poses: ``sparse/0/images.txt`` after multi-camera BA and coordinate normalization, so the
  cloud must be in the same (model) frame. ``--transform`` maps another frame into it.
- Visibility: per-view z-buffer on a coarse pixel grid with a 3x3 minimum, as before.
- Fusion: every point keeps its ``top_k`` best observations (score = view-centre falloff /
  range^2). The final colour is the score-weighted mean of the observations that lie within
  ``outlier_tolerance`` of the per-channel median, which suppresses occluders, specular
  highlights and single misregistered views instead of trusting one image.
- Exposure: optional per-native-exposure RGB gains, solved against the first fused colours,
  bring all observations to a common exposure before the final fusion.
- Masks: pixels marked 255 in ``<mask_dir>/<image name>.png`` are never sampled.

Runs on CUDA when available (CPU fallback); millions of points x thousands of views are fine.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

SCHEMA = 'scanner_view_color_v1'


def read_cameras(path: Path) -> dict[int, dict]:
    cameras = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or line.startswith('#'):
            continue
        if fields[1] != 'PINHOLE':
            raise ValueError(f'Expected PINHOLE virtual views, got {fields[1]}')
        w, h = int(fields[2]), int(fields[3])
        fx, fy, cx, cy = map(float, fields[4:8])
        cameras[int(fields[0])] = dict(w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy)
    return cameras


def read_images(path: Path) -> list[dict]:
    from scipy.spatial.transform import Rotation
    views = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if line.startswith('#') or len(fields) != 10 or '.' not in fields[9]:
            continue
        qw, qx, qy, qz = map(float, fields[1:5])
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c[:3, 3] = list(map(float, fields[5:8]))
        views.append(dict(name=fields[9], camera_id=int(fields[8]), w2c=w2c))
    if not views:
        raise ValueError(f'No image poses in {path}')
    return views


def exposure_groups(export: Path, views: list[dict]) -> np.ndarray:
    """Index of the native exposure each view came from (all virtual crops of one image share it)."""
    source = export / 'info/depth_source.json'
    stamps = {}
    if source.is_file():
        for frame in json.loads(source.read_text()).get('frames', []):
            if 'image_timestamp' in frame:
                side = 'left' if '_left_' in frame['image'] else 'right' if '_right_' in frame['image'] else ''
                stamps[frame['image']] = f"{side}@{frame['image_timestamp']:.6f}"
    keys = [stamps.get(v['name'], v['name']) for v in views]
    _, index = np.unique(keys, return_inverse=True)
    return index


class ViewColorizer:
    def __init__(self, xyz: np.ndarray, *, top_k: int = 0, device: str | None = None,
                 cell_px: int = 4, depth_tolerance_m: float = .08, relative_tolerance: float = .01,
                 min_depth_m: float = .2, max_depth_m: float = 60.):
        import torch
        self.torch = torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        xyz = np.asarray(xyz, np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError('Expected nonempty finite XYZ')
        if top_k < 0 or cell_px < 1:
            raise ValueError('top_k must be >= 0 (0 = weighted mean of all views); cell_px positive')
        # Centre for float32 precision; poses are shifted accordingly.
        self.center = xyz.mean(0)
        self.xyz = torch.as_tensor(xyz - self.center, dtype=torch.float32, device=device)
        n = len(xyz)
        self.k = top_k
        if top_k:
            self.score = torch.zeros((n, top_k), device=device)
            self.color = torch.zeros((n, top_k, 3), dtype=torch.float16, device=device)
            self.source = torch.full((n, top_k), -1, dtype=torch.int32, device=device)
        else:
            self.weight = torch.zeros(n, device=device)
            self.total = torch.zeros((n, 3), device=device)
        self.reference = None        # fused colours used to measure per-view exposure
        self.view_gain = {}
        self.cell = cell_px
        self.abs_tol, self.rel_tol = depth_tolerance_m, relative_tolerance
        self.zmin, self.zmax = min_depth_m, max_depth_m

    def observe(self, image_rgb: np.ndarray, camera: dict, w2c: np.ndarray, view_index: int,
                mask: np.ndarray | None = None, gain=None) -> int:
        """Add one view. ``gain`` (RGB) rescales its samples; with ``self.reference`` set the
        view's exposure gain against the reference is measured instead of accumulating."""
        torch = self.torch
        h, w = camera['h'], camera['w']
        if image_rgb.shape[:2] != (h, w):
            raise ValueError('Image size differs from camera model')
        R = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=self.device)
        t = torch.as_tensor(w2c[:3, :3] @ self.center + w2c[:3, 3], dtype=torch.float32, device=self.device)
        p = self.xyz @ R.T + t
        z = p[:, 2]
        u = camera['fx'] * p[:, 0] / z.clamp_min(1e-6) + camera['cx']
        v = camera['fy'] * p[:, 1] / z.clamp_min(1e-6) + camera['cy']
        ok = (z > self.zmin) & (z < self.zmax) & (u >= 0) & (u <= w - 1.001) & (v >= 0) & (v <= h - 1.001)
        idx = torch.nonzero(ok).squeeze(1)
        if not len(idx):
            return 0
        u, v, z = u[idx], v[idx], z[idx]
        gw, gh = (w + self.cell - 1) // self.cell, (h + self.cell - 1) // self.cell
        cell = (v / self.cell).long() * gw + (u / self.cell).long()
        zbuf = torch.full((gh * gw,), float('inf'), device=self.device)
        zbuf.scatter_reduce_(0, cell, z, reduce='amin')
        near = -torch.nn.functional.max_pool2d(-zbuf.view(1, 1, gh, gw), 3, 1, 1).view(-1)
        visible = z <= near[cell] + torch.clamp(self.rel_tol * z, min=self.abs_tol)
        idx, u, v, z = idx[visible], u[visible], v[visible], z[visible]
        image = torch.as_tensor(image_rgb, device=self.device)
        if mask is not None:
            keep = ~torch.as_tensor(mask, device=self.device)[v.round().long(), u.round().long()]
            idx, u, v, z = idx[keep], u[keep], v[keep], z[keep]
        if not len(idx):
            return 0
        x0, y0 = u.floor().long(), v.floor().long()
        dx, dy = (u - x0)[:, None], (v - y0)[:, None]
        img = image.float()
        sample = ((1 - dy) * ((1 - dx) * img[y0, x0] + dx * img[y0, x0 + 1])
                  + dy * ((1 - dx) * img[y0 + 1, x0] + dx * img[y0 + 1, x0 + 1]))
        # Prefer the view centre (less interpolation blur, vignetting) and close range.
        r_norm = torch.sqrt(((u - camera['cx']) / camera['fx']) ** 2 + ((v - camera['cy']) / camera['fy']) ** 2)
        cos_axis = 1 / torch.sqrt(1 + r_norm ** 2)
        rng = z / cos_axis
        score = cos_axis ** 4 / rng.clamp_min(1.) ** 2
        if self.reference is not None:
            ref = self.reference[idx]
            ok = (sample.amin(1) > 8) & (sample.amax(1) < 247) & (ref.amin(1) > 8)
            if int(ok.sum()) >= 200:
                self.view_gain[view_index] = torch.median(torch.log(ref[ok] / sample[ok]), 0).values.cpu().numpy()
            return int(len(idx))
        if gain is not None:
            sample = sample * torch.as_tensor(gain, dtype=torch.float32, device=self.device)
        if not self.k:
            self.weight.index_add_(0, idx, score)
            self.total.index_add_(0, idx, sample * score[:, None])
            return int(len(idx))
        # Merge into the per-point top-k.
        s = torch.cat([self.score[idx], score[:, None]], 1)
        c = torch.cat([self.color[idx], sample.half()[:, None]], 1)
        src = torch.cat([self.source[idx], torch.full((len(idx), 1), view_index, dtype=torch.int32, device=self.device)], 1)
        order = torch.argsort(s, 1, descending=True)[:, :self.k]
        self.score[idx] = torch.gather(s, 1, order)
        self.color[idx] = torch.gather(c, 1, order[..., None].expand(-1, -1, 3))
        self.source[idx] = torch.gather(src, 1, order)
        return int(len(idx))

    def fuse(self, gains: np.ndarray | None = None, outlier_tolerance: float = 30.) -> tuple[np.ndarray, np.ndarray]:
        """Robust weighted mean; returns (rgb uint8, observed bool)."""
        torch = self.torch
        if not self.k:
            observed = self.weight > 0
            rgb = self.total / self.weight.clamp_min(1e-12)[:, None]
            return rgb.clamp(0, 255).round().byte().cpu().numpy(), observed.cpu().numpy()
        valid = self.source >= 0
        color = self.color.float()
        if gains is not None:
            g = torch.as_tensor(gains, dtype=torch.float32, device=self.device)
            color = color * g[self.source.clamp_min(0).long()]
        big = torch.where(valid[..., None], color, torch.full_like(color, float('nan')))
        median = torch.nanmedian(big, dim=1).values
        close = valid & ((color - median[:, None]).abs().amax(-1) <= outlier_tolerance)
        close |= valid & ~close.any(1, keepdim=True)          # all disagree: keep them all
        w = self.score * close
        rgb = (color * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-12)
        observed = valid.any(1)
        return rgb.clamp(0, 255).round().byte().cpu().numpy(), observed.cpu().numpy()

    def exposure_gains(self, groups: np.ndarray, rgb: np.ndarray, iterations: int = 1) -> np.ndarray:
        """Per-group RGB gain mapping each exposure onto the fused colours (median ratio)."""
        torch = self.torch
        group_of_view = torch.as_tensor(groups, device=self.device).long()
        valid = self.source >= 0
        target = torch.as_tensor(rgb, device=self.device).float()[:, None].expand(-1, self.k, -1)[valid]
        observed = self.color.float()[valid]
        group = group_of_view[self.source[valid].long()]
        bright = (observed.min(-1).values > 8) & (observed.max(-1).values < 247) & (target.min(-1).values > 8)
        n_groups = int(groups.max()) + 1
        gains = np.ones((n_groups, 3), np.float32)
        ratio = torch.log(target[bright] / observed[bright])
        gidx = group[bright]
        for g in range(n_groups):
            r = ratio[gidx == g]
            if len(r) >= 200:
                gains[g] = torch.exp(torch.median(r, 0).values).cpu().numpy()
        # Anchor the global level: geometric mean gain of 1.
        gains /= np.exp(np.log(gains).mean(0))
        return np.clip(gains, .5, 2.)


def colorize(export: Path, xyz: np.ndarray, *, mask_dir: Path | None = None, top_k: int = 0,
             exposure: bool = True, views_filter=None, workers: int = 8, device: str | None = None,
             progress: bool = True) -> dict:
    cameras = read_cameras(export / 'sparse/0/cameras.txt')
    views = read_images(export / 'sparse/0/images.txt')
    if views_filter is not None:
        views = [v for v in views if views_filter(v['name'])]
    groups = exposure_groups(export, views)
    colorizer = ViewColorizer(xyz, top_k=top_k, device=device)

    def load(view):
        bgr = cv2.imread(str(export / 'images' / view['name']), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read image {view['name']}")
        mask = None
        if mask_dir is not None:
            path = mask_dir / Path(view['name']).with_suffix('.png')
            if path.is_file():
                m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if m.shape != bgr.shape[:2]:
                    m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = m > 127
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mask

    started = time.perf_counter()
    samples, masked_views = 0, 0

    def run_pass(gains=None):
        nonlocal samples, masked_views
        with ThreadPoolExecutor(workers) as pool:
            for i, (view, (image, mask)) in enumerate(zip(views, pool.map(load, views))):
                if gains is None and colorizer.reference is None:
                    masked_views += mask is not None and bool(mask.any())
                g = None if gains is None else gains[groups[i]]
                n = colorizer.observe(image, cameras[view['camera_id']], view['w2c'], i, mask, g)
                if colorizer.reference is None and gains is None:
                    samples += n
                if progress and (i + 1) % 500 == 0:
                    print(f'view colour: {i + 1}/{len(views)} views', flush=True)

    run_pass()
    rgb, observed = colorizer.fuse()
    gains = None
    if exposure and top_k:
        gains = colorizer.exposure_gains(groups, rgb)
        rgb, observed = colorizer.fuse(gains[groups])
    elif exposure:
        torch = colorizer.torch
        colorizer.reference = torch.as_tensor(rgb, device=colorizer.device).float()
        run_pass()
        colorizer.reference = None
        n_groups = int(groups.max()) + 1
        logs = [[] for _ in range(n_groups)]
        for i, g in colorizer.view_gain.items():
            logs[groups[i]].append(g)
        gains = np.ones((n_groups, 3), np.float32)
        for g, values in enumerate(logs):
            if values:
                gains[g] = np.exp(np.mean(values, 0))
        gains /= np.exp(np.log(gains).mean(0))
        gains = np.clip(gains, .5, 2.)
        colorizer.weight.zero_(); colorizer.total.zero_()
        run_pass(gains)
        rgb, observed = colorizer.fuse()
    return dict(rgb=rgb, observed=observed, report=dict(
        schema=SCHEMA, views=len(views), native_exposures=int(groups.max()) + 1, points=len(xyz),
        colored_points=int(observed.sum()), coverage=float(observed.mean()), samples=samples, top_k=top_k,
        exposure_normalization=bool(exposure),
        exposure_gain_range=[float(gains.min()), float(gains.max())] if gains is not None else None,
        masks=str(mask_dir) if mask_dir else None, masked_views=int(masked_views), device=colorizer.device,
        seconds=round(time.perf_counter() - started, 1),
        pose_source='sparse/0/images.txt (final, post-BA)',
        fusion=('score-weighted mean of all visible views' if not top_k else
                f'robust mean of the {top_k} best-scored observations')))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(xyz, rgb or None, PLY vertex array or None) from a PLY or a PCL binary PCD."""
    if path.suffix.lower() == '.pcd':
        with path.open('rb') as stream:
            header = {}
            while True:
                key, _, value = stream.readline().decode('ascii').strip().partition(' ')
                header[key.upper()] = value
                if key.upper() == 'DATA':
                    break
            if header['DATA'] != 'binary':
                raise ValueError('Expected binary PCD')
            fields, sizes, types = header['FIELDS'].split(), header['SIZE'].split(), header['TYPE'].split()
            dtype = np.dtype([(f, {'F': '<f', 'U': '<u', 'I': '<i'}[t] + s) for f, s, t in zip(fields, sizes, types)])
            data = np.fromfile(stream, dtype=dtype, count=int(header['POINTS']))
        xyz = np.column_stack([data['x'], data['y'], data['z']]).astype(np.float64)
        return xyz, None, None
    vertices = PlyData.read(str(path))['vertex'].data
    xyz = np.column_stack([vertices[a] for a in 'xyz']).astype(np.float64)
    rgb = (np.column_stack([vertices[c] for c in ('red', 'green', 'blue')])
           if 'red' in vertices.dtype.names else None)
    return xyz, rgb, vertices


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, base=None) -> None:
    if base is not None:
        dtype = [(n, base.dtype.fields[n][0]) for n in base.dtype.names if n not in ('red', 'green', 'blue')]
        dtype += [(c, 'u1') for c in ('red', 'green', 'blue')]
        out = np.empty(len(base), dtype=dtype)
        for n in base.dtype.names:
            if n not in ('red', 'green', 'blue'):
                out[n] = base[n]
    else:
        out = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        for i, a in enumerate('xyz'):
            out[a] = xyz[:, i]
    for i, c in enumerate(('red', 'green', 'blue')):
        out[c] = rgb[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.ply', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        PlyData([PlyElement.describe(out, 'vertex')], text=False, byte_order='<').write(str(staged))
        staged.chmod(0o644)
        staged.replace(path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True, help='PLY or binary PCD point cloud')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transform', help="4x4 input->model matrix: JSON file with 'original_to_output', or 'coordinate_frame'")
    parser.add_argument('--mask-dir', type=Path)
    parser.add_argument('--top-k', type=int, default=0, help='0 (default): weighted mean of every visible view; k>0: robust fusion of the k best')
    parser.add_argument('--no-exposure', action='store_true')
    parser.add_argument('--keep-unobserved', action='store_true',
                        help='Keep points no view sees (with their input colour, or grey); default drops them only for PCD input')
    parser.add_argument('--drop-unobserved', action='store_true', help='Also drop unseen points for PLY input')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    xyz, rgb_in, base = read_points(args.input)
    if args.transform:
        path = args.export / 'info/coordinate_frame.json' if args.transform == 'coordinate_frame' else Path(args.transform)
        T = np.asarray(json.loads(path.read_text())['original_to_output'], np.float64)
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
        if base is not None:
            raise ValueError('--transform is only supported for PCD input (PLY attributes would be stale)')
    result = colorize(args.export, xyz, mask_dir=args.mask_dir, top_k=args.top_k, exposure=not args.no_exposure)
    rgb, observed = result['rgb'], result['observed']
    if rgb_in is not None:
        rgb[~observed] = rgb_in[~observed]
    else:
        rgb[~observed] = 128
    keep = slice(None)
    if (base is None and not args.keep_unobserved) or args.drop_unobserved:
        keep = observed
    write_ply(args.output, xyz[keep], rgb[keep], None if base is None else base[keep])
    report = dict(result['report'], input=str(args.input.resolve()), input_sha256=_sha256(args.input),
                  output=str(args.output.resolve()), frame='model (export/sparse/0 coordinates)',
                  written_points=int(np.count_nonzero(observed) if (base is None and not args.keep_unobserved) or args.drop_unobserved else len(xyz)),
                  transform=args.transform)
    (args.report or args.output.with_suffix('.color.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
