#!/usr/bin/env python3
"""Per-image ignore masks for 3DGS training and point-cloud colouring.

One 8-bit PNG per image under ``<output>/`` (``<image stem>.png``, 255 = ignore pixel) plus
``manifest.json``. Categories (``--categories``):

- ``dynamic``  every detected person / vehicle / animal (torchvision COCO Mask R-CNN v2).
               This is the original behaviour; static seated people are masked too.
- ``moving``   detected people/objects that actually move. Each instance is located in 3D
               from the LiDAR scan recorded at that image's time (``export/depths``); an
               instance is *static* when another detection lies within ``--static-radius`` of
               it at least ``--static-gap`` seconds earlier or later, otherwise *moving*.
               Instances without LiDAR support are treated as moving (conservative).
- ``operator`` the person carrying the scanner: a detection closer than ``--operator-depth``
               or, because the LiDAR blind zone hides the body, a detection touching the image
               border without any LiDAR return inside it.
- ``glass``    windows, glass partitions and mirrors (SegFormer-B5 ADE20K: windowpane,
               mirror, screen door). Their appearance is reflection/view dependent.

``moving``/``operator`` need ``--export`` (image timestamps, LiDAR scans and poses).
Masks only remove supervision; they never delete points from the initialization cloud.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

# COCO category ids (torchvision numbering) that can move during a capture. 'train', 'bird' and
# farm animals are excluded: on indoor scans they fire on elevator doors, glossy corridors and
# wall fixtures.
DYNAMIC = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 8: 'truck', 17: 'cat', 18: 'dog'}
GLASS_ADE = {8: 'windowpane', 27: 'mirror', 58: 'screen door'}
SEGFORMER = 'nvidia/segformer-b5-finetuned-ade-640-640'
SCHEMA = 'scanner_dynamic_masks_v2'
CATEGORIES = ('dynamic', 'moving', 'operator', 'glass')


def list_images(images: Path, names: list[str] | None) -> list[str]:
    if names is not None:
        return names
    return sorted(p.relative_to(images).as_posix() for p in images.rglob('*')
                  if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))


def build_model(device: str):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=.05).eval().to(device)
    return model, weights, torch


class LidarContext:
    """Image time and LiDAR points (world frame) for an exported image."""

    def __init__(self, export: Path):
        from scipy.spatial.transform import Rotation
        self.export = export
        frames = json.loads((export / 'info/depth_source.json').read_text())['frames']
        self.frames = {f['image']: f for f in frames}
        self.lidar_w2l = {}
        for line in (export / 'sparse/0/depths.txt').read_text().splitlines():
            f = line.split()
            if line.startswith('#') or len(f) != 10:
                continue
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([float(f[2]), float(f[3]), float(f[4]), float(f[1])]).as_matrix()
            T[:3, 3] = list(map(float, f[5:8]))
            self.lidar_w2l[f[9]] = T
        self.cameras, self.w2c = {}, {}
        for line in (export / 'sparse/0/cameras.txt').read_text().splitlines():
            f = line.split()
            if f and not line.startswith('#'):
                self.cameras[int(f[0])] = tuple(map(float, f[4:8]))
        for line in (export / 'sparse/0/images.txt').read_text().splitlines():
            f = line.split()
            if line.startswith('#') or len(f) != 10:
                continue
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([float(f[2]), float(f[3]), float(f[4]), float(f[1])]).as_matrix()
            T[:3, 3] = list(map(float, f[5:8]))
            self.w2c[f[9]] = (T, int(f[8]))
        # Deskewed scans (world pose per scan) give denser support than the single scan per image.
        self.scans = []
        index = export / 'info/deskewed_scans/scans.txt'
        if index.is_file():
            for line in index.read_text().splitlines():
                f = line.split()
                if len(f) != 11:
                    continue
                T = np.eye(4)
                T[:3, :3] = Rotation.from_quat(list(map(float, f[5:9]))).as_matrix()
                T[:3, 3] = list(map(float, f[2:5]))
                self.scans.append((float(f[1]), T, f[10]))
        self.scan_times = np.array([s[0] for s in self.scans])
        self._cache = {}
        self._map = None

    def map_points(self, name: str, size: tuple[int, int], cell: int = 4):
        """Visible points of the accumulated LiDAR map (z-buffered), same layout as ``points``.

        Covers detections outside the instantaneous LiDAR field of view. Static objects are in
        the map; a moving person leaves only sparse trails, so the visible map surface inside
        the mask is mostly background and its location changes between detections.
        """
        if self._map is None:
            raw = self.export.parent / 'point_clouds/all_raw_points.pcd'
            frame = self.export / 'info/coordinate_frame.json'
            if not raw.is_file():
                self._map = np.zeros((0, 3))
            else:
                from colorize_cloud_views import read_points
                xyz, _, _ = read_points(raw)
                if frame.is_file():
                    T = np.asarray(json.loads(frame.read_text())['original_to_output'])
                    xyz = xyz @ T[:3, :3].T + T[:3, 3]
                keys = np.floor(xyz / .03).astype(np.int64)
                _, first = np.unique(keys, axis=0, return_index=True)
                self._map = xyz[first]
        if not len(self._map) or name not in self.w2c:
            return None
        w2c, camera_id = self.w2c[name]
        cam = self._map @ w2c[:3, :3].T + w2c[:3, 3]
        fx, fy, cx, cy = self.cameras[camera_id]
        ok = cam[:, 2] > .1
        cam, world = cam[ok], self._map[ok]
        u = (fx * cam[:, 0] / cam[:, 2] + cx) * size[0] / (2 * cx + 1)
        v = (fy * cam[:, 1] / cam[:, 2] + cy) * size[1] / (2 * cy + 1)
        ok = (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])
        u, v, z, world = u[ok].astype(int), v[ok].astype(int), cam[ok, 2], world[ok]
        gw, gh = (size[0] + cell - 1) // cell, (size[1] + cell - 1) // cell
        key = (v // cell) * gw + u // cell
        zbuf = np.full(gw * gh, np.inf)
        np.minimum.at(zbuf, key, z)
        near = cv2.erode(zbuf.reshape(gh, gw).astype(np.float32), np.ones((3, 3), np.uint8)).reshape(-1)
        vis = z <= near[key] + np.maximum(.08, .01 * z)
        return u[vis], v[vis], z[vis], world[vis]

    def _scan(self, i):
        if i not in self._cache:
            from plyfile import PlyData
            t, T, name = self.scans[i]
            v = PlyData.read(str(self.export / 'info/deskewed_scans' / name))['vertex'].data
            local = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = local @ T[:3, :3].T + T[:3, 3]
        return self._cache[i]

    def time(self, name: str) -> float | None:
        frame = self.frames.get(name)
        return None if frame is None else float(frame['image_timestamp'])

    def points(self, name: str, size: tuple[int, int], window: float = .3):
        """(u, v, z_camera, world_xyz) of LiDAR points near the image time, at ``size`` = (w, h).

        Uses all deskewed scans ending within ``window`` seconds of the image (several MID-360
        scans fill the non-repetitive pattern); falls back to the image's own scan.
        """
        from plyfile import PlyData
        frame = self.frames.get(name)
        if frame is None or name not in self.w2c:
            return None
        t = float(frame['image_timestamp'])
        chunks = []
        if len(self.scans):
            for i in np.flatnonzero(np.abs(self.scan_times - t) <= window):
                chunks.append(self._scan(int(i)))
        if not chunks and frame['depth'] in self.lidar_w2l:
            v = PlyData.read(str(self.export / 'depths' / frame['depth']))['vertex'].data
            local = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
            l2w = np.linalg.inv(self.lidar_w2l[frame['depth']])
            chunks.append(local @ l2w[:3, :3].T + l2w[:3, 3])
        if not chunks:
            return None
        world = np.concatenate(chunks)
        w2c, camera_id = self.w2c[name]
        cam = world @ w2c[:3, :3].T + w2c[:3, 3]
        fx, fy, cx, cy = self.cameras[camera_id]
        ok = cam[:, 2] > .1
        cam, world = cam[ok], world[ok]
        sx = size[0] / (2 * cx + 1)
        sy = size[1] / (2 * cy + 1)
        u = (fx * cam[:, 0] / cam[:, 2] + cx) * sx
        v_ = (fy * cam[:, 1] / cam[:, 2] + cy) * sy
        ok = (u >= 0) & (u < size[0]) & (v_ >= 0) & (v_ < size[1])
        return u[ok].astype(int), v_[ok].astype(int), cam[ok, 2], world[ok]


def confirm_operator(instances: list[dict], lidar: 'LidarContext', *, grid=(48, 64),
                     min_frequency: float = .03, min_overlap: float = .3) -> None:
    """Keep operator candidates that sit where candidates recur in the same virtual camera.

    The operator moves with the scanner, so their body occupies the same image region of a
    given virtual camera across many frames; a person seated below the LiDAR view does not.
    """
    per_camera, frames = {}, {}
    for name, (_, camera_id) in lidar.w2c.items():
        frames[camera_id] = frames.get(camera_id, 0) + 1
    for inst in instances:
        if not inst['operator']:
            continue
        camera_id = lidar.w2c[inst['image']][1]
        small = cv2.resize(inst['mask'].astype(np.float32), grid[::-1], interpolation=cv2.INTER_AREA) > .5
        inst['_small'] = small
        per_camera[camera_id] = per_camera.get(camera_id, 0) + small
    for inst in instances:
        if not inst['operator']:
            continue
        camera_id = lidar.w2c[inst['image']][1]
        hot = per_camera[camera_id] / max(frames.get(camera_id, 1), 1) >= min_frequency
        small = inst.pop('_small')
        inst['operator'] = bool(small.any() and (small & hot).sum() / small.sum() >= min_overlap)


def classify(instances: list[dict], *, static_radius: float, static_gap: float) -> None:
    """Mark each located instance static/moving using detections at other times."""
    located = [i for i in instances if i['center'] is not None and i['time'] is not None and not i['operator']]
    if located:
        centers = np.array([i['center'] for i in located])
        times = np.array([i['time'] for i in located])
        from scipy.spatial import cKDTree
        tree = cKDTree(centers)
        for i, inst in enumerate(located):
            near = tree.query_ball_point(centers[i], static_radius)
            inst['static'] = bool(np.any(np.abs(times[near] - times[i]) >= static_gap))
    for inst in instances:
        inst.setdefault('static', False)



def generate(images: Path, output: Path, *, names: list[str] | None = None, score: float = .5,
             max_instance_fraction: float = .3, categories=('dynamic',), export: Path | None = None,
             operator_depth: float = 1.0, static_radius: float = .5, static_gap: float = 3.,
             max_side: int = 1333, dilate_px: int = 12, glass_dilate_px: int = 6, batch: int = 4,
             device: str = 'cuda', workers: int = 6, stride: int = 1) -> dict:
    categories = tuple(categories)
    unknown = set(categories) - set(CATEGORIES)
    if unknown or not categories:
        raise ValueError(f'Unknown mask categories: {sorted(unknown)}')
    if {'moving', 'operator'} & set(categories) and export is None:
        raise ValueError('moving/operator masks need --export (LiDAR scans and image times)')
    names = list_images(images, names)[::stride]
    if not names:
        raise ValueError(f'No images under {images}')
    output.mkdir(parents=True, exist_ok=True)
    want_objects = bool({'dynamic', 'moving', 'operator'} & set(categories))
    lidar = LidarContext(export) if export is not None and {'moving', 'operator'} & set(categories) else None
    started = time.time()

    def load(name):
        bgr = cv2.imread(str(images / name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Cannot read {images / name}')
        h, w = bgr.shape[:2]
        f = min(1., max_side / max(h, w))
        small = cv2.resize(bgr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else bgr
        return name, (h, w), np.ascontiguousarray(small[:, :, ::-1])

    # ---- pass 1: object instances --------------------------------------------------------------
    instances, sizes = [], {}
    if want_objects:
        model, _, torch = build_model(device)
        with ThreadPoolExecutor(workers) as pool, torch.inference_mode():
            pending, done = [], 0
            for item in pool.map(load, names):
                pending.append(item)
                if len(pending) < batch and done + len(pending) < len(names):
                    continue
                tensors = [torch.from_numpy(rgb).to(device).permute(2, 0, 1).float() / 255 for _, _, rgb in pending]
                for (name, (h, w), rgb), res in zip(pending, model(tensors)):
                    sizes[name] = (h, w)
                    keep = (res['scores'] >= score) & torch.tensor([int(l) in DYNAMIC for l in res['labels']],
                                                                   device=device, dtype=torch.bool)
                    masks = res['masks'][keep, 0] > .5
                    labels = [DYNAMIC[int(l)] for l in res['labels'][keep]]
                    pts = lidar.points(name, (rgb.shape[1], rgb.shape[0])) if lidar is not None else None
                    for m, label in zip(masks.cpu().numpy(), labels):
                        fraction = float(m.mean())
                        ys, xs = np.nonzero(m)
                        touches = bool(xs.min() <= 2 or ys.min() <= 2 or xs.max() >= m.shape[1] - 3 or ys.max() >= m.shape[0] - 3)
                        center, depth, support = None, None, 0
                        if pts is not None:
                            inside = m[pts[1], pts[0]]
                            support = int(inside.sum())
                            if support >= 8:
                                depth = float(np.median(pts[2][inside]))
                                center = np.median(pts[3][inside], 0).tolist()
                            elif 'moving' in categories:
                                # Outside the instantaneous LiDAR view: locate on the accumulated map.
                                mp = lidar.map_points(name, (rgb.shape[1], rgb.shape[0]))
                                if mp is not None:
                                    hit = m[mp[1], mp[0]]
                                    if hit.sum() >= 8:
                                        center = np.median(mp[3][hit], 0).tolist()
                        operator = (label == 'person' and lidar is not None
                                    and ((depth is not None and depth < operator_depth)
                                         or (support == 0 and touches and fraction > .02)))
                        instances.append(dict(image=name, label=label, mask=m, fraction=fraction, touches=touches,
                                              time=lidar.time(name) if lidar is not None else None,
                                              center=center, depth=depth, lidar_support=support, operator=operator))
                done += len(pending)
                pending = []
                if done % 400 < batch:
                    print(json.dumps(dict(stage='objects', completed=done, total=len(names),
                                          seconds=round(time.time() - started, 1))), flush=True)
        if {'moving', 'operator'} & set(categories):
            if 'operator' in categories:
                confirm_operator(instances, lidar)
            classify(instances, static_radius=static_radius, static_gap=static_gap)
        del model
        torch.cuda.empty_cache() if device.startswith('cuda') else None

    # ---- pass 2: glass (semantic) + write ------------------------------------------------------
    seg = None
    if 'glass' in categories:
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        processor = SegformerImageProcessor.from_pretrained(SEGFORMER)
        seg = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER).to(device).eval()
        glass_ids = torch.tensor(sorted(GLASS_ADE), device=device)
    by_image: dict[str, list[dict]] = {}
    for inst in instances:
        by_image.setdefault(inst['image'], []).append(inst)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2) if dilate_px else None
    gkernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * glass_dilate_px + 1,) * 2) if glass_dilate_px else None
    frames, counts = [], {c: 0 for c in categories}

    def glass_mask(names_batch):
        import torch
        rgbs = [cv2.cvtColor(cv2.imread(str(images / n)), cv2.COLOR_BGR2RGB) for n in names_batch]
        x = processor(images=rgbs, return_tensors='pt').to(device)
        with torch.inference_mode():
            logits = seg(**x).logits
        out = []
        for rgb, lg in zip(rgbs, logits):
            label = torch.nn.functional.interpolate(lg[None], size=rgb.shape[:2], mode='bilinear').argmax(1)[0]
            out.append((torch.isin(label, glass_ids).cpu().numpy(), rgb.shape[:2]))
        return out

    for start in range(0, len(names), batch):
        chunk = names[start:start + batch]
        glass = glass_mask(chunk) if seg is not None else [None] * len(chunk)
        for name, g in zip(chunk, glass):
            if name in sizes:
                h, w = sizes[name]
            elif g is not None:
                h, w = g[1]
            else:
                h, w = cv2.imread(str(images / name), cv2.IMREAD_GRAYSCALE).shape
            mask = np.zeros((h, w), np.uint8)
            parts = {}
            for inst in by_image.get(name, []):
                take = None
                if 'operator' in categories and inst['operator']:
                    take = 'operator'
                elif 'dynamic' in categories and inst['fraction'] <= max_instance_fraction:
                    take = 'dynamic'
                elif 'moving' in categories and not inst['static'] and not inst['operator'] and inst['fraction'] <= max_instance_fraction:
                    take = 'moving'
                if take is None:
                    continue
                m = cv2.resize(inst['mask'].astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
                if kernel is not None:
                    m = cv2.dilate(m, kernel)
                mask |= m
                parts[take] = parts.get(take, 0) + 1
            if g is not None and g[0].any():
                m = g[0].astype(np.uint8) * 255
                if gkernel is not None:
                    m = cv2.dilate(m, gkernel)
                mask |= m
                parts['glass'] = 1
            for k, v in parts.items():
                counts[k] += v
            dest = output / Path(name).with_suffix('.png')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dest), mask):
                raise OSError(f'Cannot write {dest}')
            frames.append(dict(image=name, mask=dest.relative_to(output).as_posix(),
                               masked_fraction=round(float(np.count_nonzero(mask)) / mask.size, 6), parts=parts,
                               objects=[dict(label=i['label'], fraction=round(i['fraction'], 4), static=i.get('static'),
                                             operator=i['operator'], depth=i['depth'], lidar_support=i['lidar_support'])
                                        for i in by_image.get(name, [])]))
        if len(frames) % 400 < batch:
            print(json.dumps(dict(stage='write', completed=len(frames), total=len(names),
                                  seconds=round(time.time() - started, 1))), flush=True)
    fractions = np.array([f['masked_fraction'] for f in frames])
    located = [i for i in instances if i['center'] is not None]
    manifest = dict(schema=SCHEMA, categories=list(categories),
                    models=dict(objects='torchvision maskrcnn_resnet50_fpn_v2 COCO_V1' if want_objects else None,
                                glass=SEGFORMER if seg is not None else None),
                    classes=sorted(set(DYNAMIC.values())), glass_classes=sorted(GLASS_ADE.values()),
                    score_threshold=score, max_instance_fraction=max_instance_fraction, inference_max_side=max_side,
                    dilate_px=dilate_px, glass_dilate_px=glass_dilate_px, stride=stride,
                    operator_depth_m=operator_depth, static_radius_m=static_radius, static_gap_s=static_gap,
                    images=len(frames), images_masked=int(np.count_nonzero(fractions)),
                    masked_pixel_fraction=dict(mean=float(fractions.mean()), max=float(fractions.max())),
                    instances=dict(total=len(instances), located=len(located),
                                   operator=sum(i['operator'] for i in instances),
                                   static=sum(bool(i.get('static')) for i in instances)),
                    masked_by_category=counts, seconds=round(time.time() - started, 1),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), frames=frames)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return {k: v for k, v in manifest.items() if k != 'frames'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--export', type=Path, help='Export directory (needed for moving/operator)')
    p.add_argument('--categories', default='dynamic', help=f'Comma list of {",".join(CATEGORIES)}')
    p.add_argument('--score', type=float, default=.5)
    p.add_argument('--max-instance-fraction', type=float, default=.3)
    p.add_argument('--operator-depth', type=float, default=1.0)
    p.add_argument('--static-radius', type=float, default=.5)
    p.add_argument('--static-gap', type=float, default=3.)
    p.add_argument('--dilate-px', type=int, default=12)
    p.add_argument('--glass-dilate-px', type=int, default=6)
    p.add_argument('--max-side', type=int, default=1333)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--stride', type=int, default=1, help='Process every Nth image (survey only)')
    a = p.parse_args()
    print(json.dumps(generate(a.images.resolve(), a.output.resolve(), score=a.score, max_side=a.max_side,
                              max_instance_fraction=a.max_instance_fraction,
                              categories=[c.strip() for c in a.categories.split(',') if c.strip()],
                              export=a.export.resolve() if a.export else None, operator_depth=a.operator_depth,
                              static_radius=a.static_radius, static_gap=a.static_gap,
                              dilate_px=a.dilate_px, glass_dilate_px=a.glass_dilate_px,
                              batch=a.batch, stride=a.stride), indent=2))


if __name__ == '__main__':
    main()
