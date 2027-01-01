"""Remove see-through pixels from a LiDAR-render depth cache (trainer-staged-v15, 2026-12-04, user: "全都开始").

Why (all-data/NOTES.md "The see-through wall at the corner opposite the 1302 door" and "/goal: methods for wall / floor
holes"): where the dense LiDAR cloud has a hole (lower walls in the scanner's blind zone next to the path), the
LiDAR render shows the surface behind it, metres too far. 0.14 % of the valid pixels are such see-through targets
(LiDAR depth >= 0.3 m behind 赛尔's surface), and the completion / line-of-sight terms make the models transparent
there (r10 68 %, P11 44 % of those pixels). Image-space rules do not find them; the free space of the LiDAR does:
a target is trusted only if the camera's line of sight to it crosses space the LiDAR has seen empty.

Rule (prototype analysis/los_free_filter.py, scored on 809 training views against 赛尔: recall 85.7 % of the see-through
pixels, 0.35 % of the agreeing pixels removed): samples every 2 cm along the camera ray from 0.3 m to 15 cm before the
target; a sample is unobserved if its free-space voxel is not free AND the cloud is more than --cloud-gap away
(distance grid); the pixel is removed if its unobserved samples add up to >= --unobserved.

Speed: one ray per --block x --block pixel block, marched to the block's farthest valid target; s* = the distance at
which the block ray's unobserved length first reaches --unobserved. A pixel of the block is removed iff its own range
minus 15 cm exceeds s* (its samples then include those first --unobserved of unobserved space). Only `valid` changes;
depth, K, view are copied; the manifest keeps the cache schema with new hashes and a `see_through_filter` record.

  python filter_lidar_seethrough.py --dataset DS/train --cache DS/lidar-depth-hba-reg --free-space DS/free-space-hba-reg.npz
      --distance-grid DS/distance-grid-v2-5cm.npz --output DS/lidar-depth-hba-reg-losfree
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from colmap_io import parse_colmap_images_txt, _camera_c2w
from gut_depth_cache import DepthCache, sha
from train_3dgut import read_cameras

STEP, START, END_GAP = .02, .3, .15


def grids(args, dev):
    f = np.load(args.free_space)
    g = np.load(args.distance_grid)
    return dict(fbits=torch.from_numpy(f['bits']).to(dev), fo=torch.tensor(f['origin'], device=dev, dtype=torch.float32),
                fs=torch.tensor(f['shape'], device=dev), fv=float(f['voxel']),
                dist=torch.from_numpy(g['dist_cm']).to(dev), go=torch.tensor(g['origin'], device=dev, dtype=torch.float32),
                gs=torch.tensor(g['shape'], device=dev), gv=float(g['voxel']))


@torch.no_grad()
def first_unobserved(o, dirs, rng, G, gap_cm, need, chunk=64):
    """Per ray: distance s* where the unobserved samples (s in [0.3, rng - 0.15)) first add up to `need` samples; inf if never."""
    n = len(rng)
    count = torch.zeros(n, device=o.device, dtype=torch.int32)
    sstar = torch.full((n,), float('inf'), device=o.device)
    active = torch.arange(n, device=o.device)
    nmax = int((float(rng.max()) - START - END_GAP) / STEP) + 1 if n else 0
    for c0 in range(0, max(nmax, 0), chunk):
        if not len(active):
            break
        s = START + STEP * torch.arange(c0, min(c0 + chunk, nmax), device=o.device, dtype=torch.float32)
        r = rng[active]
        inside = s[None, :] < (r[:, None] - END_GAP)
        p = o + dirs[active][:, None, :] * s[None, :, None]
        ijk = torch.floor((p - G['fo']) / G['fv']).long()
        okf = ((ijk >= 0) & (ijk < G['fs'])).all(-1)
        idx = (ijk[..., 0] * G['fs'][1] + ijk[..., 1]) * G['fs'][2] + ijk[..., 2]
        idx = torch.where(okf, idx, torch.zeros_like(idx))
        bit = (G['fbits'][idx >> 3] >> (7 - (idx & 7)).to(torch.uint8)) & 1
        free = okf & (bit == 1)
        gk = torch.floor((p - G['go']) / G['gv']).long()
        okg = ((gk >= 0) & (gk < G['gs'])).all(-1)
        gk = torch.where(okg[..., None], gk, torch.zeros_like(gk))
        dcm = torch.where(okg, G['dist'][gk[..., 0], gk[..., 1], gk[..., 2]].float(), torch.full(okg.shape, 255., device=o.device))
        un = (~free) & (dcm > gap_cm) & inside
        cum = count[active][:, None] + torch.cumsum(un.int(), 1)
        hit = cum >= need
        got = hit.any(1)
        first = hit.int().argmax(1)
        sstar[active[got]] = s[first[got]]
        count[active] = cum[:, -1].int()
        still = (~got) & (r - END_GAP > s[-1] + STEP)
        active = active[still]
    return sstar


def filter_frame(cached, camera, c2w, G, args, dev):
    z = torch.from_numpy(cached['depth'].astype(np.float32)).to(dev)
    valid = torch.from_numpy(cached['valid'].astype(bool)).to(dev) & torch.isfinite(z) & (z > .1)
    h, w = z.shape
    b = args.block
    hb, wb = h // b, w // b
    zb = torch.where(valid, z, torch.zeros_like(z))[:hb * b, :wb * b].reshape(hb, b, wb, b).amax((1, 3))
    K = camera['K']
    by, bx = torch.nonzero(zb > 0, as_tuple=True)
    u = bx.float() * b + b / 2; v = by.float() * b + b / 2           # block centre in pixel coordinates (centre = j + 0.5)
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], 1)
    R = torch.tensor(c2w[:3, :3], dtype=torch.float32, device=dev); o = torch.tensor(c2w[:3, 3], dtype=torch.float32, device=dev)
    dirs = ray @ R.T; norm = torch.linalg.norm(dirs, dim=1); dirs = dirs / norm[:, None]
    sstar = first_unobserved(o, dirs, zb[by, bx] * norm, G, args.cloud_gap * 100, int(round(args.unobserved / STEP)))
    grid = torch.full((hb, wb), float('inf'), device=dev); grid[by, bx] = sstar
    full = torch.full((h, w), float('inf'), device=dev)
    full[:hb * b, :wb * b] = grid.repeat_interleave(b, 0).repeat_interleave(b, 1)
    jj, ii = torch.meshgrid(torch.arange(w, device=dev, dtype=torch.float32) + .5, torch.arange(h, device=dev, dtype=torch.float32) + .5, indexing='xy')
    pn = torch.sqrt(((jj - K[0, 2]) / K[0, 0]) ** 2 + ((ii - K[1, 2]) / K[1, 1]) ** 2 + 1)
    flag = valid & (z * pn - END_GAP > full)
    return (torch.from_numpy(cached['valid'].astype(bool)).to(dev) & ~flag).cpu().numpy(), int(flag.sum()), int(valid.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--free-space', type=Path, required=True)
    ap.add_argument('--distance-grid', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--unobserved', type=float, default=.2, help='unobserved length (m) along the line of sight that removes a target')
    ap.add_argument('--cloud-gap', type=float, default=.08, help='a sample counts as unobserved only beyond this distance (m) from the cloud')
    ap.add_argument('--block', type=int, default=4, help='one ray per block x block pixels')
    ap.add_argument('--limit', type=int, default=0, help='first N frames only (test)')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dev = 'cuda'
    sp = args.dataset / 'sparse/0'
    cams = read_cameras(sp / 'cameras.txt', 1.); entries = parse_colmap_images_txt(sp / 'images.txt')
    cache = DepthCache(args.cache, args.dataset, entries, 1.)
    G = grids(args, dev)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f'{args.output.name}.partial.', dir=str(args.output.parent)))
    try:
        _run_filter(args, dev, cams, entries, cache, G, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _run_filter(args, dev, cams, entries, cache, G, tmp):
    by_name = {e['name']: e for e in entries}
    frames, removed, total, started = [], 0, 0, time.time()
    records = cache.manifest['frames'][:args.limit] if args.limit else cache.manifest['frames']

    def save(path, arrays):
        np.savez_compressed(path, **arrays)
        return sha(path)

    with ThreadPoolExecutor(6) as pool:
        pending = []
        for i, rec in enumerate(records):
            e = by_name[rec['name']]; c = cams[e['camera_id']]; c2w = _camera_c2w(e)
            cached = cache.load(rec['name'], c, np.linalg.inv(c2w).astype(np.float32))
            valid, k, n = filter_frame(cached, c, c2w, G, args, dev)
            removed += k; total += n
            path = tmp / rec['file']
            pending.append((dict(rec, pixels=int(valid.sum()), see_through_removed=k),
                            pool.submit(save, path, dict(depth=cached['depth'], valid=valid, K=cached['K'], view=cached['view']))))
            if i % 500 == 0:
                print(json.dumps(dict(frame=i, of=len(records), removed_pct=round(removed / max(total, 1) * 100, 3),
                                      seconds=round(time.time() - started))), flush=True)
        for rec, fut in pending:
            frames.append(dict(rec, sha256=fut.result()))
    manifest = {k: v for k, v in cache.manifest.items() if k != 'frames'}
    manifest['see_through_filter'] = dict(
        source=str(cache.directory), source_manifest_sha256=cache.manifest_sha256,
        free_space=str(args.free_space), free_space_sha256=hashlib.sha256(args.free_space.read_bytes()).hexdigest(),
        distance_grid=str(args.distance_grid), distance_grid_sha256=hashlib.sha256(args.distance_grid.read_bytes()).hexdigest(),
        unobserved_m=args.unobserved, cloud_gap_m=args.cloud_gap, block_px=args.block, sample_step_m=STEP, start_m=START,
        end_gap_m=END_GAP, removed_pixels=removed, valid_pixels_before=total, removed_pct=removed / max(total, 1) * 100)
    manifest['valid_pct_mean'] = float(np.mean([f['pixels'] for f in frames]) / (cams[entries[0]['camera_id']]['w'] * cams[entries[0]['camera_id']]['h']) * 100)
    manifest['frames'] = frames
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    tmp.rename(args.output)
    print(json.dumps(manifest['see_through_filter']), flush=True)


if __name__ == '__main__':
    main()
