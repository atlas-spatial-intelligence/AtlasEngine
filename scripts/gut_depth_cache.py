"""Validated, opt-in camera-Z caches for 3DGUT depth and completion losses."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DepthCache:
    def __init__(self, directory, dataset, entries, scale):
        self.directory = Path(directory).resolve()
        path = self.directory / 'manifest.json'
        self.manifest = json.loads(path.read_text())
        if self.manifest.get('schema') != 'scanner_gut_depth_cache_v1':
            raise ValueError('Unsupported depth cache schema')
        if self.manifest.get('units') != 'meters' or self.manifest.get('depth_type') != 'camera_z':
            raise ValueError('Depth cache must contain metric camera-Z')
        if self.manifest['scale'] != scale:
            raise ValueError('Depth cache resolution mismatch')
        for name in ('images.txt', 'cameras.txt'):
            if sha(Path(dataset) / 'sparse/0' / name) != self.manifest['inputs'][name]:
                raise ValueError('Depth cache camera/pose inputs mismatch')
        self.records = {r['name']: r for r in self.manifest['frames']}
        if len(self.records) != len(self.manifest['frames']) or set(self.records) != {e['name'] for e in entries}:
            raise ValueError('Depth cache image set mismatch')
        self.manifest_sha256 = sha(path)

    def load(self, name, camera, view):
        record = self.records[name]
        path = (self.directory / record['file']).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError('Depth cache path/hash mismatch')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Depth cache path/hash mismatch')
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            np.testing.assert_allclose(f['K'], camera['K'], rtol=0, atol=1e-5)
            np.testing.assert_allclose(f['view'], view, rtol=0, atol=1e-5)
            out = {k: f[k].copy() for k in f.files}
        return out


def checked_sparse(ids, z, camera):
    ids, z = np.asarray(ids), np.asarray(z, np.float32)
    if ids.ndim != 1 or z.shape != ids.shape or ids.dtype.kind not in 'iu':
        raise ValueError('Invalid sparse camera-Z arrays')
    if len(np.unique(ids)) != len(ids) or (len(ids) and (ids.min() < 0 or ids.max() >= camera['w'] * camera['h'])):
        raise ValueError('Duplicate/out-of-bounds depth pixels')
    if not np.isfinite(z).all() or np.any((z <= .1) | (z >= 80)):
        raise ValueError('Invalid metric camera-Z targets')
    return ids.astype(np.int64), z


def completion_samples(cached, camera, measured_ids, direct_ids, name, seed, maximum):
    depth, valid = cached['depth'].astype(np.float32), cached['valid'].astype(bool)
    if depth.shape != (camera['h'], camera['w']) or valid.shape != depth.shape:
        raise ValueError('Completion resolution mismatch')
    valid &= np.isfinite(depth) & (depth > .1) & (depth < 80)
    # A pseudo measurement must never replace any original measured anchor,
    # or double-count pixels used by the direct fused-map supervision.
    valid.ravel()[measured_ids] = False
    valid.ravel()[direct_ids] = False
    ids = np.flatnonzero(valid)
    # Independent local generator: changing completion must not change the
    # Gaussian initialization, densification RNG, or training image schedule.
    sample_seed = int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little')
    if len(ids) > maximum:
        ids = np.sort(np.random.default_rng(sample_seed).choice(ids, maximum, replace=False))
    return ids, depth.ravel()[ids]


def sparse_log_z_loss(depth, alpha, ids, targets, return_count=True, beta=.1):
    predicted = depth.reshape(-1)[ids]
    valid = (alpha.reshape(-1)[ids].detach() > .5) & (predicted.detach() > .1)
    safe_p = torch.where(valid, predicted, predicted.new_ones(()))
    safe_t = torch.where(valid, targets, targets.new_ones(()))
    elem = F.smooth_l1_loss(safe_p.log(), safe_t.log(), beta=beta, reduction='none')
    vm = valid.to(elem.dtype)
    count_t = vm.sum()
    loss = (elem * vm).sum() / count_t.clamp_min(1.)
    return loss, (int(count_t) if return_count else 0)
