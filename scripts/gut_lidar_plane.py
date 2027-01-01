"""LiDAR-plane-constrained 3D & 2D supervision for trainer-staged-v22-lidar-plane.

Module A (LidarPlane3DConstraint, applied once per bs=7 optimizer flush, outside pdepth_stepper
and without touching means2d.grad / absgrad):
  - Selective 3D lookup on confirmed LiDAR architectural planes (wall/ceiling/floor),
    tightly bounded in normal distance and lateral voxel distance to exclude louvers/frames/clutter.
  - Smooth shortest-axis normal alignment: sqrt(1+eps) - sqrt(cos^2+eps) weighted by exp(-0.5*(d/sigma)^2).
  - Controlled detached-s_mid flatness: relu(log(s_min) - max(log(tau) + log(s_mid).detach(),
    log(1.05 * min_thickness)))^2, strictly preserving FP16 min_thickness and never widening s_mid/s_max.
  - Soft Huber point-to-plane center anchor with sub-cm deadzone: eliminates baseline [-2,+1] cm scatter.
  - Soft in-plane max-scale guard: relu(log(s_max) - log(max_scale))^2, preventing over_10cm bloat.

Module B (LidarPlane2DConstraint, per-view on half-res 768x1024 eroded & occlusion-checked plane_id maps):
  - Strictly detached image-gradient gate (1 - clip(dilated_sobel / grad_scale, 0, 1))^2 so louvers,
    text, signs, doorframes, and glass boundaries receive zero supervision.
  - Strictly detached online foreground safety gate |D_ED - D_plane| < occ_thresh so unmodeled
    foreground objects are never pushed back into background walls.
  - Classic RGB+ED planar depth Huber loss against exact float32 analytic D_plane (with late-epoch decay).
  - Classic RGB+ED edge-aware depth-derived normal loss (1 - n_depth . n_cam) with distance-normalized
    weighting and 5-point same-plane interior stencil (zero boundary bleed, no 1/D gradient spike).
  - Optional sparse RaDe unbiased tangent-plane depth (gut_rade_depth with detach_means2d=True so
    bs=7 means2d.grad / absgrad densification parity stays untouched).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAME_TO_ID = {"wall": 0, "ceiling": 1, "floor": 2}
ID_TO_CLASS_NAME = {v: k for k, v in CLASS_NAME_TO_ID.items()}


def parse_plane_classes(spec: str) -> tuple[int, ...]:
    names = [s.strip().lower() for s in str(spec).split(",") if s.strip()]
    if not names:
        raise ValueError("--lidar-plane-classes must specify at least one of wall,ceiling,floor")
    out = []
    for nm in names:
        if nm not in CLASS_NAME_TO_ID:
            raise ValueError(f"Unknown plane class {nm!r}; valid: wall,ceiling,floor")
        cid = CLASS_NAME_TO_ID[nm]
        if cid not in out:
            out.append(cid)
    return tuple(out)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LidarPlaneGrid:
    """GPU-resident confirmed LiDAR plane equations + 4cm voxel lookup table (planes_3d.npz)."""

    def __init__(self, planes_3d_path: str | Path, allowed_classes: tuple[int, ...], device="cuda", allowed_classes_2d: tuple[int, ...] | None = None):
        self.path = Path(planes_3d_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Missing planes_3d.npz at {self.path}")
        self.sha256 = _sha256_file(self.path)
        self.allowed_classes = tuple(int(c) for c in allowed_classes)
        self.device = torch.device(device)

        with np.load(self.path, allow_pickle=False) as d:
            plane_eq = np.asarray(d["plane_eq"], dtype=np.float32)  # [M, 4] (nx, ny, nz, d)
            plane_class = np.asarray(d["plane_class"], dtype=np.int64)  # [M]
            voxel = float(d["voxel"])
            origin = np.asarray(d["origin"], dtype=np.float32)
            dims = np.asarray(d["dims"], dtype=np.int64)
            keys = np.asarray(d["keys"], dtype=np.int64)
            voxel_pid = np.asarray(d["voxel_plane_id"], dtype=np.int64)
            voxel_centroid = np.asarray(d["voxel_centroid"], dtype=np.float32)

        if plane_eq.ndim != 2 or plane_eq.shape[1] != 4:
            raise ValueError(f"Expected plane_eq [M, 4], got {plane_eq.shape}")
        m = int(plane_eq.shape[0])
        if plane_class.shape != (m,):
            raise ValueError(f"Expected plane_class [{m}], got {plane_class.shape}")

        n_raw = plane_eq[:, :3]
        n_norm = np.linalg.norm(n_raw, axis=1, keepdims=True)
        if np.any(n_norm < 1e-6) or not np.isfinite(plane_eq).all():
            raise ValueError("Invalid non-finite or zero-normal plane equations in planes_3d.npz")
        plane_n = (n_raw / n_norm).astype(np.float32)
        plane_d = (plane_eq[:, 3] / n_norm[:, 0]).astype(np.float32)

        allowed_plane = np.isin(plane_class, np.asarray(self.allowed_classes, dtype=np.int64))
        self.num_planes = m
        self.num_allowed_planes = int(allowed_plane.sum())
        self.voxel = voxel

        self.plane_n = torch.tensor(plane_n, dtype=torch.float32, device=self.device)
        self.plane_d = torch.tensor(plane_d, dtype=torch.float32, device=self.device)
        self.plane_class = torch.tensor(plane_class, dtype=torch.int8, device=self.device)
        self.allowed_plane = torch.tensor(allowed_plane, dtype=torch.bool, device=self.device)
        self.allowed_classes_2d = tuple(int(c) for c in (allowed_classes if allowed_classes_2d is None else allowed_classes_2d))
        allowed_plane_2d = np.isin(plane_class, np.asarray(self.allowed_classes_2d, dtype=np.int64))
        self.allowed_plane_2d = torch.tensor(allowed_plane_2d, dtype=torch.bool, device=self.device)
        self.allowed_pid_lut = torch.cat(
            [torch.zeros(1, dtype=torch.bool, device=self.device), self.allowed_plane], dim=0
        )
        self.allowed_pid_lut_2d = torch.cat(
            [torch.zeros(1, dtype=torch.bool, device=self.device), self.allowed_plane_2d], dim=0
        )
        self.floor_pid_lut = torch.cat(
            [torch.zeros(1, dtype=torch.bool, device=self.device), (self.plane_class == 2)], dim=0
        )

        # Pre-filter 3D voxel lookup strictly to allowed plane classes (prevents disallowed floor
        # voxels from shadowing adjacent allowed wall voxels at corners)
        if len(keys) > 0:
            if len(keys) > 1 and np.any(keys[1:] < keys[:-1]):
                order = np.argsort(keys)
                keys = keys[order]
                voxel_pid = voxel_pid[order]
                voxel_centroid = voxel_centroid[order]
            valid_v = (voxel_pid >= 0) & (voxel_pid < m)
            keep_v = valid_v & allowed_plane[np.clip(voxel_pid, 0, max(m - 1, 0))]
            keys_f = keys[keep_v]
            pid_f = voxel_pid[keep_v]
            cent_f = voxel_centroid[keep_v]
        else:
            keys_f = np.empty(0, dtype=np.int64)
            pid_f = np.empty(0, dtype=np.int64)
            cent_f = np.empty((0, 3), dtype=np.float32)

        self.num_voxels_total = int(len(keys))
        self.num_voxels_allowed = int(len(keys_f))
        self.origin = torch.tensor(origin, dtype=torch.float32, device=self.device)
        self.dims = torch.tensor(dims, dtype=torch.long, device=self.device)
        self.v_keys = torch.tensor(keys_f, dtype=torch.long, device=self.device)
        self.v_plane_id = torch.tensor(pid_f, dtype=torch.long, device=self.device)
        self.v_centroid = torch.tensor(cent_f, dtype=torch.float32, device=self.device)

        # Center + 6-face neighbors (strictly prevents lateral diagonal bleed onto recessed vent bezels/frames)
        self.offsets = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=torch.long,
            device=self.device,
        )

    @torch.no_grad()
    def lookup(self, xyz: torch.Tensor, max_dist: float = 0.035, max_lateral: float = 0.025):
        """Strict 7-voxel (center + 6-face) lookup matching confirmed planes within |d| < max_dist and lateral <= max_lateral."""
        n_pts = int(xyz.shape[0])
        dev = xyz.device
        if n_pts == 0 or len(self.v_keys) == 0:
            dummy_n = torch.zeros((n_pts, 3), dtype=torch.float32, device=dev)
            if n_pts > 0:
                dummy_n[:, 1] = 1.0
            return (
                dummy_n,
                torch.zeros((n_pts,), dtype=torch.float32, device=dev),
                torch.zeros((n_pts,), dtype=torch.bool, device=dev),
            )

        ijk = torch.floor((xyz - self.origin) / self.voxel).long()
        best_ad = torch.full((n_pts,), float("inf"), dtype=torch.float32, device=dev)
        best_pid = torch.zeros((n_pts,), dtype=torch.long, device=dev)
        lat2_max = float(max_lateral) * float(max_lateral)
        max_k = len(self.v_keys) - 1
        d1 = self.dims[1]
        d2 = self.dims[2]

        for off in self.offsets:
            q = ijk + off
            inside = ((q >= 0) & (q < self.dims)).all(1)
            key = (q[:, 0] * d1 + q[:, 1]) * d2 + q[:, 2]
            pos = torch.searchsorted(self.v_keys, key).clamp_max(max_k)
            hit = inside & (self.v_keys[pos] == key)
            pid = self.v_plane_id[pos]
            pn = self.plane_n[pid]
            pd = self.plane_d[pid]
            pc = self.v_centroid[pos]
            ad = ((xyz * pn).sum(1) + pd).abs()
            rel = xyz - pc
            rel_n = (rel * pn).sum(1, keepdim=True)
            lat2 = (rel - rel_n * pn).square().sum(1)
            better = hit & (ad < max_dist) & (lat2 <= lat2_max) & (ad < best_ad)
            best_ad = torch.where(better, ad, best_ad)
            best_pid = torch.where(better, pid, best_pid)

        found = best_ad < max_dist
        matched_n = self.plane_n[best_pid]
        matched_d = self.plane_d[best_pid]
        return matched_n, matched_d, found

    @torch.no_grad()
    def lookup_with_class(self, xyz: torch.Tensor, max_dist: float = 0.035, max_lateral: float = 0.025):
        """Same strict 7-voxel lookup as lookup(), also returning matched plane_class (0=wall,1=ceil,2=floor,-1=none)."""
        n_pts = int(xyz.shape[0])
        dev = xyz.device
        if n_pts == 0 or len(self.v_keys) == 0:
            dummy_n = torch.zeros((n_pts, 3), dtype=torch.float32, device=dev)
            if n_pts > 0:
                dummy_n[:, 1] = 1.0
            return (
                dummy_n,
                torch.zeros((n_pts,), dtype=torch.float32, device=dev),
                torch.zeros((n_pts,), dtype=torch.bool, device=dev),
                torch.full((n_pts,), -1, dtype=torch.int8, device=dev),
            )
        ijk = torch.floor((xyz - self.origin) / self.voxel).long()
        best_ad = torch.full((n_pts,), float("inf"), dtype=torch.float32, device=dev)
        best_pid = torch.zeros((n_pts,), dtype=torch.long, device=dev)
        lat2_max = float(max_lateral) * float(max_lateral)
        max_k = len(self.v_keys) - 1
        d1 = self.dims[1]
        d2 = self.dims[2]
        for off in self.offsets:
            q = ijk + off
            inside = ((q >= 0) & (q < self.dims)).all(1)
            key = (q[:, 0] * d1 + q[:, 1]) * d2 + q[:, 2]
            pos = torch.searchsorted(self.v_keys, key).clamp_max(max_k)
            hit = inside & (self.v_keys[pos] == key)
            pid = self.v_plane_id[pos]
            pn = self.plane_n[pid]
            pd = self.plane_d[pid]
            pc = self.v_centroid[pos]
            ad = ((xyz * pn).sum(1) + pd).abs()
            rel = xyz - pc
            rel_n = (rel * pn).sum(1, keepdim=True)
            lat2 = (rel - rel_n * pn).square().sum(1)
            better = hit & (ad < max_dist) & (lat2 <= lat2_max) & (ad < best_ad)
            best_ad = torch.where(better, ad, best_ad)
            best_pid = torch.where(better, pid, best_pid)
        found = best_ad < max_dist
        matched_n = self.plane_n[best_pid]
        matched_d = self.plane_d[best_pid]
        matched_cls = torch.where(found, self.plane_class[best_pid], torch.full_like(self.plane_class[best_pid], -1))
        return matched_n, matched_d, found, matched_cls


def _shortest_axis_from_quat(quats: torch.Tensor, min_idx: torch.Tensor) -> torch.Tensor:
    """Extract the min_idx-th column of R(normalize(q)) without allocating [N, 3, 3]."""
    qn = quats / (quats.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()
    qw, qx, qy, qz = qn.unbind(-1)
    m0 = min_idx == 0
    m1 = min_idx == 1
    ax_x = torch.where(
        m0,
        1.0 - 2.0 * (qy * qy + qz * qz),
        torch.where(m1, 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)),
    )
    ax_y = torch.where(
        m0,
        2.0 * (qx * qy + qw * qz),
        torch.where(m1, 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)),
    )
    ax_z = torch.where(
        m0,
        2.0 * (qx * qz - qw * qy),
        torch.where(m1, 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)),
    )
    return torch.stack((ax_x, ax_y, ax_z), dim=-1)


class LidarPlane3DConstraint:
    """Module A: 3D plane-selective normal alignment, controlled flatness, center anchor, and max-scale guard."""

    def __init__(
        self,
        grid: LidarPlaneGrid,
        *,
        start: int = 1000,
        ramp: int = 2000,
        every: int = 100,
        max_dist: float = 0.035,
        lateral: float = 0.025,
        dist_sigma: float = 0.025,
        w_normal: float = 0.0,
        w_flat: float = 0.0,
        flat_ratio: float = 0.12,
        min_thickness: float = 0.0008,
        w_center: float = 0.0,
        center_beta: float = 0.01,
        center_deadzone: float = 0.002,
        max_scale: float = 0.075,
        w_max_scale: float = 0.0,
        size_gate_min: float = 0.0,
        size_gate_span: float = 0.012,
        size_gate_min_floor: float = -1.0,
        size_gate_span_floor: float = -1.0,
        tex_scale: float = 0.0,
        tex_nrm_floor: float = 0.15,
    ):
        self.grid = grid
        self.start = int(start)
        self.ramp = max(int(ramp), 1)
        self.every = max(int(every), 1)
        self.max_dist = float(max_dist)
        self.lateral = float(lateral)
        self.dist_sigma = max(float(dist_sigma), 1e-4)
        self.w_normal = float(w_normal)
        self.w_flat = float(w_flat)
        self.flat_ratio = float(flat_ratio)
        self.min_thickness = max(float(min_thickness), 1e-5)
        self.w_center = float(w_center)
        self.center_beta = max(float(center_beta), 1e-4)
        self.center_deadzone = max(float(center_deadzone), 0.0)
        self.max_scale = max(float(max_scale), 1e-3)
        self.w_max_scale = float(w_max_scale)
        self.size_gate_min = max(float(size_gate_min), 0.0)
        self.size_gate_span = max(float(size_gate_span), 1e-4)
        self.size_gate_min_floor = float(size_gate_min_floor)
        self.size_gate_span_floor = float(size_gate_span_floor)
        self.tex_scale = max(float(tex_scale), 0.0)
        self.tex_nrm_floor = float(tex_nrm_floor)

        self._cache_means = None
        self._cache_step = -10**9
        self._cache_n = None
        self._cache_d = None
        self._cache_found = None
        self._cache_cls = None

    @property
    def enabled(self) -> bool:
        return (self.w_normal > 0.0) or (self.w_flat > 0.0) or (self.w_center > 0.0) or (self.w_max_scale > 0.0)

    def invalidate_cache(self):
        self._cache_means = None

    def ramp_factor(self, step: int) -> float:
        if step < self.start:
            return 0.0
        return min(1.0, float(step - self.start + 1) / float(self.ramp))

    def _ensure_cache(self, means: torch.Tensor, step: int):
        if (
            self._cache_means is not means
            or self._cache_found is None
            or len(self._cache_found) != len(means)
            or (step - self._cache_step) >= self.every
        ):
            n, d, found, cls = self.grid.lookup_with_class(means.detach(), max_dist=self.max_dist, max_lateral=self.lateral)
            self._cache_means = means
            self._cache_step = int(step)
            self._cache_n = n
            self._cache_d = d
            self._cache_found = found
            self._cache_cls = cls

    def compute(
        self,
        means: torch.Tensor,
        log_scales: torch.Tensor,
        quats: torch.Tensor,
        visible: torch.Tensor,
        step: int,
        *,
        tex_ema: torch.Tensor | None = None,
        record_stats: bool = False,
    ):
        """Return (total_loss_or_None, stats_dict). Zero GPU-CPU sync unless record_stats=True."""
        rf = self.ramp_factor(step)
        if not self.enabled or rf <= 0.0:
            return None, {}

        self._ensure_cache(means, step)
        matched_n = self._cache_n
        matched_d = self._cache_d
        found = self._cache_found

        active = visible & found
        act_f = active.to(means.dtype)
        denom = act_f.sum().clamp_min(1.0)

        sd = (means * matched_n).sum(dim=1) + matched_d
        with torch.no_grad():
            w_d = torch.exp(-0.5 * (sd.detach() / self.dist_sigma).square()) * act_f
            is_floor = (self._cache_cls == 2)
            smin_fl = self.size_gate_min_floor if self.size_gate_min_floor >= 0.0 else self.size_gate_min
            sspan_fl = self.size_gate_span_floor if self.size_gate_span_floor > 0.0 else self.size_gate_span
            if self.size_gate_min > 0.0 or smin_fl > 0.0:
                s_max_det = log_scales.detach().amax(dim=1).exp()
                smin = torch.where(is_floor, torch.full_like(s_max_det, smin_fl), torch.full_like(s_max_det, self.size_gate_min))
                sspan = torch.where(is_floor, torch.full_like(s_max_det, max(sspan_fl, 1e-4)), torch.full_like(s_max_det, self.size_gate_span))
                w_size = torch.where(smin > 0.0, ((s_max_det - smin) / sspan).clamp(0.0, 1.0), torch.ones_like(s_max_det))
                w_d_flat = w_d * w_size
                w_d_nrm = w_d * (0.2 + 0.8 * w_size)
                w_ctr = act_f * w_size
            else:
                w_d_flat = w_d
                w_d_nrm = w_d
                w_ctr = act_f
            if tex_ema is not None and self.tex_scale > 0.0 and len(tex_ema) == len(means):
                w_tex = (1.0 - (tex_ema.detach() / self.tex_scale).clamp(0.0, 1.0)).square()
                # Keep floor slab protected from reflection edge gradients
                w_tex = torch.where(is_floor, torch.ones_like(w_tex), w_tex)
                w_d_flat = w_d_flat * w_tex
                w_ctr = w_ctr * w_tex
                w_d_nrm = w_d_nrm * (self.tex_nrm_floor + (1.0 - self.tex_nrm_floor) * w_tex)
            denom_nrm = w_d_nrm.sum().clamp_min(1.0)
            denom_flat = w_d_flat.sum().clamp_min(1.0)
            denom_ctr = w_ctr.sum().clamp_min(1.0)

        total = means.new_zeros(())
        loss_nrm = means.new_zeros(())
        loss_flat = means.new_zeros(())
        loss_ctr = means.new_zeros(())
        loss_maxs = means.new_zeros(())

        if self.w_normal > 0.0:
            min_idx = log_scales.detach().argmin(dim=1)
            axis = _shortest_axis_from_quat(quats, min_idx)
            cos_v = (axis * matched_n).sum(dim=1)
            nrm_pen = (math.sqrt(1.0 + 1e-6) - (cos_v * cos_v + 1e-6).sqrt()).clamp_min(0.0)
            loss_nrm = (w_d_nrm * nrm_pen).sum() / denom_nrm
            total = total + (rf * self.w_normal) * loss_nrm

        if self.w_flat > 0.0 or self.w_max_scale > 0.0:
            s_sorted = log_scales.sort(dim=1, descending=True).values
            if self.w_flat > 0.0:
                log_floor = math.log(self.min_thickness * 1.05)
                log_target = (s_sorted[:, 1].detach() + math.log(self.flat_ratio)).clamp_min(log_floor)
                flat_pen = F.relu(s_sorted[:, 2] - log_target).square()
                loss_flat = (w_d_flat * flat_pen).sum() / denom_flat
                total = total + (rf * self.w_flat) * loss_flat
            if self.w_max_scale > 0.0:
                maxs_pen = F.relu(s_sorted[:, 0] - math.log(self.max_scale)).square()
                loss_maxs = (act_f * maxs_pen).sum() / denom
                total = total + (rf * self.w_max_scale) * loss_maxs

        if self.w_center > 0.0:
            abs_sd = (sd * sd + 1e-12).sqrt()
            excess_cm = F.relu(abs_sd - self.center_deadzone) * 100.0
            beta_cm = max(self.center_beta * 100.0, 1e-3)
            ctr_pen = F.smooth_l1_loss(excess_cm, torch.zeros_like(excess_cm), beta=beta_cm, reduction="none")
            loss_ctr = (w_ctr * ctr_pen).sum() / denom_ctr
            total = total + (rf * self.w_center) * loss_ctr

        stats = {}
        if record_stats:
            vis_cnt = visible.to(means.dtype).sum().clamp_min(1.0)
            stats = dict(
                lp_nrm3d=float(loss_nrm.detach()),
                lp_flat3d=float(loss_flat.detach()),
                lp_ctr3d=float(loss_ctr.detach()),
                lp_maxs3d=float(loss_maxs.detach()),
                lp_found3d=float(found.float().mean()),
                lp_vis_plane_frac=float(act_f.sum() / vis_cnt),
                lp_3d_ramp=float(rf),
            )
        return total, stats


class LidarPlane2DCache:
    """Loads precomputed half-res per-view plane_id PNG masks (0=non-plane, 1..M=plane_id+1)."""

    def __init__(self, planes_dir: str | Path, entries: list[dict]):
        self.root = Path(planes_dir).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = self.root / "plane_id_half" / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.root} or {self.root / 'plane_id_half'}")
        self.manifest = json.loads(manifest_path.read_text())
        self.manifest_sha256 = _sha256_file(manifest_path)
        self.scale = float(self.manifest.get("scale", 0.5))
        if abs(self.scale - 0.5) > 1e-4:
            raise ValueError(f"Expected half-res plane_id cache (scale=0.5), got {self.scale}")

        sub = self.manifest.get("plane_id_dir", "plane_id_half")
        self.img_dir = (self.root / sub).resolve()
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"Missing plane_id directory {self.img_dir}")

        self.frame_map = None
        if isinstance(self.manifest.get("frames"), dict):
            self.frame_map = self.manifest["frames"]
        elif isinstance(self.manifest.get("frames"), list):
            self.frame_map = {r["name"]: r["file"] for r in self.manifest["frames"]}

        for idx in (0, len(entries) - 1):
            p = self._path_for(entries[idx]["name"])
            if not p.is_file():
                raise FileNotFoundError(f"Missing plane_id PNG {p} for frame {entries[idx]['name']}")

    def _path_for(self, name: str) -> Path:
        if self.frame_map is not None and name in self.frame_map:
            rel = Path(self.frame_map[name])
            return (self.root / rel) if (self.root / rel).is_file() else (self.img_dir / rel)
        return self.img_dir / Path(name).with_suffix(".png").name

    def load(self, name: str, camera: dict, mask: np.ndarray | None = None) -> np.ndarray:
        path = self._path_for(name)
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"Cannot read plane_id PNG {path}")
        if arr.ndim == 3:
            arr = arr[..., 0]
        exp_h, exp_w = int(camera["h"]) // 2, int(camera["w"]) // 2
        if arr.shape != (exp_h, exp_w):
            arr = cv2.resize(arr, (exp_w, exp_h), interpolation=cv2.INTER_NEAREST)
        if arr.dtype == np.uint16:
            if int(arr.max()) > 32767:
                raise ValueError(f"plane_id exceeds int16 max in {path}")
            arr = arr.astype(np.int16)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.int16)
        if mask is not None:
            arr = arr.copy()
            arr[mask[::2, ::2]] = 0
        return np.ascontiguousarray(arr)


class LidarPlane2DConstraint:
    """Module B: Image-gradient-gated 2D planar depth, depth-normal, and optional sparse RaDe depth loss."""

    def __init__(
        self,
        grid: LidarPlaneGrid,
        *,
        start: int = 1500,
        ramp: int = 2000,
        w_depth: float = 0.0,
        depth_beta: float = 0.02,
        depth_decay: float = 0.3,
        w_nrm2d: float = 0.0,
        w_rade: float = 0.0,
        rade_pixels: int = 2048,
        grad_scale: float = 0.15,
        region_kernel: int = 0,
        region_gain: float = 2.5,
        occ_thresh: float = 0.15,
        alpha_min: float = 0.85,
        seed: int = 0,
        device="cuda",
    ):
        self.grid = grid
        self.start = int(start)
        self.ramp = max(int(ramp), 1)
        self.w_depth = float(w_depth)
        self.depth_beta = max(float(depth_beta), 1e-4)
        self.depth_decay = float(depth_decay)
        self.w_nrm2d = float(w_nrm2d)
        self.w_rade = float(w_rade)
        self.rade_pixels = max(int(rade_pixels), 64)
        self.grad_scale = max(float(grad_scale), 1e-3)
        self.region_kernel = int(region_kernel)
        self.region_gain = float(region_gain)
        self.last_g_region = None
        self.occ_thresh = max(float(occ_thresh), 0.02)
        self.alpha_min = float(alpha_min)
        self.device = torch.device(device)

        self._ray_cache: dict[tuple, torch.Tensor] = {}
        self._dummy_n = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device)
        self._dummy_d = torch.tensor([1.0], dtype=torch.float32, device=self.device)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed) * 1000033 + 17389)

    @property
    def enabled(self) -> bool:
        return (self.w_depth > 0.0) or (self.w_nrm2d > 0.0) or (self.w_rade > 0.0)

    def _get_half_rays(self, cam_id, hh: int, hw: int, K, K_cpu=None, k_scale: float = 0.5) -> torch.Tensor:
        # Fast-path cache by (cam_id, hh, hw) with ZERO GPU-CPU sync! (rays for (hh, hw) are identical at 2x and 1x)
        fast_key = (cam_id, hh, hw) if cam_id is not None else None
        if fast_key is not None:
            rays = self._ray_cache.get(fast_key)
            if rays is not None:
                return rays
        K_src = K_cpu if K_cpu is not None else K
        fx_h = float(K_src[0, 0]) * k_scale
        fy_h = float(K_src[1, 1]) * k_scale
        cx_h = float(K_src[0, 2]) * k_scale
        cy_h = float(K_src[1, 2]) * k_scale
        key = fast_key if fast_key is not None else (None, hh, hw, round(fx_h, 4), round(fy_h, 4), round(cx_h, 4), round(cy_h, 4))
        rays = self._ray_cache.get(key)
        if rays is None:
            ys = (torch.arange(hh, dtype=torch.float32, device=self.device) + 0.5 - cy_h) / fy_h
            xs = (torch.arange(hw, dtype=torch.float32, device=self.device) + 0.5 - cx_h) / fx_h
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            rays = torch.stack((gx, gy, torch.ones_like(gx)), dim=-1)
            self._ray_cache[key] = rays
        return rays

    def _schedule(self, step: int, total_steps: int) -> tuple[float, float]:
        if step < self.start:
            return 0.0, 1.0
        rf = min(1.0, float(step - self.start + 1) / float(self.ramp))
        decay_start = int(0.7 * max(int(total_steps), 1))
        if step <= decay_start or total_steps <= decay_start:
            dep_decay = 1.0
        else:
            t = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
            dep_decay = 1.0 + (self.depth_decay - 1.0) * t
        return rf, dep_decay

    def compute(
        self,
        depth_hw: torch.Tensor,
        alpha_hw: torch.Tensor,
        gt_hwc: torch.Tensor,
        plane_id_half: torch.Tensor,
        K_3x3: torch.Tensor,
        w2c_4x4: torch.Tensor,
        cam_id,
        step: int,
        total_steps: int,
        *,
        in_reset_recovery: bool = False,
        rade_ctx: dict | None = None,
        K_cpu=None,
        record_stats: bool = False,
    ):
        """Return (total_loss, stats_dict). All masks/gates/targets are detached."""
        rf, dep_decay = self._schedule(step, total_steps)
        zero = depth_hw.new_zeros(())
        if not self.enabled or rf <= 0.0 or in_reset_recovery:
            return zero, {}

        hh, hw = int(plane_id_half.shape[0]), int(plane_id_half.shape[1])
        rh, rw = int(depth_hw.shape[0]), int(depth_hw.shape[1])
        if rh < hh or rw < hw:
            self.last_g_region = None
            return zero, {}
        pool_k = rh // hh
        k_scale = 1.0 / float(pool_k)
        dep_h = depth_hw if pool_k == 1 else F.avg_pool2d(depth_hw[None, None], kernel_size=pool_k, stride=pool_k)[0, 0]

        with torch.no_grad():
            alp_h = alpha_hw.detach() if pool_k == 1 else F.avg_pool2d(alpha_hw.detach()[None, None], kernel_size=pool_k, stride=pool_k)[0, 0]
            # Full-res Nyquist-safe local edge magnitude (detects 1-2px louver slats & thin text strokes
            # where 3x3 Sobel or pre-pooled gradients have a Nyquist blind spot), then max-pool to half-res.
            gt_det = gt_hwc.detach()
            luma_full = 0.299 * gt_det[..., 0] + 0.587 * gt_det[..., 1] + 0.114 * gt_det[..., 2]
            dx_f = (luma_full[:, 1:] - luma_full[:, :-1]).abs()
            dy_f = (luma_full[1:, :] - luma_full[:-1, :]).abs()
            g_full = torch.zeros_like(luma_full)
            g_full[:, :-1] = torch.maximum(g_full[:, :-1], dx_f)
            g_full[:, 1:] = torch.maximum(g_full[:, 1:], dx_f)
            g_full[:-1, :] = torch.maximum(g_full[:-1, :], dy_f)
            g_full[1:, :] = torch.maximum(g_full[1:, :], dy_f)
            g_edge = g_full[None, None] if pool_k == 1 else F.max_pool2d(g_full[None, None], kernel_size=pool_k, stride=pool_k)
            # Dilate 1 half-res px (=2 full-res px) to shield edge halos around louvers/text/frames
            gmag_dil1 = F.max_pool2d(g_edge, kernel_size=3, stride=1, padding=1)[0, 0]
            if self.region_kernel > 1:
                # Noise-subtracted multi-scale RGB stroke envelope: 0.000 on blank walls (p99 ~0.013 < 0.030),
                # suppresses poster/notice/sign interiors & soft closeup strokes cleanly.
                gt_h = gt_det.permute(2, 0, 1) if pool_k == 1 else F.avg_pool2d(gt_det.permute(2, 0, 1)[None], kernel_size=pool_k, stride=pool_k)[0]
                dx_h = (gt_h[:, :, 2:] - gt_h[:, :, :-2]).abs().amax(dim=0)
                dy_h = (gt_h[:, 2:, :] - gt_h[:, :-2, :]).abs().amax(dim=0)
                g_ms = torch.zeros_like(gt_h[0])
                g_ms[:, 1:-1] = torch.maximum(g_ms[:, 1:-1], dx_h)
                g_ms[1:-1, :] = torch.maximum(g_ms[1:-1, :], dy_h)
                g_clean = F.relu(g_ms - 0.030)
                r_pad = self.region_kernel // 2
                g_region = F.max_pool2d(F.max_pool2d(g_clean[None, None], kernel_size=(1, self.region_kernel), stride=1, padding=(0, r_pad)), kernel_size=(self.region_kernel, 1), stride=1, padding=(r_pad, 0))[0, 0]
                gmag = torch.maximum(gmag_dil1, self.region_gain * g_region)
            else:
                g_region = gmag_dil1
                gmag = gmag_dil1
            self.last_g_region = g_region
            grad_gate = (1.0 - (gmag / self.grad_scale).clamp(0.0, 1.0)).square()

            rays_h = self._get_half_rays(cam_id, hh, hw, K_3x3, K_cpu=K_cpu, k_scale=k_scale)
            R = w2c_4x4[:3, :3]
            t = w2c_4x4[:3, 3]
            n_cam_m = self.grid.plane_n @ R.T
            d_cam_m = self.grid.plane_d - (n_cam_m * t[None, :]).sum(dim=-1)
            flip = d_cam_m < 0.0
            n_cam_m = torch.where(flip[:, None], -n_cam_m, n_cam_m)
            d_cam_m = torch.where(flip, -d_cam_m, d_cam_m)
            n_pad = torch.cat((self._dummy_n, n_cam_m), dim=0)
            d_pad = torch.cat((self._dummy_d, d_cam_m), dim=0)

            pid_l = plane_id_half.to(torch.long).clamp(0, self.grid.num_planes)
            valid_pid = self.grid.allowed_pid_lut_2d[pid_l]
            n_cam = n_pad[pid_l]
            d_cam = d_pad[pid_l]
            denom = -(n_cam * rays_h).sum(dim=-1)
            geo_ok = valid_pid & (d_cam > 0.05) & (denom > 0.12) & (alp_h > self.alpha_min)
            d_plane = (d_cam / denom.clamp_min(0.12)).clamp(0.15, 30.0)
            dep_det = dep_h.detach()
            occ_ok = (dep_det > 0.15) & ((dep_det - d_plane).abs() < self.occ_thresh)
            valid = geo_ok & occ_ok

        total = zero
        loss_dep2d = zero
        loss_nrm2d = zero
        loss_rade2d = zero

        dep_h_safe = torch.where(valid, dep_h, d_plane)
        if self.w_depth > 0.0:
            w_dep = valid.to(dep_h.dtype) * grad_gate
            dep_err = F.smooth_l1_loss(dep_h_safe, d_plane, beta=self.depth_beta, reduction="none")
            loss_dep2d = (w_dep * dep_err).sum() / w_dep.sum().clamp_min(64.0)
            total = total + (rf * dep_decay * self.w_depth) * loss_dep2d

        if self.w_nrm2d > 0.0:
            pts = rays_h * dep_h_safe.unsqueeze(-1)
            dx = pts[1:-1, 2:] - pts[1:-1, :-2]
            dy = pts[2:, 1:-1] - pts[:-2, 1:-1]
            # Camera frame (+x right, +y down, +z forward): dy x dx points along -z (towards camera)
            cross_v = torch.cross(dy, dx, dim=-1)
            cross_norm = (cross_v.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            n_depth = cross_v / cross_norm
            with torch.no_grad():
                pc = pid_l[1:-1, 1:-1]
                same_p = (
                    (pc > 0)
                    & (pid_l[1:-1, 2:] == pc)
                    & (pid_l[1:-1, :-2] == pc)
                    & (pid_l[2:, 1:-1] == pc)
                    & (pid_l[:-2, 1:-1] == pc)
                )
                v5 = (
                    valid[1:-1, 1:-1]
                    & valid[1:-1, 2:]
                    & valid[1:-1, :-2]
                    & valid[2:, 1:-1]
                    & valid[:-2, 1:-1]
                )
                n_ok = cross_norm.squeeze(-1).detach() > 1e-6
                dist_w = (d_plane[1:-1, 1:-1] / 2.0).clamp(0.25, 1.5)
                w_nrm = (same_p & v5 & n_ok).to(dep_h.dtype) * grad_gate[1:-1, 1:-1] * dist_w
            cos_n = (n_depth * n_cam[1:-1, 1:-1]).sum(dim=-1).clamp(-1.0, 1.0)
            loss_nrm2d = (w_nrm * (1.0 - cos_n)).sum() / w_nrm.sum().clamp_min(64.0)
            total = total + (rf * self.w_nrm2d) * loss_nrm2d

        if self.w_rade > 0.0 and rade_ctx is not None:
            import gut_rade_depth

            n_draw = min(self.rade_pixels * 2, hh * hw)
            with torch.no_grad():
                vr = torch.randint(0, hh, (n_draw,), generator=self._rng, device=self.device)
                ur = torch.randint(0, hw, (n_draw,), generator=self._rng, device=self.device)
                sel = valid[vr, ur] & (grad_gate[vr, ur] > 0.5)
                w_r = sel.to(dep_h.dtype) * grad_gate[vr, ur]
                W_full = rw
                vy_f = vr * pool_k
                ux_f = ur * pool_k
                pix_ids = (vy_f * W_full + ux_f).to(torch.int64)
                K_src = K_cpu if K_cpu is not None else rade_ctx["frame"].get("camera", {}).get("K")
                if K_src is None:
                    K_src = K_3x3
                fx = float(K_src[0, 0])
                fy = float(K_src[1, 1])
                cx = float(K_src[0, 2])
                cy = float(K_src[1, 2])
                rx_f = (ux_f.float() + 0.5 - cx) / fx
                ry_f = (vy_f.float() + 0.5 - cy) / fy
                ray_f = torch.stack((rx_f, ry_f, torch.ones_like(rx_f)), dim=-1)
                nc_s = n_cam[vr, ur]
                dc_s = d_cam[vr, ur]
                den_s = -(nc_s * ray_f).sum(dim=-1)
                d_plane_f = (dc_s / den_s.clamp_min(0.12)).clamp(0.15, 30.0)
                w_r = w_r * (den_s > 0.12).to(dep_h.dtype)

            rade_z, rade_a = gut_rade_depth.render_sparse_plane_depth(
                rade_ctx["means"],
                rade_ctx["quats"],
                rade_ctx["scales"],
                rade_ctx["opacities"],
                rade_ctx["info"],
                rade_ctx["frame"],
                pix_ids,
                detach_means2d=True,
                cam_idx=rade_ctx.get("cam_idx", 0),
                cam_starts=rade_ctx.get("cam_starts", None),
                K_override=K_src,
                view_override=w2c_4x4,
            )
            with torch.no_grad():
                r_ok = (
                    (rade_a.detach() > 0.5)
                    & (rade_z.detach() > 0.15)
                    & ((rade_z.detach() - d_plane_f).abs() < self.occ_thresh)
                )
                w_r = w_r * r_ok.to(dep_h.dtype)
            rade_z_safe = torch.where(r_ok, rade_z, d_plane_f)
            r_err = F.smooth_l1_loss(rade_z_safe, d_plane_f, beta=self.depth_beta, reduction="none")
            loss_rade2d = (w_r * r_err).sum() / w_r.sum().clamp_min(32.0)
            total = total + (rf * dep_decay * self.w_rade) * loss_rade2d

        stats = {}
        if record_stats:
            stats = dict(
                lp_dep2d=float(loss_dep2d.detach()),
                lp_nrm2d=float(loss_nrm2d.detach()),
                lp_rade2d=float(loss_rade2d.detach()),
                lp_2d_px_frac=float(valid.float().mean()),
                lp_2d_ramp=float(rf),
                lp_2d_decay=float(dep_decay),
            )
        return total, stats


    @torch.no_grad()
    def floor_mask_half(
        self,
        depth_hw: torch.Tensor,
        alpha_hw: torch.Tensor,
        plane_id_half: torch.Tensor,
        K_3x3: torch.Tensor,
        w2c_4x4: torch.Tensor,
        cam_id,
        K_cpu=None,
    ) -> torch.Tensor:
        """Half-res detached mask of unobstructed glossy floor pixels (plane_class == 2).
        Uses one-sided foreground occlusion check (dep_h > d_plane - max(0.05, 0.03*d_plane)) so objects on the floor
        are excluded while under-floor reflections (which make dep_h > d_plane) stay included."""
        hh, hw = int(plane_id_half.shape[0]), int(plane_id_half.shape[1])
        dep_h = F.avg_pool2d(depth_hw.detach()[None, None], kernel_size=2, stride=2)[0, 0]
        alp_h = F.avg_pool2d(alpha_hw.detach()[None, None], kernel_size=2, stride=2)[0, 0]
        rays_h = self._get_half_rays(cam_id, hh, hw, K_3x3, K_cpu=K_cpu)
        R = w2c_4x4[:3, :3]
        t = w2c_4x4[:3, 3]
        n_cam_m = self.grid.plane_n @ R.T
        d_cam_m = self.grid.plane_d - (n_cam_m * t[None, :]).sum(dim=-1)
        flip = d_cam_m < 0.0
        n_cam_m = torch.where(flip[:, None], -n_cam_m, n_cam_m)
        d_cam_m = torch.where(flip, -d_cam_m, d_cam_m)
        n_pad = torch.cat((self._dummy_n, n_cam_m), dim=0)
        d_pad = torch.cat((self._dummy_d, d_cam_m), dim=0)
        pid_l = plane_id_half.to(torch.long).clamp(0, self.grid.num_planes)
        is_fl = self.grid.floor_pid_lut[pid_l]
        n_cam = n_pad[pid_l]
        d_cam = d_pad[pid_l]
        denom = -(n_cam * rays_h).sum(dim=-1)
        d_plane = (d_cam / denom.clamp_min(0.12)).clamp(0.15, 30.0)
        margin = torch.clamp(0.03 * d_plane, min=0.05)
        return is_fl & (d_cam > 0.05) & (denom > 0.12) & (alp_h > 0.5) & (dep_h > d_plane - margin)


@torch.no_grad()
def compute_region_texture_map(gt_hwc: torch.Tensor, region_kernel: int = 25) -> torch.Tensor:
    """Standalone half-res noise-subtracted multi-scale RGB stroke envelope g_region [H/2, W/2]."""
    gt_det = gt_hwc.detach()
    gt_h = F.avg_pool2d(gt_det.permute(2, 0, 1)[None], kernel_size=2, stride=2)[0]
    dx_h = (gt_h[:, :, 2:] - gt_h[:, :, :-2]).abs().amax(dim=0)
    dy_h = (gt_h[:, 2:, :] - gt_h[:, :-2, :]).abs().amax(dim=0)
    g_ms = torch.zeros_like(gt_h[0])
    g_ms[:, 1:-1] = torch.maximum(g_ms[:, 1:-1], dx_h)
    g_ms[1:-1, :] = torch.maximum(g_ms[1:-1, :], dy_h)
    g_clean = F.relu(g_ms - 0.030)
    k = max(int(region_kernel), 3)
    return F.max_pool2d(F.max_pool2d(g_clean[None, None], kernel_size=(1, k), stride=1, padding=(0, k // 2)), kernel_size=(k, 1), stride=1, padding=(k // 2, 0))[0, 0]


@torch.no_grad()
def update_tex_ema(
    state: dict,
    means: torch.Tensor,
    w2c_4x4: torch.Tensor,
    K_3x3: torch.Tensor,
    depth_hw: torch.Tensor,
    g_region: torch.Tensor,
    visible: torch.Tensor,
    *,
    ema_decay: float = 0.95,
    depth_tol: float = 0.10,
    K_cpu=None,
) -> torch.Tensor:
    """Zero-extra-render per-Gaussian texture EMA sampled from half-res g_region.
    Guardrail #2: strictly depth-gated (z_i <= D_ED(v, u) + depth_tol) so foreground signs never leak onto
    background walls behind them. Stored in state['lp_tex_ema'] so duplicate/split/remove/zorder auto-propagate it."""
    n = int(means.shape[0])
    dev = means.device
    ema = state.get("lp_tex_ema")
    if ema is None or len(ema) != n or ema.device != dev:
        ema = torch.zeros((n,), dtype=torch.float32, device=dev)
        state["lp_tex_ema"] = ema
    # 100% branchless GPU update (ZERO torch.nonzero / ZERO GPU->CPU syncs!)
    hh, hw = int(g_region.shape[0]), int(g_region.shape[1])
    rh = int(depth_hw.shape[0])
    pool_k = max(1, rh // hh)
    k_scale = 1.0 / float(pool_k)
    dep_h = depth_hw.detach() if pool_k == 1 else F.avg_pool2d(depth_hw.detach()[None, None], kernel_size=pool_k, stride=pool_k)[0, 0]
    pts = means.detach()
    pc = pts @ w2c_4x4[:3, :3].T + w2c_4x4[:3, 3]
    z = pc[:, 2]
    K_src = K_cpu if K_cpu is not None else K_3x3
    fx_h = float(K_src[0, 0]) * k_scale
    fy_h = float(K_src[1, 1]) * k_scale
    cx_h = float(K_src[0, 2]) * k_scale
    cy_h = float(K_src[1, 2]) * k_scale
    zs = z.clamp_min(0.1)
    ux = torch.floor(fx_h * pc[:, 0] / zs + cx_h).long()
    vy = torch.floor(fy_h * pc[:, 1] / zs + cy_h).long()
    in_b = visible & (z > 0.1) & (ux >= 0) & (ux < hw) & (vy >= 0) & (vy < hh)
    ux_c = ux.clamp(0, hw - 1)
    vy_c = vy.clamp(0, hh - 1)
    d_surf = dep_h[vy_c, ux_c]
    upd = in_b & (d_surf > 0.1) & (z <= d_surf + float(depth_tol))
    val = g_region[vy_c, ux_c].to(ema.dtype)
    dec = float(ema_decay)
    ema.copy_(torch.where(upd, dec * ema + (1.0 - dec) * val, ema))
    return ema
