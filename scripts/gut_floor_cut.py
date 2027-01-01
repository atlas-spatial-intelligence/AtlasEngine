"""Floor height field cut, zero-NaN extrapolated floor query, and deep-layer opacity penalty.

Upgraded in trainer-staged-v23-clarity-reflect:
  - FloorField.depth_below_extrap(means): nearest-valid-cell distance-transform fill inside the 25 cm height grid
    plus fallback to the nearest confirmed LiDAR floor plane (from lidar-planes-v2) or global RANSAC floor plane
    outside grid bounds. Eliminates NaN leaks under baseboards, thresholds, and doorways for floor_cut, 3-ch LOS,
    free-space guards, and dual-PLY export.
  - FloorField.in_corridor_xz(means, pad_m=0.5): distance-transform X-Z footprint check around valid scanned floor cells.
  - Backward-compatible depth_below() and below() preserved.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def load_floor_planes_npz(planes_3d_path) -> dict | None:
    """Load confirmed floor planes (class_id == 2) from lidar-planes-v2/planes_3d.npz."""
    if planes_3d_path is None:
        return None
    with np.load(planes_3d_path, allow_pickle=False) as d:
        plane_eq = np.asarray(d["plane_eq"], dtype=np.float32)
        plane_class = np.asarray(d["plane_class"], dtype=np.int64)
        v_pid = np.asarray(d["voxel_plane_id"], dtype=np.int64)
        v_cent = np.asarray(d["voxel_centroid"], dtype=np.float32)
    fids = np.flatnonzero(plane_class == 2)
    if len(fids) == 0:
        return None
    eqs = []
    centers = []
    for pid in fids:
        eq = plane_eq[pid].copy()
        nrm = float(np.linalg.norm(eq[:3]))
        if nrm < 1e-6:
            continue
        eq /= nrm
        if eq[1] < 0.0:
            eq = -eq
        if eq[1] < 0.5:
            continue
        sel = v_pid == pid
        c = v_cent[sel].mean(axis=0) if sel.any() else np.zeros(3, dtype=np.float32)
        eqs.append(eq)
        centers.append(c)
    if not eqs:
        return None
    return dict(
        eq=np.stack(eqs, axis=0).astype(np.float32),
        centers=np.stack(centers, axis=0).astype(np.float32),
    )


class FloorField:
    def __init__(self, grid: dict, device="cuda", floor_planes: dict | None = None):
        self.origin = torch.as_tensor(np.asarray(grid["origin"], np.float32), device=device)
        self.cell = float(grid["cell"])
        h_np = np.asarray(grid["heights"], np.float32)
        self.heights = torch.as_tensor(h_np, device=device)
        self.report = grid.get("report", {})
        plane_np = np.asarray(grid.get("plane", [0.0, 1.0, 0.0, 0.0]), np.float32)
        if plane_np[1] < 0:
            plane_np = -plane_np
        self.global_plane = torch.as_tensor(plane_np, dtype=torch.float32, device=device)

        # Precompute nearest-valid-cell fill & Euclidean distance (m) to valid scanned floor cells
        valid_np = np.isfinite(h_np)
        if valid_np.any():
            dist_cells, indices = distance_transform_edt(~valid_np, return_indices=True)
            h_extrap_np = h_np[indices[0], indices[1]].astype(np.float32)
            dist_m_np = (dist_cells * self.cell).astype(np.float32)
        else:
            nx, nz = h_np.shape
            ii, kk = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
            cx = float(grid["origin"][0]) + (ii + 0.5) * self.cell
            cz = float(grid["origin"][1]) + (kk + 0.5) * self.cell
            h_extrap_np = (-(plane_np[3] + plane_np[0] * cx + plane_np[2] * cz) / max(float(plane_np[1]), 1e-6)).astype(np.float32)
            dist_m_np = np.full((nx, nz), float("inf"), np.float32)
        self.heights_extrap = torch.as_tensor(h_extrap_np, dtype=torch.float32, device=device)
        self.valid_dist_m = torch.as_tensor(dist_m_np, dtype=torch.float32, device=device)

        if floor_planes is not None and len(floor_planes.get("eq", ())) > 0:
            self.floor_planes_eq = torch.as_tensor(np.asarray(floor_planes["eq"], np.float32), device=device)
            self.floor_planes_centers = torch.as_tensor(np.asarray(floor_planes["centers"], np.float32), device=device)
        else:
            self.floor_planes_eq = None
            self.floor_planes_centers = None

    @classmethod
    def from_cloud(cls, xyz: np.ndarray, device="cuda", planes_3d_path=None):
        import gut_mirror
        fp = load_floor_planes_npz(planes_3d_path) if planes_3d_path is not None else None
        return cls(gut_mirror.floor_grid(np.asarray(xyz, np.float64)), device=device, floor_planes=fp)

    @torch.no_grad()
    def floor_y_extrap(self, xyz: torch.Tensor) -> torch.Tensor:
        """Guaranteed finite local floor height y_floor(x, z) everywhere (nearest valid cell + floor-plane fallback)."""
        pts = xyz.detach().float()
        ix = torch.floor((pts[:, 0] - self.origin[0]) / self.cell).long()
        iz = torch.floor((pts[:, 2] - self.origin[1]) / self.cell).long()
        nx, nz = self.heights_extrap.shape
        in_grid = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
        h_grid = self.heights_extrap[ix.clamp(0, nx - 1), iz.clamp(0, nz - 1)]
        px = pts[:, 0]
        pz = pts[:, 2]
        if self.floor_planes_eq is not None:
            dx = px[:, None] - self.floor_planes_centers[None, :, 0]
            dz = pz[:, None] - self.floor_planes_centers[None, :, 2]
            best = (dx * dx + dz * dz).argmin(dim=1)
            eq = self.floor_planes_eq[best]
            h_out = -(eq[:, 3] + eq[:, 0] * px + eq[:, 2] * pz) / eq[:, 1].clamp_min(1e-6)
        else:
            g = self.global_plane
            h_out = -(g[3] + g[0] * px + g[2] * pz) / g[1].clamp_min(1e-6)
        return torch.where(in_grid, h_grid, h_out)

    @torch.no_grad()
    def depth_below(self, means: torch.Tensor) -> torch.Tensor:
        """Legacy: metres below the floor (> 0 under it); NaN where the centre's cell has no floor estimate."""
        xyz = means.detach().float()
        ix = torch.floor((xyz[:, 0] - self.origin[0]) / self.cell).long()
        iz = torch.floor((xyz[:, 2] - self.origin[1]) / self.cell).long()
        nx, nz = self.heights.shape
        ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
        h = self.heights[ix.clamp(0, nx - 1), iz.clamp(0, nz - 1)]
        h = torch.where(ok, h, torch.full_like(h, float("nan")))
        return h - xyz[:, 1]

    @torch.no_grad()
    def depth_below_extrap(self, means: torch.Tensor) -> torch.Tensor:
        """Zero-NaN metres below the extrapolated floor (> 0 under floor, <= 0 on/above floor)."""
        xyz = means.detach().float()
        return self.floor_y_extrap(xyz) - xyz[:, 1]

    @torch.no_grad()
    def in_corridor_xz(self, means: torch.Tensor, pad_m: float = 0.5) -> torch.Tensor:
        """True if (x, z) lies within pad_m horizontally of a valid scanned floor cell."""
        xyz = means.detach().float()
        ix = torch.floor((xyz[:, 0] - self.origin[0]) / self.cell).long()
        iz = torch.floor((xyz[:, 2] - self.origin[1]) / self.cell).long()
        nx, nz = self.valid_dist_m.shape
        # Exact distance outside grid bounds: add Manhattan/Euclidean margin to clamped edge cell
        x_lo = self.origin[0]
        z_lo = self.origin[1]
        x_hi = self.origin[0] + nx * self.cell
        z_hi = self.origin[1] + nz * self.cell
        dx_out = torch.relu(x_lo - xyz[:, 0]) + torch.relu(xyz[:, 0] - x_hi)
        dz_out = torch.relu(z_lo - xyz[:, 2]) + torch.relu(xyz[:, 2] - z_hi)
        edge_dist = torch.hypot(dx_out, dz_out)
        cell_dist = self.valid_dist_m[ix.clamp(0, nx - 1), iz.clamp(0, nz - 1)]
        return (cell_dist + edge_dist) <= float(pad_m)

    def below(self, means: torch.Tensor, depth: float, extrap: bool = True) -> torch.Tensor:
        if extrap:
            return self.depth_below_extrap(means) > float(depth)
        d = self.depth_below(means)
        return torch.isfinite(d) & (d > float(depth))

    def state(self) -> dict:
        out = dict(
            origin=self.origin.cpu().numpy(),
            cell=self.cell,
            heights=self.heights.cpu().numpy(),
            plane=self.global_plane.cpu().numpy(),
        )
        if self.floor_planes_eq is not None:
            out["floor_planes"] = dict(
                eq=self.floor_planes_eq.cpu().numpy(),
                centers=self.floor_planes_centers.cpu().numpy(),
            )
        return out


def deep_opacity_penalty(opacity_logits, depth_below, visible, start=.3, ramp=.1):
    """Mean over visible Gaussians of sigmoid(opacity) x clamp((depth_below - start) / ramp, 0, 1); NaN depth -> 0."""
    weight = ((torch.nan_to_num(depth_below, nan=-1.) - start) / ramp).clamp(0, 1) * visible.to(opacity_logits.dtype)
    return (opacity_logits.sigmoid() * weight).sum() / visible.to(opacity_logits.dtype).sum().clamp_min(1)
