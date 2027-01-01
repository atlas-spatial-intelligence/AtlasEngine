"""Unit, gradient, sign, safety-gate, bs=7 gradfix parity, and timing tests for gut_lidar_plane.py."""
from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gut_lidar_plane as lp
from gsplat.rendering import rasterization
from gsplat.utils import normalized_quat_to_rotmat


def build_synthetic_planes(tmpdir: Path):
    """Build 3 orthogonal planes:
    0: wall    x = 2.0, normal (-1, 0, 0), d = +2.0 (camera at origin sees +side)
    1: ceiling y = 2.5, normal (0, -1, 0), d = +2.5
    2: floor   y = 0.0, normal (0, +1, 0), d =  0.0
    """
    plane_eq = np.array(
        [
            [-1.0, 0.0, 0.0, 2.0],
            [0.0, -1.0, 0.0, 2.5],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    plane_class = np.array([0, 1, 2], dtype=np.int8)
    voxel = 0.04
    origin = np.array([-2.0, -1.0, -2.0], dtype=np.float64)
    dims = np.array([150, 120, 150], dtype=np.int64)

    pts_list, pid_list, cls_list = [], [], []
    # Wall voxels around (2.0, 0.8..1.6, 1.6..2.4) at clean voxel centers
    for iy in np.arange(0.82, 1.62, 0.04):
        for iz in np.arange(1.62, 2.42, 0.04):
            pts_list.append([2.0, iy, iz]); pid_list.append(0); cls_list.append(0)
    # Ceiling voxels around (-0.4..0.4, 2.5, 1.6..2.4) at clean voxel centers
    for ix in np.arange(-0.38, 0.42, 0.04):
        for iz in np.arange(1.62, 2.42, 0.04):
            pts_list.append([ix, 2.5, iz]); pid_list.append(1); cls_list.append(1)
    # Floor voxels around (-0.4..0.4, 0.0, 1.6..2.4) at clean voxel centers
    for ix in np.arange(-0.38, 0.42, 0.04):
        for iz in np.arange(1.62, 2.42, 0.04):
            pts_list.append([ix, 0.0, iz]); pid_list.append(2); cls_list.append(2)

    pts = np.asarray(pts_list, dtype=np.float32)
    ijk = np.floor((pts - origin) / voxel).astype(np.int64)
    keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    uniq_k, idx = np.unique(keys, return_index=True)
    path = tmpdir / "planes_3d.npz"
    np.savez(
        path,
        plane_eq=plane_eq,
        plane_class=plane_class,
        plane_area=np.array([10.0, 10.0, 10.0], dtype=np.float32),
        plane_rms=np.array([0.004, 0.004, 0.004], dtype=np.float32),
        plane_count=np.array([1000, 1000, 1000], dtype=np.int32),
        voxel=np.float64(voxel),
        origin=origin,
        dims=dims,
        keys=uniq_k,
        voxel_plane_id=np.asarray(pid_list, dtype=np.int16)[idx],
        voxel_class=np.asarray(cls_list, dtype=np.int8)[idx],
        voxel_centroid=pts[idx],
    )
    return path


@pytest.fixture
def npz_path(tmp_path: Path) -> Path:
    return build_synthetic_planes(tmp_path)


def test_shortest_axis_matches_rotmat():
    torch.manual_seed(0)
    q = torch.randn(1000, 4, device="cuda", requires_grad=True)
    idx = torch.randint(0, 3, (1000,), device="cuda")
    ax = lp._shortest_axis_from_quat(q, idx)
    R = normalized_quat_to_rotmat(F.normalize(q, dim=-1))
    ref = R[torch.arange(1000, device="cuda"), :, idx]
    err = (ax - ref).abs().max().item()
    assert err < 1e-6, f"shortest axis mismatch: {err}"
    print(f"[PASS] _shortest_axis_from_quat matches rotmat (max err={err:.2e})")


def test_module_a_invariants_and_gradients(npz_path: Path):
    grid = lp.LidarPlaneGrid(npz_path, lp.parse_plane_classes("wall,ceiling"), device="cuda")
    assert grid.num_planes == 3 and grid.num_allowed_planes == 2

    # 4 test points:
    # 0: on wall (x=2.015 -> sd=-0.015, inside 4cm -> MATCH)
    # 1: on ceiling (y=2.51 -> sd=-0.01 -> MATCH)
    # 2: on floor (y=0.005 -> floor excluded -> NO MATCH)
    # 3: louver 6cm in front of wall (x=1.94 -> sd=+0.06 > 0.04 -> NO MATCH)
    means = torch.tensor(
        [[2.015, 1.2, 2.0], [0.0, 2.51, 2.0], [0.0, 0.005, 2.0], [1.94, 1.2, 2.0]],
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    # Scales: point 0 has s_max=0.12 (>0.075), s_mid=0.02, s_min=0.008 (ratio=0.4 > 0.12)
    #         point 1 has tiny s_mid=0.003 so 0.12*0.003=0.00036 < 1.05*0.0008=0.00084 -> must NOT shrink below 0.00084!
    scales_lin = torch.tensor(
        [
            [0.12, 0.02, 0.008],
            [0.005, 0.003, 0.00082],
            [0.15, 0.02, 0.008],
            [0.15, 0.02, 0.008],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    log_scales = scales_lin.log().clone().detach().requires_grad_(True)
    # Quats: rotated 30 deg away from plane normal
    quats = torch.tensor(
        [
            [0.9, 0.1, 0.3, 0.2],
            [0.85, 0.3, 0.1, -0.2],
            [0.9, 0.1, 0.3, 0.2],
            [0.9, 0.1, 0.3, 0.2],
        ],
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    vis = torch.ones(4, dtype=torch.bool, device="cuda")

    mod_a = lp.LidarPlane3DConstraint(
        grid,
        start=0, ramp=1, every=100,
        max_dist=0.04, lateral=0.045, dist_sigma=0.025,
        w_normal=0.05, w_flat=0.02, flat_ratio=0.12, min_thickness=0.0008,
        w_center=0.05, center_beta=0.01, center_deadzone=0.002,
        max_scale=0.075, w_max_scale=0.02,
    )
    loss, stats = mod_a.compute(means, log_scales, quats, vis, step=10, record_stats=True)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    # Check floor (2) & louver (3) got ZERO gradient
    assert means.grad[2:].abs().max().item() == 0.0, "Floor or louver got means grad!"
    assert log_scales.grad[2:].abs().max().item() == 0.0, "Floor or louver got scales grad!"
    assert quats.grad[2:].abs().max().item() == 0.0, "Floor or louver got quats grad!"

    # Check point 0 (x=2.015, plane x=2.0): grad_x > 0 so gradient descent pulls x -> 2.0!
    assert means.grad[0, 0].item() > 0.0, f"Wrong center anchor sign on wall: {means.grad[0]}"
    assert abs(means.grad[0, 1].item()) < 1e-7 and abs(means.grad[0, 2].item()) < 1e-7
    # Check point 0 s_mid (col 1) has ZERO gradient (detached!), s_max (col 0) > 0 (curbs >0.075), s_min (col 2) > 0 (flattens)
    assert log_scales.grad[0, 1].item() == 0.0, f"s_mid not detached! grad={log_scales.grad[0]}"
    assert log_scales.grad[0, 0].item() > 0.0, f"max_scale guard failed! grad={log_scales.grad[0]}"
    assert log_scales.grad[0, 2].item() > 0.0, f"flatness failed! grad={log_scales.grad[0]}"

    # Check point 1 (s_min = 0.00082 < 1.05 * 0.0008 = 0.00084): flatness grad on s_min MUST be 0 (FP16 safe!)
    assert log_scales.grad[1, 2].item() == 0.0, f"FP16 min_thickness floor violated! grad={log_scales.grad[1]}"

    # Check finite-difference gradient match on quats[0]
    eps = 1e-4
    q_fd = torch.zeros(4, device="cuda")
    for k in range(4):
        qp = quats.detach().clone(); qp[0, k] += eps
        qm = quats.detach().clone(); qm[0, k] -= eps
        mod_a.invalidate_cache()
        lp_p, _ = mod_a.compute(means.detach(), log_scales.detach(), qp, vis, step=10)
        lp_m, _ = mod_a.compute(means.detach(), log_scales.detach(), qm, vis, step=10)
        q_fd[k] = (lp_p - lp_m) / (2 * eps)
    rel_err = (quats.grad[0] - q_fd).abs().max().item() / max(q_fd.abs().max().item(), 1e-8)
    assert rel_err < 1e-2, f"Quat FD mismatch: autograd={quats.grad[0]} fd={q_fd} rel={rel_err}"
    print(f"[PASS] Module A invariants, signs, FP16 floor, s_mid detach & quat FD (rel_err={rel_err:.2e})")


def test_module_b_analytic_sign_and_gates(npz_path: Path):
    grid = lp.LidarPlaneGrid(npz_path, lp.parse_plane_classes("wall,ceiling"), device="cuda")
    mod_b = lp.LidarPlane2DConstraint(
        grid,
        start=0, ramp=1,
        w_depth=0.05, depth_beta=0.02, depth_decay=0.3,
        w_nrm2d=0.01, w_rade=0.0, grad_scale=0.15, occ_thresh=0.15,
        device="cuda",
    )

    # Camera at origin looking toward +X (so wall x=2.0 is fronto-parallel at cam z=2.0!)
    # OpenCV cam: +z_cam = +x_world, +x_cam = +z_world, +y_cam = -y_world (down)
    # Check det(R) = +1: row0=[0,0,1], row1=[0,-1,0], row2=[1,0,0] -> det = 1*(0 - (-1)) = +1!
    H, W = 128, 128
    Hh, Wh = H // 2, W // 2
    K = torch.tensor([[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]], device="cuda")
    w2c = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device="cuda",
    )
    # Exact wall x=2.0 -> in camera space z_cam = 2.0 EVERYWHERE!
    pid_half = torch.ones((Hh, Wh), dtype=torch.uint8, device="cuda")  # 1 -> plane 0 (wall)
    alpha = torch.ones((H, W), dtype=torch.float32, device="cuda")
    gt_flat = torch.full((H, W, 3), 0.5, dtype=torch.float32, device="cuda")

    # 1. Exact plane depth z=2.0 -> BOTH dep2d AND nrm2d MUST be 0.0 (proves sign of dy x dx == n_cam!)
    dep_exact = torch.full((H, W), 2.0, dtype=torch.float32, device="cuda", requires_grad=True)
    l0, st0 = mod_b.compute(dep_exact, alpha, gt_flat, pid_half, K, w2c, 0, step=10, total_steps=1000, record_stats=True)
    assert st0["lp_dep2d"] < 1e-6, f"Exact plane dep2d non-zero: {st0['lp_dep2d']}"
    assert st0["lp_nrm2d"] < 1e-6, f"Exact plane nrm2d non-zero (SIGN ERROR?): {st0['lp_nrm2d']}"

    # 2. Perturbed bumpy depth (2.0 + 0.02*sin) -> positive loss & clean finite gradients
    yy, xx = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    dep_bumpy = (2.0 + 0.02 * torch.sin(xx.float() * 0.4) * torch.cos(yy.float() * 0.4)).requires_grad_(True)
    l1, st1 = mod_b.compute(dep_bumpy, alpha, gt_flat, pid_half, K, w2c, 0, step=10, total_steps=1000, record_stats=True)
    l1.backward()
    assert st1["lp_dep2d"] > 1e-4 and st1["lp_nrm2d"] > 1e-4
    assert torch.isfinite(dep_bumpy.grad).all() and dep_bumpy.grad.abs().max().item() > 0

    # 3. High-contrast louver stripes in gt -> grad_gate MUST suppress loss to ~0!
    gt_louver = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    gt_louver[:, (xx[0] // 2) % 2 == 0, :] = 1.0  # 2px periodic louver stripes (1px at half-res)
    dep_bumpy2 = dep_bumpy.detach().clone().requires_grad_(True)
    l_louver, st_louver = mod_b.compute(dep_bumpy2, alpha, gt_louver, pid_half, K, w2c, 0, step=10, total_steps=1000, record_stats=True)
    assert l_louver.item() < 1e-5, f"Louver high-contrast stripes NOT gated out! loss={l_louver.item()}"

    # 4. Foreground object at z=1.5m (0.5m in front of wall z=2.0m > occ_thresh=0.15m) -> MUST get 0 loss!
    dep_fg = torch.full((H, W), 1.5, dtype=torch.float32, device="cuda", requires_grad=True)
    l_fg, st_fg = mod_b.compute(dep_fg, alpha, gt_flat, pid_half, K, w2c, 0, step=10, total_steps=1000, record_stats=True)
    assert l_fg.item() == 0.0, f"Foreground occluder NOT gated out! loss={l_fg.item()}"

    # 5. Late-epoch decay check
    rf_early, dec_early = mod_b._schedule(50000, 113200)
    rf_late, dec_late = mod_b._schedule(113200, 113200)
    assert abs(dec_early - 1.0) < 1e-6 and abs(dec_late - 0.3) < 1e-6
    print(f"[PASS] Module B analytic D_plane/n_cam sign (exact={st0['lp_nrm2d']:.2e}), bumpy={st1['lp_nrm2d']:.4f}, louver_gate={l_louver.item():.2e}, fg_occ=0.0, late_decay=0.3")


def test_bs7_gradfix_and_rade_detach_parity(npz_path: Path):
    """Verify bs=7 means2d.grad & absgrad parity + Module B RaDe detach_means2d=True zero-distortion."""
    grid = lp.LidarPlaneGrid(npz_path, lp.parse_plane_classes("wall,ceiling"), device="cuda")
    torch.manual_seed(42)
    N = 2000
    # Cluster of Gaussians near wall x=2.0
    means = torch.empty((N, 3), device="cuda")
    means[:, 0] = 2.0 + 0.02 * torch.randn(N, device="cuda")
    means[:, 1] = 1.2 + 0.6 * (torch.rand(N, device="cuda") * 2 - 1)
    means[:, 2] = 0.0 + 0.6 * (torch.rand(N, device="cuda") * 2 - 1)
    means.requires_grad_(True)
    log_scales = torch.tensor([[math.log(0.035), math.log(0.025), math.log(0.003)]], device="cuda").expand(N, 3).clone().requires_grad_(True)
    quats = F.normalize(torch.randn(N, 4, device="cuda"), dim=-1).detach().requires_grad_(True)
    opacities = torch.full((N,), 1.0, device="cuda", requires_grad=True)
    sh = torch.zeros((N, 1, 3), device="cuda", requires_grad=True)

    H, W = 128, 128
    K = torch.tensor([[[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]]], device="cuda")
    w2c = torch.tensor(
        [[[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.2], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
        device="cuda",
    )
    gt = torch.full((H, W, 3), 0.5, device="cuda")
    pid_half = torch.ones((H // 2, W // 2), dtype=torch.uint8, device="cuda")

    def run_pass(use_rade: bool):
        m = means.detach().clone().requires_grad_(True)
        ls = log_scales.detach().clone().requires_grad_(True)
        q = quats.detach().clone().requires_grad_(True)
        op = opacities.detach().clone().requires_grad_(True)
        c = sh.detach().clone().requires_grad_(True)
        r, a, info = rasterization(
            m, F.normalize(q, dim=-1), ls.exp(), op.sigmoid(), c, w2c, K, W, H,
            sh_degree=0, packed=False, render_mode="RGB+ED", near_plane=0.1, far_plane=80.0,
            rasterize_mode="classic", absgrad=True,
        )
        info["means2d"].retain_grad()
        loss = (r[0, ..., :3] - gt).abs().mean()
        if use_rade:
            mod_b = lp.LidarPlane2DConstraint(grid, start=0, ramp=1, w_depth=0.0, w_nrm2d=0.0, w_rade=0.05, rade_pixels=512, device="cuda")
            frame = dict(camera=dict(id=0, w=W, h=H), K=K, view=w2c)
            rade_ctx = dict(means=m, quats=F.normalize(q, dim=-1), scales=ls.exp(), opacities=op.sigmoid(), info=info, frame=frame)
            l2d, _ = mod_b.compute(r[0, ..., 3], a[0, ..., 0], gt, pid_half, K[0], w2c[0], 0, step=10, total_steps=1000, rade_ctx=rade_ctx)
            loss = loss + l2d
        (loss / 7.0).backward()
        info["means2d"].grad.mul_(7.0)
        info["means2d"].absgrad.mul_(7.0)
        return info["means2d"].grad.clone(), info["means2d"].absgrad.clone(), m.grad.clone(), q.grad.clone()

    g0, ag0, mg0, qg0 = run_pass(use_rade=False)
    g1, ag1, mg1, qg1 = run_pass(use_rade=True)
    m2d_diff = (g1 - g0).abs().max().item()
    abs_diff = (ag1 - ag0).abs().max().item()
    q_diff = (qg1 - qg0).abs().max().item()
    assert m2d_diff < 1e-9 and abs_diff < 1e-9, f"detach_means2d leaked into means2d/absgrad! {m2d_diff}, {abs_diff}"
    assert q_diff > 1e-6, f"RaDe plane depth produced no quat gradient! {q_diff}"
    print(f"[PASS] bs=7 gradfix parity + RaDe detach_means2d=True (means2d_diff=0.0, absgrad_diff=0.0, quat_grad_delta={q_diff:.3e})")


def bench_scale_1p75m(npz_path: Path):
    """Benchmark Module A speed & peak VRAM on N=1,750,000 Gaussians."""
    grid = lp.LidarPlaneGrid(npz_path, lp.parse_plane_classes("wall,ceiling"), device="cuda")
    N = 1_750_000
    means = torch.randn((N, 3), device="cuda", requires_grad=True)
    log_scales = torch.full((N, 3), math.log(0.01), device="cuda", requires_grad=True)
    quats = F.normalize(torch.randn((N, 4), device="cuda"), dim=-1).detach().requires_grad_(True)
    vis = torch.rand(N, device="cuda") < 0.25
    mod_a = lp.LidarPlane3DConstraint(
        grid, start=0, ramp=1, every=100,
        w_normal=0.05, w_flat=0.02, w_center=0.05, w_max_scale=0.02,
    )
    # Warmup (includes cache lookup)
    loss, _ = mod_a.compute(means, log_scales, quats, vis, step=1)
    loss.backward()
    means.grad = log_scales.grad = quats.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mb = torch.cuda.memory_allocated() / 1e6

    t0 = time.perf_counter()
    for s in range(2, 22):
        loss, _ = mod_a.compute(means, log_scales, quats, vis, step=s)
        loss.backward()
        means.grad = log_scales.grad = quats.grad = None
    torch.cuda.synchronize()
    ms_per_flush = (time.perf_counter() - t0) * 1000.0 / 20.0
    extra_peak_mb = torch.cuda.max_memory_allocated() / 1e6 - base_mb
    print(f"[BENCH] Module A on N=1.75M: {ms_per_flush:.2f} ms/flush ({ms_per_flush/7.0:.2f} ms/step), extra peak VRAM = {extra_peak_mb:.1f} MB")


def test_round2_size_gate_and_tgrid_edge_gate(npz_path: Path):
    """Verify Round-2 Module A scale-size gate (protects <8mm T-grid/sprinkler/text splats)
    and Module B grad_scale=0.06 suppression of low-contrast 0.05 ceiling T-grid lines."""
    grid = lp.LidarPlaneGrid(npz_path, lp.parse_plane_classes("wall,ceiling"), device="cuda")
    # Two ceiling Gaussians at identical off-plane offset y=2.515 (sd=-0.015):
    # 0: tiny T-grid recessed splat s_max=0.005 (<0.008 -> w_size=0.0!)
    # 1: large planar ceiling tile disc s_max=0.030 (>=0.020 -> w_size=1.0!)
    means = torch.tensor([[0.02, 2.515, 2.02], [0.22, 2.515, 2.02]], dtype=torch.float32, device="cuda", requires_grad=True)
    log_scales = torch.tensor([[0.005, 0.004, 0.003], [0.030, 0.025, 0.010]], dtype=torch.float32, device="cuda").log().detach().requires_grad_(True)
    quats = torch.tensor([[0.85, 0.3, 0.1, -0.2], [0.85, 0.3, 0.1, -0.2]], dtype=torch.float32, device="cuda", requires_grad=True)
    vis = torch.ones(2, dtype=torch.bool, device="cuda")

    mod_gated = lp.LidarPlane3DConstraint(
        grid, start=0, ramp=1, every=100,
        w_normal=0.05, w_flat=0.02, flat_ratio=0.14, min_thickness=0.0008,
        w_center=0.01, center_beta=0.01, center_deadzone=0.005,
        max_scale=0.085, w_max_scale=0.02,
        size_gate_min=0.008, size_gate_span=0.012,
    )
    loss, _ = mod_gated.compute(means, log_scales, quats, vis, step=10)
    loss.backward()

    # Tiny <8mm splat MUST have 0.0 center grad, 0.0 flat grad, and 5x smaller normal grad than large disc
    assert means.grad[0].abs().max().item() == 0.0, f"Size gate failed on center grad: {means.grad[0]}"
    assert log_scales.grad[0].abs().max().item() == 0.0, f"Size gate failed on flat grad: {log_scales.grad[0]}"
    assert means.grad[1, 1].item() > 0.0, f"Large disc center grad missing: {means.grad[1]}"
    assert log_scales.grad[1, 2].item() > 0.0 and log_scales.grad[1, 1].item() == 0.0
    q_ratio = quats.grad[0].norm().item() / max(quats.grad[1].norm().item(), 1e-12)
    assert abs(q_ratio - 0.2) < 1e-4, f"Expected 0.2x normal grad ratio on tiny splat, got {q_ratio}"

    # Verify size_gate_min=0.0 reproduces v1 (tiny splat gets equal center/flat/normal grad!)
    m0 = means.detach().clone().requires_grad_(True)
    ls0 = log_scales.detach().clone().requires_grad_(True)
    q0 = quats.detach().clone().requires_grad_(True)
    mod_v1 = lp.LidarPlane3DConstraint(
        grid, start=0, ramp=1, every=100,
        w_normal=0.05, w_flat=0.02, flat_ratio=0.14, min_thickness=0.0008,
        w_center=0.01, center_beta=0.01, center_deadzone=0.005,
        size_gate_min=0.0,
    )
    l_v1, _ = mod_v1.compute(m0, ls0, q0, vis, step=10)
    l_v1.backward()
    assert m0.grad[0, 1].item() > 0.0 and ls0.grad[0, 2].item() > 0.0

    # Verify Module B grad_scale=0.06 suppresses low-contrast 0.05 grey T-grid lines >15x vs grad_scale=0.15
    H, W = 128, 128
    K = torch.tensor([[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]], device="cuda")
    w2c = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], device="cuda")
    pid_half = torch.ones((H // 2, W // 2), dtype=torch.uint8, device="cuda")
    alpha = torch.ones((H, W), dtype=torch.float32, device="cuda")
    yy, xx = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    dep_bumpy = 2.0 + 0.02 * torch.sin(xx.float() * 0.4) * torch.cos(yy.float() * 0.4)
    # 0.05-contrast T-grid stripes across the image (simulating grey ceiling grid grooves)
    gt_tgrid = torch.full((H, W, 3), 0.70, dtype=torch.float32, device="cuda")
    gt_tgrid[:, (xx[0] // 2) % 2 == 0, :] = 0.65  # 0.05 contrast!
    mb_15 = lp.LidarPlane2DConstraint(grid, start=0, ramp=1, w_depth=0.06, w_nrm2d=0.025, grad_scale=0.15, device="cuda")
    mb_06 = lp.LidarPlane2DConstraint(grid, start=0, ramp=1, w_depth=0.06, w_nrm2d=0.025, grad_scale=0.06, device="cuda")
    # Compare raw weighted gradient norms on a uniform 0.05-contrast pattern:
    # Note normalized loss divides by sum(w), so verify grad_gate value directly + mixed smooth+T-grid suppression!
    gt_mixed = torch.full((H, W, 3), 0.70, dtype=torch.float32, device="cuda")
    gt_mixed[:, 40:88, :] = gt_tgrid[:, 40:88, :]  # T-grid band in middle, smooth tile on flanks
    d15 = dep_bumpy.clone().requires_grad_(True)
    l15, _ = mb_15.compute(d15, alpha, gt_mixed, pid_half, K, w2c, 0, step=10, total_steps=1000)
    l15.backward()
    d06 = dep_bumpy.clone().requires_grad_(True)
    l06, _ = mb_06.compute(d06, alpha, gt_mixed, pid_half, K, w2c, 0, step=10, total_steps=1000)
    l06.backward()
    g_band_15 = d15.grad[:, 48:80].abs().mean().item()
    g_band_06 = d06.grad[:, 48:80].abs().mean().item()
    ratio = g_band_15 / max(g_band_06, 1e-12)
    assert ratio > 10.0, f"Expected >10x T-grid grad suppression at grad_scale=0.06, got {ratio:.2f}x"
    print(f"[PASS] Round-2 size-gate (tiny ctr/flat=0.0, nrm={q_ratio:.2f}x, v1-compat OK) & T-grid grad_scale=0.06 ({ratio:.1f}x suppression)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        npz = build_synthetic_planes(Path(td))
        test_shortest_axis_matches_rotmat()
        test_module_a_invariants_and_gradients(npz)
        test_module_b_analytic_sign_and_gates(npz)
        test_bs7_gradfix_and_rade_detach_parity(npz)
        test_round2_size_gate_and_tgrid_edge_gate(npz)
        bench_scale_1p75m(npz)
    print("ALL TESTS PASSED!")
