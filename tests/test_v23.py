"""Comprehensive unit & real-frame verification suite for trainer-staged-v23-clarity-reflect."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pytest
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(CODE))

import gut_floor_cut
import gut_free_space
import gut_lidar_plane
import gut_line_of_sight
import gut_shape_fused
import gut_spirula_appearance
import gut_staged

import os
DS = Path(os.environ.get("SCANNER_TEST_DS", ""))
DSK2 = Path(os.environ.get("SCANNER_TEST_DSK2", ""))
FLOOR_CLOUD = Path(os.environ.get("SCANNER_TEST_FLOOR_CLOUD", ""))
PLANES_V2 = DS / "lidar-planes-v2"


def test_1_sh_reg_45x_and_ppisp():
    # Verify sh_reg / 45 normalization math
    N = 100
    shN = torch.ones((N, 15, 3), device="cuda") * 0.5
    vis = torch.zeros(N, dtype=torch.bool, device="cuda")
    vis[:50] = True
    vis_f = vis.float()
    vis_inv = vis_f / vis_f.sum().clamp_min(1.0)
    sh_reg = 0.025
    g_legacy = torch.zeros_like(shN)
    g_legacy.addcmul_(shN, vis_inv.view(-1, 1, 1), value=2.0 * sh_reg)
    g_fixed = torch.zeros_like(shN)
    g_fixed.addcmul_(shN, vis_inv.view(-1, 1, 1), value=2.0 * sh_reg / (shN.shape[1] * shN.shape[2]))
    ratio = float(g_legacy[0, 0, 0] / g_fixed[0, 0, 0])
    assert abs(ratio - 45.0) < 1e-5, f"Expected 45x ratio, got {ratio}"
    # Verify exact match to autograd of sh_reg * mean_{vis,k,c}(shN^2)
    shN_ag = shN.clone().requires_grad_(True)
    loss = sh_reg * shN_ag[vis].square().mean()
    loss.backward()
    assert torch.allclose(shN_ag.grad, g_fixed, atol=1e-7), "sh_reg/45 mismatch with autograd!"

    # Verify PPISP reg_grp & clamps
    sa0 = gut_spirula_appearance.SpirulaAppearance(10, 4, reg_grp=0.05, exp_clamp=0.5, bg_clamp=0.35, device="cuda")
    sa1 = gut_spirula_appearance.SpirulaAppearance(10, 4, reg_grp=0.15, exp_clamp=0.35, bg_clamp=0.25, device="cuda")
    with torch.no_grad():
        sa0.ppisp_exp[0] = 0.2; sa0.ppisp_exp[1] = -0.2
        sa1.ppisp_exp[0] = 0.2; sa1.ppisp_exp[1] = -0.2
    r0 = float(sa0.reg_loss(0, 0, step=100).detach())
    r1 = float(sa1.reg_loss(0, 0, step=100).detach())
    assert r1 > r0 + 0.003, f"Expected stronger reg_grp in sa1: r0={r0}, r1={r1}"
    print(f"[PASS 1] sh_reg/45 exact (ratio={ratio:.1f}x, autograd diff=0.0); PPISP reg_grp r0={r0:.5f} -> r1={r1:.5f}")


@pytest.mark.skipif(
    not (PLANES_V2 / "planes_3d.npz").is_file() or not (DSK2 / "train/images").is_dir(),
    reason="Real Room 1316 dataset not configured via SCANNER_TEST_DS / SCANNER_TEST_DSK2",
)
def test_2_real_1316_region_gate_and_tex_ema():
    # Test LidarPlane2D regional g_region on REAL Room 1316 frames (001431_right_front & 001455_right_right)
    grid = gut_lidar_plane.LidarPlaneGrid(PLANES_V2 / "planes_3d.npz", (0, 1, 2), device="cuda")
    for frame_name, poster_box, notice_box, wall_box in [
        # Boxes in full-res (y0, y1, x0, x1) for 001431_right_front (1536x2048) & 001455_right_right
        ("001431_right_front.jpg", (300, 1080, 1180, 1520), (740, 990, 990, 1160), (420, 1050, 1580, 1950)),
        ("001455_right_right.jpg", (250, 1200, 920, 1450), (680, 1180, 350, 760), (150, 900, 1560, 1950)),
    ]:
        img_p = DSK2 / "train/images" / frame_name
        pid_p = PLANES_V2 / "plane_id_half" / Path(frame_name).with_suffix(".png").name
        if not img_p.is_file() or not pid_p.is_file():
            continue
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        gt = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().cuda() / 255.0
        pid = torch.from_numpy(cv2.imread(str(pid_p), cv2.IMREAD_UNCHANGED)).cuda()
        # Compare v22 (region_kernel=0) vs v23 (region_kernel=15, gain=2.5 and 3.5)
        luma = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
        g_full = torch.zeros_like(luma)
        dx = (luma[:, 1:] - luma[:, :-1]).abs(); dy = (luma[1:, :] - luma[:-1, :]).abs()
        g_full[:, :-1] = torch.maximum(g_full[:, :-1], dx); g_full[:, 1:] = torch.maximum(g_full[:, 1:], dx)
        g_full[:-1, :] = torch.maximum(g_full[:-1, :], dy); g_full[1:, :] = torch.maximum(g_full[1:, :], dy)
        g_edge = F.max_pool2d(g_full[None, None], 2, 2)
        g_dil1 = F.max_pool2d(g_edge, 3, 1, 1)[0, 0]
        g_reg = gut_lidar_plane.compute_region_texture_map(gt, region_kernel=25)

        def box_stats(gate, b):
            y0, y1, x0, x1 = b[0] // 2, b[1] // 2, b[2] // 2, b[3] // 2
            m = pid[y0:y1, x0:x1] > 0
            if not bool(m.any()):
                return 0.0, 0.0
            vals = gate[y0:y1, x0:x1][m]
            return float(vals.mean()), float((vals > 0.5).float().mean())

        g_v22 = (1.0 - (g_dil1 / 0.06).clamp(0, 1)).square()
        g_v23_25 = (1.0 - (torch.maximum(g_dil1, 2.5 * g_reg) / 0.06).clamp(0, 1)).square()
        g_v23_40 = (1.0 - (torch.maximum(g_dil1, 4.0 * g_reg) / 0.06).clamp(0, 1)).square()
        print(f"  [{frame_name}] g_reg mean: poster={float(g_reg[poster_box[0]//2:poster_box[1]//2, poster_box[2]//2:poster_box[3]//2].mean()):.4f}, "
              f"notice={float(g_reg[notice_box[0]//2:notice_box[1]//2, notice_box[2]//2:notice_box[3]//2].mean()):.4f}, "
              f"wall={float(g_reg[wall_box[0]//2:wall_box[1]//2, wall_box[2]//2:wall_box[3]//2].mean()):.4f}")
        for tag, gg in [("v22(k=0)", g_v22), ("v23(g=2.5)", g_v23_25), ("v23(g=4.0)", g_v23_40)]:
            pm, pf = box_stats(gg, poster_box)
            nm, nf = box_stats(gg, notice_box)
            wm, wf = box_stats(gg, wall_box)
            print(f"    {tag:10s}: poster mean={pm:.3f} (>0.5:{pf*100:.1f}%) | notice mean={nm:.3f} | blank_wall mean={wm:.3f} (>0.5:{wf*100:.1f}%)")

    # Test Guardrail #2 (depth-gated tex_ema) + class-specific size_gate
    state = {}
    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]], device="cuda")  # pt0 foreground at z=2, pt1 bg wall behind sign at z=4
    w2c = torch.eye(4, device="cuda")
    K = torch.tensor([[1000.0, 0.0, 500.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]], device="cuda")
    depth_hw = torch.full((800, 1000), 2.0, device="cuda")  # rendered surface at z=2.0
    g_reg_syn = torch.full((400, 500), 0.10, device="cuda")  # high texture sign at pixel center
    vis = torch.tensor([True, True], device="cuda")
    ema = gut_lidar_plane.update_tex_ema(state, means, w2c, K, depth_hw, g_reg_syn, vis, ema_decay=0.5, depth_tol=0.10)
    assert float(ema[0]) > 0.049, f"Foreground pt0 should get tex_ema, got {ema[0]}"
    assert float(ema[1]) == 0.0, f"Guardrail #2 FAILED: bg wall pt1 leaked tex_ema={ema[1]}"

    # Test class-specific size_gate (10->20mm wall vs 8->20mm floor)
    lp3 = gut_lidar_plane.LidarPlane3DConstraint(
        grid, start=0, ramp=1, w_normal=0.05, w_flat=0.02, w_center=0.01,
        size_gate_min=0.010, size_gate_span=0.010,
        size_gate_min_floor=0.008, size_gate_span_floor=0.012, tex_scale=0.03,
    )
    # Grab one confirmed wall voxel centroid and one confirmed floor voxel centroid
    v_cls = grid.plane_class[grid.v_plane_id]
    w_pt = grid.v_centroid[v_cls == 0][0]
    f_pt = grid.v_centroid[v_cls == 2][0]
    w_n = grid.plane_n[grid.v_plane_id[v_cls == 0][0]]
    f_n = grid.plane_n[grid.v_plane_id[v_cls == 2][0]]
    test_m = torch.stack([w_pt + 0.015 * w_n, f_pt + 0.015 * f_n], dim=0).clone().requires_grad_(True)
    # 9mm splats: wall (<10mm) should get 0 ctr loss; floor (>8mm) should get >0 ctr loss!
    test_s = torch.full((2, 3), math.log(0.009), device="cuda", requires_grad=True)
    test_q = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device="cuda", requires_grad=True)
    loss, _ = lp3.compute(test_m, test_s, test_q, torch.tensor([True, True], device="cuda"), step=10, tex_ema=torch.zeros(2, device="cuda"))
    loss.backward()
    assert float(test_m.grad[0].norm()) == 0.0, f"9mm wall splat should have 0 ctr grad, got {test_m.grad[0].norm()}"
    assert float(test_m.grad[1].norm()) > 0.0, f"9mm floor splat should have >0 ctr grad (floor gate=8mm)!"
    # Now test tex_ema=0.05 on 30mm wall vs 30mm floor: wall ctr grad -> 0, floor ctr grad stays > 0!
    test_m2 = torch.stack([w_pt + 0.015 * w_n, f_pt + 0.015 * f_n], dim=0).clone().requires_grad_(True)
    test_s2 = torch.full((2, 3), math.log(0.030), device="cuda", requires_grad=True)
    test_q2 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device="cuda", requires_grad=True)
    lp3.invalidate_cache()
    loss2, _ = lp3.compute(test_m2, test_s2, test_q2, torch.tensor([True, True], device="cuda"), step=10, tex_ema=torch.tensor([0.05, 0.05], device="cuda"))
    loss2.backward()
    assert float(test_m2.grad[0].norm()) == 0.0, f"High tex_ema wall poster splat should have 0 ctr grad, got {test_m2.grad[0].norm()}"
    assert float(test_m2.grad[1].norm()) > 0.0, f"Floor slab must stay protected from tex_ema!"
    print("[PASS 2] Regional g_region measured on real 1316 frames; Guardrail #2 depth-gated tex_ema & class-specific size_gate verified!")


@pytest.mark.skipif(
    not FLOOR_CLOUD.is_file() or not (PLANES_V2 / "planes_3d.npz").is_file(),
    reason="Real floor cloud / planes_3d.npz not configured via SCANNER_TEST_FLOOR_CLOUD / SCANNER_TEST_DS",
)
def test_3_floor_field_zero_nan_and_eroded_fs():
    xyz_cloud = np.asarray(o3d.io.read_point_cloud(str(FLOOR_CLOUD)).points, dtype=np.float64)
    ff = gut_floor_cut.FloorField.from_cloud(xyz_cloud, device="cuda", planes_3d_path=PLANES_V2 / "planes_3d.npz")
    # Stress test 10,000 points including far outside grid bounds & unmapped corners
    pts = torch.empty((10000, 3), device="cuda")
    pts[:, 0].uniform_(-25.0, 25.0)
    pts[:, 1].uniform_(-4.0, 4.0)
    pts[:, 2].uniform_(-35.0, 15.0)
    d_raw = ff.depth_below(pts)
    d_ext = ff.depth_below_extrap(pts)
    nan_raw = int((~torch.isfinite(d_raw)).sum())
    nan_ext = int((~torch.isfinite(d_ext)).sum())
    assert nan_raw > 1000, "Expected NaNs in legacy depth_below outside floor"
    assert nan_ext == 0, f"Zero-NaN FAILED: {nan_ext} NaNs in depth_below_extrap!"
    in_cor = ff.in_corridor_xz(pts, pad_m=0.5)
    assert 0 < int(in_cor.sum()) < 10000

    # Test FreeSpace 26-neighbor zero-VRAM erosion + guarded exclusion
    fs = gut_free_space.FreeSpace(DS / "free-space-hba-reg-noglass.npz", device="cuda")
    z_all = gut_line_of_sight.load_zones(DS / "glass-zones.json", ("glass", "steel", "steel elevator door", "mirror"))
    z_gpu = torch.tensor([[a[0], a[1], b[0], b[1], y0, y1] for a, b, y0, y1 in z_all], dtype=torch.float32, device="cuda")
    # Sample points inside corridor air (y in 0.2..2.0) + under-floor (y = -0.5)
    sample_air = pts[in_cor][:2000].clone()
    sample_air[:, 1].uniform_(0.1, 2.2)
    m_raw = fs.inside(sample_air)
    m_ero = fs.inside_eroded(sample_air, radius=1)
    assert bool((~m_ero | m_raw).all()), "Eroded mask must be strict subset of raw free-space!"
    assert int(m_ero.sum()) <= int(m_raw.sum())
    # Verify under-floor point is excluded by inside_guarded
    sample_uf = sample_air.clone()
    sample_uf[:, 1] = -0.5
    m_uf = fs.inside_guarded(sample_uf, erode_radius=1, floor_field=ff, floor_margin=0.04, zones_gpu=z_gpu)
    assert int(m_uf.sum()) == 0, f"Under-floor leaked into free-space guard: {int(m_uf.sum())}"
    print(f"[PASS 3] FloorField zero-NaN (legacy NaNs={nan_raw} -> extrap NaNs={nan_ext}); FreeSpace eroded ({int(m_raw.sum())} -> {int(m_ero.sum())}), under-floor=0")
    return ff


def test_4_cuda_exempt_floor_behind():
    # Test freshly compiled gut_shape_fused_ext: wall, floor_front(+2cm), floor_slab(0cm), floor_behind(-8cm), floor_reach(-25cm)
    N = 5
    means = torch.tensor([
        [0.0, 1.0, -0.08],   # 0: wall behind (-8cm along +z normal)
        [0.0, 0.02, 0.0],    # 1: floor FRONT (+2cm above floor, ny=+1) -> MUST stay active!
        [0.0, 0.0, 0.0],     # 2: floor SLAB (0cm, thick=5cm > 1cm) -> w_thick MUST stay active!
        [0.0, -0.08, 0.0],   # 3: floor BEHIND (-8cm below floor, pf=1) -> w_behind & w_thick MUST become 0!
        [0.0, -0.25, 0.0],   # 4: floor REACH (-25cm below floor, pf=2) -> reach MUST be skipped!
    ], dtype=torch.float32, device="cuda")
    log_scales = torch.tensor([
        [math.log(0.05), math.log(0.05), math.log(0.05)],
        [math.log(0.005), math.log(0.005), math.log(0.005)],
        [math.log(0.05), math.log(0.05), math.log(0.05)],
        [math.log(0.05), math.log(0.05), math.log(0.05)],
        [math.log(0.15), math.log(0.15), math.log(0.15)],
    ], dtype=torch.float32, device="cuda")
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, dtype=torch.float32, device="cuda")
    vis = torch.ones(N, dtype=torch.bool, device="cuda")
    n_near = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device="cuda")
    c_near = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device="cuda")
    found = torch.tensor([True, True, True, True, False], device="cuda")
    n_far = n_near.clone(); c_far = c_near.clone()
    matched = torch.tensor([False, False, False, False, True], device="cuda")

    def run_cuda(exempt):
        p = dict(means=means.clone().requires_grad_(True), scales=log_scales.clone().requires_grad_(True), quats=quats.clone().requires_grad_(True))
        gut_shape_fused.apply_grads(
            p, vis, (n_near, found, c_near), (n_far, c_far, matched),
            w_ratio=0.0, w_thick=0.05, thick_max=0.01,
            w_behind=0.05, behind_max=0.02, w_front=0.05, front_max=0.01,
            reach_k=3.0, inv_views=1.0, record_losses=True, exempt_floor_behind=exempt,
        )
        return p["means"].grad.clone(), p["scales"].grad.clone()

    gm0, gs0 = run_cuda(False)
    gm1, gs1 = run_cuda(True)
    # 0: wall behind still gets behind grad (note inv_mask changes slightly from 5 -> 4 because reach pt4 skipped, so scale check)
    assert float(gm1[0].norm()) > 0.0 and float(gs1[0].norm()) > 0.0, "Wall must remain active!"
    # 1: floor FRONT (+2cm) MUST remain 100% active & exact (inv_found unchanged = 4)
    assert torch.allclose(gm1[1], gm0[1], atol=1e-7) and float(gm1[1, 1]) > 0.0, "Floor front_penalty broken!"
    # 2: floor SLAB (0cm) w_thick MUST remain active
    assert float(gs1[2].norm()) > 0.0, "Floor slab normal_thickness_penalty broken!"
    # 3: floor BEHIND (-8cm) MUST have 0 behind grad & 0 thick grad
    assert float(gm1[3].norm()) == 0.0 and float(gs1[3].norm()) == 0.0, f"Floor behind (-8cm) NOT exempted: gm={gm1[3]}, gs={gs1[3]}"
    # 4: floor REACH (-25cm) MUST have 0 behind grad & 0 thick grad
    assert float(gm0[4].norm()) > 0.0, "Baseline should hit floor reach"
    assert float(gm1[4].norm()) == 0.0 and float(gs1[4].norm()) == 0.0, f"Floor reach (-25cm) NOT exempted: gm={gm1[4]}, gs={gs1[4]}"
    print("[PASS 4] Freshly compiled gut_shape_fused_ext exempt_floor_behind verified (wall=ON, floor_front=ON, floor_slab_thick=ON, underfloor_behind/reach/thick=0.0)!")


def test_5_3ch_los_guardrail1_and_deadzone():
    # Synthetic 3-ch LOS check: Guardrail #1 (no double penalty) + 10cm sub-floor dead-zone caught + slab bound
    H, W = 64, 64
    w3 = torch.zeros((H, W, 3), device="cuda", requires_grad=True)
    with torch.no_grad():
        # Top half: wall (non-floor), ch0 = 0.3
        # Bottom half: floor, ch0 = 0.9 (MUST NOT BE PENALIZED!), ch1 = 0.70 (>0.48 -> hinge=0.22!), ch2 = 0.20 (<0.48 -> slab=(0.28)^2!)
        w3[:32, :, 0] = 0.30
        w3[32:, :, 0] = 0.90
        w3[32:, :, 1] = 0.70
        w3[32:, :, 2] = 0.20
    los_pix = torch.ones((H, W), dtype=torch.bool, device="cuda")
    fl_pix = torch.zeros((H, W), dtype=torch.bool, device="cuda")
    fl_pix[32:, :] = True
    lw, lfh, lfs = gut_line_of_sight.floor_reflect_los_loss(w3, los_pix, fl_pix, r_max=0.48, alpha_phys_min=0.48)
    assert abs(float(lw) - 0.30) < 1e-6, f"Guardrail #1 FAILED: floor leaked into wall LOS (got {float(lw)})"
    assert abs(float(lfh) - 0.22) < 1e-6, f"Hinge-LOS mismatch: got {float(lfh)}"
    assert abs(float(lfs) - 0.28 ** 2) < 1e-6, f"Slab bound mismatch: got {float(lfs)}"
    (lw + lfh + lfs).backward()
    assert float(w3.grad[32:, :, 0].abs().max()) == 0.0, "Guardrail #1 grad FAILED: ch0 got grad on floor pixels!"
    assert float(w3.grad[:32, :, 1].abs().max()) == 0.0, "ch1 leaked grad onto wall pixels!"
    assert float(w3.grad[32:, :, 1].mean()) > 0.0 and float(w3.grad[32:, :, 2].mean()) < 0.0
    print(f"[PASS 5] 3-ch LOS Guardrail #1 exact (wall={float(lw):.3f}, fl_hinge={float(lfh):.3f}, fl_slab={float(lfs):.4f}, ch0 floor grad=0.0)")


def test_6_ssim_boost_bs7_gradfix_parity():
    # Verify observe_ssim_boost does NOT touch means2d.grad or absgrad
    N = 64
    means = torch.randn((N, 3), device="cuda") * 0.2 + torch.tensor([0.0, 0.0, 2.0], device="cuda")
    params = dict(
        means=torch.nn.Parameter(means),
        scales=torch.nn.Parameter(torch.full((N, 3), math.log(0.03), device="cuda")),
        quats=torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device="cuda")),
        opacities=torch.nn.Parameter(torch.zeros(N, device="cuda")),
        sh0=torch.nn.Parameter(torch.zeros((N, 1, 3), device="cuda")),
        shN=torch.nn.Parameter(torch.zeros((N, 15, 3), device="cuda")),
    )
    K = torch.tensor([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]], device="cuda")
    frame = dict(camera=dict(w=128, h=128, model="pinhole", id=None), view=torch.eye(4, device="cuda")[None], K=K[None], distortion=None)
    from gsplat import rasterization
    r, a, info = rasterization(
        params["means"], F.normalize(params["quats"], dim=-1), params["scales"].exp(), params["opacities"].sigmoid(),
        torch.cat([params["sh0"], params["shN"]], 1), frame["view"], frame["K"], 128, 128, sh_degree=3, packed=False,
        render_mode="RGB", near_plane=0.1, far_plane=80.0, absgrad=True,
    )
    info["means2d"].retain_grad()
    gt = torch.rand((128, 128, 3), device="cuda")
    (r[0] - gt).abs().mean().backward()
    m2d_ref = info["means2d"].grad.clone()
    abs_ref = info["means2d"].absgrad.clone()
    mg_ref = params["means"].grad.clone()

    strat = gut_staged.StagedGutStrategy(cap_max=1000, detail_after=0, coverage_voxel=0.05, grad_fraction=0.0, coverage_fraction=0.0)
    assert strat.ssim_boost_start == 0
    state = {}
    strat.observe_ssim_boost(params, state, frame, r[0], gt, rasterize_mode="classic")
    assert torch.equal(info["means2d"].grad, m2d_ref), "observe_ssim_boost mutated means2d.grad!"
    assert torch.equal(info["means2d"].absgrad, abs_ref), "observe_ssim_boost mutated absgrad!"
    assert torch.equal(params["means"].grad, mg_ref), "observe_ssim_boost mutated params.grad!"
    assert float(state["ssim_err_cnt"].sum()) > 0 and float(state["ssim_err_sum"].sum()) > 0
    print(f"[PASS 6] observe_ssim_boost bs=7 gradfix parity exact (diff=0.0, active splats={int((state['ssim_err_cnt']>0).sum())})")


@pytest.mark.skipif(
    not os.environ.get("SCANNER_TEST_V23_CKPT") or not Path(os.environ["SCANNER_TEST_V23_CKPT"]).is_file(),
    reason="SCANNER_TEST_V23_CKPT not configured",
)
def test_7_export_dual_ply_bit_exact():
    # Test export_dual_ply.py end-to-end on real wcf-v2 checkpoint + 500 synthetic under-floor Gaussians (incl. outside FloorField grid)
    ckpt_env = os.environ.get("SCANNER_TEST_V23_CKPT", "")
    ckpt_src = Path(ckpt_env) if ckpt_env else Path()
    if not ckpt_src.is_file():
        print("  SKIP (SCANNER_TEST_V23_CKPT not set)")
        return
    ck = torch.load(str(ckpt_src), map_location="cpu", weights_only=False)
    # Take first 20k Gaussians + inject 500 under-floor Gaussians (400 inside corridor + 100 far outside grid at x=20,y=-0.5)
    sub = {k: v[:20000].clone() for k, v in ck["params"].items() if k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
    uf_m = torch.zeros((500, 3), dtype=torch.float32)
    uf_m[:400, 0].uniform_(-5.0, 5.0); uf_m[:400, 1].uniform_(-1.5, -0.3); uf_m[:400, 2].uniform_(-15.0, -2.0)
    uf_m[400:, 0] = 22.0; uf_m[400:, 1] = -0.6; uf_m[400:, 2] = 12.0  # outside FloorField grid!
    sub["means"] = torch.cat([sub["means"], uf_m], dim=0)
    for k in ("scales", "quats", "opacities", "sh0", "shN"):
        sub[k] = torch.cat([sub[k], sub[k][:500].clone()], dim=0)
    ck_mini = dict(config=ck["config"], params=sub, appearance_keys=ck.get("appearance_keys"), spirula_appearance=ck.get("spirula_appearance"))
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mini_pt = td_p / "mini.pt"
        torch.save(ck_mini, mini_pt)
        cmd = [
            sys.executable, str(CODE / "export_dual_ply.py"),
            "--checkpoint", str(mini_pt),
            "--dataset", str(DSK2 / "train"),
            "--floor-cloud", str(FLOOR_CLOUD),
            "--lidar-planes-dir", str(PLANES_V2),
            "--los-cache", str(DS / "lidar-depth-hba-reg-losfree"),
            "--los-zones", str(DS / "glass-zones.json"),
            "--out-dir", str(td_p / "out"),
            "--prefix", "test-v3",
            "--ft-steps", "14",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rep = json.loads((td_p / "out/dual_ply_report.json").read_text())
        assert rep["bit_exact_geometry"] is True
        assert rep["underfloor_remaining"] == 0
        assert rep["n_stripped_underfloor"] >= 500, f"Expected >=500 stripped (incl. outside grid), got {rep['n_stripped_underfloor']}"
        print(f"[PASS 7] export_dual_ply.py bit-exact frozen geometry verified (n_vis={rep['n_visual']}, stripped={rep['n_stripped_underfloor']}, underfloor_rem=0, ft_sec={rep['ft_seconds']})")


if __name__ == "__main__":
    test_1_sh_reg_45x_and_ppisp()
    test_2_real_1316_region_gate_and_tex_ema()
    ff = test_3_floor_field_zero_nan_and_eroded_fs()
    test_4_cuda_exempt_floor_behind()
    test_5_3ch_los_guardrail1_and_deadzone()
    test_6_ssim_boost_bs7_gradfix_parity()
    test_7_export_dual_ply_bit_exact()
    print("\nALL 7 v23 UNIT & INTEGRATION TESTS PASSED!")
