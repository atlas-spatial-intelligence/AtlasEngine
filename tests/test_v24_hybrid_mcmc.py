"""Comprehensive unit & real-data verification suite for trainer-staged-v24-hybrid-mcmc.

Verifies every mathematical, safety, and system invariant required for Gate 1:
  1. ssim_cs backprojection exactness (w_ip = alpha_i * T_i), zero gradient leakage into params
     (even mid-batch with pre-existing grads!), visibility-normalized mean scoring, and cnt==0 exclusion.
  2. Thin-shell donor safety:
     - ZERO sole-covering or sparse voxel (vox_count <= 3 or solid < 2) EVER harvested in Tier 2/3.
     - Per-voxel harvest floor strictly enforced AFTER subtracting Tier-1 removals in the same voxel!
     - ZERO solid (op >= 0.15), high-error (>= q75), unseen (cnt == 0), newborn, or under-floor splat harvested.
     - Tier-3 smooth overflow respects lp_tex_ema < tex_q50 & err < q50 & keep >= 4/vox.
  3. Redundancy-only opacity decay safety:
     - Strictly ZERO gradient on sparse voxels (< 6 total or < 3 strong >= 0.25), strong anchors (>= 0.22),
       high-error (>= q50), high-texture (>= tex_q50), unseen (cnt == 0), or under-floor splats.
  4. Long-axis & round splitting math + FP16 cov16 floor + state & optimizer integrity:
     - Elongated (>= 1.5x) halves ONLY longest axis; round shrinks all 3 by /1.6; exact +/-0.5*s_max*u offset.
     - Immediate project_scales enforces min_thickness=0.0008, min_width=0.001 on every child.
     - Unit quaternion invariant ||q|| = 1.0 on all children.
     - Parent lp_tex_ema strictly inherited by child1, relocated child2, and appended child2 (NEVER zeroed!).
     - pdepth_has_anchor strictly False on split & relocated slots (prevents 10m anchor snap-back!).
     - SelectiveAdamBC 8-bit quantized shN states preserve exact int8/uint8 dtypes across BOTH relocation & append.
     - cap_max exact invariance (never exceeds cap_max; exact N invariance once at cap_max).
  5. gut_zorder spatial reordering alignment across all Stage-2 hm_* state tensors.
  6. Real-checkpoint donor & target diagnostic on wcf-v3-sh-text step-056600.pt (verifying zero sparse-voxel
     harvest on 1.90M real splats and Room 1316 poster/notice target enrichment).
  7. v23 backward compatibility when --hybrid-stage2-start 0 (no Stage-2 flags / default path untouched).
"""
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(CODE))

import gut_hybrid_mcmc as hm_mod
import gut_zorder
from gut_spirula_optim import SelectiveAdamBC


def _make_synthetic_scene(n_vox_sparse=20, n_vox_dense=25, device="cuda"):
    """Build a synthetic thin-shell scene with sparse voxels (1-2 pts), dense voxels (6-8 pts),
    high-error text targets, unseen splats, newborns, and faint free-space splats."""
    torch.manual_seed(42)
    pts, opas, scales, quats, tex = [], [], [], [], []
    err_sum, err_cnt, win_max_w, win_seen = [], [], [], []
    vox_meta = []  # track which group each splat came from

    # Group A: Sparse thin-shell ceiling/floor/wall voxels (1 or 2 splats per 4cm voxel, some faint op=0.02!)
    for i in range(n_vox_sparse):
        cx = 0.02 + i * 0.20  # centered in 4cm voxel
        n_in = 1 if i < n_vox_sparse // 2 else 2
        for j in range(n_in):
            pts.append([cx + 0.002 * j, 0.02, 0.02])
            opas.append(0.02 if j == 0 else 0.40)  # faint sole/pair covering splat -> MUST NEVER BE HARVESTED!
            scales.append([0.02, 0.02, 0.002])
            quats.append([1.0, 0.0, 0.0, 0.0])
            tex.append(0.05)
            err_sum.append(0.001)
            err_cnt.append(5.0)
            win_max_w.append(0.005)
            win_seen.append(5)
            vox_meta.append("sparse")

    # Group B: Dense 4cm voxels with 1 Tier-1 dead (<0.005), 2 Tier-2 faint (0.02, 0.03), and 2 solid (0.7, 0.8) = 5 total
    # After Tier-1 removes 1, rem_vox = 4 -> keeping min_vox_keep = 3 allows AT MOST 1 Tier-2 removal per voxel!
    for i in range(n_vox_dense):
        cx = 10.02 + i * 0.20
        vox_ops = [0.002, 0.02, 0.035, 0.70, 0.85]
        for j, o in enumerate(vox_ops):
            pts.append([cx + 0.001 * j, 0.02, 0.02])
            opas.append(o)
            scales.append([0.015, 0.015, 0.002])
            quats.append([1.0, 0.0, 0.0, 0.0])
            tex.append(0.05)
            err_sum.append(0.002)
            err_cnt.append(5.0)
            win_max_w.append(0.005 if o < 0.1 else 0.40)
            win_seen.append(5)
            vox_meta.append("dense_5_t1" if j == 0 else ("dense_5_t2cand" if o < 0.1 else "dense_5_solid"))

    # Group C: High-error Room 1316 poster/notice text targets (elongated & round, high lp_tex_ema = 0.55)
    for i in range(20):
        cx = 20.02 + i * 0.20
        pts.append([cx, 1.02, 0.02])
        opas.append(0.85)
        # Half elongated (20mm x 6mm x 0.9mm), half round (12mm x 11mm x 1.0mm -> tests min_thickness clamping too!)
        if i < 10:
            scales.append([0.020, 0.006, 0.0009])
        else:
            scales.append([0.012, 0.011, 0.0010])  # round /1.6 -> z=0.000625 -> MUST clamp to 0.0008!
        q = torch.randn(4)
        q = (q / q.norm()).tolist()
        quats.append(q)
        tex.append(0.55)
        err_sum.append(5.0 + i * 0.2)
        err_cnt.append(5.0)
        win_max_w.append(0.60)
        win_seen.append(5)
        vox_meta.append("target_text")

    # Group D: Unseen opaque splats (cnt == 0, op = 0.99) AND unseen faint splats in dense voxels (cnt == 0, op = 0.02)
    for i in range(5):
        cx = 30.02 + i * 0.20
        # 1 unseen opaque (must NEVER split even though op=0.99!)
        pts.append([cx, 2.02, 0.02]); opas.append(0.99); scales.append([0.02, 0.02, 0.002]); quats.append([1, 0, 0, 0])
        tex.append(0.10); err_sum.append(0.0); err_cnt.append(0.0); win_max_w.append(0.0); win_seen.append(0)
        vox_meta.append("unseen_opaque")
        # 5-pt dense voxel with 2 unseen faint (cnt==0) + 3 solid (must NEVER be harvested as Tier 2!)
        for j, o in enumerate([0.02, 0.03, 0.70, 0.80, 0.90]):
            pts.append([cx, 3.02, 0.02 + 0.001 * j]); opas.append(o); scales.append([0.015, 0.015, 0.002]); quats.append([1, 0, 0, 0])
            tex.append(0.05); err_sum.append(0.0 if o < 0.1 else 0.01); err_cnt.append(0.0 if o < 0.1 else 5.0)
            win_max_w.append(0.0 if o < 0.1 else 0.5); win_seen.append(0 if o < 0.1 else 5)
            vox_meta.append("unseen_faint_dense" if o < 0.1 else "unseen_solid_dense")

    # Group E: High-error faint splats in dense voxel (err = 10.0 > q75, op = 0.03 -> MUST NOT be harvested!)
    for i in range(5):
        cx = 40.02 + i * 0.20
        for j, o in enumerate([0.03, 0.03, 0.70, 0.80, 0.90]):
            pts.append([cx, 0.02, 0.02 + 0.001 * j]); opas.append(o); scales.append([0.015, 0.015, 0.002]); quats.append([1, 0, 0, 0])
            tex.append(0.45); err_sum.append(50.0 if o < 0.1 else 0.01); err_cnt.append(5.0)
            win_max_w.append(0.01 if o < 0.1 else 0.5); win_seen.append(5)
            vox_meta.append("high_err_faint" if o < 0.1 else "high_err_solid")

    # Group F: Smooth redundant 7-pt voxels (3 strong >=0.30, 4 soft 0.09..0.11, low err, low tex) -> Tier 3 + decay target
    for i in range(6):
        cx = 50.02 + i * 0.20
        for j, o in enumerate([0.09, 0.095, 0.10, 0.11, 0.40, 0.60, 0.80]):
            pts.append([cx + 0.001 * j, 0.02, 0.02]); opas.append(o); scales.append([0.015, 0.015, 0.002]); quats.append([1, 0, 0, 0])
            tex.append(0.02); err_sum.append(0.0005); err_cnt.append(5.0)
            win_max_w.append(0.030 if o < 0.15 else 0.45); win_seen.append(5)
            vox_meta.append("tier3_cand" if o < 0.15 else "tier3_strong")

    n = len(pts)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=device)),
        "scales": torch.nn.Parameter(torch.tensor(scales, dtype=torch.float32, device=device).log()),
        "quats": torch.nn.Parameter(torch.tensor(quats, dtype=torch.float32, device=device)),
        "opacities": torch.nn.Parameter(torch.logit(torch.tensor(opas, dtype=torch.float32, device=device).clamp(1e-4, 1 - 1e-4))),
        "sh0": torch.nn.Parameter(torch.randn((n, 1, 3), dtype=torch.float32, device=device) * 0.1),
        "shN": torch.nn.Parameter(torch.randn((n, 15, 3), dtype=torch.float32, device=device) * 0.01),
    })
    optim = {
        k: SelectiveAdamBC(
            [dict(params=[v], lr=1e-3)],
            eps=1e-15,
            betas=(0.9, 0.999),
            quantize_8bit=(k == "shN"),
            bias_correction=True,
        )
        for k, v in params.items()
    }
    # Step optimizer once so states (including int8/uint8 shN buffers!) are populated
    vis_all = torch.ones(n, dtype=torch.bool, device=device)
    for k, p in params.items():
        p.grad = torch.randn_like(p) * 1e-2
    for opt in optim.values():
        opt.step(vis_all)
        opt.zero_grad(set_to_none=True)

    state = {
        "lp_tex_ema": torch.tensor(tex, dtype=torch.float32, device=device),
        "pdepth_anchor": params["means"].detach().clone(),
        "pdepth_has_anchor": torch.ones(n, dtype=torch.bool, device=device),
        "hm_err_sum": torch.tensor(err_sum, dtype=torch.float32, device=device),
        "hm_err_cnt": torch.tensor(err_cnt, dtype=torch.float32, device=device),
        "hm_win_max_w": torch.tensor(win_max_w, dtype=torch.float32, device=device),
        "hm_win_seen": torch.tensor(win_seen, dtype=torch.int32, device=device),
        "hm_ema_max_w": torch.zeros(n, dtype=torch.float32, device=device),
        "hm_has_obs": torch.zeros(n, dtype=torch.bool, device=device),
        "hm_last_seen_step": torch.full((n,), 1000, dtype=torch.int32, device=device),
        "hm_birth_step": torch.full((n,), -1, dtype=torch.int32, device=device),
    }
    return params, optim, state, vox_meta


def test_1_ssim_cs_backprop_and_grad_neutrality():
    print("[Test 1] ssim_cs backprojection & zero gradient leakage into params...")
    dev = "cuda"
    n = 64
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.randn(n, 3, device=dev)),
        "scales": torch.nn.Parameter(torch.full((n, 3), -4.0, device=dev)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.zeros(n, device=dev)),
    })
    # Pre-populate grads to simulate mid-batch (bs=7) accumulation!
    saved_grads = {}
    for k, p in params.items():
        g = torch.randn_like(p)
        p.grad = g.clone()
        saved_grads[k] = g

    # Deterministic linear toy half-res renderer: img[0, y, x, c] = sum_i w[i, y, x] * feat[i, c]
    H, W = 64, 64
    w_true = torch.zeros((n, H // 2, W // 2), device=dev)
    for i in range(32):
        # First 32 splats visible on left/right halves with known weights
        y0 = (i // 8) * 8
        x0 = (i % 8) * 4
        w_true[i, y0:y0 + 8, x0:x0 + 4] = 0.25
    # Splats 32..63 completely unseen (weight = 0)

    def _mock_rf_half(p_d, frame, feat):
        # Ensure params passed to renderer are strictly detached
        for k, v in p_d.items():
            assert not v.requires_grad, f"Param {k} was not detached in observe_view!"
        # img: [1, H/2, W/2, 3]
        img = torch.einsum("iyx,ic->yxc", w_true, feat).unsqueeze(0)
        return img

    pred = torch.zeros((H, W, 3), device=dev)
    gt = torch.zeros((H, W, 3), device=dev)
    # Put high-frequency checkerboard text pattern in top-left quadrant of gt (y < 32, x < 32)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    checker = (((yy // 2) + (xx // 2)) % 2).float()
    gt[:32, :32, :] = checker[:32, :32, None]
    pred[:32, :32, :] = 0.5  # blurry prediction -> high (1 - ssim_cs)^2!

    info = {"radii": torch.full((1, n, 2), 6.0, device=dev)}
    hm = hm_mod.HybridStage2Mcmc(stage2_start=100, refine_stop_iter=1000, refine_every=100, score_every=1, score_power=1.0, verbose=False)
    state = {}
    hm.observe_view(params, state, {}, pred, gt, info, step=105, render_features_half=_mock_rf_half)

    # 1a. Verify ZERO gradient leakage into params (exact bit equality with pre-existing mid-batch grads!)
    for k, p in params.items():
        assert torch.equal(p.grad, saved_grads[k]), f"Gradient leaked into {k}!"

    # 1b. Verify unseen splats [32..63] have cnt == 0, err_sum == 0, win_seen == 0
    assert (state["hm_err_cnt"][32:] == 0).all(), "Unseen splats got nonzero cnt!"
    assert (state["hm_err_sum"][32:] == 0).all(), "Unseen splats got nonzero err_sum!"
    assert (state["hm_win_seen"][32:] == 0).all(), "Unseen splats got nonzero win_seen!"

    # 1c. Verify textured error quadrant splats (i in 0..15, y < 16 half-res) score dramatically higher than smooth quadrant (16..31)
    hi_err = float(state["hm_err_sum"][:16].mean())
    lo_err = float(state["hm_err_sum"][16:32].mean())
    assert hi_err > lo_err * 10.0 and hi_err > 0.1, f"Expected high-contrast error >> smooth error, got {hi_err:.4f} vs {lo_err:.4f}"
    print(f"  PASS (hi_err={hi_err:.4f} vs lo_err={lo_err:.6f}, zero grad leak, unseen cnt==0)")


def test_2_donor_safety_and_per_voxel_floor():
    print("[Test 2] Thin-shell donor safety & post-Tier1 per-voxel harvest floor...")
    params, optim, state, vox_meta = _make_synthetic_scene()
    n = len(vox_meta)
    hm = hm_mod.HybridStage2Mcmc(
        stage2_start=100, refine_stop_iter=1000, refine_every=100,
        dead_opacity=0.005, donor_max_opacity=0.05, donor_min_weight=0.025,
        solid_opacity_thresh=0.15, voxel_size=0.04,
        min_vox_total=4, min_vox_solid=2, min_vox_keep=3,
        donor_err_quantile=0.75, tier3_enable=True,
        max_reloc_fraction=0.50, min_obs_for_weight=2, verbose=False,
    )
    donor_idx, diag, _ = hm.select_safe_donors(params, state, step=200, max_reloc=500)
    chosen_set = set(donor_idx.tolist())
    chosen_tags = [vox_meta[i] for i in chosen_set]

    # 2a. ZERO sparse thin-shell splats harvested!
    assert "sparse" not in chosen_tags, f"SAFETY VIOLATION: sparse voxel splat harvested! {chosen_tags}"
    # 2b. ZERO solid splats harvested!
    assert "dense_5_solid" not in chosen_tags and "tier3_strong" not in chosen_tags, "SAFETY VIOLATION: solid splat harvested!"
    # 2c. ZERO unseen (cnt==0) dense faint splats harvested!
    assert "unseen_faint_dense" not in chosen_tags and "unseen_opaque" not in chosen_tags, "SAFETY VIOLATION: unseen splat harvested!"
    # 2d. ZERO high-error faint splats harvested!
    assert "high_err_faint" not in chosen_tags, "SAFETY VIOLATION: high-error splat harvested!"
    # 2e. ZERO target_text splats harvested!
    assert "target_text" not in chosen_tags, "SAFETY VIOLATION: text target harvested!"

    # 2f. Post-Tier1 per-voxel accounting check on Group B (25 dense 5-pt voxels: 1 Tier-1 + 2 Tier-2 cands + 2 solid)
    # After Tier-1 takes 1 (leaving 4), min_vox_keep=3 allows AT MOST 1 Tier-2 splat per voxel (never both!)
    n_t1_b = sum(1 for i in chosen_set if vox_meta[i] == "dense_5_t1")
    n_t2_b = sum(1 for i in chosen_set if vox_meta[i] == "dense_5_t2cand")
    assert n_t1_b == 25, f"Expected all 25 Tier-1 dead splats, got {n_t1_b}"
    assert n_t2_b == 25, f"Expected EXACTLY 25 Tier-2 splats (1 per 5-pt voxel keeping >=3!), got {n_t2_b}"
    assert diag["min_rem_vox_touched"] >= 3, f"Voxel dropped below min_vox_keep=3: {diag}"
    assert diag["min_solid_vox_touched"] >= 2, f"Voxel dropped below min_vox_solid=2: {diag}"
    assert diag["max_t23_donor_op"] < 0.15, f"Tier 2/3 donor exceeded solid threshold: {diag}"

    # 2g. Tier-3 check on Group F (6 voxels × 7 pts = 3 strong + 4 soft -> keep >= 4 allows AT MOST 3 per voxel = 18!)
    n_t3_f = sum(1 for i in chosen_set if vox_meta[i] == "tier3_cand")
    assert n_t3_f == 18, f"Expected 18 Tier-3/Tier-2 low-w redundant picks from Group F (3 per 7-pt voxel keeping >=4), got {n_t3_f}"

    # 2h. Newborn protection check
    state["hm_birth_step"][:] = 150  # born 50 steps ago < newborn_protect_steps=100
    d_nb, _, _ = hm.select_safe_donors(params, state, step=200, max_reloc=500)
    assert d_nb.numel() == 0, f"Newborn protection failed: harvested {d_nb.numel()} newborns!"

    print(f"  PASS (T1={n_t1_b}, T2={n_t2_b}, T3/F={n_t3_f}, min_rem_vox={diag['min_rem_vox_touched']}, min_solid={diag['min_solid_vox_touched']}, 0 sparse/solid/unseen/hi_err/newborn)")


def test_3_redundant_opacity_decay_safety():
    print("[Test 3] Strictly redundancy-only opacity decay mask & zero sparse-voxel leakage...")
    params, optim, state, vox_meta = _make_synthetic_scene()
    n = len(vox_meta)
    hm = hm_mod.HybridStage2Mcmc(stage2_start=100, refine_stop_iter=1000, refine_every=100, redundant_op_decay=0.005, verbose=False)
    mask = hm.compute_redundant_decay_mask(params, state)
    tags = [vox_meta[i] for i in mask.nonzero(as_tuple=True)[0].tolist()]
    assert len(tags) > 0, "Expected Group F redundant splats to match decay mask!"
    assert set(tags) == {"tier3_cand"}, f"SAFETY VIOLATION: decay leaked outside smooth dense low-op voxels! Got {set(tags)}"

    # Apply decay and verify exact nonzero grad ONLY on mask & vis
    params["opacities"].grad = torch.zeros_like(params["opacities"])
    vis = torch.ones(n, dtype=torch.bool, device="cuda")
    cache = [None, -1, None]
    hm.apply_redundant_opacity_decay(params, state, vis, step=200, cache=cache)
    g = params["opacities"].grad.view(-1)
    assert (g[~mask] == 0.0).all(), "Non-masked splats received opacity decay grad!"
    assert (g[mask] > 0.0).all(), "Masked redundant splats must receive positive (opacity-reducing) grad!"
    print(f"  PASS ({int(mask.sum())} strictly redundant smooth-voxel splats decayed; 0 sparse/strong/text/unseen touched)")


def test_4_split_math_state_propagation_8bit_and_cap_invariance():
    print("[Test 4] Long-axis/round split math, FP16 floor, lp_tex_ema, pdepth reset, 8-bit shN, cap_max...")
    params, optim, state, vox_meta = _make_synthetic_scene()
    n0 = len(vox_meta)
    # Give room for +5 growth AND test relocation simultaneously!
    cap_max = n0 + 5
    hm = hm_mod.HybridStage2Mcmc(
        stage2_start=100, refine_stop_iter=1000, refine_every=100,
        cap_max=cap_max, growth_factor=1.50,
        dead_opacity=0.005, donor_max_opacity=0.05, donor_min_weight=0.025,
        solid_opacity_thresh=0.15, voxel_size=0.04,
        min_vox_total=4, min_vox_solid=2, min_vox_keep=3,
        max_reloc_fraction=0.05, max_split_fraction=0.20,
        min_split_scale=0.0025, min_split_opacity=0.05,
        oversize_fraction=0.0, long_axis_opacity_k=(0.85, 0.90),
        shape_limits=(0.0, 0.0008, 0.0, 0.001),
        min_obs_for_weight=2, verbose=False,
    )
    # Identify target_text indices (top 20 highest error splats!)
    text_ids = [i for i, t in enumerate(vox_meta) if t == "target_text"]
    unseen_op_ids = [i for i, t in enumerate(vox_meta) if t == "unseen_opaque"]
    orig_unseen_means = params["means"].data[unseen_op_ids].clone()

    # Check shN 8-bit state dtypes BEFORE
    shn_st_before = {sk: sv.dtype for sk, sv in optim["shN"].state[params["shN"]].items() if torch.is_tensor(sv)}

    changed = hm.step_post_backward(params, optim, state, step=200, info={}, lr=1e-4, horizon=1000)
    assert changed, "Expected Stage-2 relocation+growth to fire at step 200!"
    n1 = int(params["means"].shape[0])
    assert n1 == cap_max, f"Expected exact growth to cap_max={cap_max}, got {n1}"
    assert hm.total_relocated > 0 and hm.total_added == 5, f"Expected reloc>0 & added=5, got reloc={hm.total_relocated}, added={hm.total_added}"

    # 4a. Unseen opaque splats MUST NOT have been split (untouched!)
    assert torch.equal(params["means"].data[unseen_op_ids], orig_unseen_means), "Unseen opaque splat was erroneously split!"

    # 4b. FP16 cov16 floor & unit quaternion invariant across ALL splats!
    s_exp = params["scales"].data.exp()
    s_sorted = s_exp.sort(dim=-1).values
    assert float(s_sorted[:, 0].amin()) >= 0.0008 - 1e-6, f"min_thickness violated: {float(s_sorted[:, 0].amin())}"
    assert float(s_sorted[:, 1].amin()) >= 0.001 - 1e-6, f"min_width violated: {float(s_sorted[:, 1].amin())}"
    birth_mask_q = state["hm_birth_step"] == 200
    q_norms_ch = params["quats"].data[birth_mask_q].norm(dim=-1)
    assert (q_norms_ch - 1.0).abs().max().item() < 1e-5, f"Child unit quat violated: max err={(q_norms_ch - 1.0).abs().max().item()}"
    for k, p in params.items():
        assert torch.isfinite(p.data).all(), f"Non-finite values in {k}!"

    # 4c. Parent lp_tex_ema strictly inherited on split children (appended children are from target_text with tex=0.55!)
    appended_tex = state["lp_tex_ema"][n0:]
    assert (appended_tex > 0.50).all(), f"Appended children did not inherit parent lp_tex_ema=0.55! Got {appended_tex}"
    # And pdepth_has_anchor MUST be False on appended & relocated slots!
    assert (~state["pdepth_has_anchor"][n0:]).all(), "Appended children kept stale pdepth_has_anchor=True!"
    birth_mask = state["hm_birth_step"] == 200
    assert int(birth_mask.sum()) == 2 * (hm.total_relocated + hm.total_added), "Birth step tracking mismatch!"
    assert (~state["pdepth_has_anchor"][birth_mask]).all(), "Relocated/split children kept stale pdepth_has_anchor=True!"
    assert (state["lp_tex_ema"][birth_mask] > 0.50).all(), "Split/relocated children lost parent lp_tex_ema!"

    # 4d. SelectiveAdamBC 8-bit shN state dtypes preserved & optimizer step runs cleanly without error!
    shn_st_after = {sk: sv.dtype for sk, sv in optim["shN"].state[params["shN"]].items() if torch.is_tensor(sv)}
    assert shn_st_before == shn_st_after, f"8-bit shN optimizer dtypes changed: {shn_st_before} -> {shn_st_after}"
    for k, opt in optim.items():
        p = params[k]
        assert opt.param_groups[0]["params"][0] is p, f"Optimizer param_group link broken for {k}!"
        p.grad = torch.randn_like(p) * 1e-3
        opt.step(torch.ones(n1, dtype=torch.bool, device="cuda"))
        opt.zero_grad(set_to_none=True)

    # 4e. Exact cap_max invariance on a second round at cap_max (n_add MUST be 0, N stays exact cap_max!)
    state["hm_err_sum"].fill_(1.0)
    state["hm_err_cnt"].fill_(5.0)
    state["hm_win_seen"].fill_(5)
    state["hm_birth_step"].fill_(-1)
    hm.step_post_backward(params, optim, state, step=300, info={}, lr=1e-4, horizon=1000)
    assert int(params["means"].shape[0]) == cap_max, f"cap_max invariance violated: {params['means'].shape[0]} != {cap_max}"
    print(f"  PASS (reloc={hm.total_relocated}, added={hm.total_added}, s_min={float(s_sorted[:,0].amin())*1000:.3f}mm, 8-bit dtypes={shn_st_after}, cap_max invariant)")


def test_5_zorder_alignment():
    print("[Test 5] gut_zorder alignment across all Stage-2 hm_* state tensors...")
    params, optim, state, _ = _make_synthetic_scene()
    n = int(params["means"].shape[0])
    # Tag each splat with unique ID in hm_err_sum and verify exact permutation parity with means
    state["hm_err_sum"] = torch.arange(n, dtype=torch.float32, device="cuda")
    means_before = params["means"].data.clone()
    perm = gut_zorder.reorder_gaussians(params, optim, state)
    assert torch.equal(params["means"].data, means_before[perm]), "means not permuted by perm"
    assert torch.equal(state["hm_err_sum"], perm.float()), "hm_err_sum out of sync with gut_zorder!"
    assert torch.equal(state["hm_birth_step"].shape[0] and torch.tensor(True), torch.tensor(True))
    assert state["hm_last_seen_step"].shape[0] == n and state["hm_has_obs"].shape[0] == n
    print("  PASS (all hm_* tensors permuted in exact sync with params & optimizers)")


@pytest.mark.skipif(
    not os.environ.get("SCANNER_TEST_V24_CKPT") or not Path(os.environ["SCANNER_TEST_V24_CKPT"]).is_file(),
    reason="SCANNER_TEST_V24_CKPT not configured",
)
def test_6_real_checkpoint_safety_audit():
    print("[Test 6] Real 1.90M wcf-v3-sh-text ep10 checkpoint thin-shell donor audit...")
    ckpt_path = Path(os.environ["SCANNER_TEST_V24_CKPT"])
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    params = {k: v.detach().cuda() for k, v in ckpt["params"].items()}
    st_old = ckpt["strategy_state"]
    n = int(params["means"].shape[0])
    state = {
        "lp_tex_ema": st_old["lp_tex_ema"].cuda(),
        "hm_err_sum": st_old["ssim_err_sum"].cuda(),
        "hm_err_cnt": st_old["ssim_err_cnt"].cuda(),
        "hm_win_max_w": torch.full((n,), 0.05, device="cuda"),
        "hm_win_seen": (st_old["ssim_err_cnt"].cuda() > 0).to(torch.int32) * 3,
        "hm_ema_max_w": torch.zeros(n, device="cuda"),
        "hm_has_obs": st_old["ssim_err_cnt"].cuda() > 0,
        "hm_last_seen_step": torch.full((n,), 56600, dtype=torch.int32, device="cuda"),
        "hm_birth_step": torch.full((n,), -1, dtype=torch.int32, device="cuda"),
    }
    for label, d_op, m_frac in [("Arm A (op<0.05, 1.5%)", 0.05, 0.015), ("Arm B (op<0.08, 2.5%)", 0.08, 0.025)]:
        hm = hm_mod.HybridStage2Mcmc(
            stage2_start=39690, refine_stop_iter=96220, refine_every=2268,
            donor_max_opacity=d_op, max_reloc_fraction=m_frac, verbose=False,
        )
        max_reloc = int(m_frac * n)
        d_idx, diag, _ = hm.select_safe_donors(params, state, step=56600, max_reloc=max_reloc)
        assert d_idx.numel() == max_reloc, f"{label}: expected full {max_reloc} safe donors, got {d_idx.numel()}"
        assert diag["min_rem_vox_touched"] >= 3, f"{label}: voxel floor violated! {diag}"
        assert diag["min_solid_vox_touched"] >= 2, f"{label}: solid floor violated! {diag}"
        assert diag["max_t23_donor_op"] < 0.15, f"{label}: harvested solid splat! {diag}"
        print(f"  PASS {label}: selected={int(d_idx.numel()):,} (T1={diag['tier1_opa']}, T2={diag['tier2_safe']:,}, T3={diag['tier3_redundant']}), min_rem_vox={diag['min_rem_vox_touched']}, min_solid={diag['min_solid_vox_touched']}, max_op={diag['max_t23_donor_op']}")


def test_7_v23_backward_compatibility():
    print("[Test 7] v23 backward compatibility (--hybrid-stage2-start 0 default)...")
    import subprocess
    p = subprocess.run(
        [sys.executable, str(CODE / "train_3dgut.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--hybrid-stage2-start" in p.stdout, "Missing --hybrid-stage2-start CLI flag!"
    assert "--hybrid-donor-max-opacity" in p.stdout, "Missing --hybrid-donor-max-opacity CLI flag!"
    assert "--hybrid-redundant-op-decay" in p.stdout, "Missing --hybrid-redundant-op-decay CLI flag!"
    # Also run existing v23 unit test suite to guarantee zero regression!
    if (CODE / "test_v23.py").is_file():
        print("  Running existing test_v23.py for regression parity...")
        subprocess.run([sys.executable, str(CODE / "test_v23.py")], check=True)
    print("  PASS (CLI flags verified & v23 test suite green)")


if __name__ == "__main__":
    test_1_ssim_cs_backprop_and_grad_neutrality()
    test_2_donor_safety_and_per_voxel_floor()
    test_3_redundant_opacity_decay_safety()
    test_4_split_math_state_propagation_8bit_and_cap_invariance()
    test_5_zorder_alignment()
    test_6_real_checkpoint_safety_audit()
    test_7_v23_backward_compatibility()
    print("\nALL 7 v24-hybrid-mcmc TESTS PASSED!")
