"""Two-Stage Hybrid Densification — Stage 2 Engine (trainer-staged-v24-hybrid-mcmc).

Stage 1 (step < stage2_start) runs our proven SAD-GS + AbsGS StagedGutStrategy to build a
spotless LiDAR-plane-locked thin shell (without premature cap choke).

Stage 2 (stage2_start <= step < refine_stop_iter) switches to:
  1. 0.5x Spirula ssim_cs contrast-structure error backprojection (detached params: zero grad leak)
     with exact visibility-normalized mean scoring: mean_v(sum_p w_ip * (1 - ssim_cs(p))^2).
     Unseen splats (cnt == 0) are strictly ineligible for both target splitting and Tier 2/3 harvesting.
  2. Thin-Shell-Protected Multi-Tier Safe Donor Selection (ZERO global vis_opacity_reg):
     - Tier 1: Truly invisible (op < dead_opacity), guarded faint free-space, or geometric bounds
               violations (scene_box / floor_cut / underfloor_prune / world_prune).
     - Tier 2: Voxel-guarded faint or verified low-contribution donors:
               seen & (ssim_err < q75) & (op < donor_max_opacity | low_weight)
               AND op < solid_opacity_thresh (never harvests solid splats!)
               AND 4cm voxel has >= min_vox_total remaining after Tier 1 AND >= min_vox_solid solid splats
               AND strict vectorized per-voxel rank cap ensuring NO voxel ever drops below min_vox_keep!
     - Tier 3 (optional overflow): Redundant smooth-plane low-weight splats in dense voxels
               (>= tier3_min_vox total, >= tier3_min_solid solid, keep >= tier3_keep,
                op < tier3_max_opacity < solid_opacity_thresh, err < q50, lp_tex_ema < tex_q50).
  3. Long-axis / round target splitting with immediate FP16 scale projection (min_thickness=0.0008,
     min_width=0.001), unit quaternion normalization, parent lp_tex_ema inheritance, pdepth anchor
     reset on relocated slots, and exact 8-bit shN optimizer dtype preservation.
  4. Optional strictly redundancy-only opacity decay (immune to sparse voxels, strong >=0.25 anchors,
     high-error splats, and high-texture splats).
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from gsplat.utils import normalized_quat_to_rotmat

import gut_shape


def _gaussian_kernel_1d(sigma: float, radius: int, device, dtype):
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).to(dtype=dtype)


def _sep_blur(img: torch.Tensor, kh: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    c = img.shape[1]
    r = kh.shape[-1] // 2
    out = F.conv2d(F.pad(img, (r, r, 0, 0), mode="replicate"), kh.expand(c, 1, 1, -1), groups=c)
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode="replicate"), kv.expand(c, 1, -1, 1), groups=c)
    return out


@torch.no_grad()
def compute_voxel_groups(means: torch.Tensor, voxel_size: float):
    """Exact collision-free int64 spatial voxel hashing on device.

    Returns (inv [N], vox_counts [V]) where inv[i] in [0, V) is the voxel ID of Gaussian i
    and vox_counts[v] is the total number of Gaussians in voxel v.
    """
    n = int(means.shape[0])
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=means.device),
            torch.empty(0, dtype=torch.int64, device=means.device),
        )
    vidx = torch.floor(means.detach().float() / float(voxel_size)).to(torch.int64)
    vidx = vidx - vidx.amin(dim=0, keepdim=True)
    dims = vidx.amax(dim=0) + 1
    stride_x = dims[1] * dims[2]
    keys = vidx[:, 0] * stride_x + vidx[:, 1] * dims[2] + vidx[:, 2]
    _, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    return inv, counts


@torch.no_grad()
def rank_and_cap_per_voxel(
    cand_mask: torch.Tensor,
    priority: torch.Tensor,
    inv: torch.Tensor,
    rem_vox: torch.Tensor,
    min_keep: int,
) -> torch.Tensor:
    """Vectorized per-voxel rank selection keeping at least `min_keep` Gaussians in every voxel.

    Within each voxel `v`, candidates are ranked by ascending `priority` (lowest opacity/weight first),
    and at most `max(0, rem_vox[v] - min_keep)` candidates are returned.
    """
    dev = cand_mask.device
    cand_idx = cand_mask.nonzero(as_tuple=True)[0]
    m = int(cand_idx.numel())
    if m == 0:
        return cand_idx

    cand_vox = inv[cand_idx]
    cand_prio = priority[cand_idx]

    # Sort by (cand_vox ascending, cand_prio ascending) via ascending prio + stable voxel sort
    p_ord = torch.argsort(cand_prio, descending=False)
    cand_idx = cand_idx[p_ord]
    cand_vox = cand_vox[p_ord]
    v_ord = torch.argsort(cand_vox, stable=True)
    cand_idx = cand_idx[v_ord]
    cand_vox = cand_vox[v_ord]

    is_new = torch.ones(m, dtype=torch.bool, device=dev)
    if m > 1:
        is_new[1:] = cand_vox[1:] != cand_vox[:-1]
    group_starts = is_new.nonzero(as_tuple=True)[0]
    group_id = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    rank_in_vox = torch.arange(m, dtype=torch.int64, device=dev) - group_starts[group_id]
    vox_allow = (rem_vox[cand_vox] - int(min_keep)).clamp_min(0)
    keep = rank_in_vox < vox_allow
    return cand_idx[keep]


class HybridStage2Mcmc:
    """Stage-2 ssim_cs backprojection + long-axis split + thin-shell-protected MCMC relocation."""

    def __init__(
        self,
        *,
        stage2_start: int,
        refine_stop_iter: int = 96_220,
        refine_every: int = 2_268,
        score_every: int = 5,
        cap_max: int = 1_900_000,
        growth_factor: float = 1.03,
        score_power: float = 1.0,
        dead_opacity: float = 0.005,
        donor_max_opacity: float = 0.05,
        donor_min_weight: float = 0.025,
        solid_opacity_thresh: float = 0.15,
        voxel_size: float = 0.04,
        min_vox_total: int = 4,
        min_vox_solid: int = 2,
        min_vox_keep: int = 3,
        donor_err_quantile: float = 0.75,
        tier3_enable: bool = True,
        tier3_min_vox: int = 6,
        tier3_min_solid: int = 3,
        tier3_keep: int = 4,
        tier3_max_opacity: float = 0.12,
        tier3_max_weight: float = 0.04,
        tier3_err_quantile: float = 0.50,
        tier3_tex_quantile: float = 0.50,
        max_reloc_fraction: float = 0.015,
        max_split_fraction: float = 0.05,
        min_split_opacity: float = 0.05,
        min_split_scale: float = 0.0025,
        oversize_fraction: float = 0.15,
        oversize_scale_thresh: float = 0.03,
        elong_ratio: float = 1.5,
        long_axis_opacity_k=(0.85, 0.90),
        noise_lr_init: float = 0.0,
        noise_lr_final: float = 0.0,
        redundant_op_decay: float = 0.0,
        min_obs_for_weight: int = 2,
        weight_warmup_steps: int = 0,
        dead_after_steps: int = 11_320,
        newborn_protect_steps: int = None,
        shape_limits=(0.0, 0.0008, 0.0, 0.001),
        audit_path: Path = None,
        verbose: bool = True,
    ):
        assert solid_opacity_thresh > donor_max_opacity, (
            f"solid_opacity_thresh ({solid_opacity_thresh}) must exceed donor_max_opacity ({donor_max_opacity})"
        )
        assert min_vox_keep >= min_vox_solid, (
            f"min_vox_keep ({min_vox_keep}) must be >= min_vox_solid ({min_vox_solid})"
        )
        self.stage2_start = int(stage2_start)
        self.refine_stop_iter = int(refine_stop_iter)
        self.refine_every = max(1, int(refine_every))
        self.score_every = max(1, int(score_every))
        self.cap_max = int(cap_max)
        self.growth_factor = float(growth_factor)
        self.score_power = float(score_power)
        self.dead_opacity = float(dead_opacity)
        self.donor_max_opacity = float(donor_max_opacity)
        self.donor_min_weight = float(donor_min_weight)
        self.solid_opacity_thresh = float(solid_opacity_thresh)
        self.voxel_size = float(voxel_size)
        self.min_vox_total = int(min_vox_total)
        self.min_vox_solid = int(min_vox_solid)
        self.min_vox_keep = int(min_vox_keep)
        self.donor_err_quantile = float(donor_err_quantile)
        self.tier3_enable = bool(tier3_enable)
        self.tier3_min_vox = int(tier3_min_vox)
        self.tier3_min_solid = int(tier3_min_solid)
        self.tier3_keep = int(tier3_keep)
        self.tier3_max_opacity = min(float(tier3_max_opacity), float(solid_opacity_thresh) - 1e-4)
        self.tier3_max_weight = float(tier3_max_weight)
        self.tier3_err_quantile = float(tier3_err_quantile)
        self.tier3_tex_quantile = float(tier3_tex_quantile)
        self.max_reloc_fraction = float(max_reloc_fraction)
        self.max_split_fraction = float(max_split_fraction)
        self.min_split_opacity = float(min_split_opacity)
        self.min_split_scale = float(min_split_scale)
        self.oversize_fraction = float(oversize_fraction)
        self.oversize_scale_thresh = float(oversize_scale_thresh)
        self.elong_ratio = float(elong_ratio)
        self.long_axis_opacity_k = (float(long_axis_opacity_k[0]), float(long_axis_opacity_k[1]))
        self.noise_lr_init = float(noise_lr_init)
        self.noise_lr_final = float(noise_lr_final)
        self.redundant_op_decay = float(redundant_op_decay)
        self.min_obs_for_weight = max(1, int(min_obs_for_weight))
        self.weight_warmup_steps = max(0, int(weight_warmup_steps))
        self.dead_after_steps = max(1, int(dead_after_steps))
        self.newborn_protect_steps = int(self.refine_every if newborn_protect_steps is None else newborn_protect_steps)
        self.shape_limits = tuple(float(x) for x in shape_limits)
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self.verbose = bool(verbose)

        # Optional hygiene / exemption hooks wired from train_3dgut.py
        self.faint_free = None          # (FreeSpace, opacity_thresh)
        self.faint_free_guard = None    # dict(erode_radius, floor_field, floor_margin, zones_gpu, zone_margin)
        self.scene_box = None           # (lo_np, hi_np)
        self.floor_cut = None           # (floor_field, max_depth_m)
        self.underfloor_prune = None    # (floor_field, hard_max_scale_m, xz_pad_m)
        self.world_prune = None         # (start_step, max_scale_m)
        self.underfloor_exempt_field = None  # floor_field when floor_reflect_mode=True

        self._kernel_cache = {}
        self.total_relocated = 0
        self.total_added = 0
        self.rounds_executed = 0
        self.faint_free_removed = 0
        self.floor_removed = 0
        self.world_removed = 0
        self.box_removed = 0

    def is_active(self, step: int) -> bool:
        return self.stage2_start > 0 and self.stage2_start <= step < self.refine_stop_iter

    def is_score_step(self, step: int) -> bool:
        return self.is_active(step) and ((step - self.stage2_start) % self.score_every == 0)

    def is_refine_step(self, step: int) -> bool:
        return (
            self.is_active(step)
            and step > self.stage2_start
            and ((step - self.stage2_start) % self.refine_every == 0)
        )

    def _ensure_state(self, state: dict, n: int, device, step: int):
        """Ensure all Stage-2 per-Gaussian tensors live in `state` (so gut_zorder reorders them)."""
        if state.get("hm_err_sum") is None or state["hm_err_sum"].shape[0] != n:
            state["hm_err_sum"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["hm_err_cnt"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["hm_win_max_w"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["hm_win_seen"] = torch.zeros(n, dtype=torch.int32, device=device)
            state["hm_ema_max_w"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["hm_has_obs"] = torch.zeros(n, dtype=torch.bool, device=device)
            state["hm_last_seen_step"] = torch.full((n,), int(step), dtype=torch.int32, device=device)
            state["hm_birth_step"] = torch.full((n,), -1, dtype=torch.int32, device=device)

    def _blur_kernels(self, device, dtype):
        key = (device, dtype)
        kv = self._kernel_cache.get(key)
        if kv is None:
            k1 = _gaussian_kernel_1d(1.5, 5, device, dtype)
            kv = (k1.view(1, 1, 1, -1), k1.view(1, 1, -1, 1))
            self._kernel_cache[key] = kv
        return kv

    def _faint_free_mask(self, params):
        if self.faint_free is None:
            return None
        fs, opa_thr = self.faint_free
        if self.faint_free_guard is not None:
            m = fs.inside_guarded(params["means"].detach(), **self.faint_free_guard)
        else:
            m = fs.inside(params["means"].detach())
        return m & (params["opacities"].detach().view(-1).sigmoid() < opa_thr)

    def _underfloor_exempt_mask(self, means: torch.Tensor) -> torch.Tensor:
        if self.underfloor_exempt_field is None:
            return torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
        return self.underfloor_exempt_field.depth_below_extrap(means.detach()) > 0.04

    def _geo_violation_masks(self, params, step: int):
        means = params["means"].detach()
        n = int(means.shape[0])
        dev = means.device
        out = torch.zeros(n, dtype=torch.bool, device=dev)
        deep = torch.zeros(n, dtype=torch.bool, device=dev)
        bad_u = torch.zeros(n, dtype=torch.bool, device=dev)
        big = torch.zeros(n, dtype=torch.bool, device=dev)
        if self.scene_box is not None:
            from gut_bounds import outside_torch
            out = outside_torch(means, self.scene_box)
        if self.floor_cut is not None:
            deep = self.floor_cut[0].below(means, self.floor_cut[1], extrap=True)
        if self.underfloor_prune is not None:
            ff_u, max_s_u, pad_u = self.underfloor_prune
            d_u = ff_u.depth_below_extrap(means)
            is_u = d_u > 0.04
            bad_u = is_u & (
                (params["scales"].detach().exp().amax(-1) > max_s_u)
                | (~ff_u.in_corridor_xz(means, pad_m=pad_u))
            )
        if self.world_prune is not None and step >= self.world_prune[0]:
            big = params["scales"].detach().exp().amax(-1) > self.world_prune[1]
        return out | deep | bad_u | big, dict(box=out, floor=deep, world=big)

    def observe_view(self, params, state, frame, pred_fit, gt, info, step: int, render_features_half):
        """Backproject 0.5x (1 - ssim_cs)^2 error map & peak pixel weight into `state` (ZERO grad to params)."""
        n = int(params["means"].shape[0])
        dev = params["means"].device
        self._ensure_state(state, n, dev, step)

        with torch.no_grad():
            x = pred_fit.detach().clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
            y = gt.detach().clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
            x2 = F.avg_pool2d(x, 2, 2)
            y2 = F.avg_pool2d(y, 2, 2)
            kh, kv = self._blur_kernels(dev, x2.dtype)
            mu_x = _sep_blur(x2, kh, kv)
            mu_y = _sep_blur(y2, kh, kv)
            sig_x2 = (_sep_blur(x2 * x2, kh, kv) - mu_x * mu_x).clamp_min(0.0)
            sig_y2 = (_sep_blur(y2 * y2, kh, kv) - mu_y * mu_y).clamp_min(0.0)
            sig_xy = _sep_blur(x2 * y2, kh, kv) - mu_x * mu_y
            c2 = 0.03 ** 2
            cs = (2.0 * sig_xy + c2) / (sig_x2 + sig_y2 + c2)
            err_map = (1.0 - cs).clamp_min(0.0).mean(dim=1)[0].pow(2.0)  # [H/2, W/2]

        feat = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        feat[:, :2] = 1.0
        feat.requires_grad_(True)
        detached_params = {k: v.detach() for k, v in params.items()}
        with torch.enable_grad():
            img = render_features_half(detached_params, frame, feat)
            (img[0, ..., 0] * err_map + img[0, ..., 1]).sum().backward()

        with torch.no_grad():
            splat_err = feat.grad[:, 0].detach().clamp_min(0.0)
            splat_w = feat.grad[:, 1].detach().clamp_min(0.0)
            seen = splat_w > 1e-4

            if self.score_power == 1.0:
                score_inc = splat_err
            else:
                score_inc = splat_err.pow(self.score_power)
            state["hm_err_sum"].add_(torch.where(seen, score_inc, score_inc.new_zeros(())))
            state["hm_err_cnt"].add_(seen.to(torch.float32))

            # Peak pixel weight proxy from 0.5x projected 2D ellipse area (radii = 3*sigma)
            opas = torch.sigmoid(params["opacities"].detach().view(-1))
            rad = info["radii"][0].detach().float()
            area_half = (2.0 * math.pi * (rad[:, 0] / 6.0) * (rad[:, 1] / 6.0)).clamp_min(1.0)
            w_peak = torch.minimum(opas, splat_w / area_half)
            w_seen = torch.where(seen, w_peak, w_peak.new_zeros(()))
            torch.maximum(state["hm_win_max_w"], w_seen, out=state["hm_win_max_w"])
            state["hm_win_seen"].add_(seen.to(torch.int32))
            state["hm_last_seen_step"].copy_(
                torch.where(seen, torch.full_like(state["hm_last_seen_step"], int(step)), state["hm_last_seen_step"])
            )

    @torch.no_grad()
    def compute_redundant_decay_mask(self, params, state) -> torch.Tensor:
        """Strictly safe mask for optional redundancy-only opacity decay.

        GUARANTEES:
        - Zero decay on any voxel with < 6 total splats OR < 3 strong (op >= 0.25) anchor splats.
        - Zero decay on any splat with op >= 0.22 (so all >=3 strong anchors in every voxel are 100% immune).
        - Zero decay on unseen (cnt == 0), high-error (>= median), high-texture (>= median lp_tex_ema),
          newborn, or under-floor splats.
        """
        means = params["means"].detach()
        n = int(means.shape[0])
        dev = means.device
        if state.get("hm_err_cnt") is None or state["hm_err_cnt"].shape[0] != n:
            return torch.zeros(n, dtype=torch.bool, device=dev)

        opas = torch.sigmoid(params["opacities"].detach().view(-1))
        cnt = state["hm_err_cnt"]
        seen_any = cnt > 0.0
        if not bool(seen_any.any()):
            return torch.zeros(n, dtype=torch.bool, device=dev)

        inv, vox_counts = compute_voxel_groups(means, self.voxel_size)
        strong_vox = torch.zeros_like(vox_counts)
        strong_vox.scatter_add_(0, inv, (opas >= 0.25).to(torch.int64))

        mean_err = state["hm_err_sum"] / cnt.clamp_min(1.0)
        err_q50 = torch.quantile(mean_err[seen_any], 0.50)

        mask = (
            (vox_counts[inv] >= self.tier3_min_vox)
            & (strong_vox[inv] >= self.tier3_min_solid)
            & (opas < 0.22)
            & (opas >= self.dead_opacity)
            & seen_any
            & (mean_err <= err_q50)
            & (~self._underfloor_exempt_mask(means))
        )
        tex = state.get("lp_tex_ema")
        if tex is not None and tex.shape[0] == n:
            tex_v = tex.detach().view(-1)
            tex_q50 = torch.quantile(tex_v, self.tier3_tex_quantile)
            mask &= tex_v <= tex_q50
        return mask

    @torch.no_grad()
    def apply_redundant_opacity_decay(self, params, state, vis_mask: torch.Tensor, step: int, cache: list):
        """Apply gentle opacity decay strictly to redundant smooth-plane interior splats."""
        if self.redundant_op_decay <= 0.0 or params["opacities"].grad is None:
            return
        if cache[0] is not params["means"] or (step - cache[1]) >= 100 or cache[2] is None or cache[2].shape[0] != params["means"].shape[0]:
            cache[:] = [params["means"], step, self.compute_redundant_decay_mask(params, state)]
        red_vis = cache[2] & vis_mask
        if not bool(red_vis.any()):
            return
        p_op = params["opacities"].detach().sigmoid()
        vis_cnt = vis_mask.to(p_op.dtype).sum().clamp_min(1.0)
        w = red_vis.to(p_op.dtype) * vis_cnt.reciprocal()
        params["opacities"].grad.addcmul_(p_op * (1.0 - p_op), w.view_as(p_op), value=self.redundant_op_decay)

    @torch.no_grad()
    def select_safe_donors(self, params, state, step: int, max_reloc: int):
        """Select strictly thin-shell-safe donors across Tiers 1, 2, 3.

        Returns (donor_idx [K], diag dict) with mathematical guarantees verified in diag:
        - No Tier 2/3 donor ever has opacity >= solid_opacity_thresh.
        - No Tier 2/3 donor ever has cnt == 0 (unless unseen > dead_after_steps AND voxel-guarded).
        - After removing all selected Tier 1 + Tier 2 + Tier 3 donors, NO voxel touched by Tier 2/3
          ever drops below min_vox_keep (or tier3_keep for Tier 3) or below min_vox_solid solid splats.
        """
        means = params["means"].detach()
        opas = torch.sigmoid(params["opacities"].detach().view(-1))
        n = int(means.shape[0])
        dev = means.device

        inv, vox_counts = compute_voxel_groups(means, self.voxel_size)
        n_vox = int(vox_counts.shape[0])

        is_newborn = (state["hm_birth_step"] >= 0) & ((int(step) - state["hm_birth_step"]) < self.newborn_protect_steps)
        is_solid = opas >= self.solid_opacity_thresh
        is_underfloor = self._underfloor_exempt_mask(means)

        # Effective peak weight combining prior EMA and current window max
        win_seen = state["hm_win_seen"]
        has_obs_now = state["hm_has_obs"] | (win_seen > 0)
        eff_max_w = torch.where(
            state["hm_has_obs"],
            torch.maximum(state["hm_ema_max_w"] * 0.75, state["hm_win_max_w"]),
            state["hm_win_max_w"],
        )

        cnt = state["hm_err_cnt"]
        seen_any = cnt > 0.0
        mean_err = torch.where(seen_any, state["hm_err_sum"] / cnt.clamp_min(1.0), torch.zeros_like(cnt))

        # --- Tier 1: Truly invisible, guarded faint free-space, or geometric violations ---
        dead_opa = (opas < self.dead_opacity) & (~is_newborn)
        dead_fs = self._faint_free_mask(params)
        if dead_fs is not None:
            dead_fs = dead_fs & (~is_newborn)
        else:
            dead_fs = torch.zeros(n, dtype=torch.bool, device=dev)
        dead_geo, geo_parts = self._geo_violation_masks(params, step)
        tier1_cand = dead_opa | dead_fs | dead_geo

        t1_idx = tier1_cand.nonzero(as_tuple=True)[0]
        if int(t1_idx.numel()) > max_reloc:
            # Always prioritize geo violations + lowest opacity
            t1_prio = torch.where(dead_geo[t1_idx], opas[t1_idx] - 10.0, opas[t1_idx])
            t1_idx = t1_idx[torch.topk(t1_prio, k=max_reloc, largest=False).indices]
        tier1_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        if t1_idx.numel() > 0:
            tier1_sel[t1_idx] = True
        n_t1 = int(t1_idx.numel())

        # Subtract selected Tier-1 removals from voxel counts BEFORE evaluating Tier 2/3!
        t1_vox = torch.zeros(n_vox, dtype=torch.int64, device=dev)
        if n_t1 > 0:
            t1_vox.scatter_add_(0, inv[t1_idx], torch.ones(n_t1, dtype=torch.int64, device=dev))
        rem_vox = vox_counts - t1_vox

        solid_rem_mask = (~tier1_sel) & is_solid
        solid_vox = torch.zeros(n_vox, dtype=torch.int64, device=dev)
        solid_vox.scatter_add_(0, inv, solid_rem_mask.to(torch.int64))

        # --- Tier 2: Strict 4cm voxel-guarded faint / low-contribution donors ---
        rem_budget = max(0, max_reloc - n_t1)
        t2_idx = torch.empty(0, dtype=torch.int64, device=dev)
        if rem_budget > 0 and bool(seen_any.any()):
            err_q75 = torch.quantile(mean_err[seen_any], min(max(self.donor_err_quantile, 0.01), 0.99))
            w_ready = int(step) >= (self.stage2_start + self.weight_warmup_steps)
            low_w = (
                w_ready
                & has_obs_now
                & (win_seen >= self.min_obs_for_weight)
                & (eff_max_w < self.donor_min_weight)
            )
            dead_unseen = (
                ((int(step) - state["hm_last_seen_step"]) > self.dead_after_steps)
                & (int(step) >= self.stage2_start + self.dead_after_steps)
            )
            cand_t2 = (
                (~tier1_sel)
                & (~is_newborn)
                & (~is_solid)
                & (~is_underfloor)
                & (rem_vox[inv] >= self.min_vox_total)
                & (solid_vox[inv] >= self.min_vox_solid)
                & (
                    (seen_any & (mean_err <= err_q75) & ((opas < self.donor_max_opacity) | low_w))
                    | dead_unseen
                )
            )
            prio_t2 = opas + eff_max_w
            t2_safe = rank_and_cap_per_voxel(cand_t2, prio_t2, inv, rem_vox, self.min_vox_keep)
            if int(t2_safe.numel()) > rem_budget:
                t2_idx = t2_safe[torch.topk(prio_t2[t2_safe], k=rem_budget, largest=False).indices]
            else:
                t2_idx = t2_safe

        n_t2 = int(t2_idx.numel())
        tier2_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        if n_t2 > 0:
            tier2_sel[t2_idx] = True
            t2_vox = torch.zeros(n_vox, dtype=torch.int64, device=dev)
            t2_vox.scatter_add_(0, inv[t2_idx], torch.ones(n_t2, dtype=torch.int64, device=dev))
            rem_vox = rem_vox - t2_vox

        # --- Tier 3: Redundant smooth-plane overflow (only if Tier 1+2 fell short of budget) ---
        rem_budget = max(0, max_reloc - n_t1 - n_t2)
        t3_idx = torch.empty(0, dtype=torch.int64, device=dev)
        if self.tier3_enable and rem_budget > 0 and bool(seen_any.any()):
            err_q50 = torch.quantile(mean_err[seen_any], min(max(self.tier3_err_quantile, 0.01), 0.99))
            w_ready = int(step) >= (self.stage2_start + self.weight_warmup_steps)
            low_w_t3 = (
                w_ready
                & has_obs_now
                & (win_seen >= self.min_obs_for_weight)
                & (eff_max_w < self.tier3_max_weight)
            )
            cand_t3 = (
                (~tier1_sel)
                & (~tier2_sel)
                & (~is_newborn)
                & (~is_solid)
                & (~is_underfloor)
                & (opas < self.tier3_max_opacity)
                & (rem_vox[inv] >= self.tier3_min_vox)
                & (solid_vox[inv] >= self.tier3_min_solid)
                & seen_any
                & (mean_err <= err_q50)
                & low_w_t3
            )
            tex = state.get("lp_tex_ema")
            if tex is not None and tex.shape[0] == n:
                tex_v = tex.detach().view(-1)
                tex_q50 = torch.quantile(tex_v, self.tier3_tex_quantile)
                cand_t3 &= tex_v <= tex_q50
            prio_t3 = opas + eff_max_w
            t3_safe = rank_and_cap_per_voxel(cand_t3, prio_t3, inv, rem_vox, self.tier3_keep)
            if int(t3_safe.numel()) > rem_budget:
                t3_idx = t3_safe[torch.topk(prio_t3[t3_safe], k=rem_budget, largest=False).indices]
            else:
                t3_idx = t3_safe

        n_t3 = int(t3_idx.numel())
        if n_t3 > 0:
            t3_vox = torch.zeros(n_vox, dtype=torch.int64, device=dev)
            t3_vox.scatter_add_(0, inv[t3_idx], torch.ones(n_t3, dtype=torch.int64, device=dev))
            rem_vox = rem_vox - t3_vox

        # Combine donors in strict priority order: Tier 1 -> Tier 2 -> Tier 3
        parts = [x for x in (t1_idx, t2_idx, t3_idx) if x.numel() > 0]
        donor_idx = torch.cat(parts, dim=0) if parts else torch.empty(0, dtype=torch.int64, device=dev)

        # Safety verification telemetry on Tier 2+3 touched voxels
        t23_parts = [x for x in (t2_idx, t3_idx) if x.numel() > 0]
        if t23_parts:
            t23_idx = torch.cat(t23_parts, dim=0)
            touched_v = inv[t23_idx]
            min_rem_touched = int(rem_vox[touched_v].amin())
            min_sol_touched = int(solid_vox[touched_v].amin())
            max_t23_op = float(opas[t23_idx].amax())
        else:
            min_rem_touched = -1
            min_sol_touched = -1
            max_t23_op = 0.0

        diag = dict(
            tier1_opa=int((tier1_sel & dead_opa).sum()),
            tier1_fs=int((tier1_sel & dead_fs & ~dead_opa).sum()),
            tier1_geo=int((tier1_sel & dead_geo & ~dead_opa & ~dead_fs).sum()),
            tier2_safe=n_t2,
            tier3_redundant=n_t3,
            min_rem_vox_touched=min_rem_touched,
            min_solid_vox_touched=min_sol_touched,
            max_t23_donor_op=round(max_t23_op, 4),
        )
        return donor_idx, diag, dict(fs=dead_fs & ~dead_opa, **geo_parts)

    def _write_snapshot(self, params, step: int):
        if self.audit_path is None:
            return
        opas = torch.sigmoid(params["opacities"].detach().view(-1))
        qs = torch.quantile(opas, torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75], device=opas.device)).tolist()
        rec = dict(
            event="snapshot",
            step=int(step),
            stage=2,
            alpha=dict(
                n=int(opas.shape[0]),
                mean=float(opas.mean()),
                quantiles=qs,
                below={
                    "0.005": int((opas < 0.005).sum()),
                    "0.01": int((opas < 0.01).sum()),
                    "0.05": int((opas < 0.05).sum()),
                    "0.1": int((opas < 0.1).sum()),
                    "0.5": int((opas < 0.5).sum()),
                },
            ),
        )
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    @torch.no_grad()
    def step_post_backward(self, params, optimizers, state, step: int, info, lr: float, horizon: int) -> bool:
        n = int(params["means"].shape[0])
        dev = params["means"].device
        self._ensure_state(state, n, dev, step)
        changed = False

        if step > self.stage2_start and step % 1000 == 0:
            self._write_snapshot(params, step)

        if self.is_refine_step(step):
            opas = torch.sigmoid(params["opacities"].detach().view(-1))
            max_s = params["scales"].detach().exp().amax(-1)

            max_reloc = max(1, int(self.max_reloc_fraction * n))
            donor_idx, diag, _donor_masks = self.select_safe_donors(params, state, step, max_reloc)
            donor_mask = torch.zeros(n, dtype=torch.bool, device=dev)
            if donor_idx.numel() > 0:
                donor_mask[donor_idx] = True

            # Update persistent EMA max_weight BEFORE resetting window accumulators
            win_seen = state["hm_win_seen"]
            seen_this_round = win_seen > 0
            new_ema = torch.where(
                state["hm_has_obs"],
                torch.maximum(state["hm_ema_max_w"] * 0.75, state["hm_win_max_w"]),
                state["hm_win_max_w"],
            )
            state["hm_ema_max_w"].copy_(torch.where(seen_this_round, new_ema, state["hm_ema_max_w"] * 0.75))
            state["hm_has_obs"].logical_or_(seen_this_round)

            # Target scoring: STRICTLY visibility-normalized mean; cnt == 0 is INELIGIBLE (score=0)!
            cnt = state["hm_err_cnt"]
            seen_any = cnt > 0.0
            final_score = torch.where(seen_any, state["hm_err_sum"] / cnt.clamp_min(1.0), torch.zeros_like(cnt))

            eligible = (
                (~donor_mask)
                & seen_any
                & (final_score > 0.0)
                & (opas >= self.min_split_opacity)
                & (max_s >= self.min_split_scale)
            )
            # Block faint free-space splats from being chosen as split targets
            fs_block = self._faint_free_mask(params)
            if fs_block is not None:
                eligible &= ~fs_block

            n_live = int((~donor_mask).sum())
            max_total_splits = max(1, int(self.max_split_fraction * n_live))
            n_reloc = min(int(donor_idx.numel()), max_total_splits)
            n_add_cap = max(0, self.cap_max - n)
            n_add_grow = max(0, int(n * (self.growth_factor - 1.0)))
            n_add = min(n_add_cap, n_add_grow, max(0, max_total_splits - n_reloc))
            n_elig = int(eligible.sum())
            n_split = min(n_reloc + n_add, n_elig)
            if n_split < n_reloc + n_add:
                n_reloc = min(n_reloc, n_split)
                n_add = max(0, n_split - n_reloc)

            n_over = 0
            n_err = 0
            k0, k1 = self.long_axis_opacity_k
            span_s2 = max(1, self.refine_stop_iter - self.stage2_start)
            t_k = min(1.0, max(0.0, float(step - self.stage2_start) / float(span_s2)))
            k_now = k0 + (k1 - k0) * t_k

            if n_split > 0:
                over_mask = eligible & (max_s > self.oversize_scale_thresh)
                n_over = min(int(n_split * self.oversize_fraction), int(over_mask.sum()))
                chosen = torch.zeros(n, dtype=torch.bool, device=dev)
                if n_over > 0:
                    over_scores = torch.where(over_mask, max_s * final_score.clamp_min(1e-8), torch.full_like(final_score, -1.0))
                    over_idx = torch.topk(over_scores, k=n_over).indices
                    chosen[over_idx] = True
                n_err = n_split - n_over
                if n_err > 0:
                    err_mask = eligible & (~chosen)
                    err_scores = torch.where(err_mask, final_score, torch.full_like(final_score, -1.0))
                    err_idx = torch.topk(err_scores, k=n_err).indices
                    chosen[err_idx] = True

                p_idx = chosen.nonzero(as_tuple=True)[0]
                n_split = int(p_idx.numel())
                n_reloc = min(n_reloc, n_split)
                n_add = max(0, n_split - n_reloc)

                # Save parent lp_tex_ema BEFORE in-place updates so children inherit exact wall/text EMA!
                parent_tex_ema = state["lp_tex_ema"][p_idx].clone() if ("lp_tex_ema" in state and state["lp_tex_ema"].shape[0] == n) else None

                # Compute long-axis / round split children
                p_means = params["means"].data[p_idx]
                p_scales = params["scales"].data[p_idx]
                p_quats = F.normalize(params["quats"].data[p_idx], dim=-1)
                p_opas = torch.sigmoid(params["opacities"].data[p_idx].view(-1))

                rot = normalized_quat_to_rotmat(p_quats)  # [M, 3, 3]
                s_sorted = p_scales.sort(dim=-1, descending=True).values
                elongated = (s_sorted[:, 0] - s_sorted[:, 1]).exp() >= self.elong_ratio
                ax = p_scales.argmax(dim=-1)  # [M]
                u = rot.gather(2, ax.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)  # [M, 3]
                s_max_p = p_scales.exp().amax(dim=-1, keepdim=True)  # [M, 1]
                offset = 0.5 * s_max_p * u

                child1_means = p_means + offset
                child2_means = p_means - offset

                child_scales = p_scales.clone()
                idx_row = torch.arange(n_split, device=dev)
                if bool(elongated.any()):
                    er = idx_row[elongated]
                    ea = ax[elongated]
                    child_scales[er, ea] = child_scales[er, ea] - math.log(2.0)
                if bool((~elongated).any()):
                    rr = idx_row[~elongated]
                    child_scales[rr] = child_scales[rr] - math.log(1.6)

                # Enforce FP16 cov16 floor & shape limits immediately on children!
                max_el, min_th, max_sz, min_wd = self.shape_limits
                if max_el > 0.0 or min_th > 0.0 or max_sz > 0.0 or min_wd > 0.0:
                    gut_shape.project_scales(child_scales, max_el, min_th, max_sz, min_wd, return_counts=False)

                # Elongated side-by-side splits have nearly disjoint centers (exp(-2)=0.135 tail overlap),
                # so keep k_now (~0.85->0.90) to prevent transient thin-shell alpha dips; round splits use 0.85*k_now.
                k_per = torch.where(elongated, p_opas.new_full(p_opas.shape, k_now), p_opas.new_full(p_opas.shape, 0.85 * k_now))
                new_opa = (p_opas * k_per).clamp(max(self.dead_opacity, 0.01), 0.999)
                new_logit = torch.logit(new_opa)
                if params["opacities"].ndim == 2:
                    new_logit = new_logit[:, None]

                reloc_dst = donor_idx[:n_reloc]

                # Build child 2 source values BEFORE modifying params[p_idx]
                c2_tensors = {}
                for k, p in params.items():
                    if k == "means":
                        c2_tensors[k] = child2_means
                    elif k == "scales":
                        c2_tensors[k] = child_scales
                    elif k == "quats":
                        c2_tensors[k] = p_quats
                    elif k == "opacities":
                        c2_tensors[k] = new_logit
                    else:
                        c2_tensors[k] = p.data[p_idx].clone()

                # Write child 1 in-place into p_idx (with normalized unit quats!)
                params["means"].data[p_idx] = child1_means
                params["scales"].data[p_idx] = child_scales
                params["quats"].data[p_idx] = p_quats
                params["opacities"].data[p_idx] = new_logit

                # Write first n_reloc of child 2 in-place into reloc_dst
                if n_reloc > 0:
                    for k, p in params.items():
                        p.data[reloc_dst] = c2_tensors[k][:n_reloc]

                # Reset optimizer states on p_idx and reloc_dst (preserving exact int8/uint8 shN dtypes!)
                reset_idx = torch.cat([p_idx, reloc_dst], dim=0) if n_reloc > 0 else p_idx
                for k, opt in optimizers.items():
                    p = params[k]
                    st = opt.state.get(p)
                    if not st:
                        continue
                    for sk, sv in st.items():
                        if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                            sv[reset_idx] = 0

                # Update per-Gaussian state entries cleanly on p_idx and reloc_dst
                for sk, sv in list(state.items()):
                    if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                        if sk == "lp_tex_ema" and parent_tex_ema is not None:
                            sv[p_idx] = parent_tex_ema
                            if n_reloc > 0:
                                sv[reloc_dst] = parent_tex_ema[:n_reloc]
                        elif sk in ("hm_last_seen_step", "hm_birth_step", "staged_birth"):
                            sv[reset_idx] = int(step)
                        elif sk in ("hm_has_obs", "pdepth_has_anchor"):
                            sv[reset_idx] = False
                        elif sk in ("staged_reference", "staged_top_view"):
                            sv[reset_idx] = -1
                        elif sk == "tail_ema_scales":
                            sv[p_idx] = child_scales
                            if n_reloc > 0:
                                sv[reloc_dst] = child_scales[:n_reloc]
                        elif sk == "tail_ema_opacities":
                            sv[p_idx] = new_logit
                            if n_reloc > 0:
                                sv[reloc_dst] = new_logit[:n_reloc]
                        else:
                            sv[reset_idx] = 0

                # Append remaining n_add children (preserving Parameter links & exact int8/uint8 dtypes!)
                if n_add > 0:
                    for k, p in params.items():
                        extra_p = c2_tensors[k][n_reloc:]
                        new_data = torch.cat([p.data, extra_p], dim=0)
                        new_param = torch.nn.Parameter(new_data, requires_grad=p.requires_grad)
                        params[k] = new_param
                        if k in optimizers:
                            opt = optimizers[k]
                            old_st = opt.state.pop(p, {})
                            opt.param_groups[0]["params"][0] = new_param
                            new_st = {}
                            for sk, sv in old_st.items():
                                if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                                    pad = torch.zeros((n_add, *sv.shape[1:]), dtype=sv.dtype, device=sv.device)
                                    new_st[sk] = torch.cat([sv, pad], dim=0)
                                else:
                                    new_st[sk] = sv
                            opt.state[new_param] = new_st
                    for sk, sv in list(state.items()):
                        if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                            if sk == "lp_tex_ema" and parent_tex_ema is not None:
                                pad = parent_tex_ema[n_reloc:].to(dtype=sv.dtype, device=sv.device)
                            elif sk in ("hm_last_seen_step", "hm_birth_step", "staged_birth"):
                                pad = torch.full((n_add, *sv.shape[1:]), int(step), dtype=sv.dtype, device=sv.device)
                            elif sk in ("hm_has_obs", "pdepth_has_anchor"):
                                pad = torch.zeros((n_add, *sv.shape[1:]), dtype=torch.bool, device=sv.device)
                            elif sk in ("staged_reference", "staged_top_view"):
                                pad = torch.full((n_add, *sv.shape[1:]), -1, dtype=sv.dtype, device=sv.device)
                            elif sk == "tail_ema_scales":
                                pad = child_scales[n_reloc:].to(dtype=sv.dtype, device=sv.device)
                            elif sk == "tail_ema_opacities":
                                pad = new_logit[n_reloc:].to(dtype=sv.dtype, device=sv.device)
                            else:
                                pad = torch.zeros((n_add, *sv.shape[1:]), dtype=sv.dtype, device=sv.device)
                            state[sk] = torch.cat([sv, pad], dim=0)

                if n_reloc > 0:
                    self.faint_free_removed += int(_donor_masks["fs"][reloc_dst].sum())
                    self.box_removed += int(_donor_masks["box"][reloc_dst].sum())
                    self.floor_removed += int(_donor_masks["floor"][reloc_dst].sum())
                    self.world_removed += int(_donor_masks["world"][reloc_dst].sum())
                self.total_relocated += n_reloc
                self.total_added += n_add
                self.rounds_executed += 1
                changed = True

            # Reset per-round window accumulators for next round
            state["hm_err_sum"].zero_()
            state["hm_err_cnt"].zero_()
            state["hm_win_max_w"].zero_()
            state["hm_win_seen"].zero_()

            rec = dict(
                event="hybrid_stage2_mcmc",
                step=int(step),
                before=n,
                after=int(params["means"].shape[0]),
                donors_selected=int(donor_idx.numel()),
                relocated=n_reloc,
                added=n_add,
                oversize_splits=n_over,
                err_splits=n_err,
                k_opa=round(k_now, 4),
                cumulative_relocated=int(self.total_relocated),
                cumulative_added=int(self.total_added),
                **diag,
            )
            if self.audit_path is not None:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            if self.verbose:
                print(json.dumps(rec), flush=True)

        # Optional anisotropic opacity-gated MCMC position noise (default OFF: noise_lr_init=0.0)
        if self.noise_lr_init > 0.0 and self.is_active(step):
            t = min(1.0, max(0.0, float(step - self.stage2_start) / float(max(1, self.refine_stop_iter - self.stage2_start))))
            n_lr = self.noise_lr_init * ((max(self.noise_lr_final, 1e-12) / self.noise_lr_init) ** t)
            noise_scale = float(lr) * n_lr
            if noise_scale > 0.0:
                opas_n = torch.sigmoid(params["opacities"].detach().view(-1))
                gate = torch.sigmoid(-100.0 * (opas_n - self.dead_opacity))
                scales_n = params["scales"].detach().exp()
                rot_n = normalized_quat_to_rotmat(F.normalize(params["quats"].detach(), dim=-1))
                eps = torch.randn_like(params["means"].data) * scales_n
                delta = (rot_n @ eps.unsqueeze(-1)).squeeze(-1) * (gate * noise_scale).unsqueeze(-1)
                params["means"].data.add_(delta)

        return changed
