"""Spirula Studio ssim_cs backprojection + long-axis split + dual-condition dead MCMC relocation.

Matches Spirula Studio v2026.11.27 3dgs strategy defaults while interoperating cleanly with our
full LiDAR loss stack, SelectiveAdamBC (including 8-bit int8/uint8 shN states), ProjectiveDepth,
FreeSpace faint pruning, and Morton Z-order spatial reordering.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from gsplat.utils import normalized_quat_to_rotmat


def _gaussian_kernel_1d(sigma: float, radius: int, device, dtype):
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _sep_blur(img: torch.Tensor, kh: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    c = img.shape[1]
    r = kh.shape[-1] // 2
    out = F.conv2d(F.pad(img, (r, r, 0, 0), mode="replicate"), kh.expand(c, 1, 1, -1), groups=c)
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode="replicate"), kv.expand(c, 1, -1, 1), groups=c)
    return out


class SpirulaMcmcStrategy:
    def __init__(
        self,
        *,
        cap_max: int = 1_900_000,
        refine_start_iter: int = 500,
        refine_stop_iter: int = 84_900,
        refine_every: int = 700,
        score_every: int = 4,
        growth_factor: float = 1.05,
        min_opacity: float = 0.005,
        min_weight: float = 0.05,
        max_dead_fraction: float = 0.02,
        max_split_fraction: float = 0.10,
        min_split_opacity: float = 0.05,
        oversize_fraction: float = 0.15,
        oversize_scale_thresh: float = 0.03,
        dead_after_steps: int = 11_320,  # 2 epochs
        weight_decay_halflife: int = 5_660,  # 1 epoch
        long_axis_opacity_k=(0.50, 0.55, 84_900),
        noise_lr_init: float = 160.0,
        noise_lr_final: float = 1.6,
        audit_path: Path = None,
        verbose: bool = True,
    ):
        self.cap_max = int(cap_max)
        self.refine_start_iter = int(refine_start_iter)
        self.refine_stop_iter = int(refine_stop_iter)
        self.refine_every = int(refine_every)
        self.score_every = int(score_every)
        self.growth_factor = float(growth_factor)
        self.min_opacity = float(min_opacity)
        self.min_weight = float(min_weight)
        self.max_dead_fraction = float(max_dead_fraction)
        self.max_split_fraction = float(max_split_fraction)
        self.min_split_opacity = float(min_split_opacity)
        self.oversize_fraction = float(oversize_fraction)
        self.oversize_scale_thresh = float(oversize_scale_thresh)
        self.dead_after_steps = int(dead_after_steps)
        self.weight_decay_halflife = int(weight_decay_halflife)
        self.long_axis_opacity_k = tuple(long_axis_opacity_k)
        self.noise_lr_init = float(noise_lr_init)
        self.noise_lr_final = float(noise_lr_final)
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self.verbose = bool(verbose)
        self.faint_free = None  # optional (FreeSpace, opacity_thresh)
        self._kernel_cache = {}
        self.faint_free_removed = 0

    def initialize_state(self, scene_scale: float = 1.0):
        return {"scene_scale": float(scene_scale)}

    def check_sanity(self, params, optimizers):
        assert set(params.keys()) >= {"means", "scales", "quats", "opacities"}
        for k in ("means", "scales", "quats", "opacities"):
            assert k in optimizers, f"Missing optimizer for {k}"

    def _ensure_state(self, state, n: int, device):
        if state.get("err_score_sum") is None or state["err_score_sum"].shape[0] != n:
            state["err_score_sum"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["err_score_cnt"] = torch.zeros(n, dtype=torch.float32, device=device)
            state["max_weight"] = torch.ones(n, dtype=torch.float32, device=device) * 0.5
            state["last_seen_step"] = torch.zeros(n, dtype=torch.int32, device=device)

    def _blur_kernels(self, device, dtype):
        key = (device, dtype)
        kv = self._kernel_cache.get(key)
        if kv is None:
            k1 = _gaussian_kernel_1d(1.5, 5, device, dtype)
            kh = k1.view(1, 1, 1, -1)
            k_v = k1.view(1, 1, -1, 1)
            self._kernel_cache[key] = (kh, k_v)
            kv = (kh, k_v)
        return kv

    def _faint_free_mask(self, params):
        if self.faint_free is None:
            return None
        grid, thresh = self.faint_free
        xyz = params["means"].detach()
        opa = torch.sigmoid(params["opacities"].detach().view(-1))
        return grid.inside(xyz) & (opa < thresh)

    def observe_view(self, params, state, frame, pred_fit, gt, info, step: int, render_features_half):
        """Backproject 0.5x ssim_cs error map & peak pixel weight into per-Gaussian running stats."""
        n = int(params["means"].shape[0])
        dev = params["means"].device
        self._ensure_state(state, n, dev)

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
            seen = splat_w > 0.0
            state["err_score_sum"].add_(splat_err.pow(0.2))
            state["err_score_cnt"].add_(seen.to(torch.float32))

            # Peak pixel weight proxy from 0.5x projected 2D ellipse area (radii = 3*sigma)
            opas = torch.sigmoid(params["opacities"].detach().view(-1))
            rad = info["radii"][0].detach().float()
            area_half = (2.0 * math.pi * (rad[:, 0] / 6.0) * (rad[:, 1] / 6.0)).clamp_min(1.0)
            w_peak = torch.minimum(opas, splat_w / area_half)
            decay = 0.5 ** (float(self.score_every) / float(max(self.weight_decay_halflife, 1)))
            state["max_weight"].mul_(decay)
            torch.maximum(state["max_weight"], torch.where(seen, w_peak, w_peak.new_zeros(())), out=state["max_weight"])
            state["last_seen_step"].copy_(torch.where(seen, torch.full_like(state["last_seen_step"], step), state["last_seen_step"]))

    @torch.no_grad()
    def step_post_backward(self, params, optimizers, state, step: int, info, lr: float, horizon: int) -> bool:
        n = int(params["means"].shape[0])
        dev = params["means"].device
        self._ensure_state(state, n, dev)
        changed = False

        if step > self.refine_start_iter and step < self.refine_stop_iter and step % self.refine_every == 0:
            opas = torch.sigmoid(params["opacities"].detach().view(-1))
            max_s = params["scales"].detach().exp().amax(-1)

            dead_opa = opas < self.min_opacity
            dead_w = (state["max_weight"] < self.min_weight) & (step > self.refine_start_iter + self.weight_decay_halflife // 2)
            dead_unseen = ((step - state["last_seen_step"]) > self.dead_after_steps) & (step > self.dead_after_steps)
            dead_fs = self._faint_free_mask(params)
            dead = dead_opa | dead_w | dead_unseen
            if dead_fs is not None:
                self.faint_free_removed += int((dead_fs & ~dead).sum())
                dead = dead | dead_fs

            # Cap dead recycling to max_dead_fraction * N (lowest opacity + max_weight first)
            n_dead_raw = int(dead.sum())
            max_dead = int(self.max_dead_fraction * n)
            if n_dead_raw > max_dead:
                dead_all = dead.nonzero(as_tuple=True)[0]
                dead_prio = opas[dead_all] + state["max_weight"][dead_all]
                keep_dead = dead_all[torch.topk(dead_prio, k=max_dead, largest=False).indices]
                dead = torch.zeros_like(dead)
                dead[keep_dead] = True
            dead_idx = dead.nonzero(as_tuple=True)[0]

            eligible = (~dead) & (opas >= self.min_split_opacity)
            cnt = state["err_score_cnt"]
            mean_err = state["err_score_sum"] / cnt.clamp_min(1.0)
            final_score = torch.where(cnt > 0.0, mean_err, opas)

            n_live = int((~dead).sum())
            max_total_splits = int(self.max_split_fraction * n_live)
            n_reloc = min(int(dead_idx.numel()), max_total_splits)
            n_add_cap = max(0, self.cap_max - n)
            n_add_grow = int(n * (self.growth_factor - 1.0))
            n_add = min(n_add_cap, n_add_grow, max(0, max_total_splits - n_reloc))
            n_elig = int(eligible.sum())
            n_split = min(n_reloc + n_add, n_elig)
            if n_split < n_reloc + n_add:
                n_reloc = min(n_reloc, n_split)
                n_add = max(0, n_split - n_reloc)

            if n_split > 0:
                n_over = min(int(n_split * self.oversize_fraction), int((eligible & (max_s > self.oversize_scale_thresh)).sum()))
                chosen = torch.zeros(n, dtype=torch.bool, device=dev)
                if n_over > 0:
                    over_mask = eligible & (max_s > self.oversize_scale_thresh)
                    over_scores = torch.where(over_mask, max_s * final_score.clamp_min(1e-6), torch.full_like(final_score, -1.0))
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

                # Compute long-axis / round split children
                p_means = params["means"].data[p_idx]
                p_scales = params["scales"].data[p_idx]
                p_quats = params["quats"].data[p_idx]
                p_opas = torch.sigmoid(params["opacities"].data[p_idx].view(-1))

                rot = normalized_quat_to_rotmat(F.normalize(p_quats, dim=-1))  # [M, 3, 3]
                s_sorted = p_scales.sort(dim=-1, descending=True).values
                elongated = (s_sorted[:, 0] - s_sorted[:, 1]).exp() >= 1.5
                ax = p_scales.argmax(dim=-1)  # [M]
                # Gather column ax from rot [M, 3, 3]
                u = rot.gather(2, ax.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)  # [M, 3]
                s_max = p_scales.exp().amax(dim=-1, keepdim=True)  # [M, 1]
                offset = 0.5 * s_max * u

                child1_means = p_means + offset
                child2_means = p_means - offset

                child_scales = p_scales.clone()
                # Elongated: shrink only long axis by log(2.0)
                idx_row = torch.arange(n_split, device=dev)
                if elongated.any():
                    er = idx_row[elongated]
                    ea = ax[elongated]
                    child_scales[er, ea] = child_scales[er, ea] - math.log(2.0)
                # Round: shrink all 3 axes by log(1.6)
                if (~elongated).any():
                    rr = idx_row[~elongated]
                    child_scales[rr] = child_scales[rr] - math.log(1.6)

                k0, k1, kt = self.long_axis_opacity_k
                t_k = min(1.0, max(0.0, float(step) / float(max(kt, 1))))
                k_now = k0 + (k1 - k0) * t_k
                new_opa = (p_opas * k_now).clamp(self.min_opacity, 0.999)
                new_logit = torch.logit(new_opa)
                if params["opacities"].ndim == 2:
                    new_logit = new_logit[:, None]

                reloc_dst = dead_idx[:n_reloc]
                # Build child 2 source values BEFORE modifying params[p_idx]
                c2_tensors = {}
                for k, p in params.items():
                    if k == "means":
                        c2_tensors[k] = child2_means
                    elif k == "scales":
                        c2_tensors[k] = child_scales
                    elif k == "opacities":
                        c2_tensors[k] = new_logit
                    else:
                        c2_tensors[k] = p.data[p_idx].clone()

                # Write child 1 in-place into p_idx
                params["means"].data[p_idx] = child1_means
                params["scales"].data[p_idx] = child_scales
                params["opacities"].data[p_idx] = new_logit

                # Write first n_reloc of child 2 in-place into dead_idx[:n_reloc]
                if n_reloc > 0:
                    for k, p in params.items():
                        p.data[reloc_dst] = c2_tensors[k][:n_reloc]

                # Reset optimizer & state entries at p_idx and reloc_dst
                reset_idx = torch.cat([p_idx, reloc_dst], dim=0) if n_reloc > 0 else p_idx
                for k, opt in optimizers.items():
                    p = params[k]
                    st = opt.state.get(p)
                    if not st:
                        continue
                    for sk, sv in st.items():
                        if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                            sv[reset_idx] = 0
                for sk, sv in list(state.items()):
                    if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] == n:
                        if sk == "max_weight":
                            sv[reset_idx] = 0.5
                        elif sk == "last_seen_step":
                            sv[reset_idx] = step
                        else:
                            sv[reset_idx] = 0

                # Append remaining n_add children (preserving Parameter links & exact int8/uint8 optimizer dtypes!)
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
                            if sk == "max_weight":
                                pad = torch.full((n_add, *sv.shape[1:]), 0.5, dtype=sv.dtype, device=sv.device)
                            elif sk == "last_seen_step":
                                pad = torch.full((n_add, *sv.shape[1:]), step, dtype=sv.dtype, device=sv.device)
                            else:
                                pad = torch.zeros((n_add, *sv.shape[1:]), dtype=sv.dtype, device=sv.device)
                            state[sk] = torch.cat([sv, pad], dim=0)

                # Reset error accumulation for next round
                state["err_score_sum"].zero_()
                state["err_score_cnt"].zero_()
                changed = True

                rec = dict(
                    event="spirula_mcmc",
                    step=step,
                    before=n,
                    after=int(params["means"].shape[0]),
                    dead_raw=n_dead_raw,
                    dead_opa=int(dead_opa.sum()),
                    dead_weight=int((dead_w & ~dead_opa).sum()),
                    dead_fs=int(dead_fs.sum()) if dead_fs is not None else 0,
                    relocated=n_reloc,
                    added=n_add,
                    oversize_splits=n_over,
                    err_splits=n_err,
                    k_opa=round(k_now, 4),
                )
                if self.audit_path is not None:
                    self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.audit_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                if self.verbose:
                    print(json.dumps(rec), flush=True)

        # Anisotropic opacity-gated MCMC position noise
        if step < self.refine_stop_iter:
            t = min(1.0, max(0.0, float(step) / float(max(horizon, 1))))
            n_lr = self.noise_lr_init * ((self.noise_lr_final / max(self.noise_lr_init, 1e-12)) ** t)
            noise_scale = float(lr) * n_lr
            if noise_scale > 0.0:
                opas = torch.sigmoid(params["opacities"].detach().view(-1))
                gate = torch.sigmoid(-100.0 * (opas - self.min_opacity))
                scales = params["scales"].detach().exp()
                rot = normalized_quat_to_rotmat(F.normalize(params["quats"].detach(), dim=-1))
                eps = torch.randn_like(params["means"].data) * scales
                delta = (rot @ eps.unsqueeze(-1)).squeeze(-1) * (gate * noise_scale).unsqueeze(-1)
                params["means"].data.add_(delta)

        return changed
