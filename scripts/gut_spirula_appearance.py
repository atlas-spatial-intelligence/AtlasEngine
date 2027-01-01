"""Spirula Studio PPISP (bounded zero-sum WB) + 16x16x8 Bilateral Grid (orthogonal zero-mean) with AdaGrad.

Updated 2026-12-23 to prevent appearance over-absorption into the bare PLY:
  - Separate warmup for PPISP and Bilateral Grid + linear LR ramp after warmup.
  - Pure zero-sum log-RGB white balance (wb_diag) instead of unconstrained 3x3 matrix (no desaturation / outlier blowup).
  - Orthogonalized Bilateral Grid (ch0 = local exposure, ch1:4 = zero-sum local WB tint).
  - Stronger identity reg + spatial-mean reg (PPISP owns global exposure/WB; Bilagrid owns local vignetting/shading).
  - Periodic exact zero-mean recentering across visited frames (zero GPU->CPU syncs).
  - Trust-region projection keeping both zero-sum and clamp exact.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_LN2 = math.log(2.0)


def _project_zero_sum_clamped(x: torch.Tensor, dim: int, limit: float) -> torch.Tensor:
    """In-place project tensor onto {mean along dim == 0} ∩ {|x| <= limit}."""
    x.sub_(x.mean(dim=dim, keepdim=True))
    amax = x.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(amax > limit, limit / amax.clamp_min(1e-12), torch.ones_like(amax))
    x.mul_(scale)
    return x


class SpirulaAppearance(nn.Module):
    def __init__(
        self,
        num_frames: int,
        num_groups: int,
        *,
        ppisp_lr: float = 0.05,
        bilagrid_lr: float = 0.025,
        tv_weight: float = 10.0,
        grid_shape=(16, 16, 8),  # (W, H, L)
        sample_downsample: int = 4,
        ppisp_warmup: int = 0,
        bilagrid_warmup: int = 0,
        ramp_steps: int = 2830,
        bilagrid_id_reg: float = 0.25,
        bilagrid_spatial_mean_reg: float = 0.5,
        bilagrid_recenter_every: int = 2830,
        exp_clamp: float = 0.5,
        wb_clamp: float = 0.25,
        bg_clamp: float = 0.35,
        reg_grp: float = 0.05,
        color_mode: str = "wb_diag",
        device: str = "cuda",
    ):
        super().__init__()
        self.num_frames = int(num_frames)
        self.num_groups = int(num_groups)
        self.ppisp_lr = float(ppisp_lr)
        self.bilagrid_lr = float(bilagrid_lr)
        self.tv_weight = float(tv_weight)
        self.sample_downsample = max(1, int(sample_downsample))
        self.ppisp_warmup = int(ppisp_warmup)
        self.bilagrid_warmup = int(bilagrid_warmup)
        self.ramp_steps = int(ramp_steps)
        self.bilagrid_id_reg = float(bilagrid_id_reg)
        self.bilagrid_spatial_mean_reg = float(bilagrid_spatial_mean_reg)
        self.bilagrid_recenter_every = int(bilagrid_recenter_every)
        self.exp_clamp = float(exp_clamp)
        self.wb_clamp = float(wb_clamp)
        self.bg_clamp = float(bg_clamp)
        self.reg_grp = float(reg_grp)
        self.color_mode = str(color_mode)
        if self.color_mode not in ("wb_diag", "full"):
            raise ValueError(f"Unsupported color_mode: {self.color_mode}")
        gw, gh, gl = (int(x) for x in grid_shape)
        self.grid_shape = (gw, gh, gl)

        # PPISP parameters: per-group exposure offset (stops) + zero-sum log-RGB white balance
        self.ppisp_exp = nn.Parameter(torch.zeros((self.num_groups, 1), dtype=torch.float32, device=device))
        self.ppisp_wb = nn.Parameter(torch.zeros((self.num_groups, 3), dtype=torch.float32, device=device))
        self.ppisp_optim = torch.optim.Adagrad([self.ppisp_exp, self.ppisp_wb], lr=self.ppisp_lr, eps=1e-8)

        # Sparse per-frame bilateral grid [N_frames, 4, L, H, W] (ch0 = local exp_delta, ch1:4 = zero-sum local WB delta)
        self.register_buffer(
            "bilagrid",
            torch.zeros((self.num_frames, 4, gl, gh, gw), dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "bilagrid_accum",
            torch.zeros((self.num_frames, 4, gl, gh, gw), dtype=torch.float32, device=device),
        )

        self._last_recenter_step = int(self.bilagrid_warmup)
        self._xy_cache = {}
        self._pending_slices = []
        self._pending_batch_slices = []

    def _get_xy(self, h: int, w: int, device):
        key = (h, w, device)
        xy = self._xy_cache.get(key)
        if xy is None:
            ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32, device=device)
            xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            xy = torch.stack([gx, gy], dim=-1)  # [H, W, 2]
            self._xy_cache[key] = xy
        return xy

    def forward(self, pred_hwc: torch.Tensor, frame_idx: int, group_idx: int, step=None) -> torch.Tensor:
        """Apply bounded zero-sum PPISP then orthogonal 16x16x8 bilateral grid to rendered RGB [H, W, 3]."""
        active_ppisp = (step is None) or (step >= self.ppisp_warmup)
        active_bg = (step is None) or (step >= self.bilagrid_warmup)

        if not active_ppisp:
            rgb_ppisp = pred_hwc
        else:
            exp_c = self.ppisp_exp[group_idx].clamp(-self.exp_clamp, self.exp_clamp)
            wb = self.ppisp_wb[group_idx]
            wb_c = (wb - wb.mean()).clamp(-self.wb_clamp, self.wb_clamp)
            gain_rgb = torch.exp(exp_c * _LN2 + wb_c)
            rgb_ppisp = pred_hwc * gain_rgb

        if not active_bg:
            return rgb_ppisp

        h, w, _ = rgb_ppisp.shape
        g_slice = self.bilagrid[frame_idx].detach().clone().requires_grad_(True)
        self._pending_slices.append((int(frame_idx), g_slice))

        ds = self.sample_downsample
        if ds > 1 and h >= ds * 16 and w >= ds * 16:
            hs, ws = h // ds, w // ds
            rp_d = F.avg_pool2d(rgb_ppisp.detach().permute(2, 0, 1).unsqueeze(0), ds, ds)[0].permute(1, 2, 0)
            xy = self._get_xy(hs, ws, rgb_ppisp.device)
            luma = (0.299 * rp_d[..., 0] + 0.587 * rp_d[..., 1] + 0.114 * rp_d[..., 2]).clamp(0.0, 1.0)
            coords = torch.cat([xy, (luma * 2.0 - 1.0)[..., None]], dim=-1).view(1, 1, hs, ws, 3)
            sampled = F.grid_sample(g_slice.unsqueeze(0), coords, mode="bilinear", padding_mode="border", align_corners=True)[:, :, 0]
            val = F.interpolate(sampled, size=(h, w), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
        else:
            xy = self._get_xy(h, w, rgb_ppisp.device)
            rp = rgb_ppisp.detach()
            luma = (0.299 * rp[..., 0] + 0.587 * rp[..., 1] + 0.114 * rp[..., 2]).clamp(0.0, 1.0)
            coords = torch.cat([xy, (luma * 2.0 - 1.0)[..., None]], dim=-1).view(1, 1, h, w, 3)
            sampled = F.grid_sample(g_slice.unsqueeze(0), coords, mode="bilinear", padding_mode="border", align_corners=True)
            val = sampled[0, :, 0, :, :].permute(1, 2, 0)

        col_d = val[..., 1:4] - val[..., 1:4].mean(dim=-1, keepdim=True)
        log_gain = (val[..., :1] + col_d).clamp(-self.bg_clamp * 2.0, self.bg_clamp * 2.0)
        return rgb_ppisp * torch.exp(log_gain)

    def reg_loss(self, frame_idx: int, group_idx: int, step=None) -> torch.Tensor:
        """PPISP mean/WB anchors + active-frame bilateral grid 3D TV, identity, and spatial-mean regs."""
        if step is not None and step < self.ppisp_warmup:
            return self.ppisp_exp.new_zeros(())

        exp_c = self.ppisp_exp.clamp(-self.exp_clamp, self.exp_clamp)
        exp_mean = torch.exp(exp_c * _LN2).mean()
        reg_exp_mean = 2.0 * (exp_mean - 1.0).square()
        wb_z = (self.ppisp_wb - self.ppisp_wb.mean(dim=-1, keepdim=True)).clamp(-self.wb_clamp, self.wb_clamp)
        reg_wb_mean = 2.0 * wb_z.mean(dim=0).square().sum()
        reg_grp = self.reg_grp * (exp_c[group_idx].square().sum() + wb_z[group_idx].square().sum())
        total = reg_exp_mean + reg_wb_mean + reg_grp

        if step is not None and step < self.bilagrid_warmup:
            return total

        g = None
        for idx, s in reversed(self._pending_slices):
            if idx == int(frame_idx):
                g = s
                break
        if g is None:
            return total

        tv = (
            2.0 * (g[:, 1:, :, :] - g[:, :-1, :, :]).square().mean()
            + (g[:, :, 1:, :] - g[:, :, :-1, :]).square().mean()
            + (g[:, :, :, 1:] - g[:, :, :, :-1]).square().mean()
        )
        reg_id = self.bilagrid_id_reg * g.square().mean()
        reg_smean = self.bilagrid_spatial_mean_reg * g.mean(dim=(2, 3)).square().mean()
        return total + self.tv_weight * tv + reg_id + reg_smean

    def forward_batch(self, pred_bhwc: torch.Tensor, frame_indices, group_indices, step=None) -> torch.Tensor:
        """Vectorized PPISP + 16x16x8 bilateral grid over a batch [C, H, W, 3]."""
        active_ppisp = (step is None) or (step >= self.ppisp_warmup)
        active_bg = (step is None) or (step >= self.bilagrid_warmup)
        dev = pred_bhwc.device

        if not active_ppisp:
            rgb_ppisp = pred_bhwc
        else:
            g_idx = torch.as_tensor(group_indices, dtype=torch.long, device=dev)
            exp_c = self.ppisp_exp[g_idx].clamp(-self.exp_clamp, self.exp_clamp)  # [C, 1]
            wb = self.ppisp_wb[g_idx]  # [C, 3]
            wb_c = (wb - wb.mean(dim=-1, keepdim=True)).clamp(-self.wb_clamp, self.wb_clamp)
            gain_rgb = torch.exp(exp_c * _LN2 + wb_c)[:, None, None, :]
            rgb_ppisp = pred_bhwc * gain_rgb

        if not active_bg:
            return rgb_ppisp

        c_cnt, h, w, _ = rgb_ppisp.shape
        f_idx_list = [int(i) for i in frame_indices]
        f_idx_t = torch.tensor(f_idx_list, dtype=torch.long, device=dev)
        g_slices = self.bilagrid[f_idx_t].detach().clone().requires_grad_(True)  # [C, 4, L, gh, gw]
        self._pending_batch_slices.append((f_idx_list, g_slices))

        ds = self.sample_downsample
        if ds > 1 and h >= ds * 16 and w >= ds * 16:
            hs, ws = h // ds, w // ds
            rp_d = F.avg_pool2d(rgb_ppisp.detach().permute(0, 3, 1, 2), ds, ds).permute(0, 2, 3, 1)
            xy = self._get_xy(hs, ws, dev).unsqueeze(0).expand(c_cnt, -1, -1, -1)
            luma = (0.299 * rp_d[..., 0] + 0.587 * rp_d[..., 1] + 0.114 * rp_d[..., 2]).clamp(0.0, 1.0)
            coords = torch.cat([xy, (luma * 2.0 - 1.0)[..., None]], dim=-1).view(c_cnt, 1, hs, ws, 3)
            sampled = F.grid_sample(g_slices, coords, mode="bilinear", padding_mode="border", align_corners=True)[:, :, 0]
            val = F.interpolate(sampled, size=(h, w), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        else:
            xy = self._get_xy(h, w, dev).unsqueeze(0).expand(c_cnt, -1, -1, -1)
            rp = rgb_ppisp.detach()
            luma = (0.299 * rp[..., 0] + 0.587 * rp[..., 1] + 0.114 * rp[..., 2]).clamp(0.0, 1.0)
            coords = torch.cat([xy, (luma * 2.0 - 1.0)[..., None]], dim=-1).view(c_cnt, 1, h, w, 3)
            sampled = F.grid_sample(g_slices, coords, mode="bilinear", padding_mode="border", align_corners=True)
            val = sampled[:, :, 0, :, :].permute(0, 2, 3, 1)

        col_d = val[..., 1:4] - val[..., 1:4].mean(dim=-1, keepdim=True)
        log_gain = (val[..., :1] + col_d).clamp(-self.bg_clamp * 2.0, self.bg_clamp * 2.0)
        return rgb_ppisp * torch.exp(log_gain)

    def reg_loss_batch(self, group_indices, step=None) -> torch.Tensor:
        """Exact batch-mean equivalent of averaging reg_loss() over C views."""
        if step is not None and step < self.ppisp_warmup:
            return self.ppisp_exp.new_zeros(())

        g_idx = torch.as_tensor(group_indices, dtype=torch.long, device=self.ppisp_exp.device)
        exp_c = self.ppisp_exp.clamp(-self.exp_clamp, self.exp_clamp)
        exp_mean = torch.exp(exp_c * _LN2).mean()
        reg_exp_mean = 2.0 * (exp_mean - 1.0).square()
        wb_z = (self.ppisp_wb - self.ppisp_wb.mean(dim=-1, keepdim=True)).clamp(-self.wb_clamp, self.wb_clamp)
        reg_wb_mean = 2.0 * wb_z.mean(dim=0).square().sum()
        reg_grp = self.reg_grp * (exp_c[g_idx].square().sum(dim=-1) + wb_z[g_idx].square().sum(dim=-1)).mean()
        total = reg_exp_mean + reg_wb_mean + reg_grp

        if step is not None and step < self.bilagrid_warmup:
            return total
        if not self._pending_batch_slices:
            return total

        _, g = self._pending_batch_slices[-1]  # [C, 4, L, gh, gw]
        tv = (
            2.0 * (g[:, :, 1:, :, :] - g[:, :, :-1, :, :]).square().mean()
            + (g[:, :, :, 1:, :] - g[:, :, :, :-1, :]).square().mean()
            + (g[:, :, :, :, 1:] - g[:, :, :, :, :-1]).square().mean()
        )
        reg_id = self.bilagrid_id_reg * g.square().mean()
        reg_smean = self.bilagrid_spatial_mean_reg * g.mean(dim=(3, 4)).square().mean()
        return total + self.tv_weight * tv + reg_id + reg_smean

    @torch.no_grad()
    def recenter_bilagrid(self):
        """Exact visited-frame per-(channel, luma-bin) zero-mean recentering + WB orthogonalization."""
        visited = (self.bilagrid_accum.amax(dim=(1, 2, 3, 4)) > 0).to(self.bilagrid.dtype)
        cnt = visited.sum().clamp_min(1.0)
        spatial_m = self.bilagrid.mean(dim=(3, 4))  # [N, 4, L]
        global_m = (spatial_m * visited[:, None, None]).sum(dim=0) / cnt  # [4, L]
        self.bilagrid.sub_(global_m[None, :, :, None, None] * visited[:, None, None, None, None])
        _project_zero_sum_clamped(self.bilagrid[:, 1:4], dim=1, limit=self.bg_clamp)
        self.bilagrid[:, :1].clamp_(-self.bg_clamp, self.bg_clamp)

    @torch.no_grad()
    def step_and_zero(self, step=None):
        """Step AdaGrad for PPISP and sparse AdaGrad for active bilateral grid frame(s) with ramp & trust region."""
        if step is not None and step < self.ppisp_warmup:
            self.ppisp_optim.zero_grad(set_to_none=True)
            self._pending_slices.clear()
            self._pending_batch_slices.clear()
            return

        pp_scale = 1.0 if step is None else min(1.0, 0.1 + 0.9 * max(0, step - self.ppisp_warmup) / max(self.ramp_steps, 1))
        self.ppisp_optim.param_groups[0]["lr"] = self.ppisp_lr * pp_scale
        self.ppisp_optim.step()
        self.ppisp_optim.zero_grad(set_to_none=True)

        self.ppisp_exp.data.clamp_(-self.exp_clamp, self.exp_clamp)
        _project_zero_sum_clamped(self.ppisp_wb.data, dim=-1, limit=self.wb_clamp)

        if self._pending_slices or self._pending_batch_slices:
            bg_scale = 1.0 if step is None else min(1.0, 0.2 + 0.8 * max(0, step - self.bilagrid_warmup) / max(self.ramp_steps, 1))
            eff_bg_lr = self.bilagrid_lr * bg_scale
            grads_by_idx = {}
            for idx, sl in self._pending_slices:
                if sl.grad is None:
                    continue
                if idx in grads_by_idx:
                    grads_by_idx[idx].add_(sl.grad)
                else:
                    grads_by_idx[idx] = sl.grad
            for idx_list, g_batch in self._pending_batch_slices:
                if g_batch.grad is None:
                    continue
                gb = g_batch.grad
                for bi, idx in enumerate(idx_list):
                    sl_g = gb[bi]
                    if idx in grads_by_idx:
                        grads_by_idx[idx].add_(sl_g)
                    else:
                        grads_by_idx[idx] = sl_g.clone()
            for idx, g in grads_by_idx.items():
                acc = self.bilagrid_accum[idx]
                acc.addcmul_(g, g)
                self.bilagrid[idx].addcdiv_(g, acc.sqrt().add_(1e-8), value=-eff_bg_lr)
                _project_zero_sum_clamped(self.bilagrid[idx, 1:4], dim=0, limit=self.bg_clamp)
                self.bilagrid[idx, :1].clamp_(-self.bg_clamp, self.bg_clamp)
            self._pending_slices.clear()
            self._pending_batch_slices.clear()

        if (
            self.bilagrid_recenter_every > 0
            and step is not None
            and step >= self.bilagrid_warmup
            and (step - self._last_recenter_step) >= self.bilagrid_recenter_every
        ):
            self.recenter_bilagrid()
            self._last_recenter_step = int(step)

    def state_dict_full(self):
        return dict(
            ppisp_exp=self.ppisp_exp.detach().cpu(),
            ppisp_wb=self.ppisp_wb.detach().cpu(),
            ppisp_optim=self.ppisp_optim.state_dict(),
            bilagrid=self.bilagrid.detach().cpu(),
            bilagrid_accum=self.bilagrid_accum.detach().cpu(),
            grid_shape=self.grid_shape,
            num_frames=self.num_frames,
            num_groups=self.num_groups,
            last_recenter_step=int(self._last_recenter_step),
            color_mode=self.color_mode,
        )

    def load_state_dict_full(self, d):
        with torch.no_grad():
            self.ppisp_exp.copy_(d["ppisp_exp"].to(self.ppisp_exp.device))
            if "ppisp_wb" in d:
                self.ppisp_wb.copy_(d["ppisp_wb"].to(self.ppisp_wb.device))
                self.ppisp_optim.load_state_dict(d["ppisp_optim"])
            elif "ppisp_color" in d:
                # Legacy 3x3 matrix ckpt fallback: extract diagonal residual into zero-sum WB
                col = d["ppisp_color"].to(self.ppisp_wb.device)
                diag = torch.diagonal(col, dim1=1, dim2=2)
                self.ppisp_wb.copy_(diag - diag.mean(dim=-1, keepdim=True))
                _project_zero_sum_clamped(self.ppisp_wb.data, dim=-1, limit=self.wb_clamp)
            self.bilagrid.copy_(d["bilagrid"].to(self.bilagrid.device))
            self.bilagrid_accum.copy_(d["bilagrid_accum"].to(self.bilagrid_accum.device))
            self._last_recenter_step = int(d.get("last_recenter_step", self.bilagrid_warmup))
