"""Spirula-inspired loss upgrades for trainer-staged-v20:
  1. ssim_blur_tolerant: exact Spirula blur-tolerant SSIM (sigma=1.5px, log-sum-exp t=50) over FusedSSIMMap.
  2. dense_log_pearson_depth_loss: exact Spirula full-frame log-depth Pearson correlation loss at 0.5x resolution.
  3. lidar_hole_alpha_loss: gentle quadratic wall-hole alpha fill on non-glass LiDAR-valid pixels with alpha < thresh.
"""
import math
import torch
import torch.nn.functional as F

_BLUR_CACHE = {}


def _blur_kernels(sigma, device, dtype):
    key = (float(sigma), str(device), dtype)
    if key not in _BLUR_CACHE:
        r = 5
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k1 = torch.exp(-0.5 * (x / sigma) ** 2)
        k1 = (k1 / k1.sum()).to(dtype=dtype)
        kh = k1.view(1, 1, 1, -1).repeat(3, 1, 1, 1).contiguous()
        kv = k1.view(1, 1, -1, 1).repeat(3, 1, 1, 1).contiguous()
        _BLUR_CACHE[key] = (kh, kv)
    return _BLUR_CACHE[key]


def _blur_adjoint_replicate_r5(g_xb, kh, kv):
    """Exact adjoint of replicate-padded separable Gaussian blur (radius=5), zero autograd graph."""
    # Vertical adjoint (kv is [3, 1, 11, 1], output of conv_transpose2d is [B, 3, H+10, W])
    tv = F.conv_transpose2d(g_xb, kv, groups=3)
    tv[:, :, 5, :] += tv[:, :, :5, :].sum(dim=2)
    tv[:, :, -6, :] += tv[:, :, -5:, :].sum(dim=2)
    gh = tv[:, :, 5:-5, :]
    # Horizontal adjoint (kh is [3, 1, 1, 11], output of conv_transpose2d is [B, 3, H, W+10])
    th = F.conv_transpose2d(gh, kh, groups=3)
    th[:, :, :, 5] += th[:, :, :, :5].sum(dim=3)
    th[:, :, :, -6] += th[:, :, :, -5:].sum(dim=3)
    return th[:, :, :, 5:-5].contiguous()


class _SsimBlurTolerantFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, sigma, temp):
        from fused_ssim_cuda import fusedssim
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        x_c = x.contiguous()
        y_c = y.contiguous()
        kh, kv = _blur_kernels(sigma, x_c.device, x_c.dtype)
        with torch.no_grad():
            xb = F.conv2d(F.pad(x_c, (5, 5, 0, 0), mode="replicate"), kh, groups=3)
            xb = F.conv2d(F.pad(xb, (0, 0, 5, 5), mode="replicate"), kv, groups=3).contiguous()
            s0_full, _, _, _ = fusedssim(C1, C2, x_c, y_c, False)
            s1_full, _, _, _ = fusedssim(C1, C2, xb, y_c, False)
            s0 = s0_full[:, :, 5:-5, 5:-5]
            s1 = s1_full[:, :, 5:-5, 5:-5]
            m = torch.maximum(s0, s1)
            s = m + (torch.log(torch.exp(temp * (s0 - m)) + torch.exp(temp * (s1 - m))) - math.log(2.0)) / temp
            # Save only softmax weight w0 in float16 (18 MB) + xb in float16 (18 MB) instead of 450 MB SSIM derivatives
            w0 = torch.sigmoid(temp * (s0 - s1)).to(torch.float16)
        ctx.save_for_backward(x_c, y_c, xb, w0)
        ctx.sigma = sigma
        return s.mean()

    @staticmethod
    def backward(ctx, grad_out):
        from fused_ssim_cuda import fusedssim, fusedssim_backward
        x_c, y_c, xb, w0_fp16 = ctx.saved_tensors
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        B, C_ch, H, W = x_c.shape
        scale = grad_out / float(B * C_ch * (H - 10) * (W - 10))
        w0 = w0_fp16.float()
        # Branch 0: recompute & immediately free dm_* before branch 1
        _, dm_mu, dm_s1, dm_s12 = fusedssim(C1, C2, x_c, y_c, True)
        dmap = torch.zeros_like(x_c)
        dmap[:, :, 5:-5, 5:-5] = w0 * scale
        gx0 = fusedssim_backward(C1, C2, x_c, y_c, dmap, dm_mu, dm_s1, dm_s12)
        del dm_mu, dm_s1, dm_s12

        # Branch 1: reuse saved xb (fp16->fp32), direct transpose-conv adjoint (no autograd graph!)
        kh, kv = _blur_kernels(ctx.sigma, x_c.device, x_c.dtype)
        _, dm_mu, dm_s1, dm_s12 = fusedssim(C1, C2, xb, y_c, True)
        dmap.zero_()
        dmap[:, :, 5:-5, 5:-5] = (1.0 - w0) * scale
        g_xb = fusedssim_backward(C1, C2, xb, y_c, dmap, dm_mu, dm_s1, dm_s12)
        del dm_mu, dm_s1, dm_s12, xb, dmap
        gx1 = _blur_adjoint_replicate_r5(g_xb, kh, kv)
        return gx0 + gx1, None, None, None


def _ssim_map_torch(x, y):
    """Exact 11x11 valid-interior Gaussian SSIM map fallback when fused_ssim_cuda is unavailable."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    kh, kv = _blur_kernels(1.5, x.device, x.dtype)
    def conv(a):
        return F.conv2d(F.conv2d(a, kh, groups=3), kv, groups=3)
    mx, my = conv(x), conv(y)
    vx = conv(x * x) - mx * mx
    vy = conv(y * y) - my * my
    cov = conv(x * y) - mx * my
    return ((2.0 * mx * my + C1) * (2.0 * cov + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))


def ssim_blur_tolerant(x, y, sigma=1.5, temp=50.0):
    """Exact Spirula blur-tolerant SSIM (docs/notes/ssim-blur-tolerance.md), sequential low-VRAM FusedSSIMMap."""
    if x.is_cuda and x.dtype == torch.float32:
        try:
            import fused_ssim_cuda  # noqa: F401
        except ImportError:
            fused_ssim_cuda = None
        if fused_ssim_cuda is not None:
            return _SsimBlurTolerantFn.apply(x, y, float(sigma), float(temp))
    kh, kv = _blur_kernels(float(sigma), x.device, x.dtype)
    xb = F.conv2d(F.pad(x, (5, 5, 0, 0), mode="replicate"), kh, groups=3)
    xb = F.conv2d(F.pad(xb, (0, 0, 5, 5), mode="replicate"), kv, groups=3)
    s0 = _ssim_map_torch(x, y)
    s1 = _ssim_map_torch(xb, y)
    t = float(temp)
    m = torch.maximum(s0, s1)
    s = m + (torch.log(torch.exp(t * (s0 - m)) + torch.exp(t * (s1 - m))) - math.log(2.0)) / t
    return s.mean()


def downsample_lidar_depth(depth_hw, valid_hw, scale=0.5):
    """CPU-side decimation of dense LiDAR depth/valid map to target scale (e.g. 0.5 -> 768x1024)."""
    import numpy as np
    step = int(round(1.0 / scale))
    d = np.asarray(depth_hw[::step, ::step], dtype=np.float16)
    v = np.asarray(valid_hw[::step, ::step], dtype=bool) & np.isfinite(d) & (d > 0.1) & (d < 80.0)
    return d, v


def dense_log_pearson_depth_loss(render_depth, gt_depth_half, gt_valid_half):
    """Exact Spirula log-space Pearson depth correlation loss on 0.5x dense LiDAR map.
    render_depth: [H, W] float32 (expected camera-Z); gt_depth_half: [H/2, W/2] float16/32; gt_valid_half: [H/2, W/2] bool."""
    h, w = gt_depth_half.shape
    if render_depth.shape != (h, w):
        step_h = render_depth.shape[0] // h
        step_w = render_depth.shape[1] // w
        rd = render_depth[::step_h, ::step_w][:h, :w]
    else:
        rd = render_depth
    if not gt_valid_half.any():
        return render_depth.new_zeros(()), 0
    x = torch.log(rd[gt_valid_half].clamp_min(1e-4))
    y = torch.log(gt_depth_half[gt_valid_half].float().clamp_min(1e-4))
    xm = x - x.mean()
    ym = y - y.mean()
    cov = (xm * ym).sum()
    var_x = (xm * xm).sum()
    var_y = (ym * ym).sum()
    corr = cov / torch.sqrt((var_x * var_y).clamp_min(1e-12) + 1.0)
    loss = (1.0 - corr).clamp(0.0, 2.0)
    return loss, int(x.numel())


def lidar_hole_alpha_loss(render_alpha, los_pixels, thresh=0.9):
    """Quadratic alpha fill on non-glass LiDAR-valid wall pixels where rendered alpha < thresh.
    Supports single [H, W] or batched [C, H, W], and render_alpha larger or smaller than los_pixels."""
    if render_alpha.ndim == 2:
        ra_4d = render_alpha[None, None]
        pm_4d = los_pixels.to(render_alpha.dtype)[None, None]
    else:
        ra_4d = render_alpha[:, None]
        pm_4d = los_pixels.to(render_alpha.dtype)[:, None]
    rh, rw = int(ra_4d.shape[-2]), int(ra_4d.shape[-1])
    lh, lw = int(pm_4d.shape[-2]), int(pm_4d.shape[-1])
    if (rh, rw) != (lh, lw):
        if rh > lh and rw > lw:
            sh, sw = rh // lh, rw // lw
            ra_4d = F.avg_pool2d(ra_4d, kernel_size=(sh, sw), stride=(sh, sw))
        elif lh > rh and lw > rw:
            sh, sw = lh // rh, lw // rw
            pm_4d = (F.avg_pool2d(pm_4d, kernel_size=(sh, sw), stride=(sh, sw)) > 0.99).to(ra_4d.dtype)
        else:
            ra_4d = F.interpolate(ra_4d, size=(lh, lw), mode="bilinear", align_corners=False)
    deficit = (thresh - ra_4d).clamp_min(0.0)
    if render_alpha.ndim == 2:
        return (deficit * deficit * pm_4d).sum() / pm_4d.sum().clamp_min(1.0)
    per_view = (deficit * deficit * pm_4d).sum(dim=(1, 2, 3)) / pm_4d.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return per_view.mean()
