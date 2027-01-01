"""Fused visible-only CUDA geometric regularizers for trainer-staged-v20.

Exact IEEE-precision replacement for:
  ratio_penalty + reach_planes + normal_thickness_penalty + behind_penalty + front_penalty
Skips all non-visible Gaussians (~90% of N), eliminates [N, 3, 3] rotmat allocations and PyTorch autograd overhead.
"""
import math
import os
from pathlib import Path
import torch

_EXT = None
_FLAGS_BUF = None
_EMPTY_F = None
_EMPTY_B = None


def _get_ext():
    global _EXT
    if _EXT is None:
        try:
            import gut_shape_fused_ext
            _EXT = gut_shape_fused_ext
        except ImportError:
            from torch.utils.cpp_extension import load
            src = Path(__file__).resolve().with_name("gut_shape_fused_kernel.cu")
            build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or (Path(__file__).resolve().parents[1] / "data/cache/3dgut-extensions")) / "gut_shape_fused_ext"
            build_dir.mkdir(parents=True, exist_ok=True)
            _EXT = load(
                name="gut_shape_fused_ext",
                sources=[str(src)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                build_directory=str(build_dir),
            )
    return _EXT


def apply_grads(
    params,
    visible,
    near,
    reach,
    *,
    w_ratio=0.0,
    erank_ratio=6.0,
    w_thick=0.0,
    thick_max=0.01,
    w_behind=0.0,
    behind_max=0.02,
    w_front=0.0,
    front_max=0.01,
    reach_k=3.0,
    inv_views=1.0,
    record_losses=False,
    exempt_floor_behind=False,
):
    """Add exact gradients of the 4 geometric regularizers into params[*].grad in place.

    Returns (loss_sums_4, counts_4) on device; only synchronize/read when record_losses=True.
    """
    global _FLAGS_BUF, _EMPTY_F, _EMPTY_B
    means = params["means"]
    log_scales = params["scales"]
    quats = params["quats"]
    N = means.shape[0]
    dev = means.device

    if _FLAGS_BUF is None or _FLAGS_BUF.shape[0] < N or _FLAGS_BUF.device != dev:
        _FLAGS_BUF = torch.empty((max(N, 1),), dtype=torch.uint8, device=dev)
    if _EMPTY_F is None or _EMPTY_F.device != dev:
        _EMPTY_F = torch.empty((0, 3), dtype=torch.float32, device=dev)
        _EMPTY_B = torch.empty((0,), dtype=torch.bool, device=dev)

    if means.grad is None:
        means.grad = torch.zeros_like(means)
    if log_scales.grad is None:
        log_scales.grad = torch.zeros_like(log_scales)
    if quats.grad is None:
        quats.grad = torch.zeros_like(quats)

    n_near, found, c_near = near
    has_reach = reach is not None
    if has_reach:
        n_far, c_far, matched = reach
    else:
        n_far, c_far, matched = _EMPTY_F, _EMPTY_F, _EMPTY_B

    vis_b = visible if (visible.dtype == torch.bool and visible.is_contiguous()) else visible.to(torch.bool).contiguous()
    return _get_ext().fused_geo_regs_apply(
        means.detach(),
        log_scales.detach(),
        quats.detach(),
        vis_b,
        n_near,
        found,
        c_near,
        has_reach,
        n_far,
        c_far,
        matched,
        means.grad,
        log_scales.grad,
        quats.grad,
        _FLAGS_BUF,
        float(w_ratio * inv_views),
        float(math.log(erank_ratio)),
        float(w_thick * inv_views),
        float(thick_max),
        float(w_behind * inv_views),
        float(behind_max),
        float(w_front * inv_views),
        float(front_max),
        float(reach_k),
        bool(record_losses),
        bool(exempt_floor_behind),
    )
