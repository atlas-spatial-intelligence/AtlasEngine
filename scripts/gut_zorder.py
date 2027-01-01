"""Faster-GS inspired Morton Z-order spatial reordering for 3DGS memory locality.

Reorders all per-Gaussian tensors in-place (one tensor at a time) so nn.Parameter
object identities and quantized/integer dtypes (int8/uint8/int16/int32/bool) are
preserved with minimal transient VRAM overhead.
"""
import torch


@torch.no_grad()
def morton_order(xyz: torch.Tensor) -> torch.Tensor:
    """Compute 30-bit (10 bits/axis) Morton Z-order permutation indices on device."""
    lo = xyz.amin(dim=0)
    hi = xyz.amax(dim=0)
    span = (hi - lo).clamp_min(1e-6)
    q = (((xyz - lo) / span).clamp(0.0, 1.0) * 1023.0).to(torch.int64)

    def _expand10(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    code = _expand10(q[:, 0]) | (_expand10(q[:, 1]) << 1) | (_expand10(q[:, 2]) << 2)
    return torch.argsort(code)


@torch.no_grad()
def reorder_gaussians(params, optim, state, extra_tensors=None):
    """Permute all per-Gaussian tensors in params, optim states, strategy state, and extras in-place.

    Callers holding cached per-Gaussian geometry lookups (e.g. thick_cache, anchor_means)
    MUST invalidate them immediately after calling this function.
    """
    means = params["means"]
    N = int(means.shape[0])
    if N <= 1:
        return None
    perm = morton_order(means.detach())

    def _perm_inplace(t: torch.Tensor):
        tmp = t[perm]
        t.copy_(tmp)
        del tmp

    for p in params.values():
        if isinstance(p, torch.Tensor) and p.ndim >= 1 and p.shape[0] == N:
            _perm_inplace(p.data)

    for opt in optim.values():
        for group in opt.param_groups:
            for p in group["params"]:
                st = opt.state.get(p)
                if not st:
                    continue
                for v in st.values():
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == N:
                        _perm_inplace(v)

    if isinstance(state, dict):
        for v in state.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == N:
                _perm_inplace(v)

    if extra_tensors is not None:
        for t in extra_tensors:
            if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == N:
                _perm_inplace(t)

    return perm
