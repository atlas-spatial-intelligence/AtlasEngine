"""Spirula-inspired optimizer upgrades for trainer-staged-v20:
  1. SelectiveAdamBC: per-splat effective-step bias correction + optional per-splat 8-bit dynamic-range states (for shN).
  2. ProjectiveDepthStepper: exact Spirula projective-depth ray-aligned coordinate optimizer (anchor + Fisher info EMA + angular trust bound).
"""
import math
import os
from pathlib import Path
import torch

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        try:
            import gut_spirula_optim_ext
            _EXT = gut_spirula_optim_ext
        except ImportError:
            from torch.utils.cpp_extension import load
            src = Path(__file__).resolve().with_name("gut_spirula_optim_kernel.cu")
            build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or (Path(__file__).resolve().parents[1] / "data/cache/3dgut-extensions")) / "gut_spirula_optim_ext"
            build_dir.mkdir(parents=True, exist_ok=True)
            _EXT = load(
                name="gut_spirula_optim_ext",
                sources=[str(src)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                build_directory=str(build_dir),
            )
    return _EXT


class SelectiveAdamBC(torch.optim.Optimizer):
    """SelectiveAdam with exact per-splat bias correction and optional per-splat 8-bit state quantization."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-15, quantize_8bit=False, bias_correction=True):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)
        self.quantize_8bit = bool(quantize_8bit)
        self.bias_correction = bool(bias_correction)

    @torch.no_grad()
    def ensure_state_dtypes(self):
        """Restore int8/uint8 dtypes after gsplat ops.py duplicate/split upcast (torch.cat with float32 zeros)."""
        if not self.quantize_8bit:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                if "exp_avg_q" in st and st["exp_avg_q"].dtype != torch.int8:
                    st["exp_avg_q"] = st["exp_avg_q"].to(torch.int8).contiguous()
                if "exp_avg_sq_q" in st and st["exp_avg_sq_q"].dtype != torch.uint8:
                    st["exp_avg_sq_q"] = st["exp_avg_sq_q"].to(torch.uint8).contiguous()

    @torch.no_grad()
    def step(self, visibility):
        ext = _get_ext()
        vis = visibility.to(dtype=torch.bool).contiguous()
        N = vis.numel()
        for group in self.param_groups:
            lr = float(group["lr"])
            eps = float(group["eps"])
            b1, b2 = group["betas"]
            assert len(group["params"]) == 1
            param = group["params"][0]
            if param.grad is None:
                continue
            st = self.state[param]
            if len(st) == 0:
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["splat_step"] = torch.zeros(N, dtype=torch.float32, device=param.device)
                if self.quantize_8bit:
                    st["exp_avg_q"] = torch.zeros(param.shape, dtype=torch.int8, device=param.device)
                    st["exp_avg_s"] = torch.zeros(N, dtype=torch.float32, device=param.device)
                    st["exp_avg_sq_q"] = torch.zeros(param.shape, dtype=torch.uint8, device=param.device)
                    st["exp_avg_sq_s"] = torch.zeros(N, dtype=torch.float32, device=param.device)
                else:
                    st["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            if self.quantize_8bit:
                self.ensure_state_dtypes()
                ext.selective_adam_bc_q8(
                    param, param.grad,
                    st["exp_avg_q"], st["exp_avg_s"],
                    st["exp_avg_sq_q"], st["exp_avg_sq_s"],
                    st["splat_step"], vis, lr, b1, b2, eps, self.bias_correction,
                )
            else:
                ext.selective_adam_bc_fp32(
                    param, param.grad,
                    st["exp_avg"], st["exp_avg_sq"],
                    st["splat_step"], vis, lr, b1, b2, eps, self.bias_correction,
                )


def projective_depth_lr_at(lr_init, lr_final, step, horizon):
    t = min(max(step / max(horizon, 1), 0.0), 1.0)
    return lr_init * ((lr_final / lr_init) ** t)


class ProjectiveDepthStepper:
    """Exact Spirula projective-depth coordinate optimizer, auto-synced via state & optim['means'].state."""

    def __init__(self, lr_init=0.01, lr_final=0.0001, max_step=0.2):
        self.lr_init = float(lr_init)
        self.lr_final = float(lr_final)
        self.max_step = float(max_step)

    @torch.no_grad()
    def _ensure_tensors(self, params, optim, state):
        means = params["means"]
        N = means.shape[0]
        dev = means.device
        if "pdepth_anchor" not in state or state["pdepth_anchor"].shape[0] != N:
            state["pdepth_anchor"] = torch.zeros((N, 3), dtype=torch.float32, device=dev)
            state["pdepth_has_anchor"] = torch.zeros((N,), dtype=torch.float32, device=dev)
        opt_m = optim["means"]
        st = opt_m.state[means]
        if len(st) == 0:
            # Ensure Adam state exists before adding pdepth_state
            st["step"] = torch.tensor(0.0, dtype=torch.float32)
            st["exp_avg"] = torch.zeros_like(means, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(means, memory_format=torch.preserve_format)
            if isinstance(opt_m, SelectiveAdamBC):
                st["splat_step"] = torch.zeros((N,), dtype=torch.float32, device=dev)
        if "pdepth_state" not in st or st["pdepth_state"].shape[0] != N:
            st["pdepth_state"] = torch.zeros((N, 4), dtype=torch.float32, device=dev)
        return state["pdepth_anchor"], state["pdepth_has_anchor"], st["pdepth_state"]

    @torch.no_grad()
    def prepare(self, params, optim, state, visible, cam_center, step, horizon):
        if params["means"].grad is None or params["scales"].grad is None:
            return None
        anchors, has_anchor, pd_state = self._ensure_tensors(params, optim, state)
        lr_pd = projective_depth_lr_at(self.lr_init, self.lr_final, step, horizon)
        means_lr = float(optim["means"].param_groups[0]["lr"])
        angular_lr = (10.0 / 3.0) * means_lr
        cx, cy, cz = float(cam_center[0]), float(cam_center[1]), float(cam_center[2])
        return _get_ext().projective_depth_prepare(
            params["means"].data, params["scales"].data, params["quats"].data,
            params["means"].grad, params["scales"].grad,
            visible.to(dtype=torch.bool).contiguous(),
            anchors, has_anchor, pd_state,
            cx, cy, cz, lr_pd, angular_lr, self.max_step,
        )

    @torch.no_grad()
    def apply(self, params, state, change):
        if change is None:
            return
        _get_ext().projective_depth_apply(
            params["means"].data, params["scales"].data,
            state["pdepth_anchor"], change,
        )
