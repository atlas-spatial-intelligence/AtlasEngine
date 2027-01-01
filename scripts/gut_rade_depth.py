"""RaDe-GS perspective-exact tangent-plane depth rasterization for classic EWA gsplat.

Instead of blending each Gaussian's constant centre depth z_c across its whole 2D footprint
(gsplat `RGB+ED`), each Gaussian is intersected along every pixel ray d = ((u-cx)/fx, (v-cy)/fy, 1)
using its camera-space tangent plane a^T (x - t) = 0, where a = P_c d_c and P_c = s_min^2 Sigma_c^-1.
With h = a / (a^T t), the per-pixel camera-Z intersection is z(u, v) = 1 / (h . d), clamped to the
exact 3.5-sigma ellipsoid Z interval [max(0.05, t_z - 3.5 s_max), t_z + 3.5 s_max].

Reuses gsplat's live `info['means2d']`, `info['conics']`, `info['isect_offsets']`, and
`info['flatten_ids']` from the RGB rasterization pass, so RGB rendering, sorting, alpha thresholds,
and AbsGS `means2d.absgrad` stay untouched, while depth gradients flow cleanly to means, quats,
scales, and opacities via fused CUDA forward/backward kernels.
"""
import os
from pathlib import Path
import torch

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        try:
            import gut_rade_depth_ext
            _EXT = gut_rade_depth_ext
        except ImportError:
            from torch.utils.cpp_extension import load
            src = Path(__file__).resolve().with_name("gut_rade_depth_kernel.cu")
            build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or (Path(__file__).resolve().parents[1] / "data/cache/3dgut-extensions")) / "gut_rade_depth_ext"
            build_dir.mkdir(parents=True, exist_ok=True)
            _EXT = load(
                name="gut_rade_depth_ext",
                sources=[str(src)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                build_directory=str(build_dir),
            )
    return _EXT


class _ComputeTangentPlanesFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, quats, scales, radii, view):
        ext = _get_ext()
        m_c = means.contiguous()
        q_c = quats.contiguous()
        s_c = scales.contiguous()
        r_c = radii.contiguous()
        v_c = view.contiguous()
        planes, inv_z_bounds = ext.planes_fwd(m_c, q_c, s_c, r_c, v_c)
        ctx.save_for_backward(m_c, q_c, s_c, r_c, v_c)
        return planes, inv_z_bounds

    @staticmethod
    def backward(ctx, v_planes, v_inv_z_bounds):
        ext = _get_ext()
        m_c, q_c, s_c, r_c, v_c = ctx.saved_tensors
        v_means, v_quats, v_scales = ext.planes_bwd(m_c, q_c, s_c, r_c, v_c, v_planes.contiguous())
        return v_means, v_quats, v_scales, None, None


def compute_tangent_planes(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    radii: torch.Tensor,
    view: torch.Tensor,
):
    """Compute inverse-depth plane vectors h [N, 3] and ellipsoid Z bounds [N, 2] for visible Gaussians."""
    return _ComputeTangentPlanesFn.apply(means, quats, scales, radii, view)


class _RadeSparsePlaneDepthFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means2d,
        conics,
        opacities,
        planes,
        inv_z_bounds,
        isect_offsets,
        flatten_ids,
        pixel_ids,
        W,
        H,
        tile_size,
        tile_width,
        tile_height,
        fx,
        fy,
        cx,
        cy,
    ):
        ext = _get_ext()
        means2d_c = means2d.contiguous()
        conics_c = conics.contiguous()
        opacities_c = opacities.contiguous()
        planes_c = planes.contiguous()
        bounds_c = inv_z_bounds.contiguous()
        offsets_c = isect_offsets.contiguous()
        flat_c = flatten_ids.contiguous()
        pix_c = pixel_ids.contiguous()

        out_depth, out_alpha, final_T, accum_depth, last_contrib = ext.fwd(
            means2d_c,
            conics_c,
            opacities_c,
            planes_c,
            bounds_c,
            offsets_c,
            flat_c,
            pix_c,
            int(W),
            int(H),
            int(tile_size),
            int(tile_width),
            int(tile_height),
            float(fx),
            float(fy),
            float(cx),
            float(cy),
        )
        ctx.save_for_backward(
            means2d_c,
            conics_c,
            opacities_c,
            planes_c,
            bounds_c,
            offsets_c,
            flat_c,
            pix_c,
            final_T,
            accum_depth,
            last_contrib,
        )
        ctx.meta = (int(W), int(H), int(tile_size), int(tile_width), int(tile_height), float(fx), float(fy), float(cx), float(cy))
        return out_depth, out_alpha

    @staticmethod
    def backward(ctx, v_out_depth, v_out_alpha):
        ext = _get_ext()
        (
            means2d_c,
            conics_c,
            opacities_c,
            planes_c,
            bounds_c,
            offsets_c,
            flat_c,
            pix_c,
            final_T,
            accum_depth,
            last_contrib,
        ) = ctx.saved_tensors
        W, H, tile_size, tile_width, tile_height, fx, fy, cx, cy = ctx.meta

        vd = torch.zeros_like(final_T) if v_out_depth is None else v_out_depth.contiguous()
        va = torch.zeros_like(final_T) if v_out_alpha is None else v_out_alpha.contiguous()

        v_means2d, v_conics, v_opacities, v_planes = ext.bwd(
            means2d_c,
            conics_c,
            opacities_c,
            planes_c,
            bounds_c,
            offsets_c,
            flat_c,
            pix_c,
            final_T,
            accum_depth,
            last_contrib,
            vd,
            va,
            W,
            H,
            tile_size,
            tile_width,
            tile_height,
            fx,
            fy,
            cx,
            cy,
        )
        return (v_means2d, v_conics, v_opacities, v_planes) + (None,) * 13


def render_sparse_plane_depth(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    info: dict,
    frame: dict,
    pixel_ids: torch.Tensor,
    *,
    detach_means2d: bool = False,
    cam_idx: int = 0,
    cam_starts: list | None = None,
    K_override=None,
    view_override=None,
):
    """Render perspective-exact RaDe-GS plane depth & alpha at flattened `pixel_ids` [P].
    Supports batched unpacked gsplat (`info['isect_offsets'].shape[0] > 1`) via `cam_idx` and `cam_starts`."""
    c = frame["camera"]
    W = int(info.get("width", c["w"]))
    H = int(info.get("height", c["h"]))
    K = K_override if K_override is not None else (c["K"] if "K" in c else frame["K"][0])
    view = view_override if view_override is not None else frame["view"][0]
    n_cams = int(info["isect_offsets"].shape[0])
    ci = int(cam_idx)
    planes, inv_z_bounds = compute_tangent_planes(means, quats, scales, info["radii"][ci], view)
    proj_opacities = info["opacities"][ci] if info.get("opacities") is not None else opacities
    m2d = info["means2d"][ci].detach() if detach_means2d else info["means2d"][ci]
    if n_cams == 1:
        isect_off = info["isect_offsets"][0].reshape(-1)
        flat_ids = info["flatten_ids"]
    else:
        if cam_starts is None:
            cam_starts = info["isect_offsets"][:, 0, 0].tolist()
        s0 = int(cam_starts[ci])
        s1 = int(cam_starts[ci + 1]) if (ci + 1 < n_cams) else int(info["flatten_ids"].shape[0])
        isect_off = info["isect_offsets"][ci].reshape(-1) - s0
        flat_ids = info["flatten_ids"][s0:s1]
        if ci > 0:
            n_g = int(means.shape[0])
            flat_ids = flat_ids - (ci * n_g)
    return _RadeSparsePlaneDepthFn.apply(
        m2d,
        info["conics"][ci],
        proj_opacities,
        planes,
        inv_z_bounds,
        isect_off,
        flat_ids,
        pixel_ids,
        W,
        H,
        info["tile_size"],
        info["tile_width"],
        info["tile_height"],
        float(K[0, 0]),
        float(K[1, 1]),
        float(K[0, 2]),
        float(K[1, 2]),
    )
