"""Rigorous verification of gut_rade_depth: forward accuracy, alpha parity, finite-diff gradients, and speed."""
import math
import time
import torch
import torch.nn.functional as F
from gsplat import rasterization
import gut_rade_depth


def test_alpha_and_depth_parity():
    W, H = 128, 96
    fx = fy = 64.0
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], device="cuda")
    # Non-trivial camera pose (rotation + translation)
    ang = 0.35
    R_w = torch.tensor(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        device="cuda",
    )
    t_w = torch.tensor([0.3, -0.2, 0.5], device="cuda")
    view = torch.eye(4, device="cuda")
    view[:3, :3] = R_w
    view[:3, 3] = t_w
    view = view[None]

    # Single off-axis 70-deg flat disk in world coordinates
    # Choose camera-space center (0.8, 0.15, 1.8) -> map to world
    t_cam = torch.tensor([0.8, 0.15, 1.8], device="cuda")
    m_w = ((t_cam - t_w) @ R_w)[None]
    q = torch.tensor([[math.cos(0.6), 0.15, math.sin(0.6), -0.1]], device="cuda")
    q = F.normalize(q, dim=-1)
    s = torch.tensor([[0.3, 0.25, 0.002]], device="cuda")
    opac = torch.tensor([0.92], device="cuda")
    col = torch.tensor([[[0.4, 0.6, 0.8]]], device="cuda")

    # 1. gsplat classic RGB
    rgb, alpha, info = rasterization(
        m_w, q, s, opac, col, view, K, W, H,
        packed=False, camera_model="pinhole", render_mode="RGB",
        rasterize_mode="classic", near_plane=0.1, far_plane=80.0,
    )
    all_ids = torch.arange(W * H, device="cuda", dtype=torch.int64)
    frame = {"camera": {"w": W, "h": H}, "K": K, "view": view}
    d_rade, a_rade = gut_rade_depth.render_sparse_plane_depth(m_w, q, s, opac, info, frame, all_ids)
    d_rade = d_rade.reshape(H, W)
    a_rade = a_rade.reshape(H, W)

    # Exact alpha parity with gsplat classic
    alpha_diff = (a_rade - alpha[0, :, :, 0]).abs().max().item()
    print(f"[1] Alpha max abs diff vs gsplat classic: {alpha_diff:.2e}")
    assert alpha_diff < 1e-5, f"Alpha mismatch: {alpha_diff}"

    # 2. Compare plane depth vs gsplat 3dgut RGB-Ed * cos(theta)
    out_ed, a_ed, _ = rasterization(
        m_w, q, s, opac, col, view, K, W, H,
        packed=False, camera_model="pinhole", render_mode="RGB-Ed",
        with_ut=True, with_eval3d=True, global_z_order=True,
        near_plane=0.1, far_plane=80.0,
    )
    yy, xx = torch.meshgrid(
        torch.arange(H, device="cuda", dtype=torch.float32),
        torch.arange(W, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    cos_th = 1.0 / torch.sqrt(((xx + 0.5 - cx) / fx) ** 2 + ((yy + 0.5 - cy) / fy) ** 2 + 1.0)
    z_eval3d = out_ed[0, :, :, 3] * cos_th
    mask = (a_rade > 0.1) & (a_ed[0, :, :, 0] > 0.1)
    mae_cm = (d_rade[mask] - z_eval3d[mask]).abs().mean().item() * 100.0
    max_cm = (d_rade[mask] - z_eval3d[mask]).abs().max().item() * 100.0
    print(f"[2] Tilted disk depth vs eval3d (n={int(mask.sum())}): MAE={mae_cm:.4f} cm, max={max_cm:.4f} cm")
    assert mae_cm < 0.05, f"Depth MAE too large: {mae_cm}"


def test_multi_gaussian_finite_diff_gradients():
    torch.manual_seed(42)
    W, H = 64, 64
    fx = fy = 64.0
    cx, cy = 31.5, 31.5
    K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], device="cuda")
    # Non-identity pose
    ang = -0.25
    view = torch.eye(4, device="cuda")
    view[:3, :3] = torch.tensor(
        [
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ],
        device="cuda",
    )
    view[:3, 3] = torch.tensor([0.1, -0.05, 0.2], device="cuda")
    view = view[None]

    # 5 overlapping semi-transparent tilted Gaussians at different depths
    M = 5
    means0 = torch.tensor(
        [
            [0.0, 0.0, 2.0],
            [0.08, -0.05, 2.25],
            [-0.1, 0.07, 2.5],
            [0.02, 0.03, 2.8],
            [-0.05, -0.04, 3.1],
        ],
        device="cuda",
    )
    quats0 = F.normalize(torch.randn(M, 4, device="cuda"), dim=-1)
    scales0 = torch.tensor(
        [
            [0.25, 0.18, 0.015],
            [0.20, 0.22, 0.025],
            [0.30, 0.15, 0.010],
            [0.22, 0.20, 0.030],
            [0.28, 0.24, 0.020],
        ],
        device="cuda",
    )
    opac0 = torch.tensor([0.35, 0.45, 0.40, 0.55, 0.65], device="cuda")
    colors0 = torch.rand(M, 1, 3, device="cuda")

    # Pick 64 pixels in the central overlap region
    ys = torch.arange(24, 40, 2, device="cuda")
    xs = torch.arange(24, 40, 2, device="cuda")
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pix_ids = (gy * W + gx).reshape(-1).to(torch.int64)
    targets = torch.full((len(pix_ids),), 2.35, device="cuda")
    frame = {"camera": {"w": W, "h": H}, "K": K, "view": view}

    def eval_loss(means, quats, scales, opac, with_rgb=False):
        q_n = F.normalize(quats, dim=-1)
        rgb, alpha, info = rasterization(
            means, q_n, scales, opac, colors0, view, K, W, H,
            sh_degree=0, packed=False, camera_model="pinhole", render_mode="RGB",
            rasterize_mode="classic", near_plane=0.1, far_plane=80.0,
        )
        d_pred, a_pred = gut_rade_depth.render_sparse_plane_depth(means, q_n, scales, opac, info, frame, pix_ids)
        loss = F.smooth_l1_loss(d_pred.log(), targets.log(), beta=0.1) + 0.05 * a_pred.mean()
        if with_rgb:
            loss = loss + rgb.square().mean()
        return loss

    for with_rgb in (False, True):
        means = means0.clone().requires_grad_(True)
        quats = quats0.clone().requires_grad_(True)
        scales = scales0.clone().requires_grad_(True)
        opac = opac0.clone().requires_grad_(True)

        loss = eval_loss(means, quats, scales, opac, with_rgb=with_rgb)
        loss.backward()
        an_grads = {
            "means": means.grad.detach().clone(),
            "quats": quats.grad.detach().clone(),
            "scales": scales.grad.detach().clone(),
            "opac": opac.grad.detach().clone(),
        }

        eps = 5e-4
        print(f"[3] Finite-diff gradcheck (with_rgb={with_rgb}):")
        for name, base in [("means", means0), ("quats", quats0), ("scales", scales0), ("opac", opac0)]:
            num_grad = torch.zeros_like(base)
            flat = base.reshape(-1)
            for k in range(flat.numel()):
                p_plus = base.clone()
                p_minus = base.clone()
                p_plus.reshape(-1)[k] += eps
                p_minus.reshape(-1)[k] -= eps
                args_p = [means0, quats0, scales0, opac0]
                args_m = [means0, quats0, scales0, opac0]
                idx = ["means", "quats", "scales", "opac"].index(name)
                args_p[idx] = p_plus
                args_m[idx] = p_minus
                with torch.no_grad():
                    lp = eval_loss(*args_p, with_rgb=with_rgb).item()
                    lm = eval_loss(*args_m, with_rgb=with_rgb).item()
                num_grad.reshape(-1)[k] = (lp - lm) / (2.0 * eps)
            an = an_grads[name]
            cos = F.cosine_similarity(an.reshape(1, -1), num_grad.reshape(1, -1)).item()
            rel = (an - num_grad).norm().item() / (num_grad.norm().item() + 1e-8)
            print(f"    {name:6s}: |an|={an.norm():.4f} |num|={num_grad.norm():.4f} cos={cos:.6f} rel_err={rel:.4e}")
            assert cos > 0.999 and rel < 2e-2, f"Gradcheck failed for {name}: cos={cos}, rel={rel}"


def benchmark_corridor_scale():
    W, H = 2048, 1536
    N = 1_900_000
    P = 9_000
    K = torch.tensor([[[1024.0, 0.0, 1023.5], [0.0, 1024.0, 767.5], [0.0, 0.0, 1.0]]], device="cuda")
    view = torch.eye(4, device="cuda")[None]
    # Place ~300k Gaussians in frustum (realistic for corridor view)
    means = (torch.randn(N, 3, device="cuda") * torch.tensor([8.0, 2.0, 15.0], device="cuda") + torch.tensor([0.0, 0.0, 5.0], device="cuda")).requires_grad_(True)
    quats = F.normalize(torch.randn(N, 4, device="cuda"), dim=-1).detach().requires_grad_(True)
    scales = torch.full((N, 3), 0.015, device="cuda", requires_grad=True)
    opac = torch.full((N,), 0.4, device="cuda", requires_grad=True)
    sh = torch.rand(N, 16, 3, device="cuda", requires_grad=True)
    pix_ids = torch.randint(0, W * H, (P,), device="cuda", dtype=torch.int64)
    targets = torch.full((P,), 5.0, device="cuda")
    frame = {"camera": {"w": W, "h": H}, "K": K, "view": view}

    def zero():
        for t in (means, quats, scales, opac, sh):
            if t.grad is not None:
                t.grad.zero_()

    # Warmup
    for _ in range(3):
        zero()
        r, a, info = rasterization(means, F.normalize(quats, dim=-1), scales, opac, sh, view, K, W, H,
                                   sh_degree=3, packed=False, camera_model="pinhole", render_mode="RGB+ED",
                                   rasterize_mode="classic", absgrad=True, near_plane=0.1, far_plane=80.0)
        (r[..., :3].mean() + 0.1 * r[0, ..., 3].reshape(-1)[pix_ids].mean()).backward()
        zero()
        r, a, info = rasterization(means, F.normalize(quats, dim=-1), scales, opac, sh, view, K, W, H,
                                   sh_degree=3, packed=False, camera_model="pinhole", render_mode="RGB",
                                   rasterize_mode="classic", absgrad=True, near_plane=0.1, far_plane=80.0)
        d, _ = gut_rade_depth.render_sparse_plane_depth(means, F.normalize(quats, dim=-1), scales, opac, info, frame, pix_ids)
        (r.mean() + 0.1 * d.mean()).backward()

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        zero()
        r, a, info = rasterization(means, F.normalize(quats, dim=-1), scales, opac, sh, view, K, W, H,
                                   sh_degree=3, packed=False, camera_model="pinhole", render_mode="RGB+ED",
                                   rasterize_mode="classic", absgrad=True, near_plane=0.1, far_plane=80.0)
        (r[..., :3].mean() + 0.1 * r[0, ..., 3].reshape(-1)[pix_ids].mean()).backward()
    torch.cuda.synchronize()
    t_base = (time.time() - t0) / 10 * 1000

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        zero()
        r, a, info = rasterization(means, F.normalize(quats, dim=-1), scales, opac, sh, view, K, W, H,
                                   sh_degree=3, packed=False, camera_model="pinhole", render_mode="RGB",
                                   rasterize_mode="classic", absgrad=True, near_plane=0.1, far_plane=80.0)
        d, _ = gut_rade_depth.render_sparse_plane_depth(means, F.normalize(quats, dim=-1), scales, opac, info, frame, pix_ids)
        (r.mean() + 0.1 * d.mean()).backward()
    torch.cuda.synchronize()
    t_rade = (time.time() - t0) / 10 * 1000
    vis = int((info["radii"][0] > 0).all(-1).sum())
    print(f"[4] Benchmark (N=1.9M, vis={vis}, 2048x1536, P=9000): RGB+ED={t_base:.2f} ms vs RGB+RaDe={t_rade:.2f} ms (delta={t_rade - t_base:+.2f} ms)")




def test_antialiased_alpha_and_grad_parity():
    torch.manual_seed(7)
    W, H = 64, 64
    fx = fy = 64.0
    cx, cy = 31.5, 31.5
    K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], device="cuda")
    ang = 0.3
    view = torch.eye(4, device="cuda")
    view[:3, :3] = torch.tensor(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        device="cuda",
    )
    view[:3, 3] = torch.tensor([0.1, -0.04, 0.25], device="cuda")
    view = view[None]

    means0 = torch.tensor(
        [
            [0.0, 0.0, 2.2],
            [0.02, -0.01, 2.45],
            [-0.02, 0.015, 2.7],
            [0.01, 0.02, 3.0],
            [-0.01, -0.015, 3.3],
        ],
        device="cuda",
    )
    quats0 = F.normalize(torch.randn(5, 4, device="cuda"), dim=-1)
    scales0 = torch.tensor(
        [
            [0.180, 0.140, 0.010],
            [0.160, 0.180, 0.012],
            [0.200, 0.120, 0.008],
            [0.220, 0.160, 0.015],
            [0.015, 0.012, 0.003],
        ],
        device="cuda",
    )
    opac0 = torch.tensor([0.70, 0.65, 0.80, 0.55, 0.75], device="cuda")
    colors0 = torch.rand(5, 1, 3, device="cuda")
    all_ids = torch.arange(W * H, device="cuda", dtype=torch.int64)
    frame = {"camera": {"w": W, "h": H}, "K": K, "view": view}

    _, alpha_aa, info_aa = rasterization(
        means0, quats0, scales0, opac0, colors0, view, K, W, H,
        sh_degree=0, packed=False, camera_model="pinhole", render_mode="RGB",
        rasterize_mode="antialiased", near_plane=0.1, far_plane=80.0,
    )
    rho = info_aa["opacities"][0] / opac0
    print(f"[5] Antialiased rho min={rho.min().item():.4f}, max={rho.max().item():.4f}")
    assert rho.min().item() < 0.7, "Expected sub-pixel Gaussian with rho < 0.7"
    _, a_rade = gut_rade_depth.render_sparse_plane_depth(means0, quats0, scales0, opac0, info_aa, frame, all_ids)
    a_rade = a_rade.reshape(H, W)
    alpha_diff = (a_rade - alpha_aa[0, :, :, 0]).abs().max().item()
    print(f"[5] Antialiased alpha max abs diff vs gsplat antialiased: {alpha_diff:.2e}")
    assert alpha_diff < 1e-5, f"Antialiased alpha mismatch: {alpha_diff}"

    # Exact autograd parity: alpha_rade backward vs gsplat antialiased alpha backward
    covered = torch.nonzero(alpha_aa[0, :, :, 0] > 0.15, as_tuple=False)
    pix_ids = (covered[:, 0] * W + covered[:, 1]).to(torch.int64)[:64]
    def run_alpha(use_rade):
        m = means0.clone().requires_grad_(True)
        q = quats0.clone().requires_grad_(True)
        s = scales0.clone().requires_grad_(True)
        o = opac0.clone().requires_grad_(True)
        qn = F.normalize(q, dim=-1)
        _, a, info = rasterization(
            m, qn, s, o, colors0, view, K, W, H,
            sh_degree=0, packed=False, camera_model="pinhole", render_mode="RGB",
            rasterize_mode="antialiased", near_plane=0.1, far_plane=80.0,
        )
        if use_rade:
            _, ap = gut_rade_depth.render_sparse_plane_depth(m, qn, s, o, info, frame, pix_ids)
            ap.mean().backward()
        else:
            a[0, ..., 0].reshape(-1)[pix_ids].mean().backward()
        return {"means": m.grad, "quats": q.grad, "scales": s.grad, "opac": o.grad}
    gr = run_alpha(True)
    gg = run_alpha(False)
    print(f"[5b] Antialiased alpha grad parity vs gsplat (n_pix={len(pix_ids)}):")
    for nm in ("means", "quats", "scales", "opac"):
        diff = (gr[nm] - gg[nm]).abs().max().item()
        print(f"    {nm:6s}: max_abs_diff={diff:.2e}")
        assert diff < 1e-5, f"Alpha grad mismatch for {nm}: {diff}"

    # Finite-diff gradcheck for combined depth + alpha + rgb loss under antialiased mode
    # Pick pixels strictly interior to all overlapping Gaussians (alpha > 0.45, avoiding 1/255 step cutoff).
    high_cov = torch.nonzero(alpha_aa[0, :, :, 0] > 0.45, as_tuple=False)
    pix_ids_fd = (high_cov[:, 0] * W + high_cov[:, 1]).to(torch.int64)[:32]
    print(f"[6] Testing {len(pix_ids_fd)} interior pixels (min alpha={alpha_aa[0, high_cov[:32,0], high_cov[:32,1], 0].min().item():.3f})")
    pix_ids = pix_ids_fd
    targets = torch.full((len(pix_ids),), 2.6, device="cuda")
    def eval_loss(means, quats, scales, opac):
        q_n = F.normalize(quats, dim=-1)
        rgb, _, info = rasterization(
            means, q_n, scales, opac, colors0, view, K, W, H,
            sh_degree=0, packed=False, camera_model="pinhole", render_mode="RGB",
            rasterize_mode="antialiased", near_plane=0.1, far_plane=80.0,
        )
        d_pred, a_pred = gut_rade_depth.render_sparse_plane_depth(means, q_n, scales, opac, info, frame, pix_ids)
        return F.smooth_l1_loss(d_pred.clamp_min(1e-4).log(), targets.log(), beta=0.1) + 0.05 * a_pred.mean() + 0.5 * rgb.square().mean()

    means = means0.clone().requires_grad_(True)
    quats = quats0.clone().requires_grad_(True)
    scales = scales0.clone().requires_grad_(True)
    opac = opac0.clone().requires_grad_(True)
    eval_loss(means, quats, scales, opac).backward()
    an_grads = {"means": means.grad.detach().clone(), "quats": quats.grad.detach().clone(),
                "scales": scales.grad.detach().clone(), "opac": opac.grad.detach().clone()}

    eps = 2e-4
    print("[6] Antialiased finite-diff gradcheck (depth+alpha+rgb):")
    for name, base in [("means", means0), ("quats", quats0), ("scales", scales0), ("opac", opac0)]:
        num_grad = torch.zeros_like(base)
        for k in range(base.numel()):
            p_plus = base.clone(); p_minus = base.clone()
            p_plus.reshape(-1)[k] += eps; p_minus.reshape(-1)[k] -= eps
            ap = [means0, quats0, scales0, opac0]; am = [means0, quats0, scales0, opac0]
            idx = ["means", "quats", "scales", "opac"].index(name)
            ap[idx] = p_plus; am[idx] = p_minus
            with torch.no_grad():
                lp = eval_loss(*ap).item(); lm = eval_loss(*am).item()
            num_grad.reshape(-1)[k] = (lp - lm) / (2.0 * eps)
        an = an_grads[name]
        cos = F.cosine_similarity(an.reshape(1, -1), num_grad.reshape(1, -1)).item()
        rel = (an - num_grad).norm().item() / (num_grad.norm().item() + 1e-8)
        print(f"    {name:6s}: |an|={an.norm():.4f} |num|={num_grad.norm():.4f} cos={cos:.6f} rel_err={rel:.4e}")
        assert cos > 0.999 and rel < 3e-2, f"Antialiased gradcheck failed for {name}: cos={cos}, rel={rel}"


if __name__ == "__main__":
    test_alpha_and_depth_parity()
    test_multi_gaussian_finite_diff_gradients()
    test_antialiased_alpha_and_grad_parity()
    benchmark_corridor_scale()
    print("ALL TESTS PASSED!")
