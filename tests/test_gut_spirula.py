import math, time
import torch
import torch.nn.functional as F
from gut_spirula_optim import SelectiveAdamBC, ProjectiveDepthStepper
from gut_spirula_losses import ssim_blur_tolerant, dense_log_pearson_depth_loss, lidar_hole_alpha_loss

torch.manual_seed(0)
dev = "cuda"

# 1. SelectiveAdamBC FP32 vs exact PyTorch reference per-splat Adam
N, D = 1024, 3
p_ref = torch.randn(N, D, device=dev)
p_test = p_ref.clone().requires_grad_(True)
opt = SelectiveAdamBC([dict(params=[p_test], lr=1e-2)], betas=(0.9, 0.999), eps=1e-15, quantize_8bit=False)
m_ref = torch.zeros_like(p_ref)
v_ref = torch.zeros_like(p_ref)
t_ref = torch.zeros(N, device=dev)
for step in range(30):
    vis = torch.rand(N, device=dev) > 0.6
    g = torch.randn(N, D, device=dev) * 0.05
    p_test.grad = g.clone()
    opt.step(vis)
    # exact ref
    idx = vis
    t_ref[idx] += 1.0
    m_ref[idx] = 0.9 * m_ref[idx] + 0.1 * g[idx]
    v_ref[idx] = 0.999 * v_ref[idx] + 0.001 * g[idx] * g[idx]
    mh = m_ref[idx] / (1.0 - 0.9 ** t_ref[idx, None])
    vh = v_ref[idx] / (1.0 - 0.999 ** t_ref[idx, None])
    p_ref[idx] -= 1e-2 * mh / (vh.sqrt() + 1e-15)
max_diff_fp32 = (p_test.detach() - p_ref).abs().max().item()
print(f"[1] SelectiveAdamBC FP32 vs exact ref max_diff = {max_diff_fp32:.2e}")
assert max_diff_fp32 < 1e-5, max_diff_fp32

# 2. SelectiveAdamBC Q8 (shN [N, 15, 3]) vs FP32 over 100 steps
N_sh = 4096
p_f32 = torch.randn(N_sh, 15, 3, device=dev, requires_grad=True)
p_q8 = p_f32.detach().clone().requires_grad_(True)
opt_f32 = SelectiveAdamBC([dict(params=[p_f32], lr=1.25e-4)], quantize_8bit=False)
opt_q8 = SelectiveAdamBC([dict(params=[p_q8], lr=1.25e-4)], quantize_8bit=True)
for step in range(100):
    vis = torch.rand(N_sh, device=dev) > 0.7
    g = torch.randn(N_sh, 15, 3, device=dev) * (10.0 ** torch.empty(N_sh, 1, 1, device=dev).uniform_(-5, -2))
    p_f32.grad = g.clone()
    p_q8.grad = g.clone()
    opt_f32.step(vis)
    opt_q8.step(vis)
rel_err = (p_q8.detach() - p_f32.detach()).abs().mean().item() / (p_f32.detach().abs().mean().item() + 1e-12)
max_err = (p_q8.detach() - p_f32.detach()).abs().max().item()
print(f"[2] SelectiveAdamBC Q8 vs FP32 (100 steps, 3-decade grad range): mean_rel_err={rel_err:.3e}, max_abs={max_err:.3e}")
assert rel_err < 1e-3 and torch.isfinite(p_q8).all()

# Test dtype preservation after simulated gsplat duplicate (cat with fp32 zeros)
st_q8 = opt_q8.state[p_q8]
st_q8["exp_avg_q"] = torch.cat([st_q8["exp_avg_q"], torch.zeros((10, 15, 3), device=dev)])
assert st_q8["exp_avg_q"].dtype == torch.float32
opt_q8.ensure_state_dtypes()
assert opt_q8.state[p_q8]["exp_avg_q"].dtype == torch.int8
print("[2b] ensure_state_dtypes after fp32 upcast: OK")

# 3. ProjectiveDepthStepper accuracy & safety
N_pd = 2048
means = torch.randn(N_pd, 3, device=dev) * 2.0 + torch.tensor([0.0, 0.0, 5.0], device=dev)
scales = torch.full((N_pd, 3), -3.5, device=dev)
quats = F.normalize(torch.randn(N_pd, 4, device=dev), dim=-1)
params = torch.nn.ParameterDict(dict(
    means=torch.nn.Parameter(means),
    scales=torch.nn.Parameter(scales),
    quats=torch.nn.Parameter(quats),
))
optim = {k: SelectiveAdamBC([dict(params=[v], lr=1e-3)]) for k, v in params.items()}
state = {}
stepper = ProjectiveDepthStepper(0.01, 0.0001)
for step in range(5):
    cam = [float(step) * 0.5, 0.0, 0.0]
    params["means"].grad = torch.randn_like(params["means"]) * 0.01
    params["scales"].grad = torch.randn_like(params["scales"]) * 0.01
    vis = torch.ones(N_pd, dtype=torch.bool, device=dev)
    chg = stepper.prepare(params, optim, state, vis, cam, step, 1000)
    for o in optim.values():
        o.step(vis); o.zero_grad(set_to_none=True)
    stepper.apply(params, state, chg)
assert torch.isfinite(params["means"]).all() and torch.isfinite(params["scales"]).all()
print(f"[3] ProjectiveDepthStepper 5 steps: finite OK, |chg| p50={chg.abs().median().item():.5f}, max={chg.abs().max().item():.5f}")

# 4. Blur-tolerant SSIM correctness & speed benchmark at 2048x1536
gt = torch.rand(1, 3, 1536, 2048, device=dev)
# Sharp render matching sharp GT -> ssim_bt near 1
sharp = gt.clone().requires_grad_(True)
val_same = ssim_blur_tolerant(sharp, gt)
val_same.backward()
assert torch.isfinite(sharp.grad).all()
# Blurred GT: sharp render should beat blurred render vs plain SSIM!
kh = torch.exp(-0.5 * (torch.arange(-5, 6, device=dev) / 1.5) ** 2); kh = (kh / kh.sum()).view(1,1,1,-1).repeat(3,1,1,1)
kv = kh.transpose(-1, -2).contiguous()
gt_blur = F.conv2d(F.pad(gt, (5,5,0,0), mode="replicate"), kh, groups=3)
gt_blur = F.conv2d(F.pad(gt_blur, (0,0,5,5), mode="replicate"), kv, groups=3)
from fused_ssim import fused_ssim
s_plain = fused_ssim(gt, gt_blur, padding="valid").item()
s_bt = ssim_blur_tolerant(gt, gt_blur).item()
print(f"[4] Blur-tolerant SSIM on sharp_render vs blurred_photo: plain={s_plain:.4f}, blur_tolerant={s_bt:.4f} (should be near 1.0!)")
assert s_bt > 0.98 and s_bt > s_plain + 0.1

# Benchmark speed at 2048x1536
x = torch.rand(1, 3, 1536, 2048, device=dev, requires_grad=True)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    x.grad = None
    l = 1.0 - ssim_blur_tolerant(x, gt)
    l.backward()
torch.cuda.synchronize()
ms_bt = (time.time() - t0) * 100.0
t0 = time.time()
for _ in range(10):
    x.grad = None
    l = 1.0 - fused_ssim(x, gt, padding="valid")
    l.backward()
torch.cuda.synchronize()
ms_plain = (time.time() - t0) * 100.0
print(f"[4b] 2048x1536 fwd+bwd speed: fused_ssim={ms_plain:.2f} ms, ssim_blur_tolerant={ms_bt:.2f} ms (+{ms_bt-ms_plain:.2f} ms)")

# 5. Dense log-Pearson & hole-alpha loss
rd = (torch.rand(1536, 2048, device=dev) * 10.0 + 0.5).requires_grad_(True)
gt_d = (rd.detach()[::2, ::2] * 1.15).to(torch.float16)  # scale-shifted exact match -> Pearson loss near 0!
gt_v = torch.ones_like(gt_d, dtype=torch.bool)
pl, cnt = dense_log_pearson_depth_loss(rd, gt_d, gt_v)
pl.backward()
assert pl.item() < 0.01 and torch.isfinite(rd.grad).all()
ra = torch.rand(1536, 2048, device=dev, requires_grad=True)
hl = lidar_hole_alpha_loss(ra, gt_v, thresh=0.9)
hl.backward()
assert torch.isfinite(hl) and torch.isfinite(ra.grad).all()
print(f"[5] Dense log-Pearson (scale-shifted match)={pl.item():.5f} (n={cnt}), hole_alpha={hl.item():.5f}: ALL PASSED!")
