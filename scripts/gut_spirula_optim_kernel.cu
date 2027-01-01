#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float3 make_f3(float x, float y, float z) {
    float3 r; r.x = x; r.y = y; r.z = z; return r;
}
__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 mul3(float3 a, float s) {
    return make_f3(a.x * s, a.y * s, a.z * s);
}

// 1. Per-splat bias-corrected SelectiveAdam (FP32 state)
__global__ void inc_splat_step_kernel(const int64_t N, float* __restrict__ splat_step, const bool* __restrict__ valid) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && (valid == nullptr || valid[i])) splat_step[i] += 1.0f;
}

__global__ void selective_adam_bc_fp32_kernel(
    const int64_t N,
    const int64_t D,
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const float* __restrict__ splat_step,
    const bool* __restrict__ valid,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const bool use_bc
) {
    const int64_t p_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = N * D;
    if (p_idx >= total) return;
    const int64_t g_idx = p_idx / D;
    if (valid != nullptr && !valid[g_idx]) return;

    const float g = grad[p_idx];
    float m = b1 * exp_avg[p_idx] + (1.0f - b1) * g;
    float v = b2 * exp_avg_sq[p_idx] + (1.0f - b2) * g * g;
    exp_avg[p_idx] = m;
    exp_avg_sq[p_idx] = v;

    if (use_bc) {
        const float t = splat_step[g_idx];
        const float bc1 = 1.0f - powf(b1, t);
        const float bc2 = 1.0f - powf(b2, t);
        const float m_hat = m / fmaxf(bc1, 1e-12f);
        const float v_hat = v / fmaxf(bc2, 1e-12f);
        param[p_idx] -= lr * m_hat / (sqrtf(fmaxf(v_hat, 0.0f)) + eps);
    } else {
        param[p_idx] -= lr * m / (sqrtf(fmaxf(v, 0.0f)) + eps);
    }
}

// 2. Per-splat bias-corrected SelectiveAdam with per-splat scaled 8-bit states (for shN, D <= 64)
//    exp_avg_q: int8 [-127, 127] with per-splat absmax exp_avg_s
//    exp_avg_sq_q: uint8 [0, 255] in sqrt(v) space with per-splat max(sqrt(v)) exp_avg_sq_s
__global__ void selective_adam_bc_q8_kernel(
    const int64_t N,
    const int64_t D,
    float* __restrict__ param,
    const float* __restrict__ grad,
    int8_t* __restrict__ exp_avg_q,
    float* __restrict__ exp_avg_s,
    uint8_t* __restrict__ exp_avg_sq_q,
    float* __restrict__ exp_avg_sq_s,
    float* __restrict__ splat_step,
    const bool* __restrict__ valid,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const bool use_bc
) {
    const int64_t g_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= N) return;
    if (valid != nullptr && !valid[g_idx]) return;

    const float t = splat_step[g_idx] + 1.0f;
    const float bc1_inv = use_bc ? (1.0f / fmaxf(1.0f - powf(b1, t), 1e-12f)) : 1.0f;
    const float bc2_sqrt_inv = use_bc ? (1.0f / sqrtf(fmaxf(1.0f - powf(b2, t), 1e-12f))) : 1.0f;

    const float sm = exp_avg_s[g_idx] * (1.0f / 127.0f);
    const float sv = exp_avg_sq_s[g_idx] * (1.0f / 255.0f);
    const int64_t base = g_idx * D;

    float m_buf[64];
    float sv_buf[64];
    float max_abs_m = 0.0f;
    float max_sv = 0.0f;

    const float safe_eps = fmaxf(eps, 1e-8f);
    for (int d = 0; d < D; ++d) {
        const float g = grad[base + d];
        const float m_old = (float)exp_avg_q[base + d] * sm;
        // Cauchy-Schwarz lower bound: sqrt(v) >= |m| in expectation; prevents quantized sv_old=0 with m_old!=0
        const float sv_old = fmaxf((float)exp_avg_sq_q[base + d] * sv, fabsf(m_old));
        const float m = b1 * m_old + (1.0f - b1) * g;
        const float v = b2 * (sv_old * sv_old) + (1.0f - b2) * g * g;
        const float cur_sv = sqrtf(fmaxf(v, 0.0f));
        const float m_hat = m * bc1_inv;
        const float denom = fmaxf(cur_sv * bc2_sqrt_inv, fabsf(m_hat) * 0.1f) + safe_eps;
        const float delta = lr * m_hat / denom;
        if (isfinite(delta)) {
            param[base + d] -= delta;
        }
        m_buf[d] = m;
        sv_buf[d] = fmaxf(cur_sv, fabsf(m));
        max_abs_m = fmaxf(max_abs_m, fabsf(m));
        max_sv = fmaxf(max_sv, sv_buf[d]);
    }

    exp_avg_s[g_idx] = max_abs_m;
    exp_avg_sq_s[g_idx] = max_sv;
    const float inv_sm = max_abs_m > 0.0f ? (127.0f / max_abs_m) : 0.0f;
    const float inv_sv = max_sv > 0.0f ? (255.0f / max_sv) : 0.0f;

    for (int d = 0; d < D; ++d) {
        int qm = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, m_buf[d] * inv_sm)));
        int qv = __float2int_rn(fmaxf(0.0f, fminf(255.0f, sv_buf[d] * inv_sv)));
        if (qm != 0 && qv == 0) qv = 1;
        exp_avg_q[base + d] = (int8_t)qm;
        exp_avg_sq_q[base + d] = (uint8_t)qv;
    }
    splat_step[g_idx] = t;
}

// 3a. Spirula Projective Depth prepare kernel (runs on pre-update params & pure data grads)
//     Exact formulas from harry7557558/spirula-studio src/shaders/projective_depth.slang & docs/notes/projective-depth.md
__global__ void projective_depth_prepare_kernel(
    const int64_t N,
    const float* __restrict__ means,       // [N, 3]
    const float* __restrict__ scales,      // [N, 3] (log-scales)
    const float* __restrict__ quats,       // [N, 4] (w, x, y, z)
    const float* __restrict__ grad_means,  // [N, 3]
    const float* __restrict__ grad_scales, // [N, 3]
    const bool* __restrict__ visible,      // [N]
    float* __restrict__ anchors,           // [N, 3]
    float* __restrict__ has_anchor,        // [N] (0.0 or 1.0)
    float* __restrict__ pd_state,          // [N, 4] = (J_ema, m_t, v_t, step_t)
    float* __restrict__ out_change,        // [N]
    const float cam_x, const float cam_y, const float cam_z,
    const float lr_pd,
    const float angular_lr,
    const float max_step
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out_change[i] = 0.0f;
    if (!visible[i] || lr_pd <= 0.0f || angular_lr <= 0.0f) return;

    const float3 gx = make_f3(grad_means[3*i], grad_means[3*i+1], grad_means[3*i+2]);
    const float3 gs = make_f3(grad_scales[3*i], grad_scales[3*i+1], grad_scales[3*i+2]);
    const float gnorm2 = dot3(gx, gx) + dot3(gs, gs);
    if (!(gnorm2 > 0.0f) || !isfinite(gnorm2)) return;

    const float3 mean = make_f3(means[3*i], means[3*i+1], means[3*i+2]);
    const float3 cam = make_f3(cam_x, cam_y, cam_z);

    float3 anchor;
    if (has_anchor[i] < 0.5f) {
        anchor = cam;
        anchors[3*i] = cam.x;
        anchors[3*i+1] = cam.y;
        anchors[3*i+2] = cam.z;
        has_anchor[i] = 1.0f;
    } else {
        anchor = make_f3(anchors[3*i], anchors[3*i+1], anchors[3*i+2]);
    }

    const float3 view = sub3(mean, cam);
    const float dist = sqrtf(dot3(view, view));
    if (!(dist > 0.05f) || !isfinite(dist)) return;
    const float3 ray = mul3(view, 1.0f / dist);
    const float3 baseline = sub3(cam, anchor);
    if (!(dot3(baseline, baseline) > 1e-4f)) return;

    // Rotation matrix R from normalized quaternion (w, x, y, z); local_ray = R^T * ray
    float qw = quats[4*i], qx = quats[4*i+1], qy = quats[4*i+2], qz = quats[4*i+3];
    float qinv = rsqrtf(fmaxf(qw*qw + qx*qx + qy*qy + qz*qz, 1e-20f));
    qw *= qinv; qx *= qinv; qy *= qinv; qz *= qinv;
    // Columns of R (c0, c1, c2): R^T * ray = (dot(c0, ray), dot(c1, ray), dot(c2, ray))
    const float3 c0 = make_f3(1.0f - 2.0f*(qy*qy + qz*qz), 2.0f*(qx*qy + qw*qz), 2.0f*(qx*qz - qw*qy));
    const float3 c1 = make_f3(2.0f*(qx*qy - qw*qz), 1.0f - 2.0f*(qx*qx + qz*qz), 2.0f*(qy*qz + qw*qx));
    const float3 c2 = make_f3(2.0f*(qx*qz + qw*qy), 2.0f*(qy*qz - qw*qx), 1.0f - 2.0f*(qx*qx + qy*qy));
    const float3 lray = make_f3(dot3(c0, ray), dot3(c1, ray), dot3(c2, ray));

    const float vx = expf(2.0f * fmaxf(-12.0f, fminf(12.0f, scales[3*i])));
    const float vy = expf(2.0f * fmaxf(-12.0f, fminf(12.0f, scales[3*i+1])));
    const float vz = expf(2.0f * fmaxf(-12.0f, fminf(12.0f, scales[3*i+2])));
    const float footprint = 0.5f * (
        vx * (lray.y*lray.y + lray.z*lray.z) +
        vy * (lray.x*lray.x + lray.z*lray.z) +
        vz * (lray.x*lray.x + lray.y*lray.y)
    );
    const float rb = dot3(ray, baseline);
    const float3 transverse = sub3(baseline, mul3(ray, rb));
    const float trans2 = dot3(transverse, transverse);
    const float mag = rb / dist;
    const float info_obs = trans2 / fmaxf(footprint, 1e-30f) + 4.0f * mag * mag;

    float j_ema = pd_state[4*i];
    if (info_obs > 0.0f && isfinite(info_obs)) {
        j_ema = (j_ema > 0.0f) ? (0.9f * j_ema + 0.1f * info_obs) : info_obs;
        pd_state[4*i] = j_ema;
    }

    // Full chain-rule derivative (includes depth & geometry supervision)
    const float3 ma = sub3(mean, anchor);
    const float g_t = dot3(ma, gx) + gs.x + gs.y + gs.z;
    if (!isfinite(g_t) || g_t == 0.0f) return;

    // World-unit angular bound: ||P_c (c - a)|| = sqrt(trans2)
    const float angular_bound = sqrtf(fmaxf(trans2, 0.0f));

    float m_t = 0.9f * pd_state[4*i + 1] + 0.1f * g_t;
    float v_t = 0.999f * pd_state[4*i + 2] + 0.001f * g_t * g_t;
    float w_t = pd_state[4*i + 3] + 1.0f;
    pd_state[4*i + 1] = m_t;
    pd_state[4*i + 2] = v_t;
    pd_state[4*i + 3] = w_t;

    const float m_hat = m_t / fmaxf(1.0f - powf(0.9f, w_t), 1e-12f);
    const float v_hat = v_t / fmaxf(1.0f - powf(0.999f, w_t), 1e-12f);
    float change = -lr_pd * m_hat / ((sqrtf(fmaxf(v_hat, 0.0f)) + 1e-15f) * (1.0f + fmaxf(j_ema, 0.0f)));
    const float proj_step = angular_bound * change / angular_lr;
    change *= rsqrtf(1.0f + proj_step * proj_step);
    if (!isfinite(change) || change == 0.0f) return;
    change = fmaxf(-max_step, fminf(max_step, change));
    out_change[i] = change;
}

// 3b. Spirula Projective Depth retraction kernel (runs right AFTER Adam updates on means & scales)
__global__ void projective_depth_apply_kernel(
    const int64_t N,
    float* __restrict__ means,
    float* __restrict__ scales,
    const float* __restrict__ anchors,
    const float* __restrict__ change
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float c = change[i];
    if (c == 0.0f) return;
    const float frac = fabsf(c) < 0.01f
        ? c * (1.0f + c * (0.5f + c * (1.0f/6.0f + c * (1.0f/24.0f + c / 120.0f))))
        : expf(c) - 1.0f;
    means[3*i]     += frac * (means[3*i]     - anchors[3*i]);
    means[3*i + 1] += frac * (means[3*i + 1] - anchors[3*i + 1]);
    means[3*i + 2] += frac * (means[3*i + 2] - anchors[3*i + 2]);
    scales[3*i]     += c;
    scales[3*i + 1] += c;
    scales[3*i + 2] += c;
}

} // namespace

void selective_adam_bc_fp32(
    torch::Tensor param,
    torch::Tensor grad,
    torch::Tensor exp_avg,
    torch::Tensor exp_avg_sq,
    torch::Tensor splat_step,
    torch::Tensor valid,
    double lr, double b1, double b2, double eps, bool use_bc
) {
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.scalar_type() == torch::kFloat32);
    const int64_t N = valid.numel();
    if (N == 0) return;
    const int64_t D = param.numel() / N;
    const int64_t total = N * D;
    const int threads = 256;
    if (use_bc) {
        const int sblocks = (int)((N + threads - 1) / threads);
        inc_splat_step_kernel<<<sblocks, threads>>>(N, splat_step.data_ptr<float>(), valid.data_ptr<bool>());
    }
    const int blocks = (int)((total + threads - 1) / threads);
    selective_adam_bc_fp32_kernel<<<blocks, threads>>>(
        N, D,
        param.data_ptr<float>(),
        grad.contiguous().data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        splat_step.data_ptr<float>(),
        valid.data_ptr<bool>(),
        (float)lr, (float)b1, (float)b2, (float)eps, use_bc
    );
}

void selective_adam_bc_q8(
    torch::Tensor param,
    torch::Tensor grad,
    torch::Tensor exp_avg_q,
    torch::Tensor exp_avg_s,
    torch::Tensor exp_avg_sq_q,
    torch::Tensor exp_avg_sq_s,
    torch::Tensor splat_step,
    torch::Tensor valid,
    double lr, double b1, double b2, double eps, bool use_bc
) {
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.scalar_type() == torch::kFloat32);
    TORCH_CHECK(exp_avg_q.scalar_type() == torch::kInt8);
    TORCH_CHECK(exp_avg_sq_q.scalar_type() == torch::kUInt8);
    const int64_t N = valid.numel();
    if (N == 0) return;
    const int64_t D = param.numel() / N;
    TORCH_CHECK(D <= 64, "selective_adam_bc_q8 supports D <= 64, got ", D);
    const int threads = 256;
    const int blocks = (int)((N + threads - 1) / threads);
    selective_adam_bc_q8_kernel<<<blocks, threads>>>(
        N, D,
        param.data_ptr<float>(),
        grad.contiguous().data_ptr<float>(),
        exp_avg_q.data_ptr<int8_t>(),
        exp_avg_s.data_ptr<float>(),
        exp_avg_sq_q.data_ptr<uint8_t>(),
        exp_avg_sq_s.data_ptr<float>(),
        splat_step.data_ptr<float>(),
        valid.data_ptr<bool>(),
        (float)lr, (float)b1, (float)b2, (float)eps, use_bc
    );
}

torch::Tensor projective_depth_prepare(
    torch::Tensor means,
    torch::Tensor scales,
    torch::Tensor quats,
    torch::Tensor grad_means,
    torch::Tensor grad_scales,
    torch::Tensor visible,
    torch::Tensor anchors,
    torch::Tensor has_anchor,
    torch::Tensor pd_state,
    double cam_x, double cam_y, double cam_z,
    double lr_pd, double angular_lr, double max_step
) {
    const int64_t N = means.size(0);
    auto out_change = torch::zeros({N}, means.options());
    if (N == 0) return out_change;
    const int threads = 256;
    const int blocks = (int)((N + threads - 1) / threads);
    projective_depth_prepare_kernel<<<blocks, threads>>>(
        N,
        means.contiguous().data_ptr<float>(),
        scales.contiguous().data_ptr<float>(),
        quats.contiguous().data_ptr<float>(),
        grad_means.contiguous().data_ptr<float>(),
        grad_scales.contiguous().data_ptr<float>(),
        visible.contiguous().data_ptr<bool>(),
        anchors.data_ptr<float>(),
        has_anchor.data_ptr<float>(),
        pd_state.data_ptr<float>(),
        out_change.data_ptr<float>(),
        (float)cam_x, (float)cam_y, (float)cam_z,
        (float)lr_pd, (float)angular_lr, (float)max_step
    );
    return out_change;
}

void projective_depth_apply(
    torch::Tensor means,
    torch::Tensor scales,
    torch::Tensor anchors,
    torch::Tensor change
) {
    const int64_t N = means.size(0);
    if (N == 0) return;
    const int threads = 256;
    const int blocks = (int)((N + threads - 1) / threads);
    projective_depth_apply_kernel<<<blocks, threads>>>(
        N,
        means.data_ptr<float>(),
        scales.data_ptr<float>(),
        anchors.contiguous().data_ptr<float>(),
        change.contiguous().data_ptr<float>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("selective_adam_bc_fp32", &selective_adam_bc_fp32);
    m.def("selective_adam_bc_q8", &selective_adam_bc_q8);
    m.def("projective_depth_prepare", &projective_depth_prepare);
    m.def("projective_depth_apply", &projective_depth_apply);
}
