#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ void quat_to_rot_proj(
    float w, float x, float y, float z,
    float nx, float ny, float nz,
    float& p0, float& p1, float& p2)
{
    const float r00 = 1.0f - 2.0f * (y * y + z * z);
    const float r01 = 2.0f * (x * y - w * z);
    const float r02 = 2.0f * (x * z + w * y);
    const float r10 = 2.0f * (x * y + w * z);
    const float r11 = 1.0f - 2.0f * (x * x + z * z);
    const float r12 = 2.0f * (y * z - w * x);
    const float r20 = 2.0f * (x * z - w * y);
    const float r21 = 2.0f * (y * z + w * x);
    const float r22 = 1.0f - 2.0f * (x * x + y * y);
    p0 = r00 * nx + r10 * ny + r20 * nz;
    p1 = r01 * nx + r11 * ny + r21 * nz;
    p2 = r02 * nx + r12 * ny + r22 * nz;
}

__device__ __forceinline__ void quat_normalize(
    float w0, float x0, float y0, float z0,
    float& w, float& x, float& y, float& z, float& norm_raw, float& denom)
{
    const float n2 = w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0;
    norm_raw = sqrtf(n2);
    denom = fmaxf(norm_raw, 1e-12f);
    const float inv = 1.0f / denom;
    w = w0 * inv;
    x = x0 * inv;
    y = y0 * inv;
    z = z0 * inv;
}

__device__ __forceinline__ void block_reduce_add4_int(int v0, int v1, int v2, int v3, int* out)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, off);
        v1 += __shfl_down_sync(0xffffffffu, v1, off);
        v2 += __shfl_down_sync(0xffffffffu, v2, off);
        v3 += __shfl_down_sync(0xffffffffu, v3, off);
    }
    __shared__ int smem[8][4];
    if (lane == 0) {
        smem[wid][0] = v0;
        smem[wid][1] = v1;
        smem[wid][2] = v2;
        smem[wid][3] = v3;
    }
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        int s0 = (lane < nwarps) ? smem[lane][0] : 0;
        int s1 = (lane < nwarps) ? smem[lane][1] : 0;
        int s2 = (lane < nwarps) ? smem[lane][2] : 0;
        int s3 = (lane < nwarps) ? smem[lane][3] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, off);
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
            s2 += __shfl_down_sync(0xffffffffu, s2, off);
            s3 += __shfl_down_sync(0xffffffffu, s3, off);
        }
        if (lane == 0) {
            if (s0) atomicAdd(out + 0, s0);
            if (s1) atomicAdd(out + 1, s1);
            if (s2) atomicAdd(out + 2, s2);
            if (s3) atomicAdd(out + 3, s3);
        }
    }
}

__device__ __forceinline__ void block_reduce_add4_float(float v0, float v1, float v2, float v3, float* out)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, off);
        v1 += __shfl_down_sync(0xffffffffu, v1, off);
        v2 += __shfl_down_sync(0xffffffffu, v2, off);
        v3 += __shfl_down_sync(0xffffffffu, v3, off);
    }
    __shared__ float smem[8][4];
    if (lane == 0) {
        smem[wid][0] = v0;
        smem[wid][1] = v1;
        smem[wid][2] = v2;
        smem[wid][3] = v3;
    }
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        float s0 = (lane < nwarps) ? smem[lane][0] : 0.0f;
        float s1 = (lane < nwarps) ? smem[lane][1] : 0.0f;
        float s2 = (lane < nwarps) ? smem[lane][2] : 0.0f;
        float s3 = (lane < nwarps) ? smem[lane][3] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, off);
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
            s2 += __shfl_down_sync(0xffffffffu, s2, off);
            s3 += __shfl_down_sync(0xffffffffu, s3, off);
        }
        if (lane == 0) {
            if (s0 != 0.0f) atomicAdd(out + 0, s0);
            if (s1 != 0.0f) atomicAdd(out + 1, s1);
            if (s2 != 0.0f) atomicAdd(out + 2, s2);
            if (s3 != 0.0f) atomicAdd(out + 3, s3);
        }
    }
}

__global__ void geo_regs_count_kernel(
    int64_t N,
    const float* __restrict__ means,
    const float* __restrict__ log_scales,
    const float* __restrict__ quats,
    const bool* __restrict__ visible,
    const bool* __restrict__ found,
    bool has_reach,
    const float* __restrict__ n_far,
    const float* __restrict__ c_far,
    const bool* __restrict__ matched,
    float reach_k,
    bool exempt_floor_behind,
    uint8_t* __restrict__ plane_flags,
    int* __restrict__ counts)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int c_vis = 0, c_found = 0, c_mask = 0, c_added = 0;
    if (i < N && visible[i]) {
        c_vis = 1;
        uint8_t pf = 0;
        if (found[i]) {
            pf = 1;
            c_found = 1;
            c_mask = 1;
        } else if (has_reach && matched[i] && (!exempt_floor_behind || n_far[3 * i + 1] <= 0.85f)) {
            const float mx = means[3 * i + 0], my = means[3 * i + 1], mz = means[3 * i + 2];
            const float nx = n_far[3 * i + 0], ny = n_far[3 * i + 1], nz = n_far[3 * i + 2];
            const float cx = c_far[3 * i + 0], cy = c_far[3 * i + 1], cz = c_far[3 * i + 2];
            const float d = (mx - cx) * nx + (my - cy) * ny + (mz - cz) * nz;
            float qw, qx, qy, qz, nraw, denom;
            quat_normalize(quats[4 * i + 0], quats[4 * i + 1], quats[4 * i + 2], quats[4 * i + 3],
                           qw, qx, qy, qz, nraw, denom);
            float p0, p1, p2;
            quat_to_rot_proj(qw, qx, qy, qz, nx, ny, nz, p0, p1, p2);
            const float e0 = expf(2.0f * log_scales[3 * i + 0]);
            const float e1 = expf(2.0f * log_scales[3 * i + 1]);
            const float e2 = expf(2.0f * log_scales[3 * i + 2]);
            const float var = p0 * p0 * e0 + p1 * p1 * e1 + p2 * p2 * e2;
            const float sigma = sqrtf(fmaxf(var, 1e-16f));
            if (fabsf(d) <= reach_k * sigma) {
                pf = 2;
                c_mask = 1;
                c_added = 1;
            }
        }
        plane_flags[i] = pf;
    }
    block_reduce_add4_int(c_vis, c_found, c_mask, c_added, counts);
}

__global__ void geo_regs_grad_kernel(
    int64_t N,
    const float* __restrict__ means,
    const float* __restrict__ log_scales,
    const float* __restrict__ quats,
    const bool* __restrict__ visible,
    const float* __restrict__ n_near,
    const float* __restrict__ c_near,
    const float* __restrict__ n_far,
    const float* __restrict__ c_far,
    const uint8_t* __restrict__ plane_flags,
    const int* __restrict__ counts,
    float* __restrict__ grad_means,
    float* __restrict__ grad_scales,
    float* __restrict__ grad_quats,
    float w_ratio, float log_ratio,
    float w_thick, float thick_max,
    float w_behind, float behind_max,
    float w_front, float front_max,
    float reach_k,
    bool exempt_floor_behind,
    bool record_losses,
    float* __restrict__ loss_sums)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float lr = 0.0f, lt = 0.0f, lb = 0.0f, lf = 0.0f;
    if (i < N && visible[i]) {
        const float inv_vis   = 1.0f / (float)(counts[0] > 1 ? counts[0] : 1);
        const float inv_found = 1.0f / (float)(counts[1] > 1 ? counts[1] : 1);
        const float inv_mask  = 1.0f / (float)(counts[2] > 1 ? counts[2] : 1);

        const float s0 = log_scales[3 * i + 0];
        const float s1 = log_scales[3 * i + 1];
        const float s2 = log_scales[3 * i + 2];
        float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f;
        float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f;
        float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gq3 = 0.0f;
        bool wrote_m = false, wrote_s = false, wrote_q = false;

        // 1. ratio_penalty: relu(s_max1 - s_max2 - log(ratio))^2
        if (w_ratio > 0.0f) {
            int i0, i1;
            float v0, v1;
            if (s0 >= s1) {
                if (s1 >= s2) { i0 = 0; v0 = s0; i1 = 1; v1 = s1; }
                else if (s0 >= s2) { i0 = 0; v0 = s0; i1 = 2; v1 = s2; }
                else { i0 = 2; v0 = s2; i1 = 0; v1 = s0; }
            } else {
                if (s0 >= s2) { i0 = 1; v0 = s1; i1 = 0; v1 = s0; }
                else if (s1 >= s2) { i0 = 1; v0 = s1; i1 = 2; v1 = s2; }
                else { i0 = 2; v0 = s2; i1 = 1; v1 = s1; }
            }
            const float u = v0 - v1 - log_ratio;
            if (u > 0.0f) {
                lr = u * u;
                const float g = 2.0f * u * w_ratio * inv_vis;
                if (i0 == 0) gs0 += g; else if (i0 == 1) gs1 += g; else gs2 += g;
                if (i1 == 0) gs0 -= g; else if (i1 == 1) gs1 -= g; else gs2 -= g;
                wrote_s = true;
            }
        }

        // 2. Plane-dependent terms
        const uint8_t pf = plane_flags[i];
        if (pf > 0) {
            const float* pn_ptr = (pf == 2) ? (n_far + 3 * i) : (n_near + 3 * i);
            const float* pc_ptr = (pf == 2) ? (c_far + 3 * i) : (c_near + 3 * i);
            const float nx = pn_ptr[0], ny = pn_ptr[1], nz = pn_ptr[2];
            const float cx = pc_ptr[0], cy = pc_ptr[1], cz = pc_ptr[2];
            const float mx = means[3 * i + 0], my = means[3 * i + 1], mz = means[3 * i + 2];

            float qw, qx, qy, qz, nraw, denom;
            quat_normalize(quats[4 * i + 0], quats[4 * i + 1], quats[4 * i + 2], quats[4 * i + 3],
                           qw, qx, qy, qz, nraw, denom);
            float p0, p1, p2;
            quat_to_rot_proj(qw, qx, qy, qz, nx, ny, nz, p0, p1, p2);
            const float e0 = expf(2.0f * s0);
            const float e1 = expf(2.0f * s1);
            const float e2 = expf(2.0f * s2);
            const float var = p0 * p0 * e0 + p1 * p1 * e1 + p2 * p2 * e2;
            const float sigma = sqrtf(fmaxf(var, 1e-16f));

            // signed distance along selected plane normal
            const float d_plane_s = (mx - cx) * nx + (my - cy) * ny + (mz - cz) * nz;

            // 2a. normal_thickness_penalty (keep 100% active on physical floor slab |d|<=4cm; exempt under-floor d<-4cm)
            if (w_thick > 0.0f && !(exempt_floor_behind && ny > 0.85f && d_plane_s < -0.04f)) {
                const float u = logf(sigma / thick_max);
                if (u > 0.0f) {
                    lt = u * u;
                    if (var > 1e-16f) {
                        const float c = (u / var) * w_thick * inv_mask;
                        gs0 += 2.0f * c * p0 * p0 * e0;
                        gs1 += 2.0f * c * p1 * p1 * e1;
                        gs2 += 2.0f * c * p2 * p2 * e2;
                        wrote_s = true;

                        const float dp0 = 2.0f * c * p0 * e0;
                        const float dp1 = 2.0f * c * p1 * e1;
                        const float dp2 = 2.0f * c * p2 * e2;
                        // dR_{ab} = n_a * dp_b
                        const float dR00 = nx * dp0, dR01 = nx * dp1, dR02 = nx * dp2;
                        const float dR10 = ny * dp0, dR11 = ny * dp1, dR12 = ny * dp2;
                        const float dR20 = nz * dp0, dR21 = nz * dp1, dR22 = nz * dp2;
                        const float dw = 2.0f * (-qz * dR01 + qy * dR02 + qz * dR10 - qx * dR12 - qy * dR20 + qx * dR21);
                        const float dx = 2.0f * (qy * dR01 + qz * dR02 + qy * dR10 - 2.0f * qx * dR11 - qw * dR12 + qz * dR20 + qw * dR21 - 2.0f * qx * dR22);
                        const float dy = 2.0f * (-2.0f * qy * dR00 + qx * dR01 + qw * dR02 + qx * dR10 + qz * dR12 - qw * dR20 + qz * dR21 - 2.0f * qy * dR22);
                        const float dz = 2.0f * (-2.0f * qz * dR00 - qw * dR01 + qx * dR02 + qw * dR10 - 2.0f * qz * dR11 + qy * dR12 + qx * dR20 + qy * dR21);
                        const float inv_d = 1.0f / denom;
                        if (nraw >= 1e-12f) {
                            const float dot = dw * qw + dx * qx + dy * qy + dz * qz;
                            gq0 = (dw - dot * qw) * inv_d;
                            gq1 = (dx - dot * qx) * inv_d;
                            gq2 = (dy - dot * qy) * inv_d;
                            gq3 = (dz - dot * qz) * inv_d;
                        } else {
                            gq0 = dw * inv_d;
                            gq1 = dx * inv_d;
                            gq2 = dy * inv_d;
                            gq3 = dz * inv_d;
                        }
                        wrote_q = true;
                    }
                }
            }

            const float d = d_plane_s;

            // 2b. behind_penalty (uses mask = found | added; surgical ny<=0.85 guard keeps front & slab thick 100% active)
            if (w_behind > 0.0f && (!exempt_floor_behind || ny <= 0.85f) && d < -behind_max && (-d <= reach_k * sigma)) {
                const float v = (-d - behind_max) * 100.0f;
                lb = v * v;
                const float g = -200.0f * v * w_behind * inv_mask;
                gm0 += g * nx;
                gm1 += g * ny;
                gm2 += g * nz;
                wrote_m = true;
            }

            // 2c. front_penalty (uses found ONLY -> pf == 1)
            if (w_front > 0.0f && pf == 1 && d > front_max) {
                const float v = (d - front_max) * 100.0f;
                lf = v * v;
                const float g = 200.0f * v * w_front * inv_found;
                gm0 += g * nx;
                gm1 += g * ny;
                gm2 += g * nz;
                wrote_m = true;
            }
        }

        if (wrote_m) {
            grad_means[3 * i + 0] += gm0;
            grad_means[3 * i + 1] += gm1;
            grad_means[3 * i + 2] += gm2;
        }
        if (wrote_s) {
            grad_scales[3 * i + 0] += gs0;
            grad_scales[3 * i + 1] += gs1;
            grad_scales[3 * i + 2] += gs2;
        }
        if (wrote_q) {
            grad_quats[4 * i + 0] += gq0;
            grad_quats[4 * i + 1] += gq1;
            grad_quats[4 * i + 2] += gq2;
            grad_quats[4 * i + 3] += gq3;
        }
    }
    if (record_losses) {
        block_reduce_add4_float(lr, lt, lb, lf, loss_sums);
    }
}

} // namespace

std::vector<torch::Tensor> fused_geo_regs_apply(
    torch::Tensor means,
    torch::Tensor log_scales,
    torch::Tensor quats,
    torch::Tensor visible,
    torch::Tensor n_near,
    torch::Tensor found,
    torch::Tensor c_near,
    bool has_reach,
    torch::Tensor n_far,
    torch::Tensor c_far,
    torch::Tensor matched,
    torch::Tensor grad_means,
    torch::Tensor grad_scales,
    torch::Tensor grad_quats,
    torch::Tensor plane_flags,
    double w_ratio, double log_ratio,
    double w_thick, double thick_max,
    double w_behind, double behind_max,
    double w_front, double front_max,
    double reach_k,
    bool record_losses,
    bool exempt_floor_behind = false)
{
    const int64_t N = means.size(0);
    auto opts_i = means.options().dtype(torch::kInt32);
    auto opts_f = means.options().dtype(torch::kFloat32);
    auto counts = torch::zeros({4}, opts_i);
    auto loss_sums = torch::zeros({4}, opts_f);
    if (N == 0) return {loss_sums, counts};

    const int threads = 256;
    const int blocks = (int)((N + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    geo_regs_count_kernel<<<blocks, threads, 0, stream>>>(
        N,
        means.data_ptr<float>(),
        log_scales.data_ptr<float>(),
        quats.data_ptr<float>(),
        visible.data_ptr<bool>(),
        found.data_ptr<bool>(),
        has_reach,
        has_reach ? n_far.data_ptr<float>() : nullptr,
        has_reach ? c_far.data_ptr<float>() : nullptr,
        has_reach ? matched.data_ptr<bool>() : nullptr,
        (float)reach_k,
        exempt_floor_behind,
        plane_flags.data_ptr<uint8_t>(),
        counts.data_ptr<int>());

    geo_regs_grad_kernel<<<blocks, threads, 0, stream>>>(
        N,
        means.data_ptr<float>(),
        log_scales.data_ptr<float>(),
        quats.data_ptr<float>(),
        visible.data_ptr<bool>(),
        n_near.data_ptr<float>(),
        c_near.data_ptr<float>(),
        has_reach ? n_far.data_ptr<float>() : nullptr,
        has_reach ? c_far.data_ptr<float>() : nullptr,
        plane_flags.data_ptr<uint8_t>(),
        counts.data_ptr<int>(),
        grad_means.data_ptr<float>(),
        grad_scales.data_ptr<float>(),
        grad_quats.data_ptr<float>(),
        (float)w_ratio, (float)log_ratio,
        (float)w_thick, (float)thick_max,
        (float)w_behind, (float)behind_max,
        (float)w_front, (float)front_max,
        (float)reach_k,
        exempt_floor_behind,
        record_losses,
        loss_sums.data_ptr<float>());

    return {loss_sums, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_geo_regs_apply", &fused_geo_regs_apply, "Fused visible-only geometric regularizers (exact IEEE)", py::arg("means"), py::arg("log_scales"), py::arg("quats"), py::arg("visible"), py::arg("n_near"), py::arg("found"), py::arg("c_near"), py::arg("has_reach"), py::arg("n_far"), py::arg("c_far"), py::arg("matched"), py::arg("grad_means"), py::arg("grad_scales"), py::arg("grad_quats"), py::arg("plane_flags"), py::arg("w_ratio"), py::arg("log_ratio"), py::arg("w_thick"), py::arg("thick_max"), py::arg("w_behind"), py::arg("behind_max"), py::arg("w_front"), py::arg("front_max"), py::arg("reach_k"), py::arg("record_losses"), py::arg("exempt_floor_behind") = false);
}
