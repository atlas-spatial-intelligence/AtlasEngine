#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr float kAlphaThreshold         = 1.0f / 255.0f;
constexpr float kMaxAlpha               = 0.99f;
constexpr float kTransmittanceThreshold = 1e-4f;
constexpr float kMinOneMinusAlpha       = 1e-6f;
constexpr float kMinAlphaNorm           = 1e-6f;
constexpr float kMinScale               = 1e-6f;
constexpr float kPrecisionEps           = 1e-7f;

struct f3 {
    float x, y, z;
};

__device__ __forceinline__ f3 make_f3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ f3 operator+(f3 a, f3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ f3 operator-(f3 a, f3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ f3 operator*(float s, f3 a) { return {s * a.x, s * a.y, s * a.z}; }
__device__ __forceinline__ f3 operator*(f3 a, float s) { return {s * a.x, s * a.y, s * a.z}; }
__device__ __forceinline__ float dot3(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Row-major 3x3 matrix * vec3
__device__ __forceinline__ f3 mat3_mul_v(const float* M, f3 v) {
    return {
        M[0] * v.x + M[1] * v.y + M[2] * v.z,
        M[3] * v.x + M[4] * v.y + M[5] * v.z,
        M[6] * v.x + M[7] * v.y + M[8] * v.z,
    };
}

// Transpose of row-major 3x3 matrix * vec3
__device__ __forceinline__ f3 mat3T_mul_v(const float* M, f3 v) {
    return {
        M[0] * v.x + M[3] * v.y + M[6] * v.z,
        M[1] * v.x + M[4] * v.y + M[7] * v.z,
        M[2] * v.x + M[5] * v.y + M[8] * v.z,
    };
}

// Compute columns c0, c1, c2 of R_g = quat_to_rotmat(w, x, y, z) (matching gsplat Utils.cuh)
__device__ __forceinline__ void quat_to_cols(float w, float x, float y, float z, f3& g0, f3& g1, f3& g2) {
    const float x2 = x * x, y2 = y * y, z2 = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    g0 = {1.0f - 2.0f * (y2 + z2), 2.0f * (xy + wz), 2.0f * (xz - wy)};
    g1 = {2.0f * (xy - wz), 1.0f - 2.0f * (x2 + z2), 2.0f * (yz + wx)};
    g2 = {2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (x2 + y2)};
}

__global__ void compute_tangent_planes_fwd_kernel(
    const int64_t N,
    const float* __restrict__ means,       // [N, 3]
    const float* __restrict__ quats,       // [N, 4] (w,x,y,z)
    const float* __restrict__ scales,      // [N, 3]
    const int32_t* __restrict__ radii,     // [N, 2]
    const float* __restrict__ view,        // [4, 4] row-major
    float* __restrict__ planes,            // [N, 3]
    float* __restrict__ inv_z_bounds       // [N, 2]
) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= N) return;
    if (radii[g * 2 + 0] <= 0 || radii[g * 2 + 1] <= 0) {
        planes[g * 3 + 0] = 0.0f;
        planes[g * 3 + 1] = 0.0f;
        planes[g * 3 + 2] = 0.0f;
        inv_z_bounds[g * 2 + 0] = 0.0f;
        inv_z_bounds[g * 2 + 1] = 0.0f;
        return;
    }

    const float Rw[9] = {
        view[0], view[1], view[2],
        view[4], view[5], view[6],
        view[8], view[9], view[10]
    };
    const f3 tw = {view[3], view[7], view[11]};
    const f3 m  = {means[g * 3 + 0], means[g * 3 + 1], means[g * 3 + 2]};
    const f3 t  = mat3_mul_v(Rw, m) + tw;
    const float tz = fmaxf(t.z, 1e-4f);
    const f3 dc = {t.x / tz, t.y / tz, 1.0f};

    float qw = quats[g * 4 + 0], qx = quats[g * 4 + 1], qy = quats[g * 4 + 2], qz = quats[g * 4 + 3];
    const float inv_qn = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-16f));
    qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

    f3 g0, g1, g2;
    quat_to_cols(qw, qx, qy, qz, g0, g1, g2);
    const f3 c0 = mat3_mul_v(Rw, g0);
    const f3 c1 = mat3_mul_v(Rw, g1);
    const f3 c2 = mat3_mul_v(Rw, g2);

    const float s0 = fmaxf(scales[g * 3 + 0], kMinScale);
    const float s1 = fmaxf(scales[g * 3 + 1], kMinScale);
    const float s2 = fmaxf(scales[g * 3 + 2], kMinScale);
    const float s_min = fminf(s0, fminf(s1, s2));
    const float s_max = fmaxf(s0, fmaxf(s1, s2));

    const float r0 = s_min / s0;
    const float r1 = s_min / s1;
    const float r2 = s_min / s2;
    const float w0 = r0 * r0 + kPrecisionEps;
    const float w1 = r1 * r1 + kPrecisionEps;
    const float w2 = r2 * r2 + kPrecisionEps;

    const float u0 = dot3(c0, dc);
    const float u1 = dot3(c1, dc);
    const float u2 = dot3(c2, dc);

    const f3 a = (w0 * u0) * c0 + (w1 * u1) * c1 + (w2 * u2) * c2;
    const float denom0 = fmaxf(dot3(a, t), 1e-8f);
    const float inv_d0 = 1.0f / denom0;

    planes[g * 3 + 0] = a.x * inv_d0;
    planes[g * 3 + 1] = a.y * inv_d0;
    planes[g * 3 + 2] = a.z * inv_d0;

    const float z_min = fmaxf(tz - 3.5f * s_max, 0.05f);
    const float z_max = tz + 3.5f * s_max;
    inv_z_bounds[g * 2 + 0] = 1.0f / z_max;
    inv_z_bounds[g * 2 + 1] = 1.0f / z_min;
}

__global__ void compute_tangent_planes_bwd_kernel(
    const int64_t N,
    const float* __restrict__ means,       // [N, 3]
    const float* __restrict__ quats,       // [N, 4]
    const float* __restrict__ scales,      // [N, 3]
    const int32_t* __restrict__ radii,     // [N, 2]
    const float* __restrict__ view,        // [4, 4]
    const float* __restrict__ v_planes,    // [N, 3]
    float* __restrict__ v_means,           // [N, 3]
    float* __restrict__ v_quats,           // [N, 4]
    float* __restrict__ v_scales           // [N, 3]
) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= N) return;
    if (radii[g * 2 + 0] <= 0 || radii[g * 2 + 1] <= 0) return;

    const f3 vh = {v_planes[g * 3 + 0], v_planes[g * 3 + 1], v_planes[g * 3 + 2]};
    if (vh.x == 0.0f && vh.y == 0.0f && vh.z == 0.0f) return;

    const float Rw[9] = {
        view[0], view[1], view[2],
        view[4], view[5], view[6],
        view[8], view[9], view[10]
    };
    const f3 tw = {view[3], view[7], view[11]};
    const f3 m  = {means[g * 3 + 0], means[g * 3 + 1], means[g * 3 + 2]};
    const f3 t  = mat3_mul_v(Rw, m) + tw;
    const bool tz_valid = (t.z > 1e-4f);
    const float tz = tz_valid ? t.z : 1e-4f;
    const f3 dc = {t.x / tz, t.y / tz, 1.0f};

    const float q0 = quats[g * 4 + 0], q1 = quats[g * 4 + 1], q2 = quats[g * 4 + 2], q3 = quats[g * 4 + 3];
    const float inv_qn = rsqrtf(fmaxf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-16f));
    const float qw = q0 * inv_qn, qx = q1 * inv_qn, qy = q2 * inv_qn, qz = q3 * inv_qn;

    f3 g0, g1, g2;
    quat_to_cols(qw, qx, qy, qz, g0, g1, g2);
    const f3 c0 = mat3_mul_v(Rw, g0);
    const f3 c1 = mat3_mul_v(Rw, g1);
    const f3 c2 = mat3_mul_v(Rw, g2);

    const float raw_s0 = scales[g * 3 + 0];
    const float raw_s1 = scales[g * 3 + 1];
    const float raw_s2 = scales[g * 3 + 2];
    const float s0 = fmaxf(raw_s0, kMinScale);
    const float s1 = fmaxf(raw_s1, kMinScale);
    const float s2 = fmaxf(raw_s2, kMinScale);
    const float s_min = fminf(s0, fminf(s1, s2));
    const float s_min2 = s_min * s_min;

    const float w0 = s_min2 / (s0 * s0) + kPrecisionEps;
    const float w1 = s_min2 / (s1 * s1) + kPrecisionEps;
    const float w2 = s_min2 / (s2 * s2) + kPrecisionEps;

    const float u0 = dot3(c0, dc);
    const float u1 = dot3(c1, dc);
    const float u2 = dot3(c2, dc);

    const f3 a = (w0 * u0) * c0 + (w1 * u1) * c1 + (w2 * u2) * c2;
    const float d0_raw = dot3(a, t);
    const bool d0_valid = (d0_raw > 1e-8f);
    const float denom0 = d0_valid ? d0_raw : 1e-8f;
    const float inv_d0 = 1.0f / denom0;

    // 1. h = a / denom0
    const float v_denom0 = d0_valid ? (-dot3(vh, a) * inv_d0 * inv_d0) : 0.0f;
    const f3 va = inv_d0 * vh + v_denom0 * t;
    f3 vt = v_denom0 * a;

    // 2. a = sum_k (w_k u_k) c_k
    const float p0 = dot3(va, c0);
    const float p1 = dot3(va, c1);
    const float p2 = dot3(va, c2);
    const float vw0 = p0 * u0, vw1 = p1 * u1, vw2 = p2 * u2;
    const float vu0 = p0 * w0, vu1 = p1 * w1, vu2 = p2 * w2;

    // 3. u_k = dot(c_k, dc)
    const f3 vc0 = (w0 * u0) * va + vu0 * dc;
    const f3 vc1 = (w1 * u1) * va + vu1 * dc;
    const f3 vc2 = (w2 * u2) * va + vu2 * dc;
    const f3 vdc = vu0 * c0 + vu1 * c1 + vu2 * c2;

    // 4. scales VJP (s_min detached by homogeneity)
    v_scales[g * 3 + 0] = (raw_s0 > kMinScale) ? (vw0 * (-2.0f * s_min2 / (s0 * s0 * s0))) : 0.0f;
    v_scales[g * 3 + 1] = (raw_s1 > kMinScale) ? (vw1 * (-2.0f * s_min2 / (s1 * s1 * s1))) : 0.0f;
    v_scales[g * 3 + 2] = (raw_s2 > kMinScale) ? (vw2 * (-2.0f * s_min2 / (s2 * s2 * s2))) : 0.0f;

    // 5. dc -> t -> means
    vt.x += vdc.x / tz;
    vt.y += vdc.y / tz;
    if (tz_valid) {
        vt.z += -(vdc.x * t.x + vdc.y * t.y) / (tz * tz);
    }
    const f3 vm = mat3T_mul_v(Rw, vt);
    v_means[g * 3 + 0] = vm.x;
    v_means[g * 3 + 1] = vm.y;
    v_means[g * 3 + 2] = vm.z;

    // 6. Rc = Rw * Rg -> Rg columns vg0, vg1, vg2
    const f3 vg0 = mat3T_mul_v(Rw, vc0);
    const f3 vg1 = mat3T_mul_v(Rw, vc1);
    const f3 vg2 = mat3T_mul_v(Rw, vc2);

    // quat_to_rotmat VJP (columns vg0, vg1, vg2)
    // g0 = (1-2y^2-2z^2, 2xy+2wz, 2xz-2wy)
    // g1 = (2xy-2wz, 1-2x^2-2z^2, 2yz+2wx)
    // g2 = (2xz+2wy, 2yz-2wx, 1-2x^2-2y^2)
    const float vqw = 2.0f * ( qz * (vg0.y - vg1.x) + qy * (vg2.x - vg0.z) + qx * (vg1.z - vg2.y));
    const float vqx = 2.0f * (-2.0f * qx * (vg1.y + vg2.z) + qy * (vg0.y + vg1.x) + qz * (vg0.z + vg2.x) + qw * (vg1.z - vg2.y));
    const float vqy = 2.0f * ( qx * (vg0.y + vg1.x) - 2.0f * qy * (vg0.x + vg2.z) + qz * (vg1.z + vg2.y) + qw * (vg2.x - vg0.z));
    const float vqz = 2.0f * ( qx * (vg0.z + vg2.x) + qy * (vg1.z + vg2.y) - 2.0f * qz * (vg0.x + vg1.y) + qw * (vg0.y - vg1.x));

    // Normalization VJP: dL/dq = (vqn - (vqn . qn) * qn) / ||q||
    const float dot_vq = vqw * qw + vqx * qx + vqy * qy + vqz * qz;
    v_quats[g * 4 + 0] = (vqw - dot_vq * qw) * inv_qn;
    v_quats[g * 4 + 1] = (vqx - dot_vq * qx) * inv_qn;
    v_quats[g * 4 + 2] = (vqy - dot_vq * qy) * inv_qn;
    v_quats[g * 4 + 3] = (vqz - dot_vq * qz) * inv_qn;
}

__global__ void rade_sparse_plane_depth_fwd_kernel(
    const int64_t P,
    const int32_t W,
    const int32_t H,
    const int32_t tile_size,
    const int32_t tile_width,
    const int32_t tile_height,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const float* __restrict__ means2d,         // [N, 2]
    const float* __restrict__ conics,          // [N, 3]
    const float* __restrict__ opacities,       // [N]
    const float* __restrict__ planes,          // [N, 3]
    const float* __restrict__ inv_z_bounds,    // [N, 2]
    const int64_t* __restrict__ isect_offsets, // [tile_h * tile_w]
    const int32_t* __restrict__ flatten_ids,   // [n_isects]
    const int64_t n_isects,
    const int64_t* __restrict__ pixel_ids,     // [P]
    float* __restrict__ out_depth,             // [P]
    float* __restrict__ out_alpha,             // [P]
    float* __restrict__ final_T,               // [P]
    float* __restrict__ accum_depth,           // [P]
    int64_t* __restrict__ last_contrib         // [P]
) {
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= P) return;

    const int64_t pix_id = pixel_ids[p];
    const int32_t out_x  = static_cast<int32_t>(pix_id % W);
    const int32_t out_y  = static_cast<int32_t>(pix_id / W);
    const float px       = static_cast<float>(out_x) + 0.5f;
    const float py       = static_cast<float>(out_y) + 0.5f;
    const float un       = (px - cx) / fx;
    const float vn       = (py - cy) / fy;

    const int32_t tx        = out_x / tile_size;
    const int32_t ty        = out_y / tile_size;
    const int32_t tile_id   = ty * tile_width + tx;
    const int32_t num_tiles = tile_width * tile_height;

    const int64_t range_start = isect_offsets[tile_id];
    const int64_t range_end   = (tile_id + 1 < num_tiles) ? isect_offsets[tile_id + 1] : n_isects;

    float T         = 1.0f;
    float acc_z     = 0.0f;
    int64_t last_id = range_start;

    for (int64_t idx = range_start; idx < range_end; ++idx) {
        const int32_t g = flatten_ids[idx];
        const float dx  = means2d[g * 2 + 0] - px;
        const float dy  = means2d[g * 2 + 1] - py;
        const float c0  = conics[g * 3 + 0];
        const float c1  = conics[g * 3 + 1];
        const float c2  = conics[g * 3 + 2];

        const float sigma = 0.5f * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy;
        const float vis   = __expf(-sigma);
        const float opac  = opacities[g];
        const float alpha = fminf(kMaxAlpha, opac * vis);
        if (sigma < 0.0f || alpha < kAlphaThreshold) {
            continue;
        }
        const float next_T = T * (1.0f - alpha);
        if (next_T <= kTransmittanceThreshold) {
            break;
        }

        const float hx     = planes[g * 3 + 0];
        const float hy     = planes[g * 3 + 1];
        const float hz     = planes[g * 3 + 2];
        const float inv_lo = inv_z_bounds[g * 2 + 0];
        const float inv_hi = inv_z_bounds[g * 2 + 1];
        const float denom  = fminf(fmaxf(hx * un + hy * vn + hz, inv_lo), inv_hi);
        const float z_g    = 1.0f / denom;

        const float w = alpha * T;
        acc_z  += w * z_g;
        T       = next_T;
        last_id = idx + 1;
    }

    const float A   = 1.0f - T;
    out_alpha[p]    = A;
    out_depth[p]    = (A > kMinAlphaNorm) ? (acc_z / A) : 0.0f;
    final_T[p]      = T;
    accum_depth[p]  = acc_z;
    last_contrib[p] = last_id;
}

__global__ void rade_sparse_plane_depth_bwd_kernel(
    const int64_t P,
    const int32_t W,
    const int32_t H,
    const int32_t tile_size,
    const int32_t tile_width,
    const int32_t tile_height,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const float* __restrict__ means2d,         // [N, 2]
    const float* __restrict__ conics,          // [N, 3]
    const float* __restrict__ opacities,       // [N]
    const float* __restrict__ planes,          // [N, 3]
    const float* __restrict__ inv_z_bounds,    // [N, 2]
    const int64_t* __restrict__ isect_offsets, // [tile_h * tile_w]
    const int32_t* __restrict__ flatten_ids,   // [n_isects]
    const int64_t* __restrict__ pixel_ids,     // [P]
    const float* __restrict__ final_T,         // [P]
    const float* __restrict__ accum_depth,     // [P]
    const int64_t* __restrict__ last_contrib,  // [P]
    const float* __restrict__ v_out_depth,     // [P]
    const float* __restrict__ v_out_alpha,     // [P]
    float* __restrict__ v_means2d,             // [N, 2]
    float* __restrict__ v_conics,              // [N, 3]
    float* __restrict__ v_opacities,           // [N]
    float* __restrict__ v_planes               // [N, 3]
) {
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= P) return;

    const float vd = v_out_depth[p];
    const float va = v_out_alpha[p];
    if (vd == 0.0f && va == 0.0f) return;

    const float T_fin = final_T[p];
    const float A     = 1.0f - T_fin;

    float v_acc_z   = 0.0f;
    float v_T_final = -va;
    if (A > kMinAlphaNorm) {
        const float inv_A = 1.0f / A;
        v_acc_z    = vd * inv_A;
        v_T_final += vd * accum_depth[p] * inv_A * inv_A;
    }

    const int64_t pix_id = pixel_ids[p];
    const int32_t out_x  = static_cast<int32_t>(pix_id % W);
    const int32_t out_y  = static_cast<int32_t>(pix_id / W);
    const float px       = static_cast<float>(out_x) + 0.5f;
    const float py       = static_cast<float>(out_y) + 0.5f;
    const float un       = (px - cx) / fx;
    const float vn       = (py - cy) / fy;

    const int32_t tx      = out_x / tile_size;
    const int32_t ty      = out_y / tile_size;
    const int32_t tile_id = ty * tile_width + tx;

    const int64_t range_start = isect_offsets[tile_id];
    const int64_t last_id     = last_contrib[p];
    if (last_id <= range_start) return;

    float T        = T_fin;
    float buffer_z = 0.0f;

    for (int64_t idx = last_id - 1; idx >= range_start; --idx) {
        const int32_t g = flatten_ids[idx];
        const float dx  = means2d[g * 2 + 0] - px;
        const float dy  = means2d[g * 2 + 1] - py;
        const float c0  = conics[g * 3 + 0];
        const float c1  = conics[g * 3 + 1];
        const float c2  = conics[g * 3 + 2];

        const float sigma = 0.5f * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy;
        const float vis   = __expf(-sigma);
        const float opac  = opacities[g];
        const float alpha = fminf(kMaxAlpha, opac * vis);
        if (sigma < 0.0f || alpha < kAlphaThreshold) {
            continue;
        }

        const float ra = 1.0f / fmaxf(kMinOneMinusAlpha, 1.0f - alpha);
        T *= ra;
        const float fac = alpha * T;

        const float hx        = planes[g * 3 + 0];
        const float hy        = planes[g * 3 + 1];
        const float hz        = planes[g * 3 + 2];
        const float inv_lo    = inv_z_bounds[g * 2 + 0];
        const float inv_hi    = inv_z_bounds[g * 2 + 1];
        const float denom_raw = hx * un + hy * vn + hz;
        const bool in_bounds  = (denom_raw > inv_lo) && (denom_raw < inv_hi);
        const float denom     = fminf(fmaxf(denom_raw, inv_lo), inv_hi);
        const float z_g       = 1.0f / denom;

        if (in_bounds && v_acc_z != 0.0f) {
            const float v_zg    = fac * v_acc_z;
            const float v_denom = -v_zg * z_g * z_g;
            atomicAdd(&v_planes[g * 3 + 0], v_denom * un);
            atomicAdd(&v_planes[g * 3 + 1], v_denom * vn);
            atomicAdd(&v_planes[g * 3 + 2], v_denom);
        }

        const float v_alpha = (z_g * T - buffer_z * ra) * v_acc_z - T_fin * ra * v_T_final;

        if (opac * vis <= kMaxAlpha) {
            const float v_sigma = -opac * vis * v_alpha;
            atomicAdd(&v_conics[g * 3 + 0], 0.5f * v_sigma * dx * dx);
            atomicAdd(&v_conics[g * 3 + 1], v_sigma * dx * dy);
            atomicAdd(&v_conics[g * 3 + 2], 0.5f * v_sigma * dy * dy);
            atomicAdd(&v_means2d[g * 2 + 0], v_sigma * (c0 * dx + c1 * dy));
            atomicAdd(&v_means2d[g * 2 + 1], v_sigma * (c1 * dx + c2 * dy));
            atomicAdd(&v_opacities[g], vis * v_alpha);
        }

        buffer_z += z_g * fac;
    }
}

} // namespace

std::vector<torch::Tensor> compute_planes_fwd(
    torch::Tensor means,
    torch::Tensor quats,
    torch::Tensor scales,
    torch::Tensor radii,
    torch::Tensor view
) {
    const int64_t N = means.size(0);
    auto opts_f = means.options().dtype(torch::kFloat32);
    auto planes       = torch::empty({N, 3}, opts_f);
    auto inv_z_bounds = torch::empty({N, 2}, opts_f);
    if (N > 0) {
        const int threads = 256;
        const int blocks  = static_cast<int>((N + threads - 1) / threads);
        compute_tangent_planes_fwd_kernel<<<blocks, threads>>>(
            N,
            means.data_ptr<float>(),
            quats.data_ptr<float>(),
            scales.data_ptr<float>(),
            radii.data_ptr<int32_t>(),
            view.data_ptr<float>(),
            planes.data_ptr<float>(),
            inv_z_bounds.data_ptr<float>()
        );
    }
    return {planes, inv_z_bounds};
}

std::vector<torch::Tensor> compute_planes_bwd(
    torch::Tensor means,
    torch::Tensor quats,
    torch::Tensor scales,
    torch::Tensor radii,
    torch::Tensor view,
    torch::Tensor v_planes
) {
    const int64_t N = means.size(0);
    auto v_means  = torch::zeros_like(means);
    auto v_quats  = torch::zeros_like(quats);
    auto v_scales = torch::zeros_like(scales);
    if (N > 0) {
        const int threads = 256;
        const int blocks  = static_cast<int>((N + threads - 1) / threads);
        compute_tangent_planes_bwd_kernel<<<blocks, threads>>>(
            N,
            means.data_ptr<float>(),
            quats.data_ptr<float>(),
            scales.data_ptr<float>(),
            radii.data_ptr<int32_t>(),
            view.data_ptr<float>(),
            v_planes.data_ptr<float>(),
            v_means.data_ptr<float>(),
            v_quats.data_ptr<float>(),
            v_scales.data_ptr<float>()
        );
    }
    return {v_means, v_quats, v_scales};
}

std::vector<torch::Tensor> rade_sparse_plane_depth_fwd(
    torch::Tensor means2d,
    torch::Tensor conics,
    torch::Tensor opacities,
    torch::Tensor planes,
    torch::Tensor inv_z_bounds,
    torch::Tensor isect_offsets,
    torch::Tensor flatten_ids,
    torch::Tensor pixel_ids,
    int64_t W,
    int64_t H,
    int64_t tile_size,
    int64_t tile_width,
    int64_t tile_height,
    double fx,
    double fy,
    double cx,
    double cy
) {
    const int64_t P = pixel_ids.size(0);
    auto opts_f = means2d.options().dtype(torch::kFloat32);
    auto opts_i = pixel_ids.options().dtype(torch::kInt64);

    auto out_depth    = torch::zeros({P}, opts_f);
    auto out_alpha    = torch::zeros({P}, opts_f);
    auto final_T      = torch::ones({P}, opts_f);
    auto accum_depth  = torch::zeros({P}, opts_f);
    auto last_contrib = torch::zeros({P}, opts_i);

    if (P > 0) {
        const int threads = 256;
        const int blocks  = static_cast<int>((P + threads - 1) / threads);
        rade_sparse_plane_depth_fwd_kernel<<<blocks, threads>>>(
            P,
            static_cast<int32_t>(W),
            static_cast<int32_t>(H),
            static_cast<int32_t>(tile_size),
            static_cast<int32_t>(tile_width),
            static_cast<int32_t>(tile_height),
            static_cast<float>(fx),
            static_cast<float>(fy),
            static_cast<float>(cx),
            static_cast<float>(cy),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            opacities.data_ptr<float>(),
            planes.data_ptr<float>(),
            inv_z_bounds.data_ptr<float>(),
            isect_offsets.data_ptr<int64_t>(),
            flatten_ids.data_ptr<int32_t>(),
            flatten_ids.size(0),
            pixel_ids.data_ptr<int64_t>(),
            out_depth.data_ptr<float>(),
            out_alpha.data_ptr<float>(),
            final_T.data_ptr<float>(),
            accum_depth.data_ptr<float>(),
            last_contrib.data_ptr<int64_t>()
        );
    }
    return {out_depth, out_alpha, final_T, accum_depth, last_contrib};
}

std::vector<torch::Tensor> rade_sparse_plane_depth_bwd(
    torch::Tensor means2d,
    torch::Tensor conics,
    torch::Tensor opacities,
    torch::Tensor planes,
    torch::Tensor inv_z_bounds,
    torch::Tensor isect_offsets,
    torch::Tensor flatten_ids,
    torch::Tensor pixel_ids,
    torch::Tensor final_T,
    torch::Tensor accum_depth,
    torch::Tensor last_contrib,
    torch::Tensor v_out_depth,
    torch::Tensor v_out_alpha,
    int64_t W,
    int64_t H,
    int64_t tile_size,
    int64_t tile_width,
    int64_t tile_height,
    double fx,
    double fy,
    double cx,
    double cy
) {
    const int64_t P = pixel_ids.size(0);
    auto v_means2d   = torch::zeros_like(means2d);
    auto v_conics    = torch::zeros_like(conics);
    auto v_opacities = torch::zeros_like(opacities);
    auto v_planes    = torch::zeros_like(planes);

    if (P > 0) {
        const int threads = 256;
        const int blocks  = static_cast<int>((P + threads - 1) / threads);
        rade_sparse_plane_depth_bwd_kernel<<<blocks, threads>>>(
            P,
            static_cast<int32_t>(W),
            static_cast<int32_t>(H),
            static_cast<int32_t>(tile_size),
            static_cast<int32_t>(tile_width),
            static_cast<int32_t>(tile_height),
            static_cast<float>(fx),
            static_cast<float>(fy),
            static_cast<float>(cx),
            static_cast<float>(cy),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            opacities.data_ptr<float>(),
            planes.data_ptr<float>(),
            inv_z_bounds.data_ptr<float>(),
            isect_offsets.data_ptr<int64_t>(),
            flatten_ids.data_ptr<int32_t>(),
            pixel_ids.data_ptr<int64_t>(),
            final_T.data_ptr<float>(),
            accum_depth.data_ptr<float>(),
            last_contrib.data_ptr<int64_t>(),
            v_out_depth.data_ptr<float>(),
            v_out_alpha.data_ptr<float>(),
            v_means2d.data_ptr<float>(),
            v_conics.data_ptr<float>(),
            v_opacities.data_ptr<float>(),
            v_planes.data_ptr<float>()
        );
    }
    return {v_means2d, v_conics, v_opacities, v_planes};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("planes_fwd", &compute_planes_fwd, "Compute RaDe-GS tangent planes forward");
    m.def("planes_bwd", &compute_planes_bwd, "Compute RaDe-GS tangent planes backward");
    m.def("fwd", &rade_sparse_plane_depth_fwd, "RaDe-GS sparse perspective plane depth forward");
    m.def("bwd", &rade_sparse_plane_depth_bwd, "RaDe-GS sparse perspective plane depth backward");
}
