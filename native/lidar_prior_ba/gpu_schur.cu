// FP64 point-block Schur complement for fixed multi-sensor rigs.
// One observation is (native camera, fixed virtual sensor, landmark).
#include <cuda_runtime.h>
#include <math.h>
using D = double;
#define LOOP _Pragma("unroll")
__device__ inline D mul(const D* a, const D* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
__global__ void linear(int N, int dim, const int* obs, const D* xy, const D* X, const D* cam, const D* eye,
                       D* cost, D* U, D* b, D* V, D* w, int make) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  int f = obs[3 * k], s = obs[3 * k + 1], p = obs[3 * k + 2];
  const D *R = cam + 12 * f, *S = eye + 16 * s;
  D A[3], T[3], C[3];
  LOOP for (int a = 0; a < 3; a++) {
    A[a] = mul(R + 3 * a, X + 3 * p);
    T[a] = A[a] + R[9 + a];
  }
  LOOP for (int a = 0; a < 3; a++) C[a] = mul(S + 3 * a, T) + S[9 + a];
  D iz = 1. / C[2], u = C[0] * iz, v = C[1] * iz;
  D x = S[12] * u + S[14] - xy[2 * k], y = S[13] * v + S[15] - xy[2 * k + 1];
  D q = (x * x + y * y) * .25;
  cost[k] = 2. * log1p(q);
  if (!make) return;
  D z = 1. / (1. + q), J[2][9];
  LOOP for (int a = 0; a < 2; a++) {
    D* g = J[a] + 3;
    LOOP for (int i = 0; i < 3; i++) g[i] = S[12 + a] * iz * (S[a * 3 + i] - (a ? v : u) * S[6 + i]);
    J[a][0] = A[1] * g[2] - A[2] * g[1];
    J[a][1] = A[2] * g[0] - A[0] * g[2];
    J[a][2] = A[0] * g[1] - A[1] * g[0];
    LOOP for (int i = 0; i < 3; i++) J[a][6 + i] = g[0] * R[i] + g[1] * R[i + 3] + g[2] * R[i + 6];
  }
  LOOP for (int i = 0; i < 6; i++) {
    D a = z * J[0][i], h = z * J[1][i];
    atomicAdd(b + 6 * f + i, -(a * x + h * y));
    LOOP for (int j = 0; j <= i; j++) atomicAdd(U + (6 * f + i) * dim + 6 * f + j, a * J[0][j] + h * J[1][j]);
    LOOP for (int j = 0; j < 3; j++) w[(i * 3 + j) * N + k] = a * J[0][j + 6] + h * J[1][j + 6];
  }
  LOOP for (int i = 0; i < 3; i++) {
    D a = z * J[0][6 + i], h = z * J[1][6 + i];
    atomicAdd(V + 12 * p + 9 + i, -(a * x + h * y));
    LOOP for (int j = 0; j <= i; j++) atomicAdd(V + 12 * p + 3 * i + j, a * J[0][6 + j] + h * J[1][6 + j]);
  }
}
__global__ void planes(int np, const D* plane, const D* X, D* cost, D* V, int make, D huber) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= np) return;
  const D* n = plane + 4 * p;
  D r = mul(n, X + p * 3) - n[3], a = fabs(r);
  cost[p] = huber <= 0 || a <= huber ? .5 * r * r : huber * (a - .5 * huber);
  if (!make) return;
  D w = huber <= 0 || a <= huber ? 1. : huber / a;
  LOOP for (int i = 0; i < 3; i++) {
    V[12 * p + 9 + i] -= w * n[i] * r;
    LOOP for (int j = 0; j <= i; j++) V[12 * p + 3 * i + j] += w * n[i] * n[j];
  }
}
__global__ void invert(int n, const D* V, D* inv, D lambda) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n) return;
  V += p * 12;
  D a = V[0] + lambda * fmax(1.e-6, V[0]), b = V[3], c = V[6], d = V[4] + lambda * fmax(1.e-6, V[4]),
    e = V[7], f = V[8] + lambda * fmax(1.e-6, V[8]);
  D m = d * f - e * e, t = c * e - b * f, r = b * e - c * d, h = 1. / (a * m + b * t + c * r);
  D* v = inv + 9 * p;
  v[0] = m * h;
  v[1] = v[3] = t * h;
  v[2] = v[6] = r * h;
  v[4] = (a * f - c * c) * h;
  v[5] = v[7] = (b * c - a * e) * h;
  v[8] = (a * d - b * b) * h;
}
// Accumulate one triangle of the observation-pair sum, including half of the diagonal.
// Symmetrizing this correction also accounts for multiple observations from one exposure.
__global__ void eliminate(int N, int dim, const int* obs, const int* ptr, const D* V, const D* inv,
                          const D* w, D* S, D* b) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  int f = obs[3 * k], p = obs[3 * k + 2];
  D M[6][3];
  LOOP for (int i = 0; i < 6; i++) {
    D a[3];
    LOOP for (int t = 0; t < 3; t++) a[t] = w[(3 * i + t) * N + k];
    LOOP for (int t = 0; t < 3; t++) M[i][t] = mul(a, inv + 9 * p + 3 * t);
    atomicAdd(b + 6 * f + i, -mul(M[i], V + 12 * p + 9));
  }
  for (int l = k; l < ptr[p + 1]; l++) {
    D factor = l == k ? -.5 : -1.;
    int g = obs[3 * l];
    LOOP for (int j = 0; j < 6; j++) {
      D a[3];
      LOOP for (int t = 0; t < 3; t++) a[t] = factor * w[(3 * j + t) * N + l];
      LOOP for (int i = 0; i < 6; i++) atomicAdd(S + (6 * f + i) * dim + 6 * g + j, mul(M[i], a));
    }
  }
}
__global__ void backsub(int np, int N, const int* obs, const int* ptr, const D* V, const D* inv, const D* w,
                        const D* dc, D* dx, D* pred, D lambda) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= np) return;
  D b[3];
  LOOP for (int i = 0; i < 3; i++) b[i] = V[12 * p + 9 + i];
  for (int k = ptr[p]; k < ptr[p + 1]; k++) {
    const D* a = dc + obs[3 * k] * 6;
    LOOP for (int i = 0; i < 6; i++) {
      LOOP for (int j = 0; j < 3; j++) b[j] -= a[i] * w[(i * 3 + j) * N + k];
    }
  }
  D h = 0;
  LOOP for (int j = 0; j < 3; j++) {
    D z = mul(b, inv + 9 * p + 3 * j);
    dx[3 * p + j] = z;
    h += z * (V[12 * p + 9 + j] + lambda * z * fmax(V[12 * p + 4 * j], 1e-6));
  }
  pred[p] = h;
}
#define API extern "C" int
API project(int N, int dim, int np, const int* obs, const D* xy, const D* X, const D* cam, const D* eye,
            const D* plane, D* cost, D* U, D* b, D* V, D* w, int make, D huber) {
  linear<<<(N + 127) / 128, 128>>>(N, dim, obs, xy, X, cam, eye, cost, U, b, V, w, make);
  if (plane) planes<<<(np + 127) / 128, 128>>>(np, plane, X, cost + N, V, make, huber);
  return (int)cudaPeekAtLastError();
}
API reduce_h(int N, int dim, int np, const int* obs, const int* ptr, const D* V, D* inv, const D* w, D* S,
             D* b, D lm) {
  invert<<<(np + 127) / 128, 128>>>(np, V, inv, lm);
  eliminate<<<(N + 127) / 128, 128>>>(N, dim, obs, ptr, V, inv, w, S, b);
  return (int)cudaPeekAtLastError();
}
API expand_x(int N, int np, const int* obs, const int* ptr, const D* V, const D* inv, const D* w, const D* dc,
             D* dx, D* pred, D lm) {
  backsub<<<(np + 127) / 128, 128>>>(np, N, obs, ptr, V, inv, w, dc, dx, pred, lm);
  return (int)cudaPeekAtLastError();
}
