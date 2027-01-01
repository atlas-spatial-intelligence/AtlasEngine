#include <ceres/jet.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <cmath>

#include "priors.h"

using lidar_ba::AbsolutePrior;
using lidar_ba::RelativePrior;

// Local rotation increment exp(dw) * q. Tangent vector dw is in radians.
using J = ceres::Jet<double, 18>;
static void pose(const double* f, int off, J* q, J* t) {
  const J w[4] = {J(1), J(0, off) * .5, J(0, off + 1) * .5, J(0, off + 2) * .5};
  J qq[4] = {J(f[0]), J(f[1]), J(f[2]), J(f[3])};
  ceres::QuaternionProduct(w, qq, q);
  for (int i = 0; i < 3; i++) t[i] = J(f[i + 4], off + 3 + i);
}
extern "C" void prior(int nf, int nr, int ns, int threads, const int* rel, const int* stream,
                      const double* frames, const double* pr, const double* corr, const double* weights,
                      double* residual, double* jac, int* ids) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int index = 0; index < nf + nr + ns; index++) {
    J r[6], qi[4], ti[3], qj[4], tj[3], c[6];
    int* id = ids + 3 * index;
    int i = index < nf ? index : (index < nf + nr ? rel[2 * (index - nf)] : 0);
    int j = index >= nf && index < nf + nr ? rel[2 * (index - nf) + 1] : 0;
    int s = index < nf + nr ? stream[i] : index - nf - nr;
    id[0] = i;
    id[1] = j;
    id[2] = nf + s;
    pose(frames + 7 * i, 0, qi, ti);
    for (int k = 0; k < 6; k++) c[k] = J(corr[6 * s + k], 12 + k);
    if (index < nf) {
      AbsolutePrior abs(pr + 7 * i, weights[0], weights[1]);
      abs(qi, ti, c, r);
    } else if (index < nf + nr) {
      pose(frames + 7 * j, 6, qj, tj);
      RelativePrior rr(pr + 7 * i, pr + 7 * j, weights[2], weights[3]);
      rr(qi, ti, qj, tj, c, r);
    } else {
      for (int k = 0; k < 6; k++) r[k] = c[k] * weights[4 + k / 3];
    }
    for (int k = 0; k < 6; k++) {
      residual[index * 6 + k] = r[k].a;
      for (int v = 0; v < 18; v++) jac[(index * 6 + k) * 18 + v] = r[k].v[v];
    }
  }
}
