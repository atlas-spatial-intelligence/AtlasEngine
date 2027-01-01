#pragma once
// Shared pose residuals for the Ceres and CUDA Schur solvers.
#include <algorithm>
#include <ceres/rotation.h>

namespace lidar_ba {

template <typename T>
void Conj(const T* q, T* out) {
  out[0] = q[0];
  out[1] = -q[1];
  out[2] = -q[2];
  out[3] = -q[3];
}

// Frame pose vs correction o prior: rotation error (rig frame) and centre error (world).
struct AbsolutePrior {
  AbsolutePrior(const double* prior, double inv_rot, double inv_pos) : w_rot(inv_rot), w_pos(inv_pos) {
    std::copy(prior, prior + 7, p);
  }
  template <typename T>
  bool operator()(const T* q, const T* t, const T* corr, T* r) const {
    const T q0[4] = {T(p[0]), T(p[1]), T(p[2]), T(p[3])};
    const T t0[3] = {T(p[4]), T(p[5]), T(p[6])};
    T qw[4], qhat[4], qhat_inv[4], qerr[4], aa[3];
    ceres::AngleAxisToQuaternion(corr, qw);
    ceres::QuaternionProduct(qw, q0, qhat);
    Conj(qhat, qhat_inv);
    ceres::QuaternionProduct(q, qhat_inv, qerr);
    ceres::QuaternionToAngleAxis(qerr, aa);
    T that[3], qinv[4], c[3], chat[3];
    ceres::QuaternionRotatePoint(qw, t0, that);
    for (int k = 0; k < 3; ++k) that[k] += corr[3 + k];
    Conj(q, qinv);
    ceres::QuaternionRotatePoint(qinv, t, c);
    ceres::QuaternionRotatePoint(qhat_inv, that, chat);
    for (int k = 0; k < 3; ++k) {
      r[k] = T(w_rot) * aa[k];
      r[3 + k] = T(w_pos) * (chat[k] - c[k]);  // centre = -R^T t
    }
    return true;
  }
  double p[7];
  const double w_rot, w_pos;
};

// rig_j_from_rig_i vs the same from the priors, conjugated by the stream correction.
struct RelativePrior {
  RelativePrior(const double* pi, const double* pj, double inv_rot, double inv_trans) : w_rot(inv_rot), w_t(inv_trans) {
    double qi_inv[4];
    Conj(pi, qi_inv);
    ceres::QuaternionProduct(pj, qi_inv, qm);
    double rt[3];
    ceres::QuaternionRotatePoint(qm, pi + 4, rt);
    for (int k = 0; k < 3; ++k) tm[k] = pj[4 + k] - rt[k];
  }
  template <typename T>
  bool operator()(const T* qi, const T* ti, const T* qj, const T* tj, const T* corr, T* r) const {
    T qi_inv[4], qe[4], rt[3], te[3];
    Conj(qi, qi_inv);
    ceres::QuaternionProduct(qj, qi_inv, qe);
    ceres::QuaternionRotatePoint(qe, ti, rt);
    for (int k = 0; k < 3; ++k) te[k] = tj[k] - rt[k];
    const T qm_[4] = {T(qm[0]), T(qm[1]), T(qm[2]), T(qm[3])};
    const T tm_[3] = {T(tm[0]), T(tm[1]), T(tm[2])};
    T qw[4], qw_inv[4], tmp[4], qp[4], qp_inv[4], qerr[4], aa[3], a[3], b[3];
    ceres::AngleAxisToQuaternion(corr, qw);
    Conj(qw, qw_inv);
    ceres::QuaternionProduct(qw, qm_, tmp);
    ceres::QuaternionProduct(tmp, qw_inv, qp);
    ceres::QuaternionRotatePoint(qw, tm_, a);
    ceres::QuaternionRotatePoint(qp, corr + 3, b);
    Conj(qp, qp_inv);
    ceres::QuaternionProduct(qe, qp_inv, qerr);
    ceres::QuaternionToAngleAxis(qerr, aa);
    for (int k = 0; k < 3; ++k) {
      r[k] = T(w_rot) * aa[k];
      r[3 + k] = T(w_t) * (te[k] - (a[k] + corr[3 + k] - b[k]));
    }
    return true;
  }
  double qm[4], tm[3];
  const double w_rot, w_t;
};

}  // namespace lidar_ba
