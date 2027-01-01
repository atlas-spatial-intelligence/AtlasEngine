// Camera BA with the LiDAR as a fixed prior and reference (scripts/lidar_prior_ba.py drives it), after share's SfM log.
//
// One pose per native exposure (rig_from_world of a fixed same-exposure virtual rig), fixed intrinsics.
// Residuals (all whitened; cost = sum of 0.5 * rho(|r|^2)):
//   reprojection   2 per observation, pixels / sigma_px, Cauchy
//   absolute prior 6 per frame: rotation and centre of the frame vs correction_s o prior_i
//   relative prior 6 per pair of nearby frames of one stream, Huber
//   plane          1 per associated landmark: n . (X - p0) / sigma_plane, Huber   (LiDAR map itself stays fixed)
//   correction     6 per stream: zero-mean prior on the constant extrinsic correction
// correction_s = (Exp(w), tau) is one constant rig-frame transform per image stream (left / right), so the
// per-frame priors act on the deviation from "LiDAR trajectory x corrected extrinsic", not from the calibration.
//
// Problem directory (raw little-endian arrays written by lidar_prior_ba.py):
//   frames.f64 N x 7 (qw qx qy qz tx ty tz, current)   priors.f64 N x 7   frame_stream.i32 N
//   sensors.f64 S x 11 (cam_from_rig qw qx qy qz tx ty tz, fx fy cx cy)
//   points.f64 P x 3   obs.i32 O x 3 (frame, sensor, point)   obs.f64 O x 2
//   rel.i32 R x 2 (frame i, frame j)   planes.i32 C (point)   planes.f64 C x 7 (p0, n, weight)
//   dists.i32 D (point)   dists.f64 D x 12 (q, W row-major): GICP-style r = W (X - q), W^T W = (C_q + sigma^2 I)^-1
//   for landmarks without a planar LiDAR patch (q = nearest map point, C_q = covariance of its neighbours)
//   corrections.f64 streams x 6 (optional, current)
// Output: frames_out.f64, points_out.f64, corrections_out.f64, report.json
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include "priors.h"

using lidar_ba::AbsolutePrior;
using lidar_ba::RelativePrior;

namespace {

template <typename T>
std::vector<T> ReadBin(const std::string& path, bool required = true) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    if (required) {
      std::cerr << "cannot read " << path << std::endl;
      std::exit(2);
    }
    return {};
  }
  const std::streamsize bytes = f.tellg();
  std::vector<T> out(static_cast<size_t>(bytes) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), bytes);
  return out;
}

template <typename T>
void WriteBin(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

struct Sensor {
  double q[4], t[3], fx, fy, cx, cy;
};

struct Reprojection {
  Reprojection(const Sensor& s, double u, double v, double inv_sigma) : s(s), u(u), v(v), w(inv_sigma) {}
  template <typename T>
  bool operator()(const T* q, const T* t, const T* X, T* r) const {
    T p[3], c[3];
    ceres::QuaternionRotatePoint(q, X, p);
    p[0] += t[0];
    p[1] += t[1];
    p[2] += t[2];
    const T qs[4] = {T(s.q[0]), T(s.q[1]), T(s.q[2]), T(s.q[3])};
    ceres::QuaternionRotatePoint(qs, p, c);
    c[0] += T(s.t[0]);
    c[1] += T(s.t[1]);
    c[2] += T(s.t[2]);
    r[0] = T(w) * (T(s.fx) * c[0] / c[2] + T(s.cx) - T(u));
    r[1] = T(w) * (T(s.fy) * c[1] / c[2] + T(s.cy) - T(v));
    return true;
  }
  const Sensor s;
  const double u, v, w;
};

struct Plane {
  Plane(const double* c, double inv_sigma) : w(std::sqrt(c[6]) * inv_sigma) { std::copy(c, c + 6, d); }
  template <typename T>
  bool operator()(const T* X, T* r) const {
    r[0] = T(w) * (T(d[3]) * (X[0] - T(d[0])) + T(d[4]) * (X[1] - T(d[1])) + T(d[5]) * (X[2] - T(d[2])));
    return true;
  }
  double d[6];
  const double w;
};

// Point-to-distribution: whitened offset to a LiDAR point with the covariance of its neighbourhood (GICP-style).
struct Distribution {
  explicit Distribution(const double* c) { std::copy(c, c + 12, d); }
  template <typename T>
  bool operator()(const T* X, T* r) const {
    const T e[3] = {X[0] - T(d[0]), X[1] - T(d[1]), X[2] - T(d[2])};
    for (int i = 0; i < 3; ++i) r[i] = T(d[3 + 3 * i]) * e[0] + T(d[4 + 3 * i]) * e[1] + T(d[5 + 3 * i]) * e[2];
    return true;
  }
  double d[12];
};

struct CorrectionPrior {
  CorrectionPrior(double inv_rot, double inv_trans) : w_rot(inv_rot), w_t(inv_trans) {}
  template <typename T>
  bool operator()(const T* c, T* r) const {
    for (int k = 0; k < 3; ++k) {
      r[k] = T(w_rot) * c[k];
      r[3 + k] = T(w_t) * c[3 + k];
    }
    return true;
  }
  const double w_rot, w_t;
};

double Cost(ceres::Problem& problem, const std::vector<ceres::ResidualBlockId>& ids, bool loss) {
  if (ids.empty()) return 0.0;
  ceres::Problem::EvaluateOptions o;
  o.residual_blocks = ids;
  o.apply_loss_function = loss;
  o.num_threads = 8;
  double cost = 0.0;
  problem.Evaluate(o, &cost, nullptr, nullptr, nullptr);
  return cost;
}

struct Stats {
  double mean, rmse, p50, p90, p95, max;
};
Stats Summarize(std::vector<double> v) {
  if (v.empty()) return {0, 0, 0, 0, 0, 0};
  std::sort(v.begin(), v.end());
  double s = 0, s2 = 0;
  for (double x : v) {
    s += x;
    s2 += x * x;
  }
  auto q = [&](double f) { return v[std::min(v.size() - 1, static_cast<size_t>(f * v.size()))]; };
  return {s / v.size(), std::sqrt(s2 / v.size()), q(.5), q(.9), q(.95), v.back()};
}
std::string Json(const Stats& s) {
  char b[256];
  std::snprintf(b, sizeof(b), "{\"mean\": %.6g, \"rmse\": %.6g, \"p50\": %.6g, \"p90\": %.6g, \"p95\": %.6g, \"max\": %.6g}",
                s.mean, s.rmse, s.p50, s.p90, s.p95, s.max);
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  auto num = [&](const std::string& k, double d) { return a.count(k) ? std::stod(a[k]) : d; };
  if (!a.count("--problem")) {
    std::cerr << "usage: lidar_prior_ba --problem DIR [--sigma-px 1 --cauchy-px 2 --abs-rot-deg .5 --abs-pos-m .03\n"
                 "  --rel-rot-deg .573 --rel-trans-m .02 --rel-huber 2 --plane-sigma-m .008 --plane-huber 1.5\n"
                 "  --corr-rot-deg 1 --corr-trans-m .05 --fix-correction 0 --fix-points 0 --max-iterations 50\n"
                 "  --threads 8 --function-tolerance 1e-6 --cuda 0]" << std::endl;
    return 2;
  }
  const std::string dir = a["--problem"] + "/";
  const double deg = M_PI / 180.0;
  const double sigma_px = num("--sigma-px", 1.0), cauchy = num("--cauchy-px", 2.0);
  const double abs_rot = num("--abs-rot-deg", 0.5) * deg, abs_pos = num("--abs-pos-m", 0.03);
  const double rel_rot = num("--rel-rot-deg", 0.573) * deg, rel_t = num("--rel-trans-m", 0.02);
  const double rel_huber = num("--rel-huber", 2.0);
  const double plane_sigma = num("--plane-sigma-m", 0.008), plane_huber = num("--plane-huber", 1.5);
  const double corr_rot = num("--corr-rot-deg", 1.0) * deg, corr_t = num("--corr-trans-m", 0.05);
  const bool fix_corr = num("--fix-correction", 0) != 0, fix_points = num("--fix-points", 0) != 0;

  auto frames = ReadBin<double>(dir + "frames.f64");
  const auto priors = ReadBin<double>(dir + "priors.f64");
  const auto stream = ReadBin<int32_t>(dir + "frame_stream.i32");
  const auto sensors_raw = ReadBin<double>(dir + "sensors.f64");
  auto points = ReadBin<double>(dir + "points.f64");
  const auto obs_i = ReadBin<int32_t>(dir + "obs.i32");
  const auto obs_xy = ReadBin<double>(dir + "obs.f64");
  const auto rel = ReadBin<int32_t>(dir + "rel.i32", false);
  const auto plane_i = ReadBin<int32_t>(dir + "planes.i32", false);
  const auto plane_d = ReadBin<double>(dir + "planes.f64", false);
  const auto dist_i = ReadBin<int32_t>(dir + "dists.i32", false);
  const auto dist_d = ReadBin<double>(dir + "dists.f64", false);
  const size_t n_dists = dist_i.size();
  const size_t n_frames = frames.size() / 7, n_points = points.size() / 3, n_obs = obs_i.size() / 3;
  const size_t n_rel = rel.size() / 2, n_planes = plane_i.size();
  int n_streams = 0;
  for (int s : stream) n_streams = std::max(n_streams, s + 1);
  auto corr = ReadBin<double>(dir + "corrections.f64", false);
  corr.resize(6 * n_streams, 0.0);
  if (priors.size() != frames.size() || stream.size() != n_frames || obs_xy.size() != 2 * n_obs ||
      plane_d.size() != 7 * n_planes || dist_d.size() != 12 * n_dists || sensors_raw.size() % 11 != 0) {
    std::cerr << "inconsistent problem arrays" << std::endl;
    return 2;
  }
  std::vector<Sensor> sensors(sensors_raw.size() / 11);
  for (size_t s = 0; s < sensors.size(); ++s) {
    const double* r = &sensors_raw[11 * s];
    std::copy(r, r + 4, sensors[s].q);
    std::copy(r + 4, r + 7, sensors[s].t);
    sensors[s].fx = r[7];
    sensors[s].fy = r[8];
    sensors[s].cx = r[9];
    sensors[s].cy = r[10];
  }
  std::printf("frames %zu streams %d sensors %zu points %zu observations %zu relative %zu planes %zu\n", n_frames,
              n_streams, sensors.size(), n_points, n_obs, n_rel, n_planes);

  ceres::Problem problem;
  std::vector<ceres::ResidualBlockId> id_vis, id_abs, id_rel, id_plane, id_dist, id_corr;
  id_vis.reserve(n_obs);
  ceres::LossFunction* vis_loss = cauchy > 0 ? new ceres::CauchyLoss(cauchy / sigma_px) : nullptr;
  for (size_t o = 0; o < n_obs; ++o) {
    const int f = obs_i[3 * o], s = obs_i[3 * o + 1], p = obs_i[3 * o + 2];
    id_vis.push_back(problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<Reprojection, 2, 4, 3, 3>(
            new Reprojection(sensors[s], obs_xy[2 * o], obs_xy[2 * o + 1], 1.0 / sigma_px)),
        vis_loss, &frames[7 * f], &frames[7 * f + 4], &points[3 * p]));
  }
  for (size_t f = 0; f < n_frames; ++f) {
    problem.AddParameterBlock(&frames[7 * f], 4, new ceres::QuaternionManifold);
    problem.AddParameterBlock(&frames[7 * f + 4], 3);
    if (abs_rot > 0 && abs_pos > 0)
      id_abs.push_back(problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<AbsolutePrior, 6, 4, 3, 6>(
              new AbsolutePrior(&priors[7 * f], 1.0 / abs_rot, 1.0 / abs_pos)),
          nullptr, &frames[7 * f], &frames[7 * f + 4], &corr[6 * stream[f]]));
  }
  ceres::LossFunction* rel_loss = rel_huber > 0 ? new ceres::HuberLoss(rel_huber) : nullptr;
  for (size_t r = 0; r < n_rel; ++r) {
    const int i = rel[2 * r], j = rel[2 * r + 1];
    if (stream[i] != stream[j]) {
      std::cerr << "relative prior across streams" << std::endl;
      return 2;
    }
    id_rel.push_back(problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<RelativePrior, 6, 4, 3, 4, 3, 6>(
            new RelativePrior(&priors[7 * i], &priors[7 * j], 1.0 / rel_rot, 1.0 / rel_t)),
        rel_loss, &frames[7 * i], &frames[7 * i + 4], &frames[7 * j], &frames[7 * j + 4], &corr[6 * stream[i]]));
  }
  ceres::LossFunction* plane_loss = plane_huber > 0 ? new ceres::HuberLoss(plane_huber) : nullptr;
  for (size_t c = 0; c < n_planes; ++c)
    id_plane.push_back(problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<Plane, 1, 3>(new Plane(&plane_d[7 * c], 1.0 / plane_sigma)), plane_loss,
        &points[3 * plane_i[c]]));
  for (size_t c = 0; c < n_dists; ++c)
    id_dist.push_back(problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<Distribution, 3, 3>(new Distribution(&dist_d[12 * c])), plane_loss,
        &points[3 * dist_i[c]]));
  for (int s = 0; s < n_streams; ++s) {
    problem.AddParameterBlock(&corr[6 * s], 6);
    if (fix_corr)
      problem.SetParameterBlockConstant(&corr[6 * s]);
    else
      id_corr.push_back(problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<CorrectionPrior, 6, 6>(new CorrectionPrior(1.0 / corr_rot, 1.0 / corr_t)),
          nullptr, &corr[6 * s]));
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_SCHUR;
  options.sparse_linear_algebra_library_type = num("--cuda", 0) != 0 ? ceres::CUDA_SPARSE : ceres::SUITE_SPARSE;
  auto* ordering = new ceres::ParameterBlockOrdering;
  for (size_t p = 0; p < n_points; ++p) {
    if (!problem.HasParameterBlock(&points[3 * p])) continue;
    ordering->AddElementToGroup(&points[3 * p], 0);
    if (fix_points) problem.SetParameterBlockConstant(&points[3 * p]);
  }
  for (size_t f = 0; f < n_frames; ++f) {
    ordering->AddElementToGroup(&frames[7 * f], 1);
    ordering->AddElementToGroup(&frames[7 * f + 4], 1);
  }
  for (int s = 0; s < n_streams; ++s) ordering->AddElementToGroup(&corr[6 * s], 1);
  options.linear_solver_ordering.reset(ordering);
  options.num_threads = static_cast<int>(num("--threads", 8));
  options.max_num_iterations = static_cast<int>(num("--max-iterations", 50));
  options.function_tolerance = num("--function-tolerance", 1e-6);
  options.minimizer_progress_to_stdout = true;

  auto reprojection = [&]() {
    std::vector<double> e(n_obs);
    for (size_t o = 0; o < n_obs; ++o) {
      const int f = obs_i[3 * o], s = obs_i[3 * o + 1], p = obs_i[3 * o + 2];
      double r[2];
      Reprojection(sensors[s], obs_xy[2 * o], obs_xy[2 * o + 1], 1.0)(&frames[7 * f], &frames[7 * f + 4],
                                                                    &points[3 * p], r);
      e[o] = std::hypot(r[0], r[1]);
    }
    return Summarize(e);
  };
  auto plane_abs = [&]() {
    std::vector<double> e(n_planes);
    for (size_t c = 0; c < n_planes; ++c) {
      const double* d = &plane_d[7 * c];
      const double* X = &points[3 * plane_i[c]];
      e[c] = std::abs(d[3] * (X[0] - d[0]) + d[4] * (X[1] - d[1]) + d[5] * (X[2] - d[2]));
    }
    return Summarize(e);
  };
  auto dist_abs = [&]() {  // Euclidean distance to the target point and whitened norm
    std::vector<double> e(n_dists), m(n_dists);
    for (size_t c = 0; c < n_dists; ++c) {
      double r[3];
      const Distribution term(&dist_d[12 * c]);
      term(&points[3 * dist_i[c]], r);
      const double* q = &dist_d[12 * c];
      const double* X = &points[3 * dist_i[c]];
      e[c] = std::sqrt((X[0] - q[0]) * (X[0] - q[0]) + (X[1] - q[1]) * (X[1] - q[1]) + (X[2] - q[2]) * (X[2] - q[2]));
      m[c] = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    }
    return std::make_pair(Summarize(e), Summarize(m));
  };
  auto costs = [&]() {
    char b[512];
    std::snprintf(b, sizeof(b),
                  "{\"visual\": %.8g, \"visual_no_loss\": %.8g, \"absolute\": %.8g, \"relative\": %.8g, "
                  "\"plane\": %.8g, \"plane_no_loss\": %.8g, \"distribution\": %.8g, \"correction\": %.8g}",
                  Cost(problem, id_vis, true), Cost(problem, id_vis, false), Cost(problem, id_abs, true),
                  Cost(problem, id_rel, true), Cost(problem, id_plane, true), Cost(problem, id_plane, false),
                  Cost(problem, id_dist, true), Cost(problem, id_corr, true));
    return std::string(b);
  };
  const std::string cost0 = costs();
  const Stats rep0 = reprojection(), pl0 = plane_abs();
  const auto di0 = dist_abs();
  const auto start = std::chrono::steady_clock::now();
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << summary.BriefReport() << std::endl;
  for (size_t f = 0; f < n_frames; ++f) {  // keep w >= 0 and unit norm for the reader
    double* q = &frames[7 * f];
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) * (q[0] < 0 ? -1 : 1);
    for (int k = 0; k < 4; ++k) q[k] /= n;
  }
  WriteBin(dir + "frames_out.f64", frames);
  WriteBin(dir + "points_out.f64", points);
  WriteBin(dir + "corrections_out.f64", corr);
  std::ofstream rep(dir + "report.json");
  rep << "{\n \"usable\": " << (summary.IsSolutionUsable() ? "true" : "false") << ",\n \"termination\": \""
      << ceres::TerminationTypeToString(summary.termination_type) << "\",\n \"iterations\": "
      << summary.iterations.size() - 1 << ",\n \"successful_steps\": " << summary.num_successful_steps
      << ",\n \"unsuccessful_steps\": " << summary.num_unsuccessful_steps << ",\n \"initial_cost\": "
      << summary.initial_cost << ",\n \"final_cost\": " << summary.final_cost << ",\n \"solver_seconds\": "
      << summary.total_time_in_seconds << ",\n \"wall_seconds\": " << seconds << ",\n \"linear_solver\": \""
      << ceres::LinearSolverTypeToString(summary.linear_solver_type_used) << "\",\n \"sparse_library\": \""
      << ceres::SparseLinearAlgebraLibraryTypeToString(summary.sparse_linear_algebra_library_type)
      << "\",\n \"counts\": {\"frames\": " << n_frames << ", \"points\": " << n_points << ", \"observations\": "
      << n_obs << ", \"relative\": " << n_rel << ", \"planes\": " << n_planes << ", \"distributions\": " << n_dists
      << "},\n \"costs_before\": " << cost0
      << ",\n \"costs_after\": " << costs() << ",\n \"reprojection_px_before\": " << Json(rep0)
      << ",\n \"reprojection_px_after\": " << Json(reprojection()) << ",\n \"plane_abs_m_before\": " << Json(pl0)
      << ",\n \"plane_abs_m_after\": " << Json(plane_abs()) << ",\n \"distribution_m_before\": " << Json(di0.first)
      << ",\n \"distribution_m_after\": " << Json(dist_abs().first) << ",\n \"distribution_whitened_before\": "
      << Json(di0.second) << ",\n \"distribution_whitened_after\": " << Json(dist_abs().second) << ",\n \"corrections\": [";
  for (size_t k = 0; k < corr.size(); ++k) rep << (k ? ", " : "") << corr[k];
  rep << "]\n}\n";
  return summary.IsSolutionUsable() ? 0 : 1;
}
