#include "pcacc/kabsch.hpp"

#include <Eigen/Dense>
#include <algorithm>

#include "pcacc/config.hpp"

namespace pcacc {

namespace {
void identity(float* pose) {
  std::fill_n(pose, 16, 0.f);
  pose[0] = pose[5] = pose[10] = pose[15] = 1.f;
}
}  // namespace

void weighted_kabsch(const float* x1, const float* x2, const float* w, int n, float* pose) {
  constexpr double eps = 1e-7;
  double sum = 0;
  for (int i = 0; i < n; ++i) sum += w[i];
  Eigen::VectorXd wn(n);
  for (int i = 0; i < n; ++i) wn[i] = w[i] / (sum + eps);
  const double wsum = wn.sum() + eps;
  Eigen::Vector3d m1 = Eigen::Vector3d::Zero(), m2 = Eigen::Vector3d::Zero();
  for (int i = 0; i < n; ++i) {
    m1 += wn[i] * Eigen::Vector3d(x1[3 * i], x1[3 * i + 1], x1[3 * i + 2]);
    m2 += wn[i] * Eigen::Vector3d(x2[3 * i], x2[3 * i + 1], x2[3 * i + 2]);
  }
  m1 /= wsum;
  m2 /= wsum;
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (int i = 0; i < n; ++i) {
    Eigen::Vector3d a = Eigen::Vector3d(x1[3 * i], x1[3 * i + 1], x1[3 * i + 2]) - m1;
    Eigen::Vector3d b = Eigen::Vector3d(x2[3 * i], x2[3 * i + 1], x2[3 * i + 2]) - m2;
    cov += wn[i] * a * b.transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix3d& U = svd.matrixU();
  const Eigen::Matrix3d& V = svd.matrixV();
  Eigen::Vector3d d(1, 1, (V * U.transpose()).determinant());   // reflection correction
  Eigen::Matrix3d R = V * d.asDiagonal() * U.transpose();
  Eigen::Vector3d t = m2 - R * m1;
  identity(pose);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) pose[4 * r + c] = static_cast<float>(R(r, c));
    pose[4 * r + 3] = static_cast<float>(t[r]);
  }
}

void ego_poses(const float* coor_s, const float* weighted_t, const float* weights, const bool* valid, float* poses) {
  identity(poses);
  for (int i = 0; i < kEgoPairs; ++i) {
    float* p = poses + 16 * (i + 1);
    const size_t o = size_t(i) * kEgoPoints;
    if (valid[i]) weighted_kabsch(coor_s + 3 * o, weighted_t + 3 * o, weights + o, kEgoPoints, p);
    else identity(p);
  }
}

void rigid_inverse(const float* pose, float* inv) {
  Eigen::Matrix4d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m(r, c) = pose[4 * r + c];
  Eigen::Matrix4d mi = m.inverse();   // general inverse, like torch.linalg.inv in the original
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) inv[4 * r + c] = static_cast<float>(mi(r, c));
}

}  // namespace pcacc
