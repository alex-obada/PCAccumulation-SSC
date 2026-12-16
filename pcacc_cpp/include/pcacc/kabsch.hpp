#pragma once
// Module 5, after the ego_ot engine: weighted Kabsch on the CPU (Eigen), one pose per pair.
// Same math as toolbox/register_utils.kabsch_transformation_estimation:
//   w = weights / (sum + 1e-7); centroids x1_mean, x2_mean (also divided by sum(w) + 1e-7);
//   cov = (x1 - x1_mean)^T diag(w) (x2 - x2_mean) = U S V^T; R = V diag(1, 1, det(V U^T)) U^T;
//   t = x2_mean - R x1_mean.
// Computed in double (the original: float32 SVD on the GPU); poses agree within ~1e-6.

namespace pcacc {

// x1, x2: [n, 3], w: [n] -> pose [4, 4] row-major mapping x1 onto x2
void weighted_kabsch(const float* x1, const float* x2, const float* w, int n, float* pose);

// The 4 pairs of ego_ot (coor_s [4, 1024, 3], weighted_t [4, 1024, 3], weights [4, 1024], host) ->
// poses [kT, 4, 4]: pose 0 = identity (anchor), pose i+1 = pair i (sweep i+1 -> anchor). A pair whose
// source or target had no background candidate (valid[i] = false) gets the identity.
void ego_poses(const float* coor_s, const float* weighted_t, const float* weights, const bool* valid, float* poses);

// 4x4 row-major inverse of a rigid transform [R t; 0 1]
void rigid_inverse(const float* pose, float* inv);

}  // namespace pcacc
