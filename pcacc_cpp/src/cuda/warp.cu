// Modules 6-7 around the stpn engine (models/motionnet.py): warp grids from the estimated poses
// (get_transformed_grid), points moved into the anchor frame (transform_points), foreground points
// for STPN (fb_est_per_point == 1) and the per-point outputs (full_mos / full_offset).
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <stdexcept>

#include "pcacc/config.hpp"
#include "pcacc/kabsch.hpp"
#include "pcacc/modules.hpp"

namespace pcacc {
namespace {

constexpr int kBlock = 256;
constexpr int kHW = kNy * kNx;

struct Rigid {   // rows 0..2 of a 4x4 pose
  float m[kT][12];
};
struct Planar {  // rows 0..1, columns 0, 1, 3 of the inverse poses of sweeps 1..T-1
  float m[kT - 1][6];
};

__global__ void grid_kernel(Planar inv, float2* __restrict__ grids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (kT - 1) * kHW) return;
  int t = i / kHW, cell = i - t * kHW, y = cell / kNx, x = cell - y * kNx;
  const float* p = inv.m[t];
  // world coordinate of the cell centre, then pose[:2, :2] @ g + pose[:2, 3], then to [-1, 1]
  float gx = (static_cast<float>(x) + 0.5f) * kVx + kXMin;
  float gy = (static_cast<float>(y) + 0.5f) * kVy + kYMin;
  float tx = p[0] * gx + p[1] * gy + p[2];
  float ty = p[3] * gx + p[4] * gy + p[5];
  grids[i] = make_float2(tx / fabsf(kXMin), ty / fabsf(kYMin));
}

__global__ void transform_kernel(const float4* __restrict__ pts, int n, const int* __restrict__ p2v,
                                 const int4* __restrict__ coords, const float* __restrict__ fb_seg, Rigid pose,
                                 float* __restrict__ out, uint8_t* __restrict__ fg) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 q = pts[i];
  const float* m = pose.m[static_cast<int>(q.w)];
  out[3 * i + 0] = m[0] * q.x + m[1] * q.y + m[2] * q.z + m[3];
  out[3 * i + 1] = m[4] * q.x + m[5] * q.y + m[6] * q.z + m[7];
  out[3 * i + 2] = m[8] * q.x + m[9] * q.y + m[10] * q.z + m[11];
  int v = p2v[i];
  bool f = false;
  if (v >= 0) {
    int4 c = coords[v];   // (z, y, x, t)
    const float* seg = fb_seg + static_cast<size_t>(c.w) * 2 * kHW + c.y * kNx + c.z;
    f = seg[kHW] > seg[0];   // argmax == 1 (first index on ties)
  }
  fg[i] = f;
}

__global__ void gather_points(const float* __restrict__ transformed, const int* __restrict__ idx, int k,
                              float* __restrict__ out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= k) return;
  int i = idx[j];
  out[3 * j + 0] = transformed[3 * i + 0];
  out[3 * j + 1] = transformed[3 * i + 1];
  out[3 * j + 2] = transformed[3 * i + 2];
}

__global__ void scatter_motion_kernel(const float* __restrict__ mos, const float* __restrict__ offset,
                                      const int* __restrict__ idx, int k, int* __restrict__ label,
                                      float* __restrict__ offset_full) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= k) return;
  int i = idx[j];
  label[i] = mos[2 * j + 1] > mos[2 * j];
  offset_full[2 * i + 0] = offset[2 * j + 0];
  offset_full[2 * i + 1] = offset[2 * j + 1];
}

}  // namespace

void warp_grids(const float* poses, float* grids, cudaStream_t s) {
  Planar inv{};
  for (int t = 1; t < kT; ++t) {
    float m[16];
    rigid_inverse(poses + 16 * t, m);
    float* p = inv.m[t - 1];
    p[0] = m[0], p[1] = m[1], p[2] = m[3], p[3] = m[4], p[4] = m[5], p[5] = m[7];
  }
  grid_kernel<<<div_up((kT - 1) * kHW, kBlock), kBlock, 0, s>>>(inv, reinterpret_cast<float2*>(grids));
  CUDA_CHECK(cudaGetLastError());
}

PointSelector::PointSelector(int max_points) : max_points_(max_points), flags_(max_points), d_count_(1) {
  size_t bytes = 0;
  CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, bytes, cub::CountingInputIterator<int>(0), (uint8_t*)nullptr,
                                        (int*)nullptr, (int*)nullptr, max_points));
  temp_.reset(bytes);
}

int PointSelector::run(const float4* points, int n, const Pillars& p, const float* fb_seg, const float* poses,
                       float* transformed, float* fg_points, int* fg_idx, cudaStream_t s) {
  if (n > max_points_) throw std::runtime_error("PointSelector: too many points");
  if (n == 0) return 0;
  Rigid r{};
  for (int t = 0; t < kT; ++t)
    for (int k = 0; k < 12; ++k) r.m[t][k] = poses[16 * t + k];
  transform_kernel<<<div_up(n, kBlock), kBlock, 0, s>>>(points, n, p.p2v, p.coords, fb_seg, r, transformed,
                                                        flags_.get());
  size_t bytes = temp_.size();
  CUDA_CHECK(cub::DeviceSelect::Flagged(temp_.get(), bytes, cub::CountingInputIterator<int>(0), flags_.get(), fg_idx,
                                        d_count_.get(), n, s));
  int k = 0;
  CUDA_CHECK(cudaMemcpyAsync(&k, d_count_.get(), sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (k > 0) gather_points<<<div_up(k, kBlock), kBlock, 0, s>>>(transformed, fg_idx, k, fg_points);
  CUDA_CHECK(cudaGetLastError());
  return k;
}

void scatter_motion(const float* mos, const float* offset, const int* fg_idx, int k, int n, int* mos_label,
                    float* offset_full, cudaStream_t s) {
  CUDA_CHECK(cudaMemsetAsync(mos_label, 0, sizeof(int) * n, s));
  CUDA_CHECK(cudaMemsetAsync(offset_full, 0, sizeof(float) * 2 * n, s));
  if (k > 0) scatter_motion_kernel<<<div_up(k, kBlock), kBlock, 0, s>>>(mos, offset, fg_idx, k, mos_label, offset_full);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace pcacc
