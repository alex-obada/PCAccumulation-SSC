// Module 8: instance clustering of the moving points on the GPU (models/cluster.py with use_offset = True).
//
//   moving = compact(mos_label == 1)                         (in point order)
//   p      = transformed + (offset_x, offset_y, 0)
//   voxel  = round(p / 0.05) (float32, half to even like np.round); 64-bit key in lexicographic (x, y, z)
//            order = the order of np.unique(ravel_hash(...)) in torchsparse's sparse_quantize
//   stable radix sort -> one representative per voxel: its first moving point (np.unique's return_index)
//   DBSCAN in xy on the representatives (z = 0), eps 0.4, min_samples 5 (the point itself included),
//   distances in double like sklearn's KD-tree, on a grid of cells of side h = eps / sqrt(2) (sorted cell
//   keys + binary search; neighbours lie in the 5 x 5 cells around a point):
//     two points of one cell are always neighbours, so the core points of a cell form one clique
//     neighbour counts -> core points
//     union-find, always linking the larger root under the smaller one, so each cluster's root is its
//     smallest core index = the order in which sklearn starts its clusters. A core point only needs one
//     union per neighbouring cell (with any core of that cell within eps): the cell's cores are connected
//     anyway. This keeps the unions per point <= 25 however dense the neighbourhood is.
//     border point -> the neighbouring cluster with the smallest root (sklearn: first cluster to reach it)
//   drop clusters with < 15 representatives, number the rest 1..K in root order, map back to all points
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <algorithm>
#include <stdexcept>

#include "pcacc/config.hpp"
#include "pcacc/modules.hpp"

namespace pcacc {
namespace {

constexpr int kBlock = 256;
constexpr int64_t kKeyBias = 1 << 20;   // 21 bits per voxel coordinate (|q| < 2^20: |p| < 52 km)
constexpr int kCellBias = 1 << 15;
constexpr double kEps2 = kDbscanEps * kDbscanEps;
// slightly below eps / sqrt(2): two points of one cell are strictly closer than eps, despite rounding
constexpr double kCell = kDbscanEps * 0.70710678118654752 * (1 - 1e-9);
constexpr int kReach = 2;   // eps / kCell < 2: neighbours are at most 2 cells away

__global__ void flag_moving(const int* __restrict__ mos, int n, uint8_t* __restrict__ flags) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = mos[i] == 1;
}

__global__ void voxel_keys(const float* __restrict__ pts, const float* __restrict__ offset,
                           const int* __restrict__ moving, int m, uint64_t* __restrict__ keys,
                           int* __restrict__ order, float2* __restrict__ xy) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= m) return;
  int i = moving[j];
  float x = pts[3 * i] + offset[2 * i], y = pts[3 * i + 1] + offset[2 * i + 1], z = pts[3 * i + 2];
  int64_t qx = static_cast<int64_t>(rintf(x / kClusterVoxel));
  int64_t qy = static_cast<int64_t>(rintf(y / kClusterVoxel));
  int64_t qz = static_cast<int64_t>(rintf(z / kClusterVoxel));
  keys[j] = (static_cast<uint64_t>(qx + kKeyBias) << 42) | (static_cast<uint64_t>(qy + kKeyBias) << 21) |
            static_cast<uint64_t>(qz + kKeyBias);
  order[j] = j;
  xy[j] = make_float2(x, y);
}

__global__ void mark_heads(const uint64_t* __restrict__ keys, int m, int* __restrict__ head) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < m) head[p] = p == 0 || keys[p] != keys[p - 1];
}

__global__ void write_voxels(const int* __restrict__ sorted_order, const int* __restrict__ scan, int m,
                             const float2* __restrict__ xy, int* __restrict__ inverse, float2* __restrict__ vxy) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= m) return;
  int id = scan[p] - 1, j = sorted_order[p];
  inverse[j] = id;
  if (p == 0 || scan[p - 1] != scan[p]) vxy[id] = xy[j];   // first (smallest) moving point of the voxel
}

__device__ __forceinline__ int cell_coord(float v) { return static_cast<int>(floor(static_cast<double>(v) / kCell)); }
__device__ __forceinline__ uint32_t cell_key(int cx, int cy) {
  return (static_cast<uint32_t>(cx + kCellBias) << 16) | static_cast<uint32_t>(cy + kCellBias);
}

__global__ void cell_keys(const float2* __restrict__ vxy, int v, uint32_t* __restrict__ keys, int* __restrict__ vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v) return;
  keys[i] = cell_key(cell_coord(vxy[i].x), cell_coord(vxy[i].y));
  vals[i] = i;
}

__device__ __forceinline__ int lower_bound(const uint32_t* a, int n, uint32_t k) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (a[mid] < k) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ bool near(float2 a, float2 b) {
  double dx = static_cast<double>(a.x) - b.x, dy = static_cast<double>(a.y) - b.y;
  return dx * dx + dy * dy <= kEps2;
}

// calls f(begin, end, own) for the sorted range of each cell within reach of point i (own = i's cell)
template <typename F>
__device__ void for_cells(int i, const float2* vxy, const uint32_t* keys, int v, F f) {
  float2 q = vxy[i];
  int cx = cell_coord(q.x), cy = cell_coord(q.y);
  for (int dx = -kReach; dx <= kReach; ++dx)
    for (int dy = -kReach; dy <= kReach; ++dy) {
      uint32_t k = cell_key(cx + dx, cy + dy);
      int b = lower_bound(keys, v, k), e = b;
      while (e < v && keys[e] == k) ++e;
      if (e > b) f(b, e, dx == 0 && dy == 0);
    }
}

__device__ __forceinline__ bool is_core(const int* count, int u) { return count[u] >= kDbscanMinSamples; }

// first core point of sorted range [b, e) within eps of i (other than i), or -1
__device__ int core_within(int i, int b, int e, bool own, const float2* vxy, const int* vals, const int* count) {
  float2 q = vxy[i];
  for (int p = b; p < e; ++p) {
    int u = vals[p];
    if (u != i && is_core(count, u) && (own || near(q, vxy[u]))) return u;
  }
  return -1;
}

__global__ void count_neighbours(const float2* vxy, const uint32_t* keys, const int* vals, int v, int* count,
                                 int* parent) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v) return;
  float2 q = vxy[i];
  int c = 0;
  for_cells(i, vxy, keys, v, [&](int b, int e, bool own) {
    if (own) {
      c += e - b;   // all within eps, i itself included
    } else {
      for (int p = b; p < e; ++p) c += near(q, vxy[vals[p]]);
    }
  });
  count[i] = c;
  parent[i] = i;
}

__device__ int find_root(volatile int* parent, int x) {
  while (true) {
    int p = parent[x];
    if (p == x) return x;
    int gp = parent[p];
    if (gp != p) parent[x] = gp;   // path halving: gp is still an ancestor of x
    x = p;
  }
}

__device__ void unite(int* parent, int a, int b) {
  while (true) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a == b) return;
    if (a < b) {
      int t = a;
      a = b;
      b = t;
    }
    if (atomicCAS(&parent[a], a, b) == a) return;   // larger root under the smaller one
  }
}

__global__ void link_cores(const float2* vxy, const uint32_t* keys, const int* vals, int v, const int* count,
                           int* parent) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v || !is_core(count, i)) return;
  for_cells(i, vxy, keys, v, [&](int b, int e, bool own) {
    int u = core_within(i, b, e, own, vxy, vals, count);
    if (u >= 0) unite(parent, i, u);
  });
}

__global__ void label_cores(int v, const int* count, int* parent, int* label) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v) return;
  label[i] = is_core(count, i) ? find_root(parent, i) : -1;
}

// cores are labelled by label_cores before; all cores of one cell share their root
__global__ void label_borders(const float2* vxy, const uint32_t* keys, const int* vals, int v, const int* count,
                              int* label, int* size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v) return;
  int l = label[i];
  if (!is_core(count, i)) {
    int best = -1;
    for_cells(i, vxy, keys, v, [&](int b, int e, bool own) {
      int u = core_within(i, b, e, own, vxy, vals, count);
      if (u >= 0 && (best < 0 || label[u] < best)) best = label[u];
    });
    l = best;
    label[i] = l;
  }
  if (l >= 0) atomicAdd(&size[l], 1);
}

__global__ void keep_clusters(int v, const int* label, const int* size, int* number) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < v) number[i] = label[i] == i && size[i] >= kMinPoints;
}

__global__ void write_labels(const int* __restrict__ moving, const int* __restrict__ inverse, int m,
                             const int* __restrict__ label, const int* __restrict__ size,
                             const int* __restrict__ number, int* __restrict__ inst) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= m) return;
  int l = label[inverse[j]];
  inst[moving[j]] = (l >= 0 && size[l] >= kMinPoints) ? number[l] : 0;
}

}  // namespace

Clusterer::Clusterer(int max_points)
    : max_points_(max_points), flags_(max_points), moving_idx_(max_points), d_count_(1), order_(max_points),
      order_sorted_(max_points), head_(max_points), inverse_(max_points), keys_(max_points),
      keys_sorted_(max_points), xy_(max_points), vxy_(max_points), cell_keys_(max_points),
      cell_keys_sorted_(max_points), cell_vals_(max_points), cell_vals_sorted_(max_points),
      nbr_count_(max_points), parent_(max_points), label_(max_points), size_(max_points), number_(max_points) {
  size_t b[5] = {};
  CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b[0], cub::CountingInputIterator<int>(0), (uint8_t*)nullptr,
                                        (int*)nullptr, (int*)nullptr, max_points));
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b[1], (uint64_t*)nullptr, (uint64_t*)nullptr, (int*)nullptr,
                                             (int*)nullptr, max_points));
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b[2], (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr,
                                             (int*)nullptr, max_points));
  CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, b[3], (int*)nullptr, (int*)nullptr, max_points));
  temp_.reset(*std::max_element(b, b + 4));
}

int Clusterer::run(const float* transformed, const int* mos_label, const float* offset, int n, int* inst_label,
                   cudaStream_t s) {
  if (n > max_points_) throw std::runtime_error("Clusterer: too many points");
  num_moving_ = num_voxels_ = 0;
  if (n == 0) return 0;
  CUDA_CHECK(cudaMemsetAsync(inst_label, 0, sizeof(int) * n, s));
  // moving points
  flag_moving<<<div_up(n, kBlock), kBlock, 0, s>>>(mos_label, n, flags_.get());
  size_t bytes = temp_.size();
  CUDA_CHECK(cub::DeviceSelect::Flagged(temp_.get(), bytes, cub::CountingInputIterator<int>(0), flags_.get(),
                                        moving_idx_.get(), d_count_.get(), n, s));
  int m = 0;
  CUDA_CHECK(cudaMemcpyAsync(&m, d_count_.get(), sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  num_moving_ = m;
  if (m <= kMinPoints) return 0;

  // voxel downsampling
  const int G = div_up(m, kBlock);
  voxel_keys<<<G, kBlock, 0, s>>>(transformed, offset, moving_idx_.get(), m, keys_.get(), order_.get(), xy_.get());
  bytes = temp_.size();
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp_.get(), bytes, keys_.get(), keys_sorted_.get(), order_.get(),
                                             order_sorted_.get(), m, 0, 63, s));
  mark_heads<<<G, kBlock, 0, s>>>(keys_sorted_.get(), m, head_.get());
  bytes = temp_.size();
  CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp_.get(), bytes, head_.get(), head_.get(), m, s));
  write_voxels<<<G, kBlock, 0, s>>>(order_sorted_.get(), head_.get(), m, xy_.get(), inverse_.get(), vxy_.get());
  int v = 0;
  CUDA_CHECK(cudaMemcpyAsync(&v, head_.get() + m - 1, sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  num_voxels_ = v;

  // DBSCAN on the v representatives
  const int GV = div_up(v, kBlock);
  cell_keys<<<GV, kBlock, 0, s>>>(vxy_.get(), v, cell_keys_.get(), cell_vals_.get());
  bytes = temp_.size();
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp_.get(), bytes, cell_keys_.get(), cell_keys_sorted_.get(),
                                             cell_vals_.get(), cell_vals_sorted_.get(), v, 0, 32, s));
  const uint32_t* ck = cell_keys_sorted_.get();
  const int* cv = cell_vals_sorted_.get();
  count_neighbours<<<GV, kBlock, 0, s>>>(vxy_.get(), ck, cv, v, nbr_count_.get(), parent_.get());
  link_cores<<<GV, kBlock, 0, s>>>(vxy_.get(), ck, cv, v, nbr_count_.get(), parent_.get());
  label_cores<<<GV, kBlock, 0, s>>>(v, nbr_count_.get(), parent_.get(), label_.get());
  CUDA_CHECK(cudaMemsetAsync(size_.get(), 0, sizeof(int) * v, s));
  label_borders<<<GV, kBlock, 0, s>>>(vxy_.get(), ck, cv, v, nbr_count_.get(), label_.get(), size_.get());

  // keep clusters with >= 15 representatives, number them 1..K in root order
  keep_clusters<<<GV, kBlock, 0, s>>>(v, label_.get(), size_.get(), number_.get());
  bytes = temp_.size();
  CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp_.get(), bytes, number_.get(), number_.get(), v, s));
  write_labels<<<G, kBlock, 0, s>>>(moving_idx_.get(), inverse_.get(), m, label_.get(), size_.get(), number_.get(),
                                    inst_label);
  CUDA_CHECK(cudaGetLastError());
  int k = 0;
  CUDA_CHECK(cudaMemcpyAsync(&k, number_.get() + v - 1, sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return k;
}

}  // namespace pcacc
