#pragma once
// GPU modules of the pipeline. Every module allocates its buffers once, for a maximum number of
// points, and only runs asynchronously on the given stream, except where a size must come back to
// the CPU (N after preprocessing, M after voxelisation): those calls synchronize the stream.
//
// Point layout everywhere: float4 (x, y, z, t) with t = sweep index 0..4 stored as float.
#include <cuda_runtime.h>

#include <cstdint>

#include "pcacc/cuda_utils.hpp"

namespace pcacc {

// ---------------------------------------------------------------- preprocess.cu (module 0)
// Crop |x|, |y| < 32, -2 < z < 6 and ground removal z > 0.34, keeping the input order.
class Preprocessor {
 public:
  explicit Preprocessor(int max_points);
  // raw [n] -> out [N]; returns N (synchronizes).
  int run(const float4* raw, int n, float4* out, cudaStream_t s);

 private:
  int max_points_;
  DeviceBuffer<uint8_t> temp_;
  DeviceBuffer<int> d_count_;
};

// ---------------------------------------------------------------- voxelize.cu (module 1)
// points -> 4D pillars (x, y, t; z has a single cell). Pillars are numbered in increasing order
// of the key (t * Ny + y) * Nx + x, so the numbering differs from numba (first-seen order); the
// set of pillars and the point -> pillar assignment are the same.
struct Pillars {
  int num = 0;              // M
  const int4* coords;       // [M] (z, y, x, t), like `coordinates` in the original
  const int* p2v;           // [N] pillar of each point (-1 if outside the grid)
  const int* start;         // [M + 1] pillar m owns sorted_idx[start[m] .. start[m+1])
  const int* sorted_idx;    // [N] point indices grouped by pillar
};

class Voxelizer {
 public:
  explicit Voxelizer(int max_points);
  // returns the pillar view (synchronizes once to read M).
  Pillars run(const float4* points, int n, cudaStream_t s);

 private:
  int max_points_;
  DeviceBuffer<uint32_t> keys_, keys_sorted_;
  DeviceBuffer<int> idx_, idx_sorted_, head_scan_, p2v_, start_;
  DeviceBuffer<int4> coords_;
  DeviceBuffer<uint8_t> temp_;
};

// ---------------------------------------------------------------- pillar_ops.cu (modules 2-3)
// Per-pillar reductions loop over each pillar's points in sorted order: deterministic, no atomics,
// and correct for negative values (PFN outputs are not post-ReLU).

// mean xyz per pillar [M, 3]
void pillar_mean(const float4* points, const Pillars& p, float* mean, cudaStream_t s);

// the 9 normalized PFN input features per point [N, 9]: x, y, z, distance to pillar mean,
// offset to the pillar centre (x, y), first 8 / 36, then t / 5.
void point_features(const float4* points, int n, const Pillars& p, const float* mean, float* feats,
                    cudaStream_t s);

// max over each pillar's points: net [N, C] -> out [M, C]
void pillar_max(const float* net, int channels, const Pillars& p, float* out, cudaStream_t s);

// out [N, 2C] = cat(net, pmax[p2v]) (input of pfn_b / pfn_c)
void gather_concat(const float* net, const float* pmax, int channels, int n, const Pillars& p, float* out,
                   cudaStream_t s);

// BEV image [T, C, Ny, Nx] (backbone input) + occupancy [T, Ny, Nx] and point-mean map
// [T, 3, Ny, Nx] for ego-motion. Clears the maps first. occ / mean_map may be null.
void scatter_bev(const float* pillar_feats, const float* mean, const Pillars& p, float* bev, float* occ,
                 float* mean_map, cudaStream_t s);

// ---------------------------------------------------------------- ego_motion.cu (module 5, before ego_ot)
// Inputs of the ego_ot engine for the 4 pairs (source = sweep i+1, target = anchor sweep 0), as in
// EgoMotionHead: candidates = occupied BEV cells whose fb_seg argmax is background, in raster order
// (y * Nx + x); each pair draws 1024 of them per side (the anchor list is drawn again for every pair),
// or repeats the last one when there are fewer. Features = geo_feats, coordinates = point-mean map.
struct EgoInputs {             // device buffers, [kEgoPairs, kEgoPoints, ...]
  float* feats_s;              // [4, 1024, 64]
  float* feats_t;              // [4, 1024, 64]
  float* coor_s;               // [4, 1024, 3]
  float* coor_t;               // [4, 1024, 3]
};

class EgoSampler {
 public:
  EgoSampler();
  // Returns the number of candidates per sweep (synchronizes once). replay_idx (host, optional):
  // [2][4][1024] positions in the candidate lists (sources, then targets) to use instead of a random
  // draw, e.g. the reference's torch.randperm draws. seed: random draw, deterministic for a given seed.
  void run(const float* occ, const float* fb_seg, const float* geo_feats, const float* mean_map, uint64_t seed,
           const int32_t* replay_idx, const EgoInputs& out, int* counts, cudaStream_t s);   // counts: kT ints
  static constexpr int kSamplings = 2 * 4;   // 4 sources + 4 targets

 private:
  DeviceBuffer<int> cells_, counts_, idx_, seg_vals_, seg_vals_sorted_;
  DeviceBuffer<uint64_t> seg_keys_, seg_keys_sorted_;
  DeviceBuffer<uint8_t> flags_, temp_;
  DeviceBuffer<int> n_sel_;
};

// ---------------------------------------------------------------- warp.cu (modules 6-7, around stpn)
// Poses: host, row-major [kT][4][4], sweep t -> anchor frame (pose 0 = identity).

// warp grids of sweeps 1..T-1 [T-1, Ny, Nx, 2] (MotionNet.get_transformed_grid of inv(pose_t))
void warp_grids(const float* poses, float* grids, cudaStream_t s);

// Points of every sweep moved into the anchor frame, and the foreground points (fb_seg argmax of the
// point's pillar = 1) compacted in input order: the K points STPN decodes.
class PointSelector {
 public:
  explicit PointSelector(int max_points);
  // transformed [N, 3], fg_points [K, 3], fg_idx [K] (index of each one in the N points); returns K (synchronizes)
  int run(const float4* points, int n, const Pillars& p, const float* fb_seg, const float* poses, float* transformed,
          float* fg_points, int* fg_idx, cudaStream_t s);

 private:
  int max_points_;
  DeviceBuffer<uint8_t> flags_, temp_;
  DeviceBuffer<int> d_count_;
};

// STPN outputs of the K foreground points -> per point: mos_label [N] (1 = moving) and offset [N, 2];
// the other points are static with offset 0 (like full_mos / full_offset in MotionNet.forward).
void scatter_motion(const float* mos, const float* offset, const int* fg_idx, int k, int n, int* mos_label,
                    float* offset_full, cudaStream_t s);

// ---------------------------------------------------------------- dbscan.cu (module 8)
// Instance clustering of the moving points (models/cluster.py, use_offset = True):
//   moving points + predicted offset (x, y) -> voxel downsampling at 0.05 m (first point per voxel, voxels
//   in lexicographic (x, y, z) order like torchsparse's sparse_quantize) -> z = 0 -> DBSCAN (eps 0.4,
//   min_samples 5) -> drop clusters with < 15 points -> labels 1..K -> back to every moving point.
// Union-find links every core point to the smallest index of its component, which is the order in
// which sklearn discovers the clusters, and a border point joins its earliest cluster like in sklearn:
// the numbering matches the original except for points that round differently.
class Clusterer {
 public:
  explicit Clusterer(int max_points);
  // inst_label [N]: 0 = no object, 1..K; returns K (synchronizes)
  int run(const float* transformed, const int* mos_label, const float* offset, int n, int* inst_label,
          cudaStream_t s);
  int last_num_moving() const { return num_moving_; }   // moving points of the last run
  int last_num_voxels() const { return num_voxels_; }   // their downsampled representatives

 private:
  int max_points_, num_moving_ = 0, num_voxels_ = 0;
  DeviceBuffer<uint8_t> flags_, temp_;
  DeviceBuffer<int> moving_idx_, d_count_, order_, order_sorted_, head_, inverse_;
  DeviceBuffer<uint64_t> keys_, keys_sorted_;
  DeviceBuffer<float2> xy_, vxy_;
  DeviceBuffer<uint32_t> cell_keys_, cell_keys_sorted_, cell_unique_;
  DeviceBuffer<int> cell_vals_, cell_vals_sorted_, cell_start_, n_cells_;
  DeviceBuffer<int> nbr_count_, parent_, label_, size_, number_;
};

}  // namespace pcacc
