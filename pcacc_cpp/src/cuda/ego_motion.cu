// Module 5, before the ego_ot engine: background candidates, sampling and gathering of the 4 pairs
// (models/egomotion.py, EgoMotionHead.forward + sequence_pose_est_skip + pairwise_ego_motion_estimation).
//
//   flags[t, cell] = occupied && fb_seg argmax == 0     (one block never spans two sweeps)
//   cells = DeviceSelect::Flagged(0 .. T*H*W)           -> candidate lists of all sweeps, raster order
//   sampling s (0..3 = source sweep s+1, 4..7 = target sweep 0):
//     n > 1024: random subset = the 1024 smallest hash keys (one radix sort for all samplings)
//     n <= 1024: 0, 1, ..., n-1, n-1, ... (like the original's padding)
//   gather geo_feats / point-mean map at the chosen cells
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <algorithm>
#include <stdexcept>

#include "pcacc/config.hpp"
#include "pcacc/modules.hpp"

namespace pcacc {
namespace {

constexpr int kBlock = 256;
constexpr int kHW = kNy * kNx;
constexpr int kCells = kT * kHW;
constexpr int kS = EgoSampler::kSamplings;
static_assert(kHW % kBlock == 0, "a block must stay inside one sweep");
static_assert(kEgoPairs == 4, "4 source + 4 target samplings");

struct Segments {   // samplings that need a random draw, concatenated in sampling order
  int off[kS], len[kS];
};
struct SweepLists {
  int off[kT], count[kT];
};

__device__ __forceinline__ int sweep_of(int s) { return s < kEgoPairs ? s + 1 : 0; }

__device__ __forceinline__ uint32_t mix64(uint64_t x) {   // splitmix64 finalizer
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return static_cast<uint32_t>(x);
}

__global__ void flag_background(const float* __restrict__ occ, const float* __restrict__ fb_seg,
                                uint8_t* __restrict__ flags, int* __restrict__ counts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // grid covers kCells exactly
  int t = i / kHW, cell = i - t * kHW;
  const float* seg = fb_seg + static_cast<size_t>(t) * 2 * kHW + cell;
  // argmax over 2 channels, first index on ties (torch.max): background unless fg > bg
  bool bg = occ[i] > 0.f && !(seg[kHW] > seg[0]);
  flags[i] = bg;
  int n = __syncthreads_count(bg);
  if (threadIdx.x == 0 && n) atomicAdd(&counts[t], n);
}

__global__ void random_keys(Segments sg, int total, uint64_t seed, uint64_t* __restrict__ keys,
                            int* __restrict__ vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int s = 0;
  while (s < kS - 1 && (sg.len[s] == 0 || i >= sg.off[s] + sg.len[s])) ++s;
  int pos = i - sg.off[s];
  uint32_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + (static_cast<uint64_t>(s) << 32) + static_cast<uint32_t>(pos));
  keys[i] = (static_cast<uint64_t>(s) << 32) | h;   // sorted by sampling, then randomly inside it
  vals[i] = pos;
}

__global__ void choose(Segments sg, SweepLists sw, const int* __restrict__ sorted_vals, int* __restrict__ idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kS * kEgoPoints) return;
  int s = i / kEgoPoints, k = i - s * kEgoPoints;
  int n = sw.count[sweep_of(s)];
  idx[i] = n > kEgoPoints ? sorted_vals[sg.off[s] + k] : (n > 0 ? min(k, n - 1) : -1);
}

__global__ void gather(SweepLists sw, const int* __restrict__ cells, const int* __restrict__ idx,
                       const float* __restrict__ geo, const float* __restrict__ mean_map, EgoInputs out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kS * kEgoPoints) return;
  int s = i / kEgoPoints, k = i - s * kEgoPoints;
  int t = sweep_of(s), pair = s % kEgoPairs, pos = idx[i];
  int cell = pos >= 0 ? cells[sw.off[t] + pos] - t * kHW : -1;
  size_t row = static_cast<size_t>(pair) * kEgoPoints + k;
  float* f = (s < kEgoPairs ? out.feats_s : out.feats_t) + row * kGeoC;
  float* c = (s < kEgoPairs ? out.coor_s : out.coor_t) + row * 3;
  for (int ch = 0; ch < kGeoC; ++ch) f[ch] = cell >= 0 ? geo[(static_cast<size_t>(t) * kGeoC + ch) * kHW + cell] : 0.f;
  for (int d = 0; d < 3; ++d) c[d] = cell >= 0 ? mean_map[(static_cast<size_t>(t) * 3 + d) * kHW + cell] : 0.f;
}

}  // namespace

EgoSampler::EgoSampler()
    : cells_(kCells), counts_(kT), idx_(kS * kEgoPoints), seg_vals_(size_t(kS) * kHW),
      seg_vals_sorted_(size_t(kS) * kHW), seg_keys_(size_t(kS) * kHW), seg_keys_sorted_(size_t(kS) * kHW),
      flags_(kCells), n_sel_(1) {
  size_t sel_bytes = 0, sort_bytes = 0;
  CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, sel_bytes, cub::CountingInputIterator<int>(0), (uint8_t*)nullptr,
                                        (int*)nullptr, (int*)nullptr, kCells));
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, (uint64_t*)nullptr, (uint64_t*)nullptr,
                                             (int*)nullptr, (int*)nullptr, kS * kHW, 0, 35));
  temp_.reset(std::max(sel_bytes, sort_bytes));
}

void EgoSampler::run(const float* occ, const float* fb_seg, const float* geo_feats, const float* mean_map,
                     uint64_t seed, const int32_t* replay_idx, const EgoInputs& out, int* counts, cudaStream_t s) {
  // candidate lists
  CUDA_CHECK(cudaMemsetAsync(counts_.get(), 0, sizeof(int) * kT, s));
  flag_background<<<kCells / kBlock, kBlock, 0, s>>>(occ, fb_seg, flags_.get(), counts_.get());
  size_t bytes = temp_.size();
  CUDA_CHECK(cub::DeviceSelect::Flagged(temp_.get(), bytes, cub::CountingInputIterator<int>(0), flags_.get(),
                                        cells_.get(), n_sel_.get(), kCells, s));
  CUDA_CHECK(cudaMemcpyAsync(counts, counts_.get(), sizeof(int) * kT, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));

  SweepLists sw{};
  for (int t = 0, o = 0; t < kT; o += counts[t], ++t) sw.off[t] = o, sw.count[t] = counts[t];

  // sampled positions in the candidate lists
  Segments sg{};
  int total = 0;
  for (int k = 0; k < kS; ++k) {
    int n = counts[k < kEgoPairs ? k + 1 : 0];
    sg.off[k] = total;
    sg.len[k] = (!replay_idx && n > kEgoPoints) ? n : 0;
    total += sg.len[k];
  }
  if (replay_idx) {
    idx_.upload(replay_idx, size_t(kS) * kEgoPoints, s);
  } else {
    if (total > 0) {
      random_keys<<<div_up(total, kBlock), kBlock, 0, s>>>(sg, total, seed, seg_keys_.get(), seg_vals_.get());
      bytes = temp_.size();
      CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp_.get(), bytes, seg_keys_.get(), seg_keys_sorted_.get(),
                                                 seg_vals_.get(), seg_vals_sorted_.get(), total, 0, 35, s));
    }
    choose<<<div_up(kS * kEgoPoints, kBlock), kBlock, 0, s>>>(sg, sw, seg_vals_sorted_.get(), idx_.get());
  }
  gather<<<div_up(kS * kEgoPoints, kBlock), kBlock, 0, s>>>(sw, cells_.get(), idx_.get(), geo_feats, mean_map, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace pcacc
