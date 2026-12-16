#pragma once
// Module order, GPU buffers (allocated once, at the maximum frame size) and the CUDA stream.
//
// h2d -> preprocess -> voxelize -> pillar_enc (PFN features, pfn_a/b/c engines, BEV scatter) -> backbone
// -> ego_motion (sampling, ego_ot engine, Kabsch) -> motion_seg (warp grids, foreground points, stpn engine)
// -> cluster (DBSCAN). Stage names = benchmarks/bench_v0.py. Without TensorRT only the CUDA stages up to
// the PFN features run.
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pcacc/config.hpp"
#include "pcacc/cuda_utils.hpp"
#include "pcacc/modules.hpp"
#include "pcacc/pointcloud_io.hpp"
#ifdef PCACC_WITH_TENSORRT
#include "pcacc/networks.hpp"
#endif

namespace pcacc {

struct StageTime {
  std::string stage;   // same names as benchmarks/bench_v0.py
  float ms;
};

struct FrameResult {
  int n_raw = 0, n_points = 0, n_pillars = 0;
  int n_fg = 0;              // foreground points (STPN runs on them when there are more than 15)
  int n_moving = 0, n_objects = 0;
  float poses[kT * 16] = {}; // estimated ego poses, sweep t -> anchor, row-major 4x4
  std::vector<StageTime> times;
  float e2e_ms() const;
};

class Pipeline {
 public:
#ifdef PCACC_WITH_TENSORRT
  Pipeline(int max_raw_points, const std::string& models_dir, Precision precision);
#else
  explicit Pipeline(int max_raw_points);
#endif
  ~Pipeline();
  FrameResult run(const Frame& f);

#ifdef PCACC_WITH_TENSORRT
  // Tests: use these candidate positions for the ego-motion sampling instead of a random draw
  // ([2][4][1024]: sources, then targets; the reference's replayed torch.randperm). Empty = random.
  void set_ego_replay(std::vector<int32_t> idx) { ego_replay_ = std::move(idx); }
  uint64_t seed = 0;   // random ego-motion sampling (deterministic for a given seed)
#endif

  // device outputs of the last run (valid until the next one)
  const float4* points() const { return points_.get(); }
  const Pillars& pillars() const { return pillars_; }
  const float* pfn_features() const { return feats_.get(); }
#ifdef PCACC_WITH_TENSORRT
  const float* pillar_feats() const { return pillar_feats_.get(); }   // [M, 32]
  const float* bev() const { return bev_.get(); }                      // [T, 32, H, W]
  const float* bev_feats() const { return bev_feats_.get(); }          // [T, 32, H, W]
  const float* fb_seg() const { return fb_seg_.get(); }                // [T, 2, H, W]
  const float* geo_feats() const { return geo_feats_.get(); }          // [T, 64, H, W]
  const float* occupancy() const { return occ_.get(); }                // [T, H, W]
  const float* mean_map() const { return mean_map_.get(); }            // [T, 3, H, W]
  const float* transformed() const { return transformed_.get(); }      // [N, 3] in the anchor frame
  const int* mos_label() const { return mos_label_.get(); }            // [N] 1 = moving
  const float* offset() const { return offset_full_.get(); }           // [N, 2]
  const int* inst_label() const { return inst_.get(); }                // [N] 0 = none, 1..K
#endif

 private:
  class Timer;
  int max_points_;
  cudaStream_t stream_{};
  DeviceBuffer<float4> raw_, points_;
  DeviceBuffer<float> mean_, feats_;
  Preprocessor pre_;
  Voxelizer vox_;
  Pillars pillars_{};
#ifdef PCACC_WITH_TENSORRT
  DeviceBuffer<float> pillar_feats_, bev_, occ_, mean_map_, bev_feats_, fb_seg_, geo_feats_;
  std::unique_ptr<PillarEncoder> pfn_;
  std::unique_ptr<Backbone> backbone_;
  // ego-motion
  EgoSampler sampler_;
  DeviceBuffer<float> ego_feats_s_, ego_feats_t_, ego_coor_s_, ego_coor_t_, ego_max_dist_, ego_wt_, ego_w_;
  std::unique_ptr<EgoOT> ego_ot_;
  std::vector<int32_t> ego_replay_;
  // motion segmentation
  PointSelector selector_;
  DeviceBuffer<float> grids_, transformed_, fg_points_, mos_, offset_, offset_full_;
  DeviceBuffer<int> fg_idx_, mos_label_, inst_;
  std::unique_ptr<Stpn> stpn_;
  // clustering
  Clusterer cluster_;
#endif
};

}  // namespace pcacc
