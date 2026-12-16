#include "pcacc/pipeline.hpp"

#include <algorithm>
#include <stdexcept>

#include "pcacc/config.hpp"
#include "pcacc/kabsch.hpp"

namespace pcacc {

float FrameResult::e2e_ms() const {
  float s = 0.f;
  for (auto& t : times) s += t.ms;
  return s;
}

// cudaEvent pairs on the pipeline stream, read once at the end of the frame
class Pipeline::Timer {
 public:
  explicit Timer(cudaStream_t s) : s_(s) {}
  ~Timer() {
    for (auto& m : marks_) cudaEventDestroy(m.second);
  }
  void mark(const char* stage) {
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(e, s_));
    marks_.emplace_back(stage, e);
  }
  std::vector<StageTime> read() {
    CUDA_CHECK(cudaStreamSynchronize(s_));
    std::vector<StageTime> out;
    for (size_t i = 1; i < marks_.size(); ++i) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, marks_[i - 1].second, marks_[i].second));
      out.push_back({marks_[i].first, ms});
    }
    return out;
  }

 private:
  cudaStream_t s_;
  std::vector<std::pair<std::string, cudaEvent_t>> marks_;
};

#ifdef PCACC_WITH_TENSORRT
Pipeline::Pipeline(int max_raw_points, const std::string& models_dir, Precision precision)
#else
Pipeline::Pipeline(int max_raw_points)
#endif
    : max_points_(max_raw_points), raw_(max_raw_points), points_(max_raw_points), mean_(size_t(max_raw_points) * 3),
      feats_(size_t(max_raw_points) * kPfnIn), pre_(max_raw_points), vox_(max_raw_points)
#ifdef PCACC_WITH_TENSORRT
      , selector_(max_raw_points)
#endif
{
  CUDA_CHECK(cudaStreamCreate(&stream_));
#ifdef PCACC_WITH_TENSORRT
  constexpr size_t hw = size_t(kNy) * kNx;
  const size_t max_pillars = std::min<size_t>(max_raw_points, kNumCells);
  pillar_feats_.reset(max_pillars * kC);
  bev_.reset(kT * kC * hw);
  occ_.reset(kT * hw);
  mean_map_.reset(kT * 3 * hw);
  bev_feats_.reset(kT * kC * hw);
  fb_seg_.reset(kT * kSegC * hw);
  geo_feats_.reset(kT * kGeoC * hw);
  pfn_ = std::make_unique<PillarEncoder>(models_dir, precision);
  backbone_ = std::make_unique<Backbone>(models_dir, precision);

  const size_t pairs = size_t(kEgoPairs) * kEgoPoints;
  ego_feats_s_.reset(pairs * kGeoC);
  ego_feats_t_.reset(pairs * kGeoC);
  ego_coor_s_.reset(pairs * 3);
  ego_coor_t_.reset(pairs * 3);
  ego_wt_.reset(pairs * 3);
  ego_w_.reset(pairs);
  float max_dist[kEgoPairs];
  for (int i = 0; i < kEgoPairs; ++i) max_dist[i] = float(i + 1) / kEgoFreq * kEgoMaxSpeed;
  ego_max_dist_.reset(kEgoPairs);
  ego_max_dist_.upload(max_dist, kEgoPairs, stream_);
  ego_ot_ = std::make_unique<EgoOT>(models_dir, precision);

  const size_t n = max_raw_points;
  grids_.reset((kT - 1) * hw * 2);
  transformed_.reset(n * 3);
  fg_points_.reset(n * 3);
  fg_idx_.reset(n);
  mos_.reset(n * 2);
  offset_.reset(n * 2);
  offset_full_.reset(n * 2);
  mos_label_.reset(n);
  stpn_ = std::make_unique<Stpn>(models_dir, precision);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
#endif
}

Pipeline::~Pipeline() { cudaStreamDestroy(stream_); }

FrameResult Pipeline::run(const Frame& f) {
  FrameResult r;
  r.n_raw = static_cast<int>(f.num_points());
  if (r.n_raw > max_points_) throw std::runtime_error("frame larger than the pipeline capacity");
  Timer tm(stream_);
  tm.mark("start");

  raw_.upload(reinterpret_cast<const float4*>(f.xyzt.data()), r.n_raw, stream_);
  tm.mark("h2d");

  r.n_points = pre_.run(raw_.get(), r.n_raw, points_.get(), stream_);
  tm.mark("preprocess");

  pillars_ = vox_.run(points_.get(), r.n_points, stream_);
  r.n_pillars = pillars_.num;
  tm.mark("voxelize");

  pillar_mean(points_.get(), pillars_, mean_.get(), stream_);
  point_features(points_.get(), r.n_points, pillars_, mean_.get(), feats_.get(), stream_);
#ifdef PCACC_WITH_TENSORRT
  pfn_->run(feats_.get(), r.n_points, pillars_, pillar_feats_.get(), stream_);
  scatter_bev(pillar_feats_.get(), mean_.get(), pillars_, bev_.get(), occ_.get(), mean_map_.get(), stream_);
#endif
  tm.mark("pillar_enc");

#ifdef PCACC_WITH_TENSORRT
  backbone_->run(bev_.get(), bev_feats_.get(), fb_seg_.get(), geo_feats_.get(), stream_);
  tm.mark("backbone");

  // ego-motion: background candidates + sampling -> ego_ot (4 pairs) -> weighted Kabsch on the CPU
  int counts[kT];
  EgoInputs ego{ego_feats_s_.get(), ego_feats_t_.get(), ego_coor_s_.get(), ego_coor_t_.get()};
  sampler_.run(occ_.get(), fb_seg_.get(), geo_feats_.get(), mean_map_.get(), seed,
               ego_replay_.empty() ? nullptr : ego_replay_.data(), ego, counts, stream_);
  ego_ot_->run(ego.feats_s, ego.feats_t, ego.coor_s, ego.coor_t, ego_max_dist_.get(), ego_wt_.get(), ego_w_.get(),
               stream_);
  auto coor_s = ego_coor_s_.download(ego_coor_s_.size(), stream_);
  auto wt = ego_wt_.download(ego_wt_.size(), stream_);
  auto w = ego_w_.download(ego_w_.size(), stream_);
  bool valid[kEgoPairs];
  for (int i = 0; i < kEgoPairs; ++i) valid[i] = counts[i + 1] > 0 && counts[0] > 0;
  ego_poses(coor_s.data(), wt.data(), w.data(), valid, r.poses);
  tm.mark("ego_motion");

  // motion segmentation: warp grids, points in the anchor frame, STPN on the foreground points
  warp_grids(r.poses, grids_.get(), stream_);
  int k = selector_.run(points_.get(), r.n_points, pillars_, fb_seg_.get(), r.poses, transformed_.get(),
                        fg_points_.get(), fg_idx_.get(), stream_);
  r.n_fg = k;
  if (k > kMinPoints) {
    stpn_->run(bev_feats_.get(), grids_.get(), fg_points_.get(), k, mos_.get(), offset_.get(), stream_);
  } else {
    k = 0;   // like the original: too few foreground points, everything static
  }
  scatter_motion(mos_.get(), offset_.get(), fg_idx_.get(), k, r.n_points, mos_label_.get(), offset_full_.get(),
                 stream_);
  tm.mark("motion_seg");
  {
    std::vector<int> mos(r.n_points);
    CUDA_CHECK(cudaMemcpyAsync(mos.data(), mos_label_.get(), sizeof(int) * mos.size(), cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    r.n_moving = int(std::count(mos.begin(), mos.end(), 1));
  }
#endif

  r.times = tm.read();
  return r;
}

}  // namespace pcacc
