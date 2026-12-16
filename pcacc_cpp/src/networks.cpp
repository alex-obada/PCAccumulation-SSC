#include "pcacc/networks.hpp"

#include <algorithm>
#include <stdexcept>

namespace pcacc {

namespace {

EngineSpec pfn_spec(const char* name, int in_ch, Precision p) {
  EngineSpec s;
  s.name = name;
  s.precision = p;
  s.dynamic = {{"features", dims({1, in_ch}), dims({kPfnOptPoints, in_ch}), dims({kMaxPoints, in_ch})}};
  return s;
}

}  // namespace

PillarEncoder::PillarEncoder(const std::string& models_dir, Precision p)
    : a(models_dir, pfn_spec("pfn_a", kPfnIn, p)),
      b(models_dir, pfn_spec("pfn_b", 2 * kC, p)),
      c(models_dir, pfn_spec("pfn_c", 2 * kC, p)),
      net_(size_t(kMaxPoints) * kC),
      cat_(size_t(kMaxPoints) * 2 * kC),
      pmax_(size_t(kMaxPoints) * kC) {}

void PillarEncoder::run_engine(TrtEngine& e, const float* in, int n, float* out, cudaStream_t s) {
  if (n < 1 || n > kMaxPoints) throw std::runtime_error(e.name() + ": point count outside the engine profile");
  const bool first = e.name() == "pfn_a";
  e.set_shape("features", dims({n, first ? kPfnIn : 2 * kC}));
  e.bind("features", const_cast<float*>(in));
  e.bind(e.name() == "pfn_c" ? "feats" : "net", out);
  e.enqueue(s);
}

void PillarEncoder::run(const float* features, int n, const Pillars& p, float* pillar_feats, cudaStream_t s) {
  run_engine(a, features, n, net_.get(), s);
  pillar_max(net_.get(), kC, p, pmax_.get(), s);
  gather_concat(net_.get(), pmax_.get(), kC, n, p, cat_.get(), s);
  run_engine(b, cat_.get(), n, net_.get(), s);
  pillar_max(net_.get(), kC, p, pmax_.get(), s);
  gather_concat(net_.get(), pmax_.get(), kC, n, p, cat_.get(), s);
  run_engine(c, cat_.get(), n, net_.get(), s);
  pillar_max(net_.get(), kC, p, pillar_feats, s);
}

Backbone::Backbone(const std::string& models_dir, Precision p) : engine(models_dir, EngineSpec{"backbone", p, {}}) {}

// ego_ot stays FP32 under FP16: the Sinkhorn affinity is precision-sensitive (exp of distances), the engine takes
// ~1.3 ms, and TensorRT 10.3 spent > 5 min of CPU building it in FP16 without finishing.
EgoOT::EgoOT(const std::string& models_dir, Precision p)
    : engine(models_dir, EngineSpec{"ego_ot", p == Precision::FP16 ? Precision::FP32 : p, {}}) {}

void EgoOT::run(const float* feats_s, const float* feats_t, const float* coor_s, const float* coor_t,
                const float* max_dist, float* weighted_t, float* weights, cudaStream_t s) {
  engine.bind("feats_s", const_cast<float*>(feats_s));
  engine.bind("feats_t", const_cast<float*>(feats_t));
  engine.bind("coor_s", const_cast<float*>(coor_s));
  engine.bind("coor_t", const_cast<float*>(coor_t));
  engine.bind("max_dist", const_cast<float*>(max_dist));
  engine.bind("weighted_t", weighted_t);
  engine.bind("weights", weights);
  engine.enqueue(s);
}

namespace {

EngineSpec stpn_spec(Precision p) {
  EngineSpec s;
  s.name = "stpn";
  s.precision = p;
  s.dynamic = {{"points", dims({1, 3}), dims({kStpnOptPoints, 3}), dims({kStpnMaxPoints, 3})}};
  return s;
}

}  // namespace

Stpn::Stpn(const std::string& models_dir, Precision p) : engine(models_dir, stpn_spec(p)) {}

void Stpn::run(const float* bev_feats, const float* grids, const float* points, int k, float* mos, float* offset,
               cudaStream_t s) {
  // k = 0 (no foreground points): the caller skips STPN, like the original
  if (k < 1) throw std::runtime_error("stpn: no points");
  engine.bind("bev_feats", const_cast<float*>(bev_feats));
  engine.bind("grids", const_cast<float*>(grids));
  // one engine run per chunk of at most kStpnMaxPoints points (a single run on the selected frames)
  for (int i = 0; i < k; i += kStpnMaxPoints) {
    const int n = std::min(kStpnMaxPoints, k - i);
    engine.set_shape("points", dims({n, 3}));
    engine.bind("points", const_cast<float*>(points + size_t(i) * 3));
    engine.bind("mos", mos + size_t(i) * 2);
    engine.bind("offset", offset + size_t(i) * 2);
    engine.enqueue(s);
  }
}

void Backbone::run(const float* bev, float* bev_feats, float* fb_seg, float* geo_feats, cudaStream_t s) {
  engine.bind("bev", const_cast<float*>(bev));
  engine.bind("bev_feats", bev_feats);
  engine.bind("fb_seg", fb_seg);
  engine.bind("geo_feats", geo_feats);
  engine.enqueue(s);
}

}  // namespace pcacc
