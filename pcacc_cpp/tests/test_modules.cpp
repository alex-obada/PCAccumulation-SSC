// Module tests: each one runs a single C++ module on the exact reference input of the original
// model (data/<frame>/ref/, written by pcacc_py/dump_reference.py) and compares the output.
//
//   test_modules <test> <data_dir> [models_dir]
//     test = preprocess | voxelize | pillar_mean | point_features | pillar_max_concat | bev
//            | kabsch | warp_grids | point_select | cluster
//            | pfn_engines | pillar_encoder | backbone | ego_ot | stpn | ego_sampling | pipeline (TensorRT builds only)
//            | all
//     models_dir (default: <data_dir>/../../models, i.e. data/frames -> models/) holds the .onnx files; engines are cached there.
// Exit code 0 = pass on every frame with a ref/ directory.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "pcacc/config.hpp"
#include "pcacc/cuda_utils.hpp"
#include "pcacc/kabsch.hpp"
#include "pcacc/modules.hpp"
#include "pcacc/pointcloud_io.hpp"
#ifdef PCACC_WITH_TENSORRT
#include "pcacc/networks.hpp"
#include "pcacc/pipeline.hpp"
#endif

namespace fs = std::filesystem;
using namespace pcacc;

namespace {

// ---------------------------------------------------------------- comparison helpers
struct Check {
  bool ok = true;
  void fail(const char* fmt, const std::string& what, double a = 0, double b = 0) {
    ok = false;
    std::printf("    FAIL %s: ", what.c_str());
    std::printf(fmt, a, b);
    std::printf("\n");
  }
};

// |a - b| <= atol + rtol * |b|, element-wise; prints the worst error
void expect_close(Check& ck, const std::string& what, const float* a, const float* b, size_t n,
                  double rtol = 1e-4, double atol = 1e-5) {
  double max_abs = 0, max_ref = 0;
  size_t bad = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = std::fabs(double(a[i]) - b[i]);
    max_abs = std::max(max_abs, d);
    max_ref = std::max(max_ref, std::fabs(double(b[i])));
    if (!(d <= atol + rtol * std::fabs(b[i]))) ++bad;
  }
  std::printf("    %-22s n=%-9zu max|diff| %.3g (max|ref| %.3g)  out of tol: %zu\n", what.c_str(), n, max_abs,
              max_ref, bad);
  if (bad) ck.fail("%g elements out of tolerance", what, double(bad));
}

// network outputs vs PyTorch (fp32): |a - b| <= 1e-4 * |b| + 1e-4 * max|b|
void expect_close_net(Check& ck, const std::string& what, const float* a, const float* b, size_t n) {
  double max_ref = 0;
  for (size_t i = 0; i < n; ++i) max_ref = std::max(max_ref, std::fabs(double(b[i])));
  expect_close(ck, what, a, b, n, 1e-4, 1e-4 * max_ref);
}

void expect_eq(Check& ck, const std::string& what, long long a, long long b) {
  if (a != b) ck.fail("%g != %g", what, double(a), double(b));
}

int key_of(int y, int x, int t) { return (t * kNy + y) * kNx + x; }

// adjusted Rand index of two labelings (partition agreement, independent of the label numbers)
double adjusted_rand(const int32_t* a, const int32_t* b, size_t n) {
  std::map<std::pair<int, int>, double> nij;
  std::map<int, double> ai, bj;
  for (size_t i = 0; i < n; ++i) ++nij[{a[i], b[i]}], ++ai[a[i]], ++bj[b[i]];
  auto c2 = [](double x) { return x * (x - 1) / 2; };
  double sij = 0, sa = 0, sb = 0;
  for (auto& [k, v] : nij) sij += c2(v);
  for (auto& [k, v] : ai) sa += c2(v);
  for (auto& [k, v] : bj) sb += c2(v);
  const double expected = sa * sb / c2(double(n)), max_index = (sa + sb) / 2;
  return max_index == expected ? 1.0 : (sij - expected) / (max_index - expected);
}

// labels: fraction identical + ARI; fails below the given thresholds
void expect_labels(Check& ck, const std::string& what, const int32_t* got, const int32_t* ref, size_t n,
                   double min_same, double min_ari) {
  size_t same = 0;
  int kg = 0, kr = 0;
  for (size_t i = 0; i < n; ++i) same += got[i] == ref[i], kg = std::max(kg, got[i]), kr = std::max(kr, ref[i]);
  const double frac = n ? double(same) / n : 1.0, ari = adjusted_rand(got, ref, n);
  std::printf("    %-22s n=%-9zu identical %.4f %%  ARI %.5f  (max label %d, ref %d)\n", what.c_str(), n, 100 * frac,
              ari, kg, kr);
  if (frac < min_same) ck.fail("identical %.4f %% < %.4f %%", what, 100 * frac, 100 * min_same);
  if (ari < min_ari) ck.fail("ARI %.5f < %.5f", what, ari, min_ari);
}

// estimated poses [5, 4, 4]: max translation / rotation-element difference
void expect_poses(Check& ck, const std::string& what, const float* got, const float* ref, int n, double max_t,
                  double max_r) {
  double dt = 0, dr = 0;
  for (int p = 0; p < n; ++p)
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) dr = std::max(dr, std::fabs(double(got[16 * p + 4 * r + c]) - ref[16 * p + 4 * r + c]));
      dt = std::max(dt, std::fabs(double(got[16 * p + 4 * r + 3]) - ref[16 * p + 4 * r + 3]));
    }
  std::printf("    %-22s max translation diff %.3g m, max rotation-element diff %.3g\n", what.c_str(), dt, dr);
  if (dt > max_t) ck.fail("translation diff %.3g m > %.3g m", what, dt, max_t);
  if (dr > max_r) ck.fail("rotation diff %.3g > %.3g", what, dr, max_r);
}

// ---------------------------------------------------------------- per-frame fixture
struct Ref {
  std::string dir;
  HostTensor t(const std::string& name) const { return read_bin(dir + "/ref/" + name + ".bin"); }
};

struct Gpu {
  cudaStream_t s{};
  Gpu() { CUDA_CHECK(cudaStreamCreate(&s)); }
  ~Gpu() { cudaStreamDestroy(s); }
};

// reference points [N, 3] + time [N] -> float4 points on the GPU
DeviceBuffer<float4> upload_ref_points(const Ref& r, int& n, cudaStream_t s) {
  HostTensor p = read_bin(r.dir + "/ref/points.bin", DType::F32, {-1, 3});
  HostTensor t = read_bin(r.dir + "/ref/time_indice.bin", DType::I32, {p.dim(0)});
  n = static_cast<int>(p.dim(0));
  std::vector<float4> h(n);
  for (int i = 0; i < n; ++i)
    h[i] = make_float4(p.as<float>()[3 * i], p.as<float>()[3 * i + 1], p.as<float>()[3 * i + 2],
                       float(t.as<int32_t>()[i]));
  DeviceBuffer<float4> d(std::max(n, 1));
  d.upload(h.data(), n, s);
  return d;
}

template <typename T>
DeviceBuffer<T> upload(const HostTensor& h, cudaStream_t s) {
  DeviceBuffer<T> d(std::max<int64_t>(h.numel(), 1));
  d.upload(h.as<T>(), h.numel(), s);
  return d;
}

// C++ pillar index for each reference pillar (matched by the (t, y, x) key)
std::vector<int> match_pillars(const HostTensor& ref_coords, const std::vector<int4>& cpp_coords) {
  std::map<int, int> cpp_of_key;
  for (size_t m = 0; m < cpp_coords.size(); ++m)
    cpp_of_key[key_of(cpp_coords[m].y, cpp_coords[m].z, cpp_coords[m].w)] = int(m);
  std::vector<int> out(ref_coords.dim(0), -1);
  const int32_t* c = ref_coords.as<int32_t>();
  for (int64_t r = 0; r < ref_coords.dim(0); ++r) {
    auto it = cpp_of_key.find(key_of(c[4 * r + 1], c[4 * r + 2], c[4 * r + 3]));
    if (it != cpp_of_key.end()) out[r] = it->second;
  }
  return out;
}

// reorder a per-pillar C++ tensor [M, C] into the reference numbering
std::vector<float> to_ref_order(const std::vector<float>& cpp, int ch, const std::vector<int>& match) {
  std::vector<float> out(match.size() * ch, NAN);
  for (size_t r = 0; r < match.size(); ++r)
    if (match[r] >= 0) std::copy_n(&cpp[size_t(match[r]) * ch], ch, &out[r * ch]);
  return out;
}

std::vector<int4> download_coords(const Pillars& p, cudaStream_t s) {
  std::vector<int4> h(p.num);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.coords, sizeof(int4) * p.num, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return h;
}

template <typename T>
std::vector<T> download(const T* d, size_t n, cudaStream_t s) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return h;
}

// ---------------------------------------------------------------- tests
void test_preprocess(const Ref& r, Check& ck) {
  Gpu g;
  Frame f = load_frame(r.dir);
  const int nr = int(f.num_points());
  DeviceBuffer<float4> raw(nr), out(nr);
  raw.upload(reinterpret_cast<const float4*>(f.xyzt.data()), nr, g.s);
  Preprocessor pre(nr);
  int n = pre.run(raw.get(), nr, out.get(), g.s);

  HostTensor rp = r.t("points"), rt = r.t("time_indice");
  expect_eq(ck, "N", n, rp.dim(0));
  std::printf("    raw %d -> N %d (ref %lld)\n", nr, n, (long long)rp.dim(0));
  if (n != rp.dim(0)) return;
  auto h = out.download(n, g.s);
  long long diff = 0;
  for (int i = 0; i < n; ++i) {
    const float* q = rp.as<float>() + 3 * i;
    diff += h[i].x != q[0] || h[i].y != q[1] || h[i].z != q[2] || int(h[i].w) != rt.as<int32_t>()[i];
  }
  expect_eq(ck, "points differing", diff, 0);
}

void test_voxelize(const Ref& r, Check& ck) {
  Gpu g;
  int n;
  auto pts = upload_ref_points(r, n, g.s);
  Voxelizer vox(n);
  Pillars p = vox.run(pts.get(), n, g.s);

  HostTensor rc = r.t("coordinates"), rp2v = r.t("p2v"), rnum = r.t("num_points");
  std::printf("    N %d -> M %d (ref %lld)\n", n, p.num, (long long)rc.dim(0));
  expect_eq(ck, "M", p.num, rc.dim(0));
  auto coords = download_coords(p, g.s);
  auto p2v = download(p.p2v, n, g.s);
  auto start = download(p.start, p.num + 1, g.s);

  // pillar set, as sorted keys
  std::vector<int> kc, kr;
  for (auto& c : coords) kc.push_back(key_of(c.y, c.z, c.w));
  const int32_t* c = rc.as<int32_t>();
  for (int64_t m = 0; m < rc.dim(0); ++m) kr.push_back(key_of(c[4 * m + 1], c[4 * m + 2], c[4 * m + 3]));
  std::sort(kr.begin(), kr.end());
  expect_eq(ck, "pillar keys sorted", std::is_sorted(kc.begin(), kc.end()), 1);
  expect_eq(ck, "pillar sets differ", kc != kr, 0);

  // same pillar for every point, same number of points per pillar
  long long wrong = 0, wrong_cnt = 0;
  for (int i = 0; i < n; ++i) {
    int pr = rp2v.as<int32_t>()[i], pc = p2v[i];
    wrong += pc < 0 || key_of(coords[pc].y, coords[pc].z, coords[pc].w) !=
                           key_of(c[4 * pr + 1], c[4 * pr + 2], c[4 * pr + 3]);
  }
  auto match = match_pillars(rc, coords);
  for (int64_t m = 0; m < rc.dim(0); ++m)
    wrong_cnt += match[m] < 0 || start[match[m] + 1] - start[match[m]] != rnum.as<int32_t>()[m];
  expect_eq(ck, "points in wrong pillar", wrong, 0);
  expect_eq(ck, "pillars with wrong count", wrong_cnt, 0);
}

// shared setup for the pillar_ops tests: reference points voxelized by the C++ module
struct PillarFixture {
  Gpu g;
  int n = 0;
  DeviceBuffer<float4> pts;
  Voxelizer vox;
  Pillars p;
  std::vector<int> match;
  HostTensor ref_coords;
  explicit PillarFixture(const Ref& r)
      : pts(upload_ref_points(r, n, g.s)), vox(n), p(vox.run(pts.get(), n, g.s)), ref_coords(r.t("coordinates")) {
    match = match_pillars(ref_coords, download_coords(p, g.s));
  }
};

void test_pillar_mean(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  DeviceBuffer<float> mean(fx.p.num * 3);
  pillar_mean(fx.pts.get(), fx.p, mean.get(), fx.g.s);
  auto got = to_ref_order(mean.download(fx.p.num * 3, fx.g.s), 3, fx.match);
  HostTensor ref = r.t("pillar_mean");
  expect_close(ck, "pillar_mean", got.data(), ref.as<float>(), ref.numel());
}

void test_point_features(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  DeviceBuffer<float> mean(fx.p.num * 3), feats(size_t(fx.n) * kPfnIn);
  pillar_mean(fx.pts.get(), fx.p, mean.get(), fx.g.s);
  point_features(fx.pts.get(), fx.n, fx.p, mean.get(), feats.get(), fx.g.s);
  auto got = feats.download(feats.size(), fx.g.s);
  HostTensor ref = r.t("pfn_a_in");
  expect_close(ck, "pfn_a_in", got.data(), ref.as<float>(), ref.numel());
}

void test_pillar_max_concat(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  const int n = fx.n, m = fx.p.num;
  DeviceBuffer<float> pmax(size_t(m) * kC), cat(size_t(n) * 2 * kC);
  for (auto [in, out] : {std::pair{"pfn_a_out", "pfn_b_in"}, std::pair{"pfn_b_out", "pfn_c_in"}}) {
    auto net = upload<float>(r.t(in), fx.g.s);
    pillar_max(net.get(), kC, fx.p, pmax.get(), fx.g.s);
    gather_concat(net.get(), pmax.get(), kC, n, fx.p, cat.get(), fx.g.s);
    HostTensor ref = r.t(out);
    auto got = cat.download(cat.size(), fx.g.s);
    expect_close(ck, out, got.data(), ref.as<float>(), ref.numel(), 0, 0);   // pure data movement: exact
  }
  auto net = upload<float>(r.t("pfn_c_out"), fx.g.s);
  pillar_max(net.get(), kC, fx.p, pmax.get(), fx.g.s);
  auto got = to_ref_order(pmax.download(pmax.size(), fx.g.s), kC, fx.match);
  HostTensor ref = r.t("pillar_feats");
  expect_close(ck, "pillar_feats", got.data(), ref.as<float>(), ref.numel(), 0, 0);
}

void test_bev(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  const int m = fx.p.num;
  constexpr size_t hw = size_t(kNy) * kNx;
  DeviceBuffer<float> pmax(size_t(m) * kC), mean(size_t(m) * 3), bev(kT * kC * hw), occ(kT * hw),
      mean_map(kT * 3 * hw);
  auto net = upload<float>(r.t("pfn_c_out"), fx.g.s);
  pillar_max(net.get(), kC, fx.p, pmax.get(), fx.g.s);
  pillar_mean(fx.pts.get(), fx.p, mean.get(), fx.g.s);
  scatter_bev(pmax.get(), mean.get(), fx.p, bev.get(), occ.get(), mean_map.get(), fx.g.s);
  HostTensor ref = r.t("bev");
  auto got = bev.download(bev.size(), fx.g.s);
  expect_close(ck, "bev", got.data(), ref.as<float>(), ref.numel(), 0, 0);
  auto o = occ.download(occ.size(), fx.g.s);
  long long n_occ = 0;
  for (float v : o) n_occ += v == 1.f;
  expect_eq(ck, "occupied cells != M", n_occ, m);
}


// weighted Kabsch on the exact ego_ot reference outputs
void test_kabsch(const Ref& r, Check& ck) {
  HostTensor cs = r.t("ego_coor_s"), wt = r.t("ego_weighted_t"), w = r.t("ego_weights");
  const bool valid[kEgoPairs] = {true, true, true, true};
  float poses[kT * 16];
  ego_poses(cs.as<float>(), wt.as<float>(), w.as<float>(), valid, poses);
  expect_poses(ck, "pair poses", poses + 16, r.t("ego_pair_poses").as<float>(), kEgoPairs, 1e-5, 1e-5);
  expect_poses(ck, "poses_est", poses, r.t("poses_est").as<float>(), kT, 1e-5, 1e-5);
}

void test_warp_grids(const Ref& r, Check& ck) {
  if (!fs::exists(r.dir + "/ref/stpn_grids.bin")) return;   // STPN did not run on this frame
  Gpu g;
  HostTensor poses = r.t("poses_est"), ref = r.t("stpn_grids");
  DeviceBuffer<float> grids(ref.numel());
  warp_grids(poses.as<float>(), grids.get(), g.s);
  auto got = grids.download(grids.size(), g.s);
  expect_close(ck, "grids", got.data(), ref.as<float>(), ref.numel(), 1e-5, 1e-6);
}

// reference points, poses and fb_seg -> the points STPN decodes (count, order, coordinates)
void test_point_select(const Ref& r, Check& ck) {
  if (!fs::exists(r.dir + "/ref/stpn_points.bin")) return;
  PillarFixture fx(r);
  auto seg = upload<float>(r.t("fb_seg"), fx.g.s);
  DeviceBuffer<float> tr(size_t(fx.n) * 3), fg(size_t(fx.n) * 3);
  DeviceBuffer<int> idx(fx.n);
  int k = PointSelector(fx.n).run(fx.pts.get(), fx.n, fx.p, seg.get(), r.t("poses_est").as<float>(), tr.get(),
                                  fg.get(), idx.get(), fx.g.s);
  HostTensor ref = r.t("stpn_points");
  expect_eq(ck, "K", k, ref.dim(0));
  std::printf("    K %d (ref %lld)\n", k, (long long)ref.dim(0));
  if (k != ref.dim(0)) return;
  auto got = fg.download(size_t(k) * 3, fx.g.s);
  expect_close(ck, "fg points", got.data(), ref.as<float>(), ref.numel(), 1e-6, 1e-5);
}

// reference motion labels and offsets -> instance labels (same partition as sklearn's DBSCAN)
void test_cluster(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  auto seg = upload<float>(r.t("fb_seg"), fx.g.s);
  auto mos = upload<int>(r.t("mos_label"), fx.g.s);
  auto off = upload<float>(r.t("offset_est"), fx.g.s);
  DeviceBuffer<float> tr(size_t(fx.n) * 3), fg(size_t(fx.n) * 3);
  DeviceBuffer<int> idx(fx.n), inst(fx.n);
  PointSelector(fx.n).run(fx.pts.get(), fx.n, fx.p, seg.get(), r.t("poses_est").as<float>(), tr.get(), fg.get(),
                          idx.get(), fx.g.s);
  Clusterer cl(fx.n);
  int k = cl.run(tr.get(), mos.get(), off.get(), fx.n, inst.get(), fx.g.s);
  std::printf("    moving %d -> %d voxels -> %d objects\n", cl.last_num_moving(), cl.last_num_voxels(), k);
  auto got = inst.download(fx.n, fx.g.s);
  HostTensor ref = r.t("inst_label");
  expect_labels(ck, "inst_label", got.data(), ref.as<int32_t>(), fx.n, 0.999, 0.999);
}

#ifdef PCACC_WITH_TENSORRT
// ---------------------------------------------------------------- TensorRT modules (strict fp32)
std::string g_models;

PillarEncoder& encoder() {
  static PillarEncoder e(g_models, Precision::FP32);
  return e;
}

Backbone& backbone() {
  static Backbone b(g_models, Precision::FP32);
  return b;
}

EgoOT& ego_ot() {
  static EgoOT e(g_models, Precision::FP32);
  return e;
}

Stpn& stpn() {
  static Stpn e(g_models, Precision::FP32);
  return e;
}

// each engine on its exact reference input
void test_pfn_engines(const Ref& r, Check& ck) {
  Gpu g;
  PillarEncoder& enc = encoder();
  for (auto [e, name] : {std::pair{&enc.a, "pfn_a"}, std::pair{&enc.b, "pfn_b"}, std::pair{&enc.c, "pfn_c"}}) {
    HostTensor in = r.t(std::string(name) + "_in"), ref = r.t(std::string(name) + "_out");
    auto d_in = upload<float>(in, g.s);
    DeviceBuffer<float> out(ref.numel());
    PillarEncoder::run_engine(*e, d_in.get(), int(in.dim(0)), out.get(), g.s);
    auto got = out.download(out.size(), g.s);
    expect_close_net(ck, std::string(name) + "_out", got.data(), ref.as<float>(), ref.numel());
  }
}

// pfn_a_in -> pfn_a/b/c with the C++ pillar max / concat kernels in between -> pillar features
void test_pillar_encoder(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  auto feats = upload<float>(r.t("pfn_a_in"), fx.g.s);
  DeviceBuffer<float> pf(size_t(fx.p.num) * kC);
  encoder().run(feats.get(), fx.n, fx.p, pf.get(), fx.g.s);
  auto got = to_ref_order(pf.download(pf.size(), fx.g.s), kC, fx.match);
  HostTensor ref = r.t("pillar_feats");
  expect_close_net(ck, "pillar_feats", got.data(), ref.as<float>(), ref.numel());
}

void test_backbone(const Ref& r, Check& ck) {
  Gpu g;
  constexpr size_t hw = size_t(kNy) * kNx;
  auto bev = upload<float>(r.t("bev"), g.s);
  DeviceBuffer<float> feats(kT * kC * hw), seg(kT * kSegC * hw), geo(kT * kGeoC * hw);
  backbone().run(bev.get(), feats.get(), seg.get(), geo.get(), g.s);
  HostTensor ref = r.t("fb_seg");
  auto got = seg.download(seg.size(), g.s);
  expect_close_net(ck, "fb_seg", got.data(), ref.as<float>(), ref.numel());
  // background / foreground decision per cell (what ego-motion and the point selection use)
  const float* rf = ref.as<float>();
  size_t same = 0;
  for (int t = 0; t < kT; ++t)
    for (size_t i = 0; i < hw; ++i) {
      const size_t b0 = (size_t(t) * kSegC) * hw + i, b1 = b0 + hw;
      same += (got[b1] > got[b0]) == (rf[b1] > rf[b0]);
    }
  const double agree = double(same) / (kT * hw);
  std::printf("    fb_seg argmax agreement %.5f %%\n", 100 * agree);
  if (agree < 0.9999) ck.fail("argmax agreement %.5f %% < 99.99 %%", "fb_seg", 100 * agree);
}

// the 4 pairs as sampled by the original (ego_idx_* replayed torch.randperm)
void test_ego_ot(const Ref& r, Check& ck) {
  Gpu g;
  auto fs = upload<float>(r.t("ego_feats_s"), g.s), ft = upload<float>(r.t("ego_feats_t"), g.s);
  auto cs = upload<float>(r.t("ego_coor_s"), g.s), ct = upload<float>(r.t("ego_coor_t"), g.s);
  auto md = upload<float>(r.t("ego_max_dist"), g.s);
  DeviceBuffer<float> wt(size_t(kEgoPairs) * kEgoPoints * 3), w(size_t(kEgoPairs) * kEgoPoints);
  ego_ot().run(fs.get(), ft.get(), cs.get(), ct.get(), md.get(), wt.get(), w.get(), g.s);
  HostTensor rw = r.t("ego_weights"), rwt = r.t("ego_weighted_t");
  auto got_w = w.download(w.size(), g.s), got_wt = wt.download(wt.size(), g.s);
  expect_close_net(ck, "weights", got_w.data(), rw.as<float>(), rw.numel());
  expect_close_net(ck, "weighted_t", got_wt.data(), rwt.as<float>(), rwt.numel());
}

void test_stpn(const Ref& r, Check& ck) {
  Gpu g;
  HostTensor pts = r.t("stpn_points"), rmos = r.t("stpn_mos"), roff = r.t("stpn_offset");
  const int k = int(pts.dim(0));
  auto feats = upload<float>(r.t("stpn_bev_feats"), g.s), grids = upload<float>(r.t("stpn_grids"), g.s);
  auto d_pts = upload<float>(pts, g.s);
  DeviceBuffer<float> mos(size_t(k) * 2), off(size_t(k) * 2);
  stpn().run(feats.get(), grids.get(), d_pts.get(), k, mos.get(), off.get(), g.s);
  auto got_mos = mos.download(mos.size(), g.s), got_off = off.download(off.size(), g.s);
  std::printf("    K = %d foreground points\n", k);
  expect_close_net(ck, "mos", got_mos.data(), rmos.as<float>(), rmos.numel());
  expect_close_net(ck, "offset", got_off.data(), roff.as<float>(), roff.numel());
  // static / moving decision per point (what the clustering uses)
  const float* rm = rmos.as<float>();
  size_t same = 0;
  for (int i = 0; i < k; ++i) same += (got_mos[2 * i + 1] > got_mos[2 * i]) == (rm[2 * i + 1] > rm[2 * i]);
  const double agree = double(same) / k;
  std::printf("    mos argmax agreement %.5f %%\n", 100 * agree);
  if (agree < 0.999) ck.fail("argmax agreement %.5f %% < 99.9 %%", "mos", 100 * agree);

  // K > kStpnMaxPoints runs in chunks: tile the points past the limit, every copy must match the single run
  const int copies = kStpnMaxPoints / k + 1, kt = copies * k;
  std::vector<float> tiled(size_t(kt) * 3);
  for (int c = 0; c < copies; ++c) std::copy_n(pts.as<float>(), size_t(k) * 3, &tiled[size_t(c) * k * 3]);
  DeviceBuffer<float> d_tiled(tiled.size()), mos_t(size_t(kt) * 2), off_t(size_t(kt) * 2);
  d_tiled.upload(tiled.data(), tiled.size(), g.s);
  stpn().run(feats.get(), grids.get(), d_tiled.get(), kt, mos_t.get(), off_t.get(), g.s);
  auto all_mos = mos_t.download(mos_t.size(), g.s);
  std::vector<float> want(all_mos.size());
  for (int c = 0; c < copies; ++c) std::copy(got_mos.begin(), got_mos.end(), &want[size_t(c) * k * 2]);
  std::printf("    chunked run: K = %d (%d chunks)\n", kt, (kt + kStpnMaxPoints - 1) / kStpnMaxPoints);
  expect_close_net(ck, "mos chunked", all_mos.data(), want.data(), want.size());
}

// the reference's sampled positions [2][4][1024] (sources, then targets)
std::vector<int32_t> replay_indices(const Ref& r) {
  HostTensor s = r.t("ego_idx_s"), t = r.t("ego_idx_t");
  std::vector<int32_t> idx(s.as<int32_t>(), s.as<int32_t>() + s.numel());
  idx.insert(idx.end(), t.as<int32_t>(), t.as<int32_t>() + t.numel());
  return idx;
}

// background candidates + gather with the replayed draws -> the exact ego_ot inputs of the original
void test_ego_sampling(const Ref& r, Check& ck) {
  PillarFixture fx(r);
  constexpr size_t hw = size_t(kNy) * kNx;
  const int m = fx.p.num;
  DeviceBuffer<float> pmax(size_t(m) * kC), mean(size_t(m) * 3), bev(kT * kC * hw), occ(kT * hw),
      mean_map(kT * 3 * hw), feats(kT * kC * hw), seg_cpp(kT * kSegC * hw), geo(kT * kGeoC * hw);
  auto net = upload<float>(r.t("pfn_c_out"), fx.g.s);
  pillar_max(net.get(), kC, fx.p, pmax.get(), fx.g.s);
  pillar_mean(fx.pts.get(), fx.p, mean.get(), fx.g.s);
  scatter_bev(pmax.get(), mean.get(), fx.p, bev.get(), occ.get(), mean_map.get(), fx.g.s);
  auto ref_bev = upload<float>(r.t("bev"), fx.g.s);
  backbone().run(ref_bev.get(), feats.get(), seg_cpp.get(), geo.get(), fx.g.s);   // geo_feats
  auto seg = upload<float>(r.t("fb_seg"), fx.g.s);

  const size_t pairs = size_t(kEgoPairs) * kEgoPoints;
  DeviceBuffer<float> fs(pairs * kGeoC), ft(pairs * kGeoC), cs(pairs * 3), ct(pairs * 3);
  auto idx = replay_indices(r);
  int counts[kT];
  EgoSampler().run(occ.get(), seg.get(), geo.get(), mean_map.get(), 0, idx.data(),
                   EgoInputs{fs.get(), ft.get(), cs.get(), ct.get()}, counts, fx.g.s);
  std::printf("    background candidates per sweep: %d %d %d %d %d\n", counts[0], counts[1], counts[2], counts[3],
              counts[4]);
  for (auto [buf, name, net_tol] : {std::tuple{&cs, "ego_coor_s", false}, std::tuple{&ct, "ego_coor_t", false},
                                    std::tuple{&fs, "ego_feats_s", true}, std::tuple{&ft, "ego_feats_t", true}}) {
    HostTensor ref = r.t(name);
    auto got = buf->download(buf->size(), fx.g.s);
    if (net_tol) expect_close_net(ck, name, got.data(), ref.as<float>(), ref.numel());
    else expect_close(ck, name, got.data(), ref.as<float>(), ref.numel());
  }
}

// the whole pipeline on the raw frame, ego-motion draws replayed: poses, motion and instance labels
void test_pipeline(const Ref& r, Check& ck) {
  static Pipeline pipe(1 << 20, g_models, Precision::FP32);
  Frame f = load_frame(r.dir);
  pipe.set_ego_replay(replay_indices(r));
  FrameResult res = pipe.run(f);
  pipe.set_ego_replay({});
  const int n = res.n_points;
  std::printf("    N %d  fg %d  moving %d  objects %d  e2e %.1f ms\n", n, res.n_fg, res.n_moving, res.n_objects,
              res.e2e_ms());
  HostTensor rmos = r.t("mos_label"), rinst = r.t("inst_label");
  expect_eq(ck, "N", n, rmos.dim(0));
  if (n != rmos.dim(0)) return;
  expect_poses(ck, "poses", res.poses, r.t("poses_est").as<float>(), kT, 0.01, 1e-3);   // within 1 cm
  std::vector<int32_t> mos(n), inst(n);
  CUDA_CHECK(cudaMemcpy(mos.data(), pipe.mos_label(), sizeof(int) * n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(inst.data(), pipe.inst_label(), sizeof(int) * n, cudaMemcpyDeviceToHost));
  expect_labels(ck, "mos_label", mos.data(), rmos.as<int32_t>(), n, 0.99, 0.0);
  expect_labels(ck, "inst_label", inst.data(), rinst.as<int32_t>(), n, 0.99, 0.99);
}
#endif

const std::map<std::string, std::function<void(const Ref&, Check&)>> kTests = {
    {"preprocess", test_preprocess},         {"voxelize", test_voxelize},
    {"pillar_mean", test_pillar_mean},       {"point_features", test_point_features},
    {"pillar_max_concat", test_pillar_max_concat}, {"bev", test_bev},
    {"kabsch", test_kabsch},                 {"warp_grids", test_warp_grids},
    {"point_select", test_point_select},     {"cluster", test_cluster},
#ifdef PCACC_WITH_TENSORRT
    {"pfn_engines", test_pfn_engines},       {"pillar_encoder", test_pillar_encoder},
    {"backbone", test_backbone},             {"ego_ot", test_ego_ot},
    {"stpn", test_stpn},                     {"ego_sampling", test_ego_sampling},
    {"pipeline", test_pipeline},
#endif
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: %s <test|all> <data_dir> [models_dir]\ntests:", argv[0]);
    for (auto& [k, _] : kTests) std::printf(" %s", k.c_str());
    std::printf("\n");
    return 2;
  }
  std::string which = argv[1], data = argv[2];
#ifdef PCACC_WITH_TENSORRT
  g_models = argc > 3 ? argv[3] : data + "/../../models";
#endif
  std::vector<Ref> refs;
  for (auto& d : list_frames(data))
    if (fs::is_directory(d + "/ref")) refs.push_back({d});
  if (refs.empty()) {
    std::printf("no frames with ref/ in %s (run pcacc_py/dump_reference.sh)\n", data.c_str());
    return 1;
  }
  bool all_ok = true;
  for (auto& [name, fn] : kTests) {
    if (which != "all" && which != name) continue;
    for (auto& r : refs) {
      std::printf("[%s] %s\n", name.c_str(), fs::path(r.dir).filename().c_str());
      Check ck;
      try {
        fn(r, ck);
      } catch (const std::exception& e) {
        std::printf("    FAIL exception: %s\n", e.what());
        ck.ok = false;
      }
      std::printf("    %s\n", ck.ok ? "ok" : "FAILED");
      all_ok &= ck.ok;
    }
  }
  return all_ok ? 0 : 1;
}
