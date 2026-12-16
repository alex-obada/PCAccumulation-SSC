#include "pcacc/benchmark.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#ifdef PCACC_WITH_TENSORRT
#include <NvInferVersion.h>
#endif

#include "pcacc/config.hpp"

namespace fs = std::filesystem;

namespace pcacc {
namespace {

std::string slug(const std::string& s) {   // like re.sub(r'[^A-Za-z0-9]+', '-', s).strip('-')
  std::string out;
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c))) out += c;
    else if (!out.empty() && out.back() != '-') out += '-';
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  return out;
}

// "000_0005" -> "000/0005", the frame id of the Python CSVs
std::string frame_id(const std::string& name) {
  std::string id = name;
  auto p = id.find('_');
  if (p != std::string::npos) id[p] = '/';
  return id;
}

std::string now_iso() {
  std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return buf;
}

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

std::string device_name() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  return std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
}

void save_outputs(const Pipeline& p, const FrameResult& r, const std::string& dir) {
  fs::create_directories(dir);
  const int n = r.n_points;
  std::vector<float4> pts(n);
  CUDA_CHECK(cudaMemcpy(pts.data(), p.points(), sizeof(float4) * n, cudaMemcpyDeviceToHost));
  std::vector<float> xyz(3 * size_t(n));
  std::vector<int32_t> t(n);
  for (int i = 0; i < n; ++i) {
    xyz[3 * i] = pts[i].x, xyz[3 * i + 1] = pts[i].y, xyz[3 * i + 2] = pts[i].z;
    t[i] = static_cast<int32_t>(pts[i].w);
  }
  write_bin(dir + "/points.bin", xyz, {n, 3});
  write_bin(dir + "/time_indice.bin", t, {n});
#ifdef PCACC_WITH_TENSORRT
  write_bin(dir + "/poses.bin", std::vector<float>(r.poses, r.poses + kT * 16), {kT, 4, 4});
  std::vector<int32_t> lab(n);
  CUDA_CHECK(cudaMemcpy(lab.data(), p.mos_label(), sizeof(int) * n, cudaMemcpyDeviceToHost));
  write_bin(dir + "/mos_label.bin", lab, {n});
  CUDA_CHECK(cudaMemcpy(lab.data(), p.inst_label(), sizeof(int) * n, cudaMemcpyDeviceToHost));
  write_bin(dir + "/inst_label.bin", lab, {n});
#endif
}

int run_benchmark(Pipeline& pipe, const std::vector<Frame>& frames, const BenchOptions& o) {
  using clock = std::chrono::steady_clock;
  const std::string dev = device_name();
  const bool stream = !o.stream_dir.empty();
  const bool verbose = frames.size() * o.passes <= 20;   // one line per frame for short runs

  // warm-up: lazy CUDA / TensorRT initialisation, kernel loading, allocator
  const int nw = std::min<int>(std::max(o.warmup, 1), int(frames.size()));
  for (int i = 0; i < nw; ++i) pipe.run(frames[i]);
  std::printf("warm-up done (%d frames)\n", nw);

  struct Row {
    std::string frame, stage;
    int pass;
    double ms;
    int n_points, n_pillars, n_fg;
  };
  std::vector<Row> rows;
  std::vector<double> e2e_all;
  bool stopped = false;
  const auto t_bench = clock::now();

  for (int p = 0; p < o.passes && !stopped; ++p) {
    for (size_t i = 0; i < frames.size(); ++i) {
      const Frame& f = frames[i];
      const auto t0 = clock::now();
      FrameResult r = pipe.run(f);
      const double wall = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
      const std::string fid = frame_id(f.name);
      std::vector<StageTime> st = r.times;
      st.push_back({"e2e", r.e2e_ms()});
      st.push_back({"e2e_nosync", float(wall)});
      for (auto& s : st) rows.push_back({fid, s.stage, p, s.ms, r.n_points, r.n_pillars, r.n_fg});
      e2e_all.push_back(r.e2e_ms());

      // everything below is untimed
      if (p == 0 && !o.save_outputs.empty()) save_outputs(pipe, r, o.save_outputs + "/" + f.name);
      if (verbose || (i + 1) % 25 == 0 || i + 1 == frames.size()) {
        std::printf("  pass %d/%d  frame %zu/%zu  %s  N %d  fg %d  moving %d  objects %d  e2e %.1f ms\n", p + 1,
                    o.passes, i + 1, frames.size(), f.name.c_str(), r.n_points, r.n_fg, r.n_moving, r.n_objects,
                    r.e2e_ms());
      }
      if (stream) {
        save_outputs(pipe, r, o.stream_dir);
        std::printf("@frame fid=%s pass=%d passes=%d i=%zu n=%zu n_points=%d n_pillars=%d n_fg_points=%d", fid.c_str(),
                    p, o.passes, i, frames.size(), r.n_points, r.n_pillars, r.n_fg);
        for (auto& s : st) std::printf(" %s=%.3f", s.stage.c_str(), s.ms);
        std::printf("\n");
        std::fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line)) {   // the viewer side closed: stop early
          stopped = true;
          break;
        }
      }
    }
  }
  std::fflush(stdout);

  const double med = median(e2e_all);
  const double mean = e2e_all.empty() ? 0 : std::accumulate(e2e_all.begin(), e2e_all.end(), 0.0) / e2e_all.size();
  std::printf("%s %s | %s | %zu frames x %d passes: e2e median %.2f ms, %.2f FPS\n", o.variant.c_str(),
              o.precision.c_str(), dev.c_str(), frames.size(), o.passes, med, mean > 0 ? 1000.0 / mean : 0.0);

  if (!o.out_dir.empty()) {
    fs::create_directories(o.out_dir);
    const std::string base = o.out_dir + "/" + o.variant + "_" + o.precision + "_" + slug(dev);
    std::ofstream csv(base + ".csv");
    csv << "variant,device,precision,frame,pass,stage,ms,n_points,n_pillars,n_fg_points\n";
    char ms[32];
    for (auto& r : rows) {
      std::snprintf(ms, sizeof ms, "%.3f", r.ms);
      csv << o.variant << ',' << dev << ',' << o.precision << ',' << r.frame << ',' << r.pass << ',' << r.stage << ','
          << ms << ',' << r.n_points << ',' << r.n_pillars << ',' << r.n_fg << '\n';
    }
    int rt = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    std::ofstream meta(base + "_meta.json");
    meta << "{\n  \"variant\": \"" << o.variant << "\",\n  \"device\": \"" << dev << "\",\n  \"precision\": \""
         << o.precision << "\",\n  \"backend\": \"cpp\",\n  \"date\": \"" << now_iso() << "\",\n  \"cuda_runtime\": \""
         << rt / 1000 << '.' << (rt % 1000) / 10 << "\",\n";
#ifdef PCACC_WITH_TENSORRT
    meta << "  \"tensorrt\": \"" << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.' << NV_TENSORRT_PATCH << "\",\n";
#endif
    meta << "  \"frames\": " << frames.size() << ",\n  \"passes\": " << o.passes << ",\n  \"warmup\": " << nw
         << ",\n  \"stopped_early\": " << (stopped ? "true" : "false") << ",\n  \"benchmark_wall_s\": "
         << std::chrono::duration<double>(clock::now() - t_bench).count() << "\n}\n";
    std::printf("wrote %s.csv and %s_meta.json\n", base.c_str(), base.c_str());
  }
  std::printf("@done\n");
  std::fflush(stdout);
  return stopped ? 1 : 0;
}

}  // namespace pcacc
