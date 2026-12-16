// pcacc: reads the selected frames, runs the pipeline, prints / writes per-stage timings.
//
//   pcacc [--data dir] [--models dir] [--frame-list file] [--precision fp32|tf32|fp16] [--frames k] [--passes p]
//         [--warmup w] [--variant name] [--out-dir dir] [--save-outputs dir] [--stream dir]
//     --data          frame directories from pcacc_py/dump_reference.py (default: <repo>/data/frames)
//     --models        .onnx folder; built engines are cached there (default: <repo>/models)
//                     (<repo> = two levels above the executable, i.e. pcacc_cpp/build/..)
//     --frame-list    frame names to run, one per line (default: <data>/frames.txt)
//     --precision     TensorRT precision (default fp32 = strict fp32, TF32 off)
//     --frames        run only the first k frames
//     --passes        timed passes over the frames (default 1); --warmup untimed frames first (default 3)
//     --variant       name in the CSV (default V1)
//     --out-dir       write <variant>_<precision>_<device>.csv + _meta.json there (bench_v0.py schema)
//     --save-outputs  per frame <dir>/<seq>_<frame>/: points, time_indice, poses, mos_label, inst_label
//                     (pass 0) = the files of bench_v0.py --save-outputs, for tools/viewer.py
//     --stream        live-view protocol for bench.py (see include/pcacc/benchmark.hpp)
// Normally started through `python bench.py run --backend cpp`, which adds the live window, the
// comparison against saved outputs and the summary table.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "pcacc/benchmark.hpp"
#include "pcacc/config.hpp"
#include "pcacc/pipeline.hpp"
#include "pcacc/pointcloud_io.hpp"

using namespace pcacc;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
  std::error_code ec;   // repo root = pcacc_cpp/build/pcacc -> ../..
  const fs::path repo = fs::canonical("/proc/self/exe", ec).parent_path().parent_path().parent_path();
  std::string data = (repo / "data" / "frames").string(), models = (repo / "models").string(), frame_list;
  BenchOptions o;
  int max_frames = -1;
  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* name) { return !std::strcmp(argv[i], name) && i + 1 < argc; };
    if (arg("--data")) data = argv[++i];
    else if (arg("--models")) models = argv[++i];
    else if (arg("--frame-list")) frame_list = argv[++i];
    else if (arg("--precision")) o.precision = argv[++i];
    else if (arg("--frames")) max_frames = std::atoi(argv[++i]);
    else if (arg("--passes")) o.passes = std::max(1, std::atoi(argv[++i]));
    else if (arg("--warmup")) o.warmup = std::max(0, std::atoi(argv[++i]));
    else if (arg("--variant")) o.variant = argv[++i];
    else if (arg("--out-dir")) o.out_dir = argv[++i];
    else if (arg("--save-outputs")) o.save_outputs = argv[++i];
    else if (arg("--stream")) o.stream_dir = argv[++i];
    else {
      std::fprintf(stderr,
                   "usage: %s [--data dir] [--models dir] [--frame-list file] [--precision fp32|tf32|fp16] [--frames k]\n"
                   "          [--passes p] [--warmup w] [--variant name] [--out-dir dir] [--save-outputs dir] [--stream dir]\n",
                   argv[0]);
      return 2;
    }
  }

  auto dirs = list_frames(data, frame_list);
  if (max_frames >= 0 && size_t(max_frames) < dirs.size()) dirs.resize(max_frames);
  if (dirs.empty()) {
    std::fprintf(stderr, "no frames in %s (run pcacc_py/dump_reference.sh)\n", data.c_str());
    return 1;
  }
  std::vector<Frame> frames;
  int max_points = 0;
  for (auto& d : dirs) {
    frames.push_back(load_frame(d));
    max_points = std::max<int>(max_points, int(frames.back().num_points()));
  }
  std::printf("%zu frames, max %d raw points, GPU %s\n", frames.size(), max_points, device_name().c_str());
#ifdef PCACC_WITH_TENSORRT
  Precision prec;
  const std::string& precision = o.precision;
  if (precision == "fp32") prec = Precision::FP32;
  else if (precision == "tf32") prec = Precision::TF32;
  else if (precision == "fp16") prec = Precision::FP16;
  else {
    std::fprintf(stderr, "unknown --precision %s\n", precision.c_str());
    return 2;
  }
  std::printf("TensorRT precision %s, models %s\n", precision_name(prec), models.c_str());
  Pipeline pipe(max_points, models, prec);
#else
  std::printf("built without TensorRT: running the CUDA front end only (h2d .. pillar features)\n");
  Pipeline pipe(max_points);
#endif
  return run_benchmark(pipe, frames, o);
}
