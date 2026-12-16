#pragma once
// Benchmark loop of the C++ pipeline (Phase 8 deliverable benchmark.cpp).
//
// Writes the same CSV schema and stage names as pcacc_py/bench_v0.py, so tools/summarize.py and
// tools/viewer.py compare Python and C++ runs directly:
//   <out_dir>/<variant>_<precision>_<device slug>.csv   variant,device,precision,frame,pass,stage,ms,
//                                                       n_points,n_pillars,n_fg_points
//   <out_dir>/<variant>_<precision>_<device slug>_meta.json
// Stages: h2d, preprocess, voxelize, pillar_enc, backbone, ego_motion, motion_seg, cluster (cudaEvents),
// e2e = their sum, e2e_nosync = host wall-clock time of the whole frame.
//
// Stream mode (driven by bench.py --backend cpp --view): after every frame (untimed) the
// outputs are written to <stream_dir>, one line "@frame key=value ..." goes to stdout, and the program
// waits for one line on stdin before the next frame (Pause / Step of the live window). EOF on stdin
// stops the benchmark early; the rows so far are still written.
#include <string>
#include <vector>

#include "pcacc/pipeline.hpp"
#include "pcacc/pointcloud_io.hpp"

namespace pcacc {

struct BenchOptions {
  std::string variant = "V1";
  std::string precision = "fp32";   // name written in the CSV
  std::string out_dir;              // CSV + meta (none if empty)
  std::string save_outputs;         // per-frame outputs of pass 0 (none if empty)
  std::string stream_dir;           // stream mode (off if empty)
  int passes = 1, warmup = 3;
};

// GPU name as written by bench_v0.py: "<name> (sm_XY)"
std::string device_name();

// per-frame output files of bench_v0.py --save-outputs: points [N,3] (after preprocessing),
// time_indice [N], poses [5,4,4], mos_label [N], inst_label [N]
void save_outputs(const Pipeline& p, const FrameResult& r, const std::string& dir);

// returns 0, or 1 if the stream was closed before the end
int run_benchmark(Pipeline& pipe, const std::vector<Frame>& frames, const BenchOptions& o);

}  // namespace pcacc
