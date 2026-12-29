// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <gflags/gflags.h>
#include <zvec/db/config.h>
#include "bench_common.h"
#include "workloads.h"

DEFINE_string(mode, "db",
              "Execution mode: 'engine' (direct SQLEngine) or 'db' (public "
              "Collection API)");
DEFINE_string(preset, "default",
              "Dataset preset: 'default' (fast deterministic) or 'large' "
              "(million-row A/B validation)");
DEFINE_string(suite, "all",
              "Comma-separated workload suites: "
              "all|single|ranked|scalar|parquet|deletion");
DEFINE_string(filter, "",
              "Comma-separated case name substring or glob patterns (e.g. "
              "'hnsw_inv_*,parquet_*')");
DEFINE_string(data_dir, "",
              "Directory for cached persisted datasets (defaults to "
              "<temp_dir>/zvec-sqlengine-bench)");
DEFINE_bool(rebuild, false, "Force rebuilding cached persisted datasets");
DEFINE_string(report, "", "Optional output path for JSON benchmark report");
DEFINE_int32(warmup, 2, "Warm-up iterations per case");
DEFINE_int32(iterations, 0,
             "Measured iterations per case (0 uses preset defaults)");
DEFINE_int32(concurrent_threads, 0,
             "Optional concurrent QPS threads for designated cases (0=off)");
DEFINE_double(concurrent_duration_sec, 2.0,
              "Duration in seconds for concurrent QPS runs");
DEFINE_uint32(query_threads, 0,
              "Override GlobalConfig::query_thread_count (0 uses default)");
DEFINE_bool(list, false, "List matching benchmark cases and exit");

int main(int argc, char **argv) {
  gflags::SetUsageMessage(
      "SQL engine benchmark supporting --mode engine|db and --preset "
      "default|large");
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  using namespace zvec::benchmarks::sqlengine;

  if (FLAGS_query_threads > 0) {
    zvec::GlobalConfig::ConfigData cfg_data;
    cfg_data.query_thread_count = FLAGS_query_threads;
    auto st = zvec::GlobalConfig::Instance().initialize(cfg_data);
    if (!st.ok()) {
      std::fprintf(stderr, "Failed to initialize GlobalConfig: %s\n",
                   st.c_str());
      return 1;
    }
  }

  if (FLAGS_list) {
    auto cases = SelectCases(FLAGS_suite, FLAGS_filter);
    std::printf("%-38s %-10s %-18s %s\n", "CASE", "SUITE", "DATASET", "OP");
    for (const auto &c : cases) {
      std::printf("%-38s %-10s %-18s %s\n", c.name.c_str(), c.suite.c_str(),
                  c.dataset.c_str(), OpKindName(c.op));
    }
    return 0;
  }

  RunConfig cfg;
  if (FLAGS_mode == "engine") {
    cfg.mode = BenchMode::kEngine;
  } else if (FLAGS_mode == "db") {
    cfg.mode = BenchMode::kDb;
  } else {
    std::fprintf(stderr, "Invalid --mode '%s' (expected 'engine' or 'db')\n",
                 FLAGS_mode.c_str());
    return 1;
  }

  if (FLAGS_preset == "default") {
    cfg.preset = Preset::kDefault;
  } else if (FLAGS_preset == "large") {
    cfg.preset = Preset::kLarge;
  } else {
    std::fprintf(stderr,
                 "Invalid --preset '%s' (expected 'default' or 'large')\n",
                 FLAGS_preset.c_str());
    return 1;
  }

  if (FLAGS_data_dir.empty()) {
    cfg.data_dir =
        (std::filesystem::temp_directory_path() / "zvec-sqlengine-bench")
            .string();
  } else {
    cfg.data_dir = FLAGS_data_dir;
  }
  cfg.rebuild = FLAGS_rebuild;
  cfg.warmup = FLAGS_warmup;
  cfg.iterations_override = FLAGS_iterations;
  cfg.concurrent_threads = FLAGS_concurrent_threads;
  cfg.concurrent_duration_sec = FLAGS_concurrent_duration_sec;

  std::printf(
      "[INFO] sqlengine_bench mode=%s preset=%s suite=%s filter=%s "
      "query_threads=%u\n",
      ModeName(cfg.mode), PresetName(cfg.preset), FLAGS_suite.c_str(),
      FLAGS_filter.empty() ? "*" : FLAGS_filter.c_str(),
      zvec::GlobalConfig::Instance().query_thread_count());
  std::fflush(stdout);

  std::vector<CaseMetrics> results;
  std::string datasets_json;
  const bool ok = RunSelectedWorkloads(cfg, FLAGS_suite, FLAGS_filter, &results,
                                       &datasets_json);

  if (!FLAGS_report.empty()) {
    if (!WriteJsonReport(FLAGS_report, cfg, FLAGS_suite, FLAGS_filter, results,
                         datasets_json)) {
      std::fprintf(stderr, "Failed to write JSON report to '%s'\n",
                   FLAGS_report.c_str());
      return 1;
    }
  }
  return ok ? 0 : 1;
}
