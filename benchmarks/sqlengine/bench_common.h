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

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <zvec/db/collection.h>
#include <zvec/db/options.h>
#include <zvec/db/query.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment.h"
#include "db/index/segment/segment_manager.h"
#include "db/sqlengine/sqlengine.h"

namespace zvec::benchmarks::sqlengine {

enum class BenchMode {
  kEngine,  // Direct SQLEngine::execute / execute_group_by / execute_doc_ids.
  kDb,      // Public C++ Collection::query / group_by_query / delete_by_filter.
};

enum class Preset {
  kDefault,
  kLarge,
};

enum class OpKind {
  kQuery,
  kGroupBy,
  kDeleteByFilter,
};

const char *ModeName(BenchMode mode);
const char *PresetName(Preset preset);
const char *OpKindName(OpKind op);

// Deterministic splitmix64 vector generator shared across datasets.
std::vector<float> MakeDeterministicVec(uint64_t seed, uint32_t dim);
std::string MakeQueryVecRaw(uint32_t dim);

// Process CPU time (user + system) in microseconds.
double ProcessCpuUs();
// Current peak RSS in MiB (0 if unavailable).
double PeakRssMib();
// Platform, architecture, compiler, and hardware thread count summary.
std::string EnvironmentJson();
std::string JsonEscape(const std::string &input);

// Persisted dataset readiness marker helpers.
bool IsDatasetReady(const std::string &dir, const std::string &fingerprint);
void MarkDatasetReady(const std::string &dir, const std::string &fingerprint);
bool CopyDirectoryFast(const std::string &src, const std::string &dst);

// Opens the same persisted Collection directory either via the public
// Collection API (--mode db) or directly into SQLEngine + Segments
// (--mode engine) with identical segment ordering and DeleteStore state.
class DatasetHandle {
 public:
  static Result<std::unique_ptr<DatasetHandle>> Open(const std::string &path,
                                                     BenchMode mode,
                                                     bool enable_mmap);
  ~DatasetHandle();

  BenchMode mode() const {
    return mode_;
  }
  const std::string &path() const {
    return path_;
  }
  bool enable_mmap() const {
    return enable_mmap_;
  }
  size_t segment_count() const;
  uint64_t doc_count() const;

  Result<size_t> ExecuteQuery(const SearchQuery &query) const;
  Result<size_t> ExecuteGroupBy(const GroupByVectorQuery &query) const;
  // Executes the ID-selection phase in engine mode (execute_doc_ids when
  // available, or full-scan execute fallback on older revisions) and calls
  // Collection::delete_by_filter on a writable clone in db mode.
  Result<size_t> ExecuteDeleteByFilter(const std::string &filter,
                                       bool mutates_collection,
                                       const std::string &scratch_dir) const;

 private:
  DatasetHandle() = default;

  BenchMode mode_{BenchMode::kDb};
  std::string path_;
  bool enable_mmap_{true};

  // --mode db state.
  Collection::Ptr collection_;

  // --mode engine state.
  VersionManager::Ptr version_manager_;
  IDMap::Ptr id_map_;
  DeleteStore::Ptr delete_store_;
  SegmentManager::Ptr segment_manager_;
  Segment::Ptr writing_segment_;
  CollectionSchema::Ptr schema_;
  std::vector<Segment::Ptr> segments_;
  zvec::sqlengine::SQLEngine::Ptr engine_;
};

struct CaseMetrics {
  std::string name;
  std::string suite;
  std::string dataset;
  OpKind op{OpKind::kQuery};
  size_t rows{0};
  int iterations{0};
  int warmup{0};
  double p50_us{0.0};
  double p90_us{0.0};
  double p99_us{0.0};
  double mean_us{0.0};
  double min_us{0.0};
  double cpu_us{0.0};
  double qps{0.0};
  bool ok{false};
  std::string error;

  // Optional concurrent throughput results (populated when concurrent > 0).
  bool has_concurrent{false};
  int concurrent_threads{0};
  uint64_t concurrent_ops{0};
  double concurrent_qps{0.0};
  double concurrent_p50_us{0.0};
  double concurrent_p99_us{0.0};
  double concurrent_cpu_per_op_us{0.0};
};

struct RunConfig {
  BenchMode mode{BenchMode::kDb};
  Preset preset{Preset::kDefault};
  std::string data_dir;
  bool rebuild{false};
  int warmup{2};
  int iterations_override{0};
  int concurrent_threads{0};
  double concurrent_duration_sec{2.0};
};

// Measures a single benchmark case with warm-up, repeated runs, and optional
// multi-threaded concurrent QPS.
CaseMetrics MeasureCase(const std::string &name, const std::string &suite,
                        const std::string &dataset, OpKind op,
                        int default_iters, bool supports_concurrent,
                        const RunConfig &cfg,
                        const std::function<Result<size_t>()> &fn);

// Writes the full JSON report consumed by report.py / run_benchmarks.py.
bool WriteJsonReport(const std::string &report_path, const RunConfig &cfg,
                     const std::string &suite_filter,
                     const std::string &case_filter,
                     const std::vector<CaseMetrics> &results,
                     const std::string &datasets_json);

}  // namespace zvec::benchmarks::sqlengine
