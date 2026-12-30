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

#include "bench_common.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <thread>
#include <zvec/db/config.h>
#include "db/common/file_helper.h"
#include "db/common/profiler.h"
#if !defined(_WIN32)
#include <sys/resource.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace zvec::benchmarks::sqlengine {
namespace {

namespace fs = std::filesystem;

// SFINAE dispatch so the benchmark compiles against both Native Executor
// (with SQLEngine::execute_doc_ids) and pre-#1006 Acero baselines (where
// delete_by_filter scanned via SQLEngine::execute with include_doc_id_=true).
template <typename EngineT>
auto ExecuteDocIdsImpl(EngineT &engine, const CollectionSchema::Ptr &schema,
                       SearchQuery query,
                       const std::vector<Segment::Ptr> &segments, int)
    -> decltype(engine.execute_doc_ids(schema, std::move(query), segments)) {
  return engine.execute_doc_ids(schema, std::move(query), segments);
}

template <typename EngineT>
Result<std::vector<uint64_t>> ExecuteDocIdsImpl(
    EngineT &engine, const CollectionSchema::Ptr &schema, SearchQuery query,
    const std::vector<Segment::Ptr> &segments, long) {
  query.include_doc_id_ = true;
  auto docs = engine.execute(schema, std::move(query), segments);
  if (!docs.has_value()) {
    return tl::make_unexpected(docs.error());
  }
  std::vector<uint64_t> ids;
  ids.reserve(docs.value().size());
  for (const auto &doc : docs.value()) {
    ids.push_back(doc->doc_id());
  }
  return ids;
}

double Percentile(const std::vector<double> &sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const size_t idx =
      static_cast<size_t>(p * static_cast<double>(sorted.size()));
  return sorted[std::min(idx, sorted.size() - 1)];
}

std::string CompilerString() {
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return "gcc " + std::to_string(__GNUC__) + "." +
         std::to_string(__GNUC_MINOR__) + "." +
         std::to_string(__GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

std::string PlatformString() {
#if defined(__APPLE__)
  return "macOS";
#elif defined(__linux__)
  return "Linux";
#elif defined(_WIN32)
  return "Windows";
#else
  return "Unknown";
#endif
}

std::string ArchString() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
  return "x86_64";
#else
  return "unknown";
#endif
}

std::string FormatDouble(double v) {
  if (!std::isfinite(v)) {
    return "0.00";
  }
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << v;
  return oss.str();
}

}  // namespace

const char *ModeName(BenchMode mode) {
  return mode == BenchMode::kEngine ? "engine" : "db";
}

const char *PresetName(Preset preset) {
  return preset == Preset::kLarge ? "large" : "default";
}

const char *OpKindName(OpKind op) {
  switch (op) {
    case OpKind::kQuery:
      return "query";
    case OpKind::kGroupBy:
      return "group_by";
    case OpKind::kDeleteByFilter:
      return "delete_by_filter";
  }
  return "query";
}

std::vector<float> MakeDeterministicVec(uint64_t seed, uint32_t dim) {
  std::vector<float> v(dim);
  for (uint32_t d = 0; d < dim; ++d) {
    uint64_t z =
        (seed << 12) ^ static_cast<uint64_t>(d) ^ 0x517cc1b727220a95ULL;
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    v[d] = static_cast<float>(z & 0xFFFFU) * (1.0f / 65536.0f);
  }
  return v;
}

std::string MakeQueryVecRaw(uint32_t dim) {
  std::vector<float> v(dim);
  for (uint32_t d = 0; d < dim; ++d) {
    v[d] = static_cast<float>((d * 13 + 7) % 31) * 0.03f;
  }
  std::string raw(v.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), v.data(), raw.size());
  return raw;
}

double ProcessCpuUs() {
#if !defined(_WIN32)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) != 0) {
    return 0.0;
  }
  const double user_us = static_cast<double>(ru.ru_utime.tv_sec) * 1e6 +
                         static_cast<double>(ru.ru_utime.tv_usec);
  const double sys_us = static_cast<double>(ru.ru_stime.tv_sec) * 1e6 +
                        static_cast<double>(ru.ru_stime.tv_usec);
  return user_us + sys_us;
#else
  FILETIME create_t{}, exit_t{}, kernel_t{}, user_t{};
  if (!GetProcessTimes(GetCurrentProcess(), &create_t, &exit_t, &kernel_t,
                       &user_t)) {
    return 0.0;
  }
  ULARGE_INTEGER k{}, u{};
  k.LowPart = kernel_t.dwLowDateTime;
  k.HighPart = kernel_t.dwHighDateTime;
  u.LowPart = user_t.dwLowDateTime;
  u.HighPart = user_t.dwHighDateTime;
  return static_cast<double>(k.QuadPart + u.QuadPart) * 0.1;
#endif
}

double PeakRssMib() {
#if defined(__APPLE__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) != 0) {
    return 0.0;
  }
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#elif !defined(_WIN32)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) != 0) {
    return 0.0;
  }
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
#else
  return 0.0;
#endif
}

std::string JsonEscape(const std::string &input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string EnvironmentJson() {
  std::ostringstream oss;
  oss << "{"
      << "\"platform\":\"" << JsonEscape(PlatformString()) << "\","
      << "\"architecture\":\"" << JsonEscape(ArchString()) << "\","
      << "\"compiler\":\"" << JsonEscape(CompilerString()) << "\","
      << "\"hardware_threads\":" << std::thread::hardware_concurrency() << ","
      << "\"query_thread_count\":"
      << GlobalConfig::Instance().query_thread_count() << ","
      << "\"bf_ratio\":"
      << FormatDouble(GlobalConfig::Instance().brute_force_by_keys_ratio())
      << ","
      << "\"fts_bf_ratio\":"
      << FormatDouble(GlobalConfig::Instance().fts_brute_force_by_keys_ratio())
      << "}";
  return oss.str();
}

bool IsDatasetReady(const std::string &dir, const std::string &fingerprint) {
  std::ifstream in(dir + "/.sqlengine_bench_ready");
  if (!in.is_open()) {
    return false;
  }
  std::string line;
  std::getline(in, line);
  return line == fingerprint;
}

void MarkDatasetReady(const std::string &dir, const std::string &fingerprint) {
  std::ofstream out(dir + "/.sqlengine_bench_ready", std::ios::trunc);
  if (out.is_open()) {
    out << fingerprint << "\n";
  }
}

bool CopyDirectoryFast(const std::string &src, const std::string &dst) {
  std::error_code ec;
  fs::remove_all(dst, ec);
#if defined(__APPLE__)
  // Use macOS /bin/cp APFS copy-on-write clone explicitly so GNU cp in PATH
  // does not reject -c.
  const std::string cmd =
      "/bin/cp -cR \"" + src + "\" \"" + dst + "\" >/dev/null 2>&1";
  if (std::system(cmd.c_str()) == 0) {
    return true;
  }
#endif
  fs::copy(src, dst, fs::copy_options::recursive, ec);
  return !ec;
}

Result<std::unique_ptr<DatasetHandle>> DatasetHandle::Open(
    const std::string &path, BenchMode mode, bool enable_mmap) {
  auto handle = std::unique_ptr<DatasetHandle>(new DatasetHandle());
  handle->mode_ = mode;
  handle->path_ = path;
  handle->enable_mmap_ = enable_mmap;

  if (mode == BenchMode::kDb) {
    auto opened = Collection::Open(
        path, CollectionOptions(/*read_only=*/true, enable_mmap));
    if (!opened.has_value()) {
      return tl::make_unexpected(opened.error());
    }
    handle->collection_ = opened.value();
    return handle;
  }

  // --mode engine: recover persisted segments and open SQLEngine directly on
  // the exact same on-disk collection directory without going through
  // Collection::query().
  auto vm = VersionManager::Recovery(path);
  if (!vm.has_value()) {
    return tl::make_unexpected(vm.error());
  }
  handle->version_manager_ = vm.value();
  const auto version = handle->version_manager_->get_current_version();
  handle->schema_ = std::make_shared<CollectionSchema>(version.schema());
  handle->enable_mmap_ = version.enable_mmap();

  const std::string idmap_path = FileHelper::MakeFilePath(
      path, FileID::ID_FILE, version.id_map_path_suffix());
  handle->id_map_ = std::make_shared<IDMap>(handle->schema_->name());
  auto id_status = handle->id_map_->open(idmap_path, false, /*read_only=*/true);
  if (!id_status.ok()) {
    return tl::make_unexpected(id_status);
  }

  const std::string delete_path = FileHelper::MakeFilePath(
      path, FileID::DELETE_FILE, version.delete_snapshot_path_suffix());
  handle->delete_store_ =
      DeleteStore::CreateAndLoad(handle->schema_->name(), delete_path);
  if (!handle->delete_store_) {
    return tl::make_unexpected(
        Status::InternalError("Failed to load delete store: ", delete_path));
  }

  handle->segment_manager_ = std::make_shared<SegmentManager>();
  SegmentOptions seg_opts;
  seg_opts.read_only_ = true;
  seg_opts.enable_mmap_ = handle->enable_mmap_;
  for (const auto &meta : version.persisted_segment_metas()) {
    auto seg = Segment::Open(path, *handle->schema_, *meta, handle->id_map_,
                             handle->delete_store_, handle->version_manager_,
                             seg_opts);
    if (!seg.has_value()) {
      return tl::make_unexpected(seg.error());
    }
    handle->segment_manager_->add_segment(seg.value());
  }
  if (version.writing_segment_meta()) {
    auto wseg =
        Segment::Open(path, *handle->schema_, *version.writing_segment_meta(),
                      handle->id_map_, handle->delete_store_,
                      handle->version_manager_, seg_opts);
    if (!wseg.has_value()) {
      return tl::make_unexpected(wseg.error());
    }
    handle->writing_segment_ = wseg.value();
  }

  // Match CollectionImpl::get_all_segments_unsafe() segment ordering exactly.
  handle->segments_ = handle->segment_manager_->get_segments();
  if (handle->writing_segment_ && handle->writing_segment_->doc_count() > 0) {
    handle->segments_.push_back(handle->writing_segment_);
  }
  handle->engine_ =
      zvec::sqlengine::SQLEngine::create(std::make_shared<Profiler>());
  if (!handle->engine_) {
    return tl::make_unexpected(
        Status::InternalError("Create SQLEngine failed"));
  }
  return handle;
}

DatasetHandle::~DatasetHandle() {
  if (collection_) {
    collection_->close();
    collection_.reset();
  }
  segments_.clear();
  writing_segment_.reset();
  segment_manager_.reset();
  engine_.reset();
  delete_store_.reset();
  id_map_.reset();
  version_manager_.reset();
}

size_t DatasetHandle::segment_count() const {
  if (mode_ == BenchMode::kEngine) {
    return segments_.size();
  }
  return 0;
}

uint64_t DatasetHandle::doc_count() const {
  if (mode_ == BenchMode::kDb && collection_) {
    auto st = collection_->stats();
    return st.has_value() ? st->doc_count : 0;
  }
  uint64_t total = 0;
  for (const auto &seg : segments_) {
    total +=
        seg->doc_count(delete_store_ ? delete_store_->make_filter() : nullptr);
  }
  return total;
}

Result<size_t> DatasetHandle::ExecuteQuery(const SearchQuery &query) const {
  if (mode_ == BenchMode::kDb) {
    auto res = collection_->query(query);
    if (!res.has_value()) {
      return tl::make_unexpected(res.error());
    }
    return res.value().size();
  }
  auto res = engine_->execute(schema_, query, segments_);
  if (!res.has_value()) {
    return tl::make_unexpected(res.error());
  }
  return res.value().size();
}

Result<size_t> DatasetHandle::ExecuteGroupBy(
    const GroupByVectorQuery &query) const {
  if (mode_ == BenchMode::kDb) {
    auto res = collection_->group_by_query(query);
    if (!res.has_value()) {
      return tl::make_unexpected(res.error());
    }
    size_t total = 0;
    for (const auto &g : res.value()) {
      total += g.docs_.size();
    }
    return total;
  }
  auto res = engine_->execute_group_by(schema_, query, segments_);
  if (!res.has_value()) {
    return tl::make_unexpected(res.error());
  }
  size_t total = 0;
  for (const auto &g : res.value()) {
    total += g.docs_.size();
  }
  return total;
}

Result<size_t> DatasetHandle::ExecuteDeleteByFilter(
    const std::string &filter, bool /*mutates_collection*/,
    const std::string & /*scratch_dir*/) const {
  if (mode_ == BenchMode::kEngine) {
    SearchQuery q;
    q.filter_ = filter;
    q.topk_ = std::numeric_limits<int>::max();
    q.output_fields_ = std::vector<std::string>{};
    auto ids = ExecuteDocIdsImpl(*engine_, schema_, std::move(q), segments_, 0);
    if (!ids.has_value()) {
      return tl::make_unexpected(ids.error());
    }
    return ids.value().size();
  }
  return tl::make_unexpected(Status::NotSupported(
      "Use MeasureDeleteByFilterDb for --mode db delete_by_filter"));
}

CaseMetrics MeasureCase(const std::string &name, const std::string &suite,
                        const std::string &dataset, OpKind op,
                        int default_iters, bool supports_concurrent,
                        const RunConfig &cfg,
                        const std::function<Result<size_t>()> &fn) {
  CaseMetrics m;
  m.name = name;
  m.suite = suite;
  m.dataset = dataset;
  m.op = op;
  m.warmup = std::max(1, cfg.warmup);
  m.iterations =
      cfg.iterations_override > 0 ? cfg.iterations_override : default_iters;

  size_t expected_rows = 0;
  for (int w = 0; w < m.warmup; ++w) {
    auto r = fn();
    if (!r.has_value()) {
      m.ok = false;
      m.error = r.error().c_str();
      std::printf("[BENCH] %-38s | ERROR: %s\n", name.c_str(), m.error.c_str());
      std::fflush(stdout);
      return m;
    }
    if (w == 0) {
      expected_rows = r.value();
    } else if (r.value() != expected_rows) {
      m.ok = false;
      m.error = "Non-deterministic row count during warmup: " +
                std::to_string(expected_rows) + " vs " +
                std::to_string(r.value());
      std::printf("[BENCH] %-38s | ERROR: %s\n", name.c_str(), m.error.c_str());
      std::fflush(stdout);
      return m;
    }
  }
  m.rows = expected_rows;

  std::vector<double> samples_us;
  samples_us.reserve(static_cast<size_t>(m.iterations));
  const double cpu_start = ProcessCpuUs();
  for (int i = 0; i < m.iterations; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    auto r = fn();
    const auto t1 = std::chrono::steady_clock::now();
    if (!r.has_value()) {
      m.ok = false;
      m.error = r.error().c_str();
      std::printf("[BENCH] %-38s | ERROR iter %d: %s\n", name.c_str(), i,
                  m.error.c_str());
      std::fflush(stdout);
      return m;
    }
    if (r.value() != expected_rows) {
      m.ok = false;
      m.error = "Row count changed across iterations: " +
                std::to_string(expected_rows) + " vs " +
                std::to_string(r.value());
      std::printf("[BENCH] %-38s | ERROR: %s\n", name.c_str(), m.error.c_str());
      std::fflush(stdout);
      return m;
    }
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  m.cpu_us = (ProcessCpuUs() - cpu_start) / static_cast<double>(m.iterations);

  std::sort(samples_us.begin(), samples_us.end());
  m.p50_us = Percentile(samples_us, 0.50);
  m.p90_us = Percentile(samples_us, 0.90);
  m.p99_us = Percentile(samples_us, 0.99);
  m.min_us = samples_us.front();
  m.mean_us = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) /
              static_cast<double>(samples_us.size());
  m.qps = m.mean_us > 0.0 ? 1e6 / m.mean_us : 0.0;
  m.ok = true;

  std::printf(
      "[BENCH] %-38s | mode=%-6s | rows=%6zu | p50=%9.1fus | p99=%9.1fus | "
      "cpu=%9.1fus | qps=%8.1f\n",
      name.c_str(), ModeName(cfg.mode), m.rows, m.p50_us, m.p99_us, m.cpu_us,
      m.qps);
  std::fflush(stdout);

  if (supports_concurrent && cfg.concurrent_threads > 0 &&
      cfg.concurrent_duration_sec > 0.0) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_ops{0};
    std::atomic<uint64_t> errors{0};
    const int threads = cfg.concurrent_threads;
    std::vector<std::vector<double>> per_thread_lat(
        static_cast<size_t>(threads));

    const double c_cpu_start = ProcessCpuUs();
    const auto wall_start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
      workers.emplace_back([&, t]() {
        auto &lats = per_thread_lat[static_cast<size_t>(t)];
        while (!stop.load(std::memory_order_relaxed)) {
          const auto t0 = std::chrono::steady_clock::now();
          auto r = fn();
          const auto t1 = std::chrono::steady_clock::now();
          if (!r.has_value() || r.value() != expected_rows) {
            errors.fetch_add(1, std::memory_order_relaxed);
            break;
          }
          lats.push_back(
              std::chrono::duration<double, std::micro>(t1 - t0).count());
          total_ops.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(
        static_cast<int64_t>(cfg.concurrent_duration_sec * 1000.0)));
    stop.store(true, std::memory_order_relaxed);
    for (auto &w : workers) {
      w.join();
    }
    const double wall_sec = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - wall_start)
                                .count();
    const double c_cpu_total = ProcessCpuUs() - c_cpu_start;
    if (errors.load() > 0) {
      m.ok = false;
      m.error = "Concurrent run encountered query error or row count mismatch";
      return m;
    }

    std::vector<double> all_lats;
    for (const auto &v : per_thread_lat) {
      all_lats.insert(all_lats.end(), v.begin(), v.end());
    }
    std::sort(all_lats.begin(), all_lats.end());
    const uint64_t ops = total_ops.load();
    m.has_concurrent = true;
    m.concurrent_threads = threads;
    m.concurrent_ops = ops;
    m.concurrent_qps = wall_sec > 0.0 ? static_cast<double>(ops) / wall_sec : 0;
    m.concurrent_p50_us = Percentile(all_lats, 0.50);
    m.concurrent_p99_us = Percentile(all_lats, 0.99);
    m.concurrent_cpu_per_op_us =
        ops > 0 ? c_cpu_total / static_cast<double>(ops) : 0.0;

    std::printf(
        "[QPS  ] %-38s | T=%-2d   | rows=%6zu | qps=%8.1f | p50=%9.1fus | "
        "p99=%9.1fus | cpu/op=%9.1fus\n",
        name.c_str(), threads, m.rows, m.concurrent_qps, m.concurrent_p50_us,
        m.concurrent_p99_us, m.concurrent_cpu_per_op_us);
    std::fflush(stdout);
  }
  return m;
}

bool WriteJsonReport(const std::string &report_path, const RunConfig &cfg,
                     const std::string &suite_filter,
                     const std::string &case_filter,
                     const std::vector<CaseMetrics> &results,
                     const std::string &datasets_json) {
  fs::path p(report_path);
  if (p.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
  }
  const fs::path tmp = report_path + ".tmp";
  std::ofstream out(tmp, std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }

  out << "{\n";
  out << "  \"schema_version\": 1,\n";
  out << "  \"mode\": \"" << ModeName(cfg.mode) << "\",\n";
  out << "  \"preset\": \"" << PresetName(cfg.preset) << "\",\n";
  out << "  \"suite_filter\": \"" << JsonEscape(suite_filter) << "\",\n";
  out << "  \"case_filter\": \"" << JsonEscape(case_filter) << "\",\n";
  out << "  \"data_dir\": \"" << JsonEscape(cfg.data_dir) << "\",\n";
  out << "  \"warmup\": " << cfg.warmup << ",\n";
  out << "  \"iterations_override\": " << cfg.iterations_override << ",\n";
  out << "  \"concurrent_threads\": " << cfg.concurrent_threads << ",\n";
  out << "  \"peak_rss_mib\": " << FormatDouble(PeakRssMib()) << ",\n";
  out << "  \"environment\": " << EnvironmentJson() << ",\n";
  out << "  \"datasets\": " << datasets_json << ",\n";
  out << "  \"cases\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto &c = results[i];
    out << "    {"
        << "\"name\":\"" << JsonEscape(c.name) << "\","
        << "\"suite\":\"" << JsonEscape(c.suite) << "\","
        << "\"dataset\":\"" << JsonEscape(c.dataset) << "\","
        << "\"op\":\"" << OpKindName(c.op) << "\","
        << "\"ok\":" << (c.ok ? "true" : "false") << ","
        << "\"error\":\"" << JsonEscape(c.error) << "\","
        << "\"rows\":" << c.rows << ","
        << "\"iterations\":" << c.iterations << ","
        << "\"warmup\":" << c.warmup << ","
        << "\"p50_us\":" << FormatDouble(c.p50_us) << ","
        << "\"p90_us\":" << FormatDouble(c.p90_us) << ","
        << "\"p99_us\":" << FormatDouble(c.p99_us) << ","
        << "\"mean_us\":" << FormatDouble(c.mean_us) << ","
        << "\"min_us\":" << FormatDouble(c.min_us) << ","
        << "\"cpu_us\":" << FormatDouble(c.cpu_us) << ","
        << "\"qps\":" << FormatDouble(c.qps);
    if (c.has_concurrent) {
      out << ",\"concurrent\":{"
          << "\"threads\":" << c.concurrent_threads << ","
          << "\"ops\":" << c.concurrent_ops << ","
          << "\"qps\":" << FormatDouble(c.concurrent_qps) << ","
          << "\"p50_us\":" << FormatDouble(c.concurrent_p50_us) << ","
          << "\"p99_us\":" << FormatDouble(c.concurrent_p99_us) << ","
          << "\"cpu_per_op_us\":" << FormatDouble(c.concurrent_cpu_per_op_us)
          << "}";
    }
    out << "}" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  out << "  ]\n";
  out << "}\n";
  out.close();
  if (!out.good()) {
    return false;
  }
  std::error_code ec;
  fs::rename(tmp, p, ec);
  return !ec;
}

}  // namespace zvec::benchmarks::sqlengine
