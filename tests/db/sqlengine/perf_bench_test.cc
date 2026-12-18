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

//! Micro benchmarks for the query paths affected by the size-optimization
//! work (third-party -Os for non-hot libraries, slimmed Arrow compute,
//! trimmed RocksDB features):
//!
//!   - forward filter   : column scan + expression evaluation (Arrow compute)
//!   - inverted search  : term/range/boolean filters through inverted indexes
//!   - FTS search       : tokenized match queries (cppjieba/snowball/utf8proc)
//!   - insert           : segment build throughput (RocksDB id map, Arrow IPC)
//!
//! The benchmarks reuse the recall-test fixtures, so results are comparable
//! against the same data layout as the functional tests.
//!
//! Disabled by default to keep CI fast. Run with:
//!
//!   ZVEC_RUN_PERF_BENCH=1 ./build/bin/perf_bench_test
//!
//! Tunables (environment variables):
//!   ZVEC_PERF_DOC_COUNT   documents per segment      (default 100000)
//!   ZVEC_PERF_ITERATIONS  measured runs per bench    (default 30)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/logger/logger.h>
#include "db/sqlengine/planner/optimizer.h"
#include "db/sqlengine/sqlengine.h"
#include "db/sqlengine/sqlengine_impl.h"
#include "zvec/db/query_params.h"
#include "zvec/db/schema.h"
#include "recall_base.h"
#include "test_helper.h"

namespace zvec::sqlengine {
namespace {

bool PerfEnabled() {
  const char *value = std::getenv("ZVEC_RUN_PERF_BENCH");
  return value != nullptr && std::string(value) == "1";
}

int64_t DocCount() {
  if (const char *value = std::getenv("ZVEC_PERF_DOC_COUNT")) {
    return std::atoll(value);
  }
  return 100000;
}

int Iterations() {
  if (const char *value = std::getenv("ZVEC_PERF_ITERATIONS")) {
    return std::max(1, std::atoi(value));
  }
  return 30;
}

int MultiSegmentCount() {
  if (const char *value = std::getenv("ZVEC_PERF_SEGMENTS")) {
    return std::max(2, std::atoi(value));
  }
  return 16;
}

int64_t MultiSegmentDocsPerSeg() {
  if (const char *value = std::getenv("ZVEC_PERF_MULTI_SEG_DOCS")) {
    return std::max<int64_t>(1000, std::atoll(value));
  }
  return 2000;
}

// Executes fn once for warm-up, then measures repeated runs and prints a
// one-line [PERF] report with latency percentiles and throughput.
// Templated on callable so the returned Result<Container> is destroyed after
// stopping the timer, preserving exact timing boundaries across containers.
template <typename Fn>
void RunBench(const std::string &name, Fn &&fn) {
  auto result = fn();  // warm-up also validates the query
  if (!result.has_value()) {
    std::printf("[PERF] %-34s | ERROR: %s\n", name.c_str(),
                result.error().c_str());
    ADD_FAILURE() << name << " warm-up failed: " << result.error().c_str();
    return;
  }
  const size_t rows = result.value().size();

  const int iters = Iterations();
  std::vector<double> samples_us;
  samples_us.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto start = std::chrono::steady_clock::now();
    auto r = fn();
    const auto end = std::chrono::steady_clock::now();
    if (!r.has_value()) {
      std::printf("[PERF] %-34s | ERROR on run %d: %s\n", name.c_str(), i,
                  r.error().c_str());
      ADD_FAILURE() << name << " failed on run " << i << ": "
                    << r.error().c_str();
      return;
    }
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(end - start).count());
  }

  std::sort(samples_us.begin(), samples_us.end());
  const auto percentile = [&](double p) {
    const size_t idx = static_cast<size_t>(p * samples_us.size());
    return samples_us[std::min(idx, samples_us.size() - 1)];
  };
  const double sum_us =
      std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
  const double mean_us = sum_us / static_cast<double>(samples_us.size());

  std::printf(
      "[PERF] %-34s | rows=%6zu | median=%9.1fus mean=%9.1fus p90=%9.1fus "
      "p99=%9.1fus min=%9.1fus | qps=%8.1f\n",
      name.c_str(), rows, percentile(0.50), mean_us, percentile(0.90),
      percentile(0.99), samples_us.front(), 1e6 / mean_us);
  std::fflush(stdout);
}

}  // namespace

// ============================================================================
// Forward filter + inverted search benchmarks (recall_base schema)
// ============================================================================

class ScalarPerfBench : public RecallTest {
 protected:
  static void SetUpTestSuite() {
    if (!PerfEnabled()) {
      return;
    }
    FileHelper::RemoveDirectory(seg_path_);
    FileHelper::CreateDirectory(seg_path_);
    collection_schema_ = GetCollectionSchema();
    auto segment = create_segment();
    ASSERT_NE(segment, nullptr);

    const auto start = std::chrono::steady_clock::now();
    auto status = InsertDoc(segment, 0, static_cast<uint64_t>(DocCount()));
    const auto end = std::chrono::steady_clock::now();
    ASSERT_TRUE(status.ok()) << status.c_str();
    segments_.push_back(segment);

    const double total_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    std::printf(
        "[PERF] %-34s | docs=%6lld | total=%9.1fms | docs_per_sec=%9.0f\n",
        "insert_build_segment", static_cast<long long>(DocCount()), total_ms,
        static_cast<double>(DocCount()) / (total_ms / 1000.0));
    std::fflush(stdout);

    engine_ = SQLEngine::create(std::make_shared<Profiler>());
  }

  static void TearDownTestSuite() {
    engine_.reset();
    RecallTest::TearDownTestSuite();
  }

  // Builds a filter-only SearchQuery (no vector target) and returns a
  // runnable closure for RunBench.
  std::function<Result<DocPtrList>()> filter_query(const std::string &filter,
                                                   int topk = 2000) const {
    return [filter, topk]() -> Result<DocPtrList> {
      SearchQuery query;
      query.filter_ = filter;
      query.topk_ = topk;
      query.output_fields_ = {"id", "name", "age"};
      return engine_->execute(collection_schema_, query, segments_);
    };
  }

  static inline SQLEngine::Ptr engine_;
};

#define PERF_SKIP()                                                       \
  do {                                                                    \
    if (!PerfEnabled()) {                                                 \
      GTEST_SKIP() << "set ZVEC_RUN_PERF_BENCH=1 to run perf benchmarks"; \
    }                                                                     \
  } while (0)

TEST_F(ScalarPerfBench, ForwardFilterLowSelectivity) {
  PERF_SKIP();
  // age = doc_id % 100, so age < 5 matches 5% of the docs.
  RunBench("forward_filter_age_lt_5", filter_query("age < 5"));
}

TEST_F(ScalarPerfBench, ForwardFilterHalfSelectivity) {
  PERF_SKIP();
  RunBench("forward_filter_age_lt_50", filter_query("age < 50"));
}

TEST_F(ScalarPerfBench, ForwardFilterRange) {
  PERF_SKIP();
  RunBench("forward_filter_age_range", filter_query("age >= 25 and age <= 75"));
}

TEST_F(ScalarPerfBench, ForwardFilterString) {
  PERF_SKIP();
  // name = "user_" + doc_id % 100: full-scan string comparison.
  RunBench("forward_filter_name_eq", filter_query("name = 'user_5'"));
}

TEST_F(ScalarPerfBench, ForwardFilterDouble) {
  PERF_SKIP();
  RunBench("forward_filter_score_gt", filter_query("score > 50.0"));
}

TEST_F(ScalarPerfBench, InvertTerm) {
  PERF_SKIP();
  RunBench("invert_term_age_eq_5", filter_query("invert_age = 5"));
}

TEST_F(ScalarPerfBench, InvertRange) {
  PERF_SKIP();
  RunBench("invert_range_age_lt_10", filter_query("invert_age < 10"));
}

TEST_F(ScalarPerfBench, InvertStringTerm) {
  PERF_SKIP();
  RunBench("invert_term_name_eq", filter_query("invert_name = 'user_5'"));
}

TEST_F(ScalarPerfBench, InvertWideRange) {
  PERF_SKIP();
  const std::string filter = "invert_id >= " + std::to_string(DocCount() / 2);
  RunBench("invert_range_id_half", filter_query(filter));
}

TEST_F(ScalarPerfBench, InvertBooleanOr) {
  PERF_SKIP();
  RunBench("invert_or_two_terms",
           filter_query("invert_age = 5 or invert_age = 6"));
}

// Sanity-checks the hit counts that the benchmarks above rely on.
TEST_F(ScalarPerfBench, ExpectedHitCounts) {
  PERF_SKIP();
  const int64_t n = DocCount();
  const auto count_ids_where = [n](std::function<bool(uint64_t)> pred) {
    int64_t count = 0;
    for (uint64_t id = 0; id < static_cast<uint64_t>(n); ++id) {
      if (pred(id)) ++count;
    }
    return count;
  };

  auto result = filter_query("age < 5")();
  ASSERT_TRUE(result.has_value());
  const int64_t expected =
      count_ids_where([](uint64_t id) { return id % 100 < 5; });
  EXPECT_EQ(static_cast<int64_t>(result.value().size()),
            std::min<int64_t>(expected, 2000));

  result = filter_query("invert_age = 5")();
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(static_cast<int64_t>(result.value().size()),
            std::min<int64_t>(n / 100, 2000));
}

// ============================================================================
// FTS benchmarks (dedicated schema with a tokenized content field)
// ============================================================================

class FtsPerfBench : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!PerfEnabled()) {
      return;
    }
    FileHelper::RemoveDirectory(seg_path_);
    FileHelper::CreateDirectory(seg_path_);
    build_schema();
    auto segment = create_segment();
    ASSERT_NE(segment, nullptr);

    const auto start = std::chrono::steady_clock::now();
    insert_docs(segment);
    const auto end = std::chrono::steady_clock::now();
    segments_.push_back(segment);

    const double total_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    std::printf(
        "[PERF] %-34s | docs=%6lld | total=%9.1fms | docs_per_sec=%9.0f\n",
        "fts_insert_build_segment", static_cast<long long>(DocCount()),
        total_ms, static_cast<double>(DocCount()) / (total_ms / 1000.0));
    std::fflush(stdout);

    engine_ = SQLEngine::create(std::make_shared<Profiler>());
  }

  static void TearDownTestSuite() {
    segments_.clear();
    engine_.reset();
    schema_.reset();
    FileHelper::RemoveDirectory(seg_path_);
  }

  std::function<Result<DocPtrList>()> fts_match(
      const std::string &match_string, const std::string &default_op = "",
      const std::string &filter = "", int topk = 100) const {
    return [match_string, default_op, filter, topk]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.match_string_ = match_string;
      query.target_.clause_ = fts;
      if (!default_op.empty()) {
        auto fts_qp = std::make_shared<zvec::FtsQueryParams>();
        fts_qp->set_default_operator(default_op);
        query.target_.query_params_ = fts_qp;
      }
      if (!filter.empty()) {
        query.filter_ = filter;
      }
      return engine_->execute(schema_, query, segments_);
    };
  }

 private:
  static void build_schema() {
    auto fts_params = std::make_shared<FtsIndexParams>(
        "whitespace", std::vector<std::string>{"lowercase"}, "");
    auto invert_params = std::make_shared<InvertIndexParams>(true);
    schema_ = std::make_shared<CollectionSchema>(
        "fts_perf_bench",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                          fts_params),
            std::make_shared<FieldSchema>("tag", DataType::INT32, false,
                                          invert_params),
            // Dummy vector field required for filter parsing path in execute.
            std::make_shared<FieldSchema>(
                "vec", DataType::VECTOR_FP32, 4, false,
                std::make_shared<FlatIndexParams>(MetricType::L2)),
        });
  }

  static Segment::Ptr create_segment() {
    auto segment_meta = std::make_shared<SegmentMeta>();
    segment_meta->set_id(0);

    auto id_map = IDMap::CreateAndOpen("fts_perf_bench", seg_path_ + "/id_map",
                                       true, false);
    auto delete_store = std::make_shared<DeleteStore>("fts_perf_bench");

    Version v1;
    v1.set_schema(*schema_);
    std::string v_path = seg_path_ + "/manifest";
    FileHelper::CreateDirectory(v_path);
    auto vm = VersionManager::Create(v_path, v1);
    if (!vm.has_value()) {
      return nullptr;
    }

    BlockMeta mem_block;
    mem_block.id_ = 0;
    mem_block.type_ = BlockType::SCALAR;
    mem_block.min_doc_id_ = 0;
    mem_block.max_doc_id_ = 0;
    mem_block.doc_count_ = 0;
    segment_meta->set_writing_forward_block(mem_block);

    SegmentOptions options;
    options.read_only_ = false;
    options.enable_mmap_ = true;
    options.max_buffer_size_ = 256 * 1024;

    auto result = Segment::CreateAndOpen(seg_path_, *schema_, 0, 0, id_map,
                                         delete_store, vm.value(), options);
    if (!result) {
      return nullptr;
    }
    return result.value();
  }

  // Generates DocCount() documents with 8 tokens drawn from a 256-word
  // vocabulary (each word hits ~3% of docs), plus a 1% word ("mediumword")
  // and a 0.1% word ("rareword") for selectivity sweeps.
  static void insert_docs(const Segment::Ptr &segment) {
    for (int64_t doc_id = 0; doc_id < DocCount(); ++doc_id) {
      std::string content;
      for (int k = 0; k < 8; ++k) {
        if (k > 0) content += ' ';
        content += "w" + std::to_string((doc_id + k * 31) % 256);
      }
      if (doc_id % 100 == 0) {
        content += " mediumword";
      }
      if (doc_id % 1000 == 0) {
        content += " rareword";
      }

      Doc doc;
      doc.set_pk("pk_" + std::to_string(doc_id));
      doc.set_doc_id(static_cast<uint64_t>(doc_id));
      doc.set<std::string>("content", content);
      doc.set<int32_t>("tag", static_cast<int32_t>(doc_id % 2));
      auto status = segment->insert(doc);
      if (!status.ok()) {
        std::printf("[PERF] fts insert failed at doc %lld: %s\n",
                    static_cast<long long>(doc_id), status.c_str());
        return;
      }
    }
  }

 protected:
  static inline std::string seg_path_ = "./fts_perf_bench_collection";
  static inline CollectionSchema::Ptr schema_;
  static inline std::vector<Segment::Ptr> segments_;
  static inline SQLEngine::Ptr engine_;
};

TEST_F(FtsPerfBench, RareTerm) {
  PERF_SKIP();
  RunBench("fts_match_rare_0.1pct", fts_match("rareword"));
}

TEST_F(FtsPerfBench, MediumTerm) {
  PERF_SKIP();
  RunBench("fts_match_medium_1pct", fts_match("mediumword"));
}

TEST_F(FtsPerfBench, CommonTerm) {
  PERF_SKIP();
  RunBench("fts_match_common_3pct", fts_match("w5"));
}

TEST_F(FtsPerfBench, MultiTermOr) {
  PERF_SKIP();
  RunBench("fts_match_3term_or", fts_match("w1 w2 w3"));
}

TEST_F(FtsPerfBench, MultiTermAnd) {
  PERF_SKIP();
  // Adjacent generated tokens differ by 31 (mod 256), so w1+w32 co-occur.
  RunBench("fts_match_2term_and", fts_match("w1 w32", "AND"));
}

TEST_F(FtsPerfBench, MatchWithInvertedFilter) {
  PERF_SKIP();
  // mediumword only appears in docs whose id % 100 == 0, all of which have
  // tag = 0, so filter on tag = 0 keeps every match.
  RunBench("fts_match_plus_filter", fts_match("mediumword", "", "tag = 0"));
}

// ============================================================================
// Multi-segment benchmarks (sealed IPC segments with heterogeneous stats)
// ============================================================================

class CountingSilentLogger final : public ailego::Logger {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  void log(int, const char *, int, const char *, va_list) override {
    count_.fetch_add(1, std::memory_order_relaxed);
  }
  uint64_t count() const {
    return count_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<uint64_t> count_{0};
};

class ScopedInfoLogger {
 public:
  ScopedInfoLogger()
      : logger_(std::make_shared<CountingSilentLogger>()),
        override_(logger_, ailego::Logger::LEVEL_INFO) {}
  uint64_t count() const {
    return logger_->count();
  }

 private:
  std::shared_ptr<CountingSilentLogger> logger_;
  ScopedLoggerOverride override_;
};

class MultiSegmentPerfBench : public ::testing::Test {
 protected:
  static constexpr uint32_t kDim = 32;

  static void SetUpTestSuite() {
    setup_ok_ = false;
    dir_created_ = false;
    if (!PerfEnabled()) {
      return;
    }
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    root_path_ = "./multi_seg_perf_bench_collection_" + std::to_string(ts);
    FileHelper::RemoveDirectory(root_path_);
    ASSERT_TRUE(FileHelper::CreateDirectory(root_path_));
    dir_created_ = true;
    build_schema();

    const int num_segments = MultiSegmentCount();
    const int64_t docs_per_seg = MultiSegmentDocsPerSeg();

    const auto start = std::chrono::steady_clock::now();
    segments_.reserve(static_cast<size_t>(num_segments));
    for (int seg_idx = 0; seg_idx < num_segments; ++seg_idx) {
      auto seg = create_and_seal_segment(seg_idx, docs_per_seg);
      ASSERT_NE(seg, nullptr) << "failed to create segment " << seg_idx;
      segments_.push_back(std::move(seg));
    }
    const auto end = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    std::printf("[PERF] %-34s | segs=%2d docs=%6lld | total=%9.1fms\n",
                "multi_seg_build_sealed", num_segments,
                static_cast<long long>(num_segments * docs_per_seg), total_ms);
    std::fflush(stdout);

    engine_ = SQLEngine::create(std::make_shared<Profiler>());
    setup_ok_ = (engine_ != nullptr);
  }

  static void TearDownTestSuite() {
    segments_.clear();
    engine_.reset();
    schema_.reset();
    if (dir_created_ && !root_path_.empty()) {
      FileHelper::RemoveDirectory(root_path_);
    }
    dir_created_ = false;
    setup_ok_ = false;
    root_path_.clear();
  }

  void SetUp() override {
    PERF_SKIP();
    ASSERT_TRUE(setup_ok_) << "MultiSegmentPerfBench suite setup failed";
  }

  static std::string make_query_vector() {
    std::vector<float> v(kDim);
    for (uint32_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>(d + 1) * 0.1f;
    }
    std::string raw(v.size() * sizeof(float), '\0');
    std::memcpy(raw.data(), v.data(), raw.size());
    return raw;
  }

  static std::string build_complex_forward_filter() {
    return "(age >= 10 and age <= 80) and "
           "category in ('cat_0', 'cat_1', 'cat_2', 'cat_3', 'cat_4', "
           "'cat_5', 'cat_6', 'cat_7', 'cat_8', 'cat_9', 'cat_10', "
           "'cat_11', 'cat_12', 'cat_13', 'cat_14', 'cat_15') and "
           "(id >= 0 or score > 10.0) and name != 'excluded_user'";
  }

  std::function<Result<DocPtrList>()> vector_query(
      const std::string &filter, int topk = 10, bool include_vector = false,
      bool single_seg = false) const {
    const std::string qvec = make_query_vector();
    return [qvec, filter, topk, include_vector,
            single_seg]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(qvec);
      query.filter_ = filter;
      query.include_vector_ = include_vector;
      query.output_fields_ = {"id", "age", "category"};
      if (single_seg) {
        std::vector<Segment::Ptr> one{segments_.front()};
        return engine_->execute(schema_, query, one);
      }
      return engine_->execute(schema_, query, segments_);
    };
  }

  std::function<Result<DocPtrList>()> fts_query(const std::string &query_string,
                                                const std::string &filter,
                                                int topk = 10,
                                                bool single_seg = false) const {
    return [query_string, filter, topk, single_seg]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = query_string;
      query.target_.clause_ = fts;
      query.filter_ = filter;
      query.output_fields_ = {"id", "age", "category"};
      if (single_seg) {
        std::vector<Segment::Ptr> one{segments_.front()};
        return engine_->execute(schema_, query, one);
      }
      return engine_->execute(schema_, query, segments_);
    };
  }

  std::function<Result<DocPtrList>()> scalar_query(
      const std::string &filter, int topk = 100,
      bool single_seg = false) const {
    return [filter, topk, single_seg]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.filter_ = filter;
      query.output_fields_ = {"id", "age", "category", "name"};
      if (single_seg) {
        std::vector<Segment::Ptr> one{segments_.front()};
        return engine_->execute(schema_, query, one);
      }
      return engine_->execute(schema_, query, segments_);
    };
  }

  std::function<Result<GroupResults>()> group_by_query(
      const std::string &filter, uint32_t group_count = 5,
      uint32_t topk_per_group = 3, bool single_seg = false) const {
    const std::string qvec = make_query_vector();
    return [qvec, filter, group_count, topk_per_group,
            single_seg]() -> Result<GroupResults> {
      GroupByVectorQuery gq;
      gq.target_.field_name_ = "vec";
      gq.target_.set_vector(qvec);
      gq.filter_ = filter;
      gq.group_by_field_name_ = "category";
      gq.group_count_ = group_count;
      gq.topk_per_group_ = topk_per_group;
      gq.output_fields_ = {"id", "age", "category"};
      if (single_seg) {
        std::vector<Segment::Ptr> one{segments_.front()};
        return engine_->execute_group_by(schema_, gq, one);
      }
      return engine_->execute_group_by(schema_, gq, segments_);
    };
  }

 private:
  static void build_schema() {
    auto invert_params = std::make_shared<InvertIndexParams>(true);
    auto fts_params = std::make_shared<FtsIndexParams>(
        "whitespace", std::vector<std::string>{"lowercase"}, "");
    schema_ = std::make_shared<CollectionSchema>(
        "multi_seg_perf_bench",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("id", DataType::INT64, false),
            std::make_shared<FieldSchema>("age", DataType::INT32, false),
            std::make_shared<FieldSchema>("score", DataType::DOUBLE, false),
            std::make_shared<FieldSchema>("category", DataType::STRING, false),
            std::make_shared<FieldSchema>("name", DataType::STRING, false),
            std::make_shared<FieldSchema>("invert_age", DataType::INT32, false,
                                          invert_params),
            std::make_shared<FieldSchema>("invert_tag", DataType::STRING, false,
                                          invert_params),
            std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                          fts_params),
            std::make_shared<FieldSchema>(
                "vec", DataType::VECTOR_FP32, kDim, false,
                std::make_shared<FlatIndexParams>(MetricType::L2)),
        });
  }

  static Segment::Ptr create_and_seal_segment(int seg_idx,
                                              int64_t docs_per_seg) {
    const std::string seg_dir = root_path_ + "/seg_" + std::to_string(seg_idx);
    FileHelper::CreateDirectory(seg_dir);

    auto id_map = IDMap::CreateAndOpen("ms_perf_" + std::to_string(seg_idx),
                                       seg_dir + "/id_map", true, false);
    if (!id_map) {
      std::printf("[PERF] IDMap::CreateAndOpen failed for segment %d\n",
                  seg_idx);
      return nullptr;
    }
    auto delete_store =
        std::make_shared<DeleteStore>("ms_perf_" + std::to_string(seg_idx));

    Version v1;
    v1.set_schema(*schema_);
    v1.set_enable_mmap(true);
    const std::string manifest_dir = seg_dir + "/manifest";
    FileHelper::CreateDirectory(manifest_dir);
    auto vm = VersionManager::Create(manifest_dir, v1);
    if (!vm.has_value()) {
      std::printf("[PERF] VersionManager::Create failed: %s\n",
                  vm.error().c_str());
      return nullptr;
    }

    const uint64_t base_doc_id =
        static_cast<uint64_t>(seg_idx) * static_cast<uint64_t>(docs_per_seg);
    SegmentOptions options;
    options.read_only_ = false;
    options.enable_mmap_ = true;
    options.max_buffer_size_ = 4 * 1024 * 1024;

    auto created = Segment::CreateAndOpen(
        seg_dir, *schema_, static_cast<SegmentID>(seg_idx), base_doc_id, id_map,
        delete_store, vm.value(), options);
    if (!created.has_value()) {
      std::printf("[PERF] Segment::CreateAndOpen failed: %s\n",
                  created.error().c_str());
      return nullptr;
    }
    auto seg = created.value();

    std::vector<float> vec(kDim);
    for (int64_t local = 0; local < docs_per_seg; ++local) {
      const uint64_t gdoc = base_doc_id + static_cast<uint64_t>(local);
      Doc doc;
      doc.set_pk("pk_" + std::to_string(gdoc));
      doc.set_doc_id(gdoc);
      doc.set<int64_t>("id", static_cast<int64_t>(gdoc));
      doc.set<int32_t>("age", static_cast<int32_t>(local % 100));
      doc.set<double>("score", static_cast<double>(local % 100));
      doc.set<std::string>("category", "cat_" + std::to_string(local % 20));
      doc.set<std::string>("name", "user_" + std::to_string(local % 50));

      // Heterogeneous invert_age distribution across segments for
      // `invert_age >= 5`: even segments have 95% >= 5 (CDF estimate ~94% >=
      // 90% threshold -> triggers invert->forward rewrite), odd segments have
      // 5% >= 5 (stays on inverted index).
      int32_t inv_age = 0;
      if (seg_idx % 2 == 0) {
        inv_age = static_cast<int32_t>(local % 100);
      } else {
        inv_age =
            (local % 20 == 0) ? static_cast<int32_t>(50 + (local % 50)) : 0;
      }
      doc.set<int32_t>("invert_age", inv_age);
      doc.set<std::string>("invert_tag", "tag_" + std::to_string(local % 10));

      std::string content = "alpha beta";
      if (local % 4 == 0) content += " gamma";
      if (local % 5 == 0) content += " delta";
      if (local % 20 == 0) content += " rare_token";
      doc.set<std::string>("content", content);

      for (uint32_t d = 0; d < kDim; ++d) {
        vec[d] = static_cast<float>((local + d * 7 + seg_idx) % 64) * 0.05f;
      }
      doc.set<std::vector<float>>("vec", vec);

      auto s = seg->insert(doc);
      if (!s.ok()) {
        std::printf("[PERF] seg->insert failed: %s\n", s.c_str());
        return nullptr;
      }
    }

    auto dump_status = seg->dump();
    if (!dump_status.ok()) {
      std::printf("[PERF] seg->dump failed: %s\n", dump_status.c_str());
      return nullptr;
    }
    seg->remove_writing_forward_block();
    auto meta = *seg->meta();
    seg.reset();

    SegmentOptions ro_options = options;
    ro_options.read_only_ = true;
    auto reopened = Segment::Open(seg_dir, *schema_, meta, id_map, delete_store,
                                  vm.value(), ro_options);
    if (!reopened.has_value()) {
      std::printf("[PERF] Segment::Open failed: %s\n",
                  reopened.error().c_str());
      return nullptr;
    }
    return reopened.value();
  }

 protected:
  static inline std::string root_path_;
  static inline bool dir_created_{false};
  static inline bool setup_ok_{false};
  static inline CollectionSchema::Ptr schema_;
  static inline std::vector<Segment::Ptr> segments_;
  static inline SQLEngine::Ptr engine_;
};

TEST_F(MultiSegmentPerfBench, VectorNoFilter) {
  RunBench("ms_vec_no_filter", vector_query(""));
}

TEST_F(MultiSegmentPerfBench, VectorComplexForwardFilter) {
  RunBench("ms_vec_complex_fwd_filter",
           vector_query(build_complex_forward_filter()));
}

TEST_F(MultiSegmentPerfBench, VectorHeterogeneousInvertFilter) {
  const std::string filter = "invert_age >= 5 and age <= 80";
  // Verify that the heterogeneous distribution actually triggers both
  // rewritten (even segments) and non-rewritten (odd segments) plans.
  auto impl = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  SearchQuery probe;
  probe.topk_ = 10;
  probe.target_.field_name_ = "vec";
  probe.target_.set_vector(make_query_vector());
  probe.filter_ = filter;
  auto base_info = impl->build_query_info(schema_, probe, nullptr);
  ASSERT_TRUE(base_info.has_value()) << base_info.error().c_str();
  auto opt = InvertCondOptimizer::CreateInvertCondOptimizer(schema_.get());
  size_t rewritten_count = 0;
  size_t kept_invert_count = 0;
  for (const auto &seg : segments_) {
    auto info = base_info.value()->clone();
    if (opt->optimize(seg.get(), info.get())) {
      ++rewritten_count;
    } else {
      ++kept_invert_count;
    }
  }
  ASSERT_GT(rewritten_count, 0u);
  ASSERT_GT(kept_invert_count, 0u);

  RunBench("ms_vec_hetero_invert_filter", vector_query(filter));
}

TEST_F(MultiSegmentPerfBench, FtsStructuredQueryNoFilter) {
  RunBench(
      "ms_fts_query_no_filter",
      fts_query("(alpha OR beta) AND (gamma OR delta) AND rare_token", ""));
}

TEST_F(MultiSegmentPerfBench, FtsStructuredQueryWithComplexFilter) {
  RunBench("ms_fts_query_complex_filter",
           fts_query("(alpha OR beta) AND (gamma OR delta) AND rare_token",
                     build_complex_forward_filter()));
}

TEST_F(MultiSegmentPerfBench, GroupByVectorWithComplexFilter) {
  RunBench("ms_groupby_vec_complex_filter",
           group_by_query(build_complex_forward_filter()));
}

TEST_F(MultiSegmentPerfBench, InvertScalarWithComplexFilter) {
  RunBench("ms_invert_scalar_complex",
           scalar_query("invert_tag = 'tag_0' and " +
                        build_complex_forward_filter()));
}

TEST_F(MultiSegmentPerfBench, InvertScalarInfoLogOverhead) {
  ScopedInfoLogger info_log;
  RunBench("ms_invert_scalar_info_log_100",
           scalar_query("invert_tag = 'tag_0'", 100));
  RunBench("ms_invert_scalar_info_log_2000",
           scalar_query("invert_tag = 'tag_0'", 2000));
}

TEST_F(MultiSegmentPerfBench, GroupByInfoLogOverhead) {
  ScopedInfoLogger info_log;
  RunBench("ms_groupby_info_log", group_by_query("invert_tag = 'tag_0'"));
}

TEST_F(MultiSegmentPerfBench, SingleSegmentSealedPaths) {
  RunBench("ss_vec_no_filter", vector_query("", 10, false, true));
  RunBench("ss_vec_include_vec_top100", vector_query("", 100, true, true));
  RunBench("ss_vec_fwd_filter",
           vector_query("age >= 25 and age <= 75", 10, false, true));
  RunBench("ss_fts_no_filter",
           fts_query("(alpha OR beta) AND rare_token", "", 10, true));
  RunBench("ss_groupby_vec", group_by_query("", 5, 3, true));
  RunBench("ss_fwd_scan_low_sel_top20", scalar_query("age < 5", 20, true));
  RunBench("ss_fwd_scan_range_top1000",
           scalar_query("age >= 25 and age <= 75", 1000, true));
  RunBench("ss_invert_plus_fwd_top20",
           scalar_query("invert_tag = 'tag_0' and age < 50", 20, true));
}

TEST_F(MultiSegmentPerfBench, MultiSegmentMaterializationAndScans) {
  RunBench("ms_vec_include_vec_top100", vector_query("", 100, true, false));
  RunBench("ms_fwd_scan_no_filter_top100", scalar_query("", 100, false));
  RunBench("ms_fwd_scan_low_sel_top20", scalar_query("age < 5", 20, false));
  RunBench("ms_fwd_scan_no_match", scalar_query("age < 0", 100, false));
  RunBench("ms_fwd_scan_range_top2000",
           scalar_query("age >= 25 and age <= 75", 2000, false));
}

// ============================================================================
// Selectivity Sweep (HNSW + FTS + Scalar across 0%/2%/7%/30%/95%/hetero)
// + Parquet BufferPool storage fallback benchmarks
// ============================================================================

class SelectivityAndStoragePerfBench : public ::testing::Test {
 protected:
  static constexpr uint32_t kDim = 128;
  static constexpr int kNumSegments = 8;
  static constexpr int64_t kDocsPerSeg = 2000;

  static void SetUpTestSuite() {
    setup_ok_ = false;
    dir_created_ = false;
    if (!PerfEnabled()) {
      return;
    }
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    root_path_ = "./selectivity_storage_perf_bench_" + std::to_string(ts);
    FileHelper::RemoveDirectory(root_path_);
    ASSERT_TRUE(FileHelper::CreateDirectory(root_path_));
    dir_created_ = true;

    build_schema();
    shared_delete_store_ = std::make_shared<DeleteStore>("sel_bench_shared");

    const auto start = std::chrono::steady_clock::now();
    hnsw_segments_.reserve(kNumSegments);
    auto hnsw_params = schema_->get_field("vec")->index_params();
    for (int s = 0; s < kNumSegments; ++s) {
      auto seg = create_sealed_segment(s, /*enable_mmap=*/true, kDocsPerSeg,
                                       /*build_hnsw=*/true);
      ASSERT_NE(seg, nullptr) << "failed to create sealed IPC segment " << s;
      ASSERT_TRUE(seg->vector_index_ready("vec", hnsw_params))
          << "HNSW index was not built on segment " << s;
      hnsw_segments_.push_back(std::move(seg));
    }
    // Add ~2% live deletions into the shared DeleteStore (prime stride avoids
    // colliding with the 2% `local % 100 < 2` bucket).
    for (uint64_t g = 1; g < static_cast<uint64_t>(kNumSegments * kDocsPerSeg);
         g += 53) {
      shared_delete_store_->mark_deleted(g);
    }

    // Build a Parquet (enable_mmap=false) segment to cover BufferPool fallback.
    parquet_segment_ = create_sealed_segment(100, /*enable_mmap=*/false, 4000,
                                             /*build_hnsw=*/false);
    ASSERT_NE(parquet_segment_, nullptr) << "failed to create parquet segment";

    const auto end = std::chrono::steady_clock::now();
    std::printf(
        "[PERF] %-34s | ipc_segs=%d (%lld docs) + parquet (4000) | "
        "total=%9.1fms\n",
        "selectivity_bench_setup", kNumSegments,
        static_cast<long long>(kNumSegments * kDocsPerSeg),
        std::chrono::duration<double, std::milli>(end - start).count());
    std::fflush(stdout);

    engine_ = SQLEngine::create(std::make_shared<Profiler>());
    setup_ok_ = (engine_ != nullptr);
  }

  static void TearDownTestSuite() {
    hnsw_segments_.clear();
    parquet_segment_.reset();
    shared_delete_store_.reset();
    engine_.reset();
    schema_.reset();
    if (dir_created_ && !root_path_.empty()) {
      FileHelper::RemoveDirectory(root_path_);
    }
    dir_created_ = false;
    setup_ok_ = false;
    root_path_.clear();
  }

  void SetUp() override {
    PERF_SKIP();
    ASSERT_TRUE(setup_ok_) << "SelectivityAndStoragePerfBench setup failed";
  }

  static std::string make_query_vector() {
    std::vector<float> v(kDim);
    for (uint32_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>((d * 13) % 31) * 0.03f;
    }
    std::string raw(v.size() * sizeof(float), '\0');
    std::memcpy(raw.data(), v.data(), raw.size());
    return raw;
  }

  std::function<Result<DocPtrList>()> hnsw_query(
      const std::string &filter, int topk = 10, bool include_vector = false,
      bool single_seg = false) const {
    const std::string qvec = make_query_vector();
    return [qvec, filter, topk, include_vector,
            single_seg]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(qvec);
      query.filter_ = filter;
      query.include_vector_ = include_vector;
      query.output_fields_ = {"id", "fwd_pct", "category"};
      if (single_seg) {
        std::vector<Segment::Ptr> one{hnsw_segments_.front()};
        return engine_->execute(schema_, query, one);
      }
      return engine_->execute(schema_, query, hnsw_segments_);
    };
  }

  std::function<Result<DocPtrList>()> fts_sel_query(
      const std::string &filter, int topk = 10,
      const std::string &fts_expr = "alpha AND common") const {
    return [filter, topk, fts_expr]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = fts_expr;
      query.target_.clause_ = fts;
      query.filter_ = filter;
      query.output_fields_ = {"id", "fwd_pct", "category"};
      return engine_->execute(schema_, query, hnsw_segments_);
    };
  }

  std::function<Result<DocPtrList>()> parquet_query(
      const std::string &filter, int topk, bool with_vec = false) const {
    const std::string qvec = make_query_vector();
    return [qvec, filter, topk, with_vec]() -> Result<DocPtrList> {
      SearchQuery query;
      query.topk_ = topk;
      if (with_vec) {
        query.target_.field_name_ = "vec";
        query.target_.set_vector(qvec);
      }
      query.filter_ = filter;
      query.output_fields_ = {"id", "fwd_pct", "category"};
      std::vector<Segment::Ptr> one{parquet_segment_};
      return engine_->execute(schema_, query, one);
    };
  }

 private:
  static void build_schema() {
    auto invert_params = std::make_shared<InvertIndexParams>(true);
    auto fts_params = std::make_shared<FtsIndexParams>(
        "whitespace", std::vector<std::string>{"lowercase"}, "");
    auto hnsw_params =
        std::make_shared<HnswIndexParams>(MetricType::L2, 16, 64);
    schema_ = std::make_shared<CollectionSchema>(
        "selectivity_storage_bench",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("id", DataType::INT64, false),
            std::make_shared<FieldSchema>("fwd_pct", DataType::INT32, false),
            std::make_shared<FieldSchema>("inv_pct", DataType::INT32, false,
                                          invert_params),
            std::make_shared<FieldSchema>("hetero_pct", DataType::INT32, false,
                                          invert_params),
            std::make_shared<FieldSchema>("category", DataType::STRING, false),
            std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                          fts_params),
            std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32, kDim,
                                          false, hnsw_params),
        });
  }

  static Segment::Ptr create_sealed_segment(int seg_idx, bool enable_mmap,
                                            int64_t num_docs, bool build_hnsw) {
    const std::string seg_dir = root_path_ + "/seg_" + std::to_string(seg_idx);
    FileHelper::CreateDirectory(seg_dir);
    auto id_map = IDMap::CreateAndOpen("sel_seg_" + std::to_string(seg_idx),
                                       seg_dir + "/id_map", true, false);
    if (!id_map) return nullptr;

    Version v1;
    v1.set_schema(*schema_);
    v1.set_enable_mmap(enable_mmap);
    const std::string manifest_dir = seg_dir + "/manifest";
    FileHelper::CreateDirectory(manifest_dir);
    auto vm = VersionManager::Create(manifest_dir, v1);
    if (!vm.has_value()) return nullptr;

    const uint64_t base_doc_id =
        static_cast<uint64_t>(seg_idx) * static_cast<uint64_t>(num_docs);
    SegmentOptions options;
    options.read_only_ = false;
    options.enable_mmap_ = enable_mmap;
    options.max_buffer_size_ = 8 * 1024 * 1024;

    auto created = Segment::CreateAndOpen(
        seg_dir, *schema_, static_cast<SegmentID>(seg_idx), base_doc_id, id_map,
        shared_delete_store_, vm.value(), options);
    if (!created.has_value()) return nullptr;
    auto seg = created.value();

    std::vector<float> vec(kDim);
    for (int64_t local = 0; local < num_docs; ++local) {
      const uint64_t gdoc = base_doc_id + static_cast<uint64_t>(local);
      Doc doc;
      doc.set_pk("pk_" + std::to_string(gdoc));
      doc.set_doc_id(gdoc);
      doc.set<int64_t>("id", static_cast<int64_t>(gdoc));
      // Orthogonal [0..99] distributions so `inv_pct < P and fwd_pct < 50`
      // genuinely eliminates ~50% of inverted candidates.
      const int32_t inv_pct = static_cast<int32_t>(local % 100);
      const int32_t fwd_pct =
          static_cast<int32_t>(((local / 100) * 17 + (local % 100) * 37) % 100);
      doc.set<int32_t>("fwd_pct", fwd_pct);
      doc.set<int32_t>("inv_pct", inv_pct);
      // Heterogeneous across segments for `hetero_pct >= 5`:
      // seg % 3 == 0 -> 2% match (BF), seg % 3 == 1 -> 30% match (ANN),
      // seg % 3 == 2 -> 95% match (single-stage forward rewrite).
      int32_t h_pct = 0;
      if (seg_idx % 3 == 0) {
        h_pct = (local % 50 == 0) ? 50 : 0;
      } else if (seg_idx % 3 == 1) {
        h_pct = (local % 10 < 3) ? 50 : 0;
      } else {
        h_pct = inv_pct;
      }
      doc.set<int32_t>("hetero_pct", h_pct);
      doc.set<std::string>("category", "cat_" + std::to_string(local % 20));
      doc.set<std::string>("content", (local % 2 == 0) ? "alpha common token"
                                                       : "beta common other");
      for (uint32_t d = 0; d < kDim; ++d) {
        // Deterministic splitmix64 PRNG per (seg_idx, local, d) so all 16,000
        // vectors are distinct and non-periodic for realistic HNSW graphs.
        uint64_t z = (static_cast<uint64_t>(seg_idx + 1) << 40) ^
                     (static_cast<uint64_t>(local) << 12) ^
                     static_cast<uint64_t>(d);
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        vec[d] = static_cast<float>(z & 0xFFFFU) * (1.0f / 65536.0f);
      }
      doc.set<std::vector<float>>("vec", vec);
      if (!seg->insert(doc).ok()) return nullptr;
    }

    if (!seg->dump().ok()) return nullptr;
    seg->remove_writing_forward_block();
    SegmentMeta meta = *seg->meta();
    if (build_hnsw) {
      SegmentMeta::Ptr indexed_meta;
      std::unordered_map<std::string, VectorColumnIndexer::Ptr> vec_indexers;
      std::unordered_map<std::string, VectorColumnIndexer::Ptr> quant_indexers;
      if (!seg->create_all_vector_indexes(0, &indexed_meta, &vec_indexers,
                                          &quant_indexers)
               .ok() ||
          !indexed_meta) {
        return nullptr;
      }
      meta = *indexed_meta;
    }
    seg.reset();

    SegmentOptions ro = options;
    ro.read_only_ = true;
    auto reopened = Segment::Open(seg_dir, *schema_, meta, id_map,
                                  shared_delete_store_, vm.value(), ro);
    if (!reopened.has_value()) return nullptr;
    return reopened.value();
  }

 protected:
  static inline std::string root_path_;
  static inline bool dir_created_{false};
  static inline bool setup_ok_{false};
  static inline CollectionSchema::Ptr schema_;
  static inline DeleteStore::Ptr shared_delete_store_;
  static inline std::vector<Segment::Ptr> hnsw_segments_;
  static inline Segment::Ptr parquet_segment_;
  static inline SQLEngine::Ptr engine_;
};

TEST_F(SelectivityAndStoragePerfBench, HnswSelectivitySweep) {
  // Inverted filter sweep across 0% / 2% (BF) / 7% (BF) / 30% (ANN) / 95%
  // (single-stage forward) / heterogeneous.
  RunBench("hnsw_inv_0pct", hnsw_query("inv_pct < 0"));
  RunBench("hnsw_inv_2pct_bf", hnsw_query("inv_pct < 2"));
  RunBench("hnsw_inv_2pct_bf_plus_fwd",
           hnsw_query("inv_pct < 2 and fwd_pct < 50"));
  RunBench("hnsw_inv_7pct_bf", hnsw_query("inv_pct < 7"));
  RunBench("hnsw_inv_30pct_ann", hnsw_query("inv_pct < 30"));
  RunBench("hnsw_inv_30pct_plus_fwd",
           hnsw_query("inv_pct < 30 and fwd_pct < 50"));
  RunBench("hnsw_inv_95pct_single_stage", hnsw_query("inv_pct >= 5"));
  RunBench("hnsw_hetero_3mode", hnsw_query("hetero_pct >= 5"));
  // Pure forward filter sweep on HNSW (two-stage precomputed bitmap).
  RunBench("hnsw_fwd_2pct", hnsw_query("fwd_pct < 2"));
  RunBench("hnsw_fwd_30pct", hnsw_query("fwd_pct < 30"));
  RunBench("hnsw_fwd_95pct", hnsw_query("fwd_pct >= 5"));
  // High-dim vector payload materialization (single & multi segment).
  RunBench("hnsw_ss_no_filter_inc_vec", hnsw_query("", 50, true, true));
  RunBench("hnsw_ms_no_filter_inc_vec", hnsw_query("", 50, true, false));
}

TEST_F(SelectivityAndStoragePerfBench, FtsSelectivitySweep) {
  // 2% <= 5% (FTS BF), 7% > 5% (FTS WAND + DocFilter), 30% (ANN/WAND),
  // 95% >= 90% (single-stage forward).
  RunBench("fts_inv_0pct", fts_sel_query("inv_pct < 0"));
  RunBench("fts_inv_2pct_bf", fts_sel_query("inv_pct < 2"));
  RunBench("fts_inv_2pct_bf_plus_fwd",
           fts_sel_query("inv_pct < 2 and fwd_pct < 50"));
  RunBench("fts_inv_7pct_wand",
           fts_sel_query("inv_pct < 7", 10, "alpha OR common"));
  RunBench("fts_inv_30pct_wand",
           fts_sel_query("inv_pct < 30", 10, "alpha OR common"));
  RunBench("fts_inv_95pct_single_stage", fts_sel_query("inv_pct >= 5"));
  RunBench("fts_fwd_30pct", fts_sel_query("fwd_pct < 30"));
}

TEST_F(SelectivityAndStoragePerfBench, ParquetFallbackPaths) {
  RunBench("parquet_fwd_no_filter_top20", parquet_query("", 20, false));
  RunBench("parquet_fwd_5pct_top20", parquet_query("fwd_pct < 5", 20, false));
  RunBench("parquet_fwd_50pct_top2000",
           parquet_query("fwd_pct < 50", 2000, false));
  RunBench("parquet_inv_plus_fwd_top20",
           parquet_query("inv_pct < 30 and fwd_pct < 50", 20, false));
  RunBench("parquet_vec_fwd_30pct", parquet_query("fwd_pct < 30", 10, true));
}

}  // namespace zvec::sqlengine
