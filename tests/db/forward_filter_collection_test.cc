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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <unordered_map>
#include <ailego/pattern/defer.h>
#include <arrow/memory_pool.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/unpublished_artifact_guard.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/memory_forward_store.h"
#include "db/index/storage/mmap_forward_store.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "db/index/storage/wal/wal_file.h"
#include "fts_rollover_test_helper.h"

namespace zvec::ailego {
struct MemoryLimitPoolTestPeer {
  static auto pause_background_eviction(MemoryLimitPool &pool) {
    const bool running = pool.bg_running_.load();
    if (running) pool.stop_background_evictor();
    return ScopeGuard::Make([&pool, running] {
      if (running) pool.start_background_evictor();
    });
  }
};
}  // namespace zvec::ailego

namespace zvec::test {
namespace {
// Death tests can open a collection before the budget tests. Configure the
// process-wide pool before either fixture initializes GlobalResource.
Status InitializeForwardTestConfig() {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = MIN_MEMORY_LIMIT_BYTES;
  config.query_thread_count = 4;
  config.invert_to_forward_scan_ratio = 0;
  return GlobalConfig::Instance().initialize(config);
}

// Observe forward access preparation and stop at a deterministic point without
// adding test branches to the candidate-fetch hot path. Register before
// starting workers and restore only after all workers have joined.
class ForwardAccessProbe final : public ailego::Logger {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  void log(int, const char *, int, const char *format, va_list args) override {
    char text[4096];
    vsnprintf(text, sizeof(text), format, args);
    const std::string message(text);
    if (message.find("query_params has bf_pks, but block_bf_pks[") !=
        std::string::npos) {
      ++skipped_vector_blocks;
      return;
    }
    if (message.find("invert_to_forward_rewrite[applied]") !=
        std::string::npos) {
      ++forward_rewrites;
      return;
    }
    if (message.find("Fetch shared block layout scan") != std::string::npos) {
      ++fetch_shared_block_scans;
      return;
    }
    if (message.find("Batch fetch direct pending range") != std::string::npos) {
      ++direct_pending_ranges;
      return;
    }
    if (message.find("Forward filter view:") != std::string::npos) {
      ++views;
      return;
    }
    if (message.find("Forward filter locked fetch:") != std::string::npos) {
      ++locked;
      return;
    }
    if (message.find("Forward filter evaluator:") == std::string::npos) return;
    if (message.find("backend[row_interpreter]") != std::string::npos) {
      ++row_interpreter;
    } else if (message.find("backend[arrow]") != std::string::npos) {
      ++arrow;
    }
    // Pause after preparation so lifetime tests exercise the predicate the
    // query will actually use.
    std::unique_lock<std::mutex> lock(mutex);
    entered = true;
    cv.notify_all();
    cv.wait(lock, [&] { return !block; });
  }
  bool wait_entered() {
    std::unique_lock<std::mutex> lock(mutex);
    return cv.wait_for(lock, std::chrono::seconds(10), [&] { return entered; });
  }
  void release() {
    std::lock_guard<std::mutex> lock(mutex);
    block = false;
    cv.notify_all();
  }
  int prepared() const {
    return locked.load() + views.load();
  }
  std::atomic<int> fetch_shared_block_scans{0};
  std::atomic<int> direct_pending_ranges{0};
  std::atomic<int> skipped_vector_blocks{0}, forward_rewrites{0};
  std::atomic<int> locked{0}, views{0}, row_interpreter{0}, arrow{0};
  std::mutex mutex;
  std::condition_variable cv;
  bool entered{false}, block{false};
};
}  // namespace

class ForwardFilterCollectionTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_TRUE(InitializeForwardTestConfig().ok());
    FileHelper::RemoveDirectory(path_);
    probe_ = std::make_shared<ForwardAccessProbe>();
    previous_ = ailego::LoggerBroker::Register(probe_);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  }
  void TearDown() override {
    collection_.reset();
    ailego::LoggerBroker::Register(previous_);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
    FileHelper::RemoveDirectory(path_);
  }
  void create_empty(int segment_size) {
    CollectionSchema schema("forward_collection");
    schema.set_max_doc_count_per_segment(segment_size);
    schema.add_field(std::make_shared<FieldSchema>(
        "value", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(std::make_shared<FieldSchema>("bitmap", DataType::INT32));
    schema.add_field(std::make_shared<FieldSchema>(
        "inverted", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(false)));
    schema.add_field(std::make_shared<FieldSchema>(
        "bucket", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(false)));
    schema.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
    schema.add_field(std::make_shared<FieldSchema>(
        "label", DataType::STRING, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100)));
    auto created = Collection::CreateAndOpen(
        path_, schema, CollectionOptions{false, GetParam()});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    collection_ = created.value();
  }
  void create(int segment_size = 1000) {
    ASSERT_NO_FATAL_FAILURE(create_empty(segment_size));
    std::vector<Doc> docs;
    const int count = segment_size == 1000 ? 2096 : 96;
    for (int i = 0; i < count; ++i) {
      auto item = doc(i);
      if (i >= 96) {
        item.set<int32_t>("value", -100);
        item.set<int32_t>("bitmap", -100);
        item.set<int32_t>("inverted", -100);
      }
      docs.push_back(std::move(item));
      if (docs.size() == 512 || i + 1 == count) {
        auto inserted = collection_->insert(docs);
        ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
        for (const auto &status : inserted.value())
          ASSERT_TRUE(status.ok()) << status.message();
        docs.clear();
      }
    }
    auto removed = collection_->delete_({"pk_60"});
    ASSERT_TRUE(removed.has_value());
    auto replacement = doc(61);
    replacement.set<int32_t>("value", -1);
    replacement.set<int32_t>("bitmap", -1);
    replacement.set<int32_t>("inverted", -1);
    std::vector<Doc> replacements{replacement};
    auto updated = collection_->upsert(replacements);
    ASSERT_TRUE(updated.has_value());
    for (const auto &status : updated.value()) ASSERT_TRUE(status.ok());
  }
  Doc doc(int i) {
    Doc value;
    value.set_pk("pk_" + std::to_string(i));
    value.set<int32_t>("value", i);
    value.set<int32_t>("bitmap", i);
    value.set<int32_t>("inverted", i);
    value.set<int32_t>("bucket", i % 4);
    value.set<std::string>("text", "common document");
    value.set<std::string>("label", "common document");
    value.set<std::vector<float>>("vec", {static_cast<float>(i), 1, 2, 3});
    return value;
  }
  SearchQuery query(std::string filter = "value > 48") {
    SearchQuery q;
    q.topk_ = 8;
    q.filter_ = std::move(filter);
    q.output_fields_ = std::vector<std::string>{"value", "bucket"};
    q.target_.field_name_ = "vec";
    q.target_.query_params_ = std::make_shared<HnswQueryParams>(200);
    const std::vector<float> vector{60.25f, 1, 2, 3};
    q.target_.set_vector(
        std::string(reinterpret_cast<const char *>(vector.data()),
                    vector.size() * sizeof(float)));
    return q;
  }
  void reopen() {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    auto opened = Collection::Open(path_, CollectionOptions{true, GetParam()});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = opened.value();
    reset_probe();
  }
  void expect_sealed_access() const {
    EXPECT_GT(probe_->prepared(), 0);
    EXPECT_EQ(probe_->row_interpreter.load(), probe_->views.load());
    EXPECT_EQ(probe_->arrow.load(), probe_->locked.load());
    if (GetParam()) {
      EXPECT_GT(probe_->views.load(), 0);
      EXPECT_EQ(probe_->locked.load(), 0);
    } else {
      EXPECT_EQ(probe_->views.load(), 0);
      EXPECT_GT(probe_->locked.load(), 0);
    }
  }
  void reset_probe() {
    probe_->skipped_vector_blocks = 0;
    probe_->forward_rewrites = 0;
    probe_->locked = 0;
    probe_->views = 0;
    probe_->row_interpreter = 0;
    probe_->arrow = 0;
  }
  std::set<std::string> keys(const Result<DocPtrList> &result) {
    EXPECT_TRUE(result.has_value()) << (result ? "" : result.error().message());
    std::set<std::string> out;
    if (result)
      for (const auto &doc : result.value()) out.insert(doc->pk());
    return out;
  }
  const std::string path_{"./forward_filter_collection_test_data"};
  Collection::Ptr collection_;
  std::shared_ptr<ForwardAccessProbe> probe_;
  ailego::Logger::Pointer previous_;
};

TEST_P(ForwardFilterCollectionTest,
       WritableReadOnlyVectorFtsBitmapAndInvertedParity) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_TRUE(collection_->optimize().ok());
  auto forward = query();
  const auto baseline = keys(collection_->query(forward));
  ASSERT_EQ(baseline.size(), 8u);
  EXPECT_EQ(baseline.count("pk_60"), 0u);
  EXPECT_EQ(baseline.count("pk_61"), 0u);
  expect_sealed_access();
  auto fts = query();
  fts.topk_ = 96;
  fts.target_.field_name_ = "text";
  fts.target_.clause_ = FtsClause{"common", ""};
  fts.target_.query_params_.reset();
  const int before_fts = probe_->prepared();
  const auto fts_baseline = keys(collection_->query(fts));
  ASSERT_EQ(fts_baseline.size(), 45u);
  EXPECT_GT(probe_->prepared(), before_fts);
  expect_sealed_access();
  const auto unfiltered = keys(collection_->query(query("")));
  reopen();
  EXPECT_EQ(keys(collection_->query(forward)), baseline);
  EXPECT_GT(probe_->prepared(), 0);
  expect_sealed_access();
  int readers = probe_->prepared();
  EXPECT_EQ(keys(collection_->query(query("bitmap > 48"))), baseline);
  std::string inverted = "inverted IN (49";
  for (int i = 50; i < 96; ++i) inverted += "," + std::to_string(i);
  inverted += ")";
  EXPECT_EQ(keys(collection_->query(query(inverted))), baseline);
  EXPECT_EQ(keys(collection_->query(query(""))), unfiltered);
  EXPECT_EQ(probe_->prepared(), readers);
  EXPECT_EQ(keys(collection_->query(fts)), fts_baseline);
  EXPECT_GT(probe_->prepared(), readers);
  for (const auto &condition :
       {"value IN (49, 50, 51, 52, 53, 54, 55, 56)",
        "value > 48 AND value NOT IN (60, 61)", "value > 48 AND value < 90"}) {
    auto result = collection_->query(query(condition));
    ASSERT_TRUE(result.has_value()) << result.error().message();
    for (const auto &item : result.value()) {
      EXPECT_NE(item->pk(), "pk_60");
      EXPECT_NE(item->pk(), "pk_61");
    }
  }
}

TEST_P(ForwardFilterCollectionTest, SealedVectorRangeAtZeroThreshold) {
  // Only "value" builds range buckets. The constant "inverted" and the
  // four-valued "bucket" have range optimization disabled.
  ASSERT_NO_FATAL_FAILURE(create_empty(2048));
  for (int base = 0; base < 6144; base += 512) {
    std::vector<Doc> docs;
    for (int i = base; i < base + 512; ++i) {
      docs.push_back(doc(i));
      docs.back().set<int32_t>("inverted", 7);
    }
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    for (const auto &status : inserted.value()) ASSERT_TRUE(status.ok());
  }
  ASSERT_TRUE(collection_->optimize().ok());
  auto removed = collection_->delete_({"pk_59"});
  ASSERT_TRUE(removed.has_value());
  ASSERT_EQ(removed->size(), 1u);
  ASSERT_TRUE(removed->front().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Retain live tombstones even when no candidate needs a range check.
  const auto baseline = keys(collection_->query(query("")));
  ASSERT_EQ(baseline.size(), 8u);
  ASSERT_EQ(baseline.count("pk_59"), 0u);
  for (const auto *predicate :
       {"value >= 0", "value <= 6143", "inverted >= 7", "bucket <= 3"}) {
    SCOPED_TRACE(predicate);
    reset_probe();
    EXPECT_EQ(keys(collection_->query(query(predicate))), baseline);
    EXPECT_EQ(probe_->prepared(), 0);
    EXPECT_EQ(probe_->skipped_vector_blocks.load(), 0);
  }
  // A proven empty segment never reaches the combined vector indexer's
  // empty-key fallback, even when the rewrite threshold is zero.
  for (const auto *predicate : {"value < 0", "value > 6143", "inverted < 7",
                                "inverted > 7", "bucket < 0"}) {
    SCOPED_TRACE(predicate);
    reset_probe();
    EXPECT_TRUE(keys(collection_->query(query(predicate))).empty());
    EXPECT_EQ(probe_->prepared(), 0);
    EXPECT_EQ(probe_->skipped_vector_blocks.load(), 0);
  }
  // A partial range still requires candidate checks on all three segments.
  reset_probe();
  auto partial = collection_->query(query("bucket >= 3"));
  ASSERT_TRUE(partial.has_value()) << partial.error().message();
  ASSERT_EQ(partial->size(), 8u);
  for (const auto &hit : *partial) {
    EXPECT_EQ(hit->get<int32_t>("bucket"), 3);
    EXPECT_NE(hit->pk(), "pk_59");
  }
  EXPECT_EQ(probe_->prepared(), 3);
  // Only the middle segment needs a candidate check. The first matches
  // entirely and the last is empty.
  reset_probe();
  EXPECT_EQ(keys(collection_->query(query("value < 3000"))), baseline);
  EXPECT_EQ(probe_->prepared(), 1);
  EXPECT_EQ(probe_->skipped_vector_blocks.load(), 0);
  // The histogram estimates zero even for the inclusive maximum. Only the
  // first two segments are empty. The last follows the configured threshold.
  reset_probe();
  EXPECT_EQ(keys(collection_->query(query("value >= 6143"))),
            (std::set<std::string>{"pk_6143"}));
  EXPECT_EQ(probe_->prepared(), 1);
  EXPECT_EQ(probe_->skipped_vector_blocks.load(), 0);
  EXPECT_EQ(keys(collection_->query(query("value <= 6143 AND value = 58"))),
            (std::set<std::string>{"pk_58"}));

  // A scalar-only query keeps the original ratio rule on every segment.
  SearchQuery scalar;
  scalar.topk_ = 8;
  scalar.filter_ = "value >= 6143";
  scalar.output_fields_ = std::vector<std::string>{"value"};
  reset_probe();
  EXPECT_EQ(keys(collection_->query(scalar)),
            (std::set<std::string>{"pk_6143"}));
  EXPECT_EQ(probe_->forward_rewrites.load(), 3);
}

TEST_P(ForwardFilterCollectionTest, OptimizerBackendSelection) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  const std::set<std::string> expected{"pk_56", "pk_57", "pk_58", "pk_59",
                                       "pk_62", "pk_63", "pk_64", "pk_65"};
  EXPECT_EQ(keys(collection_->query(query("value > 48 AND value < 90"))),
            expected);
  expect_sealed_access();
  reset_probe();
  EXPECT_EQ(keys(collection_->query(
                query("value > 48 AND label >= 'comm' AND label < 'd'"))),
            expected);
  expect_sealed_access();
  // These plans return the same keys without preparing a per-candidate filter.
  for (const auto *condition :
       {"bitmap > 48", "value > 48 AND label LIKE 'comm_n%'",
        "value IN (56,57,58,59,62,63,64,65)"}) {
    SCOPED_TRACE(condition);
    reset_probe();
    EXPECT_EQ(keys(collection_->query(query(condition))), expected);
    EXPECT_EQ(probe_->prepared(), 0);
    EXPECT_EQ(probe_->row_interpreter.load(), 0);
    EXPECT_EQ(probe_->arrow.load(), 0);
  }
  reset_probe();
  EXPECT_EQ(keys(collection_->query(query("value = 59"))),
            (std::set<std::string>{"pk_59"}));
  EXPECT_EQ(probe_->prepared(), 0);
}

TEST_P(ForwardFilterCollectionTest, CandidateIdsInLaterSegments) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto request = query("value > -101 AND value < -99");
  const std::vector<float> vector{1500.25f, 1, 2, 3};
  request.target_.set_vector(
      std::string(reinterpret_cast<const char *>(vector.data()),
                  vector.size() * sizeof(float)));
  const std::set<std::string> expected{"pk_1497", "pk_1498", "pk_1499",
                                       "pk_1500", "pk_1501", "pk_1502",
                                       "pk_1503", "pk_1504"};
  EXPECT_EQ(keys(collection_->query(request)), expected);
  expect_sealed_access();
  // Concurrent queries compile their own predicates and must return the same
  // keys across segments.
  std::vector<std::future<std::set<std::string>>> readers;
  for (int i = 0; i < 4; ++i) {
    readers.push_back(std::async(
        std::launch::async, [&] { return keys(collection_->query(request)); }));
  }
  for (auto &reader : readers) EXPECT_EQ(reader.get(), expected);
  expect_sealed_access();
}

TEST_P(ForwardFilterCollectionTest, MultiQueryGroupByAndErrors) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  ASSERT_TRUE(collection_->optimize().ok());
  reopen();
  auto single = query();
  MultiQuery multi;
  multi.queries = {{single.target_, 8}, {single.target_, 8}};
  multi.topk = 8;
  multi.filter = single.filter_;
  multi.output_fields = single.output_fields_;
  EXPECT_EQ(keys(collection_->query(multi)), keys(collection_->query(single)));
  GroupByVectorQuery grouped;
  grouped.target_ = single.target_;
  grouped.filter_ = single.filter_;
  grouped.output_fields_ = single.output_fields_;
  grouped.group_by_field_name_ = "bucket";
  grouped.group_count_ = 4;
  grouped.topk_per_group_ = 2;
  auto groups = collection_->group_by_query(grouped);
  ASSERT_TRUE(groups.has_value()) << groups.error().message();
  ASSERT_EQ(groups->size(), 4u);
  for (const auto &group : groups.value()) {
    ASSERT_EQ(group.docs_.size(), 2u);
    for (const auto &item : group.docs_)
      EXPECT_GT(item.get<int32_t>("value").value(), 48);
  }
  EXPECT_GT(probe_->prepared(), 0);
  expect_sealed_access();
  single.filter_ = "missing > 1";
  EXPECT_FALSE(collection_->query(single).has_value());
  multi.filter = single.filter_;
  EXPECT_FALSE(collection_->query(multi).has_value());
  EXPECT_TRUE(collection_->close().ok());
}

TEST_P(ForwardFilterCollectionTest, CloseWaitsForActiveFanout) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_TRUE(collection_->optimize().ok());
  reopen();
  probe_->block = true;
  auto pending = std::async(std::launch::async,
                            [&] { return collection_->query(query()); });
  const bool entered = probe_->wait_entered();
  EXPECT_TRUE(entered);
  std::promise<void> closing;
  auto closed = std::async(std::launch::async, [&] {
    closing.set_value();
    return collection_->close();
  });
  closing.get_future().wait();
  EXPECT_EQ(closed.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  probe_->release();
  EXPECT_EQ(keys(pending.get()).size(), 8u);
  EXPECT_TRUE(closed.get().ok());
  EXPECT_GT(probe_->prepared(), 0);
  expect_sealed_access();
}

TEST_P(ForwardFilterCollectionTest, DropColumnWaitsForCapturedQuery) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_TRUE(collection_->optimize().ok());
  probe_->block = true;
  auto pending = std::async(std::launch::async,
                            [&] { return collection_->query(query()); });
  EXPECT_TRUE(probe_->wait_entered());
  std::promise<void> started;
  auto dropping = std::async(std::launch::async, [&] {
    started.set_value();
    return collection_->drop_column("value");
  });
  started.get_future().wait();
  EXPECT_EQ(dropping.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  probe_->release();
  auto result = pending.get();
  auto dropped = dropping.get();
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_EQ(keys(result).size(), 8u);
  ASSERT_TRUE(dropped.ok()) << dropped.message();
  EXPECT_FALSE(collection_->query(query()).has_value());
  auto surviving = query("bitmap > 48");
  surviving.output_fields_ = std::vector<std::string>{"bitmap", "bucket"};
  EXPECT_EQ(keys(collection_->query(surviving)).size(), 8u);
  expect_sealed_access();
}

TEST_P(ForwardFilterCollectionTest, WritableFlushSwitchOptimizeAndDdlHybrid) {
  ASSERT_NO_FATAL_FAILURE(create());
  EXPECT_EQ(keys(collection_->query(query())).size(), 8u);
  EXPECT_GT(probe_->locked.load(), 0);  // The active writing segment.
  EXPECT_EQ(probe_->views.load() > 0, GetParam());  // Sealed IPC only.
  reset_probe();
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_EQ(keys(collection_->query(query())).size(), 8u);
  EXPECT_GT(probe_->locked.load(),
            0);  // Flush does not seal the writing segment.
  EXPECT_EQ(probe_->views.load() > 0, GetParam());
  reset_probe();
  ASSERT_TRUE(collection_->optimize().ok());
  EXPECT_EQ(keys(collection_->query(query())).size(), 8u);
  expect_sealed_access();
  ASSERT_TRUE(
      collection_
          ->add_column(std::make_shared<FieldSchema>("extra", DataType::INT32),
                       "value + 1")
          .ok());
  EXPECT_EQ(keys(collection_->query(query())).size(), 8u);
  expect_sealed_access();
}

TEST_P(ForwardFilterCollectionTest, ScalarBatchFetchAcrossColumnFiles) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(collection_->add_column(extra, "").ok());

  const std::vector<std::string> keys{"pk_7", "pk_2", "pk_7", "pk_4"};
  const std::vector<std::string> fields{"label", "value", "extra"};
  probe_->fetch_shared_block_scans = 0;
  auto rows = collection_->fetch(keys, fields, false);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(rows->size(), 3u);
  for (int id : {7, 2, 4}) {
    const auto &row = rows->at("pk_" + std::to_string(id));
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->doc_id(), id);
    EXPECT_EQ(row->get<int32_t>("value"), id);
    EXPECT_EQ(row->get<std::string>("label"), "common document");
    EXPECT_FALSE(row->has("extra"));
  }
  // IPC must gather one row at a time across files so a whole request's
  // strings never have to fit one Arrow array. Parquet keeps its batch.
  EXPECT_EQ(probe_->fetch_shared_block_scans.load(), GetParam() ? 3 : 1);

  // The extra file alone must not disable batching for the original fields.
  probe_->fetch_shared_block_scans = 0;
  auto original =
      collection_->fetch(keys, std::vector<std::string>{"label"}, false);
  ASSERT_TRUE(original.has_value()) << original.error().message();
  ASSERT_EQ(original->size(), rows->size());
  ASSERT_NE(original->at("pk_7"), nullptr);
  EXPECT_EQ(original->at("pk_7")->get<std::string>("label"), "common document");
  EXPECT_EQ(probe_->fetch_shared_block_scans.load(), 1);
}

TEST_P(ForwardFilterCollectionTest, ScalarBatchFetchWithPendingRows) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  const std::vector<std::string> fields{"value"};
  probe_->fetch_shared_block_scans = 0;
  auto pending = collection_->fetch({"pk_7", "pk_2", "pk_7"}, fields, false);
  ASSERT_TRUE(pending.has_value()) << pending.error().message();
  ASSERT_EQ(pending->size(), 2u);
  for (int id : {7, 2}) {
    const auto &row = pending->at("pk_" + std::to_string(id));
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->doc_id(), id);
    EXPECT_EQ(row->get<int32_t>("value"), id);
  }
  // Buffered point reads already know the writing store's row range.
  EXPECT_EQ(probe_->fetch_shared_block_scans.load(), GetParam() ? 1 : 0);

  ASSERT_TRUE(collection_->flush().ok());
  std::vector<Doc> docs{doc(100), doc(101)};
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), docs.size());
  for (const auto &status : *inserted) ASSERT_TRUE(status.ok());
  probe_->fetch_shared_block_scans = 0;
  auto mixed = collection_->fetch({"pk_101", "pk_2", "pk_100"}, fields, false);
  ASSERT_TRUE(mixed.has_value()) << mixed.error().message();
  for (int id : {101, 2, 100}) {
    const auto &row = mixed->at("pk_" + std::to_string(id));
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->get<int32_t>("value"), id);
  }
  if (GetParam()) {
    EXPECT_EQ(probe_->fetch_shared_block_scans.load(), 1);
    return;
  }

  // After two flushes, resolve all pending keys once using the new base row.
  ASSERT_TRUE(collection_->flush().ok());
  std::vector<Doc> tail{doc(102), doc(103), doc(104)};
  auto appended = collection_->insert(tail);
  ASSERT_TRUE(appended.has_value()) << appended.error().message();
  for (const auto &status : *appended) ASSERT_TRUE(status.ok());
  probe_->direct_pending_ranges = 0;
  probe_->fetch_shared_block_scans = 0;
  auto rows = collection_->fetch({"pk_104", "pk_102", "pk_103"}, fields, false);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  for (int id : {104, 102, 103}) {
    const auto &row = rows->at("pk_" + std::to_string(id));
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->get<int32_t>("value"), id);
  }
  EXPECT_EQ(probe_->direct_pending_ranges.load(), 1);
  EXPECT_EQ(probe_->fetch_shared_block_scans.load(), 0);
}

TEST_P(ForwardFilterCollectionTest, AppendAfterPreparationIsEvaluatedLive) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  probe_->block = true;
  auto pending = std::async(std::launch::async,
                            [&] { return collection_->query(query()); });
  EXPECT_TRUE(probe_->wait_entered());
  // The query holds its collection guard but no segment lock, so a writer can
  // publish nearer vectors after the forward filter was prepared.
  auto writing = std::async(std::launch::async, [&] {
    auto matching = doc(10000);
    matching.set<std::vector<float>>("vec", {60.25f, 1, 2, 3});
    auto rejected = doc(10001);
    rejected.set<int32_t>("value", -5);
    rejected.set<std::vector<float>>("vec", {60.25f, 1, 2, 3});
    std::vector<Doc> docs{matching, rejected};
    return collection_->insert(docs);
  });
  EXPECT_EQ(writing.wait_for(std::chrono::seconds(10)),
            std::future_status::ready);
  probe_->release();
  auto written = writing.get();
  ASSERT_TRUE(written.has_value());
  for (const auto &status : written.value()) ASSERT_TRUE(status.ok());
  // Locked fetch on the writing segment evaluates rows appended after
  // preparation against the predicate, as on main.
  auto before = keys(pending.get());
  EXPECT_EQ(before.size(), 8u);
  EXPECT_EQ(before.count("pk_10000"), 1u);
  EXPECT_EQ(before.count("pk_10001"), 0u);
  auto after = keys(collection_->query(query()));
  EXPECT_EQ(after.count("pk_10000"), 1u);
  EXPECT_EQ(after.count("pk_10001"), 0u);
  EXPECT_GT(probe_->locked.load(), 0);
  EXPECT_EQ(probe_->views.load(), 0);
}

namespace {
struct ThrowingFileOps {
  inline static thread_local std::vector<std::string> removed;

  static void RemoveFile(const std::string &path) {
    removed.push_back(path);
    if (path == "bad_file") throw std::bad_alloc();
  }

  static std::error_code RemoveUnpublishedIndex(
      const std::filesystem::path &path) {
    if (path == "bad_file") throw std::bad_alloc();
    if (path == "busy_file") return std::make_error_code(std::errc::io_error);
    return {};
  }

  static void RemoveDirectory(const std::string &path) {
    removed.push_back(path);
    if (path == "bad_dir") throw std::bad_alloc();
  }
};
}  // namespace

TEST(UnpublishedArtifactGuardTest, NestedBuildRetriesOnlyFailedIndexUnlinks) {
  using Guard = BasicUnpublishedArtifactGuard<ThrowingFileOps>;
  static_assert(!noexcept(Guard(nullptr)));
  std::list<std::string> pending;
  {
    Guard task;
    task.set_pending_index_unlinks(&pending);
    Guard completed(&task);
    completed.add_file("busy_file");
    completed.release_to(&task);
    Guard cancelled(&task);
    cancelled.add_file("good_file");
    cancelled.add_file("bad_file");
  }
  EXPECT_EQ(pending, (std::list<std::string>{"bad_file", "busy_file"}));
}

TEST(UnpublishedArtifactGuardTest, CleanupContinuesAfterAllocationFailure) {
  using Guard = BasicUnpublishedArtifactGuard<ThrowingFileOps>;
  ThrowingFileOps::removed.clear();
  {
    Guard parent;
    parent.add_file("good_file");
    parent.add_directory("good_dir");
    {
      Guard child;
      child.add_file("bad_file");
      child.add_directory("bad_dir");
      static_assert(noexcept(child.release_to(&parent)));
      child.release_to(&parent);
    }
    EXPECT_TRUE(ThrowingFileOps::removed.empty());
  }
  EXPECT_EQ(ThrowingFileOps::removed,
            (std::vector<std::string>{"bad_file", "good_file", "bad_dir",
                                      "good_dir"}));
}

TEST(UnpublishedArtifactGuardTest,
     PreparedDirectoryArmsWithoutAllocationAndUnarmedDoesNotRemove) {
  using Guard = BasicUnpublishedArtifactGuard<ThrowingFileOps>;
  ThrowingFileOps::removed.clear();
  {
    auto unarmed = Guard::prepare_directory("unarmed_dir");
    (void)unarmed;
  }
  EXPECT_TRUE(ThrowingFileOps::removed.empty());

  {
    Guard guard;
    auto armed = Guard::prepare_directory("armed_dir");
    static_assert(noexcept(guard.arm(armed)));
    guard.arm(armed);
  }
  EXPECT_EQ(ThrowingFileOps::removed, (std::vector<std::string>{"armed_dir"}));
}

#ifndef _WIN32
namespace {
int64_t CountPhysicalForwardRows(const std::string &file, bool enable_mmap) {
  BaseForwardStore::Ptr store;
  if (enable_mmap) {
    store = std::make_shared<MmapForwardStore>(file);
  } else {
    store = std::make_shared<BufferPoolForwardStore>(file);
  }
  auto s = store->open();
  if (!s.ok()) return -1;
  auto reader = store->scan({GLOBAL_DOC_ID});
  if (!reader) return -1;
  int64_t rows = 0;
  std::shared_ptr<arrow::RecordBatch> batch;
  while (true) {
    auto rs = reader->ReadNext(&batch);
    if (!rs.ok()) return -1;
    if (!batch) break;
    rows += batch->num_rows();
  }
  return rows;
}
}  // namespace

TEST_P(ForwardFilterCollectionTest, FlushRetryPreservesDeleteSnapshot) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  // Hide the open writer's path. The write and close succeed, but the
  // persisted reader cannot open it until the original name is restored.
  namespace fs = std::filesystem;
  fs::path file;
  for (const auto &entry : fs::directory_iterator(path_ + "/0")) {
    if (entry.path().extension() == (GetParam() ? ".ipc" : ".parquet")) {
      file = entry.path();
    }
  }
  ASSERT_FALSE(file.empty());
  const auto hidden = file.string() + ".hidden";
  fs::rename(file, hidden);
  const auto failed = collection_->flush();
  fs::rename(hidden, file);
  ASSERT_FALSE(failed.ok());
  auto pending = collection_->fetch({"pk_60", "pk_61"});
  ASSERT_TRUE(pending.has_value()) << pending.error().message();
  ASSERT_NE(pending->at("pk_61"), nullptr);
  EXPECT_EQ(pending->at("pk_61")->get<int32_t>("value"), -1);
  EXPECT_TRUE(!pending->count("pk_60") || !pending->at("pk_60"));
  ASSERT_TRUE(collection_->flush().ok());
  auto before = keys(collection_->query(query("")));
  ASSERT_EQ(before.size(), 8u);
  ASSERT_EQ(before.count("pk_60"), 0u);
  ASSERT_EQ(before.count("pk_61"), 1u);
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto after = collection_->query(query(""));
  ASSERT_TRUE(after.has_value()) << after.error().message();
  EXPECT_EQ(keys(after), before);
  for (const auto &row : *after) {
    EXPECT_NE(row->pk(), "pk_60");
    if (row->pk() == "pk_61") EXPECT_EQ(row->get<int32_t>("value"), -1);
  }
  // 96 initial inserts + 1 upsert replacement for pk_61 (delete is tombstone).
  EXPECT_EQ(CountPhysicalForwardRows(file.string(), GetParam()), 97);
}

TEST_P(ForwardFilterCollectionTest, FlushRetryViaInsertPreservesPhysicalRows) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  namespace fs = std::filesystem;
  fs::path file;
  for (const auto &entry : fs::directory_iterator(path_ + "/0")) {
    if (entry.path().extension() == (GetParam() ? ".ipc" : ".parquet")) {
      file = entry.path();
    }
  }
  ASSERT_FALSE(file.empty());
  const auto hidden = file.string() + ".hidden";
  fs::rename(file, hidden);
  const auto failed = collection_->flush();
  fs::rename(hidden, file);
  ASSERT_FALSE(failed.ok());

  auto pending = collection_->fetch({"pk_60", "pk_61"});
  ASSERT_TRUE(pending.has_value()) << pending.error().message();
  ASSERT_NE(pending->at("pk_61"), nullptr);
  EXPECT_EQ(pending->at("pk_61")->get<int32_t>("value"), -1);
  EXPECT_TRUE(!pending->count("pk_60") || !pending->at("pk_60"));

  // Retry through insert() without an intervening explicit flush().
  std::vector<Doc> extra{doc(96)};
  auto inserted = collection_->insert(extra);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->at(0).ok()) << inserted->at(0).message();

  auto live = collection_->fetch({"pk_60", "pk_61", "pk_96"});
  ASSERT_TRUE(live.has_value()) << live.error().message();
  EXPECT_TRUE(!live->count("pk_60") || !live->at("pk_60"));
  ASSERT_NE(live->at("pk_61"), nullptr);
  EXPECT_EQ(live->at("pk_61")->get<int32_t>("value"), -1);
  ASSERT_NE(live->at("pk_96"), nullptr);
  EXPECT_EQ(live->at("pk_96")->get<int32_t>("value"), 96);

  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto reopened = collection_->fetch({"pk_60", "pk_61", "pk_96"});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_TRUE(!reopened->count("pk_60") || !reopened->at("pk_60"));
  ASSERT_NE(reopened->at("pk_61"), nullptr);
  EXPECT_EQ(reopened->at("pk_61")->get<int32_t>("value"), -1);
  ASSERT_NE(reopened->at("pk_96"), nullptr);
  EXPECT_EQ(reopened->at("pk_96")->get<int32_t>("value"), 96);

  // Original block must contain the exact 97 rows without duplicate batches.
  EXPECT_EQ(CountPhysicalForwardRows(file.string(), GetParam()), 97);
}

#endif

TEST_P(ForwardFilterCollectionTest, UnrelatedFilesDoNotExhaustWritingBlockIds) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();

  // Only vec is a vector field. Even for vec, IDs must be canonical.
  const auto dir = FileHelper::MakeSegmentPath(path_, 0);
  const std::vector<std::string> names{
      "other.index.4294967295.proxima", "value.qindex.4294967295.proxima",
      "vec.index.04294967295.proxima", "04294967295.wal"};
  for (const auto &name : names) {
    ASSERT_TRUE(std::ofstream(dir + "/" + name) << "sentinel");
  }

  auto opened = Collection::Open(path_, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection_ = std::move(*opened);
  std::vector<Doc> docs{doc(96)};
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->front().ok()) << inserted->front().message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"pk_96"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("pk_96"), nullptr);
  EXPECT_EQ(rows->at("pk_96")->get<int32_t>("value"), 96);
  for (const auto &name : names) {
    std::string contents;
    ASSERT_TRUE(std::ifstream(dir + "/" + name) >> contents);
    EXPECT_EQ(contents, "sentinel");
  }
}

TEST_P(ForwardFilterCollectionTest, SegmentSwitchSaveExceptionRetriesOnInsert) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  // Finish the checkpoint so the next save publishes the segment switch.
  ASSERT_TRUE(collection_->flush().ok());
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  Version::before_save_for_test = [] { throw std::bad_alloc(); };
  EXPECT_THROW(collection_->add_column(extra, "value * 2", {1}),
               std::bad_alloc);
  Version::before_save_for_test = nullptr;

  // The installed writer and its pending version must survive unwinding.
  std::vector<Doc> docs{doc(96)};
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->at(0).ok()) << inserted->at(0).message();
  ASSERT_TRUE(collection_->sync_wal().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto rows = collection_->fetch({"pk_61", "pk_96"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("pk_61"), nullptr);
  ASSERT_NE(rows->at("pk_96"), nullptr);
  EXPECT_EQ(rows->at("pk_61")->get<int32_t>("value"), -1);
  EXPECT_EQ(rows->at("pk_96")->get<int32_t>("value"), 96);
}

TEST_P(ForwardFilterCollectionTest,
       FailedSegmentCreateDuringSwitchPreservesRowAndRecoversOnUpsert) {
  namespace fs = std::filesystem;
  CollectionSchema schema("switch_create_failure");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(
      std::make_shared<FieldSchema>("value", DataType::INT32, false,
                                    std::make_shared<InvertIndexParams>(true)));
  auto created = Collection::CreateAndOpen(
      path_, schema, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  collection_ = std::move(*created);

  std::vector<Doc> seed(3);
  for (int i = 0; i < 3; ++i) {
    seed[i].set_pk("p" + std::to_string(i + 1));
    seed[i].set<int32_t>("value", i + 1);
  }
  auto inserted = collection_->insert(seed);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }

  // Segment IDs are allocated monotonically (shared with lock-free optimize):
  // pre-create directory 1 so add_column() fails in CreateAndOpen() after
  // dump() seals segment 0, and directory 2 so the first upsert() retry is
  // rejected before a subsequent retry succeeds on segment 3.
  const auto blocker_1 = fs::path(path_) / "1";
  const auto blocker_2 = fs::path(path_) / "2";
  ASSERT_TRUE(fs::create_directory(blocker_1));
  ASSERT_TRUE(fs::create_directory(blocker_2));

  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
  ASSERT_FALSE(collection_->add_column(extra, "value * 2", {1}).ok());

  auto query_filter = [&](const std::string &filter) {
    SearchQuery q;
    q.topk_ = 16;
    q.filter_ = filter;
    q.output_fields_ = std::vector<std::string>{"value"};
    return collection_->query(q);
  };

  // While next segment creation remains blocked, upsert() must fail before
  // touching the WAL, ID map, or delete store, leaving the old row intact.
  std::vector<Doc> replacement(1);
  replacement[0].set_pk("p3");
  replacement[0].set<int32_t>("value", 777);
  auto rejected = collection_->upsert(replacement);
  ASSERT_FALSE(rejected.has_value());

  auto fetched_old = collection_->fetch({"p3"});
  ASSERT_TRUE(fetched_old.has_value()) << fetched_old.error().message();
  ASSERT_NE(fetched_old->at("p3"), nullptr);
  EXPECT_EQ(fetched_old->at("p3")->get<int32_t>("value"), 3);

  auto old_inv = query_filter("value = 3");
  ASSERT_TRUE(old_inv.has_value()) << old_inv.error().message();
  ASSERT_EQ(old_inv->size(), 1u);
  EXPECT_EQ(old_inv->at(0)->pk(), "p3");

  auto absent_new = query_filter("value = 777");
  ASSERT_TRUE(absent_new.has_value()) << absent_new.error().message();
  EXPECT_TRUE(absent_new->empty());

  // Clean up blockers and retry upsert() without reopening: the switch must
  // resume without dumping segment 0 twice, and the updated row must be
  // queryable through the inverted index.
  ASSERT_TRUE(fs::remove(blocker_1));
  ASSERT_TRUE(fs::remove(blocker_2));
  auto retried = collection_->upsert(replacement);
  ASSERT_TRUE(retried.has_value()) << retried.error().message();
  ASSERT_EQ(retried->size(), 1u);
  ASSERT_TRUE(retried->at(0).ok()) << retried->at(0).message();

  auto check_updated = [&]() {
    auto fetched = collection_->fetch({"p3"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(fetched->at("p3"), nullptr);
    EXPECT_EQ(fetched->at("p3")->get<int32_t>("value"), 777);

    auto match_new = query_filter("value = 777");
    ASSERT_TRUE(match_new.has_value()) << match_new.error().message();
    ASSERT_EQ(match_new->size(), 1u);
    EXPECT_EQ(match_new->at(0)->pk(), "p3");

    auto match_old = query_filter("value = 3");
    ASSERT_TRUE(match_old.has_value()) << match_old.error().message();
    EXPECT_TRUE(match_old->empty());

    auto match_range = query_filter("value >= 2");
    ASSERT_TRUE(match_range.has_value()) << match_range.error().message();
    std::set<std::string> pks;
    for (const auto &doc : *match_range) {
      pks.insert(doc->pk());
    }
    EXPECT_EQ(pks, (std::set<std::string>{"p2", "p3"}));
  };

  ASSERT_NO_FATAL_FAILURE(check_updated());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();

  auto reopened = Collection::Open(path_, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection_ = std::move(*reopened);
  ASSERT_NO_FATAL_FAILURE(check_updated());
}

class ManifestFailureTest : public ForwardFilterCollectionTest {
 protected:
  void SetUp() override;
  std::set<std::string> files() const;
  void check_save_exception(bool compact);
};

void ManifestFailureTest::SetUp() {
  ASSERT_NO_FATAL_FAILURE(ForwardFilterCollectionTest::SetUp());
  CollectionSchema schema("ddl_failure");
  schema.set_max_doc_count_per_segment(1000);
  for (const auto *name : {"value", "other"}) {
    schema.add_field(std::make_shared<FieldSchema>(
        name, DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
  }
  auto created = Collection::CreateAndOpen(
      path_, schema, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  collection_ = std::move(*created);
  std::vector<Doc> docs(1004);
  for (int i = 0; i < 1004; ++i) {
    docs[i].set_pk("p" + std::to_string(i));
    docs[i].set<int32_t>("value", i);
    docs[i].set<int32_t>("other", i - 1000);
  }
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  for (const auto &s : *inserted) ASSERT_TRUE(s.ok()) << s.message();
  // Force a real compaction even though the first segment was full.
  std::vector<std::string> deleted;
  for (int i = 100; i < 600; ++i) deleted.push_back("p" + std::to_string(i));
  ASSERT_TRUE(collection_->delete_(deleted).has_value());
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  auto added = collection_->add_column(extra, "value * 2", {1});
  ASSERT_TRUE(added.ok()) << added.message();
}

std::set<std::string> ManifestFailureTest::files() const {
  namespace fs = std::filesystem;
  std::set<std::string> names;
  for (const auto &entry : fs::directory_iterator(path_)) {
    if (!entry.is_directory() || entry.path().stem() == "idmap") continue;
    names.insert(entry.path().string());
    for (const auto &file : fs::directory_iterator(entry.path())) {
      names.insert(file.path().string());
    }
  }
  return names;
}

void ManifestFailureTest::check_save_exception(bool compact) {
  const auto before = files();
  Version::before_save_for_test = [] {
    Version::before_save_for_test = nullptr;
    throw std::bad_alloc();
  };
  EXPECT_THROW(compact ? collection_->optimize(OptimizeOptions{1})
                       : collection_->drop_index("value"),
               std::bad_alloc);
  Version::before_save_for_test = nullptr;
  ASSERT_EQ(files(), before);

  // A subsequent checkpoint must not reference the discarded artifacts.
  std::vector<Doc> docs(1);
  docs[0].set_pk("after");
  docs[0].set<int32_t>("value", 7);
  docs[0].set<int32_t>("other", 9);
  docs[0].set<int32_t>("extra", 14);
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_TRUE(inserted->at(0).ok());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto schema = collection_->schema();
  ASSERT_TRUE(schema.has_value());
  ASSERT_NE(schema->get_field("value"), nullptr);
  EXPECT_TRUE(schema->get_field("value")->has_invert_index());
  auto rows = collection_->fetch({"p1", "p1003", "after"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  for (const auto *pk : {"p1", "p1003", "after"}) {
    ASSERT_NE(rows->at(pk), nullptr);
  }
  EXPECT_EQ(rows->at("p1")->get<int32_t>("value"), 1);
  EXPECT_EQ(rows->at("p1003")->get<int32_t>("value"), 1003);
  EXPECT_EQ(rows->at("after")->get<int32_t>("value"), 7);
}

TEST_P(ManifestFailureTest, OptimizeSaveException) {
  check_save_exception(true);
}

TEST_P(ManifestFailureTest, DropIndexSaveException) {
  check_save_exception(false);
}

INSTANTIATE_TEST_SUITE_P(PersistedStores, ManifestFailureTest, testing::Bool());

TEST_P(ManifestFailureTest, CrossSegmentDdlFailurePreservesPublishedFiles) {
  namespace fs = std::filesystem;
  const auto before = files();
  uint32_t next = 0;
  for (const auto &entry : fs::directory_iterator(path_)) {
    if (entry.path().stem() == "manifest") {
      next = std::max(
          next,
          static_cast<uint32_t>(
              std::stoul(entry.path().extension().string().substr(1)) + 1));
    }
  }
  ASSERT_GT(next, 0u);
  auto check_rows = [&]() {
    auto rows = collection_->fetch({"p1", "p1003"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    for (int i : {1, 1003}) {
      const auto &doc = rows->at("p" + std::to_string(i));
      ASSERT_NE(doc, nullptr);
      EXPECT_EQ(doc->get<int32_t>("value"), i);
      EXPECT_EQ(doc->get<int32_t>("extra"), i * 2);
      EXPECT_EQ(doc->get<int32_t>("other"), i - 1000);
    }
  };
  // Only the second segment divides by zero. With one worker the first
  // segment has already finished staging its column and index snapshot.
  auto another =
      std::make_shared<FieldSchema>("another", DataType::INT32, true,
                                    std::make_shared<InvertIndexParams>(true));
  const auto failed = collection_->add_column(another, "100 / other", {1});
  ASSERT_FALSE(failed.ok());
  ASSERT_NE(failed.message().find("evaluate expression failed"),
            std::string::npos)
      << failed.message();
  ASSERT_EQ(files(), before);
  ASSERT_NO_FATAL_FAILURE(check_rows());

  auto fail_commit = [&](auto operation) {
    // A directory in place of the next manifest rejects publication only
    // after all segments and index snapshots have been prepared.
    const auto path =
        FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, next);
    ASSERT_TRUE(fs::create_directory(path));
    const auto s = operation();
    ASSERT_TRUE(fs::remove(path));
    ASSERT_FALSE(s.ok());
    ASSERT_NE(s.message().find(path), std::string::npos) << s.message();
    ASSERT_EQ(files(), before);
    ASSERT_NO_FATAL_FAILURE(check_rows());
  };
  ASSERT_NO_FATAL_FAILURE(
      fail_commit([&]() { return collection_->optimize(OptimizeOptions{1}); }));
  ASSERT_NO_FATAL_FAILURE(
      fail_commit([&]() { return collection_->drop_index("value"); }));
  ASSERT_NO_FATAL_FAILURE(fail_commit([&]() {
    return collection_->alter_column(
        "extra", "",
        std::make_shared<FieldSchema>("extra", DataType::INT64, true), {1});
  }));
  ASSERT_NO_FATAL_FAILURE(
      fail_commit([&]() { return collection_->drop_column("extra"); }));
  ASSERT_NO_FATAL_FAILURE(fail_commit(
      [&]() { return collection_->add_column(another, "value + 1", {2}); }));
  auto retried = collection_->add_column(another, "value + 1", {2});
  ASSERT_TRUE(retried.ok()) << retried.message();
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_rows());
  auto rows = collection_->fetch({"p1003"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("p1003"), nullptr);
  EXPECT_EQ(rows->at("p1003")->get<int32_t>("another"), 1004);
}

TEST_P(ManifestFailureTest,
       CrossSegmentDdlPublishSurvivesReadStateAndRetireLogExceptions) {
  class ThrowingPublishLogger final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char text[4096];
      vsnprintf(text, sizeof(text), format, args);
      const std::string message(text);
      if (message.find("Prepared persisted forward read state:") !=
          std::string::npos) {
        ++read_state_throws;
        throw std::bad_alloc();
      }
      if (message.find("Closed ") != std::string::npos) {
        ++closed_throws;
        throw std::bad_alloc();
      }
      if (message.find("Failed to remove retired") != std::string::npos) {
        ++retire_warn_throws;
        throw std::bad_alloc();
      }
    }
    std::atomic<int> read_state_throws{0};
    std::atomic<int> closed_throws{0};
    std::atomic<int> retire_warn_throws{0};
  };

  auto logger = std::make_shared<ThrowingPublishLogger>();
  auto saved_logger = ailego::LoggerBroker::Register(logger);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);

  auto computed =
      std::make_shared<FieldSchema>("computed", DataType::INT32, true,
                                    std::make_shared<InvertIndexParams>(true));
  const auto added = collection_->add_column(computed, "value * 3", {1});
  ailego::LoggerBroker::Register(saved_logger);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);

  ASSERT_TRUE(added.ok()) << added.message();
  EXPECT_GT(logger->closed_throws.load(), 0);
  if (GetParam()) {
    EXPECT_GE(logger->read_state_throws.load(), 2);
  }

  // Both persisted segments must observe the committed column in memory before
  // any reopen.
  auto live = collection_->fetch({"p1", "p1003"});
  ASSERT_TRUE(live.has_value()) << live.error().message();
  ASSERT_NE(live->at("p1"), nullptr);
  ASSERT_NE(live->at("p1003"), nullptr);
  EXPECT_EQ(live->at("p1")->get<int32_t>("computed"), 3);
  EXPECT_EQ(live->at("p1003")->get<int32_t>("computed"), 3009);

  // Also verify drop_column retirement tolerates a failing removal and
  // throwing warning logger, and still retires the remaining segment's files.
  std::vector<std::string> extra_block_files;
  {
    auto vm = VersionManager::Recovery(path_);
    ASSERT_TRUE(vm.has_value()) << vm.error().message();
    for (const auto &seg_meta :
         vm.value()->get_current_version().persisted_segment_metas()) {
      for (const auto &block : seg_meta->persisted_blocks()) {
        if (block.type() == BlockType::SCALAR && block.columns().size() == 1u &&
            block.contain_column("extra")) {
          extra_block_files.push_back(FileHelper::MakeForwardBlockPath(
              path_, seg_meta->id(), block.id(), !GetParam()));
        }
      }
    }
  }
  ASSERT_EQ(extra_block_files.size(), 2u);
#ifndef _WIN32
  // Pre-remove the first segment's retired file so FileHelper::RemoveFile
  // returns false during retire_prepared_column() and triggers LOG_WARN.
  ASSERT_TRUE(FileHelper::RemoveFile(extra_block_files[0]));
#endif

  saved_logger = ailego::LoggerBroker::Register(logger);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  const auto dropped = collection_->drop_column("extra");
  ailego::LoggerBroker::Register(saved_logger);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  ASSERT_TRUE(dropped.ok()) << dropped.message();
#ifndef _WIN32
  EXPECT_GT(logger->retire_warn_throws.load(), 0);
#endif
  EXPECT_FALSE(FileHelper::FileExists(extra_block_files[1]));

  auto after_drop = collection_->fetch({"p1", "p1003"});
  ASSERT_TRUE(after_drop.has_value()) << after_drop.error().message();
  ASSERT_NE(after_drop->at("p1"), nullptr);
  ASSERT_NE(after_drop->at("p1003"), nullptr);
  EXPECT_EQ(after_drop->at("p1")->get<int32_t>("computed"), 3);
  EXPECT_EQ(after_drop->at("p1003")->get<int32_t>("computed"), 3009);
  EXPECT_FALSE(after_drop->at("p1")->has("extra"));
  EXPECT_FALSE(after_drop->at("p1003")->has("extra"));

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto reopened = collection_->fetch({"p1", "p1003"});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_EQ(reopened->at("p1")->get<int32_t>("computed"), 3);
  EXPECT_EQ(reopened->at("p1003")->get<int32_t>("computed"), 3009);
}

#if GTEST_HAS_DEATH_TEST

class ManifestSaveDeathTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_TRUE(InitializeForwardTestConfig().ok());
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    if (!::testing::internal::InDeathTestChild()) {
      FileHelper::RemoveDirectory(path_);
    }
  }
  void TearDown() override {
    if (!::testing::internal::InDeathTestChild()) {
      FileHelper::RemoveDirectory(path_);
    }
  }

  void run_child_and_exit(bool crash_in_hook) const {
    CollectionSchema schema("manifest_death_test");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(std::make_shared<FieldSchema>(
        "value", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    auto created = Collection::CreateAndOpen(
        path_, schema, CollectionOptions{false, GetParam()});
    if (!created.has_value()) std::_Exit(2);
    auto collection = std::move(*created);

    // Keep del.0 and idmap.0 intact (no deletions) so an empty manifest would
    // be accepted on read-write recovery and delete every segment as an orphan.
    std::vector<Doc> docs(1004);
    for (int i = 0; i < 1004; ++i) {
      docs[i].set_pk("p" + std::to_string(i));
      docs[i].set<int32_t>("value", i);
    }
    auto inserted = collection->insert(docs);
    if (!inserted.has_value()) std::_Exit(3);
    for (const auto &s : *inserted) {
      if (!s.ok()) std::_Exit(4);
    }
    if (!collection->flush().ok()) std::_Exit(5);
    auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    if (!collection->add_column(extra, "value * 2", {1}).ok()) std::_Exit(8);

    if (!FileHelper::FileExists(
            FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0)) ||
        !FileHelper::DirectoryExists(
            FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0))) {
      std::_Exit(6);
    }

    if (crash_in_hook) {
      Version::before_save_for_test = [] { std::_Exit(0); };
    } else {
      Version::before_save_for_test = [] {
        Version::before_save_for_test = nullptr;
        throw std::bad_alloc();
      };
    }

    try {
      auto s = collection->drop_index("value");
      (void)s;
      std::_Exit(7);
    } catch (const std::bad_alloc &) {
      // Exit immediately without close()/flush() so no later checkpoint can
      // overwrite the failed manifest state.
      std::_Exit(0);
    }
  }

  void verify_immediate_rw_recovery(bool expect_no_tmp) const {
    namespace fs = std::filesystem;
    bool found_manifest = false;
    for (const auto &entry : fs::directory_iterator(path_)) {
      const std::string name = entry.path().filename().string();
      if (name.rfind("manifest.", 0) == 0 &&
          entry.path().extension() != ".tmp") {
        found_manifest = true;
        EXPECT_GT(fs::file_size(entry.path()), 0u) << name;
      }
      if (expect_no_tmp) {
        EXPECT_NE(entry.path().extension(), ".tmp") << name;
      }
    }
    ASSERT_TRUE(found_manifest);

    auto reopened =
        Collection::Open(path_, CollectionOptions{false, GetParam()});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto collection = std::move(*reopened);
    auto schema = collection->schema();
    ASSERT_TRUE(schema.has_value());
    ASSERT_NE(schema->get_field("value"), nullptr);
    EXPECT_TRUE(schema->get_field("value")->has_invert_index());

    auto rows = collection->fetch({"p1", "p1003"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_NE(rows->at("p1"), nullptr);
    ASSERT_NE(rows->at("p1003"), nullptr);
    EXPECT_EQ(rows->at("p1")->get<int32_t>("value"), 1);
    EXPECT_EQ(rows->at("p1003")->get<int32_t>("value"), 1003);

    // Ensure subsequent writes and checkpoints still succeed after recovery.
    std::vector<Doc> more(1);
    more[0].set_pk("after_recovery");
    more[0].set<int32_t>("value", 42);
    auto ins = collection->insert(more);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    ASSERT_TRUE(ins->at(0).ok()) << ins->at(0).message();
    ASSERT_TRUE(collection->flush().ok());
    ASSERT_TRUE(collection->close().ok());
  }

  void run_failed_switch_write_and_exit(bool exit_before_retry) const {
    namespace fs = std::filesystem;
    CollectionSchema schema("switch_death_test");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(std::make_shared<FieldSchema>(
        "value", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    auto created = Collection::CreateAndOpen(
        path_, schema, CollectionOptions{false, GetParam()});
    if (!created.has_value()) std::_Exit(2);
    auto collection = std::move(*created);

    std::vector<Doc> docs(4);
    for (int i = 0; i < 4; ++i) {
      docs[i].set_pk("p" + std::to_string(i));
      docs[i].set<int32_t>("value", i);
    }
    auto inserted = collection->insert(docs);
    if (!inserted.has_value()) std::_Exit(3);
    for (const auto &s : *inserted) {
      if (!s.ok()) std::_Exit(4);
    }
    if (!collection->flush().ok()) std::_Exit(5);

    uint32_t next_manifest = 0;
    for (const auto &entry : fs::directory_iterator(path_)) {
      if (entry.path().stem() == "manifest") {
        next_manifest = std::max(
            next_manifest,
            static_cast<uint32_t>(
                std::stoul(entry.path().extension().string().substr(1)) + 1));
      }
    }
    if (next_manifest == 0) std::_Exit(6);
    const std::string blocked =
        FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, next_manifest);
    if (!fs::create_directory(blocked)) std::_Exit(7);

    // Fail the segment switch manifest save once during add_column().
    auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    const auto failed = collection->add_column(extra, "value * 2", {1});
    if (failed.ok()) std::_Exit(8);

    if (exit_before_retry) {
      std::_Exit(0);
    }

    // While manifest publication remains blocked, writes and sync_wal must
    // fail rather than acknowledge rows on an unpublished segment.
    std::vector<Doc> rejected(1);
    rejected[0].set_pk("rejected");
    rejected[0].set<int32_t>("value", 999);
    if (collection->insert(rejected).has_value()) std::_Exit(9);
    if (collection->sync_wal().ok()) std::_Exit(10);

    // Once manifest saving recovers, insert() retries the pending switch
    // before appending and sync_wal() makes the row durable across crash.
    if (!fs::remove(blocked)) std::_Exit(11);
    std::vector<Doc> after(1);
    after[0].set_pk("after_switch");
    after[0].set<int32_t>("value", 777);
    auto after_ins = collection->insert(after);
    if (!after_ins.has_value() || after_ins->size() != 1u ||
        !after_ins->at(0).ok()) {
      std::_Exit(12);
    }
    if (!collection->sync_wal().ok()) std::_Exit(13);
    std::_Exit(0);
  }

  std::string path_ = "manifest_save_death_test_dir";
};

TEST_P(ManifestSaveDeathTest,
       AllocationFailureAfterCreatePreservesDataOnRwOpen) {
  ASSERT_EXIT(run_child_and_exit(/*crash_in_hook=*/false),
              ::testing::ExitedWithCode(0), "");
  ASSERT_NO_FATAL_FAILURE(verify_immediate_rw_recovery(/*expect_no_tmp=*/true));
}

TEST_P(ManifestSaveDeathTest, CrashWithStagedTempFilePreservesDataOnRwOpen) {
  ASSERT_EXIT(run_child_and_exit(/*crash_in_hook=*/true),
              ::testing::ExitedWithCode(0), "");
  ASSERT_NO_FATAL_FAILURE(
      verify_immediate_rw_recovery(/*expect_no_tmp=*/false));
}

TEST_P(ManifestSaveDeathTest, UnrelatedFilesDoNotBlockWalRecovery) {
  const CollectionOptions options{false, GetParam()};
  ASSERT_EXIT(
      {
        CollectionSchema schema("wal_replay");
        schema.add_field(
            std::make_shared<FieldSchema>("value", DataType::INT32, false));
        auto created = Collection::CreateAndOpen(path_, schema, options);
        if (!created.has_value()) std::_Exit(2);
        std::vector<Doc> docs(1);
        docs[0].set_pk("pending");
        docs[0].set<int32_t>("value", 42);
        auto inserted = (*created)->insert(docs);
        if (!inserted.has_value() || inserted->size() != 1 ||
            !inserted->front().ok())
          std::_Exit(3);
        if (!(*created)->sync_wal().ok()) std::_Exit(4);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  const auto dir = FileHelper::MakeSegmentPath(path_, 0);
  ASSERT_TRUE(std::ofstream(dir + "/other.index.4294967295.proxima") << "keep");
  ASSERT_TRUE(std::ofstream(dir + "/04294967295.wal") << "keep");
  auto reopened = Collection::Open(path_, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto rows = (*reopened)->fetch({"pending"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("pending"), nullptr);
  EXPECT_EQ(rows->at("pending")->get<int32_t>("value"), 42);
  ASSERT_TRUE((*reopened)->close().ok());
}

TEST_P(ManifestSaveDeathTest, RepeatedWalReplayReclaimsWritingVectorFiles) {
  const CollectionOptions options{false, GetParam()};
  const auto dir = FileHelper::MakeSegmentPath(path_, 0);
  const auto unrelated = dir + "/other.index.99.proxima";
  ASSERT_EXIT(
      {
        CollectionSchema schema("repeated_replay");
        schema.add_field(std::make_shared<FieldSchema>(
            "vec", DataType::VECTOR_FP32, 4, false,
            std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100,
                                              QuantizeType::FP16)));
        auto created = Collection::CreateAndOpen(path_, schema, options);
        if (!created) std::_Exit(2);
        for (int i = 0; i < 2; ++i) {
          std::vector<Doc> docs(1);
          docs[0].set_pk(i == 0 ? "committed" : "pending");
          docs[0].set<std::vector<float>>(
              "vec", {static_cast<float>(i), 1.0f, 2.0f, 3.0f});
          auto inserted = (*created)->insert(docs);
          if (!inserted || inserted->size() != 1 || !inserted->front().ok())
            std::_Exit(3);
          if (i == 0 && !(*created)->flush().ok()) std::_Exit(4);
        }
        if (!(*created)->sync_wal().ok()) std::_Exit(5);
        if (!(std::ofstream(unrelated) << "keep")) std::_Exit(6);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  auto vector_files = [&] {
    std::set<std::string> files;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".proxima")
        files.insert(entry.path().filename().string());
    }
    return files;
  };
  const auto initial = vector_files();
  // One raw and one quantized index for each block, plus the unrelated file.
  if (!::testing::internal::InDeathTestChild()) {
    ASSERT_EQ(initial.size(), 5u);
  }
  for (int crash = 0; crash < 2; ++crash) {
    ASSERT_EXIT(
        {
          auto recovered = Collection::Open(path_, options);
          if (!recovered) std::_Exit(7);
          // Exit before close can checkpoint the replayed WAL.
          std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), "");
    if (!::testing::internal::InDeathTestChild()) {
      EXPECT_EQ(vector_files(), initial);
    }
  }
  auto recovered = Collection::Open(path_, options);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  ASSERT_TRUE((*recovered)->close().ok());
  EXPECT_EQ(vector_files(), initial);

  auto ro = Collection::Open(path_, CollectionOptions{true, GetParam()});
  ASSERT_TRUE(ro.has_value()) << ro.error().message();
  auto rows = (*ro)->fetch({"committed", "pending"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  for (int i = 0; i < 2; ++i) {
    const auto &row = rows->at(i == 0 ? "committed" : "pending");
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->get<std::vector<float>>("vec"),
              (std::vector<float>{static_cast<float>(i), 1.0f, 2.0f, 3.0f}));
  }
  ASSERT_TRUE((*ro)->close().ok());
  std::string contents;
  ASSERT_TRUE(std::ifstream(unrelated) >> contents);
  EXPECT_EQ(contents, "keep");
}

TEST_P(ManifestSaveDeathTest,
       FailedSegmentSwitchRetriesBeforeSyncedWriteSurvivesCrash) {
  ASSERT_EXIT(run_failed_switch_write_and_exit(/*exit_before_retry=*/false),
              ::testing::ExitedWithCode(0), "");
  auto reopened = Collection::Open(path_, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto collection = std::move(*reopened);

  auto rows = collection->fetch({"p0", "p3", "rejected", "after_switch"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("p0"), nullptr);
  ASSERT_NE(rows->at("p3"), nullptr);
  ASSERT_NE(rows->at("after_switch"), nullptr);
  EXPECT_EQ(rows->at("p0")->get<int32_t>("value"), 0);
  EXPECT_EQ(rows->at("p3")->get<int32_t>("value"), 3);
  EXPECT_EQ(rows->at("after_switch")->get<int32_t>("value"), 777);
  EXPECT_TRUE(!rows->count("rejected") || !rows->at("rejected"));
  ASSERT_TRUE(collection->close().ok());
}

TEST_P(ManifestSaveDeathTest,
       FailedSegmentSwitchCrashBeforeRetryRecoversOnRwOpen) {
  namespace fs = std::filesystem;
  ASSERT_EXIT(run_failed_switch_write_and_exit(/*exit_before_retry=*/true),
              ::testing::ExitedWithCode(0), "");

  bool removed_blocker = false;
  for (const auto &entry : fs::directory_iterator(path_)) {
    if (entry.is_directory() && entry.path().stem() == "manifest") {
      ASSERT_TRUE(fs::remove(entry.path()));
      removed_blocker = true;
    }
  }
  ASSERT_TRUE(removed_blocker);

  auto reopened = Collection::Open(path_, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto collection = std::move(*reopened);

  std::vector<Doc> after(1);
  after[0].set_pk("after_crash");
  after[0].set<int32_t>("value", 777);
  auto inserted = collection->insert(after);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->at(0).ok()) << inserted->at(0).message();

  auto query_filter = [&](const std::string &filter) {
    SearchQuery q;
    q.topk_ = 16;
    q.filter_ = filter;
    q.output_fields_ = std::vector<std::string>{"value"};
    return collection->query(q);
  };

  auto old_match = query_filter("value = 3");
  ASSERT_TRUE(old_match.has_value()) << old_match.error().message();
  ASSERT_EQ(old_match->size(), 1u);
  EXPECT_EQ(old_match->at(0)->pk(), "p3");

  auto new_match = query_filter("value = 777");
  ASSERT_TRUE(new_match.has_value()) << new_match.error().message();
  ASSERT_EQ(new_match->size(), 1u);
  EXPECT_EQ(new_match->at(0)->pk(), "after_crash");

  auto range_match = query_filter("value >= 2");
  ASSERT_TRUE(range_match.has_value()) << range_match.error().message();
  std::set<std::string> pks;
  for (const auto &doc : *range_match) {
    pks.insert(doc->pk());
  }
  EXPECT_EQ(pks, (std::set<std::string>{"p2", "p3", "after_crash"}));

  ASSERT_TRUE(collection->close().ok());
}

INSTANTIATE_TEST_SUITE_P(PersistedStores, ManifestSaveDeathTest,
                         testing::Bool());

#endif  // GTEST_HAS_DEATH_TEST

class BufferedReadFailureTest : public ForwardFilterCollectionTest {};

TEST_P(BufferedReadFailureTest, ReadFailureIsNotAMissingKeyOrEmptyResult) {
  ASSERT_NO_FATAL_FAILURE(create(10000));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Warm the primary keys so a failure in the filter or grouping callback
  // cannot be masked by another failure while materializing the winners.
  auto control = query("");
  control.output_fields_ = std::vector<std::string>{};
  const auto expected = keys(collection_->query(control));
  ASSERT_EQ(expected.size(), 8u);

  // Keep the open reader and its metadata, but make cold column reads fail.
  // This fixture only uses buffered Parquet files in its private test
  // directory.
  size_t files = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path_)) {
    if (entry.path().extension() != ".parquet") continue;
    std::filesystem::resize_file(entry.path(), 0);
    ++files;
  }
  ASSERT_GT(files, 0u);
  ASSERT_EQ(keys(collection_->query(control)), expected);
  auto missing = collection_->fetch({"missing"});
  ASSERT_TRUE(missing.has_value());
  EXPECT_EQ(missing->at("missing"), nullptr);
  auto expect_error = [](const char *step, const auto &result) {
    SCOPED_TRACE(step);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR)
        << result.error().message();
  };

  const std::vector<std::string> fields{"label"};
  expect_error("default fetch", collection_->fetch({"pk_1"}, fields, true));
  expect_error("direct fetch", collection_->fetch({"pk_1"}, fields, false));
  expect_error("batch fetch",
               collection_->fetch({"pk_1", "pk_2"}, fields, false));

  auto projection = control;
  projection.output_fields_ = fields;
  expect_error("projection", collection_->query(projection));
  auto q = query("label >= 'a' AND label < 'm'");
  q.output_fields_ = std::vector<std::string>{};
  expect_error("vector filter", collection_->query(q));
  EXPECT_GT(probe_->locked.load(), 0);
  auto fts = q;
  fts.target_.field_name_ = "text";
  fts.target_.clause_ = FtsClause{"common", ""};
  fts.target_.query_params_.reset();
  expect_error("FTS filter", collection_->query(fts));
  GroupByVectorQuery group;
  group.target_ = q.target_;
  group.output_fields_ = q.output_fields_;
  group.group_by_field_name_ = "label";
  group.group_count_ = 4;
  group.topk_per_group_ = 2;
  expect_error("group key", collection_->group_by_query(group));

  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator.has_value()) << iterator.error().message();
  expect_error("iteration", (*iterator)->next());
  expect_error("sticky iterator error", (*iterator)->next());
}

TEST_P(ForwardFilterCollectionTest,
       ConcurrentFtsSingleStageForwardFilterRolloverNoDeadlock) {
  ASSERT_EQ(GlobalConfig::Instance().invert_to_forward_scan_ratio(), 0.0f);

  FtsRolloverTestOptions opts;
  opts.schema_name = "fts_single_stage_rollover";
  opts.enable_mmap = GetParam();
  opts.filter_all_readers = true;
  opts.close_collection = false;
  opts.on_readers_ready = [&]() { EXPECT_GT(probe_->locked.load(), 0); };
  opts.after_readers_stopped = [&]() { EXPECT_GT(probe_->locked.load(), 0); };
  RunConcurrentFtsRolloverNoDeadlockTest(path_, opts, &collection_);
}

INSTANTIATE_TEST_SUITE_P(Parquet, BufferedReadFailureTest,
                         testing::Values(false));

class ParquetReadBudgetTest : public ForwardFilterCollectionTest {
 protected:
  class Pressure {
   public:
    explicit Pressure(size_t headroom, bool evict = true) {
      if (evict) {
        for (int i = 0; i < 4; ++i) {
          ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
        }
      }
      auto &pool = ailego::MemoryLimitPool::get_instance();
      const auto available = pool.available();
      if (available > headroom &&
          pool.try_charge_external(available - headroom))
        charged_ = available - headroom;
    }
    ~Pressure() {
      if (charged_)
        ailego::MemoryLimitPool::get_instance().release_external(charged_);
    }
    bool active() const {
      return charged_ != 0;
    }
    Pressure(const Pressure &) = delete;
    Pressure &operator=(const Pressure &) = delete;

   private:
    size_t charged_{0};
  };

  void open_buffered(const CollectionSchema &schema) {
    auto created = Collection::CreateAndOpen(path_, schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    collection_ = std::move(*created);
  }

  void insert_rows(std::vector<Doc> docs) {
    auto result = collection_->insert(docs);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    for (const auto &s : *result) ASSERT_TRUE(s.ok()) << s.message();
  }

  void create_large_labels() {
    CollectionSchema schema("projection");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
    schema.add_field(std::make_shared<FieldSchema>(
        "label", DataType::STRING, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(std::make_shared<FieldSchema>(
        "value", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100)));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    std::vector<Doc> docs(96);
    for (int id = 0; id < 96; ++id) {
      docs[id].set_pk("pk_" + std::to_string(id));
      docs[id].set<int32_t>("value", id);
      docs[id].set<std::string>("text", "common document");
      const char prefix = id >= 56 && id <= 65 ? 'z' : 'b';
      docs[id].set<std::string>("label",
                                std::string(4096, prefix) + std::to_string(id));
      docs[id].set<std::vector<float>>("vec",
                                       {static_cast<float>(id), 1, 2, 3});
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(reopen());
  }

  static CollectionSchema write_schema() {
    CollectionSchema schema("write_budget");
    schema.add_field(std::make_shared<FieldSchema>("label", DataType::STRING));
    return schema;
  }

  static CollectionSchema vector_write_schema() {
    auto schema = write_schema();
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100,
                                          QuantizeType::FP16)));
    return schema;
  }

  static Doc write_row(int id) {
    Doc row;
    row.set_pk("p" + std::to_string(id));
    row.set<std::string>("label", std::string(32 << 10, 'a' + id % 20));
    return row;
  }

  void open_for_replay() {
    auto opened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = std::move(*opened);
  }

  // Seed a WAL independently of the current writer's admission policy.
  void write_wal(const CollectionSchema &schema, const std::vector<Doc> &rows) {
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    WalOptions options;
    options.create_new = true;
    WalFilePtr wal;
    const auto path = FileHelper::MakeWalPath(path_, 0, 0);
    ASSERT_EQ(WalFile::CreateAndOpen(path, options, &wal), 0);
    for (const auto &row : rows) {
      const auto bytes = row.serialize();
      ASSERT_EQ(
          wal->append(std::string_view(
              reinterpret_cast<const char *>(bytes.data()), bytes.size())),
          0);
    }
    ASSERT_EQ(wal->flush(), 0);
    ASSERT_EQ(wal->close(), 0);
  }

  void verify_rows(int count) {
    for (int start = 0; start < count; start += 32) {
      std::vector<std::string> keys;
      for (int i = start; i < std::min(start + 32, count); ++i)
        keys.push_back("p" + std::to_string(i));
      auto rows = collection_->fetch(keys);
      ASSERT_TRUE(rows.has_value()) << rows.error().message();
      int id = start;
      for (const auto &key : keys) {
        const auto &row = rows->at(key);
        ASSERT_NE(row, nullptr);
        ASSERT_EQ(row->doc_id(), static_cast<uint64_t>(id));
        ASSERT_EQ(row->get_ref<std::string>("label"),
                  std::string(32 << 10, 'a' + id % 20));
        ++id;
      }
    }
  }

  static CollectionSchema id_schema() {
    CollectionSchema schema("doc_ids");
    schema.add_field(std::make_shared<FieldSchema>("n", DataType::INT32));
    return schema;
  }

  static Doc id_row(int id) {
    Doc doc;
    doc.set_pk("k" + std::to_string(id));
    doc.set<int32_t>("n", id);
    return doc;
  }

  static bool persist_ids(const Collection::Ptr &collection, int count) {
    for (int i = 0; i < count; i += 1024) {
      std::vector<Doc> batch;
      for (int j = i; j < std::min(i + 1024, count); ++j)
        batch.push_back(id_row(j));
      auto result = collection->insert(batch);
      if (!result || result->size() != batch.size()) return false;
      for (const auto &status : *result)
        if (!status.ok()) return false;
    }
    return collection->flush().ok();
  }

#if GTEST_HAS_DEATH_TEST
  static constexpr int kPersistedIds = 48 * 1024;

  void seed_doc_id_wal() {
    constexpr size_t kHeadroom = 512 * 1024;
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
          auto created = Collection::CreateAndOpen(
              path_, id_schema(), CollectionOptions{false, false});
          if (!created || !persist_ids(*created, kPersistedIds)) std::_Exit(11);
          Pressure pressure(kHeadroom);
          if (!pressure.active()) std::_Exit(12);
          std::vector<Doc> docs{id_row(kPersistedIds)};
          auto result = (*created)->insert(docs);
          if (!result || !result->front().ok()) std::_Exit(13);
          std::_Exit((*created)->sync_wal().ok() ? 0 : 14);
        },
        ::testing::ExitedWithCode(0), "");

    GlobalResource::Instance().initialize();
  }

  void verify_replayed_id() {
    const auto key = "k" + std::to_string(kPersistedIds);
    auto rows = collection_->fetch({key});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_NE(rows->at(key), nullptr);
    EXPECT_EQ(rows->at(key)->doc_id(), static_cast<uint64_t>(kPersistedIds));
    EXPECT_EQ(rows->at(key)->get<int32_t>("n"), kPersistedIds);
  }
#endif

  void create_one_row() {
    CollectionSchema schema("one_row");
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    Doc row;
    row.set_pk("first");
    row.set<int32_t>("value", 42);
    ASSERT_NO_FATAL_FAILURE(insert_rows({row}));
  }
};

TEST_P(ParquetReadBudgetTest, FailedReadsCannotChangeFilterOrGroup) {
  ASSERT_NO_FATAL_FAILURE(create_large_labels());
  auto q = query("label >= 'a' AND label < 'm'");
  q.output_fields_ = std::vector<std::string>{};
  auto fts = q;
  fts.target_.field_name_ = "text";
  fts.target_.clause_ = FtsClause{"common", ""};
  fts.target_.query_params_.reset();
  GroupByVectorQuery g;
  g.target_ = q.target_;
  g.output_fields_ = q.output_fields_;
  g.group_by_field_name_ = "label";
  g.group_count_ = 4;
  g.topk_per_group_ = 2;
  const auto expected = keys(collection_->query(q));
  ASSERT_EQ(expected.size(), 8u);
  ASSERT_GT(probe_->locked.load(), 0);
  // Keeping an inverted predicate makes the label range use a forward
  // bitmap instead of the per-candidate callback.
  auto bitmap = q;
  bitmap.filter_ += " AND value NOT IN (0)";
  reset_probe();
  ASSERT_EQ(keys(collection_->query(bitmap)), expected);
  ASSERT_EQ(probe_->prepared(), 0);
  auto baseline = collection_->group_by_query(g);
  ASSERT_TRUE(baseline.has_value());
  ASSERT_EQ(baseline->size(), 4u);
  ASSERT_EQ(keys(collection_->query(fts)).size(), 8u);
  {
    // The PK fits, but the dictionary of distinct 4 KiB labels does not.
    Pressure pressure(128u << 10);
    ASSERT_TRUE(pressure.active());
    for (const auto &request : {q, fts, bitmap}) {
      auto rows = collection_->query(request);
      ASSERT_FALSE(rows.has_value());
      EXPECT_EQ(rows.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << rows.error().message();
    }
    auto groups = collection_->group_by_query(g);
    ASSERT_FALSE(groups.has_value());
    EXPECT_EQ(groups.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << groups.error().message();

    // A small group key succeeds under the same limit. Requesting the
    // large column only for the winners must preserve the read error too.
    g.group_by_field_name_ = "text";
    groups = collection_->group_by_query(g);
    ASSERT_TRUE(groups.has_value()) << groups.error().message();
    ASSERT_EQ(groups->size(), 1u);
    g.output_fields_ = std::vector<std::string>{"label"};
    groups = collection_->group_by_query(g);
    ASSERT_FALSE(groups.has_value());
    EXPECT_EQ(groups.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << groups.error().message();
  }
  EXPECT_EQ(keys(collection_->query(q)), expected);
}

TEST_P(ParquetReadBudgetTest, RotatesBeforeLargerThanPoolWriteBufferFills) {
  auto created = Collection::CreateAndOpen(
      path_, write_schema(), CollectionOptions{false, false, 128u << 20});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  collection_ = std::move(*created);
  // The input exceeds the entire shared pool but fits in max_buffer_size.
  for (int i = 0; i < 3200; i += 32) {
    std::vector<Doc> docs;
    for (int j = 0; j < 32; ++j) docs.push_back(write_row(i + j));
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  }
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_rows(3200));
}

TEST_P(ParquetReadBudgetTest, RejectedFirstRowCreatesNoVectorFiles) {
  ASSERT_EQ(ailego::MemoryLimitPool::get_instance().capacity(),
            MIN_MEMORY_LIMIT_BYTES);
  ASSERT_NO_FATAL_FAILURE(open_buffered(vector_write_schema()));
  std::vector<Doc> docs{write_row(0)};
  docs.front().set<std::vector<float>>("vec", {0, 1, 2, 3});
  docs.front().set<std::string>("label", std::string(32 << 20, 'a'));
  const auto dir = FileHelper::MakeSegmentPath(path_, 0);
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto result = collection_->insert(docs);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->front().code(), StatusCode::RESOURCE_EXHAUSTED)
        << result->front().message();
    EXPECT_FALSE(FileHelper::FileExists(FileHelper::MakeWalPath(path_, 0, 0)));
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      EXPECT_NE(entry.path().extension(), ".proxima") << entry.path();
    }
    if (attempt == 0) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
      ASSERT_NO_FATAL_FAILURE(open_for_replay());
    }
  }
  docs.front().set<std::string>("label", std::string(32 << 10, 'a'));
  ASSERT_NO_FATAL_FAILURE(insert_rows(docs));
  EXPECT_TRUE(FileHelper::FileExists(
      FileHelper::MakeVectorIndexPath(path_, "vec", 0, 1)));
  EXPECT_TRUE(FileHelper::FileExists(
      FileHelper::MakeQuantizeVectorIndexPath(path_, "vec", 0, 2)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_rows(1));
}

TEST_P(ParquetReadBudgetTest, VectorInitFailurePreservesPendingWal) {
  ASSERT_NO_FATAL_FAILURE(open_buffered(vector_write_schema()));
  // Fail the second index after the raw index has already been created.
  const auto blocked = std::filesystem::path(
      FileHelper::MakeQuantizeVectorIndexPath(path_, "vec", 0, 2));
  ASSERT_TRUE(std::filesystem::create_directories(blocked / "child"));
  std::vector<Doc> docs{write_row(0)};
  docs.front().set<std::vector<float>>("vec", {0, 1, 2, 3});
  auto result = collection_->insert(docs);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_FALSE(result->front().ok());
  EXPECT_NE(result->front().message().find("Close and reopen"),
            std::string::npos);
  ASSERT_TRUE(collection_->sync_wal().ok());
  const auto wal = FileHelper::MakeWalPath(path_, 0, 0);
  ASSERT_TRUE(FileHelper::FileExists(wal));
  const auto bytes = std::filesystem::file_size(wal);
  ASSERT_GT(bytes, 0u);
  EXPECT_EQ(collection_->flush().code(), StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ(collection_->close().code(), StatusCode::FAILED_PRECONDITION);
  collection_.reset();
  EXPECT_EQ(std::filesystem::file_size(wal), bytes);
  ASSERT_TRUE(std::filesystem::remove(blocked / "child"));
  ASSERT_TRUE(std::filesystem::remove(blocked));
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"p0"});
  ASSERT_TRUE(rows.has_value());
  ASSERT_NE(rows->at("p0"), nullptr);
  EXPECT_EQ(rows->at("p0")->doc_id(), 0u);
  EXPECT_EQ(rows->at("p0")->get_ref<std::vector<float>>("vec"),
            docs.front().get_ref<std::vector<float>>("vec"));
}

TEST_P(ParquetReadBudgetTest,
       ReplayFailureReportsRecordWithoutLiveWriteAdvice) {
  ASSERT_NO_FATAL_FAILURE(write_wal(write_schema(), {write_row(0)}));
  const auto blocked = std::filesystem::path(FileHelper::MakeForwardBlockPath(
      FileHelper::MakeSegmentPath(path_, 0), 0, true));
  ASSERT_TRUE(std::filesystem::create_directories(blocked / "child"));
  auto failed = Collection::Open(path_, CollectionOptions{false, false});
  ASSERT_FALSE(failed.has_value());
  const auto &message = failed.error().message();
  EXPECT_NE(message.find("WAL recovery failed"), std::string::npos) << message;
  EXPECT_NE(message.find("at record 1"), std::string::npos) << message;
  EXPECT_EQ(message.find("Close and reopen"), std::string::npos) << message;
  ASSERT_TRUE(std::filesystem::remove(blocked / "child"));
  ASSERT_TRUE(std::filesystem::remove(blocked));
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  ASSERT_NO_FATAL_FAILURE(verify_rows(1));
}

TEST_P(ParquetReadBudgetTest, WalStringArrayObjectsChargedBeforeDecode) {
  auto schema = write_schema();
  schema.add_field(
      std::make_shared<FieldSchema>("tags", DataType::ARRAY_STRING));
  schema.add_field(
      std::make_shared<FieldSchema>("data", DataType::ARRAY_BINARY));
  constexpr size_t count = 1 << 16;
  std::vector<Doc> docs{write_row(0)};
  for (const auto *name : {"tags", "data"}) {
    docs.front().set<std::vector<std::string>>(name,
                                               std::vector<std::string>(count));
  }
  ASSERT_NO_FATAL_FAILURE(write_wal(schema, docs));
  docs.clear();
  const auto path = FileHelper::MakeWalPath(path_, 0, 0);
  const size_t size = std::filesystem::file_size(path);
  // Refuse the raw payload, then the decoded document, then the second array.
  for (size_t headroom :
       {size / 2, size + size / 2, 2 * size + count * sizeof(std::string)}) {
    Pressure pressure(headroom);
    ASSERT_TRUE(pressure.active());
    auto failed = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_NE(
        failed.error().message().find(headroom < size ? "payload" : "decode"),
        std::string::npos)
        << failed.error().message();
    ASSERT_EQ(std::filesystem::file_size(path), size);
  }
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"p0"});
  ASSERT_TRUE(rows.has_value());
  ASSERT_NE(rows->at("p0"), nullptr);
  for (const auto *name : {"tags", "data"}) {
    const auto &values =
        rows->at("p0")->get_ref<std::vector<std::string>>(name);
    ASSERT_EQ(values.size(), count);
    EXPECT_TRUE(values.back().empty());
  }
}

TEST_P(ParquetReadBudgetTest, LegacyWideWalSurvivesRecoveryAndCheckpoint) {
  auto schema = write_schema();
  schema.add_field(
      std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, true));
  schema.add_field(
      std::make_shared<FieldSchema>("rank", DataType::INT32, true));
  const auto path = FileHelper::MakeWalPath(path_, 0, 0);
  std::vector<Doc> docs;
  for (int i = 0; i < 4; ++i) {
    auto row = write_row(i);
    if (i == 1) row.set<std::string>("label", std::string(32 << 20, 'x'));
    if (i == 0) {
      row.set_null("rank");
      row.set_null("tags");
    } else {
      row.set<int32_t>("rank", i);
      row.set<std::vector<int32_t>>(
          "tags",
          i == 2 ? std::vector<int32_t>{} : std::vector<int32_t>{i, i + 1});
    }
    docs.push_back(std::move(row));
  }
  ASSERT_NO_FATAL_FAILURE(write_wal(schema, docs));
  docs.clear();
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  EXPECT_TRUE(FileHelper::FileExists(path));
  auto verify = [&] {
    auto rows = collection_->fetch({"p0", "p1", "p2", "p3"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    for (int i = 0; i < 4; ++i) {
      const auto &row = rows->at("p" + std::to_string(i));
      ASSERT_NE(row, nullptr);
      EXPECT_EQ(row->doc_id(), static_cast<uint64_t>(i));
      if (i == 1)
        EXPECT_EQ(row->get_ref<std::string>("label"),
                  std::string(32 << 20, 'x'));
      if (i == 0) {
        EXPECT_FALSE(row->has_value("tags"));
        EXPECT_FALSE(row->has_value("rank"));
      } else {
        EXPECT_EQ(row->get<int32_t>("rank"), i);
        const auto expected =
            i == 2 ? std::vector<int32_t>{} : std::vector<int32_t>{i, i + 1};
        EXPECT_EQ(row->get<std::vector<int32_t>>("tags"), expected);
      }
    }
  };
  ASSERT_NO_FATAL_FAILURE(verify());
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_FALSE(FileHelper::FileExists(path));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify());
}

TEST_P(ParquetReadBudgetTest, WriteRefusalPrecedesWalAndReplacement) {
  ASSERT_NO_FATAL_FAILURE(open_buffered(write_schema()));
  Doc seed;
  seed.set_pk("first");
  seed.set<std::string>("label", "original");
  ASSERT_NO_FATAL_FAILURE(insert_rows({seed}));

  // Directory entries can report a stale size for an open WAL on Windows.
  const auto wal = FileHelper::MakeWalPath(path_, 0, 0);
  ASSERT_TRUE(collection_->sync_wal().ok());
  const auto before = std::filesystem::file_size(wal);
  ASSERT_GT(before, 0u);
  std::vector<Doc> docs(1);
  docs[0].set<std::string>("label", std::string(128 << 10, 'x'));
  for (auto operation :
       {Operator::INSERT, Operator::UPDATE, Operator::UPSERT}) {
    docs[0].set_pk(operation == Operator::INSERT ? "second" : "first");
    // First refuse serialization, then allow the WAL buffer but refuse the
    // retained forward copy. Neither path may publish an ID or a tombstone.
    for (size_t headroom : {32u << 10, 192u << 10}) {
      Pressure pressure(headroom);
      ASSERT_TRUE(pressure.active());
      auto result = operation == Operator::INSERT   ? collection_->insert(docs)
                    : operation == Operator::UPDATE ? collection_->update(docs)
                                                    : collection_->upsert(docs);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(result->size(), 1u);
      EXPECT_EQ(result->front().code(), StatusCode::RESOURCE_EXHAUSTED)
          << result->front().message();
      ASSERT_TRUE(collection_->sync_wal().ok());
      EXPECT_EQ(std::filesystem::file_size(wal), before);
    }
  }
  {
    Pressure pressure(0);
    ASSERT_TRUE(pressure.active());
    EXPECT_EQ(collection_->flush().code(), StatusCode::RESOURCE_EXHAUSTED);
    ASSERT_TRUE(collection_->sync_wal().ok());
    EXPECT_EQ(std::filesystem::file_size(wal), before);
  }
  auto rows = collection_->fetch({"first"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("first"), nullptr);
  EXPECT_EQ(rows->at("first")->get<std::string>("label"), "original");
  docs[0].set_pk("second");
  ASSERT_NO_FATAL_FAILURE(insert_rows(docs));
  ASSERT_NO_FATAL_FAILURE(reopen());
  rows = collection_->fetch({"first", "second"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("second"), nullptr);
  EXPECT_EQ(rows->at("second")->doc_id(), 1u);
  EXPECT_EQ(rows->at("second")->get<std::string>("label"),
            docs[0].get<std::string>("label"));
}

TEST_P(ParquetReadBudgetTest, AddColumnEncodingRefusalCleansPartialFile) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  ASSERT_TRUE(collection_->optimize().ok());
  auto count_files = [&]() {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path_)) {
      if (entry.path().extension() == ".parquet") ++count;
    }
    return count;
  };
  const auto before = count_files();
  ASSERT_GT(before, 0u);
  auto field = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  {
    Pressure pressure(0);
    ASSERT_TRUE(pressure.active());
    auto status = collection_->add_column(field, "", {1});
    EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED)
        << status.message();
  }
  EXPECT_EQ(count_files(), before);
  {
    Pressure pressure(16 << 10);
    ASSERT_TRUE(pressure.active());
    auto status = collection_->add_column(field, "", {1});
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"first"});
  ASSERT_TRUE(rows.has_value());
  ASSERT_NE(rows->at("first"), nullptr);
  EXPECT_EQ(rows->at("first")->get<int32_t>("value"), 42);
  EXPECT_FALSE(rows->at("first")->get<int32_t>("extra").has_value());
}

TEST_P(ParquetReadBudgetTest, RejectedFirstRowAllowsDeleteOnlyFlushAndDdl) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"first"});
  ASSERT_TRUE(deleted.has_value());
  ASSERT_TRUE(deleted->front().ok());
  std::vector<Doc> docs(1);
  docs[0].set_pk("second");
  docs[0].set<int32_t>("value", 7);
  {
    Pressure pressure(96);
    ASSERT_TRUE(pressure.active());
    auto result = collection_->insert(docs);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->front().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  ASSERT_TRUE(collection_->flush().ok());
  auto field = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  auto status = collection_->add_column(field, "", {1});
  ASSERT_TRUE(status.ok()) << status.message();
  docs[0].set<int32_t>("extra", 8);
  ASSERT_NO_FATAL_FAILURE(insert_rows(docs));
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"first", "second"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  EXPECT_TRUE(!rows->count("first") || !rows->at("first"));
  ASSERT_NE(rows->at("second"), nullptr);
  EXPECT_EQ(rows->at("second")->get<int32_t>("value"), 7);
  EXPECT_EQ(rows->at("second")->get<int32_t>("extra"), 8);
}

TEST_P(ParquetReadBudgetTest, BatchGrowthCanFailOrBeCancelledBeforeCommit) {
  GlobalResource::Instance().initialize();
  using Buffer = detail::ForwardWriteBuffer<RecordBatchPtr>;
  Buffer batches(/*budgeted=*/true);
  auto batch = arrow::RecordBatch::Make(arrow::schema(arrow::FieldVector{}), 0,
                                        arrow::ArrayVector{});
  for (int i = 0; i < 64; ++i) batches.push_back(batch);
  const auto *first = &batches[0];
  {
    Buffer::PendingPush cancelled;
    batches.prepare_push(cancelled) = batch;
    EXPECT_EQ(batches.size(), 64u);
    EXPECT_EQ(&batches[0], first);
  }
  // A cancelled append must restore the old directory. The next attempt
  // can afford the chunk alone, so allocating the new directory must fail.
  {
    Pressure pressure(
        ailego::BudgetedAllocator<RecordBatchPtr>::charge_bytes(64));
    ASSERT_TRUE(pressure.active());
    EXPECT_THROW(batches.push_back(std::move(batch)), std::bad_alloc);
  }
  ASSERT_NE(batch, nullptr);
  ASSERT_EQ(batches.size(), 64u);
  EXPECT_EQ(batches[0], batch);
  Buffer::PendingPush pending;
  batches.prepare_push(pending) = batch;
  {
    Pressure pressure(0);
    ASSERT_TRUE(pressure.active());
    batches.commit_push(pending);
  }
  ASSERT_EQ(batches.size(), 65u);
  EXPECT_EQ(&batches[0], first);
  EXPECT_EQ(batches[64], batch);
  batches.clear();
  EXPECT_EQ(batch.use_count(), 1);
}

TEST_P(ParquetReadBudgetTest, RetainedBatchesSurviveInterruptedEncoding) {
  auto schema = std::make_shared<CollectionSchema>(write_schema());
  const auto file = path_ + ".parquet";
  AILEGO_DEFER([&]() { FileHelper::RemoveFile(file); });
  {
    MemForwardStore store(schema, file, FileFormat::PARQUET, 1);
    ASSERT_TRUE(store.open().ok());
    ASSERT_TRUE(store.insert(write_row(0)).ok());
    ASSERT_TRUE(store.flush().ok());
    auto doc = write_row(1);
    doc.set_doc_id(1);
    ASSERT_TRUE(store.insert(doc).ok());
    {
      Pressure pressure(4096);
      ASSERT_TRUE(pressure.active());
      auto status = store.flush();
      EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED)
          << status.message();
    }
    ASSERT_EQ(store.num_rows(), 2u);
    auto pending = store.fetch({"label"}, {0, 1});
    ASSERT_NE(pending, nullptr);
    ASSERT_EQ(pending->num_rows(), 2);
    ASSERT_TRUE(store.close().ok());
  }
  BufferPoolForwardStore reader(file);
  ASSERT_TRUE(reader.open().ok());
  auto scan = reader.scan({"label"});
  ASSERT_NE(scan, nullptr);
  auto all = scan->ToTable();
  ASSERT_TRUE(all.ok()) << all.status().ToString();
  ASSERT_EQ((*all)->num_rows(), 2);
  auto labels = (*all)->column(0);
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(labels->GetScalar(i).ValueOrDie()->ToString(),
              std::string(32 << 10, 'a' + i));
  }
}

TEST_P(ParquetReadBudgetTest, FlushRetryPreservesDeleteSnapshot) {
  // The fixture deletes pk_60 and replaces pk_61 with value -1.
  ASSERT_NO_FATAL_FAILURE(create(10000));
  {
    Pressure pressure(4096);
    ASSERT_TRUE(pressure.active());
    auto s = collection_->flush();
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  ASSERT_TRUE(collection_->flush().ok());
  auto before = keys(collection_->query(query("")));
  ASSERT_EQ(before.size(), 8u);
  ASSERT_EQ(before.count("pk_60"), 0u);
  ASSERT_EQ(before.count("pk_61"), 1u);
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto after = collection_->query(query(""));
  ASSERT_TRUE(after.has_value()) << after.error().message();
  EXPECT_EQ(keys(after), before);
  for (const auto &row : *after) {
    EXPECT_NE(row->pk(), "pk_60");
    if (row->pk() == "pk_61") EXPECT_EQ(row->get<int32_t>("value"), -1);
  }
}

TEST_P(ParquetReadBudgetTest, IteratorPreservesMemoryError) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  ASSERT_TRUE(collection_->flush().ok());
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator.has_value()) << iterator.error().message();
  Pressure pressure(1024);
  ASSERT_TRUE(pressure.active());
  auto row = (*iterator)->next();
  ASSERT_FALSE(row.has_value());
  EXPECT_EQ(row.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << row.error().message();
  auto again = (*iterator)->next();
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().code(), StatusCode::RESOURCE_EXHAUSTED);
}


TEST_P(ParquetReadBudgetTest, WarmBatchPreservesResolvedIdsAndCachedValues) {
  CollectionSchema schema("warm_batch");
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(4);
  for (int i = 0; i < 4; ++i) {
    docs[i].set_pk("p" + std::to_string(i));
    docs[i].set<int32_t>("id", i);
    docs[i].set<std::string>("payload", std::string(16u << 10, 'a' + i % 2));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto warm = collection_->fetch({"p0"});
  ASSERT_TRUE(warm.has_value()) << warm.error().message();
  ASSERT_NE(warm->at("p0"), nullptr);
  // Default fetch reads each document directly. Combining all strings into
  // one Arrow array would impose its 32-bit offset limit on the whole request.
  auto *pool = detail::parquet_memory_pool();
  const auto before = pool->total_bytes_allocated();
  auto direct = collection_->fetch({"p0", "p1"});
  ASSERT_TRUE(direct.has_value()) << direct.error().message();
  ASSERT_NE(direct->at("p1"), nullptr);
  EXPECT_EQ(direct->at("p1")->get<std::string>("payload"),
            std::string(16u << 10, 'b'));
  EXPECT_EQ(pool->total_bytes_allocated(), before);

  // Drop the idle footer. The narrow projection can reuse the resolved ID.
  // A wide copy must fall back to direct reads without evicting the payload.
  ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(1);
  Pressure pressure(4u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  for (const auto &fields :
       std::vector<std::vector<std::string>>{{"id"}, {"id", "payload"}}) {
    auto batch = collection_->fetch({"p0", "p1"}, fields, false);
    ASSERT_TRUE(batch.has_value()) << batch.error().message();
    ASSERT_NE(batch->at("p0"), nullptr);
    ASSERT_NE(batch->at("p1"), nullptr);
    EXPECT_EQ(batch->at("p0")->doc_id(), warm->at("p0")->doc_id());
    EXPECT_EQ(batch->at("p1")->get<int32_t>("id"), 1);
    if (fields.size() == 2)
      EXPECT_EQ(batch->at("p1")->get<std::string>("payload"),
                std::string(16u << 10, 'b'));
  }
  auto after = collection_->fetch({"p0"});
  ASSERT_TRUE(after.has_value()) << after.error().message();
  ASSERT_NE(after->at("p0"), nullptr);
  EXPECT_EQ(after->at("p0")->get<std::string>("payload"),
            std::string(16u << 10, 'a'));
}

TEST_P(ParquetReadBudgetTest, BatchFetchRecoversAfterWideRow) {
  CollectionSchema schema("wide_row");
  for (int c = 0; c < 12; ++c)
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(c),
                                                   DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(129);
  std::vector<std::string> pks;
  for (int r = 0; r < 129; ++r) {
    pks.push_back("p" + std::to_string(r));
    docs[r].set_pk(pks.back());
    for (int c = 0; c < 12; ++c) {
      auto value = r == 0 ? std::string(16u << 10, 'a' + c)
                          : std::to_string(r) + "_" + std::to_string(c);
      docs[r].set<std::string>("s" + std::to_string(c), std::move(value));
    }
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  Pressure pressure(256u << 10);
  ASSERT_TRUE(pressure.active());
  auto *pool = detail::parquet_memory_pool();
  const auto start = pool->total_bytes_allocated();
  auto result = collection_->fetch(pks, std::nullopt, false);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), pks.size());
  ASSERT_NE(result->at("p0"), nullptr);
  ASSERT_NE(result->at("p128"), nullptr);
  EXPECT_EQ(result->at("p0")->get<std::string>("s0"),
            std::string(16u << 10, 'a'));
  EXPECT_EQ(result->at("p128")->get<std::string>("s11"), "128_11");
  // Decoding every subsequent row separately allocates over 300 MiB.
  EXPECT_LT(pool->total_bytes_allocated() - start, 64LL << 20);
}

TEST_P(ParquetReadBudgetTest, CachedColumnCopyPhaseOomFallsBackToStreaming) {
  CollectionSchema schema("cached_copy");
  schema.add_field(
      std::make_shared<FieldSchema>("tag", DataType::INT32, false,
                                    std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(1024);
  for (int r = 0; r < 1024; ++r) {
    docs[r].set_pk("p" + std::to_string(r));
    docs[r].set<int32_t>("tag", r < 768 ? 1 : 2);
    docs[r].set<std::string>("payload", std::string(1900, 'a' + r % 16));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery q;
  q.topk_ = 768;
  q.filter_ = "tag = 1";
  q.output_fields_ = std::vector<std::string>{"tag", "payload"};
  // The selected strings and the pinned source cannot coexist at this limit.
  Pressure pressure(3276u << 10);
  ASSERT_TRUE(pressure.active());
  auto cold = collection_->query(q);
  ASSERT_TRUE(cold.has_value()) << cold.error().message();
  ASSERT_EQ(cold->size(), 768u);
  for (int i = 0; i < 4; ++i)
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  ASSERT_TRUE(collection_->fetch({"p0"}).has_value());
  auto warm = collection_->query(q);
  ASSERT_TRUE(warm.has_value()) << warm.error().message();
  EXPECT_EQ(keys(warm), keys(cold));
  for (const auto &doc : *warm) {
    ASSERT_NE(doc, nullptr);
    EXPECT_EQ(doc->get<int32_t>("tag"), 1);
    const int id = std::stoi(doc->pk().substr(1));
    EXPECT_EQ(doc->get<std::string>("payload"),
              std::string(1900, 'a' + id % 16));
  }
}

TEST_P(ParquetReadBudgetTest,
       MultiBlockStringReserveOomPreservesCompletedPrefix) {
  CollectionSchema schema("string_reserve_prefix");
  schema.set_max_doc_count_per_segment(10000);
  schema.add_field(std::make_shared<FieldSchema>(
      "id", DataType::INT32, false, std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  auto payload = [](int row) {
    const int bucket = row < 16 ? row : row % 4;
    const size_t bytes = row < 16 ? 64u << 10 : 2u << 10;
    return std::to_string(100000 + bucket) +
           std::string(bytes - 6, static_cast<char>('a' + row % 4));
  };
  int row = 0;
  for (int count : {16, 512}) {
    std::vector<Doc> docs(count);
    for (auto &doc : docs) {
      doc.set_pk("p" + std::to_string(row));
      doc.set<int32_t>("id", row);
      doc.set<std::string>("payload", payload(row));
      ++row;
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  SearchQuery q;
  q.topk_ = 10;
  q.include_vector_ = false;
  q.output_fields_ = std::vector<std::string>{"payload"};

  // Six warm rows occupy 384 KiB. Growing the data buffer for four more
  // rows can fail while block 1 is pinned. Streaming just those four rows
  // fits, but decoding block 0 again would exceed the same total budget.
  auto &mem = ailego::MemoryLimitPool::get_instance();
  // Keep block 0 warm until the query reaches it. Foreground allocations can
  // still reclaim it once the completed prefix has been copied.
  auto resume_eviction =
      ailego::MemoryLimitPoolTestPeer::pause_background_eviction(mem);
  auto check_query = [&](size_t kib) {
    SCOPED_TRACE(kib);
    SCOPED_TRACE(q.filter_);
    for (int i = 0; i < 5; ++i) {
      ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
    }
    const size_t available = mem.available();
    ASSERT_GT(available, kib << 10);
    auto warm = collection_->fetch({"p0"});
    ASSERT_TRUE(warm.has_value()) << warm.error().message();
    ASSERT_NE(warm->at("p0"), nullptr);
    ASSERT_EQ(warm->at("p0")->get<std::string>("payload"), payload(0));

    // Include the warm column in the budget without evicting it.
    const size_t charge = available - (kib << 10);
    ASSERT_TRUE(mem.try_charge_external(charge));
    AILEGO_DEFER([&]() { mem.release_external(charge); });

    probe_->fetch_shared_block_scans = 0;
    auto result = collection_->query(q);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 10u);
    std::set<std::string> seen;
    for (const auto &doc : *result) {
      ASSERT_NE(doc, nullptr);
      ASSERT_TRUE(seen.insert(doc->pk()).second);
      const int id = std::stoi(doc->pk().substr(1));
      ASSERT_GE(id, 10);
      ASSERT_LT(id, 20);
      EXPECT_EQ(doc->pk(), "p" + std::to_string(id));
      auto value = doc->get<std::string>("payload");
      ASSERT_TRUE(value.has_value());
      const auto expected = payload(id);
      ASSERT_EQ(value->size(), expected.size());
      EXPECT_EQ(*value, expected);
    }
  };

  // A range predicate can scan both 1 MiB payload blocks before filtering.
  // Leave room for overlapping batches and Parquet decode buffers.
  q.filter_ = "id >= 10 AND id < 20";
  ASSERT_NO_FATAL_FAILURE(check_query(4096));

  // IN keeps the same rows on the inverted index path through
  // fetch_blocks_result, where the tight budgets exercise the copy retry.
  q.filter_ = "id IN (10,11,12,13,14,15,16,17,18,19)";
  for (size_t kib : {2048u, 2080u, 2112u, 2144u}) {
    ASSERT_NO_FATAL_FAILURE(check_query(kib));
    EXPECT_GT(probe_->fetch_shared_block_scans.load(), 0);
  }

  // The selected strings alone require 392 KiB.
  Pressure tight(256u << 10);
  ASSERT_TRUE(tight.active());
  auto result = collection_->query(q);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::RESOURCE_EXHAUSTED);
}


TEST_P(ParquetReadBudgetTest, MultiBlockListCopyOomNeverPublishesPartialRows) {
  CollectionSchema schema("list_copy");
  schema.add_field(std::make_shared<FieldSchema>(
      "id", DataType::INT32, false, std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::ARRAY_INT32, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  auto payload = [](int id) { return std::vector<int32_t>(8192, id + 7); };
  int id = 0;
  for (int count : {1, 128}) {
    std::vector<Doc> docs(count);
    for (auto &doc : docs) {
      doc.set_pk("p" + std::to_string(id));
      doc.set<int32_t>("id", id);
      doc.set<std::vector<int32_t>>("payload", payload(id));
      ++id;
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery q;
  q.topk_ = 33;
  q.filter_ = "id IN (0";
  for (int i = 1; i < 33; ++i) q.filter_ += "," + std::to_string(i);
  q.filter_ += ")";
  q.output_fields_ = std::vector<std::string>{"payload"};
  // The parent list can advance before its child runs out of space. Every
  // row, including the one that triggered the retry, must be complete.
  ASSERT_TRUE(collection_->fetch({"p1"}).has_value());
  Pressure pressure(512u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  auto rows = collection_->query(q);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(rows->size(), 33u);
  std::set<std::string> seen;
  for (const auto &doc : *rows) {
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(seen.insert(doc->pk()).second);
    const int row = std::stoi(doc->pk().substr(1));
    ASSERT_GE(row, 0);
    ASSERT_LT(row, 33);
    EXPECT_EQ(doc->get<std::vector<int32_t>>("payload"), payload(row));
  }
}

TEST_P(ParquetReadBudgetTest, MultirowFetchOomHalvesBatchForMaterializeAndBf) {
  // 1. Materializer path: FLAT top-4,096 projecting 8 KiB strings with 256-row
  // flushed blocks and 24 MiB remaining in the managed pool.
  {
    CollectionSchema schema("parquet_oom_materialize");
    schema.set_max_doc_count_per_segment(10000);
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::L2)));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    constexpr int kTotalRows = 4096;
    constexpr int kFlushStep = 256;
    for (int base = 0; base < kTotalRows; base += kFlushStep) {
      std::vector<Doc> batch(kFlushStep);
      for (int i = 0; i < kFlushStep; ++i) {
        const int r = base + i;
        batch[i].set_pk("m_" + std::to_string(r));
        std::string prefix = "r" + std::to_string(r) + "_";
        std::string val =
            prefix + std::string((8u << 10) - prefix.size(), 'a' + (r % 26));
        batch[i].set<std::string>("payload", std::move(val));
        batch[i].set<std::vector<float>>(
            "vec", {static_cast<float>(r % 64), 0.f, 0.f, 0.f});
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
      ASSERT_TRUE(collection_->flush().ok());
    }
    ASSERT_NO_FATAL_FAILURE(reopen());

    SearchQuery q;
    q.topk_ = kTotalRows;
    q.output_fields_ = std::vector<std::string>{"payload"};
    q.target_.field_name_ = "vec";
    const std::vector<float> qvec{0.f, 0.f, 0.f, 0.f};
    q.target_.set_vector(
        std::string(reinterpret_cast<const char *>(qvec.data()),
                    qvec.size() * sizeof(float)));

    {
      Pressure pressure(24u << 20);
      ASSERT_TRUE(pressure.active());
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      std::set<std::string> seen;
      for (const auto &doc : *res) {
        ASSERT_NE(doc, nullptr);
        ASSERT_TRUE(seen.insert(doc->pk()).second);
        const int r = std::stoi(doc->pk().substr(2));
        auto val = doc->get<std::string>("payload");
        ASSERT_TRUE(val.has_value());
        ASSERT_EQ(val->size(), 8u << 10);
        EXPECT_EQ(val->substr(0, std::to_string(r).size() + 2),
                  "r" + std::to_string(r) + "_");
      }
    }

    // Single row cannot fit: preserve RESOURCE_EXHAUSTED.
    {
      Pressure tight(4u << 10);
      ASSERT_TRUE(tight.active());
      auto res = collection_->query(q);
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    }

    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    FileHelper::RemoveDirectory(path_);
  }

  // 2. BF forward-filter path: FLAT top-10 with `tag = 1 AND payload LIKE
  // 'a%'`, 512 inverted matches out of 5,120 rows, 64 KiB strings on those
  // matches, keys only, 24 MiB remaining in the managed pool.
  {
    CollectionSchema schema("parquet_oom_bf_filter");
    schema.set_max_doc_count_per_segment(10000);
    schema.add_field(std::make_shared<FieldSchema>(
        "tag", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::L2)));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    constexpr int kTotalRows = 5120;
    constexpr int kFlushStep = 256;
    for (int base = 0; base < kTotalRows; base += kFlushStep) {
      std::vector<Doc> batch(kFlushStep);
      for (int i = 0; i < kFlushStep; ++i) {
        const int r = base + i;
        const bool is_tag1 = (r % 10) == 0;  // 512 inverted matches (10%)
        batch[i].set_pk("b_" + std::to_string(r));
        batch[i].set<int32_t>("tag", is_tag1 ? 1 : 2);
        if (is_tag1) {
          const char lead = (r % 20 == 0) ? 'a' : 'z';
          batch[i].set<std::string>("payload", std::string(64u << 10, lead));
        } else {
          batch[i].set<std::string>("payload", "x");
        }
        batch[i].set<std::vector<float>>(
            "vec", {static_cast<float>(r), 0.f, 0.f, 0.f});
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
      ASSERT_TRUE(collection_->flush().ok());
    }
    ASSERT_NO_FATAL_FAILURE(reopen());

    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "tag = 1 AND payload LIKE 'a%'";
    q.output_fields_ = std::vector<std::string>{};
    q.target_.field_name_ = "vec";
    const std::vector<float> qvec{0.f, 0.f, 0.f, 0.f};
    q.target_.set_vector(
        std::string(reinterpret_cast<const char *>(qvec.data()),
                    qvec.size() * sizeof(float)));

    {
      Pressure pressure(24u << 20);
      ASSERT_TRUE(pressure.active());
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 10u);
      for (const auto &doc : *res) {
        ASSERT_NE(doc, nullptr);
        const int r = std::stoi(doc->pk().substr(2));
        EXPECT_EQ(r % 20, 0);
      }
    }

    // Single 64 KiB row cannot fit: preserve RESOURCE_EXHAUSTED.
    {
      Pressure tight(16u << 10);
      ASSERT_TRUE(tight.active());
      auto res = collection_->query(q);
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    }
  }
}

TEST_P(ParquetReadBudgetTest, CrossSegmentDdlFailurePreservesPublishedFiles) {
  // Exhaust block IDs only on segment 1. Neither a destructive rewrite
  // nor a newly staged snapshot may change segment 0 after a failed DDL.
  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap);
    CollectionSchema schema("ddl_failure");
    schema.set_max_doc_count_per_segment(1000);
    for (const auto *name : {"value", "other"})
      schema.add_field(std::make_shared<FieldSchema>(
          name, DataType::INT32, false,
          std::make_shared<InvertIndexParams>(true)));
    const std::string dir = path_ + (mmap ? "_mmap" : "_buffered");
    FileHelper::RemoveDirectory(dir);
    AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });
    const CollectionOptions options{false, mmap};
    {
      auto created = Collection::CreateAndOpen(dir, schema, options);
      ASSERT_TRUE(created.has_value()) << created.error().message();
      collection_ = std::move(*created);
      std::vector<Doc> docs(1004);
      for (int i = 0; i < 1004; ++i) {
        docs[i].set_pk("p" + std::to_string(i));
        docs[i].set<int32_t>("value", i);
        docs[i].set<int32_t>("other", i * 10);
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
      ASSERT_TRUE(collection_->flush().ok());
      if (mmap) {
        auto field =
            std::make_shared<FieldSchema>("extra", DataType::INT32, true);
        ASSERT_TRUE(collection_->add_column(field, "value * 2", {1}).ok());
      } else {
        ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
      }
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    auto files = [&]() {
      std::set<std::string> names;
      for (const auto &file : std::filesystem::directory_iterator(dir + "/0"))
        names.insert(file.path().filename().string());
      return names;
    };
    const auto before = files();
    ASSERT_TRUE(FileHelper::DirectoryExists(dir + "/1"));
    ASSERT_TRUE(FileHelper::CreateDirectory(
        dir + "/1/scalar.index.4294967295.rocksdb"));
    auto opened = Collection::Open(dir, options);
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    if (mmap) {
      auto altered =
          std::make_shared<FieldSchema>("extra", DataType::INT64, true);
      EXPECT_EQ((*opened)->alter_column("extra", "", altered, {1}).code(),
                StatusCode::INTERNAL_ERROR);
    } else {
      EXPECT_EQ((*opened)->drop_index("value").code(),
                StatusCode::INTERNAL_ERROR);
    }
    EXPECT_EQ(files(), before);
    ASSERT_TRUE((*opened)->close().ok());
    auto ro = Collection::Open(dir, CollectionOptions{true, mmap});
    ASSERT_TRUE(ro.has_value()) << ro.error().message();
    auto rows = (*ro)->fetch({"p1", "p1003"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    for (int i : {1, 1003}) {
      const auto &doc = rows->at("p" + std::to_string(i));
      ASSERT_NE(doc, nullptr);
      EXPECT_EQ(doc->get<int32_t>("value"), i);
      EXPECT_EQ(doc->get<int32_t>(mmap ? "extra" : "other"),
                i * (mmap ? 2 : 10));
    }
    ASSERT_TRUE((*ro)->close().ok());
  }
}

TEST_P(ParquetReadBudgetTest, AutoFlushRejectsWritesBeforeUnrecoverableWal) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();
  ASSERT_TRUE(FileHelper::CreateDirectory(
      path_ + "/0/scalar.index.4294967294.rocksdb"));
  auto opened = Collection::Open(
      path_, CollectionOptions{false, false, /*max_buffer_size=*/1});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection_ = std::move(*opened);
  Doc second;
  second.set_pk("second");
  second.set<int32_t>("value", 43);
  ASSERT_NO_FATAL_FAILURE(insert_rows({second}));
  // Flushing the pending row consumes the last available block ID.
  second.set_pk("third");
  std::vector<Doc> next{second};
  auto res = collection_->insert(next);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res->size(), 1u);
  EXPECT_EQ(res->front().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_FALSE(FileHelper::FileExists(path_ + "/0/4294967295.wal"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"first", "second"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("second"), nullptr);
  EXPECT_EQ(rows->at("second")->get<int32_t>("value"), 43);
}

TEST_P(ParquetReadBudgetTest, RejectedCacheGrowthKeepsPrefixFlushable) {
  constexpr int kRows = 1024;
  for (bool attempt : {false, true}) {
    SCOPED_TRACE(attempt);
    ASSERT_NO_FATAL_FAILURE(open_buffered(write_schema()));
    std::vector<Doc> docs(kRows);
    for (int i = 0; i < kRows; ++i) {
      docs[i].set_pk("row" + std::to_string(i));
      docs[i].set<std::string>("label", std::string(192, 'X'));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->sync_wal().ok());
    const auto wal = FileHelper::MakeWalPath(path_, 0, 0);
    const auto bytes = std::filesystem::file_size(wal);
    {
      // Enough to flush this prefix unless a rejected append retains
      // another 1024 Doc slots in the live store.
      Pressure pressure(272 << 10);
      ASSERT_TRUE(pressure.active());
      if (attempt) {
        std::vector<Doc> next(1);
        next.front().set_pk("next");
        next.front().set<std::string>("label", "new");
        auto result = collection_->insert(next);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), 1u);
        ASSERT_EQ(result->front().code(), StatusCode::RESOURCE_EXHAUSTED);
        EXPECT_EQ(std::filesystem::file_size(wal), bytes);
      }
      auto flushed = collection_->flush();
      ASSERT_TRUE(flushed.ok()) << flushed.message();
    }
    ASSERT_NO_FATAL_FAILURE(reopen());
    auto rows =
        collection_->fetch({"row0", "row63", "row64", "row1023", "next"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    for (int i : {0, 63, 64, 1023}) {
      const auto &row = rows->at("row" + std::to_string(i));
      ASSERT_NE(row, nullptr);
      EXPECT_EQ(row->doc_id(), i);
      EXPECT_EQ(row->get_ref<std::string>("label"), std::string(192, 'X'));
    }
    EXPECT_TRUE(!rows->count("next") || !rows->at("next"));
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    FileHelper::RemoveDirectory(path_);
  }
}

TEST_P(ParquetReadBudgetTest, StagedDocIdGrowthPreservesFlushHeadroom) {
  constexpr int kRows = 32 * 1024;
  struct Scenario {
    size_t headroom_kib;
    bool accepted;
    bool rotated;
  };
  // With a full 256 KiB ID array and a pending 256 KiB string, the next
  // row needs a 512 KiB replacement. Exercise each side of both watermarks.
  for (const auto &scenario :
       {Scenario{1792, false, false}, Scenario{2200, true, true},
        Scenario{2460, true, false}}) {
    SCOPED_TRACE(scenario.headroom_kib);
    auto schema = id_schema();
    schema.add_field(
        std::make_shared<FieldSchema>("label", DataType::STRING, true));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    ASSERT_TRUE(persist_ids(collection_, kRows - 1));
    Doc last = id_row(kRows - 1);
    last.set<std::string>("label", std::string(256 << 10, 'x'));
    ASSERT_NO_FATAL_FAILURE(insert_rows({last}));
    ASSERT_TRUE(collection_->sync_wal().ok());
    const auto wal = FileHelper::MakeWalPath(path_, 0, 1);
    ASSERT_TRUE(FileHelper::FileExists(wal));
    const auto bytes = std::filesystem::file_size(wal);
    std::vector<Doc> next{id_row(kRows)};
    {
      Pressure pressure(scenario.headroom_kib << 10);
      ASSERT_TRUE(pressure.active());
      auto result = collection_->insert(next);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(result->size(), 1u);
      const auto &status = result->front();
      ASSERT_EQ(status.ok(), scenario.accepted) << status.message();
      EXPECT_EQ(FileHelper::FileExists(wal), !scenario.rotated);
      if (!scenario.accepted) {
        ASSERT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
        EXPECT_EQ(std::filesystem::file_size(wal), bytes);
      }
      // A refusal must leave the prefix flushable under the same pressure.
      auto flushed = collection_->flush();
      ASSERT_TRUE(flushed.ok()) << flushed.message();
    }
    ASSERT_NO_FATAL_FAILURE(reopen());
    auto rows = collection_->fetch({last.pk_ref(), next.front().pk_ref()});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_NE(rows->at(last.pk_ref()), nullptr);
    EXPECT_EQ(rows->at(last.pk_ref())->doc_id(), kRows - 1);
    EXPECT_EQ(rows->at(last.pk_ref())->get_ref<std::string>("label"),
              last.get_ref<std::string>("label"));
    const auto &key = next.front().pk_ref();
    if (scenario.accepted) {
      ASSERT_NE(rows->at(key), nullptr);
      EXPECT_EQ(rows->at(key)->doc_id(), kRows);
    } else {
      EXPECT_TRUE(!rows->count(key) || !rows->at(key));
    }
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    FileHelper::RemoveDirectory(path_);
  }
}

TEST_P(ParquetReadBudgetTest, DocIdBudgetAppliesOnlyToBufferedSegments) {
  constexpr int kRows = 32 * 1024;
  for (bool mmap : {false, true}) {
    SCOPED_TRACE(mmap);
    const CollectionOptions options{false, mmap};
    auto created = Collection::CreateAndOpen(path_, id_schema(), options);
    ASSERT_TRUE(created.has_value()) << created.error().message();
    collection_ = std::move(*created);
    ASSERT_TRUE(persist_ids(collection_, kRows));
    std::vector<Doc> next{id_row(kRows)};
    if (!mmap) {
      // Fail after admission. The next attempt must still need to grow IDs.
      const auto wal = FileHelper::MakeWalPath(path_, 0, 1);
      ASSERT_TRUE(std::filesystem::create_directory(wal));
      auto failed = collection_->insert(next);
      ASSERT_TRUE(failed.has_value()) << failed.error().message();
      ASSERT_EQ(failed->size(), 1u);
      ASSERT_EQ(failed->front().code(), StatusCode::INTERNAL_ERROR);
      EXPECT_NE(failed->front().message().find("Failed to create WAL"),
                std::string::npos);
      ASSERT_TRUE(std::filesystem::remove(wal));
    }
    {
      // The 256 KiB array is full. The replacement needs another 512 KiB.
      Pressure pressure(384 << 10);
      ASSERT_TRUE(pressure.active());
      auto result = collection_->insert(next);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(result->size(), 1u);
      const auto &status = result->front();
      if (mmap) {
        ASSERT_TRUE(status.ok()) << status.message();
      } else {
        ASSERT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
        EXPECT_NE(status.message().find("grow segment document IDs"),
                  std::string::npos)
            << status.message();
        for (const auto &file :
             std::filesystem::directory_iterator(path_ + "/0")) {
          EXPECT_NE(file.path().extension(), ".wal");
        }
      }
    }
    if (!mmap) {
      // The replacement fits, but keeping both arrays charged against the
      // future flush estimate would incorrectly reject this small row.
      Pressure pressure(640 << 10);
      ASSERT_TRUE(pressure.active());
      ASSERT_NO_FATAL_FAILURE(insert_rows(next));
    }
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    {
      Pressure pressure(128 << 10);
      ASSERT_TRUE(pressure.active());
      auto opened = Collection::Open(path_, options);
      if (!mmap) {
        ASSERT_FALSE(opened.has_value());
        ASSERT_EQ(opened.error().code(), StatusCode::RESOURCE_EXHAUSTED);
        EXPECT_NE(
            opened.error().message().find("load persisted segment blocks"),
            std::string::npos)
            << opened.error().message();
      } else {
        ASSERT_TRUE(opened.has_value()) << opened.error().message();
      }
    }
    FileHelper::RemoveDirectory(path_);
  }
}

#if GTEST_HAS_DEATH_TEST
TEST_P(ParquetReadBudgetTest, ReservesOnlyReplayedDocIds) {
  ASSERT_NO_FATAL_FAILURE(seed_doc_id_wal());
  {
    // Growing 384 KiB to 768 KiB would exceed this budget while both arrays
    // are live. The validated WAL needs just one additional ID.
    Pressure pressure(1 << 20);
    ASSERT_TRUE(pressure.active());
    ASSERT_NO_FATAL_FAILURE(open_for_replay());
  }
  ASSERT_NO_FATAL_FAILURE(verify_replayed_id());
}

TEST_P(ParquetReadBudgetTest, DocIdGrowthRefusalPreservesWalForRetry) {
  ASSERT_NO_FATAL_FAILURE(seed_doc_id_wal());
  std::filesystem::path wal;
  for (const auto &file : std::filesystem::directory_iterator(path_ + "/0")) {
    if (file.path().extension() == ".wal") {
      ASSERT_TRUE(wal.empty());
      wal = file.path();
    }
  }
  ASSERT_FALSE(wal.empty());
  auto read_wal = [&]() {
    std::ifstream input(wal, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto original = read_wal();
  ASSERT_FALSE(original.empty());
  {
    // Even an exact reservation must temporarily hold both 384 KiB arrays.
    Pressure pressure(736 << 10);
    ASSERT_TRUE(pressure.active());
    auto failed = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_FALSE(failed.has_value());
    ASSERT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << failed.error().message();
    EXPECT_NE(
        failed.error().message().find("reserve document IDs for WAL replay"),
        std::string::npos)
        << failed.error().message();
    EXPECT_EQ(read_wal(), original);
  }
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_FALSE(FileHelper::FileExists(wal.string()));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_replayed_id());
}

TEST_P(ParquetReadBudgetTest, SyncedListsSurviveLevelBoundariesAndReplay) {
  // The null list ends the first 4096-level window. The empty list starts
  // the next one. The long row forces a batch drain before the update.
  const std::vector<int> sizes{4095, -1, 0, 4096, 4097, 65537, 1};
  auto tags = [](int size) {
    std::vector<std::string> values;
    for (int i = 0; i < size; ++i) values.push_back("tag_" + std::to_string(i));
    return values;
  };
  const CollectionOptions options{false, false};
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        CollectionSchema schema("list_replay");
        schema.add_field(std::make_shared<FieldSchema>(
            "tags", DataType::ARRAY_STRING, true));
        schema.add_field(
            std::make_shared<FieldSchema>("rank", DataType::INT32, true));
        auto created = Collection::CreateAndOpen(path_, schema, options);
        if (!created) std::_Exit(11);
        std::vector<Doc> docs(sizes.size());
        for (size_t i = 0; i < sizes.size(); ++i) {
          docs[i].set_pk("p" + std::to_string(i));
          if (sizes[i] < 0) continue;
          docs[i].set<std::vector<std::string>>("tags", tags(sizes[i]));
          docs[i].set<int32_t>("rank", sizes[i]);
        }
        auto inserted = (*created)->insert(docs);
        if (!inserted || inserted->size() != docs.size()) std::_Exit(12);
        for (const auto &s : *inserted)
          if (!s.ok()) std::_Exit(13);
        std::vector<Doc> patch(1);
        patch[0].set_pk("p3");
        patch[0].set<int32_t>("rank", 42);
        auto updated = (*created)->update(patch);
        if (!updated || updated->size() != 1 || !updated->front().ok())
          std::_Exit(14);
        auto removed = (*created)->delete_({"p6"});
        if (!removed || removed->size() != 1 || !removed->front().ok())
          std::_Exit(15);
        std::_Exit((*created)->sync_wal().ok() ? 0 : 16);
      },
      ::testing::ExitedWithCode(0), "");

  const auto wal = FileHelper::MakeWalPath(path_, 0, 0);
  ASSERT_GT(std::filesystem::file_size(wal), DEFAULT_MAX_BUFFER_SIZE / 100);
  ASSERT_NO_FATAL_FAILURE(open_for_replay());
  auto verify = [&] {
    auto rows = collection_->fetch({"p0", "p1", "p2", "p3", "p4", "p5", "p6"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    EXPECT_TRUE(!rows->count("p6") || !rows->at("p6"));
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
      const auto &row = rows->at("p" + std::to_string(i));
      ASSERT_NE(row, nullptr);
      EXPECT_EQ(row->doc_id(), i == 3 ? sizes.size() : i);
      if (sizes[i] < 0) {
        EXPECT_FALSE(row->has_value("tags"));
        EXPECT_FALSE(row->has_value("rank"));
        continue;
      }
      EXPECT_EQ(row->get<int32_t>("rank"), i == 3 ? 42 : sizes[i]);
      EXPECT_EQ(row->get<std::vector<std::string>>("tags"), tags(sizes[i]));
    }
  };
  ASSERT_NO_FATAL_FAILURE(verify());
  // INSERT and UPDATE consumed IDs during replay, DELETE did not. Exercise
  // the first live append after filling the exact reservation.
  Doc next;
  next.set_pk("next");
  next.set<int32_t>("rank", 43);
  ASSERT_NO_FATAL_FAILURE(insert_rows({next}));
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_FALSE(FileHelper::FileExists(wal));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify());
  auto appended = collection_->fetch({"next"});
  ASSERT_TRUE(appended.has_value()) << appended.error().message();
  ASSERT_NE(appended->at("next"), nullptr);
  EXPECT_EQ(appended->at("next")->doc_id(), sizes.size() + 1);
  EXPECT_EQ(appended->at("next")->get<int32_t>("rank"), 43);
}

TEST_P(ParquetReadBudgetTest, StreamsWalLargerThanAvailableMemory) {
  constexpr int kRows = 1152;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        auto created = Collection::CreateAndOpen(
            path_, write_schema(), CollectionOptions{false, false});
        if (!created) std::_Exit(11);
        std::vector<Doc> docs(1);
        for (int i = 0; i < kRows; ++i) {
          // Spare capacity isn't serialized and must not affect replay.
          std::string label(32 << 10, 'a' + i % 20);
          label.reserve(48 << 10);
          docs[0].set_pk("p" + std::to_string(i));
          docs[0].set<std::string>("label", std::move(label));
          auto result = (*created)->insert(docs);
          if (!result || !result->front().ok()) std::_Exit(12);
        }
        std::_Exit((*created)->sync_wal().ok() ? 0 : 13);
      },
      ::testing::ExitedWithCode(0), "");
  GlobalResource::Instance().initialize();
  const auto wal = FileHelper::MakeWalPath(path_, 0, 0);
  const auto size = std::filesystem::file_size(wal);
  ASSERT_GT(size, 32u << 20);
  {
    Pressure pressure(2u << 20);
    ASSERT_TRUE(pressure.active());
    auto failed = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(std::filesystem::file_size(wal), size);
  }
  {
    Pressure pressure(32u << 20);
    ASSERT_TRUE(pressure.active());
    ASSERT_NO_FATAL_FAILURE(open_for_replay());
    EXPECT_EQ(std::filesystem::file_size(wal), size);
  }
  ASSERT_NO_FATAL_FAILURE(verify_rows(kRows));
  ASSERT_NO_FATAL_FAILURE(insert_rows({write_row(kRows)}));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_rows(kRows + 1));
}

TEST_P(ParquetReadBudgetTest,
       WritingSegmentQuantizedCrashRecoveryAtBlockIdBoundary) {
  const std::string dir = path_ + "_crash_quant";
  FileHelper::RemoveDirectory(dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

  auto make_schema = []() {
    CollectionSchema schema("crash_quant");
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100,
                                          QuantizeType::FP16)));
    return schema;
  };
  auto make_doc = [](const std::string &pk, int32_t value) {
    Doc doc;
    doc.set_pk(pk);
    doc.set<int32_t>("value", value);
    doc.set<std::vector<float>>("vec",
                                {static_cast<float>(value), 1.0f, 2.0f, 3.0f});
    return doc;
  };

  constexpr uint32_t kMarkerId = std::numeric_limits<uint32_t>::max() - 3;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        FileHelper::RemoveDirectory(dir);
        auto created = Collection::CreateAndOpen(
            dir, make_schema(), CollectionOptions{false, false});
        if (!created.has_value()) std::_Exit(11);
        std::vector<Doc> seed{make_doc("pk_0", 10)};
        auto ins0 = created.value()->insert(seed);
        if (!ins0.has_value() || ins0->size() != 1 || !(*ins0)[0].ok()) {
          std::_Exit(12);
        }
        if (!created.value()->flush().ok()) std::_Exit(13);
        if (!created.value()->close().ok()) std::_Exit(14);
        const std::string marker =
            dir + "/0/scalar.index." + std::to_string(kMarkerId) + ".rocksdb";
        if (!FileHelper::CreateDirectory(marker)) std::_Exit(15);
        auto reopened = Collection::Open(dir, CollectionOptions{false, false});
        if (!reopened.has_value()) std::_Exit(16);
        std::vector<Doc> pending{make_doc("pk_1", 20)};
        auto ins1 = reopened.value()->insert(pending);
        if (!ins1.has_value() || ins1->size() != 1 || !(*ins1)[0].ok()) {
          std::_Exit(17);
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  // Recovery must ignore unrelated names even when it has to reclaim real
  // uncommitted vector files to make room for WAL replay.
  const auto unrelated = dir + "/0/other.qindex.4294967295.proxima";
  ASSERT_TRUE(std::ofstream(unrelated) << "keep");
  auto ro_before = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_FALSE(ro_before.has_value());
  EXPECT_EQ(ro_before.error().code(), StatusCode::FAILED_PRECONDITION)
      << ro_before.error().message();

  auto verify_both = [](const Collection::Ptr &col) {
    auto fetched = col->fetch({"pk_0", "pk_1"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched->size(), 2u);
    for (const auto &[pk, val] : std::vector<std::pair<std::string, int32_t>>{
             {"pk_0", 10}, {"pk_1", 20}}) {
      auto it = fetched->find(pk);
      ASSERT_NE(it, fetched->end());
      ASSERT_NE(it->second, nullptr);
      EXPECT_EQ(it->second->get<int32_t>("value"), val);
      auto vec = it->second->get<std::vector<float>>("vec");
      ASSERT_TRUE(vec.has_value());
      ASSERT_EQ(vec->size(), 4u);
      EXPECT_FLOAT_EQ((*vec)[0], static_cast<float>(val));
    }
  };

  {
    auto recovered = Collection::Open(dir, CollectionOptions{false, false});
    ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
    auto col = recovered.value();
    ASSERT_NO_FATAL_FAILURE(verify_both(col));
    ASSERT_TRUE(col->flush().ok());

    std::vector<Doc> extra{make_doc("pk_2", 30)};
    auto ins2 = col->insert(extra);
    ASSERT_TRUE(ins2.has_value()) << ins2.error().message();
    EXPECT_EQ((*ins2)[0].code(), StatusCode::INTERNAL_ERROR)
        << (*ins2)[0].message();
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->close().ok());
  }
  auto ro = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_TRUE(ro.has_value()) << ro.error().message();
  ASSERT_NO_FATAL_FAILURE(verify_both(ro.value()));
  ASSERT_TRUE(ro.value()->close().ok());
  EXPECT_TRUE(FileHelper::FileExists(unrelated));
}

#endif

INSTANTIATE_TEST_SUITE_P(Buffered, ParquetReadBudgetTest,
                         testing::Values(false));

INSTANTIATE_TEST_SUITE_P(PersistedStores, ForwardFilterCollectionTest,
                         testing::Bool());
}  // namespace zvec::test
