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
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <numeric>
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
#include "db/common/read_doc_budget.h"
#include "db/common/unpublished_artifact_guard.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/mmap_forward_store.h"
#include "db/index/storage/parquet_memory_pool.h"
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
  std::atomic<int> locked{0}, views{0}, row_interpreter{0}, arrow{0};
  std::mutex mutex;
  std::condition_variable cv;
  bool entered{false}, block{false};
};
}  // namespace

class ForwardFilterCollectionTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    GlobalConfig::ConfigData config;
    config.memory_limit_bytes = MIN_MEMORY_LIMIT_BYTES;
    config.query_thread_count = 4;
    config.invert_to_forward_scan_ratio = 0;
    ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());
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
  void create(int segment_size = 1000) {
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

  void create_wide_iterator_rows() {
    CollectionSchema schema("iterator_warm");
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    std::vector<Doc> docs(32);
    for (int i = 0; i < 32; ++i) {
      docs[i].set_pk("k" + std::to_string(i));
      docs[i].set<std::string>("payload", std::string(64u << 10, 'a' + i % 4));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
  }

  struct VectorReadCase {
    const char *name;
    bool sparse;
    std::shared_ptr<VectorIndexParams> index;
  };
  static std::vector<VectorReadCase> vector_read_cases() {
    return {{"HNSW", false,
             std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100)},
            {"VAMANA", false,
             std::make_shared<VamanaIndexParams>(MetricType::L2, 8, 32)},
            {"HNSW_SPARSE", true,
             std::make_shared<HnswIndexParams>(MetricType::IP, 8, 100)},
            {"FLAT_SPARSE", true,
             std::make_shared<FlatIndexParams>(MetricType::IP)}};
  }

  static constexpr size_t kDenseDim = 16384;
  using SparseVector = std::pair<std::vector<uint32_t>, std::vector<float>>;

  static SparseVector sparse_vector(int row) {
    std::vector<uint32_t> indices(8192);
    std::iota(indices.begin(), indices.end(), 1u);
    return {std::move(indices), std::vector<float>(8192, row + 1)};
  }

  static void check_vector(const Doc::Ptr &doc, bool sparse, int row) {
    ASSERT_TRUE(doc);
    EXPECT_EQ(doc->pk(), "k" + std::to_string(row));
    if (sparse) {
      EXPECT_EQ(doc->get_ref<SparseVector>("vec"), sparse_vector(row));
    } else {
      EXPECT_EQ(doc->get_ref<std::vector<float>>("vec"),
                std::vector<float>(kDenseDim, row));
    }
  }

  void create_buffered_vector_rows(const VectorReadCase &param) {
    collection_.reset();
    FileHelper::RemoveDirectory(path_);
    CollectionSchema schema("vector_read_budget");
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec",
        param.sparse ? DataType::SPARSE_VECTOR_FP32 : DataType::VECTOR_FP32,
        param.sparse ? 0 : kDenseDim, false, param.index));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    std::vector<Doc> docs(32);
    for (int i = 0; i < 32; ++i) {
      docs[i].set_pk("k" + std::to_string(i));
      docs[i].set<std::string>("payload", std::string(16u << 10, 'a'));
      if (param.sparse) {
        docs[i].set<SparseVector>("vec", sparse_vector(i));
      } else {
        docs[i].set<std::vector<float>>("vec",
                                        std::vector<float>(kDenseDim, i));
      }
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->optimize().ok());
    ASSERT_NO_FATAL_FAILURE(reopen());
  }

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

TEST_P(ParquetReadBudgetTest, ScalarQueryDoesNotChargeIteratorRowIds) {
  CollectionSchema schema("scalar_query");
  schema.add_field(
      std::make_shared<FieldSchema>("value", DataType::INT32, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(1024);
  for (int i = 0; i < 1024; ++i) {
    docs[i].set_pk("k" + std::to_string(i));
    docs[i].set<int32_t>("value", i);
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));

  // Filtering the unflushed batch needs 8 KiB of row IDs before selection.
  SearchQuery q;
  q.filter_ = "value = 17";
  q.include_vector_ = false;
  q.output_fields_ = std::vector<std::string>{"value"};
  Pressure pressure(4u << 10);
  ASSERT_TRUE(pressure.active());
  auto result = collection_->query(q);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), 1u);
  EXPECT_EQ(result->front()->pk(), "k17");
  EXPECT_EQ(result->front()->get<int32_t>("value"), 17);
}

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

TEST_P(ParquetReadBudgetTest, PointFetchPreservesVectorReadOom) {
  for (const auto &param : vector_read_cases()) {
    SCOPED_TRACE(param.name);
    ASSERT_NO_FATAL_FAILURE(create_buffered_vector_rows(param));
    // Keep the scalar cache pinned. The payload fits but the vector
    // cannot be read, and a failed read must not turn k0 into a missing key.
    IteratorOptions options;
    options.include_vector_ = false;
    auto warm = collection_->create_iterator(options);
    ASSERT_TRUE(warm);
    auto first = (*warm)->next();
    ASSERT_TRUE(first && *first);
    {
      Pressure pressure(32u << 10);
      ASSERT_TRUE(pressure.active());
      auto result = collection_->fetch({"k0"});
      EXPECT_FALSE(result) << (result->at("k0") ? "returned k0" : "missing k0");
      if (!result)
        EXPECT_EQ(result.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    }
    auto retried = collection_->fetch({"k0"});
    ASSERT_TRUE(retried) << retried.error().message();
    check_vector(retried->at("k0"), param.sparse, 0);
  }
}

TEST_P(ParquetReadBudgetTest, IteratorStreamsAfterVectorReadOom) {
  for (const auto &param : vector_read_cases()) {
    SCOPED_TRACE(param.name);
    ASSERT_NO_FATAL_FAILURE(create_buffered_vector_rows(param));
    auto &pool = ailego::MemoryLimitPool::get_instance();
    auto resume_eviction =
        ailego::MemoryLimitPoolTestPeer::pause_background_eviction(pool);
    for (int i = 0; i < 4; ++i) {
      ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
    }
    {
      IteratorOptions options;
      options.include_vector_ = false;
      auto warm = collection_->create_iterator(options);
      ASSERT_TRUE(warm);
      auto first = (*warm)->next();
      ASSERT_TRUE(first && *first);
    }
    auto iterator = collection_->create_iterator();
    ASSERT_TRUE(iterator);
    {
      // Replaying without the warm scalar column frees room for the vector.
      Pressure pressure(32u << 10, /*evict=*/false);
      ASSERT_TRUE(pressure.active());
      auto row = (*iterator)->next();
      EXPECT_TRUE(row) << row.error().message();
      if (row) check_vector(*row, param.sparse, 0);
    }
    auto row = (*iterator)->next();
    EXPECT_TRUE(row) << row.error().message();
    if (row) check_vector(*row, param.sparse, 1);
  }
}

TEST_P(ParquetReadBudgetTest, IteratorPreservesMemoryError) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  ASSERT_TRUE(collection_->flush().ok());
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator.has_value()) << iterator.error().message();
  {
    Pressure pressure(1024);
    ASSERT_TRUE(pressure.active());
    for (int i = 0; i < 2; ++i) {
      auto row = (*iterator)->next();
      ASSERT_FALSE(row.has_value());
      EXPECT_EQ(row.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << row.error().message();
    }
  }
  auto retried = (*iterator)->next();
  ASSERT_TRUE(retried) << retried.error().message();
  ASSERT_TRUE(*retried);
  EXPECT_EQ((*retried)->pk(), "first");
  auto end = (*iterator)->next();
  ASSERT_TRUE(end);
  EXPECT_EQ(*end, nullptr);
}

TEST_P(ForwardFilterCollectionTest, IteratorBudgetSurvivesCloseWithVectors) {
  ASSERT_NO_FATAL_FAILURE(create(2000));
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator) << iterator.error().message();
  auto first = (*iterator)->next();
  ASSERT_TRUE(first) << first.error().message();
  ASSERT_TRUE(*first);
  (*iterator)->close();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto held = pool.external_used();
  auto vec = (*first)->get<std::vector<float>>("vec");
  ASSERT_TRUE(vec);
  EXPECT_EQ((*first)->pk(), "pk_0");
  EXPECT_EQ(*vec, (std::vector<float>{0, 1, 2, 3}));
  first->reset();
  if (GetParam()) {
    EXPECT_EQ(held, pool.external_used());
  } else {
    EXPECT_LT(pool.external_used(), held);
  }
}

TEST_P(ParquetReadBudgetTest, IteratorResumesAfterFilteredBatch) {
  CollectionSchema schema("iterator_retry");
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  for (int block = 0; block < 2; ++block) {
    std::vector<Doc> docs(3);
    for (int i = 0; i < 3; ++i) {
      docs[i].set_pk("k" + std::to_string(block * 3 + i));
      docs[i].set<std::string>("payload", std::string(16u << 10, 'a' + i));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
  }
  auto removed = collection_->delete_({"k1", "k3"});
  ASSERT_TRUE(removed);
  for (const auto &status : *removed) ASSERT_TRUE(status.ok());
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator) << iterator.error().message();
  auto check = [&](const std::string &pk) {
    auto value = (*iterator)->next();
    ASSERT_TRUE(value) << value.error().message();
    ASSERT_TRUE(*value);
    EXPECT_EQ((*value)->pk(), pk);
  };
  ASSERT_NO_FATAL_FAILURE(check("k0"));
  ASSERT_NO_FATAL_FAILURE(check("k2"));
  {
    Pressure pressure(512);
    ASSERT_TRUE(pressure.active());
    auto refused = (*iterator)->next();
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  // Restart from the original deletion snapshot and skip the two live rows
  // already emitted, even if the live collection changes before the retry.
  auto later = collection_->delete_({"k4"});
  ASSERT_TRUE(later && later->front().ok());
  ASSERT_NO_FATAL_FAILURE(check("k4"));
  ASSERT_NO_FATAL_FAILURE(check("k5"));
  auto end = (*iterator)->next();
  ASSERT_TRUE(end);
  EXPECT_EQ(*end, nullptr);
}

TEST_P(ParquetReadBudgetTest, IteratorShrinksWindowAndTransfersRows) {
  CollectionSchema schema("iterator_window");
  schema.add_field(
      std::make_shared<FieldSchema>("value", DataType::INT32, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(1024);
  for (int i = 0; i < 1024; ++i) {
    docs[i].set_pk("k" + std::to_string(i));
    docs[i].set<int32_t>("value", i);
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator) << iterator.error().message();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  Doc::Ptr retained;
  {
    // The source fits, but materializing all 1024 documents together cannot.
    Pressure pressure(144u << 10);
    ASSERT_TRUE(pressure.active());
    const auto timeouts = pool.stats().capacity_wait_timeouts;
    for (int i = 0; i < 1024; ++i) {
      auto row = (*iterator)->next();
      ASSERT_TRUE(row) << i << ": " << row.error().message();
      ASSERT_TRUE(*row);
      EXPECT_EQ((*row)->get<int32_t>("value"), i);
      if (i == 0) {
        retained = std::move(*row);
      } else if (i == 1) {
        const auto held = pool.external_used();
        row->reset();
        EXPECT_LT(pool.external_used(), held);
      }
    }
    auto end = (*iterator)->next();
    ASSERT_TRUE(end);
    EXPECT_EQ(*end, nullptr);
    EXPECT_EQ(pool.stats().capacity_wait_timeouts, timeouts);
  }
  (*iterator)->close();
  EXPECT_EQ(retained->pk(), "k0");
  const auto held = pool.external_used();
  retained.reset();
  EXPECT_LT(pool.external_used(), held);
}

TEST_P(ParquetReadBudgetTest, IteratorStreamsWhenWarmColumnBlocksOneRow) {
  ASSERT_NO_FATAL_FAILURE(create_wide_iterator_rows());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto resume_eviction =
      ailego::MemoryLimitPoolTestPeer::pause_background_eviction(pool);
  IteratorOptions options;
  options.include_vector_ = false;
  // At 16 KiB even the first row needs a retry. At 96 KiB keep the first
  // result alive to force a retry partway through the same input batch.
  for (size_t kib : {16u, 96u}) {
    SCOPED_TRACE(kib);
    {
      auto warm = collection_->create_iterator(options);
      ASSERT_TRUE(warm);
      auto first = (*warm)->next();
      ASSERT_TRUE(first && *first);
    }
    auto iterator = collection_->create_iterator(options);
    ASSERT_TRUE(iterator);
    Pressure pressure(kib << 10, /*evict=*/false);
    ASSERT_TRUE(pressure.active());
    const auto timeouts = pool.stats().capacity_wait_timeouts;
    Doc::Ptr retained;
    for (int i = 0; i < 32; ++i) {
      auto row = (*iterator)->next();
      ASSERT_TRUE(row) << i << ": " << row.error().message();
      ASSERT_TRUE(*row);
      EXPECT_EQ((*row)->pk(), "k" + std::to_string(i));
      EXPECT_EQ((*row)->get_ref<std::string>("payload"),
                std::string(64u << 10, 'a' + i % 4));
      if (i == 0) retained = std::move(*row);
    }
    auto end = (*iterator)->next();
    ASSERT_TRUE(end && !*end);
    EXPECT_EQ(pool.stats().capacity_wait_timeouts, timeouts);
  }
}

TEST_P(ParquetReadBudgetTest,
       IteratorStreamsWhenFilteringWarmBatchExceedsBudget) {
  ASSERT_NO_FATAL_FAILURE(create_wide_iterator_rows());
  auto removed = collection_->delete_({"k1"});
  ASSERT_TRUE(removed) << removed.error().message();
  ASSERT_EQ(removed->size(), 1u);
  ASSERT_TRUE(removed->front().ok()) << removed->front().message();
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto resume_eviction =
      ailego::MemoryLimitPoolTestPeer::pause_background_eviction(pool);
  {
    auto warm = collection_->create_iterator();
    ASSERT_TRUE(warm);
    auto first = (*warm)->next();
    ASSERT_TRUE(first && *first);
  }
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator);
  // Filtering must copy the 31 live values while the source is still pinned.
  // The first next() must retry without requiring the caller to free memory.
  Pressure pressure(16u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  const auto timeouts = pool.stats().capacity_wait_timeouts;
  for (int i = 0; i < 32; ++i) {
    if (i == 1) continue;
    auto row = (*iterator)->next();
    ASSERT_TRUE(row) << i << ": " << row.error().message();
    ASSERT_TRUE(*row);
    EXPECT_EQ((*row)->pk(), "k" + std::to_string(i));
    EXPECT_EQ((*row)->get_ref<std::string>("payload"),
              std::string(64u << 10, 'a' + i % 4));
  }
  auto end = (*iterator)->next();
  ASSERT_TRUE(end && !*end);
  EXPECT_EQ(pool.stats().capacity_wait_timeouts, timeouts);
}

TEST_P(ParquetReadBudgetTest, IteratorSnapshotRefusalLeavesNoActiveSlot) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  {
    Pressure pressure(1);
    ASSERT_TRUE(pressure.active());
    auto refused = collection_->create_iterator();
    ASSERT_FALSE(refused);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, refused.error().code());
  }
  auto iterator = collection_->create_iterator();
  ASSERT_TRUE(iterator) << iterator.error().message();
  (*iterator)->close();
  ASSERT_TRUE(collection_->close().ok());
}


TEST_P(ForwardFilterCollectionTest, FetchBudgetFollowsIndividualResults) {
  CollectionSchema schema("fetch_budget");
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  auto opened = Collection::CreateAndOpen(path_, schema,
                                          CollectionOptions{false, GetParam()});
  ASSERT_TRUE(opened) << opened.error().message();
  collection_ = std::move(*opened);
  constexpr size_t bytes = 64u << 10;
  std::vector<Doc> docs(2);
  for (int i = 0; i < 2; ++i) {
    docs[i].set_pk("k" + std::to_string(i));
    docs[i].set<std::string>("payload", std::string(bytes, 'a' + i));
  }
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) ASSERT_TRUE(status.ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  for (bool persisted : {false, true}) {
    if (persisted) {
      ASSERT_TRUE(collection_->flush().ok());
      ASSERT_NO_FATAL_FAILURE(reopen());
    }
    for (bool point : {false, true}) {
      auto result =
          collection_->fetch({"k1", "absent", "k0", "k0"}, std::nullopt, point);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), 3u);
      ASSERT_EQ(result->at("absent"), nullptr);
      ASSERT_TRUE(result->at("k0") && result->at("k1"));
      auto retained = result->at("k0");
      const auto both = pool.external_used();
      result->clear();
      const auto single = pool.external_used();
      EXPECT_EQ(retained->get<std::string>("payload"), std::string(bytes, 'a'));
      retained.reset();
      if (GetParam()) {
        EXPECT_EQ(both, single);
        EXPECT_EQ(single, pool.external_used());
      } else {
        EXPECT_GE(both, single + bytes);
        EXPECT_GE(single, pool.external_used() + bytes);
      }
    }
  }
}

TEST_P(ParquetReadBudgetTest, FetchRefusalReleasesRoutingAndAllowsRetry) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  std::vector<std::string> keys(1024, "missing");
  keys.push_back("first");
  auto &pool = ailego::MemoryLimitPool::get_instance();
  {
    Pressure pressure(8u << 10);
    ASSERT_TRUE(pressure.active());
    const auto before = pool.external_used();
    auto refused = collection_->fetch(keys, std::nullopt, false);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(before, pool.external_used());
  }
  auto retried = collection_->fetch(keys, std::nullopt, false);
  ASSERT_TRUE(retried) << retried.error().message();
  ASSERT_EQ(retried->size(), 2u);
  EXPECT_EQ(retried->at("missing"), nullptr);
  ASSERT_TRUE(retried->at("first"));
  EXPECT_EQ(retried->at("first")->get<int32_t>("value"), 42);
}

TEST_P(ParquetReadBudgetTest, CachedWidePointFetchRetriesWithoutWaiting) {
  CollectionSchema schema("cached_point");
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(256);
  for (int i = 0; i < 256; ++i) {
    docs[i].set_pk("k" + std::to_string(i));
    docs[i].set<std::string>("payload", std::string(64u << 10, 'a' + i % 4));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto resume_eviction =
      ailego::MemoryLimitPoolTestPeer::pause_background_eviction(pool);
  ASSERT_TRUE(collection_->fetch({"k0"}).has_value());
  // Copying the value needs more than the available space until the full
  // column is unpinned and can be reclaimed by the streaming retry.
  Pressure pressure(16u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  const auto timeouts = pool.stats().capacity_wait_timeouts;
  for (int i = 0; i < 2; ++i) {
    auto result = collection_->fetch({"k0"});
    ASSERT_TRUE(result) << result.error().message();
    ASSERT_NE(result->at("k0"), nullptr);
    EXPECT_EQ(result->at("k0")->get_ref<std::string>("payload"),
              std::string(64u << 10, 'a'));
  }
  EXPECT_EQ(pool.stats().capacity_wait_timeouts, timeouts);
}

TEST_P(ParquetReadBudgetTest, InlinePointFetchChargesBeforeCopyingEachField) {
  CollectionSchema schema("inline_point");
  std::vector<Doc> docs(1);
  docs[0].set_pk("k0");
  for (const auto *name : {"first", "second"}) {
    schema.add_field(
        std::make_shared<FieldSchema>(name, DataType::STRING, false));
    docs[0].set<std::string>(name, std::string(4096, 'x'));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  std::string file;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path_)) {
    if (entry.path().extension() == ".parquet") file = entry.path().string();
  }
  ASSERT_FALSE(file.empty());
  BufferPoolForwardStore store(file);
  ASSERT_TRUE(store.open().ok());
  // Pin the source columns so only one 4096-byte copy fits.
  const std::vector<std::string> columns{USER_ID, "first", "second"};
  auto reader = store.scan(columns);
  ASSERT_TRUE(reader);
  std::shared_ptr<arrow::RecordBatch> batch;
  ASSERT_TRUE(reader->ReadNext(&batch).ok());
  ASSERT_TRUE(batch);

  auto &pool = ailego::MemoryLimitPool::get_instance();
  Pressure pressure(6u << 10);
  ASSERT_TRUE(pressure.active());
  const auto before = pool.external_used();
  {
    // A refusal at retain() would come too late to prevent the second copy.
    detail::ReadDocBudget budget(true, /*wait_for_reclaim=*/false);
    Doc doc;
    EXPECT_THROW(
        (void)store.fetch_doc_fields_result(columns, batch->schema()->fields(),
                                            0, std::nullopt, &doc, &budget),
        std::bad_alloc);
    EXPECT_TRUE(doc.has("first"));
    EXPECT_FALSE(doc.has("second"));
  }
  EXPECT_EQ(pool.external_used(), before);
  auto refused = collection_->fetch({"k0"});
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(pool.external_used(), before);
}

TEST_P(ParquetReadBudgetTest, StringListSlotsAreAdmittedBeforeConversion) {
  constexpr int kCount = 65536;
  auto values = std::make_shared<arrow::StringBuilder>();
  arrow::ListBuilder lists(arrow::default_memory_pool(), values);
  ASSERT_TRUE(lists.Append().ok());
  ASSERT_TRUE(values->Append("a").ok());
  ASSERT_TRUE(lists.Append().ok());
  for (int i = 0; i < kCount; ++i) ASSERT_TRUE(values->Append("x").ok());
  std::shared_ptr<arrow::Array> array;
  ASSERT_TRUE(lists.Finish(&array).ok());
  const auto small = array->Slice(0, 1);
  const auto large = array->Slice(1, 1);
  auto binary = large->View(arrow::list(arrow::binary()));
  ASSERT_TRUE(binary.ok()) << binary.status().ToString();
  auto batch = arrow::RecordBatch::Make(
      arrow::schema({arrow::field("bin", (*binary)->type())}), 1, {*binary});
  auto chunks =
      std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{small, large});
  auto table = arrow::Table::Make(
      arrow::schema({arrow::field("items", array->type())}), {chunks});
  auto elements = static_cast<const arrow::ListArray &>(*array).value_slice(1);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  {
    Pressure pressure(512u << 10);
    ASSERT_TRUE(pressure.active());
    detail::ReadDocBudget budget(true, /*wait_for_reclaim=*/false);
    budget.reserve_rows(1, 1);
    budget.reserve_payload(*small);
    const auto held = pool.external_used();
    // Arrow offsets and data fit, but the string objects alone do not.
    EXPECT_THROW(budget.reserve_payload(*large), std::bad_alloc);
    EXPECT_THROW(budget.reserve_payload(*batch), std::bad_alloc);
    EXPECT_THROW(budget.reserve_payload(*table), std::bad_alloc);
    EXPECT_THROW(budget.reserve_list_values(*elements), std::bad_alloc);
    EXPECT_EQ(pool.external_used(), held);
    // The same array as a top-level scalar column has no extra string slots.
    auto scalars = arrow::RecordBatch::Make(
        arrow::schema({arrow::field("s", elements->type())}), kCount,
        {elements});
    EXPECT_NO_THROW(budget.reserve_payload(*scalars));
  }

  CollectionSchema schema("string_list_slots");
  schema.add_field(
      std::make_shared<FieldSchema>("items", DataType::ARRAY_STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  Doc doc;
  doc.set_pk("one");
  doc.set("items", std::vector<std::string>(kCount, "x"));
  ASSERT_NO_FATAL_FAILURE(insert_rows({doc}));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto resume_eviction =
      ailego::MemoryLimitPoolTestPeer::pause_background_eviction(pool);
  ASSERT_TRUE(collection_->fetch({"one"}).has_value());
  Pressure pressure(512u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  const auto timeouts = pool.stats().capacity_wait_timeouts;
  auto refused = collection_->fetch({"one"});
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(pool.stats().capacity_wait_timeouts, timeouts);
}

TEST_P(ParquetReadBudgetTest, DuplicatePointKeysShareOneDocumentBudget) {
  CollectionSchema schema("duplicate_point");
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  Doc doc;
  doc.set_pk("k0");
  doc.set<std::string>("payload", std::string(64u << 10, 'a'));
  ASSERT_NO_FATAL_FAILURE(insert_rows({doc}));

  Pressure pressure(92u << 10);
  ASSERT_TRUE(pressure.active());
  auto result = collection_->fetch({"k0", "k0"}, std::nullopt, true);
  ASSERT_TRUE(result) << result.error().message();
  ASSERT_EQ(result->size(), 1u);
  ASSERT_NE(result->at("k0"), nullptr);
  EXPECT_EQ(result->at("k0")->get_ref<std::string>("payload"),
            doc.get_ref<std::string>("payload"));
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
  // The wide projection needs room for the two retained 16 KiB strings
  // but cannot afford another full copy in Arrow staging.
  ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(1);
  for (const auto &fields :
       std::vector<std::vector<std::string>>{{"id"}, {"id", "payload"}}) {
    Pressure pressure((fields.size() == 1 ? 4u : 40u) << 10, /*evict=*/false);
    ASSERT_TRUE(pressure.active());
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
  constexpr int kColumns = 12;
  constexpr size_t kWideFieldBytes = 32u << 10;
  CollectionSchema schema("wide_row");
  for (int c = 0; c < kColumns; ++c)
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(c),
                                                   DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  // End on a full batch after the reader doubles back up to 64 rows.
  // A trailing single row would need a fresh decode with all prior Docs held.
  std::vector<Doc> docs(128);
  std::vector<std::string> pks;
  for (size_t r = 0; r < docs.size(); ++r) {
    pks.push_back("p" + std::to_string(r));
    docs[r].set_pk(pks.back());
    for (int c = 0; c < kColumns; ++c) {
      auto value = r == 0 ? std::string(kWideFieldBytes, 'a' + c)
                          : std::to_string(r) + "_" + std::to_string(c);
      docs[r].set<std::string>("s" + std::to_string(c), std::move(value));
    }
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  // The 384 KiB first row fits, but retaining all 128 Docs does not.
  {
    Pressure pressure(576u << 10);
    ASSERT_TRUE(pressure.active());
    auto refused = collection_->fetch(pks, std::nullopt, false);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  // Leave room for platform-dependent Doc overhead. Two copies of the wide
  // row alone fill this budget, forcing a direct read before batching resumes.
  Pressure pressure(2 * kColumns * kWideFieldBytes);
  ASSERT_TRUE(pressure.active());
  auto *pool = detail::parquet_memory_pool();
  const auto start = pool->total_bytes_allocated();
  auto result = collection_->fetch(pks, std::nullopt, false);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), pks.size());
  ASSERT_NE(result->at("p0"), nullptr);
  ASSERT_NE(result->at("p127"), nullptr);
  EXPECT_EQ(result->at("p0")->get<std::string>("s0"),
            std::string(kWideFieldBytes, 'a'));
  EXPECT_EQ(result->at("p127")->get<std::string>("s11"), "127_11");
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

#if GTEST_HAS_DEATH_TEST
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
