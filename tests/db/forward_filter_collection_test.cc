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
#include <future>
#include <limits>
#include <mutex>
#include <set>
#include <thread>
#include <ailego/pattern/defer.h>
#include <arrow/memory_pool.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/index/storage/parquet_memory_pool.h"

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
  // Drop the idle footer. The narrow projection can reuse the resolved ID.
  // A wide copy must fall back to direct reads without evicting the payload.
  ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(1);
  Pressure pressure(4u << 10, /*evict=*/false);
  ASSERT_TRUE(pressure.active());
  for (const auto &fields :
       std::vector<std::vector<std::string>>{{"id"}, {"id", "payload"}}) {
    auto batch = collection_->fetch({"p0", "p1"}, fields);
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
  auto result = collection_->fetch(pks);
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

  for (size_t kib : {2048u, 2080u, 2112u, 2144u}) {
    q.filter_ = "id >= 10 AND id < 20";
    ASSERT_NO_FATAL_FAILURE(check_query(kib));
    // This fixture can convert range predicates to forward scans. IN keeps
    // the same rows on the inverted index path through fetch_blocks_result.
    q.filter_ = "id IN (10,11,12,13,14,15,16,17,18,19)";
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
}

#endif

INSTANTIATE_TEST_SUITE_P(Buffered, ParquetReadBudgetTest,
                         testing::Values(false));

INSTANTIATE_TEST_SUITE_P(PersistedStores, ForwardFilterCollectionTest,
                         testing::Bool());
}  // namespace zvec::test
