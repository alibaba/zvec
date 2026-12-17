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
#include <filesystem>
#include <future>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <arrow/array.h>
#include <arrow/memory_pool.h>
#include <arrow/table.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "db/index/storage/wal/wal_file.h"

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
    if (message.find("Batch fetch shared layout validated once") !=
        std::string::npos) {
      ++batch_shared_layout_validations;
      return;
    }
    if (message.find("Fetch shared block layout scan") != std::string::npos) {
      ++fetch_shared_block_scans;
      return;
    }
    if (message.find("Parquet footer budget refused:") != std::string::npos) {
      ++footer_refusals;
      std::function<void()> callback;
      {
        std::lock_guard<std::mutex> lock(mutex);
        callback = on_footer_refusal;
      }
      if (callback) callback();
      return;
    }
    if (message.find("Opened Parquet with") != std::string::npos) {
      const int opens = ++parquet_opens;
      std::function<void(int)> callback;
      {
        std::lock_guard<std::mutex> lock(mutex);
        callback = on_parquet_open;
      }
      if (callback) callback(opens);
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
  std::atomic<int> locked{0}, views{0}, row_interpreter{0}, arrow{0};
  std::atomic<int> parquet_opens{0};
  std::atomic<int> batch_shared_layout_validations{0};
  std::atomic<int> fetch_shared_block_scans{0};
  std::atomic<int> footer_refusals{0};
  std::function<void(int)> on_parquet_open;
  std::function<void()> on_footer_refusal;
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
  void reopen(bool read_only = true) {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    auto opened =
        Collection::Open(path_, CollectionOptions{read_only, GetParam()});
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
    explicit Pressure(size_t headroom) {
      for (int i = 0; i < 4; ++i) {
        ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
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
  // Exhaust remaining budget after `trigger_opens` Parquet opens complete so
  // the next segment's open fails deterministically even with evictable footers.
  class ExhaustBudgetAfterOpens {
   public:
    ExhaustBudgetAfterOpens(std::shared_ptr<ForwardAccessProbe> probe,
                            int trigger_opens)
        : probe_(std::move(probe)) {
      probe_->parquet_opens = 0;
      std::lock_guard<std::mutex> lock(probe_->mutex);
      probe_->on_parquet_open = [this, trigger_opens](int opens) {
        if (opens != trigger_opens) return;
        for (int i = 0; i < 4; ++i) {
          ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
        }
        auto &pool = ailego::MemoryLimitPool::get_instance();
        const size_t avail = pool.available();
        if (avail > 0 && pool.try_charge_external(avail)) {
          charged_.fetch_add(avail, std::memory_order_relaxed);
        }
      };
    }
    ~ExhaustBudgetAfterOpens() {
      {
        std::lock_guard<std::mutex> lock(probe_->mutex);
        probe_->on_parquet_open = nullptr;
      }
      const size_t charged = charged_.exchange(0, std::memory_order_relaxed);
      if (charged > 0) {
        ailego::MemoryLimitPool::get_instance().release_external(charged);
      }
    }

   private:
    std::shared_ptr<ForwardAccessProbe> probe_;
    std::atomic<size_t> charged_{0};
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

  void create_repeated_strings(int batches) {
    CollectionSchema schema("repeated_strings");
    schema.add_field(
        std::make_shared<FieldSchema>("label", DataType::STRING, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    const std::string value(4096, 'x');
    for (int b = 0; b < batches; ++b) {
      std::vector<Doc> docs(512);
      for (int i = 0; i < 512; ++i) {
        docs[i].set_pk("pk_" + std::to_string(i + 512 * b));
        docs[i].set<std::string>("label", value);
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
  }

  // A tight budget may refuse a scan, but must never turn a partial
  // result into EOF. Only the explicitly constrained pass allows OOM.
  template <typename CheckFields>
  void check_merged_scan(int rows, const CheckFields &check_fields,
                         size_t tight_kib = 0) {
    std::unique_ptr<Pressure> pressure;
    if (tight_kib) {
      pressure = std::make_unique<Pressure>(tight_kib << 10);
      ASSERT_TRUE(pressure->active());
    }
    auto iter = collection_->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
    for (int i = 0; i < rows; ++i) {
      auto row = (*iter)->next();
      if (!row && pressure) {
        ASSERT_EQ(row.error().code(), StatusCode::RESOURCE_EXHAUSTED);
        pressure.reset();
        auto again = (*iter)->next();
        ASSERT_FALSE(again.has_value());
        EXPECT_EQ(again.error().code(), StatusCode::RESOURCE_EXHAUSTED);
        return;
      }
      ASSERT_TRUE(row.has_value())
          << "after " << i << " rows, " << row.error().message();
      ASSERT_NE(*row, nullptr);
      ASSERT_EQ((*row)->pk(), "pk_" + std::to_string(i));
      ASSERT_NO_FATAL_FAILURE(check_fields(**row, i));
    }
    auto end = (*iter)->next();
    ASSERT_TRUE(end.has_value()) << end.error().message();
    EXPECT_EQ(*end, nullptr);
  }

  // Add each expression as its own Parquet file. Columns copied from id
  // need a larger dictionary than the constant columns.
  void check_mixed_file_scan(int rows, size_t headroom_kib,
                             const std::vector<std::string> &expressions,
                             int cardinality, int width) {
    CollectionSchema schema("scanfiles");
    schema.set_max_doc_count_per_segment(10000);
    schema.add_field(
        std::make_shared<FieldSchema>("label", DataType::STRING, false));
    schema.add_field(
        std::make_shared<FieldSchema>("id", DataType::INT64, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
    const std::string text(width, 'a');
    for (int start = 0; start < rows; start += 512) {
      std::vector<Doc> docs(std::min(512, rows - start));
      for (size_t k = 0; k < docs.size(); ++k) {
        const int i = start + static_cast<int>(k);
        docs[k].set_pk("pk_" + std::to_string(i));
        docs[k].set<std::string>("label", text);
        docs[k].set<int64_t>("id", i % cardinality);
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    std::vector<std::string> names;
    for (const auto &expr : expressions) {
      names.push_back("copy" + std::to_string(names.size()));
      auto field =
          std::make_shared<FieldSchema>(names.back(), DataType::INT64, false);
      auto status = collection_->add_column(field, expr);
      ASSERT_TRUE(status.ok()) << status.message();
    }
    ASSERT_NO_FATAL_FAILURE(reopen());
    auto check = [&](const Doc &doc, int i) {
      ASSERT_EQ(doc.get<std::string>("label"), text);
      ASSERT_EQ(doc.get<int64_t>("id"), i % cardinality);
      for (size_t j = 0; j < names.size(); ++j) {
        ASSERT_EQ(doc.get<int64_t>(names[j]),
                  expressions[j] == "id" ? i % cardinality : 1);
      }
    };
    ASSERT_NO_FATAL_FAILURE(check_merged_scan(rows, check, headroom_kib));
    check_merged_scan(rows, check);
  }

  void create_large_labels(int batches) {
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
    for (int b = 0; b < batches; ++b) {
      std::vector<Doc> docs(96);
      for (int i = 0; i < 96; ++i) {
        const int id = 96 * b + i;
        docs[i].set_pk("pk_" + std::to_string(id));
        docs[i].set<int32_t>("value", id);
        docs[i].set<std::string>("text", "common document");
        const char prefix = id >= 56 && id <= 65 ? 'z' : 'b';
        docs[i].set<std::string>(
            "label", std::string(4096, prefix) + std::to_string(id));
        docs[i].set<std::vector<float>>("vec",
                                        {static_cast<float>(id), 1, 2, 3});
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(reopen());
  }

  void check_projection_budget() {
    auto vector = query("");
    auto fts = vector;
    fts.target_.field_name_ = "text";
    fts.target_.clause_ = FtsClause{"common", ""};
    fts.target_.query_params_.reset();
    SearchQuery invert;
    invert.topk_ = 8;
    invert.filter_ = "value = 60";
    for (auto request : {vector, fts, invert}) {
      SCOPED_TRACE(request.target_.field_name_);
      request.output_fields_ = std::vector<std::string>{"label"};
      auto expected = keys(collection_->query(request));
      ASSERT_EQ(expected.size(), request.filter_.empty() ? 8u : 1u);
      {
        // The same winners fit until their large output column is requested.
        Pressure pressure(128u << 10);
        ASSERT_TRUE(pressure.active());
        auto small = request;
        small.output_fields_ = std::vector<std::string>{};
        EXPECT_EQ(keys(collection_->query(small)), expected);
        auto result = collection_->query(request);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), StatusCode::RESOURCE_EXHAUSTED)
            << result.error().message();
      }
      EXPECT_EQ(keys(collection_->query(request)), expected);
    }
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

TEST_P(ParquetReadBudgetTest, RenameLeavesCommittedFileReadable) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  auto s = collection_->add_column(
      std::make_shared<FieldSchema>("extra", DataType::INT32, true), "value");
  ASSERT_TRUE(s.ok()) << s.message();
  const std::string renamed = "renamed_longer_extra_field";
  {
    Pressure pressure(4096);
    ASSERT_TRUE(pressure.active());
    s = collection_->alter_column("extra", renamed);
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"first"});
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_NE(rows->at("first"), nullptr);
  EXPECT_EQ(rows->at("first")->get<int32_t>("extra"), 42);
}

TEST_P(ParquetReadBudgetTest, LaterSegmentRefusalLeavesBothSegmentsUnchanged) {
  ASSERT_NO_FATAL_FAILURE(create_one_row());
  auto field = [](const std::string &name) {
    return std::make_shared<FieldSchema>(name, DataType::INT32, true);
  };
  // Adding a column seals the first segment. Put a separate "extra" block
  // on each segment so a premature rename would remove a committed file.
  ASSERT_TRUE(collection_->add_column(field("seal"), "value").ok());
  Doc second;
  second.set_pk("second");
  second.set<int32_t>("value", 43);
  ASSERT_NO_FATAL_FAILURE(insert_rows({second}));
  auto indexed =
      std::make_shared<FieldSchema>("extra", DataType::INT32, true,
                                    std::make_shared<InvertIndexParams>(false));
  ASSERT_TRUE(collection_->flush().ok());
  {
    // Segment 0 opens its newly written Parquet store cleanly; exhausting the
    // remaining budget right after open #1 causes segment 1 to fail with
    // RESOURCE_EXHAUSTED and roll back both segments.
    ExhaustBudgetAfterOpens exhaust(probe_, 1);
    auto s = collection_->add_column(indexed, "value", {1});
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
    EXPECT_EQ(probe_->parquet_opens.load(), 1);
  }
  auto added = collection_->add_column(indexed, "value", {2});
  ASSERT_TRUE(added.ok()) << added.message();
  {
    ExhaustBudgetAfterOpens exhaust(probe_, 1);
    auto s = collection_->alter_column("extra", "renamed", nullptr, {1});
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
    EXPECT_EQ(probe_->parquet_opens.load(), 1);
  }
  auto check = [&](const std::string &name) {
    auto rows = collection_->fetch({"first", "second"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_NE(rows->at("first"), nullptr);
    ASSERT_NE(rows->at("second"), nullptr);
    EXPECT_EQ(rows->at("first")->get<int32_t>(name), 42);
    EXPECT_EQ(rows->at("second")->get<int32_t>(name), 43);
  };
  ASSERT_NO_FATAL_FAILURE(check("extra"));
  auto s = collection_->alter_column("extra", "renamed", nullptr, {1});
  ASSERT_TRUE(s.ok()) << s.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check("renamed"));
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

TEST_P(ParquetReadBudgetTest, DictionaryEncodedSparseReads) {
  ASSERT_NO_FATAL_FAILURE(create_repeated_strings(4));
  const std::string value(4096, 'x');
  Pressure pressure(5u << 20);
  ASSERT_TRUE(pressure.active());
  for (const auto &ids :
       std::vector<std::vector<std::string>>{{"pk_0"}, {"pk_2047", "pk_0"}}) {
    auto result = collection_->fetch(ids, std::nullopt, false);
    EXPECT_TRUE(result.has_value()) << result.error().message();
    if (!result) continue;
    for (const auto &key : ids) {
      ASSERT_NE(result->at(key), nullptr);
      EXPECT_EQ(result->at(key)->get<std::string>("label"), value);
    }
  }
}

TEST_P(ParquetReadBudgetTest, ScanStreamsWhenFullColumnCannotFit) {
  ASSERT_NO_FATAL_FAILURE(create_repeated_strings(16));
  ASSERT_NO_FATAL_FAILURE(reopen());
  const std::string value(4096, 'x');
  // 56 MiB fits the cached 32 MiB column but not a second copy. At 5 MiB
  // even the first full decode fails despite the small dictionary page.
  for (size_t headroom : {56u << 20, 5u << 20}) {
    SCOPED_TRACE(headroom);
    Pressure pressure(headroom);
    ASSERT_TRUE(pressure.active());
    auto row = collection_->fetch({"pk_0"}, std::nullopt, false);
    ASSERT_TRUE(row.has_value()) << row.error().message();
    ASSERT_EQ(row->at("pk_0")->get<std::string>("label"), value);
    auto reader = collection_->create_iterator();
    ASSERT_TRUE(reader.has_value()) << reader.error().message();
    for (int i = 0; i < 8192; ++i) {
      auto next = (*reader)->next();
      ASSERT_TRUE(next.has_value()) << next.error().message();
      ASSERT_NE(*next, nullptr);
      ASSERT_EQ((*next)->pk(), "pk_" + std::to_string(i));
      ASSERT_EQ((*next)->get<std::string>("label"), value);
    }
    auto end = (*reader)->next();
    ASSERT_TRUE(end.has_value()) << end.error().message();
    EXPECT_EQ(*end, nullptr);
  }
}

TEST_P(ParquetReadBudgetTest, ScanLimitsStreamingPrefetchAcrossFiles) {
  ASSERT_NO_FATAL_FAILURE(create_repeated_strings(16));
  const std::vector<std::pair<std::string, int64_t>> added = {
      {"copy", 1}, {"extra0", 2}, {"extra1", 3}};
  for (const auto &[name, value] : added) {
    auto field = std::make_shared<FieldSchema>(name, DataType::INT64, false);
    auto status = collection_->add_column(field, std::to_string(value));
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  const std::string value(4096, 'x');
  auto check = [&](const Doc &doc, int) {
    ASSERT_EQ(doc.get<std::string>("label"), value);
    for (const auto &[name, expected] : added) {
      ASSERT_EQ(doc.get<int64_t>(name), expected);
    }
  };

  // Measure the 4 files' combined footer charge explicitly so we test both:
  // (1) hot-footer + cold-column at the exact 544-688 KiB decode budgets, and
  // (2) cold-footer + cold-column where footers and decode share the budget.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  const size_t before_footers = pool.external_used();
  {
    // Single-row fetch under 512 KiB warms all 4 footers while keeping full
    // columns cold.
    Pressure warm_pressure(512u << 10);
    ASSERT_TRUE(warm_pressure.active());
    auto row = collection_->fetch({"pk_0"}, std::nullopt, false);
    ASSERT_TRUE(row.has_value()) << row.error().message();
  }
  const size_t footer_bytes = pool.external_used() > before_footers
                                  ? pool.external_used() - before_footers
                                  : 0;
  ASSERT_GT(footer_bytes, 0u);

  // (1) Hot-footer + cold-column sweep across the previously non-monotonic
  // 544-688 KiB range: every budget must complete all 8192 rows cleanly.
  for (size_t kib :
       {544u, 552u, 560u, 568u, 576u, 584u, 632u, 640u, 664u, 688u}) {
    SCOPED_TRACE("hot_footer_kib=" + std::to_string(kib));
    const size_t avail = pool.available();
    const size_t headroom = kib << 10;
    ASSERT_GT(avail, headroom);
    const size_t charge = avail - headroom;
    ASSERT_TRUE(pool.try_charge_external(charge));
    struct Release {
      ailego::MemoryLimitPool &p;
      size_t bytes;
      ~Release() {
        p.release_external(bytes);
      }
    } release{pool, charge};
    ASSERT_NO_FATAL_FAILURE(check_merged_scan(8192, check));
  }

  // (2) Cold-footer + cold-column sweep: Pressure evicts all cached footers,
  // so footer loading and streaming decode share (kib + footer_bytes).
  for (size_t kib : {544u, 552u, 560u, 568u, 576u, 584u, 632u, 640u}) {
    SCOPED_TRACE("cold_footer_kib=" + std::to_string(kib));
    Pressure pressure((kib << 10) + footer_bytes);
    ASSERT_TRUE(pressure.active());
    ASSERT_NO_FATAL_FAILURE(check_merged_scan(8192, check));
  }

  // (3) Genuine insufficient budget still returns explicit RESOURCE_EXHAUSTED.
  {
    Pressure pressure(16u << 10);
    ASSERT_TRUE(pressure.active());
    auto reader = collection_->create_iterator();
    ASSERT_TRUE(reader.has_value()) << reader.error().message();
    auto next = (*reader)->next();
    ASSERT_FALSE(next.has_value());
    EXPECT_EQ(next.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    (*reader)->close();
  }
}

TEST_P(ParquetReadBudgetTest, ScanWideFileWithAddedConstants) {
  check_mixed_file_scan(8192, 800, {"id", "1", "1"}, 8192, 4096);
}

TEST_P(ParquetReadBudgetTest, ScanMultipleDictionaryColumns) {
  check_mixed_file_scan(8192, 640, {"1", "id", "id", "1"}, 1024, 1024);
}

TEST_P(ParquetReadBudgetTest, ScanMixedCachedAndStreamingColumns) {
  check_mixed_file_scan(2048, 296, {"id", "id", "1", "id", "1"}, 2048, 4096);
}

TEST_P(ParquetReadBudgetTest, ScanDictionaryColumnsWithLessHeadroom) {
  check_mixed_file_scan(8192, 622, {"1", "id", "id", "1"}, 1024, 1024);
}

TEST_P(ParquetReadBudgetTest, ScanThreeIdCopiesUnderPressure) {
  check_mixed_file_scan(8192, 932, {"id", "id", "id"}, 8192, 4096);
}

TEST_P(ParquetReadBudgetTest, FailedReadsCannotChangeFilterOrGroup) {
  ASSERT_NO_FATAL_FAILURE(create_large_labels(1));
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

TEST_P(ParquetReadBudgetTest, SingleSegmentProjectionPreservesMemoryError) {
  ASSERT_NO_FATAL_FAILURE(create_large_labels(1));
  ASSERT_NO_FATAL_FAILURE(check_projection_budget());

  // Without projected fields a single dense index fetches only primary keys.
  auto request = query("");
  request.output_fields_ = std::vector<std::string>{};
  Pressure pressure(4096);
  ASSERT_TRUE(pressure.active());
  auto result = collection_->query(request);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << result.error().message();
}

TEST_P(ParquetReadBudgetTest, MultiSegmentProjectionPreservesMemoryError) {
  ASSERT_NO_FATAL_FAILURE(create_large_labels(12));
  ASSERT_NO_FATAL_FAILURE(check_projection_budget());
}

TEST_P(ParquetReadBudgetTest, RecallRefusalDiscardsPartialSegmentResults) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto q = query();
  q.output_fields_ = std::vector<std::string>{};
  GroupByVectorQuery g;
  g.target_ = q.target_;
  g.output_fields_ = q.output_fields_;
  g.group_by_field_name_ = "bucket";
  g.group_count_ = 4;
  g.topk_per_group_ = 2;
  auto groups = collection_->group_by_query(g);
  ASSERT_TRUE(groups.has_value()) << groups.error().message();
  ASSERT_EQ(groups->size(), 4u);
  ASSERT_EQ(keys(collection_->query(q)).size(), 8u);
  ASSERT_GT(probe_->locked.load(), 1);
  Pressure pressure(4096);
  ASSERT_TRUE(pressure.active());
  auto rows = collection_->query(q);
  ASSERT_FALSE(rows.has_value());
  EXPECT_EQ(rows.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << rows.error().message();
  groups = collection_->group_by_query(g);
  ASSERT_FALSE(groups.has_value());
  EXPECT_EQ(groups.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << groups.error().message();
}

TEST_P(ParquetReadBudgetTest, CreateScalarIndexCleanupAndReopenRetry) {
  auto count_matching_dirs_in = [&](const std::string &root,
                                    const std::string &prefix,
                                    const std::string &suffix) {
    size_t total = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(root)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.size() >= prefix.size() + suffix.size() &&
          name.compare(0, prefix.size(), prefix) == 0 &&
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) ==
              0) {
        ++total;
      }
    }
    return total;
  };

  // Single-segment: existing inverted index on "value", add second index on
  // "tag" under memory pressure, then reopen and verify first retry succeeds.
  CollectionSchema schema("scalar_index_cleanup");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("tag", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("label", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));
  std::vector<Doc> docs(512);
  for (int i = 0; i < 512; ++i) {
    docs[i].set_pk("pk_" + std::to_string(i));
    docs[i].set<int32_t>("value", i);
    docs[i].set<int32_t>("tag", i % 16);
    docs[i].set<std::string>("label",
                             std::string(4096, 'a') + std::to_string(i));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  const std::string seg0_dir = FileHelper::MakeSegmentPath(path_, 0);
  const size_t baseline_seg0_dirs =
      count_matching_dirs_in(seg0_dir, "scalar.index.", ".rocksdb");
  ASSERT_EQ(baseline_seg0_dirs, 1u);

  {
    Pressure pressure(1024);
    ASSERT_TRUE(pressure.active());
    auto s = collection_->create_index(
        "tag", std::make_shared<InvertIndexParams>(true));
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  // Segment 0 must not retain any unpublished RocksDB checkpoint directory.
  EXPECT_EQ(count_matching_dirs_in(seg0_dir, "scalar.index.", ".rocksdb"),
            baseline_seg0_dirs);

  // Reopen resets block_id allocation from persisted meta; first retry must
  // succeed without hitting an orphan RocksDB checkpoint directory.
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  auto created = collection_->create_index(
      "tag", std::make_shared<InvertIndexParams>(true));
  ASSERT_TRUE(created.ok()) << created.message();

  SearchQuery old_q;
  old_q.topk_ = 16;
  old_q.filter_ = "value = 42";
  old_q.output_fields_ = std::vector<std::string>{"value", "tag"};
  auto old_res = collection_->query(old_q);
  ASSERT_TRUE(old_res.has_value()) << old_res.error().message();
  ASSERT_EQ(old_res->size(), 1u);
  EXPECT_EQ((*old_res)[0]->pk(), "pk_42");
  EXPECT_EQ((*old_res)[0]->get<int32_t>("tag"), 42 % 16);

  SearchQuery new_q;
  new_q.topk_ = 64;
  new_q.filter_ = "tag = 7";
  new_q.output_fields_ = std::vector<std::string>{"value", "tag"};
  auto new_res = collection_->query(new_q);
  ASSERT_TRUE(new_res.has_value()) << new_res.error().message();
  EXPECT_EQ(new_res->size(), 32u);
}

TEST_P(ParquetReadBudgetTest,
       MultiSegmentScalarIndexLastSegmentFailureCleansUp) {
  auto count_scalar_index_dirs = [&](const std::string &dir) {
    size_t total = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.rfind("scalar.index.", 0) == 0 && name.size() >= 8 &&
          name.compare(name.size() - 8, 8, ".rocksdb") == 0) {
        ++total;
      }
    }
    return total;
  };

  // Segment 0 has small labels that fit in 64 KiB; segment 1 has distinct
  // 4 KiB labels that exhaust the budget during scan.
  CollectionSchema schema("multi_seg_scalar_index_cleanup");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("label", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> seg0(128);
  for (int i = 0; i < 128; ++i) {
    seg0[i].set_pk("s0_" + std::to_string(i));
    seg0[i].set<int32_t>("value", i);
    seg0[i].set<std::string>("label", "short_" + std::to_string(i));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(seg0)));
  // Seal segment 0 via a schema change so segment 1 is a separate persisted
  // segment with large labels.
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal", DataType::INT32, true),
                               "value")
                  .ok());

  std::vector<Doc> seg1(256);
  for (int i = 0; i < 256; ++i) {
    seg1[i].set_pk("s1_" + std::to_string(i));
    seg1[i].set<int32_t>("value", 1000 + i);
    seg1[i].set<std::string>("label",
                             std::string(4096, 'b') + std::to_string(i));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(seg1)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  std::vector<std::string> seg_dirs;
  for (const auto &entry : std::filesystem::directory_iterator(path_)) {
    if (!entry.is_directory()) continue;
    const auto name = entry.path().filename().string();
    if (!name.empty() &&
        std::all_of(name.begin(), name.end(),
                    [](unsigned char c) { return std::isdigit(c) != 0; })) {
      seg_dirs.push_back(entry.path().string());
    }
  }
  ASSERT_EQ(seg_dirs.size(), 2u);
  for (const auto &dir : seg_dirs) {
    ASSERT_EQ(count_scalar_index_dirs(dir), 1u) << dir;
  }

  {
    Pressure pressure(64u << 10);
    ASSERT_TRUE(pressure.active());
    auto s = collection_->create_index(
        "label", std::make_shared<InvertIndexParams>(false));
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  // Both segment 0's completed snapshot and segment 1's failed snapshot must
  // have been cleaned up.
  for (const auto &dir : seg_dirs) {
    EXPECT_EQ(count_scalar_index_dirs(dir), 1u) << dir;
  }

  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  auto s = collection_->create_index(
      "label", std::make_shared<InvertIndexParams>(false));
  ASSERT_TRUE(s.ok()) << s.message();

  SearchQuery q;
  q.topk_ = 8;
  q.filter_ = "label = 'short_10'";
  auto res = collection_->query(q);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res->size(), 1u);
  EXPECT_EQ((*res)[0]->pk(), "s0_10");
}

TEST_P(ParquetReadBudgetTest, FtsIndexAndRepeatedOptimizeExhaustionCleanup) {
  auto count_tmp_dirs = [&]() {
    size_t total = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
        ++total;
      }
    }
    return total;
  };
  auto count_fts_dirs = [&]() {
    size_t total = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path_)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.rfind("fts.", 0) == 0 && name.size() >= 8 &&
          name.compare(name.size() - 8, 8, ".rocksdb") == 0) {
        ++total;
      }
    }
    return total;
  };

  CollectionSchema schema("fts_and_optimize_cleanup");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(
      std::make_shared<FieldSchema>("text", DataType::STRING, false));
  schema.add_field(
      std::make_shared<FieldSchema>("label", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  // Create two persisted segments with 256 docs each so optimize merges both.
  auto insert_batch = [&](int offset) {
    std::vector<Doc> docs(256);
    for (int i = 0; i < 256; ++i) {
      const int id = offset + i;
      docs[i].set_pk("pk_" + std::to_string(id));
      docs[i].set<std::string>("text", "alpha token_" + std::to_string(id));
      docs[i].set<std::string>("label",
                               std::string(4096, 'c') + std::to_string(id));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  };
  ASSERT_NO_FATAL_FAILURE(insert_batch(0));
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal", DataType::INT32, true),
                               "1")
                  .ok());
  ASSERT_NO_FATAL_FAILURE(insert_batch(256));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  {
    Pressure pressure(4096);
    ASSERT_TRUE(pressure.active());
    auto s =
        collection_->create_index("text", std::make_shared<FtsIndexParams>());
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  EXPECT_EQ(count_fts_dirs(), 0u);

  for (int attempt = 0; attempt < 2; ++attempt) {
    SCOPED_TRACE(attempt);
    Pressure pressure(4096);
    ASSERT_TRUE(pressure.active());
    auto s = collection_->optimize();
    ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
    EXPECT_EQ(count_tmp_dirs(), 0u);
  }

  ASSERT_TRUE(collection_
                  ->create_index("text", std::make_shared<FtsIndexParams>())
                  .ok());
  SearchQuery fts;
  fts.topk_ = 8;
  fts.output_fields_ = std::vector<std::string>{"text"};
  fts.target_.field_name_ = "text";
  fts.target_.clause_ = FtsClause{"token_300", ""};
  auto before_opt = collection_->query(fts);
  ASSERT_TRUE(before_opt.has_value()) << before_opt.error().message();
  ASSERT_GE(before_opt->size(), 1u);
  EXPECT_EQ((*before_opt)[0]->pk(), "pk_300");

  ASSERT_TRUE(collection_->optimize().ok());
  EXPECT_EQ(count_tmp_dirs(), 0u);

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto fetched = collection_->fetch({"pk_0", "pk_300", "pk_511"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(fetched->at("pk_0"), nullptr);
  ASSERT_NE(fetched->at("pk_300"), nullptr);
  ASSERT_NE(fetched->at("pk_511"), nullptr);
  EXPECT_EQ(fetched->at("pk_0")->get<std::string>("text"), "alpha token_0");
  EXPECT_EQ(fetched->at("pk_300")->get<std::string>("text"), "alpha token_300");
  EXPECT_EQ(fetched->at("pk_511")->get<std::string>("text"), "alpha token_511");
}

TEST_P(ParquetReadBudgetTest, VersionCommitFailureCleansUpAndRollsBack) {
  auto next_manifest_path = [&]() {
    uint32_t max_id = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (name.rfind("manifest.", 0) == 0) {
        const auto id = static_cast<uint32_t>(std::stoul(name.substr(9)));
        max_id = std::max(max_id, id);
      }
    }
    return FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, max_id + 1);
  };
  auto count_scalar_index_dirs = [&](const std::string &dir) {
    size_t total = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.rfind("scalar.index.", 0) == 0 && name.size() >= 8 &&
          name.compare(name.size() - 8, 8, ".rocksdb") == 0) {
        ++total;
      }
    }
    return total;
  };
  auto list_top_dirs = [&]() {
    std::set<std::string> dirs;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      if (entry.is_directory()) dirs.insert(entry.path().filename().string());
    }
    return dirs;
  };

  CollectionSchema schema("version_commit_rollback");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("tag", DataType::INT32, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  auto insert_batch = [&](int offset) {
    std::vector<Doc> docs(64);
    for (int i = 0; i < 64; ++i) {
      const int id = offset + i;
      docs[i].set_pk("pk_" + std::to_string(id));
      docs[i].set<int32_t>("value", id);
      docs[i].set<int32_t>("tag", id % 8);
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  };
  ASSERT_NO_FATAL_FAILURE(insert_batch(0));
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal0", DataType::INT32, true),
                               "value")
                  .ok());
  ASSERT_NO_FATAL_FAILURE(insert_batch(64));
  // Seal the second segment as well so neither create_index nor optimize
  // switches the writing segment before writing the manifest.
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal1", DataType::INT32, true),
                               "value")
                  .ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  std::vector<std::string> seg_dirs;
  for (const auto &entry : std::filesystem::directory_iterator(path_)) {
    if (!entry.is_directory()) continue;
    const auto name = entry.path().filename().string();
    if (!name.empty() &&
        std::all_of(name.begin(), name.end(),
                    [](unsigned char c) { return std::isdigit(c) != 0; })) {
      seg_dirs.push_back(entry.path().string());
    }
  }
  ASSERT_GE(seg_dirs.size(), 2u);
  for (const auto &dir : seg_dirs) {
    ASSERT_EQ(count_scalar_index_dirs(dir), 1u) << dir;
  }

  // Block manifest persistence during create_index: all unpublished index
  // snapshots must be removed and the retry after unblocking must succeed.
  {
    const auto blocker = next_manifest_path();
    ASSERT_TRUE(FileHelper::CreateDirectory(blocker));
    auto s = collection_->create_index(
        "tag", std::make_shared<InvertIndexParams>(true));
    ASSERT_FALSE(s.ok());
    ASSERT_TRUE(FileHelper::RemoveDirectory(blocker));
    for (const auto &dir : seg_dirs) {
      EXPECT_EQ(count_scalar_index_dirs(dir), 1u) << dir;
    }
  }
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  ASSERT_TRUE(
      collection_->create_index("tag", std::make_shared<InvertIndexParams>(true))
          .ok());

  // Block manifest persistence during optimize: new moved segment directory
  // must be cleaned up and in-memory version must roll back cleanly.
  const auto dirs_before_optimize = list_top_dirs();
  {
    const auto blocker = next_manifest_path();
    ASSERT_TRUE(FileHelper::CreateDirectory(blocker));
    auto s = collection_->optimize();
    ASSERT_FALSE(s.ok());
    ASSERT_TRUE(FileHelper::RemoveDirectory(blocker));
    EXPECT_EQ(list_top_dirs(), dirs_before_optimize);
  }
  auto fetched = collection_->fetch({"pk_0", "pk_100"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  EXPECT_EQ(fetched->at("pk_0")->get<int32_t>("value"), 0);
  EXPECT_EQ(fetched->at("pk_100")->get<int32_t>("value"), 100);

  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto after = collection_->fetch({"pk_0", "pk_100"});
  ASSERT_TRUE(after.has_value()) << after.error().message();
  EXPECT_EQ(after->at("pk_0")->get<int32_t>("tag"), 0);
  EXPECT_EQ(after->at("pk_100")->get<int32_t>("tag"), 100 % 8);
}

TEST_P(ParquetReadBudgetTest, IteratorReleasesBudgetOnTerminalError) {
  ASSERT_NO_FATAL_FAILURE(create_repeated_strings(16));
  for (const auto &[name, expr] :
       std::vector<std::pair<std::string, std::string>>{
           {"copy", "1"}, {"extra0", "2"}, {"extra1", "3"}}) {
    auto field = std::make_shared<FieldSchema>(name, DataType::INT64, false);
    ASSERT_TRUE(collection_->add_column(field, expr).ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  const std::string expected_label(4096, 'x');
  constexpr size_t kHeadroom = 560u << 10;
  Pressure pressure(kHeadroom);
  ASSERT_TRUE(pressure.active());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t initial_available = pool.available();

  auto iter = collection_->create_iterator();
  ASSERT_TRUE(iter.has_value()) << iter.error().message();

  Status terminal_error = Status::OK();
  for (int i = 0; i < 8192; ++i) {
    auto row = (*iter)->next();
    if (!row.has_value()) {
      terminal_error = row.error();
      break;
    }
    ASSERT_NE(*row, nullptr);
  }
  ASSERT_EQ(terminal_error.code(), StatusCode::RESOURCE_EXHAUSTED)
      << terminal_error.message();

  // Subsequent next() must keep returning the exact same terminal error.
  auto again = (*iter)->next();
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().code(), terminal_error.code());
  EXPECT_EQ(again.error().message(), terminal_error.message());

  // Even while the failed iterator stays open, its reader resources must be
  // released so cache eviction restores budget and independent fetches succeed.
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  EXPECT_EQ(pool.available(), initial_available);

  auto fetched = collection_->fetch({"pk_0"}, std::nullopt, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(fetched->at("pk_0"), nullptr);
  EXPECT_EQ(fetched->at("pk_0")->get<std::string>("label"), expected_label);

  // The iterator slot itself must remain held until close().
  auto blocked_ddl = collection_->drop_column("extra1");
  ASSERT_FALSE(blocked_ddl.ok());
  (*iter)->close();
  ASSERT_TRUE(collection_->drop_column("extra1").ok());
}

TEST_P(ParquetReadBudgetTest, UnorderedBatchFetchMatchesForwardBudget) {
  ASSERT_NO_FATAL_FAILURE(create_repeated_strings(16));
  ASSERT_NO_FATAL_FAILURE(reopen());

  const std::string expected_label(4096, 'x');
  std::vector<std::string> forward_keys;
  forward_keys.reserve(480);
  for (int i = 0; i < 480; ++i) {
    forward_keys.push_back("pk_" + std::to_string(i * 17));
  }
  std::vector<std::string> reverse_keys(forward_keys.rbegin(),
                                        forward_keys.rend());

  // At 3.5 MiB headroom, both forward and reverse order must succeed without
  // extra full-result materialization inside the Parquet budget pool or chunk
  // halving (single-pass decode allocates ~96 MiB for the 32 MiB column;
  // halving 480 -> 240 -> 240 would roughly double allocations to ~190+ MiB).
  auto *arrow_pool = detail::parquet_memory_pool();
  Pressure pressure((7u << 19));  // 3.5 MiB
  ASSERT_TRUE(pressure.active());
  std::vector<int64_t> deltas;
  for (const auto &keys_req : {forward_keys, reverse_keys}) {
    const int64_t before = arrow_pool->total_bytes_allocated();
    auto res = collection_->fetch(keys_req, std::nullopt, false);
    const int64_t delta = arrow_pool->total_bytes_allocated() - before;
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), keys_req.size());
    for (const auto &key : keys_req) {
      ASSERT_NE(res->at(key), nullptr);
      EXPECT_EQ(res->at(key)->get<std::string>("label"), expected_label);
    }
    EXPECT_LT(delta, 140LL << 20);
    deltas.push_back(delta);
  }
  ASSERT_EQ(deltas.size(), 2u);
  EXPECT_LT(std::abs(deltas[0] - deltas[1]), 4LL << 20);
}

TEST_P(ParquetReadBudgetTest, MultiSegmentIndexedDdlScalesUnderFixedBudget) {
  auto count_segment_entries = [&](const std::string &seg_dir,
                                   const std::string &prefix,
                                   const std::string &suffix) {
    size_t total = 0;
    for (const auto &entry : std::filesystem::directory_iterator(seg_dir)) {
      const auto name = entry.path().filename().string();
      if (name.size() >= prefix.size() + suffix.size() &&
          name.compare(0, prefix.size(), prefix) == 0 &&
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) ==
              0) {
        ++total;
      }
    }
    return total;
  };
  auto numeric_seg_dirs = [&]() {
    std::vector<std::string> dirs;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (!name.empty() &&
          std::all_of(name.begin(), name.end(),
                      [](unsigned char c) { return std::isdigit(c) != 0; })) {
        dirs.push_back(entry.path().string());
      }
    }
    std::sort(dirs.begin(), dirs.end());
    return dirs;
  };

  // Run fixed-budget indexed add_column + rename across 1, 4, and 16 segments
  // (4096 INT64 rows = 32 KiB per segment, concurrency = 1).
  // At 4 segments: 128 KiB of INT64 values exceeds 104 KiB headroom.
  // At 16 segments: 512 KiB of INT64 values exceeds 256 KiB headroom.
  struct Case {
    int segments;
    size_t headroom_kib;
  };
  for (const auto &tc : std::vector<Case>{{1, 104}, {4, 104}, {16, 256}}) {
    SCOPED_TRACE("segments=" + std::to_string(tc.segments));
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    CollectionSchema schema("ddl_scale_" + std::to_string(tc.segments));
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT64, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    for (int seg = 0; seg < tc.segments; ++seg) {
      for (int off = 0; off < 4096; off += 512) {
        std::vector<Doc> batch(512);
        for (int i = 0; i < 512; ++i) {
          const int id = seg * 4096 + off + i;
          batch[i].set_pk("pk_" + std::to_string(id));
          batch[i].set<int64_t>("value", id);
        }
        ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
      }
    }
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

    auto indexed = std::make_shared<FieldSchema>(
        "idx_col", DataType::INT64, false,
        std::make_shared<InvertIndexParams>(true));
    {
      Pressure pressure(tc.headroom_kib << 10);
      ASSERT_TRUE(pressure.active());
      auto s = collection_->add_column(indexed, "value", {1});
      ASSERT_TRUE(s.ok()) << s.message();
    }
    {
      Pressure pressure(tc.headroom_kib << 10);
      ASSERT_TRUE(pressure.active());
      auto s = collection_->alter_column("idx_col", "idx_renamed", nullptr, {1});
      ASSERT_TRUE(s.ok()) << s.message();
    }

    // Verify last-segment refusal leaves all earlier segments unchanged with no
    // unpublished parquet or rocksdb artifacts left behind.
    if (tc.segments == 4) {
      const auto dirs = numeric_seg_dirs();
      ASSERT_GE(dirs.size(), 4u);
      std::vector<size_t> parquet_before, idx_before;
      for (const auto &d : dirs) {
        parquet_before.push_back(count_segment_entries(d, "scalar.", ".parquet"));
        idx_before.push_back(
            count_segment_entries(d, "scalar.index.", ".rocksdb"));
      }
      {
        // Segments 0..2 all prepare (writing new Parquet files and RocksDB
        // snapshots); exhausting remaining budget right after open #3 causes
        // segment 3 to fail with RESOURCE_EXHAUSTED and roll back all 4.
        ExhaustBudgetAfterOpens exhaust(probe_, 3);
        auto s =
            collection_->alter_column("idx_renamed", "idx_v2", nullptr, {1});
        ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
        EXPECT_EQ(probe_->parquet_opens.load(), 3);
      }
      for (size_t i = 0; i < dirs.size(); ++i) {
        EXPECT_EQ(count_segment_entries(dirs[i], "scalar.", ".parquet"),
                  parquet_before[i])
            << dirs[i];
        EXPECT_EQ(count_segment_entries(dirs[i], "scalar.index.", ".rocksdb"),
                  idx_before[i])
            << dirs[i];
      }
    }

    ASSERT_NO_FATAL_FAILURE(reopen());
    const int last_id = tc.segments * 4096 - 1;
    SearchQuery q;
    q.topk_ = 8;
    q.filter_ = "idx_renamed = " + std::to_string(last_id);
    q.output_fields_ = std::vector<std::string>{"value", "idx_renamed"};
    auto res = collection_->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0]->pk(), "pk_" + std::to_string(last_id));
    EXPECT_EQ((*res)[0]->get<int64_t>("idx_renamed"), last_id);
  }
}

TEST_P(ParquetReadBudgetTest, BufferedDdlCoversAllSixInvertIndexTransitions) {
  auto count_scalar_index_dirs = [&]() {
    size_t total = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path_)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.rfind("scalar.index.", 0) == 0 && name.size() >= 8 &&
          name.compare(name.size() - 8, 8, ".rocksdb") == 0) {
        ++total;
      }
    }
    return total;
  };

  for (int num_segments : {1, 2}) {
    SCOPED_TRACE("segments=" + std::to_string(num_segments));
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    CollectionSchema schema("ddl_six_transitions");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(
        std::make_shared<FieldSchema>("base", DataType::INT32, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    for (int s = 0; s < num_segments; ++s) {
      std::vector<Doc> docs(1000);
      for (int i = 0; i < 1000; ++i) {
        const int id = s * 1000 + i;
        docs[i].set_pk("pk_" + std::to_string(id));
        docs[i].set<int32_t>("base", id);
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
    ASSERT_EQ(count_scalar_index_dirs(), 0u);

    // 1. No index -> No index
    ASSERT_TRUE(collection_
                    ->add_column(std::make_shared<FieldSchema>(
                                     "plain_col", DataType::INT32, false),
                                 "base")
                    .ok());
    EXPECT_EQ(count_scalar_index_dirs(), 0u);

    // 2. No index -> Has index
    ASSERT_TRUE(
        collection_
            ->add_column(std::make_shared<FieldSchema>(
                             "idx1", DataType::INT32, false,
                             std::make_shared<InvertIndexParams>(true)),
                         "base")
            .ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "idx1 = 42";
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_42");
    }

    // 3. Existing index -> Add second indexed column
    ASSERT_TRUE(
        collection_
            ->add_column(std::make_shared<FieldSchema>(
                             "idx2", DataType::INT32, false,
                             std::make_shared<InvertIndexParams>(true)),
                         "base")
            .ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "idx2 = 77";
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_77");
    }

    // 4. Existing index -> Alter / rename indexed column
    ASSERT_TRUE(
        collection_->alter_column("idx2", "idx2_renamed", nullptr, {1}).ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "idx2_renamed = 77";
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_77");
    }

    // 5. Multiple indexed columns -> Remove index on one column (keep idx1)
    ASSERT_TRUE(
        collection_
            ->alter_column(
                "idx2_renamed", "",
                std::make_shared<FieldSchema>("idx2_renamed", DataType::INT64,
                                              false),
                {1})
            .ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "idx1 = 42";
      q.output_fields_ = std::vector<std::string>{"idx1", "idx2_renamed"};
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->get<int64_t>("idx2_renamed"), 42);
    }

    // 6. Sole indexed column -> Remove last indexed column
    ASSERT_TRUE(
        collection_
            ->alter_column(
                "idx1", "",
                std::make_shared<FieldSchema>("idx1", DataType::INT64, false),
                {1})
            .ok());
    EXPECT_EQ(count_scalar_index_dirs(), 0u);
    ASSERT_NO_FATAL_FAILURE(reopen());
    const std::string last_pk = "pk_" + std::to_string(num_segments * 1000 - 1);
    auto fetched = collection_->fetch({"pk_0", last_pk});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    EXPECT_EQ(fetched->at("pk_0")->get<int64_t>("idx1"), 0);
    EXPECT_EQ(fetched->at(last_pk)->get<int64_t>("idx2_renamed"),
              num_segments * 1000 - 1);
  }
}

TEST_P(ParquetReadBudgetTest, BufferedDdlCommitFailurePreservesOldArtifacts) {
  auto next_manifest_path = [&]() {
    uint32_t max_id = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (name.rfind("manifest.", 0) == 0) {
        const auto id = static_cast<uint32_t>(std::stoul(name.substr(9)));
        max_id = std::max(max_id, id);
      }
    }
    return FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, max_id + 1);
  };
  auto snapshot_segment_entries = [&]() {
    std::set<std::string> entries;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      if (!entry.is_directory()) continue;
      const auto name = entry.path().filename().string();
      if (name.empty() ||
          !std::all_of(name.begin(), name.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; })) {
        continue;
      }
      for (const auto &child :
           std::filesystem::directory_iterator(entry.path())) {
        entries.insert(name + "/" + child.path().filename().string());
      }
    }
    return entries;
  };

  for (int num_segments : {1, 2}) {
    SCOPED_TRACE("segments=" + std::to_string(num_segments));
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    CollectionSchema schema("ddl_commit_failure");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(std::make_shared<FieldSchema>(
        "value", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    for (int s = 0; s < num_segments; ++s) {
      std::vector<Doc> docs(1000);
      for (int i = 0; i < 1000; ++i) {
        const int id = s * 1000 + i;
        docs[i].set_pk("pk_" + std::to_string(id));
        docs[i].set<int32_t>("value", id);
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    // Seal the final writing segment so add_column goes directly into
    // Prepare -> commit_schema_change_with_new_writing_segment without first
    // triggering switch_to_new_segment_for_writing().
    ASSERT_TRUE(collection_
                    ->add_column(std::make_shared<FieldSchema>(
                                     "seal", DataType::INT32, false),
                                 "value", {1})
                    .ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

    // Block manifest flush during add_column (indexed): new parquet files and
    // index snapshots must be cleaned up, while committed files remain intact.
    const auto before_add = snapshot_segment_entries();
    auto idx_field = std::make_shared<FieldSchema>(
        "extra", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true));
    {
      const auto blocker = next_manifest_path();
      ASSERT_TRUE(FileHelper::CreateDirectory(blocker));
      auto s = collection_->add_column(idx_field, "value", {1});
      ASSERT_FALSE(s.ok());
      ASSERT_TRUE(FileHelper::RemoveDirectory(blocker));
    }
    EXPECT_EQ(snapshot_segment_entries(), before_add);

    // Live collection must still serve queries against the existing index.
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "value = 55";
      q.output_fields_ = std::vector<std::string>{"value"};
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_55");
    }

    // Retry add_column after unblocking must succeed.
    ASSERT_TRUE(collection_->add_column(idx_field, "value", {1}).ok());
    ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

    // Block manifest flush during alter_column (rename single-column file and
    // indexed column): old files/dirs must NOT be deleted before commit, and
    // new unpublished files/dirs must be cleaned up.
    const auto before_alter = snapshot_segment_entries();
    {
      const auto blocker = next_manifest_path();
      ASSERT_TRUE(FileHelper::CreateDirectory(blocker));
      auto s = collection_->alter_column("extra", "renamed", nullptr, {1});
      ASSERT_FALSE(s.ok());
      ASSERT_TRUE(FileHelper::RemoveDirectory(blocker));
    }
    EXPECT_EQ(snapshot_segment_entries(), before_alter);

    // Live collection must still serve queries against the old column/index.
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "extra = 55";
      q.output_fields_ = std::vector<std::string>{"extra"};
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_55");
    }

    // Retry alter_column after unblocking succeeds and persists across reopen.
    ASSERT_TRUE(
        collection_->alter_column("extra", "renamed", nullptr, {1}).ok());
    ASSERT_NO_FATAL_FAILURE(reopen());
    {
      SearchQuery q;
      q.topk_ = 8;
      q.filter_ = "renamed = 55";
      q.output_fields_ = std::vector<std::string>{"renamed"};
      auto res = collection_->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), 1u);
      EXPECT_EQ((*res)[0]->pk(), "pk_55");
    }
  }
}

TEST_P(ParquetReadBudgetTest, OptimizeVectorIndexCleanupWhenLaterCompactFails) {
  CollectionSchema schema("optimize_vec_cleanup");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 32, false,
      std::make_shared<HnswIndexParams>(MetricType::IP, 16, 100)));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  auto make_batch = [](int start, int count, size_t payload_bytes) {
    std::vector<Doc> docs(count);
    for (int i = 0; i < count; ++i) {
      const int id = start + i;
      docs[i].set_pk("pk_" + std::to_string(id));
      std::string payload = "row_" + std::to_string(id) + "_";
      if (payload_bytes > payload.size()) {
        payload.append(payload_bytes - payload.size(), 'v');
      }
      docs[i].set<std::string>("payload", std::move(payload));
      std::vector<float> vec(32, 0.0f);
      vec[id % 32] = 1.0f;
      vec[(id + 7) % 32] = 0.25f;
      docs[i].set<std::vector<float>>("vec", std::move(vec));
    }
    return docs;
  };

  // Segment 0: full 1000-row segment needing HNSW build during optimize.
  ASSERT_NO_FATAL_FAILURE(insert_rows(make_batch(0, 1000, 32)));
  // Segment 1: small segment with 9 MiB string rows (sealed via add_column).
  ASSERT_NO_FATAL_FAILURE(insert_rows(make_batch(1000, 2, 9u << 20)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal1", DataType::INT32, true),
                               "1", {1})
                  .ok());
  // Segment 2: small segment with 9 MiB string rows (sealed via add_column)
  // so optimize schedules CreateVectorIndexTask(seg 0) followed by
  // CompactTask(seg 1 + 2).
  ASSERT_NO_FATAL_FAILURE(insert_rows(make_batch(1002, 2, 9u << 20)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "seal2", DataType::INT32, true),
                               "2", {1})
                  .ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  auto snapshot_all_entries = [&]() {
    std::set<std::string> entries;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
        entries.insert("tmp:" + name);
      } else if (entry.is_directory() && !name.empty() &&
                 std::all_of(name.begin(), name.end(),
                             [](unsigned char c) {
                               return std::isdigit(c) != 0;
                             })) {
        for (const auto &child :
             std::filesystem::directory_iterator(entry.path())) {
          entries.insert(name + "/" + child.path().filename().string());
        }
      }
    }
    return entries;
  };

  const auto before_optimize = snapshot_all_entries();
  auto count_seg0_proxima = [&]() {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::directory_iterator(path_ + "/0")) {
      const auto name = entry.path().filename().string();
      if (name.size() >= 8 &&
          name.compare(name.size() - 8, 8, ".proxima") == 0) {
        ++count;
      }
    }
    return count;
  };
  ASSERT_EQ(count_seg0_proxima(), 1u);

  // 8 MiB headroom: plenty for CreateVectorIndexTask(seg 0) to build and flush
  // a new HNSW .proxima file, but CompactTask(seg 1 + 2) cannot read a 9 MiB
  // Parquet string row and fails with RESOURCE_EXHAUSTED. Repeat twice and
  // verify zero leaked .proxima files or .tmp directories.
  {
    Pressure pressure(8u << 20);
    ASSERT_TRUE(pressure.active());
    for (int attempt = 0; attempt < 2; ++attempt) {
      SCOPED_TRACE("attempt=" + std::to_string(attempt));
      auto s = collection_->optimize(OptimizeOptions{1});
      ASSERT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
      EXPECT_EQ(snapshot_all_entries(), before_optimize);
    }
  }

  // Releasing pressure allows optimize to succeed cleanly and persist,
  // replacing seg 0's vector index with a single committed HNSW .proxima file.
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  EXPECT_EQ(count_seg0_proxima(), 1u);
  ASSERT_NO_FATAL_FAILURE(reopen());

  SearchQuery vq;
  vq.topk_ = 5;
  vq.target_.field_name_ = "vec";
  std::vector<float> qvec(32, 0.0f);
  qvec[0] = 1.0f;
  qvec[7] = 0.25f;
  vq.target_.set_vector(std::string(reinterpret_cast<const char *>(qvec.data()),
                                    qvec.size() * sizeof(float)));
  auto vres = collection_->query(vq);
  ASSERT_TRUE(vres.has_value()) << vres.error().message();
  EXPECT_EQ(vres->size(), 5u);

  auto fetched = collection_->fetch({"pk_0", "pk_1000", "pk_1003"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  EXPECT_EQ(fetched->size(), 3u);
}

TEST_P(ParquetReadBudgetTest, RepeatedSmallFlushCanOptimizeWithinFixedBudget) {
  constexpr int kFields = 48;
  constexpr int kFlushes = 32;
  CollectionSchema schema("repeated_small_flush");
  schema.set_max_doc_count_per_segment(1000);
  for (int f = 0; f < kFields; ++f) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(f),
                                                   DataType::STRING, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  auto make_doc = [](int id) {
    Doc doc;
    doc.set_pk("pk_" + std::to_string(id));
    for (int f = 0; f < kFields; ++f) {
      std::string val =
          "r" + std::to_string(id) + "_f" + std::to_string(f) + "_";
      val.append(3010 - val.size(), static_cast<char>('a' + (f % 26)));
      doc.set<std::string>("s" + std::to_string(f), std::move(val));
    }
    return doc;
  };

  // Each flushed file has ~1.1 MiB of footer reservation (~35 MiB across 32
  // flushes), well above the 16 MiB fixed budget headroom. Evictable footers
  // must allow all flushes, WAL recovery on reopen, and optimize to succeed.
  {
    Pressure pressure(16u << 20);
    ASSERT_TRUE(pressure.active());
    for (int i = 0; i < kFlushes; ++i) {
      SCOPED_TRACE("flush=" + std::to_string(i));
      std::vector<Doc> batch;
      batch.push_back(make_doc(i));
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
      auto s = collection_->flush();
      ASSERT_TRUE(s.ok()) << s.message();
    }

    // Close cleanly, then append an unflushed record directly into the writing
    // segment's WAL file so reopen() must perform real WAL recovery under the
    // same fixed 16 MiB budget.
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();

    auto vm_res = VersionManager::Recovery(path_);
    ASSERT_TRUE(vm_res.has_value()) << vm_res.error().message();
    auto writing_meta = vm_res.value()->get_current_version().writing_segment_meta();
    ASSERT_NE(writing_meta, nullptr);
    ASSERT_TRUE(writing_meta->has_writing_forward_block());
    const auto wal_file_path = FileHelper::MakeWalPath(
        path_, writing_meta->id(), writing_meta->writing_forward_block()->id());
    {
      WalFilePtr wal;
      ASSERT_EQ(WalFile::CreateAndOpen(wal_file_path, WalOptions{0, true}, &wal),
                0);
      ASSERT_NE(wal, nullptr);
      Doc wal_doc = make_doc(kFlushes);
      wal_doc.set_doc_id(static_cast<uint64_t>(kFlushes));
      wal_doc.set_operator(Operator::INSERT);
      auto serialized = wal_doc.serialize();
      ASSERT_EQ(
          wal->append(std::string(serialized.begin(), serialized.end())), 0);
      ASSERT_EQ(wal->close(), 0);
    }

    // Read-only open must confirm unflushed WAL data is present.
    auto ro_open = Collection::Open(path_, CollectionOptions{true, false});
    ASSERT_FALSE(ro_open.has_value());
    EXPECT_EQ(ro_open.error().code(), StatusCode::FAILED_PRECONDITION);

    // Writable open performs genuine WAL recovery under the 16 MiB budget.
    auto rw_open = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(rw_open.has_value()) << rw_open.error().message();
    collection_ = rw_open.value();

    auto opt = collection_->optimize(OptimizeOptions{1});
    ASSERT_TRUE(opt.ok()) << opt.message();
  }

  ASSERT_NO_FATAL_FAILURE(reopen());
  std::vector<std::string> pks;
  pks.reserve(kFlushes + 1);
  for (int i = 0; i <= kFlushes; ++i) {
    pks.push_back("pk_" + std::to_string(i));
  }
  auto fetched = collection_->fetch(pks, std::nullopt, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(fetched->size(), static_cast<size_t>(kFlushes + 1));
  for (int i = 0; i <= kFlushes; ++i) {
    const auto &doc = fetched->at("pk_" + std::to_string(i));
    ASSERT_NE(doc, nullptr);
    auto v0 = doc->get<std::string>("s0");
    auto vlast = doc->get<std::string>("s47");
    ASSERT_TRUE(v0.has_value());
    ASSERT_TRUE(vlast.has_value());
    EXPECT_EQ(v0->size(), 3010u);
    EXPECT_EQ(vlast->size(), 3010u);
    EXPECT_EQ(v0->rfind("r" + std::to_string(i) + "_f0_", 0), 0u);
  }
}

TEST_P(ParquetReadBudgetTest, CompletedScanReadersReleaseFooterPins) {
  constexpr int kFields = 48;
  constexpr int kFlushes = 12;
  CollectionSchema schema("completed_scan_footer_pins");
  schema.set_max_doc_count_per_segment(1000);
  for (int f = 0; f < kFields; ++f) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(f),
                                                   DataType::STRING, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  for (int i = 0; i < kFlushes; ++i) {
    std::vector<Doc> batch(1);
    batch[0].set_pk("pk_" + std::to_string(i));
    for (int f = 0; f < kFields; ++f) {
      std::string val =
          "r" + std::to_string(i) + "_f" + std::to_string(f) + "_";
      val.append(3010 - val.size(), static_cast<char>('a' + (f % 26)));
      batch[0].set<std::string>("s" + std::to_string(f), std::move(val));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Leave 4 MiB headroom while scanning all 12 flushed files (~1.1 MiB footer
  // each = ~13.5 MiB total if completed readers kept their FooterPins alive).
  // Retain the first returned Doc across the entire iteration to prove earlier
  // delivered results remain valid after their reader releases its FooterPin.
  {
    Pressure pressure(4u << 20);
    ASSERT_TRUE(pressure.active());
    auto iter_res = collection_->create_iterator();
    ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message();
    auto iter = std::move(iter_res.value());

    Doc::Ptr first_doc;
    int seen = 0;
    while (true) {
      auto next = iter->next();
      ASSERT_TRUE(next.has_value()) << next.error().message();
      if (!next.value()) break;
      if (!first_doc) first_doc = next.value();
      ++seen;
    }
    EXPECT_EQ(seen, kFlushes);
    ASSERT_NE(first_doc, nullptr);
    auto v0 = first_doc->get<std::string>("s0");
    auto vlast = first_doc->get<std::string>("s47");
    ASSERT_TRUE(v0.has_value());
    ASSERT_TRUE(vlast.has_value());
    EXPECT_EQ(v0->size(), 3010u);
    EXPECT_EQ(vlast->size(), 3010u);
    EXPECT_EQ(v0->rfind("r0_f0_", 0), 0u);
    EXPECT_EQ(vlast->rfind("r0_f47_", 0), 0u);

    // Even before closing the iterator at EOF, all completed file footers must
    // be reclaimable.
    auto &pool = ailego::MemoryLimitPool::get_instance();
    for (int i = 0; i < 4; ++i) {
      ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
    }
    EXPECT_GT(pool.available(), 3u << 20);
    iter->close();
  }
}

TEST_P(ParquetReadBudgetTest, DefaultBatchFetchSharesStreamingDecode) {
  auto run_scenario = [&](bool with_vector, bool with_added_column) {
    SCOPED_TRACE(std::string(with_vector ? "with_vector" : "scalar_only") +
                 (with_added_column ? "+added_col" : ""));
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    constexpr int kRows = 2048;
    CollectionSchema schema("batch_fetch_decode");
    schema.set_max_doc_count_per_segment(10000);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    if (with_vector) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 8, false,
          std::make_shared<FlatIndexParams>(MetricType::IP)));
    }
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    for (int base = 0; base < kRows; base += 1024) {
      const int batch_n = std::min(1024, kRows - base);
      std::vector<Doc> docs(batch_n);
      for (int j = 0; j < batch_n; ++j) {
        const int i = base + j;
        docs[j].set_pk("pk_" + std::to_string(i));
        docs[j].set<int32_t>("value", i);
        // 16 distinct 4 KiB strings (64 KiB dictionary on disk, 8 MiB
        // materialized) so streaming fits easily in 10 MiB while full-column
        // decode (~12 MiB peak) is refused.
        const int bucket = i % 16;
        std::string s = "p_" + std::to_string(bucket) + "_";
        s.append(4096 - s.size(), static_cast<char>('a' + bucket));
        docs[j].set<std::string>("payload", std::move(s));
        if (with_vector) {
          std::vector<float> v(8, 0.0f);
          v[i % 8] = static_cast<float>(i + 1);
          docs[j].set<std::vector<float>>("vec", std::move(v));
        }
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    if (with_added_column) {
      ASSERT_TRUE(collection_
                      ->add_column(std::make_shared<FieldSchema>(
                                       "extra", DataType::INT64, false),
                                   "value + 10", {1})
                      .ok());
    }
    ASSERT_NO_FATAL_FAILURE(reopen());

    // Build tail 96 PKs with duplicates and a missing key mixed in.
    std::vector<std::string> tail96;
    tail96.reserve(99);
    for (int i = kRows - 96; i < kRows; ++i) {
      tail96.push_back("pk_" + std::to_string(i));
    }
    tail96.push_back("pk_" + std::to_string(kRows - 1));  // duplicate
    tail96.push_back("pk_missing");

    auto verify_docs = [&](const Result<DocPtrMap> &res,
                           const std::vector<std::string> &keys,
                           bool expect_vector) {
      ASSERT_TRUE(res.has_value()) << res.error().message();
      for (const auto &pk : keys) {
        auto it = res->find(pk);
        ASSERT_NE(it, res->end()) << pk;
        if (pk == "pk_missing") {
          EXPECT_EQ(it->second, nullptr);
          continue;
        }
        ASSERT_NE(it->second, nullptr) << pk;
        const int id = std::stoi(pk.substr(3));
        auto val = it->second->get<int32_t>("value");
        ASSERT_TRUE(val.has_value());
        EXPECT_EQ(*val, id);
        auto payload = it->second->get<std::string>("payload");
        ASSERT_TRUE(payload.has_value());
        EXPECT_EQ(payload->size(), 4096u);
        EXPECT_EQ(payload->rfind("p_" + std::to_string(id % 16) + "_", 0), 0u);
        if (with_added_column) {
          auto extra = it->second->get<int64_t>("extra");
          ASSERT_TRUE(extra.has_value());
          EXPECT_EQ(*extra, id + 10);
        }
        if (with_vector) {
          auto vec = it->second->get<std::vector<float>>("vec");
          if (expect_vector) {
            ASSERT_TRUE(vec.has_value());
            ASSERT_EQ(vec->size(), 8u);
            EXPECT_FLOAT_EQ((*vec)[id % 8], static_cast<float>(id + 1));
          } else {
            EXPECT_FALSE(vec.has_value());
          }
        }
      }
    };

    // Under 10 MiB headroom the full 8 MiB payload column cannot fit during
    // Arrow's 4 MiB -> 8 MiB decode growth (~12 MiB peak), forcing streaming
    // fallback. Default fetch(pks) must share one streaming decode instead of
    // repeating 96 full-column failures + streaming scans (which previously
    // allocated > 3 GiB).
    auto *arrow_pool = detail::parquet_memory_pool();
    {
      Pressure pressure(10u << 20);
      ASSERT_TRUE(pressure.active());

      const int64_t before_default = arrow_pool->total_bytes_allocated();
      auto res_default = collection_->fetch(tail96);
      const int64_t delta_default =
          arrow_pool->total_bytes_allocated() - before_default;
      ASSERT_NO_FATAL_FAILURE(verify_docs(res_default, tail96, with_vector));
      EXPECT_LT(delta_default, 64LL << 20);

      const int64_t before_false = arrow_pool->total_bytes_allocated();
      auto res_false = collection_->fetch(tail96, std::nullopt, false);
      const int64_t delta_false =
          arrow_pool->total_bytes_allocated() - before_false;
      ASSERT_NO_FATAL_FAILURE(verify_docs(res_false, tail96, false));
      EXPECT_LT(delta_false, 64LL << 20);

      auto res_true = collection_->fetch(tail96, std::nullopt, true);
      ASSERT_NO_FATAL_FAILURE(verify_docs(res_true, tail96, with_vector));
    }
  };

  ASSERT_NO_FATAL_FAILURE(run_scenario(/*with_vector=*/false, false));
  ASSERT_NO_FATAL_FAILURE(run_scenario(/*with_vector=*/true, false));
  ASSERT_NO_FATAL_FAILURE(run_scenario(/*with_vector=*/true, true));

  // Bounded chunking regression: 8192-row segment, 4 KiB strings (~32 MiB
  // column), 10 MiB headroom, requesting 96 / 1024 / last-4096 rows (~16 MiB
  // output > 10 MiB headroom) in ascending, descending, and random orders.
  {
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    constexpr int kRows = 8192;
    CollectionSchema schema("batch_fetch_chunked_8k");
    schema.set_max_doc_count_per_segment(10000);
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    for (int base = 0; base < kRows; base += 1024) {
      const int batch_n = std::min(1024, kRows - base);
      std::vector<Doc> docs(batch_n);
      for (int j = 0; j < batch_n; ++j) {
        const int i = base + j;
        docs[j].set_pk("pk_" + std::to_string(i));
        const int bucket = i % 16;
        std::string s = "row_" + std::to_string(bucket) + "_";
        s.append(4096 - s.size(), static_cast<char>('a' + bucket));
        docs[j].set<std::string>("payload", std::move(s));
      }
      ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    }
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(reopen());

    auto make_tail = [&](int count) {
      std::vector<std::string> pks;
      pks.reserve(count);
      for (int i = kRows - count; i < kRows; ++i) {
        pks.push_back("pk_" + std::to_string(i));
      }
      return pks;
    };

    auto *arrow_pool = detail::parquet_memory_pool();
    Pressure pressure(10u << 20);
    ASSERT_TRUE(pressure.active());

    for (int count : {96, 1024, 4096}) {
      auto asc = make_tail(count);
      std::vector<std::string> desc(asc.rbegin(), asc.rend());
      std::vector<std::string> rnd = asc;
      std::mt19937 rng(2026 + count);
      std::shuffle(rnd.begin(), rnd.end(), rng);

      for (const auto &[label, keys] :
           std::vector<std::pair<const char *, const std::vector<std::string> *>>{
               {"asc", &asc}, {"desc", &desc}, {"rnd", &rnd}}) {
        SCOPED_TRACE("count=" + std::to_string(count) + " order=" + label);
        const int64_t before = arrow_pool->total_bytes_allocated();
        auto res = collection_->fetch(*keys);
        const int64_t delta = arrow_pool->total_bytes_allocated() - before;
        ASSERT_TRUE(res.has_value()) << res.error().message();
        ASSERT_EQ(res->size(), static_cast<size_t>(count));
        for (const auto &pk : *keys) {
          const auto &doc = res->at(pk);
          ASSERT_NE(doc, nullptr);
          auto payload = doc->get<std::string>("payload");
          ASSERT_TRUE(payload.has_value());
          const int id = std::stoi(pk.substr(3));
          EXPECT_EQ(payload->size(), 4096u);
          EXPECT_EQ(payload->rfind("row_" + std::to_string(id % 16) + "_", 0),
                    0u);
        }
        // Even the worst-case 4096-row tail fetch under 10 MiB must stay far
        // below per-key decoding (which would allocate multi-GiB).
        EXPECT_LT(delta, 512LL << 20);
      }
    }
  }
}

TEST_P(ParquetReadBudgetTest, BatchFetchRecoversChunkSizeAcrossPhysicalBlocks) {
  auto make_payload = [](size_t len, int seed) {
    std::string s = "b" + std::to_string(seed) + "_";
    s.append(len - s.size(), static_cast<char>('a' + (seed % 26)));
    return s;
  };
  auto make_vec = [](int id) {
    std::vector<float> v(4, 0.0f);
    v[0] = static_cast<float>(id % 31);
    v[1] = static_cast<float>(id % 17);
    v[2] = 1.0f;
    v[3] = static_cast<float>(id % 7);
    return v;
  };

  auto run_layout = [&](const std::string &name,
                        const std::vector<std::pair<int, size_t>> &blocks,
                        bool with_vector, bool with_added_column,
                        size_t headroom_bytes, int64_t max_alloc_bytes,
                        int64_t *first_alloc_out = nullptr) {
    SCOPED_TRACE(name);
    if (collection_) {
      ASSERT_TRUE(collection_->close().ok());
      collection_.reset();
    }
    FileHelper::RemoveDirectory(path_);

    CollectionSchema schema(name);
    schema.set_max_doc_count_per_segment(100000);
    schema.add_field(
        std::make_shared<FieldSchema>("id", DataType::INT32, false));
    schema.add_field(
        std::make_shared<FieldSchema>("payload", DataType::STRING, false));
    if (with_vector) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 4, false,
          std::make_shared<FlatIndexParams>(MetricType::L2)));
    }
    ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

    struct ExpectedRow {
      std::string pk;
      int id;
      size_t payload_len;
      int seed;
    };
    std::vector<std::vector<ExpectedRow>> per_block;
    int next_id = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
      const int rows = blocks[b].first;
      const size_t len = blocks[b].second;
      std::vector<ExpectedRow> block_rows;
      block_rows.reserve(rows);
      for (int off = 0; off < rows; off += 256) {
        const int batch_n = std::min(256, rows - off);
        std::vector<Doc> docs(batch_n);
        for (int i = 0; i < batch_n; ++i) {
          const int id = next_id++;
          // Keep wide blocks dictionary-encoded (1 x 768 KiB dict page < 1 MiB)
          // so 1 row fits cleanly under tight headroom while 2+ rows force
          // chunk_size down to 1.
          const int seed = len >= (64u << 10) ? 0 : (id % 16);
          const std::string pk = "pk_" + std::to_string(id);
          docs[i].set_pk(pk);
          docs[i].set<int32_t>("id", id);
          docs[i].set<std::string>("payload", make_payload(len, seed));
          if (with_vector) {
            docs[i].set<std::vector<float>>("vec", make_vec(id));
          }
          block_rows.push_back({pk, id, len, seed});
        }
        ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
      }
      ASSERT_TRUE(collection_->flush().ok());
      per_block.push_back(std::move(block_rows));
    }

    if (with_added_column) {
      auto extra =
          std::make_shared<FieldSchema>("extra", DataType::INT64, false);
      ASSERT_TRUE(collection_->add_column(extra, "id + 100").ok());
    }
    ASSERT_NO_FATAL_FAILURE(reopen());

    // Pick 4 rows from every wide block and the tail 96 rows from every narrow
    // block so narrow blocks would degrade ~30x if chunk_size stayed at 1.
    std::vector<ExpectedRow> selected;
    for (size_t b = 0; b < blocks.size(); ++b) {
      const auto &rows = per_block[b];
      if (blocks[b].second >= (64u << 10)) {
        const int take = std::min<int>(4, static_cast<int>(rows.size()));
        for (int i = 0; i < take; ++i) selected.push_back(rows[i]);
      } else {
        const int take = std::min<int>(96, static_cast<int>(rows.size()));
        for (size_t i = rows.size() - take; i < rows.size(); ++i) {
          selected.push_back(rows[i]);
        }
      }
    }

    std::vector<std::string> asc;
    asc.reserve(selected.size());
    for (const auto &row : selected) asc.push_back(row.pk);
    std::vector<std::string> desc(asc.rbegin(), asc.rend());
    std::vector<std::string> rnd = asc;
    std::mt19937 rng(7331);
    std::shuffle(rnd.begin(), rnd.end(), rng);

    auto *arrow_pool = detail::parquet_memory_pool();
    for (bool include_vector : {true, false}) {
      for (const auto &[order_name, keys] :
           std::vector<std::pair<const char *, const std::vector<std::string> *>>{
               {"asc", &asc}, {"desc", &desc}, {"rnd", &rnd}}) {
        SCOPED_TRACE(std::string("include_vector=") +
                     (include_vector ? "true" : "false") +
                     " order=" + order_name);
        Pressure pressure(headroom_bytes);
        ASSERT_TRUE(pressure.active());
        const int64_t before = arrow_pool->total_bytes_allocated();
        auto res = collection_->fetch(*keys, {}, include_vector);
        const int64_t delta = arrow_pool->total_bytes_allocated() - before;
        ASSERT_TRUE(res.has_value()) << res.error().message();
        ASSERT_EQ(res->size(), selected.size());
        for (const auto &exp : selected) {
          const auto &doc = res->at(exp.pk);
          ASSERT_NE(doc, nullptr) << exp.pk;
          EXPECT_EQ(doc->get<int32_t>("id"), exp.id);
          auto payload = doc->get<std::string>("payload");
          ASSERT_TRUE(payload.has_value());
          EXPECT_EQ(payload->size(), exp.payload_len);
          EXPECT_EQ(payload->rfind("b" + std::to_string(exp.seed) + "_", 0),
                    0u);
          if (with_added_column) {
            EXPECT_EQ(doc->get<int64_t>("extra"), exp.id + 100);
          }
          if (with_vector && include_vector) {
            auto vec = doc->get<std::vector<float>>("vec");
            ASSERT_TRUE(vec.has_value());
            EXPECT_EQ(*vec, make_vec(exp.id));
          }
        }
        EXPECT_LT(delta, max_alloc_bytes);
        if (first_alloc_out && *first_alloc_out == 0) {
          *first_alloc_out = delta;
        }
      }
    }
  };

  // 1. Wide block (16 x 768 KiB) -> narrow block (1024 x 4 KiB) under 3.5 MiB
  // headroom: wide block forces chunk_size down to 1, while the 4 MiB narrow
  // column cannot fit in full-column cache and must stream. Resetting
  // chunk_size per physical block keeps total allocations around ~88 MiB
  // (matching narrow-first order) instead of multi-hundred-MiB/GiB per-key
  // decoding.
  int64_t wide_first_alloc = 0;
  ASSERT_NO_FATAL_FAILURE(run_layout(
      "wide_then_narrow", {{16, 768u << 10}, {1024, 4u << 10}},
      /*with_vector=*/false, /*with_added_column=*/false, 3584u << 10,
      128LL << 20, &wide_first_alloc));

  // 2. Reverse layout: narrow block -> wide block with vector column.
  int64_t narrow_first_alloc = 0;
  ASSERT_NO_FATAL_FAILURE(run_layout(
      "narrow_then_wide_vec", {{1024, 4u << 10}, {16, 768u << 10}},
      /*with_vector=*/true, /*with_added_column=*/false, 3584u << 10,
      128LL << 20, &narrow_first_alloc));
  EXPECT_LT(std::abs(wide_first_alloc - narrow_first_alloc), 8LL << 20);

  // 3. Alternating flushes + add_column (sibling single-column Parquet files
  // must not split primary GLOBAL_DOC_ID block boundaries).
  ASSERT_NO_FATAL_FAILURE(run_layout(
      "alternating_with_ddl",
      {{8, 768u << 10}, {1024, 4u << 10}, {8, 768u << 10}, {1024, 4u << 10}},
      /*with_vector=*/true, /*with_added_column=*/true, 3584u << 10,
      256LL << 20));
}

TEST_P(ParquetReadBudgetTest, MergedStreamingReadersCoordinateBatchReduction) {
  constexpr int kRows = 8192;
  const std::string kLabel(4096, 'm');

  CollectionSchema schema("merged_streaming_coord");
  schema.set_max_doc_count_per_segment(16384);
  schema.add_field(
      std::make_shared<FieldSchema>("id", DataType::INT64, false));
  schema.add_field(
      std::make_shared<FieldSchema>("label", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  for (int off = 0; off < kRows; off += 512) {
    std::vector<Doc> batch(512);
    for (int i = 0; i < 512; ++i) {
      const int id = off + i;
      batch[i].set_pk("pk_" + std::to_string(id));
      batch[i].set<int64_t>("id", id);
      batch[i].set<std::string>("label", kLabel);
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(batch)));
  }
  ASSERT_TRUE(collection_->flush().ok());

  auto copy0 = std::make_shared<FieldSchema>("copy0", DataType::INT64, false);
  ASSERT_TRUE(collection_->add_column(copy0, "id").ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/true));

  // Sweep the exact 896..1152 KiB headroom range (including the 972..1120 KiB
  // window where the main reader enters streaming at 64 rows and previously
  // refused further downgrade when sibling `copy0` hit OOM).
  for (size_t headroom_kib :
       std::vector<size_t>{896, 960, 972, 1000, 1024, 1056, 1088, 1120, 1152}) {
    SCOPED_TRACE("headroom_kib=" + std::to_string(headroom_kib));
    Pressure pressure(headroom_kib << 10);
    ASSERT_TRUE(pressure.active());

    auto iter = collection_->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
    int seen = 0;
    while (true) {
      auto next = (*iter)->next();
      ASSERT_TRUE(next.has_value())
          << "failed at row " << seen << ": " << next.error().message();
      if (!*next) break;
      const auto &doc = *next;
      ASSERT_EQ(doc->pk(), "pk_" + std::to_string(seen));
      EXPECT_EQ(doc->get<int64_t>("id"), seen);
      EXPECT_EQ(doc->get<int64_t>("copy0"), seen);
      EXPECT_EQ(doc->get<std::string>("label"), kLabel);
      ++seen;
    }
    EXPECT_EQ(seen, kRows);
    (*iter)->close();
  }

  // Genuine budget exhaustion (16 KiB) must still fail finitely with
  // RESOURCE_EXHAUSTED rather than spinning.
  {
    Pressure pressure(16u << 10);
    ASSERT_TRUE(pressure.active());
    auto iter = collection_->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
    auto next = (*iter)->next();
    ASSERT_FALSE(next.has_value());
    EXPECT_EQ(next.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << next.error().message();
  }
}

TEST_P(ParquetReadBudgetTest, BatchFetchValidatesSharedLayoutOnceAcrossBlocks) {
  constexpr int kBlocks = 140;
  constexpr int kFields = 48;

  CollectionSchema schema("batch_fetch_shared_layout_once");
  schema.set_max_doc_count_per_segment(10000);
  for (int f = 0; f < kFields; ++f) {
    schema.add_field(std::make_shared<FieldSchema>("f" + std::to_string(f),
                                                   DataType::INT64, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<std::string> pks;
  pks.reserve(kBlocks);
  for (int b = 0; b < kBlocks; ++b) {
    Doc doc;
    const std::string pk = "pk_" + std::to_string(b);
    doc.set_pk(pk);
    for (int f = 0; f < kFields; ++f) {
      doc.set<int64_t>("f" + std::to_string(f),
                       static_cast<int64_t>(b) * 1000 + f);
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows({std::move(doc)}));
    ASSERT_TRUE(collection_->flush().ok());
    pks.push_back(pk);
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto verify_fetch = [&](bool include_vector, bool cold_cache) {
    SCOPED_TRACE(std::string("include_vector=") +
                 (include_vector ? "true" : "false") +
                 " cold=" + (cold_cache ? "true" : "false"));
    if (cold_cache) {
      for (int i = 0; i < 4; ++i) {
        ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
      }
    }
    probe_->batch_shared_layout_validations = 0;
    probe_->fetch_shared_block_scans = 0;

    auto res = collection_->fetch(pks, {}, include_vector);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), static_cast<size_t>(kBlocks));
    for (int b = 0; b < kBlocks; ++b) {
      const auto &doc = res->at(pks[b]);
      ASSERT_NE(doc, nullptr);
      EXPECT_EQ(doc->get<int64_t>("f0"), static_cast<int64_t>(b) * 1000);
      EXPECT_EQ(doc->get<int64_t>("f" + std::to_string(kFields - 1)),
                static_cast<int64_t>(b) * 1000 + (kFields - 1));
    }
    // Shared layout must be validated once for the entire request, never
    // re-scanning all 140 blocks per physical block in fetch_shared_block().
    EXPECT_EQ(probe_->batch_shared_layout_validations.load(), 1);
    EXPECT_EQ(probe_->fetch_shared_block_scans.load(), 0);
  };

  for (bool include_vector : {true, false}) {
    // Cold cache pass followed by warm cache pass.
    ASSERT_NO_FATAL_FAILURE(verify_fetch(include_vector, /*cold_cache=*/true));
    ASSERT_NO_FATAL_FAILURE(verify_fetch(include_vector, /*cold_cache=*/false));
  }
}

TEST_P(ParquetReadBudgetTest, WideTable140FlushesOptimizeThenImmediateFetch) {
  constexpr int kFields = 48;
  constexpr int kFlushes = 140;

  CollectionSchema schema("wide_140_flushes_fetch");
  schema.set_max_doc_count_per_segment(1000);
  for (int f = 0; f < kFields; ++f) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(f),
                                                   DataType::STRING, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<std::string> pks;
  pks.reserve(kFlushes);
  for (int i = 0; i < kFlushes; ++i) {
    Doc doc;
    const std::string pk = "pk_" + std::to_string(i);
    doc.set_pk(pk);
    for (int f = 0; f < kFields; ++f) {
      std::string val =
          "r" + std::to_string(i) + "_f" + std::to_string(f) + "_";
      val.append(3010 - val.size(), static_cast<char>('a' + (f % 26)));
      doc.set<std::string>("s" + std::to_string(f), std::move(val));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows({std::move(doc)}));
    ASSERT_TRUE(collection_->flush().ok()) << "flush " << i;
    pks.push_back(pk);
  }

  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  ASSERT_TRUE(collection_->optimize().ok());

  // Immediately fetch all 140 wide docs three times under the default 100 MiB
  // memory limit; bounded multi-pass reclamation must reclaim small cached
  // entries instead of failing on Parquet mapping admission.
  for (int attempt = 0; attempt < 3; ++attempt) {
    SCOPED_TRACE("attempt=" + std::to_string(attempt));
    auto res = collection_->fetch(pks);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), static_cast<size_t>(kFlushes));
    for (int i = 0; i < kFlushes; ++i) {
      const auto &doc = res->at(pks[i]);
      ASSERT_NE(doc, nullptr);
      auto s0 = doc->get<std::string>("s0");
      ASSERT_TRUE(s0.has_value());
      EXPECT_EQ(s0->size(), 3010u);
      EXPECT_EQ(s0->rfind("r" + std::to_string(i) + "_f0_", 0), 0u);
    }
  }
}

TEST_P(ParquetReadBudgetTest, MultiColumnBatchFetchAccountsTemporaryTables) {
  constexpr int kRows = 512;
  constexpr int kCols = 12;
  constexpr size_t kStrLen = 2048;

  CollectionSchema schema("multi_col_fetch_budget");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(
      std::make_shared<FieldSchema>("id", DataType::INT32, false));
  for (int c = 0; c < kCols; ++c) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(c),
                                                   DataType::STRING, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<std::string> pks;
  pks.reserve(kRows);
  {
    std::vector<Doc> docs(kRows);
    for (int r = 0; r < kRows; ++r) {
      const std::string pk = "pk_" + std::to_string(r);
      docs[r].set_pk(pk);
      docs[r].set<int32_t>("id", r);
      for (int c = 0; c < kCols; ++c) {
        std::string val =
            "r" + std::to_string(r) + "_c" + std::to_string(c) + "_";
        val.append(kStrLen - val.size(), static_cast<char>('a' + ((r + c) % 26)));
        docs[r].set<std::string>("s" + std::to_string(c), std::move(val));
      }
      pks.push_back(pk);
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  }
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));

  auto verify_under_4mib = [&](bool has_extra) {
    SCOPED_TRACE(has_extra ? "multi_file_after_add_column" : "single_file");
    auto *default_pool = arrow::default_memory_pool();
    auto *managed_pool = detail::parquet_memory_pool();
    for (int attempt = 0; attempt < 2; ++attempt) {
      Pressure pressure(4u << 20);
      ASSERT_TRUE(pressure.active());
      const int64_t def_before = default_pool->total_bytes_allocated();
      const int64_t mgr_before = managed_pool->total_bytes_allocated();
      auto res = collection_->fetch(pks);
      const int64_t def_delta =
          default_pool->total_bytes_allocated() - def_before;
      const int64_t mgr_delta =
          managed_pool->total_bytes_allocated() - mgr_before;
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kRows));
      for (int r = 0; r < kRows; ++r) {
        const auto &doc = res->at(pks[r]);
        ASSERT_NE(doc, nullptr);
        EXPECT_EQ(doc->get<int32_t>("id"), r);
        if (has_extra) {
          EXPECT_EQ(doc->get<int32_t>("extra"), r + 7);
        }
        auto s0 = doc->get<std::string>("s0");
        auto s11 = doc->get<std::string>("s11");
        ASSERT_TRUE(s0.has_value());
        ASSERT_TRUE(s11.has_value());
        EXPECT_EQ(s0->size(), kStrLen);
        EXPECT_EQ(s11->size(), kStrLen);
        EXPECT_EQ(s0->rfind("r" + std::to_string(r) + "_c0_", 0), 0u);
        EXPECT_EQ(s11->rfind("r" + std::to_string(r) + "_c11_", 0), 0u);
      }
      // Temporary Arrow tables must stay in parquet_memory_pool() rather than
      // allocating ~12 MiB (or ~3 MiB post-DDL) in arrow::default_memory_pool().
      EXPECT_LT(def_delta, 64LL << 10);
      EXPECT_GT(mgr_delta, 1LL << 20);
    }
  };

  // 1. Single-file 12-column wide table under 4 MiB headroom.
  ASSERT_NO_FATAL_FAILURE(verify_under_4mib(/*has_extra=*/false));

  // 2. Multi-file layout after add_column under 4 MiB headroom.
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(collection_->add_column(extra, "id + 7").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_under_4mib(/*has_extra=*/true));
}

TEST_P(ParquetReadBudgetTest, BufferedFallbackStringGatherBudget) {
  // Exercise SegmentImpl::fetch_normal's general multi-block + reordered gather
  // path (post-add_column across 2 persisted blocks with unordered rows,
  // STRING + BINARY + LOCAL_ROW_ID columns) to verify no default_memory_pool()
  // escape and clean OOM propagation.
  CollectionSchema schema("buffered_fallback_string_gather");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(
      std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("text", DataType::STRING, false));
  schema.add_field(
      std::make_shared<FieldSchema>("blob", DataType::BINARY, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  constexpr int kPerBlock = 256;
  constexpr size_t kPayloadLen = 2048;
  for (int blk = 0; blk < 2; ++blk) {
    std::vector<Doc> docs(kPerBlock);
    for (int i = 0; i < kPerBlock; ++i) {
      const int id = blk * kPerBlock + i;
      docs[i].set_pk("pk_" + std::to_string(id));
      docs[i].set<int32_t>("id", id);
      std::string txt = "t" + std::to_string(id) + "_";
      txt.append(kPayloadLen - txt.size(), static_cast<char>('a' + (id % 26)));
      std::string bin = "b" + std::to_string(id) + "_";
      bin.append(kPayloadLen - bin.size(), static_cast<char>('A' + (id % 26)));
      docs[i].set<std::string>("text", std::move(txt));
      docs[i].set<std::string>("blob", std::move(bin));
    }
    ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
    ASSERT_TRUE(collection_->flush().ok());
  }
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(collection_->add_column(extra, "id * 2").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Interleave rows across both blocks in reverse order so fetch_normal takes
  // the general multi-block reorder path via Segment::fetch(columns, rows).
  std::vector<int> rows;
  rows.reserve(kPerBlock * 2);
  for (int i = kPerBlock - 1; i >= 0; --i) {
    rows.push_back(kPerBlock + i);
    rows.push_back(i);
  }

  // Close collection before opening the persisted segment directly so RocksDB
  // IDMap has no open lock contention.
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();

  // Open the persisted segment directly via Segment::Open (same path used by
  // SQL/projection callers calling Segment::fetch(columns, rows)).
  auto vm_res = VersionManager::Recovery(path_);
  ASSERT_TRUE(vm_res.has_value()) << vm_res.error().message();
  const auto &persisted =
      vm_res.value()->get_current_version().persisted_segment_metas();
  ASSERT_FALSE(persisted.empty());
  auto seg_schema = std::make_shared<CollectionSchema>(
      vm_res.value()->get_current_version().schema());
  auto id_map = IDMap::CreateAndOpen(
      seg_schema->name(), FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0),
      false, true);
  ASSERT_NE(id_map, nullptr);
  auto del_store = DeleteStore::CreateAndLoad(
      seg_schema->name(),
      FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0));
  ASSERT_NE(del_store, nullptr);
  SegmentOptions seg_opts;
  seg_opts.read_only_ = true;
  seg_opts.enable_mmap_ = false;
  auto seg_res = Segment::Open(path_, *seg_schema, **persisted.begin(), id_map,
                               del_store, vm_res.value(), seg_opts);
  ASSERT_TRUE(seg_res.has_value()) << seg_res.error().message();
  auto seg = seg_res.value();

  const std::vector<std::string> cols{LOCAL_ROW_ID, "id", "extra", "text",
                                      "blob"};
  auto *default_pool = arrow::default_memory_pool();
  auto *managed_pool = detail::parquet_memory_pool();

  // 1. Ample headroom: general multi-block reorder succeeds without leaking
  // ~2 MiB of STRING/BINARY data into arrow::default_memory_pool().
  {
    Pressure pressure(8u << 20);
    ASSERT_TRUE(pressure.active());
    const int64_t def_before = default_pool->total_bytes_allocated();
    const int64_t mgr_before = managed_pool->total_bytes_allocated();
    auto tbl_res = seg->fetch(cols, rows);
    const int64_t def_delta =
        default_pool->total_bytes_allocated() - def_before;
    const int64_t mgr_delta =
        managed_pool->total_bytes_allocated() - mgr_before;
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().ToString();
    auto tbl = std::move(*tbl_res);
    ASSERT_NE(tbl, nullptr);
    ASSERT_EQ(tbl->num_rows(), static_cast<int64_t>(rows.size()));
    auto row_ids =
        std::static_pointer_cast<arrow::UInt64Array>(tbl->column(0)->chunk(0));
    auto ids =
        std::static_pointer_cast<arrow::Int32Array>(tbl->column(1)->chunk(0));
    auto extras =
        std::static_pointer_cast<arrow::Int32Array>(tbl->column(2)->chunk(0));
    auto texts =
        std::static_pointer_cast<arrow::StringArray>(tbl->column(3)->chunk(0));
    auto blobs =
        std::static_pointer_cast<arrow::BinaryArray>(tbl->column(4)->chunk(0));
    for (size_t i = 0; i < rows.size(); ++i) {
      const int id = rows[i];
      EXPECT_EQ(row_ids->Value(static_cast<int64_t>(i)),
                static_cast<uint64_t>(id));
      EXPECT_EQ(ids->Value(static_cast<int64_t>(i)), id);
      EXPECT_EQ(extras->Value(static_cast<int64_t>(i)), id * 2);
      EXPECT_EQ(texts->GetString(static_cast<int64_t>(i)).rfind(
                    "t" + std::to_string(id) + "_", 0),
                0u);
      EXPECT_EQ(blobs->GetString(static_cast<int64_t>(i)).rfind(
                    "b" + std::to_string(id) + "_", 0),
                0u);
    }
    EXPECT_LT(def_delta, 64LL << 10);
    EXPECT_GT(mgr_delta, 1LL << 20);
  }

  // 2. Tight headroom (512 KiB < 2 MiB output): budgeted array-slice builder
  // refuses cleanly with OutOfMemory rather than silently bypassing the budget.
  {
    Pressure pressure(512u << 10);
    ASSERT_TRUE(pressure.active());
    auto tbl_res = seg->fetch(cols, rows);
    EXPECT_TRUE(tbl_res.status().IsOutOfMemory())
        << tbl_res.status().ToString();
  }
}

TEST_P(ParquetReadBudgetTest, UnpublishedSnapshotArtifactDoesNotBlockReopenDdl) {
  CollectionSchema schema("reopen_ddl_orphan_snapshot");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> docs(32);
  for (int i = 0; i < 32; ++i) {
    docs[i].set_pk("pk_" + std::to_string(i));
    docs[i].set<int32_t>("value", i);
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());

  // Seal segment 0 via an indexed add_column so segment 0 is a persisted
  // segment opened with read_only_=true on subsequent writable opens.
  auto seed_idx = std::make_shared<FieldSchema>(
      "seed_idx", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true));
  ASSERT_TRUE(collection_->add_column(seed_idx, "value", {1}).ok());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();

  // Helper: run a real Segment::add_column Prepare on persisted segment 0 and
  // disarm its cleanup without committing the manifest, simulating a crash
  // right after Prepare leaves scalar.index.<id>.rocksdb on disk.
  auto simulate_interrupted_prepare = [&](const std::string &col_name) {
    auto vm_res = VersionManager::Recovery(path_);
    ASSERT_TRUE(vm_res.has_value()) << vm_res.error().message();
    const auto &persisted =
        vm_res.value()->get_current_version().persisted_segment_metas();
    ASSERT_FALSE(persisted.empty());
    auto seg_meta = *persisted.begin();
    auto seg_schema = vm_res.value()->get_current_version().schema();
    auto id_map = IDMap::CreateAndOpen(
        seg_schema.name(), FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0),
        false, true);
    ASSERT_NE(id_map, nullptr);
    auto del_store = DeleteStore::CreateAndLoad(
        seg_schema.name(),
        FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0));
    ASSERT_NE(del_store, nullptr);
    SegmentOptions seg_opts;
    seg_opts.read_only_ = true;
    seg_opts.enable_mmap_ = false;
    auto seg_res = Segment::Open(path_, seg_schema, *seg_meta, id_map,
                                 del_store, vm_res.value(), seg_opts);
    ASSERT_TRUE(seg_res.has_value()) << seg_res.error().message();

    Segment::PreparedColumnChange prepared;
    auto orphan_col = std::make_shared<FieldSchema>(
        col_name, DataType::INT32, true,
        std::make_shared<InvertIndexParams>(true));
    auto s = seg_res.value()->add_column(orphan_col, "value + 1", {1},
                                         &prepared);
    ASSERT_TRUE(s.ok()) << s.message();
    // Keep the prepared artifacts on disk while leaving the manifest unchanged.
    if (prepared.disarm) prepared.disarm();
  };

  // Two consecutive interrupted prepares + Collection::Open retries: each
  // reopen's VERY FIRST add_column must advance past the disk artifact and
  // succeed immediately.
  for (int round = 0; round < 2; ++round) {
    SCOPED_TRACE("round=" + std::to_string(round));
    ASSERT_NO_FATAL_FAILURE(
        simulate_interrupted_prepare("crashed_" + std::to_string(round)));

    auto opened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = opened.value();

    const std::string col = "recovered_" + std::to_string(round);
    auto field = std::make_shared<FieldSchema>(
        col, DataType::INT32, true, std::make_shared<InvertIndexParams>(true));
    auto s = collection_->add_column(field, "value + 10", {1});
    ASSERT_TRUE(s.ok()) << s.message();

    SearchQuery q;
    q.topk_ = 8;
    q.filter_ = col + " = 25";
    q.output_fields_ = std::vector<std::string>{"value", col};
    auto res = collection_->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0]->pk(), "pk_15");
    EXPECT_EQ((*res)[0]->get<int32_t>(col), 25);

    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }

  // Verify non-Zvec and overflow filenames are ignored, while UINT32_MAX - 1
  // and UINT32_MAX boundaries refuse cleanly without wrapping around to 0.
  const std::string seg0_dir = FileHelper::MakeSegmentPath(path_, 0);
  const std::string ignored_non_zvec = seg0_dir + "/notes.4294967295.txt";
  const std::string ignored_overflow =
      seg0_dir + "/scalar.index.4294967296.rocksdb";
  {
    std::ofstream out(ignored_non_zvec);
    out << "ignore";
  }
  ASSERT_TRUE(FileHelper::CreateDirectory(ignored_overflow));
  {
    auto opened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = opened.value();
    auto ok_field = std::make_shared<FieldSchema>("after_ignored",
                                                  DataType::INT32, true);
    ASSERT_TRUE(collection_->add_column(ok_field, "value", {1}).ok());
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }
  FileHelper::RemoveFile(ignored_non_zvec);
  FileHelper::RemoveDirectory(ignored_overflow);

  // Boundary 1: UINT32_MAX - 1 on disk. Indexed add_column needs 2 IDs
  // (parquet gets UINT32_MAX, invert index exhausts without wrapping to 0).
  const std::string near_max_dir =
      seg0_dir + "/scalar.index.4294967294.rocksdb";
  ASSERT_TRUE(FileHelper::CreateDirectory(near_max_dir));
  {
    auto opened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = opened.value();
    auto exhaust_field = std::make_shared<FieldSchema>(
        "near_max_idx", DataType::INT32, true,
        std::make_shared<InvertIndexParams>(true));
    auto s = collection_->add_column(exhaust_field, "value", {1});
    EXPECT_EQ(s.code(), StatusCode::INTERNAL_ERROR) << s.message();
    // Must not have clobbered block 0 or corrupted existing rows.
    auto rows = collection_->fetch({"pk_0", "pk_31"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    EXPECT_EQ(rows->at("pk_0")->get<int32_t>("value"), 0);
    EXPECT_EQ(rows->at("pk_31")->get<int32_t>("value"), 31);
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }
  FileHelper::RemoveDirectory(near_max_dir);

  // Boundary 2: UINT32_MAX on disk. Open still succeeds so committed data stays
  // readable, and both add_column and create_index fail cleanly with
  // INTERNAL_ERROR (never throwing std::overflow_error), leave committed data
  // and manifest intact, and allow subsequent reopen.
  const std::string max_dir = seg0_dir + "/scalar.index.4294967295.rocksdb";
  ASSERT_TRUE(FileHelper::CreateDirectory(max_dir));
  {
    auto opened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = opened.value();
    auto rows = collection_->fetch({"pk_0", "pk_31"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    EXPECT_EQ(rows->at("pk_0")->get<int32_t>("value"), 0);

    Status add_status;
    EXPECT_NO_THROW({
      auto fail_field =
          std::make_shared<FieldSchema>("at_max_col", DataType::INT32, true);
      add_status = collection_->add_column(fail_field, "value", {1});
    });
    EXPECT_EQ(add_status.code(), StatusCode::INTERNAL_ERROR)
        << add_status.message();

    // Rebuilding/creating a scalar index on an existing column must also return
    // INTERNAL_ERROR instead of throwing std::overflow_error.
    Status idx_status;
    EXPECT_NO_THROW({
      idx_status = collection_->create_index(
          "value", std::make_shared<InvertIndexParams>(false));
    });
    EXPECT_EQ(idx_status.code(), StatusCode::INTERNAL_ERROR)
        << idx_status.message();

    // Original data must remain readable and manifest unchanged across reopen.
    auto rows_after = collection_->fetch({"pk_0", "pk_31"});
    ASSERT_TRUE(rows_after.has_value()) << rows_after.error().message();
    EXPECT_EQ(rows_after->at("pk_0")->get<int32_t>("value"), 0);
    EXPECT_EQ(rows_after->at("pk_31")->get<int32_t>("value"), 31);
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();

    auto reopened = Collection::Open(path_, CollectionOptions{false, false});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    collection_ = reopened.value();
    auto rows_reopened = collection_->fetch({"pk_0", "pk_31"});
    ASSERT_TRUE(rows_reopened.has_value()) << rows_reopened.error().message();
    EXPECT_EQ(rows_reopened->at("pk_0")->get<int32_t>("value"), 0);
    EXPECT_EQ(rows_reopened->at("pk_31")->get<int32_t>("value"), 31);
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }
  FileHelper::RemoveDirectory(max_dir);
}

TEST_P(ParquetReadBudgetTest,
       DirectoryScanMidIterationFailureDoesNotPublishPartialMaxId) {
  // Mirrors C++ std::filesystem::directory_iterator::increment(ec) semantics:
  // when increment(ec) fails mid-traversal, `ec` is set AND the iterator
  // becomes equal to `end` so any in-loop `if (ec)` check would be skipped.
  struct FakeEntry {
    std::filesystem::path p;
    const std::filesystem::path &path() const {
      return p;
    }
  };
  class FailingDirectoryIterator {
   public:
    FailingDirectoryIterator() = default;
    FailingDirectoryIterator(std::vector<FakeEntry> entries,
                             size_t fail_on_step)
        : entries_(std::move(entries)), fail_on_step_(fail_on_step) {}

    bool operator!=(const FailingDirectoryIterator &other) const {
      return is_end() != other.is_end() ||
             (!is_end() && index_ != other.index_);
    }
    const FakeEntry *operator->() const {
      return &entries_[index_];
    }
    FailingDirectoryIterator &increment(std::error_code &ec) {
      ++index_;
      if (index_ == fail_on_step_) {
        ec = std::make_error_code(std::errc::io_error);
        // C++ standard requires turning the iterator into the end iterator.
        index_ = entries_.size();
      } else {
        ec.clear();
      }
      return *this;
    }

   private:
    bool is_end() const {
      return index_ >= entries_.size();
    }
    std::vector<FakeEntry> entries_;
    size_t index_{0};
    size_t fail_on_step_{std::numeric_limits<size_t>::max()};
  };

  // 1. Mid-iteration I/O error before reaching the highest block ID (99):
  // must return INTERNAL_ERROR and leave max_block_id untouched.
  {
    std::vector<FakeEntry> entries{
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.index.3.rocksdb")},
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.index.99.rocksdb")},
    };
    FailingDirectoryIterator it(entries, /*fail_on_step=*/1);
    FailingDirectoryIterator end;
    std::error_code ec;
    BlockID max_id = 1;
    auto s = segment_detail::ScanMaxZvecBlockIdFromIterator(it, end, ec,
                                                            &max_id);
    EXPECT_EQ(s.code(), StatusCode::INTERNAL_ERROR) << s.message();
    EXPECT_EQ(max_id, 1u);
  }

  // 2. Initial directory-open error must return INTERNAL_ERROR and preserve
  // max_block_id.
  {
    FailingDirectoryIterator end;
    std::error_code ec = std::make_error_code(std::errc::permission_denied);
    BlockID max_id = 5;
    auto s = segment_detail::ScanMaxZvecBlockIdFromIterator(end, end, ec,
                                                            &max_id);
    EXPECT_EQ(s.code(), StatusCode::INTERNAL_ERROR) << s.message();
    EXPECT_EQ(max_id, 5u);
  }

  // 3. Full traversal over UTF-8 non-ASCII paths succeeds and advances max_id.
  {
    std::vector<FakeEntry> entries{
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.3.parquet")},
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.index.42.rocksdb")},
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.index.rocksdb")},
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.parquet")},
        {ailego::FileHelper::PathFromUtf8("中文目录/scalar.ipc")},
        {ailego::FileHelper::PathFromUtf8("中文目录/fts.rocksdb")},
        {ailego::FileHelper::PathFromUtf8("中文目录/.wal")},
        {ailego::FileHelper::PathFromUtf8("中文目录/ignore_me.txt")},
    };
    FailingDirectoryIterator it(entries,
                                /*fail_on_step=*/std::numeric_limits<size_t>::max());
    FailingDirectoryIterator end;
    std::error_code ec;
    BlockID max_id = 1;
    auto s = segment_detail::ScanMaxZvecBlockIdFromIterator(it, end, ec,
                                                            &max_id);
    ASSERT_TRUE(s.ok()) << s.message();
    EXPECT_EQ(max_id, 42u);
  }
}

TEST_P(ParquetReadBudgetTest, SingleRowNineFilesScanReleasesFooterPinAtFinalBatch) {
  // 9 separate single-row flushed Parquet files (~10 KiB footer each).
  // Releasing reader_'s FooterPin right on the final row group (instead of
  // waiting for the extra EOF ReadNext() call) keeps footer memory O(1) across
  // sequential files even under 24 KiB and 80 KiB headroom.
  CollectionSchema schema("nine_single_row_files");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("tag", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  constexpr int kFiles = 9;
  for (int i = 0; i < kFiles; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    d.set<int32_t>("id", i);
    d.set<std::string>("tag", "row_" + std::to_string(i));
    ASSERT_NO_FATAL_FAILURE(insert_rows({std::move(d)}));
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  for (size_t headroom : {size_t{24u << 10}, size_t{80u << 10}}) {
    SCOPED_TRACE("headroom=" + std::to_string(headroom));
    Pressure pressure(headroom);
    ASSERT_TRUE(pressure.active());
    auto iter_res = collection_->create_iterator();
    ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message();
    auto iter = iter_res.value();
    std::vector<int32_t> seen;
    while (true) {
      auto next = iter->next();
      ASSERT_TRUE(next.has_value()) << next.error().message();
      if (!next.value()) break;
      const int32_t id = next.value()->get<int32_t>("id").value();
      EXPECT_EQ(next.value()->get<std::string>("tag").value(),
                "row_" + std::to_string(id));
      seen.push_back(id);
    }
    std::sort(seen.begin(), seen.end());
    ASSERT_EQ(seen.size(), static_cast<size_t>(kFiles));
    for (int i = 0; i < kFiles; ++i) {
      EXPECT_EQ(seen[i], i);
    }
  }
}

TEST_P(ParquetReadBudgetTest, FixedFooterRefusalDoesNotAmplifyWithKeyCount) {
  // When remaining headroom is smaller than a single Parquet footer (< 8 KiB),
  // both 512-key batch fetch and 1-key fetch must fail after ONE footer
  // refusal instead of retrying across chunk halving and read_selected.
  CollectionSchema schema("fixed_footer_refusal");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  constexpr int kRows = 512;
  std::vector<Doc> docs(kRows);
  std::vector<std::string> pks;
  pks.reserve(kRows);
  for (int i = 0; i < kRows; ++i) {
    const std::string pk = "pk_" + std::to_string(i);
    pks.push_back(pk);
    docs[i].set_pk(pk);
    docs[i].set<int32_t>("id", i);
    docs[i].set<std::string>("payload", "val_" + std::to_string(i));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  Pressure pressure(4u << 10);
  ASSERT_TRUE(pressure.active());

  probe_->footer_refusals.store(0, std::memory_order_relaxed);
  auto batch_res = collection_->fetch(pks);
  ASSERT_FALSE(batch_res.has_value());
  EXPECT_EQ(batch_res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << batch_res.error().message();
  EXPECT_EQ(probe_->footer_refusals.load(), 1);

  probe_->footer_refusals.store(0, std::memory_order_relaxed);
  auto single_res = collection_->fetch({pks[0]});
  ASSERT_FALSE(single_res.has_value());
  EXPECT_EQ(single_res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
      << single_res.error().message();
  EXPECT_EQ(probe_->footer_refusals.load(), 1);
}

TEST_P(ParquetReadBudgetTest, FooterRefusalRecoversAfterChunkReduction) {
  // Verify SegmentImpl::fetch_batch_result does not treat a footer refusal as
  // unconditionally fatal when budget becomes sufficient (>= footer_bytes)
  // after unwinding the failed chunk (e.g., staging buffers or transient
  // concurrent pressure released): it halves chunk_size and succeeds with
  // exact row values after a single footer refusal.
  constexpr int kRows = 64;
  CollectionSchema schema("recoverable_footer_refusal");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> docs(kRows);
  std::vector<std::string> pks;
  pks.reserve(kRows);
  for (int r = 0; r < kRows; ++r) {
    const std::string pk = "pk_" + std::to_string(r);
    pks.push_back(pk);
    docs[r].set_pk(pk);
    docs[r].set<int32_t>("id", r);
    docs[r].set<std::string>("payload",
                             "row_" + std::to_string(r) + "_" +
                                 std::string(256, static_cast<char>('a' + (r % 26))));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Hold transient external pressure leaving only 4 KiB (< 8 KiB footer
  // overhead) so chunk=64 hits ParquetFooterBudgetDetail once; release that
  // transient pressure upon the refusal so fetch_batch_result observes
  // available() >= footer_bytes, halves chunk_size, and recovers cleanly.
  Pressure baseline(4u << 20);
  ASSERT_TRUE(baseline.active());
  auto &mem = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kTightHeadroom = 4u << 10;
  const size_t avail = mem.available();
  ASSERT_GT(avail, kTightHeadroom);
  const size_t transient_bytes = avail - kTightHeadroom;
  ASSERT_TRUE(mem.try_charge_external(transient_bytes));
  std::atomic<size_t> held_transient{transient_bytes};
  auto release_transient = ailego::ScopeGuard::Make([&] {
    {
      std::lock_guard<std::mutex> lock(probe_->mutex);
      probe_->on_footer_refusal = nullptr;
    }
    const size_t rem = held_transient.exchange(0, std::memory_order_acq_rel);
    if (rem > 0) mem.release_external(rem);
  });
  {
    std::lock_guard<std::mutex> lock(probe_->mutex);
    probe_->on_footer_refusal = [&] {
      const size_t rem = held_transient.exchange(0, std::memory_order_acq_rel);
      if (rem > 0) mem.release_external(rem);
    };
  }

  probe_->footer_refusals.store(0, std::memory_order_relaxed);
  auto res = collection_->fetch(pks);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res->size(), static_cast<size_t>(kRows));
  EXPECT_EQ(probe_->footer_refusals.load(), 1);
  for (int r = 0; r < kRows; ++r) {
    auto it = res->find(pks[r]);
    ASSERT_NE(it, res->end());
    EXPECT_EQ(it->second->get<int32_t>("id"), r);
    const std::string val = it->second->get<std::string>("payload").value();
    EXPECT_EQ(val.rfind("row_" + std::to_string(r) + "_", 0), 0u);
  }
}

TEST_P(ParquetReadBudgetTest,
       BatchFetchFallsBackToSingleRowMaterializationUnderTightBudget) {
  // Reproduces R8-F3: 2 rows, 12 STRING columns x 16 KiB (192 KiB/row) under
  // 256 KiB headroom. A single-row Arrow Table needs all 12 columns live at
  // once (> 256 KiB with decode/staging overhead), whereas single-doc
  // materialization reads one column at a time. Batch fetch must never fail
  // on rows that single-key fetch can materialize.
  constexpr int kCols = 12;
  constexpr size_t kColLen = 16u << 10;
  CollectionSchema schema("batch_fetch_single_row_fallback");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  for (int c = 0; c < kCols; ++c) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(c),
                                                   DataType::STRING, false));
  }
  schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  auto make_val = [&](const std::string &pk, int col) {
    std::string v = pk + "_c" + std::to_string(col) + "_";
    v.append(kColLen - v.size(), static_cast<char>('a' + (col % 26)));
    return v;
  };
  std::vector<Doc> docs(2);
  const std::vector<std::string> base_pks = {"p", "q"};
  for (int i = 0; i < 2; ++i) {
    docs[i].set_pk(base_pks[i]);
    docs[i].set<int32_t>("id", i + 10);
    for (int c = 0; c < kCols; ++c) {
      docs[i].set<std::string>("s" + std::to_string(c),
                               make_val(base_pks[i], c));
    }
    docs[i].set<std::vector<float>>(
        "vec", {static_cast<float>(i + 1), 2.0f, 3.0f, 4.0f});
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto verify_doc = [&](const Doc::Ptr &doc, const std::string &pk, int idx,
                        bool expect_extra) {
    ASSERT_NE(doc, nullptr) << "missing doc for " << pk;
    EXPECT_EQ(doc->pk(), pk);
    EXPECT_EQ(doc->get<int32_t>("id"), idx + 10);
    for (int c = 0; c < kCols; ++c) {
      auto val = doc->get<std::string>("s" + std::to_string(c));
      ASSERT_TRUE(val.has_value());
      EXPECT_EQ(*val, make_val(pk, c));
    }
    auto vec = doc->get<std::vector<float>>("vec");
    ASSERT_TRUE(vec.has_value());
    ASSERT_EQ(vec->size(), 4u);
    EXPECT_FLOAT_EQ((*vec)[0], static_cast<float>(idx + 1));
    if (expect_extra) {
      EXPECT_EQ(doc->get<int32_t>("extra"), (idx + 10) * 3);
    }
  };

  auto *default_pool = arrow::default_memory_pool();
  auto check_all_patterns = [&](bool expect_extra) {
    for (const std::vector<std::string> &req :
         std::vector<std::vector<std::string>>{
             {"p"}, {"q"}, {"p", "q"}, {"q", "p"}, {"p", "q", "p", "missing"}}) {
      Pressure pressure(256u << 10);
      ASSERT_TRUE(pressure.active());
      const int64_t def_before = default_pool->total_bytes_allocated();
      auto res = collection_->fetch(req);
      const int64_t def_delta =
          default_pool->total_bytes_allocated() - def_before;
      ASSERT_TRUE(res.has_value()) << res.error().message();
      for (const auto &pk : req) {
        if (pk == "missing") {
          auto it = res->find("missing");
          EXPECT_TRUE(it == res->end() || it->second == nullptr);
        } else {
          auto it = res->find(pk);
          ASSERT_NE(it, res->end());
          verify_doc(it->second, pk, pk == "p" ? 0 : 1, expect_extra);
        }
      }
      // Single-row fallback must not escape any Arrow buffers into
      // arrow::default_memory_pool().
      EXPECT_EQ(def_delta, 0);
    }

    // Fixed footer refusal (< 8 KiB) must still fail immediately on 1 attempt
    // without entering the single-row fallback loop.
    {
      Pressure pressure(4u << 10);
      ASSERT_TRUE(pressure.active());
      probe_->footer_refusals.store(0, std::memory_order_relaxed);
      auto res = collection_->fetch({"p", "q"});
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << res.error().message();
      EXPECT_EQ(probe_->footer_refusals.load(), 1);
    }
  };

  // 1. Single-file layout (exercises fetch_direct_doc_unsafe + vector fill).
  ASSERT_NO_FATAL_FAILURE(check_all_patterns(/*expect_extra=*/false));

  // 2. Multi-file layout after add_column (exercises multi-file direct-to-Doc
  //    fetch_doc_fields_result + vector fill under 160/256 KiB headroom).
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(collection_->add_column(extra, "id * 3").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_all_patterns(/*expect_extra=*/true));
}

TEST_P(ParquetReadBudgetTest,
       MultiFileArrayAndStringSingleRowFallbackZeroDefaultPool) {
  // Reproduces R9-F6: 2 rows x 12 ARRAY_INT32 (4096 elems = 16 KiB each =>
  // 192 KiB/row) + ARRAY_STRING + STRING, before and after add_column. Both
  // single-file and post-add_column multi-file layouts must materialize
  // column-by-column directly into Doc with 0 bytes allocated in
  // arrow::default_memory_pool() under 160 KiB, 256 KiB, and 1024 KiB.
  constexpr int kArrayCols = 12;
  constexpr int kElems = 4096;
  CollectionSchema schema("multi_file_array_fallback");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>("id", DataType::INT32, false));
  for (int c = 0; c < kArrayCols; ++c) {
    schema.add_field(std::make_shared<FieldSchema>("a" + std::to_string(c),
                                                   DataType::ARRAY_INT32,
                                                   false));
  }
  schema.add_field(
      std::make_shared<FieldSchema>("tags", DataType::ARRAY_STRING, false));
  schema.add_field(
      std::make_shared<FieldSchema>("note", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  const std::vector<std::string> base_pks = {"p", "q"};
  std::vector<Doc> docs(2);
  for (int r = 0; r < 2; ++r) {
    docs[r].set_pk(base_pks[r]);
    docs[r].set<int32_t>("id", r + 100);
    for (int c = 0; c < kArrayCols; ++c) {
      std::vector<int32_t> vals(kElems);
      for (int e = 0; e < kElems; ++e) {
        vals[e] = r * 1000 + c * 100 + (e % 17);
      }
      docs[r].set<std::vector<int32_t>>("a" + std::to_string(c),
                                        std::move(vals));
    }
    docs[r].set<std::vector<std::string>>("tags",
                                          {base_pks[r] + "_t0", base_pks[r] + "_t1"});
    docs[r].set<std::string>("note", base_pks[r] + "_note");
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto *default_pool = arrow::default_memory_pool();
  auto verify_all = [&](bool expect_extra) {
    for (size_t headroom :
         {size_t{160u << 10}, size_t{256u << 10}, size_t{1024u << 10}}) {
      for (const std::vector<std::string> &req :
           std::vector<std::vector<std::string>>{
               {"p"}, {"p", "q"}, {"q", "p"}, {"p", "q", "p"}}) {
        SCOPED_TRACE("extra=" + std::to_string(expect_extra) +
                     " headroom=" + std::to_string(headroom) +
                     " req_size=" + std::to_string(req.size()));
        Pressure pressure(headroom);
        ASSERT_TRUE(pressure.active());
        const int64_t def_total_before = default_pool->total_bytes_allocated();
        const int64_t def_live_before = default_pool->bytes_allocated();
        auto res = collection_->fetch(req);
        const int64_t def_total_delta =
            default_pool->total_bytes_allocated() - def_total_before;
        const int64_t def_live_delta =
            default_pool->bytes_allocated() - def_live_before;
        ASSERT_TRUE(res.has_value()) << res.error().message();
        EXPECT_EQ(def_total_delta, 0);
        EXPECT_EQ(def_live_delta, 0);
        for (const auto &pk : req) {
          const int r = (pk == "p") ? 0 : 1;
          auto it = res->find(pk);
          ASSERT_NE(it, res->end());
          ASSERT_NE(it->second, nullptr);
          EXPECT_EQ(it->second->get<int32_t>("id"), r + 100);
          for (int c = 0; c < kArrayCols; ++c) {
            auto arr =
                it->second->get<std::vector<int32_t>>("a" + std::to_string(c));
            ASSERT_TRUE(arr.has_value());
            ASSERT_EQ(arr->size(), static_cast<size_t>(kElems));
            EXPECT_EQ((*arr)[0], r * 1000 + c * 100);
            EXPECT_EQ((*arr)[kElems - 1],
                      r * 1000 + c * 100 + ((kElems - 1) % 17));
          }
          auto tags = it->second->get<std::vector<std::string>>("tags");
          ASSERT_TRUE(tags.has_value());
          ASSERT_EQ(tags->size(), 2u);
          EXPECT_EQ((*tags)[0], pk + "_t0");
          EXPECT_EQ((*tags)[1], pk + "_t1");
          auto note = it->second->get<std::string>("note");
          ASSERT_TRUE(note.has_value());
          EXPECT_EQ(*note, pk + "_note");
          if (expect_extra) {
            EXPECT_EQ(it->second->get<int32_t>("extra"), (r + 100) * 2);
          }
        }
      }
    }
    // Fixed footer refusal (< 8 KiB) must still fail on 1 attempt.
    {
      Pressure pressure(4u << 10);
      ASSERT_TRUE(pressure.active());
      probe_->footer_refusals.store(0, std::memory_order_relaxed);
      auto res = collection_->fetch({"p", "q"});
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << res.error().message();
      EXPECT_EQ(probe_->footer_refusals.load(), 1);
    }
  };

  ASSERT_NO_FATAL_FAILURE(verify_all(/*expect_extra=*/false));
  ASSERT_NO_FATAL_FAILURE(reopen(/*read_only=*/false));
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(collection_->add_column(extra, "id * 2").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(verify_all(/*expect_extra=*/true));
}

TEST_P(ParquetReadBudgetTest, WritingSegmentBlockIdExhaustionPreservesWalRecovery) {
  // Reproduces R9-F7 across all writing-segment block ID exhaustion boundaries:
  // 1. UINT32_MAX on disk (0 IDs left) with vector schema: insert/update/upsert
  //    fail cleanly BEFORE appending WAL, leaving flush/close/reopen intact.
  // 2. UINT32_MAX - 1 on disk (1 ID left) with Flat vector schema (needs 2:
  //    1 vector + 1 next writing block): insert/update/upsert fail cleanly
  //    BEFORE WAL so flush/close/reopen never breaks.
  // 3. UINT32_MAX - 2 on disk (2 IDs left) with quantized HNSW+FP16 schema
  //    (needs 3: 1 raw vector + 1 quant vector + 1 next writing block):
  //    insert/update/upsert fail cleanly BEFORE WAL.
  // 4. Scalar-only schema at UINT32_MAX - 1 (1 ID left == 1 needed): insert +
  //    flush + close succeed, then next insert at UINT32_MAX fails cleanly
  //    before WAL while reopens stay healthy.
  // 5. Real crash-before-flush (std::_Exit(0) without flush/close) at the exact
  //    last valid writing batch (UINT32_MAX - 2 for Flat, UINT32_MAX - 3 for
  //    HNSW+FP16): read-only open requires WAL recovery (FAILED_PRECONDITION),
  //    writable open reclaims unpublished .proxima crash residue, replays WAL,
  //    and flushes cleanly using the reserved next writing block ID.
  enum class SchemaKind { kScalarOnly, kFlatVector, kQuantizedHnsw };

  auto make_schema = [](SchemaKind kind, const std::string &name) {
    CollectionSchema schema(name);
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    if (kind == SchemaKind::kFlatVector) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 4, false,
          std::make_shared<FlatIndexParams>(MetricType::L2)));
    } else if (kind == SchemaKind::kQuantizedHnsw) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 4, false,
          std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100,
                                            QuantizeType::FP16)));
    }
    return schema;
  };

  auto make_doc = [](SchemaKind kind, const std::string &pk, int32_t value) {
    Doc doc;
    doc.set_pk(pk);
    doc.set<int32_t>("value", value);
    if (kind != SchemaKind::kScalarOnly) {
      doc.set<std::vector<float>>(
          "vec", {static_cast<float>(value), 1.0f, 2.0f, 3.0f});
    }
    return doc;
  };

  auto verify_docs = [](const Collection::Ptr &col, SchemaKind kind,
                        const std::vector<std::pair<std::string, int32_t>> &exp) {
    std::vector<std::string> pks;
    pks.reserve(exp.size());
    for (const auto &[pk, _] : exp) pks.push_back(pk);
    auto fetched = col->fetch(pks);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched->size(), exp.size());
    for (const auto &[pk, val] : exp) {
      auto it = fetched->find(pk);
      ASSERT_NE(it, fetched->end());
      ASSERT_NE(it->second, nullptr);
      EXPECT_EQ(it->second->get<int32_t>("value"), val);
      if (kind != SchemaKind::kScalarOnly) {
        auto vec = it->second->get<std::vector<float>>("vec");
        ASSERT_TRUE(vec.has_value());
        ASSERT_EQ(vec->size(), 4u);
        EXPECT_FLOAT_EQ((*vec)[0], static_cast<float>(val));
      }
    }
  };

  auto verify_reopens = [&](const std::string &dir, SchemaKind kind,
                            const std::vector<std::pair<std::string, int32_t>> &exp) {
    for (int i = 0; i < 2; ++i) {
      auto rw = Collection::Open(dir, CollectionOptions{false, false});
      ASSERT_TRUE(rw.has_value()) << "rw reopen " << i << ": "
                                  << rw.error().message();
      ASSERT_NO_FATAL_FAILURE(verify_docs(rw.value(), kind, exp));
      ASSERT_TRUE(rw.value()->close().ok());
    }
    auto ro = Collection::Open(dir, CollectionOptions{true, false});
    ASSERT_TRUE(ro.has_value()) << "ro reopen: " << ro.error().message();
    ASSERT_NO_FATAL_FAILURE(verify_docs(ro.value(), kind, exp));
    ASSERT_TRUE(ro.value()->close().ok());
  };

  auto expect_write_exhausted_preserves_recovery =
      [&](const std::string &sub_name, SchemaKind kind, uint32_t marker_id) {
        SCOPED_TRACE(sub_name + " marker=" + std::to_string(marker_id));
        const std::string dir = path_ + "_" + sub_name;
        FileHelper::RemoveDirectory(dir);
        AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });
        {
          auto created = Collection::CreateAndOpen(
              dir, make_schema(kind, sub_name), CollectionOptions{false, false});
          ASSERT_TRUE(created.has_value()) << created.error().message();
          std::vector<Doc> seed{make_doc(kind, "pk_0", 10)};
          auto ins = created.value()->insert(seed);
          ASSERT_TRUE(ins.has_value()) << ins.error().message();
          ASSERT_EQ(ins->size(), 1u);
          ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
          ASSERT_TRUE(created.value()->flush().ok());
          ASSERT_TRUE(created.value()->close().ok());
        }

        const std::string marker =
            dir + "/0/scalar.index." + std::to_string(marker_id) + ".rocksdb";
        ASSERT_TRUE(FileHelper::CreateDirectory(marker));

        {
          auto opened = Collection::Open(dir, CollectionOptions{false, false});
          ASSERT_TRUE(opened.has_value()) << opened.error().message();
          auto col = opened.value();
          ASSERT_NO_FATAL_FAILURE(verify_docs(col, kind, {{"pk_0", 10}}));

          std::vector<Doc> ins_docs{make_doc(kind, "pk_ins", 20)};
          auto ins = col->insert(ins_docs);
          ASSERT_TRUE(ins.has_value()) << ins.error().message();
          ASSERT_EQ(ins->size(), 1u);
          EXPECT_EQ((*ins)[0].code(), StatusCode::INTERNAL_ERROR)
              << (*ins)[0].message();

          std::vector<Doc> upd_docs{make_doc(kind, "pk_0", 99)};
          auto upd = col->update(upd_docs);
          ASSERT_TRUE(upd.has_value()) << upd.error().message();
          ASSERT_EQ(upd->size(), 1u);
          EXPECT_EQ((*upd)[0].code(), StatusCode::INTERNAL_ERROR)
              << (*upd)[0].message();

          std::vector<Doc> ups_new{make_doc(kind, "pk_ups", 30)};
          auto ups = col->upsert(ups_new);
          ASSERT_TRUE(ups.has_value()) << ups.error().message();
          ASSERT_EQ(ups->size(), 1u);
          EXPECT_EQ((*ups)[0].code(), StatusCode::INTERNAL_ERROR)
              << (*ups)[0].message();

          std::vector<Doc> ups_existing{make_doc(kind, "pk_0", 88)};
          auto ups2 = col->upsert(ups_existing);
          ASSERT_TRUE(ups2.has_value()) << ups2.error().message();
          ASSERT_EQ(ups2->size(), 1u);
          EXPECT_EQ((*ups2)[0].code(), StatusCode::INTERNAL_ERROR)
              << (*ups2)[0].message();

          ASSERT_TRUE(col->flush().ok());
          ASSERT_TRUE(col->close().ok());
        }

        ASSERT_NO_FATAL_FAILURE(verify_reopens(dir, kind, {{"pk_0", 10}}));
      };

  // Cases 1, 2, 3: insufficient headroom for writing lifecycle -> rejected
  // before WAL append, keeping flush/close/reopen completely healthy.
  ASSERT_NO_FATAL_FAILURE(expect_write_exhausted_preserves_recovery(
      "flat_at_max", SchemaKind::kFlatVector,
      std::numeric_limits<uint32_t>::max()));
  ASSERT_NO_FATAL_FAILURE(expect_write_exhausted_preserves_recovery(
      "flat_at_max_minus_1", SchemaKind::kFlatVector,
      std::numeric_limits<uint32_t>::max() - 1));
  ASSERT_NO_FATAL_FAILURE(expect_write_exhausted_preserves_recovery(
      "quant_at_max_minus_2", SchemaKind::kQuantizedHnsw,
      std::numeric_limits<uint32_t>::max() - 2));

  // Case 4: Scalar-only schema at UINT32_MAX - 1 (exact 1 ID left == 1 needed).
  {
    const std::string dir = path_ + "_scalar_exact";
    FileHelper::RemoveDirectory(dir);
    AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });
    {
      auto created = Collection::CreateAndOpen(
          dir, make_schema(SchemaKind::kScalarOnly, "scalar_exact"),
          CollectionOptions{false, false});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      std::vector<Doc> seed{make_doc(SchemaKind::kScalarOnly, "pk_0", 10)};
      auto ins = created.value()->insert(seed);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      ASSERT_TRUE((*ins)[0].ok());
      ASSERT_TRUE(created.value()->flush().ok());
      ASSERT_TRUE(created.value()->close().ok());
    }
    const std::string marker =
        dir + "/0/scalar.index." +
        std::to_string(std::numeric_limits<uint32_t>::max() - 1) + ".rocksdb";
    ASSERT_TRUE(FileHelper::CreateDirectory(marker));
    {
      auto opened = Collection::Open(dir, CollectionOptions{false, false});
      ASSERT_TRUE(opened.has_value()) << opened.error().message();
      auto col = opened.value();
      std::vector<Doc> batch1{make_doc(SchemaKind::kScalarOnly, "pk_1", 20)};
      auto ins1 = col->insert(batch1);
      ASSERT_TRUE(ins1.has_value()) << ins1.error().message();
      ASSERT_TRUE((*ins1)[0].ok()) << (*ins1)[0].message();
      ASSERT_TRUE(col->flush().ok());
      // Now writing block ID is UINT32_MAX; next write must fail cleanly
      // before WAL.
      std::vector<Doc> batch2{make_doc(SchemaKind::kScalarOnly, "pk_2", 30)};
      auto ins2 = col->insert(batch2);
      ASSERT_TRUE(ins2.has_value()) << ins2.error().message();
      EXPECT_EQ((*ins2)[0].code(), StatusCode::INTERNAL_ERROR)
          << (*ins2)[0].message();
      ASSERT_TRUE(col->flush().ok());
      ASSERT_TRUE(col->close().ok());
    }
    ASSERT_NO_FATAL_FAILURE(verify_reopens(
        dir, SchemaKind::kScalarOnly, {{"pk_0", 10}, {"pk_1", 20}}));
  }

  // Case 5a: Real crash-before-flush (Flat vector, UINT32_MAX - 2).
  // Kept in its own scope right before a dedicated quantized death test below
  // because GTest threadsafe death tests re-execute from the start of the test.
  const auto run_crash_recovery_at_boundary =
      [&](const std::string &sub_name, SchemaKind kind, uint32_t marker_id) {
        SCOPED_TRACE("crash_" + sub_name);
        const std::string dir = path_ + "_crash_" + sub_name;
        FileHelper::RemoveDirectory(dir);
        AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });
        ::testing::FLAGS_gtest_death_test_style = "threadsafe";
        ASSERT_EXIT(
            {
              FileHelper::RemoveDirectory(dir);
              auto created = Collection::CreateAndOpen(
                  dir, make_schema(kind, sub_name),
                  CollectionOptions{false, false});
              if (!created.has_value()) std::_Exit(11);
              std::vector<Doc> seed{make_doc(kind, "pk_0", 10)};
              auto ins0 = created.value()->insert(seed);
              if (!ins0.has_value() || ins0->size() != 1 || !(*ins0)[0].ok()) {
                std::_Exit(12);
              }
              if (!created.value()->flush().ok()) std::_Exit(13);
              if (!created.value()->close().ok()) std::_Exit(14);
              const std::string marker = dir + "/0/scalar.index." +
                                         std::to_string(marker_id) + ".rocksdb";
              if (!FileHelper::CreateDirectory(marker)) std::_Exit(15);
              auto reopened =
                  Collection::Open(dir, CollectionOptions{false, false});
              if (!reopened.has_value()) std::_Exit(16);
              std::vector<Doc> pending{make_doc(kind, "pk_1", 20)};
              auto ins1 = reopened.value()->insert(pending);
              if (!ins1.has_value() || ins1->size() != 1 || !(*ins1)[0].ok()) {
                std::_Exit(17);
              }
              // Crash intentionally before flush/close so WAL + unpublished
              // .proxima files near UINT32_MAX remain on disk.
              std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), "");

        // Confirm read-only open requires genuine WAL recovery.
        auto ro_before = Collection::Open(dir, CollectionOptions{true, false});
        ASSERT_FALSE(ro_before.has_value());
        EXPECT_EQ(ro_before.error().code(), StatusCode::FAILED_PRECONDITION)
            << ro_before.error().message();

        // Confirm unpublished .proxima crash residue at UINT32_MAX - 1 exists
        // on disk before recovery.
        bool saw_near_max_proxima = false;
        const std::string target_suffix =
            std::to_string(std::numeric_limits<uint32_t>::max() - 1) +
            ".proxima";
        for (const auto &entry :
             std::filesystem::directory_iterator(dir + "/0")) {
          const std::string fname = entry.path().filename().string();
          if (fname.size() >= target_suffix.size() &&
              fname.compare(fname.size() - target_suffix.size(),
                            target_suffix.size(), target_suffix) == 0) {
            saw_near_max_proxima = true;
            break;
          }
        }
        EXPECT_TRUE(saw_near_max_proxima);

        // Writable open must reclaim unpublished .proxima residue, replay WAL,
        // serve both committed and recovered docs, and flush cleanly using the
        // reserved UINT32_MAX writing block ID.
        {
          auto recovered =
              Collection::Open(dir, CollectionOptions{false, false});
          ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
          auto col = recovered.value();
          ASSERT_NO_FATAL_FAILURE(
              verify_docs(col, kind, {{"pk_0", 10}, {"pk_1", 20}}));
          ASSERT_TRUE(col->flush().ok());

          // Writing block ID is now UINT32_MAX; further writes must fail
          // cleanly before WAL without breaking future reopens.
          std::vector<Doc> extra{make_doc(kind, "pk_2", 30)};
          auto ins2 = col->insert(extra);
          ASSERT_TRUE(ins2.has_value()) << ins2.error().message();
          EXPECT_EQ((*ins2)[0].code(), StatusCode::INTERNAL_ERROR)
              << (*ins2)[0].message();
          ASSERT_TRUE(col->flush().ok());
          ASSERT_TRUE(col->close().ok());
        }

        ASSERT_NO_FATAL_FAILURE(
            verify_reopens(dir, kind, {{"pk_0", 10}, {"pk_1", 20}}));
      };

  ASSERT_NO_FATAL_FAILURE(run_crash_recovery_at_boundary(
      "flat", SchemaKind::kFlatVector,
      std::numeric_limits<uint32_t>::max() - 2));
}

TEST_P(ParquetReadBudgetTest,
       WritingSegmentQuantizedCrashRecoveryAtBlockIdBoundary) {
  // Reproduces R9-F7 crash-before-flush for quantized HNSW+FP16 (needs 3 IDs:
  // raw vector + quant vector + next writing block) at UINT32_MAX - 3.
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
    doc.set<std::vector<float>>(
        "vec", {static_cast<float>(value), 1.0f, 2.0f, 3.0f});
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
        const std::string marker = dir + "/0/scalar.index." +
                                   std::to_string(kMarkerId) + ".rocksdb";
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

  bool saw_raw_proxima = false;
  bool saw_quant_proxima = false;
  const std::string raw_suffix =
      ".index." + std::to_string(std::numeric_limits<uint32_t>::max() - 2) +
      ".proxima";
  const std::string quant_suffix =
      ".qindex." + std::to_string(std::numeric_limits<uint32_t>::max() - 1) +
      ".proxima";
  for (const auto &entry : std::filesystem::directory_iterator(dir + "/0")) {
    const std::string fname = entry.path().filename().string();
    if (fname.size() >= raw_suffix.size() &&
        fname.compare(fname.size() - raw_suffix.size(), raw_suffix.size(),
                      raw_suffix) == 0) {
      saw_raw_proxima = true;
    }
    if (fname.size() >= quant_suffix.size() &&
        fname.compare(fname.size() - quant_suffix.size(), quant_suffix.size(),
                      quant_suffix) == 0) {
      saw_quant_proxima = true;
    }
  }
  EXPECT_TRUE(saw_raw_proxima);
  EXPECT_TRUE(saw_quant_proxima);

  auto verify_both = [](const Collection::Ptr &col) {
    auto fetched = col->fetch({"pk_0", "pk_1"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched->size(), 2u);
    for (const auto &[pk, val] :
         std::vector<std::pair<std::string, int32_t>>{{"pk_0", 10},
                                                      {"pk_1", 20}}) {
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

  for (int i = 0; i < 2; ++i) {
    auto rw = Collection::Open(dir, CollectionOptions{false, false});
    ASSERT_TRUE(rw.has_value()) << rw.error().message();
    ASSERT_NO_FATAL_FAILURE(verify_both(rw.value()));
    ASSERT_TRUE(rw.value()->close().ok());
  }
  auto ro = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_TRUE(ro.has_value()) << ro.error().message();
  ASSERT_NO_FATAL_FAILURE(verify_both(ro.value()));
  ASSERT_TRUE(ro.value()->close().ok());
}

TEST_P(ParquetReadBudgetTest, AutoFlushAtBlockIdBoundaryPreservesWalRecovery) {
  // Reproduces R10-F7: when max_buffer_size_=1 triggers ready_for_dump_block()
  // -> flush_unsafe() inside append_wal(), the auto-flush consumes the
  // reserved next writing block ID and rotates to UINT32_MAX. append_wal()
  // must re-check headroom AFTER auto-flush and BEFORE creating/appending the
  // new WAL record across scalar, Flat vector, quantized HNSW+FP16,
  // insert/update/upsert, and buffered/mmap modes.
  enum class SchemaKind { kScalarOnly, kFlatVector, kQuantizedHnsw };
  enum class SecondOp { kInsert, kUpdate, kUpsertNew, kUpsertExisting };

  auto make_schema = [](SchemaKind kind, const std::string &name) {
    CollectionSchema schema(name);
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    if (kind == SchemaKind::kFlatVector) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 4, false,
          std::make_shared<FlatIndexParams>(MetricType::L2)));
    } else if (kind == SchemaKind::kQuantizedHnsw) {
      schema.add_field(std::make_shared<FieldSchema>(
          "vec", DataType::VECTOR_FP32, 4, false,
          std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100,
                                            QuantizeType::FP16)));
    }
    return schema;
  };

  auto make_doc = [](SchemaKind kind, const std::string &pk, int32_t value) {
    Doc doc;
    doc.set_pk(pk);
    doc.set<int32_t>("value", value);
    if (kind != SchemaKind::kScalarOnly) {
      doc.set<std::vector<float>>(
          "vec", {static_cast<float>(value), 1.0f, 2.0f, 3.0f});
    }
    return doc;
  };

  auto verify_docs =
      [](const Collection::Ptr &col, SchemaKind kind,
         const std::vector<std::pair<std::string, int32_t>> &exp) {
        std::vector<std::string> pks;
        pks.reserve(exp.size());
        for (const auto &[pk, _] : exp) pks.push_back(pk);
        auto fetched = col->fetch(pks);
        ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
        ASSERT_EQ(fetched->size(), exp.size());
        for (const auto &[pk, val] : exp) {
          auto it = fetched->find(pk);
          ASSERT_NE(it, fetched->end());
          ASSERT_NE(it->second, nullptr);
          EXPECT_EQ(it->second->get<int32_t>("value"), val);
          if (kind != SchemaKind::kScalarOnly) {
            auto vec = it->second->get<std::vector<float>>("vec");
            ASSERT_TRUE(vec.has_value());
            ASSERT_EQ(vec->size(), 4u);
            EXPECT_FLOAT_EQ((*vec)[0], static_cast<float>(val));
          }
        }
      };

  struct Case {
    const char *name;
    SchemaKind kind;
    bool enable_mmap;
    uint32_t marker_id;
    SecondOp op;
  };
  constexpr uint32_t kMaxId = std::numeric_limits<uint32_t>::max();
  const std::vector<Case> cases = {
      {"scalar_buf_insert", SchemaKind::kScalarOnly, false, kMaxId - 1,
       SecondOp::kInsert},
      {"scalar_buf_update", SchemaKind::kScalarOnly, false, kMaxId - 1,
       SecondOp::kUpdate},
      {"scalar_buf_upsert_new", SchemaKind::kScalarOnly, false, kMaxId - 1,
       SecondOp::kUpsertNew},
      {"scalar_buf_upsert_existing", SchemaKind::kScalarOnly, false, kMaxId - 1,
       SecondOp::kUpsertExisting},
      {"scalar_mmap_insert", SchemaKind::kScalarOnly, true, kMaxId - 1,
       SecondOp::kInsert},
      {"flat_buf_insert", SchemaKind::kFlatVector, false, kMaxId - 2,
       SecondOp::kInsert},
      {"flat_buf_update", SchemaKind::kFlatVector, false, kMaxId - 2,
       SecondOp::kUpdate},
      {"flat_buf_upsert_new", SchemaKind::kFlatVector, false, kMaxId - 2,
       SecondOp::kUpsertNew},
      {"flat_mmap_insert", SchemaKind::kFlatVector, true, kMaxId - 2,
       SecondOp::kInsert},
      {"quant_buf_insert", SchemaKind::kQuantizedHnsw, false, kMaxId - 3,
       SecondOp::kInsert},
      {"quant_buf_update", SchemaKind::kQuantizedHnsw, false, kMaxId - 3,
       SecondOp::kUpdate},
      {"quant_buf_upsert_existing", SchemaKind::kQuantizedHnsw, false,
       kMaxId - 3, SecondOp::kUpsertExisting},
  };

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.name);
    const std::string dir = path_ + "_autoflush_" + tc.name;
    FileHelper::RemoveDirectory(dir);
    AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });
    {
      auto created = Collection::CreateAndOpen(
          dir, make_schema(tc.kind, tc.name),
          CollectionOptions{false, tc.enable_mmap});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      std::vector<Doc> seed{make_doc(tc.kind, "pk_0", 10)};
      auto ins = created.value()->insert(seed);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
      ASSERT_TRUE(created.value()->flush().ok());
      ASSERT_TRUE(created.value()->close().ok());
    }

    const std::string marker =
        dir + "/0/scalar.index." + std::to_string(tc.marker_id) + ".rocksdb";
    ASSERT_TRUE(FileHelper::CreateDirectory(marker));

    {
      auto opened = Collection::Open(
          dir, CollectionOptions{false, tc.enable_mmap, /*max_buffer_size=*/1});
      ASSERT_TRUE(opened.has_value()) << opened.error().message();
      auto col = opened.value();

      // First write fills the 1-byte buffer and reserves UINT32_MAX as the
      // next writing block ID.
      std::vector<Doc> first{make_doc(tc.kind, "pk_1", 20)};
      auto res1 = col->insert(first);
      ASSERT_TRUE(res1.has_value()) << res1.error().message();
      ASSERT_EQ(res1->size(), 1u);
      ASSERT_TRUE((*res1)[0].ok()) << (*res1)[0].message();

      // Second write triggers ready_for_dump_block() -> flush_unsafe() inside
      // append_wal(), rotating the writing block to UINT32_MAX, and must be
      // rejected cleanly BEFORE creating 4294967295.wal.
      Result<WriteResults> res2;
      if (tc.op == SecondOp::kInsert) {
        std::vector<Doc> second{make_doc(tc.kind, "pk_2", 30)};
        res2 = col->insert(second);
      } else if (tc.op == SecondOp::kUpdate) {
        std::vector<Doc> second{make_doc(tc.kind, "pk_0", 99)};
        res2 = col->update(second);
      } else if (tc.op == SecondOp::kUpsertNew) {
        std::vector<Doc> second{make_doc(tc.kind, "pk_2", 30)};
        res2 = col->upsert(second);
      } else {
        std::vector<Doc> second{make_doc(tc.kind, "pk_0", 88)};
        res2 = col->upsert(second);
      }
      ASSERT_TRUE(res2.has_value()) << res2.error().message();
      ASSERT_EQ(res2->size(), 1u);
      EXPECT_EQ((*res2)[0].code(), StatusCode::INTERNAL_ERROR)
          << (*res2)[0].message();

      // No unreplayable WAL may exist for the exhausted writing block.
      const std::string max_wal =
          dir + "/0/" + std::to_string(kMaxId) + ".wal";
      EXPECT_FALSE(FileHelper::FileExists(max_wal));

      ASSERT_TRUE(col->flush().ok());
      ASSERT_TRUE(col->close().ok());
    }

    const std::vector<std::pair<std::string, int32_t>> expected = {
        {"pk_0", 10}, {"pk_1", 20}};
    for (int i = 0; i < 2; ++i) {
      auto rw = Collection::Open(dir, CollectionOptions{false, tc.enable_mmap});
      ASSERT_TRUE(rw.has_value()) << "rw reopen " << i << ": "
                                  << rw.error().message();
      ASSERT_NO_FATAL_FAILURE(verify_docs(rw.value(), tc.kind, expected));
      ASSERT_TRUE(rw.value()->close().ok());
    }
    auto ro = Collection::Open(dir, CollectionOptions{true, tc.enable_mmap});
    ASSERT_TRUE(ro.has_value()) << "ro reopen: " << ro.error().message();
    ASSERT_NO_FATAL_FAILURE(verify_docs(ro.value(), tc.kind, expected));
    ASSERT_TRUE(ro.value()->close().ok());
  }
}

TEST_P(ParquetReadBudgetTest,
       RepeatCrashRecoveryPreservesHistoricalVectorOrphans) {
  // Reproduces R10-F8: WAL recovery near UINT32_MAX must only reclaim
  // unpublished vector artifacts matching the current schema above both the
  // current writing block and the headroom boundary (UINT32_MAX - needed).
  // Historical low-ID orphans (< writing_block.id()), non-blocking orphans
  // (<= UINT32_MAX - needed), unrelated-column .proxima files, and read-only
  // opens must never remove unrelated artifacts.
  constexpr uint32_t kMaxId = std::numeric_limits<uint32_t>::max();
  const std::string dir = path_ + "_repeat_crash_f8";
  FileHelper::RemoveDirectory(dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

  auto make_schema = []() {
    CollectionSchema schema("repeat_crash_f8");
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(
        std::make_shared<FieldSchema>("value", DataType::INT32, false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::L2)));
    return schema;
  };
  auto make_doc = [](const std::string &pk, int32_t value) {
    Doc doc;
    doc.set_pk(pk);
    doc.set<int32_t>("value", value);
    doc.set<std::vector<float>>(
        "vec", {static_cast<float>(value), 1.0f, 2.0f, 3.0f});
    return doc;
  };

  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        FileHelper::RemoveDirectory(dir);
        auto created = Collection::CreateAndOpen(
            dir, make_schema(), CollectionOptions{false, false});
        if (!created.has_value()) std::_Exit(11);
        std::vector<Doc> d0{make_doc("pk_0", 10)};
        auto ins0 = created.value()->insert(d0);
        if (!ins0.has_value() || !(*ins0)[0].ok()) std::_Exit(12);
        if (!created.value()->flush().ok()) std::_Exit(13);
        if (!created.value()->close().ok()) std::_Exit(14);

        // Simulate an earlier interrupted write's unpublished vector artifact
        // (ID 3, earlier than the later writing block) using a real .proxima.
        std::error_code copy_ec;
        std::filesystem::copy_file(dir + "/0/vec.index.1.proxima",
                                   dir + "/0/vec.index.3.proxima", copy_ec);
        if (copy_ec) std::_Exit(15);

        // Commit a second batch so writing block advances past ID 3.
        auto r1 = Collection::Open(dir, CollectionOptions{false, false});
        if (!r1.has_value()) std::_Exit(16);
        std::vector<Doc> d1{make_doc("pk_1", 20)};
        auto ins1 = r1.value()->insert(d1);
        if (!ins1.has_value() || !(*ins1)[0].ok()) std::_Exit(17);
        if (!r1.value()->flush().ok()) std::_Exit(18);
        if (!r1.value()->close().ok()) std::_Exit(19);

        // Also place a non-blocking mid-range orphan (ID 200 > writing block 5,
        // but <= UINT32_MAX - 2) and the boundary marker at UINT32_MAX - 2.
        std::filesystem::copy_file(dir + "/0/vec.index.1.proxima",
                                   dir + "/0/vec.index.200.proxima", copy_ec);
        if (copy_ec) std::_Exit(20);
        const std::string marker = dir + "/0/scalar.index." +
                                   std::to_string(kMaxId - 2) + ".rocksdb";
        if (!FileHelper::CreateDirectory(marker)) std::_Exit(21);

        // Second crash at the exact UINT32_MAX - 2 boundary leaves WAL +
        // vec.index.(UINT32_MAX - 1).proxima on disk.
        auto r2 = Collection::Open(dir, CollectionOptions{false, false});
        if (!r2.has_value()) std::_Exit(22);
        std::vector<Doc> d2{make_doc("pk_2", 30)};
        auto ins2 = r2.value()->insert(d2);
        if (!ins2.has_value() || !(*ins2)[0].ok()) std::_Exit(23);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  const std::string low_orphan = dir + "/0/vec.index.3.proxima";
  const std::string mid_orphan = dir + "/0/vec.index.200.proxima";
  const std::string high_residue =
      dir + "/0/vec.index." + std::to_string(kMaxId - 1) + ".proxima";
  ASSERT_TRUE(FileHelper::FileExists(low_orphan));
  ASSERT_TRUE(FileHelper::FileExists(mid_orphan));
  ASSERT_TRUE(FileHelper::FileExists(high_residue));

  // Read-only open must fail with FAILED_PRECONDITION and perform no cleanup.
  auto ro_before = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_FALSE(ro_before.has_value());
  EXPECT_EQ(ro_before.error().code(), StatusCode::FAILED_PRECONDITION)
      << ro_before.error().message();
  EXPECT_TRUE(FileHelper::FileExists(low_orphan));
  EXPECT_TRUE(FileHelper::FileExists(mid_orphan));
  EXPECT_TRUE(FileHelper::FileExists(high_residue));

  // Writable open must recover WAL cleanly while preserving both unrelated
  // historical orphans (ID 3 and ID 200).
  auto verify_all_three = [](const Collection::Ptr &col) {
    auto fetched = col->fetch({"pk_0", "pk_1", "pk_2"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched->size(), 3u);
    for (const auto &[pk, val] : std::vector<std::pair<std::string, int32_t>>{
             {"pk_0", 10}, {"pk_1", 20}, {"pk_2", 30}}) {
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
    EXPECT_TRUE(FileHelper::FileExists(low_orphan));
    EXPECT_TRUE(FileHelper::FileExists(mid_orphan));
    ASSERT_NO_FATAL_FAILURE(verify_all_three(recovered.value()));
    ASSERT_TRUE(recovered.value()->flush().ok());
    ASSERT_TRUE(recovered.value()->close().ok());
  }

  EXPECT_TRUE(FileHelper::FileExists(low_orphan));
  EXPECT_TRUE(FileHelper::FileExists(mid_orphan));
  for (int i = 0; i < 2; ++i) {
    auto rw = Collection::Open(dir, CollectionOptions{false, false});
    ASSERT_TRUE(rw.has_value()) << rw.error().message();
    ASSERT_NO_FATAL_FAILURE(verify_all_three(rw.value()));
    ASSERT_TRUE(rw.value()->close().ok());
  }
  auto ro = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_TRUE(ro.has_value()) << ro.error().message();
  ASSERT_NO_FATAL_FAILURE(verify_all_three(ro.value()));
  ASSERT_TRUE(ro.value()->close().ok());
  EXPECT_TRUE(FileHelper::FileExists(low_orphan));
  EXPECT_TRUE(FileHelper::FileExists(mid_orphan));

  // Verify unrelated-column .proxima at UINT32_MAX - 1 is never deleted and
  // suppresses deletion of even a matching vec.index.(UINT32_MAX - 1).proxima
  // because deleting the matching file alone cannot unblock recovery.
  const std::string blocked_dir = path_ + "_repeat_crash_f8_blocked";
  FileHelper::RemoveDirectory(blocked_dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(blocked_dir); });
  {
    auto created = Collection::CreateAndOpen(
        blocked_dir, make_schema(), CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    std::vector<Doc> d0{make_doc("pk_0", 10)};
    auto ins0 = created.value()->insert(d0);
    ASSERT_TRUE(ins0.has_value() && (*ins0)[0].ok());
    ASSERT_TRUE(created.value()->flush().ok());
    ASSERT_TRUE(created.value()->close().ok());
  }
  const std::string matching_high =
      blocked_dir + "/0/vec.index." + std::to_string(kMaxId - 1) + ".proxima";
  const std::string unrelated_high =
      blocked_dir + "/0/other.index." + std::to_string(kMaxId - 1) + ".proxima";
  std::error_code copy_ec;
  std::filesystem::copy_file(blocked_dir + "/0/vec.index.1.proxima",
                             matching_high, copy_ec);
  ASSERT_FALSE(copy_ec);
  std::filesystem::copy_file(blocked_dir + "/0/vec.index.1.proxima",
                             unrelated_high, copy_ec);
  ASSERT_FALSE(copy_ec);
  {
    const std::string wal_path = FileHelper::MakeWalPath(blocked_dir, 0, 2);
    WalFilePtr wal;
    ASSERT_EQ(WalFile::CreateAndOpen(wal_path, WalOptions{0, true}, &wal), 0);
    Doc pending = make_doc("pk_1", 20);
    pending.set_doc_id(1);
    pending.set_operator(Operator::INSERT);
    auto serialized = pending.serialize();
    ASSERT_EQ(wal->append(std::string(serialized.begin(), serialized.end())), 0);
    ASSERT_EQ(wal->close(), 0);
  }
  auto blocked_open =
      Collection::Open(blocked_dir, CollectionOptions{false, false});
  ASSERT_FALSE(blocked_open.has_value());
  EXPECT_EQ(blocked_open.error().code(), StatusCode::INTERNAL_ERROR)
      << blocked_open.error().message();
  EXPECT_TRUE(FileHelper::FileExists(matching_high));
  EXPECT_TRUE(FileHelper::FileExists(unrelated_high));
}

TEST_P(ParquetReadBudgetTest,
       BatchFetchReusesResolvedDocIdsWithoutFooterParse) {
  // Reproduces R11-F1: single-key warm-up caches USER_ID and user columns
  // while skipping GLOBAL_DOC_ID (known in memory). After evicting the footer
  // entry and leaving only 4 KiB / 8 KiB headroom, both single-key and default
  // multi-key fetch must succeed without re-reading GLOBAL_DOC_ID or parsing
  // the Parquet footer.
  CollectionSchema schema("batch_fetch_skip_doc_id");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(
      std::make_shared<FieldSchema>("value", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> docs(2);
  for (int i = 0; i < 2; ++i) {
    docs[i].set_pk("p" + std::to_string(i));
    docs[i].set<int32_t>("value", 100 + i);
    docs[i].set<std::string>("payload", "val_" + std::to_string(i));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Warm USER_ID, value, payload via single-key fetch (GLOBAL_DOC_ID stays
  // uncached; footer is the oldest LRU entry in MemoryLimitPool).
  auto warm = collection_->fetch({"p0"});
  ASSERT_TRUE(warm.has_value()) << warm.error().message();
  ASSERT_NE(warm->at("p0"), nullptr);
  const uint64_t expected_doc0 = warm->at("p0")->doc_id();

  // Evict one cache entry (the footer) while keeping cached columns resident.
  ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(1);

  for (size_t headroom : {size_t{4u << 10}, size_t{8u << 10}}) {
    SCOPED_TRACE("headroom=" + std::to_string(headroom));
    // Charge external budget directly WITHOUT calling batch_recycle(), so the
    // warmed data columns remain cached while the evicted footer cannot fit.
    auto &mem = ailego::MemoryLimitPool::get_instance();
    const size_t avail = mem.available();
    ASSERT_GT(avail, headroom);
    const size_t charge = avail - headroom;
    ASSERT_TRUE(mem.try_charge_external(charge));
    AILEGO_DEFER([&]() { mem.release_external(charge); });

    auto s0 = collection_->fetch({"p0"});
    ASSERT_TRUE(s0.has_value()) << s0.error().message();
    auto s1 = collection_->fetch({"p1"});
    ASSERT_TRUE(s1.has_value()) << s1.error().message();

    for (bool include_vector : {true, false}) {
      auto batch = collection_->fetch({"p0", "p1"}, std::nullopt,
                                      include_vector);
      ASSERT_TRUE(batch.has_value()) << batch.error().message();
      ASSERT_EQ(batch->size(), 2u);
      ASSERT_NE(batch->at("p0"), nullptr);
      ASSERT_NE(batch->at("p1"), nullptr);
      EXPECT_EQ(batch->at("p0")->doc_id(), expected_doc0);
      EXPECT_EQ(batch->at("p1")->doc_id(), s1->at("p1")->doc_id());
      EXPECT_EQ(batch->at("p0")->get<int32_t>("value"), 100);
      EXPECT_EQ(batch->at("p1")->get<int32_t>("value"), 101);
      EXPECT_EQ(batch->at("p0")->get<std::string>("payload"), "val_0");
      EXPECT_EQ(batch->at("p1")->get<std::string>("payload"), "val_1");
    }
  }
}

TEST_P(ParquetReadBudgetTest,
       CrossSegmentMmapDdlChecksBlockIdHeadroomBeforeMutation) {
  // Reproduces R11-F2: cross-segment mmap alter_column/add_column must check
  // block ID headroom across all participating segments BEFORE any mmap
  // segment deletes old single-column IPC files or mutates metadata.
  constexpr uint32_t kMaxId = std::numeric_limits<uint32_t>::max();
  const std::string dir = path_ + "_mmap_cross_seg_ddl";
  FileHelper::RemoveDirectory(dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

  CollectionSchema schema("mmap_cross_seg_ddl");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(
      std::make_shared<FieldSchema>("value", DataType::INT32, false));
  constexpr int kDocs = 1004;
  {
    auto created = Collection::CreateAndOpen(
        dir, schema, CollectionOptions{/*read_only=*/false, /*enable_mmap=*/true});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs(kDocs);
    for (int i = 0; i < kDocs; ++i) {
      docs[i].set_pk("pk_" + std::to_string(i));
      docs[i].set<int32_t>("value", i + 1);
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_TRUE(col->flush().ok());

    // Add a standalone single-column IPC block (scalar.*.ipc) in both segments.
    auto added = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    ASSERT_TRUE(col->add_column(added, "value * 2", {1}).ok());
    ASSERT_TRUE(col->close().ok());
  }

  // Snapshot segment 0 files before the failing cross-segment DDL.
  auto list_dir = [](const std::string &d) {
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(d)) {
      names.insert(entry.path().filename().string());
    }
    return names;
  };
  const auto seg0_before = list_dir(dir + "/0");
  ASSERT_TRUE(FileHelper::DirectoryExists(dir + "/1"));

  // Exhaust block IDs on segment 1 with a UINT32_MAX residual directory.
  const std::string max_dir =
      dir + "/1/scalar.index." + std::to_string(kMaxId) + ".rocksdb";
  ASSERT_TRUE(FileHelper::CreateDirectory(max_dir));

  {
    auto opened = Collection::Open(
        dir, CollectionOptions{/*read_only=*/false, /*enable_mmap=*/true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();

    auto altered = std::make_shared<FieldSchema>("extra", DataType::INT64, true);
    auto alter_s = col->alter_column("extra", "", altered, {1});
    EXPECT_EQ(alter_s.code(), StatusCode::INTERNAL_ERROR) << alter_s.message();
    // Segment 0 must NOT have deleted its old single-column IPC file.
    EXPECT_EQ(list_dir(dir + "/0"), seg0_before);

    auto extra2 = std::make_shared<FieldSchema>("extra2", DataType::INT32, true);
    auto add_s = col->add_column(extra2, "value + 1", {1});
    EXPECT_EQ(add_s.code(), StatusCode::INTERNAL_ERROR) << add_s.message();
    EXPECT_EQ(list_dir(dir + "/0"), seg0_before);

    ASSERT_TRUE(col->close().ok());
  }

  // Collection must reopen cleanly in both writable and read-only modes with
  // committed docs and the original `extra` column intact.
  for (bool read_only : {false, true}) {
    auto reopened = Collection::Open(
        dir, CollectionOptions{read_only, /*enable_mmap=*/true});
    ASSERT_TRUE(reopened.has_value()) << "read_only=" << read_only << ": "
                                      << reopened.error().message();
    const std::vector<std::string> sample_pks = {"pk_0", "pk_999", "pk_1000",
                                                 "pk_1003"};
    auto fetched = reopened.value()->fetch(sample_pks);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched->size(), sample_pks.size());
    for (int idx : {0, 999, 1000, 1003}) {
      const std::string pk = "pk_" + std::to_string(idx);
      EXPECT_EQ(fetched->at(pk)->get<int32_t>("value"), idx + 1);
      EXPECT_EQ(fetched->at(pk)->get<int32_t>("extra"), (idx + 1) * 2);
    }
    ASSERT_TRUE(reopened.value()->close().ok());
  }
}

TEST_P(ParquetReadBudgetTest,
       BatchFetchRampsUpAfterLeadingWideRowWithinPhysicalBlock) {
  // Reproduces R11-F3: within one physical block, a leading wide row triggers
  // single-row fallback under 256 KiB headroom, followed by 128 narrow rows.
  // The batch loop must ramp chunk_size back up instead of remaining trapped
  // in 1-by-1 streaming decodes for all 128 narrow rows.
  constexpr int kCols = 12;
  constexpr size_t kWideLen = 16u << 10;
  constexpr int kNarrowRows = 128;
  CollectionSchema schema("batch_fetch_wide_then_narrow");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(
      std::make_shared<FieldSchema>("id", DataType::INT32, false));
  for (int c = 0; c < kCols; ++c) {
    schema.add_field(std::make_shared<FieldSchema>("s" + std::to_string(c),
                                                   DataType::STRING, false));
  }
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> docs(1 + kNarrowRows);
  std::vector<std::string> all_pks;
  all_pks.reserve(1 + kNarrowRows);
  for (int r = 0; r <= kNarrowRows; ++r) {
    const std::string pk = "pk_" + std::to_string(r);
    all_pks.push_back(pk);
    docs[r].set_pk(pk);
    docs[r].set<int32_t>("id", r);
    for (int c = 0; c < kCols; ++c) {
      if (r == 0) {
        std::string v = "wide_c" + std::to_string(c) + "_";
        v.append(kWideLen - v.size(), static_cast<char>('a' + (c % 26)));
        docs[r].set<std::string>("s" + std::to_string(c), std::move(v));
      } else {
        docs[r].set<std::string>(
            "s" + std::to_string(c),
            "n_" + std::to_string(r) + "_" + std::to_string(c));
      }
    }
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto *pq_pool = detail::parquet_memory_pool();
  for (bool include_vector : {true, false}) {
    SCOPED_TRACE("include_vector=" + std::to_string(include_vector));
    Pressure pressure(256u << 10);
    ASSERT_TRUE(pressure.active());
    const int64_t alloc_before = pq_pool->total_bytes_allocated();
    auto res = collection_->fetch(all_pks, std::nullopt, include_vector);
    const int64_t alloc_delta = pq_pool->total_bytes_allocated() - alloc_before;
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), all_pks.size());
    EXPECT_EQ(res->at("pk_0")->get<int32_t>("id"), 0);
    EXPECT_EQ(res->at("pk_0")->get<std::string>("s0")->size(), kWideLen);
    EXPECT_EQ(res->at("pk_128")->get<int32_t>("id"), 128);
    EXPECT_EQ(res->at("pk_128")->get<std::string>("s11"), "n_128_11");
    // Without ramp-up recovery, 128 single-row streaming decodes allocate
    // > 300 MiB cumulatively; ramping back up keeps it well under 48 MiB.
    EXPECT_LT(alloc_delta, 48LL << 20);
  }
}

TEST_P(ParquetReadBudgetTest, CachedColumnCopyPhaseOomFallsBackToStreaming) {
  // Reproduces R11-F4: an inverted-filter query returning 384 rows under a
  // 5 MiB budget succeeds cold, and must ALSO succeed when the full ~4 MiB
  // payload column is already warm in cache (unpinning the cached column and
  // retrying via streaming instead of returning Parquet mapping refused).
  // 1024 rows x 1900 B with 16 distinct dictionary-encoded strings (~30 KiB on
  // disk, ~1.86 MiB materialized full column): under a 3.2 MiB total budget,
  // cold streaming returns all 768 rows (~1.40 MiB), single-key fetch caches
  // the ~1.86 MiB full column, and re-running the query hits copy-phase OOM
  // while the full column is pinned (1.86 + 1.40 > 3.2 MiB), unpins it, and
  // succeeds via streaming.
  constexpr int kRows = 1024;
  constexpr int kMatchRows = 768;
  constexpr size_t kPayloadLen = 1900;
  CollectionSchema schema("cached_copy_oom_streaming");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(std::make_shared<FieldSchema>(
      "tag", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));
  ASSERT_NO_FATAL_FAILURE(open_buffered(schema));

  std::vector<Doc> docs(kRows);
  for (int r = 0; r < kRows; ++r) {
    docs[r].set_pk("pk_" + std::to_string(r));
    docs[r].set<int32_t>("tag", r < kMatchRows ? 1 : 2);
    const int bucket = r % 16;
    std::string v = "b" + std::to_string(bucket) + "_";
    v.append(kPayloadLen - v.size(), static_cast<char>('a' + bucket));
    docs[r].set<std::string>("payload", std::move(v));
  }
  ASSERT_NO_FATAL_FAILURE(insert_rows(std::move(docs)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  SearchQuery q;
  q.topk_ = kMatchRows;
  q.filter_ = "tag = 1";
  q.output_fields_ = std::vector<std::string>{"tag", "payload"};

  // Hold a fixed external charge leaving 3.2 MiB total for cache + read.
  Pressure pressure(3276u << 10);
  ASSERT_TRUE(pressure.active());

  // 1. Cold query returns all matching rows.
  auto cold_res = collection_->query(q);
  ASSERT_TRUE(cold_res.has_value()) << cold_res.error().message();
  ASSERT_EQ(cold_res->size(), static_cast<size_t>(kMatchRows));

  // 2. Warm the full ~1.86 MiB payload column into cache via single-key fetch.
  auto &mem = ailego::MemoryLimitPool::get_instance();
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  const size_t used_before_warm = mem.used();
  auto warm = collection_->fetch({"pk_0"});
  ASSERT_TRUE(warm.has_value()) << warm.error().message();
  EXPECT_GT(mem.used(), used_before_warm + (1500u << 10));

  // 3. Re-running the same query must unpin the cached full column on
  //    copy-phase OOM and succeed via streaming.
  auto warm_res = collection_->query(q);
  ASSERT_TRUE(warm_res.has_value()) << warm_res.error().message();
  ASSERT_EQ(warm_res->size(), static_cast<size_t>(kMatchRows));
  for (const auto &doc : *warm_res) {
    ASSERT_NE(doc, nullptr);
    EXPECT_EQ(doc->get<int32_t>("tag"), 1);
    auto payload = doc->get<std::string>("payload");
    ASSERT_TRUE(payload.has_value());
    EXPECT_EQ(payload->size(), kPayloadLen);
  }

  // 4. Genuine budget exhaustion (< 1.5 MiB selected payload) must still return
  //    RESOURCE_EXHAUSTED.
  {
    Pressure tight(256u << 10);
    ASSERT_TRUE(tight.active());
    auto oom_res = collection_->query(q);
    ASSERT_FALSE(oom_res.has_value());
    EXPECT_EQ(oom_res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << oom_res.error().message();
  }
}

TEST_P(ParquetReadBudgetTest,
       CrossSegmentDropIndexCleansUpUnpublishedSnapshotsOnFailure) {
  // Reproduces R11-F5: when a later segment fails drop_index (e.g. block ID
  // exhaustion), earlier segments must clean up their unpublished snapshot
  // directories / vector index files via UnpublishedArtifactGuard.
  constexpr uint32_t kMaxId = std::numeric_limits<uint32_t>::max();
  const std::string dir = path_ + "_drop_index_cleanup";
  FileHelper::RemoveDirectory(dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

  CollectionSchema schema("drop_index_cleanup");
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(std::make_shared<FieldSchema>(
      "c1", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(std::make_shared<FieldSchema>(
      "c2", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true)));
  schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<HnswIndexParams>(MetricType::L2, 8, 100)));
  constexpr int kDocs = 1004;
  {
    auto created = Collection::CreateAndOpen(
        dir, schema, CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs(kDocs);
    for (int i = 0; i < kDocs; ++i) {
      docs[i].set_pk("pk_" + std::to_string(i));
      docs[i].set<int32_t>("c1", i);
      docs[i].set<int32_t>("c2", i * 10);
      docs[i].set<std::vector<float>>(
          "vec", {static_cast<float>(i), 1.0f, 2.0f, 3.0f});
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize(OptimizeOptions{1}).ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto list_dir = [](const std::string &d) {
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(d)) {
      names.insert(entry.path().filename().string());
    }
    return names;
  };
  const auto seg0_before = list_dir(dir + "/0");
  ASSERT_TRUE(FileHelper::DirectoryExists(dir + "/1"));
  const std::string max_dir =
      dir + "/1/scalar.index." + std::to_string(kMaxId) + ".rocksdb";
  ASSERT_TRUE(FileHelper::CreateDirectory(max_dir));

  {
    auto opened = Collection::Open(dir, CollectionOptions{false, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();

    // Three consecutive failed drop_index("c1") attempts must leave zero
    // leaked scalar.index.*.rocksdb snapshot directories in segment 0.
    for (int attempt = 0; attempt < 3; ++attempt) {
      SCOPED_TRACE("drop_scalar_attempt=" + std::to_string(attempt));
      auto s = col->drop_index("c1");
      EXPECT_EQ(s.code(), StatusCode::INTERNAL_ERROR) << s.message();
      EXPECT_EQ(list_dir(dir + "/0"), seg0_before);
    }

    // Two consecutive failed drop_index("vec") attempts must leave zero
    // leaked .proxima files in segment 0.
    for (int attempt = 0; attempt < 2; ++attempt) {
      SCOPED_TRACE("drop_vector_attempt=" + std::to_string(attempt));
      auto s = col->drop_index("vec");
      EXPECT_EQ(s.code(), StatusCode::INTERNAL_ERROR) << s.message();
      EXPECT_EQ(list_dir(dir + "/0"), seg0_before);
    }

    ASSERT_TRUE(col->close().ok());
  }

  auto reopened = Collection::Open(dir, CollectionOptions{true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto fetched = reopened.value()->fetch({"pk_0", "pk_1003"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  EXPECT_EQ(fetched->at("pk_0")->get<int32_t>("c1"), 0);
  EXPECT_EQ(fetched->at("pk_1003")->get<int32_t>("c2"), 10030);
  ASSERT_TRUE(reopened.value()->close().ok());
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
  // Reproduces R12-F6: when copying a cached multi-block nested list column
  // hits OOM mid-row (Arrow ListBuilder advances parent length_ before child
  // OOM), GatherColumn must discard the dirty builder and rebuild cleanly
  // rather than skipping the partially written row and publishing an empty
  // array. Covers ARRAY_INT32 & ARRAY_STRING, middle & last row OOM budgets,
  // cold & warm cache, and ordered (invert) & unordered (vector) queries.
  auto &mem = ailego::MemoryLimitPool::get_instance();
  ASSERT_GT(mem.capacity(), 0u);

  auto hold_headroom = [&](size_t target_headroom, size_t *held_out) {
    *held_out = 0;
    const size_t avail = mem.available();
    if (avail <= target_headroom) return false;
    const size_t charge = avail - target_headroom;
    if (!mem.try_charge_external(charge)) return false;
    *held_out = charge;
    return true;
  };

  auto run_case = [&](bool use_string_array) {
    const std::string tag = use_string_array ? "arr_str" : "arr_i32";
    SCOPED_TRACE(tag);
    const std::string dir = path_ + "_f6_" + tag;
    FileHelper::RemoveDirectory(dir);
    AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

    CollectionSchema schema("f6_" + tag);
    schema.set_max_doc_count_per_segment(4096);
    schema.add_field(std::make_shared<FieldSchema>(
        "id", DataType::INT32, false,
        std::make_shared<InvertIndexParams>(true)));
    schema.add_field(std::make_shared<FieldSchema>(
        "payload",
        use_string_array ? DataType::ARRAY_STRING : DataType::ARRAY_INT32,
        false));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 2, false,
        std::make_shared<FlatIndexParams>(MetricType::L2)));

    constexpr int kBlock0Rows = 1;
    constexpr int kBlock1Rows = 128;
    constexpr int kTotalRows = kBlock0Rows + kBlock1Rows;
    constexpr size_t kIntElems = 8192;   // 32 KiB per row
    constexpr size_t kStrElems = 512;    // 512 * 64 B = 32 KiB per row
    constexpr int kQueryRows = 33;       // 1 row from block 0 + 32 from block 1

    auto make_str_elem = [](int row, size_t j) {
      std::string s(64, static_cast<char>('a' + ((row + j) % 26)));
      s[0] = static_cast<char>('0' + (row % 10));
      s[1] = static_cast<char>('0' + ((row / 10) % 10));
      return s;
    };

    auto make_doc = [&](int row) {
      Doc d;
      d.set_pk("p" + std::to_string(row));
      d.set<int32_t>("id", row);
      // Reverse distance order so top-33 vector query visits rows out of order
      // across both flush blocks (p32 closest, p0 farthest among id < 33).
      d.set<std::vector<float>>("vec", {static_cast<float>(row), 0.0f});
      if (use_string_array) {
        std::vector<std::string> vals;
        vals.reserve(kStrElems);
        for (size_t j = 0; j < kStrElems; ++j) {
          vals.push_back(make_str_elem(row, j));
        }
        d.set<std::vector<std::string>>("payload", std::move(vals));
      } else {
        std::vector<int32_t> vals(kIntElems);
        for (size_t j = 0; j < kIntElems; ++j) {
          vals[j] = row * 100000 + static_cast<int32_t>(j);
        }
        d.set<std::vector<int32_t>>("payload", std::move(vals));
      }
      return d;
    };

    {
      auto created = Collection::CreateAndOpen(
          dir, schema, CollectionOptions{false, false});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      auto col = created.value();
      std::vector<Doc> b0;
      b0.push_back(make_doc(0));
      auto ins0 = col->insert(b0);
      ASSERT_TRUE(ins0.has_value()) << ins0.error().message();
      for (const auto &st : *ins0) ASSERT_TRUE(st.ok()) << st.message();
      ASSERT_TRUE(col->flush().ok());

      std::vector<Doc> b1;
      b1.reserve(kBlock1Rows);
      for (int i = kBlock0Rows; i < kTotalRows; ++i) {
        b1.push_back(make_doc(i));
      }
      auto ins1 = col->insert(b1);
      ASSERT_TRUE(ins1.has_value()) << ins1.error().message();
      for (const auto &st : *ins1) ASSERT_TRUE(st.ok()) << st.message();
      ASSERT_TRUE(col->flush().ok());
      ASSERT_TRUE(col->close().ok());
    }

    auto opened = Collection::Open(dir, CollectionOptions{true, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    AILEGO_DEFER([&]() { col->close(); });

    auto verify_docs = [&](const DocPtrList &docs) {
      ASSERT_EQ(docs.size(), static_cast<size_t>(kQueryRows));
      std::set<std::string> seen;
      for (const auto &doc : docs) {
        ASSERT_NE(doc, nullptr);
        ASSERT_TRUE(seen.insert(doc->pk()).second)
            << "Duplicate pk: " << doc->pk();
        const int row = std::stoi(doc->pk().substr(1));
        ASSERT_GE(row, 0);
        ASSERT_LT(row, kQueryRows);
        if (use_string_array) {
          auto got = doc->get<std::vector<std::string>>("payload");
          ASSERT_TRUE(got.has_value()) << "Missing payload for " << doc->pk();
          ASSERT_EQ(got->size(), kStrElems)
              << "Truncated/empty payload for " << doc->pk();
          for (size_t j = 0; j < kStrElems; ++j) {
            ASSERT_EQ((*got)[j], make_str_elem(row, j))
                << "Corrupted elem " << j << " for " << doc->pk();
          }
        } else {
          auto got = doc->get<std::vector<int32_t>>("payload");
          ASSERT_TRUE(got.has_value()) << "Missing payload for " << doc->pk();
          ASSERT_EQ(got->size(), kIntElems)
              << "Truncated/empty payload for " << doc->pk();
          for (size_t j = 0; j < kIntElems; ++j) {
            ASSERT_EQ((*got)[j], row * 100000 + static_cast<int32_t>(j))
                << "Corrupted elem " << j << " for " << doc->pk();
          }
        }
      }
    };

    const std::vector<size_t> headrooms = {
        256u << 10, 512u << 10, 1u << 20, 2u << 20, 5000u << 10};
    for (bool warm : {false, true}) {
      for (bool unordered : {false, true}) {
        for (const size_t headroom : headrooms) {
          SCOPED_TRACE("warm=" + std::to_string(warm) +
                       " unordered=" + std::to_string(unordered) +
                       " headroom=" + std::to_string(headroom));
          // Start from a clean cache state before each trial.
          for (int i = 0; i < 8; ++i) {
            ailego::BlockEvictionQueue::get_instance().batch_recycle(4u << 20);
          }
          if (warm) {
            auto w = col->fetch({"p1"});
            ASSERT_TRUE(w.has_value()) << w.error().message();
            ASSERT_NE(w->at("p1"), nullptr);
          }

          size_t held = 0;
          ASSERT_TRUE(hold_headroom(headroom, &held));
          AILEGO_DEFER([&]() {
            if (held > 0) mem.release_external(held);
          });

          SearchQuery q;
          q.topk_ = kQueryRows;
          q.filter_ = "id < 33";
          q.output_fields_ = std::vector<std::string>{"payload"};
          if (unordered) {
            q.target_.field_name_ = "vec";
            std::vector<float> qv = {32.0f, 0.0f};
            q.target_.set_vector(
                std::string(reinterpret_cast<const char *>(qv.data()),
                            qv.size() * sizeof(float)));
          }
          auto res = col->query(q);
          if (res.has_value()) {
            ASSERT_NO_FATAL_FAILURE(verify_docs(res.value()));
          } else {
            EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED)
                << res.error().message();
          }
        }
      }
    }

    // Genuine unrecoverable OOM (only 16 KiB total headroom, cold cache):
    // must fail cleanly with RESOURCE_EXHAUSTED rather than publishing
    // truncated/empty rows.
    for (int i = 0; i < 8; ++i) {
      ailego::BlockEvictionQueue::get_instance().batch_recycle(4u << 20);
    }
    size_t held = 0;
    ASSERT_TRUE(hold_headroom(16u << 10, &held));
    AILEGO_DEFER([&]() {
      if (held > 0) mem.release_external(held);
    });
    SearchQuery q;
    q.topk_ = kQueryRows;
    q.filter_ = "id < 33";
    q.output_fields_ = std::vector<std::string>{"payload"};
    auto tight = col->query(q);
    ASSERT_FALSE(tight.has_value());
    EXPECT_EQ(tight.error().code(), StatusCode::RESOURCE_EXHAUSTED)
        << tight.error().message();
  };

  ASSERT_NO_FATAL_FAILURE(run_case(/*use_string_array=*/false));
  ASSERT_NO_FATAL_FAILURE(run_case(/*use_string_array=*/true));
}

TEST_P(ParquetReadBudgetTest, WarmBatchCopyOomPreservesDirectDocFallback) {
  // Reproduces R12-F7: after warming a 4 x 16 KiB string column via single-key
  // fetch, multi-key Collection::fetch under 4/8/16/24 KiB headroom must not
  // prematurely evict the warm cached column via read_selected() on copy-phase
  // OOM. Both batch fetch and subsequent single-key reads must succeed (for
  // single-file and post-add_column multi-file layouts).
  auto &mem = ailego::MemoryLimitPool::get_instance();
  ASSERT_GT(mem.capacity(), 0u);

  const std::string dir = path_ + "_f7_warm_batch";
  FileHelper::RemoveDirectory(dir);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(dir); });

  CollectionSchema schema("f7_warm_batch");
  schema.set_max_doc_count_per_segment(4096);
  schema.add_field(
      std::make_shared<FieldSchema>("id", DataType::INT32, false));
  schema.add_field(
      std::make_shared<FieldSchema>("payload", DataType::STRING, false));

  const std::string val_even(16u << 10, 'a');
  const std::string val_odd(16u << 10, 'b');

  {
    auto created = Collection::CreateAndOpen(
        dir, schema, CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs(4);
    for (int i = 0; i < 4; ++i) {
      docs[i].set_pk("p" + std::to_string(i));
      docs[i].set<int32_t>("id", i);
      docs[i].set<std::string>("payload", (i % 2 == 0) ? val_even : val_odd);
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto verify_layout = [&](bool expect_extra) {
    SCOPED_TRACE("expect_extra=" + std::to_string(expect_extra));
    auto opened = Collection::Open(dir, CollectionOptions{true, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    AILEGO_DEFER([&]() { col->close(); });

    const std::vector<size_t> headrooms = {
        4u << 10, 8u << 10, 16u << 10, 24u << 10};
    for (const size_t headroom : headrooms) {
      SCOPED_TRACE("headroom=" + std::to_string(headroom));
      // Warm USER_ID + payload (+ extra) columns via single-key fetch.
      auto warm = col->fetch({"p0"});
      ASSERT_TRUE(warm.has_value()) << warm.error().message();
      ASSERT_NE(warm->at("p0"), nullptr);
      ASSERT_EQ(warm->at("p0")->get<std::string>("payload"), val_even);

      const size_t avail = mem.available();
      ASSERT_GT(avail, headroom);
      const size_t charge = avail - headroom;
      ASSERT_TRUE(mem.try_charge_external(charge));
      AILEGO_DEFER([&]() { mem.release_external(charge); });

      // Single-key reads succeed from warm cache.
      auto s0 = col->fetch({"p0"});
      ASSERT_TRUE(s0.has_value()) << s0.error().message();
      ASSERT_EQ(s0->at("p0")->get<std::string>("payload"), val_even);

      auto s1 = col->fetch({"p1"});
      ASSERT_TRUE(s1.has_value()) << s1.error().message();
      ASSERT_EQ(s1->at("p1")->get<std::string>("payload"), val_odd);

      // Multi-key batch fetch must succeed and preserve warm cache for both
      // include_vector=true (default) and include_vector=false.
      for (bool include_vector : {true, false}) {
        auto batch = col->fetch({"p0", "p1"}, std::nullopt, include_vector);
        ASSERT_TRUE(batch.has_value())
            << "include_vector=" << include_vector << " "
            << batch.error().message();
        ASSERT_NE(batch->at("p0"), nullptr);
        ASSERT_NE(batch->at("p1"), nullptr);
        EXPECT_EQ(batch->at("p0")->get<std::string>("payload"), val_even);
        EXPECT_EQ(batch->at("p1")->get<std::string>("payload"), val_odd);
        if (expect_extra) {
          EXPECT_EQ(batch->at("p0")->get<int32_t>("extra"), 0);
          EXPECT_EQ(batch->at("p1")->get<int32_t>("extra"), 2);
        }
      }

      // Subsequent single-key fetch under the exact same external pressure must
      // still succeed because the warm cache was not evicted.
      auto after = col->fetch({"p0"});
      ASSERT_TRUE(after.has_value()) << after.error().message();
      EXPECT_EQ(after->at("p0")->get<std::string>("payload"), val_even);
    }
  };

  ASSERT_NO_FATAL_FAILURE(verify_layout(/*expect_extra=*/false));

  // Verify post-add_column multi-file layout preserves the same behavior.
  {
    auto writable = Collection::Open(dir, CollectionOptions{false, false});
    ASSERT_TRUE(writable.has_value()) << writable.error().message();
    auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    ASSERT_TRUE(writable.value()->add_column(extra, "id * 2").ok());
    ASSERT_TRUE(writable.value()->close().ok());
  }
  ASSERT_NO_FATAL_FAILURE(verify_layout(/*expect_extra=*/true));
}

INSTANTIATE_TEST_SUITE_P(Buffered, ParquetReadBudgetTest,
                         testing::Values(false));

INSTANTIATE_TEST_SUITE_P(PersistedStores, ForwardFilterCollectionTest,
                         testing::Bool());
}  // namespace zvec::test
