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
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"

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

  CollectionSchema schema("fts_single_stage_rollover");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());
  auto created = Collection::CreateAndOpen(
      path_, schema, CollectionOptions{false, GetParam()});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  collection_ = created.value();

  {
    std::vector<Doc> init;
    init.reserve(980);
    for (int i = 0; i < 980; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      d.set<std::string>("content", "alpha common document");
      init.push_back(std::move(d));
    }
    auto ins = collection_->insert(init);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }

  std::atomic<bool> test_done{false};
  std::thread watchdog([&]() {
    for (int i = 0; i < 600 && !test_done.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!test_done.load(std::memory_order_acquire)) {
      std::abort();
    }
  });
  auto stop_watchdog = ailego::ScopeGuard::Make([&]() {
    test_done.store(true, std::memory_order_release);
    if (watchdog.joinable()) {
      watchdog.join();
    }
  });

  std::atomic<bool> stop{false};
  std::atomic<bool> writing_active{false};
  std::atomic<int> ready_readers{0};
  std::atomic<int> query_errors{0};
  std::atomic<int> bad_results{0};
  std::atomic<int> completed_queries{0};
  std::atomic<int> queries_during_rollover{0};
  std::vector<std::thread> readers;
  auto join_readers = ailego::ScopeGuard::Make([&]() {
    stop.store(true, std::memory_order_release);
    for (auto &th : readers) {
      if (th.joinable()) {
        th.join();
      }
    }
  });

  constexpr int kReaderCount = 2;
  for (int t = 0; t < kReaderCount; ++t) {
    readers.emplace_back([&]() {
      SearchQuery q;
      q.topk_ = 10;
      q.filter_ = "age >= 0";
      q.output_fields_ = std::vector<std::string>{"age"};
      q.target_.field_name_ = "content";
      q.target_.clause_ = FtsClause{"alpha OR common", ""};
      bool signaled_ready = false;
      while (!stop.load(std::memory_order_acquire)) {
        const bool during_write =
            writing_active.load(std::memory_order_acquire);
        auto r = collection_->query(q);
        if (!r.has_value()) {
          query_errors.fetch_add(1, std::memory_order_relaxed);
        } else {
          if (r->empty()) {
            bad_results.fetch_add(1, std::memory_order_relaxed);
          } else {
            for (const auto &doc : *r) {
              if (!doc || doc->pk().rfind("pk_", 0) != 0 || !doc->has("age") ||
                  doc->get<int32_t>("age").value() < 0) {
                bad_results.fetch_add(1, std::memory_order_relaxed);
                break;
              }
            }
          }
          completed_queries.fetch_add(1, std::memory_order_relaxed);
          if (during_write) {
            queries_during_rollover.fetch_add(1, std::memory_order_relaxed);
          }
        }
        if (!signaled_ready) {
          signaled_ready = true;
          ready_readers.fetch_add(1, std::memory_order_release);
        }
      }
    });
  }

  // Wait until readers have executed the locked single-stage forward filter
  // path before triggering rollover dump().
  while (ready_readers.load(std::memory_order_acquire) < kReaderCount) {
    std::this_thread::yield();
  }
  EXPECT_GT(probe_->locked.load(), 0);

  writing_active.store(true, std::memory_order_release);
  for (int round = 0; round < 60; ++round) {
    std::vector<Doc> batch;
    Doc d;
    d.set_pk("pk_" + std::to_string(round % 20));
    d.set<int32_t>("age", round);
    d.set<std::string>("content", "alpha common updated");
    batch.push_back(std::move(d));
    auto up = collection_->upsert(batch);
    ASSERT_TRUE(up.has_value()) << up.error().message();
    for (const auto &st : *up) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    if (round == 20) {
      std::this_thread::yield();
    }
  }
  writing_active.store(false, std::memory_order_release);

  stop.store(true, std::memory_order_release);
  for (auto &th : readers) {
    th.join();
  }

  EXPECT_EQ(query_errors.load(), 0);
  EXPECT_EQ(bad_results.load(), 0);
  EXPECT_GT(completed_queries.load(), 0);
  EXPECT_GT(queries_during_rollover.load(), 0);
  EXPECT_GT(probe_->locked.load(), 0);
  EXPECT_TRUE(
      FileHelper::DirectoryExists(FileHelper::MakeSegmentPath(path_, 1)));

  // Post-rollover quiescent check: updated PKs have final ages and no stale
  // duplicates.
  SearchQuery verify;
  verify.topk_ = 30;
  verify.filter_ = "age >= 0";
  verify.output_fields_ = std::vector<std::string>{"age"};
  verify.target_.field_name_ = "content";
  verify.target_.clause_ = FtsClause{"updated", ""};
  auto verify_res = collection_->query(verify);
  ASSERT_TRUE(verify_res.has_value()) << verify_res.error().message();
  ASSERT_EQ(verify_res->size(), 20u);
  std::unordered_map<std::string, int32_t> seen_ages;
  for (const auto &doc : *verify_res) {
    ASSERT_NE(doc, nullptr);
    EXPECT_TRUE(
        seen_ages.emplace(doc->pk(), doc->get<int32_t>("age").value()).second);
  }
  for (int i = 0; i < 20; ++i) {
    const std::string pk = "pk_" + std::to_string(i);
    auto it = seen_ages.find(pk);
    ASSERT_NE(it, seen_ages.end()) << "Missing updated PK: " << pk;
    EXPECT_EQ(it->second, 40 + i);
  }
}

INSTANTIATE_TEST_SUITE_P(Parquet, BufferedReadFailureTest,
                         testing::Values(false));

INSTANTIATE_TEST_SUITE_P(PersistedStores, ForwardFilterCollectionTest,
                         testing::Bool());
}  // namespace zvec::test
