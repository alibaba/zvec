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

#include "mixed_reducer/merged_provider_index_holder.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <turbo/quantizer/fp32_quantizer/fp32_quantizer.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "ailego/pattern/defer.h"
#include "algorithm/ivf/ivf_params.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "mixed_reducer/mixed_streamer_reducer.h"
#include "utility/temporary_buffer_storage.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec {
namespace core {
namespace {

constexpr size_t kDimension = 2;

template <IndexMeta::DataType DT = IndexMeta::DataType::DT_FP32,
          typename T = float>
IndexProvider::Pointer MakeProvider(
    const std::vector<std::pair<uint64_t, float>> &docs,
    size_t dimension = kDimension) {
  auto provider = std::make_shared<MultiPassIndexProvider<DT>>(dimension);
  for (const auto &doc : docs) {
    ailego::NumericalVector<T> vector(dimension);
    vector[0] = doc.second;
    if (dimension > 1) {
      vector[1] = doc.second + 0.5f;
    }
    EXPECT_TRUE(provider->emplace(doc.first, std::move(vector)));
  }
  return provider;
}

struct ProviderLifetimeStats {
  size_t created_count{0};
  size_t live_count{0};
  size_t peak_live_count{0};
};

class CountingProvider final : public IndexProvider {
 public:
  CountingProvider(IndexProvider::Pointer delegate,
                   std::shared_ptr<ProviderLifetimeStats> stats)
      : delegate_(std::move(delegate)), stats_(std::move(stats)) {
    ++stats_->created_count;
    ++stats_->live_count;
    stats_->peak_live_count =
        std::max(stats_->peak_live_count, stats_->live_count);
  }

  ~CountingProvider() override {
    --stats_->live_count;
  }

  size_t count() const override {
    return delegate_->count();
  }

  size_t dimension() const override {
    return delegate_->dimension();
  }

  IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }

  size_t element_size() const override {
    return delegate_->element_size();
  }

  IndexHolder::Iterator::Pointer create_iterator() override {
    return delegate_->create_iterator();
  }

  const void *get_vector(uint64_t key) const override {
    return delegate_->get_vector(key);
  }

  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return delegate_->get_vector(key, block);
  }

  const std::string &owner_class() const override {
    return delegate_->owner_class();
  }

 private:
  IndexProvider::Pointer delegate_{};
  std::shared_ptr<ProviderLifetimeStats> stats_{};
};

enum class BlockReply {
  kOwned,
  kBorrowed,
  kUnsupported,
  kError,
  kNull,
  kShort
};

struct BlockReadStats {
  BlockReply reply{BlockReply::kOwned};
  size_t block_reads{0};
  size_t pointer_reads{0};
  size_t released_providers{0};
  const IndexStorage::MemoryBlock *block{nullptr};
};

class BlockReadProvider final : public IndexProvider {
 public:
  BlockReadProvider(IndexProvider::Pointer delegate,
                    std::shared_ptr<BlockReadStats> stats,
                    const std::shared_ptr<ailego::VecBufferPool> &pool)
      : delegate_(std::move(delegate)), stats_(std::move(stats)) {
    if (pool) {
      handle_ = std::make_unique<ailego::VecBufferPoolHandle>(pool);
    }
  }

  ~BlockReadProvider() override {
    if (last_block_) {
      // The reader must release blocks while their provider is still alive.
      EXPECT_EQ(nullptr, last_block_->data());
      ++stats_->released_providers;
      stats_->block = nullptr;
    }
  }

  size_t count() const override {
    return delegate_->count();
  }
  size_t dimension() const override {
    return delegate_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }
  size_t element_size() const override {
    return delegate_->element_size();
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    return delegate_->create_iterator();
  }
  const std::string &owner_class() const override {
    return delegate_->owner_class();
  }

  const void *get_vector(uint64_t key) const override {
    ++stats_->pointer_reads;
    return delegate_->get_vector(key);
  }

  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    ++stats_->block_reads;
    // Even repeated reads from this provider cannot retain the previous pin
    // or scratch allocation while the next vector is fetched.
    EXPECT_EQ(nullptr, block.data());
    last_block_ = &block;
    stats_->block = &block;
    if (handle_) {
      size_t page_id = 0;
      char *data = handle_->get_single_page(key * ailego::kVectorPageSize,
                                            element_size(), page_id);
      if (!data) {
        return IndexError_ReadData;
      }
      block.reset(handle_.get(), page_id, data);
      return 0;
    }
    if (stats_->reply == BlockReply::kNull) {
      return 0;
    }
    if (stats_->reply == BlockReply::kBorrowed) {
      return delegate_->get_vector(key, block);
    }
    const void *data = delegate_->get_vector(key);
    if (!data) {
      return IndexError_NoExist;
    }
    const size_t bytes =
        element_size() - (stats_->reply == BlockReply::kShort ? 1 : 0);
    void *copy = ailego_malloc(bytes);
    if (!copy) {
      return IndexError_NoMemory;
    }
    std::memcpy(copy, data, bytes);
    block = IndexStorage::MemoryBlock::MakeOwned(copy, bytes);
    // Deliberately populate the output on errors to check that it is dropped.
    if (stats_->reply == BlockReply::kUnsupported) {
      return IndexError_NotImplemented;
    }
    return stats_->reply == BlockReply::kError ? IndexError_ReadData : 0;
  }

 private:
  IndexProvider::Pointer delegate_;
  std::shared_ptr<BlockReadStats> stats_;
  std::unique_ptr<ailego::VecBufferPoolHandle> handle_;
  mutable IndexStorage::MemoryBlock *last_block_{nullptr};
};

class TestStreamer final : public IndexStreamer {
 public:
  using ProviderFactory =
      std::function<IndexProvider::Pointer(size_t create_count)>;

  TestStreamer(ProviderFactory provider_factory,
               std::shared_ptr<ProviderLifetimeStats> stats,
               size_t dimension = kDimension,
               IndexMeta::DataType data_type = IndexMeta::DataType::DT_FP32)
      : provider_factory_(std::move(provider_factory)),
        stats_(std::move(stats)),
        meta_(data_type, dimension) {}

  int open(IndexStorage::Pointer) override {
    return 0;
  }

  int flush(uint64_t) override {
    return 0;
  }

  int close() override {
    return 0;
  }

  int cleanup() override {
    return 0;
  }

  const Stats &stats() const override {
    return stats_value_;
  }

  const IndexMeta &meta() const override {
    return meta_;
  }

  IndexProvider::Pointer create_provider() const override {
    auto provider = provider_factory_(provider_create_count_++);
    if (!provider) {
      return nullptr;
    }
    return std::make_shared<CountingProvider>(std::move(provider), stats_);
  }

 private:
  ProviderFactory provider_factory_{};
  std::shared_ptr<ProviderLifetimeStats> stats_{};
  Stats stats_value_{};
  IndexMeta meta_{};
  mutable size_t provider_create_count_{0};
};

IndexStreamer::Pointer MakeStreamer(
    const std::vector<std::pair<uint64_t, float>> &docs,
    const std::shared_ptr<ProviderLifetimeStats> &stats) {
  return std::make_shared<TestStreamer>(
      [docs](size_t) { return MakeProvider(docs); }, stats);
}

IndexStreamer::Pointer MakeStreamer(
    const std::vector<std::pair<uint64_t, float>> &docs) {
  return MakeStreamer(docs, std::make_shared<ProviderLifetimeStats>());
}

enum class IteratorFailureOperation { kValidity, kKey, kData };

struct IteratorReadFailure {
  IteratorFailureOperation operation{IteratorFailureOperation::kValidity};
  size_t ordinal{0};
  bool enabled{true};
};

class FailingIteratorProvider final
    : public MultiPassIndexProvider<IndexMeta::DataType::DT_FP32> {
 public:
  FailingIteratorProvider(std::shared_ptr<IteratorReadFailure> failure,
                          size_t count)
      : MultiPassIndexProvider(kDimension), failure_(std::move(failure)) {
    for (size_t i = 0; i < count; ++i) {
      ailego::NumericalVector<float> vector(kDimension);
      vector[0] = static_cast<float>(i);
      vector[1] = static_cast<float>(i) + 0.5F;
      EXPECT_TRUE(this->emplace(i, std::move(vector)));
    }
  }

  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<FailingIterator>(
        MultiPassIndexProvider::create_iterator(), failure_);
  }

 private:
  class FailingIterator final : public IndexHolder::Iterator {
   public:
    FailingIterator(IndexHolder::Iterator::Pointer delegate,
                    std::shared_ptr<IteratorReadFailure> failure)
        : delegate_(std::move(delegate)), failure_(std::move(failure)) {}

    bool is_valid() const override {
      return !failed(IteratorFailureOperation::kValidity) &&
             delegate_->is_valid();
    }
    const void *data() const override {
      return failed(IteratorFailureOperation::kData) ? nullptr
                                                     : delegate_->data();
    }
    uint64_t key() const override {
      return failed(IteratorFailureOperation::kKey)
                 ? std::numeric_limits<uint64_t>::max()
                 : delegate_->key();
    }
    void next() override {
      delegate_->next();
      ++ordinal_;
    }
    int status() const override {
      return status_;
    }

   private:
    bool failed(IteratorFailureOperation operation) const {
      if (failure_->enabled && failure_->operation == operation &&
          failure_->ordinal == ordinal_) {
        status_ = IndexError_ReadData;
      }
      return status_ != 0;
    }

    IndexHolder::Iterator::Pointer delegate_;
    std::shared_ptr<IteratorReadFailure> failure_;
    size_t ordinal_{0};
    mutable int status_{0};
  };

  std::shared_ptr<IteratorReadFailure> failure_;
};

IndexStreamer::Pointer MakeFailingIteratorStreamer(
    const std::shared_ptr<IteratorReadFailure> &failure, size_t count) {
  return std::make_shared<TestStreamer>(
      [failure, count](size_t) {
        return std::make_shared<FailingIteratorProvider>(failure, count);
      },
      std::make_shared<ProviderLifetimeStats>());
}

IndexStreamer::Pointer MakeBlockStreamer(
    const std::vector<std::pair<uint64_t, float>> &docs,
    const std::shared_ptr<BlockReadStats> &stats,
    const std::shared_ptr<ProviderLifetimeStats> &lifetime,
    const std::shared_ptr<ailego::VecBufferPool> &pool = {}) {
  return std::make_shared<TestStreamer>(
      [docs, stats, pool](size_t) {
        return std::make_shared<BlockReadProvider>(MakeProvider(docs), stats,
                                                   pool);
      },
      lifetime);
}

MergedProviderIndexHolder::Source MakeSource(
    const IndexStreamer::Pointer &owner) {
  MergedProviderIndexHolder::Source source;
  source.owner = owner;
  source.provider_meta =
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension);
  return source;
}

std::vector<std::pair<uint64_t, float>> ReadAll(
    MergedProviderIndexHolder *holder) {
  std::vector<std::pair<uint64_t, float>> docs;
  auto iter = holder->create_iterator();
  EXPECT_TRUE(iter != nullptr);
  while (iter && iter->is_valid()) {
    const float *data = static_cast<const float *>(iter->data());
    EXPECT_TRUE(data != nullptr);
    if (!data) {
      break;
    }
    docs.emplace_back(iter->key(), data[0]);
    iter->next();
  }
  return docs;
}

TEST(MergedProviderIndexHolderTest, PlanningRejectsMappingErrorsBeforeFilter) {
  for (auto operation :
       {IteratorFailureOperation::kValidity, IteratorFailureOperation::kKey}) {
    for (size_t failed_ordinal : {0U, 4096U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      auto failure = std::make_shared<IteratorReadFailure>();
      failure->operation = operation;
      failure->ordinal = failed_ordinal;
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(MakeFailingIteratorStreamer(failure, 4098))});
      size_t filter_calls = 0;
      IndexFilter filter;
      filter.set([&](uint64_t) {
        ++filter_calls;
        return true;
      });
      EXPECT_EQ(IndexError_ReadData, holder.init(filter));
      EXPECT_EQ(IndexError_ReadData, holder.status());
      EXPECT_EQ(failed_ordinal, filter_calls);
      EXPECT_EQ(nullptr, holder.create_iterator());
    }
  }
}

TEST(MergedProviderIndexHolderTest, PlanningPreservesVectorReadError) {
  auto failure = std::make_shared<IteratorReadFailure>();
  failure->operation = IteratorFailureOperation::kData;
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeFailingIteratorStreamer(failure, 3))});
  EXPECT_EQ(IndexError_ReadData, holder.init({}));
  EXPECT_EQ(IndexError_ReadData, holder.status());
}

TEST(MergedProviderIndexHolderTest, SequentialPassPreservesIteratorReadError) {
  for (auto operation :
       {IteratorFailureOperation::kValidity, IteratorFailureOperation::kData}) {
    for (size_t failed_ordinal : {0U, 2U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      auto failure = std::make_shared<IteratorReadFailure>();
      failure->operation = operation;
      failure->ordinal = failed_ordinal;
      failure->enabled = false;
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(MakeFailingIteratorStreamer(failure, 3))});
      ASSERT_EQ(0, holder.init({}));
      failure->enabled = true;
      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      size_t read_count = 0;
      for (; iter->is_valid(); iter->next()) {
        (void)iter->data();
        if (iter->status() != 0) {
          break;
        }
        ++read_count;
      }
      EXPECT_EQ(failed_ordinal, read_count);
      EXPECT_EQ(IndexError_ReadData, iter->status());
      EXPECT_EQ(IndexError_ReadData, holder.status());
      EXPECT_FALSE(iter->is_valid());
    }
  }
}

TEST(MergedProviderIndexHolderTest, OrdinalKeyPassPreservesIteratorReadError) {
  for (auto operation :
       {IteratorFailureOperation::kValidity, IteratorFailureOperation::kKey}) {
    for (size_t failed_ordinal : {0U, 2U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      auto failure = std::make_shared<IteratorReadFailure>();
      failure->operation = operation;
      failure->ordinal = failed_ordinal;
      failure->enabled = false;
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(MakeFailingIteratorStreamer(failure, 3))});
      ASSERT_EQ(0, holder.init({}));
      failure->enabled = true;
      OrdinalAccessHolder::Reader::Pointer reader;
      EXPECT_EQ(IndexError_ReadData, holder.create_ordinal_reader(&reader));
      EXPECT_EQ(nullptr, reader);
      EXPECT_EQ(IndexError_ReadData, holder.status());
    }
  }
}

TEST(MergedProviderIndexHolderTest, StreamerMergePreservesIteratorReadError) {
  for (auto operation :
       {IteratorFailureOperation::kValidity, IteratorFailureOperation::kKey,
        IteratorFailureOperation::kData}) {
    for (size_t failed_ordinal : {0U, 2U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      auto failure = std::make_shared<IteratorReadFailure>();
      failure->operation = operation;
      failure->ordinal = failed_ordinal;
      auto source = MakeFailingIteratorStreamer(failure, 3);
      auto target = MakeStreamer({});
      ailego::ThreadPool pool(1, false);
      MixedStreamerReducer reducer;
      ailego::Params params;
      params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
      ASSERT_EQ(0, reducer.init(params));
      reducer.set_thread_pool(&pool);
      ASSERT_EQ(0,
                reducer.set_target_streamer_wiht_info(
                    nullptr, target, nullptr, nullptr,
                    IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
      ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
      size_t filter_calls = 0;
      IndexFilter filter;
      filter.set([&](uint64_t key) {
        ++filter_calls;
        return operation != IteratorFailureOperation::kData ||
               key < failed_ordinal;
      });
      EXPECT_EQ(IndexError_ReadData, reducer.reduce(filter));
      EXPECT_EQ(failed_ordinal +
                    (operation == IteratorFailureOperation::kData ? 1U : 0U),
                filter_calls);
      // A failed read must not publish the target as ready for dumping.
      EXPECT_EQ(IndexError_NoReady, reducer.dump(nullptr));
    }
  }
}

class ReadFailureReformer : public IndexReformer {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int load(IndexStorage::Pointer) override {
    return 0;
  }
  int unload() override {
    return 0;
  }
  int revert(const void *in, const IndexQueryMeta &meta,
             std::string *out) const override {
    if (fail && *static_cast<const float *>(in) == failed_value) {
      return IndexError_ReadData;
    }
    out->assign(static_cast<const char *>(in), meta.element_size());
    return 0;
  }
  bool fail{false};
  float failed_value{0.0F};
};

class RetainingTestBuilder : public IndexBuilder {
 public:
  explicit RetainingTestBuilder(const std::string &name = "SnapshotTestBuilder",
                                ailego::ThreadPool *expected_pool = nullptr)
      : expected_pool_(expected_pool) {
    set_name(name);
  }
  int train(IndexThreads::Pointer threads, IndexHolder::Pointer) override {
    ++train_calls;
    train_thread_count = threads ? threads->count() : 0;
    train_used_expected_pool = uses_expected_pool(threads);
    return 0;
  }
  int build(IndexThreads::Pointer threads,
            IndexHolder::Pointer input) override {
    build_thread_count = threads ? threads->count() : 0;
    build_used_expected_pool = uses_expected_pool(threads);
    holder = std::move(input);
    return 0;
  }
  int cleanup() override {
    holder.reset();
    return 0;
  }
  const Stats &stats() const override {
    return stats_;
  }

  size_t train_calls{0};
  size_t train_thread_count{0};
  size_t build_thread_count{0};
  bool train_used_expected_pool{false};
  bool build_used_expected_pool{false};
  IndexHolder::Pointer holder;

 private:
  bool uses_expected_pool(const IndexThreads::Pointer &threads) const {
    if (!threads || !expected_pool_) {
      return false;
    }
    std::atomic<bool> used{false};
    auto group = threads->make_group();
    group->submit(ailego::Closure::New([&]() {
      used.store(expected_pool_->indexof_this() >= 0,
                 std::memory_order_relaxed);
    }));
    group->wait_finish();
    return used.load(std::memory_order_relaxed);
  }

  ailego::ThreadPool *expected_pool_{nullptr};
  Stats stats_;
};

class ThreadRecordingConverter : public IndexConverter {
 public:
  ThreadRecordingConverter(IndexMeta meta, ailego::ThreadPool *expected_pool)
      : meta_(std::move(meta)), expected_pool_(expected_pool) {}

  int init(const IndexMeta &, const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    result_.reset();
    return 0;
  }
  int train(IndexHolder::Pointer) override {
    legacy_train_called = true;
    return IndexError_Runtime;
  }
  int train(IndexHolder::Pointer, IndexThreads::Pointer threads) override {
    train_thread_count = threads->count();
    auto group = threads->make_group();
    group->submit(ailego::Closure::New([this]() {
      used_expected_pool.store(expected_pool_->indexof_this() >= 0,
                               std::memory_order_relaxed);
    }));
    group->wait_finish();
    return 0;
  }
  int transform(IndexHolder::Pointer holder) override {
    result_ = std::move(holder);
    return 0;
  }
  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }
  const Stats &stats() const override {
    return stats_;
  }
  IndexHolder::Pointer result() const override {
    return result_;
  }
  const IndexMeta &meta() const override {
    return meta_;
  }

  size_t train_thread_count{0};
  std::atomic<bool> used_expected_pool{false};
  bool legacy_train_called{false};

 private:
  IndexMeta meta_;
  ailego::ThreadPool *expected_pool_;
  IndexHolder::Pointer result_;
  Stats stats_;
};

TEST(MergedProviderIndexHolderTest, NonIvfBuildersRetainOwnedInput) {
  for (auto type : {IndexMeta::DataType::DT_FP32, IndexMeta::DataType::DT_FP16,
                    IndexMeta::DataType::DT_INT8}) {
    SCOPED_TRACE(static_cast<int>(type));
    bool source_available = true;
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto source = std::make_shared<TestStreamer>(
        [&](size_t) -> IndexProvider::Pointer {
          if (!source_available) return nullptr;
          const std::vector<std::pair<uint64_t, float>> docs{
              {5, 1.0F}, {9, 2.0F}, {12, 3.0F}};
          if (type == IndexMeta::DataType::DT_FP16) {
            return MakeProvider<IndexMeta::DataType::DT_FP16, ailego::Float16>(
                docs);
          }
          if (type == IndexMeta::DataType::DT_INT8) {
            return MakeProvider<IndexMeta::DataType::DT_INT8, int8_t>(docs);
          }
          return MakeProvider(docs);
        },
        lifetime, kDimension, type);
    auto builder = std::make_shared<RetainingTestBuilder>();
    auto expected_provider = source->create_provider();
    std::vector<std::string> expected;
    for (auto key : {5u, 12u}) {
      expected.emplace_back(
          static_cast<const char *>(expected_provider->get_vector(key)),
          expected_provider->element_size());
    }
    expected_provider.reset();
    {
      ailego::ThreadPool pool(1, false);
      MixedStreamerReducer reducer;
      ailego::Params params;
      params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
      ASSERT_EQ(0, reducer.init(params));
      reducer.set_thread_pool(&pool);
      ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                       builder, source, nullptr, nullptr,
                       IndexQueryMeta(type, kDimension)));
      ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
      size_t filter_calls = 0;
      IndexFilter filter;
      filter.set([&](uint64_t key) {
        ++filter_calls;
        return key == 9;
      });
      ASSERT_EQ(0, reducer.reduce(filter));
      EXPECT_EQ(3u, filter_calls);
    }
    ASSERT_NE(nullptr, builder->holder);
    EXPECT_EQ(nullptr,
              dynamic_cast<MergedProviderIndexHolder *>(builder->holder.get()));
    EXPECT_EQ(type, builder->holder->data_type());
    EXPECT_EQ(2u, builder->holder->count());
    EXPECT_TRUE(builder->holder->multipass());
    const auto provider_count = lifetime->created_count;
    std::weak_ptr<TestStreamer> source_owner = source;
    source_available = false;
    source.reset();
    EXPECT_TRUE(source_owner.expired());
    EXPECT_EQ(0u, lifetime->live_count);
    // A later dump (including a repeated dump) must not revisit the source.
    for (size_t pass = 0; pass < 2; ++pass) {
      auto iter = builder->holder->create_iterator();
      ASSERT_NE(nullptr, iter);
      size_t ordinal = 0;
      for (; iter->is_valid(); iter->next(), ++ordinal) {
        ASSERT_LT(ordinal, expected.size());
        EXPECT_EQ(ordinal, iter->key());
        ASSERT_NE(nullptr, iter->data());
        EXPECT_EQ(expected[ordinal],
                  std::string(static_cast<const char *>(iter->data()),
                              builder->holder->element_size()));
      }
      EXPECT_EQ(expected.size(), ordinal);
    }
    EXPECT_EQ(provider_count, lifetime->created_count);
  }
}

TEST(MergedProviderIndexHolderTest,
     NonIvfBuildersRejectFailedInputBeforeTraining) {
  auto source = MakeStreamer({{0, 0.0F}, {1, 1.0F}});
  auto reformer = std::make_shared<ReadFailureReformer>();
  reformer->failed_value = 1.0F;
  reformer->fail = true;
  auto builder = std::make_shared<RetainingTestBuilder>();
  ailego::ThreadPool pool(1, false);
  MixedStreamerReducer reducer;
  ailego::Params params;
  params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
  ASSERT_EQ(0, reducer.init(params));
  reducer.set_thread_pool(&pool);
  ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                   builder, source, nullptr, nullptr,
                   IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
  ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, reformer));
  EXPECT_EQ(IndexError_ReadData, reducer.reduce({}));
  EXPECT_EQ(0u, builder->train_calls);
  EXPECT_EQ(nullptr, builder->holder);
}

TEST(MergedProviderIndexHolderTest,
     IvfBuilderUsesProviderBackedInputAndReducerThreadPool) {
  auto source = MakeStreamer({{0, 0.0F}, {1, 1.0F}});
  ailego::ThreadPool pool(2, false);
  auto builder = std::make_shared<RetainingTestBuilder>("IVFBuilder", &pool);
  MixedStreamerReducer reducer;
  ailego::Params params;
  params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
  ASSERT_EQ(0, reducer.init(params));
  reducer.set_thread_pool(&pool);
  ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                   builder, source, nullptr, nullptr,
                   IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
  ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
  ASSERT_EQ(0, reducer.reduce({}));
  EXPECT_EQ(pool.count(), builder->train_thread_count);
  EXPECT_EQ(pool.count(), builder->build_thread_count);
  EXPECT_TRUE(builder->train_used_expected_pool);
  EXPECT_TRUE(builder->build_used_expected_pool);
  ASSERT_NE(nullptr, builder->holder);
  auto *merged =
      dynamic_cast<MergedProviderIndexHolder *>(builder->holder.get());
  ASSERT_NE(nullptr, merged);
  EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{{0, 0.0F}, {1, 1.0F}}),
            ReadAll(merged));
}

TEST(MergedProviderIndexHolderTest, ConverterUsesReducerThreadPool) {
  auto source = MakeStreamer({{0, 0.0F}, {1, 1.0F}});
  ailego::ThreadPool pool(2, false);
  auto converter =
      std::make_shared<ThreadRecordingConverter>(source->meta(), &pool);
  auto builder = std::make_shared<RetainingTestBuilder>("IVFBuilder", &pool);
  MixedStreamerReducer reducer;
  ailego::Params params;
  params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
  ASSERT_EQ(0, reducer.init(params));
  reducer.set_thread_pool(&pool);
  ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                   builder, source, converter, nullptr,
                   IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
  ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
  ASSERT_EQ(0, reducer.reduce({}));
  EXPECT_EQ(pool.count(), converter->train_thread_count);
  EXPECT_TRUE(converter->used_expected_pool);
  EXPECT_FALSE(converter->legacy_train_called);
  EXPECT_TRUE(builder->train_used_expected_pool);
  EXPECT_TRUE(builder->build_used_expected_pool);
}

TEST(MergedProviderIndexHolderTest, PlainTurboFp32KeepsOrdinalReads) {
  auto source = MakeStreamer({{0, 0.0F}, {1, 1.0F}});
  auto quantizer = std::make_shared<turbo::Fp32Quantizer>();
  ASSERT_EQ(0, quantizer->init(source->meta(), {}));
  auto builder = std::make_shared<RetainingTestBuilder>("IVFBuilder");
  ailego::ThreadPool pool(1, false);
  MixedStreamerReducer reducer;
  ailego::Params params;
  params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
  ASSERT_EQ(0, reducer.init(params));
  reducer.set_thread_pool(&pool);
  ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                   builder, source, nullptr, nullptr,
                   IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
  ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr, quantizer));
  ASSERT_EQ(0, reducer.reduce({}));
  ASSERT_NE(nullptr, builder->holder);
  auto *merged =
      dynamic_cast<MergedProviderIndexHolder *>(builder->holder.get());
  ASSERT_NE(nullptr, merged);
  EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{{0, 0.0F}, {1, 1.0F}}),
            ReadAll(merged));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, merged->create_ordinal_reader(&reader));
  uint64_t key = 0;
  const void *data = nullptr;
  ASSERT_EQ(0, reader->read(1, &key, &data));
  EXPECT_EQ(1u, key);
  ASSERT_NE(nullptr, data);
  EXPECT_FLOAT_EQ(1.0F, static_cast<const float *>(data)[0]);
}

TEST(MergedProviderIndexHolderTest, QuantizerDecodeFailuresPropagate) {
  class FailingQuantizer : public turbo::Fp32Quantizer {
   public:
    int dequantize(const void *in, const IndexQueryMeta &meta,
                   std::string *out) const override {
      if (fail) return IndexError_ReadData;
      int ret = Fp32Quantizer::dequantize(in, meta, out);
      if (short_output) out->resize(1);
      return ret;
    }
    bool fail{false};
    bool short_output{false};
  };
  for (bool fail_planning : {false, true}) {
    for (bool short_output : {false, true}) {
      auto source = MakeSource(MakeStreamer({{0, 0.0F}, {1, 1.0F}}));
      auto quantizer = std::make_shared<FailingQuantizer>();
      ASSERT_EQ(0, quantizer->init(source.owner->meta(), {}));
      source.quantizer = quantizer;
      source.need_revert = true;
      MergedProviderIndexHolder holder(source.provider_meta, {source});
      const int error =
          short_output ? IndexError_Mismatch : IndexError_ReadData;
      if (fail_planning) {
        quantizer->fail = !short_output;
        quantizer->short_output = short_output;
        EXPECT_EQ(error, holder.init({}));
      } else {
        ASSERT_EQ(0, holder.init({}));
        OrdinalAccessHolder::Reader::Pointer reader;
        EXPECT_EQ(IndexError_NotImplemented,
                  holder.create_ordinal_reader(&reader));
        EXPECT_EQ(0, holder.status());
        for (int pass = 0; pass < 2; ++pass) {
          EXPECT_EQ(
              (std::vector<std::pair<uint64_t, float>>{{0, 0.0F}, {1, 1.0F}}),
              ReadAll(&holder));
        }
        auto iter = holder.create_iterator();
        ASSERT_NE(nullptr, iter);
        ASSERT_NE(nullptr, iter->data());
        quantizer->fail = !short_output;
        quantizer->short_output = short_output;
        iter->next();
        const void *placeholder = iter->data();
        ASSERT_NE(nullptr, placeholder);
        EXPECT_EQ(placeholder, iter->data());
        EXPECT_FALSE(iter->is_valid());
      }
      EXPECT_EQ(error, holder.status());
    }
  }
}

TEST(MergedProviderIndexHolderTest, RejectsQuantizerMetaMismatch) {
  for (bool wrong_dimension : {false, true}) {
    auto source = MakeSource(MakeStreamer({{0, 1.0F}}));
    IndexMeta meta(IndexMeta::DT_FP32,
                   wrong_dimension ? kDimension + 1 : kDimension);
    if (!wrong_dimension) meta.set_metric("Cosine", 0, ailego::Params());
    source.quantizer = std::make_shared<turbo::Fp32Quantizer>();
    ASSERT_EQ(0, source.quantizer->init(meta, {}));
    source.need_revert = true;
    MergedProviderIndexHolder holder(source.provider_meta, {source});
    EXPECT_EQ(IndexError_Mismatch, holder.init({}));
  }
}

TEST(MergedProviderIndexHolderTest, FailedReadKeepsRepeatedDataCallsSafe) {
  auto source = MakeSource(MakeStreamer({{0, 0.0F}, {1, 1.0F}}));
  auto reformer = std::make_shared<ReadFailureReformer>();
  source.reformer = reformer;
  source.need_revert = true;
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {source});
  ASSERT_EQ(0, holder.init({}));
  auto iter = holder.create_iterator();
  ASSERT_NE(nullptr, iter);
  ASSERT_TRUE(iter->is_valid());
  reformer->fail = true;
  const void *data = iter->data();
  ASSERT_NE(nullptr, data);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_ReadData, holder.status());
  EXPECT_EQ(
      std::string(holder.element_size(), 0),
      std::string(static_cast<const char *>(data), holder.element_size()));
  EXPECT_EQ(data, iter->data());
  // An error remains terminal even though the current pointer stays safe.
  iter->next();
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(nullptr, holder.create_iterator());
}

TEST(MergedProviderIndexHolderTest, UniformUint4RejectsFailedVectorReads) {
  // A failure on the last record must not train successfully from zeros.
  for (float failed_value : {0.0F, 2.0F}) {
    SCOPED_TRACE(failed_value);
    auto source = MakeSource(MakeStreamer({{0, 0.0F}, {1, 1.0F}, {2, 2.0F}}));
    auto reformer = std::make_shared<ReadFailureReformer>();
    source.reformer = reformer;
    source.need_revert = true;
    auto holder = std::make_shared<MergedProviderIndexHolder>(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        std::vector<MergedProviderIndexHolder::Source>{source});
    ASSERT_EQ(0, holder->init({}));
    auto converter = IndexFactory::CreateConverter("UniformUint4Converter");
    ASSERT_NE(nullptr, converter);
    IndexMeta meta(IndexMeta::DataType::DT_FP32, kDimension);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    ASSERT_EQ(0, converter->init(meta, {}));
    reformer->failed_value = failed_value;
    reformer->fail = true;
    EXPECT_EQ(IndexError_ReadData, converter->train(holder));
    EXPECT_EQ(IndexError_ReadData, holder->status());
    EXPECT_EQ(0u, converter->stats().trained_count());
  }
}

TEST(MergedProviderIndexHolderTest, FiltersRewritesIdsAndSupportsMultiPass) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto first = MakeStreamer({{0, 10.0f}, {1, 11.0f}}, lifetime);
  auto second = MakeStreamer({{0, 20.0f}, {1, 21.0f}, {2, 22.0f}}, lifetime);

  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(first));
  sources.emplace_back(MakeSource(second));

  size_t filter_calls = 0;
  IndexFilter filter;
  filter.set([&filter_calls](uint64_t logical_id) {
    ++filter_calls;
    return logical_id == 1 || logical_id == 3;
  });

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources));
  ASSERT_EQ(0, holder.init(filter));
  EXPECT_EQ(3u, holder.count());
  EXPECT_EQ(2u, holder.filtered_count());
  EXPECT_EQ(5u, filter_calls);
  EXPECT_TRUE(holder.multipass());
  EXPECT_EQ(2u, lifetime->created_count);
  EXPECT_EQ(0u, lifetime->live_count);
  EXPECT_EQ(1u, lifetime->peak_live_count);

  const std::vector<std::pair<uint64_t, float>> expected = {
      {0, 10.0f}, {1, 20.0f}, {2, 22.0f}};
  EXPECT_EQ(expected, ReadAll(&holder));
  EXPECT_EQ(0u, lifetime->live_count);
  EXPECT_EQ(expected, ReadAll(&holder));
  EXPECT_EQ(6u, lifetime->created_count);
  EXPECT_EQ(0u, lifetime->live_count);
  EXPECT_EQ(1u, lifetime->peak_live_count);

  // Filter decisions are planned once and do not depend on filter lifetime or
  // side effects during later builder passes.
  EXPECT_EQ(5u, filter_calls);
  EXPECT_EQ(0, holder.status());
}

TEST(MergedProviderIndexHolderTest, RejectsUnreformedMetaMismatch) {
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(MakeStreamer({{0, 10.0f}})));

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension + 1),
      std::move(sources));
  EXPECT_EQ(IndexError_Mismatch, holder.init(IndexFilter()));
}

TEST(MergedProviderIndexHolderTest, OrdinalReadsReuseFilterAndOneProvider) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(MakeStreamer({}, lifetime)));
  sources.emplace_back(
      MakeSource(MakeStreamer({{7, 10.0f}, {19, 11.0f}}, lifetime)));
  sources.emplace_back(MakeSource(MakeStreamer({{0, 12.0f}}, lifetime)));
  sources.emplace_back(
      MakeSource(MakeStreamer({{8, 20.0f}, {99, 21.0f}}, lifetime)));
  size_t filter_calls = 0;
  IndexFilter filter;
  filter.set([&](uint64_t key) {
    ++filter_calls;
    return key == 19 || key == 2;  // Drop a document and an entire source.
  });
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources));
  ASSERT_EQ(0, holder.init(filter));
  ASSERT_EQ(3u, holder.count());
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  ASSERT_NE(nullptr, reader);
  EXPECT_EQ(0u, lifetime->live_count);
  const auto expected = ReadAll(&holder);
  for (size_t ordinal : {2u, 0u, 1u, 0u, 2u}) {
    uint64_t key = 99;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(ordinal, &key, &data));
    EXPECT_EQ(expected[ordinal].first, key);
    EXPECT_FLOAT_EQ(expected[ordinal].second,
                    static_cast<const float *>(data)[0]);
    EXPECT_EQ(1u, lifetime->live_count);
  }
  uint64_t key = 0;
  const void *data = nullptr;
  EXPECT_EQ(IndexError_OutOfRange, reader->read(3, &key, &data));
  EXPECT_EQ(IndexError_InvalidArgument, reader->read(0, nullptr, &data));
  reader->reset();
  EXPECT_EQ(0u, lifetime->live_count);
  ASSERT_EQ(0, reader->read(0, &key, &data));
  reader.reset();
  EXPECT_EQ(0u, lifetime->live_count);
  EXPECT_EQ(1u, lifetime->peak_live_count);
  EXPECT_EQ(5u, filter_calls);
  EXPECT_EQ(0, holder.status());
}

TEST(MergedProviderIndexHolderTest, OrdinalReadsReleaseBlocksBeforeNextRead) {
  for (auto reply : {BlockReply::kOwned, BlockReply::kBorrowed}) {
    SCOPED_TRACE(static_cast<int>(reply));
    auto stats = std::make_shared<BlockReadStats>();
    stats->reply = reply;
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(
             MakeBlockStreamer({{7, 10.0F}, {9, 11.0F}}, stats, lifetime)),
         MakeSource(MakeBlockStreamer({{19, 12.0F}}, stats, lifetime))});
    ASSERT_EQ(0, holder.init(IndexFilter()));
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    for (size_t ordinal : {0u, 0u, 1u, 2u, 0u}) {
      uint64_t key = 99;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(ordinal, &key, &data));
      EXPECT_EQ(ordinal, key);
      ASSERT_NE(nullptr, data);
      EXPECT_FLOAT_EQ(10.0F + ordinal, static_cast<const float *>(data)[0]);
      EXPECT_EQ(1u, lifetime->live_count);
    }
    EXPECT_EQ(5u, stats->block_reads);
    EXPECT_EQ(0u, stats->pointer_reads);
    EXPECT_EQ(2u, stats->released_providers);
    reader->reset();
    EXPECT_EQ(3u, stats->released_providers);
    EXPECT_EQ(0u, lifetime->live_count);
    uint64_t key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(0, &key, &data));
    reader.reset();
    EXPECT_EQ(4u, stats->released_providers);
    EXPECT_EQ(0u, lifetime->live_count);
    EXPECT_EQ(1u, lifetime->peak_live_count);
  }
}

TEST(MergedProviderIndexHolderTest, OrdinalReadsDoNotAccumulatePagePins) {
  struct RestorePoolBudget {
    ~RestorePoolBudget() {
      EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(capacity));
    }
    const size_t capacity{ailego::PoolPayloadBudget::get_instance().capacity()};
  } restore_budget;
  struct BackingFile {
    ~BackingFile() {
      ailego::File::Delete(path);
    }
    const std::string path{"merged_provider_ordinal_read_test.bin"};
  } backing;
  constexpr size_t kPageCount = 2;
  // The reader's ordinal map shares the pool with the cached pages. Give
  // both room so eviction cannot hide a pin that survived the next read.
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  {
    ailego::File file;
    ASSERT_TRUE(
        file.create(backing.path, kPageCount * ailego::kVectorPageSize));
    for (size_t page = 0; page < kPageCount; ++page) {
      const float vector[]{10.0F + page, 10.5F + page};
      ASSERT_EQ(sizeof(vector), file.write(page * ailego::kVectorPageSize,
                                           vector, sizeof(vector)));
    }
  }
  auto pool = std::make_shared<ailego::VecBufferPool>(backing.path);
  ASSERT_EQ(0, pool->init());
  ASSERT_EQ(kPageCount * ailego::kVectorPageSize, pool->file_size());
  auto stats = std::make_shared<BlockReadStats>();
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(
          MakeBlockStreamer({{0, 10.0F}, {1, 11.0F}}, stats, lifetime, pool))});
  ASSERT_EQ(0, holder.init(IndexFilter()));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  uint64_t key = 99;
  const void *data = nullptr;
  for (size_t ordinal : {0u, 1u, 1u, 0u}) {
    SCOPED_TRACE(ordinal);
    ASSERT_EQ(0, reader->read(ordinal, &key, &data));
    EXPECT_EQ(ordinal, key);
    ASSERT_NE(nullptr, data);
    EXPECT_FLOAT_EQ(10.0F + ordinal, static_cast<const float *>(data)[0]);
    EXPECT_FALSE(pool->page_table_.is_released(ordinal));
    EXPECT_TRUE(pool->page_table_.is_released(1 - ordinal));
  }
  reader->reset();
  EXPECT_TRUE(pool->page_table_.is_released(0));
  EXPECT_TRUE(pool->page_table_.is_released(1));
  ASSERT_EQ(0, reader->read(1, &key, &data));
  reader.reset();
  EXPECT_TRUE(pool->page_table_.is_released(1));
  EXPECT_FALSE(pool->has_evicted());
  EXPECT_EQ(0u, stats->pointer_reads);
  EXPECT_EQ(0u, lifetime->live_count);
}

TEST(MergedProviderIndexHolderTest, OrdinalReadErrorsDoNotKeepPreviousBlock) {
  for (const auto &failure :
       {std::make_pair(BlockReply::kError, IndexError_ReadData),
        std::make_pair(BlockReply::kNull, IndexError_Runtime),
        std::make_pair(BlockReply::kShort, IndexError_Mismatch)}) {
    SCOPED_TRACE(static_cast<int>(failure.first));
    auto stats = std::make_shared<BlockReadStats>();
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(MakeBlockStreamer({{7, 10.0F}}, stats, lifetime))});
    ASSERT_EQ(0, holder.init(IndexFilter()));
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    uint64_t key = 99;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(0, &key, &data));
    ASSERT_NE(nullptr, data);
    stats->reply = failure.first;
    key = 99;
    EXPECT_EQ(failure.second, reader->read(0, &key, &data));
    EXPECT_EQ(nullptr, data);
    EXPECT_EQ(99u, key);
    EXPECT_EQ(failure.second, holder.status());
    ASSERT_NE(nullptr, stats->block);
    EXPECT_EQ(nullptr, stats->block->data());
    EXPECT_EQ(failure.second, reader->read(0, &key, &data));
    EXPECT_EQ(2u, stats->block_reads);
    EXPECT_EQ(0u, stats->pointer_reads);
    reader.reset();
    EXPECT_EQ(1u, stats->released_providers);
  }
}

TEST(MergedProviderIndexHolderTest, OrdinalReaderFallsBackOnlyWhenUnsupported) {
  auto stats = std::make_shared<BlockReadStats>();
  stats->reply = BlockReply::kUnsupported;
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeBlockStreamer(
          {{7, 10.0F}}, stats, std::make_shared<ProviderLifetimeStats>()))});
  ASSERT_EQ(0, holder.init(IndexFilter()));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  uint64_t key = 99;
  const void *data = nullptr;
  ASSERT_EQ(0, reader->read(0, &key, &data));
  EXPECT_EQ(0u, key);
  ASSERT_NE(nullptr, data);
  EXPECT_FLOAT_EQ(10.0F, static_cast<const float *>(data)[0]);
  EXPECT_EQ(1u, stats->block_reads);
  EXPECT_EQ(1u, stats->pointer_reads);
  EXPECT_EQ(0, holder.status());
  ASSERT_NE(nullptr, stats->block);
  EXPECT_EQ(nullptr, stats->block->data());
  reader.reset();
  EXPECT_EQ(1u, stats->released_providers);
}

TEST(MergedProviderIndexHolderTest, InvalidOrdinalReadsReleaseActiveBlock) {
  auto stats = std::make_shared<BlockReadStats>();
  std::atomic<bool> stop{false};
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeBlockStreamer(
          {{7, 10.0F}}, stats, std::make_shared<ProviderLifetimeStats>()))});
  ASSERT_EQ(0, holder.init(IndexFilter(), &stop));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  uint64_t key = 99;
  const void *data = nullptr;
  for (int failure = 0; failure < 4; ++failure) {
    ASSERT_EQ(0, reader->read(0, &key, &data));
    ASSERT_NE(nullptr, data);
    if (failure == 0) {
      EXPECT_EQ(IndexError_OutOfRange, reader->read(1, &key, &data));
    } else if (failure == 1) {
      EXPECT_EQ(IndexError_InvalidArgument, reader->read(0, nullptr, &data));
    } else if (failure == 2) {
      EXPECT_EQ(IndexError_InvalidArgument, reader->read(0, &key, nullptr));
    } else {
      stop = true;
      EXPECT_EQ(IndexError_Canceled, reader->read(0, &key, &data));
    }
    if (failure != 2) {
      EXPECT_EQ(nullptr, data);
    }
    ASSERT_NE(nullptr, stats->block);
    EXPECT_EQ(nullptr, stats->block->data());
  }
  EXPECT_EQ(4u, stats->block_reads);
  EXPECT_EQ(0u, stats->pointer_reads);
  EXPECT_EQ(IndexError_Canceled, holder.status());
}

TEST(MergedProviderIndexHolderTest, OrdinalReadsRejectChangedOrMissingSource) {
  // Changes while planning the key map or when reopening for dump must fail;
  // they must not silently read a different document or emit partial success.
  for (const size_t change_at : {1u, 2u}) {
    for (const int failure : {0, 1, 2, 3}) {
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto owner = std::make_shared<TestStreamer>(
          [change_at, failure](size_t created) -> IndexProvider::Pointer {
            if (created < change_at) {
              return MakeProvider({{7, 10.0f}});
            }
            if (failure == 0) return nullptr;
            if (failure == 1) return MakeProvider({});
            if (failure == 2) return MakeProvider({{7, 10.0f}}, kDimension + 1);
            return MakeProvider({{8, 10.0f}});  // Same count, old key missing.
          },
          lifetime);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)});
      ASSERT_EQ(0, holder.init(IndexFilter()));
      OrdinalAccessHolder::Reader::Pointer reader;
      const int ret = holder.create_ordinal_reader(&reader);
      if (change_at == 1 && failure != 3) {
        EXPECT_NE(0, ret);
        EXPECT_EQ(nullptr, reader);
      } else {
        ASSERT_EQ(0, ret);
        uint64_t key = 0;
        const void *data = nullptr;
        const int read_ret = reader->read(0, &key, &data);
        // A changed key before mapping belongs to the new consistent pass;
        // losing a mapped key after mapping is an error.
        if (change_at == 1 && failure == 3) {
          EXPECT_EQ(0, read_ret);
        } else {
          EXPECT_NE(0, read_ret);
          EXPECT_EQ(nullptr, data);
          EXPECT_EQ(read_ret, holder.status());
        }
      }
      reader.reset();
      EXPECT_EQ(0u, lifetime->live_count);
      EXPECT_EQ(1u, lifetime->peak_live_count);
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     OrdinalReaderHonorsCancellationAndEmptyInput) {
  std::atomic<bool> stop{false};
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeStreamer({{0, 10.0f}}))});
  ASSERT_EQ(0, holder.init(IndexFilter(), &stop));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  stop = true;
  uint64_t key = 0;
  const void *data = nullptr;
  EXPECT_EQ(IndexError_Canceled, reader->read(0, &key, &data));
  EXPECT_EQ(IndexError_Canceled, holder.status());

  MergedProviderIndexHolder empty(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {});
  EXPECT_EQ(IndexError_InvalidArgument, empty.create_ordinal_reader(&reader));
  ASSERT_EQ(0, empty.init(IndexFilter()));
  ASSERT_EQ(0, empty.create_ordinal_reader(&reader));
  EXPECT_EQ(IndexError_OutOfRange, reader->read(0, &key, &data));
}

TEST(MergedProviderIndexHolderTest,
     OrdinalReaderDeclinesReformationBeforeAnyPass) {
  class CopyReformer : public IndexReformer {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    int load(IndexStorage::Pointer) override {
      return 0;
    }
    int unload() override {
      return 0;
    }
    int revert(const void *in, const IndexQueryMeta &meta,
               std::string *out) const override {
      ++reads;
      out->assign(static_cast<const char *>(in), meta.element_size());
      return 0;
    }
    mutable size_t reads{0};
  };
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto reformer = std::make_shared<CopyReformer>();
  auto source = MakeSource(MakeStreamer({{0, 10.0f}}, lifetime));
  source.need_revert = true;
  source.reformer = reformer;
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {source});
  ASSERT_EQ(0, holder.init(IndexFilter()));
  OrdinalAccessHolder::Reader::Pointer reader;
  EXPECT_EQ(IndexError_NotImplemented, holder.create_ordinal_reader(&reader));
  EXPECT_EQ(nullptr, reader);
  EXPECT_EQ(1u, lifetime->created_count);
  EXPECT_EQ(1u, reformer->reads);
  EXPECT_EQ(0, holder.status());
  EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{{0, 10.0f}}),
            ReadAll(&holder));
}

TEST(MergedProviderIndexHolderTest, StopsDuringFilterPlanning) {
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(MakeStreamer({{0, 10.0f}})));

  std::atomic<bool> stop{true};
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources));
  EXPECT_EQ(IndexError_Canceled, holder.init(IndexFilter(), &stop));
}

TEST(MergedProviderIndexHolderTest, RetainsOwnerForLazyProviderCreation) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  std::weak_ptr<IndexStreamer> weak_owner;

  {
    auto owner = MakeStreamer({{0, 10.0f}}, lifetime);
    weak_owner = owner;
    std::vector<MergedProviderIndexHolder::Source> sources;
    sources.emplace_back(MakeSource(owner));

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        std::move(sources));
    owner.reset();

    EXPECT_FALSE(weak_owner.expired());
    ASSERT_EQ(0, holder.init(IndexFilter()));
    EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{{0, 10.0f}}),
              ReadAll(&holder));
    EXPECT_EQ(0u, lifetime->live_count);
  }

  EXPECT_TRUE(weak_owner.expired());
}

TEST(MergedProviderIndexHolderTest, RejectsProviderCountChangeBetweenPasses) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner = std::make_shared<TestStreamer>(
      [](size_t create_count) {
        return create_count == 0 ? MakeProvider({{0, 10.0f}, {1, 11.0f}})
                                 : MakeProvider({{0, 10.0f}});
      },
      lifetime);
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(owner));

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources));
  ASSERT_EQ(0, holder.init(IndexFilter()));

  auto iter = holder.create_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_Mismatch, holder.status());
  EXPECT_EQ(0u, lifetime->live_count);
}

TEST(MergedProviderIndexHolderTest, RejectsProviderMetaChangeBetweenPasses) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner = std::make_shared<TestStreamer>(
      [](size_t create_count) {
        return create_count == 0 ? MakeProvider({{0, 10.0f}})
                                 : MakeProvider({{0, 10.0f}}, kDimension + 1);
      },
      lifetime);
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(owner));

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources));
  ASSERT_EQ(0, holder.init(IndexFilter()));

  auto iter = holder.create_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_Mismatch, holder.status());
  EXPECT_EQ(0u, lifetime->live_count);
}


struct RestoreSpoolTestBudget {
  ~RestoreSpoolTestBudget() {
    EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(capacity));
  }
  const size_t capacity{ailego::PoolPayloadBudget::get_instance().capacity()};
};

TEST(MergedProviderIndexHolderTest, UnpublishedScratchPoolSkipsCloseLogging) {
  class CloseLogCounter final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (std::string_view(format).find("VecBufferPool stats:") == 0) {
        ++calls;
        throw std::bad_alloc();
      }
    }
    std::atomic<size_t> calls{0};
  };

  RestoreSpoolTestBudget restore_budget;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 10));
  auto observer = std::make_shared<CloseLogCounter>();
  auto previous = ailego::LoggerBroker::Register(observer);
  int level = ailego::Logger::LEVEL_DEBUG;
  while (level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(level))
    ++level;
  AILEGO_DEFER([&] {
    ailego::LoggerBroker::SetLevel(level);
    ailego::LoggerBroker::Register(std::move(previous));
  });
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);

  std::string prefix;
  ASSERT_EQ(0, TemporaryBufferStorage::DefaultPrefix("scratch-open", &prefix));
  TemporaryBufferStorage::Pointer scratch;
  EXPECT_EQ(IndexError_NoMemory,
            TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  EXPECT_FALSE(scratch);
  EXPECT_EQ(0u, observer->calls.load());

  ASSERT_EQ(0, pool.init(64UL << 20));
  ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  scratch.reset();
  EXPECT_EQ(0u, observer->calls.load());

  const std::string source_path = "scratch-dump-source.index";
  const std::string failed_path = "scratch-dump-failed.index";
  const std::string sealed_path = "scratch-dump-sealed.index";
  const std::array paths{source_path, failed_path, sealed_path};
  for (const auto &file : paths) std::filesystem::remove(file);
  AILEGO_DEFER([&] {
    for (const auto &file : paths) std::filesystem::remove(file);
  });
  auto source = IndexFactory::CreateStorage("MMapFileStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, source);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, source->init({}));
  ASSERT_EQ(0, source->open(source_path, true));
  constexpr size_t dimension = 16;
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(source));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  const std::array<float, dimension> row{};
  for (uint64_t id = 0; id < 24; ++id)
    ASSERT_EQ(0, streamer->add_impl(id, row.data(), qmeta, context));
  {
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(failed_path));
    ailego::MemoryReservation pressure;
    constexpr size_t available = 128UL << 10;
    ASSERT_GT(pool.available(), available);
    pressure.add(pool.available() - available);
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(dumper));
  }
  {
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(sealed_path));
    ASSERT_EQ(0, streamer->dump(dumper));
    ASSERT_EQ(0, dumper->close());
  }
  EXPECT_EQ(0u, observer->calls.load());

  const std::string path = "persistent-after-scratch.index";
  std::filesystem::remove(path);
  AILEGO_DEFER([&] { std::filesystem::remove(path); });
  const uint32_t expected = 42;
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, storage->append("data", sizeof(expected)));
  ASSERT_EQ(sizeof(expected),
            storage->get("data")->write(0, &expected, sizeof(expected)));
  EXPECT_EQ(0, storage->close());
  EXPECT_EQ(1u, observer->calls.load());

  auto reader = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->init({}));
  ASSERT_EQ(0, reader->open(path, false));
  uint32_t read_back = 0;
  ASSERT_EQ(sizeof(read_back),
            reader->get("data")->fetch(0, &read_back, sizeof(read_back)));
  EXPECT_EQ(expected, read_back);
}

TEST(MergedProviderIndexHolderTest,
     SpoolUsesConfiguredScratchAndRemovesOwnedFiles) {
  namespace fs = std::filesystem;
  RestoreSpoolTestBudget restore_budget;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
  std::string original_directory;
  ASSERT_TRUE(ailego::FileHelper::GetTemporaryDirectory(&original_directory));
  const auto root =
      fs::current_path() /
      ("spool-scratch-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(fs::create_directory(root));
  AILEGO_DEFER([&] {
    EXPECT_TRUE(ailego::FileHelper::SetTemporaryDirectory(original_directory));
    std::error_code error;
    EXPECT_TRUE(fs::remove(root, error));
    EXPECT_FALSE(error);
  });
  const auto configured = ailego::FileHelper::PathToUtf8(fs::canonical(root));
  ASSERT_TRUE(ailego::FileHelper::SetTemporaryDirectory(configured));
  EXPECT_FALSE(
      ailego::FileHelper::SetTemporaryDirectory(configured + "/missing"));
  EXPECT_FALSE(ailego::FileHelper::SetTemporaryDirectory(
      configured + std::string("\0bad", 4)));
  EXPECT_FALSE(ailego::FileHelper::GetTemporaryDirectory(nullptr));
  std::string actual;
  ASSERT_TRUE(ailego::FileHelper::GetTemporaryDirectory(&actual));
  EXPECT_EQ(configured, actual);

  std::string prefix;
  ASSERT_EQ(0, TemporaryBufferStorage::DefaultPrefix("merge", &prefix));
  EXPECT_EQ(fs::canonical(root),
            ailego::FileHelper::PathFromUtf8(prefix).parent_path());
  TemporaryBufferStorage::Pointer scratch;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 10));
  EXPECT_EQ(IndexError_NoMemory,
            TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  EXPECT_FALSE(scratch);
  EXPECT_TRUE(fs::is_empty(root));
  ASSERT_EQ(0, pool.init(64UL << 20));
  ASSERT_EQ(0, TemporaryBufferStorage::Create(prefix, 4096, &scratch));
  const auto file = ailego::FileHelper::PathFromUtf8(scratch->path());
  EXPECT_TRUE(fs::exists(file));

#if !defined(_WIN32)
  EXPECT_EQ(fs::perms::owner_all, fs::status(file.parent_path()).permissions());
#endif
  const uint32_t expected = 42;
  ASSERT_EQ(0, scratch->write(4092, &expected, sizeof(expected)));
  uint32_t observed = 0;
  ASSERT_EQ(0, scratch->read(4092, &observed, sizeof(observed)));
  EXPECT_EQ(expected, observed);
  EXPECT_EQ(IndexError_InvalidArgument,
            scratch->read(4093, &observed, sizeof(observed)));
  // Keep a second name for the private inode so the test can inspect it
  // after all handles have closed and scratch has removed its own path.
  const auto alias = root / "discarded-data";
  std::error_code link_error;
  fs::create_hard_link(file, alias, link_error);
  const auto data_offset = scratch->storage()->get("data")->data_offset();
  scratch.reset();
  if (!link_error) {
    AILEGO_DEFER([&] { EXPECT_TRUE(fs::remove(alias)); });
    ailego::File raw;
    ASSERT_TRUE(raw.open(ailego::FileHelper::PathToUtf8(alias), true));
    uint32_t disk_value = expected;
    ASSERT_EQ(sizeof(disk_value),
              raw.read(data_offset + 4092, &disk_value, sizeof(disk_value)));
    EXPECT_EQ(0u, disk_value);
  }
  EXPECT_FALSE(fs::exists(file));
  EXPECT_FALSE(fs::exists(file.parent_path()));
  EXPECT_TRUE(fs::is_empty(root));

  ASSERT_TRUE(ailego::FileHelper::SetTemporaryDirectory({}));
  ASSERT_TRUE(ailego::FileHelper::GetTemporaryDirectory(&actual));
  EXPECT_EQ(fs::temp_directory_path(),
            ailego::FileHelper::PathFromUtf8(actual));
}

// Generate a transient row without keeping a full source payload in memory.
class GeneratedSpoolProvider final : public IndexProvider {
 public:
  static constexpr size_t kRows = 8192;
  static constexpr size_t kColumns = 256;
  static constexpr size_t kPayload = kRows * kColumns * sizeof(float);
  explicit GeneratedSpoolProvider(std::shared_ptr<size_t> reads)
      : reads_(std::move(reads)) {}
  class Iterator final : public IndexHolder::Iterator {
   public:
    explicit Iterator(std::shared_ptr<size_t> reads)
        : reads_(std::move(reads)) {}
    const void *data() const override {
      ++*reads_;
      for (size_t i = 0; i < kColumns; ++i)
        row_[i] = static_cast<float>(ordinal_ * 3 + 7 + i);
      return row_;
    }
    bool is_valid() const override {
      return ordinal_ < kRows;
    }
    uint64_t key() const override {
      return ordinal_ * 3 + 7;
    }
    void next() override {
      ++ordinal_;
    }

   private:
    std::shared_ptr<size_t> reads_;
    size_t ordinal_{0};
    mutable float row_[kColumns]{};
  };
  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<Iterator>(reads_);
  }
  size_t count() const override {
    return kRows;
  }
  size_t dimension() const override {
    return kColumns;
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DataType::DT_FP32;
  }
  size_t element_size() const override {
    return kColumns * sizeof(float);
  }
  const void *get_vector(uint64_t) const override {
    ADD_FAILURE() << "Spooled readers must not return to the source by key";
    return nullptr;
  }
  const std::string &owner_class() const override {
    static const std::string name{"GeneratedSpoolProvider"};
    return name;
  }

 private:
  std::shared_ptr<size_t> reads_;
};

size_t GeneratedSpoolBudget() {
  const size_t page = ailego::PoolPayloadBudget::page_buffer_size();
  const size_t data_pages =
      (GeneratedSpoolProvider::kPayload + page - 1) / page;
  // A writable spool keeps backend staging and directory metadata. The
  // bounded key map and active payload pages also need space.
  const size_t metadata =
      ailego::PoolPayloadBudget::storage_metadata_bytes(data_pages + 8);
  const size_t key_bytes = GeneratedSpoolProvider::kRows * sizeof(uint64_t);
  return std::max<size_t>(2UL << 20, metadata + key_bytes + 8 * page);
}

TEST(MergedProviderIndexHolderTest, PageableSpoolReadsSourceOnceAcrossPasses) {
  RestoreSpoolTestBudget restore;
  const size_t budget = GeneratedSpoolBudget();
  ASSERT_LT(budget, GeneratedSpoolProvider::kPayload);
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(budget));
  auto reads = std::make_shared<size_t>(0);
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto streamer = std::make_shared<TestStreamer>(
      [reads](size_t) {
        return std::make_shared<GeneratedSpoolProvider>(reads);
      },
      lifetime, GeneratedSpoolProvider::kColumns);
  auto source = MakeSource(streamer);
  source.provider_meta = IndexQueryMeta(IndexMeta::DataType::DT_FP32,
                                        GeneratedSpoolProvider::kColumns);
  MergedProviderIndexHolder holder(source.provider_meta, {source}, {}, true);
  ASSERT_EQ(0, holder.init({}));
  const size_t planned_reads = *reads;
  // The 8 MiB payload exceeds the page/workspace budget. The source
  // generator owns just one transient row; the snapshot must be pageable.
  for (size_t pass = 0; pass < 3; ++pass) {
    auto iter = holder.create_iterator();
    ASSERT_NE(nullptr, iter) << IndexError::What(holder.status());
    size_t ordinal = 0;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      EXPECT_EQ(ordinal, iter->key());
      const auto *row = static_cast<const float *>(iter->data());
      ASSERT_NE(nullptr, row);
      EXPECT_FLOAT_EQ(float(ordinal * 3 + 7), row[0]);
      EXPECT_FLOAT_EQ(float(ordinal * 3 + 7 + 255), row[255]);
    }
    ASSERT_EQ(0, iter->status());
    EXPECT_EQ(GeneratedSpoolProvider::kRows, ordinal);
    EXPECT_EQ(planned_reads + GeneratedSpoolProvider::kRows, *reads);
    EXPECT_EQ(0u, lifetime->live_count);
  }
  OrdinalAccessHolder::Reader::Pointer reader, second;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  ASSERT_EQ(0, holder.create_ordinal_reader(&second));
  uint64_t key = 99;
  const void *first = nullptr, *other = nullptr;
  ASSERT_EQ(0, reader->read(7000, &key, &first));
  EXPECT_EQ(7000u, key);
  ASSERT_EQ(0, second->read(2, &key, &other));
  EXPECT_FLOAT_EQ(21007.0F, static_cast<const float *>(first)[0]);
  EXPECT_FLOAT_EQ(13.0F, static_cast<const float *>(other)[0]);
  EXPECT_EQ(planned_reads + GeneratedSpoolProvider::kRows, *reads);
  std::vector<std::future<bool>> workers;
  for (size_t worker = 0; worker < 4; ++worker) {
    workers.emplace_back(std::async(std::launch::async, [&, worker] {
      OrdinalAccessHolder::Reader::Pointer local;
      if (holder.create_ordinal_reader(&local) != 0) return false;
      for (size_t i = 0; i < 128; ++i) {
        const size_t ordinal = (i * 61 + worker) % holder.count();
        uint64_t local_key = 0;
        const void *data = nullptr;
        if (local->read(ordinal, &local_key, &data) != 0 ||
            local_key != ordinal || !data ||
            static_cast<const float *>(data)[0] !=
                static_cast<float>(ordinal * 3 + 7))
          return false;
      }
      return true;
    }));
  }
  for (auto &worker : workers) EXPECT_TRUE(worker.get());
  EXPECT_EQ(planned_reads + GeneratedSpoolProvider::kRows, *reads);
  reader->reset();
  ASSERT_EQ(0, reader->read(0, &key, &first));
  EXPECT_FLOAT_EQ(7.0F, static_cast<const float *>(first)[0]);
  EXPECT_EQ(IndexError_OutOfRange,
            reader->read(GeneratedSpoolProvider::kRows, &key, &first));
  EXPECT_EQ(nullptr, first);
  EXPECT_LE(ailego::MemoryLimitPool::get_instance().used(),
            ailego::MemoryLimitPool::get_instance().capacity());
}

TEST(MergedProviderIndexHolderTest,
     PageableSpoolKeepsFilterAndDenseOrdinalKeys) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  size_t filter_calls = 0;
  IndexFilter filter;
  filter.set([&](uint64_t key) {
    ++filter_calls;
    return key == 19 || key == 2;
  });
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeStreamer({{7, 10.0F}, {19, 11.0F}})),
       MakeSource(MakeStreamer({{0, 12.0F}})),
       MakeSource(MakeStreamer({{8, 20.0F}, {99, 21.0F}}))},
      {}, true);
  ASSERT_EQ(0, holder.init(filter));
  const std::vector<std::pair<uint64_t, float>> expected{
      {0, 10.0F}, {1, 20.0F}, {2, 21.0F}};
  EXPECT_EQ(expected, ReadAll(&holder));
  EXPECT_EQ(expected, ReadAll(&holder));
  EXPECT_EQ(5u, filter_calls);
}

TEST(MergedProviderIndexHolderTest, PageableSpoolRejectsSourceReadFailures) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  for (auto operation :
       {IteratorFailureOperation::kValidity, IteratorFailureOperation::kKey,
        IteratorFailureOperation::kData}) {
    for (size_t failed_ordinal : {0u, 2u}) {
      auto failure = std::make_shared<IteratorReadFailure>();
      failure->operation = operation;
      failure->ordinal = failed_ordinal;
      failure->enabled = false;
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(MakeFailingIteratorStreamer(failure, 3))}, {}, true);
      ASSERT_EQ(0, holder.init({}));
      failure->enabled = true;
      OrdinalAccessHolder::Reader::Pointer reader;
      EXPECT_EQ(IndexError_ReadData, holder.create_ordinal_reader(&reader));
      EXPECT_EQ(nullptr, reader);
      EXPECT_EQ(IndexError_ReadData, holder.status());
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     PageableSpoolHonorsCancellationAndEmptyInput) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  std::atomic<bool> stop{false};
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeStreamer({{9, 10.0F}}))}, {}, true);
  ASSERT_EQ(0, holder.init({}, &stop));
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  stop.store(true);
  uint64_t key = 0;
  const void *data = nullptr;
  EXPECT_EQ(IndexError_Canceled, reader->read(0, &key, &data));
  EXPECT_EQ(nullptr, data);
  EXPECT_EQ(IndexError_Canceled, holder.status());
  holder.set_stop_flag(nullptr);
  MergedProviderIndexHolder empty(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {}, {}, true);
  ASSERT_EQ(0, empty.init({}));
  auto iter = empty.create_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
}

TEST(MergedProviderIndexHolderTest,
     ConverterTrainingPropagatesSpoolCancellation) {
  class CancelOnRead final : public IndexHolder {
   public:
    CancelOnRead(IndexHolder::Pointer input, std::atomic<bool> &stop)
        : input_(std::move(input)), stop_(stop) {}
    size_t count() const override {
      return input_->count();
    }
    size_t dimension() const override {
      return input_->dimension();
    }
    size_t element_size() const override {
      return input_->element_size();
    }
    IndexMeta::DataType data_type() const override {
      return input_->data_type();
    }
    bool multipass() const override {
      return input_->multipass();
    }
    Iterator::Pointer create_iterator() override {
      class CancelingIterator final : public IndexHolder::Iterator {
       public:
        CancelingIterator(Iterator::Pointer input, std::atomic<bool> &stop)
            : input_(std::move(input)), stop_(stop) {}
        bool is_valid() const override {
          return input_->is_valid();
        }
        const void *data() const override {
          stop_.store(true);
          return input_->data();
        }
        uint64_t key() const override {
          return input_->key();
        }
        void next() override {
          input_->next();
        }
        int status() const override {
          return input_->status();
        }

       private:
        Iterator::Pointer input_;
        std::atomic<bool> &stop_;
      };
      auto iter = input_->create_iterator();
      if (!iter) return nullptr;
      return std::make_unique<CancelingIterator>(std::move(iter), stop_);
    }

   private:
    IndexHolder::Pointer input_;
    std::atomic<bool> &stop_;
  };

  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
  constexpr size_t dimension = 128;
  // Exceed the inline spool threshold so the training iterator uses the file.
  std::vector<std::pair<uint64_t, float>> docs;
  for (uint64_t id = 0; id < 129; ++id) {
    docs.emplace_back(id, static_cast<float>(id));
  }
  auto source = MakeSource(std::make_shared<TestStreamer>(
      [&](size_t) { return MakeProvider(docs, dimension); },
      std::make_shared<ProviderLifetimeStats>(), dimension));
  source.provider_meta = IndexQueryMeta(IndexMeta::DT_FP32, dimension);
  for (const std::string name :
       {"MipsConverter", "UniformUint7Converter", "UniformUint8Converter"}) {
    SCOPED_TRACE(name);
    auto converter = IndexFactory::CreateConverter(name);
    ASSERT_NE(nullptr, converter);
    IndexMeta meta(IndexMeta::DT_FP32, dimension);
    meta.set_metric(
        name == "MipsConverter" ? "InnerProduct" : "SquaredEuclidean", 0,
        ailego::Params{});
    ASSERT_EQ(0, converter->init(meta, {}));

    std::atomic<bool> stop{false};
    auto make_input = [&] {
      auto input = std::make_shared<MergedProviderIndexHolder>(
          source.provider_meta,
          std::vector<MergedProviderIndexHolder::Source>{source},
          ailego::MemoryReservation{}, true);
      EXPECT_EQ(0, input->init({}, &stop));
      return input;
    };
    auto canceled = make_input();
    EXPECT_EQ(IndexError_Canceled,
              converter->train(std::make_shared<CancelOnRead>(canceled, stop)));
    EXPECT_EQ(IndexError_Canceled, canceled->status());
    stop.store(false);
    auto retry = make_input();
    ASSERT_EQ(0, converter->train(retry));
    EXPECT_EQ(docs.size(), converter->stats().trained_count());
    EXPECT_EQ(0, retry->status());
  }
}

TEST(MergedProviderIndexHolderTest,
     PageableSpoolDecodesAndRejectsDecodeFailure) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  for (bool fail : {false, true}) {
    auto source = MakeSource(MakeStreamer({{0, 0.0F}, {1, 1.0F}}));
    auto reformer = std::make_shared<ReadFailureReformer>();
    source.reformer = reformer;
    source.need_revert = true;
    MergedProviderIndexHolder holder(source.provider_meta, {source}, {}, true);
    ASSERT_EQ(0, holder.init({}));
    reformer->fail = fail;
    reformer->failed_value = 1.0F;
    OrdinalAccessHolder::Reader::Pointer reader;
    if (fail) {
      EXPECT_EQ(IndexError_ReadData, holder.create_ordinal_reader(&reader));
      EXPECT_EQ(nullptr, reader);
      EXPECT_EQ(IndexError_ReadData, holder.status());
    } else {
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      const void *data = nullptr;
      uint64_t key = 99;
      ASSERT_EQ(0, reader->read(1, &key, &data));
      EXPECT_EQ(1u, key);
      EXPECT_FLOAT_EQ(1.0F, static_cast<const float *>(data)[0]);
      EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{{0, 0.0F}, {1, 1.0F}}),
                ReadAll(&holder));
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     PageableSpoolDoesNotFallbackWhenBudgetFull) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeStreamer({{0, 0.0F}, {1, 1.0F}}))}, {}, true);
  ASSERT_EQ(0, holder.init({}));
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t filler = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_workspace(filler));
  AILEGO_DEFER([&]() { pool.release_external(filler); });
  OrdinalAccessHolder::Reader::Pointer reader;
  EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&reader));
  EXPECT_EQ(nullptr, reader);
  EXPECT_EQ(IndexError_NoMemory, holder.status());
}

TEST(MergedProviderIndexHolderTest, BudgetedReducerSelectsSpoolForRebuilds) {
  RestoreSpoolTestBudget restore;
  const size_t budget = GeneratedSpoolBudget();
  ASSERT_LT(budget, GeneratedSpoolProvider::kPayload);
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(budget));
  for (bool enable_spool : {false, true}) {
    for (const auto *name :
         {"IVFBuilder", "DiskAnnBuilder", "IvfRabitqBuilder"}) {
      auto reads = std::make_shared<size_t>(0);
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto source = std::make_shared<TestStreamer>(
          [reads](size_t) {
            return std::make_shared<GeneratedSpoolProvider>(reads);
          },
          lifetime, GeneratedSpoolProvider::kColumns);
      ailego::ThreadPool pool(1, false);
      auto builder = std::make_shared<RetainingTestBuilder>(name, &pool);
      MixedStreamerReducer reducer;
      ailego::Params params;
      params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
      params.set(PARAM_MIXED_STREAMER_REDUCER_SPOOL_VECTORS, enable_spool);
      ASSERT_EQ(0, reducer.init(params));
      reducer.set_thread_pool(&pool);
      ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                       builder, source, nullptr, nullptr,
                       IndexQueryMeta(IndexMeta::DataType::DT_FP32,
                                      GeneratedSpoolProvider::kColumns)));
      ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
      ASSERT_EQ(0, reducer.reduce({}));
      auto *merged =
          dynamic_cast<MergedProviderIndexHolder *>(builder->holder.get());
      ASSERT_NE(nullptr, merged);
      const auto first = ReadAll(merged);
      ASSERT_EQ(GeneratedSpoolProvider::kRows, first.size());
      const size_t first_pass_reads = *reads;
      EXPECT_EQ(first, ReadAll(merged));
      EXPECT_EQ(
          first_pass_reads + (enable_spool ? 0 : GeneratedSpoolProvider::kRows),
          *reads);
      EXPECT_EQ(0u, lifetime->live_count);
    }
  }
}

class StableSpoolRowsProvider final : public IndexProvider,
                                      public StableVectorHolder {
 public:
  using Rows = std::array<std::array<float, kDimension>, 2>;
  StableSpoolRowsProvider()
      : rows_(std::make_shared<Rows>(
            Rows{{{{10.0F, 10.5F}}, {{11.0F, 11.5F}}}})) {}
  class RowIterator final : public IndexHolder::Iterator {
   public:
    explicit RowIterator(std::shared_ptr<Rows> rows) : rows_(std::move(rows)) {}
    const void *data() const override {
      return (*rows_)[ordinal_].data();
    }
    bool is_valid() const override {
      return ordinal_ < rows_->size();
    }
    uint64_t key() const override {
      return ordinal_;
    }
    void next() override {
      ++ordinal_;
    }

   private:
    std::shared_ptr<Rows> rows_;
    size_t ordinal_{0};
  };
  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<RowIterator>(rows_);
  }
  size_t count() const override {
    return rows_->size();
  }
  size_t dimension() const override {
    return kDimension;
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DT_FP32;
  }
  size_t element_size() const override {
    return kDimension * sizeof(float);
  }
  const void *get_vector(uint64_t key) const override {
    return key < rows_->size() ? (*rows_)[key].data() : nullptr;
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return IndexError_InvalidArgument;
    *lifetime = rows_;
    return 0;
  }
  const std::string &owner_class() const override {
    static const std::string name{"StableSpoolRowsProvider"};
    return name;
  }

 private:
  std::shared_ptr<Rows> rows_;
};

class StableSpoolRowsStreamer final : public IndexStreamer {
 public:
  int open(IndexStorage::Pointer) override {
    return 0;
  }
  int flush(uint64_t) override {
    return 0;
  }
  int close() override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  const Stats &stats() const override {
    return stats_;
  }
  const IndexMeta &meta() const override {
    return meta_;
  }
  IndexProvider::Pointer create_provider() const override {
    return provider_;
  }

 private:
  Stats stats_;
  IndexMeta meta_{IndexMeta::DT_FP32, kDimension};
  std::shared_ptr<StableSpoolRowsProvider> provider_{
      std::make_shared<StableSpoolRowsProvider>()};
};

TEST(MergedProviderIndexHolderTest,
     PageableSpoolPreservesStableSourcePointers) {
  RestoreSpoolTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  auto source = MakeSource(std::make_shared<StableSpoolRowsStreamer>());
  const std::vector<std::pair<uint64_t, float>> expected{{0, 10.0F},
                                                         {1, 11.0F}};
  {
    MergedProviderIndexHolder borrowed(source.provider_meta, {source});
    ASSERT_EQ(0, borrowed.init({}));
    std::shared_ptr<const void> lifetime;
    ASSERT_EQ(0, borrowed.retain_stable_data(&lifetime));
    ASSERT_NE(nullptr, lifetime);
    EXPECT_EQ(expected, ReadAll(&borrowed));
  }
  {
    MergedProviderIndexHolder spooled(source.provider_meta, {source}, {}, true);
    ASSERT_EQ(0, spooled.init({}));
    std::shared_ptr<const void> lifetime;
    ASSERT_EQ(0, spooled.retain_stable_data(&lifetime));
    EXPECT_NE(nullptr, lifetime);
    EXPECT_EQ(expected, ReadAll(&spooled));
  }
}


TEST(MergedProviderIndexHolderTest, MmapHnswToMipsIvfBuildUnderCopyBudget) {
  RestoreSpoolTestBudget restore;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 20));
  constexpr size_t count = 93;
  constexpr size_t dimension = 128;
  constexpr size_t build_room = 30000;
  static_assert(build_room < count * dimension * sizeof(float));

  const std::string path = "mmap-hnsw-for-mips-ivf.index";
  std::filesystem::remove(path);
  AILEGO_DEFER([&] { std::filesystem::remove(path); });
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  IndexMeta source_meta(IndexMeta::DT_FP32, dimension);
  source_meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params hnsw_params;
  hnsw_params.set("proxima.hnsw.streamer.max_neighbor_count", 16U);
  hnsw_params.set("proxima.hnsw.streamer.upper_neighbor_count", 8U);
  hnsw_params.set("proxima.hnsw.streamer.scaling_factor", 5U);
  ASSERT_EQ(0, streamer->init(source_meta, hnsw_params));
  ASSERT_EQ(0, streamer->open(storage));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  std::array<std::array<float, dimension>, count> rows{};
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < dimension; ++j)
      rows[i][j] = static_cast<float>(((i + 1) * (j + 1)) % 173) * 0.01f;
    ASSERT_EQ(0, streamer->add_impl(i, rows[i].data(), qmeta, context));
  }
  ASSERT_EQ(0, streamer->flush(0));

  auto source = MakeSource(streamer);
  source.provider_meta = qmeta;
  auto input = std::make_shared<MergedProviderIndexHolder>(
      source.provider_meta,
      std::vector<MergedProviderIndexHolder::Source>{source},
      ailego::MemoryReservation{}, true);
  ASSERT_EQ(0, input->init({}));
  IndexMeta target_meta(IndexMeta::DT_FP32, dimension);
  target_meta.set_metric("InnerProduct", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params.set(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT, 20U);
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  auto builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(nullptr, builder);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  ASSERT_EQ(0, builder->init(target_meta, params));
  ASSERT_EQ(0, builder->train(threads, input));
  {
    ASSERT_GT(pool.available(), build_room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - build_room);
    ASSERT_EQ(0, builder->build(threads, input));
  }
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, input->retain_stable_data(&lifetime));
  ASSERT_NE(nullptr, lifetime);
  auto iter = input->create_iterator();
  ASSERT_NE(nullptr, iter);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(i, iter->key());
    ASSERT_NE(nullptr, iter->data());
    EXPECT_EQ(0, std::memcmp(rows[i].data(), iter->data(), sizeof(rows[i])));
    iter->next();
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
}

TEST(MergedProviderIndexHolderTest, TinySpoolUsesChargedBoundedInlineStorage) {
  RestoreSpoolTestBudget restore;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 10));
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeStreamer({{7, 10.0F}, {19, 11.0F}}))}, {}, true);
  ASSERT_EQ(0, holder.init({}));
  const size_t metadata = pool.metadata_used();
  const size_t external = pool.external_used();
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  // A few bytes of vectors must not allocate a writable file page table.
  // The bounded inline copy is still admitted and charged before allocation.
  EXPECT_EQ(metadata, pool.metadata_used());
  EXPECT_GE(pool.external_used(),
            external + holder.count() * holder.element_size());
  uint64_t key = 99;
  const void *data = nullptr;
  ASSERT_EQ(0, reader->read(1, &key, &data));
  EXPECT_EQ(1u, key);
  ASSERT_NE(nullptr, data);
  EXPECT_FLOAT_EQ(11.0F, static_cast<const float *>(data)[0]);
  EXPECT_LE(pool.used(), pool.capacity());
}

}  // namespace
}  // namespace core
}  // namespace zvec
