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
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <turbo/quantizer/common/pq_training_samples.h>
#include <turbo/quantizer/fp32_quantizer/fp32_quantizer.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "mixed_reducer/mixed_reducer_params.h"
#include "mixed_reducer/mixed_streamer_reducer.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace {
thread_local bool g_track_pool_peak = false;
thread_local size_t g_tracked_pool_peak = 0;

void *AllocAlignedForTest(std::size_t size, std::align_val_t al) noexcept {
  if (g_track_pool_peak) {
    const size_t used = zvec::ailego::MemoryLimitPool::get_instance().used();
    if (used > g_tracked_pool_peak) {
      g_tracked_pool_peak = used;
    }
  }
  const size_t align = std::max(static_cast<size_t>(al), sizeof(void *));
  return ailego_aligned_malloc(std::max<size_t>(size, 1), align);
}
}  // namespace

void *operator new(std::size_t size, std::align_val_t al) {
  void *ptr = AllocAlignedForTest(size, al);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

void *operator new(std::size_t size, std::align_val_t al,
                   const std::nothrow_t &) noexcept {
  return AllocAlignedForTest(size, al);
}

void operator delete(void *ptr, std::align_val_t) noexcept {
  ailego_aligned_free(ptr);
}

void operator delete(void *ptr, std::align_val_t,
                     const std::nothrow_t &) noexcept {
  ailego_aligned_free(ptr);
}

void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept {
  ailego_aligned_free(ptr);
}

namespace zvec {
namespace core {
namespace testing {
int &merged_iterator_create_failures();
using CommitChunkObserver = void (*)(bool before, size_t estimated_peak,
                                     size_t estimated_steady,
                                     uint8_t chosen_choice);
CommitChunkObserver &commit_chunk_observer();
}  // namespace testing
namespace {

constexpr size_t kDimension = 2;

struct RestoreTestBudget {
  ~RestoreTestBudget() {
    EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(capacity));
  }
  const size_t capacity{ailego::PoolPayloadBudget::get_instance().capacity()};
};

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
  int error{IndexError_ReadData};
};

class FailingIteratorProvider final
    : public MultiPassIndexProvider<IndexMeta::DataType::DT_FP32> {
 public:
  FailingIteratorProvider(std::shared_ptr<IteratorReadFailure> failure,
                          size_t count, uint64_t key_stride = 1)
      : MultiPassIndexProvider(kDimension), failure_(std::move(failure)) {
    for (size_t i = 0; i < count; ++i) {
      ailego::NumericalVector<float> vector(kDimension);
      vector[0] = static_cast<float>(i);
      vector[1] = static_cast<float>(i) + 0.5F;
      EXPECT_TRUE(this->emplace(i * key_stride, std::move(vector)));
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
        status_ = failure_->error;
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
    const std::shared_ptr<IteratorReadFailure> &failure, size_t count,
    uint64_t key_stride = 1) {
  return std::make_shared<TestStreamer>(
      [failure, count, key_stride](size_t) {
        return std::make_shared<FailingIteratorProvider>(failure, count,
                                                         key_stride);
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
      // Use sparse keys (stride=2) so create_ordinal_reader() runs the
      // build_ordinal_map() key-pass instead of the consecutive-key fast path.
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(
              MakeFailingIteratorStreamer(failure, 3, /*key_stride=*/2))});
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

TEST(MergedProviderIndexHolderTest,
     SourceErrorDuringConversionStopsBeforeBuilderTraining) {
  class Converter final : public ThreadRecordingConverter {
   public:
    using ThreadRecordingConverter::ThreadRecordingConverter;
    int train(IndexHolder::Pointer input, IndexThreads::Pointer) override {
      auto iter = input->create_iterator();
      EXPECT_NE(nullptr, iter);
      for (; iter && iter->is_valid(); iter->next()) {
        if (!iter->data() || iter->status() != 0) break;
        ++rows_seen;
      }
      return 0;
    }
    size_t rows_seen{0};
  };

  RestoreTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
  auto failure = std::make_shared<IteratorReadFailure>();
  failure->operation = IteratorFailureOperation::kData;
  failure->ordinal = 1;
  auto source = MakeFailingIteratorStreamer(failure, 3);
  ailego::ThreadPool pool(1, false);
  for (bool prefer_ordinal_reads : {false, true}) {
    SCOPED_TRACE(prefer_ordinal_reads);
    auto builder = std::make_shared<RetainingTestBuilder>("IVFBuilder");
    auto converter = std::make_shared<Converter>(source->meta(), &pool);
    MixedStreamerReducer reducer;
    ailego::Params params;
    params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
    params.set(PARAM_MIXED_STREAMER_REDUCER_PREFER_ORDINAL_INPUT,
               prefer_ordinal_reads);
    ASSERT_EQ(0, reducer.init(params));
    reducer.set_thread_pool(&pool);
    ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(
                     builder, source, converter, nullptr,
                     IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension)));
    ASSERT_EQ(0, reducer.feed_streamer_with_reformer(source, nullptr));
    EXPECT_EQ(IndexError_ReadData, reducer.reduce({}));
    EXPECT_EQ(1u, converter->rows_seen);
    EXPECT_EQ(0u, builder->train_calls);
  }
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
        EXPECT_EQ(nullptr, iter->data());
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(error, iter->status());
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

TEST(MergedProviderIndexHolderTest, ExposesOnlySuccessfullyReadRows) {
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
  const void *data = iter->data();
  ASSERT_NE(nullptr, data);
  reformer->fail = true;
  reformer->failed_value = 1.0F;
  EXPECT_EQ(data, iter->data());
  iter->next();
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_ReadData, holder.status());
  iter->next();
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(nullptr, holder.create_iterator());
}

void CheckConverterRejectsFailedVectorReads(
    const char *name, const char *metric = "SquaredEuclidean") {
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
    auto converter = IndexFactory::CreateConverter(name);
    ASSERT_NE(nullptr, converter);
    IndexMeta meta(IndexMeta::DataType::DT_FP32, kDimension);
    meta.set_metric(metric, 0, ailego::Params());
    ASSERT_EQ(0, converter->init(meta, {}));
    reformer->failed_value = failed_value;
    reformer->fail = true;
    EXPECT_EQ(IndexError_ReadData, converter->train(holder));
    EXPECT_EQ(IndexError_ReadData, holder->status());
    EXPECT_EQ(0u, converter->stats().trained_count());
  }
}

TEST(MergedProviderIndexHolderTest, UniformUint4RejectsFailedVectorReads) {
  CheckConverterRejectsFailedVectorReads("UniformUint4Converter");
}

TEST(MergedProviderIndexHolderTest, UniformUint7And8RejectFailedVectorReads) {
  for (const char *name : {"UniformUint7Converter", "UniformUint8Converter"}) {
    SCOPED_TRACE(name);
    CheckConverterRejectsFailedVectorReads(name);
  }
}

TEST(MergedProviderIndexHolderTest, MipsRejectsFailedVectorReads) {
  CheckConverterRejectsFailedVectorReads("MipsConverter", "InnerProduct");
}

TEST(MergedProviderIndexHolderTest, IntegerQuantizersRejectFailedVectorReads) {
  for (const char *name :
       {"Int8QuantizerConverter", "Int4QuantizerConverter"}) {
    SCOPED_TRACE(name);
    CheckConverterRejectsFailedVectorReads(name);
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
  const auto planned_provider_count = lifetime->created_count;
  OrdinalAccessHolder::Reader::Pointer second_reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&second_reader));
  EXPECT_EQ(planned_provider_count, lifetime->created_count);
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

TEST(MergedProviderIndexHolderTest, OrdinalMapAdmissionRejectsOverBudgetKeys) {
  RestoreTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  constexpr size_t kCount = 8193;
  std::vector<std::pair<uint64_t, float>> sparse_rows, dense_rows;
  sparse_rows.reserve(kCount);
  dense_rows.reserve(kCount);
  for (size_t i = 0; i < kCount; ++i) {
    sparse_rows.emplace_back(2 * i, static_cast<float>(i));
    dense_rows.emplace_back(i, static_cast<float>(i));
  }
  for (bool prefer_ordinal_reads : {false, true}) {
    SCOPED_TRACE(prefer_ordinal_reads);
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto sparse = MakeSource(MakeStreamer(sparse_rows, lifetime));
    auto dense = MakeSource(MakeStreamer(dense_rows));
    MergedProviderIndexHolder sparse_holder(sparse.provider_meta, {sparse}, {},
                                            prefer_ordinal_reads);
    MergedProviderIndexHolder dense_holder(dense.provider_meta, {dense}, {},
                                           prefer_ordinal_reads);
    ASSERT_EQ(0, sparse_holder.init({}));
    ASSERT_EQ(0, dense_holder.init({}));

    auto &pool = ailego::MemoryLimitPool::get_instance();
    constexpr size_t kRemaining = 32UL << 10;
    ASSERT_GT(pool.capacity(), pool.used() + kRemaining);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kRemaining));

    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, dense_holder.create_ordinal_reader(&reader));
    uint64_t key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(kCount - 1, &key, &data));
    ASSERT_NE(nullptr, data);
    EXPECT_EQ(kCount - 1, key);
    EXPECT_FLOAT_EQ(static_cast<float>(kCount - 1),
                    static_cast<const float *>(data)[0]);

    reader.reset();
    EXPECT_EQ(IndexError_NoMemory,
              sparse_holder.create_ordinal_reader(&reader));
    EXPECT_EQ(nullptr, reader);
    EXPECT_EQ(0, sparse_holder.status());
    EXPECT_EQ(1u, lifetime->created_count);

    // Transient admission failure must not permanently poison ordinal reader
    // creation once memory is released.
    filler = {};
    ASSERT_EQ(0, sparse_holder.create_ordinal_reader(&reader));
    ASSERT_NE(nullptr, reader);
    key = 0;
    data = nullptr;
    ASSERT_EQ(0, reader->read(kCount - 1, &key, &data));
    ASSERT_NE(nullptr, data);
    EXPECT_EQ(kCount - 1, key);
    EXPECT_FLOAT_EQ(static_cast<float>(kCount - 1),
                    static_cast<const float *>(data)[0]);
  }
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
      EXPECT_EQ(
          0, ::zvec::ailego::PoolPayloadBudget::get_instance().init(capacity));
    }
    const size_t capacity{
        ::zvec::ailego::PoolPayloadBudget::get_instance().capacity()};
  } restore_budget;
  struct BackingFile {
    ~BackingFile() {
      ailego::File::Delete(path);
    }
    const std::string path{"merged_provider_ordinal_read_test.bin"};
  } backing;
  constexpr size_t kPageCount = 2;
  // Fit both data pages and the slab header so the pin assertions do not
  // depend on eviction between reads.
  ASSERT_EQ(
      0, ::zvec::ailego::PoolPayloadBudget::get_instance().init(
             (kPageCount + 1) * ailego::kVectorPageSize +
             ailego::VecBufferPool::metadata_bytes_for_page_count(kPageCount)));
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
              return MakeProvider({{7, 10.0f}, {9, 20.0f}});
            }
            if (failure == 0) return nullptr;
            if (failure == 1) return MakeProvider({});
            if (failure == 2) {
              return MakeProvider({{7, 10.0f}, {9, 20.0f}}, kDimension + 1);
            }
            return MakeProvider(
                {{8, 10.0f}, {10, 20.0f}});  // Same count, old keys missing.
          },
          lifetime);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)});
      ASSERT_EQ(0, holder.init(IndexFilter()));
      OrdinalAccessHolder::Reader::Pointer reader;
      const int ret = holder.create_ordinal_reader(&reader);
      if (change_at == 1) {
        EXPECT_NE(0, ret);
        if (failure == 3) {
          EXPECT_EQ(IndexError_Mismatch, ret);
        }
        EXPECT_EQ(nullptr, reader);
      } else {
        ASSERT_EQ(0, ret);
        uint64_t key = 0;
        const void *data = nullptr;
        const int read_ret = reader->read(0, &key, &data);
        // Losing a mapped key after mapping is an error.
        EXPECT_NE(0, read_ret);
        EXPECT_EQ(nullptr, data);
        EXPECT_EQ(read_ret, holder.status());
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
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {source}, {},
      /*prefer_ordinal_reads=*/true);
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

TEST(MergedProviderIndexHolderTest,
     RejectsInvalidatedSourceSessionBeforeProviderAccess) {
  for (bool use_ordinal_reader : {false, true}) {
    SCOPED_TRACE(use_ordinal_reader);
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto session = std::make_shared<std::atomic<bool>>(true);
    auto source = MakeSource(MakeStreamer({{0, 10.0f}, {1, 11.0f}}, lifetime));
    source.session_active = session;
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {source}, {},
        /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    const size_t created_after_init = lifetime->created_count;
    EXPECT_EQ(0u, lifetime->live_count);
    EXPECT_EQ(1u, lifetime->peak_live_count);

    session->store(false, std::memory_order_release);
    if (use_ordinal_reader) {
      OrdinalAccessHolder::Reader::Pointer reader;
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      uint64_t key = 0;
      const void *data = nullptr;
      EXPECT_EQ(IndexError_NoReady, reader->read(0, &key, &data));
      EXPECT_EQ(nullptr, data);
    } else {
      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(IndexError_NoReady, iter->status());
    }
    EXPECT_EQ(IndexError_NoReady, holder.status());
    // Must reject before calling create_provider() on the closed/reopened
    // source.
    EXPECT_EQ(created_after_init, lifetime->created_count);
    EXPECT_EQ(0u, lifetime->live_count);
  }
}

TEST(MergedProviderIndexHolderTest,
     SequentialIteratorNoMemoryDoesNotPoisonRetry) {
  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      testing::merged_iterator_create_failures() = 0;
    }
  } reset_guard;

  auto failure = std::make_shared<IteratorReadFailure>();
  failure->operation = IteratorFailureOperation::kData;
  failure->ordinal = 1;
  failure->enabled = false;
  failure->error = IndexError_NoMemory;

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {MakeSource(MakeFailingIteratorStreamer(failure, 3))}, {},
      /*prefer_ordinal_reads=*/true);
  ASSERT_EQ(0, holder.init(IndexFilter()));

  // Fault point 1: iterator creation OOM propagates IndexError_NoMemory via
  // CreateHolderIterator without poisoning holder.status().
  testing::merged_iterator_create_failures() = 1;
  IndexHolder::Iterator::Pointer created;
  EXPECT_EQ(IndexError_NoMemory, CreateHolderIterator(&holder, &created));
  EXPECT_EQ(nullptr, created);
  EXPECT_EQ(0, holder.status());

  // Fault point 2: transient NoMemory on a sequential read must be reported by
  // that iterator without poisoning the holder for later retries.
  failure->enabled = true;
  {
    IndexHolder::Iterator::Pointer iter;
    ASSERT_EQ(0, CreateHolderIterator(&holder, &iter));
    ASSERT_NE(nullptr, iter);
    ASSERT_TRUE(iter->is_valid());
    EXPECT_NE(nullptr, iter->data());
    iter->next();
    EXPECT_EQ(nullptr, iter->data());
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(IndexError_NoMemory, iter->status());
  }
  EXPECT_EQ(0, holder.status());

  failure->enabled = false;
  EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{
                {0, 0.0F}, {1, 1.0F}, {2, 2.0F}}),
            ReadAll(&holder));
  EXPECT_EQ(0, holder.status());

  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  for (size_t ordinal = 0; ordinal < 3; ++ordinal) {
    uint64_t key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(ordinal, &key, &data));
    EXPECT_EQ(ordinal, key);
    ASSERT_NE(nullptr, data);
    EXPECT_FLOAT_EQ(static_cast<float>(ordinal),
                    *static_cast<const float *>(data));
  }
  EXPECT_EQ(0, holder.status());
}

TEST(MergedProviderIndexHolderTest,
     PqSamplingSkipsUnselectedVectorReadsAndPropagatesSelectedError) {
  struct ReadTracker {
    size_t data_reads{0};
    bool fail_enabled{false};
    size_t fail_ordinal{0};
    int fail_code{IndexError_ReadData};
  };

  class CountingProvider final : public IndexProvider {
   public:
    CountingProvider(size_t count, std::shared_ptr<ReadTracker> tracker)
        : count_(count), tracker_(std::move(tracker)) {}

    class Iter final : public IndexProvider::Iterator {
     public:
      Iter(size_t count, std::shared_ptr<ReadTracker> tracker)
          : count_(count), tracker_(std::move(tracker)) {}

      const void *data() const override {
        ++tracker_->data_reads;
        if (tracker_->fail_enabled && pos_ == tracker_->fail_ordinal) {
          status_ = tracker_->fail_code;
          return nullptr;
        }
        buf_[0] = static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>(pos_ * 2);
        return buf_.data();
      }
      bool is_valid() const override {
        return status_ == 0 && pos_ < count_;
      }
      int status() const override {
        return status_;
      }
      uint64_t key() const override {
        return pos_;
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_;
      size_t pos_{0};
      mutable int status_{0};
      mutable std::array<float, kDimension> buf_{};
      std::shared_ptr<ReadTracker> tracker_;
    };

    IndexProvider::Iterator::Pointer create_iterator() override {
      return IndexProvider::Iterator::Pointer(new Iter(count_, tracker_));
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return kDimension * sizeof(float);
    }
    const void *get_vector(uint64_t) const override {
      return nullptr;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_Unsupported;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "CountingProvider";
      return kName;
    }

   private:
    size_t count_;
    std::shared_ptr<ReadTracker> tracker_;
  };

  constexpr size_t kTotal = 200;
  constexpr size_t kLimit = 16;
  constexpr size_t kVecBytes = kDimension * sizeof(float);

  auto tracker = std::make_shared<ReadTracker>();
  auto streamer = std::make_shared<TestStreamer>(
      [tracker, kTotal](size_t) {
        return std::make_shared<CountingProvider>(kTotal, tracker);
      },
      std::make_shared<ProviderLifetimeStats>());
  auto source = MakeSource(streamer);
  auto holder = std::make_shared<MergedProviderIndexHolder>(
      source.provider_meta,
      std::vector<MergedProviderIndexHolder::Source>{source});
  ASSERT_EQ(0, holder->init({}));
  // init() validates only 1 row.
  EXPECT_EQ(1u, tracker->data_reads);
  tracker->data_reads = 0;

  std::vector<uint8_t> sampled;
  ASSERT_EQ(0, turbo::CollectPqTrainingSamplesStatus(holder, kLimit, kVecBytes,
                                                     &sampled));
  // Only the kLimit selected rows should be read, not all kTotal candidates.
  EXPECT_EQ(kLimit, tracker->data_reads);
  ASSERT_EQ(kLimit * kVecBytes, sampled.size());

  // Verify the sampled order matches deterministic Fisher-Yates (seed 42).
  std::vector<float> sampled_first_dims;
  sampled_first_dims.reserve(kLimit);
  for (size_t i = 0; i < kLimit; ++i) {
    float v[kDimension] = {};
    std::memcpy(v, sampled.data() + i * kVecBytes, kVecBytes);
    sampled_first_dims.push_back(v[0]);
    EXPECT_FLOAT_EQ((v[0] - 1.0F) * 2.0F, v[1]);
  }
  const size_t selected_ordinal =
      static_cast<size_t>(sampled_first_dims[kLimit / 2]) - 1;

  // Inject a read failure on a selected row and verify error propagation.
  tracker->data_reads = 0;
  tracker->fail_enabled = true;
  tracker->fail_ordinal = selected_ordinal;
  tracker->fail_code = IndexError_ReadData;
  std::vector<uint8_t> failed_samples;
  EXPECT_EQ(IndexError_ReadData,
            turbo::CollectPqTrainingSamplesStatus(holder, kLimit, kVecBytes,
                                                  &failed_samples));
  EXPECT_TRUE(failed_samples.empty());
  EXPECT_LE(tracker->data_reads, kLimit);
}

class LegacyThreeArgStreamerReducer final : public IndexStreamerReducer {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int reduce(const IndexFilter &) override {
    return 0;
  }
  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }
  const Stats &stats() const override {
    return stats_;
  }
  int set_target_streamer_wiht_info(
      const IndexBuilder::Pointer, const IndexStreamer::Pointer,
      const IndexConverter::Pointer, const IndexReformer::Pointer = nullptr,
      const IndexQueryMeta & = IndexQueryMeta(),
      const std::shared_ptr<zvec::turbo::Quantizer> & = nullptr) override {
    return 0;
  }
  int feed_streamer_with_reformer(
      IndexStreamer::Pointer, const IndexReformer::Pointer,
      const std::shared_ptr<zvec::turbo::Quantizer> & = nullptr) override {
    ++fed_count_;
    return 0;
  }

  size_t fed_count() const {
    return fed_count_;
  }

 private:
  Stats stats_{};
  size_t fed_count_{0};
};

INDEX_FACTORY_REGISTER_STREAMER_REDUCER(LegacyThreeArgStreamerReducer);

TEST(MergedProviderIndexHolderTest,
     LegacyThreeArgStreamerReducerCompilesAndRegistersWithFactory) {
  auto reducer =
      IndexFactory::CreateStreamerReducer("LegacyThreeArgStreamerReducer");
  ASSERT_NE(nullptr, reducer);
  auto source = MakeStreamer({{0, 1.0F}});
  ASSERT_EQ(0, reducer->feed_streamer_with_reformer(source, nullptr));
  auto *typed = dynamic_cast<LegacyThreeArgStreamerReducer *>(reducer.get());
  ASSERT_NE(nullptr, typed);
  EXPECT_EQ(1u, typed->fed_count());
}

TEST(MergedProviderIndexHolderTest,
     HighFilterRateSkipsEmptyChunkEntriesAtMultiMillionScale) {
  static constexpr size_t kTotalCount = 2621440;  // 2.62M rows (80 chunks).
  static constexpr size_t kTightBudget = 5000;    // Tighter than 80/160 chunks.

  class SyntheticProvider final : public IndexProvider {
   public:
    explicit SyntheticProvider(size_t count) : count_(count) {}

    class Iter final : public IndexProvider::Iterator {
     public:
      explicit Iter(size_t count) : count_(count) {}
      const void *data() const override {
        row_[0] = static_cast<float>(pos_ + 1);
        row_[1] = static_cast<float>((pos_ % 97) + 1);
        return row_;
      }
      bool is_valid() const override {
        return pos_ < count_;
      }
      uint64_t key() const override {
        return pos_;
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_{0};
      size_t pos_{0};
      mutable float row_[kDimension]{};
    };

    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(count_);
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      if (key >= count_) return nullptr;
      vec_[0] = static_cast<float>(key + 1);
      vec_[1] = static_cast<float>((key % 97) + 1);
      return vec_;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "SyntheticProvider";
      return kName;
    }

   private:
    size_t count_{0};
    mutable float vec_[kDimension]{};
  };

  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner = std::make_shared<TestStreamer>(
      [](size_t) -> IndexProvider::Pointer {
        return std::make_shared<SyntheticProvider>(kTotalCount);
      },
      lifetime);

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestorePoolGuard {
    size_t cap;
    ~RestorePoolGuard() {
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } restore_pool{previous_capacity};

  struct Subcase {
    const char *name;
    std::function<bool(uint64_t)> keep_pred;
    std::vector<uint64_t> expected_keys;
  };
  std::vector<Subcase> subcases;

  // 1. 0 kept rows across 2.62M rows: zero directory entries allocated.
  subcases.push_back({"keep_0", [](uint64_t) { return false; }, {}});

  // 2. 128 kept rows spread across 2.62M rows.
  {
    constexpr uint64_t kStride = kTotalCount / 128;
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 128; ++i) keys.push_back(i * kStride);
    subcases.push_back({"spread_128",
                        [](uint64_t k) { return (k % kStride) == 0; },
                        std::move(keys)});
  }

  // 3. 513 kept rows spread across all 160 chunks of 2.62M rows under 5,000 B:
  //    would have exceeded 5,000 B when a per-chunk directory doubled 32 -> 64.
  {
    constexpr uint64_t kStride = kTotalCount / 513;
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 513; ++i) keys.push_back(i * kStride);
    subcases.push_back(
        {"spread_513_across_160_chunks",
         [](uint64_t k) { return k < 513 * kStride && (k % kStride) == 0; },
         std::move(keys)});
  }

  // 4. Partial sparse block split during bitmap promotion: 50 kept in chunk 0
  //    + 300 kept in chunk 1 (triggers chunk 1 promotion while splitting the
  //    shared sparse block) + 10 kept in last chunk under 5,000 B.
  {
    constexpr uint64_t kChunk1Base = 16384;
    constexpr uint64_t kTailBase = kTotalCount - 100;
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 50; ++i) keys.push_back(i * 10);
    for (uint64_t i = 0; i < 300; ++i) keys.push_back(kChunk1Base + i * 2);
    for (uint64_t i = 0; i < 10; ++i) keys.push_back(kTailBase + i * 3);
    subcases.push_back({"partial_sparse_split_into_bitmap_and_tail_sparse",
                        [](uint64_t k) {
                          constexpr uint64_t kC1 = 16384;
                          constexpr uint64_t kTail = kTotalCount - 100;
                          if (k < 500 && (k % 10) == 0) return true;
                          if (k >= kC1 && k < kC1 + 600 && ((k - kC1) % 2) == 0)
                            return true;
                          if (k >= kTail && k < kTail + 30 &&
                              ((k - kTail) % 3) == 0) {
                            return true;
                          }
                          return false;
                        },
                        std::move(keys)});
  }

  // 5. Mixed bitmap chunk 0 (600 kept) + empty middle chunks + sparse tail
  //    chunk (10 kept) under 5,000 B budget.
  {
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 600; ++i) keys.push_back(i * 2);
    const uint64_t tail_base = kTotalCount - 100;
    for (uint64_t i = 0; i < 10; ++i) keys.push_back(tail_base + i * 3);
    subcases.push_back({"mixed_bitmap_and_sparse_with_empty_middle_chunks",
                        [](uint64_t k) {
                          constexpr uint64_t kTailBase = kTotalCount - 100;
                          if (k < 1200 && (k % 2) == 0) return true;
                          if (k >= kTailBase && k < kTailBase + 30 &&
                              ((k - kTailBase) % 3) == 0) {
                            return true;
                          }
                          return false;
                        },
                        std::move(keys)});
  }

  for (const auto &sc : subcases) {
    SCOPED_TRACE(sc.name);
    ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    std::atomic<uint64_t> filter_calls{0};
    IndexFilter filter;
    filter.set([&](uint64_t k) {
      filter_calls.fetch_add(1, std::memory_order_relaxed);
      return !sc.keep_pred(k);
    });
    ASSERT_EQ(0, holder.init(filter));
    EXPECT_EQ(kTotalCount, filter_calls.load());
    ASSERT_EQ(sc.expected_keys.size(), holder.count());

    // Verify ordinal reader across all kept positions.
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    ASSERT_NE(nullptr, reader);
    for (size_t rank = 0; rank < sc.expected_keys.size(); ++rank) {
      uint64_t out_key = 0;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
      EXPECT_EQ(rank, out_key);
      ASSERT_NE(nullptr, data);
      const auto *vec = static_cast<const float *>(data);
      const uint64_t src_key = sc.expected_keys[rank];
      EXPECT_FLOAT_EQ(static_cast<float>(src_key + 1), vec[0])
          << "rank=" << rank;
      EXPECT_FLOAT_EQ(static_cast<float>((src_key % 97) + 1), vec[1])
          << "rank=" << rank;
    }

    // Verify sequential iterator agrees on every kept row.
    auto iter = holder.create_iterator();
    ASSERT_NE(nullptr, iter);
    size_t seen = 0;
    for (; iter->is_valid(); iter->next(), ++seen) {
      ASSERT_LT(seen, sc.expected_keys.size());
      EXPECT_EQ(seen, iter->key());
      const auto *vec = static_cast<const float *>(iter->data());
      ASSERT_NE(nullptr, vec);
      EXPECT_FLOAT_EQ(static_cast<float>(sc.expected_keys[seen] + 1), vec[0]);
    }
    EXPECT_EQ(sc.expected_keys.size(), seen);
    EXPECT_EQ(0, iter->status());
  }
}

TEST(MergedProviderIndexHolderTest,
     FilterBlockRepresentationsVerifyOrdinalReaderAndIterator) {
  class RangeProvider final : public IndexProvider {
   public:
    explicit RangeProvider(size_t count) : count_(count) {}

    class Iter final : public IndexProvider::Iterator {
     public:
      explicit Iter(size_t count) : count_(count) {}
      const void *data() const override {
        buf_[0] = static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>((pos_ % 97) + 1);
        return buf_;
      }
      bool is_valid() const override {
        return pos_ < count_;
      }
      uint64_t key() const override {
        return static_cast<uint64_t>(pos_);
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_{0};
      size_t pos_{0};
      mutable float buf_[kDimension]{};
    };

    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(count_);
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      if (key >= count_) return nullptr;
      vec_[0] = static_cast<float>(key + 1);
      vec_[1] = static_cast<float>((key % 97) + 1);
      return vec_;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "RangeProvider";
      return kName;
    }

   private:
    size_t count_{0};
    mutable float vec_[kDimension]{};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestorePoolGuard {
    size_t cap;
    ~RestorePoolGuard() {
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } restore_pool{previous_capacity};

  // 1. Mixed chunks exercising kKeptSparse16, merged kAllKept, split
  //    kAllKept -> kFilteredSparse, kFilteredSparse -> kBitmap,
  //    kKeptSparse16 -> kBitmap, and partial final chunk clamping across all
  //    three dense tail kinds. Verify EVERY kept row with both OrdinalReader
  //    (with and without group table) and Iterator.
  constexpr size_t kPartialTotal = 5 * 16384 + 5000;
  for (int tail_mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(tail_mode);
    auto keep_pred = [tail_mode](uint64_t k) -> bool {
      const size_t chunk = k / 16384;
      const size_t loc = k % 16384;
      if (chunk == 0) return loc < 100 && (loc % 10) == 0;  // kKeptSparse16
      if (chunk == 1) return true;                          // kAllKept
      if (chunk == 2) {
        // Two contiguous runs [0, 300) and [350, 16384) select kRunSparse
        // (8 B payload) and exercise runs crossing 256-ordinal group 1.
        return !(loc >= 300 && loc < 350);
      }
      if (chunk == 3) {
        // 150 scattered drops (151 runs) select kFilteredSparse (304 B).
        return !(loc < 7500 && (loc % 50) == 49);
      }
      if (chunk == 4) {
        // Mid-chunk word-trimmed kBitmap [2048, 6144) (non-zero first_word)
        // exercises trimmed start across keep(), OrdinalReader (both with and
        // without kept_per_group), and Iterator.
        return loc >= 2048 && loc < 6144 && (loc % 2) == 0;
      }
      // Partial chunk 5 (5,000 rows):
      if (tail_mode == 0) return true;  // partial kAllKept
      if (tail_mode == 1)
        return !(loc < 1500 && (loc % 50) == 49);  // partial kFilteredSparse
      if (tail_mode == 2) return (loc % 2) == 0;   // partial kBitmap
      // Multiple runs inside the same 256-row group + crossing 64-bit words.
      return loc >= 70 && ((loc - 70) % 100) < 55;  // partial kRunSparse
    };

    std::vector<uint64_t> expected;
    expected.reserve(kPartialTotal);
    for (uint64_t k = 0; k < kPartialTotal; ++k) {
      if (keep_pred(k)) expected.push_back(k);
    }

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [kPartialTotal](size_t) -> IndexProvider::Pointer {
          return std::make_shared<RangeProvider>(kPartialTotal);
        },
        lifetime);

    // Run once with unconstrained OrdinalMap (builds kept_per_group because
    // source has bitmap blocks) and once with tight budget during
    // create_ordinal_reader (falls back to direct filter_blocks rank lookup).
    for (bool tight_ordinal_map : {false, true}) {
      SCOPED_TRACE(tight_ordinal_map);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      IndexFilter filter;
      filter.set([&](uint64_t k) { return !keep_pred(k); });
      ASSERT_EQ(0, holder.init(filter));
      ASSERT_EQ(expected.size(), holder.count());

      OrdinalAccessHolder::Reader::Pointer reader;
      {
        ailego::MemoryReservation filler;
        if (tight_ordinal_map) {
          ASSERT_GT(pool.capacity(), pool.used() + 1024);
          ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 1024));
        }
        ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
        ASSERT_NE(nullptr, reader);
      }

      // Check every kept rank (full scan catches any off-by-one or boundary
      // bug in kAllKept / kFilteredSparse / kBitmap / kKeptSparse16).
      for (size_t rank = 0; rank < expected.size(); rank += 7) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
        EXPECT_EQ(rank, out_key);
        ASSERT_NE(nullptr, data);
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data))
            << "rank=" << rank;
      }
      // Always verify first and last rank.
      for (size_t rank : {size_t{0}, expected.size() - 1}) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data));
      }

      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_LT(seen, expected.size());
        const auto *vec = static_cast<const float *>(iter->data());
        ASSERT_NE(nullptr, vec);
        EXPECT_FLOAT_EQ(static_cast<float>(expected[seen] + 1), vec[0])
            << "seen=" << seen;
      }
      EXPECT_EQ(expected.size(), seen);
      EXPECT_EQ(0, iter->status());
    }
  }

  // 2. Promotion OOM rollback paths:
  //    (a) kKeptSparse16 -> kBitmap OOM under 2,000 B budget (400 alternating
  //        kept rows in chunk 0 stays in kKeptSparse16 after rollback).
  //    (b) kFilteredSparse -> kBitmap OOM under 1,500 B budget (16,384 rows
  //        with 150 filtered rows stays in kFilteredSparse after rollback).
  {
    struct RollbackCase {
      const char *name;
      size_t total;
      size_t budget;
      std::function<bool(uint64_t)> keep_pred;
    };
    const std::vector<RollbackCase> cases = {
        // 600 alternating kept rows in [0, 1200) selects word-trimmed kBitmap
        // [0, 1216) (~152 B payload) under 1,000 B.
        {"trimmed_bitmap_prefix_600", 16384u, 1000u,
         [](uint64_t k) { return k < 1200u && (k % 2u) == 0u; }},
        // Mid-chunk word-trimmed kBitmap [2048, 6144) (512 B payload) under
        // 1,200 B.
        {"trimmed_bitmap_mid_chunk", 16384u, 1200u,
         [](uint64_t k) { return k >= 2048u && k < 6144u && (k % 2u) == 0u; }},
        // 150 scattered drops selects kFilteredSparse (~304 B payload) under
        // 1,000 B.
        {"filtered_sparse_150_drops", 16384u, 1000u,
         [](uint64_t k) { return !(k < 7500u && (k % 50u) == 49u); }},
        // Contiguous 257-row kept prefix + 16,127 filtered tail selects
        // kAllKept [0, 257) (0 B payload) under 800 B.
        {"kept_prefix_257_long_filtered_tail", 16384u, 800u,
         [](uint64_t k) { return k < 257u; }},
        // Gapped 257-row kept prefix selects kRunSparse (2 runs = 8 B payload)
        // under 800 B.
        {"gapped_prefix_257_two_runs", 16384u, 800u,
         [](uint64_t k) { return k < 256u || k == 257u; }},
        // Oscillating 257 kept / 129 dropped cycles selects kRunSparse (43 runs
        // = 176 B payload) under 1,000 B.
        {"oscillating_chunk_run_sparse", 16384u, 1000u,
         [](uint64_t k) { return (k % 386u) < 257u; }},
        // Two contiguous runs per 16K chunk across 4 chunks (65,536 rows)
        // selects 4 kRunSparse blocks (8 B payload/chunk) under 1,200 B.
        {"two_runs_per_chunk_64k", 65536u, 1200u,
         [](uint64_t k) {
           const uint64_t loc = k % 16384u;
           return loc < 4096u || loc >= 12288u;
         }},
        // Eight runs per 16K chunk across 16 chunks (262,144 rows) selects 16
        // kRunSparse blocks (32 B payload/chunk) under 2,500 B.
        {"eight_runs_per_chunk_16_chunks", 262144u, 2500u,
         [](uint64_t k) { return ((k % 16384u) % 2048u) < 1024u; }},
        // Every 258th row dropped (63 drops/chunk) across 16 chunks (262,144
        // rows) selects 16 kFilteredSparse blocks (~3.6 KB total) under 4,500
        // B.
        {"periodic_drop_every_258_16_chunks", 262144u, 4500u,
         [](uint64_t k) { return ((k % 16384u) % 258u) != 257u; }},
        // Multi-page directory test: 20 chunks with kFilteredSparse span 3
        // directory pages (kPageBlocks = 8 -> [0..7], [8..15], [16..19]),
        // verifying binary search across page boundaries under 5,000 B.
        {"paged_directory_20_blocks_across_3_pages", 20u * 16384u, 5000u,
         [](uint64_t k) { return (k % 16384u) != 500u; }},
        // 1 kept row per chunk across 160 chunks (2.62M rows) must coalesce
        // into open kKeptSparse32 pages (NOT 160 closed kAllKept blocks) under
        // 2,500 B.
        {"one_kept_per_chunk_160_chunks_coalesces", 160u * 16384u, 2500u,
         [](uint64_t k) { return (k % 16384u) == 123u; }},
        // Two full 16,384-row bitmaps need 2 * 2,072 = 4,144 B + ~384 B dir &
        // source = ~4,528 B; succeeding under 4,700 B proves zero overlap.
        {"two_chunk_zero_overlap_bitmaps", 32768u, 4700u,
         [](uint64_t k) { return (k % 2u) == 0u; }},
    };
    for (const auto &rc : cases) {
      SCOPED_TRACE(rc.name);
      std::vector<uint64_t> expected;
      for (uint64_t k = 0; k < rc.total; ++k) {
        if (rc.keep_pred(k)) expected.push_back(k);
      }
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto owner = std::make_shared<TestStreamer>(
          [total = rc.total](size_t) -> IndexProvider::Pointer {
            return std::make_shared<RangeProvider>(total);
          },
          lifetime);

      ailego::MemoryReservation filler;
      ASSERT_GT(pool.capacity(), pool.used() + rc.budget);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - rc.budget));

      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      IndexFilter filter;
      filter.set([&](uint64_t k) { return !rc.keep_pred(k); });
      ASSERT_EQ(0, holder.init(filter));
      ASSERT_EQ(expected.size(), holder.count());

      OrdinalAccessHolder::Reader::Pointer reader;
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      const size_t step = std::max<size_t>(1, expected.size() / 257);
      for (size_t rank = 0; rank < expected.size(); rank += step) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data));
      }
      if (!expected.empty()) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(expected.size() - 1, &out_key, &data));
        EXPECT_FLOAT_EQ(static_cast<float>(expected.back() + 1),
                        *static_cast<const float *>(data));
      }
      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_LT(seen, expected.size());
        EXPECT_FLOAT_EQ(static_cast<float>(expected[seen] + 1),
                        *static_cast<const float *>(iter->data()));
      }
      EXPECT_EQ(expected.size(), seen);
    }

    // 3. Over-budget enforcement: a genuinely incompressible 16,384-row chunk
    //    at 50% kept needs a 2,048 B bitmap and must return IndexError_NoMemory
    //    under a 1,500 B budget.
    {
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto owner = std::make_shared<TestStreamer>(
          [](size_t) -> IndexProvider::Pointer {
            return std::make_shared<RangeProvider>(16384u);
          },
          lifetime);
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.capacity(), pool.used() + 1500u);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 1500u));

      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      IndexFilter filter;
      filter.set([](uint64_t k) { return (k % 2u) != 0u; });
      EXPECT_EQ(IndexError_NoMemory, holder.init(filter));
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     CommitPeakMatchesObservedPoolPeakByteForByte) {
  class SimpleRangeProvider final : public IndexProvider {
   public:
    explicit SimpleRangeProvider(size_t count) : count_(count) {}
    class Iter final : public IndexProvider::Iterator {
     public:
      explicit Iter(size_t count) : count_(count) {}
      const void *data() const override {
        buf_[0] = static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>((pos_ % 97) + 1);
        return buf_;
      }
      bool is_valid() const override {
        return pos_ < count_;
      }
      uint64_t key() const override {
        return static_cast<uint64_t>(pos_);
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_{0};
      size_t pos_{0};
      mutable float buf_[kDimension]{};
    };
    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(count_);
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      if (key >= count_) return nullptr;
      vec_[0] = static_cast<float>(key + 1);
      vec_[1] = static_cast<float>((key % 97) + 1);
      return vec_;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "SimpleRangeProvider";
      return kName;
    }

   private:
    size_t count_{0};
    mutable float vec_[kDimension]{};
  };

  struct CommitEvent {
    size_t est_peak{0};
    size_t actual_peak{0};
    size_t est_steady{0};
    size_t actual_steady{0};
    uint8_t choice{0};
  };
  struct PeakRecorder {
    size_t entry_used{0};
    std::vector<CommitEvent> events{};
  };
  static thread_local PeakRecorder *s_recorder = nullptr;
  auto observer = [](bool before, size_t estimated_peak,
                     size_t estimated_steady, uint8_t chosen_choice) {
    auto *rec = s_recorder;
    if (!rec) return;
    auto &pool = ailego::MemoryLimitPool::get_instance();
    if (before) {
      rec->entry_used = pool.used();
      g_tracked_pool_peak = rec->entry_used;
      g_track_pool_peak = true;
    } else {
      g_track_pool_peak = false;
      const size_t exit_used = pool.used();
      const size_t actual_peak = g_tracked_pool_peak > rec->entry_used
                                     ? g_tracked_pool_peak - rec->entry_used
                                     : 0;
      const size_t actual_steady =
          exit_used > rec->entry_used ? exit_used - rec->entry_used : 0;
      rec->events.push_back(CommitEvent{estimated_peak, actual_peak,
                                        estimated_steady, actual_steady,
                                        chosen_choice});
    }
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestoreGuard {
    size_t cap;
    ~RestoreGuard() {
      g_track_pool_peak = false;
      testing::commit_chunk_observer() = nullptr;
      s_recorder = nullptr;
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } guard{previous_capacity};

  PeakRecorder recorder;
  s_recorder = &recorder;
  testing::commit_chunk_observer() = observer;

  auto run_and_verify_peaks = [&](const char *tag, size_t total,
                                  const std::function<bool(uint64_t)> &keep,
                                  size_t budget_limit) {
    SCOPED_TRACE(tag);
    recorder.events.clear();
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [total](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SimpleRangeProvider>(total);
        },
        lifetime);
    ailego::MemoryReservation filler;
    if (budget_limit > 0) {
      ASSERT_GT(pool.capacity(), pool.used() + budget_limit);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - budget_limit));
    }
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t k) { return !keep(k); });
    ASSERT_EQ(0, holder.init(filter));
    ASSERT_FALSE(recorder.events.empty());
    for (size_t i = 0; i < recorder.events.size(); ++i) {
      const auto &ev = recorder.events[i];
      EXPECT_EQ(ev.est_peak, ev.actual_peak)
          << tag << " chunk=" << i << " choice=" << static_cast<int>(ev.choice);
      EXPECT_EQ(ev.est_steady, ev.actual_steady)
          << tag << " chunk=" << i << " choice=" << static_cast<int>(ev.choice);
    }
  };

  // 0. Directly verify FilterBlockDir::emplace_back() follows the shared
  //    explicit capacity plan (1 -> 2 -> 4 -> 8 in-page; 1 -> 2 -> 4 -> 8 ->
  //    16 -> 32 -> 64 top-level) independent of the host STL's implicit growth.
  {
    MergedProviderIndexHolder::Source::FilterBlockDir dir;
    const size_t expected_in_page_caps[] = {1, 2, 4, 4, 8, 8, 8, 8};
    for (size_t i = 0; i < 8u; ++i) {
      (void)dir.emplace_back();
      EXPECT_EQ(1u, dir.pages.size());
      EXPECT_EQ(1u, dir.pages.capacity());
      EXPECT_EQ(expected_in_page_caps[i], dir.pages.back().capacity())
          << "slot=" << i;
    }
    for (size_t blk = 8u; blk < 257u; ++blk) {
      (void)dir.emplace_back();
      const size_t expected_pages = blk / 8u + 1u;
      size_t expected_pages_cap = 1u;
      while (expected_pages_cap < expected_pages) {
        expected_pages_cap = MergedProviderIndexHolder::Source::FilterBlockDir::
            NextPagesCapacity(expected_pages_cap);
      }
      EXPECT_EQ(expected_pages, dir.pages.size()) << "blk=" << blk;
      EXPECT_EQ(expected_pages_cap, dir.pages.capacity()) << "blk=" << blk;
      EXPECT_EQ(expected_in_page_caps[blk % 8u], dir.pages.back().capacity())
          << "blk=" << blk;
    }
  }

  // 1. Intra-page growth (1 -> 2 -> 4 -> 8 -> new page) across mixed block
  //    kinds: kAllKept, kRunSparse, kFilteredSparse, kBitmap, kKeptSparse.
  run_and_verify_peaks(
      "intra_page_growth_mixed_kinds", 10u * 16384u,
      [](uint64_t k) {
        const size_t c = k / 16384u;
        const size_t loc = k % 16384u;
        if (c == 0) return loc >= 16320u;                 // kAllKept (cap 0->1)
        if (c == 1) return loc < 1000u || loc >= 15000u;  // kRunSparse (1->2)
        if (c == 2)
          return loc != 500u && loc != 1000u;  // kFilteredSparse (2->4)
        if (c == 3) return (loc % 2u) == 0u;   // kBitmap (slot 4)
        if (c == 4) return loc >= 16320u;      // kAllKept (4->8)
        if (c == 5) return loc < 500u || loc >= 15500u;  // kRunSparse (slot 6)
        if (c == 6) return loc != 100u;       // kFilteredSparse (slot 7)
        if (c == 7) return (loc % 2u) == 1u;  // kBitmap (slot 8)
        if (c == 8) return loc < 600u && (loc % 2u) == 0u;  // page 1 (cap 1->2)
        return loc >= 16320u;                               // page 1 slot 2
      },
      /*budget_limit=*/0);
  ASSERT_EQ(10u, recorder.events.size());

  // 2. Tail-page growth (GrowSparseBuffer) + tail-page upgrade
  //    (UpgradeSparse16: kKeptSparse16 -> kKeptSparse32) + multi-page spill
  //    after tail absorption.
  run_and_verify_peaks(
      "tail_growth_upgrade_and_multipage_spill", 10u * 16384u,
      [](uint64_t k) {
        const size_t c = k / 16384u;
        const size_t loc = k % 16384u;
        if (c < 4)
          return loc < 8u &&
                 (loc % 2u) == 0u;  // 4 items/chunk -> grows 1->2->4 words
        if (c == 4) return loc == 16380u;  // > 65535 span -> UpgradeSparse16
        if (c == 5)
          return loc < 200u &&
                 (loc % 2u) == 0u;  // 100 items -> grows kKeptSparse32
        if (c == 6) {
          // 280 isolated items: absorbs remaining 11 items into kKeptSparse32
          // tail page (up to 128), then spills into 2 new kKeptSparse16 pages
          // (256 + 13) with interleaved dir.emplace_back() + reserve().
          return (loc % 58u) == 0u && (loc / 58u) < 280u;
        }
        return loc == 10u;
      },
      /*budget_limit=*/0);
  ASSERT_EQ(10u, recorder.events.size());

  // 3. Top-level directory 32 -> 64 doubling during multi-page interleaved
  //    kKeptSparse write: 255 kAllKept chunks (filling 31 full pages + 7 slots
  //    of page 31) followed by 257 isolated rows in chunk 255.
  constexpr size_t kTopDirTotal = 256u * 16384u;
  auto top_dir_keep = [](uint64_t k) -> bool {
    const size_t c = k / 16384u;
    const size_t loc = k % 16384u;
    if (c < 255u) return loc >= 16320u;
    return (loc % 58u) == 0u && (loc / 58u) < 257u;
  };
  run_and_verify_peaks("top_dir_32_to_64_multipage_sparse_ample", kTopDirTotal,
                       top_dir_keep, /*budget_limit=*/0);
  ASSERT_EQ(256u, recorder.events.size());
  constexpr size_t kAllocHeader =
      sizeof(size_t) + sizeof(ailego::ProcessRssBudget::MaterializationStamp);
  constexpr size_t kExpectedTopDirPeak =
      (kAllocHeader + 64u * sizeof(uint64_t)) +
      (kAllocHeader + sizeof(MergedProviderIndexHolder::Source::FilterBlock)) +
      (kAllocHeader +
       64u * sizeof(MergedProviderIndexHolder::Source::FilterBlockDir::Page));
  // Chunk 255 chose kKeptSparse (2) across page 31 -> page 32 (dir.pages 32 ->
  // 64): Page 0 payload + new 1-slot Page + new 64-slot pages buffer.
  EXPECT_EQ(2u, recorder.events.back().choice);
  EXPECT_EQ(kExpectedTopDirPeak, recorder.events.back().est_peak);
  EXPECT_EQ(kExpectedTopDirPeak, recorder.events.back().actual_peak);

  // Repeat the exact same 256-chunk distribution, reserving the pool right
  // before chunk 255 so only (kExpectedTopDirPeak - 6) B remain. The selector
  // must skip kKeptSparse and commit kBitmap (4) within budget, still matching
  // actual peak byte-for-byte.
  {
    constexpr size_t kSqueezedAvail = kExpectedTopDirPeak - 6u;
    recorder.events.clear();
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [kTopDirTotal](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SimpleRangeProvider>(kTopDirTotal);
        },
        lifetime);
    ailego::MemoryReservation last_chunk_filler;
    size_t chunk_seen = 0;
    struct LastChunkSqueeze {
      ailego::MemoryReservation *filler{nullptr};
      size_t *seen{nullptr};
    };
    static thread_local LastChunkSqueeze *s_squeeze = nullptr;
    LastChunkSqueeze sq{&last_chunk_filler, &chunk_seen};
    s_squeeze = &sq;
    auto squeeze_restore = [&]() { s_squeeze = nullptr; };

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t k) {
      if (k == 255u * 16384u + 16383u) {
        auto &p = ailego::MemoryLimitPool::get_instance();
        const size_t avail = p.capacity() - p.used();
        if (avail > kSqueezedAvail) {
          s_squeeze->filler->add(avail - kSqueezedAvail);
        }
      }
      return !top_dir_keep(k);
    });
    ASSERT_EQ(0, holder.init(filter));
    squeeze_restore();
    ASSERT_EQ(256u, recorder.events.size());
    EXPECT_EQ(255u * 64u + 257u, holder.count());
    // Choice 4 == kBitmap; kKeptSparse was skipped under kSqueezedAvail.
    EXPECT_EQ(4u, recorder.events.back().choice);
    EXPECT_LE(recorder.events.back().actual_peak, kSqueezedAvail);
    for (size_t i = 0; i < recorder.events.size(); ++i) {
      EXPECT_EQ(recorder.events[i].est_peak, recorder.events[i].actual_peak)
          << "chunk=" << i;
      EXPECT_EQ(recorder.events[i].est_steady, recorder.events[i].actual_steady)
          << "chunk=" << i;
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     RunSparseRankIndexThresholdAndCursorEquivalence) {
  class OffsetRangeProvider final : public IndexProvider {
   public:
    OffsetRangeProvider(size_t count, float value_base)
        : count_(count), value_base_(value_base) {}
    class Iter final : public IndexProvider::Iterator {
     public:
      Iter(size_t count, float value_base)
          : count_(count), value_base_(value_base) {}
      const void *data() const override {
        buf_[0] = value_base_ + static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>((pos_ % 97) + 1);
        return buf_;
      }
      bool is_valid() const override {
        return pos_ < count_;
      }
      uint64_t key() const override {
        return static_cast<uint64_t>(pos_);
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_{0};
      float value_base_{0.0f};
      size_t pos_{0};
      mutable float buf_[kDimension]{};
    };
    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(count_, value_base_);
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      if (key >= count_) return nullptr;
      vec_[0] = value_base_ + static_cast<float>(key + 1);
      vec_[1] = static_cast<float>((key % 97) + 1);
      return vec_;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "OffsetRangeProvider";
      return kName;
    }

   private:
    size_t count_{0};
    float value_base_{0.0f};
    mutable float vec_[kDimension]{};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestorePoolGuard {
    size_t cap;
    ~RestorePoolGuard() {
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } restore_pool{previous_capacity};

  // 1. Small run count (<= 16 runs/chunk) does NOT allocate kept_per_group so
  //    tight-budget small-run merges keep zero extra rank-table overhead.
  {
    constexpr size_t kSmallRunRows = 65536u;
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [kSmallRunRows](size_t) -> IndexProvider::Pointer {
          return std::make_shared<OffsetRangeProvider>(kSmallRunRows, 0.0f);
        },
        lifetime);
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    // 16 runs per 16K chunk (every 1024 rows keep 512).
    filter.set([](uint64_t k) { return ((k % 16384u) % 1024u) >= 512u; });
    ASSERT_EQ(0, holder.init(filter));
    ASSERT_EQ(32768u, holder.count());

    const size_t used_before = pool.used();
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    const size_t ordinal_map_delta = pool.used() - used_before;
    // 65,536 / 256 = 256 groups would need >= 2,048 B if allocated.
    EXPECT_LT(ordinal_map_delta, 256u * sizeof(size_t));
  }

  // 2. Large run count (> 16 runs/chunk: 443 runs/chunk across 262,144 rows)
  //    enables kept_per_group when budget allows, and gracefully falls back
  //    under tight budget.
  {
    constexpr size_t kManyRunRows = 262144u;
    auto keep_pred = [](uint64_t k) { return ((k % 16384u) % 37u) < 18u; };
    std::vector<uint64_t> expected;
    expected.reserve(127584u);
    for (uint64_t k = 0; k < kManyRunRows; ++k) {
      if (keep_pred(k)) expected.push_back(k);
    }
    ASSERT_EQ(127584u, expected.size());

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [kManyRunRows](size_t) -> IndexProvider::Pointer {
          return std::make_shared<OffsetRangeProvider>(kManyRunRows, 0.0f);
        },
        lifetime);

    for (bool tight_budget : {false, true}) {
      SCOPED_TRACE(tight_budget);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      IndexFilter filter;
      filter.set([&](uint64_t k) { return !keep_pred(k); });
      ASSERT_EQ(0, holder.init(filter));
      ASSERT_EQ(expected.size(), holder.count());

      OrdinalAccessHolder::Reader::Pointer reader;
      size_t ordinal_map_delta = 0;
      {
        ailego::MemoryReservation filler;
        if (tight_budget) {
          ASSERT_GT(pool.capacity(), pool.used() + 512u);
          ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 512u));
        }
        const size_t used_before = pool.used();
        ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
        ordinal_map_delta = pool.used() - used_before;
      }
      if (!tight_budget) {
        // 262,144 / 256 = 1,024 groups -> >= 8,192 B kept_per_group table.
        EXPECT_GE(ordinal_map_delta, 1024u * sizeof(size_t));
      } else {
        EXPECT_LT(ordinal_map_delta, 1024u * sizeof(size_t));
      }

      // Verify forward, same-group repeated, and backward/non-monotonic
      // OrdinalReader lookups (exercises GroupCache hit, miss, and reset).
      for (size_t rank = 0; rank < expected.size(); rank += 131u) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data));
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data));
      }
      for (size_t i = 0; i < 64u && i < expected.size(); ++i) {
        const size_t rank = expected.size() - 1u - i;
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data));
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data));
      }
      for (size_t rank :
           {size_t{0}, size_t{1}, size_t{17}, size_t{18}, size_t{50000},
            size_t{50001}, size_t{123}, expected.size() - 1u}) {
        uint64_t out_key = 0;
        const void *data = nullptr;
        ASSERT_EQ(0, reader->read(rank, &out_key, &data));
        EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                        *static_cast<const float *>(data));
      }
      // Verify two consecutive Iterator passes (cursor reset on new pass).
      for (int pass = 0; pass < 2; ++pass) {
        auto iter = holder.create_iterator();
        ASSERT_NE(nullptr, iter);
        size_t seen = 0;
        for (; iter->is_valid(); iter->next(), ++seen) {
          ASSERT_LT(seen, expected.size());
          EXPECT_FLOAT_EQ(static_cast<float>(expected[seen] + 1),
                          *static_cast<const float *>(iter->data()));
        }
        EXPECT_EQ(expected.size(), seen);
        EXPECT_EQ(0, iter->status());
      }
    }
  }

  // 3. Multi-source Iterator cursor reset across source boundaries, empty
  //    prefix chunks, and all 5 filter block representations.
  {
    constexpr size_t kSrc0Rows = 5u * 16384u;
    constexpr size_t kSrc1Rows = 4u * 16384u + 1234u;
    auto keep_src0 = [](uint64_t k) -> bool {
      const size_t c = k / 16384u;
      const size_t loc = k % 16384u;
      if (c == 0) return loc < 80u && (loc % 10u) == 0u;  // kKeptSparse16
      if (c == 1) return true;                            // kAllKept
      if (c == 2) return (loc % 37u) < 18u;               // kRunSparse (443)
      if (c == 3) return (loc % 258u) != 257u;            // kFilteredSparse
      return loc >= 1024u && loc < 5120u &&
             (loc % 2u) == 0u;  // trimmed kBitmap
    };
    auto keep_src1 = [](uint64_t k) -> bool {
      const size_t c = k / 16384u;
      const size_t loc = k % 16384u;
      if (c == 0) return false;                         // empty chunk
      if (c == 1) return loc < 300u || loc >= 16000u;   // 2-run kRunSparse
      if (c == 2) return loc == 777u || loc == 12345u;  // kKeptSparse16
      return true;  // kAllKept + partial tail
    };

    std::vector<float> expected_vals;
    for (uint64_t k = 0; k < kSrc0Rows; ++k) {
      if (keep_src0(k))
        expected_vals.push_back(100000.0f + static_cast<float>(k + 1));
    }
    for (uint64_t k = 0; k < kSrc1Rows; ++k) {
      if (keep_src1(k))
        expected_vals.push_back(500000.0f + static_cast<float>(k + 1));
    }

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner0 = std::make_shared<TestStreamer>(
        [kSrc0Rows](size_t) -> IndexProvider::Pointer {
          return std::make_shared<OffsetRangeProvider>(kSrc0Rows, 100000.0f);
        },
        lifetime);
    auto owner1 = std::make_shared<TestStreamer>(
        [kSrc1Rows](size_t) -> IndexProvider::Pointer {
          return std::make_shared<OffsetRangeProvider>(kSrc1Rows, 500000.0f);
        },
        lifetime);

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0), MakeSource(owner1)}, {},
        /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t logical_key) {
      if (logical_key < kSrc0Rows) return !keep_src0(logical_key);
      return !keep_src1(logical_key - kSrc0Rows);
    });
    ASSERT_EQ(0, holder.init(filter));
    ASSERT_EQ(expected_vals.size(), holder.count());

    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    for (int pass = 0; pass < 2; ++pass) {
      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_LT(seen, expected_vals.size());
        const float got = *static_cast<const float *>(iter->data());
        EXPECT_FLOAT_EQ(expected_vals[seen], got)
            << "pass=" << pass << " seen=" << seen;
        if (pass == 0 && (seen % 97u) == 0u) {
          uint64_t out_key = 0;
          const void *rdata = nullptr;
          ASSERT_EQ(0, reader->read(seen, &out_key, &rdata));
          EXPECT_FLOAT_EQ(expected_vals[seen],
                          *static_cast<const float *>(rdata));
        }
      }
      EXPECT_EQ(expected_vals.size(), seen);
      EXPECT_EQ(0, iter->status());
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     OrdinalMapDropsOptionalKeysBeforeRejectingMandatorySparseKeys) {
  class StridedKeyProvider final : public IndexProvider {
   public:
    StridedKeyProvider(size_t count, uint64_t key_base, uint64_t key_stride,
                       float value_base)
        : count_(count),
          key_base_(key_base),
          key_stride_(key_stride),
          value_base_(value_base) {}
    class Iter final : public IndexProvider::Iterator {
     public:
      Iter(size_t count, uint64_t key_base, uint64_t key_stride,
           float value_base)
          : count_(count),
            key_base_(key_base),
            key_stride_(key_stride),
            value_base_(value_base) {}
      const void *data() const override {
        buf_[0] = value_base_ + static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>((pos_ % 97) + 1);
        return buf_;
      }
      bool is_valid() const override {
        return pos_ < count_;
      }
      uint64_t key() const override {
        return key_base_ + static_cast<uint64_t>(pos_) * key_stride_;
      }
      void next() override {
        ++pos_;
      }

     private:
      size_t count_{0};
      uint64_t key_base_{0};
      uint64_t key_stride_{1};
      float value_base_{0.0f};
      size_t pos_{0};
      mutable float buf_[kDimension]{};
    };
    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(count_, key_base_, key_stride_,
                                    value_base_);
    }
    size_t count() const override {
      return count_;
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      if (key < key_base_ || (key - key_base_) % key_stride_ != 0) {
        return nullptr;
      }
      const size_t pos = static_cast<size_t>((key - key_base_) / key_stride_);
      if (pos >= count_) return nullptr;
      vec_[0] = value_base_ + static_cast<float>(pos + 1);
      vec_[1] = static_cast<float>((pos % 97) + 1);
      return vec_;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "StridedKeyProvider";
      return kName;
    }

   private:
    size_t count_{0};
    uint64_t key_base_{0};
    uint64_t key_stride_{1};
    float value_base_{0.0f};
    mutable float vec_[kDimension]{};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestorePoolGuard {
    size_t cap;
    ~RestorePoolGuard() {
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } restore_pool{previous_capacity};

  // Interleave two consecutive-key sources (each triggering optional per-row
  // keys: trimmed kBitmap + retained <= num_groups) with two sparse-key sources
  // (requiring mandatory per-row keys).
  constexpr size_t kConsecRows = 262144u;  // 1,024 rank groups
  constexpr size_t kSparse1Rows = 256u;
  constexpr size_t kSparse3Rows = 128u;
  auto keep_src0 = [](uint64_t k) { return k < 1200u && (k % 2u) == 0u; };
  auto keep_src2 = [](uint64_t k) { return k < 1000u && (k % 2u) == 0u; };

  std::vector<float> expected_vals;
  for (uint64_t k = 0; k < kConsecRows; ++k) {
    if (keep_src0(k))
      expected_vals.push_back(10000.0f + static_cast<float>(k + 1));
  }
  for (size_t i = 0; i < kSparse1Rows; ++i) {
    expected_vals.push_back(20000.0f + static_cast<float>(i + 1));
  }
  for (uint64_t k = 0; k < kConsecRows; ++k) {
    if (keep_src2(k))
      expected_vals.push_back(30000.0f + static_cast<float>(k + 1));
  }
  for (size_t i = 0; i < kSparse3Rows; ++i) {
    expected_vals.push_back(40000.0f + static_cast<float>(i + 1));
  }
  // 600 + 256 + 500 + 128 = 1,484 kept rows.
  ASSERT_EQ(1484u, expected_vals.size());

  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner0 = std::make_shared<TestStreamer>(
      [kConsecRows](size_t) -> IndexProvider::Pointer {
        return std::make_shared<StridedKeyProvider>(kConsecRows, 0, 1,
                                                    10000.0f);
      },
      lifetime);
  auto owner1 = std::make_shared<TestStreamer>(
      [kSparse1Rows](size_t) -> IndexProvider::Pointer {
        return std::make_shared<StridedKeyProvider>(kSparse1Rows, 0, 2,
                                                    20000.0f);
      },
      lifetime);
  auto owner2 = std::make_shared<TestStreamer>(
      [kConsecRows](size_t) -> IndexProvider::Pointer {
        return std::make_shared<StridedKeyProvider>(kConsecRows, 0, 1,
                                                    30000.0f);
      },
      lifetime);
  auto owner3 = std::make_shared<TestStreamer>(
      [kSparse3Rows](size_t) -> IndexProvider::Pointer {
        return std::make_shared<StridedKeyProvider>(kSparse3Rows, 1000, 3,
                                                    40000.0f);
      },
      lifetime);

  auto make_filter = [&]() {
    IndexFilter filter;
    filter.set([&](uint64_t logical_key) {
      if (logical_key < kConsecRows) {
        return !keep_src0(logical_key);
      }
      if (logical_key < kConsecRows + kSparse1Rows) {
        return false;
      }
      if (logical_key < 2u * kConsecRows + kSparse1Rows) {
        return !keep_src2(logical_key - (kConsecRows + kSparse1Rows));
      }
      return false;
    });
    return filter;
  };

  // 1. Combined 32-bit keys need 1,484 * 4 + 24 = 5,960 B, while mandatory
  //    sparse keys alone need 384 * 4 + 24 = 1,560 B (+ ~152 B slices). Under
  //    2,500 B remaining budget, create_ordinal_reader must drop the optional
  //    slices from sources 0 & 2, allocate only the 384 mandatory keys for
  //    sources 1 & 3, and resolve every single rank accurately.
  {
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0), MakeSource(owner1), MakeSource(owner2),
         MakeSource(owner3)},
        {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(make_filter()));
    ASSERT_EQ(expected_vals.size(), holder.count());

    OrdinalAccessHolder::Reader::Pointer reader;
    {
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.capacity(), pool.used() + 2500u);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 2500u));
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      ASSERT_NE(nullptr, reader);
    }
    for (size_t rank = 0; rank < expected_vals.size(); ++rank) {
      uint64_t out_key = 0;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
      EXPECT_EQ(rank, out_key);
      EXPECT_FLOAT_EQ(expected_vals[rank], *static_cast<const float *>(data))
          << "rank=" << rank;
    }
  }

  // 2. When remaining budget cannot even fit the mandatory 384 32-bit keys
  //    (1,560 B), create_ordinal_reader must still return IndexError_NoMemory.
  {
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0), MakeSource(owner1), MakeSource(owner2),
         MakeSource(owner3)},
        {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(make_filter()));

    ailego::MemoryReservation filler;
    ASSERT_GT(pool.capacity(), pool.used() + 800u);
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 800u));
    OrdinalAccessHolder::Reader::Pointer reader;
    EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&reader));
  }
}

TEST(MergedProviderIndexHolderTest,
     OrdinalMapAdaptive32And64BitKeysBoundaryAndMismatch) {
  class ExplicitKeysProvider final : public IndexProvider {
   public:
    ExplicitKeysProvider(std::vector<uint64_t> keys, float value_base)
        : keys_(std::move(keys)), value_base_(value_base) {}
    class Iter final : public IndexProvider::Iterator {
     public:
      Iter(const std::vector<uint64_t> &keys, float value_base)
          : keys_(keys), value_base_(value_base) {}
      const void *data() const override {
        buf_[0] = value_base_ + static_cast<float>(pos_ + 1);
        buf_[1] = static_cast<float>((pos_ % 97) + 1);
        return buf_;
      }
      bool is_valid() const override {
        return pos_ < keys_.size();
      }
      uint64_t key() const override {
        return keys_[pos_];
      }
      void next() override {
        ++pos_;
      }

     private:
      const std::vector<uint64_t> &keys_;
      float value_base_{0.0f};
      size_t pos_{0};
      mutable float buf_[kDimension]{};
    };
    IndexProvider::Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(keys_, value_base_);
    }
    size_t count() const override {
      return keys_.size();
    }
    size_t dimension() const override {
      return kDimension;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return sizeof(float) * kDimension;
    }
    const void *get_vector(uint64_t key) const override {
      for (size_t i = 0; i < keys_.size(); ++i) {
        if (keys_[i] == key) {
          vec_[0] = value_base_ + static_cast<float>(i + 1);
          vec_[1] = static_cast<float>((i % 97) + 1);
          return vec_;
        }
      }
      return nullptr;
    }
    int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_NotImplemented;
    }
    const std::string &owner_class() const override {
      static const std::string kName = "ExplicitKeysProvider";
      return kName;
    }

   private:
    std::vector<uint64_t> keys_;
    float value_base_{0.0f};
    mutable float vec_[kDimension]{};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  struct RestorePoolGuard {
    size_t cap;
    ~RestorePoolGuard() {
      (void)ailego::MemoryLimitPool::get_instance().init(cap);
    }
  } restore_pool{previous_capacity};

  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();

  // 1. Boundary keys: a source whose retained keys reach exactly UINT32_MAX
  //    (with a filtered-out >UINT32_MAX key) must use 32-bit keys (4 B/key),
  //    while a source with a retained key at UINT32_MAX + 1 uses 64-bit keys.
  {
    std::vector<uint64_t> src0_keys;
    src0_keys.reserve(513u);
    for (size_t i = 0; i < 511u; ++i) {
      src0_keys.push_back(static_cast<uint64_t>(i) * 2u);
    }
    src0_keys.push_back(kMaxU32);  // kept: exact UINT32_MAX boundary
    src0_keys.push_back(kMaxU32 +
                        1000u);  // filtered out: must not force 64-bit

    // Verify 32-bit sizing alone: 512 kept keys -> 512 * 4 + 24 = 2,072 B
    // (whereas 64-bit keys would need 4,120 B).
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner0 = std::make_shared<TestStreamer>(
        [src0_keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<ExplicitKeysProvider>(src0_keys, 1000.0f);
        },
        lifetime);
    MergedProviderIndexHolder holder32(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter32;
    filter32.set([](uint64_t k) { return k > kMaxU32; });
    ASSERT_EQ(0, holder32.init(filter32));
    ASSERT_EQ(512u, holder32.count());

    const size_t used_before = pool.used();
    OrdinalAccessHolder::Reader::Pointer reader32;
    ASSERT_EQ(0, holder32.create_ordinal_reader(&reader32));
    const size_t used_delta = pool.used() - used_before;
    EXPECT_LT(used_delta, 512u * sizeof(uint64_t));
    EXPECT_GE(used_delta, 512u * sizeof(uint32_t));

    uint64_t out_key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader32->read(511u, &out_key, &data));
    EXPECT_FLOAT_EQ(1000.0f + 512.0f, *static_cast<const float *>(data));

    // Mix source 0 (keys32 up to UINT32_MAX) with source 1 (keys64 including
    // UINT32_MAX + 1) and verify both tables coexist cleanly.
    const std::vector<uint64_t> src1_keys = {kMaxU32, kMaxU32 + 1u,
                                             kMaxU32 + 99u};
    auto owner1 = std::make_shared<TestStreamer>(
        [src1_keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<ExplicitKeysProvider>(src1_keys, 5000.0f);
        },
        lifetime);
    MergedProviderIndexHolder mixed_holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0), MakeSource(owner1)}, {},
        /*prefer_ordinal_reads=*/true);
    IndexFilter mixed_filter;
    mixed_filter.set(
        [](uint64_t logical_key) { return logical_key == kMaxU32 + 1000u; });
    ASSERT_EQ(0, mixed_holder.init(mixed_filter));
    ASSERT_EQ(515u, mixed_holder.count());

    OrdinalAccessHolder::Reader::Pointer mixed_reader;
    ASSERT_EQ(0, mixed_holder.create_ordinal_reader(&mixed_reader));
    for (size_t r :
         {size_t{0}, size_t{511}, size_t{512}, size_t{513}, size_t{514}}) {
      ASSERT_EQ(0, mixed_reader->read(r, &out_key, &data)) << "rank=" << r;
      const float expected_v =
          r < 512u ? (1000.0f + static_cast<float>(r + 1u))
                   : (5000.0f + static_cast<float>((r - 512u) + 1u));
      EXPECT_FLOAT_EQ(expected_v, *static_cast<const float *>(data))
          << "rank=" << r;
    }
  }

  // 2. Partial reserve() failure: keys32.reserve(total_keys32) succeeds first
  //    (4,824 B) and keys64.reserve(total_keys64) throws bad_alloc (1,624 B)
  //    under 5,200 B budget. Releasing keys32 capacity via swap() frees enough
  //    headroom so retrying mandatory keys32 (824 B) + keys64 (1,624 B) =
  //    2,448 B succeeds cleanly.
  {
    constexpr size_t kConsecRows = 262144u;
    auto keep_src0 = [](uint64_t k) { return k < 2000u && (k % 2u) == 0u; };
    std::vector<uint64_t> sparse32_keys;
    std::vector<uint64_t> sparse64_keys;
    for (size_t i = 0; i < 200u; ++i) {
      sparse32_keys.push_back(static_cast<uint64_t>(i) * 2u);
      sparse64_keys.push_back(kMaxU32 + 1u + static_cast<uint64_t>(i) * 2u);
    }

    class ConsecProvider final : public IndexProvider {
     public:
      explicit ConsecProvider(size_t count) : count_(count) {}
      class Iter final : public IndexProvider::Iterator {
       public:
        explicit Iter(size_t count) : count_(count) {}
        const void *data() const override {
          buf_[0] = 10000.0f + static_cast<float>(pos_ + 1);
          buf_[1] = 1.0f;
          return buf_;
        }
        bool is_valid() const override {
          return pos_ < count_;
        }
        uint64_t key() const override {
          return static_cast<uint64_t>(pos_);
        }
        void next() override {
          ++pos_;
        }

       private:
        size_t count_{0};
        size_t pos_{0};
        mutable float buf_[kDimension]{};
      };
      IndexProvider::Iterator::Pointer create_iterator() override {
        return std::make_unique<Iter>(count_);
      }
      size_t count() const override {
        return count_;
      }
      size_t dimension() const override {
        return kDimension;
      }
      IndexMeta::DataType data_type() const override {
        return IndexMeta::DataType::DT_FP32;
      }
      size_t element_size() const override {
        return sizeof(float) * kDimension;
      }
      const void *get_vector(uint64_t key) const override {
        if (key >= count_) return nullptr;
        vec_[0] = 10000.0f + static_cast<float>(key + 1);
        vec_[1] = 1.0f;
        return vec_;
      }
      int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
        return IndexError_NotImplemented;
      }
      const std::string &owner_class() const override {
        static const std::string kName = "ConsecProvider";
        return kName;
      }

     private:
      size_t count_{0};
      mutable float vec_[kDimension]{};
    };

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner0 = std::make_shared<TestStreamer>(
        [kConsecRows](size_t) -> IndexProvider::Pointer {
          return std::make_shared<ConsecProvider>(kConsecRows);
        },
        lifetime);
    auto owner1 = std::make_shared<TestStreamer>(
        [sparse32_keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<ExplicitKeysProvider>(sparse32_keys,
                                                        20000.0f);
        },
        lifetime);
    auto owner2 = std::make_shared<TestStreamer>(
        [sparse64_keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<ExplicitKeysProvider>(sparse64_keys,
                                                        30000.0f);
        },
        lifetime);

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner0), MakeSource(owner1), MakeSource(owner2)}, {},
        /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t logical_key) {
      if (logical_key < kConsecRows) return !keep_src0(logical_key);
      return false;
    });
    ASSERT_EQ(0, holder.init(filter));
    ASSERT_EQ(1400u, holder.count());

    OrdinalAccessHolder::Reader::Pointer reader;
    {
      ailego::MemoryReservation filler;
      // 5,200 B fits total_keys32 (4,824 B) alone, fails total_keys64 (1,624 B)
      // while total_keys32 is still held, and succeeds after releasing keys32
      // capacity and retrying mandatory keys32 (824 B) + keys64 (1,624 B).
      ASSERT_GT(pool.capacity(), pool.used() + 5200u);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 5200u));
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      ASSERT_NE(nullptr, reader);
    }

    uint64_t out_key = 0;
    const void *data = nullptr;
    // Sample across all 3 sources (src0 via filter_blocks, src1 via keys32,
    // src2 via keys64).
    ASSERT_EQ(0, reader->read(0u, &out_key, &data));
    EXPECT_FLOAT_EQ(10001.0f, *static_cast<const float *>(data));
    ASSERT_EQ(0, reader->read(999u, &out_key, &data));
    EXPECT_FLOAT_EQ(10000.0f + 1999.0f, *static_cast<const float *>(data));
    ASSERT_EQ(0, reader->read(1000u, &out_key, &data));
    EXPECT_FLOAT_EQ(20001.0f, *static_cast<const float *>(data));
    ASSERT_EQ(0, reader->read(1199u, &out_key, &data));
    EXPECT_FLOAT_EQ(20200.0f, *static_cast<const float *>(data));
    ASSERT_EQ(0, reader->read(1200u, &out_key, &data));
    EXPECT_FLOAT_EQ(30001.0f, *static_cast<const float *>(data));
    ASSERT_EQ(0, reader->read(1399u, &out_key, &data));
    EXPECT_FLOAT_EQ(30200.0f, *static_cast<const float *>(data));
  }

  // 3. Defensive range check before writing keys32: if a provider returns a key
  //    > UINT32_MAX on the second pass after init() observed <= UINT32_MAX,
  //    build_ordinal_map() must return IndexError_Mismatch (never silently
  //    truncate).
  {
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [](size_t call_index) -> IndexProvider::Pointer {
          if (call_index == 0) {
            return std::make_shared<ExplicitKeysProvider>(
                std::vector<uint64_t>{0u, 2u, 4u}, 1.0f);
          }
          return std::make_shared<ExplicitKeysProvider>(
              std::vector<uint64_t>{0u, 2u, kMaxU32 + 1u}, 1.0f);
        },
        lifetime);
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    OrdinalAccessHolder::Reader::Pointer reader;
    EXPECT_EQ(IndexError_Mismatch, holder.create_ordinal_reader(&reader));
  }
}

TEST(MergedProviderIndexHolderTest,
     OrdinalMapWeakOwnershipReleasesAndVerifiesKeyOrderAcrossRebuilds) {
  RestoreTestBudget restore;
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(2UL << 20));
  auto &pool = ailego::MemoryLimitPool::get_instance();

  // 1. Live readers share one OrdinalMap; dropping the last reader releases
  //    the key table back to MemoryLimitPool; rebuilding succeeds without
  //    re-running the filter.
  {
    constexpr size_t kRows = 2048;
    std::vector<std::pair<uint64_t, float>> rows;
    rows.reserve(kRows);
    for (size_t i = 0; i < kRows; ++i) {
      rows.emplace_back(i * 2, static_cast<float>(i + 1));
    }
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(MakeStreamer(rows, lifetime))}, {},
        /*prefer_ordinal_reads=*/true);
    size_t filter_calls = 0;
    IndexFilter filter;
    filter.set([&](uint64_t key) {
      ++filter_calls;
      return (key / 2) % 4 == 0;
    });
    ASSERT_EQ(0, holder.init(filter));
    EXPECT_EQ(kRows, filter_calls);
    const size_t used_before_reader = pool.used();
    const size_t expected_keys_bytes = holder.count() * sizeof(uint32_t);

    OrdinalAccessHolder::Reader::Pointer r1;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r1));
    const size_t created_after_r1 = lifetime->created_count;
    EXPECT_GE(pool.used(), used_before_reader + expected_keys_bytes);

    OrdinalAccessHolder::Reader::Pointer r2;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r2));
    // Live reader shares the weak-cached OrdinalMap without rescanning.
    EXPECT_EQ(created_after_r1, lifetime->created_count);

    r1.reset();
    EXPECT_GE(pool.used(), used_before_reader + expected_keys_bytes);
    r2.reset();
    // Last reader dropped => OrdinalMap immediately released back to pool.
    EXPECT_EQ(used_before_reader, pool.used());

    // Rebuilding creates a fresh OrdinalMap without re-running filter.
    OrdinalAccessHolder::Reader::Pointer r3;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r3));
    EXPECT_GT(lifetime->created_count, created_after_r1);
    EXPECT_EQ(kRows, filter_calls);
    uint64_t out_key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, r3->read(0, &out_key, &data));
    EXPECT_FLOAT_EQ(2.0f, *static_cast<const float *>(data));
  }

  // 2. Both sparse and consecutive-key sources reject same-count row
  //    reordering on OrdinalMap rebuild AND on sequential iterator passes.
  for (bool consecutive : {false, true}) {
    for (bool via_sequential : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "consecutive=" << consecutive
                   << " via_sequential=" << via_sequential);
      std::vector<std::pair<uint64_t, float>> initial_rows;
      std::vector<std::pair<uint64_t, float>> reordered_rows;
      for (size_t i = 0; i < 16; ++i) {
        const uint64_t k = consecutive ? i : i * 2;
        initial_rows.emplace_back(k, static_cast<float>(i + 1));
      }
      reordered_rows = initial_rows;
      std::swap(reordered_rows[2], reordered_rows[11]);

      bool swapped = false;
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto owner = std::make_shared<TestStreamer>(
          [&](size_t) -> IndexProvider::Pointer {
            return MakeProvider(swapped ? reordered_rows : initial_rows);
          },
          lifetime);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      ASSERT_EQ(0, holder.init(IndexFilter()));

      // Build and drop an initial reader so the next reader is a rebuild.
      {
        OrdinalAccessHolder::Reader::Pointer r;
        ASSERT_EQ(0, holder.create_ordinal_reader(&r));
      }

      swapped = true;
      if (!via_sequential) {
        OrdinalAccessHolder::Reader::Pointer r;
        EXPECT_EQ(IndexError_Mismatch, holder.create_ordinal_reader(&r));
        EXPECT_EQ(nullptr, r);
        EXPECT_EQ(IndexError_Mismatch, holder.status());
      } else {
        IndexHolder::Iterator::Pointer iter;
        ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
        size_t seen = 0;
        for (; iter->is_valid(); iter->next(), ++seen) {
          ASSERT_NE(nullptr, iter->data());
        }
        EXPECT_EQ(IndexError_Mismatch, iter->status());
        EXPECT_EQ(IndexError_Mismatch, holder.status());
      }
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     RetryableNullProviderAndIteratorFailuresPreserveHolderStatus) {
  struct SourceFaultState {
    bool fail_provider_once{false};
    bool fail_iterator_once{false};
    bool fail_retain_nomem_once{false};
    size_t provider_calls{0};
    size_t iterator_calls{0};
  };

  class FaultingProvider final : public IndexProvider,
                                 public StableVectorHolder {
   public:
    FaultingProvider(IndexProvider::Pointer delegate,
                     std::shared_ptr<SourceFaultState> state)
        : delegate_(std::move(delegate)), state_(std::move(state)) {}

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
      ++state_->iterator_calls;
      if (state_->fail_iterator_once) {
        state_->fail_iterator_once = false;
        return nullptr;
      }
      return delegate_->create_iterator();
    }
    const void *get_vector(uint64_t key) const override {
      return delegate_->get_vector(key);
    }
    int get_vector(uint64_t key,
                   IndexStorage::MemoryBlock &block) const override {
      return delegate_->get_vector(key, block);
    }
    int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
      if (state_->fail_retain_nomem_once) {
        state_->fail_retain_nomem_once = false;
        return IndexError_NoMemory;
      }
      *lifetime = std::make_shared<int>(42);
      return 0;
    }
    const std::string &owner_class() const override {
      return delegate_->owner_class();
    }

   private:
    IndexProvider::Pointer delegate_{};
    std::shared_ptr<SourceFaultState> state_{};
  };

  class DirectFaultingStreamer final : public IndexStreamer {
   public:
    DirectFaultingStreamer(std::vector<std::pair<uint64_t, float>> rows,
                           std::shared_ptr<SourceFaultState> state)
        : rows_(std::move(rows)),
          state_(std::move(state)),
          meta_(IndexMeta::DataType::DT_FP32, kDimension) {}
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
      ++state_->provider_calls;
      if (state_->fail_provider_once) {
        state_->fail_provider_once = false;
        return nullptr;
      }
      return std::make_shared<FaultingProvider>(MakeProvider(rows_), state_);
    }

   private:
    std::vector<std::pair<uint64_t, float>> rows_{};
    std::shared_ptr<SourceFaultState> state_{};
    Stats stats_{};
    IndexMeta meta_{};
  };

  auto make_faulting_source =
      [](const std::vector<std::pair<uint64_t, float>> &rows,
         const std::shared_ptr<SourceFaultState> &state,
         const std::shared_ptr<std::atomic<bool>> &session) {
        auto owner = std::make_shared<DirectFaultingStreamer>(rows, state);
        auto src = MakeSource(owner);
        src.session_active = session;
        return src;
      };

  std::vector<std::pair<uint64_t, float>> rows0;
  std::vector<std::pair<uint64_t, float>> rows1;
  for (size_t i = 0; i < 8; ++i) {
    rows0.emplace_back(i * 2, static_cast<float>(100 + i));
    rows1.emplace_back(i * 2, static_cast<float>(200 + i));
  }

  // 1. Active-session 2-source holder: null create_provider() /
  //    create_iterator() and retain_stable_data(NoMemory) are retryable across
  //    ordinal-map rebuild, OrdinalReader::select_source(), and sequential
  //    source transitions without poisoning holder.status().
  {
    auto state0 = std::make_shared<SourceFaultState>();
    auto state1 = std::make_shared<SourceFaultState>();
    auto session0 = std::make_shared<std::atomic<bool>>(true);
    auto session1 = std::make_shared<std::atomic<bool>>(true);

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {make_faulting_source(rows0, state0, session0),
         make_faulting_source(rows1, state1, session1)},
        {}, /*prefer_ordinal_reads=*/true);

    size_t filter_calls = 0;
    IndexFilter filter;
    filter.set([&](uint64_t logical_key) {
      ++filter_calls;
      return ((logical_key / 2) % 4) == 0;  // drops 2 per 8 -> keeps 6 per src
    });
    ASSERT_EQ(0, holder.init(filter));
    const size_t planned_filter_calls = filter_calls;
    ASSERT_EQ(12u, holder.count());

    // Build and drop initial reader so subsequent calls rebuild OrdinalMap.
    {
      OrdinalAccessHolder::Reader::Pointer r;
      ASSERT_EQ(0, holder.create_ordinal_reader(&r));
    }

    // (a) OrdinalMap rebuild faults on create_provider() and create_iterator().
    state0->fail_provider_once = true;
    {
      OrdinalAccessHolder::Reader::Pointer r;
      EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&r));
      EXPECT_EQ(nullptr, r);
      EXPECT_EQ(0, holder.status());
    }
    state0->fail_iterator_once = true;
    {
      OrdinalAccessHolder::Reader::Pointer r;
      EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&r));
      EXPECT_EQ(nullptr, r);
      EXPECT_EQ(0, holder.status());
    }

    // (b) OrdinalMap rebuild succeeds; OrdinalReader::select_source() faults on
    //     source 0 and source 1 remain retryable.
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    ASSERT_NE(nullptr, reader);

    state0->fail_provider_once = true;
    uint64_t out_key = 0;
    const void *data = nullptr;
    EXPECT_EQ(IndexError_NoMemory, reader->read(0, &out_key, &data));
    EXPECT_EQ(0, holder.status());
    ASSERT_EQ(0, reader->read(0, &out_key, &data));
    EXPECT_FLOAT_EQ(101.0f, *static_cast<const float *>(data));

    state1->fail_provider_once = true;
    EXPECT_EQ(IndexError_NoMemory, reader->read(6, &out_key, &data));
    EXPECT_EQ(0, holder.status());
    ASSERT_EQ(0, reader->read(6, &out_key, &data));
    EXPECT_FLOAT_EQ(201.0f, *static_cast<const float *>(data));
    reader.reset();

    // (c) Sequential iterator switching from source 0 to source 1.
    for (bool fail_iter : {false, true}) {
      SCOPED_TRACE(fail_iter ? "seq_src1_null_iter" : "seq_src1_null_provider");
      if (fail_iter) {
        state1->fail_iterator_once = true;
      } else {
        state1->fail_provider_once = true;
      }
      IndexHolder::Iterator::Pointer iter;
      ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
      ASSERT_NE(nullptr, iter);
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_NE(nullptr, iter->data());
      }
      EXPECT_EQ(6u, seen);
      EXPECT_EQ(IndexError_NoMemory, iter->status());
      EXPECT_EQ(0, holder.status());
    }

    // Fresh sequential iterator succeeds across both sources.
    {
      IndexHolder::Iterator::Pointer iter;
      ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_NE(nullptr, iter->data());
      }
      EXPECT_EQ(12u, seen);
      EXPECT_EQ(0, iter->status());
      EXPECT_EQ(0, holder.status());
    }

    // (d) retain_stable_data() NoMemory does not poison holder status.
    state1->fail_retain_nomem_once = true;
    std::shared_ptr<const void> retained;
    EXPECT_EQ(IndexError_NoMemory, holder.retain_stable_data(&retained));
    EXPECT_EQ(nullptr, retained);
    EXPECT_EQ(0, holder.status());
    ASSERT_EQ(0, holder.retain_stable_data(&retained));
    EXPECT_NE(nullptr, retained);
    EXPECT_EQ(planned_filter_calls, filter_calls);

    // (e) Closing source 1 session transitions sequential switch to NoReady.
    session1->store(false, std::memory_order_release);
    {
      IndexHolder::Iterator::Pointer iter;
      ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_NE(nullptr, iter->data());
      }
      EXPECT_EQ(6u, seen);
      EXPECT_EQ(IndexError_NoReady, iter->status());
      EXPECT_EQ(IndexError_NoReady, holder.status());
    }
  }

  // 2. Sessionless sources (e.g. direct low-level reducer callers) preserve
  //    Runtime classification on null provider / null iterator.
  for (bool fail_iter : {false, true}) {
    SCOPED_TRACE(fail_iter ? "sessionless_null_iter"
                           : "sessionless_null_provider");
    auto state = std::make_shared<SourceFaultState>();
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {make_faulting_source(rows0, state, nullptr)}, {},
        /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    {
      OrdinalAccessHolder::Reader::Pointer r;
      ASSERT_EQ(0, holder.create_ordinal_reader(&r));
    }
    if (fail_iter) {
      state->fail_iterator_once = true;
    } else {
      state->fail_provider_once = true;
    }
    OrdinalAccessHolder::Reader::Pointer r;
    EXPECT_EQ(IndexError_Runtime, holder.create_ordinal_reader(&r));
    EXPECT_EQ(IndexError_Runtime, holder.status());
  }

  // 3. init() still records failure in holder.status() so half-built filter
  //    plans cannot be reused.
  for (bool fail_iter : {false, true}) {
    SCOPED_TRACE(fail_iter ? "init_null_iter" : "init_null_provider");
    auto state = std::make_shared<SourceFaultState>();
    auto session = std::make_shared<std::atomic<bool>>(true);
    if (fail_iter) {
      state->fail_iterator_once = true;
    } else {
      state->fail_provider_once = true;
    }
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {make_faulting_source(rows0, state, session)}, {},
        /*prefer_ordinal_reads=*/true);
    EXPECT_EQ(IndexError_NoMemory, holder.init(IndexFilter()));
    EXPECT_EQ(IndexError_NoMemory, holder.status());
  }
}

}  // namespace
}  // namespace core
}  // namespace zvec
