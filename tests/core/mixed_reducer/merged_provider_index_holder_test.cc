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
  size_t data_reads{0};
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
      ++failure_->data_reads;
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
     FilterIsNotRetainedAfterInitAndKeepBitsDriveRetries) {
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner = MakeStreamer({{0, 10.0f}, {5, 15.0f}, {9, 19.0f}}, lifetime);
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(owner));

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources), {}, /*prefer_ordinal_reads=*/true);

  std::weak_ptr<int> filter_capture;
  size_t filter_calls = 0;
  {
    auto token = std::make_shared<int>(42);
    filter_capture = token;
    IndexFilter filter;
    filter.set([token, &filter_calls](uint64_t key) {
      ++filter_calls;
      return key == 5;
    });
    ASSERT_EQ(0, holder.init(filter));
  }
  // Caller's filter closure and captures must be released once init() returns.
  EXPECT_TRUE(filter_capture.expired());
  EXPECT_EQ(3u, filter_calls);
  ASSERT_EQ(2u, holder.count());

  IndexHolder::Iterator::Pointer iter;
  ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
  ASSERT_NE(nullptr, iter);
  ASSERT_TRUE(iter->is_valid());
  EXPECT_FLOAT_EQ(10.0f, static_cast<const float *>(iter->data())[0]);
  iter->next();
  ASSERT_TRUE(iter->is_valid());
  EXPECT_FLOAT_EQ(19.0f, static_cast<const float *>(iter->data())[0]);
  iter->next();
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
  iter.reset();

  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  uint64_t key = 0;
  const void *data = nullptr;
  ASSERT_EQ(0, reader->read(0, &key, &data));
  EXPECT_EQ(0u, key);
  EXPECT_FLOAT_EQ(10.0f, *static_cast<const float *>(data));
  ASSERT_EQ(0, reader->read(1, &key, &data));
  EXPECT_EQ(1u, key);
  EXPECT_FLOAT_EQ(19.0f, *static_cast<const float *>(data));
  EXPECT_EQ(3u, filter_calls);
  EXPECT_EQ(0, holder.status());
}

TEST(MergedProviderIndexHolderTest,
     TransientBusyLeavesHolderRetryableAcrossAllReadPaths) {
  struct BusyState {
    bool busy_iter{false};
    bool busy_get_vector{false};
    size_t extra_count{0};
  };
  struct TransientBusyProvider final
      : public MultiPassIndexProvider<IndexMeta::DataType::DT_FP32> {
    explicit TransientBusyProvider(std::shared_ptr<BusyState> state)
        : MultiPassIndexProvider(kDimension), state_(std::move(state)) {
      const size_t n = 3 + state_->extra_count;
      for (size_t i = 0; i < n; ++i) {
        ailego::NumericalVector<float> v(kDimension);
        v[0] = static_cast<float>(i * 10);
        v[1] = static_cast<float>(i * 10 + 1);
        // Non-sequential keys so build_ordinal_map() is exercised.
        EXPECT_TRUE(this->emplace(i * 5 + 1, std::move(v)));
      }
    }
    struct BusyIterator final : public IndexHolder::Iterator {
      BusyIterator(IndexHolder::Iterator::Pointer inner, bool fail_busy)
          : inner_(std::move(inner)), fail_busy_(fail_busy) {}
      bool is_valid() const override {
        return !fail_busy_ && inner_->is_valid();
      }
      const void *data() const override {
        return fail_busy_ ? nullptr : inner_->data();
      }
      uint64_t key() const override {
        return fail_busy_ ? std::numeric_limits<uint64_t>::max()
                          : inner_->key();
      }
      void next() override {
        if (!fail_busy_) inner_->next();
      }
      int status() const override {
        return fail_busy_ ? IndexError_Busy : inner_->status();
      }
      IndexHolder::Iterator::Pointer inner_;
      bool fail_busy_{false};
    };
    IndexHolder::Iterator::Pointer create_iterator() override {
      return std::make_unique<BusyIterator>(
          MultiPassIndexProvider::create_iterator(), state_->busy_iter);
    }
    int get_vector(const uint64_t key,
                   IndexStorage::MemoryBlock &block) const override {
      if (state_->busy_get_vector) return IndexError_Busy;
      const void *ptr = MultiPassIndexProvider::get_vector(key);
      if (!ptr) return IndexError_NoExist;
      block.reset(const_cast<void *>(ptr));
      return 0;
    }
    std::shared_ptr<BusyState> state_;
  };

  auto state = std::make_shared<BusyState>();
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto owner = std::make_shared<TestStreamer>(
      [state](size_t) {
        return std::make_shared<TransientBusyProvider>(state);
      },
      lifetime);
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.emplace_back(MakeSource(owner));

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      std::move(sources), {}, /*prefer_ordinal_reads=*/true);
  ASSERT_EQ(0, holder.init(IndexFilter()));
  ASSERT_EQ(3u, holder.count());

  // 1) Transient Busy during build_ordinal_map() must return Busy without
  // poisoning holder.status(), allowing create_ordinal_reader() retry to succeed.
  state->busy_iter = true;
  OrdinalAccessHolder::Reader::Pointer reader;
  EXPECT_EQ(IndexError_Busy, holder.create_ordinal_reader(&reader));
  EXPECT_EQ(0, holder.status());
  EXPECT_EQ(nullptr, reader);

  state->busy_iter = false;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  ASSERT_NE(nullptr, reader);

  // 2) Transient Busy during OrdinalReader::read() must return Busy without
  // poisoning holder.status(), allowing retry to succeed.
  state->busy_get_vector = true;
  uint64_t key = 0;
  const void *vec = nullptr;
  EXPECT_EQ(IndexError_Busy, reader->read(1, &key, &vec));
  EXPECT_EQ(0, holder.status());

  state->busy_get_vector = false;
  ASSERT_EQ(0, reader->read(1, &key, &vec));
  EXPECT_EQ(1u, key);
  ASSERT_NE(nullptr, vec);
  EXPECT_FLOAT_EQ(10.0f, static_cast<const float *>(vec)[0]);
  reader.reset();

  // 3) Transient Busy during sequential create_iterator() must report Busy on
  // that iterator without poisoning holder.status(), so a fresh iterator succeeds.
  state->busy_iter = true;
  auto busy_iter = holder.create_iterator();
  ASSERT_NE(nullptr, busy_iter);
  EXPECT_FALSE(busy_iter->is_valid());
  EXPECT_EQ(IndexError_Busy, busy_iter->status());
  EXPECT_EQ(0, holder.status());
  busy_iter.reset();

  state->busy_iter = false;
  auto ok_iter = holder.create_iterator();
  ASSERT_NE(nullptr, ok_iter);
  ASSERT_TRUE(ok_iter->is_valid());
  EXPECT_FLOAT_EQ(0.0f, static_cast<const float *>(ok_iter->data())[0]);
  ok_iter.reset();

  // 4) Source count mutation (version mismatch) MUST still permanently fail.
  state->extra_count = 1;
  auto bad_iter = holder.create_iterator();
  ASSERT_NE(nullptr, bad_iter);
  EXPECT_FALSE(bad_iter->is_valid());
  EXPECT_EQ(IndexError_Mismatch, holder.status());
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

  testing::merged_iterator_create_failures() = 1;
  IndexHolder::Iterator::Pointer iter;
  EXPECT_EQ(IndexError_NoMemory, CreateHolderIterator(&holder, &iter));
  EXPECT_EQ(0, holder.status());

  failure->enabled = true;
  ASSERT_EQ(0, CreateHolderIterator(&holder, &iter));
  EXPECT_NE(nullptr, iter->data());
  iter->next();
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_EQ(IndexError_NoMemory, iter->status());
  iter.reset();
  EXPECT_EQ(0, holder.status());

  failure->enabled = false;
  EXPECT_EQ((std::vector<std::pair<uint64_t, float>>{
                {0, 0.0F}, {1, 1.0F}, {2, 2.0F}}),
            ReadAll(&holder));
}

TEST(MergedProviderIndexHolderTest,
     PqSamplingSkipsUnselectedVectorReadsAndPropagatesSelectedError) {
  static constexpr size_t kTotal = 200;
  static constexpr size_t kLimit = 16;
  static constexpr size_t kVecBytes = kDimension * sizeof(float);
  auto failure = std::make_shared<IteratorReadFailure>();
  failure->operation = IteratorFailureOperation::kData;
  failure->enabled = false;
  failure->error = IndexError_ReadData;

  auto source = MakeSource(MakeFailingIteratorStreamer(failure, kTotal));
  auto holder = std::make_shared<MergedProviderIndexHolder>(
      source.provider_meta,
      std::vector<MergedProviderIndexHolder::Source>{source});
  ASSERT_EQ(0, holder->init({}));
  EXPECT_EQ(1u, failure->data_reads);
  failure->data_reads = 0;

  std::vector<uint8_t> sampled;
  ASSERT_EQ(0, turbo::CollectPqTrainingSamplesStatus(holder, kLimit, kVecBytes,
                                                     &sampled));
  EXPECT_EQ(kLimit, failure->data_reads);
  ASSERT_EQ(kLimit * kVecBytes, sampled.size());

  float v[kDimension] = {};
  std::memcpy(v, sampled.data() + (kLimit / 2) * kVecBytes, kVecBytes);
  failure->data_reads = 0;
  failure->enabled = true;
  failure->ordinal = static_cast<size_t>(v[0]);
  std::vector<uint8_t> failed_samples;
  EXPECT_EQ(IndexError_ReadData,
            turbo::CollectPqTrainingSamplesStatus(holder, kLimit, kVecBytes,
                                                  &failed_samples));
  EXPECT_TRUE(failed_samples.empty());
  EXPECT_LE(failure->data_reads, kLimit);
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
  ASSERT_EQ(0, reducer->feed_streamer_with_reformer(MakeStreamer({{0, 1.0F}}),
                                                    nullptr));
  auto *typed = dynamic_cast<LegacyThreeArgStreamerReducer *>(reducer.get());
  ASSERT_NE(nullptr, typed);
  EXPECT_EQ(1u, typed->fed_count());
}

struct RestoreMemoryPoolGuard {
  size_t capacity{ailego::MemoryLimitPool::get_instance().capacity()};
  ~RestoreMemoryPoolGuard() {
    (void)ailego::MemoryLimitPool::get_instance().init(capacity);
  }
};

class SyntheticKeyProvider final : public IndexProvider {
 public:
  SyntheticKeyProvider(size_t count, float value_base = 0.0f,
                       uint64_t key_base = 0, uint64_t key_stride = 1)
      : count_(count),
        value_base_(value_base),
        key_base_(key_base),
        key_stride_(key_stride) {}

  SyntheticKeyProvider(std::vector<uint64_t> explicit_keys, float value_base)
      : count_(explicit_keys.size()),
        value_base_(value_base),
        explicit_keys_(std::move(explicit_keys)) {}

  class Iter final : public IndexProvider::Iterator {
   public:
    explicit Iter(const SyntheticKeyProvider *owner) : owner_(owner) {}
    const void *data() const override {
      owner_->fill_row(pos_, row_);
      return row_;
    }
    bool is_valid() const override {
      return pos_ < owner_->count_;
    }
    uint64_t key() const override {
      return owner_->explicit_keys_.empty()
                 ? (owner_->key_base_ +
                    static_cast<uint64_t>(pos_) * owner_->key_stride_)
                 : owner_->explicit_keys_[pos_];
    }
    void next() override {
      ++pos_;
    }

   private:
    const SyntheticKeyProvider *owner_;
    size_t pos_{0};
    mutable float row_[kDimension]{};
  };

  IndexProvider::Iterator::Pointer create_iterator() override {
    return std::make_unique<Iter>(this);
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
    if (!explicit_keys_.empty()) {
      for (size_t i = 0; i < explicit_keys_.size(); ++i) {
        if (explicit_keys_[i] == key) {
          fill_row(i, vec_);
          return vec_;
        }
      }
      return nullptr;
    }
    if (key < key_base_ || (key - key_base_) % key_stride_ != 0) return nullptr;
    const size_t pos = static_cast<size_t>((key - key_base_) / key_stride_);
    if (pos >= count_) return nullptr;
    fill_row(pos, vec_);
    return vec_;
  }
  int get_vector(uint64_t, IndexStorage::MemoryBlock &) const override {
    return IndexError_NotImplemented;
  }
  const std::string &owner_class() const override {
    static const std::string kName = "SyntheticKeyProvider";
    return kName;
  }

 private:
  void fill_row(size_t pos, float *out) const {
    out[0] = value_base_ + static_cast<float>(pos + 1);
    out[1] = static_cast<float>((pos % 97) + 1);
  }

  size_t count_{0};
  float value_base_{0.0f};
  uint64_t key_base_{0};
  uint64_t key_stride_{1};
  std::vector<uint64_t> explicit_keys_;
  mutable float vec_[kDimension]{};
};

void VerifyReaderAndIterator(MergedProviderIndexHolder *holder,
                             const std::vector<uint64_t> &expected,
                             size_t sample_step = 1, size_t reader_budget = 0) {
  ASSERT_EQ(expected.size(), holder->count());
  OrdinalAccessHolder::Reader::Pointer reader;
  {
    ailego::MemoryReservation filler;
    if (reader_budget > 0) {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - reader_budget));
    }
    ASSERT_EQ(0, holder->create_ordinal_reader(&reader));
  }
  const size_t step = std::max<size_t>(1, sample_step);
  auto check = [&](size_t rank) {
    uint64_t out_key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(rank, &out_key, &data));
    EXPECT_EQ(rank, out_key);
    EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1),
                    *static_cast<const float *>(data));
  };
  for (size_t r = 0; r < expected.size(); r += step) check(r);
  if (!expected.empty()) check(expected.size() - 1);

  auto iter = holder->create_iterator();
  size_t seen = 0;
  for (; iter->is_valid(); iter->next(), ++seen) {
    ASSERT_LT(seen, expected.size());
    EXPECT_FLOAT_EQ(static_cast<float>(expected[seen] + 1),
                    *static_cast<const float *>(iter->data()));
  }
  EXPECT_EQ(expected.size(), seen);
  EXPECT_EQ(0, iter->status());
}

TEST(MergedProviderIndexHolderTest,
     FilterBlockRepresentationsAndHighFilterBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  RestoreMemoryPoolGuard restore_pool;
  ASSERT_EQ(0, pool.init(64UL << 20));

  // 1. All 5 compact FilterBlock encodings + partial tail, verified with full
  //    OrdinalMap and tight-budget (1 KB) direct filter_blocks fallback.
  static constexpr size_t kMixedTotal = 5 * 16384 + 5000;
  auto mixed_keep = [](uint64_t k) -> bool {
    const size_t chunk = k / 16384;
    const size_t loc = k % 16384;
    if (chunk == 0) return loc < 100 && (loc % 10) == 0;  // kKeptSparse16
    if (chunk == 1) return true;                          // kAllKept
    if (chunk == 2) return !(loc >= 300 && loc < 350);    // kRunSparse
    if (chunk == 3)
      return !(loc < 7500 && (loc % 50) == 49);  // kFilteredSparse
    if (chunk == 4)
      return loc >= 2048 && loc < 6144 && (loc % 2) == 0;  // trimmed kBitmap
    return loc >= 70 && ((loc - 70) % 100) < 55;           // partial tail runs
  };
  std::vector<uint64_t> mixed_expected;
  for (uint64_t k = 0; k < kMixedTotal; ++k) {
    if (mixed_keep(k)) mixed_expected.push_back(k);
  }
  auto mixed_owner = std::make_shared<TestStreamer>(
      [](size_t) -> IndexProvider::Pointer {
        return std::make_shared<SyntheticKeyProvider>(kMixedTotal);
      },
      std::make_shared<ProviderLifetimeStats>());
  for (size_t reader_budget : {size_t{0}, size_t{1024}}) {
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(mixed_owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t k) { return !mixed_keep(k); });
    ASSERT_EQ(0, holder.init(filter));
    VerifyReaderAndIterator(&holder, mixed_expected, /*sample_step=*/19,
                            reader_budget);
  }

  // 2. Tight-budget encodings: 2.62M high-filter (keep_0 + 513 spread + split
  //    sparse/bitmap/tail), 20-block multi-page directory, zero-overlap 2-chunk
  //    bitmaps, and incompressible chunk over-budget rejection.
  static constexpr size_t kMillion = 2621440u;
  static constexpr uint64_t kStride513 = kMillion / 513u;
  struct BudgetCase {
    const char *name;
    size_t total;
    size_t budget;
    std::function<bool(uint64_t)> keep;
  };
  const std::vector<BudgetCase> cases = {
      {"keep_0_million", kMillion, 5000u, [](uint64_t) { return false; }},
      {"spread_513_million", kMillion, 5000u,
       [](uint64_t k) {
         return k < 513u * kStride513 && (k % kStride513) == 0u;
       }},
      {"partial_sparse_split_million", kMillion, 5000u,
       [](uint64_t k) {
         if (k < 500u && (k % 10u) == 0u) return true;
         if (k >= 16384u && k < 16984u && ((k - 16384u) % 2u) == 0u)
           return true;
         return k >= kMillion - 100u && k < kMillion - 70u &&
                ((k - (kMillion - 100u)) % 3u) == 0u;
       }},
      {"paged_directory_20_blocks", 20u * 16384u, 5000u,
       [](uint64_t k) { return (k % 16384u) != 500u; }},
      {"two_chunk_zero_overlap_bitmaps", 32768u, 4700u,
       [](uint64_t k) { return (k % 2u) == 0u; }},
  };
  for (const auto &bc : cases) {
    SCOPED_TRACE(bc.name);
    std::vector<uint64_t> expected;
    for (uint64_t k = 0; k < bc.total; ++k) {
      if (bc.keep(k)) expected.push_back(k);
    }
    auto owner = std::make_shared<TestStreamer>(
        [total = bc.total](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(total);
        },
        std::make_shared<ProviderLifetimeStats>());
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - bc.budget));
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t k) { return !bc.keep(k); });
    ASSERT_EQ(0, holder.init(filter));
    VerifyReaderAndIterator(&holder, expected,
                            std::max<size_t>(1, expected.size() / 128));
  }

  // Incompressible 16,384-row 50%-kept chunk needs 2,048 B -> NoMemory.
  {
    auto owner = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(16384u);
        },
        std::make_shared<ProviderLifetimeStats>());
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 1500u));
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([](uint64_t k) { return (k % 2u) != 0u; });
    EXPECT_EQ(IndexError_NoMemory, holder.init(filter));
  }
}

TEST(MergedProviderIndexHolderTest, OrdinalMapBudgetKeyWidthAndWeakOwnership) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  RestoreMemoryPoolGuard restore_pool;
  ASSERT_EQ(0, pool.init(64UL << 20));
  static constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  static constexpr size_t kConsecRows = 262144u;
  auto lifetime = std::make_shared<ProviderLifetimeStats>();

  // 1. Exact UINT32_MAX kept (+ filtered >UINT32_MAX) stays 32-bit.
  {
    std::vector<uint64_t> keys;
    for (size_t i = 0; i < 511u; ++i) keys.push_back(i * 2u);
    keys.push_back(kMaxU32);
    keys.push_back(kMaxU32 + 1000u);
    auto owner = std::make_shared<TestStreamer>(
        [keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(keys, 1000.0f);
        },
        lifetime);
    MergedProviderIndexHolder h32(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter f32;
    f32.set([](uint64_t k) { return k > kMaxU32; });
    ASSERT_EQ(0, h32.init(f32));
    const size_t before = pool.used();
    OrdinalAccessHolder::Reader::Pointer r32;
    ASSERT_EQ(0, h32.create_ordinal_reader(&r32));
    EXPECT_LT(pool.used() - before, 512u * sizeof(uint64_t));
    EXPECT_GE(pool.used() - before, 512u * sizeof(uint32_t));
    uint64_t out_key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, r32->read(511u, &out_key, &data));
    EXPECT_FLOAT_EQ(1512.0f, *static_cast<const float *>(data));
  }

  // 2. Mixed optional consecutive keys + mandatory keys32 + mandatory keys64:
  //    5,200 B drops optional keys after partial reserve() rollback; 800 B
  //    rejects mandatory keys with NoMemory without poisoning holder status.
  {
    std::vector<uint64_t> sparse32, sparse64;
    for (size_t i = 0; i < 200u; ++i) {
      sparse32.push_back(i * 2u);
      sparse64.push_back(kMaxU32 + 1u + i * 2u);
    }
    auto consec = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(kConsecRows, 10000.0f);
        },
        lifetime);
    auto s32 = std::make_shared<TestStreamer>(
        [sparse32](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(sparse32, 20000.0f);
        },
        lifetime);
    auto s64 = std::make_shared<TestStreamer>(
        [sparse64](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(sparse64, 30000.0f);
        },
        lifetime);
    MergedProviderIndexHolder mixed(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(consec), MakeSource(s32), MakeSource(s64)}, {},
        /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([](uint64_t lk) {
      return lk < kConsecRows && !(lk < 2000u && (lk % 2u) == 0u);
    });
    ASSERT_EQ(0, mixed.init(filter));
    ASSERT_EQ(1400u, mixed.count());

    OrdinalAccessHolder::Reader::Pointer mr;
    {
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 800u));
      EXPECT_EQ(IndexError_NoMemory, mixed.create_ordinal_reader(&mr));
      EXPECT_EQ(0, mixed.status());
    }
    {
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 5200u));
      ASSERT_EQ(0, mixed.create_ordinal_reader(&mr));
    }
    uint64_t out_key = 0;
    const void *data = nullptr;
    const std::pair<size_t, float> probes[] = {
        {0u, 10001.0f},    {999u, 11999.0f},  {1000u, 20001.0f},
        {1199u, 20200.0f}, {1200u, 30001.0f}, {1399u, 30200.0f},
    };
    for (const auto &p : probes) {
      ASSERT_EQ(0, mr->read(p.first, &out_key, &data));
      EXPECT_FLOAT_EQ(p.second, *static_cast<const float *>(data));
    }
  }

  // 3. Second-pass key > UINT32_MAX returns Mismatch instead of truncating.
  {
    auto mutating = std::make_shared<TestStreamer>(
        [](size_t call_index) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(
              call_index == 0 ? std::vector<uint64_t>{0u, 2u, 4u}
                              : std::vector<uint64_t>{0u, 2u, kMaxU32 + 1u},
              1.0f);
        },
        lifetime);
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(mutating)}, {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    OrdinalAccessHolder::Reader::Pointer r;
    EXPECT_EQ(IndexError_Mismatch, holder.create_ordinal_reader(&r));
  }

  // 4. Weak ownership shares live OrdinalMap, releases on last reader drop,
  //    rebuilds without re-running filter, and rejects row reordering.
  {
    static constexpr size_t kRows = 2048;
    std::vector<std::pair<uint64_t, float>> rows;
    for (size_t i = 0; i < kRows; ++i) {
      rows.emplace_back(i * 2, static_cast<float>(i + 1));
    }
    auto lt = std::make_shared<ProviderLifetimeStats>();
    bool swapped = false;
    auto owner = std::make_shared<TestStreamer>(
        [&](size_t) -> IndexProvider::Pointer {
          auto copy = rows;
          if (swapped) std::swap(copy[2], copy[11]);
          return MakeProvider(copy);
        },
        lt);
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    size_t filter_calls = 0;
    IndexFilter filter;
    filter.set([&](uint64_t k) {
      ++filter_calls;
      return (k / 2) % 4 == 0;
    });
    ASSERT_EQ(0, holder.init(filter));
    const size_t used_before = pool.used();
    OrdinalAccessHolder::Reader::Pointer r1, r2;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r1));
    const size_t created_after_r1 = lt->created_count;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r2));
    EXPECT_EQ(created_after_r1, lt->created_count);
    r1.reset();
    r2.reset();
    EXPECT_EQ(used_before, pool.used());
    ASSERT_EQ(0, holder.create_ordinal_reader(&r1));
    EXPECT_GT(lt->created_count, created_after_r1);
    EXPECT_EQ(kRows, filter_calls);
    r1.reset();

    swapped = true;
    EXPECT_EQ(IndexError_Mismatch, holder.create_ordinal_reader(&r1));
    EXPECT_EQ(IndexError_Mismatch, holder.status());
  }
  {
    std::vector<std::pair<uint64_t, float>> initial;
    for (size_t i = 0; i < 16; ++i)
      initial.emplace_back(i, static_cast<float>(i + 1));
    bool swapped = false;
    auto owner = std::make_shared<TestStreamer>(
        [&](size_t) -> IndexProvider::Pointer {
          auto copy = initial;
          if (swapped) std::swap(copy[2], copy[11]);
          return MakeProvider(copy);
        },
        lifetime);
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    swapped = true;
    IndexHolder::Iterator::Pointer iter;
    ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
    while (iter->is_valid()) {
      ASSERT_NE(nullptr, iter->data());
      iter->next();
    }
    EXPECT_EQ(IndexError_Mismatch, iter->status());
    EXPECT_EQ(IndexError_Mismatch, holder.status());
  }
}

TEST(MergedProviderIndexHolderTest,
     RetryableNullProviderAndIteratorFailuresPreserveHolderStatus) {
  struct FaultState {
    bool fail_provider{false};
    bool fail_iterator{false};
    bool fail_retain{false};
    size_t provider_calls{0};
  };

  class FaultingProvider final : public IndexProvider,
                                 public StableVectorHolder {
   public:
    FaultingProvider(IndexProvider::Pointer d, std::shared_ptr<FaultState> s)
        : d_(std::move(d)), s_(std::move(s)) {}
    size_t count() const override {
      return d_->count();
    }
    size_t dimension() const override {
      return d_->dimension();
    }
    IndexMeta::DataType data_type() const override {
      return d_->data_type();
    }
    size_t element_size() const override {
      return d_->element_size();
    }
    IndexHolder::Iterator::Pointer create_iterator() override {
      if (s_->fail_iterator) {
        s_->fail_iterator = false;
        return nullptr;
      }
      return d_->create_iterator();
    }
    const void *get_vector(uint64_t k) const override {
      return d_->get_vector(k);
    }
    int get_vector(uint64_t k, IndexStorage::MemoryBlock &b) const override {
      return d_->get_vector(k, b);
    }
    int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
      if (s_->fail_retain) {
        s_->fail_retain = false;
        return IndexError_NoMemory;
      }
      *lifetime = std::make_shared<int>(42);
      return 0;
    }
    bool budget_workspace() const override {
      return ShouldBudgetWorkspace(delegate_.get());
    }
    bool budget_borrowed_tables() const override {
      auto *stable = dynamic_cast<const StableVectorHolder *>(delegate_.get());
      return stable != nullptr && stable->budget_borrowed_tables();
    }
    const std::string &owner_class() const override {
      return d_->owner_class();
    }

   private:
    IndexProvider::Pointer d_;
    std::shared_ptr<FaultState> s_;
  };

  class DirectFaultingStreamer final : public IndexStreamer {
   public:
    DirectFaultingStreamer(std::vector<std::pair<uint64_t, float>> rows,
                           std::shared_ptr<FaultState> state)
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
      if (state_->fail_provider) {
        state_->fail_provider = false;
        return nullptr;
      }
      return std::make_shared<FaultingProvider>(MakeProvider(rows_), state_);
    }

   private:
    std::vector<std::pair<uint64_t, float>> rows_;
    std::shared_ptr<FaultState> state_;
    Stats stats_{};
    IndexMeta meta_{};
  };

  auto make_source = [](const std::vector<std::pair<uint64_t, float>> &rows,
                        std::shared_ptr<FaultState> state,
                        std::shared_ptr<std::atomic<bool>> session) {
    auto src =
        MakeSource(std::make_shared<DirectFaultingStreamer>(rows, state));
    src.session_active = std::move(session);
    return src;
  };

  std::vector<std::pair<uint64_t, float>> rows0, rows1;
  for (size_t i = 0; i < 8; ++i) {
    rows0.emplace_back(i * 2, static_cast<float>(100 + i));
    rows1.emplace_back(i * 2, static_cast<float>(200 + i));
  }

  auto s0 = std::make_shared<FaultState>();
  auto s1 = std::make_shared<FaultState>();
  auto sess0 = std::make_shared<std::atomic<bool>>(true);
  auto sess1 = std::make_shared<std::atomic<bool>>(true);
  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {make_source(rows0, s0, sess0), make_source(rows1, s1, sess1)}, {},
      /*prefer_ordinal_reads=*/true);
  IndexFilter filter;
  filter.set([](uint64_t lk) { return ((lk / 2) % 4) == 0; });
  ASSERT_EQ(0, holder.init(filter));
  ASSERT_EQ(12u, holder.count());
  {
    OrdinalAccessHolder::Reader::Pointer r;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r));
  }
  for (bool *flag : {&s0->fail_provider, &s0->fail_iterator}) {
    *flag = true;
    OrdinalAccessHolder::Reader::Pointer r;
    EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&r));
    EXPECT_EQ(0, holder.status());
  }
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  uint64_t out_key = 0;
  const void *data = nullptr;
  s0->fail_provider = true;
  EXPECT_EQ(IndexError_NoMemory, reader->read(0, &out_key, &data));
  EXPECT_EQ(0, holder.status());
  ASSERT_EQ(0, reader->read(0, &out_key, &data));
  EXPECT_FLOAT_EQ(101.0f, *static_cast<const float *>(data));
  reader.reset();

  s1->fail_iterator = true;
  IndexHolder::Iterator::Pointer iter;
  ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
  while (iter->is_valid()) iter->next();
  EXPECT_EQ(IndexError_NoMemory, iter->status());
  EXPECT_EQ(0, holder.status());

  s1->fail_retain = true;
  std::shared_ptr<const void> retained;
  EXPECT_EQ(IndexError_NoMemory, holder.retain_stable_data(&retained));
  EXPECT_EQ(0, holder.status());
  ASSERT_EQ(0, holder.retain_stable_data(&retained));

  const size_t s1_calls_before_close = s1->provider_calls;
  sess1->store(false, std::memory_order_release);
  ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
  while (iter->is_valid()) iter->next();
  EXPECT_EQ(IndexError_NoReady, iter->status());
  EXPECT_EQ(IndexError_NoReady, holder.status());
  EXPECT_EQ(s1_calls_before_close, s1->provider_calls);

  auto st = std::make_shared<FaultState>();
  MergedProviderIndexHolder sessionless(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {make_source(rows0, st, nullptr)}, {}, /*prefer_ordinal_reads=*/true);
  ASSERT_EQ(0, sessionless.init(IndexFilter()));
  {
    OrdinalAccessHolder::Reader::Pointer r;
    ASSERT_EQ(0, sessionless.create_ordinal_reader(&r));
  }
  st->fail_provider = true;
  OrdinalAccessHolder::Reader::Pointer r;
  EXPECT_EQ(IndexError_Runtime, sessionless.create_ordinal_reader(&r));
  EXPECT_EQ(IndexError_Runtime, sessionless.status());

  auto st2 = std::make_shared<FaultState>();
  st2->fail_iterator = true;
  MergedProviderIndexHolder init_fail(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
      {make_source(rows0, st2, std::make_shared<std::atomic<bool>>(true))}, {},
      /*prefer_ordinal_reads=*/true);
  EXPECT_EQ(IndexError_NoMemory, init_fail.init(IndexFilter()));
  EXPECT_EQ(IndexError_NoMemory, init_fail.status());
}

TEST(MergedProviderIndexHolderTest,
     UnifiedRetryableBusyNoMemoryAndSessionInvalidation) {
  struct FaultState {
    int iter_error{0};
    int get_vector_error{0};
  };
  struct FailingStatusIterator final : public IndexHolder::Iterator {
    explicit FailingStatusIterator(int err) : err_(err) {}
    bool is_valid() const override {
      return false;
    }
    const void *data() const override {
      return nullptr;
    }
    uint64_t key() const override {
      return std::numeric_limits<uint64_t>::max();
    }
    void next() override {}
    int status() const override {
      return err_;
    }
    int err_{0};
  };
  struct FaultProvider final
      : public MultiPassIndexProvider<IndexMeta::DataType::DT_FP32> {
    explicit FaultProvider(std::shared_ptr<FaultState> state)
        : MultiPassIndexProvider(kDimension), state_(std::move(state)) {
      for (uint64_t key : {uint64_t{0}, uint64_t{5}, uint64_t{9}}) {
        ailego::NumericalVector<float> v(kDimension);
        v[0] = static_cast<float>(key);
        EXPECT_TRUE(this->emplace(key, std::move(v)));
      }
    }
    IndexHolder::Iterator::Pointer create_iterator() override {
      if (state_->iter_error != 0) {
        return std::make_unique<FailingStatusIterator>(state_->iter_error);
      }
      return MultiPassIndexProvider::create_iterator();
    }
    int get_vector(const uint64_t key,
                   IndexStorage::MemoryBlock &block) const override {
      if (state_->get_vector_error != 0) return state_->get_vector_error;
      const void *ptr = MultiPassIndexProvider::get_vector(key);
      if (!ptr) return IndexError_NoExist;
      block.reset(const_cast<void *>(ptr));
      return 0;
    }
    std::shared_ptr<FaultState> state_;
  };

  auto state = std::make_shared<FaultState>();
  auto lifetime = std::make_shared<ProviderLifetimeStats>();
  auto session = std::make_shared<std::atomic<bool>>(true);
  auto owner = std::make_shared<TestStreamer>(
      [state](size_t) { return std::make_shared<FaultProvider>(state); },
      lifetime);
  auto source = MakeSource(owner);
  source.session_active = session;

  MergedProviderIndexHolder holder(
      IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), {source}, {},
      /*prefer_ordinal_reads=*/true);
  ASSERT_EQ(0, holder.init(IndexFilter()));

  // Both Busy and transient NoMemory must end only the current read/iterator
  // without poisoning the holder, allowing subsequent retries to succeed.
  for (int transient_err : {IndexError_Busy, IndexError_NoMemory}) {
    SCOPED_TRACE(transient_err);
    state->iter_error = transient_err;
    {
      IndexHolder::Iterator::Pointer seq_iter;
      EXPECT_EQ(transient_err, holder.create_sequential_iterator(&seq_iter));
      EXPECT_EQ(nullptr, seq_iter);
      EXPECT_EQ(0, holder.status());
    }
    {
      auto iter = holder.create_iterator();
      ASSERT_NE(nullptr, iter);
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(transient_err, iter->status());
      EXPECT_EQ(0, holder.status());
    }
    {
      OrdinalAccessHolder::Reader::Pointer reader;
      EXPECT_EQ(transient_err, holder.create_ordinal_reader(&reader));
      EXPECT_EQ(nullptr, reader);
      EXPECT_EQ(0, holder.status());
    }
  }
  state->iter_error = 0;

  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
  for (int transient_err : {IndexError_Busy, IndexError_NoMemory}) {
    SCOPED_TRACE(transient_err);
    state->get_vector_error = transient_err;
    uint64_t key = 0;
    const void *data = nullptr;
    EXPECT_EQ(transient_err, reader->read(1, &key, &data));
    EXPECT_EQ(0, holder.status());
  }
  state->get_vector_error = 0;

  uint64_t key = 0;
  const void *data = nullptr;
  ASSERT_EQ(0, reader->read(1, &key, &data));
  EXPECT_EQ(1u, key);
  ASSERT_NE(nullptr, data);
  EXPECT_FLOAT_EQ(5.0F, *static_cast<const float *>(data));
  reader.reset();

  EXPECT_EQ(
      (std::vector<std::pair<uint64_t, float>>{{0, 0.0F}, {1, 5.0F}, {2, 9.0F}}),
      ReadAll(&holder));
  EXPECT_EQ(0, holder.status());

  // Invalidating the source open session must still permanently fail the holder
  // with IndexError_NoReady per #86's contract.
  session->store(false, std::memory_order_release);
  auto iter = holder.create_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_NoReady, iter->status());
  EXPECT_EQ(IndexError_NoReady, holder.status());
}

}  // namespace
}  // namespace core
}  // namespace zvec
