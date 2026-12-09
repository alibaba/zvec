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

struct RestoreMemoryPoolGuard {
  size_t capacity{ailego::MemoryLimitPool::get_instance().capacity()};
  ~RestoreMemoryPoolGuard() {
    (void)ailego::MemoryLimitPool::get_instance().init(capacity);
  }
};

class SyntheticKeyProvider final : public IndexProvider {
 public:
  SyntheticKeyProvider(size_t count, float value_base = 0.0f,
                       uint64_t key_base = 0, uint64_t key_stride = 1,
                       bool constant_second = false)
      : count_(count),
        value_base_(value_base),
        key_base_(key_base),
        key_stride_(key_stride),
        constant_second_(constant_second) {}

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
    if (key < key_base_ || (key - key_base_) % key_stride_ != 0) {
      return nullptr;
    }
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
    out[1] = constant_second_ ? 1.0f : static_cast<float>((pos % 97) + 1);
  }

  size_t count_{0};
  float value_base_{0.0f};
  uint64_t key_base_{0};
  uint64_t key_stride_{1};
  bool constant_second_{false};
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
      ASSERT_GT(pool.capacity(), pool.used() + reader_budget);
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - reader_budget));
    }
    ASSERT_EQ(0, holder->create_ordinal_reader(&reader));
    ASSERT_NE(nullptr, reader);
  }

  const size_t step = std::max<size_t>(1, sample_step);
  auto check_rank = [&](size_t rank) {
    uint64_t out_key = 0;
    const void *data = nullptr;
    ASSERT_EQ(0, reader->read(rank, &out_key, &data)) << "rank=" << rank;
    EXPECT_EQ(rank, out_key);
    ASSERT_NE(nullptr, data);
    const auto *vec = static_cast<const float *>(data);
    EXPECT_FLOAT_EQ(static_cast<float>(expected[rank] + 1), vec[0])
        << "rank=" << rank;
    EXPECT_FLOAT_EQ(static_cast<float>((expected[rank] % 97) + 1), vec[1])
        << "rank=" << rank;
  };
  for (size_t rank = 0; rank < expected.size(); rank += step) {
    check_rank(rank);
  }
  if (!expected.empty()) {
    check_rank(expected.size() - 1);
  }

  auto iter = holder->create_iterator();
  ASSERT_NE(nullptr, iter);
  size_t seen = 0;
  for (; iter->is_valid(); iter->next(), ++seen) {
    ASSERT_LT(seen, expected.size());
    EXPECT_EQ(seen, iter->key());
    const auto *vec = static_cast<const float *>(iter->data());
    ASSERT_NE(nullptr, vec);
    EXPECT_FLOAT_EQ(static_cast<float>(expected[seen] + 1), vec[0])
        << "seen=" << seen;
  }
  EXPECT_EQ(expected.size(), seen);
  EXPECT_EQ(0, iter->status());
}

TEST(MergedProviderIndexHolderTest,
     FilterBlockRepresentationsAndHighFilterBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  RestoreMemoryPoolGuard restore_pool;
  ASSERT_EQ(0, pool.init(64UL << 20));

  // 1. Multi-million scale (2.62M rows = 160 chunks) under a 5 KB budget:
  //    empty keep, 513-row spread coalescing into kKeptSparse32, and mixed
  //    partial-sparse split into bitmap + empty middle + tail sparse.
  static constexpr size_t kMillionCount = 2621440;
  static constexpr size_t kTightBudget = 5000;
  static constexpr uint64_t kSpreadStride = kMillionCount / 513;
  {
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(kMillionCount);
        },
        lifetime);

    struct MillionCase {
      const char *name;
      std::function<bool(uint64_t)> keep;
      std::vector<uint64_t> expected;
    };
    std::vector<MillionCase> cases;
    cases.push_back({"keep_0", [](uint64_t) { return false; }, {}});
    {
      std::vector<uint64_t> keys;
      for (uint64_t i = 0; i < 513; ++i) keys.push_back(i * kSpreadStride);
      cases.push_back({"spread_513_across_160_chunks",
                       [](uint64_t k) {
                         return k < 513 * kSpreadStride &&
                                (k % kSpreadStride) == 0;
                       },
                       std::move(keys)});
    }
    {
      std::vector<uint64_t> keys;
      for (uint64_t i = 0; i < 50; ++i) keys.push_back(i * 10);
      for (uint64_t i = 0; i < 300; ++i) keys.push_back(16384u + i * 2);
      for (uint64_t i = 0; i < 10; ++i)
        keys.push_back(kMillionCount - 100u + i * 3);
      cases.push_back(
          {"partial_sparse_split_bitmap_and_tail",
           [](uint64_t k) {
             if (k < 500u && (k % 10u) == 0u) return true;
             if (k >= 16384u && k < 16984u && ((k - 16384u) % 2u) == 0u) {
               return true;
             }
             return k >= kMillionCount - 100u && k < kMillionCount - 70u &&
                    ((k - (kMillionCount - 100u)) % 3u) == 0u;
           },
           std::move(keys)});
    }

    for (const auto &sc : cases) {
      SCOPED_TRACE(sc.name);
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      std::atomic<uint64_t> filter_calls{0};
      IndexFilter filter;
      filter.set([&](uint64_t k) {
        filter_calls.fetch_add(1, std::memory_order_relaxed);
        return !sc.keep(k);
      });
      ASSERT_EQ(0, holder.init(filter));
      EXPECT_EQ(kMillionCount, filter_calls.load());
      VerifyReaderAndIterator(&holder, sc.expected);
    }
  }

  // 2. All compact FilterBlock kinds (kKeptSparse16, kAllKept, kRunSparse,
  //    kFilteredSparse, mid-chunk trimmed kBitmap, and partial tail across all
  //    4 dense tail kinds), verified with both full OrdinalMap and tight-budget
  //    direct filter_blocks fallback.
  static constexpr size_t kPartialTotal = 5 * 16384 + 5000;
  for (int tail_mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(tail_mode);
    auto keep = [tail_mode](uint64_t k) -> bool {
      const size_t chunk = k / 16384;
      const size_t loc = k % 16384;
      if (chunk == 0) return loc < 100 && (loc % 10) == 0;  // kKeptSparse16
      if (chunk == 1) return true;                          // kAllKept
      if (chunk == 2) return !(loc >= 300 && loc < 350);    // kRunSparse
      if (chunk == 3)
        return !(loc < 7500 && (loc % 50) == 49);  // kFilteredSparse
      if (chunk == 4)
        return loc >= 2048 && loc < 6144 && (loc % 2) == 0;  // trimmed kBitmap
      if (tail_mode == 0) return true;
      if (tail_mode == 1) return !(loc < 1500 && (loc % 50) == 49);
      if (tail_mode == 2) return (loc % 2) == 0;
      return loc >= 70 && ((loc - 70) % 100) < 55;
    };
    std::vector<uint64_t> expected;
    expected.reserve(kPartialTotal);
    for (uint64_t k = 0; k < kPartialTotal; ++k) {
      if (keep(k)) expected.push_back(k);
    }
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(kPartialTotal);
        },
        lifetime);
    for (size_t reader_budget : {size_t{0}, size_t{1024}}) {
      SCOPED_TRACE(reader_budget);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      IndexFilter filter;
      filter.set([&](uint64_t k) { return !keep(k); });
      ASSERT_EQ(0, holder.init(filter));
      VerifyReaderAndIterator(&holder, expected, /*sample_step=*/7,
                              reader_budget);
    }
  }

  // 3. Tight-budget selection across compact block encodings + multi-page
  //    directory (20 blocks across 3 pages) + zero-overlap 2-chunk bitmaps +
  //    over-budget OOM enforcement.
  struct BudgetCase {
    const char *name;
    size_t total;
    size_t budget;
    std::function<bool(uint64_t)> keep;
  };
  const std::vector<BudgetCase> budget_cases = {
      {"trimmed_bitmap_mid_chunk", 16384u, 1200u,
       [](uint64_t k) { return k >= 2048u && k < 6144u && (k % 2u) == 0u; }},
      {"filtered_sparse_150_drops", 16384u, 1000u,
       [](uint64_t k) { return !(k < 7500u && (k % 50u) == 49u); }},
      {"kept_prefix_257", 16384u, 800u, [](uint64_t k) { return k < 257u; }},
      {"oscillating_run_sparse", 16384u, 1000u,
       [](uint64_t k) { return (k % 386u) < 257u; }},
      {"paged_directory_20_blocks", 20u * 16384u, 5000u,
       [](uint64_t k) { return (k % 16384u) != 500u; }},
      {"two_chunk_zero_overlap_bitmaps", 32768u, 4700u,
       [](uint64_t k) { return (k % 2u) == 0u; }},
  };
  for (const auto &bc : budget_cases) {
    SCOPED_TRACE(bc.name);
    std::vector<uint64_t> expected;
    for (uint64_t k = 0; k < bc.total; ++k) {
      if (bc.keep(k)) expected.push_back(k);
    }
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [total = bc.total](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(total);
        },
        lifetime);
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.capacity(), pool.used() + bc.budget);
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - bc.budget));

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
    IndexFilter filter;
    filter.set([&](uint64_t k) { return !bc.keep(k); });
    ASSERT_EQ(0, holder.init(filter));
    VerifyReaderAndIterator(&holder, expected,
                            std::max<size_t>(1, expected.size() / 257));
  }

  // Incompressible 16,384-row chunk at 50% kept needs 2,048 B -> NoMemory.
  {
    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(16384u);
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

TEST(MergedProviderIndexHolderTest, OrdinalMapBudgetKeyWidthAndWeakOwnership) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  RestoreMemoryPoolGuard restore_pool;
  ASSERT_EQ(0, pool.init(64UL << 20));
  static constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  static constexpr size_t kConsecRows = 262144u;

  // 1. Optional consecutive keys are dropped before rejecting mandatory sparse
  //    keys; failing to fit mandatory keys still returns IndexError_NoMemory.
  {
    auto keep0 = [](uint64_t k) { return k < 1200u && (k % 2u) == 0u; };
    auto keep2 = [](uint64_t k) { return k < 1000u && (k % 2u) == 0u; };
    std::vector<float> expected;
    for (uint64_t k = 0; k < kConsecRows; ++k) {
      if (keep0(k)) expected.push_back(10000.0f + static_cast<float>(k + 1));
    }
    for (size_t i = 0; i < 256u; ++i)
      expected.push_back(20000.0f + static_cast<float>(i + 1));
    for (uint64_t k = 0; k < kConsecRows; ++k) {
      if (keep2(k)) expected.push_back(30000.0f + static_cast<float>(k + 1));
    }
    for (size_t i = 0; i < 128u; ++i)
      expected.push_back(40000.0f + static_cast<float>(i + 1));
    ASSERT_EQ(1484u, expected.size());

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto make_owner = [&](size_t cnt, uint64_t base, uint64_t stride,
                          float vbase) {
      return std::make_shared<TestStreamer>(
          [cnt, base, stride, vbase](size_t) -> IndexProvider::Pointer {
            return std::make_shared<SyntheticKeyProvider>(cnt, vbase, base,
                                                          stride);
          },
          lifetime);
    };
    auto sources = std::vector<MergedProviderIndexHolder::Source>{
        MakeSource(make_owner(kConsecRows, 0, 1, 10000.0f)),
        MakeSource(make_owner(256u, 0, 2, 20000.0f)),
        MakeSource(make_owner(kConsecRows, 0, 1, 30000.0f)),
        MakeSource(make_owner(128u, 1000, 3, 40000.0f)),
    };
    IndexFilter filter;
    filter.set([&](uint64_t lk) {
      if (lk < kConsecRows) return !keep0(lk);
      if (lk < kConsecRows + 256u) return false;
      if (lk < 2u * kConsecRows + 256u) {
        return !keep2(lk - (kConsecRows + 256u));
      }
      return false;
    });

    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension), sources, {},
        /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(filter));
    ASSERT_EQ(expected.size(), holder.count());

    // 2,500 B drops optional keys (5,960 B) and fits mandatory 384 keys.
    OrdinalAccessHolder::Reader::Pointer reader;
    {
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 2500u));
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
    }
    for (size_t rank = 0; rank < expected.size(); rank += 13) {
      uint64_t out_key = 0;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(rank, &out_key, &data));
      EXPECT_EQ(rank, out_key);
      EXPECT_FLOAT_EQ(expected[rank], *static_cast<const float *>(data));
    }
    reader.reset();

    // 800 B cannot fit mandatory 384 32-bit keys (1,560 B) -> NoMemory.
    {
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 800u));
      EXPECT_EQ(IndexError_NoMemory, holder.create_ordinal_reader(&reader));
    }
  }

  // 2. Adaptive 32-bit vs 64-bit key width (UINT32_MAX kept, >UINT32_MAX
  //    filtered stays 32-bit; UINT32_MAX+1 uses 64-bit), partial reserve()
  //    rollback when keys64 throws while keys32 is held, and defensive
  //    IndexError_Mismatch on 2nd-pass >UINT32_MAX key.
  {
    std::vector<uint64_t> src0_keys;
    for (size_t i = 0; i < 511u; ++i) src0_keys.push_back(i * 2u);
    src0_keys.push_back(kMaxU32);
    src0_keys.push_back(kMaxU32 + 1000u);  // filtered out

    auto lifetime = std::make_shared<ProviderLifetimeStats>();
    auto owner0 = std::make_shared<TestStreamer>(
        [src0_keys](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(src0_keys, 1000.0f);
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
    EXPECT_FLOAT_EQ(1512.0f, *static_cast<const float *>(data));
    reader32.reset();

    // Mixed keys32 + keys64 + optional consecutive keys under 5,200 B:
    // triggers keys32 reserve success -> keys64 bad_alloc -> swap/retry.
    std::vector<uint64_t> sparse32;
    std::vector<uint64_t> sparse64;
    for (size_t i = 0; i < 200u; ++i) {
      sparse32.push_back(i * 2u);
      sparse64.push_back(kMaxU32 + 1u + i * 2u);
    }
    auto consec_owner = std::make_shared<TestStreamer>(
        [](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(kConsecRows, 10000.0f,
                                                        0, 1, true);
        },
        lifetime);
    auto s32_owner = std::make_shared<TestStreamer>(
        [sparse32](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(sparse32, 20000.0f);
        },
        lifetime);
    auto s64_owner = std::make_shared<TestStreamer>(
        [sparse64](size_t) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(sparse64, 30000.0f);
        },
        lifetime);
    MergedProviderIndexHolder mixed(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(consec_owner), MakeSource(s32_owner),
         MakeSource(s64_owner)},
        {}, /*prefer_ordinal_reads=*/true);
    IndexFilter mixed_filter;
    mixed_filter.set([](uint64_t lk) {
      return lk < kConsecRows && !(lk < 2000u && (lk % 2u) == 0u);
    });
    ASSERT_EQ(0, mixed.init(mixed_filter));
    ASSERT_EQ(1400u, mixed.count());

    OrdinalAccessHolder::Reader::Pointer mr;
    {
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 5200u));
      ASSERT_EQ(0, mixed.create_ordinal_reader(&mr));
    }
    const std::pair<size_t, float> probes[] = {
        {0u, 10001.0f},    {999u, 11999.0f},  {1000u, 20001.0f},
        {1199u, 20200.0f}, {1200u, 30001.0f}, {1399u, 30200.0f},
    };
    for (const auto &p : probes) {
      ASSERT_EQ(0, mr->read(p.first, &out_key, &data));
      EXPECT_FLOAT_EQ(p.second, *static_cast<const float *>(data));
    }

    // Second-pass key > UINT32_MAX must fail with IndexError_Mismatch.
    auto mutating = std::make_shared<TestStreamer>(
        [](size_t call_index) -> IndexProvider::Pointer {
          return std::make_shared<SyntheticKeyProvider>(
              call_index == 0 ? std::vector<uint64_t>{0u, 2u, 4u}
                              : std::vector<uint64_t>{0u, 2u, kMaxU32 + 1u},
              1.0f);
        },
        lifetime);
    MergedProviderIndexHolder mismatch_holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {MakeSource(mutating)}, {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, mismatch_holder.init(IndexFilter()));
    OrdinalAccessHolder::Reader::Pointer bad_r;
    EXPECT_EQ(IndexError_Mismatch,
              mismatch_holder.create_ordinal_reader(&bad_r));
  }

  // 3. Weak ownership shares live OrdinalMap across readers, releases back to
  //    pool when the last reader drops, rebuilds without re-running filter, and
  //    detects same-count row reordering on both rebuild and sequential passes.
  {
    static constexpr size_t kRows = 2048;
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
    const size_t used_before = pool.used();
    const size_t keys_bytes = holder.count() * sizeof(uint32_t);

    OrdinalAccessHolder::Reader::Pointer r1;
    OrdinalAccessHolder::Reader::Pointer r2;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r1));
    const size_t created_after_r1 = lifetime->created_count;
    EXPECT_GE(pool.used(), used_before + keys_bytes);
    ASSERT_EQ(0, holder.create_ordinal_reader(&r2));
    EXPECT_EQ(created_after_r1, lifetime->created_count);
    r1.reset();
    EXPECT_GE(pool.used(), used_before + keys_bytes);
    r2.reset();
    EXPECT_EQ(used_before, pool.used());

    OrdinalAccessHolder::Reader::Pointer r3;
    ASSERT_EQ(0, holder.create_ordinal_reader(&r3));
    EXPECT_GT(lifetime->created_count, created_after_r1);
    EXPECT_EQ(kRows, filter_calls);
  }

  for (bool consecutive : {false, true}) {
    for (bool via_seq : {false, true}) {
      std::vector<std::pair<uint64_t, float>> initial;
      for (size_t i = 0; i < 16; ++i) {
        initial.emplace_back(consecutive ? i : i * 2,
                             static_cast<float>(i + 1));
      }
      auto reordered = initial;
      std::swap(reordered[2], reordered[11]);

      bool swapped = false;
      auto lifetime = std::make_shared<ProviderLifetimeStats>();
      auto owner = std::make_shared<TestStreamer>(
          [&](size_t) -> IndexProvider::Pointer {
            return MakeProvider(swapped ? reordered : initial);
          },
          lifetime);
      MergedProviderIndexHolder holder(
          IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
          {MakeSource(owner)}, {}, /*prefer_ordinal_reads=*/true);
      ASSERT_EQ(0, holder.init(IndexFilter()));
      {
        OrdinalAccessHolder::Reader::Pointer r;
        ASSERT_EQ(0, holder.create_ordinal_reader(&r));
      }
      swapped = true;
      if (!via_seq) {
        OrdinalAccessHolder::Reader::Pointer r;
        EXPECT_EQ(IndexError_Mismatch, holder.create_ordinal_reader(&r));
      } else {
        IndexHolder::Iterator::Pointer iter;
        ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
        while (iter->is_valid()) {
          ASSERT_NE(nullptr, iter->data());
          iter->next();
        }
        EXPECT_EQ(IndexError_Mismatch, iter->status());
      }
      EXPECT_EQ(IndexError_Mismatch, holder.status());
    }
  }
}

TEST(MergedProviderIndexHolderTest,
     RetryableNullProviderAndIteratorFailuresPreserveHolderStatus) {
  struct FaultState {
    bool fail_provider{false};
    bool fail_iterator{false};
    bool fail_retain{false};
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
    auto owner = std::make_shared<DirectFaultingStreamer>(rows, state);
    auto src = MakeSource(owner);
    src.session_active = std::move(session);
    return src;
  };

  std::vector<std::pair<uint64_t, float>> rows0;
  std::vector<std::pair<uint64_t, float>> rows1;
  for (size_t i = 0; i < 8; ++i) {
    rows0.emplace_back(i * 2, static_cast<float>(100 + i));
    rows1.emplace_back(i * 2, static_cast<float>(200 + i));
  }

  // 1. Active-session 2-source holder: transient provider/iterator/retain
  //    faults are retryable without poisoning holder.status(); closing session
  //    transitions sequential switch to IndexError_NoReady.
  {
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

    // Build and drop initial reader so next reader rebuilds OrdinalMap.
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
    s1->fail_provider = true;
    EXPECT_EQ(IndexError_NoMemory, reader->read(6, &out_key, &data));
    EXPECT_EQ(0, holder.status());
    ASSERT_EQ(0, reader->read(6, &out_key, &data));
    EXPECT_FLOAT_EQ(201.0f, *static_cast<const float *>(data));
    reader.reset();

    for (bool *flag : {&s1->fail_provider, &s1->fail_iterator}) {
      *flag = true;
      IndexHolder::Iterator::Pointer iter;
      ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
      size_t seen = 0;
      for (; iter->is_valid(); iter->next(), ++seen) {
        ASSERT_NE(nullptr, iter->data());
      }
      EXPECT_EQ(6u, seen);
      EXPECT_EQ(IndexError_NoMemory, iter->status());
      EXPECT_EQ(0, holder.status());
    }

    s1->fail_retain = true;
    std::shared_ptr<const void> retained;
    EXPECT_EQ(IndexError_NoMemory, holder.retain_stable_data(&retained));
    EXPECT_EQ(0, holder.status());
    ASSERT_EQ(0, holder.retain_stable_data(&retained));
    EXPECT_NE(nullptr, retained);

    sess1->store(false, std::memory_order_release);
    IndexHolder::Iterator::Pointer iter;
    ASSERT_EQ(0, holder.create_sequential_iterator(&iter));
    while (iter->is_valid()) iter->next();
    EXPECT_EQ(IndexError_NoReady, iter->status());
    EXPECT_EQ(IndexError_NoReady, holder.status());
  }

  // 2. Sessionless source returns IndexError_Runtime; init() records NoMemory.
  for (bool fail_iter : {false, true}) {
    auto st = std::make_shared<FaultState>();
    MergedProviderIndexHolder holder(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {make_source(rows0, st, nullptr)}, {}, /*prefer_ordinal_reads=*/true);
    ASSERT_EQ(0, holder.init(IndexFilter()));
    {
      OrdinalAccessHolder::Reader::Pointer r;
      ASSERT_EQ(0, holder.create_ordinal_reader(&r));
    }
    (fail_iter ? st->fail_iterator : st->fail_provider) = true;
    OrdinalAccessHolder::Reader::Pointer r;
    EXPECT_EQ(IndexError_Runtime, holder.create_ordinal_reader(&r));
    EXPECT_EQ(IndexError_Runtime, holder.status());

    auto st2 = std::make_shared<FaultState>();
    (fail_iter ? st2->fail_iterator : st2->fail_provider) = true;
    MergedProviderIndexHolder h2(
        IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
        {make_source(rows0, st2, std::make_shared<std::atomic<bool>>(true))},
        {}, /*prefer_ordinal_reads=*/true);
    EXPECT_EQ(IndexError_NoMemory, h2.init(IndexFilter()));
    EXPECT_EQ(IndexError_NoMemory, h2.status());
  }
}

}  // namespace
}  // namespace core
}  // namespace zvec
