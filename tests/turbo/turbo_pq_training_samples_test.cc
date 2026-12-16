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

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <new>
#include <random>
#include <thread>
#include <type_traits>
#include <gtest/gtest.h>
#include "core/utility/prefix_index_holder.h"
#include "distance/common/fast_scan_common.h"
#include "quantizer/common/pq_training.h"
#include "quantizer/common/pq_training_samples.h"
#include "quantizer/pq_fast_quantizer/pq_fast_quantizer.h"
#include "quantizer/pq_int4_quantizer/pq_int4_quantizer.h"
#include "quantizer/pq_int8_quantizer/pq_int8_quantizer.h"

namespace {

// Intercept one allocation in this test binary only. Workers are joined
// before train returns, so the probe and optional weak reference outlive them.
struct AllocationProbe;
std::atomic<AllocationProbe *> active_probe{nullptr};
struct AllocationProbe {
  const size_t bytes;
  const bool worker;
  const int reject;
  const std::thread::id caller = std::this_thread::get_id();
  std::atomic<int> hits{0};
  const std::weak_ptr<const void> *source = nullptr;
  bool retained = false;

  template <class Pq>
  int train(Pq &pq, zvec::core::IndexHolder::Pointer holder) {
    active_probe = this;
    auto clear = zvec::ailego::ScopeGuard::Make([] { active_probe = nullptr; });
    return pq.train(std::move(holder));
  }
};

}  // namespace

void *operator new(std::size_t size) {
  if (auto *probe = active_probe.load();
      probe && size == probe->bytes &&
      (std::this_thread::get_id() != probe->caller) == probe->worker) {
    if (++probe->hits == probe->reject) {
      if (probe->source) probe->retained = !probe->source->expired();
      throw std::bad_alloc();
    }
  }
  if (void *p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void *operator new[](std::size_t size) {
  return ::operator new(size);
}
// Factory registration allocates with nothrow new. Route it through the same
// malloc/free pair as the throwing overloads, including under ASan.
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, const std::nothrow_t &tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete(void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete[](void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete(void *p) noexcept {
  std::free(p);
}
void operator delete[](void *p) noexcept {
  std::free(p);
}
#if defined(__cpp_sized_deallocation)
void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}
#endif
namespace zvec::turbo {
namespace {

using core::IndexHolder;
using core::IndexMeta;

// Immutable MultiPass holders keep every row stable. The lifetime directly
// owns the source, so tests can destroy the wrapper and its iterator.
class StableHolder : public IndexHolder, public core::StableVectorHolder {
 public:
  explicit StableHolder(IndexHolder::Pointer source)
      : source_(std::move(source)) {}
  size_t count() const override {
    return source_->count();
  }
  size_t dimension() const override {
    return source_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return source_->data_type();
  }
  size_t element_size() const override {
    return source_->element_size();
  }
  bool multipass() const override {
    return true;
  }
  Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    return source_->create_iterator();
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    ++retain_calls;
    if (retain_result != 0) return retain_result;
    if (!null_lifetime) *lifetime = source_;
    return 0;
  }
  bool budget_workspace() const override {
    return core::ShouldBudgetWorkspace(source_.get());
  }
  bool budget_borrowed_tables() const override {
    auto *stable =
        dynamic_cast<const core::StableVectorHolder *>(source_.get());
    return stable != nullptr && stable->budget_borrowed_tables();
  }

  int retain_result = 0;
  bool null_lifetime = false;
  size_t retain_calls = 0;
  size_t iterator_calls = 0;

 protected:
  IndexHolder::Pointer source_;
};

template <IndexMeta::DataType Type>
IndexHolder::Pointer MakeSource(size_t count, size_t dim) {
  using T =
      std::conditional_t<Type == IndexMeta::DT_FP32, float, ailego::Float16>;
  auto holder = std::make_shared<core::MultiPassIndexHolder<Type>>(dim);
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  for (size_t i = 0; i < count; ++i) {
    ailego::NumericalVector<T> row(dim);
    for (size_t d = 0; d < dim; ++d) row[d] = T(distribution(rng));
    holder->emplace(i, std::move(row));
  }
  return holder;
}

IndexHolder::Pointer MakeSource(IndexMeta::DataType type, size_t count,
                                size_t dim) {
  return type == IndexMeta::DT_FP32
             ? MakeSource<IndexMeta::DT_FP32>(count, dim)
             : MakeSource<IndexMeta::DT_FP16>(count, dim);
}

TEST(PqTrainingSamples, BorrowedOrderMatchesCopiedSamples) {
  constexpr size_t kCount = 65573, kLimit = 65536, kDim = 2;
  auto source = MakeSource<IndexMeta::DT_FP32>(kCount, kDim);
  auto stable = std::make_shared<StableHolder>(source);
  for (size_t limit : {kLimit, kCount, kCount + 1}) {
    SCOPED_TRACE(limit);
    std::vector<uint8_t> copied;
    ASSERT_TRUE(
        CollectPqTrainingSamples(source, limit, kDim * sizeof(float), &copied));
    std::vector<const void *> rows;
    std::shared_ptr<const void> lifetime;
    ASSERT_EQ(0, BorrowPqTrainingSamples(stable, limit, kDim * sizeof(float),
                                         &rows, &lifetime));
    ASSERT_TRUE(lifetime);
    ASSERT_EQ(std::min(kCount, limit), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      ASSERT_EQ(0,
                std::memcmp(rows[i], copied.data() + i * kDim * sizeof(float),
                            kDim * sizeof(float)));
    }
  }
}

TEST(PqTrainingSamples, PrefixForwardsLifetimeAndBounds) {
  auto source = MakeSource<IndexMeta::DT_FP32>(512, 3);
  std::weak_ptr<IndexHolder> weak = source;
  auto stable = std::make_shared<StableHolder>(source);
  auto prefix = std::make_shared<core::PrefixIndexHolder>(
      stable, 300, IndexMeta(IndexMeta::DT_FP32, 3));
  std::vector<uint8_t> copied;
  ASSERT_TRUE(
      CollectPqTrainingSamples(prefix, 300, 3 * sizeof(float), &copied));
  std::vector<const void *> rows;
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, BorrowPqTrainingSamples(prefix, 65536, 3 * sizeof(float), &rows,
                                       &lifetime));
  ASSERT_EQ(300u, rows.size());
  EXPECT_EQ(1u, stable->retain_calls);
  prefix.reset();
  stable.reset();
  source.reset();
  ASSERT_FALSE(weak.expired());
  for (size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(0, std::memcmp(rows[i], copied.data() + i * 3 * sizeof(float),
                             3 * sizeof(float)));
  }
  lifetime.reset();
  EXPECT_TRUE(weak.expired());
}

// Deliberately recycles the iterator's scratch row and has no stable-data
// capability. Copying must happen before the next row is read.
class ReusingHolder : public IndexHolder {
 public:
  size_t count() const override {
    return 512;
  }
  size_t dimension() const override {
    return 4;
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DT_FP32;
  }
  size_t element_size() const override {
    return 4 * sizeof(float);
  }
  bool multipass() const override {
    return true;
  }
  Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    struct ReusingIterator : Iterator {
      const void *data() const override {
        for (size_t d = 0; d < row.size(); ++d) row[d] = float(index * 4 + d);
        return row.data();
      }
      bool is_valid() const override {
        return index < 512;
      }
      uint64_t key() const override {
        return index;
      }
      void next() override {
        ++index;
      }
      size_t index = 0;
      mutable std::array<float, 4> row{};
    };
    return std::make_unique<ReusingIterator>();
  }
  size_t iterator_calls = 0;
};

TEST(PqTrainingSamples, ReusedIteratorBuffersRequireCopying) {
  auto holder = std::make_shared<ReusingHolder>();
  int sentinel = 0;
  std::vector<const void *> rows{&sentinel};
  std::shared_ptr<const void> lifetime = std::make_shared<int>(7);
  const auto owner = lifetime;
  EXPECT_EQ(core::IndexError_NotImplemented,
            BorrowPqTrainingSamples(holder, 65536, holder->element_size(),
                                    &rows, &lifetime));
  EXPECT_EQ(0u, holder->iterator_calls);
  ASSERT_EQ(1u, rows.size());
  EXPECT_EQ(&sentinel, rows[0]);
  EXPECT_EQ(owner, lifetime);
  std::vector<uint8_t> copied;
  ASSERT_TRUE(
      CollectPqTrainingSamples(holder, 65536, holder->element_size(), &copied));
  for (size_t i = 0; i < holder->count(); ++i) {
    std::array<float, 4> row;
    std::memcpy(row.data(), copied.data() + i * sizeof(row), sizeof(row));
    for (size_t d = 0; d < row.size(); ++d) EXPECT_EQ(float(i * 4 + d), row[d]);
  }
}

class FailingHolder : public StableHolder {
 public:
  using StableHolder::StableHolder;
  Iterator::Pointer create_iterator() override {
    struct FailingIterator : Iterator {
      FailingIterator(Iterator::Pointer input, bool on_data)
          : input_(std::move(input)), on_data_(on_data) {}
      const void *data() const override {
        if (on_data_) error_ = core::IndexError_ReadData;
        return input_->data();
      }
      bool is_valid() const override {
        bool valid = input_->is_valid();
        if (!valid) error_ = core::IndexError_ReadData;
        return valid;
      }
      int status() const override {
        return error_;
      }
      uint64_t key() const override {
        return input_->key();
      }
      void next() override {
        input_->next();
      }
      Iterator::Pointer input_;
      bool on_data_;
      mutable int error_ = 0;
    };
    return std::make_unique<FailingIterator>(source_->create_iterator(),
                                             fail_on_data);
  }
  bool fail_on_data = false;
};

TEST(PqTrainingSamples, ReadErrorsLeaveBothOutputsUnchanged) {
  for (bool on_data : {false, true}) {
    auto holder =
        std::make_shared<FailingHolder>(MakeSource<IndexMeta::DT_FP32>(512, 4));
    holder->fail_on_data = on_data;
    IndexHolder::Pointer input = holder;
    if (on_data) {
      input = std::make_shared<core::PrefixIndexHolder>(
          input, 300, IndexMeta(IndexMeta::DT_FP32, 4));
    }
    int sentinel = 0;
    std::vector<const void *> rows{&sentinel};
    std::shared_ptr<const void> lifetime = std::make_shared<int>(7);
    const auto owner = lifetime;
    EXPECT_EQ(core::IndexError_ReadData,
              BorrowPqTrainingSamples(input, 65536, 4 * sizeof(float), &rows,
                                      &lifetime));
    ASSERT_EQ(1u, rows.size());
    EXPECT_EQ(&sentinel, rows[0]);
    EXPECT_EQ(owner, lifetime);
    std::vector<uint8_t> copied{0x5a};
    EXPECT_FALSE(
        CollectPqTrainingSamples(input, 65536, 4 * sizeof(float), &copied));
    EXPECT_EQ(std::vector<uint8_t>{0x5a}, copied);
  }
}

TEST(PqTrainingSamples, ReadOnlyTrainingBorrowsForBothPrecisionsAndMetrics) {
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct"}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(metric);
      auto source = MakeSource(type, 512, 17);
      auto stable = std::make_shared<StableHolder>(source);
      IndexMeta meta(type, 17);
      meta.set_metric(metric, 0, ailego::Params());
      ailego::Params params;
      params.set("num_chunk", uint32_t{4});
      params.set("thread_count", uint32_t{2});
      PqInt8Quantizer quantizer;
      ASSERT_EQ(0, quantizer.init(meta, params));
      std::vector<uint8_t> before;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &before));
      ASSERT_EQ(0, quantizer.train(stable));
      EXPECT_EQ(1u, stable->retain_calls);
      std::vector<uint8_t> after;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &after));
      EXPECT_EQ(before, after);
      auto iter = source->create_iterator();
      std::vector<uint8_t> code(quantizer.quantized_datapoint_vector_length());
      std::vector<float> lut(quantizer.quantized_query_vector_length() / 4);
      quantizer.quantize_data(iter->data(), code.data());
      quantizer.quantize_query(iter->data(), lut.data());
      EXPECT_TRUE(std::isfinite(
          quantizer.calc_distance_dp_query(code.data(), lut.data())));
      std::string blob;
      ASSERT_EQ(0, quantizer.serialize(&blob));
      PqInt8Quantizer restored;
      ASSERT_EQ(0, restored.init(meta, params));
      ASSERT_EQ(0, restored.deserialize(blob));
      EXPECT_EQ(quantizer.calc_distance_dp_query(code.data(), lut.data()),
                restored.calc_distance_dp_query(code.data(), lut.data()));
    }
  }
}

TEST(PqTrainingSamples, MutatingTrainingKeepsTheCopyingPath) {
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (int mode : {0, 1, 2}) {
      if (mode == 2 && type == IndexMeta::DT_FP16) continue;
      auto source = MakeSource(type, 512, 8);
      auto stable = std::make_shared<StableHolder>(source);
      stable->retain_result = core::IndexError_ReadData;
      IndexMeta meta(type, 8);
      meta.set_metric(mode == 0 ? "Cosine" : "SquaredEuclidean", 0,
                      ailego::Params());
      ailego::Params params;
      params.set("num_chunk", uint32_t{4});
      params.set("thread_count", uint32_t{1});
      if (mode == 1) params.set("use_zero_mean", true);
      if (mode == 2) {
        params.set("rotate_type", "opq");
        params.set("opq_iter", uint32_t{2});
        params.set("opq_pq_iter", uint32_t{1});
      }
      PqInt8Quantizer quantizer;
      ASSERT_EQ(0, quantizer.init(meta, params));
      std::vector<uint8_t> before, after;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &before));
      ASSERT_EQ(0, quantizer.train(stable));
      EXPECT_EQ(0u, stable->retain_calls);
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(PqTrainingSamples, OnlyUnsupportedCapabilitiesPermitFallback) {
  for (int error : {core::IndexError_NotImplemented, core::IndexError_ReadData,
                    core::IndexError_Canceled}) {
    auto stable =
        std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(512, 8));
    stable->retain_result = error;
    IndexMeta meta(IndexMeta::DT_FP32, 8);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    ailego::Params params;
    params.set("num_chunk", uint32_t{4});
    PqInt8Quantizer quantizer;
    ASSERT_EQ(0, quantizer.init(meta, params));
    EXPECT_EQ(error == core::IndexError_NotImplemented ? 0 : error,
              quantizer.train(stable));
    EXPECT_EQ(error == core::IndexError_NotImplemented ? 1u : 0u,
              stable->iterator_calls);
  }
  auto stable =
      std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(512, 8));
  stable->null_lifetime = true;
  std::vector<const void *> rows;
  std::shared_ptr<const void> lifetime;
  EXPECT_EQ(core::IndexError_Runtime,
            BorrowPqTrainingSamples(stable, 65536, 8 * sizeof(float), &rows,
                                    &lifetime));
  EXPECT_EQ(0u, stable->iterator_calls);
}

TEST(PqTrainingSamples, TrainingReleasesBorrowedSourceAfterWorkersFinish) {
  auto source = MakeSource<IndexMeta::DT_FP32>(512, 8);
  std::weak_ptr<IndexHolder> weak = source;
  auto stable = std::make_shared<StableHolder>(source);
  source.reset();
  IndexMeta meta(IndexMeta::DT_FP32, 8);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{2});
  PqInt8Quantizer quantizer;
  ASSERT_EQ(0, quantizer.init(meta, params));
  ASSERT_EQ(0, quantizer.train(std::move(stable)));
  EXPECT_TRUE(weak.expired());
}

// Pick a row width above the string inline capacity. NumericalVectorArray
// appends the first row to a fresh string once per chunk. Measure the capacity
// using this standard library rather than hardcoding a growth policy.
constexpr size_t kWidth = 43;
constexpr size_t kDim = 2 * kWidth;
size_t FirstRowBytes() {
  std::string row;
  row.append(kWidth * sizeof(float), 'x');
  return row.capacity() + 1;
}

IndexMeta TrainingMeta() {
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  return meta;
}

ailego::Params TrainingParams() {
  ailego::Params params;
  params.set("num_chunk", uint32_t{2});
  params.set("thread_count", uint32_t{1});
  // With fewer than k rows this selects every row without replacement.
  params.set("markov_chain_length", uint32_t{0});
  return params;
}

template <class Pq>
class PqPublication : public ::testing::Test {};
using Codecs =
    ::testing::Types<PqInt4Quantizer, PqInt8Quantizer, PqFastQuantizer>;
TYPED_TEST_SUITE(PqPublication, Codecs);

struct Snapshot {
  std::string blob;
  std::vector<uint8_t> code;
  std::vector<uint8_t> query;
  float distance = 0;

  template <class Pq>
  void capture(Pq &pq) {
    ASSERT_EQ(0, pq.serialize(&blob));
    code.resize(pq.quantized_datapoint_vector_length());
    query.resize(pq.quantized_query_vector_length());
    std::vector<float> row(kDim, 0.25f);
    pq.quantize_data(row.data(), code.data());
    row[0] = 2.0f;
    pq.quantize_query(row.data(), query.data());
    if constexpr (std::is_same_v<Pq, PqFastQuantizer>) {
      std::vector<uint8_t> packed(fast_scan_packed_block_size(2));
      ASSERT_EQ(0, pq.pack_codes(code.data(), 1, code.size(), packed.data()));
      pq.calc_distance_packed_block(packed.data(), 1, query.data(), &distance);
    } else {
      distance = pq.calc_distance_dp_query(code.data(), query.data());
    }
    EXPECT_TRUE(std::isfinite(distance));
  }

  template <class Pq>
  void check(Pq &pq) const {
    Snapshot current;
    ASSERT_NO_FATAL_FAILURE(current.capture(pq));
    EXPECT_TRUE(blob == current.blob);
    EXPECT_EQ(code, current.code);
    EXPECT_EQ(query, current.query);
    EXPECT_EQ(distance, current.distance);
  }
};

TYPED_TEST(PqPublication, FirstTrainingReusesInitBufferEvenAfterFailure) {
  TypeParam pq;
  auto params = TrainingParams();
  ASSERT_EQ(0, pq.init(TrainingMeta(), params));
  auto input = MakeSource<IndexMeta::DT_FP32>(9, kDim);
  AllocationProbe first{FirstRowBytes(), true, 1};
  EXPECT_EQ(core::IndexError_NoMemory, first.train(pq, input));
  EXPECT_EQ(1, first.hits.load());

  // The first successful train must not allocate a second full codebook.
  constexpr size_t k = std::is_same_v<TypeParam, PqInt8Quantizer> ? 256 : 16;
  AllocationProbe codebook{k * kDim * sizeof(float), false, 1};
  ASSERT_EQ(0, codebook.train(pq, input));
  EXPECT_EQ(0, codebook.hits.load());
  Snapshot original;
  original.capture(pq);
  EXPECT_EQ(core::IndexError_NoMemory, codebook.train(pq, input));
  EXPECT_EQ(1, codebook.hits.load());
  original.check(pq);
}

TYPED_TEST(PqPublication, ChunkAndTableFailuresPreserveTrainedOrRestoredModel) {
  auto params = TrainingParams();
  params.set("use_zero_mean", true);
  TypeParam trained;
  ASSERT_EQ(0, trained.init(TrainingMeta(), params));
  ASSERT_EQ(0, trained.train(MakeSource<IndexMeta::DT_FP32>(9, kDim)));
  std::string blob;
  ASSERT_EQ(0, trained.serialize(&blob));
  TypeParam restored;
  ASSERT_EQ(0, restored.init(TrainingMeta(), params));
  ASSERT_EQ(0, restored.deserialize(blob));
  auto input = MakeSource<IndexMeta::DT_FP32>(13, kDim);
  for (auto *pq : {&trained, &restored}) {
    SCOPED_TRACE(pq == &trained ? "trained" : "restored");
    Snapshot before;
    before.capture(*pq);
    auto bad = std::make_shared<FailingHolder>(input);
    EXPECT_EQ(core::IndexError_ReadData, pq->train(bad));
    before.check(*pq);

    AllocationProbe second{FirstRowBytes(), true, 2};
    EXPECT_EQ(core::IndexError_NoMemory, second.train(*pq, input));
    EXPECT_EQ(2, second.hits.load());
    before.check(*pq);

    // The SDC table (FastScan uses a zero vector for the norms) is built
    // after both chunks have finished writing the new codebook.
    constexpr size_t k = std::is_same_v<TypeParam, PqInt8Quantizer> ? 256 : 16;
    constexpr size_t elements =
        std::is_same_v<TypeParam, PqFastQuantizer> ? kWidth : 2 * k * k;
    AllocationProbe table{elements * sizeof(float), false, 1};
    EXPECT_EQ(core::IndexError_NoMemory, table.train(*pq, input));
    EXPECT_EQ(1, table.hits.load());
    before.check(*pq);
    ASSERT_EQ(0, pq->train(input));
    Snapshot after;
    after.capture(*pq);
    EXPECT_TRUE(before.blob != after.blob);
  }
}

TYPED_TEST(PqPublication, OpqRoundAndFinalTrainingKeepPreviousRotation) {
  auto params = TrainingParams();
  params.set("rotate_type", std::string("opq"));
  params.set("opq_iter", uint32_t{2});
  params.set("opq_pq_iter", uint32_t{1});
  TypeParam pq;
  ASSERT_EQ(0, pq.init(TrainingMeta(), params));
  auto input = MakeSource<IndexMeta::DT_FP32>(13, kDim);
  ASSERT_EQ(0, pq.train(MakeSource<IndexMeta::DT_FP32>(9, kDim)));
  Snapshot before;
  before.capture(pq);
  // Two chunks per round. Fail at the start of round two, then at the
  // start of the final full training after the OPQ loop.
  for (int occurrence : {3, 5}) {
    AllocationProbe fault{FirstRowBytes(), true, occurrence};
    EXPECT_EQ(core::IndexError_NoMemory, fault.train(pq, input));
    EXPECT_EQ(occurrence, fault.hits.load());
    before.check(pq);
  }
  ASSERT_EQ(0, pq.train(input));
  Snapshot after;
  after.capture(pq);
  EXPECT_TRUE(before.blob != after.blob);
}

TEST(PqPublicationBorrowed, ImportSurvivesFailureAndRowsOutliveWorker) {
  PqInt8Quantizer pq;
  auto params = TrainingParams();
  ASSERT_EQ(0, pq.init(TrainingMeta(), params));
  std::vector<float> codebook(kDim * 256, 0.5f);
  ASSERT_EQ(
      0, pq.import_codebook(codebook.data(), codebook.size() * sizeof(float)));
  Snapshot before;
  before.capture(pq);
  auto stable =
      std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(13, kDim));
  std::weak_ptr<IndexHolder> wrapper = stable;
  std::shared_ptr<const void> owner;
  ASSERT_EQ(0, stable->retain_stable_data(&owner));
  std::weak_ptr<const void> rows = owner;
  owner.reset();
  AllocationProbe fault{FirstRowBytes(), true, 2};
  fault.source = &rows;
  ASSERT_EQ(core::IndexError_NoMemory, fault.train(pq, std::move(stable)));
  EXPECT_EQ(2, fault.hits.load());
  EXPECT_TRUE(fault.retained);
  EXPECT_TRUE(wrapper.expired());
  EXPECT_TRUE(rows.expired());
  before.check(pq);
  auto retry =
      std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(13, kDim));
  ASSERT_EQ(0, pq.train(retry));
  EXPECT_EQ(1u, retry->retain_calls);
  Snapshot after;
  after.capture(pq);
  EXPECT_TRUE(before.blob != after.blob);
}

TEST(PqChunkGroup, JoinsRunningWorkerWhenSecondSubmissionFails) {
  struct RejectSecond : core::IndexThreads::TaskGroup {
    core::SingleQueueIndexThreads pool{1, false};
    Pointer group = pool.make_group();
    std::promise<void> started, release;
    int submitted = 0;
    std::atomic<bool> completed{false};
    void submit(ailego::ClosureHandler &&task) override {
      if (++submitted == 2) {
        started.get_future().wait();
        throw std::bad_alloc();
      }
      group->submit(std::move(task));
    }
    void wait_finish() override {
      release.set_value();
      group->wait_finish();
    }
    bool is_finished() const override {
      return group->is_finished();
    }
  } group;
  int ret = PqTraining::ForEachChunk(group, 2, 4, [&](size_t m) {
    group.started.set_value();
    group.release.get_future().wait();
    group.completed = true;
    return core::IndexError_Busy;
  });
  EXPECT_EQ(core::IndexError_NoMemory, ret);
  EXPECT_EQ(2, group.submitted);
  EXPECT_TRUE(group.completed);
  EXPECT_TRUE(group.is_finished());
}

TEST(PqChunkGroup, PreservesWorkerStatusAndStopsRemainingChunks) {
  core::SingleQueueIndexThreads pool(1, false);
  for (int error : {core::IndexError_ReadData, core::IndexError_Busy,
                    core::IndexError_Runtime}) {
    auto group = pool.make_group();
    int calls = 0;
    int ret = PqTraining::ForEachChunk(*group, 1, 4, [&](size_t m) {
      ++calls;
      if (m == 0) return 0;
      if (error == core::IndexError_Runtime) throw std::runtime_error("chunk");
      return error;
    });
    EXPECT_EQ(error, ret);
    EXPECT_EQ(2, calls);
    EXPECT_TRUE(group->is_finished());
  }
}

}  // namespace
}  // namespace zvec::turbo
