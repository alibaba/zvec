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
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <turbo/algorithm/kmeans.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/params.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/holder_cluster.h"
#include "algorithm/cluster/turbo_kmeans_context.h"
#include "metric/metric_params.h"
#include "quantizer/record_quantizer.h"
#include "utility/budgeted_input_policy.h"
#include "utility/temporary_buffer_storage.h"
#include "zvec/core/framework/index_framework.h"
#include "../../../ailego/buffer/pool_payload_budget.h"
#include "../../../lloyd_allocation_probe.h"

using namespace zvec::core;
using namespace zvec::ailego;

namespace {

void CheckRotatedIntegerCentroid(IndexMeta::DataType type, size_t count,
                                 const Params &params) {
  constexpr size_t dim = 64;
  const auto units = type == IndexMeta::DT_INT8
                         ? dim + 4 * sizeof(float) + sizeof(int32_t)
                         : dim + 8 * sizeof(float);
  IndexMeta meta(type, units);
  const auto record_size = meta.element_size();
  Params metric_params;
  metric_params.set(QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_NAME,
                    "SquaredEuclidean");
  meta.set_metric("QuantizedInteger", 0, metric_params);
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  std::array<double, dim> sum{};
  for (size_t id = 0; id < count; ++id) {
    std::array<float, dim> row;
    for (size_t j = 0; j < dim; ++j) row[j] = id + j;
    // A fixed quarter-turn keeps the original input reproducible.
    std::swap(row[0], row[32]);
    row[0] = -row[0];
    std::vector<int8_t> record(record_size);
    RecordQuantizer::quantize_record(row.data(), dim, meta.data_type(), true,
                                     record.data());
    features->emplace(record.data());
    RecordQuantizer::unquantize_record(record.data(), dim, meta.data_type(),
                                       row.data());
    for (size_t j = 0; j < dim; ++j) sum[j] += row[j];
  }

  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(1);
  IndexCluster::CentroidList centroids;
  ASSERT_EQ(0, cluster->cluster(centroids));
  ASSERT_EQ(1u, centroids.size());
  ASSERT_EQ(meta.element_size(), centroids.front().size());
  ASSERT_EQ(count, centroids.front().follows());

  auto metric = IndexFactory::CreateMetric(meta.metric_name());
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(meta, metric_params));
  std::array<float, dim> mean;
  for (size_t j = 0; j < dim; ++j) mean[j] = sum[j] / count;
  std::vector<int8_t> expected(record_size);
  RecordQuantizer::quantize_record(mean.data(), dim, meta.data_type(), true,
                                   expected.data());
  float expected_score, score;
  const auto distance = metric->distance();
  distance(expected.data(), features->element(0), meta.dimension(),
           &expected_score);
  distance(centroids.front().feature(), features->element(0), meta.dimension(),
           &score);
  EXPECT_NEAR(expected_score, score, 1e-2f);
}

TEST(OptKmeansCluster, CosineRecordsKeepNormSeparateFromLloydCoordinates) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t overhead = VecBufferPool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   std::max<size_t>(16UL << 20, overhead + (8UL << 20))));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexMeta raw(IndexMeta::DT_FP32, 8);
  raw.set_metric("Cosine", 0, Params());
  IndexQueryMeta query(IndexMeta::DT_FP32, raw.dimension());
  for (auto name : {"Fp32Quantizer", "Fp16Quantizer"}) {
    SCOPED_TRACE(name);
    auto quantizer = IndexFactory::CreateQuantizer(name);
    ASSERT_NE(nullptr, quantizer);
    ASSERT_EQ(0, quantizer->init(raw, Params()));
    const auto &meta = quantizer->meta();
    ASSERT_EQ(sizeof(float), meta.extra_meta_size());
    IndexCluster::CentroidList seeds;
    for (size_t i = 0; i < 2; ++i) {
      std::array<float, 8> row{};
      row[i] = 2.0f;
      IndexQueryMeta encoded;
      std::string record;
      ASSERT_EQ(0, quantizer->quantize(row.data(), query, &record, &encoded));
      ASSERT_EQ(meta.element_size(), record.size());
      seeds.emplace_back(record.data(), record.size());
    }
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    for (size_t i = 0; i < 64; ++i) features->emplace(seeds[i % 2].feature());

    for (bool paged : {false, true}) {
      SCOPED_TRACE(paged);
      Params params;
      if (paged) params.set(CLUSTER_TRAINING_STORAGE_PATH, "./cosine-training");
      auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
      ASSERT_NE(nullptr, cluster);
      ASSERT_EQ(0, cluster->init(meta, params));
      ASSERT_EQ(0, cluster->mount(features));

      // Existing cosine centroids include a norm and can be used for
      // assignment.
      auto centroids = seeds;
      std::vector<uint32_t> labels;
      ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
      ASSERT_EQ(features->count(), labels.size());
      for (size_t i = 0; i < labels.size(); ++i) EXPECT_EQ(i % 2, labels[i]);
      ASSERT_EQ(0, cluster->classify(threads, centroids));
      for (const auto &c : centroids) EXPECT_EQ(32u, c.similars().size());

      // Lloyd returns only the coordinates. Both groups contain identical rows.
      ASSERT_EQ(0, cluster->cluster(threads, centroids));
      ASSERT_EQ(seeds.size(), centroids.size());
      const size_t bytes = meta.element_size() - meta.extra_meta_size();
      for (size_t i = 0; i < seeds.size(); ++i) {
        EXPECT_EQ(seeds[i].buffer().substr(0, bytes), centroids[i].buffer());
      }
    }
  }
}

TEST(OptKmeansCluster, CosineAutoPagingIgnoresTrailingNorm) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t meta_bytes =
      VecBufferPool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   std::max<size_t>(16UL << 20, meta_bytes + (8UL << 20))));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexMeta raw(IndexMeta::DT_FP32, 8);
  raw.set_metric("Cosine", 0, Params());
  IndexQueryMeta query(IndexMeta::DT_FP32, raw.dimension());
  auto quantizer = IndexFactory::CreateQuantizer("Fp16Quantizer");
  ASSERT_NE(nullptr, quantizer);
  ASSERT_EQ(0, quantizer->init(raw, Params()));
  const auto &meta = quantizer->meta();
  const size_t coord_bytes =
      IndexMeta::ElementSizeof(meta.data_type(), meta.dimension());
  ASSERT_GT(meta.element_size(), coord_bytes);

  // Choose a row count whose coordinate matrix stays below the actual paging
  // threshold (EstimatedOverheadBytes + 1 batch), while counting the trailing
  // norm would exceed the threshold and OOM under `room`.
  const size_t batch_coord_bytes = 32U * coord_bytes;
  const size_t batch_record_bytes = 32U * meta.element_size();
  const size_t base_overhead =
      TemporaryBufferStorage::EstimatedOverheadBytes(meta_bytes);
  const size_t full_batches = (base_overhead * 9U / 10U) / batch_coord_bytes;
  const size_t count = full_batches * 32U;
  const size_t coord_matrix = count * coord_bytes;
  const size_t record_matrix = count * meta.element_size();
  const size_t coord_overhead =
      TemporaryBufferStorage::EstimatedOverheadBytes(coord_matrix);
  const size_t record_overhead =
      TemporaryBufferStorage::EstimatedOverheadBytes(record_matrix);
  ASSERT_LE(coord_matrix - batch_coord_bytes, coord_overhead);
  ASSERT_GT(record_matrix - batch_record_bytes, record_overhead);
  const size_t room = coord_matrix + (record_overhead - coord_matrix) / 2U;
  ASSERT_GT(room, coord_matrix + batch_coord_bytes + (32UL << 10));
  ASSERT_LT(room, record_overhead);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(std::max<size_t>(
                   16UL << 20, record_overhead + (8UL << 20))));

  std::array<float, 8> row{};
  row[0] = 2.0f;
  IndexQueryMeta encoded;
  std::string record;
  ASSERT_EQ(0, quantizer->quantize(row.data(), query, &record, &encoded));
  ASSERT_EQ(meta.element_size(), record.size());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  features->reserve(count);
  for (size_t i = 0; i < count; ++i) features->emplace(record.data());

  Params params;
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  params.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(1);

  IndexCluster::CentroidList centroids;
  {
    const size_t fixed = pool.external_used() + pool.metadata_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    MemoryReservation filler;
    filler.add(pool.capacity() - fixed - room);
    ASSERT_EQ(0, cluster->cluster(threads, centroids));
  }
  ASSERT_EQ(1u, centroids.size());
  EXPECT_EQ(count, centroids.front().follows());
  EXPECT_EQ(record.substr(0, coord_bytes), centroids.front().buffer());
}

TEST(OptKmeansCluster, RotatedIntegerCentroidsUseDecodedCoordinates) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  for (const bool buffered : {false, true}) {
    ASSERT_EQ(
        0, PoolPayloadBudget::get_instance().init(buffered ? (64U << 20) : 0));
    Params params;
    if (buffered)
      params.set(CLUSTER_TRAINING_STORAGE_PATH, "./rotated-integer-training");
    for (const auto type : {IndexMeta::DT_INT8, IndexMeta::DT_INT4}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(buffered);
      CheckRotatedIntegerCentroid(type, 32, params);
    }
  }
  // Both stores must size the tail using decoded coordinates.
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64U << 20));
  for (bool paged : {false, true}) {
    Params params;
    params.set(CLUSTER_BUDGET_WORKSPACE, true);
    if (paged)
      params.set(CLUSTER_TRAINING_STORAGE_PATH, "./rotated-integer-training");
    for (const auto type : {IndexMeta::DT_INT8, IndexMeta::DT_INT4}) {
      CheckRotatedIntegerCentroid(type, 33, params);
    }
  }
}

// Generate vectors on demand in one reused, deliberately unaligned buffer.
// There is no backing full corpus whose pointers the streaming path can retain.
class StreamingTestHolder : public IndexHolder {
 public:
  StreamingTestHolder(size_t dim, size_t count,
                      IndexMeta::DataType type = IndexMeta::DT_FP32,
                      const std::string &metric = "SquaredEuclidean")
      : meta_(type, dim), actual_count(count), reported_count(count) {
    meta_.set_metric(metric, 0, Params());
  }

  class Iterator : public IndexHolder::Iterator {
   public:
    explicit Iterator(StreamingTestHolder *owner)
        : owner_(owner), buffer_(owner->element_size() + 1) {
      ++owner_->live_iterators;
    }
    ~Iterator() override {
      --owner_->live_iterators;
    }
    const void *data() const override {
      ++owner_->reads;
      if (owner_->on_read) owner_->on_read(index_);
      if (index_ == owner_->null_at) return nullptr;
      owner_->fill(index_, buffer_.data() + 1);
      return buffer_.data() + 1;
    }
    bool is_valid() const override {
      return index_ < owner_->actual_count;
    }
    uint64_t key() const override {
      return 1000000 - index_;
    }
    void next() override {
      std::fill(buffer_.begin(), buffer_.end(), '\xff');
      ++index_;
    }

   private:
    StreamingTestHolder *owner_;
    mutable std::vector<char> buffer_;
    size_t index_{0};
  };

  size_t count() const override {
    return reported_count;
  }
  size_t dimension() const override {
    return meta_.dimension();
  }
  IndexMeta::DataType data_type() const override {
    return meta_.data_type();
  }
  size_t element_size() const override {
    return meta_.element_size();
  }
  bool multipass() const override {
    return true;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterations;
    if (fail_iterator) return nullptr;
    return IndexHolder::Iterator::Pointer(new Iterator(this));
  }

  float value(size_t index, size_t dim) const {
    // Small signed values exercise all encodings, including signed nibbles,
    // without overflowing integer centroid sums or FP16 squared distances.
    // Separated directions keep every seeded cluster nonempty for both L2 and
    // IP; collinear integer IP seeds would exercise the existing NaN-to-integer
    // conversion for empty centroids instead of the input-loading contract.
    const size_t groups = std::min<size_t>(3, dimension());
    return (dim % groups == index % groups ? 6.0f : -2.0f) +
           static_cast<float>((index / groups) % 2) + offset;
  }

  template <typename T>
  void fill_numeric(size_t index, char *out) const {
    for (size_t d = 0; d < dimension(); ++d) {
      const T component(value(index, d));
      std::memcpy(out + d * sizeof(T), &component, sizeof(T));
    }
  }

  void fill(size_t index, char *out) const {
    switch (data_type()) {
      case IndexMeta::DT_FP16:
        fill_numeric<Float16>(index, out);
        break;
      case IndexMeta::DT_FP32:
        fill_numeric<float>(index, out);
        break;
      case IndexMeta::DT_FP64:
        fill_numeric<double>(index, out);
        break;
      case IndexMeta::DT_INT8:
        fill_numeric<int8_t>(index, out);
        break;
      case IndexMeta::DT_INT16:
        fill_numeric<int16_t>(index, out);
        break;
      case IndexMeta::DT_INT4: {
        NibbleVector<int32_t> packed(dimension());
        for (size_t d = 0; d < dimension(); ++d) {
          packed.set(d, static_cast<int8_t>(value(index, d)));
        }
        std::memcpy(out, packed.data(), element_size());
        break;
      }
      default:
        ADD_FAILURE() << "Unsupported test data type";
    }
  }

  IndexMeta meta_;
  size_t actual_count;
  size_t reported_count;
  size_t iterations{0};
  size_t reads{0};
  size_t live_iterators{0};
  size_t null_at{std::numeric_limits<size_t>::max()};
  std::function<void(size_t)> on_read;
  bool fail_iterator{false};
  float offset{0};
};

CompactIndexFeatures::Pointer Materialize(StreamingTestHolder &holder) {
  auto features = std::make_shared<CompactIndexFeatures>(holder.meta_);
  features->reserve(holder.actual_count);
  for (auto iter = holder.create_iterator(); iter->is_valid(); iter->next()) {
    features->emplace(iter->data());
  }
  return features;
}

void ExpectSameCentroids(const IndexCluster::CentroidList &expected,
                         const IndexCluster::CentroidList &actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(expected[i].buffer(), actual[i].buffer());
    EXPECT_DOUBLE_EQ(expected[i].score(), actual[i].score());
    EXPECT_EQ(expected[i].follows(), actual[i].follows());
    EXPECT_TRUE(actual[i].similars().empty());
  }
}

TEST(OptKmeansCluster, WorkerFailurePreservesSeedsAndCanRetry) {
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_INT4}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct"}) {
      SCOPED_TRACE(metric);
      SCOPED_TRACE(static_cast<int>(type));
      StreamingTestHolder holder(128, 65, type, metric);
      auto features = Materialize(holder);
      auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
      ASSERT_NE(nullptr, cluster);
      ASSERT_EQ(0, cluster->init(holder.meta_, Params()));
      ASSERT_EQ(0, cluster->mount(features));
      IndexCluster::CentroidList seeds;
      for (size_t i = 0; i < 3; ++i)
        seeds.emplace_back(features->element(i), features->element_size());
      auto output = seeds;
      auto fault = AllocationProbe::LloydBatch(features->element_size());
      EXPECT_EQ(IndexError_NoMemory,
                fault.run([&] { return cluster->cluster(threads, output); }));
      EXPECT_GT(fault.hits.load(), 0);
      ExpectSameCentroids(seeds, output);
      ASSERT_EQ(0, cluster->cluster(threads, output));
      ASSERT_FALSE(output.empty());
    }
  }
}

TEST(OptKmeansCluster, PublicationRespectsBudgetAndPreservesSeeds) {
  // One seeded tail-only round has allocated all its Lloyd buffers by the
  // time it submits the task. Only released matrices can fund publication.
  struct TightBudget : SingleQueueIndexThreads {
    TightBudget() : SingleQueueIndexThreads(1, false) {}
    TaskGroup::Pointer make_group() override {
      filler.add(MemoryLimitPool::get_instance().available());
      return SingleQueueIndexThreads::make_group();
    }
    MemoryReservation filler;
  };
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  const size_t overhead = VecBufferPool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   std::max<size_t>(16UL << 20, overhead + (8UL << 20))));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  // Narrow rows cannot fund the list. For wider rows the two released
  // matrices cover ~1.5 lists, enough for a list and one nonempty row.
  constexpr size_t wide =
      sizeof(IndexCluster::Centroid) * 3 / (4 * sizeof(float));
  for (size_t dim : {size_t{1}, wide}) {
    SCOPED_TRACE(dim);
    StreamingTestHolder holder(dim, 16);
    auto features = Materialize(holder);
    IndexCluster::Centroid seed(features->element(0), features->element_size());
    IndexCluster::CentroidList seeds(16, seed);
    auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
    ASSERT_NE(nullptr, cluster);
    Params params;
    params.set(CLUSTER_BUDGET_WORKSPACE, true);
    params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
    ASSERT_EQ(0, cluster->init(holder.meta_, params));
    ASSERT_EQ(0, cluster->mount(features));
    auto output = seeds;
    EXPECT_EQ(IndexError_NoMemory,
              cluster->cluster(std::make_shared<TightBudget>(), output));
    ExpectSameCentroids(seeds, output);
    EXPECT_EQ(baseline, pool.external_used());
    ASSERT_EQ(0, cluster->cluster(threads, output));
    EXPECT_EQ(seeds.size(), output.size());
    if (dim == wide) {
      params.set(OPTKMEANS_CLUSTER_PURGE_EMPTY, true);
      ASSERT_EQ(0, cluster->update(params));
      output = seeds;
      ASSERT_EQ(0, cluster->cluster(std::make_shared<TightBudget>(), output));
      ASSERT_EQ(1u, output.size());
      EXPECT_EQ(holder.count(), output.front().follows());
    }
    EXPECT_EQ(baseline, pool.external_used());
  }
}

struct HolderTrainingCase {
  IndexMeta::DataType type;
  std::string metric;
  size_t dimension;
};

std::vector<HolderTrainingCase> HolderTrainingCases() {
  std::vector<HolderTrainingCase> cases;
  for (const auto type :
       {IndexMeta::DT_FP16, IndexMeta::DT_FP32, IndexMeta::DT_FP64,
        IndexMeta::DT_INT8, IndexMeta::DT_INT16, IndexMeta::DT_INT4}) {
    const std::vector<size_t> dims =
        type == IndexMeta::DT_INT4   ? std::vector<size_t>{8, 24, 40, 128}
        : type == IndexMeta::DT_INT8 ? std::vector<size_t>{4, 12, 36, 128}
                                     : std::vector<size_t>{1, 7, 33, 128};
    for (const auto *metric : {"SquaredEuclidean", "InnerProduct"}) {
      for (const auto dim : dims) cases.push_back({type, metric, dim});
    }
  }
  return cases;
}

class HolderTrainingTest : public ::testing::TestWithParam<HolderTrainingCase> {
};

}  // namespace

TEST(OptKmeansCluster, ResidentImportFailurePreservesSeedsAndCanRetry) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  const size_t overhead = VecBufferPool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   std::max<size_t>(16UL << 20, overhead + (8UL << 20))));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  constexpr size_t batch = TurboKmeansContext<float>::BatchCount;
  constexpr size_t dim = 1024, block = batch * dim * sizeof(float);
  auto holder = std::make_shared<StreamingTestHolder>(dim, batch + 1);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  ASSERT_EQ(0, cluster->init(holder->meta_, params));
  auto *fast = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, fast);
  std::vector<float> seed(dim, 1.0f);
  IndexCluster::CentroidList seeds;
  seeds.emplace_back(seed.data(), holder->element_size());
  auto output = seeds;
  {
    // The matrix fits before reading. The first append must request the
    // entire staging block, fail without advancing and leave seeds intact.
    MemoryReservation filler;
    ASSERT_GT(pool.available(), block + block / 2);
    filler.add(pool.available() - block - block / 2);
    EXPECT_EQ(IndexError_NoMemory,
              fast->cluster_holder(threads, holder, output));
    EXPECT_EQ(1u, holder->reads);
    EXPECT_EQ(0u, holder->live_iterators);
    ExpectSameCentroids(seeds, output);
  }
  EXPECT_EQ(baseline, pool.external_used());
  ASSERT_EQ(0, fast->cluster_holder(threads, holder, output));
  ASSERT_EQ(1u, output.size());
  EXPECT_EQ(holder->count(), output.front().follows());
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(OptKmeansCluster, BudgetedKmc2TrainsOnFullBatchesAndTail) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(
      0, PoolPayloadBudget::get_instance().init(std::max<size_t>(
             32UL << 20, VecBufferPool::metadata_bytes_for_page_count(1, true) +
                             (8UL << 20))));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  constexpr size_t count = 2 * TurboKmeansContext<float>::BatchCount + 1;
  for (bool paged : {false, true}) {
    for (bool af : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "paged=" << paged << " af=" << af);
      auto holder = std::make_shared<StreamingTestHolder>(64, count);
      auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
      ASSERT_NE(nullptr, cluster);
      Params params;
      params.set(CLUSTER_BUDGET_WORKSPACE, true);
      params.set(OPTKMEANS_CLUSTER_ASSUMPTION_FREE, af);
      params.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 4U);
      params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      if (paged) params.set(CLUSTER_TRAINING_STORAGE_PATH, "./kmc2-tail");
      ASSERT_EQ(0, cluster->init(holder->meta_, params));
      cluster->suggest(2);
      auto *fast = dynamic_cast<HolderCluster *>(cluster.get());
      ASSERT_NE(nullptr, fast);
      IndexCluster::CentroidList output;
      ASSERT_EQ(0, fast->cluster_holder(threads, holder, output));
      EXPECT_EQ(count, holder->reads);
      size_t assigned = 0;
      for (const auto &centroid : output) assigned += centroid.follows();
      EXPECT_EQ(count, assigned);
    }
  }
}

TEST(OptKmeansCluster, ExternalMatrixBudgetFailureCanRetry) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t batch =
      zvec::turbo::NumericalKmeansContext<float>::BatchCount;
  constexpr size_t dim = 1024;
  auto holder = std::make_shared<StreamingTestHolder>(dim, batch + 1);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(CLUSTER_TRAINING_STORAGE_PATH, "./lloyd-matrix-training");
  ASSERT_EQ(0, cluster->init(holder->meta_, params));
  cluster->suggest(1);
  auto fast = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, fast);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexCluster::CentroidList result;
  {
    // Reject storage creation before consuming any input.
    MemoryReservation filler;
    filler.add(pool.available());
    EXPECT_EQ(IndexError_NoMemory,
              fast->cluster_holder(threads, holder, result));
    EXPECT_EQ(0u, holder->iterations);
    EXPECT_TRUE(result.empty());
  }
  {
    // Keep the input block, then reject the first transposed write buffer.
    constexpr size_t remaining = batch * dim * sizeof(float) / 2;
    MemoryReservation filler;
    holder->on_read = [&](size_t row) {
      if (row + 1 != batch) return;
      ASSERT_GT(pool.available(), remaining);
      filler.add(pool.available() - remaining);
    };
    EXPECT_EQ(IndexError_NoMemory,
              fast->cluster_holder(threads, holder, result));
    holder->on_read = nullptr;
    EXPECT_EQ(batch, holder->reads);
    EXPECT_TRUE(result.empty());
  }
  ASSERT_EQ(0, fast->cluster_holder(threads, holder, result));
  ASSERT_EQ(1u, result.size());
  EXPECT_EQ(holder->count(), result.front().follows());
}

TEST_P(HolderTrainingTest, MatchesMountedFeatures) {
  const auto &param = GetParam();
  SCOPED_TRACE(::testing::Message()
               << "type=" << param.type << " metric=" << param.metric
               << " dim=" << param.dimension);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  for (const size_t count : {1u, 17u, 259u}) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);
    auto holder = std::make_shared<StreamingTestHolder>(
        param.dimension, count, param.type, param.metric);
    auto features = Materialize(*holder);
    auto mounted = IndexFactory::CreateCluster("OptKmeansCluster");
    auto streamed = IndexFactory::CreateCluster("OptKmeansCluster");
    ASSERT_NE(nullptr, mounted);
    ASSERT_NE(nullptr, streamed);
    ASSERT_EQ(0, mounted->init(holder->meta_, Params()));
    ASSERT_EQ(0, streamed->init(holder->meta_, Params()));
    ASSERT_EQ(0, mounted->mount(features));
    auto fast = dynamic_cast<HolderCluster *>(streamed.get());
    ASSERT_NE(nullptr, fast);
    // Identical explicit seeds avoid random initialization in this
    // comparison.
    IndexCluster::CentroidList seeds;
    const size_t seed_count = std::min({size_t{3}, count, param.dimension});
    for (size_t i = 0; i < seed_count; ++i) {
      seeds.emplace_back(features->element(i), features->element_size());
    }
    auto expected = seeds;
    ASSERT_EQ(0, mounted->cluster(threads, expected));
    for (const auto &centroid : expected) {
      ASSERT_GT(centroid.follows(), 0u);
    }
    const size_t before = holder->iterations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto actual = seeds;
      ASSERT_EQ(0, fast->cluster_holder(threads, holder, actual));
      ExpectSameCentroids(expected, actual);
      EXPECT_EQ(0u, holder->live_iterators);
    }
    EXPECT_EQ(before + 2, holder->iterations);
    EXPECT_EQ(count * 3, holder->reads);
    if (count == 259) {
      // Compare both budgeted backends with the same seeds and tail.
      auto &pool = MemoryLimitPool::get_instance();
      const auto previous = pool.capacity();
      auto restore =
          ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
      const size_t overhead =
          VecBufferPool::metadata_bytes_for_page_count(1, true);
      ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                       std::max<size_t>(16UL << 20, overhead + (8UL << 20))));
      for (bool paged : {false, true}) {
        SCOPED_TRACE(paged);
        Params params;
        params.set(CLUSTER_BUDGET_WORKSPACE, true);
        if (paged)
          params.set(CLUSTER_TRAINING_STORAGE_PATH, "./opt-kmeans-seeded");
        ASSERT_EQ(0, streamed->update(params));
        auto result = seeds;
        ASSERT_EQ(0, fast->cluster_holder(threads, holder, result));
        ExpectSameCentroids(expected, result);
      }
      EXPECT_EQ(count * 5, holder->reads);
    }
    // One-shot input is not implicitly mounted or retained by the cluster.
    auto actual = seeds;
    EXPECT_EQ(IndexError_NoReady, streamed->cluster(threads, actual));
    std::weak_ptr<IndexHolder> input_lifetime = holder;
    holder.reset();
    EXPECT_TRUE(input_lifetime.expired());
  }
}

INSTANTIATE_TEST_SUITE_P(AllSupportedTypesAndMetrics, HolderTrainingTest,
                         ::testing::ValuesIn(HolderTrainingCases()));

TEST(OptKmeansCluster, HolderTrainingPreservesExistingMount) {
  auto holder = std::make_shared<StreamingTestHolder>(7, 259);
  auto features = Materialize(*holder);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(holder->meta_, Params()));
  ASSERT_EQ(0, cluster->mount(features));
  auto fast = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, fast);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexCluster::CentroidList seed{
      IndexCluster::Centroid(features->element(0), features->element_size())};
  auto expected = seed;
  ASSERT_EQ(0, cluster->cluster(threads, expected));
  holder->offset = 1000;
  auto streamed = seed;
  ASSERT_EQ(0, fast->cluster_holder(threads, holder, streamed));
  EXPECT_NE(expected[0].buffer(), streamed[0].buffer());
  auto actual = seed;
  ASSERT_EQ(0, cluster->cluster(threads, actual));
  ExpectSameCentroids(expected, actual);
}

TEST_P(HolderTrainingTest, RejectsMalformedInputWithoutRetry) {
  const auto &param = GetParam();
  auto holder = std::make_shared<StreamingTestHolder>(param.dimension, 17,
                                                      param.type, param.metric);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(holder->meta_, Params()));
  const uint32_t cluster_count = param.dimension == 1 ? 1u : 2u;
  cluster->suggest(cluster_count);
  auto fast = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, fast);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexCluster::CentroidList cents;
  EXPECT_EQ(IndexError_InvalidArgument,
            fast->cluster_holder(threads, nullptr, cents));
  for (int fault = 0; fault < 4; ++fault) {
    SCOPED_TRACE(fault);
    holder->fail_iterator = fault == 0;
    holder->null_at = fault == 1 ? 3 : std::numeric_limits<size_t>::max();
    holder->reported_count = fault == 2 ? 16 : (fault == 3 ? 18 : 17);
    const size_t before = holder->iterations;
    EXPECT_NE(0, fast->cluster_holder(threads, holder, cents));
    EXPECT_EQ(before + 1, holder->iterations);
    EXPECT_EQ(0u, holder->live_iterators);
    EXPECT_TRUE(cents.empty());
  }
  holder->reported_count = 17;
  ASSERT_EQ(0, fast->cluster_holder(threads, holder, cents));
  EXPECT_EQ(cluster_count, cents.size());
  auto wrong = std::make_shared<StreamingTestHolder>(param.dimension + 8, 17,
                                                     param.type, param.metric);
  EXPECT_EQ(IndexError_Mismatch, fast->cluster_holder(threads, wrong, cents));
  EXPECT_EQ(0u, wrong->iterations);
  auto wrong_type = std::make_shared<StreamingTestHolder>(
      param.dimension, 17,
      param.type == IndexMeta::DT_FP32 ? IndexMeta::DT_FP16
                                       : IndexMeta::DT_FP32,
      param.metric);
  EXPECT_EQ(IndexError_Mismatch,
            fast->cluster_holder(threads, wrong_type, cents));
  EXPECT_EQ(0u, wrong_type->iterations);
  auto empty = std::make_shared<StreamingTestHolder>(param.dimension, 0,
                                                     param.type, param.metric);
  EXPECT_EQ(IndexError_InvalidArgument,
            fast->cluster_holder(threads, empty, cents));
  const size_t before = holder->iterations;
  const char invalid_seed = 0;
  IndexCluster::CentroidList invalid_cents{
      IndexCluster::Centroid(&invalid_seed, 1)};
  // Dimension-one INT8 is unsupported, so every valid test element is larger
  // than this deliberately truncated centroid.
  EXPECT_EQ(IndexError_InvalidArgument,
            fast->cluster_holder(threads, holder, invalid_cents));
  EXPECT_EQ(before, holder->iterations);
}

TEST_P(HolderTrainingTest, UnsupportedCountDoesNotConsumeInput) {
  const auto &param = GetParam();
  auto holder = std::make_shared<StreamingTestHolder>(param.dimension, 17,
                                                      param.type, param.metric);
  std::vector<size_t> counts{std::numeric_limits<size_t>::max()};
  if (std::numeric_limits<size_t>::max() >
      std::numeric_limits<uint32_t>::max()) {
    counts.push_back(static_cast<size_t>(std::numeric_limits<uint32_t>::max()) +
                     1);
  }
  for (const size_t count : counts) {
    SCOPED_TRACE(count);
    holder->reported_count = count;
    auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(holder->meta_, Params()));
    auto fast = dynamic_cast<HolderCluster *>(cluster.get());
    ASSERT_NE(nullptr, fast);
    IndexCluster::CentroidList cents;
    EXPECT_EQ(IndexError_NotImplemented,
              fast->cluster_holder(nullptr, holder, cents));
    EXPECT_EQ(0u, holder->iterations);
    EXPECT_EQ(0u, holder->reads);
    EXPECT_TRUE(cents.empty());
  }
}

TEST(OptKmeansCluster, HolderTrainingRejectsInvalidPackedDimensions) {
  for (const auto type : {IndexMeta::DT_INT4, IndexMeta::DT_INT8}) {
    for (const auto *metric : {"SquaredEuclidean", "InnerProduct"}) {
      for (const size_t dim : {2u, 6u, 10u}) {
        SCOPED_TRACE(::testing::Message() << "type=" << type << " metric="
                                          << metric << " dim=" << dim);
        auto holder =
            std::make_shared<StreamingTestHolder>(dim, 17, type, metric);
        auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
        ASSERT_NE(nullptr, cluster);
        ASSERT_EQ(0, cluster->init(holder->meta_, Params()));
        auto fast = dynamic_cast<HolderCluster *>(cluster.get());
        ASSERT_NE(nullptr, fast);
        IndexCluster::CentroidList cents;
        EXPECT_EQ(IndexError_Mismatch,
                  fast->cluster_holder(nullptr, holder, cents));
        EXPECT_EQ(0u, holder->iterations);
        EXPECT_EQ(0u, holder->reads);
        EXPECT_TRUE(cents.empty());
      }
    }
  }
}

TEST(OptKmeansCluster, TrainerStreamsOrFallsBackAsAppropriate) {
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  for (int mode = 0; mode < 6; ++mode) {
    SCOPED_TRACE(mode);
    auto holder = std::make_shared<StreamingTestHolder>(7, 259);
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    Params params;
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, mode == 3 ? "2*2" : "2");
    params.set(STRATIFIED_TRAINER_CLASS_NAME,
               mode == 2 ? "KmeansCluster" : "OptKmeansCluster");
    if (mode == 1) params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, 32u);
    if (mode == 4) holder->reported_count = static_cast<size_t>(-1);
    if (mode == 5) holder->meta_.set_metric("InnerProduct", 0, Params());
    ASSERT_EQ(0, trainer->init(holder->meta_, params));
    for (int repeat = 0; repeat < 2; ++repeat) {
      if (mode == 4 && repeat == 1) {
        // Reuse a trainer after fallback materialized an unknown-size holder.
        holder->reported_count = holder->actual_count;
      }
      ASSERT_EQ(0, trainer->train(threads, holder));
      EXPECT_EQ(mode == 1 ? 32u : holder->actual_count,
                trainer->stats().trained_count());
      EXPECT_EQ(0u, trainer->stats().discarded_count());
      IndexCluster::CentroidList cents;
      ASSERT_EQ(0, IndexCluster::Deserialize(trainer->meta(),
                                             trainer->indexes(), &cents));
      ASSERT_FALSE(cents.empty());
      size_t follows = 0;
      for (const auto &centroid : cents) follows += centroid.follows();
      EXPECT_EQ(mode == 1 ? 32u : holder->actual_count, follows);
    }
    EXPECT_EQ(2u, holder->iterations);
    EXPECT_EQ(0u, holder->live_iterators);
  }
}

TEST(OptKmeansCluster, TrainerPropagatesStreamingReadFailure) {
  auto holder = std::make_shared<StreamingTestHolder>(7, 17);
  holder->reported_count = 18;
  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);
  Params params;
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2");
  params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
  ASSERT_EQ(0, trainer->init(holder->meta_, params));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  EXPECT_EQ(IndexError_InvalidArgument, trainer->train(threads, holder));
  EXPECT_EQ(1u, holder->iterations);
  EXPECT_EQ(0u, holder->live_iterators);
  holder->reported_count = 17;
  EXPECT_EQ(0, trainer->train(threads, holder));
  EXPECT_EQ(17u, trainer->stats().trained_count());
}

TEST(OptKmeansCluster, General) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 33u;

  IndexMeta index_meta;
  index_meta.set_meta(IndexMeta::DataType::DT_FP32, dimension);

  std::shared_ptr<CompactIndexFeatures> features(
      new CompactIndexFeatures(index_meta));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 5.0);

  for (uint32_t i = 0; i < count; ++i) {
    std::vector<float> vec(dimension);
    for (size_t j = 0; j < dimension; ++j) {
      vec[j] = dist(gen);
    }
    features->emplace(vec.data());
  }

  // Create a Kmeans cluster
  IndexCluster::Pointer cluster =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster);

  Params params;
  params.set("zvec.general.cluster.count", 1);
  params.set("zvec.optkmeans.cluster.count", 56);

  ASSERT_EQ(0, cluster->init(index_meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(64u);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  std::cout << "---------- FIRST ----------\n";
  std::vector<IndexCluster::Centroid> centroids;
  std::vector<uint32_t> labels;
  ASSERT_NE(0, cluster->classify(threads, centroids));
  ASSERT_NE(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- SECOND ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- THIRD ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  ASSERT_EQ(0, cluster->classify(threads, centroids));
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
}

// TEST(OptKmeansCluster, NoEmptyCentroids) {
//   // Prepare index data
//   const uint32_t count = 500u;
//   const uint32_t dimension = 8u;

//   IndexMeta index_meta;
//   index_meta.set_meta(IndexMeta::DataType::DT_FP32, dimension);
//   index_meta.set_metric("SquaredEuclidean", 0, Params());

//   std::shared_ptr<CompactIndexFeatures> features(
//       new CompactIndexFeatures(index_meta));

//   std::random_device rd;
//   std::mt19937 gen(rd());
//   std::uniform_real_distribution<float> dist(0.0, 5.0);

//   for (uint32_t i = 0; i < count; ++i) {
//     std::vector<float> vec(dimension);
//     for (size_t j = 0; j < dimension; ++j) {
//       vec[j] = dist(gen);
//     }
//     features->emplace(vec.data());
//   }

//   // Create a Kmeans cluster
//   IndexCluster::Pointer cluster =
//       IndexFactory::CreateCluster("OptKmeansCluster");
//   ASSERT_TRUE(!!cluster);

//   Params params;
//   ASSERT_EQ(0, cluster->init(index_meta, params));
//   ASSERT_EQ(0, cluster->mount(features));
//   cluster->suggest(20u);

//   auto threads = std::make_shared<SingleQueueIndexThreads>();
//   std::vector<IndexCluster::Centroid> centroids;
//   for (uint32_t i = 0; i < 3; ++i) {
//     std::vector<float> vec(dimension);
//     for (size_t j = 0; j < dimension; ++j) {
//       vec[j] = NAN;
//     }
//     centroids.emplace_back(vec.data(), vec.size() * sizeof(float));
//   }
//   ASSERT_EQ(0, cluster->cluster(threads, centroids));
//   ASSERT_EQ(3u, centroids.size());

//   for (uint32_t i = 0; i < 3; ++i) {
//     std::vector<float> vec(dimension);
//     for (size_t j = 0; j < dimension; ++j) {
//       vec[j] = dist(gen);
//     }
//     centroids.emplace_back(vec.data(), vec.size() * sizeof(float));
//   }
//   ASSERT_EQ(0, cluster->cluster(threads, centroids));
//   ASSERT_EQ(6u, centroids.size());

//   for (uint32_t i = 0; i < 3; ++i) {
//     std::vector<float> vec(dimension);
//     for (size_t j = 0; j < dimension; ++j) {
//       vec[j] = NAN;
//     }
//     centroids.emplace_back(vec.data(), vec.size() * sizeof(float));
//   }
//   ASSERT_EQ(0, cluster->cluster(threads, centroids));
//   ASSERT_EQ(9u, centroids.size());

//   for (uint32_t i = 0; i < 3; ++i) {
//     std::vector<float> vec(dimension);
//     for (size_t j = 0; j < dimension; ++j) {
//       vec[j] = dist(gen);
//     }
//     centroids.emplace_back(vec.data(), vec.size() * sizeof(float));
//   }
//   ASSERT_EQ(0, cluster->cluster(threads, centroids));
//   ASSERT_EQ(12u, centroids.size());

//   for (const auto &it : centroids) {
//     const auto &vec = it.vector<float>();

//     std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ",
//     "
//               << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() -
//               2]
//               << ", " << vec[vec.size() - 1] << " }" << std::endl;
//   }

//   params.set("zvec.optkmeans.cluster.purge_empty", true);
//   cluster->update(params);

//   ASSERT_EQ(12u, centroids.size());
//   ASSERT_EQ(0, cluster->cluster(threads, centroids));
//   ASSERT_EQ(7u, centroids.size());
//   for (const auto &it : centroids) {
//     const auto &vec = it.vector<float>();

//     std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ",
//     "
//               << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() -
//               2]
//               << ", " << vec[vec.size() - 1] << " }" << std::endl;
//   }
// }

TEST(OptKmeansCluster, IN4General) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 64u;
  const uint32_t dimension_wrong = 66u;

  IndexMeta index_meta;
  index_meta.set_meta(IndexMeta::DataType::DT_INT4, dimension);
  index_meta.set_metric("SquaredEuclidean", 0, Params());

  IndexMeta index_meta_wrong;
  index_meta_wrong.set_meta(IndexMeta::DataType::DT_INT4, dimension_wrong);
  index_meta_wrong.set_metric("SquaredEuclidean", 0, Params());

  std::shared_ptr<CompactIndexFeatures> features(
      new CompactIndexFeatures(index_meta));

  std::shared_ptr<CompactIndexFeatures> features_wrong(
      new CompactIndexFeatures(index_meta_wrong));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<unsigned short> dist(0, UINT8_MAX);

  for (uint32_t i = 0; i < count; ++i) {
    std::vector<uint8_t> vec(dimension / 2);
    std::vector<uint8_t> vec_wrong(dimension_wrong / 2);
    for (size_t j = 0; j < dimension / 2; ++j) {
      vec[j] = dist(gen);
    }
    for (size_t j = 0; j < dimension_wrong / 2; ++j) {
      vec_wrong[j] = dist(gen);
    }
    features->emplace(vec.data());
    features_wrong->emplace(vec_wrong.data());
  }

  // Create a OptKmeans cluster
  IndexCluster::Pointer cluster =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster);

  Params params;
  ASSERT_EQ(0, cluster->init(index_meta_wrong, params));
  ASSERT_NE(0, cluster->mount(features_wrong));

  params.set("zvec.general.cluster.count", 1);
  params.set("zvec.optkmeans.cluster.count", 56);

  ASSERT_EQ(0, cluster->init(index_meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(64u);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  std::cout << "---------- FIRST ----------\n";
  std::vector<IndexCluster::Centroid> centroids;
  std::vector<uint32_t> labels;
  ASSERT_NE(0, cluster->classify(threads, centroids));
  ASSERT_NE(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- SECOND ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- THIRD ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  ASSERT_EQ(0, cluster->classify(threads, centroids));
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
}


TEST(OptKmeansCluster, IN4Correctness) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 64u;

  IndexMeta index_meta1;
  index_meta1.set_meta(IndexMeta::DataType::DT_INT8, dimension);
  index_meta1.set_metric("SquaredEuclidean", 0, Params());

  IndexMeta index_meta2;
  index_meta2.set_meta(IndexMeta::DataType::DT_INT4, dimension);
  index_meta2.set_metric("SquaredEuclidean", 0, Params());

  std::shared_ptr<CompactIndexFeatures> features1(
      new CompactIndexFeatures(index_meta1));

  std::shared_ptr<CompactIndexFeatures> features2(
      new CompactIndexFeatures(index_meta2));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-8, 7);

  // Generate features
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<int8_t> vec1(dimension);
    NibbleVector<int32_t> vec2(dimension);

    for (size_t j = 0; j < dimension; ++j) {
      int8_t val = (int8_t)dist(gen);
      vec1[j] = val;
      vec2.set(j, val);
    }
    features1->emplace(vec1.data());
    features2->emplace(vec2.data());
  }

  // Create a OptKmeans cluster of int8, and cluster only once
  IndexCluster::Pointer cluster_once =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster_once);

  Params params_once;
  params_once.set("zvec.general.cluster.count", 65);
  params_once.set("zvec.optkmeans.cluster.count", 63);
  params_once.set("zvec.optkmeans.cluster.max_iterations", 1);
  // Use KMC2 to init centroids
  params_once.set("zvec.optkmeans.cluster.markov_chain_length", 20);

  ASSERT_EQ(0, cluster_once->init(index_meta1, params_once));
  ASSERT_EQ(0, cluster_once->mount(features1));
  cluster_once->suggest(63);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  // Cluster once and get centroids
  std::vector<IndexCluster::Centroid> centroids1;
  ASSERT_EQ(0, cluster_once->cluster(threads, centroids1));

  // Use centroids_one as init centroids to both int8 and int4 cluster
  // Create a int8 cluster
  IndexCluster::Pointer cluster_int8 =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster_int8);

  Params params_int8;
  params_int8.set("zvec.general.cluster.count", 65);
  params_int8.set("zvec.optkmeans.cluster.count", 63);

  ASSERT_EQ(0, cluster_int8->init(index_meta1, params_int8));
  ASSERT_EQ(0, cluster_int8->mount(features1));
  cluster_int8->suggest(63u);

  // Create a int4 cluster
  IndexCluster::Pointer cluster_int4 =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster_int4);

  Params params_int4;
  params_int4.set("zvec.general.cluster.count", 65);
  params_int4.set("zvec.optkmeans.cluster.count", 63);

  ASSERT_EQ(0, cluster_int4->init(index_meta2, params_int4));
  ASSERT_EQ(0, cluster_int4->mount(features2));
  cluster_int4->suggest(63u);

  std::vector<IndexCluster::Centroid> centroids2;

  // Use centroids of int8 to init centroids of int4
  for (size_t i = 0; i < centroids1.size(); ++i) {
    NibbleVector<int8_t> nvec;
    nvec.assign(reinterpret_cast<const int8_t *>(centroids1[i].feature()),
                dimension);
    IndexCluster::Centroid curr_centroid;
    curr_centroid.set_score(centroids1[i].score());
    curr_centroid.set_follows(centroids1[i].follows());
    curr_centroid.set_feature(nvec.data(), nvec.dimension() >> 1);
    centroids2.push_back(curr_centroid);
  }

  ASSERT_EQ(0, cluster_int8->cluster(threads, centroids1));
  ASSERT_EQ(0, cluster_int4->cluster(threads, centroids2));

  EXPECT_EQ(centroids1.size(), centroids2.size());
  for (size_t i = 0; i < centroids1.size(); ++i) {
    EXPECT_EQ(centroids1[i].follows(), centroids2[i].follows());
    EXPECT_DOUBLE_EQ(centroids1[i].score(), centroids2[i].score());
  }
}

TEST(OptKmeansCluster, InnerProduct) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 33u;

  IndexMeta index_meta;
  index_meta.set_meta(IndexMeta::DataType::DT_FP32, dimension);
  index_meta.set_metric("InnerProduct", 0, Params());

  std::shared_ptr<CompactIndexFeatures> features(
      new CompactIndexFeatures(index_meta));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (uint32_t i = 0; i < count; ++i) {
    std::vector<float> vec(dimension);
    for (size_t j = 0; j < dimension; ++j) {
      vec[j] = dist(gen);
    }
    features->emplace(vec.data());
  }

  // Create a Kmeans cluster
  IndexCluster::Pointer cluster =
      IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_TRUE(!!cluster);

  Params params;
  params.set("zvec.general.cluster.count", 1);
  params.set("zvec.optkmeans.cluster.count", 56);

  ASSERT_EQ(0, cluster->init(index_meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(64u);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  std::cout << "---------- FIRST ----------\n";
  std::vector<IndexCluster::Centroid> centroids;
  std::vector<uint32_t> labels;
  ASSERT_NE(0, cluster->classify(threads, centroids));
  ASSERT_NE(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- SECOND ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- THIRD ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  ASSERT_EQ(0, cluster->classify(threads, centroids));
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
}

namespace {
template <typename T>
void CheckTurboTraining(IndexMeta::DataType type, const std::string &name,
                        const std::string &metric_name, bool seeded) {
  SCOPED_TRACE(name + " " + metric_name + " " + std::to_string(sizeof(T)));
  // 35 centers and 105 features exercise full 32-vector blocks plus both tails.
  constexpr uint32_t dim = 37, centers = 35, count = centers * 3;
  IndexMeta meta;
  meta.set_meta(type, dim);
  meta.set_metric(metric_name, 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  IndexCluster::CentroidList initial;
  for (uint32_t i = 0; i < count; ++i) {
    std::vector<T> vec(dim, static_cast<T>(0.0f));
    vec[i % centers] = static_cast<T>(1.0f);
    features->emplace(vec.data());
    if (i < centers && seeded) {
      IndexCluster::Centroid centroid;
      centroid.set_feature(vec.data(), dim * sizeof(T));
      initial.push_back(std::move(centroid));
    }
  }
  // Supported distances use Turbo without a cluster configuration flag.
  Params params;
  params.set(GENERAL_CLUSTER_COUNT, centers);
  params.set(GENERAL_THREAD_COUNT, 2U);
  params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 8U);
  auto cluster = IndexFactory::CreateCluster(name);
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  auto centroids = initial;
  auto threads = std::make_shared<SingleQueueIndexThreads>(2U, false);
  ASSERT_EQ(0, cluster->cluster(threads, centroids));
  ASSERT_EQ(centers, centroids.size());
  std::vector<uint32_t> labels;
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(count, labels.size());
  for (uint32_t i = 0; i < count; ++i) {
    EXPECT_EQ(labels[i % centers], labels[i]);
    ASSERT_LT(labels[i], centroids.size());
    const auto score = [&](size_t c) {
      const auto *center = reinterpret_cast<const T *>(centroids[c].feature());
      float value = 0;
      for (uint32_t d = 0; d < dim; ++d) {
        const float x = (d == i % centers ? 1.0f : 0.0f);
        const float y = center[d];
        value += metric_name == "InnerProduct" ? -x * y : (x - y) * (x - y);
      }
      return value;
    };
    const float selected = score(labels[i]);
    ASSERT_TRUE(std::isfinite(selected));
    for (uint32_t j = 0; j < centers; ++j) {
      // Empty clusters can have NaN coordinates after random initialization.
      if (centroids[j].follows()) EXPECT_LE(selected, score(j) + 1e-4f);
      if (seeded && i % centers != j) EXPECT_NE(labels[i], labels[j]);
    }
  }
  size_t total = 0;
  for (const auto &centroid : centroids) {
    total += centroid.follows();
    EXPECT_TRUE(std::isfinite(centroid.score()));
    if (seeded) {
      EXPECT_EQ(3U, centroid.follows());
      EXPECT_NEAR(metric_name == "InnerProduct" ? -3.0f : 0.0f,
                  centroid.score(), 1e-4f);
    }
  }
  EXPECT_EQ(count, total);
}
}  // namespace

TEST(OptKmeansCluster, DefaultTurboSeededTraining) {
  for (const auto *metric : {"SquaredEuclidean", "InnerProduct"}) {
    CheckTurboTraining<float>(IndexMeta::DT_FP32, "OptKmeansCluster", metric,
                              true);
    CheckTurboTraining<Float16>(IndexMeta::DT_FP16, "OptKmeansCluster", metric,
                                true);
  }
}
TEST(OptKmeansCluster, DefaultTurboKmc2Initialization) {
  for (const auto *metric : {"SquaredEuclidean", "InnerProduct"}) {
    CheckTurboTraining<float>(IndexMeta::DT_FP32, "OptKmeansCluster", metric,
                              false);
    CheckTurboTraining<Float16>(IndexMeta::DT_FP16, "OptKmeansCluster", metric,
                                false);
  }
}
TEST(OptKmeansCluster, DefaultTurboLinearSeekerTraining) {
  CheckTurboTraining<float>(IndexMeta::DT_FP32, "KmeansCluster",
                            "SquaredEuclidean", true);
  CheckTurboTraining<Float16>(IndexMeta::DT_FP16, "KmeansCluster",
                              "SquaredEuclidean", true);
}

namespace {
template <typename T>
void CheckQuantizerDimensionChanges() {
  for (size_t dim : {7U, 37U, 7U}) {
    std::vector<T> a(dim, static_cast<T>(2.0f));
    std::vector<T> b(dim, static_cast<T>(3.0f));
    float score;
    TurboKmeansContext<T>::Distance(a.data(), b.data(), dim, &score);
    EXPECT_FLOAT_EQ(static_cast<float>(dim), score);
    TurboKmeansContext<T, true>::Distance(a.data(), b.data(), dim, &score);
    EXPECT_FLOAT_EQ(-6.0f * dim, score);
  }
}
}  // namespace

TEST(OptKmeansCluster, DistanceQuantizerTracksTrainingDimension) {
  CheckQuantizerDimensionChanges<float>();
  CheckQuantizerDimensionChanges<Float16>();
}

TEST(OptKmeansCluster, BudgetedEmptyPathEnforcesBudgetAndPagesLargeMatrix) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);

  // 1. Small matrix with CLUSTER_BUDGET_WORKSPACE=true and empty path must
  //    still charge its feature matrix against MemoryLimitPool.
  const size_t overhead = VecBufferPool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   std::max<size_t>(16UL << 20, overhead + (8UL << 20))));
  {
    constexpr size_t kDim = 256;
    constexpr size_t kCount = 64;  // 64 KiB feature matrix
    auto holder = std::make_shared<StreamingTestHolder>(kDim, kCount);
    auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
    ASSERT_NE(nullptr, cluster);
    Params params;
    params.set(CLUSTER_BUDGET_WORKSPACE, true);
    ASSERT_EQ(0, cluster->init(holder->meta_, params));
    cluster->suggest(2);
    auto *fast = dynamic_cast<HolderCluster *>(cluster.get());
    ASSERT_NE(nullptr, fast);
    IndexCluster::CentroidList cents;
    {
      MemoryReservation filler;
      ASSERT_GT(pool.available(), 32UL << 10);
      filler.add(pool.available() - (32UL << 10));
      EXPECT_EQ(IndexError_NoMemory,
                fast->cluster_holder(threads, holder, cents));
    }
    // Inspect the live reservation just after reserve() and before the
    // first row. A second manual reservation would double the charge.
    const auto baseline = pool.external_used();
    constexpr size_t payload = kCount * kDim * sizeof(float);
    MemoryReservation filler;
    ASSERT_GT(pool.available(), payload + payload / 2);
    filler.add(pool.available() - (payload + payload / 2));
    size_t charged = 0;
    holder->on_read = [&](size_t row) {
      if (row != 0) return;
      filler.retain_at_most(0);
      charged = pool.external_used() - baseline;
    };
    ASSERT_EQ(0, fast->cluster_holder(threads, holder, cents));
    EXPECT_EQ(2u, cents.size());
    EXPECT_GE(charged, payload);
    EXPECT_LT(charged, 2 * payload);
    EXPECT_EQ(baseline, pool.external_used());

    // A later run can explicitly restore the default workspace policy.
    params.set(CLUSTER_BUDGET_WORKSPACE, false);
    ASSERT_EQ(0, cluster->update(params));
    cents.clear();
    ASSERT_EQ(0, fast->cluster_holder(threads, holder, cents));
    EXPECT_EQ(0u, charged);
    EXPECT_EQ(2u, cents.size());
  }

  // Only an explicit parameter opts in, even for a budgeted source.
  struct BudgetedHolder : StreamingTestHolder, BudgetedInputPolicy {
    using StreamingTestHolder::StreamingTestHolder;
    bool budget_workspace() const override {
      return true;
    }
  };
  for (bool source_only : {false, true}) {
    SCOPED_TRACE(source_only);
    constexpr size_t kDim = 256;
    constexpr size_t kRowBytes = kDim * sizeof(float);
    constexpr size_t kBatchBytes = 32U * kRowBytes;
    // Scale row count and budget independently via PoolPayloadBudget so the
    // test works on 4 KiB, 16 KiB, and 64 KiB pages without coupling to the
    // production estimator under test: `room` fits paged training comfortably
    // while staying strictly below the resident matrix size.
    const size_t base_pages = (6UL << 20) / kVectorPageSize + 2;
    const size_t base_overhead =
        VecBufferPool::metadata_bytes_for_page_count(base_pages, true) +
        MemoryLimitPool::page_buffer_size() + (192UL << 10);
    const size_t room =
        std::max<size_t>(4UL << 20, base_overhead + (1UL << 20));
    const size_t target_matrix = room + (2UL << 20);
    const size_t kCount =
        ((target_matrix + kBatchBytes - 1) / kBatchBytes) * 32U;
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                     std::max<size_t>(16UL << 20, room + (16UL << 20))));
    auto holder = source_only
                      ? std::make_shared<BudgetedHolder>(kDim, kCount)
                      : std::make_shared<StreamingTestHolder>(kDim, kCount);
    auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
    ASSERT_NE(nullptr, cluster);
    Params params;
    if (!source_only) params.set(CLUSTER_BUDGET_WORKSPACE, true);
    size_t charged = 0;
    const auto baseline = pool.external_used();
    holder->on_read = [&](size_t row) {
      if (row == 0) charged = pool.external_used() - baseline;
    };
    params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1u);
    ASSERT_EQ(0, cluster->init(holder->meta_, params));
    cluster->suggest(2);
    auto *fast = dynamic_cast<HolderCluster *>(cluster.get());
    ASSERT_NE(nullptr, fast);
    MemoryReservation filler;
    ASSERT_GT(pool.available(), room);
    const size_t reserved = pool.available() - room;
    filler.add(reserved);
    IndexCluster::CentroidList cents;
    ASSERT_EQ(0, fast->cluster_holder(threads, holder, cents));
    ASSERT_EQ(2u, cents.size());
    if (source_only) {
      EXPECT_EQ(reserved, charged);
    } else {
      EXPECT_GT(charged, reserved);
    }
    EXPECT_EQ(baseline + reserved, pool.external_used());
    EXPECT_EQ(kCount, cents[0].follows() + cents[1].follows());
  }
}

#if !defined(_WIN32)
TEST(OptKmeansCluster, UnwritableStoragePathFallsBackToTempDirectory) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root bypasses directory write permissions";
  }
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  const size_t pool_size = std::max<size_t>(
      16UL << 20,
      PoolPayloadBudget::storage_metadata_bytes(1, true) + (8UL << 20));
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(pool_size));
  auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  const std::filesystem::path ro_dir =
      std::filesystem::temp_directory_path() /
      ("zvec-optkmeans-ro-" + std::to_string(::getpid()));
  ASSERT_TRUE(std::filesystem::create_directory(ro_dir));
  auto cleanup_dir = ScopeGuard::Make([&] {
    ::chmod(ro_dir.c_str(), 0700);
    std::error_code remove_ec;
    std::filesystem::remove(ro_dir, remove_ec);
  });
  ASSERT_EQ(0, ::chmod(ro_dir.c_str(), 0500));

  constexpr size_t kDim = 32;
  constexpr size_t kCount = 64;
  auto holder = std::make_shared<StreamingTestHolder>(kDim, kCount);
  auto cluster = IndexFactory::CreateCluster("OptKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(CLUSTER_TRAINING_STORAGE_PATH, (ro_dir / "kmeans").string());
  ASSERT_EQ(0, cluster->init(holder->meta_, params));
  cluster->suggest(2);
  auto *fast = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, fast);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexCluster::CentroidList cents;
  ASSERT_EQ(0, fast->cluster_holder(threads, holder, cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(kCount, cents[0].follows() + cents[1].follows());
}
#endif
