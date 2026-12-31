// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#if DISKANN_SUPPORTED

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "../../../src/core/algorithm/diskann/diskann_context.h"
#include "../../../src/core/algorithm/diskann/diskann_entity.h"
#include "../../../src/core/algorithm/diskann/diskann_file_reader.h"
#include "../../../src/core/algorithm/diskann/diskann_searcher_entity.h"
#include "../../../src/core/algorithm/diskann/diskann_streamer.h"
#include "../../../src/core/algorithm/diskann/diskann_util.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace {
thread_local size_t refused_aligned_size = 0;
thread_local size_t max_sector_bytes = SIZE_MAX;
thread_local bool refuse_next_sector = false;
thread_local size_t two_sector_allocations = 0;
}  // namespace

void *operator new(size_t size, std::align_val_t alignment) {
  if (static_cast<size_t>(alignment) == zvec::core::DiskAnnUtil::kSectorSize &&
      size == 2 * zvec::core::DiskAnnUtil::kSectorSize)
    ++two_sector_allocations;
  if (refuse_next_sector &&
      static_cast<size_t>(alignment) == zvec::core::DiskAnnUtil::kSectorSize &&
      size == zvec::core::DiskAnnUtil::kSectorSize) {
    refuse_next_sector = false;
    throw std::bad_alloc();
  }
  if (refused_aligned_size && size == refused_aligned_size)
    throw std::bad_alloc();
  if (static_cast<size_t>(alignment) == zvec::core::DiskAnnUtil::kSectorSize &&
      size > max_sector_bytes)
    throw std::bad_alloc();
  void *memory =
      ailego_aligned_malloc(size ? size : 1, static_cast<size_t>(alignment));
  if (!memory) throw std::bad_alloc();
  return memory;
}

void operator delete(void *memory, std::align_val_t) noexcept {
  ailego_aligned_free(memory);
}

void operator delete(void *memory, size_t,
                     std::align_val_t alignment) noexcept {
  ::operator delete(memory, alignment);
}

namespace zvec::ailego {
struct ProcessRssBudgetTestPeer {
  static size_t resident_credit(ProcessRssBudget &budget) {
    std::lock_guard<std::mutex> lock(budget.mutex_);
    return budget.estimate_.credit_;
  }
};

struct QueueResidentSampleTestPeer {
  static bool configure_fixed_rss(
      MemoryLimitPool &pool, size_t limit,
      ProcessRssBudget::ResidentReader resident_reader = nullptr) {
    return pool.process_rss_.configure(
        limit, +[]() -> size_t { return 32UL << 20; }, nullptr, 0,
        resident_reader);
  }
  static size_t resident_credit(MemoryLimitPool &pool) {
    return ProcessRssBudgetTestPeer::resident_credit(pool.process_rss_);
  }
  static bool configure_headroom(MemoryLimitPool &pool, size_t headroom) {
    constexpr size_t kMeasurementLimit = 128UL << 20;
    return configure_fixed_rss(pool, kMeasurementLimit) &&
           configure_fixed_rss(pool,
                               kMeasurementLimit - available(pool) + headroom);
  }
  static size_t available(MemoryLimitPool &pool) {
    return pool.process_rss_.available();
  }
  static void refresh_rss(MemoryLimitPool &pool) {
    pool.process_rss_.refresh(true);
  }
  static bool pause_background(MemoryLimitPool &pool) {
    const bool running = pool.bg_running_.load();
    pool.stop_background_evictor();
    return running;
  }
  static void resume_background(MemoryLimitPool &pool) {
    pool.start_background_evictor();
  }
};
}  // namespace zvec::ailego

#if defined(__linux__) && !defined(__ANDROID__)
namespace zvec::core {
class DiskAnnCacheTestPeer {
 public:
  static auto pool(DiskAnnStreamer &streamer) {
    return streamer.diskann_indexer_->storage_->vec_buffer_pool();
  }
  static void set_reader(DiskAnnStreamer &streamer,
                         std::shared_ptr<AlignedFileReader> reader) {
    streamer.diskann_indexer_->reader_ = std::move(reader);
  }
};
}  // namespace zvec::core
#endif

namespace zvec::core_interface {
namespace {
using StorageType = StorageOptions::StorageType;

class DiskAnnReadBudgetTest : public ::testing::TestWithParam<StorageType> {
 protected:
  static constexpr uint32_t kDimension = 64;
  static constexpr uint32_t kDocs = 512;
  static constexpr size_t kPoolBytes = 16UL << 20;
  static constexpr uint64_t kHighRss = uint64_t{1} << 40;

  void SetUp() override {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    previous_rss_ = pool.process_rss_limit();
    previous_capacity_ = ailego::PoolPayloadBudget::get_instance().capacity();
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(kPoolBytes));
    ASSERT_TRUE(pool.configure_process_rss_limit(0));
    const auto *test = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string name = test->name();
    std::replace(name.begin(), name.end(), '/', '_');
    directory_ = "diskann_read_budget_" + name;
    std::filesystem::remove_all(directory_);
    ASSERT_TRUE(std::filesystem::create_directory(directory_));
  }

  void TearDown() override {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    EXPECT_TRUE(pool.configure_process_rss_limit(previous_rss_));
    EXPECT_EQ(0u, ailego::PoolPayloadBudget::get_instance().used());
    EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
    std::filesystem::remove_all(directory_);
  }

  template <typename Value>
  void build_index(const std::string &path, const BaseIndexParam &param,
                   std::vector<Value> *rows, unsigned seed,
                   uint32_t doc_count = kDocs) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const auto dimension = static_cast<size_t>(param.dimension);
    rows->resize(doc_count * dimension);
    for (auto &value : *rows) value = static_cast<Value>(uniform(random));
    auto index = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {StorageType::kMMAP, true}));
    for (uint32_t id = 0; id < doc_count; ++id) {
      ASSERT_EQ(
          0, index->add(VectorData{DenseVector{rows->data() + id * dimension}},
                        id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
  }

  BaseIndexParam::Pointer parameters(bool fp16, uint32_t dimension = kDimension,
                                     uint32_t pq_chunks = 8) {
    return DiskAnnIndexParamBuilder()
        .with_metric_type(MetricType::kL2sq)
        .with_data_type(fp16 ? DataType::DT_FP16 : DataType::DT_FP32)
        .with_dimension(dimension)
        .with_max_degree(16)
        .with_list_size(48)
        .with_pq_chunk_num(pq_chunks)
        .build();
  }

  std::filesystem::path directory_;
  size_t previous_capacity_{0};
  uint64_t previous_rss_{0};
};

TEST_P(DiskAnnReadBudgetTest, RepeatedSearchPreservesResultsAfterCacheWarmup) {
  constexpr uint32_t dimension = 128;
  for (auto metric :
       {MetricType::kL2sq, MetricType::kInnerProduct, MetricType::kCosine}) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto path = (directory_ / "repeat.index").string();
    auto param = DiskAnnIndexParamBuilder()
                     .with_metric_type(metric)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(dimension)
                     .with_max_degree(16)
                     .with_list_size(64)
                     .with_pq_chunk_num(4)
                     .build();
    std::vector<float> rows;
    ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 754));
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
    auto query = std::make_shared<DiskAnnQueryParam>();
    query->topk = 10;
    query->list_size = 64;
    std::vector<float> vector(rows.begin() + 12 * dimension,
                              rows.begin() + 13 * dimension);
    for (auto &value : vector) value += 0.021F;
    VectorData input{DenseVector{vector.data()}};
    SearchResult expected;
    ASSERT_EQ(0, index->search(input, query, &expected));
    ASSERT_EQ(10u, expected.doc_list_.size());
    for (int repeat = 0; repeat < 5; ++repeat) {
      SearchResult actual;
      ASSERT_EQ(0, index->search(input, query, &actual));
      ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
      for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
        ASSERT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
        ASSERT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
      }
    }
    ASSERT_EQ(0, index->close());
  }
}

TEST_P(DiskAnnReadBudgetTest, NewStorageResetsPreviousBuildState) {
  const auto path = (directory_ / "original.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  ASSERT_TRUE(index->is_trained());
  ASSERT_EQ(0, index->close());

  const auto next_path = (directory_ / "next.index").string();
  ASSERT_EQ(0, index->open(next_path, {GetParam(), true}));
  EXPECT_FALSE(index->is_trained());
  VectorDataBuffer fetched;
  EXPECT_EQ(core::IndexError_OutOfRange, index->fetch(0, &fetched));
  for (auto &value : rows) value += 10.0F;
  for (uint32_t id = 0; id < kDocs; ++id) {
    ASSERT_EQ(
        0,
        index->add(VectorData{DenseVector{rows.data() + id * kDimension}}, id));
  }
  ASSERT_EQ(0, index->train());
  EXPECT_TRUE(index->is_trained());
  ASSERT_EQ(0, index->fetch(17, &fetched));
  const std::string expected(
      reinterpret_cast<const char *>(rows.data() + 17 * kDimension),
      kDimension * sizeof(float));
  EXPECT_EQ(expected, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(next_path, {GetParam(), false, true}));
  ASSERT_EQ(0, index->fetch(17, &fetched));
  EXPECT_EQ(expected, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());

  // Reusing an untrained object must also discard the previous input cache.
  ASSERT_EQ(0, index->open((directory_ / "collecting.index").string(),
                           {GetParam(), true}));
  ASSERT_EQ(0, index->add(VectorData{DenseVector{rows.data()}}, kDocs - 1));
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open((directory_ / "empty.index").string(),
                           {GetParam(), true}));
  EXPECT_EQ(core::IndexError_OutOfRange, index->fetch(kDocs - 1, &fetched));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, NewStorageReinitializesQuantizedBuilder) {
  const auto param = parameters(false);
  param->quantizer_param =
      std::make_shared<QuantizerParam>(QuantizerType::kFP16);
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  for (uint32_t generation = 0; generation < 2; ++generation) {
    SCOPED_TRACE(generation);
    const auto path =
        (directory_ / (std::to_string(generation) + ".index")).string();
    ASSERT_EQ(0, index->open(path, {GetParam(), true}));
    for (uint32_t id = 0; id < kDocs; ++id) {
      std::array<float, kDimension> row;
      row.fill(static_cast<float>(id + generation * kDocs));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(17, &fetched));
    std::array<float, kDimension> expected;
    expected.fill(static_cast<float>(17 + generation * kDocs));
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, index->close());
  }
}

TEST_P(DiskAnnReadBudgetTest, PqModelAdmissionFollowsSearchStorage) {
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", 8U);
  auto source = core::IndexFactory::CreateQuantizer("PqInt8Quantizer");
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->init(meta, params));
  std::string blob;
  ASSERT_EQ(0, source->serialize(&blob));

  auto &pool = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  const bool running = Budget::pause_background(pool);
  auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(pool.configure_process_rss_limit(0));
    if (running) Budget::resume_background(pool);
  });
  ASSERT_TRUE(Budget::configure_headroom(pool, 4096));
  const bool buffered = GetParam() == StorageType::kBufferPool;
  turbo::Quantizer::Pointer pq;
  auto load = [&] {
    return core::DiskAnnUtil::load_quantizer(blob, meta, 8, false, buffered,
                                             &pq);
  };
  if (buffered) {
    EXPECT_EQ(core::IndexError_NoMemory, load());
    EXPECT_FALSE(pq);
    ASSERT_TRUE(Budget::configure_headroom(pool, 1UL << 20));
  }
  const size_t before = Budget::available(pool);
  ASSERT_EQ(0, load());
  ASSERT_TRUE(pq);
  EXPECT_EQ(buffered ? ailego::AllocationBudget::kWorkspace
                     : ailego::AllocationBudget::kHeap,
            pq->memory_policy());
  if (buffered) {
    EXPECT_LT(Budget::available(pool), before);
    EXPECT_GE(pool.external_used(), 256 * kDimension * sizeof(float));
  } else {
    EXPECT_EQ(0u, pool.external_used());
  }
  pq.reset();
  EXPECT_EQ(0u, pool.external_used());
  if (buffered) {
    ASSERT_TRUE(pool.configure_process_rss_limit(0));
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(0));
    ASSERT_TRUE(Budget::configure_headroom(pool, 4096));
    EXPECT_EQ(core::IndexError_NoMemory, load());
    ASSERT_TRUE(Budget::configure_headroom(pool, 1UL << 20));
    ASSERT_EQ(0, load());
    EXPECT_EQ(ailego::AllocationBudget::kProcess, pq->memory_policy());
  }
}

TEST_P(DiskAnnReadBudgetTest, OptionalGrowthKeepsRequiredAllocatorAndEntries) {
  const bool buffered = GetParam() == StorageType::kBufferPool;
  const auto alloc = core::DiskAnnReadAllocator(buffered);
  core::DiskAnnReadVector<core::DiskAnnReadReservation> entries(alloc);
  entries.emplace_back(buffered);
  std::string bytes;
  entries.front().resize(bytes, 4096);
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  core::ReserveOptionalDiskAnnResults(entries, 32);
  ASSERT_GE(entries.capacity(), 32u);
  ASSERT_EQ(1u, entries.size());
  EXPECT_EQ(alloc.budget(), entries.get_allocator().budget());
  if (!buffered) return;
  const auto waits = pool.stats().capacity_waits;
  const auto before = pool.external_used();
  const auto *data = entries.data();
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.available());
    EXPECT_THROW(core::ReserveOptionalDiskAnnResults(entries, 1024),
                 std::bad_alloc);
    EXPECT_EQ(data, entries.data());
    EXPECT_EQ(alloc.budget(), entries.get_allocator().budget());
    EXPECT_THROW(entries.front().resize<false>(bytes, 8192), std::bad_alloc);
    EXPECT_EQ(4096u, bytes.size());
    EXPECT_EQ(waits, pool.stats().capacity_waits);
  }
  EXPECT_EQ(before, pool.external_used());
  entries.reserve(64);
  EXPECT_EQ(ailego::AllocationBudget::kWorkspace,
            entries.get_allocator().budget());
}

TEST_P(DiskAnnReadBudgetTest, SectorGrowthOnlyNeedsTheNewBatch) {
  struct Entity : core::DiskAnnSearcherEntity {
    bool uses_buffer_pool() const noexcept override { return buffered; }
    bool buffered{false};
  };
  auto entity = std::make_shared<Entity>();
  entity->buffered = GetParam() == StorageType::kBufferPool;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  auto measure = core::IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, measure);
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  constexpr size_t bytes = 32 * core::DiskAnnUtil::kSectorSize;
  core::DiskAnnContext ctx(meta, measure, entity);
  // MSVC allocates a sentinel even for the context's empty group map.
  // Leave exactly one batch available after constructing the context.
  ASSERT_GT(pool.available(), bytes);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - bytes);
  const size_t before = pool.external_used();
  ASSERT_EQ(0, ctx.ensure_sector_buffer(31));
  ASSERT_EQ(0, ctx.ensure_sector_buffer(32));
  EXPECT_EQ(bytes, ctx.sector_buffer_size());
  EXPECT_EQ(entity->buffered ? bytes : 0u, pool.external_used() - before);
}

TEST_P(DiskAnnReadBudgetTest, ResultGrowthKeepsSectorsAcrossBudgetModes) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  struct Entity : core::DiskAnnSearcherEntity {
    bool uses_buffer_pool() const noexcept override {
      return true;
    }
  };
  auto entity = std::make_shared<Entity>();
  *entity->mutable_doc_cnt() = kDocs;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDimension);
  auto measure = core::IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, measure);
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  for (bool pooled : {true, false}) {
    ASSERT_EQ(0, pool.init(pooled ? kPoolBytes : 0));
    for (bool limited : {false, true}) {
      SCOPED_TRACE(pooled);
      SCOPED_TRACE(limited);
      if (limited) {
        ASSERT_TRUE(Budget::configure_headroom(rss, 2UL << 20));
      }
      for (bool fetch : {false, true}) {
        SCOPED_TRACE(fetch);
        core::DiskAnnContext ctx(meta, measure, entity);
        ASSERT_EQ(0, ctx.init(core::DiskAnnContext::kSearcherContext, 16, 8,
                              meta.element_size(), false));
        ctx.set_topk(kDocs);
        ctx.set_fetch_vector(fetch);
        ASSERT_EQ(0, ctx.ensure_sector_buffer(2));
        const auto *sectors = ctx.sector_buffer();
        size_t immediate;
        const size_t room = ctx.graph_read_capacity(&immediate);
        if (!pooled && !limited) EXPECT_EQ(SIZE_MAX, room);
        if (!pooled && limited) {
          EXPECT_EQ(Budget::available(rss), immediate);
          EXPECT_EQ(immediate + ctx.sector_buffer_size(), room);
        }
        const auto waits = pool.stats().capacity_waits;
        const auto &entries = ctx.topk_heap().container();
        constexpr size_t kBeamBytes = 2 * core::DiskAnnUtil::kSectorSize;
        size_t growths = 0;
        if (pooled && !limited && !fetch) {
          // The heap fits immediately, but the beam estimate needs to
          // include a cache page to avoid dropping the existing sectors.
          char *page = nullptr;
          const auto bytes = ailego::MemoryLimitPool::page_buffer_size();
          ASSERT_TRUE(rss.try_acquire_buffer(bytes, page));
          auto release = ailego::ScopeGuard::Make(
              [&] { rss.release_buffer(page, bytes); });
          ailego::MemoryReservation pressure;
          ASSERT_GT(pool.available(), kBeamBytes);
          pressure.add(pool.available() - kBeamBytes);
          ASSERT_EQ(kBeamBytes, pool.available());
          ASSERT_LT(entries.capacity(), 2u);
          ASSERT_TRUE(ctx.prepare_result_capacity(2, kBeamBytes));
          ASSERT_EQ(sectors, ctx.sector_buffer());
          ++growths;
        }
        for (uint32_t i = 0; i < kDocs; i += 2) {
          const auto before = entries.capacity();
          ASSERT_TRUE(ctx.prepare_result_capacity(2, kBeamBytes));
          if (entries.capacity() > before) ++growths;
          ASSERT_EQ(sectors, ctx.sector_buffer());
          for (uint32_t id : {i, i + 1}) {
            if (fetch) {
              std::array<float, kDimension> row{};
              ctx.emplace_vector_candidate(id, static_cast<float>(id),
                                           row.data());
            } else {
              ctx.topk_heap().emplace(
                  id,
                  core::VectorInfo(static_cast<float>(id), core::kInvalidId));
            }
          }
        }
        EXPECT_EQ(kDocs, entries.size());
        EXPECT_LE(growths, 9u);  // 2, 4, ..., 512
        EXPECT_EQ(waits, pool.stats().capacity_waits);
      }
      ASSERT_TRUE(rss.configure_process_rss_limit(0));
    }
  }
}

TEST_P(DiskAnnReadBudgetTest, BufferedQueryBudgetMatrix) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "matrix.index").string();
  const auto flat_path = (directory_ / "matrix.flat").string();
  const auto param = parameters(false);
  auto flat_param =
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build();
  flat_param->major_order = core::IndexMeta::MO_COLUMN;
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  ASSERT_NO_FATAL_FAILURE(build_index(flat_path, *flat_param, &rows, 317));
  const VectorData input{DenseVector{rows.data()}};
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  auto &rss = ailego::MemoryLimitPool::get_instance();
  std::array<std::vector<std::pair<uint64_t, float>>, 3> expected;
  for (bool pooled : {true, false}) {
    ASSERT_EQ(0, pool.init(pooled ? kPoolBytes : 0));
    for (bool limited : {false, true}) {
      SCOPED_TRACE(pooled);
      SCOPED_TRACE(limited);
      ASSERT_TRUE(rss.configure_process_rss_limit(limited ? kHighRss : 0));
      auto index = IndexFactory::CreateAndInitIndex(*param);
      auto flat = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, index);
      ASSERT_NE(nullptr, flat);
      ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
      ASSERT_EQ(0, flat->open(flat_path, {StorageType::kMMAP, false, true}));
      auto query = std::make_shared<DiskAnnQueryParam>();
      constexpr size_t kTopK = 128;
      query->topk = kTopK;
      query->list_size = 192;
      const auto waits = pool.stats().capacity_waits;
      for (bool linear : {false, true}) {
        query->is_linear = linear;
        for (bool fetch : {false, true}) {
          SCOPED_TRACE(linear);
          SCOPED_TRACE(fetch);
          query->fetch_vector = fetch;
          SearchResult result;
          const auto before = two_sector_allocations;
          ASSERT_EQ(0, index->search(input, query, &result));
          // Exact scans reuse a single two-node buffer throughout the scan.
          if (linear) EXPECT_EQ(1u, two_sector_allocations - before);
          ASSERT_EQ(kTopK, result.doc_list_.size());
          std::vector<std::pair<uint64_t, float>> actual;
          for (const auto &doc : result.doc_list_) {
            actual.emplace_back(doc.key(), doc.score());
            if (!fetch) continue;
            ASSERT_LT(doc.key(), kDocs);
            ASSERT_EQ(kDimension * sizeof(float), doc.vector_string().size());
            EXPECT_EQ(0, std::memcmp(doc.vector_string().data(),
                                     rows.data() + doc.key() * kDimension,
                                     doc.vector_string().size()));
          }
          auto &baseline = expected[linear ? 1 : 0];
          if (baseline.empty()) baseline = actual;
          EXPECT_EQ(baseline, actual);
        }
      }
      query->is_linear = false;
      query->fetch_vector = false;
      query->refiner_param = std::make_shared<RefinerParam>();
      query->refiner_param->reference_index = flat;
      query->refiner_param->scale_factor_ = 2;
      std::array<int64_t, kTopK> ids;
      std::array<float, kTopK> scores;
      ASSERT_EQ(0, index->search_internal_ids(input, query, ids.data(),
                                              scores.data()));
      std::vector<std::pair<uint64_t, float>> refined;
      for (size_t i = 0; i < kTopK; ++i) {
        ASSERT_GE(ids[i], 0);
        refined.emplace_back(ids[i], scores[i]);
      }
      if (expected[2].empty()) expected[2] = refined;
      EXPECT_EQ(expected[2], refined);
      EXPECT_EQ(waits, pool.stats().capacity_waits);
      ASSERT_EQ(0, index->close());
      ASSERT_EQ(0, flat->close());
      ASSERT_TRUE(rss.configure_process_rss_limit(0));
    }
  }
}

TEST_P(DiskAnnReadBudgetTest, ShortExactSearchKeepsOnlyCurrentHeap) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  struct Entity : core::DiskAnnSearcherEntity {
    bool uses_buffer_pool() const noexcept override {
      return true;
    }
  };
  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  auto measure = core::IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, measure);
  core::DiskAnnContext ctx(meta, measure, std::make_shared<Entity>());
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t base = pool.external_used();
  for (bool commit : {true, false}) {
    ctx.set_topk(1);
    const auto &entries = ctx.topk_heap().container();
    const auto *prepared = entries.data();
    ASSERT_GE(entries.capacity(), 1u);
    ASSERT_GT(pool.external_used(), base);
    {
      core::DiskAnnContext::SearchResults results(ctx);
      EXPECT_EQ(prepared, entries.data());
      ASSERT_TRUE(
          ctx.prepare_result_capacity(1, core::DiskAnnUtil::kSectorSize));
      EXPECT_EQ(prepared, entries.data());
      if (commit) results.commit();
    }
    EXPECT_EQ(0u, entries.capacity());
    EXPECT_EQ(base, pool.external_used());
  }
}

TEST_P(DiskAnnReadBudgetTest, GroupRankingFollowsSearchStorage) {
  struct Entity : core::DiskAnnSearcherEntity {
    bool uses_buffer_pool() const noexcept override {
      return buffered;
    }
    int read_key(core::diskann_id_t id,
                 core::diskann_key_t *key) const override {
      *key = id;
      return 0;
    }
    bool buffered{false};
  };
  auto entity = std::make_shared<Entity>();
  entity->buffered = GetParam() == StorageType::kBufferPool;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  auto measure = core::IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, measure);
  core::DiskAnnContext ctx(meta, measure, entity);
  // Include the two preallocated top-k entries in both measurements.
  ctx.set_group_params(2, 1);
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const size_t initial = budget.external_used();
  const std::string long_id(64UL << 10, 'x');
  {
    const size_t held = budget.available() - 4096;
    ASSERT_TRUE(budget.try_charge_external(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_external(held); });
    if (entity->buffered) {
      EXPECT_THROW(ctx.group_heap(long_id), std::bad_alloc);
      EXPECT_TRUE(ctx.group_topk_heaps().empty());
    } else {
      EXPECT_NO_THROW(ctx.group_heap(long_id));
    }
  }
  ctx.group_heap(long_id);
  const size_t charged = budget.external_used();
  if (entity->buffered) EXPECT_GE(charged, initial + long_id.size());
  ctx.group_heap(long_id);
  EXPECT_EQ(charged, budget.external_used());
  ctx.set_group_params(2, 1);
  EXPECT_EQ(initial, budget.external_used());
  ctx.resize_results(1);
  for (uint32_t i = 0; i < 3; ++i) {
    ctx.group_heap(std::string(64, 'a' + i))
        .emplace(i, core::VectorInfo(3.0f - i, core::kInvalidId));
  }
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t before = pool.external_used();
  {
    const size_t held = pool.available();
    ASSERT_TRUE(pool.try_charge_external(held));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    // Looking up an existing long key must not allocate another copy.
    EXPECT_NO_THROW(ctx.group_heap(std::string(64, 'b')));
    if (entity->buffered) {
      EXPECT_THROW(ctx.topk_to_result(0), std::bad_alloc);
      EXPECT_TRUE(ctx.group_result().empty());
    } else {
      EXPECT_NO_THROW(ctx.topk_to_result(0));
    }
  }
  ctx.topk_to_result(0);
  EXPECT_EQ(before, pool.external_used());
  const auto &groups = ctx.group_result();
  ASSERT_EQ(2u, groups.size());
  EXPECT_EQ(std::string(64, 'c'), groups[0].group_id());
  EXPECT_EQ(std::string(64, 'b'), groups[1].group_id());
  ASSERT_EQ(1u, groups[0].docs().size());
  EXPECT_EQ(2u, groups[0].docs().front().key());
}

void OpenWithoutPageTable(const Index::Pointer &index, const std::string &path);

TEST_P(DiskAnnReadBudgetTest, SearchAndFetchRespectWorkspaceBudget) {
  const auto path = (directory_ / "fp16.index").string();
  const auto param = parameters(true);
  std::vector<ailego::Float16> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(4095));
  ASSERT_TRUE(ailego::MemoryLimitPool::get_instance()
                  .configure_process_rss_limit(kHighRss));

  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  if (GetParam() == StorageType::kBufferPool) {
    // Reject the serialized model even with ample process headroom.
    EXPECT_EQ(core::IndexError_NoMemory, index->open(path, options));
    ASSERT_EQ(0u, pool.used());
    ASSERT_EQ(0, pool.init(kPoolBytes));
    ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  } else {
    ASSERT_EQ(0, index->open(path, options));
  }
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  query->fetch_vector = true;
  const VectorData input{DenseVector{rows.data()}};
  SearchResult result;
  if (GetParam() == StorageType::kBufferPool) {
    // Leave less than one sector after admitting the model.
    ASSERT_GT(pool.available(), 4095u);
    const size_t held = pool.available() - 4095;
    ASSERT_TRUE(pool.try_charge_external(held));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    for (bool linear : {false, true}) {
      query->is_linear = linear;
      EXPECT_EQ(core::IndexError_NoMemory,
                index->search(input, query, &result));
      EXPECT_TRUE(result.doc_list_.empty());
    }
    VectorDataBuffer fetched;
    EXPECT_EQ(core::IndexError_NoMemory, index->fetch(7, &fetched));
  }
  for (bool linear : {false, true}) {
    query->is_linear = linear;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(1u, result.doc_list_.size());
    const auto id = result.doc_list_.front().key();
    if (linear) {
      EXPECT_EQ(0u, id);
    }
    ASSERT_LT(id, kDocs);
    const std::string expected(
        reinterpret_cast<const char *>(rows.data() + id * kDimension),
        kDimension * sizeof(ailego::Float16));
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(id, &fetched));
    EXPECT_EQ(expected, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    EXPECT_EQ(expected, result.doc_list_.front().vector_string());
    if (GetParam() == StorageType::kMMAP) EXPECT_EQ(0u, pool.used());
  }
  query->is_linear = false;
  query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 7);
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(7u, result.doc_list_.front().key());
  ASSERT_EQ(0, index->close());
}

TEST(DiskAnnVisitBitmapBudgetTest, RejectsAndRetriesWith4095ByteCache) {
  auto &payload = ailego::PoolPayloadBudget::get_instance();
  auto &rss = ailego::MemoryLimitPool::get_instance();
  const auto previous_capacity = payload.capacity();
  const auto previous_limit = rss.process_rss_limit();
  using Budget = ailego::QueueResidentSampleTestPeer;
  ASSERT_EQ(0, payload.init(4095));
  const bool background_running = Budget::pause_background(rss);
  const auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(previous_limit));
    EXPECT_EQ(0, payload.init(previous_capacity));
    if (background_running) Budget::resume_background(rss);
  });

  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  auto measure = core::IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, measure);
  struct SearchEntity : core::DiskAnnSearcherEntity {
    bool uses_buffer_pool() const noexcept override {
      return buffered;
    }
    bool buffered{false};
  };
  auto entity = std::make_shared<SearchEntity>();
  // Only metadata is needed to create the context. The real visited bitmap
  // will cover 16 Mi IDs without building an index of that size.
  *entity->mutable_doc_cnt() = uint64_t{1} << 24;
  const auto create_context = [&](std::unique_ptr<core::DiskAnnContext> &out) {
    auto context = std::make_unique<core::DiskAnnContext>(meta, measure, entity);
    const int status = context->init(core::DiskAnnContext::kSearcherContext, 16,
                                     4, meta.element_size(), false);
    if (status == 0) out = std::move(context);
    return status;
  };

  // Enough for the bitmap words and query scratch, but not the generation
  // bytes. A failed context must refund any partially allocated backing.
  constexpr size_t kInsufficient = (2UL << 20) + (128UL << 10);
  ASSERT_TRUE(Budget::configure_headroom(rss, kInsufficient));
  ASSERT_EQ(kInsufficient, Budget::available(rss));
  std::unique_ptr<core::DiskAnnContext> context;
  EXPECT_EQ(core::IndexError_NoMemory, create_context(context));
  EXPECT_EQ(nullptr, context);
  context.reset();
  // Account for heap allocations that have been freed since the last sample.
  Budget::refresh_rss(rss);
  EXPECT_EQ(kInsufficient, Budget::available(rss));

  constexpr size_t kSufficient = 3UL << 20;
  ASSERT_TRUE(Budget::configure_headroom(rss, kSufficient));
  ASSERT_EQ(0, create_context(context));
  EXPECT_LT(Budget::available(rss), size_t{1} << 20);
  EXPECT_EQ(0u, payload.used());
  context.reset();
  Budget::refresh_rss(rss);
  EXPECT_EQ(kSufficient, Budget::available(rss));

  // A bypass-only buffered reader must retain process admission.
  entity->buffered = true;
  ASSERT_TRUE(rss.configure_process_rss_limit(0));
  ASSERT_EQ(0, payload.init(0));
  ASSERT_TRUE(Budget::configure_headroom(rss, kInsufficient));
  EXPECT_EQ(core::IndexError_NoMemory, create_context(context));
  EXPECT_FALSE(context);
  ASSERT_TRUE(Budget::configure_headroom(rss, kSufficient));
  ASSERT_EQ(0, create_context(context));
  EXPECT_LT(Budget::available(rss), size_t{1} << 20);
  context.reset();

  // The same bitmap must also fit the pool for a buffered query. Reject
  // the generations array, refund the bits and retry with enough space.
  ASSERT_TRUE(rss.configure_process_rss_limit(0));
  ASSERT_EQ(0, payload.init(kInsufficient));
  EXPECT_EQ(core::IndexError_NoMemory, create_context(context));
  EXPECT_EQ(0u, payload.used());
  ASSERT_EQ(0, payload.init(kSufficient));
  ASSERT_EQ(0, create_context(context));
  EXPECT_GE(rss.external_used(), (2UL << 20) + (256UL << 10));
  context.reset();
  EXPECT_EQ(0u, payload.used());
}

TEST_P(DiskAnnReadBudgetTest, GraphPqBypassFitsSmallRssBudget) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr uint32_t kGraphDimension = 32;
  constexpr uint32_t kGraphDocs = 4096;
  constexpr size_t kRssHeadroom = 64UL << 10;
  const auto path = (directory_ / "graph_pq.index").string();
  // Seven bytes per PQ code exercise cuts across page boundaries.
  const auto param = parameters(false, kGraphDimension, 7);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317, kGraphDocs));

  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 32;
  query->list_size = 32;
  const std::array<float, kGraphDimension> values{};
  const VectorData input{DenseVector{values.data()}};
  SearchResult expected;
  {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
    ASSERT_EQ(0, index->search(input, query, &expected));
    ASSERT_EQ(query->topk, expected.doc_list_.size());
    ASSERT_EQ(0, index->close());
  }

  auto &payload = ailego::PoolPayloadBudget::get_instance();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  const bool background_running = Budget::pause_background(rss);
  const auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(0));
    if (background_running) Budget::resume_background(rss);
  });
  ASSERT_TRUE(Budget::configure_headroom(rss, kRssHeadroom));
  ASSERT_EQ(kRssHeadroom, Budget::available(rss));

  SearchResult actual;
  ASSERT_EQ(0, index->search(input, query, &actual));
  ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
  for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
    EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
    EXPECT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
  }
  EXPECT_EQ(0u, payload.stats().page_used);
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, PrimaryKeyFetchVectorFitsSmallRssBudget) {
  if (GetParam() != StorageType::kMMAP) GTEST_SKIP();
  constexpr uint32_t kWideDimension = 2048;
  constexpr uint64_t kKey = 7;
  // Bound the vector workspace separately from the platform I/O context.
  // Windows embeds its OVERLAPPED slots in IoBackend; pread does not.
  constexpr size_t kRssHeadroom = (48UL << 10) + sizeof(core::IoBackend);
  SCOPED_TRACE(::testing::Message()
               << "I/O context bytes: " << sizeof(core::IoBackend));
  const auto path = (directory_ / "wide_vector.index").string();
  const auto param = parameters(false, kWideDimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  const bool background_running = Budget::pause_background(rss);
  const auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(0));
    if (background_running) Budget::resume_background(rss);
  });
  ASSERT_TRUE(Budget::configure_headroom(rss, kRssHeadroom));
  ASSERT_EQ(kRssHeadroom, Budget::available(rss));

  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 1;
  query->fetch_vector = true;
  query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, kKey);
  const std::array<float, kWideDimension> values{};
  const VectorData input{DenseVector{values.data()}};
  const std::string expected(
      reinterpret_cast<const char *>(rows.data() + kKey * kWideDimension),
      kWideDimension * sizeof(float));
  SearchResult result;
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(kKey, result.doc_list_.front().key());
  EXPECT_EQ(expected, result.doc_list_.front().vector_string());

  ASSERT_TRUE(Budget::configure_headroom(rss, 1024));
  EXPECT_EQ(core::IndexError_NoMemory, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(kKey, result.doc_list_.front().key());
  EXPECT_EQ(expected, result.doc_list_.front().vector_string());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(expected, result.doc_list_.front().vector_string());
}

TEST_P(DiskAnnReadBudgetTest, CosineFetchRestoresOwnedVectorPayloads) {
  const auto path = (directory_ / "cosine_vectors.index").string();
  const auto param = parameters(false);
  param->metric_type = MetricType::kCosine;
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 2;
  query->list_size = 48;
  query->fetch_vector = true;
  const VectorData input{DenseVector{rows.data() + 17 * kDimension}};
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    query->is_linear = mode == 1;
    query->bf_pks = mode == 2 ? std::make_shared<std::vector<uint64_t>>(
                                    std::initializer_list<uint64_t>{17, 18})
                              : nullptr;
    SearchResult result;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(query->topk, result.doc_list_.size());
    ASSERT_EQ(result.doc_list_.size(), result.reverted_vector_list_.size());
    for (size_t i = 0; i < result.doc_list_.size(); ++i) {
      // DiskANN's result owns a string instead of borrowing a raw pointer.
      EXPECT_EQ(nullptr, result.doc_list_[i].vector());
      const auto id = result.doc_list_[i].key();
      ASSERT_LT(id, kDocs);
      const auto &bytes = result.reverted_vector_list_[i];
      ASSERT_EQ(kDimension * sizeof(float), bytes.size());
      for (size_t d = 0; d < kDimension; ++d) {
        float actual;
        std::memcpy(&actual, bytes.data() + d * sizeof(float), sizeof(float));
        EXPECT_NEAR(rows[id * kDimension + d], actual, 1e-6F);
      }
    }
  }
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, PrimaryKeySearchUsesCallerOutputBuffers) {
  const auto path = (directory_ / "converted_fp16.index").string();
  const auto param =
      DiskAnnIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .with_dimension(kDimension)
          .with_max_degree(16)
          .with_list_size(48)
          .with_pq_chunk_num(8)
          .build();
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));

  constexpr uint32_t topk = 4096;
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = topk;
  query->list_size = 48;
  query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 7);
  std::vector<int64_t> ids(topk, -42);
  std::vector<float> scores(topk, -42.0f);
  // Refuse only an aligned DiskAnnReadVector<int64_t> of length topk.
  // The key lookup and its result should fit without a second ID buffer.
  refused_aligned_size =
      ailego::BudgetedAllocator<int64_t>::charge_bytes(ids.size());
  const auto restore =
      ailego::ScopeGuard::Make([] { refused_aligned_size = 0; });
  const VectorData input{DenseVector{rows.data() + 7 * kDimension}};
  ASSERT_EQ(
      0, index->search_internal_ids(input, query, ids.data(), scores.data()));
  EXPECT_EQ(7, ids.front());
  EXPECT_GE(scores.front(), 0.0f);
  EXPECT_LT(scores.front(), 1e-4f);
  EXPECT_EQ(-1, ids.back());
  EXPECT_TRUE(std::isnan(scores.back()));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, PrimaryKeySearchGrowsHeapWithMatches) {
  const auto path = (directory_ / "large_topk.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));

  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 4096;
  query->list_size = 48;
  query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 7);
  const VectorData input{DenseVector{rows.data() + 7 * kDimension}};
  SearchResult result;
  using HeapEntry = std::pair<core::diskann_id_t, core::VectorInfo>;
  refused_aligned_size =
      ailego::BudgetedAllocator<HeapEntry>::charge_bytes(query->topk);
  const auto restore =
      ailego::ScopeGuard::Make([] { refused_aligned_size = 0; });
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(7u, result.doc_list_.front().key());

  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(7, &fetched));
  query->topk = 1;
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(7u, result.doc_list_.front().key());
  ASSERT_EQ(0, index->close());
}

class StartupFaultLogger final : public ailego::Logger {
 public:
  StartupFaultLogger(std::string_view format_prefix,
                     std::function<void()> fault)
      : format_prefix_(format_prefix), fault_(std::move(fault)) {}

  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }

  void log(int, const char *, int, const char *format, va_list) override {
    if (std::this_thread::get_id() == caller_ &&
        std::string_view(format).substr(0, format_prefix_.size()) ==
            format_prefix_) {
      fault_();
    }
  }

 private:
  const std::thread::id caller_{std::this_thread::get_id()};
  const std::string_view format_prefix_;
  const std::function<void()> fault_;
};

int WithStartupFault(std::string_view format_prefix,
                     const std::function<void()> &fault,
                     const std::function<int()> &run) {
  auto previous = ailego::LoggerBroker::Register(
      std::make_shared<StartupFaultLogger>(format_prefix, fault));
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  const auto restore = ailego::ScopeGuard::Make([&] {
    ailego::LoggerBroker::SetLevel(previous_level);
    ailego::LoggerBroker::Register(std::move(previous));
  });
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  return run();
}

void OpenWithoutPageTable(const Index::Pointer &index,
                          const std::string &path) {
  // Force storage to bypass the cache, then return capacity for PQ loading.
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_GT(pool.available(), 4095u);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - 4095);
  const StorageOptions options{StorageType::kBufferPool, false, true};
  const int status = WithStartupFault(
      "DiskAnnStreamer::load Begin", [&] { pressure.retain_at_most(0); },
      [&] { return index->open(path, options); });
  ASSERT_EQ(0, status);
  EXPECT_EQ(0u, pool.metadata_used());
}

constexpr std::string_view kMedoidReadLog =
    "Loading centroid data from medoid vector data";

TEST_P(DiskAnnReadBudgetTest, SmallerGraphReadsPreserveTheSearchFrontier) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "frontier.index").string();
  const auto param = parameters(false, 32, 4);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317, 1024));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  query->filter = std::make_shared<IndexFilter>();
  std::vector<uint64_t> visits;
  query->filter->set([&](uint64_t id) {
    visits.push_back(id);
    return id % 4 == 1;
  });
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(query->topk, expected.doc_list_.size());
  ASSERT_GT(visits.size(), 32u);
  const auto expected_visits = visits;
  ASSERT_EQ(0, index->close());

  // Start with a fresh context. Even without any cache pages the remaining
  // workspace can hold at most half of a 32-node frontier.
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  constexpr size_t room = 16 * core::DiskAnnUtil::kSectorSize;
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - room);
  const auto waits = pool.stats().capacity_waits;
  visits.clear();
  SearchResult actual;
  ASSERT_EQ(0, index->search(input, query, &actual));
  ASSERT_EQ(query->topk, actual.doc_list_.size());
  EXPECT_EQ(expected_visits, visits);

  // A refusal can still occur after estimating the available workspace.
  // Require one node, then allow exactly one and retry the same frontier.
  const auto restore =
      ailego::ScopeGuard::Make([] { max_sector_bytes = SIZE_MAX; });
  max_sector_bytes = 0;
  SearchResult failed;
  EXPECT_EQ(core::IndexError_NoMemory, index->search(input, query, &failed));
  EXPECT_TRUE(failed.doc_list_.empty());
  max_sector_bytes = core::DiskAnnUtil::kSectorSize;
  visits.clear();
  std::array<int64_t, 5> ids;
  std::array<float, 5> scores;
  ASSERT_EQ(
      0, index->search_internal_ids(input, query, ids.data(), scores.data()));
  EXPECT_EQ(expected_visits, visits);
  EXPECT_EQ(waits, pool.stats().capacity_waits);
  for (size_t i = 0; i < ids.size(); ++i) {
    const auto &doc = expected.doc_list_[i];
    EXPECT_EQ(doc.key(), actual.doc_list_[i].key());
    EXPECT_EQ(doc.score(), actual.doc_list_[i].score());
    EXPECT_EQ(static_cast<int64_t>(doc.key()), ids[i]);
    EXPECT_EQ(doc.score(), scores[i]);
  }
  ASSERT_EQ(0, index->close());
}

#if defined(__linux__) && !defined(__ANDROID__)
TEST_P(DiskAnnReadBudgetTest, MixedPageTiesFollowFrontierAcrossReadBatches) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  auto &aio = LibAioLoader::Instance();
  if (!aio.load() || ailego::kVectorPageSize != core::DiskAnnUtil::kSectorSize)
    GTEST_SKIP() << "Mixed page reads require libaio and page-sized sectors";
  struct Reader : core::BufferPoolAlignedFileReader {
    explicit Reader(std::shared_ptr<ailego::VecBufferPool> cache)
        : BufferPoolAlignedFileReader(cache), pool(std::move(cache)) {}
    std::shared_ptr<ailego::VecBufferPool> pool;
    ailego::block_id_t hot = 0;
    bool mixed = false;
    size_t widest = 0;
    int submit(core::PendingBatch &batch, std::vector<core::AlignedRead> &reads,
               core::IOContext &ctx) override {
      widest = std::max(widest, reads.size());
      if (!hot && reads.size() > 1) {
        // Warm the last node only, leaving the frontier head on disk.
        hot = reads.back().offset / ailego::kVectorPageSize;
        if (!pool->acquire_buffer(hot)) return core::IndexError_NoMemory;
        pool->release_pages(&hot, 1);
      }
      return BufferPoolAlignedFileReader::submit(batch, reads, ctx);
    }
    int get_completed(core::PendingBatch &batch, core::IOContext &ctx,
                      int minimum, std::vector<uint32_t> &done) override {
      const bool first = ctx && ctx->aio_active && !batch.n_reaped;
      const int n =
          BufferPoolAlignedFileReader::get_completed(batch, ctx, minimum, done);
      if (first && n > 0 && done.front() != 0) mixed = true;
      return n;
    }
  };
  // One node per sector. Every inner product with the zero query ties.
  constexpr uint32_t kDim = 512;
  const auto path = (directory_ / "mixed.index").string();
  auto param = parameters(false, kDim);
  param->metric_type = MetricType::kInnerProduct;
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  std::vector<float> zero(kDim);
  const core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, kDim);
  const auto restore =
      ailego::ScopeGuard::Make([] { max_sector_bytes = SIZE_MAX; });
  std::vector<uint64_t> expected;
  ailego::block_id_t hot = 0;
  for (bool split : {false, true}) {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
    auto streamer = index->index_searcher();
    auto &diskann = dynamic_cast<core::DiskAnnStreamer &>(*streamer);
    auto pool = core::DiskAnnCacheTestPeer::pool(diskann);
    ASSERT_TRUE(pool->cache_enabled());
    auto reader = std::make_shared<Reader>(pool);
    ASSERT_EQ(0, reader->open_from_pool(path));
    core::DiskAnnCacheTestPeer::set_reader(diskann, reader);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    auto &search = dynamic_cast<core::DiskAnnContext &>(*ctx);
    auto &io = search.io_ctx();
    ASSERT_EQ(nullptr, io);
    io = new core::IoBackend;
    io->type = ailego::IOBackendType::kLibAio;
    const int ret =
        aio.setup_budgeted(MAX_IO_DEPTH, io->aio_ctx, io->aio_memory);
    if (ret == -EPERM || ret == -ENOSYS) GTEST_SKIP() << "io_setup disabled";
    ASSERT_EQ(0, ret);
    search.set_list_size(48);
    search.set_topk(1);
    search.set_fetch_vector(true);
    std::vector<uint64_t> visits;
    search.set_filter([&](uint64_t key) {
      visits.push_back(key);
      return visits.size() == 1;  // Exclude the medoid.
    });
    if (split) {
      ASSERT_NE(nullptr, pool->acquire_buffer(hot));
      pool->release_pages(&hot, 1);
      max_sector_bytes = core::DiskAnnUtil::kSectorSize;
    }
    ASSERT_EQ(0, streamer->search_impl(zero.data(), meta, 1, ctx));
    if (!split) {
      ASSERT_TRUE(reader->mixed);
      hot = reader->hot;
      expected = visits;
    } else {
      EXPECT_EQ(1u, reader->widest);
      EXPECT_EQ(expected, visits);
    }
    ASSERT_GT(visits.size(), 2u);
    ASSERT_EQ(1u, ctx->result().size());
    const auto &doc = ctx->result().front();
    ASSERT_EQ(expected[1], doc.key());
    EXPECT_EQ(0.0f, doc.score());
    ASSERT_LT(doc.key(), kDocs);
    ASSERT_EQ(kDim * sizeof(float), doc.vector_string().size());
    EXPECT_EQ(0, std::memcmp(doc.vector_string().data(),
                             rows.data() + doc.key() * kDim,
                             doc.vector_string().size()));
    ASSERT_EQ(0, index->close());
  }
}
#endif

TEST_P(DiskAnnReadBudgetTest, GroupExpansionRetriesWithOneSector) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "group.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto streamer = index->index_searcher();
  const core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, kDimension);
  const auto restore =
      ailego::ScopeGuard::Make([] { max_sector_bytes = SIZE_MAX; });
  std::vector<uint64_t> expected;
  std::vector<std::pair<uint64_t, float>> expected_docs;
  for (bool split : {false, true}) {
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    // A single group forces stage two to expand the original candidates.
    ctx->set_group_params(2, 3);
    std::vector<uint64_t> visits;
    size_t before = 0;
    ctx->set_group_by([&](uint64_t key) {
      if (visits.empty()) before = two_sector_allocations;
      visits.push_back(key);
      return std::string("only");
    });
    if (split) max_sector_bytes = core::DiskAnnUtil::kSectorSize;
    ASSERT_EQ(0, streamer->search_impl(rows.data(), meta, 1, ctx));
    ASSERT_EQ(1u, ctx->group_result().size());
    std::vector<std::pair<uint64_t, float>> docs;
    for (const auto &doc : ctx->group_result().front().docs())
      docs.emplace_back(doc.key(), doc.score());
    ASSERT_EQ(3u, docs.size());
    ASSERT_GT(visits.size(), 6u);
    if (!split) {
      expected = visits;
      expected_docs = docs;
    } else {
      EXPECT_EQ(1u, two_sector_allocations - before);
      EXPECT_EQ(expected, visits);
      EXPECT_EQ(expected_docs, docs);
    }
  }
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, GraphReadsLeaveRoomForCandidateVectors) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr uint32_t dimension = 768;
  const auto path = (directory_ / "graph_vectors.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 10;
  query->fetch_vector = true;
  ASSERT_EQ(0, index->open(path, options));
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(query->topk, expected.doc_list_.size());
  ASSERT_EQ(0, index->close());

  auto &pool = ailego::PoolPayloadBudget::get_instance();
  for (bool cached : {true, false}) {
    SCOPED_TRACE(cached);
    if (cached) {
      ASSERT_EQ(0, index->open(path, options));
      ASSERT_GT(pool.metadata_used(), 0u);
    } else {
      ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
    }
    // The ten candidate vectors need 30 KiB alongside the graph and PQ.
    constexpr size_t room = 80UL << 10;
    const size_t fixed = pool.metadata_used() + pool.external_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - fixed - room);
    SearchResult actual;
    ASSERT_EQ(0, index->search(input, query, &actual));
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(query->topk, actual.doc_list_.size());
    for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
      const auto &doc = actual.doc_list_[i];
      ASSERT_EQ(expected.doc_list_[i].key(), doc.key());
      EXPECT_EQ(expected.doc_list_[i].score(), doc.score());
      ASSERT_LT(doc.key(), kDocs);
      ASSERT_EQ(dimension * sizeof(float), doc.vector_string().size());
      EXPECT_EQ(0, std::memcmp(doc.vector_string().data(),
                               rows.data() + doc.key() * dimension,
                               dimension * sizeof(float)));
    }
  }

  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  ailego::MemoryReservation pressure;
  const size_t available = pool.available();
  ASSERT_GT(available, 96UL << 10);
  // An actual shortage must not publish a partial result or poison a retry.
  pressure.add(available - (48UL << 10));
  SearchResult failed;
  EXPECT_EQ(core::IndexError_NoMemory, index->search(input, query, &failed));
  EXPECT_TRUE(failed.doc_list_.empty());

  // Grow the read buffer for several hops before any vector can enter the
  // heap. Only ten matches need storage even with a much larger Top-K.
  pressure.retain_at_most(available - (96UL << 10));
  query->topk = 128;
  size_t visits = 0;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t) {
    ++visits;
    return visits <= 64 || visits > 74;
  });
  SearchResult filtered;
  const auto waits = pool.stats().capacity_waits;
  ASSERT_EQ(0, index->search(input, query, &filtered));
  EXPECT_EQ(10u, filtered.doc_list_.size());
  EXPECT_EQ(waits, pool.stats().capacity_waits);
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, GraphReadsLeaveRoomForResultHeapGrowth) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr uint32_t dimension = 768;
  constexpr size_t count = 300;
  const auto path = (directory_ / "graph_heap.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = count;
  query->fetch_vector = true;
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(count, expected.doc_list_.size());
  ASSERT_EQ(0, index->close());

  // Leave enough room for 300 results and small reads. At a heap growth
  // boundary the old and new entries must coexist before reading the graph.
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  for (bool fetch : {false, true}) {
    SCOPED_TRACE(fetch);
    ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
    query->fetch_vector = fetch;
    const size_t room =
        (96UL << 10) + (fetch ? count * dimension * sizeof(float) : 0);
    ASSERT_GT(pool.available(), room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - room);
    const auto waits = pool.stats().capacity_waits;
    if (fetch) {
      SearchResult actual;
      ASSERT_EQ(0, index->search(input, query, &actual));
      ASSERT_EQ(count, actual.doc_list_.size());
      for (size_t i = 0; i < count; ++i) {
        const auto &doc = expected.doc_list_[i];
        EXPECT_EQ(doc.key(), actual.doc_list_[i].key());
        EXPECT_EQ(doc.score(), actual.doc_list_[i].score());
        EXPECT_EQ(doc.vector_string(), actual.doc_list_[i].vector_string());
      }
    } else {
      std::array<int64_t, count> ids;
      std::array<float, count> scores;
      ASSERT_EQ(0, index->search_internal_ids(input, query, ids.data(),
                                              scores.data()));
      for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(static_cast<int64_t>(expected.doc_list_[i].key()), ids[i]);
        EXPECT_EQ(expected.doc_list_[i].score(), scores[i]);
      }
    }
    EXPECT_EQ(waits, pool.stats().capacity_waits);
    ASSERT_EQ(0, index->close());
  }
}

TEST_P(DiskAnnReadBudgetTest, ScoresPagedNeighborsWithoutFullCodeBatch) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "paged_neighbors.index").string();
  const auto param = DiskAnnIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(256)
                         .with_max_degree(96)
                         .with_list_size(100)
                         .with_pq_chunk_num(256)
                         .build();
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  query->fetch_vector = false;
  std::vector<uint64_t> visits;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t id) {
    visits.push_back(id);
    return false;
  });
  ASSERT_EQ(0, index->open(path, options));
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(query->topk, expected.doc_list_.size());
  const auto expected_visits = visits;
  ASSERT_EQ(0, index->close());

  // Even the first, single-node read cannot guarantee a full set of PQ
  // codes. The LUT takes 256 KiB and 96 neighbors need another 24 KiB.
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  for (bool cached : {false, true}) {
    SCOPED_TRACE(cached);
    if (cached) {
      ASSERT_EQ(0, index->open(path, options));
      ASSERT_GT(pool.metadata_used(), 0u);
    } else {
      ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
    }
    constexpr size_t room = 288UL << 10;
    const size_t fixed = pool.metadata_used() + pool.external_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - fixed - room);
    const auto waits = pool.stats().capacity_waits;
    for (int repeat = 0; repeat < 2; ++repeat) {
      visits.clear();
      SearchResult actual;
      ASSERT_EQ(0, index->search(input, query, &actual));
      ASSERT_EQ(expected_visits, visits);
      ASSERT_EQ(query->topk, actual.doc_list_.size());
      for (size_t i = 0; i < query->topk; ++i) {
        EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
        EXPECT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
      }
    }
    EXPECT_EQ(waits, pool.stats().capacity_waits);
    ASSERT_EQ(0, index->close());
  }
}

TEST_P(DiskAnnReadBudgetTest, PagedScoringYieldsToGraphReadsUnderRssPressure) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "paged_rss.index").string();
  const auto param = DiskAnnIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(256)
                         .with_max_degree(96)
                         .with_list_size(100)
                         .with_pq_chunk_num(256)
                         .build();
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  query->fetch_vector = false;
  std::vector<uint64_t> visits;
  bool inject_refusal = false;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t id) {
    if (inject_refusal && visits.empty()) refuse_next_sector = true;
    visits.push_back(id);
    return false;
  });
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(query->topk, expected.doc_list_.size());
  const auto expected_visits = visits;
  ASSERT_EQ(0, index->close());

  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  const bool running = Budget::pause_background(rss);
  const auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(0));
    if (running) Budget::resume_background(rss);
  });
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  // At 1 MiB the batch fits. Simulate a competing allocation taking the
  // first sector after the estimate, before the medoid can be read.
  const auto check_budget = [&](size_t kib) {
    SCOPED_TRACE(kib);
    if (pool.capacity()) {
      ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
      ASSERT_GT(pool.available(), 8UL << 20);
    } else {
      ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
    }
    ASSERT_TRUE(Budget::configure_headroom(rss, kib << 10));
    const auto waits = pool.stats().capacity_waits;
    visits.clear();
    SearchResult actual;
    inject_refusal = kib == 1024;
    auto reset = ailego::ScopeGuard::Make([] { refuse_next_sector = false; });
    ASSERT_EQ(0, index->search(input, query, &actual));
    EXPECT_FALSE(refuse_next_sector);
    EXPECT_EQ(waits, pool.stats().capacity_waits);
    EXPECT_EQ(expected_visits, visits);
    ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
    for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
      EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
      EXPECT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
    }
    ASSERT_TRUE(rss.configure_process_rss_limit(0));
    ASSERT_EQ(0, index->close());
  };
  for (size_t kib : {288, 302, 304, 1024}) {
    ASSERT_NO_FATAL_FAILURE(check_budget(kib));
  }
  // With the pool off, RSS alone must still trigger the same fallback.
  ASSERT_EQ(0, pool.init(0));
  for (size_t kib : {288, 1024}) {
    ASSERT_NO_FATAL_FAILURE(check_budget(kib));
  }
}

TEST_P(DiskAnnReadBudgetTest, GraphCandidatesFitWhenListExceedsDocCount) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "large-list.index").string();
  const auto param = parameters(false, 2048);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 10;
  query->list_size = 16384;
  std::vector<uint64_t> visits;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t key) {
    visits.push_back(key);
    return key % 4 == 1;
  });
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(query->topk, expected.doc_list_.size());
  ASSERT_FALSE(visits.empty());
  const auto expected_visits = visits;
  ASSERT_EQ(0, index->close());

  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  constexpr size_t room = 128UL << 10;
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - room);
  visits.clear();
  SearchResult actual;
  ASSERT_EQ(0, index->search(input, query, &actual));
  EXPECT_EQ(expected_visits, visits);
  ASSERT_EQ(query->topk, actual.doc_list_.size());
  for (size_t i = 0; i < query->topk; ++i) {
    EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
    EXPECT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
  }
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, ExactSearchFallsBackToSingleNode) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr size_t dimension = 2048;
  const auto path = (directory_ / "wide.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data() + 4 * dimension}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  std::vector<uint64_t> visits;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t key) {
    visits.push_back(key);
    return key == 3;
  });
  for (bool linear : {false, true}) {
    SCOPED_TRACE(linear);
    query->is_linear = linear;
    query->bf_pks = linear ? nullptr
                           : std::make_shared<std::vector<uint64_t>>(
                                 std::initializer_list<uint64_t>{1, 3, 4});
    for (bool fetch : {false, true}) {
      SCOPED_TRACE(fetch);
      query->fetch_vector = fetch;
      ASSERT_EQ(0, index->open(path, options));
      visits.clear();
      SearchResult expected;
      ASSERT_EQ(0, index->search(input, query, &expected));
      ASSERT_EQ(1u, expected.doc_list_.size());
      ASSERT_EQ(4u, expected.doc_list_[0].key());
      const auto expected_visits = visits;
      ASSERT_EQ(0, index->close());

      // The query needs 24 KiB and each node needs three 4 KiB sectors.
      // With a payload, two nodes would fit only before preparing the result.
      const size_t room =
          (44UL << 10) + (fetch ? dimension * sizeof(float) : 0);
      for (bool cached : {false, true}) {
        SCOPED_TRACE(cached);
        if (cached) {
          ASSERT_EQ(0, index->open(path, options));
        } else {
          ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
        }
        const size_t fixed = pool.metadata_used() + pool.external_used();
        ASSERT_GT(pool.capacity(), fixed + room);
        ailego::MemoryReservation pressure;
        pressure.add(pool.capacity() - fixed - room);
        SearchResult actual;
        if (!cached) {
          const auto restore =
              ailego::ScopeGuard::Make([] { max_sector_bytes = SIZE_MAX; });
          max_sector_bytes = 0;
          EXPECT_EQ(core::IndexError_NoMemory,
                    index->search(input, query, &actual));
        }
        visits.clear();
        const auto before = pool.stats();
        ASSERT_EQ(0, index->search(input, query, &actual));
        // Isolate optional-sector waits from concurrent cache reclamation.
        if (!cached)
          EXPECT_EQ(before.capacity_waits, pool.stats().capacity_waits);
        EXPECT_EQ(before.capacity_wait_timeouts,
                  pool.stats().capacity_wait_timeouts);
        EXPECT_EQ(expected_visits, visits);
        ASSERT_EQ(1u, actual.doc_list_.size());
        const auto &doc = actual.doc_list_[0];
        EXPECT_EQ(expected.doc_list_[0].key(), doc.key());
        EXPECT_EQ(expected.doc_list_[0].score(), doc.score());
        if (fetch)
          EXPECT_EQ(expected.doc_list_[0].vector_string(), doc.vector_string());
        ASSERT_EQ(0, index->close());
      }
    }
  }
}

TEST_P(DiskAnnReadBudgetTest, FetchReleasesWorkspaceBeforeSearch) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr size_t dimension = 2048;
  const auto path = (directory_ / "wide.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data() + 4 * dimension}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, index->open(path, options));
  SearchResult reference;
  ASSERT_EQ(0, index->search(input, query, &reference));
  ASSERT_EQ(1u, reference.doc_list_.size());
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, options));
  constexpr size_t room = 56UL << 10;
  const size_t fixed = pool.metadata_used() + pool.external_used();
  ASSERT_GT(pool.capacity(), fixed + room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.capacity() - fixed - room);
  const size_t base = pool.external_used();
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(4, &fetched));
  const auto expected = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  // The private reader can survive the call, the three sectors cannot.
  const auto idle = pool.external_used();
  EXPECT_LT(idle, base + core::DiskAnnUtil::kSectorSize);
  {
    const auto restore =
        ailego::ScopeGuard::Make([] { max_sector_bytes = SIZE_MAX; });
    max_sector_bytes = 0;
    EXPECT_EQ(core::IndexError_NoMemory, index->fetch(5, &fetched));
  }
  EXPECT_EQ(idle, pool.external_used());
  EXPECT_EQ(expected, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->fetch(4, &fetched));
  EXPECT_EQ(idle, pool.external_used());
  SearchResult result;
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(reference.doc_list_[0].key(), result.doc_list_[0].key());
  EXPECT_EQ(reference.doc_list_[0].score(), result.doc_list_[0].score());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(expected, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
}

TEST_P(DiskAnnReadBudgetTest, ReusedContextYieldsPriorSearchWorkspace) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr size_t dimension = 2048;
  const auto path = (directory_ / "switch.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data() + 4 * dimension}};
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  // No retry is allowed. A filter may already have observed the first attempt.
  struct Run {
    SearchResult result;
    std::vector<uint64_t> visits;
  };
  enum Mode { Linear, Graph, Filtered, Keys };
  const auto search = [&](Mode mode, Run &run) {
    auto query = std::make_shared<DiskAnnQueryParam>();
    query->topk = mode == Graph ? 1 : 256;
    query->list_size = mode == Filtered ? 256 : 48;
    query->is_linear = mode == Linear;
    if (mode == Keys) {
      query->bf_pks = std::make_shared<std::vector<uint64_t>>();
      for (uint64_t key = 0; key < kDocs; ++key) query->bf_pks->push_back(key);
    }
    query->filter = std::make_shared<IndexFilter>();
    query->filter->set([&](uint64_t key) {
      run.visits.push_back(key);
      return mode == Filtered && key != 4;
    });
    return index->search(input, query, &run.result);
  };

  std::array<Run, 4> expected;
  for (auto mode : {Linear, Graph, Filtered, Keys}) {
    ASSERT_EQ(0, index->open(path, options));
    ASSERT_EQ(0, search(mode, expected[mode]));
    if (mode == Filtered) {
      ASSERT_LE(expected[mode].result.doc_list_.size(), 1u);
    } else {
      ASSERT_EQ(mode == Graph ? 1u : 256u,
                expected[mode].result.doc_list_.size());
    }
    ASSERT_EQ(0, index->close());
  }
  // Keep the worker, index and reservation alive across the entire sequence.
  // Equal Top-K does not imply equal memory demand when the filter changes.
  for (bool cached : {false, true}) {
    SCOPED_TRACE(cached);
    if (cached) {
      ASSERT_EQ(0, index->open(path, options));
    } else {
      ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
    }
    constexpr size_t room = 56UL << 10;
    const size_t fixed = pool.metadata_used() + pool.external_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - fixed - room);
    const auto timeouts = pool.stats().capacity_wait_timeouts;
    for (auto mode :
         {Linear, Graph, Graph, Linear, Linear, Filtered, Graph, Keys, Graph}) {
      SCOPED_TRACE(static_cast<int>(mode));
      Run actual;
      ASSERT_EQ(0, search(mode, actual));
      EXPECT_EQ(expected[mode].visits, actual.visits);
      const auto &ref = expected[mode].result.doc_list_;
      const auto &docs = actual.result.doc_list_;
      ASSERT_EQ(ref.size(), docs.size());
      for (size_t i = 0; i < docs.size(); ++i) {
        EXPECT_EQ(ref[i].key(), docs[i].key());
        EXPECT_EQ(ref[i].score(), docs[i].score());
      }
    }
    EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
    ASSERT_EQ(0, index->close());
    pressure.retain_at_most(0);
    EXPECT_EQ(0u, pool.external_used());
  }
}

TEST_P(DiskAnnReadBudgetTest, IdleContextsYieldToSerialWorkers) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr size_t dimension = 2048;
  const auto path = (directory_ / "wide.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const StorageOptions options{GetParam(), false, true};
  const VectorData input{DenseVector{rows.data() + 4 * dimension}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, index->open(path, options));
  constexpr size_t room = 64UL << 10;
  const size_t fixed = pool.metadata_used() + pool.external_used();
  ASSERT_GT(pool.capacity(), fixed + room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.capacity() - fixed - room);
  const auto timeouts = pool.stats().capacity_wait_timeouts;
  std::promise<void> finish;
  const auto done = finish.get_future().share();
  std::vector<std::thread> workers;
  auto join = ailego::ScopeGuard::Make([&] {
    finish.set_value();
    for (auto &worker : workers) worker.join();
  });
  // Keep all previous workers alive but never overlap their searches.
  std::pair<uint64_t, float> expected;
  for (unsigned i = 0; i < 4; ++i) {
    SCOPED_TRACE(i);
    std::promise<int> completed;
    auto status = completed.get_future();
    workers.emplace_back([&, i, signal = std::move(completed)]() mutable {
      int ret;
      {
        SearchResult result;
        ret = index->search(input, query, &result);
        if (ret == 0) {
          EXPECT_EQ(1u, result.doc_list_.size());
          if (!result.doc_list_.empty()) {
            const auto &doc = result.doc_list_[0];
            if (i == 0) expected = {doc.key(), doc.score()};
            EXPECT_EQ(expected.first, doc.key());
            EXPECT_EQ(expected.second, doc.score());
          }
        }
      }
      signal.set_value(ret);
      done.wait();
    });
    ASSERT_EQ(0, status.get());
  }
  EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
  ASSERT_EQ(0, index->close());
  pressure.retain_at_most(0);
  EXPECT_EQ(0u, pool.external_used());
}

TEST_P(DiskAnnReadBudgetTest, IdleContextYieldsAcrossIndexesAndReopens) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  constexpr size_t dimension = 2048;
  const auto path = (directory_ / "wide.index").string();
  const auto param = parameters(false, dimension);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const VectorData input{DenseVector{rows.data() + 4 * dimension}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  auto other = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, other);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(other, path));
  constexpr size_t room = 64UL << 10;
  const size_t base = pool.external_used();
  ASSERT_GT(pool.capacity(), base + room);
  query->fetch_vector = true;
  SearchResult held;
  ASSERT_EQ(0, index->search(input, query, &held));
  ASSERT_EQ(1u, held.doc_list_.size());
  const auto id = held.doc_list_[0].key();
  ASSERT_LT(id, kDocs);
  const std::string expected(
      reinterpret_cast<const char *>(rows.data() + id * dimension),
      dimension * sizeof(float));
  ASSERT_EQ(expected, held.doc_list_[0].vector_string());
  ASSERT_GT(pool.external_used(), base);
  const auto waits = pool.stats().capacity_waits;
  {
    // Apply pressure after the first thread has cached its context. Switching
    // indexes on that same thread would release it without testing eviction.
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - base - room);
    std::thread worker([&] {
      SearchResult result;
      ASSERT_EQ(0, other->search(input, query, &result));
      ASSERT_EQ(1u, result.doc_list_.size());
      EXPECT_EQ(id, result.doc_list_[0].key());
      EXPECT_EQ(held.doc_list_[0].score(), result.doc_list_[0].score());
      EXPECT_EQ(expected, result.doc_list_[0].vector_string());
    });
    worker.join();
    EXPECT_EQ(base + pressure.bytes(), pool.external_used());
  }
  EXPECT_EQ(waits, pool.stats().capacity_waits);
  ASSERT_EQ(0, other->close());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(0u, pool.external_used());
  EXPECT_EQ(expected, held.doc_list_[0].vector_string());

  // After reopening, a stale entry must not consume the new membership.
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  const size_t reopened = pool.external_used();
  SearchResult again;
  ASSERT_EQ(0, index->search(input, query, &again));
  ASSERT_GT(pool.external_used(), reopened);
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - reopened);
  }
  EXPECT_EQ(reopened, pool.external_used());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(expected, held.doc_list_[0].vector_string());
}

TEST_P(DiskAnnReadBudgetTest, EvictionDuringNestedSearchKeepsOuterContext) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "nested.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  const VectorData input{DenseVector{rows.data()}};
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));

  // The nested context is idle when we ask for all remaining capacity.
  // The outer context is still checked out by the filter's caller.
  auto nested = [&] {
    const size_t active = pool.external_used();
    SearchResult inner;
    ASSERT_EQ(0, index->search(input, query, &inner));
    ASSERT_GT(pool.external_used(), active);
    {
      ailego::MemoryReservation pressure;
      pressure.add(pool.capacity() - active);
    }
    EXPECT_EQ(active, pool.external_used());
  };
  auto outer = std::make_shared<DiskAnnQueryParam>(*query);
  outer->filter = std::make_shared<IndexFilter>();
  bool entered = false;
  outer->filter->set([&](uint64_t) {
    if (!std::exchange(entered, true)) nested();
    return false;
  });
  SearchResult actual;
  ASSERT_EQ(0, index->search(input, outer, &actual));
  ASSERT_TRUE(entered);
  ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
  for (size_t i = 0; i < expected.doc_list_.size(); ++i) {
    EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
    EXPECT_EQ(expected.doc_list_[i].score(), actual.doc_list_[i].score());
  }
  index.reset();
  EXPECT_EQ(0u, pool.external_used());
}

TEST_P(DiskAnnReadBudgetTest, IdleSearchContextReturnsGraphSectors) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  struct TestIndex : DiskAnnIndex {
    using Index::init;
    void check_idle_context() {
      QueryContext idle(*this);
      ASSERT_EQ(0, idle.status());
      auto *ctx = dynamic_cast<core::DiskAnnContext *>(idle.get().get());
      ASSERT_NE(nullptr, ctx);
      EXPECT_EQ(0u, ctx->sector_buffer_size());
      idle.keep_on_success(0);
    }
  };
  const auto path = (directory_ / "idle_sectors.index").string();
  const auto param = parameters(false, 32, 4);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317, 1024));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(384UL << 10));
  auto index = std::make_shared<TestIndex>();
  ASSERT_EQ(0, index->init(*param));
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  const size_t base = pool.external_used();
  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  const auto search = [&](std::array<uint64_t, 5> &ids) {
    SearchResult result;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(ids.size(), result.doc_list_.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = result.doc_list_[i].key();
  };
  std::array<uint64_t, 5> expected;
  ASSERT_NO_FATAL_FAILURE(search(expected));
  // A smaller batch on the second thread could mask retained sectors.
  const size_t idle = pool.external_used();
  ASSERT_GT(idle, base);
  ASSERT_NO_FATAL_FAILURE(index->check_idle_context());
  std::thread other([&] {
    std::array<uint64_t, 5> actual;
    ASSERT_NO_FATAL_FAILURE(search(actual));
    EXPECT_EQ(expected, actual);
    index->check_idle_context();
  });
  other.join();
  EXPECT_EQ(idle, pool.external_used());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(0u, pool.external_used());
}

TEST_P(DiskAnnReadBudgetTest, BufferedContextsStayWithTheirQueryThread) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "idle.index").string();
  const auto param = parameters(false, 1, 1);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_NO_FATAL_FAILURE(OpenWithoutPageTable(index, path));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t base = pool.external_used();
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 5;
  query->list_size = 32;
  const auto search = [&] {
    SearchResult result;
    ASSERT_EQ(0, index->search(VectorData{DenseVector{rows.data()}}, query,
                               &result));
    ASSERT_EQ(5u, result.doc_list_.size());
  };
  ASSERT_NO_FATAL_FAILURE(search());
  const size_t warm = pool.external_used();
  ASSERT_GT(warm, base);

  // A second thread owns a separate context. Its exit must not take the
  // calling thread's idle workspace with it.
  std::thread other([&] {
    ASSERT_NO_FATAL_FAILURE(search());
    EXPECT_GT(pool.external_used(), warm);
  });
  other.join();
  EXPECT_EQ(warm, pool.external_used());

  // While the caller is inside a filter, a concurrent query needs its own
  // context. Neither query may overwrite the other's results.
  auto outer = std::make_shared<DiskAnnQueryParam>(*query);
  outer->filter = std::make_shared<IndexFilter>();
  bool nested = false;
  outer->filter->set([&](uint64_t) {
    if (!std::exchange(nested, true)) std::thread(search).join();
    return false;
  });
  SearchResult result;
  ASSERT_EQ(0, index->search(VectorData{DenseVector{rows.data()}}, outer,
                             &result));
  EXPECT_TRUE(nested);
  ASSERT_EQ(5u, result.doc_list_.size());

  EXPECT_EQ(warm, pool.external_used());
  ASSERT_EQ(0, index->close());
  EXPECT_EQ(0u, pool.external_used());
}

TEST_P(DiskAnnReadBudgetTest, TrainRetryRestoresPageTableAfterFailedBypass) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  auto index = IndexFactory::CreateAndInitIndex(*parameters(false));
  ASSERT_NE(nullptr, index);
  const auto path = (directory_ / "retry.index").string();
  ASSERT_EQ(0, index->open(path, {GetParam(), true}));
  std::mt19937 random(317);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kDocs; ++id) {
    for (auto &v : row) v = uniform(random);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
  }

  // Exhaust both the initial load and its cache-free retry after publishing.
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  std::array<ailego::MemoryReservation, 2> pressure;
  size_t loads = 0;
  const int status = WithStartupFault(
      "DiskAnnStreamer::load Begin",
      [&] {
        ASSERT_LT(loads, pressure.size());
        ASSERT_GT(pool.available(), 4095u);
        pressure[loads++].add(pool.available() - 4095);
      },
      [&] { return index->train(); });
  ASSERT_EQ(core::IndexError_NoMemory, status);
  ASSERT_EQ(2u, loads);
  for (auto &reservation : pressure) reservation.retain_at_most(0);
  ASSERT_EQ(0, index->train());
  EXPECT_GT(pool.metadata_used(), 0u);
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, PageTableYieldsOnlyOnLoadFailure) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "bypass.index").string();
  const auto param = parameters(false, 1, 1);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  // The second budget fits the model but not a default query. Loading
  // must preserve the page table without guessing the next query's size.
  for (size_t room : {4095u, 96u << 10}) {
    SCOPED_TRACE(room);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ailego::MemoryReservation pressure;
    int calls = 0;
    const int status = WithStartupFault(
        "DiskAnnStreamer::load Begin", [&] {
          if (++calls == 1) {
            EXPECT_GT(pool.metadata_used(), 0u);
            ASSERT_GT(pool.available(), room);
            pressure.add(pool.available() - room);
          } else {
            pressure.retain_at_most(0);
          }
        },
        [&] { return index->open(path, {GetParam(), false, true}); });
    ASSERT_EQ(0, status);
    pressure.retain_at_most(0);
    EXPECT_EQ(room == 4095 ? 2 : 1, calls);
    EXPECT_EQ(room == 4095, pool.metadata_used() == 0);
    SearchResult result;
    auto query = std::make_shared<DiskAnnQueryParam>();
    query->topk = 1;
    ASSERT_EQ(0, index->search(VectorData{DenseVector{rows.data()}}, query,
                               &result));
    ASSERT_EQ(1u, result.doc_list_.size());
    EXPECT_EQ(0u, result.doc_list_.front().key());
    ASSERT_EQ(0, index->close());
    EXPECT_EQ(0u, pool.used());
  }
}

TEST_P(DiskAnnReadBudgetTest, OverwriteRetiresUnsampledBuildInputMetadata) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  auto index = IndexFactory::CreateAndInitIndex(*parameters(false));
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open((directory_ / "collecting.index").string(),
                           {GetParam(), true}));
  auto close_index =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, index->close()); });
  std::array<float, kDimension> row{};
  const VectorData data{DenseVector{row.data()}};
  ASSERT_EQ(0, index->add(data, 0));
  ASSERT_EQ(0, index->add(data, 0));
  ASSERT_EQ(0, index->flush());

  using Budget = ailego::QueueResidentSampleTestPeer;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const bool was_running = Budget::pause_background(pool);
  auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(pool.configure_process_rss_limit(0));
    if (was_running) Budget::resume_background(pool);
  });
  static constexpr size_t kCredit = 1024;
  ASSERT_TRUE(Budget::configure_fixed_rss(
      pool, 96UL << 20, +[]() -> ailego::ProcessRssBudget::ResidentSample {
        return {32UL << 20, kCredit};
      }));
  ASSERT_EQ(kCredit, Budget::resident_credit(pool));

  // Fail after prepare() allocates the ordinal vector. Overwriting the
  // existing key reuses the warm pages and releases the unsampled vector.
  bool failed = false;
  EXPECT_EQ(core::IndexError_NoMemory,
            WithStartupFault(
                "Begin DiskAnnBuilder::train",
                [&] {
                  failed = true;
                  throw std::bad_alloc();
                },
                [&] { return index->train(); }));
  ASSERT_TRUE(failed);
  ASSERT_EQ(kCredit, Budget::resident_credit(pool));
  ASSERT_EQ(0, index->add(data, 0));
  EXPECT_EQ(kCredit, Budget::resident_credit(pool));
}

TEST_P(DiskAnnReadBudgetTest, MedoidReadPreservesNoMemoryAndCanRetry) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "startup.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 77));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  auto &rss = ailego::MemoryLimitPool::get_instance();
  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
  const auto options = StorageOptions{GetParam(), false, true};
  bool tightened = false;
  const int status = WithStartupFault(
      kMedoidReadLog, [&] { tightened = rss.configure_process_rss_limit(1); },
      [&] { return index->open(path, options); });
  EXPECT_TRUE(tightened);
  EXPECT_EQ(core::IndexError_NoMemory, status);
  EXPECT_EQ(0u, ailego::PoolPayloadBudget::get_instance().used());
  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
  ASSERT_EQ(0, index->open(path, options));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, FailedSearcherLoadReleasesOwnedReadMemory) {
  if (GetParam() != StorageType::kMMAP) GTEST_SKIP();
  const auto path = (directory_ / "searcher_startup.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 77));

  auto searcher = core::IndexFactory::CreateSearcher("DiskAnnSearcher");
  auto storage = core::IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_NE(nullptr, searcher);
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, searcher->init(ailego::Params{}));
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  ASSERT_EQ(0, storage->open(path, false));

  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  const bool background_running = Budget::pause_background(rss);
  const auto restore_budget = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(0));
    if (background_running) Budget::resume_background(rss);
  });
  // Give the index enough space for its PQ codes and key tables, but not
  // enough to admit the quantizer metadata.
  constexpr size_t kMeasurementLimit = 128UL << 20;
  constexpr size_t kReadAllowance = 64UL << 10;
  ASSERT_TRUE(Budget::configure_fixed_rss(rss, kMeasurementLimit));
  const size_t limit =
      kMeasurementLimit - Budget::available(rss) + kReadAllowance;
  ASSERT_TRUE(Budget::configure_fixed_rss(rss, limit));
  ASSERT_EQ(kReadAllowance, Budget::available(rss));
  bool reached_quantizer = false;
  EXPECT_EQ(core::IndexError_NoMemory,
            WithStartupFault(
                "Read quantizer meta buffer failed",
                [&] { reached_quantizer = true; },
                [&] { return searcher->load(storage, nullptr); }));
  ASSERT_TRUE(reached_quantizer);
  // Refresh the fixed sample so only live backing counts against the limit.
  ASSERT_TRUE(Budget::configure_fixed_rss(rss, limit));
  EXPECT_EQ(kReadAllowance, Budget::available(rss));

  ASSERT_TRUE(Budget::configure_fixed_rss(rss, kMeasurementLimit));
  ASSERT_EQ(0, searcher->load(storage, nullptr));
  EXPECT_EQ(kDocs, searcher->stats().loaded_count());
  ASSERT_EQ(0, searcher->unload());
}

TEST_P(DiskAnnReadBudgetTest, OptionalWarmupLogFailureDoesNotFailOpen) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto path = (directory_ / "warmup.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 77));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  size_t attempts = 0;
  const auto options = StorageOptions{GetParam(), false, true};
  const int status = WithStartupFault(
      "DiskANN PQ preparation: status=",
      [&] {
        ++attempts;
        throw std::bad_alloc();
      },
      [&] { return index->open(path, options); });
  EXPECT_EQ(1u, attempts);
  ASSERT_EQ(0, status);
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 48;
  SearchResult result;
  ASSERT_EQ(
      0, index->search(VectorData{DenseVector{rows.data()}}, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(result.doc_list_.front().key(), &fetched));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, InternalIdsPreserveNoMemoryFromAutoTrain) {
  if (GetParam() != StorageType::kBufferPool) GTEST_SKIP();
  const auto fine_param = FlatIndexParamBuilder()
                              .with_metric_type(MetricType::kL2sq)
                              .with_data_type(DataType::DT_FP32)
                              .with_dimension(kDimension)
                              .with_use_contiguous_memory(true)
                              .build();
  const auto fine_path = (directory_ / "flat.index").string();
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(fine_path, *fine_param, &rows, 77));
  auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
  ASSERT_NE(nullptr, fine);
  ASSERT_EQ(0, fine->open(fine_path, {StorageType::kMMAP, false, true}));

  const auto param = parameters(false);
  auto &rss = ailego::MemoryLimitPool::get_instance();
  for (bool refine : {false, true}) {
    // The RSS fault targets the medoid read during auto-training. Stage the
    // inputs with RSS accounting disabled, since a writeback worker would
    // retain its native stack allowance for the lifetime of this process.
    ASSERT_TRUE(rss.configure_process_rss_limit(0));
    SCOPED_TRACE(refine);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    const auto path =
        (directory_ / (refine ? "refined.index" : "coarse.index")).string();
    ASSERT_EQ(0, index->open(path, {GetParam(), true}));
    for (uint32_t id = 0; id < kDocs; ++id) {
      ASSERT_EQ(
          0, index->add(VectorData{DenseVector{rows.data() + id * kDimension}},
                        id));
    }

    auto query = std::make_shared<DiskAnnQueryParam>();
    query->topk = 1;
    query->list_size = 48;
    if (refine) {
      query->refiner_param = std::make_shared<RefinerParam>();
      query->refiner_param->scale_factor_ = 2;
      query->refiner_param->reference_index = fine;
    }
    const VectorData input{DenseVector{rows.data()}};
    int64_t id = -42;
    float score = -42.0f;
    bool tightened = false;
    const auto search = [&] {
      return index->search_internal_ids(input, query, &id, &score);
    };
    const int status = WithStartupFault(
        kMedoidReadLog, [&] { tightened = rss.configure_process_rss_limit(1); },
        search);
    EXPECT_TRUE(tightened);
    EXPECT_EQ(core::IndexError_NoMemory, status);
    EXPECT_EQ(-42, id);
    EXPECT_EQ(-42.0f, score);
    ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
    ASSERT_EQ(0, search());
    EXPECT_GE(id, 0);
    EXPECT_LT(id, kDocs);
    EXPECT_TRUE(std::isfinite(score));
    ASSERT_EQ(0, index->close());
    ASSERT_TRUE(rss.configure_process_rss_limit(0));
  }
  ASSERT_EQ(0, fine->close());
}

TEST_P(DiskAnnReadBudgetTest, LargeVectorSearchReleasesIdleCandidateSlots) {
  const auto path = (directory_ / "candidate_slots.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 77));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  auto &rss = ailego::MemoryLimitPool::get_instance();
  using Budget = ailego::QueueResidentSampleTestPeer;
  // Keep real background RSS samples out of the fixed-footprint ledger.
  const bool background_running = Budget::pause_background(rss);
  const auto restore_budget = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(rss.configure_process_rss_limit(0));
    if (background_running) Budget::resume_background(rss);
  });
  constexpr size_t kLargeLimit = 64UL << 20;
  constexpr size_t kFetchAllowance = 16UL << 10;
  ASSERT_TRUE(Budget::configure_fixed_rss(rss, kLargeLimit));

  const VectorData input{DenseVector{rows.data()}};
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = kDocs;
  query->list_size = 48;
  query->is_linear = true;
  {
    SearchResult result;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(kDocs, result.doc_list_.size());
  }
  // Reobserve the fixed footprint to compare only live budget charges.
  ASSERT_TRUE(Budget::configure_fixed_rss(rss, kLargeLimit));
  const size_t used_without_vectors = kLargeLimit - Budget::available(rss);
  query->fetch_vector = true;
  {
    SearchResult result;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(kDocs, result.doc_list_.size());
    EXPECT_EQ(kDimension * sizeof(float),
              result.doc_list_.front().vector_string().size());
  }
  ASSERT_TRUE(Budget::configure_fixed_rss(
      rss, used_without_vectors + kFetchAllowance));
  VectorDataBuffer fetched;
  EXPECT_EQ(0, index->fetch(7, &fetched));
  EXPECT_EQ(0, index->fetch(8, &fetched));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, GraphEvaluatesFilterOncePerExpandedNode) {
  const auto path = (directory_ / "filtered.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  ASSERT_TRUE(
      ailego::MemoryLimitPool::get_instance().configure_process_rss_limit(
          kHighRss));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 8;
  query->list_size = 48;
  query->filter = std::make_shared<IndexFilter>();
  std::vector<unsigned> visits(kDocs);
  query->filter->set([&](uint64_t id) {
    EXPECT_LT(id, kDocs);
    if (id >= kDocs) return true;
    ++visits[id];
    return (id % 2) == 0;
  });

  SearchResult result;
  ASSERT_EQ(
      0, index->search(VectorData{DenseVector{rows.data()}}, query, &result));
  ASSERT_FALSE(result.doc_list_.empty());
  for (const auto &doc : result.doc_list_) {
    EXPECT_EQ(1u, doc.key() % 2);
  }
  EXPECT_EQ(1u, *std::max_element(visits.begin(), visits.end()));

  // The first expansion is the same with or without filtering. When all
  // nodes are filtered the traversal can continue past the former history
  // limit, but it still only evaluates each node once.
  query->topk = query->list_size = 1;
  std::vector<uint64_t> expanded, expanded_with_filter;
  query->filter->set([&](uint64_t id) {
    expanded.push_back(id);
    return false;
  });
  const VectorData input{DenseVector{rows.data()}};
  ASSERT_EQ(0, index->search(input, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  query->filter->set([&](uint64_t id) {
    expanded_with_filter.push_back(id);
    return true;
  });
  ASSERT_EQ(0, index->search(input, query, &result));
  EXPECT_TRUE(result.doc_list_.empty());
  ASSERT_FALSE(expanded.empty());
  ASSERT_FALSE(expanded_with_filter.empty());
  EXPECT_EQ(expanded.front(), expanded_with_filter.front());
  std::sort(expanded_with_filter.begin(), expanded_with_filter.end());
  EXPECT_EQ(expanded_with_filter.end(),
            std::adjacent_find(expanded_with_filter.begin(),
                               expanded_with_filter.end()));
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, SameThreadSwitchRssRefusalAndRetry) {
  const auto param = parameters(false);
  const auto first_path = (directory_ / "first.index").string();
  const auto second_path = (directory_ / "second.index").string();
  std::vector<float> first_rows, second_rows;
  ASSERT_NO_FATAL_FAILURE(build_index(first_path, *param, &first_rows, 17));
  ASSERT_NO_FATAL_FAILURE(build_index(second_path, *param, &second_rows, 27));
  auto &rss = ailego::MemoryLimitPool::get_instance();
  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));

  auto first = IndexFactory::CreateAndInitIndex(*param);
  auto second = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  ASSERT_EQ(0, first->open(first_path, {GetParam(), false, true}));
  ASSERT_EQ(0, second->open(second_path, {GetParam(), false, true}));

  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 2;
  query->list_size = 48;
  query->fetch_vector = true;
  const VectorData first_input{DenseVector{first_rows.data() + kDimension}};
  const VectorData second_input{DenseVector{second_rows.data() + 2 * kDimension}};

  SearchResult result;
  ASSERT_EQ(0, second->search(second_input, query, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  const auto second_key = result.doc_list_.front().key();
  ASSERT_EQ(0, first->search(first_input, query, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  const auto first_key = result.doc_list_.front().key();
  auto saved = result.doc_list_.front();
  core::IndexDocument assigned;
  assigned = saved;
  const auto *vector_data = saved.vector_string().data();
  EXPECT_EQ(vector_data, result.doc_list_.front().vector_string().data());
  const auto saved_bytes = saved.vector_string();
  ASSERT_TRUE(rss.configure_process_rss_limit(1));
  ASSERT_GT(rss.process_rss(), rss.process_rss_limit());

  EXPECT_EQ(core::IndexError_NoMemory,
            second->search(second_input, query, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  EXPECT_EQ(first_key, result.doc_list_.front().key());
  std::array<int64_t, 2> ids{-42, -42};
  std::array<float, 2> scores{-42.0f, -42.0f};
  EXPECT_EQ(core::IndexError_NoMemory,
            second->search_internal_ids(second_input, query, ids.data(), scores.data()));
  EXPECT_EQ(-42, ids.front());
  EXPECT_EQ(-42.0f, scores.front());
  VectorDataBuffer fetched;
  EXPECT_EQ(core::IndexError_NoMemory, second->fetch(2, &fetched));

  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
  ASSERT_EQ(0, second->search(second_input, query, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  EXPECT_EQ(second_key, result.doc_list_.front().key());
  EXPECT_EQ(vector_data, saved.vector_string().data());
  EXPECT_EQ(saved_bytes, saved.vector_string());
  EXPECT_EQ(vector_data, assigned.vector_string().data());
  assigned = core::IndexDocument{7, 0.0f, 0, std::string("standalone")};
  EXPECT_EQ("standalone", assigned.vector_string());
  EXPECT_EQ(vector_data, saved.vector_string().data());
  ASSERT_EQ(0, second->search_internal_ids(second_input, query, ids.data(),
                                            scores.data()));
  EXPECT_EQ(static_cast<int64_t>(second_key), ids.front());
  ASSERT_EQ(0, second->fetch(2, &fetched));
  const auto previous = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  ASSERT_FALSE(previous.empty());

  ASSERT_TRUE(rss.configure_process_rss_limit(1));
  EXPECT_EQ(core::IndexError_NoMemory, second->fetch(1, &fetched));
  EXPECT_EQ(previous, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
  ASSERT_EQ(0, second->fetch(1, &fetched));
  EXPECT_NE(previous, std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, second->close());
  ASSERT_TRUE(rss.configure_process_rss_limit(1));
  EXPECT_EQ(core::IndexError_NoMemory,
            second->open(second_path, {GetParam(), false, true}));
  ASSERT_TRUE(rss.configure_process_rss_limit(kHighRss));
  ASSERT_EQ(0, second->open(second_path, {GetParam(), false, true}));
  ASSERT_EQ(0, second->search(second_input, query, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  EXPECT_EQ(second_key, result.doc_list_.front().key());
  ASSERT_EQ(0, second->close());
  ASSERT_EQ(0, first->close());
}

TEST_P(DiskAnnReadBudgetTest, ProviderReportsKeyReadFailure) {
  const auto path = (directory_ / "provider.index").string();
  const auto param = parameters(false);
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 67));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  auto provider = index->create_index_provider();
  ASSERT_NE(nullptr, provider);
  ASSERT_EQ(kDocs, provider->count());
  {
    auto iter = provider->create_iterator();
    ASSERT_NE(nullptr, iter);
    ASSERT_TRUE(iter->is_valid());
    ASSERT_EQ(0u, iter->key());
  }
  for (int i = 0; i < 64; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(64, true);
  }
  auto &rss = ailego::MemoryLimitPool::get_instance();
  ASSERT_TRUE(rss.configure_process_rss_limit(1));
  ASSERT_GT(rss.process_rss(), rss.process_rss_limit());
  auto iter = provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  if (GetParam() == StorageType::kBufferPool) {
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(core::IndexError_NoMemory, iter->status());
    iter->next();
    EXPECT_EQ(core::IndexError_NoMemory, iter->status());
  } else {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(0u, iter->key());
  }
  ASSERT_TRUE(rss.configure_process_rss_limit(0));
  iter = provider->create_iterator();
  for (uint32_t key = 0; key < kDocs; ++key) {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(key, iter->key());
    iter->next();
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
  iter.reset();
  provider.reset();
  ASSERT_EQ(0, index->close());
}

TEST_P(DiskAnnReadBudgetTest, RefinedInternalIdsMatchSearch) {
  const auto param = parameters(false);
  const auto path = (directory_ / "coarse.index").string();
  const auto flat_path = (directory_ / "flat.index").string();
  std::vector<float> rows;
  ASSERT_NO_FATAL_FAILURE(build_index(path, *param, &rows, 317));
  auto flat_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .build();
  ASSERT_NO_FATAL_FAILURE(build_index(flat_path, *flat_param, &rows, 317));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  auto flat = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_EQ(0, index->open(path, {GetParam(), false, true}));
  ASSERT_EQ(0, flat->open(flat_path, {StorageType::kMMAP, false, true}));
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 8;
  query->list_size = 48;
  query->refiner_param = std::make_shared<RefinerParam>();
  query->refiner_param->reference_index = flat;
  query->refiner_param->scale_factor_ = 2.0f;
  // Approximate search can miss the input row. Compare both concurrent
  // entry points against a serial search on the same graph for each query.
  std::array<std::array<SearchResult, 8>, 2> baseline;
  auto input = [&](size_t worker, size_t n) {
    const size_t id = worker * 64 + n;
    return VectorData{DenseVector{rows.data() + id * kDimension}};
  };
  for (size_t worker = 0; worker < baseline.size(); ++worker) {
    for (size_t n = 0; n < baseline[worker].size(); ++n) {
      auto &result = baseline[worker][n];
      ASSERT_EQ(0, index->search(input(worker, n), query, &result));
      ASSERT_EQ(query->topk, result.doc_list_.size());
    }
  }
  // Both refine entry points acquire a TLS context on the same Flat index.
  // Use independent output buffers and keep both readers open and trained.
  std::promise<void> start;
  auto ready = start.get_future().share();
  auto check = [&](size_t worker) {
    ready.wait();
    for (size_t n = 0; n < baseline[worker].size(); ++n) {
      const auto vector = input(worker, n);
      const auto &expected = baseline[worker][n].doc_list_;
      SearchResult docs;
      std::array<int64_t, 8> actual;
      std::array<float, 8> distances;
      ASSERT_EQ(0, index->search(vector, query, &docs));
      ASSERT_EQ(actual.size(), docs.doc_list_.size());
      ASSERT_EQ(0, index->search_internal_ids(vector, query, actual.data(),
                                              distances.data()));
      for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(expected[i].key(), docs.doc_list_[i].key());
        EXPECT_FLOAT_EQ(expected[i].score(), docs.doc_list_[i].score());
        EXPECT_EQ(expected[i].key(), static_cast<uint64_t>(actual[i]));
        EXPECT_FLOAT_EQ(expected[i].score(), distances[i]);
      }
    }
  };
  std::thread first(check, 0), second(check, 1);
  start.set_value();
  first.join();
  second.join();
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, flat->close());
}

TEST_P(DiskAnnReadBudgetTest, NestedInternalIdsStayIsolated) {
  const auto param = parameters(false);
  const auto first_path = (directory_ / "outer.index").string();
  const auto second_path = (directory_ / "inner.index").string();
  std::vector<float> outer, inner;
  ASSERT_NO_FATAL_FAILURE(build_index(first_path, *param, &outer, 27));
  ASSERT_NO_FATAL_FAILURE(build_index(second_path, *param, &inner, 31));
  auto first = IndexFactory::CreateAndInitIndex(*param);
  auto second = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, first->open(first_path, {GetParam(), false, true}));
  ASSERT_EQ(0, second->open(second_path, {GetParam(), false, true}));
  auto query = std::make_shared<DiskAnnQueryParam>();
  query->topk = 1;
  query->list_size = 256;
  const VectorData first_input{DenseVector{outer.data() + 5 * kDimension}};
  const VectorData second_input{DenseVector{inner.data() + 40 * kDimension}};
  int64_t expected = -1, expected_inner = -1;
  float expected_score = -1, expected_inner_score = -1;
  ASSERT_EQ(0, first->search_internal_ids(first_input, query, &expected, &expected_score));
  ASSERT_EQ(0, second->search_internal_ids(second_input, query, &expected_inner, &expected_inner_score));
  ASSERT_GE(expected, 0);
  ASSERT_GE(expected_inner, 0);
  ASSERT_NE(expected, expected_inner);
  auto outer_query = std::make_shared<DiskAnnQueryParam>(*query);
  outer_query->filter = std::make_shared<IndexFilter>();
  bool invoked = false;
  int nested_status = -2;
  int64_t nested = -1;
  float nested_score = -1;
  outer_query->filter->set([&](uint64_t) {
    if (!invoked) {
      invoked = true;
      nested_status = second->search_internal_ids(second_input, query, &nested, &nested_score);
    }
    return false;
  });
  int64_t result = -1;
  float score = -1;
  EXPECT_EQ(0, first->search_internal_ids(first_input, outer_query, &result, &score));
  EXPECT_TRUE(invoked);
  EXPECT_EQ(0, nested_status);
  EXPECT_EQ(expected_inner, nested);
  EXPECT_EQ(expected, result);
  EXPECT_EQ(expected_score, score);
  ASSERT_EQ(0, second->close());
  ASSERT_EQ(0, first->close());
}

INSTANTIATE_TEST_SUITE_P(Backends, DiskAnnReadBudgetTest,
                         ::testing::Values(StorageType::kMMAP,
                                           StorageType::kBufferPool));
}  // namespace
}  // namespace zvec::core_interface

#endif  // DISKANN_SUPPORTED
