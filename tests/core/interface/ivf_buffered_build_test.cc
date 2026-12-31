// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <future>
#include <thread>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_document.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/ivf/ivf_builder.h"
#include "algorithm/ivf/ivf_params.h"
#include "algorithm/ivf/ivf_streamer.h"
#include "interface/indexes/buffered_input.h"
#include "utility/chunk_read_storage.h"
#include "utility/utility_params.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core_interface {
namespace {

class CollectPressureIVFIndex : public IVFIndex {
 public:
  using Index::init;
  using IVFIndex::add;
  using IVFIndex::open;
  using IVFIndex::train;
  bool apply_pressure{false};
  bool drop_vector{false};
  std::weak_ptr<core::IVFEntity> last_entity;

 protected:
  int _collect_dense_result(const VectorData &query,
                            const core::IndexQueryMeta &meta,
                            const BaseIndexQueryParam::Pointer &params,
                            SearchResult *result,
                            core::IndexContext::Pointer &context) override {
    last_entity = static_cast<core::IVFSearcherContext &>(*context).entity();
    ailego::MemoryReservation filler;
    if (drop_vector && !context->result().empty()) {
      // A missing fetched row must not be hidden by another storage read.
      auto &doc = context->mutable_result(0)->front();
      doc = core::IndexDocument(doc.key(), doc.score());
    }
    if (apply_pressure) {
      // The hit payload is already allocated. Leave no room for the
      // decoding workspace, even after reclaiming cold cache entries.
      auto &pool = ailego::MemoryLimitPool::get_instance();
      auto &queue = ailego::BlockEvictionQueue::get_instance();
      for (int i = 0; i < 16; ++i)
        queue.reclaim_for_allocation(pool.capacity());
      filler.add(pool.available());
      EXPECT_FALSE(context->result().empty());
    }
    return IVFIndex::_collect_dense_result(query, meta, params, result,
                                           context);
  }
};

TEST(IVFBufferedBuildTest, LabelWindowLeavesRoomForBufferedInput) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr size_t count = 2048;
  constexpr size_t dim = 128;
  core::IndexMeta meta;
  meta.set_meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, dim), "./ivf-window");
  std::vector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    row[0] = static_cast<float>(i);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  ailego::Params params;
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  ASSERT_EQ(0, builder.train(threads, input));

  // A full copy window would fit after the label tables, but would leave
  // no room for the iterator to read even the first row.
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
  const size_t room =
      ailego::BudgetedAllocator<core::IVFBuildRecords::Record>::charge_bytes(
          count) +
      ailego::BudgetedAllocator<size_t>::charge_bytes(5) +
      ailego::MemoryLimitPool::workspace_buffer_charge(count *
                                                       input->element_size());
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - room);
  const int ret = builder.build(threads, input);
  EXPECT_EQ(0, input->status());
  ASSERT_EQ(0, ret);
  EXPECT_EQ(count, builder.stats().built_count());
}

TEST(IVFBufferedBuildTest, ColdInputFitsAcrossRecordSpillBoundary) {
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous)); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto param = IVFIndexParamBuilder()
                         .with_dimension(4)
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_n_list(1)
                         .with_n_iters(1)
                         .build();
  constexpr auto mode = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t count = 65536;
  auto fill = [](uint32_t i, float *row) {
    for (uint32_t j = 0; j < 4; ++j)
      row[j] = static_cast<float>((i * 13 + j * 7) % 1009) * 0.0005f;
  };
  // On 16 KiB pages these cover a spilled label table, the former failure
  // with both tables resident, and enough room for both tables and reads.
  for (size_t room_kib : {3102, 3106, 3112}) {
    SCOPED_TRACE(room_kib);
    const auto path = core::IVFUtility::GenerateRandomPath("ivf-cold-input");
    auto cleanup = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::remove(path, ec);
      EXPECT_FALSE(ec);
    });
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_TRUE(writer);
    ASSERT_EQ(0, writer->open(path, {mode, true}));
    float row[4];
    for (uint32_t i = 0; i < count; ++i) {
      fill(i, row);
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{row}}, i));
    }
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
    {
      const size_t room = room_kib << 10;
      ASSERT_GT(pool.available(), room);
      ailego::MemoryReservation pressure;
      pressure.add(pool.available() - room);
      const auto before = pool.stats().capacity_wait_timeouts;
      ASSERT_EQ(0, writer->train());
      EXPECT_EQ(before, pool.stats().capacity_wait_timeouts);
    }
    ASSERT_EQ(0, writer->close());
    auto reader = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_TRUE(reader);
    ASSERT_EQ(0, reader->open(path, {mode, false}));
    for (auto i : {0u, count / 2, count - 1}) {
      VectorDataBuffer result;
      ASSERT_EQ(0, reader->fetch(i, &result));
      const auto &bytes =
          std::get<DenseVectorBuffer>(result.vector_buffer).data;
      fill(i, row);
      ASSERT_EQ(sizeof(row), bytes.size());
      EXPECT_EQ(0, std::memcmp(row, bytes.data(), sizeof(row)));
    }
    EXPECT_EQ(0, reader->close());
  }
}

TEST(IVFBufferedBuildTest, PqTrainingFitsAcrossRecordSpillBoundary) {
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous = budget.capacity();
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous)); });
  constexpr auto mode = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t count = 65536;
  for (int bits : {4, 8}) {
    SCOPED_TRACE(bits);
    PqQuantizerParam pq(2, bits, false);
    pq.fast_scan = false;
    const auto param = IVFIndexParamBuilder()
                           .with_quantizer_param(pq)
                           .with_dimension(4)
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_n_list(1)
                           .with_n_iters(1)
                           .build();
    // With 16 KiB pages the two middle budgets admitted resident labels
    // but left too little room for the PQ training matrix.
    for (size_t kib : {9267, 9273, 9371, 9861}) {
      SCOPED_TRACE(kib);
      ASSERT_EQ(0, budget.init(kib << 10));
      const auto path = core::IVFUtility::GenerateRandomPath("ivf-pq-budget");
      auto cleanup = ailego::ScopeGuard::Make([&] {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        EXPECT_FALSE(ec);
      });
      auto writer = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_TRUE(writer);
      ASSERT_EQ(0, writer->open(path, {mode, true}));
      for (uint32_t i = 0; i < count; ++i) {
        float row[4];
        for (uint32_t j = 0; j < 4; ++j)
          row[j] = static_cast<float>((i * 13 + j * 7) % 1009) * 0.0005f;
        ASSERT_EQ(0, writer->add(VectorData{DenseVector{row}}, i));
      }
      const auto before = budget.stats().capacity_wait_timeouts;
      ASSERT_EQ(0, writer->train());
      EXPECT_EQ(before, budget.stats().capacity_wait_timeouts);
      // Compare reconstructed rows because PQ is lossy.
      std::vector<std::string> expected;
      for (auto i : {0u, count / 2, count - 1}) {
        VectorDataBuffer out;
        ASSERT_EQ(0, writer->fetch(i, &out));
        const auto &bytes = std::get<DenseVectorBuffer>(out.vector_buffer).data;
        ASSERT_EQ(4 * sizeof(float), bytes.size());
        expected.push_back(bytes);
      }
      ASSERT_EQ(0, writer->close());
      auto reader = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_TRUE(reader);
      ASSERT_EQ(0, reader->open(path, {mode, false}));
      size_t pos = 0;
      for (auto i : {0u, count / 2, count - 1}) {
        VectorDataBuffer out;
        ASSERT_EQ(0, reader->fetch(i, &out));
        EXPECT_EQ(expected[pos++],
                  std::get<DenseVectorBuffer>(out.vector_buffer).data);
      }
      ASSERT_EQ(0, reader->close());
    }
  }
}

void CheckPqBuildBudget(uint32_t count, size_t room, bool retry_dump,
                        uint32_t dim = 4, bool opq = true) {
  SCOPED_TRACE(room);
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous = budget.capacity();
  ASSERT_EQ(0, budget.init(128UL << 20));
  const auto path = core::IVFUtility::GenerateRandomPath("ivf-pq-dump");
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    EXPECT_FALSE(ec);
    EXPECT_EQ(0, budget.init(previous));
  });
  PqQuantizerParam pq(2, 4, opq);
  pq.fast_scan = false;
  pq.opq_iter = pq.opq_pq_iter = 1;
  const auto param = IVFIndexParamBuilder()
                         .with_quantizer_param(pq)
                         .with_dimension(dim)
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kCosine)
                         .with_n_list(1)
                         .with_n_iters(1)
                         .build();
  constexpr auto mode = StorageOptions::StorageType::kBufferPool;
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_TRUE(index);
  // A blocked publication isolates the key decision from label admission.
  if (retry_dump) {
    ASSERT_TRUE(std::filesystem::create_directory(path));
  }
  ASSERT_EQ(0, index->open(path, {mode, true}));
  std::vector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t j = 0; j < dim; ++j)
      row[j] = static_cast<float>((i * 13 + j * 7 + i * j) % 1009) * 0.0005f;
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
  }
  if (retry_dump) {
    ASSERT_EQ(core::IndexError_CreateFile, index->train());
    ASSERT_TRUE(std::filesystem::remove(path));
  }

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  // Evict the input even for wide rows. A warm page can make optional
  // read-ahead fail admission and mask the cold input's workspace needs.
  for (int i = 0; i < 128; ++i) queue.reclaim_for_allocation(pool.capacity());
  {
    const size_t fixed = pool.metadata_used() + pool.external_used() -
                         pool.evictable_cache_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.capacity() - fixed - room);
    const auto before = pool.stats().capacity_wait_timeouts;
    ASSERT_EQ(0, index->train());
    EXPECT_EQ(before, pool.stats().capacity_wait_timeouts);
  }
  VectorDataBuffer expected, actual;
  ASSERT_EQ(0, index->fetch(count - 1, &expected));
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, {mode, false}));
  EXPECT_EQ(count, index->get_doc_count());
  ASSERT_EQ(0, index->fetch(count - 1, &actual));
  EXPECT_EQ(std::get<DenseVectorBuffer>(expected.vector_buffer).data,
            std::get<DenseVectorBuffer>(actual.vector_buffer).data);
  ASSERT_EQ(0, index->close());
}

TEST(IVFBufferedBuildTest,
     PqBuildAccountsForCosineAndOpqBeforeAdmittingLabels) {
  // On 16 KiB pages the first train used to admit both tables one byte
  // above the first budget, leaving the input page short by 80 bytes.
  for (size_t room : {3186556, 3186557, 3186636, 3186637})
    CheckPqBuildBudget(65536, room, /*retry_dump=*/false);
}

TEST(IVFBufferedBuildTest, PqDumpAccountsForCosineAndOpqBeforeAdmittingKeys) {
  // On 16 KiB pages the extra byte used to admit the key table without
  // leaving room for normalization and rotation during the posting pass.
  for (size_t room : {1761492, 1761493})
    CheckPqBuildBudget(108000, room, /*retry_dump=*/true);
}

TEST(IVFBufferedBuildTest, PqDumpFitsBelowFormerWriterCost) {
  // These budgets straddle the former fixed cost of a writable page table.
  for (size_t room : {1540704, 1540705, 1570000})
    CheckPqBuildBudget(64000, room, /*retry_dump=*/true);
}

TEST(IVFBufferedBuildTest, KeyWindowLeavesRoomForTheFirstInputPage) {
  // On 16 KiB pages the short batch fit at 60 KiB, but an early 64 KiB
  // allocation crowded out input reads at 65 and 96 KiB. Allow for the
  // mapped row and source page on systems with larger pages.
  const size_t page = ailego::MemoryLimitPool::page_buffer_size();
  const size_t extra = page > (16UL << 10) ? 2 * (page - (16UL << 10)) : 0;
  for (size_t kib : {60, 65, 96, 100})
    CheckPqBuildBudget(65536, (kib << 10) + extra, /*retry_dump=*/true);
}

TEST(IVFBufferedBuildTest, LabelReadAheadLeavesRoomForColdInput) {
  if (ailego::MemoryLimitPool::page_buffer_size() != 4096) GTEST_SKIP();
  // The normalized row and input row each cost 8 KiB. A 16 KiB label
  // window leaves no room for the first 4 KiB source page.
  CheckPqBuildBudget(core::IVFBuildRecords::kRunSize + 1, 34UL << 10,
                     /*retry_dump=*/true, /*dim=*/2048, /*opq=*/false);
}

TEST(IVFBufferedBuildTest, KeyColumnReusesDirectReadWindow) {
  // The 4 KiB page case used to succeed at 36 KiB, then fail at 37-40 KiB
  // when direct I/O admitted three tiles alongside a duplicate key batch.
  if (ailego::MemoryLimitPool::page_buffer_size() != 4096) GTEST_SKIP();
  for (size_t kib : {33, 36, 37, 40, 41})
    CheckPqBuildBudget(65536, kib << 10, /*retry_dump=*/true);
}

TEST(IVFBufferedBuildTest, FlushWhilePublishedReaderAwaitsRetry) {
  class ReopenProbe : public IVFIndex {
   public:
    using Index::init;
    int set_header_offset(int64_t offset) {
      ailego::Params params;
      params.set(core::BUFFER_READ_STORAGE_HEADER_OFFSET, offset);
      return storage_->init(params);
    }
  };

  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(8UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto file = std::string("ivf-reopen-") + std::to_string(stamp);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(file, ec);
    EXPECT_FALSE(ec);
  });
  auto param = IVFIndexParamBuilder()
                   .with_dimension(8)
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_n_list(2)
                   .with_n_iters(2)
                   .build();
  auto probe = std::make_shared<ReopenProbe>();
  ASSERT_EQ(0, probe->init(*param));
  Index::Pointer index = probe;
  ASSERT_EQ(
      0, index->open(file, {StorageOptions::StorageType::kBufferPool, true}));
  for (uint32_t i = 0; i < 32; ++i) {
    float row[8] = {static_cast<float>(i), 1, 2, 3, 4, 5, 6, 7};
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row}}, i));
  }

  // Fail the reader open after publication, independently of pool size.
  ASSERT_EQ(0, probe->set_header_offset(1LL << 30));
  ASSERT_NE(0, index->train());
  ASSERT_TRUE(std::filesystem::exists(file));
  ASSERT_FALSE(index->is_trained());
  ASSERT_EQ(32u, index->get_doc_count());
  EXPECT_EQ(core::IndexError_NoReady, index->flush());
  ASSERT_EQ(0, probe->set_header_offset(0));
  {
    ailego::MemoryReservation filler;
    filler.add(pool.available());
    EXPECT_EQ(core::IndexError_NoMemory, index->train());
    EXPECT_FALSE(index->is_trained());
    EXPECT_EQ(32u, index->get_doc_count());
  }
  ASSERT_EQ(0, index->train());
  EXPECT_EQ(32u, index->get_doc_count());
  EXPECT_EQ(0, index->flush());
  EXPECT_EQ(0, index->close());

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, reader);
  const StorageOptions options{StorageOptions::StorageType::kBufferPool, false,
                               true};
  {
    ailego::MemoryReservation filler;
    filler.add(pool.available());
    EXPECT_EQ(core::IndexError_NoMemory, reader->open(file, options));
  }
  ASSERT_EQ(0, reader->open(file, options));
  EXPECT_EQ(32u, reader->get_doc_count());
  EXPECT_EQ(0, reader->close());
}

TEST(IVFBufferedBuildTest, RecordStorageUsesOneRunAsTheCutoff) {
  using Records = core::IVFBuildRecords;
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous = budget.capacity();
  ASSERT_EQ(0, budget.init(256UL << 10));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous)); });
  constexpr size_t run = Records::kRunSize;
  for (size_t n : {run - 1, run, run + 1}) {
    Records records;
    ASSERT_EQ(0, records.init(n, "./ivf-run"));
    EXPECT_EQ(n > run, records.spilled());
  }
  Records overwrite;
  ASSERT_EQ(0, overwrite.init(run + 1, {}));
  EXPECT_FALSE(overwrite.spilled());
}

TEST(IVFBufferedBuildTest, SpilledRecordsSupportConcurrentOrdinalReads) {
  using Records = core::IVFBuildRecords;
  constexpr uint32_t count = Records::kRunSize + 3;
  Records records;
  ASSERT_EQ(0, records.init(count, "./ivf-concurrent"));
  ASSERT_TRUE(records.spilled());
  std::vector<Records::Record> rows(count);
  EXPECT_EQ(core::IndexError_ReadData, records.read(0, rows.data(), 1));
  for (uint32_t i = 0; i < count; ++i) rows[count - 1 - i] = {i / 3, i};
  ASSERT_EQ(0, records.write(0, rows.data(), count));
  ASSERT_EQ(0, records.sort());
  std::vector<std::future<bool>> workers;
  for (uint32_t first = 0; first < 4; ++first) {
    workers.push_back(std::async(std::launch::async, [&, first] {
      Records::ReadWindow window;
      for (uint32_t i = first; i < count; i += 4) {
        Records::Record row;
        if (records.read(i, &row, 1, &window) || row.id != i ||
            row.key != i / 3)
          return false;
      }
      return true;
    }));
  }
  for (auto &worker : workers) EXPECT_TRUE(worker.get());
}

TEST(IVFBufferedBuildTest, SpilledWindowsPreserveRawAndSortedTails) {
  using Records = core::IVFBuildRecords;
  using Record = Records::Record;
  constexpr size_t run = Records::kRunSize;
  constexpr size_t count = 3 * run + 17;
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous = budget.capacity();
  ASSERT_EQ(0, budget.init(1UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous)); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ailego::BudgetedMappedBuffer storage((count + 1) * sizeof(Record));
  for (bool force_buffered : {false, true}) {
    SCOPED_TRACE(force_buffered);
    Records records;
    ASSERT_EQ(0, records.init(count, "./ivf-alignment"));
    auto *rows = reinterpret_cast<Record *>(storage.data());
    for (size_t i = 0; i < count; ++i)
      rows[i] = {(count - i - 1) / 7, static_cast<uint32_t>(count - i - 1)};
    {
      // Refusing the optional direct-I/O reservation must leave a usable file.
      ailego::MemoryReservation filler;
      if (force_buffered) filler.add(pool.available());
      ASSERT_EQ(0, records.write(0, rows, run));
    }
    // The second full run has an aligned file offset and length but an
    // unaligned user address. End with two writes sharing a physical block.
    std::copy_backward(rows + run, rows + count, rows + count + 1);
    ASSERT_EQ(0, records.write(run, rows + run + 1, run));
    ASSERT_EQ(0, records.write(2 * run, rows + 2 * run + 1, 31));
    ASSERT_EQ(0, records.write(2 * run + 31, rows + 2 * run + 32, run - 14));
    for (bool sorted : {false, true}) {
      if (sorted) ASSERT_EQ(0, records.sort());
      Records::ReadWindow window;
      // Emulate an ordered traversal across non-aligned centroid boundaries.
      for (size_t i = 0; i < count;) {
        const size_t n = std::min<size_t>(127, count - i);
        ASSERT_EQ(0, records.read(i, rows + 1, n, &window));
        if (force_buffered) EXPECT_EQ(0u, window.buffer.size());
        for (size_t j = 0; j < n; ++j) {
          const size_t id = sorted ? i + j : count - 1 - i - j;
          ASSERT_EQ(id, rows[1 + j].id);
          ASSERT_EQ(id / 7, rows[1 + j].key);
        }
        i += n;
      }
    }
  }
}

TEST(IVFBufferedBuildTest, CloseReleasesContextsWhileQueryWorkerIsIdle) {
  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(8UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.used();

  for (auto type : {QuantizerType::kNone, QuantizerType::kFP16}) {
    SCOPED_TRACE(static_cast<int>(type));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::string("ivf-idle-worker-") + std::to_string(stamp);
    auto cleanup = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::remove(file, ec);
      EXPECT_FALSE(ec);
    });
    auto param = IVFIndexParamBuilder()
                     .with_dimension(8)
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_quantizer_param(QuantizerParam(type))
                     .with_n_list(2)
                     .with_n_iters(2)
                     .build();
    auto index = std::make_shared<CollectPressureIVFIndex>();
    ASSERT_EQ(0, index->init(*param));
    ASSERT_EQ(0, index->open(file, {storage, true}));
    for (uint32_t i = 0; i < 32; ++i) {
      float row[8] = {static_cast<float>(i), 1, 2, 3, 4, 5, 6, 7};
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row}}, i));
    }
    ASSERT_EQ(0, index->train());
    for (bool reopen : {false, true}) {
      SCOPED_TRACE(reopen);
      auto other = std::make_shared<CollectPressureIVFIndex>();
      if (reopen) {
        ASSERT_EQ(0, index->open(file, {storage, false, true}));
        ASSERT_EQ(0, other->init(*param));
        ASSERT_EQ(0, other->open(file, {storage, false, true}));
      }
      auto search = [&] {
        float row[8] = {7, 1, 2, 3, 4, 5, 6, 7};
        auto query = IVFQueryParamBuilder().with_nprobe(2).with_topk(1).build();
        SearchResult result;
        ASSERT_EQ(0,
                  index->search(VectorData{DenseVector{row}}, query, &result));
        ASSERT_EQ(1u, result.doc_list_.size());
        EXPECT_EQ(7u, result.doc_list_[0].key());

        if (reopen) {
          auto first = index->last_entity;
          SearchResult second;
          ASSERT_EQ(
              0, other->search(VectorData{DenseVector{row}}, query, &second));
          ASSERT_FALSE(first.expired());
          ASSERT_EQ(
              0, index->search(VectorData{DenseVector{row}}, query, &result));
          EXPECT_EQ(first.lock(), index->last_entity.lock());
          EXPECT_FALSE(other->last_entity.expired());
        }

        query->fetch_vector = true;
        query->is_linear = !reopen;
        if (reopen) {
          query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 7);
        }
        int64_t id = -1;
        float score = -1;
        ASSERT_EQ(0, index->search_internal_ids(VectorData{DenseVector{row}},
                                                query, &id, &score));
        EXPECT_EQ(7, id);
        EXPECT_FLOAT_EQ(result.doc_list_[0].score(), score);
      };
      if (reopen) {
        std::thread(search).join();
        EXPECT_TRUE(index->last_entity.expired());
        EXPECT_TRUE(other->last_entity.expired());
      }
      std::promise<void> done, release;
      std::thread worker([&] {
        search();
        done.set_value();
        release.get_future().wait();
      });
      auto join = ailego::ScopeGuard::Make([&] {
        release.set_value();
        worker.join();
      });
      // The result is gone, but the worker's thread-local state is still live.
      done.get_future().wait();
      ASSERT_EQ(0, index->close());
      EXPECT_TRUE(index->last_entity.expired());
      if (reopen) {
        EXPECT_FALSE(other->last_entity.expired());
        ASSERT_EQ(0, other->close());
        EXPECT_TRUE(other->last_entity.expired());
      }
      EXPECT_EQ(baseline, pool.used());
    }
  }
}

TEST(IVFBufferedBuildTest, IdleReadersReturnQueryWorkspaceBeforeWorkerExit) {
  using Storage = StorageOptions::StorageType;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  class ObservedReader : public IVFIndex {
   public:
    using Index::init;
    using IVFIndex::open;
    bool expect_centroids{false};
    std::weak_ptr<core::IVFEntity> entity;

    uint64_t read_buffer_bytes() const {
      const auto stats =
          std::dynamic_pointer_cast<core::ChunkReadStorage>(storage_)->stats();
      return stats.cache_bytes + stats.workspace_bytes;
    }

   protected:
    int _prepare_for_search(const VectorData &query,
                            const BaseIndexQueryParam::Pointer &params,
                            core::IndexContext::Pointer &context) override {
      auto &ivf = static_cast<core::IVFSearcherContext &>(*context);
      // Inspect the actual idle slot on reuse. Pool counters alone cannot
      // detect uncharged arrays embedded in a Flat context.
      EXPECT_EQ(nullptr, ivf.centroid_searcher_ctx());
      entity = ivf.entity();
      return IVFIndex::_prepare_for_search(query, params, context);
    }

    int _collect_dense_result(const VectorData &query,
                              const core::IndexQueryMeta &meta,
                              const BaseIndexQueryParam::Pointer &params,
                              SearchResult *result,
                              core::IndexContext::Pointer &context) override {
      auto &ivf = static_cast<core::IVFSearcherContext &>(*context);
      EXPECT_EQ(expect_centroids, !!ivf.centroid_searcher_ctx());
      return IVFIndex::_collect_dense_result(query, meta, params, result,
                                             context);
    }
  };

  // Include a wide brute-force scan, ordinary Flat centroids and packed PQ.
  struct Case {
    uint32_t dim, rows;
    bool packed;
  };
  for (auto [dim, rows, packed] :
       {Case{8192, 4, false}, Case{16, 32, false}, Case{16, 1025, false},
        Case{8, 1025, true}}) {
    SCOPED_TRACE(dim);
    SCOPED_TRACE(rows);
    auto builder = IVFIndexParamBuilder()
                       .with_dimension(dim)
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_n_list(1)
                       .with_n_iters(1);
    if (packed) {
      PqQuantizerParam pq(2, 4, false);
      pq.fast_scan = true;
      builder.with_quantizer_param(pq);
    }
    auto param = builder.build();
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::string("ivf-idle-readers-") + std::to_string(stamp);
    auto cleanup = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::remove(file, ec);
      EXPECT_FALSE(ec);
    });
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->open(file, {Storage::kMMAP, true}));
    std::vector<float> row(dim);
    const VectorData input{DenseVector{row.data()}};
    for (uint32_t i = 0; i < rows; ++i) {
      for (uint32_t d = 0; d < dim; ++d)
        row[d] = static_cast<float>((i * (d + 1)) % 1031) / 1024;
      ASSERT_EQ(0, writer->add(input, i));
    }
    ASSERT_EQ(0, writer->train());
    auto query = IVFQueryParamBuilder().with_nprobe(1).with_topk(1).build();
    SearchResult expected;
    ASSERT_EQ(0, writer->search(input, query, &expected));
    ASSERT_EQ(1u, expected.doc_list_.size());
    ASSERT_EQ(0, writer->close());

    std::vector<std::shared_ptr<ObservedReader>> readers(24);
    for (auto &reader : readers) {
      reader = std::make_shared<ObservedReader>();
      ASSERT_EQ(0, reader->init(*param));
      reader->expect_centroids = rows == 1025;
      ASSERT_EQ(0, reader->open(file, {Storage::kBufferPool, false, true}));
    }
    auto reclaim_cache = [&] {
      auto &queue = ailego::BlockEvictionQueue::get_instance();
      // The background evictor may have dequeued a buffer without releasing
      // its charge yet. Wait for the readers to drain before sampling the pool.
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      uint64_t pending;
      do {
        queue.reclaim_for_allocation(pool.capacity());
        pending = 0;
        for (const auto &reader : readers)
          pending += reader->read_buffer_bytes();
        if (pending == 0) break;
        std::this_thread::yield();
      } while (std::chrono::steady_clock::now() < deadline);
      EXPECT_EQ(0u, pending);
    };
    reclaim_cache();
    constexpr size_t room = 768UL << 10;
    ASSERT_GT(pool.available(), room);
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - room);
    // Park each worker after both passes so all idle contexts coexist,
    // without making the headroom depend on simultaneous active scans.
    std::promise<void> release;
    auto resume = release.get_future().share();
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
      std::promise<void> done;
      auto ready = done.get_future();
      workers.emplace_back([&, done = std::move(done)]() mutable {
        auto park = ailego::ScopeGuard::Make([&] {
          done.set_value();
          resume.wait();
        });
        std::vector<std::weak_ptr<core::IVFEntity>> first;
        for (int pass = 0; pass < 2; ++pass) {
          for (size_t j = 0; j < readers.size(); ++j) {
            const auto &reader = readers[j];
            SearchResult result;
            ASSERT_EQ(0, reader->search(input, query, &result));
            ASSERT_EQ(1u, result.doc_list_.size());
            EXPECT_EQ(expected.doc_list_[0].key(), result.doc_list_[0].key());
            EXPECT_FLOAT_EQ(expected.doc_list_[0].score(),
                            result.doc_list_[0].score());
            if (!pass) {
              first.push_back(reader->entity);
            } else {
              EXPECT_FALSE(first[j].expired());
              EXPECT_EQ(first[j].lock(), reader->entity.lock());
            }
          }
        }
      });
      ready.wait();
    }
    reclaim_cache();
    const auto idle_bytes = pool.external_used();
    release.set_value();
    for (auto &worker : workers) worker.join();
    EXPECT_EQ(idle_bytes, pool.external_used());
    for (auto &reader : readers) {
      EXPECT_TRUE(reader->entity.expired());
      ASSERT_EQ(0, reader->close());
    }
  }
}

TEST(IVFBufferedBuildTest, PointReadsPreserveLargeTopKAfterReclaim) {
  using Storage = StorageOptions::StorageType;
  constexpr uint32_t dim = 1024, rows = 16384;
  constexpr size_t point_count = 32;
  const auto file =
      std::string("ivf-point-budget-") +
      std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count());
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(file, ec);
    EXPECT_FALSE(ec);
  });
  auto params = IVFIndexParamBuilder()
                    .with_dimension(dim)
                    .with_data_type(DataType::DT_FP32)
                    .with_metric_type(MetricType::kL2sq)
                    .with_n_list(1)
                    .with_n_iters(1)
                    .build();
  std::vector<float> row(dim);
  const VectorData input{DenseVector{row.data()}};
  {
    auto writer = IndexFactory::CreateAndInitIndex(*params);
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->open(file, {Storage::kMMAP, true}));
    for (uint32_t id = 0; id < rows; ++id) {
      row[0] = static_cast<float>(id);
      ASSERT_EQ(0, writer->add(input, id));
    }
    ASSERT_EQ(0, writer->train());
    ASSERT_EQ(0, writer->close());
  }
  row[0] = 0;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(4UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  auto reclaim = [&] {
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (int i = 0; i < 64; ++i) queue.reclaim_for_allocation(pool.capacity());
  };
  struct Reader : IVFIndex {
    using Index::init;
    using IVFIndex::open;
    auto stats() const {
      return std::dynamic_pointer_cast<core::ChunkReadStorage>(storage_)
          ->stats();
    }
  };
  std::vector<std::shared_ptr<Reader>> readers;
  for (uint32_t k : {3950u, 3800u}) {
    auto reader = std::make_shared<Reader>();
    ASSERT_EQ(0, reader->init(*params));
    ASSERT_EQ(0, reader->open(file, {Storage::kBufferPool, false, true}));
    readers.push_back(reader);
    SCOPED_TRACE(readers.size());
    // Reader metadata depends on the OS page size. Once it is charged,
    // leave room for both the heap and results plus query scratch.
    // Keep the same query headroom across point reads and large retries.
    reclaim();
    constexpr size_t query_margin = 64UL << 10;
    const size_t headroom = 2 * k * sizeof(core::IndexDocument) + query_margin;
    const size_t available = pool.available();
    ASSERT_GT(available, headroom);
    const size_t fixed = pool.capacity() - available;
    const auto external = pool.external_used();
    ailego::MemoryReservation pressure;
    pressure.add(available - headroom);
    const auto metadata = pool.metadata_used();
    auto check_idle = [&] {
      reclaim();
      EXPECT_EQ(metadata, pool.metadata_used());
      EXPECT_EQ(external + pressure.bytes(), pool.external_used());
      for (const auto &r : readers) {
        EXPECT_EQ(0u, r->stats().cache_bytes);
        EXPECT_EQ(0u, r->stats().workspace_bytes);
      }
    };

    auto large = [&] {
      auto q = IVFQueryParamBuilder().with_topk(k).with_nprobe(1).build();
      SearchResult result;
      ASSERT_EQ(0, readers.front()->search(input, q, &result));
      ASSERT_EQ(k, result.doc_list_.size());
      for (uint32_t i = 0; i < k; ++i) ASSERT_EQ(i, result.doc_list_[i].key());
    };
    ASSERT_NO_FATAL_FAILURE(large());
    check_idle();
    // On large-page systems all 32 points may not fit in cache together.
    // Allow two pages per vector and one for key and offset lookups.
    const size_t batch =
        std::max<size_t>(1, headroom / (3 * pool.page_buffer_size()));
    for (auto &r : readers) {
      const auto initial = r->stats().metadata_bytes;
      // Power-of-two strides used to create a new permanent table for
      // almost every other key. They must also remain cacheable.
      for (size_t begin = 0; begin < point_count; begin += batch) {
        const size_t end = std::min(begin + batch, point_count);
        for (int pass = 0; pass < 2; ++pass) {
          const auto calls = r->stats().io_calls;
          for (size_t i = begin; i < end; ++i) {
            const auto id = i * (rows / point_count);
            auto keys = std::make_shared<std::vector<uint64_t>>(1, id);
            auto point =
                IVFQueryParamBuilder().with_topk(1).with_bf_pks(keys).build();
            SearchResult result;
            ASSERT_EQ(0, r->search(input, point, &result));
            ASSERT_EQ(1u, result.doc_list_.size());
            ASSERT_EQ(id, result.doc_list_[0].key());
          }
          if (pass && readers.size() == 1) {
            EXPECT_EQ(calls, r->stats().io_calls);
          }
          EXPECT_EQ(initial, r->stats().metadata_bytes);
        }
      }
    }
    ASSERT_NO_FATAL_FAILURE(large());
    check_idle();
    // Consecutive vectors also exercise unaligned, cross-page point reads.
    // Each worker visits every reader and exits before the large retry.
    std::vector<std::thread> workers;
    for (size_t t = 0; t < 4; ++t) {
      workers.emplace_back([&] {
        auto keys = std::make_shared<std::vector<uint64_t>>();
        for (uint64_t i = 0; i < 8; ++i) keys->push_back(i);
        for (const auto &r : readers) {
          auto point =
              IVFQueryParamBuilder().with_topk(8).with_bf_pks(keys).build();
          SearchResult result;
          ASSERT_EQ(0, r->search(input, point, &result));
          ASSERT_EQ(keys->size(), result.doc_list_.size());
          for (size_t i = 0; i < keys->size(); ++i)
            EXPECT_EQ(i, result.doc_list_[i].key());
        }
      });
    }
    for (auto &worker : workers) worker.join();
    check_idle();
    // New eviction queue producers can leave process-wide slabs behind.
    // Offset only that loss of payload capacity, never growth in the readers.
    const size_t capacity = pool.capacity();
    ASSERT_GE(capacity, fixed + headroom);
    pressure.retain_at_most(capacity - fixed - headroom);
    ASSERT_NO_FATAL_FAILURE(large());
    check_idle();
  }
}

TEST(IVFBufferedBuildTest, PostingScanReadsKeysAcrossPagesUnderPressure) {
  using Storage = StorageOptions::StorageType;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // One list with more than a page of keys, plus a partial final block.
  const size_t page = pool.page_buffer_size();
  const uint32_t count = page / sizeof(uint64_t) + 321;
  constexpr uint32_t dim = 16;
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto path = std::string("ivf-cross-page-keys-") + std::to_string(stamp);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    EXPECT_FALSE(ec);
  });
  auto param = IVFIndexParamBuilder()
                   .with_dimension(dim)
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_n_list(1)
                   .with_n_iters(1)
                   .build();
  std::vector<float> row(dim);
  auto writer = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, writer);
  ASSERT_EQ(0, writer->open(path, {Storage::kMMAP, true}));
  for (uint32_t i = 0; i < count; ++i) {
    row[0] = static_cast<float>(i);
    ASSERT_EQ(0, writer->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, writer->train());
  ASSERT_EQ(0, writer->close());

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->open(path, {Storage::kBufferPool, false, true}));
  auto params = IVFQueryParamBuilder().with_topk(1).with_nprobe(1).build();
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
  // The posting stream and one key read fit. Pinning both pages while
  // allocating another aligned buffer for the same keys would exhaust it.
  const size_t room = 4 * page + page / 2;
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - room);
  SearchResult result;
  ASSERT_EQ(
      0, reader->search(VectorData{DenseVector{row.data()}}, params, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(count - 1, result.doc_list_.front().key());
  EXPECT_FLOAT_EQ(0.0f, result.doc_list_.front().score());
  ASSERT_EQ(0, reader->close());
}

TEST(IVFBufferedBuildTest, SpillsRecordsLargerThanTheBudget) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(4UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Exercise both merge destinations with a partial final run. Neither
  // table could fit in the pool even if all cached pages were reclaimed.
  using Record = core::IVFBuildRecords::Record;
  for (uint32_t count : {(1U << 18) + 3, (1U << 19) + 3}) {
    ASSERT_GT(count * sizeof(Record), pool.capacity());
    core::IVFBuildRecords records;
    const size_t metadata = pool.metadata_used();
    ASSERT_EQ(0, records.init(count, "./ivf-spill"));
    ASSERT_TRUE(records.spilled());
    EXPECT_EQ(metadata, pool.metadata_used());
    std::vector<Record> rows(count);
    for (uint32_t i = 0; i < count; ++i) rows[count - 1 - i] = {i / 2, i};
    ASSERT_EQ(0, records.write(0, rows.data(), count));
    ASSERT_EQ(0, records.sort());
    EXPECT_EQ(metadata, pool.metadata_used());
    ASSERT_EQ(0, records.read(0, rows.data(), count));
    for (uint32_t i = 0; i < count; ++i) {
      ASSERT_EQ(i / 2, rows[i].key);
      ASSERT_EQ(i, rows[i].id);
    }
  }
}

TEST(IVFBufferedBuildTest, LabelSortPreservesOriginalVectorOrder) {
  using Storage = StorageOptions::StorageType;
  static constexpr uint32_t kDim = 8;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  const size_t metadata =
      ailego::PoolPayloadBudget::storage_metadata_bytes(4096);
  ASSERT_EQ(0, pool.init(4 * metadata + 128 * 1024));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Both tables cross the external sort run boundary with a partial tail.
  for (bool packed : {false, true}) {
    SCOPED_TRACE(packed);
    const uint32_t rows = packed ? 8195 : 4099;
    auto builder =
        IVFIndexParamBuilder()
            .with_dimension(kDim)
            .with_metric_type(packed ? MetricType::kCosine : MetricType::kL2sq)
            .with_data_type(DataType::DT_FP32)
            .with_n_list(8)
            .with_n_iters(2);
    if (packed) {
      // Packed PQ4 retains the original FP32 vectors for refinement.
      PqQuantizerParam pq(2, 4);
      pq.fast_scan = true;
      builder.with_quantizer_param(pq);
    }
    auto param = builder.build();
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path =
        std::string("ivf-external-labels-") + std::to_string(stamp);
    const auto directory = std::filesystem::path(path);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    auto cleanup = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
      EXPECT_FALSE(ec);
    });
    const auto file = ailego::FileHelper::PathToUtf8(directory / "index");
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->open(file, {Storage::kBufferPool, true}));
    auto fill = [](uint32_t i, float *row) {
      row[0] = static_cast<float>(i + 1) / 16384.0f;
      for (uint32_t d = 1; d < kDim; ++d)
        row[d] = static_cast<float>((i * 17 + d * 31) % 1009) / 1024.0f;
    };
    float row[kDim];
    for (uint32_t i = 0; i < rows; ++i) {
      fill(i, row);
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{row}}, 2 * (rows - i)));
    }
    ASSERT_EQ(0, writer->train());
    EXPECT_EQ(rows, writer->get_doc_count());
    ASSERT_EQ(0, writer->close());
    writer.reset();
    for (auto mode : {Storage::kMMAP, Storage::kBufferPool}) {
      auto reader = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, reader);
      ASSERT_EQ(0, reader->open(file, {mode, false, true}));
      if (packed) {
        const auto streamer = std::static_pointer_cast<core::IVFStreamer>(
            reader->index_searcher());
        ASSERT_TRUE(streamer->quantizer());
        EXPECT_EQ(mode == Storage::kBufferPool
                      ? ailego::AllocationBudget::kWorkspace
                      : ailego::AllocationBudget::kHeap,
                  streamer->quantizer()->memory_policy());
      }
      for (uint32_t i = 0; i < rows; ++i) {
        VectorDataBuffer result;
        ASSERT_EQ(0, reader->fetch(2 * (rows - i), &result));
        const auto &bytes =
            std::get<DenseVectorBuffer>(result.vector_buffer).data;
        fill(i, row);
        ASSERT_EQ(sizeof(row), bytes.size());
        ASSERT_EQ(0, std::memcmp(row, bytes.data(), sizeof(row))) << i;
      }
      if (mode == Storage::kBufferPool && !packed) {
        fill(7, row);
        VectorData query{DenseVector{row}};
        auto params = IVFQueryParamBuilder()
                          .with_nprobe(8)
                          .with_topk(1)
                          .with_fetch_vector(true)
                          .build();
        SearchResult retained;
        ASSERT_EQ(0, reader->search(query, params, &retained));
        ASSERT_EQ(1u, retained.doc_list_.size());
        ASSERT_EQ(2 * (rows - 7), retained.doc_list_[0].key());
        ASSERT_NE(nullptr, retained.doc_list_[0].vector());

        // Keep a mapped context live while the buffered reader retries
        // a query after failing to allocate its result heap.
        auto mapped = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, mapped);
        ASSERT_EQ(0, mapped->open(file, {Storage::kMMAP, false, true}));
        SearchResult warmup;
        ASSERT_EQ(0, mapped->search(query, params, &warmup));
        SearchResult retry;
        {
          // Leave enough room for a small query but not a heap of all rows.
          ailego::MemoryReservation filler;
          const auto room =
              pool.capacity() - pool.metadata_used() - pool.external_used();
          const auto limit = rows * sizeof(core::IndexDocument) / 2;
          ASSERT_GT(room, limit);
          filler.add(room - limit);
          const auto large =
              IVFQueryParamBuilder().with_nprobe(8).with_topk(rows).build();
          EXPECT_EQ(core::IndexError_NoMemory,
                    reader->search(query, large, &retry));
          EXPECT_TRUE(retry.doc_list_.empty());
        }
        fill(19, row);
        ASSERT_EQ(0, reader->search(query, params, &retry));
        ASSERT_EQ(1u, retry.doc_list_.size());
        EXPECT_EQ(2 * (rows - 19), retry.doc_list_[0].key());
        ASSERT_EQ(0, mapped->close());
        ASSERT_EQ(0, reader->close());
        reader.reset();
        fill(7, row);
        EXPECT_EQ(
            0, std::memcmp(row, retained.doc_list_[0].vector(), sizeof(row)));
      } else {
        ASSERT_EQ(0, reader->close());
      }
    }
    {
      auto probe = std::make_shared<CollectPressureIVFIndex>();
      ASSERT_EQ(0, probe->init(*param));
      Index::Pointer reader = probe;
      ASSERT_EQ(0, reader->open(file, {Storage::kBufferPool, false, true}));
      fill(7, row);
      VectorData query{DenseVector{row}};
      auto params = IVFQueryParamBuilder()
                        .with_nprobe(8)
                        .with_topk(64)
                        .with_fetch_vector(true)
                        .build();
      SearchResult result;
      probe->drop_vector = true;
      EXPECT_EQ(core::IndexError_ReadData,
                reader->search(query, params, &result));
      EXPECT_TRUE(result.doc_list_.empty());
      EXPECT_TRUE(result.reverted_vector_list_.empty());
      probe->drop_vector = false;
      // Packed PQ stores original rows, so collecting them must succeed
      // without scratch. Decoding other rows still needs pool capacity.
      probe->apply_pressure = true;
      if (!packed) {
        EXPECT_EQ(core::IndexError_NoMemory,
                  reader->search(query, params, &result));
        EXPECT_TRUE(result.doc_list_.empty());
        EXPECT_TRUE(result.reverted_vector_list_.empty());
        probe->apply_pressure = false;
      }
      ASSERT_EQ(0, reader->search(query, params, &result));
      EXPECT_EQ(64u, result.doc_list_.size());
      ASSERT_EQ(64u, result.reverted_vector_list_.size());
      for (size_t i = 0; i < result.doc_list_.size(); ++i) {
        fill(rows - result.doc_list_[i].key() / 2, row);
        const auto &decoded = result.reverted_vector_list_[i];
        ASSERT_EQ(sizeof(row), decoded.size());
        EXPECT_EQ(0, std::memcmp(row, decoded.data(), sizeof(row)));
      }
      ASSERT_EQ(0, reader->close());
    }
    ASSERT_TRUE(std::filesystem::remove(directory / "index"));
    EXPECT_TRUE(std::filesystem::is_empty(directory));
    EXPECT_EQ(0u, pool.used());
  }
}

}  // namespace
}  // namespace zvec::core_interface
