// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstring>
#include <filesystem>
#include <future>
#include <thread>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/ivf/ivf_streamer.h"
#include "utility/utility_params.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core_interface {
namespace {

class CollectPressureIVFIndex : public IVFIndex {
 public:
  using Index::init;
  bool apply_pressure{false};
  bool drop_vector{false};

 protected:
  int _collect_dense_result(const VectorData &query,
                            const core::IndexQueryMeta &meta,
                            const BaseIndexQueryParam::Pointer &params,
                            SearchResult *result,
                            core::IndexContext::Pointer &context) override {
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
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(file, {storage, true}));
    for (uint32_t i = 0; i < 32; ++i) {
      float row[8] = {static_cast<float>(i), 1, 2, 3, 4, 5, 6, 7};
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row}}, i));
    }
    ASSERT_EQ(0, index->train());
    for (bool reopen : {false, true}) {
      SCOPED_TRACE(reopen);
      if (reopen) {
        ASSERT_EQ(0, index->open(file, {storage, false, true}));
      }
      auto search = [&] {
        float row[8] = {7, 1, 2, 3, 4, 5, 6, 7};
        auto query = IVFQueryParamBuilder().with_nprobe(2).with_topk(1).build();
        SearchResult result;
        ASSERT_EQ(0,
                  index->search(VectorData{DenseVector{row}}, query, &result));
        ASSERT_EQ(1u, result.doc_list_.size());
        EXPECT_EQ(7u, result.doc_list_[0].key());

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
      EXPECT_EQ(baseline, pool.used());
    }
  }
}

TEST(IVFBufferedBuildTest, ExternalLabelSortPreservesOriginalVectorOrder) {
  using Storage = StorageOptions::StorageType;
  static constexpr uint32_t kDim = 8;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  const size_t metadata =
      ailego::PoolPayloadBudget::storage_metadata_bytes(4096);
  ASSERT_EQ(0, pool.init(4 * metadata + 128 * 1024));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Cross both one and two merge passes, including an incomplete last run.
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
    if (packed) {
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
      probe->apply_pressure = true;
      EXPECT_EQ(core::IndexError_NoMemory,
                reader->search(query, params, &result));
      EXPECT_TRUE(result.doc_list_.empty());
      EXPECT_TRUE(result.reverted_vector_list_.empty());
      probe->apply_pressure = false;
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
