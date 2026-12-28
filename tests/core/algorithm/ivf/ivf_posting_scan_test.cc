// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/framework/index_framework.h>
#include "utility/chunk_read_storage.h"
#include "ivf_builder.h"
#include "ivf_searcher.h"
#include "ivf_streamer.h"

namespace zvec::core {
namespace {

TEST(IVFPostingScan, PlainRowTailsPreserveFilteredAndUnfilteredResults) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(32UL << 20));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  auto close_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(0)); });
  for (uint32_t dimension : {17U, 33U}) {
    for (uint32_t count : {1U, 33U, 65U}) {
      for (uint32_t centers : {1U, 9U}) {
        if (centers > count) continue;
        SCOPED_TRACE(dimension);
        SCOPED_TRACE(count);
        SCOPED_TRACE(centers);
        static constexpr uint64_t key_base = uint64_t{1} << 40;
        const std::string path = "ivf_posting_scan_tail.index";
        auto remove =
            ailego::ScopeGuard::Make([&] { ailego::File::RemovePath(path); });
        IndexMeta meta;
        meta.set_meta(IndexMeta::DT_FP32, dimension);
        meta.set_major_order(IndexMeta::MO_ROW);
        meta.set_metric("SquaredEuclidean", 0, ailego::Params());
        auto holder =
            std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(
                dimension);
        for (uint32_t i = 0; i < count; ++i) {
          ailego::NumericalVector<float> vector(dimension);
          std::fill(vector.begin(), vector.end(), i / 8.0f);
          holder->emplace(key_base + i, vector);
        }
        ailego::Params build_params;
        build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT,
                         std::to_string(centers));
        build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
        IVFBuilder builder;
        ASSERT_EQ(0, builder.init(meta, build_params));
        ASSERT_EQ(0, builder.train(IndexThreads::Pointer(), holder));
        ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder));
        auto dumper = IndexFactory::CreateDumper("FileDumper");
        ASSERT_NE(nullptr, dumper);
        ASSERT_EQ(0, dumper->create(path));
        ASSERT_EQ(0, builder.dump(dumper));
        ASSERT_EQ(0, dumper->close());
        ailego::Params search_params;
        search_params.set(PARAM_IVF_SEARCHER_NPROBE, centers);
        search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
        search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
        const float value = (count - 1) / 8.0f + 0.03125f;
        const std::vector<float> query(dimension, value);
        const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
        // With no optional cache, retaining a read slot per result would
        // exhaust the four execution slots long before the last hit.
        const bool fetch_all = count == 65 && centers == 1;
        const size_t topk = fetch_all ? count : 3;
        const auto check = [&](auto *searcher) {
          if (fetch_all) {
            auto provider = searcher->create_provider();
            ASSERT_NE(nullptr, provider);
            IndexStorage::MemoryBlock owned;
            ASSERT_EQ(0, provider->get_vector(key_base + 7, owned));
            const auto *view =
                static_cast<const float *>(provider->get_vector(key_base + 9));
            ASSERT_NE(nullptr, view);
            EXPECT_FLOAT_EQ(9 / 8.0f, view[0]);
            provider.reset();
            ASSERT_NE(nullptr, owned.data());
            EXPECT_FLOAT_EQ(7 / 8.0f,
                            static_cast<const float *>(owned.data())[0]);
          }
          auto context = searcher->create_context();
          ASSERT_NE(nullptr, context);
          context->set_topk(topk);
          context->set_fetch_vector(fetch_all);
          for (bool filtered : {false, true}) {
            SCOPED_TRACE(filtered);
            if (filtered) {
              context->set_filter([](uint64_t id) { return id % 2 == 0; });
            } else {
              context->reset_filter();
            }
            std::vector<std::pair<float, uint64_t>> expected;
            for (uint32_t i = 0; i < count; ++i) {
              if (filtered && i % 2 == 0) continue;
              const float delta = value - i / 8.0f;
              expected.emplace_back(delta * delta * dimension, i);
            }
            std::sort(expected.begin(), expected.end());
            expected.resize(std::min(topk, expected.size()));
            const auto check_results = [&](size_t q) {
              const auto &result = context->result(q);
              ASSERT_EQ(expected.size(), result.size());
              for (size_t i = 0; i < result.size(); ++i) {
                EXPECT_EQ(key_base + expected[i].second, result[i].key());
                if (fetch_all) {
                  const auto *values =
                      static_cast<const float *>(result[i].vector());
                  ASSERT_NE(nullptr, values);
                  for (size_t j = 0; j < dimension; ++j)
                    EXPECT_FLOAT_EQ(expected[i].second / 8.0f, values[j]);
                }
                EXPECT_NEAR(expected[i].first, result[i].score(),
                            1e-3f * std::max(1.0f, expected[i].first));
              }
            };
            ASSERT_EQ(0,
                      searcher->search_impl(query.data(), query_meta, context));
            check_results(0);
            if (!filtered) {
              std::vector<float> pair(2 * dimension, value);
              ASSERT_EQ(0, searcher->search_impl(pair.data(), query_meta, 2,
                                                 context));
              check_results(0);
              check_results(1);
            }
          }
          if (fetch_all) {
            // Skip two complete blocks and score only the final row.
            context->set_filter([](uint64_t id) { return id < key_base + 64; });
            ASSERT_EQ(0,
                      searcher->search_impl(query.data(), query_meta, context));
            ASSERT_EQ(1u, context->result().size());
            EXPECT_EQ(key_base + 64, context->result()[0].key());
            EXPECT_FLOAT_EQ(0.03125f * 0.03125f * dimension,
                            context->result()[0].score());
          }
        };
        for (const char *storage_name :
             {"FileReadStorage", "MMapFileReadStorage", "ChunkReadStorage"}) {
          SCOPED_TRACE(storage_name);
          auto storage = IndexFactory::CreateStorage(storage_name);
          ASSERT_NE(nullptr, storage);
          ailego::Params storage_params;
          storage_params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
          // Also stream a list shorter than its first physical block.
          if (fetch_all || count == 1) {
            storage_params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
            storage_params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{4});
            storage_params.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
          }
          ASSERT_EQ(0, storage->init(storage_params));
          ASSERT_EQ(0, storage->open(path, false));
          IVFSearcher searcher;
          ASSERT_EQ(0, searcher.init(search_params));
          ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
          check(&searcher);
          ASSERT_EQ(0, searcher.unload());
          if (auto chunks =
                  std::dynamic_pointer_cast<ChunkReadStorage>(storage)) {
            const auto metadata = chunks->stats().metadata_bytes;
            for (int i = 0; i < 3; ++i) {
              ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
              check(&searcher);
              ASSERT_EQ(0, searcher.unload());
              EXPECT_EQ(metadata, chunks->stats().metadata_bytes);
            }
          }
          IVFStreamer streamer;
          ASSERT_EQ(0, streamer.init(meta, search_params));
          ASSERT_EQ(0, streamer.open(storage));
          check(&streamer);
          ASSERT_EQ(0, streamer.close());
        }
      }
    }
  }
}

}  // namespace
}  // namespace zvec::core
