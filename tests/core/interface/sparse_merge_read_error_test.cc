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

#include <filesystem>
#include <gtest/gtest.h>
#include "algorithm/flat_sparse/flat_sparse_streamer.h"
#include "algorithm/flat_sparse/flat_sparse_utility.h"
#include "algorithm/hnsw_sparse/hnsw_sparse_params.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "mixed_reducer/mixed_streamer_reducer.h"

namespace zvec::core {
namespace {

enum class ReadFailure {
  MissingProvider,
  OpenIterator,
  Count,
  Indices,
  Values
};

class UnreadableSparseProvider : public IndexSparseProvider {
 public:
  explicit UnreadableSparseProvider(
      ReadFailure failure = ReadFailure::OpenIterator)
      : failure_(failure) {}
  size_t count() const override {
    return 1;
  }
  size_t total_sparse_count() const override {
    return 1;
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DT_FP32;
  }
  const std::string &owner_class() const override {
    static const std::string name = "UnreadableSparseProvider";
    return name;
  }
  int get_sparse_vector(uint64_t, uint32_t *, std::string *,
                        std::string *) const override {
    return IndexError_ReadData;
  }
  Iterator::Pointer create_iterator() override {
    return std::make_unique<FailedIterator>(failure_);
  }

 private:
  ReadFailure failure_;
  class FailedIterator : public IndexSparseHolder::Iterator {
   public:
    explicit FailedIterator(ReadFailure failure) : failure_(failure) {
      if (failure_ == ReadFailure::OpenIterator) status_ = IndexError_ReadData;
    }
    uint32_t sparse_count() const override {
      if (failure_ == ReadFailure::Count) {
        status_ = IndexError_NoMemory;
        return 0;
      }
      return 1;
    }
    const uint32_t *sparse_indices() const override {
      if (failure_ == ReadFailure::Indices) status_ = IndexError_NoMemory;
      return &index_;
    }
    const void *sparse_data() const override {
      if (failure_ == ReadFailure::Values) status_ = IndexError_NoMemory;
      return &value_;
    }
    bool is_valid() const override {
      return !ended_ && status_ == 0;
    }
    int status() const override {
      return status_;
    }
    uint64_t key() const override {
      return 0;
    }
    void next() override {
      ended_ = true;
    }

   private:
    ReadFailure failure_;
    mutable int status_{0};
    bool ended_{false};
    uint32_t index_{1};
    float value_{2};
  };
};

class FailingSparseStreamer : public FlatSparseStreamer {
 public:
  explicit FailingSparseStreamer(ReadFailure failure) : failure_(failure) {}
  SparseProvider::Pointer create_sparse_provider() const override {
    ++provider_calls;
    if (failure_ == ReadFailure::MissingProvider) return nullptr;
    return std::make_shared<UnreadableSparseProvider>(failure_);
  }
  mutable size_t provider_calls{0};

 private:
  ReadFailure failure_;
};

TEST(SparseMergeReadErrorTest, BuildersPropagateProviderReadFailure) {
  IndexMeta meta(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  meta.set_metric("InnerProductSparse", 0, ailego::Params());
  auto source = std::make_shared<UnreadableSparseProvider>();
  for (bool fp16 : {false, true}) {
    IndexSparseHolder::Pointer holder = source;
    IndexMeta output = meta;
    if (fp16) {
      auto converter =
          IndexFactory::CreateConverter("HalfFloatSparseConverter");
      ASSERT_EQ(0, converter->init(meta, {}));
      ASSERT_EQ(0, converter->transform(holder));
      holder = converter->sparse_result();
      output = converter->meta();
    }
    auto graph = IndexFactory::CreateBuilder("HnswSparseBuilder");
    ASSERT_EQ(0, graph->init(output, {}));
    EXPECT_EQ(IndexError_ReadData, graph->build(holder));
    auto flat = IndexFactory::CreateBuilder("FlatSparseBuilder");
    ASSERT_EQ(0, flat->init(output, {}));
    ASSERT_EQ(0, flat->build(holder));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    const std::string path = "test_sparse_builder_read_error";
    ASSERT_EQ(0, dumper->create(path));
    EXPECT_EQ(IndexError_ReadData, flat->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    std::filesystem::remove_all(path);
  }
}

TEST(SparseMergeReadErrorTest, BuildersKeepSlotsAndProvidersCountLiveElements) {
  IndexMeta meta(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  meta.set_metric("InnerProductSparse", 0, ailego::Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32);
  uint32_t dims[]{2, 4};
  float vals[]{3, 7};
  for (const std::string type : {"FlatSparse", "HnswSparse"}) {
    SCOPED_TRACE(type);
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    const auto path = "test_sparse_builder_slots_" + type;
    ASSERT_EQ(0, storage->open(path, true));
    auto source = IndexFactory::CreateStreamer(type + "Streamer");
    ailego::Params params;
    params.set(type == "FlatSparse" ? PARAM_FLAT_SPARSE_USE_ID_MAP
                                    : PARAM_HNSW_SPARSE_STREAMER_USE_ID_MAP,
               false);
    ASSERT_EQ(0, source->init(meta, params));
    ASSERT_EQ(0, source->open(storage));
    auto ctx = source->create_context();
    ASSERT_EQ(0, source->add_with_id_impl(2, 1, dims, vals, qmeta, ctx));
    ASSERT_EQ(0, source->reserve_slots(5));
    auto provider = source->create_sparse_provider();
    ASSERT_EQ(1U, provider->total_sparse_count());
    ASSERT_EQ(0, source->add_with_id_impl(1, 2, dims, vals, qmeta, ctx));
    ASSERT_EQ(0, source->add_with_id_impl(5, 1, dims, vals, qmeta, ctx));
    ASSERT_EQ(5U, provider->slot_count());
    EXPECT_EQ(2U, provider->count());
    EXPECT_EQ(3U, provider->total_sparse_count());
    EXPECT_EQ(4U, source->create_sparse_provider()->total_sparse_count());

    IndexSparseHolder::Pointer holder = provider;
    IndexMeta output = meta;
    if (type == "HnswSparse") {
      auto converter =
          IndexFactory::CreateConverter("HalfFloatSparseConverter");
      ASSERT_EQ(0, converter->init(meta, {}));
      ASSERT_EQ(0, converter->transform(holder));
      holder = converter->sparse_result();
      output = converter->meta();
    }
    auto builder = IndexFactory::CreateBuilder(type + "Builder");
    ASSERT_EQ(0, builder->init(output, {}));
    ASSERT_EQ(0, builder->train(holder));
    ASSERT_EQ(0, builder->build(holder));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path + ".dump"));
    ASSERT_EQ(0, builder->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    EXPECT_EQ(2U, builder->stats().dumped_count());
    EXPECT_EQ(5U, builder->slot_count());
    auto stored = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, stored->open(path + ".dump", false));
    auto searcher = IndexFactory::CreateSearcher(type + "Searcher");
    ASSERT_EQ(0, searcher->init({}));
    ASSERT_EQ(0, searcher->load(stored, {}));
    auto rebuilt = searcher->create_sparse_provider();
    auto iter = rebuilt->create_slot_iterator();
    for (uint64_t key :
         std::vector<uint64_t>{UINT64_MAX, 1, 2, UINT64_MAX, UINT64_MAX}) {
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(key, iter->key());
      iter->next();
    }
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(0, iter->status());
    EXPECT_EQ(3U, rebuilt->total_sparse_count());
    ASSERT_EQ(0, searcher->unload());
    ASSERT_EQ(0, stored->close());
    ASSERT_EQ(0, source->close());
    ASSERT_EQ(0, storage->close());
    std::filesystem::remove_all(path);
    std::filesystem::remove_all(path + ".dump");
  }
}

TEST(SparseMergeReadErrorTest, StopsAtFirstFailureAndCreatesEachProviderOnce) {
  const std::string path = "test_sparse_merge_read_error";
  IndexMeta meta(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  meta.set_metric("InnerProductSparse", 0, ailego::Params());
  const IndexQueryMeta qmeta(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  for (const auto failure :
       {ReadFailure::MissingProvider, ReadFailure::OpenIterator,
        ReadFailure::Count, ReadFailure::Indices, ReadFailure::Values}) {
    SCOPED_TRACE(static_cast<int>(failure));
    std::filesystem::remove_all(path);
    auto target = IndexFactory::CreateStreamer("FlatSparseStreamer");
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    ailego::Params target_params;
    target_params.set(PARAM_FLAT_SPARSE_USE_ID_MAP, false);
    ASSERT_EQ(0, target->init(meta, target_params));
    ASSERT_EQ(0, storage->init(ailego::Params()));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, target->open(storage));
    auto first = std::make_shared<FailingSparseStreamer>(failure);
    auto later =
        std::make_shared<FailingSparseStreamer>(ReadFailure::OpenIterator);
    ASSERT_EQ(0, first->init(meta, ailego::Params()));
    ASSERT_EQ(0, later->init(meta, ailego::Params()));
    ailego::ThreadPool pool(2, false);
    MixedStreamerReducer reducer;
    ailego::Params params;
    params.set(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
    ASSERT_EQ(0, reducer.init(params));
    reducer.set_thread_pool(&pool);
    ASSERT_EQ(0, reducer.set_target_streamer_wiht_info(nullptr, target, nullptr,
                                                       nullptr, qmeta));
    ASSERT_EQ(0, reducer.feed_streamer_with_reformer(first, nullptr));
    ASSERT_EQ(0, reducer.feed_streamer_with_reformer(later, nullptr));
    int expected = IndexError_NoMemory;
    if (failure == ReadFailure::MissingProvider) expected = IndexError_Runtime;
    if (failure == ReadFailure::OpenIterator) expected = IndexError_ReadData;
    EXPECT_EQ(expected, reducer.reduce(IndexFilter()));
    EXPECT_EQ(1U, first->provider_calls);
    EXPECT_EQ(0U, later->provider_calls);
    EXPECT_EQ(0U, target->create_sparse_provider()->slot_count());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, storage->close());
    std::filesystem::remove_all(path);
  }
}

}  // namespace
}  // namespace zvec::core
