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
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/ivf/ivf_build_records.h"
#include "interface/indexes/buffered_input.h"
#include "mixed_reducer/merged_provider_index_holder.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace zvec {
namespace {

namespace fs = std::filesystem;

class SharedBuildInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    directory_ = fs::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directory(directory_));
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::error_code error;
      fs::remove_all(directory_, error);
      EXPECT_FALSE(error);
    }
    EXPECT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
  }

  static std::vector<float> make_row(uint32_t dim, uint32_t id,
                                     float base = 0.0F) {
    std::vector<float> row(dim);
    for (uint32_t d = 0; d < dim; ++d) {
      row[d] = base + static_cast<float>((id % 128u) + 1u) * 0.5F +
               static_cast<float>(id / 128u) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  }

  static std::string as_bytes(const std::vector<float> &row) {
    return std::string(reinterpret_cast<const char *>(row.data()),
                       row.size() * sizeof(float));
  }

  static std::string read_file_bytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  }

  static core_interface::Index::Pointer build_flat_source(
      const fs::path &path, uint32_t dim, uint32_t count, float base,
      core_interface::StorageOptions::StorageType storage_type,
      bool sparse_keys = false, bool keep_open_writable = false,
      const core_interface::QuantizerParam::Pointer &quantizer = nullptr) {
    using namespace core_interface;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(dim)
                          .with_use_id_map(sparse_keys)
                          .with_quantizer_param(quantizer)
                          .build();
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    const std::string utf8 = ailego::FileHelper::PathToUtf8(path);
    EXPECT_EQ(0, src->open(utf8, {storage_type, true}));
    if (sparse_keys) {
      const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32, dim);
      auto streamer = src->index_searcher();
      auto ctx = streamer->create_context();
      for (uint32_t i = 0; i < count; ++i) {
        const auto row = make_row(dim, i, base);
        EXPECT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2u,
                                        row.data(), qmeta, ctx));
      }
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        const auto row = make_row(dim, i, base);
        EXPECT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, i));
      }
    }
    EXPECT_EQ(0, src->flush());
    if (!keep_open_writable) {
      EXPECT_EQ(0, src->close());
      EXPECT_EQ(0, src->open(utf8, {storage_type, false, true}));
    }
    return src;
  }

  static void verify_reopened(
      const core_interface::BaseIndexParam &param, const fs::path &path,
      core_interface::StorageOptions::StorageType storage_type, uint32_t dim,
      uint32_t expected_count, float base) {
    using namespace core_interface;
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                           {storage_type, false, true}));
    ASSERT_EQ(expected_count, idx->get_doc_count());
    for (uint32_t id : {0u, expected_count / 2u, expected_count - 1u}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(id, &fetched)) << "doc_id=" << id;
      EXPECT_EQ(as_bytes(make_row(dim, id, base)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, idx->close());
  }

  static void reserve_all_except(ailego::MemoryReservation *filler,
                                 size_t remaining_bytes) {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + remaining_bytes);
    ASSERT_NO_THROW(
        filler->add(pool.capacity() - pool.used() - remaining_bytes));
  }

  fs::path directory_;
  size_t previous_capacity_{0};
};

TEST_F(SharedBuildInputTest, BufferedInputOrdersSparseKeysAndKeepsLatestValue) {
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "input");
  auto input = std::make_shared<core_interface::BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, 2), prefix);
  const std::array<float, 2> first{1.0F, 2.0F};
  const std::array<float, 2> original{4.0F, 5.0F};
  const std::array<float, 2> updated{8.0F, 9.0F};
  ASSERT_EQ(0, input->add(500003, original.data()));
  ASSERT_EQ(0, input->add(2, first.data()));
  ASSERT_EQ(0, input->add(500003, updated.data()));
  EXPECT_EQ(2u, input->count());

  auto unprepared = input->create_iterator();
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  unprepared.reset();

  ASSERT_EQ(0, input->prepare());
  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  ASSERT_EQ(0, input->fetch(500003, &fetched));
  EXPECT_EQ(0, std::memcmp(updated.data(), fetched.data(), sizeof(updated)));

  auto reader = input->create_iterator();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(2u, reader->key());
  EXPECT_EQ(0, std::memcmp(first.data(), reader->data(), sizeof(first)));
  reader->next();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(500003u, reader->key());
  EXPECT_EQ(0, std::memcmp(updated.data(), reader->data(), sizeof(updated)));
  reader->next();
  EXPECT_FALSE(reader->is_valid());
  EXPECT_EQ(0, reader->status());
  reader.reset();

  input->clear();
  EXPECT_EQ(0u, input->count());
  EXPECT_TRUE(fs::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, IvfInt8BuildsFromBufferedFp16Input) {
  using namespace core_interface;
  const std::array<ailego::Float16, 4> first{0.25F, 1.5F, -0.75F, 3.0F};
  const std::array<ailego::Float16, 4> second{8.0F, 4.5F, 6.75F, 12.0F};
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP16)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(first.size())
                   .with_n_list(1)
                   .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(directory_ / "fp16.ivf");
  ASSERT_EQ(
      0, index->open(path, {StorageOptions::StorageType::kBufferPool, true}));
  const VectorData query{DenseVector{first.data()}};
  ASSERT_EQ(0, index->add(query, 0));
  ASSERT_EQ(0, index->add(VectorData{DenseVector{second.data()}}, 1));
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(0, &fetched));
  const auto &bytes = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  ASSERT_EQ(sizeof(first), bytes.size());
  EXPECT_EQ(0, std::memcmp(first.data(), bytes.data(), bytes.size()));

  ASSERT_EQ(0, index->train());
  SearchResult hits;
  auto search_param = IVFQueryParamBuilder()
                          .with_nprobe(1)
                          .with_topk(1)
                          .with_fetch_vector(true)
                          .build();
  ASSERT_EQ(0, index->search(query, search_param, &hits));
  ASSERT_EQ(1u, hits.doc_list_.size());
  EXPECT_EQ(0u, hits.doc_list_[0].key());
  ASSERT_EQ(1u, hits.reverted_vector_list_.size());
  EXPECT_EQ(sizeof(first), hits.reverted_vector_list_[0].size());
  EXPECT_EQ(0, index->close());
}

TEST_F(SharedBuildInputTest, FailedMergePreservesDirectInputAndRetriesCleanly) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 32;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();
  auto source =
      build_flat_source(directory_ / "retry_src.flat", kDim, kCount, 10.0F, bp);
  const fs::path dst = directory_ / "blocked_target.ivf";
  ASSERT_TRUE(fs::create_directory(dst));
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  const auto direct = make_row(kDim, 100u, 5.0F);
  ASSERT_EQ(0, target->add(VectorData{DenseVector{direct.data()}}, 100u));
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  EXPECT_FALSE(target->is_trained());
  EXPECT_EQ(1u, target->get_doc_count());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, target->fetch(100u, &fetched));
  EXPECT_EQ(as_bytes(direct),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

  ASSERT_TRUE(fs::remove(dst));
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*ivf_param, dst, bp, kDim, kCount, 10.0F);
}

TEST_F(SharedBuildInputTest, IvfMergeFitsSmallBudgetAcrossSortRunBoundary) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t dim = 4;
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(dim)
                   .with_n_list(1)
                   .with_n_iters(1)
                   .build();
  auto query = IVFQueryParamBuilder().with_nprobe(1).with_topk(1).build();
  for (auto mode : {bp, mmap}) {
    for (uint32_t rows : {4095u, 4096u, 4097u}) {
      const auto name = std::to_string(rows) + (mode == bp ? "-bp" : "-mmap");
      SCOPED_TRACE(name);
      const auto dst = directory_ / (name + ".ivf");
      for (bool overwrite : {false, true}) {
        SCOPED_TRACE(overwrite);
        const float base = overwrite ? 50.f : 10.f;
        auto src = build_flat_source(
            directory_ / (name + (overwrite ? "-new.flat" : ".flat")), dim,
            rows, base, mode);
        auto target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(
            0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
        {
          // New targets spill at 4097 rows. Overwrites stay resident.
          ailego::MemoryReservation filler;
          reserve_all_except(&filler, 768UL << 10);
          ASSERT_EQ(0, target->merge({src}, {}));
        }
        ASSERT_EQ(0, src->close());
        const auto row = make_row(dim, 0, base);
        SearchResult result;
        ASSERT_EQ(0, target->search(VectorData{DenseVector{row.data()}}, query,
                                    &result));
        ASSERT_EQ(1u, result.doc_list_.size());
        EXPECT_EQ(0u, result.doc_list_.front().key());
        EXPECT_FLOAT_EQ(0.f, result.doc_list_.front().score());
        ASSERT_EQ(0, target->close());
        verify_reopened(*param, dst, bp, dim, rows, base);
      }
    }
  }
}

TEST_F(SharedBuildInputTest, IvfSnapshotExcludesSpilledLabelAndKeyTables) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t hole = 5;
  // A retained hole rules out ordinal reads. Decoding FP16 also rules out
  // borrowing stable input pointers, so the merge must copy the input.
  auto check = [&](uint32_t dim, uint32_t count,
                   std::initializer_list<size_t> budgets) {
    const auto name = std::to_string(count);
    SCOPED_TRACE(name);
    auto source = build_flat_source(
        directory_ / (name + ".flat"), dim, hole, 1.f, mmap, false, true,
        std::make_shared<QuantizerParam>(QuantizerType::kFP16));
    for (uint32_t id = hole + 1; id < count; ++id) {
      const auto row = make_row(dim, id, 1.f);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->flush());
    auto param = IVFIndexParamBuilder()
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_dimension(dim)
                     .with_n_list(1)
                     .with_n_iters(1)
                     .build();
    for (size_t kib : budgets) {
      SCOPED_TRACE(kib);
      const auto dst = ailego::FileHelper::PathToUtf8(
          directory_ / (name + "-" + std::to_string(kib) + ".ivf"));
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_TRUE(target);
      ASSERT_EQ(0, target->open(dst, {bp, true}));
      {
        ailego::MemoryReservation filler;
        reserve_all_except(&filler, kib << 10);
        ASSERT_EQ(0, target->merge({source}, {}));
      }
      ASSERT_EQ(0, target->close());
      ASSERT_EQ(0, target->open(dst, {bp, false, true}));
      ASSERT_EQ(count, target->get_doc_count());
      for (uint32_t id : {hole - 1, hole, hole + 1, count - 1}) {
        VectorDataBuffer actual;
        ASSERT_EQ(0, target->fetch(id, &actual));
        auto expected =
            id == hole ? std::vector<float>(dim, 0.f) : make_row(dim, id, 1.f);
        EXPECT_EQ(as_bytes(expected),
                  std::get<DenseVectorBuffer>(actual.vector_buffer).data);
      }
      ASSERT_EQ(0, target->close());
    }
    ASSERT_EQ(0, source->close());
  };
  check(2, 32768, {1024, 1472, 1536, 1600});
  // Forcing the previous pool writer regressed 64171 rows. Keeping the
  // larger snapshot resident crowded out publication at 1664 and 1668 KiB.
  check(4, 64171, {1536, 1544});
  check(4, 69632, {1664, 1668});
}

TEST_F(SharedBuildInputTest, IvfMergeFitsBothSidesOfFormerWriterBoundary) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t dim = 4;
  // The old per-table decision failed at 109500 rows and passed at 109600.
  constexpr size_t room = 3328UL << 10;
  constexpr uint32_t near_limit =
      (room - (40UL << 10)) / (2 * sizeof(core::IVFBuildRecords::Record));
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(dim)
                   .with_n_list(1)
                   .with_n_iters(1)
                   .build();
  for (auto mode : {bp, mmap}) {
    for (uint32_t rows : {near_limit, 109500u, 109600u}) {
      const auto name = std::to_string(rows) + (mode == bp ? "-bp" : "-mmap");
      SCOPED_TRACE(name);
      const auto dst = directory_ / (name + ".ivf");
      auto src = build_flat_source(directory_ / (name + ".flat"), dim, rows,
                                   10.f, mode);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0,
                target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
      {
        // Keep cached source pages from inflating the effective budget.
        auto &pool = ailego::MemoryLimitPool::get_instance();
        auto &queue = ailego::BlockEvictionQueue::get_instance();
        for (int i = 0; i < 16; ++i)
          queue.reclaim_for_allocation(pool.capacity());
        ailego::MemoryReservation filler;
        reserve_all_except(&filler, room);
        ASSERT_EQ(0, target->merge({src}, {}));
      }
      ASSERT_EQ(0, src->close());
      ASSERT_EQ(0, target->close());
      verify_reopened(*param, dst, bp, dim, rows, 10.f);
    }
  }
}

TEST_F(SharedBuildInputTest, IvfMergeUsesTargetBudgetAndCanRetry) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t dim = 256, count = 512;
  // A dense, consecutive MMAP source has no sparse key table. The BP
  // destination must still budget its own 512 KiB coarse training matrix.
  auto source =
      build_flat_source(directory_ / "coarse.flat", dim, count, 10.f, mmap);
  for (bool pq : {false, true}) {
    SCOPED_TRACE(pq);
    auto options = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(dim)
                       .with_n_list(3)
                       .with_n_iters(2);
    if (pq) options.with_quantizer_param(PqQuantizerParam(4, 4));
    auto param = options.build();
    const auto path = directory_ / (pq ? "coarse_pq.ivf" : "coarse.ivf");
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0,
              target->open(ailego::FileHelper::PathToUtf8(path), {bp, true}));
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, 128UL << 10);
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());
      EXPECT_FALSE(fs::exists(path));
    }
    ASSERT_EQ(0, target->merge({source}, {}));
    ASSERT_EQ(count, target->get_doc_count());
    // Fetch returns reconstructed values for PQ. Compare those bytes
    // across reopen, and also compare raw postings with the source.
    auto snapshot = [&](const Index::Pointer &index) {
      std::vector<std::string> rows;
      for (uint32_t id : {0U, count / 2, count - 1}) {
        VectorDataBuffer data;
        EXPECT_EQ(0, index->fetch(id, &data));
        rows.push_back(std::get<DenseVectorBuffer>(data.vector_buffer).data);
        EXPECT_EQ(dim * sizeof(float), rows.back().size());
        if (!pq) EXPECT_EQ(as_bytes(make_row(dim, id, 10.f)), rows.back());
      }
      return rows;
    };
    auto before = snapshot(target);
    ASSERT_EQ(0, target->close());
    auto reopened = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(path),
                                {bp, false, true}));
    EXPECT_EQ(count, reopened->get_doc_count());
    EXPECT_EQ(before, snapshot(reopened));
    ASSERT_EQ(0, reopened->close());
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       ExistingTargetOverwritePreservesInodeAndRespectsBufferPoolBudget) {
  using namespace core_interface;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr uint32_t kDim = 64;
  static constexpr uint32_t kOldCount = 16;
  static constexpr uint32_t kNewCount = 512;
  static constexpr size_t kTightBudget = 64UL << 10;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .build();
  const fs::path dst = directory_ / "existing_target.ivf";
  auto init_src = build_flat_source(directory_ / "init_src.flat", kDim,
                                    kOldCount, 1.0F, mmap);
  {
    auto seed = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(dst), {mmap, true}));
    ASSERT_EQ(0, seed->merge({init_src}, {}));
    ASSERT_EQ(0, seed->close());
  }
  ASSERT_EQ(0, init_src->close());
  const std::string original_bytes = read_file_bytes(dst);
  ASSERT_FALSE(original_bytes.empty());
#if !defined(_WIN32)
  struct stat st_before {};
  ASSERT_EQ(0, ::stat(ailego::FileHelper::PathToUtf8(dst).c_str(), &st_before));
#endif

  // Over-budget BufferPool merge overwrite fails without corrupting target.
  auto merge_src = build_flat_source(directory_ / "merge_src.flat", kDim,
                                     kNewCount, 50.0F, mmap);
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kTightBudget);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({merge_src}, {}));
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(original_bytes, read_file_bytes(dst));

  // Successful overwrite updates contents in-place (preserving inode on POSIX).
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    ASSERT_EQ(0, target->merge({merge_src}, {}));
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, merge_src->close());
#if !defined(_WIN32)
  struct stat st_after {};
  ASSERT_EQ(0, ::stat(ailego::FileHelper::PathToUtf8(dst).c_str(), &st_after));
  EXPECT_EQ(st_before.st_ino, st_after.st_ino);
#endif
  verify_reopened(*ivf_param, dst, bp, kDim, kNewCount, 50.0F);
}

TEST_F(SharedBuildInputTest, OverwriteDumpBudgetFailureKeepsFileAndRetries) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kDim = 4;
  constexpr uint32_t kRows = 32768;
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(kDim)
                   .with_n_list(1)
                   .build();
  const auto dst = directory_ / "overwrite-retry.ivf";
  const auto path = ailego::FileHelper::PathToUtf8(dst);
  {
    auto src = build_flat_source(directory_ / "old.flat", kDim, 16, 1.F, mmap);
    auto seed = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, seed->open(path, {mmap, true}));
    ASSERT_EQ(0, seed->merge({src}, {}));
    ASSERT_EQ(0, seed->close());
    ASSERT_EQ(0, src->close());
  }
  const auto original = read_file_bytes(dst);
  ASSERT_FALSE(original.empty());
#if !defined(_WIN32)
  struct stat before {};
  ASSERT_EQ(0, ::stat(path.c_str(), &before));
#endif

  auto src = build_flat_source(directory_ / "new.flat", kDim, kRows, 50.F, mmap);
  auto target = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, target->open(path, {bp, true}));
  {
    // Fit the snapshot, borrowed key/pointer tables and labels. Leave less
    // than the additional 512 KiB needed for the dump's key records.
    using Row = std::pair<uint64_t, ailego::NumericalVector<float>>;
    constexpr size_t kBuiltRow =
        sizeof(Row) + kDim * sizeof(float) + sizeof(uint64_t) + sizeof(void *) +
        sizeof(core::IVFBuildRecords::Record);
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kRows * kBuiltRow + (256UL << 10));
    ASSERT_EQ(core::IndexError_NoMemory, target->merge({src}, {}));
    EXPECT_EQ(original, read_file_bytes(dst));
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_EQ(original, read_file_bytes(dst));
  }
  verify_reopened(*param, dst, mmap, kDim, 16, 1.F);
  // A retry without supplying the source again must publish the built rows.
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(kRows, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, src->close());
#if !defined(_WIN32)
  struct stat after {};
  ASSERT_EQ(0, ::stat(path.c_str(), &after));
  EXPECT_EQ(before.st_ino, after.st_ino);
#endif
  verify_reopened(*param, dst, bp, kDim, kRows, 50.F);
}

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest,
       DiskAnnMergeDumpFallsBackToSequentialIteratorUnderLowBudget) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 2048;
  static constexpr size_t kRemaining = 8UL << 10;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  auto source = build_flat_source(directory_ / "da_seq_src.flat", kDim, kCount,
                                  1.0F, StorageOptions::StorageType::kMMAP,
                                  /*sparse_keys=*/true);
  auto da_param = DiskAnnIndexParamBuilder()
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_dimension(kDim)
                      .with_max_degree(8)
                      .with_list_size(16)
                      .with_pq_chunk_num(4)
                      .build();

  const fs::path dst = directory_ / "da_seq_dst.diskann";
  ASSERT_TRUE(fs::create_directory(dst));
  auto target = IndexFactory::CreateAndInitIndex(*da_param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  ASSERT_TRUE(fs::remove(dst));

  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kRemaining);
    ASSERT_EQ(0, target->train());
  }
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*da_param, dst, StorageOptions::StorageType::kMMAP, kDim,
                  kCount, 1.0F);
}
#endif

TEST_F(SharedBuildInputTest, IvfMergeFitsSmallBudgetForInt8AndInt4Flat) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 16, count = 32;
  auto query = IVFQueryParamBuilder().with_nprobe(2).with_topk(1).build();
  for (auto type : {QuantizerType::kInt8, QuantizerType::kInt4}) {
    const auto name = std::to_string(static_cast<int>(type));
    SCOPED_TRACE(name);
    auto quantizer = std::make_shared<QuantizerParam>(type, false);
    auto param = IVFIndexParamBuilder()
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_dimension(dim)
                     .with_n_list(2)
                     .with_n_iters(2)
                     .with_quantizer_param(quantizer)
                     .build();
    const auto dst =
        ailego::FileHelper::PathToUtf8(directory_ / (name + ".ivf"));
    for (bool overwrite : {false, true}) {
      SCOPED_TRACE(overwrite);
      const float base = overwrite ? 5.f : 1.f;
      auto source = build_flat_source(
          directory_ / (name + (overwrite ? "-new.flat" : ".flat")), dim, count,
          base, mmap, false, true, quantizer);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst, {bp, true}));
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        auto &queue = ailego::BlockEvictionQueue::get_instance();
        for (int i = 0; i < 16; ++i)
          queue.reclaim_for_allocation(pool.capacity());
        ailego::MemoryReservation filler;
        reserve_all_except(&filler, 768UL << 10);
        ASSERT_EQ(0, target->merge({source}, {}));
      }
      ASSERT_EQ(0, source->close());
      ASSERT_EQ(0, target->close());
      auto reader = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, reader);
      ASSERT_EQ(0, reader->open(dst, {bp, false, true}));
      ASSERT_EQ(count, reader->get_doc_count());
      for (uint32_t id : {0u, count / 2, count - 1}) {
        const auto row = make_row(dim, id, base);
        SearchResult result;
        ASSERT_EQ(0, reader->search(VectorData{DenseVector{row.data()}}, query,
                                    &result));
        ASSERT_EQ(1u, result.doc_list_.size());
        EXPECT_EQ(id, result.doc_list_.front().key());
      }
      ASSERT_EQ(0, reader->close());
    }
  }
}

TEST_F(SharedBuildInputTest, IvfMergePreservesFlatRowsWithSwappedKeys) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 16;
  auto source = build_flat_source(
      directory_ / "swapped.flat", dim, 0, 0.f, bp, false, true,
      std::make_shared<QuantizerParam>(QuantizerType::kFP16));
  auto streamer = source->index_searcher();
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta meta(IndexMeta::DT_FP16, dim);
  // add_impl appends in physical order even with the ID map disabled.
  for (uint32_t i = 0; i < 2; ++i) {
    const auto row = make_row(dim, i);
    std::array<uint16_t, dim> encoded;
    ailego::FloatHelper::ToFP16(row.data(), dim, encoded.data());
    ASSERT_EQ(0, streamer->add_impl(1 - i, encoded.data(), meta, context));
  }

  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(dim)
                   .with_n_list(1)
                   .with_n_iters(1)
                   .build();
  const auto dst = directory_ / "swapped.ivf";
  auto target = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  ASSERT_EQ(0, target->merge({source}, {}));
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*param, dst, bp, dim, 2, 0.f);
}

TEST_F(SharedBuildInputTest, FlatOrdinalReadsRequireLookupForKeptRowsOnly) {
  using namespace core_interface;
  constexpr uint32_t dim = 16;
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dim);
  for (bool mapped : {false, true}) {
    SCOPED_TRACE(mapped);
    auto source = build_flat_source(
        directory_ / (mapped ? "mapped.flat" : "positional.flat"), dim, 0, 0.f,
        StorageOptions::StorageType::kMMAP, mapped, true);
    core::MergedProviderIndexHolder::Source input;
    input.owner = source->index_searcher();
    input.provider_meta = meta;
    auto context = input.owner->create_context();
    ASSERT_NE(nullptr, context);
    for (uint32_t i = 0; i < 3; ++i) {
      const auto row = make_row(dim, i);
      ASSERT_EQ(0, input.owner->add_impl(i < 2 ? 1 - i : i, row.data(), meta,
                                         context));
    }
    for (bool filtered : {false, true}) {
      SCOPED_TRACE(filtered);
      core::IndexFilter filter;
      if (filtered) filter.set([](uint64_t key) { return key < 2; });
      core::MergedProviderIndexHolder holder(meta, {input});
      ASSERT_EQ(0, holder.init(filter));
      core::OrdinalAccessHolder::Reader::Pointer reader;
      if (!mapped && !filtered) {
        EXPECT_EQ(core::IndexError_NotImplemented,
                  holder.create_ordinal_reader(&reader));
        EXPECT_EQ(0, holder.status());
        continue;
      }
      ASSERT_EQ(0, holder.create_ordinal_reader(&reader));
      uint64_t key = 42;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(0, &key, &data));
      EXPECT_EQ(0u, key);
      ASSERT_NE(nullptr, data);
      EXPECT_EQ(0, std::memcmp(data, make_row(dim, filtered ? 2 : 0).data(),
                               dim * sizeof(float)));
    }
    ASSERT_EQ(0, source->close());
  }
}

TEST_F(SharedBuildInputTest, IvfMergePreservesDecodedFlatHoles) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 16, count = 32, first_hole = 5;
  for (auto type :
       {QuantizerType::kInt8, QuantizerType::kInt4, QuantizerType::kFP16}) {
    auto quantizer = std::make_shared<QuantizerParam>(type, false);
    auto param = IVFIndexParamBuilder()
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_dimension(dim)
                     .with_n_list(2)
                     .with_n_iters(2)
                     .with_quantizer_param(quantizer)
                     .build();
    for (uint32_t holes : {1u, 2u}) {
      const auto name =
          std::to_string(static_cast<int>(type)) + "-" + std::to_string(holes);
      SCOPED_TRACE(name);
      // Segment skips null vectors but keeps using the original document IDs.
      auto source =
          build_flat_source(directory_ / (name + ".flat"), dim, first_hole, 1.f,
                            bp, false, true, quantizer);
      for (uint32_t id = first_hole + holes; id < count; ++id) {
        const auto row = make_row(dim, id, 1.f);
        ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, source->flush());
      for (size_t room : {768UL << 10, 24UL << 20}) {
        SCOPED_TRACE(room);
        const auto dst = ailego::FileHelper::PathToUtf8(
            directory_ / (name + "-" + std::to_string(room) + ".ivf"));
        auto target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(dst, {bp, true}));
        {
          ailego::MemoryReservation filler;
          reserve_all_except(&filler, room);
          ASSERT_EQ(0, target->merge({source}, {}));
        }
        ASSERT_EQ(0, target->close());
        ASSERT_EQ(0, target->open(dst, {bp, false, true}));
        ASSERT_EQ(count, target->get_doc_count());
        for (uint32_t id = 0; id < count; ++id) {
          SCOPED_TRACE(id);
          VectorDataBuffer actual;
          ASSERT_EQ(0, target->fetch(id, &actual));
          const auto &bytes =
              std::get<DenseVectorBuffer>(actual.vector_buffer).data;
          ASSERT_EQ(dim * sizeof(float), bytes.size());
          std::array<float, dim> values;
          std::memcpy(values.data(), bytes.data(), bytes.size());
          const auto expected = id >= first_hole && id < first_hole + holes
                                    ? std::vector<float>(dim, 0.f)
                                    : make_row(dim, id, 1.f);
          // Allow for requantization. Adjacent rows differ by 0.5.
          for (uint32_t d = 0; d < dim; ++d)
            EXPECT_NEAR(expected[d], values[d], 0.01f);
        }
        ASSERT_EQ(0, target->close());
      }
      ASSERT_EQ(0, source->close());
    }
  }
}

TEST_F(SharedBuildInputTest, IvfMergeBorrowsOpenFlatForTransformedMetrics) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  for (auto metric : {MetricType::kCosine, MetricType::kInnerProduct}) {
    for (auto type : {QuantizerType::kNone, QuantizerType::kFP16,
                      QuantizerType::kInt8, QuantizerType::kInt4}) {
      const auto name = std::to_string(static_cast<int>(metric)) + "-" +
                        std::to_string(static_cast<int>(type));
      SCOPED_TRACE(name);
      auto source = build_flat_source(directory_ / (name + ".flat"), 16, 32,
                                      1.f, mmap, false, true,
                                      std::make_shared<QuantizerParam>(type));
      auto param = IVFIndexParamBuilder()
                       .with_dimension(16)
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(metric)
                       .with_n_list(2)
                       .build();
      const auto dst = directory_ / (name + ".ivf");
      ASSERT_TRUE(fs::create_directory(dst));
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_EQ(0,
                target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
      ASSERT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
      ASSERT_TRUE(fs::remove(dst));
      ASSERT_EQ(0, source->close());
      EXPECT_EQ(core::IndexError_NoReady, target->train());
      EXPECT_EQ(0, target->close());
    }
  }
}

TEST_F(SharedBuildInputTest, IvfKeyWindowLeavesRoomForLaterDecodedSource) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 32, count = 4096;
  PqQuantizerParam pq(2, 4, true);
  pq.fast_scan = false;
  pq.opq_iter = pq.opq_pq_iter = 1;
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(dim)
                   .with_n_list(1)
                   .with_n_iters(1)
                   .with_quantizer_param(pq)
                   .build();
  auto first =
      build_flat_source(directory_ / "first.flat", dim, count, 10.f, mmap);
  auto check = [&](StorageOptions::StorageType type,
                   const std::vector<size_t> &rooms) {
    SCOPED_TRACE(static_cast<int>(type));
    auto second = build_flat_source(
        directory_ / (type == bp ? "buffer.flat" : "half.flat"), dim, 1, 100.f,
        type, false, false,
        std::make_shared<QuantizerParam>(QuantizerType::kFP16));
    auto &pool = ailego::MemoryLimitPool::get_instance();
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (size_t room : rooms) {
      SCOPED_TRACE(room);
      const auto dst = directory_ / (std::to_string(room) + ".ivf");
      ASSERT_TRUE(fs::create_directory(dst));
      const auto path = ailego::FileHelper::PathToUtf8(dst);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_TRUE(target);
      ASSERT_EQ(0, target->open(path, {bp, true}));
      // In posting order 4,096 FP32 rows precede the first decoded
      // row. Retry publication with room around the optional write window.
      ASSERT_EQ(core::IndexError_CreateFile,
                target->merge({first, second}, {}));
      ASSERT_TRUE(fs::remove(dst));
      {
        for (int i = 0; i < 16; ++i)
          queue.reclaim_for_allocation(pool.capacity());
        ailego::MemoryReservation filler;
        reserve_all_except(&filler, room);
        const auto before = pool.stats().capacity_wait_timeouts;
        ASSERT_EQ(0, target->train());
        EXPECT_EQ(before, pool.stats().capacity_wait_timeouts);
      }
      ASSERT_EQ(count + 1, target->get_doc_count());
      VectorDataBuffer expected, actual;
      ASSERT_EQ(0, target->fetch(count, &expected));
      ASSERT_EQ(0, target->close());
      ASSERT_EQ(0, target->open(path, {bp, false, true}));
      ASSERT_EQ(count + 1, target->get_doc_count());
      ASSERT_EQ(0, target->fetch(count, &actual));
      EXPECT_EQ(std::get<DenseVectorBuffer>(expected.vector_buffer).data,
                std::get<DenseVectorBuffer>(actual.vector_buffer).data);
      ASSERT_EQ(0, target->close());
    }
    ASSERT_EQ(0, second->close());
  };
  check(mmap, {66272, 66273, 66530, 66531});
  // The first lookup in the second provider needs a cold page even though
  // every posting block that preceded it was read from mapped memory.
  check(bp, {68000, 80000, 83000});
  ASSERT_EQ(0, first->close());
}

TEST_F(SharedBuildInputTest, IvfMergeRetriesWithUnchangedSources) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 16, count = 32;
  for (auto metric :
       {MetricType::kL2sq, MetricType::kInnerProduct, MetricType::kCosine}) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto prefix = std::to_string(static_cast<int>(metric));
    const bool mixed = metric == MetricType::kL2sq;
    auto writable = build_flat_source(
        directory_ / (prefix + ".flat"), dim, count, 1.f, mixed ? mmap : bp,
        /*sparse_keys=*/false, /*keep_open_writable=*/true);
    std::vector<Index::Pointer> sources{writable};
    if (mixed) {
      sources.push_back(build_flat_source(
          directory_ / "half.flat", dim, 1, 50.f, mmap, false, false,
          std::make_shared<QuantizerParam>(QuantizerType::kFP16)));
    }

    auto ivf = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(metric)
                   .with_dimension(dim)
                   .with_n_list(2)
                   .build();
    auto target = IndexFactory::CreateAndInitIndex(*ivf);
    const auto dst = directory_ / (prefix + ".ivf");
    ASSERT_TRUE(fs::create_directory(dst));
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    ASSERT_EQ(core::IndexError_CreateFile, target->merge(sources, {}));
    ASSERT_EQ(core::IndexError_CreateFile, target->train());
    ASSERT_TRUE(fs::remove(dst));
    ASSERT_EQ(0, target->train());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(0, &fetched));
    const auto &bytes = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    const auto expected = make_row(dim, 0, 1.f);
    ASSERT_EQ(dim * sizeof(float), bytes.size());
    for (size_t d = 0; d < dim; ++d) {
      float value;
      std::memcpy(&value, bytes.data() + d * sizeof(float), sizeof(float));
      EXPECT_NEAR(expected[d], value, 1e-5f);
    }
    if (mixed) {
      ASSERT_EQ(0, target->fetch(count, &fetched));
      EXPECT_EQ(as_bytes(make_row(dim, 0, 50.f)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, target->close());
    for (auto &source : sources) ASSERT_EQ(0, source->close());
  }
}

TEST_F(SharedBuildInputTest, IvfMergeRejectsAppendedDecodedSourceInMixedInput) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 16, count = 32;
  auto first = build_flat_source(directory_ / "first.flat", dim, 1, 50.f, bp);
  auto source = build_flat_source(
      directory_ / "writable.flat", dim, count, 1.f, bp, false, true,
      std::make_shared<QuantizerParam>(QuantizerType::kFP16));
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(dim)
                   .with_n_list(2)
                   .build();
  auto target = IndexFactory::CreateAndInitIndex(*param);
  const auto dst = directory_ / "retry.ivf";
  ASSERT_TRUE(fs::create_directory(dst));
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  ASSERT_EQ(core::IndexError_CreateFile, target->merge({first, source}, {}));
  ASSERT_TRUE(fs::remove(dst));
  const auto extra = make_row(dim, count, 1.f);
  ASSERT_EQ(0, source->add(VectorData{DenseVector{extra.data()}}, count));
  ASSERT_EQ(0, source->flush());
  EXPECT_EQ(core::IndexError_Mismatch, target->train());
  EXPECT_FALSE(target->is_trained());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, first->close());
}

TEST_F(SharedBuildInputTest, DeferredMergeDumpRejectsClosedAndMutatedSource) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 48;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();

  for (bool mutate_count : {false, true}) {
    const fs::path src_path =
        directory_ / ("sess_src_" + std::to_string(mutate_count) + ".flat");
    const fs::path dst_path =
        directory_ / ("sess_dst_" + std::to_string(mutate_count) + ".ivf");
    auto source = build_flat_source(src_path, kDim, kCount, 1.0F, mmap,
                                    /*sparse_keys=*/false,
                                    /*keep_open_writable=*/true);
    ASSERT_TRUE(fs::create_directory(dst_path));
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(
        0, target->open(ailego::FileHelper::PathToUtf8(dst_path), {bp, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    ASSERT_TRUE(fs::remove(dst_path));

    if (!mutate_count) {
      ASSERT_EQ(0, source->close());
      EXPECT_EQ(core::IndexError_NoReady, target->train());
    } else {
      const auto extra = make_row(kDim, kCount, 1.0F);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{extra.data()}}, kCount));
      ASSERT_EQ(0, source->flush());
      EXPECT_EQ(core::IndexError_Mismatch, target->train());
      ASSERT_EQ(0, source->close());
    }
    EXPECT_FALSE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapBuildAndNonConsecutiveMergeSucceedUnderLowPoolBudget) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 8;
  static constexpr size_t kLowPoolRemaining = 6UL << 10;
  static constexpr uint32_t kDirectCount = 512;
  static constexpr uint32_t kMergeCount = 4096;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();
  auto ivf_ip_param = IVFIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_dimension(kDim)
                          .with_n_list(4)
                          .with_n_iters(2)
                          .build();

  // 1. Plain MMAP IVF direct build (512 vectors) succeeds with 6 KiB pool left.
  const fs::path direct_dst = directory_ / "low_pool_mmap_direct.ivf";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(direct_dst),
                              {mmap, true}));
    for (uint32_t id = 0; id < kDirectCount; ++id) {
      const auto row = make_row(kDim, id, 10.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, target->train());
    ASSERT_EQ(0, target->close());
  }
  verify_reopened(*ivf_param, direct_dst, mmap, kDim, kDirectCount, 10.0F);

  // 2. Plain MMAP IVF merge (4096 non-consecutive keys) succeeds with 6 KiB.
  auto source = build_flat_source(directory_ / "low_pool_nonconsec.flat", kDim,
                                  kMergeCount, 200.0F, mmap,
                                  /*sparse_keys=*/true);
  const fs::path merge_dst = directory_ / "low_pool_mmap_merge.ivf";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(merge_dst),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({source}, {}));
    ASSERT_EQ(0, target->close());
  }
  verify_reopened(*ivf_param, merge_dst, mmap, kDim, kMergeCount, 200.0F);

  // 3. Contrast: BufferPool IVF merge still rejects over-budget ordinal key
  //    table (16 KiB > 6 KiB) and borrowed pointer/key tables (64 KiB > 6 KiB).
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    for (const auto &p : {ivf_param, ivf_ip_param}) {
      const fs::path bp_dst =
          directory_ /
          ("low_pool_bp_" + std::to_string(static_cast<int>(p->metric_type)) +
           ".ivf");
      auto target = IndexFactory::CreateAndInitIndex(*p);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(bp_dst), {bp, true}));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(fs::exists(bp_dst));
      ASSERT_EQ(0, target->close());
    }
  }
  ASSERT_EQ(0, source->close());
}

}  // namespace
}  // namespace zvec
