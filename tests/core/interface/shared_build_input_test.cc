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
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "interface/indexes/buffered_input.h"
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
      bool gaps = false, bool keep_open_writable = false) {
    using namespace core_interface;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(dim)
                          .build();
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    const std::string utf8 = ailego::FileHelper::PathToUtf8(path);
    EXPECT_EQ(0, src->open(utf8, {storage_type, true}));
    for (uint32_t i = 0; i < count; ++i) {
      const auto row = make_row(dim, i, base);
      EXPECT_EQ(
          0, src->add(VectorData{DenseVector{row.data()}}, gaps ? i * 2 : i));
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
      uint32_t expected_count, float base, uint32_t stride = 1) {
    using namespace core_interface;
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                           {storage_type, false, true}));
    ASSERT_EQ((expected_count - 1) * stride + 1, idx->get_slot_count());
    ASSERT_EQ(expected_count, idx->get_vector_count());
    for (uint32_t id : {0u, expected_count / 2u, expected_count - 1u}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(id * stride, &fetched))
          << "doc_id=" << id * stride;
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
  ASSERT_EQ(0, input->add(500009, nullptr));
  EXPECT_EQ(core::IndexError_InvalidArgument, input->add(500003, nullptr));
  EXPECT_EQ(2u, input->count());
  EXPECT_EQ(500010u, input->slot_count());

  auto unprepared = input->create_iterator();
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  unprepared.reset();

  ASSERT_EQ(0, input->prepare());
  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(500009, &fetched));
  EXPECT_EQ(core::IndexError_OutOfRange, input->fetch(500010, &fetched));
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
  EXPECT_EQ(0u, input->slot_count());
  EXPECT_TRUE(fs::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, BufferedIvfMergePreservesRetainedNullRows) {
  using namespace core_interface;
  constexpr uint32_t kDim = 8;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDim)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(1)
                       .build();
  auto leading = IndexFactory::CreateAndInitIndex(*flat_param);
  auto mixed = IndexFactory::CreateAndInitIndex(*flat_param);
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, leading->open((directory_ / "leading").string(), {mmap, true}));
  ASSERT_EQ(0, mixed->open((directory_ / "mixed").string(), {mmap, true}));
  const auto path = (directory_ / "merged").string();
  ASSERT_EQ(0, target->open(path, {bp, true}));
  ASSERT_EQ(0, target->add({NullVector{}}, 1));
  ASSERT_EQ(0, leading->add({NullVector{}}, 2));
  for (const uint32_t id : {1, 3, 5}) {
    const auto vector = make_row(kDim, id);
    ASSERT_EQ(0, mixed->add({DenseVector{vector.data()}}, id));
  }
  ASSERT_EQ(0, mixed->add({NullVector{}}, 6));

  std::vector<uint64_t> seen;
  IndexFilter filter;
  filter.set([&](uint64_t row) {
    seen.push_back(row);
    return row == 1 || row == 6;
  });
  ASSERT_EQ(0, target->merge({leading, mixed}, filter));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}), seen);
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, target->open(path, {bp, false, true}));
  EXPECT_EQ(10u, target->get_slot_count());
  EXPECT_EQ(2u, target->get_vector_count());
  for (const uint32_t id : {5, 8}) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(id, &fetched));
    EXPECT_EQ(as_bytes(make_row(kDim, id == 5 ? 1 : 5)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  }
  VectorDataBuffer fetched;
  EXPECT_EQ(core::IndexError_NoExist, target->fetch(9, &fetched));
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, leading->close());
  ASSERT_EQ(0, mixed->close());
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
  EXPECT_EQ(101u, target->get_slot_count());
  EXPECT_EQ(1u, target->get_vector_count());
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
                                  /*gaps=*/true);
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
  ASSERT_EQ(kCount * 2 - 1, target->get_slot_count());
  ASSERT_EQ(kCount, target->get_vector_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*da_param, dst, StorageOptions::StorageType::kMMAP, kDim,
                  kCount, 1.0F, 2);
}
#endif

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
                                    /*gaps=*/false,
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
                                  /*gaps=*/true);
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
  verify_reopened(*ivf_param, merge_dst, mmap, kDim, kMergeCount, 200.0F, 2);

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
