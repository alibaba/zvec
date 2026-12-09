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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "interface/indexes/buffered_input.h"
#include "mixed_reducer/merged_provider_index_holder.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#else
#include <malloc.h>
#endif

namespace {
thread_local int g_fail_new_countdown = -1;
thread_local int g_fail_new_remaining = 0;
thread_local int g_fail_nothrow_countdown = -1;

inline bool ShouldFailNew() noexcept {
  if (g_fail_new_countdown < 0) return false;
  if (g_fail_new_countdown > 0) {
    --g_fail_new_countdown;
    return false;
  }
  if (--g_fail_new_remaining <= 0) {
    g_fail_new_countdown = -1;
    g_fail_new_remaining = 0;
  }
  return true;
}

inline bool ShouldFailNothrowNew() noexcept {
  if (g_fail_nothrow_countdown < 0) return false;
  if (g_fail_nothrow_countdown > 0) {
    --g_fail_nothrow_countdown;
    return false;
  }
  g_fail_nothrow_countdown = -1;
  return true;
}

class ScopedNothrowNewFailure {
 public:
  explicit ScopedNothrowNewFailure(int skip_allocations)
      : previous_(g_fail_nothrow_countdown) {
    g_fail_nothrow_countdown = skip_allocations;
  }
  ~ScopedNothrowNewFailure() {
    g_fail_nothrow_countdown = previous_;
  }
  bool triggered() const {
    return g_fail_nothrow_countdown < 0;
  }

 private:
  int previous_;
};

class ScopedNewFailure {
 public:
  explicit ScopedNewFailure(int skip_allocations, int fail_count = 1)
      : previous_countdown_(g_fail_new_countdown),
        previous_remaining_(g_fail_new_remaining),
        initial_fail_count_(fail_count) {
    g_fail_new_countdown = skip_allocations;
    g_fail_new_remaining = fail_count;
  }
  ~ScopedNewFailure() {
    g_fail_new_countdown = previous_countdown_;
    g_fail_new_remaining = previous_remaining_;
  }
  bool triggered() const {
    return g_fail_new_countdown < 0 ||
           (g_fail_new_countdown == 0 &&
            g_fail_new_remaining < initial_fail_count_);
  }

 private:
  int previous_countdown_;
  int previous_remaining_;
  int initial_fail_count_;
};
}  // namespace

void *operator new(std::size_t size) {
  if (ShouldFailNew()) {
    throw std::bad_alloc();
  }
  void *ptr = std::malloc(size ? size : 1);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  if (ShouldFailNothrowNew() || ShouldFailNew()) {
    return nullptr;
  }
  return std::malloc(size ? size : 1);
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

void *operator new(std::size_t size, std::align_val_t align_val) {
  if (ShouldFailNew()) {
    throw std::bad_alloc();
  }
  const std::size_t align =
      std::max(static_cast<std::size_t>(align_val), sizeof(void *));
#if defined(_WIN32)
  void *ptr = _aligned_malloc(size ? size : 1, align);
  if (!ptr) throw std::bad_alloc();
  return ptr;
#else
  void *ptr = nullptr;
  if (::posix_memalign(&ptr, align, size ? size : 1) != 0 || !ptr) {
    throw std::bad_alloc();
  }
  return ptr;
#endif
}

void operator delete(void *ptr, std::align_val_t) noexcept {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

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
      bool sparse_keys = false, bool keep_open_writable = false) {
    using namespace core_interface;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(dim)
                          .with_use_id_map(sparse_keys)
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

TEST_F(SharedBuildInputTest,
       FlatBuilderDumpAndMergeReportNoMemoryOnConsecutiveAllocFailures) {
  namespace fs = std::filesystem;
  constexpr size_t kDim = 4;
  constexpr uint32_t kCount = 4;
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32, kDim);
  core::IndexMeta streamer_meta(core::IndexMeta::DataType::DT_FP32, kDim);
  streamer_meta.set_metric("SquaredEuclidean", 0, ailego::Params());

  auto make_vec = [](uint32_t id) {
    std::array<float, kDim> v{};
    for (size_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>(id * 10 + d + 1);
    }
    return v;
  };

  const fs::path src_path = directory_ / "flat_iter_oom_src.idx";
  {
    auto stg = core::IndexFactory::CreateStorage("BufferStorage");
    auto str = core::IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, stg);
    ASSERT_NE(nullptr, str);
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(ailego::FileHelper::PathToUtf8(src_path), true));
    ASSERT_EQ(0, str->init(streamer_meta, {}));
    ASSERT_EQ(0, str->open(stg));
    auto ctx = str->create_context();
    ASSERT_NE(nullptr, ctx);
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto v = make_vec(i);
      ASSERT_EQ(0, str->add_impl(100u + i, v.data(), qmeta, ctx));
    }
    ASSERT_EQ(0, str->flush(0));
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }

  auto read_stg = core::IndexFactory::CreateStorage("BufferReadStorage");
  auto streamer = core::IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, read_stg);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, read_stg->init({}));
  ASSERT_EQ(0, read_stg->open(ailego::FileHelper::PathToUtf8(src_path), false));
  ASSERT_EQ(0, streamer->init(streamer_meta, {}));
  ASSERT_EQ(0, streamer->open(read_stg));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);

  // 1) Public FlatBuilder::dump() (row & column major) must return NoMemory on
  // both single and consecutive double allocation failures during iterator
  // creation (including segment->clone()), never falling back to Runtime, and
  // succeed cleanly on retry once the fault is cleared.
  for (const auto major_order :
       {core::IndexMeta::MO_ROW, core::IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order == core::IndexMeta::MO_COLUMN ? "column_major"
                                                           : "row_major");
    core::IndexMeta builder_meta(core::IndexMeta::DataType::DT_FP32, kDim);
    builder_meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    builder_meta.set_major_order(major_order);
    auto builder = core::IndexFactory::CreateBuilder("FlatBuilder");
    ASSERT_NE(nullptr, builder);
    ASSERT_EQ(0, builder->init(builder_meta, {}));
    ASSERT_EQ(0, builder->build(nullptr, provider));

    for (int fail_count : {1, 2}) {
      SCOPED_TRACE(fail_count == 1 ? "single_alloc_fail" : "double_alloc_fail");
      int no_memory_hits = 0;
      // Sweep every early allocation site during FlatBuilder::dump() (covering
      // iterator entity allocation, segment cloning, iterator construction, and
      // transpose/read buffers). An optional read-ahead window allocation may
      // fall back cleanly and return 0 on a single failure, but no allocation
      // failure may ever be misclassified as IndexError_Runtime.
      for (int skip = 0; skip < 16; ++skip) {
        auto oom_dumper = core::IndexFactory::CreateDumper("FileDumper");
        ASSERT_NE(nullptr, oom_dumper);
        const fs::path fail_path =
            directory_ /
            ("flat_builder_oom_" + std::to_string(major_order) + "_" +
             std::to_string(fail_count) + "_" + std::to_string(skip) + ".idx");
        ASSERT_EQ(
            0, oom_dumper->create(ailego::FileHelper::PathToUtf8(fail_path)));
        int ret = 0;
        bool triggered = false;
        {
          ScopedNewFailure inject(skip, fail_count);
          ret = builder->dump(oom_dumper);
          triggered = inject.triggered();
        }
        if (!triggered) {
          ASSERT_EQ(0, ret);
          ASSERT_EQ(0, oom_dumper->close());
          break;
        }
        if (ret == 0) {
          ASSERT_EQ(0, oom_dumper->close());
          continue;
        }
        ++no_memory_hits;
        EXPECT_EQ(core::IndexError_NoMemory, ret)
            << "skip=" << skip << " fail_count=" << fail_count;
      }
      EXPECT_GE(no_memory_hits, 4);
    }

    const fs::path ok_path =
        directory_ /
        ("flat_builder_ok_" + std::to_string(major_order) + ".idx");
    auto ok_dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, ok_dumper);
    ASSERT_EQ(0, ok_dumper->create(ailego::FileHelper::PathToUtf8(ok_path)));
    ASSERT_EQ(0, builder->dump(ok_dumper));
    ASSERT_EQ(0, ok_dumper->close());

    auto check_stg = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    auto searcher = core::IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, check_stg->init({}));
    ASSERT_EQ(0,
              check_stg->open(ailego::FileHelper::PathToUtf8(ok_path), false));
    ASSERT_EQ(0, searcher->init({}));
    ASSERT_EQ(0, searcher->load(check_stg, nullptr));
    for (uint32_t i = 0; i < kCount; ++i) {
      core::IndexStorage::MemoryBlock blk;
      ASSERT_EQ(0, searcher->get_vector(100u + i, blk));
      const auto expected = make_vec(i);
      EXPECT_EQ(0, std::memcmp(expected.data(), blk.data(), sizeof(expected)));
    }
    ASSERT_EQ(0, searcher->unload());
    ASSERT_EQ(0, check_stg->close());
  }

  // 2) MergedProviderIndexHolder wrapping a raw FlatStreamer (without
  // session_active) must also report IndexError_NoMemory without poisoning
  // holder status on consecutive allocation failures, and retry cleanly.
  {
    core::MergedProviderIndexHolder::Source src;
    src.owner = streamer;
    src.provider_meta = qmeta;
    auto merged = std::make_shared<core::MergedProviderIndexHolder>(
        qmeta, std::vector<core::MergedProviderIndexHolder::Source>{src});
    ASSERT_EQ(0, merged->init(core::IndexFilter{}));
    ASSERT_EQ(0, merged->status());

    int merged_hits = 0;
    for (int skip = 0; skip < 12; ++skip) {
      core::IndexHolder::Iterator::Pointer iter;
      int ret = 0;
      bool triggered = false;
      {
        ScopedNewFailure inject(skip, 2);
        ret = core::CreateHolderIterator(merged.get(), &iter);
        triggered = inject.triggered();
      }
      if (!triggered) {
        ASSERT_EQ(0, ret);
        ASSERT_NE(nullptr, iter);
        break;
      }
      ++merged_hits;
      EXPECT_EQ(core::IndexError_NoMemory, ret) << "skip=" << skip;
      EXPECT_EQ(0, merged->status()) << "skip=" << skip;
    }
    EXPECT_GT(merged_hits, 0);

    core::IndexHolder::Iterator::Pointer ok_iter;
    ASSERT_EQ(0, core::CreateHolderIterator(merged.get(), &ok_iter));
    ASSERT_NE(nullptr, ok_iter);
    uint32_t seen = 0;
    for (; ok_iter->is_valid(); ok_iter->next()) {
      ASSERT_EQ(0, ok_iter->status());
      ASSERT_NE(nullptr, ok_iter->data());
      ++seen;
    }
    ASSERT_EQ(0, ok_iter->status());
    EXPECT_EQ(kCount, seen);
  }

  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, read_stg->close());
}

TEST_F(SharedBuildInputTest,
       MergeTrainingPreservesLegacyReadDataAndExplicitNoMemory) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDim = 16;
  constexpr uint32_t kCount = 96;
  const auto mmap = StorageOptions::StorageType::kMMAP;
  const auto bp = StorageOptions::StorageType::kBufferPool;

  auto make_row = [](uint32_t id) {
    std::array<float, kDim> row{};
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = static_cast<float>((id * 13 + d * 7) % 89) * 0.1F +
               static_cast<float>(id) * 0.01F;
    }
    return row;
  };

  const auto hnsw_src_param = HNSWIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDim)
                                  .with_m(8)
                                  .with_ef_construction(16)
                                  .build();
  const auto flat_src_param = FlatIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDim)
                                  .build();
  const auto hnsw_pq_param = HNSWIndexParamBuilder()
                                 .with_data_type(DataType::DT_FP32)
                                 .with_metric_type(MetricType::kL2sq)
                                 .with_dimension(kDim)
                                 .with_m(8)
                                 .with_ef_construction(16)
                                 .with_quantizer_param(PqQuantizerParam(4, 4))
                                 .build();

  // 1) Legacy provider (HnswIndexProvider) returning nullptr from
  // create_iterator() during merge training must still return ReadData
  // (not Runtime), leaving the target untrained and retryable.
  {
    const fs::path src_path = directory_ / "merge_train_hnsw_src.idx";
    auto hnsw_src = IndexFactory::CreateAndInitIndex(*hnsw_src_param);
    ASSERT_NE(nullptr, hnsw_src);
    ASSERT_EQ(0, hnsw_src->open(ailego::FileHelper::PathToUtf8(src_path),
                                {mmap, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i);
      ASSERT_EQ(0, hnsw_src->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, hnsw_src->flush());

    const fs::path dst_path = directory_ / "merge_train_hnsw_pq_dst.idx";
    auto target = IndexFactory::CreateAndInitIndex(*hnsw_pq_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));

    // Sweep nothrow allocations until HnswIndexProvider::create_iterator()
    // returns nullptr; it must be reported as ReadData, never Runtime.
    bool saw_read_data = false;
    for (int skip = 0; skip < 8; ++skip) {
      int ret = 0;
      bool triggered = false;
      {
        ScopedNothrowNewFailure inject(skip);
        ret = target->merge({hnsw_src}, {});
        triggered = inject.triggered();
      }
      ASSERT_TRUE(triggered) << "skip=" << skip;
      EXPECT_FALSE(target->is_trained()) << "skip=" << skip;
      EXPECT_EQ(0u, target->get_doc_count()) << "skip=" << skip;
      if (ret == core::IndexError_ReadData) {
        saw_read_data = true;
        break;
      }
    }
    ASSERT_TRUE(saw_read_data);

    // Retry on the same target succeeds after clearing the fault.
    ASSERT_EQ(0, target->merge({hnsw_src}, {}));
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(kCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, hnsw_src->close());
  }

  // 2) Explicit-status provider (FlatStreamerProvider implementing
  // SequentialIteratorHolder) failing iterator creation under exhausted Buffer
  // Pool budget must propagate IndexError_NoMemory, leaving the target
  // untrained and retryable on the same target.
  {
    const fs::path src_path = directory_ / "merge_train_flat_src.idx";
    {
      auto flat_writer = IndexFactory::CreateAndInitIndex(*flat_src_param);
      ASSERT_NE(nullptr, flat_writer);
      ASSERT_EQ(0, flat_writer->open(ailego::FileHelper::PathToUtf8(src_path),
                                     {bp, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i);
        ASSERT_EQ(0, flat_writer->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, flat_writer->flush());
      ASSERT_EQ(0, flat_writer->close());
    }

    auto flat_src = IndexFactory::CreateAndInitIndex(*flat_src_param);
    ASSERT_NE(nullptr, flat_src);
    ASSERT_EQ(0, flat_src->open(ailego::FileHelper::PathToUtf8(src_path),
                                {bp, false, true}));

    const fs::path dst_path = directory_ / "merge_train_flat_pq_dst.idx";
    auto target = IndexFactory::CreateAndInitIndex(*hnsw_pq_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));

    {
      auto &budget = ailego::PoolPayloadBudget::get_instance();
      auto &queue = ailego::BlockEvictionQueue::get_instance();
      for (int i = 0; i < 16; ++i) {
        queue.reclaim_for_allocation(budget.capacity());
      }
      ailego::MemoryReservation filler;
      const size_t avail = budget.available();
      if (avail > 0) filler.add(avail);
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({flat_src}, {}));
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(0u, target->get_doc_count());
    }

    // Retry on the same target succeeds after releasing Buffer Pool budget.
    ASSERT_EQ(0, target->merge({flat_src}, {}));
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(kCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, flat_src->close());
  }
}

}  // namespace
}  // namespace zvec
