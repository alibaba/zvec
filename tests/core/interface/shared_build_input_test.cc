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
#include <chrono>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/ivf/ivf_params.h"
#include "interface/indexes/buffered_input.h"
#include "interface/indexes/staged_index_publish.h"
#include "utility/stable_vector_holder.h"
#include "utility/temporary_buffer_storage.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/xattr.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if !defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE
#include <membership.h>
#include <sys/acl.h>
#define ZVEC_TEST_MACOS_ACL 1
#endif
#endif
#else
#include <malloc.h>
#endif

namespace {
thread_local int g_fail_new_countdown = -1;
thread_local bool g_fail_new_sustained = false;
thread_local int g_fail_new_hits = 0;
thread_local int g_new_count = 0;

class ScopedNewFailure {
 public:
  explicit ScopedNewFailure(int skip_allocations)
      : previous_(g_fail_new_countdown) {
    g_fail_new_countdown = skip_allocations;
  }
  ~ScopedNewFailure() {
    g_fail_new_countdown = previous_;
  }
  bool triggered() const {
    return g_fail_new_countdown < 0;
  }

 private:
  int previous_;
};
}  // namespace

void *operator new(std::size_t size) {
  ++g_new_count;
  if (g_fail_new_sustained) {
    ++g_fail_new_hits;
    throw std::bad_alloc();
  }
  if (g_fail_new_countdown >= 0) {
    if (g_fail_new_countdown == 0) {
      g_fail_new_countdown = -1;
      ++g_fail_new_hits;
      throw std::bad_alloc();
    }
    --g_fail_new_countdown;
  }
  void *ptr = std::malloc(size ? size : 1);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

void *operator new(std::size_t size, std::align_val_t align_val) {
  ++g_new_count;
  if (g_fail_new_sustained) {
    ++g_fail_new_hits;
    throw std::bad_alloc();
  }
  if (g_fail_new_countdown >= 0) {
    if (g_fail_new_countdown == 0) {
      g_fail_new_countdown = -1;
      ++g_fail_new_hits;
      throw std::bad_alloc();
    }
    --g_fail_new_countdown;
  }
  const std::size_t align = std::max(static_cast<std::size_t>(align_val),
                                     sizeof(void *));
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
namespace core::testing {
int &merged_iterator_create_skip();
int &merged_iterator_create_failures();
int &merged_iterator_read_skip();
int &merged_iterator_read_failures();
}  // namespace core::testing
namespace core_interface::testing {
int &open_session_alloc_failures();
int &buffered_ordinal_read_skip();
int &buffered_ordinal_read_failures();
}  // namespace core_interface::testing

namespace {

class SharedBuildInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto directory =
        std::filesystem::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    directory_ = std::move(directory);
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(directory_, error);
      EXPECT_FALSE(error);
    }
    EXPECT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
  }

  std::filesystem::path directory_;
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
  ASSERT_NE(nullptr, unprepared);
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  EXPECT_EQ(core::IndexError_NoReady, input->status());
  unprepared.reset();
  ASSERT_EQ(0, input->prepare());
  EXPECT_EQ(0, input->status());

  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  ASSERT_EQ(0, input->fetch(500003, &fetched));
  ASSERT_EQ(sizeof(updated), fetched.size());
  EXPECT_EQ(0, std::memcmp(updated.data(), fetched.data(), fetched.size()));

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
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest,
       FailedMergeRetainsAcceptedInputUntilRetryPublishes) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kSourceCount = 8;
  constexpr uint32_t kDirectId = 100;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  const auto source_path =
      ailego::FileHelper::PathToUtf8(directory_ / "source");
  ASSERT_EQ(0, source->open(source_path, {bp, true}));
  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kSourceCount; ++id) {
    row.fill(static_cast<float>(id + 1));
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, source->open(source_path, {bp, false, true}));

  const auto target_path = directory_ / "target";
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_n_list(1)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDimension)
                       .with_n_list(1)
                       .build());
#endif
  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const bool supports_fetch = param->index_type == IndexType::kIVF;
    // A directory at the output path blocks publication, while the input
    // scratch directory can still be created alongside it.
    ASSERT_TRUE(std::filesystem::create_directory(target_path));
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));
    row.fill(99.0F);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, kDirectId));
    ASSERT_EQ(1u, target->get_doc_count());
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(1u, target->get_doc_count());
    VectorDataBuffer fetched;
    if (supports_fetch) {
      const int ret = target->fetch(kDirectId, &fetched);
      EXPECT_EQ(0, ret);
      if (ret == 0) {
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
    }

    ASSERT_TRUE(std::filesystem::remove(target_path));
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kSourceCount, target->get_doc_count());
    if (supports_fetch) {
      for (uint32_t id = 0; id < kSourceCount; ++id) {
        row.fill(static_cast<float>(id + 1));
        ASSERT_EQ(0, target->fetch(id, &fetched));
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
    }
    EXPECT_EQ(2, std::distance(std::filesystem::directory_iterator(directory_),
                               std::filesystem::directory_iterator{}));
    ASSERT_EQ(0, target->close());
    ASSERT_TRUE(std::filesystem::remove(target_path));
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest, TemporaryScratchIsDiscardedWithoutPublishing) {
  const auto output = directory_ / "index";
  core::TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(
                   ailego::FileHelper::PathToUtf8(output), &scratch));
#if defined(_WIN32)
  const std::filesystem::directory_iterator end;
  auto entry = std::filesystem::directory_iterator(directory_);
  ASSERT_NE(end, entry);
  ASSERT_TRUE(entry->is_directory());
  const auto private_directory = entry->path();
  ASSERT_EQ(end, ++entry);
  auto file = std::filesystem::directory_iterator(private_directory);
  ASSERT_NE(end, file);
  ASSERT_TRUE(file->is_regular_file());
  ASSERT_EQ(end, ++file);
#else
  // POSIX unlinks the scratch file and its private directory immediately after
  // open so abnormal process termination cannot leave scratch files behind.
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
#endif
  EXPECT_FALSE(std::filesystem::exists(output));
  ASSERT_EQ(0, scratch->storage()->append("rows", ailego::kVectorPageSize));
  auto segment = scratch->storage()->get("rows");
  ASSERT_NE(nullptr, segment);
  const std::vector<char> row(ailego::kVectorPageSize, 'x');
  {
    auto &budget = ailego::PoolPayloadBudget::get_instance();
    const size_t held = budget.available();
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ailego::ScopeGuard::Make([&] { budget.release_external(held); });
    EXPECT_EQ(0u, segment->write(0, row.data(), row.size()));
    EXPECT_EQ(core::IndexError_NoMemory, segment->write_error());
    EXPECT_EQ(0u, segment->data_size());
  }
  ASSERT_EQ(row.size(), segment->write(0, row.data(), row.size()));
  std::vector<char> fetched(row.size());
  ASSERT_EQ(fetched.size(), segment->fetch(0, fetched.data(), fetched.size()));
  EXPECT_EQ(row, fetched);
  segment.reset();

  auto pool = scratch->storage()->vec_buffer_pool();
  ASSERT_NE(nullptr, pool);
  const auto flushed = pool->stats().dirty_flush;
  ASSERT_EQ(0, scratch->storage()->close());
  EXPECT_EQ(flushed, pool->stats().dirty_flush);
  pool.reset();
  scratch.reset();
#if defined(_WIN32)
  EXPECT_FALSE(std::filesystem::exists(private_directory));
#endif
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
  EXPECT_FALSE(std::filesystem::exists(output));
  EXPECT_TRUE(std::filesystem::is_directory(directory_));
}

TEST_F(SharedBuildInputTest, ClosingAfterChangingDirectoryDiscardsInput) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 64;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  const auto input_directory = directory_ / "input";
  const auto other_directory = directory_ / "other";
  ASSERT_TRUE(std::filesystem::create_directory(input_directory));
  ASSERT_TRUE(std::filesystem::create_directory(other_directory));

  const auto param = IVFIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(kDimension)
                         .with_n_list(1)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(input_directory / "index");
  ASSERT_EQ(0, index->open(path, {bp, true}));
  const std::array<float, kDimension> row{};
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
#if defined(_WIN32)
  ASSERT_FALSE(std::filesystem::is_empty(input_directory));
#else
  EXPECT_TRUE(std::filesystem::is_empty(input_directory));
#endif

  const auto original_directory = std::filesystem::current_path();
  const auto restore_directory = ailego::ScopeGuard::Make([&] {
    std::error_code error;
    std::filesystem::current_path(original_directory, error);
    EXPECT_FALSE(error);
  });
  std::filesystem::current_path(other_directory);
  ASSERT_EQ(0, index->close());
  EXPECT_TRUE(std::filesystem::is_empty(original_directory / input_directory));
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, BuildOverwritesFileInReadOnlyDirectory) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kCount = 64;
  const auto output_directory = directory_ / "output";
  const auto scratch_directory = fs::absolute(directory_ / "scratch");
  ASSERT_TRUE(fs::create_directory(output_directory));
  ASSERT_TRUE(fs::create_directory(scratch_directory));
  const auto output = output_directory / "index";
  ASSERT_TRUE(std::ofstream(output).good());
  fs::permissions(output, fs::perms::owner_read | fs::perms::owner_write);
  const auto permissions = fs::status(output_directory).permissions();
  const auto restore_permissions = ailego::ScopeGuard::Make([&] {
    std::error_code error;
    fs::permissions(output_directory, permissions, error);
    EXPECT_FALSE(error);
  });
  fs::permissions(output_directory, static_cast<fs::perms>(0555));
  std::error_code error;
  if (fs::create_directory(output_directory / "permission-probe", error)) {
    GTEST_SKIP() << "Directory write permissions are not enforced";
  }
  ASSERT_EQ(std::errc::permission_denied, error);

  const char *previous_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = previous_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? previous_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", scratch_directory.c_str(), 1));

  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build());
#endif
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
  const auto path = ailego::FileHelper::PathToUtf8(output);
  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const bool deferred_atomic_publish =
        param->index_type == IndexType::kIVF ||
        param->index_type == IndexType::kDiskAnn;
    if (deferred_atomic_publish) {
      // Both MMAP and BufferPool direct builds overwrite an existing writable
      // file in a read-only parent directory (BufferPool stages privately in
      // TMPDIR first, then updates the verified existing inode).
      std::array<float, kDimension> row;
      for (auto storage_type : {StorageOptions::StorageType::kMMAP, bp}) {
        const float base =
            storage_type == StorageOptions::StorageType::kMMAP ? 1.0F : 101.0F;
        const auto before_id = ailego::File::IdentifyPath(path);
        auto index = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, index);
        ASSERT_EQ(0, index->open(path, {storage_type, true}));
        for (uint32_t id = 0; id < kCount; ++id) {
          row.fill(static_cast<float>(id) + base);
          ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
        }
        EXPECT_TRUE(fs::is_empty(scratch_directory));
        ASSERT_EQ(0, index->train());
        EXPECT_TRUE(index->is_trained());
        ASSERT_EQ(0, index->close());
        EXPECT_TRUE(fs::is_empty(scratch_directory));
        EXPECT_EQ(before_id, ailego::File::IdentifyPath(path));

        auto reopened = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, reopened);
        ASSERT_EQ(0, reopened->open(path, {storage_type, false, true}));
        ASSERT_EQ(kCount, reopened->get_doc_count());
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(0, &fetched));
        row.fill(base);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
        ASSERT_EQ(0, reopened->close());
      }

      // Borrowed-source merge still requires same-directory atomic replacement
      // and refuses to overwrite inside a read-only parent directory.
      const auto flat_param = FlatIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .build();
      auto merge_src = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, merge_src);
      const fs::path src_path =
          directory_ /
          ("ro_merge_src_" + std::to_string(static_cast<int>(param->index_type)));
      ASSERT_EQ(0, merge_src->open(ailego::FileHelper::PathToUtf8(src_path),
                                   {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t id = 0; id < kCount; ++id) {
        row.fill(static_cast<float>(id) + 201.0F);
        ASSERT_EQ(0, merge_src->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, merge_src->train());

      std::ifstream before_in(output, std::ios::binary);
      const std::string before_bytes((std::istreambuf_iterator<char>(before_in)),
                                     {});
      auto merge_dst = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, merge_dst);
      ASSERT_EQ(0, merge_dst->open(path, {bp, true}));
      EXPECT_EQ(core::IndexError_CreateFile,
                merge_dst->merge({merge_src}, {}));
      EXPECT_FALSE(merge_dst->is_trained());
      EXPECT_TRUE(fs::is_empty(scratch_directory));
      std::ifstream after_fail_in(output, std::ios::binary);
      const std::string after_fail_bytes(
          (std::istreambuf_iterator<char>(after_fail_in)), {});
      EXPECT_EQ(before_bytes, after_fail_bytes);

      // Restoring parent directory write permissions lets train() retry and
      // atomically publish without rebuilding.
      fs::permissions(output_directory, permissions);
      ASSERT_EQ(0, merge_dst->train());
      EXPECT_TRUE(merge_dst->is_trained());
      ASSERT_EQ(0, merge_dst->close());
      ASSERT_EQ(0, merge_src->close());
      EXPECT_TRUE(fs::is_empty(scratch_directory));
      ASSERT_EQ(0, merge_dst->open(path, {bp, false, true}));
      EXPECT_EQ(kCount, merge_dst->get_doc_count());
      ASSERT_EQ(0, merge_dst->close());
      fs::permissions(output_directory, static_cast<fs::perms>(0555));
    } else {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(path, {bp, true}));
      std::array<float, kDimension> row;
      for (uint32_t id = 0; id < kCount; ++id) {
        row.fill(static_cast<float>(id + 1));
        ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
      }
      EXPECT_TRUE(fs::is_empty(scratch_directory));
      ASSERT_EQ(0, index->train());
      ASSERT_EQ(0, index->close());
      EXPECT_TRUE(fs::is_empty(scratch_directory));
      ASSERT_EQ(0, index->open(path, {bp, false, true}));
      EXPECT_EQ(kCount, index->get_doc_count());
      ASSERT_EQ(0, index->close());
    }
  }
}

TEST_F(SharedBuildInputTest, ClosingAfterRenamingOutputParentDiscardsInput) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  const auto input_directory = directory_ / "input";
  const auto moved_directory = directory_ / "moved";
  ASSERT_TRUE(fs::create_directory(input_directory));

  const auto param = IVFIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(4)
                         .with_n_list(1)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(input_directory / "index");
  ASSERT_EQ(0, index->open(path, {bp, true}));
  const std::array<float, 4> row{1.0F, 2.0F, 3.0F, 4.0F};
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
  EXPECT_TRUE(fs::is_empty(input_directory));

  fs::rename(input_directory, moved_directory);
  const auto unrelated_directory = input_directory / "unrelated";
  ASSERT_TRUE(fs::create_directories(unrelated_directory));

  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(0, &fetched));
  EXPECT_EQ(
      std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
      std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());
  EXPECT_TRUE(fs::is_empty(moved_directory));
  EXPECT_TRUE(fs::is_directory(unrelated_directory));
}
#endif

TEST_F(SharedBuildInputTest, ScratchNameDoesNotDependOnOutputNameLength) {
  const auto output = directory_ / std::string(255, 'x');
  const auto prefix = ailego::FileHelper::PathToUtf8(output) + ".input";
  core::TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
#if defined(_WIN32)
  const std::filesystem::directory_iterator end;
  auto entry = std::filesystem::directory_iterator(directory_);
  ASSERT_NE(end, entry);
  ASSERT_TRUE(entry->is_directory());
  auto file = std::filesystem::directory_iterator(entry->path());
  ASSERT_EQ(end, ++entry);
  ASSERT_NE(end, file);
  ASSERT_TRUE(file->is_regular_file());
  ASSERT_EQ(end, ++file);
#else
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
#endif
  scratch.reset();
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest, DiskAnnMergeIgnoresEarlierDirectInputReadError) {
  using namespace core_interface;
  class TestDiskAnnIndex : public DiskAnnIndex {
   public:
    using Index::init;

    BufferedInput &input() {
      return *buffered_input_;
    }
  };

  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kSourceCount = 32;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  const auto flat_param = FlatIndexParamBuilder()
                              .with_metric_type(MetricType::kL2sq)
                              .with_data_type(DataType::DT_FP32)
                              .with_dimension(kDimension)
                              .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0,
            source->open(ailego::FileHelper::PathToUtf8(directory_ / "source"),
                         {bp, true}));
  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kSourceCount; ++id) {
    row.fill(static_cast<float>(id + 1));
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }

  const auto target_param = DiskAnnIndexParamBuilder()
                                .with_metric_type(MetricType::kL2sq)
                                .with_data_type(DataType::DT_FP32)
                                .with_dimension(kDimension)
                                .with_max_degree(8)
                                .with_list_size(16)
                                .with_pq_chunk_num(4)
                                .build();
  TestDiskAnnIndex target;
  Index &index = target;
  ASSERT_EQ(0, target.init(*target_param));
  ASSERT_EQ(0, index.open(ailego::FileHelper::PathToUtf8(directory_ / "target"),
                          {bp, true}));
  row.fill(-7.0F);
  ASSERT_EQ(0, index.add(VectorData{DenseVector{row.data()}}, 0));
  ASSERT_EQ(0, target.input().prepare());
  core::OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, target.input().create_ordinal_reader(&reader));
  ASSERT_EQ(0, index.add(VectorData{DenseVector{row.data()}}, 1));
  uint64_t key = 0;
  const void *data = nullptr;
  ASSERT_EQ(core::IndexError_NoReady, reader->read(0, &key, &data));
  EXPECT_EQ(core::IndexError_NoReady, target.input().status());
  reader.reset();

  ASSERT_EQ(0, index.merge({source}, {}));
  ASSERT_EQ(kSourceCount, index.get_doc_count());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index.fetch(0, &fetched));
  row.fill(1.0F);
  EXPECT_EQ(
      std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
      std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  EXPECT_EQ(0, index.close());
  EXPECT_EQ(0, source->close());
}
#endif

TEST_F(SharedBuildInputTest, FailedScratchAdmissionCleansUpBeforeRetry) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(512));
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "retry");
  core::TemporaryBufferStorage::Pointer scratch;
  EXPECT_EQ(core::IndexError_NoMemory,
            core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  EXPECT_EQ(nullptr, scratch);
  EXPECT_TRUE(std::filesystem::is_empty(directory_));

  ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  scratch.reset();
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, FailedMergePreservesPendingBuiltResult) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kCount = 64;
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build());
#endif
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const auto target_path =
        directory_ / ("blocked_" + std::to_string(static_cast<int>(
                                       param->index_type)));
    ASSERT_TRUE(fs::create_directory(target_path));
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(target_path),
                             {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kCount; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    // Build finishes, then dump fails because the output path is a directory.
    EXPECT_NE(0, index->train());
    EXPECT_FALSE(index->is_trained());

    // A rejected merge must keep the un-dumped built result intact for retry.
    EXPECT_EQ(core::IndexError_InvalidArgument, index->merge({nullptr}, {}));
    EXPECT_FALSE(index->is_trained());

    ASSERT_TRUE(fs::remove(target_path));
    ASSERT_EQ(0, index->train());
    EXPECT_TRUE(index->is_trained());
    EXPECT_EQ(kCount, index->get_doc_count());
    ASSERT_EQ(0, index->close());
    ASSERT_TRUE(fs::remove(target_path));
  }
}

TEST_F(SharedBuildInputTest, ConcurrentAddAndCountFlushAreSynchronized) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kCount = 256;
  const auto param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(directory_ / "concurrent");
  ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kBufferPool,
                                  true}));

  std::atomic<bool> done{false};
  std::atomic<int> flush_error{0};
  std::atomic<bool> count_regressed{false};
  std::thread reader([&] {
    uint32_t previous = 0;
    while (!done.load(std::memory_order_acquire)) {
      const uint32_t current = index->get_doc_count();
      if (current < previous || current > kCount) {
        count_regressed.store(true, std::memory_order_relaxed);
      }
      previous = current;
      const int ret = index->flush();
      if (ret != 0) flush_error.store(ret, std::memory_order_relaxed);
    }
  });

  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kCount; ++id) {
    row.fill(static_cast<float>(id + 1));
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
  }
  done.store(true, std::memory_order_release);
  reader.join();

  EXPECT_EQ(0, flush_error.load());
  EXPECT_FALSE(count_regressed.load());
  EXPECT_EQ(kCount, index->get_doc_count());
  ASSERT_EQ(0, index->close());
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, InvalidNonPermissionPathDoesNotFallbackToTempDir) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  const auto blocker = directory_ / "not_a_dir";
  ASSERT_TRUE(std::ofstream(blocker).good());
  const auto scratch_directory = fs::absolute(directory_ / "scratch");
  ASSERT_TRUE(fs::create_directory(scratch_directory));

  const char *previous_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = previous_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? previous_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", scratch_directory.c_str(), 1));

  core::IndexQueryMeta meta(core::IndexMeta::DataType::DT_FP32, 4);
  auto input = std::make_shared<BufferedInput>(
      meta, ailego::FileHelper::PathToUtf8(blocker / "index.input"));
  const std::array<float, 4> row{1.0F, 2.0F, 3.0F, 4.0F};
  EXPECT_EQ(core::IndexError_OpenFile, input->add(0, row.data()));
  EXPECT_EQ(0u, input->count());
  EXPECT_TRUE(fs::is_empty(scratch_directory));
}
#endif

#if RABITQ_SUPPORTED
TEST_F(SharedBuildInputTest, IvfRabitqReopenTrainedIndexSwitchesTarget) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kFirstCount = 32;
  constexpr uint32_t kSecondCount = 48;
  const auto param = IVFRabitqIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
  const auto first_path = ailego::FileHelper::PathToUtf8(directory_ / "first");
  const auto second_path =
      ailego::FileHelper::PathToUtf8(directory_ / "second");
  auto build_file = [&](const std::string &path, uint32_t count) {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < count; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
  };
  build_file(first_path, kFirstCount);
  build_file(second_path, kSecondCount);

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->open(first_path,
                            {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kFirstCount, reader->get_doc_count());
  // A failed reopen must keep the currently loaded index usable.
  EXPECT_NE(0, reader->open(
                   ailego::FileHelper::PathToUtf8(directory_ / "missing"),
                   {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kFirstCount, reader->get_doc_count());
  ASSERT_EQ(0, reader->open(second_path,
                            {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kSecondCount, reader->get_doc_count());
  ASSERT_EQ(0, reader->close());
}
#endif

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, DeepDirectoryRelativePathBuildsAndCleansUp) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kCount = 64;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  const int original_cwd_fd = ::open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_NE(-1, original_cwd_fd);
  const auto root = fs::absolute(directory_ / "deep");
  ASSERT_TRUE(fs::create_directory(root));
  std::vector<std::string> segments;
  auto restore_and_cleanup = ailego::ScopeGuard::Make([&] {
    for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
      if (::chdir("..") == 0) {
        (void)::rmdir(it->c_str());
      }
    }
    EXPECT_EQ(0, ::fchdir(original_cwd_fd));
    ::close(original_cwd_fd);
    std::error_code ec;
    fs::remove_all(root, ec);
  });

  ASSERT_EQ(0, ::chdir(root.c_str()));
  size_t absolute_len = root.string().size();
  const std::string segment(80, 'd');
  while (absolute_len <= 1073) {
    ASSERT_EQ(0, ::mkdir(segment.c_str(), S_IRWXU));
    ASSERT_EQ(0, ::chdir(segment.c_str()));
    segments.push_back(segment);
    absolute_len += 1 + segment.size();
  }
  ASSERT_GT(absolute_len, 1073u);

  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build());
#endif
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif

  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const std::string output = "output.index";
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(output, {bp, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kCount; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());

    // Only the published output file should remain in the deep directory.
    size_t entries = 0;
    for (const auto &entry : fs::directory_iterator(".")) {
      EXPECT_EQ(output, entry.path().filename().string());
      ++entries;
    }
    EXPECT_EQ(1u, entries);

    ASSERT_EQ(0, index->open(output, {bp, false, true}));
    EXPECT_EQ(kCount, index->get_doc_count());
    if (param->index_type != IndexType::kIVFRabitq) {
      for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, index->fetch(id, &fetched));
        row.fill(static_cast<float>(id + 1));
        EXPECT_EQ(
            std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
    }
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(0, ::unlink(output.c_str()));
  }
}

TEST_F(SharedBuildInputTest, CloseRetriesFailedEarlyFileAndDirectoryUnlinks) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 32;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  struct HookState {
    bool fail_file_unlink{false};
    fs::path parent_dir;
    std::string scratch_dir_name;
    bool invoked{false};
  };
  static HookState hook_state;
  const auto reset_hook = ailego::ScopeGuard::Make([&] {
    core::TemporaryBufferStorage::before_early_unlink_hook() = nullptr;
    hook_state = {};
  });
  core::TemporaryBufferStorage::before_early_unlink_hook() =
      [](int parent_fd, const std::string &directory_name,
         const std::string & /*relative_path*/) {
        hook_state.invoked = true;
        hook_state.scratch_dir_name = directory_name;
        if (hook_state.fail_file_unlink) {
          (void)::fchmodat(parent_fd, directory_name.c_str(), 0500, 0);
        } else {
          std::error_code ec;
          fs::permissions(hook_state.parent_dir, static_cast<fs::perms>(0555),
                          ec);
        }
      };

  for (bool fail_file_unlink : {true, false}) {
    SCOPED_TRACE(fail_file_unlink ? "file_unlink_fails" : "dir_unlink_fails");
    const auto input_dir =
        directory_ / (fail_file_unlink ? "retry_file" : "retry_dir");
    ASSERT_TRUE(fs::create_directory(input_dir));
    const auto restore_perms = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::permissions(input_dir, static_cast<fs::perms>(0755), ec);
      if (!hook_state.scratch_dir_name.empty()) {
        fs::permissions(input_dir / hook_state.scratch_dir_name,
                        static_cast<fs::perms>(0700), ec);
      }
    });

    hook_state = {};
    hook_state.fail_file_unlink = fail_file_unlink;
    hook_state.parent_dir = input_dir;

    const auto param = IVFIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDimension)
                           .with_n_list(1)
                           .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(
        0, index->open(ailego::FileHelper::PathToUtf8(input_dir / "index"),
                       {bp, true}));
    std::array<float, kDimension> row;
    row.fill(3.5F);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
    ASSERT_TRUE(hook_state.invoked);
    ASSERT_FALSE(hook_state.scratch_dir_name.empty());

    const auto scratch_dir = input_dir / hook_state.scratch_dir_name;
    if (!fs::exists(scratch_dir)) {
      ASSERT_EQ(0, index->close());
      GTEST_SKIP() << "Directory write permissions are not enforced";
    }
    if (fail_file_unlink) {
      EXPECT_TRUE(fs::exists(scratch_dir / "data"));
      fs::permissions(scratch_dir, static_cast<fs::perms>(0700));
    } else {
      EXPECT_TRUE(fs::is_empty(scratch_dir));
      fs::permissions(input_dir, static_cast<fs::perms>(0755));
    }

    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(0, &fetched));
    EXPECT_EQ(
        std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

    ASSERT_EQ(0, index->close());
    EXPECT_TRUE(fs::is_empty(input_dir));
  }
}
#endif

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest,
       DiskAnnMergeDumpFallsBackToSequentialIteratorUnderLowBudget) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 16;
  constexpr uint32_t kCount = 2048;

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .with_use_id_map(true)
                              .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(
                   ailego::FileHelper::PathToUtf8(directory_ / "source.flat"),
                   {StorageOptions::StorageType::kMMAP, true}));
  auto streamer = source->index_searcher();
  ASSERT_NE(nullptr, streamer);
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);
  std::array<float, kDimension> row;
  for (uint32_t i = 0; i < kCount; ++i) {
    row.fill(static_cast<float>(i + 1));
    // Non-consecutive source keys require a 16 KiB ordinal key map.
    ASSERT_EQ(0, streamer->add_impl(2 * i, row.data(), qmeta, ctx));
  }
  ASSERT_EQ(0, source->train());
  ASSERT_EQ(kCount, source->get_doc_count());

  const auto diskann_param = DiskAnnIndexParamBuilder()
                                 .with_data_type(DataType::DT_FP32)
                                 .with_metric_type(MetricType::kL2sq)
                                 .with_dimension(kDimension)
                                 .with_max_degree(8)
                                 .with_list_size(16)
                                 .with_pq_chunk_num(4)
                                 .build();
  const auto target_path = directory_ / "merged.diskann";
  ASSERT_TRUE(fs::create_directory(target_path));
  auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                            {StorageOptions::StorageType::kBufferPool, true}));

  // First dump fails after graph build because target_path is a directory.
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  EXPECT_FALSE(target->is_trained());
  ASSERT_TRUE(fs::remove(target_path));

  // Leave 8 KiB of BP budget: too small for the 16 KiB ordinal key map,
  // forcing DiskAnnBuilderEntity::dump to fall back to sequential iteration.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kRemaining = 8UL << 10;
  ASSERT_GT(pool.capacity(), pool.used() + kRemaining);
  ailego::MemoryReservation filler;
  ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kRemaining));

  ASSERT_EQ(0, target->train());
  EXPECT_TRUE(target->is_trained());
  EXPECT_EQ(kCount, target->get_doc_count());
  filler = {};

  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  ASSERT_EQ(0, target->open(
                   ailego::FileHelper::PathToUtf8(target_path),
                   {StorageOptions::StorageType::kBufferPool, false, true}));
  ASSERT_EQ(kCount, target->get_doc_count());
  for (uint32_t i = 0; i < kCount; ++i) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(i, &fetched)) << "doc_id=" << i;
    row.fill(static_cast<float>(i + 1));
    EXPECT_EQ(
        std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "doc_id=" << i;
  }
  ASSERT_EQ(0, target->close());
}
#endif

TEST_F(SharedBuildInputTest,
       DeferredMergeDumpRetryPreservesOriginalKeysAndValues) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kCount = 48;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(
                   ailego::FileHelper::PathToUtf8(directory_ / "retry.flat"),
                   {StorageOptions::StorageType::kMMAP, true}));
  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kCount; ++id) {
    row.fill(static_cast<float>(id + 10));
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

  std::vector<BaseIndexParam::Pointer> targets{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  targets.push_back(DiskAnnIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_max_degree(8)
                        .with_list_size(16)
                        .with_pq_chunk_num(4)
                        .build());
#endif

  for (const auto &param : targets) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const auto target_path =
        directory_ /
        ("retry_target_" + std::to_string(static_cast<int>(param->index_type)));
    ASSERT_TRUE(fs::create_directory(target_path));
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());

    ASSERT_TRUE(fs::remove(target_path));
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(kCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());

    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, false, true}));
    ASSERT_EQ(kCount, target->get_doc_count());
    for (uint32_t id = 0; id < kCount; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, target->fetch(id, &fetched)) << "doc_id=" << id;
      row.fill(static_cast<float>(id + 10));
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
          << "doc_id=" << id;
    }
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       DeferredMergeDumpRejectsClosedReopenedOrMutatedSource) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kCount = 48;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .build();
  // Prepare an alternate Flat source with identical count and layout for the
  // reopen-with-same-layout test.
  const auto alternate_path =
      ailego::FileHelper::PathToUtf8(directory_ / "alternate.flat");
  {
    auto alt = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, alt);
    ASSERT_EQ(0, alt->open(alternate_path,
                           {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kCount; ++id) {
      row.fill(static_cast<float>(id + 500));
      ASSERT_EQ(0, alt->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, alt->train());
    ASSERT_EQ(0, alt->close());
  }

  std::vector<BaseIndexParam::Pointer> targets{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  targets.push_back(DiskAnnIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_max_degree(8)
                        .with_list_size(16)
                        .with_pq_chunk_num(4)
                        .build());
#endif

  enum class Mutation { kClose, kReopenSameLayout, kAppendDoc };
  size_t case_id = 0;
  for (const auto &param : targets) {
    for (Mutation mode : {Mutation::kClose, Mutation::kReopenSameLayout,
                          Mutation::kAppendDoc}) {
      SCOPED_TRACE(static_cast<int>(param->index_type));
      SCOPED_TRACE(static_cast<int>(mode));
      const auto suffix = std::to_string(++case_id);
      const auto source_path =
          ailego::FileHelper::PathToUtf8(directory_ / ("src_" + suffix));
      auto source = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, source);
      ASSERT_EQ(0, source->open(source_path,
                                {StorageOptions::StorageType::kMMAP, true}));
      std::array<float, kDimension> row;
      for (uint32_t id = 0; id < kCount; ++id) {
        row.fill(static_cast<float>(id + 1));
        ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, source->train());

      const auto target_path = directory_ / ("target_" + suffix);
      ASSERT_TRUE(fs::create_directory(target_path));
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));
      EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());

      ASSERT_TRUE(fs::remove(target_path));
      int expected_error = core::IndexError_NoReady;
      if (mode == Mutation::kClose) {
        ASSERT_EQ(0, source->close());
      } else if (mode == Mutation::kReopenSameLayout) {
        ASSERT_EQ(0, source->close());
        ASSERT_EQ(0, source->open(alternate_path,
                                  {StorageOptions::StorageType::kMMAP, false,
                                   true}));
      } else {
        row.fill(999.0F);
        ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, kCount));
        expected_error = core::IndexError_Mismatch;
      }

      EXPECT_EQ(expected_error, target->train());
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
      if (mode != Mutation::kClose) {
        ASSERT_EQ(0, source->close());
      }
    }
  }
}

TEST_F(SharedBuildInputTest,
       OpenSessionAllocationFailurePreservesOpenReaderAndAllowsRetry) {
  using core_interface::BaseIndexParam;
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::DiskAnnIndexParamBuilder;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::HNSWIndexParamBuilder;
  using core_interface::Index;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::IVFRabitqIndexParamBuilder;
  using core_interface::MetricType;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;
  namespace fs = std::filesystem;

  struct ResetAllocFailureGuard {
    ~ResetAllocFailureGuard() {
      core_interface::testing::open_session_alloc_failures() = 0;
    }
  } reset_guard;

  constexpr size_t kDimension = 64;
  auto fetch_first = [](const Index::Pointer &index, float *value) -> int {
    VectorDataBuffer buffer;
    int ret = index->fetch(0, &buffer);
    if (ret != 0) return ret;
    const auto &dense = std::get<DenseVectorBuffer>(buffer.vector_buffer);
    if (dense.data.size() < sizeof(float)) return core::IndexError_Mismatch;
    std::memcpy(value, dense.data.data(), sizeof(float));
    return 0;
  };
  auto build_index = [&](const BaseIndexParam &param, const fs::path &path,
                         uint32_t count, float base_value) {
    auto index = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(path),
                             {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < count; ++id) {
      row.fill(base_value + static_cast<float>(id));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
  };

  const StorageOptions kReadOnlyMmap{StorageOptions::StorageType::kMMAP, false,
                                     true};

  // 1. IVF: switching open(B) fails with NoMemory -> still reads A, then retry
  // succeeds and reads B.
  {
    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
    const auto path_a = directory_ / "ivf_a";
    const auto path_b = directory_ / "ivf_b";
    build_index(*ivf_param, path_a, 16, 11.0F);
    build_index(*ivf_param, path_b, 16, 22.0F);

    auto reader = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    float value = 0.0F;
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(22.0F, value);
    ASSERT_EQ(0, reader->close());
  }

  // 2. IVF-RaBitQ: switching open(B) fails with NoMemory -> still reports A's
  // doc count, then retry succeeds and reports B's doc count.
#if RABITQ_SUPPORTED
  {
    auto rabitq_param = IVFRabitqIndexParamBuilder()
                            .with_data_type(DataType::DT_FP32)
                            .with_metric_type(MetricType::kL2sq)
                            .with_dimension(kDimension)
                            .with_n_list(2)
                            .build();
    const auto path_a = directory_ / "rabitq_a";
    const auto path_b = directory_ / "rabitq_b";
    build_index(*rabitq_param, path_a, 48, 11.0F);
    build_index(*rabitq_param, path_b, 64, 22.0F);

    auto reader = IndexFactory::CreateAndInitIndex(*rabitq_param);
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    EXPECT_EQ(48u, reader->get_doc_count());

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    EXPECT_EQ(48u, reader->get_doc_count());

    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    EXPECT_EQ(64u, reader->get_doc_count());
    ASSERT_EQ(0, reader->close());
  }
#endif

  // 3. DiskANN: first open() fails with NoMemory -> retrying open() on the same
  // object succeeds without tripping STATE_LOADED.
#if DISKANN_SUPPORTED
  {
    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    const auto path_a = directory_ / "diskann_a";
    build_index(*diskann_param, path_a, 48, 33.0F);

    auto reader = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, reader);
    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    float value = 0.0F;
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(33.0F, value);
    ASSERT_EQ(0, reader->close());
  }
#endif

  // 4. FlatIndex::open(): first open() failure retries on the same object, and
  // a failed open(B) while serving A leaves A readable.
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    const auto path_a = directory_ / "flat_a";
    const auto path_b = directory_ / "flat_b";
    build_index(*flat_param, path_a, 16, 11.0F);
    build_index(*flat_param, path_b, 16, 22.0F);

    auto reader = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, reader);
    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    float value = 0.0F;
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);
    ASSERT_EQ(0, reader->close());
  }

  // 5. Generic Index::open() via HNSW (MMAP and BufferPool): first create_new
  // failure does not create a file and retries on the same object; failed
  // open(B) while serving A leaves A readable.
  for (auto storage_type : {StorageOptions::StorageType::kMMAP,
                            StorageOptions::StorageType::kBufferPool}) {
    SCOPED_TRACE(static_cast<int>(storage_type));
    auto hnsw_param = HNSWIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    const std::string tag =
        storage_type == StorageOptions::StorageType::kMMAP ? "mmap" : "bp";
    const auto path_a = directory_ / ("hnsw_a_" + tag);
    const auto path_b = directory_ / ("hnsw_b_" + tag);
    build_index(*hnsw_param, path_b, 16, 22.0F);

    auto writer = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_NE(nullptr, writer);
    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        writer->open(ailego::FileHelper::PathToUtf8(path_a),
                     {storage_type, true}));
    EXPECT_FALSE(fs::exists(path_a));

    ASSERT_EQ(0, writer->open(ailego::FileHelper::PathToUtf8(path_a),
                              {storage_type, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < 16; ++id) {
      row.fill(11.0F + static_cast<float>(id));
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, writer->train());
    ASSERT_EQ(0, writer->close());

    auto reader = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_NE(nullptr, reader);
    const StorageOptions read_only{storage_type, false, true};
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(path_a),
                              read_only));
    float value = 0.0F;
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory,
              reader->open(ailego::FileHelper::PathToUtf8(path_b), read_only));
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);
    ASSERT_EQ(0, reader->close());
  }
}

TEST_F(SharedBuildInputTest, MergeSequentialIteratorNoMemoryPropagatesAndRetries) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::DiskAnnIndexParamBuilder;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::Index;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::MetricType;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;
  namespace fs = std::filesystem;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  constexpr size_t kDimension = 8;
  constexpr uint32_t kIvfCount = 32;
  const auto bp = StorageOptions::StorageType::kBufferPool;

  auto verify_vectors = [&](const Index::Pointer &index, uint32_t count) {
    ASSERT_EQ(count, index->get_doc_count());
    for (uint32_t id = 0; id < count; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, index->fetch(id, &fetched));
      std::array<float, kDimension> expected;
      for (size_t d = 0; d < kDimension; ++d) {
        expected[d] = static_cast<float>(id * kDimension + d + 1);
      }
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
  };

  // 1. IVF merge(): both iterator creation NoMemory and row-read NoMemory
  // propagate IndexError_NoMemory to public merge(), then retry succeeds and
  // publishes matching keys and vectors.
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "ivf_src"),
                     {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kIvfCount; ++id) {
      for (size_t d = 0; d < kDimension; ++d) {
        row[d] = static_cast<float>(id * kDimension + d + 1);
      }
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
    for (bool fail_create : {true, false}) {
      SCOPED_TRACE(fail_create ? "ivf_create_oom" : "ivf_read_oom");
      const auto target_path =
          directory_ / (fail_create ? "ivf_create_retry" : "ivf_read_retry");
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));
      if (fail_create) {
        core::testing::merged_iterator_create_failures() = 1;
      } else {
        core::testing::merged_iterator_read_failures() = 1;
      }
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());

      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());

      auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                  {bp, false, true}));
      verify_vectors(reopened, kIvfCount);
      ASSERT_EQ(0, reopened->close());
    }
    ASSERT_EQ(0, source->close());
  }

  // 2. DiskANN deferred dump retry under low BP budget (sequential fallback):
  // both create-iterator NoMemory and row-read NoMemory return
  // IndexError_NoMemory without poisoning the retained holder, and retrying
  // train() succeeds and publishes matching keys and vectors.
#if DISKANN_SUPPORTED
  {
    constexpr uint32_t kDiskAnnCount = 2048;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_use_id_map(true)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "da_src"),
                     {StorageOptions::StorageType::kMMAP, true}));
    auto *streamer = source->index_searcher().get();
    ASSERT_NE(nullptr, streamer);
    core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kDimension);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    std::array<float, kDimension> row;
    for (uint32_t i = 0; i < kDiskAnnCount; ++i) {
      for (size_t d = 0; d < kDimension; ++d) {
        row[d] = static_cast<float>(i * kDimension + d + 1);
      }
      ASSERT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2, row.data(),
                                      query_meta, ctx));
    }
    ASSERT_EQ(0, source->train());

    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    const auto target_path = directory_ / "da_seq_retry";
    ASSERT_TRUE(fs::create_directory(target_path));

    auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());

    ASSERT_TRUE(fs::remove(target_path));
    {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      constexpr size_t kLeaveBytes = 8UL << 10;
      ASSERT_GT(pool.capacity(), pool.used() + kLeaveBytes);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kLeaveBytes));

      core::testing::merged_iterator_create_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_FALSE(target->is_trained());

      core::testing::merged_iterator_read_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_FALSE(target->is_trained());

      // Release budget and retry dump without rebuilding.
      filler = {};
      ASSERT_EQ(0, target->train());
    }
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, false, true}));
    verify_vectors(reopened, kDiskAnnCount);
    ASSERT_EQ(0, reopened->close());
  }
#endif
}

class ScopedLogCapture {
 public:
  ScopedLogCapture() : logger_(std::make_shared<CaptureLogger>()) {
    previous_level_ = ailego::Logger::LEVEL_DEBUG;
    while (previous_level_ < ailego::Logger::LEVEL_FATAL &&
           !ailego::LoggerBroker::IsLevelEnabled(previous_level_)) {
      ++previous_level_;
    }
    previous_ = ailego::LoggerBroker::Register(logger_);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  }

  ~ScopedLogCapture() {
    ailego::LoggerBroker::SetLevel(previous_level_);
    ailego::LoggerBroker::Register(std::move(previous_));
  }

  void clear() {
    logger_->clear();
  }

  bool contains(std::string_view needle) const {
    return logger_->contains(needle);
  }

 private:
  class CaptureLogger : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char buf[512];
      va_list copy;
      va_copy(copy, args);
      const int n = std::vsnprintf(buf, sizeof(buf), format, copy);
      va_end(copy);
      std::lock_guard<std::mutex> lk(mu_);
      if (n > 0) {
        messages_.emplace_back(
            buf, std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1));
      } else if (format) {
        messages_.emplace_back(format);
      }
    }
    void clear() {
      std::lock_guard<std::mutex> lk(mu_);
      messages_.clear();
    }
    bool contains(std::string_view needle) const {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto &msg : messages_) {
        if (msg.find(needle) != std::string::npos) return true;
      }
      return false;
    }

   private:
    mutable std::mutex mu_;
    std::vector<std::string> messages_;
  };

  std::shared_ptr<CaptureLogger> logger_;
  ailego::Logger::Pointer previous_;
  int previous_level_{ailego::Logger::LEVEL_WARN};
};

TEST_F(SharedBuildInputTest,
       MergeSequentialIteratorNoMemoryCoversGraphCopyPqSamplingAndMips) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::DiskAnnIndexParamBuilder;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::Index;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::MetricType;
  using core_interface::QuantizerParam;
  using core_interface::QuantizerType;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_skip() = 0;
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_skip() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  ScopedLogCapture logs;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;
  const auto bp = StorageOptions::StorageType::kBufferPool;
  const auto mmap = StorageOptions::StorageType::kMMAP;

  // Exact in IEEE-754 FP16 so FP32 -> FP16 quantized Flat -> FP32 DiskANN
  // round-trips bit-for-bit.
  auto expected_fp32 = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id + 1) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

#if DISKANN_SUPPORTED
  // 1. DiskANN PQ borrowed sampling (FP32 mmap source) via PrefixIndexHolder
  // and BorrowPqTrainingSamples().
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "da_fp32_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    const auto target_path = directory_ / "da_fp32_borrowed_pq";
    auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));

    logs.clear();
    core::testing::merged_iterator_create_skip() = 0;
    core::testing::merged_iterator_create_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
    EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(logs.contains("Begin DiskAnnBuilder::train"));
    EXPECT_TRUE(logs.contains("PqInt8Quantizer train failed, ret=-19"));
    EXPECT_FALSE(logs.contains("Start DiskAnnBuilder::build"));

    logs.clear();
    ASSERT_EQ(0, target->merge({source}, {}));
    EXPECT_TRUE(target->is_trained());
    EXPECT_TRUE(logs.contains("Using stable source vectors for graph"));
    EXPECT_FALSE(logs.contains("Copied source vectors into owned graph holder"));
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id = 0; id < kCount; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched));
      const auto row = expected_fp32(id);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // 2 & 3. FP32 input stored with FP16 quantization in Flat -> FP32 DiskANN.
  // Decoding requires revert (non-stable pointers), so:
  //   - skip=0 / read_skip=0 hits copied PQ sampling (CollectPqTrainingSamplesStatus)
  //   - skip=1 / read_skip=kCount hits pre-graph copy (OwnedVectorHolder::CopyFrom)
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_quantizer_param(
                              QuantizerParam(QuantizerType::kFP16))
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "da_fp16_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    struct Fp16FaultCase {
      const char *name;
      bool expect_copy_stage;
      int create_skip;
      int create_failures;
      int read_skip;
      int read_failures;
    };
    const Fp16FaultCase cases[] = {
        {"diskann_fp16_copied_pq_create_oom", false, 0, 1, 0, 0},
        {"diskann_fp16_copied_pq_read_oom", false, 0, 0, 0, 1},
        {"diskann_fp16_owned_copy_create_oom", true, 1, 1, 0, 0},
        {"diskann_fp16_owned_copy_read_oom", true, 0, 0,
         static_cast<int>(kCount), 1},
    };
    for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      const auto target_path = directory_ / tc.name;
      auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));

      logs.clear();
      core::testing::merged_iterator_create_skip() = tc.create_skip;
      core::testing::merged_iterator_create_failures() = tc.create_failures;
      core::testing::merged_iterator_read_skip() = tc.read_skip;
      core::testing::merged_iterator_read_failures() = tc.read_failures;
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_EQ(0, core::testing::merged_iterator_create_skip());
      EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
      EXPECT_EQ(0, core::testing::merged_iterator_read_skip());
      EXPECT_EQ(0, core::testing::merged_iterator_read_failures());
      EXPECT_FALSE(target->is_trained());
      if (tc.read_failures > 0) {
        EXPECT_TRUE(logs.contains("Failed to read source vector"));
      }
      if (!tc.expect_copy_stage) {
        EXPECT_TRUE(logs.contains("Begin DiskAnnBuilder::train"));
        EXPECT_TRUE(logs.contains("PqInt8Quantizer train failed, ret=-19"));
        EXPECT_FALSE(logs.contains("Start DiskAnnBuilder::build"));
      } else {
        EXPECT_TRUE(logs.contains("End DiskAnnBuilder::train"));
        EXPECT_TRUE(logs.contains("Start DiskAnnBuilder::build"));
        EXPECT_FALSE(logs.contains("Using stable source vectors for graph"));
        EXPECT_FALSE(
            logs.contains("Copied source vectors into owned graph holder"));
        EXPECT_FALSE(logs.contains("Finished saving vector"));
        EXPECT_FALSE(logs.contains("Start to generate quantized data"));
        EXPECT_FALSE(logs.contains("Create iterator for holder failed"));
      }

      logs.clear();
      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      EXPECT_TRUE(
          logs.contains("Copied source vectors into owned graph holder"));
      EXPECT_FALSE(logs.contains("Using stable source vectors for graph"));
      ASSERT_EQ(0, target->close());

      auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                  {bp, false, true}));
      ASSERT_EQ(kCount, reopened->get_doc_count());
      for (uint32_t id = 0; id < kCount; ++id) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(id, &fetched));
        const auto row = expected_fp32(id);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, reopened->close());
    }
    ASSERT_EQ(0, source->close());
  }
#endif

  // 4. IVF InnerProduct merge: MipsConverter::train() propagates NoMemory and
  // retries cleanly on the same target.
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "ivf_ip_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kInnerProduct)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
    const auto target_path = directory_ / "ivf_ip_target";
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));

    logs.clear();
    core::testing::merged_iterator_create_skip() = 0;
    core::testing::merged_iterator_create_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
    EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(logs.contains("Failed to create iterator of holder, ret=-19"));
    EXPECT_TRUE(
        logs.contains("Failed to train or transform by converter MipsConverter"));

    ASSERT_EQ(0, target->merge({source}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id = 0; id < kCount; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched));
      const auto row = expected_fp32(id);
      const auto &actual =
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      ASSERT_EQ(sizeof(row), actual.size());
      std::array<float, kDimension> got{};
      std::memcpy(got.data(), actual.data(), sizeof(got));
      for (size_t d = 0; d < kDimension; ++d) {
        EXPECT_NEAR(row[d], got[d], 1e-4F);
      }
    }
    ASSERT_EQ(0, reopened->close());
  }
}

class IvfTurboPqNoMemoryTest
    : public SharedBuildInputTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(IvfTurboPqNoMemoryTest, PropagatesNoMemoryAndRetriesOnSameTarget) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::IVFQueryParam;
  using core_interface::MetricType;
  using core_interface::PqQuantizerParam;
  using core_interface::SearchResult;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_skip() = 0;
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_skip() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  const bool fast_scan = std::get<0>(GetParam());
  const bool fail_create = std::get<1>(GetParam());
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;
  const auto bp = StorageOptions::StorageType::kBufferPool;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      const size_t sub = d / 4;
      float base = 0.0F;
      if (sub == 0) {
        base = static_cast<float>(id & 3u) * 2.0F;
      } else if (sub == 1) {
        base = static_cast<float>((id >> 2u) & 3u) * 2.0F;
      } else if (sub == 2) {
        base = static_cast<float>((id >> 4u) & 3u) * 2.0F;
      } else {
        base = static_cast<float>(id) * 0.1F;
      }
      row[d] = base + static_cast<float>(d % 4) * 0.05F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(
                   ailego::FileHelper::PathToUtf8(directory_ / "pq_src"),
                   {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

  PqQuantizerParam pq(4, 4, false);
  pq.fast_scan = fast_scan;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .with_quantizer_param(pq)
                       .build();

  const auto target_path = directory_ / "pq_target";
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                            {bp, true}));

  // Calls #1 (OptKmeansCluster) and #2 (IVFBuilder::build_label_index) pass;
  // call #3 enters prepare_quantizer() -> PqInt4Quantizer / PqFastQuantizer.
  ScopedLogCapture logs;
  if (fail_create) {
    core::testing::merged_iterator_create_skip() = 2;
    core::testing::merged_iterator_create_failures() = 1;
  } else {
    core::testing::merged_iterator_read_skip() = static_cast<int>(2 * kCount);
    core::testing::merged_iterator_read_failures() = 1;
  }
  EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
  EXPECT_EQ(0, core::testing::merged_iterator_create_skip());
  EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
  EXPECT_EQ(0, core::testing::merged_iterator_read_skip());
  EXPECT_EQ(0, core::testing::merged_iterator_read_failures());
  EXPECT_FALSE(target->is_trained());
  EXPECT_TRUE(logs.contains("Failed to train Turbo IVF posting quantizer"));
  if (!fail_create) {
    EXPECT_TRUE(logs.contains("Failed to read source vector"));
  }

  ASSERT_EQ(0, target->merge({source}, {}));
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, false, true}));
  ASSERT_EQ(kCount, reopened->get_doc_count());
  for (uint32_t id = 0; id < kCount; ++id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(id, &fetched));
    const auto &actual =
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    ASSERT_EQ(kDimension * sizeof(float), actual.size());
    std::array<float, kDimension> got{};
    std::memcpy(got.data(), actual.data(), sizeof(got));
    const auto expected = make_row(id);
    for (size_t d = 0; d < kDimension; ++d) {
      EXPECT_NEAR(expected[d], got[d], 2.5F);
    }
  }
  auto query_param = std::make_shared<IVFQueryParam>();
  query_param->topk = 5;
  query_param->nprobe = 2;
  for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
    const auto row = make_row(id);
    SearchResult result;
    ASSERT_EQ(0, reopened->search(VectorData{DenseVector{row.data()}},
                                  query_param, &result));
    bool found = false;
    for (const auto &doc : result.doc_list_) {
      if (doc.key() == id) found = true;
    }
    EXPECT_TRUE(found) << "Missing doc_id " << id;
  }
  ASSERT_EQ(0, reopened->close());
}

INSTANTIATE_TEST_SUITE_P(
    Pq4AndFastScan, IvfTurboPqNoMemoryTest,
    ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST_F(SharedBuildInputTest, DeferredMergeSourceSessionCommitAndLifetime) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 32;
  constexpr uint32_t kCount = 64;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 1.0F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };
  auto fetch_first = [](const Index::Pointer &index, float *value) -> int {
    VectorDataBuffer buf;
    const int ret = index->fetch(0, &buf);
    if (ret != 0) return ret;
    const auto &dense = std::get<DenseVectorBuffer>(buf.vector_buffer);
    if (dense.data.size() < sizeof(float)) return core::IndexError_Mismatch;
    std::memcpy(value, dense.data.data(), sizeof(float));
    return 0;
  };
  auto build_source_file = [&](const BaseIndexParam &param,
                               const fs::path &path, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path), {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = make_row(id, base);
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, idx->train());
    ASSERT_EQ(0, idx->close());
  };

  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_m(8)
                        .with_ef_construction(16)
                        .build();
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();

  // Build alternate same-layout (different data) files and wrong-dimension
  // files (valid storage so storage->open() succeeds, streamer->open() fails).
  const auto alt_hnsw_path = directory_ / "alt_same_layout.hnsw";
  const auto alt_flat_path = directory_ / "alt_same_layout.flat";
  build_source_file(*hnsw_param, alt_hnsw_path, 500.0F);
  build_source_file(*flat_param, alt_flat_path, 500.0F);

  // Build an empty valid MMapFileStorage file: next_storage->open() succeeds,
  // then streamer_->open() fails (missing index segments).
  const auto empty_storage_path = directory_ / "empty_valid_storage";
  {
    auto stg = core::IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, stg);
    ASSERT_EQ(0, stg->init(ailego::Params{}));
    ASSERT_EQ(
        0, stg->open(ailego::FileHelper::PathToUtf8(empty_storage_path), true));
    ASSERT_EQ(0, stg->close());
  }

  std::vector<BaseIndexParam::Pointer> target_params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  target_params.push_back(DiskAnnIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .with_max_degree(8)
                              .with_list_size(16)
                              .with_pq_chunk_num(4)
                              .build());
#endif

  enum class SourceEvent {
    kFailedReopenMissing,
    kFailedReopenBadStreamer,
    kDropCallerHandle,
    kSwitchSameLayout,
  };

  struct SourceSpec {
    const char *name;
    BaseIndexParam::Pointer param;
    fs::path alt_path;
  };
  const SourceSpec sources[] = {
      {"hnsw", hnsw_param, alt_hnsw_path},
      {"flat", flat_param, alt_flat_path},
  };

  ScopedLogCapture logs;
  size_t case_id = 0;
  for (const auto &src_spec : sources) {
    for (const auto &target_param : target_params) {
      for (SourceEvent event :
           {SourceEvent::kFailedReopenMissing,
            SourceEvent::kFailedReopenBadStreamer,
            SourceEvent::kDropCallerHandle, SourceEvent::kSwitchSameLayout}) {
        SCOPED_TRACE(src_spec.name);
        SCOPED_TRACE(static_cast<int>(target_param->index_type));
        SCOPED_TRACE(static_cast<int>(event));
        const std::string tag = std::to_string(++case_id);
        const auto src_path = directory_ / ("p2_src_" + tag);
        build_source_file(*src_spec.param, src_path, 10.0F);

        auto source = IndexFactory::CreateAndInitIndex(*src_spec.param);
        ASSERT_NE(nullptr, source);
        ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                                  {mmap, false, true}));

        const auto target_path = directory_ / ("p2_target_" + tag);
        ASSERT_TRUE(fs::create_directory(target_path));
        auto target = IndexFactory::CreateAndInitIndex(*target_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                  {bp, true}));
        EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
        EXPECT_FALSE(target->is_trained());
        ASSERT_TRUE(fs::remove(target_path));

        if (event == SourceEvent::kFailedReopenMissing) {
          logs.clear();
          EXPECT_NE(0, source->open(ailego::FileHelper::PathToUtf8(
                                        directory_ / ("missing_" + tag)),
                                    {mmap, false, true}));
          EXPECT_TRUE(logs.contains("Failed to open storage"));
          float first = 0.0F;
          ASSERT_EQ(0, fetch_first(source, &first));
          EXPECT_FLOAT_EQ(10.0F, first);
          ASSERT_EQ(0, target->train());
          EXPECT_TRUE(target->is_trained());
        } else if (event == SourceEvent::kFailedReopenBadStreamer) {
          logs.clear();
          EXPECT_NE(0, source->open(
                           ailego::FileHelper::PathToUtf8(empty_storage_path),
                           {mmap, false, true}));
          EXPECT_FALSE(logs.contains("Failed to open storage, path:"));
          EXPECT_TRUE(logs.contains("Failed to open streamer"));
          float first = 0.0F;
          ASSERT_EQ(0, fetch_first(source, &first));
          EXPECT_FLOAT_EQ(10.0F, first);
          ASSERT_EQ(0, target->train());
          EXPECT_TRUE(target->is_trained());
        } else if (event == SourceEvent::kDropCallerHandle) {
          std::weak_ptr<Index> weak_source = source;
          source.reset();
          EXPECT_TRUE(weak_source.expired());
          ASSERT_EQ(0, target->train());
          EXPECT_TRUE(target->is_trained());
        } else {
          ASSERT_EQ(0, source->open(
                           ailego::FileHelper::PathToUtf8(src_spec.alt_path),
                           {mmap, false, true}));
          float first = 0.0F;
          ASSERT_EQ(0, fetch_first(source, &first));
          EXPECT_FLOAT_EQ(500.0F, first);
          EXPECT_EQ(core::IndexError_NoReady, target->train());
          EXPECT_FALSE(target->is_trained());
          EXPECT_FALSE(fs::exists(target_path));
        }

        ASSERT_EQ(0, target->close());
        if (source) {
          ASSERT_EQ(0, source->close());
        }

        if (event != SourceEvent::kSwitchSameLayout) {
          auto reopened = IndexFactory::CreateAndInitIndex(*target_param);
          ASSERT_NE(nullptr, reopened);
          ASSERT_EQ(0,
                    reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                   {bp, false, true}));
          ASSERT_EQ(kCount, reopened->get_doc_count());
          for (uint32_t id = 0; id < kCount; ++id) {
            VectorDataBuffer fetched;
            ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
            const auto row = make_row(id, 10.0F);
            EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                                  sizeof(row)),
                      std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
          }
          ASSERT_EQ(0, reopened->close());
        }
      }
    }
  }
}

TEST_F(SharedBuildInputTest, IvfMmapMergeUsesCompactKeysUnderTightBudget) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kCount = 4096;
  constexpr size_t kRemainingBudget = 24UL << 10;  // < 4096 * 8B (32 KiB)

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id % 64u) * 0.5F +
               static_cast<float>(id / 64u) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const auto src_path = directory_ / "ivf_tight_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .build();

  for (auto storage_type : {mmap, bp}) {
    SCOPED_TRACE(storage_type == mmap ? "mmap" : "buffer_pool");
    const auto target_path =
        directory_ /
        (storage_type == mmap ? "ivf_tight_mmap" : "ivf_tight_bp");
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {storage_type, true}));

    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    ASSERT_EQ(0, target->merge({source}, {}));
    EXPECT_TRUE(target->is_trained());

    filler = {};
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {storage_type, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id : {0u, 1u, kCount / 2, kCount - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
      const auto row = make_row(id);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest, IvfMmapMergeHighFilterRateUnderTightBudget) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kTotalCount = 262144;
  constexpr uint32_t kKeepStride = 2048;  // Keeps 128 rows out of 262,144
  constexpr uint32_t kKeptCount = kTotalCount / kKeepStride;
  constexpr size_t kRemainingBudget = 36500;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id % 256u) * 0.5F +
               static_cast<float>(id / 256u) * 0.125F +
               static_cast<float>(d) * 0.0625F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const auto src_path = directory_ / "ivf_high_filter_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t id = 0; id < kTotalCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .build();

  // 1. High filter rate (262,144 -> 128 kept) with 36,500 B remaining budget:
  //    keep_bits is 32,768 B; deferred ordinal map selects per-row keys (1,024 B)
  //    instead of kept_per_group (8,192 B), so merge succeeds within budget.
  {
    const auto target_path = directory_ / "ivf_high_filter_mmap";
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {mmap, true}));

    core::IndexFilter filter;
    filter.set([](uint64_t key) { return (key % kKeepStride) != 0; });

    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    ASSERT_EQ(0, target->merge({source}, filter));
    EXPECT_TRUE(target->is_trained());

    filler = {};
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {mmap, false, true}));
    ASSERT_EQ(kKeptCount, reopened->get_doc_count());
    for (uint32_t i = 0; i < kKeptCount; ++i) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(i, &fetched)) << "merged_doc_id=" << i;
      const auto row = make_row(i * kKeepStride);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // 2. Low filter rate (262,144 -> 262,016 kept, filtering 128 rows) with
  //    48 KiB remaining budget: deferred ordinal map selects kept_per_group
  //    (8,192 B) instead of per-row keys (~2 MiB), so merge succeeds.
  {
    const auto target_path = directory_ / "ivf_low_filter_mmap";
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {mmap, true}));

    core::IndexFilter filter;
    filter.set([](uint64_t key) { return (key % kKeepStride) == 0; });
    constexpr size_t kLowFilterBudget = 48UL << 10;

    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kLowFilterBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kLowFilterBudget));

    ASSERT_EQ(0, target->merge({source}, filter));
    EXPECT_TRUE(target->is_trained());

    filler = {};
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {mmap, false, true}));
    ASSERT_EQ(kTotalCount - kKeptCount, reopened->get_doc_count());
    for (uint32_t sample : {0u, 2046u, 2047u, kTotalCount - kKeptCount - 1}) {
      // Every kKeepStride-th source key (0, 2048, 4096, ...) was filtered out,
      // so merged id `sample` maps to source key `sample + 1 + sample / (kKeepStride - 1)`.
      const uint32_t expected_src = sample + 1 + sample / (kKeepStride - 1);
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(sample, &fetched)) << "sample=" << sample;
      const auto row = make_row(expected_src);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       PublishCommitsDumpedStageWithoutResettingBuilderBeforeReopen) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 32;

  class FailingOpenStorage : public core::IndexStorage {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    int open(const std::string &, bool) override {
      return core::IndexError_NoMemory;
    }
    int flush() override {
      return 0;
    }
    int close() override {
      return 0;
    }
    int append(const std::string &, size_t) override {
      return core::IndexError_Unsupported;
    }
    void refresh(uint64_t) override {}
    uint64_t check_point() const override {
      return 0;
    }
    Segment::Pointer get(const std::string &, int) override {
      return nullptr;
    }
    bool has(const std::string &) const override {
      return false;
    }
    uint32_t magic() const override {
      return 0;
    }
  };

  class InspectableIVFIndex : public IVFIndex {
   public:
    int initialize(const BaseIndexParam &param) {
      return init(param);
    }
    std::weak_ptr<core::IndexBuilder> build_state() const {
      return builder_;
    }
    core::IndexStorage::Pointer replace_storage(
        core::IndexStorage::Pointer storage) {
      return std::exchange(storage_, std::move(storage));
    }
  };

#if DISKANN_SUPPORTED
  class InspectableDiskAnnIndex : public DiskAnnIndex {
   public:
    int initialize(const BaseIndexParam &param) {
      return init(param);
    }
    std::weak_ptr<core::IndexBuilder> build_state() const {
      return builder_;
    }
    core::IndexStorage::Pointer replace_storage(
        core::IndexStorage::Pointer storage) {
      return std::exchange(storage_, std::move(storage));
    }
  };
#endif

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();

  struct TargetSpec {
    const char *name;
    const char *dump_log;
    BaseIndexParam::Pointer param;
    bool is_ivf;
  };
  std::vector<TargetSpec> specs;
  specs.push_back({"ivf", "Begin IVFBuilder::dump",
                   IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build(),
                   true});
#if DISKANN_SUPPORTED
  specs.push_back({"diskann", "Begin DiskAnnBuilder::dump",
                   DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build(),
                   false});
#endif

  ScopedLogCapture logs;
  for (const auto &spec : specs) {
    for (auto storage_type : {mmap, bp}) {
      SCOPED_TRACE(spec.name);
      SCOPED_TRACE(storage_type == mmap ? "mmap" : "buffer_pool");
      const std::string tag =
          std::string(spec.name) + (storage_type == mmap ? "_mmap" : "_bp");

      const auto src_path = directory_ / ("commit_src_" + tag + ".flat");
      auto source = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, source);
      ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                                {mmap, true}));
      for (uint32_t id = 0; id < kCount; ++id) {
        const auto row = make_row(id, 100.0F);
        ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, source->train());

      const auto target_path = directory_ / ("commit_dst_" + tag);
      Index::Pointer target;
      std::function<std::weak_ptr<core::IndexBuilder>()> get_build_state;
      std::function<core::IndexStorage::Pointer(core::IndexStorage::Pointer)>
          swap_storage;
      if (spec.is_ivf) {
        auto inspected = std::make_shared<InspectableIVFIndex>();
        ASSERT_EQ(0, inspected->initialize(*spec.param));
        get_build_state = [inspected] { return inspected->build_state(); };
        swap_storage = [inspected](core::IndexStorage::Pointer s) {
          return inspected->replace_storage(std::move(s));
        };
        target = inspected;
      } else {
#if DISKANN_SUPPORTED
        auto inspected = std::make_shared<InspectableDiskAnnIndex>();
        ASSERT_EQ(0, inspected->initialize(*spec.param));
        get_build_state = [inspected] { return inspected->build_state(); };
        swap_storage = [inspected](core::IndexStorage::Pointer s) {
          return inspected->replace_storage(std::move(s));
        };
        target = inspected;
#endif
      }
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {storage_type, true}));
      auto real_storage = swap_storage(std::make_shared<FailingOpenStorage>());

      logs.clear();
      EXPECT_NE(0, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());
      EXPECT_TRUE(fs::exists(target_path));
      EXPECT_TRUE(logs.contains(spec.dump_log));
      // dump_and_open() must release the built builder without allocating a
      // replacement builder before reopening.
      EXPECT_TRUE(get_build_state().expired());

      // Close the merge source so any re-dump attempt would fail with NoReady.
      ASSERT_EQ(0, source->close());

      // Restore storage and retry train(): must only reopen the published file
      // without dumping or initializing a builder.
      swap_storage(std::move(real_storage));
      logs.clear();
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      EXPECT_FALSE(logs.contains(spec.dump_log));
      EXPECT_TRUE(get_build_state().expired());

      ASSERT_EQ(kCount, target->get_doc_count());
      for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, target->fetch(id, &fetched)) << "doc_id=" << id;
        const auto row = make_row(id, 100.0F);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, target->close());

      // Verify a subsequent fresh build on the same Index object lazily
      // creates a new builder and succeeds.
      const auto next_path = directory_ / ("commit_next_" + tag);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(next_path),
                                {storage_type, true}));
      for (uint32_t id = 0; id < kCount; ++id) {
        const auto row = make_row(id, 200.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kCount, target->get_doc_count());
      {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, target->fetch(0u, &fetched));
        const auto row = make_row(0u, 200.0F);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, target->close());
    }
  }
}

TEST_F(SharedBuildInputTest,
       DumpReadFailurePreservesExistingIndexAndAllowsRetry) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 32;
  constexpr uint32_t kOldCount = 32;
  constexpr uint32_t kNewCount = 64;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 0;
    }
  } reset_faults;

  auto make_row = [](uint32_t id, uint32_t generation) {
    std::array<float, kDimension> row;
    const float base = static_cast<float>(generation) * 100.0F;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.0625F;
    }
    return row;
  };

  auto read_file_bytes = [](const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  };

  auto verify_queryable = [&](const BaseIndexParam &param,
                              const fs::path &path, uint32_t expected_count,
                              uint32_t generation,
                              std::vector<uint64_t> *out_search_keys = nullptr,
                              const std::vector<uint64_t> *expected_keys =
                                  nullptr) {
    auto reopened = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(path),
                                {bp, false, true}));
    ASSERT_EQ(expected_count, reopened->get_doc_count());
    for (uint32_t id : {0u, expected_count / 2, expected_count - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
      const auto row = make_row(id, generation);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                            sizeof(row)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    const uint32_t query_id = expected_count / 2;
    const auto query_row = make_row(query_id, generation);
    SearchResult result;
    if (param.index_type == IndexType::kIVF) {
      auto q = std::make_shared<IVFQueryParam>();
      q->topk = 5;
      q->nprobe = 4;
      ASSERT_EQ(0, reopened->search(VectorData{DenseVector{query_row.data()}},
                                    q, &result));
    } else {
      auto q = std::make_shared<DiskAnnQueryParam>();
      q->topk = 5;
      q->list_size = 16;
      ASSERT_EQ(0, reopened->search(VectorData{DenseVector{query_row.data()}},
                                    q, &result));
    }
    ASSERT_FALSE(result.doc_list_.empty());
    std::vector<uint64_t> keys;
    keys.reserve(result.doc_list_.size());
    bool found_query_id = false;
    for (const auto &doc : result.doc_list_) {
      keys.push_back(doc.key());
      if (doc.key() == query_id) found_query_id = true;
    }
    EXPECT_TRUE(found_query_id);
    if (expected_keys) {
      EXPECT_EQ(*expected_keys, keys);
    }
    if (out_search_keys) {
      *out_search_keys = std::move(keys);
    }
    ASSERT_EQ(0, reopened->close());
  };

  std::vector<std::tuple<const char *, const char *, BaseIndexParam::Pointer>>
      targets;
  targets.emplace_back("ivf", "Begin IVFBuilder::dump",
                       IVFIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDimension)
                           .with_n_list(3)
                           .with_n_iters(17)
                           .build());
#if DISKANN_SUPPORTED
  targets.emplace_back("diskann", "Begin DiskAnnBuilder::dump",
                       DiskAnnIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDimension)
                           .with_max_degree(8)
                           .with_list_size(16)
                           .with_pq_chunk_num(4)
                           .build());
#endif

  ScopedLogCapture logs;
  for (const auto &[name, dump_log, param_ptr] : targets) {
    const auto &param = *param_ptr;
    SCOPED_TRACE(name);
    const auto out_dir = directory_ / ("dump_oom_" + std::string(name));
    ASSERT_TRUE(fs::create_directories(out_dir));
    const auto target_path = out_dir / "index.bin";
    const auto target_utf8 = ailego::FileHelper::PathToUtf8(target_path);

    // 1. Create an existing queryable index at target_path.
    {
      auto initial = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, initial);
      ASSERT_EQ(0, initial->open(target_utf8, {bp, true}));
      for (uint32_t id = 0; id < kOldCount; ++id) {
        const auto row = make_row(id, 1u);
        ASSERT_EQ(0, initial->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, initial->train());
      ASSERT_EQ(0, initial->close());
    }
    const std::string original_bytes = read_file_bytes(target_path);
    ASSERT_FALSE(original_bytes.empty());
    std::vector<uint64_t> original_search_keys;
    verify_queryable(param, target_path, kOldCount, 1u, &original_search_keys);

    // 2. Build a replacement index via BufferPool direct build (BufferedInput).
    auto target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(target_utf8, {bp, true}));
    for (uint32_t id = 0; id < kNewCount; ++id) {
      const auto row = make_row(id, 2u);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }

    // 3. Fail on first row and last row of dump(): existing index file must
    // stay byte-for-byte intact and queryable; staging must be cleaned up.
    for (int fail_skip : {0, static_cast<int>(kNewCount - 1)}) {
      SCOPED_TRACE(fail_skip == 0 ? "first_row_dump_oom" : "last_row_dump_oom");
      logs.clear();
      core_interface::testing::buffered_ordinal_read_skip() = fail_skip;
      core_interface::testing::buffered_ordinal_read_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_EQ(0, core_interface::testing::buffered_ordinal_read_skip());
      EXPECT_EQ(0, core_interface::testing::buffered_ordinal_read_failures());
      EXPECT_FALSE(target->is_trained());
      EXPECT_TRUE(logs.contains(dump_log));

      EXPECT_EQ(original_bytes, read_file_bytes(target_path));
      verify_queryable(param, target_path, kOldCount, 1u, nullptr,
                       &original_search_keys);

      size_t entry_count = 0;
      for (const auto &entry : fs::directory_iterator(out_dir)) {
        (void)entry;
        ++entry_count;
      }
      EXPECT_EQ(1u, entry_count);
    }

    // 4. Retry on the same target after fault clears: publishes new index.
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    verify_queryable(param, target_path, kNewCount, 2u);
  }
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       StagedPublishXattrHardLinksRenameRetryAndDanglingSymlink) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;
  constexpr uint32_t kIvfNList = 3;
  constexpr uint32_t kIvfNIters = 17;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;

  struct FaultGuard {
    ~FaultGuard() {
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 0;
      core_interface::testing::staged_replace_failures() = 0;
    }
  } fault_guard;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  };

  auto build_direct = [&](const BaseIndexParam &param, const fs::path &p,
                          uint32_t count, float base) -> int {
    auto idx = IndexFactory::CreateAndInitIndex(param);
    if (!idx) return core::IndexError_Runtime;
    int ret = idx->open(ailego::FileHelper::PathToUtf8(p), {mmap, true});
    if (ret != 0) return ret;
    for (uint32_t id = 0; id < count; ++id) {
      const auto row = make_row(id, base);
      ret = idx->add(VectorData{DenseVector{row.data()}}, id);
      if (ret != 0) {
        idx->close();
        return ret;
      }
    }
    ret = idx->train();
    const int close_ret = idx->close();
    return ret != 0 ? ret : close_ret;
  };

  auto verify_vectors = [&](const BaseIndexParam &param, const fs::path &p,
                            uint32_t count, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(p),
                           {mmap, false, true}));
    ASSERT_EQ(count, idx->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, idx->fetch(0u, &fetched));
    const auto row = make_row(0u, base);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                          sizeof(row)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, idx->close());
  };

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> specs{
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(kIvfNList)
                  .with_n_iters(kIvfNIters)
                  .build()}};
#if DISKANN_SUPPORTED
  specs.push_back({"diskann", DiskAnnIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .with_max_degree(8)
                                  .with_list_size(16)
                                  .with_pq_chunk_num(4)
                                  .build()});
#endif

  for (const auto &[name, param_ptr] : specs) {
    const auto &param = *param_ptr;
    SCOPED_TRACE(name);
    const fs::path case_dir = directory_ / ("atomic_" + std::string(name));
    ASSERT_TRUE(fs::create_directories(case_dir));

    // 1. Atomic overwrite preserves 0600 permissions and POSIX xattrs.
    {
      const fs::path dir = case_dir / "xattr";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path target_path = dir / "target.index";
      ASSERT_EQ(0, build_direct(param, target_path, kOldCount, 10.0F));
      fs::permissions(target_path, mode_0600, fs::perm_options::replace);
      const std::string target_utf8 =
          ailego::FileHelper::PathToUtf8(target_path);
      const auto old_id = ailego::File::IdentifyPath(target_utf8);
      ASSERT_TRUE(old_id.valid);

#if defined(__APPLE__) || defined(__linux__)
      const char *kXattrName = "user.zvec.test_tag";
      const std::string kXattrVal = "preserved-xattr-value";
#if defined(__APPLE__)
      const int set_ret = ::setxattr(target_utf8.c_str(), kXattrName,
                                     kXattrVal.data(), kXattrVal.size(), 0, 0);
#else
      const int set_ret = ::setxattr(target_utf8.c_str(), kXattrName,
                                     kXattrVal.data(), kXattrVal.size(), 0);
#endif
      const bool xattr_supported = (set_ret == 0);
#endif

      auto target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(target_utf8, {bp, true}));
      for (uint32_t id = 0; id < kNewCount; ++id) {
        const auto row = make_row(id, 300.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, target->train());
      ASSERT_EQ(0, target->close());

      const auto new_id = ailego::File::IdentifyPath(target_utf8);
      ASSERT_TRUE(new_id.valid);
      EXPECT_FALSE(old_id == new_id);
      EXPECT_EQ(mode_0600,
                fs::status(target_path).permissions() & fs::perms::mask);
      verify_vectors(param, target_path, kNewCount, 300.0F);
#if defined(__APPLE__) || defined(__linux__)
      if (xattr_supported) {
        std::string actual(kXattrVal.size() + 16, '\0');
#if defined(__APPLE__)
        const ssize_t got = ::getxattr(target_utf8.c_str(), kXattrName,
                                       actual.data(), actual.size(), 0, 0);
#else
        const ssize_t got = ::getxattr(target_utf8.c_str(), kXattrName,
                                       actual.data(), actual.size());
#endif
        ASSERT_EQ(static_cast<ssize_t>(kXattrVal.size()), got);
        actual.resize(static_cast<size_t>(got));
        EXPECT_EQ(kXattrVal, actual);
      }
#endif
    }

    // 2. Hard-linked target: both MMAP and BufferPool direct builds overwrite
    //    the existing inode (updating both aliases consistently), while a
    //    borrowed-source merge still refuses with Unsupported and leaves both
    //    aliases intact.
    {
      const fs::path dir = case_dir / "hard_link";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path primary = dir / "primary.index";
      const fs::path alias = dir / "alias.index";
      ASSERT_EQ(0, build_direct(param, primary, kOldCount, 10.0F));
      fs::create_hard_link(primary, alias);
      const auto old_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(primary));

      for (auto st : {StorageOptions::StorageType::kMMAP, bp}) {
        const float base =
            st == StorageOptions::StorageType::kMMAP ? 300.0F : 400.0F;
        auto target = IndexFactory::CreateAndInitIndex(param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                                  {st, true}));
        for (uint32_t id = 0; id < kNewCount; ++id) {
          const auto row = make_row(id, base);
          ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
        }
        ASSERT_EQ(0, target->train());
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(0, target->close());
        EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                              ailego::FileHelper::PathToUtf8(primary)));
        EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                              ailego::FileHelper::PathToUtf8(alias)));
        EXPECT_EQ(read_bytes(primary), read_bytes(alias));
        verify_vectors(param, primary, kNewCount, base);
        verify_vectors(param, alias, kNewCount, base);
      }

      // Borrowed-source merge still refuses hard-linked replacement.
      const std::string before_merge = read_bytes(primary);
      const auto flat_param = FlatIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .build();
      auto merge_src = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, merge_src);
      ASSERT_EQ(0, merge_src->open(
                       ailego::FileHelper::PathToUtf8(dir / "merge_src.flat"),
                       {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t id = 0; id < kNewCount; ++id) {
        const auto row = make_row(id, 600.0F);
        ASSERT_EQ(0, merge_src->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, merge_src->train());

      auto merge_target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, merge_target);
      ASSERT_EQ(0, merge_target->open(ailego::FileHelper::PathToUtf8(primary),
                                      {bp, true}));
      EXPECT_EQ(core::IndexError_Unsupported,
                merge_target->merge({merge_src}, {}));
      EXPECT_FALSE(merge_target->is_trained());
      ASSERT_EQ(0, merge_target->close());
      ASSERT_EQ(0, merge_src->close());
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(before_merge, read_bytes(primary));
      EXPECT_EQ(before_merge, read_bytes(alias));
    }

    // 3. Rename failure preserves old index; train() retry publishes and
    // preserves non-default IVF builder parameters.
    {
      const fs::path dir = case_dir / "rename_retry";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path target_path = dir / "target.index";
      ASSERT_EQ(0, build_direct(param, target_path, kOldCount, 10.0F));
      const std::string original = read_bytes(target_path);

      auto target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));
      for (uint32_t id = 0; id < kNewCount; ++id) {
        const auto row = make_row(id, 500.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      core_interface::testing::staged_replace_failures() = 1;
      EXPECT_EQ(core::IndexError_CreateFile, target->train());
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(original, read_bytes(target_path));
      verify_vectors(param, target_path, kOldCount, 10.0F);

      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
      verify_vectors(param, target_path, kNewCount, 500.0F);
      if (std::string_view(name) == "ivf") {
        auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
        ASSERT_NE(nullptr, storage);
        ASSERT_EQ(0, storage->init(ailego::Params()));
        ASSERT_EQ(0, storage->open(ailego::FileHelper::PathToUtf8(target_path),
                                   false));
        core::IndexMeta persisted_meta;
        ASSERT_EQ(0, core::IndexHelper::DeserializeFromStorage(
                         storage.get(), &persisted_meta));
        storage->close();
        EXPECT_EQ(kIvfNList, persisted_meta.builder_params().get_as_uint32(
                                 core::PARAM_IVF_BUILDER_CENTROID_COUNT));
        ailego::Params level1;
        ASSERT_TRUE(persisted_meta.builder_params().get(
            core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
            &level1));
        EXPECT_EQ(kIvfNIters,
                  level1.get_as_uint32(core::KMEANS_CLUSTER_MAX_ITERATIONS));
      }
    }

    // 4. Dangling relative symlink + dump failure must preserve the symlink,
    // remove the newly created partial target file, and succeed on retry.
    {
      const fs::path dir = case_dir / "dangling_symlink";
      const fs::path nested = dir / "nested";
      ASSERT_TRUE(fs::create_directories(nested));
      const fs::path real_target = nested / "real.index";
      const fs::path link_path = dir / "link.index";
      const fs::path rel_target = fs::path("nested") / "real.index";
      fs::create_symlink(rel_target, link_path);
      ASSERT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      ASSERT_FALSE(fs::exists(real_target));

      auto target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(link_path),
                                {bp, true}));
      for (uint32_t id = 0; id < kNewCount; ++id) {
        const auto row = make_row(id, 600.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_FALSE(target->is_trained());

      EXPECT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      EXPECT_EQ(rel_target, fs::read_symlink(link_path));
      EXPECT_FALSE(fs::exists(real_target));

      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());

      EXPECT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      EXPECT_EQ(rel_target, fs::read_symlink(link_path));
      EXPECT_TRUE(fs::exists(real_target));
      verify_vectors(param, link_path, kNewCount, 600.0F);
      verify_vectors(param, real_target, kNewCount, 600.0F);
    }
  }
}
#endif  // !_WIN32

TEST_F(SharedBuildInputTest,
       VamanaFailedReopenPreservesSourceSessionForDeferredIvf) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 32;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto vamana_param = VamanaIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_max_degree(16)
                          .build();

  const fs::path src_path = directory_ / "vamana_src.index";
  const fs::path alt_path = directory_ / "vamana_alt.index";
  for (const auto &[p, base] :
       std::vector<std::pair<fs::path, float>>{{src_path, 10.0F},
                                               {alt_path, 500.0F}}) {
    auto idx = IndexFactory::CreateAndInitIndex(*vamana_param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(p), {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = make_row(id, base);
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, idx->flush());
    ASSERT_EQ(0, idx->close());
  }

  auto source = IndexFactory::CreateAndInitIndex(*vamana_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, false, true}));

  const fs::path blocker = directory_ / "ivf_vamana_blocker";
  ASSERT_TRUE(fs::create_directory(blocker));
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build();
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(blocker),
                            {mmap, true}));
  EXPECT_NE(0, target->merge({source}, {}));
  EXPECT_FALSE(target->is_trained());

  // Reopening an already-open Vamana index must fail without invalidating the
  // live open session or breaking pending deferred IVF dump().
  EXPECT_NE(0, source->open(ailego::FileHelper::PathToUtf8(alt_path),
                            {mmap, false, true}));
  {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, source->fetch(0u, &fetched));
    const auto row = make_row(0u, 10.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                          sizeof(row)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  }

  ASSERT_TRUE(fs::remove(blocker));
  ASSERT_EQ(0, target->train());
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(kCount, target->get_doc_count());
  {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(0u, &fetched));
    const auto row = make_row(0u, 10.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                          sizeof(row)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  }
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       FlatReopenAllocationFailurePreservesLiveStorageAndAllowsFlushAndClose) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();

  const fs::path alt_path = directory_ / "flat_alt.index";
  {
    auto alt = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, alt);
    ASSERT_EQ(0, alt->open(ailego::FileHelper::PathToUtf8(alt_path),
                           {mmap, true}));
    const auto row = make_row(0u, 500.0F);
    ASSERT_EQ(0, alt->add(VectorData{DenseVector{row.data()}}, 0u));
    ASSERT_EQ(0, alt->flush());
    ASSERT_EQ(0, alt->close());
  }

  const fs::path live_path = directory_ / "flat_live.index";
  auto live = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, live);
  ASSERT_EQ(0, live->open(ailego::FileHelper::PathToUtf8(live_path),
                          {mmap, true}));
  for (uint32_t id = 0; id < 4; ++id) {
    const auto row = make_row(id, 10.0F);
    ASSERT_EQ(0, live->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, live->flush());

  // Inject std::bad_alloc at each allocation site during reopen (covering
  // open-session allocation, Params/IndexMeta copies, and pipeline setup).
  const std::string alt_utf8 = ailego::FileHelper::PathToUtf8(alt_path);
  uint32_t next_id = 4;
  size_t injected_failures = 0;
  size_t no_memory_failures = 0;
  for (int skip = 0; skip < 12; ++skip) {
    SCOPED_TRACE(skip);
    int ret = 0;
    bool triggered = false;
    {
      ScopedNewFailure fail(skip);
      ret = live->open(alt_utf8, {mmap, false, true});
      triggered = fail.triggered();
    }
    if (!triggered) break;
    ++injected_failures;
    if (ret == core::IndexError_NoMemory) ++no_memory_failures;
    EXPECT_TRUE(ret == core::IndexError_NoMemory ||
                ret == core::IndexError_Runtime)
        << "ret=" << ret;

    // Live storage_ must remain intact: fetch, add, and flush must all succeed.
    VectorDataBuffer fetched;
    ASSERT_EQ(0, live->fetch(0u, &fetched));
    const auto row0 = make_row(0u, 10.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(row0.data()),
                          sizeof(row0)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

    const auto new_row = make_row(next_id, 10.0F);
    ASSERT_EQ(0, live->add(VectorData{DenseVector{new_row.data()}}, next_id));
    ASSERT_EQ(0, live->flush());
    ++next_id;
  }
  EXPECT_GT(injected_failures, 0u);
  EXPECT_GT(no_memory_failures, 0u);
  ASSERT_EQ(0, live->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(live_path),
                              {mmap, false, true}));
  EXPECT_EQ(next_id, reopened->get_doc_count());
  ASSERT_EQ(0, reopened->close());
}

TEST_F(SharedBuildInputTest,
       IvfMmapMergeNonConsecutiveKeysHonorsKeyTableBudget) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kCount = 32768;
  // 32768 non-consecutive uint32_t keys need 128 KiB (120 KiB when 1/16 rows
  // are filtered). 96 KiB must reject sparse cases with NoMemory rather than
  // bypassing MemoryLimitPool into retain_stable_data(), while 192 KiB fits
  // the budgeted ordinal key table and succeeds without stable fallback.
  constexpr size_t kTightBudget = 96UL << 10;
  constexpr size_t kFittingBudget = 192UL << 10;

  auto make_row = [](uint32_t i) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(i + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = static_cast<float>((i % 97) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  struct MergeCase {
    const char *tag;
    bool consecutive;
    bool filter_every_16th;
  };
  const std::vector<MergeCase> merge_cases = {
      {"dense", true, false},
      {"sparse", false, false},
      {"sparse_filtered", false, true},
  };
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);
  for (const auto &mc : merge_cases) {
    SCOPED_TRACE(mc.tag);
    const auto src_path =
        directory_ / (std::string("mmap_keys_src_") + mc.tag + ".flat");
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                              {mmap, true}));
    auto streamer = source->index_searcher();
    ASSERT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    std::vector<uint32_t> kept_ordinals;
    kept_ordinals.reserve(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
      const uint64_t key = mc.consecutive ? static_cast<uint64_t>(i)
                                          : static_cast<uint64_t>(i) * 2;
      const auto row = make_row(i);
      ASSERT_EQ(0, streamer->add_impl(key, row.data(), qmeta, ctx));
      if (!mc.filter_every_16th || (i % 16 != 0)) {
        kept_ordinals.push_back(i);
      }
    }
    ASSERT_EQ(0, source->flush());
    ASSERT_EQ(kCount, source->get_doc_count());

    IndexFilter filter;
    if (mc.filter_every_16th) {
      filter.set([](uint64_t key) { return (key / 2) % 16 == 0; });
    }
    const uint32_t expected_count = static_cast<uint32_t>(kept_ordinals.size());
    const auto dst_path =
        directory_ / (std::string("mmap_keys_dst_") + mc.tag + ".ivf");
    if (!mc.consecutive) {
      // Under 96 KiB remaining budget, sparse keys must fail with NoMemory and
      // never bypass MemoryLimitPool via retain_stable_data().
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

      ScopedLogCapture logs;
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, true}));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, filter));
      EXPECT_FALSE(logs.contains("Using stable source vectors for IVF"));
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }
    {
      const size_t budget = mc.consecutive ? kTightBudget : kFittingBudget;
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_GT(pool.capacity(), pool.used() + budget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - budget));

      ScopedLogCapture logs;
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, filter));
      EXPECT_FALSE(logs.contains("Using stable source vectors for IVF"));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(expected_count, target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(expected_count, reopened->get_doc_count());
    // Merged output assigns compact doc IDs 0..expected_count-1 in source order.
    for (uint32_t out_id : {0u, 1u, 2u, expected_count / 2, expected_count - 2,
                            expected_count - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "doc_id=" << out_id;
      const auto row = make_row(kept_ordinals[out_id]);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                            sizeof(row)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }
}

TEST_F(SharedBuildInputTest,
       FlatAndHnswSameFileReopenFlushesAndPreservesAcceptedVectors) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 4;
  const std::array<float, kDimension> row0 = {1.0F, 2.0F, 3.0F, 4.0F};
  const std::array<float, kDimension> row1 = {5.0F, 6.0F, 7.0F, 8.0F};
  const std::string expected0(reinterpret_cast<const char *>(row0.data()),
                              sizeof(row0));
  const std::string expected1(reinterpret_cast<const char *>(row1.data()),
                              sizeof(row1));

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .build();
  const auto hnsw_param = HNSWIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .with_m(8)
                              .with_ef_construction(16)
                              .build();

  struct Case {
    const char *name;
    BaseIndexParam::Pointer param;
    StorageOptions::StorageType storage;
  };
  const std::vector<Case> cases = {
      {"flat_bp", flat_param, StorageOptions::StorageType::kBufferPool},
      {"flat_mmap", flat_param, StorageOptions::StorageType::kMMAP},
      {"hnsw_bp", hnsw_param, StorageOptions::StorageType::kBufferPool},
      {"hnsw_mmap", hnsw_param, StorageOptions::StorageType::kMMAP},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    // 1. Read-only reopen of the same file (without calling flush() first).
    {
      const fs::path path = directory_ / (std::string(c.name) + "_ro.index");
      auto idx = IndexFactory::CreateAndInitIndex(*c.param);
      ASSERT_NE(nullptr, idx);
      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                             {c.storage, true, false}));
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row0.data()}}, 0));

#if !defined(_WIN32) && !defined(_WIN64)
      // Also exercise file-identity matching through a symlink alias.
      const fs::path alias = directory_ / (std::string(c.name) + "_ro.link");
      std::error_code ec;
      fs::create_symlink(path.filename(), alias, ec);
      const fs::path reopen_path = ec ? path : alias;
#else
      const fs::path reopen_path = path;
#endif
      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(reopen_path),
                             {c.storage, false, true}));
      ASSERT_EQ(1u, idx->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(0, &fetched));
      EXPECT_EQ(expected0,
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, idx->close());
    }

    // 2. Writable reopen of the same file (without flush()), append ID 1,
    // close, and verify both ID 0 and ID 1 from an independent handle.
    {
      const fs::path path = directory_ / (std::string(c.name) + "_rw.index");
      auto idx = IndexFactory::CreateAndInitIndex(*c.param);
      ASSERT_NE(nullptr, idx);
      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                             {c.storage, true, false}));
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row0.data()}}, 0));

      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                             {c.storage, false, false}));
      ASSERT_EQ(1u, idx->get_doc_count());
      {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, idx->fetch(0, &fetched));
        EXPECT_EQ(expected0,
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row1.data()}}, 1));
      ASSERT_EQ(2u, idx->get_doc_count());
      ASSERT_EQ(0, idx->close());

      auto verify = IndexFactory::CreateAndInitIndex(*c.param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(path),
                                {c.storage, false, true}));
      ASSERT_EQ(2u, verify->get_doc_count());
      VectorDataBuffer fetched0;
      ASSERT_EQ(0, verify->fetch(0, &fetched0));
      EXPECT_EQ(expected0,
                std::get<DenseVectorBuffer>(fetched0.vector_buffer).data);
      VectorDataBuffer fetched1;
      ASSERT_EQ(0, verify->fetch(1, &fetched1));
      EXPECT_EQ(expected1,
                std::get<DenseVectorBuffer>(fetched1.vector_buffer).data);
      ASSERT_EQ(0, verify->close());
    }
  }
}

TEST_F(SharedBuildInputTest, HnswRabitqDocCountBeforeOpenAndAfterCloseReturnsZero) {
  using namespace core_interface;
  constexpr size_t kDimension = 64;
  constexpr uint32_t kSeedCount = 16;

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(
                                directory_ / "rabitq_seed.flat"),
                            {StorageOptions::StorageType::kMMAP, true}));
  auto make_vec = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id + 1) + static_cast<float>(d) * 0.125F;
    }
    return row;
  };
  for (uint32_t i = 0; i < kSeedCount; ++i) {
    const auto row = make_vec(i);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
  }
  auto provider = source->create_index_provider();
  ASSERT_NE(nullptr, provider);

  core::IndexMeta meta(core::IndexMeta::DataType::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto converter = core::IndexFactory::CreateConverter("RabitqConverter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(meta, ailego::Params()));
  ASSERT_EQ(0, converter->train(provider));
  core::IndexReformer::Pointer reformer;
  ASSERT_EQ(0, converter->to_reformer(&reformer));
  ASSERT_NE(nullptr, reformer);

  auto param = HNSWRabitqIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .with_ef_construction(32)
                   .with_provider(provider)
                   .with_reformer(reformer)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);

  // Before open(): must return 0 without crashing.
  EXPECT_EQ(0u, index->get_doc_count());

  const auto path = directory_ / "hnsw_rabitq_count.index";
  ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(path),
                           {StorageOptions::StorageType::kMMAP, true}));
  EXPECT_EQ(0u, index->get_doc_count());
  for (uint32_t i = 0; i < 4; ++i) {
    const auto row = make_vec(i);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
  }
  EXPECT_EQ(4u, index->get_doc_count());
  ASSERT_EQ(0, index->close());

  // After close(): must return 0 without crashing.
  EXPECT_EQ(0u, index->get_doc_count());
  ASSERT_EQ(0, source->close());
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, StagedPublishPreservesGroupOwnershipAndMode) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 24;

  // Determine a supplementary group distinct from a newly created file's GID.
  const fs::path probe_path = directory_ / "gid_probe";
  {
    std::ofstream probe(probe_path);
    ASSERT_TRUE(probe.good());
  }
  struct stat probe_st {};
  ASSERT_EQ(0, ::stat(probe_path.c_str(), &probe_st));
  fs::remove(probe_path);

  const int ngroups = ::getgroups(0, nullptr);
  gid_t alt_gid = probe_st.st_gid;
  if (ngroups > 0) {
    std::vector<gid_t> groups(static_cast<size_t>(ngroups));
    const int n = ::getgroups(ngroups, groups.data());
    for (int i = 0; i < n; ++i) {
      if (groups[i] != probe_st.st_gid) {
        alt_gid = groups[i];
        break;
      }
    }
  }
  if (alt_gid == probe_st.st_gid) {
    GTEST_SKIP() << "Process has no distinct supplementary group for GID test";
  }

  auto make_row = [](uint32_t id, float offset) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = offset + static_cast<float>(id + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  struct TargetSpec {
    const char *name;
    BaseIndexParam::Pointer param;
  };
  const std::vector<TargetSpec> specs = {
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(2)
                  .with_n_iters(2)
                  .build()},
      {"diskann", DiskAnnIndexParamBuilder()
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_dimension(kDimension)
                      .with_max_degree(8)
                      .with_list_size(16)
                      .with_pq_chunk_num(4)
                      .build()},
  };

  for (const auto &spec : specs) {
    SCOPED_TRACE(spec.name);
    const fs::path target_path =
        directory_ / (std::string("gid_") + spec.name + ".index");
    const std::string target_utf8 =
        ailego::FileHelper::PathToUtf8(target_path);

    // Create initial index and assign distinct GID + 0640 mode.
    {
      auto initial = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, initial);
      ASSERT_EQ(0, initial->open(target_utf8,
                                 {StorageOptions::StorageType::kBufferPool,
                                  true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i, 0.0F);
        ASSERT_EQ(0, initial->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, initial->train());
      ASSERT_EQ(0, initial->close());
    }
    if (::chown(target_path.c_str(), static_cast<uid_t>(-1), alt_gid) != 0) {
      GTEST_SKIP() << "chown to supplementary group rejected by filesystem";
    }
    ASSERT_EQ(0, ::chmod(target_path.c_str(), 0640));
    struct stat before_st {};
    ASSERT_EQ(0, ::stat(target_path.c_str(), &before_st));
    ASSERT_EQ(alt_gid, before_st.st_gid);
    ASSERT_EQ(mode_t{0640}, before_st.st_mode & 0777);

    // Overwrite via BufferPool direct build (staged publish path).
    auto overwrite = IndexFactory::CreateAndInitIndex(*spec.param);
    ASSERT_NE(nullptr, overwrite);
    ASSERT_EQ(0, overwrite->open(target_utf8,
                                 {StorageOptions::StorageType::kBufferPool,
                                  true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 100.0F);
      ASSERT_EQ(0, overwrite->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, overwrite->train());
    ASSERT_EQ(0, overwrite->close());

    struct stat after_st {};
    ASSERT_EQ(0, ::stat(target_path.c_str(), &after_st));
    EXPECT_EQ(alt_gid, after_st.st_gid);
    EXPECT_EQ(mode_t{0640}, after_st.st_mode & 0777);
  }
}

TEST_F(SharedBuildInputTest, BufferedInputPrivateTempDescriptorsSetCloseOnExec) {
  using namespace core_interface;
  constexpr size_t kDimension = 16;

  auto list_open_fds = []() {
    std::vector<int> fds;
    for (int fd = 3; fd < 512; ++fd) {
      if (::fcntl(fd, F_GETFD) != -1) {
        fds.push_back(fd);
      }
    }
    return fds;
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .with_n_iters(2)
                       .build();
  const auto target_path = directory_ / "cloexec_temp.ivf";
  auto index = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(target_path),
                           {StorageOptions::StorageType::kBufferPool, true}));

  const auto before_fds = list_open_fds();
  std::array<float, kDimension> row{};
  row.fill(1.0F);
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));

  const auto after_fds = list_open_fds();
  std::vector<int> newly_opened;
  for (int fd : after_fds) {
    if (std::find(before_fds.begin(), before_fds.end(), fd) ==
        before_fds.end()) {
      newly_opened.push_back(fd);
      const int flags = ::fcntl(fd, F_GETFD);
      ASSERT_NE(-1, flags) << "fd=" << fd;
      EXPECT_NE(0, flags & FD_CLOEXEC) << "fd=" << fd << " missing FD_CLOEXEC";
    }
  }
  EXPECT_GE(newly_opened.size(), 2u);

  ASSERT_EQ(0, index->close());
  for (int fd : newly_opened) {
    EXPECT_EQ(-1, ::fcntl(fd, F_GETFD)) << "fd=" << fd << " leaked after close";
  }
}
#endif

TEST_F(SharedBuildInputTest,
       HnswFirstOpenPathAllocationFailureLeavesIndexClosedAndRetryable) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 4;
  const std::array<float, kDimension> row0 = {3.0F, 4.0F, 5.0F, 6.0F};
  const std::string expected0(reinterpret_cast<const char *>(row0.data()),
                              sizeof(row0));

  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_m(8)
                        .with_ef_construction(16)
                        .build();

  // Make the file path long enough to exceed std::string SSO on all platforms.
  const fs::path long_path =
      directory_ /
      "hnsw_first_open_long_path_to_force_heap_allocation_0123456789abcdef.idx";
  const std::string long_utf8 = ailego::FileHelper::PathToUtf8(long_path);
  {
    auto seed = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_NE(nullptr, seed);
    ASSERT_EQ(0, seed->open(long_utf8,
                            {StorageOptions::StorageType::kBufferPool, true}));
    ASSERT_EQ(0, seed->add(VectorData{DenseVector{row0.data()}}, 0));
    ASSERT_EQ(0, seed->close());
  }

  // Sweep early allocation failure points on first-time open (including
  // next_file_path copy before open_with_session) and verify none leave a
  // partially opened index when open() returns an error.
  int no_memory_failures = 0;
  for (int fail_at = 0; fail_at < 6; ++fail_at) {
    auto index = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_NE(nullptr, index);
    int open_ret = 0;
    {
      ScopedNewFailure fail_new(fail_at);
      open_ret = index->open(
          long_utf8, {StorageOptions::StorageType::kBufferPool, false, true});
    }
    if (open_ret == 0) {
      ASSERT_EQ(0, index->close());
      break;
    }
    if (open_ret == core::IndexError_NoMemory) {
      ++no_memory_failures;
    }
    VectorDataBuffer fetched;
    EXPECT_NE(0, index->fetch(0, &fetched)) << "fail_at=" << fail_at;

    // After fault clears, the same object can open and serve reads cleanly.
    ASSERT_EQ(0, index->open(
                     long_utf8,
                     {StorageOptions::StorageType::kBufferPool, false, true}))
        << "fail_at=" << fail_at;
    ASSERT_EQ(0, index->fetch(0, &fetched));
    EXPECT_EQ(expected0,
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, index->close());
  }
  EXPECT_GT(no_memory_failures, 0);
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       IvfMmapStableBorrowEnforcesSourceSessionAndBudgetAcrossDeferredDump) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kCount = 128;
  constexpr uint32_t kOldCount = 8;

  auto make_row = [](uint32_t i, float offset) {
    std::array<float, kDimension> row;
    row[0] = offset + static_cast<float>(i + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = offset + static_cast<float>((i % 97) + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  // InnerProduct sets IVFBuilder's MIPS converter, so create_ordinal_reader()
  // is skipped (NotImplemented) and IVFBuilder legally borrows stable mmap
  // vectors via retain_stable_data() with budgeted pointer/key tables.
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kInnerProduct)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kInnerProduct)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  // Build one alternate mmap Flat file for the successful-reopen subcase.
  const fs::path alt_src_path = directory_ / "sparse_alt_source.flat";
  {
    auto alt = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, alt);
    ASSERT_EQ(0, alt->open(ailego::FileHelper::PathToUtf8(alt_src_path),
                           {mmap, true}));
    const auto row = make_row(0, 900.0F);
    ASSERT_EQ(0, alt->add(VectorData{DenseVector{row.data()}}, 0));
    ASSERT_EQ(0, alt->close());
  }

  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);
  enum class Action {
    kFailedReopen,
    kSuccessfulReopen,
    kExplicitClose,
    kAppendRow
  };
  for (Action action : {Action::kFailedReopen, Action::kSuccessfulReopen,
                        Action::kExplicitClose, Action::kAppendRow}) {
    SCOPED_TRACE(static_cast<int>(action));
    const fs::path case_dir =
        directory_ / ("sparse_session_" + std::to_string(static_cast<int>(action)));
    ASSERT_TRUE(fs::create_directories(case_dir));
    const fs::path dst_dir = case_dir / "out";
    ASSERT_TRUE(fs::create_directories(dst_dir));
    const fs::path src_path = case_dir / "source.flat";
    const fs::path dst_path = dst_dir / "target.ivf";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);

    // Pre-seed an existing readable target IVF index.
    {
      auto existing = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, existing);
      ASSERT_EQ(0, existing->open(dst_utf8, {mmap, true}));
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(i, 50000.0F);
        ASSERT_EQ(0, existing->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, existing->train());
      ASSERT_EQ(0, existing->close());
    }

    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                              {mmap, true}));
    auto streamer = source->index_searcher();
    ASSERT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 0.0F);
      ASSERT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2, row.data(),
                                      qmeta, ctx));
    }
    ASSERT_EQ(0, source->flush());
    ASSERT_EQ(kCount, source->get_doc_count());

    if (action == Action::kFailedReopen) {
      // Verify budgeted pointer/key tables (128 * 16 B = 2048 B) reject a
      // budget too small to hold them on the legal retain_stable_data() path.
      auto &pool = ailego::MemoryLimitPool::get_instance();
      constexpr size_t kTooSmallForBorrowedTables = 1024;
      ASSERT_GT(pool.capacity(), pool.used() + kTooSmallForBorrowedTables);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kTooSmallForBorrowedTables));
      auto tight_target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, tight_target);
      ASSERT_EQ(0, tight_target->open(dst_utf8, {mmap, true}));
      EXPECT_EQ(core::IndexError_NoMemory, tight_target->merge({source}, {}));
      EXPECT_FALSE(tight_target->is_trained());
      ASSERT_EQ(0, tight_target->close());
    }

    // Make dst_dir read-only so staged publish fails after IVFBuilder::build
    // finishes using the legal retain_stable_data() path.
    ASSERT_EQ(0, ::chmod(dst_dir.c_str(), 0555));
    auto restore_dir = ailego::ScopeGuard::Make(
        [&] { (void)::chmod(dst_dir.c_str(), 0755); });

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(dst_utf8, {mmap, true}));
    {
      ScopedLogCapture logs;
      EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
      EXPECT_TRUE(logs.contains("Using stable source vectors for IVF"));
      EXPECT_FALSE(target->is_trained());
    }
    ASSERT_EQ(0, ::chmod(dst_dir.c_str(), 0755));

    if (action == Action::kFailedReopen) {
      EXPECT_NE(0, source->open(ailego::FileHelper::PathToUtf8(
                                    case_dir / "missing.flat"),
                                {mmap, false, true}));
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      EXPECT_EQ(kCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      ASSERT_EQ(0, source->close());

      auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(dst_utf8, {mmap, false, true}));
      ASSERT_EQ(kCount, verify->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify->fetch(kCount - 1, &fetched));
      const auto expected = make_row(kCount - 1, 0.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify->close());
    } else {
      int expected_err = core::IndexError_NoReady;
      if (action == Action::kSuccessfulReopen) {
        ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(alt_src_path),
                                  {mmap, false, true}));
      } else if (action == Action::kExplicitClose) {
        ASSERT_EQ(0, source->close());
      } else {
        const auto extra = make_row(kCount, 0.0F);
        ASSERT_EQ(0, streamer->add_impl(static_cast<uint64_t>(kCount) * 2,
                                        extra.data(), qmeta, ctx));
        ASSERT_EQ(0, source->flush());
        ASSERT_EQ(kCount + 1, source->get_doc_count());
        expected_err = core::IndexError_Mismatch;
      }
      EXPECT_EQ(expected_err, target->train());
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
      if (action != Action::kExplicitClose) {
        ASSERT_EQ(0, source->close());
      }

      // Existing target must remain intact and readable with old rows.
      auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(dst_utf8, {mmap, false, true}));
      ASSERT_EQ(kOldCount, verify->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify->fetch(0, &fetched));
      const auto expected_old = make_row(0, 50000.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected_old.data()),
                            sizeof(expected_old)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify->close());
    }
  }
}
#endif

#if defined(ZVEC_TEST_MACOS_ACL)
TEST_F(SharedBuildInputTest, StagedPublishPreservesMacOsAcl) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 24;

  uuid_t user_uuid{};
  ASSERT_EQ(0, ::mbr_uid_to_uuid(::geteuid(), user_uuid));
  auto make_test_acl = [&]() -> acl_t {
    acl_t acl = ::acl_init(1);
    if (!acl) return nullptr;
    acl_entry_t entry = nullptr;
    if (::acl_create_entry(&acl, &entry) != 0) {
      ::acl_free(acl);
      return nullptr;
    }
    acl_permset_t perms = nullptr;
    if (::acl_set_tag_type(entry, ACL_EXTENDED_ALLOW) != 0 ||
        ::acl_set_qualifier(entry, user_uuid) != 0 ||
        ::acl_get_permset(entry, &perms) != 0 ||
        ::acl_add_perm(perms, ACL_READ_DATA) != 0 ||
        ::acl_set_permset(entry, perms) != 0) {
      ::acl_free(acl);
      return nullptr;
    }
    return acl;
  };
  auto acl_text = [](const fs::path &path) -> std::string {
    acl_t acl = ::acl_get_file(path.c_str(), ACL_TYPE_EXTENDED);
    if (!acl) return {};
    char *text = ::acl_to_text(acl, nullptr);
    std::string out = text ? text : "";
    if (text) ::acl_free(text);
    ::acl_free(acl);
    return out;
  };

  auto make_row = [](uint32_t id, float offset) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = offset + static_cast<float>(id + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(
                                directory_ / "acl_src.flat"),
                            {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = 0; i < kCount; ++i) {
    const auto row = make_row(i, 200.0F);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, source->flush());

  struct TargetSpec {
    const char *name;
    BaseIndexParam::Pointer param;
  };
  const std::vector<TargetSpec> specs = {
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(2)
                  .with_n_iters(2)
                  .build()},
      {"diskann", DiskAnnIndexParamBuilder()
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_dimension(kDimension)
                      .with_max_degree(8)
                      .with_list_size(16)
                      .with_pq_chunk_num(4)
                      .build()},
  };

  for (const auto &spec : specs) {
    SCOPED_TRACE(spec.name);
    const fs::path dst_path =
        directory_ / (std::string("acl_") + spec.name + ".index");
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);

    // Seed initial target and attach an explicit macOS extended ACL.
    {
      auto initial = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, initial);
      ASSERT_EQ(0, initial->open(
                       dst_utf8,
                       {StorageOptions::StorageType::kBufferPool, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i, 0.0F);
        ASSERT_EQ(0, initial->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, initial->train());
      ASSERT_EQ(0, initial->close());
    }

    acl_t acl = make_test_acl();
    ASSERT_NE(nullptr, acl);
    const int set_rc = ::acl_set_file(dst_path.c_str(), ACL_TYPE_EXTENDED, acl);
    ::acl_free(acl);
    if (set_rc != 0) {
      GTEST_SKIP() << "Filesystem does not support macOS extended ACLs";
    }
    const std::string before_acl = acl_text(dst_path);
    ASSERT_FALSE(before_acl.empty());

    // Overwrite via merge() (staged publish path).
    auto target = IndexFactory::CreateAndInitIndex(*spec.param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(dst_utf8,
                              {StorageOptions::StorageType::kBufferPool, true}));
    ASSERT_EQ(0, target->merge({source}, {}));
    ASSERT_EQ(0, target->close());

    EXPECT_EQ(before_acl, acl_text(dst_path));

    auto reopened = IndexFactory::CreateAndInitIndex(*spec.param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(
                     dst_utf8,
                     {StorageOptions::StorageType::kBufferPool, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(0, &fetched));
    const auto expected = make_row(0, 200.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, reopened->close());
  }
  ASSERT_EQ(0, source->close());
}
#endif

TEST_F(SharedBuildInputTest,
       IvfMergeStagedPublishAllocationFailureReturnsNoMemoryAndAllowsRetry) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kOldCount = 4;
  constexpr uint32_t kNewCount = 8;

  auto make_row = [](uint32_t id, float offset) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = offset + static_cast<float>(id + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(1)
                       .with_n_iters(1)
                       .build();

  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(
                                directory_ / "merge_oom_src.flat"),
                            {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = 0; i < kNewCount; ++i) {
    const auto row = make_row(i, 300.0F);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, source->flush());

  auto seed_target = [&](const fs::path &path) {
    const std::string utf8 = ailego::FileHelper::PathToUtf8(path);
    auto existing = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, existing);
    ASSERT_EQ(0, existing->open(utf8,
                                {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t i = 0; i < kOldCount; ++i) {
      const auto row = make_row(i, 10.0F);
      ASSERT_EQ(0, existing->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, existing->train());
    ASSERT_EQ(0, existing->close());
#if defined(__APPLE__)
    const std::string val(128, 'x');
    (void)::setxattr(path.c_str(), "user.zvec.merge_oom", val.data(),
                     val.size(), 0, 0);
#elif defined(__linux__)
    const std::string val(128, 'x');
    (void)::setxattr(path.c_str(), "user.zvec.merge_oom", val.data(),
                     val.size(), 0);
#endif
  };

  // Measure allocations up to staged->replace() (i.e. right after
  // ReadExtendedAttributes / ApplyExtendedAttributes inside
  // IVFIndex::merge() -> dump_and_open() -> PublishDumpedIndex()) so we inject
  // std::bad_alloc directly into the pre-commit publish path.
  const fs::path probe_dst = directory_ / "merge_oom_probe.ivf";
  seed_target(probe_dst);
  int replace_allocs = 0;
  {
    auto probe = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, probe);
    ASSERT_EQ(0, probe->open(ailego::FileHelper::PathToUtf8(probe_dst),
                             {StorageOptions::StorageType::kMMAP, true}));
    testing::staged_replace_failures() = 1;
    g_new_count = 0;
    EXPECT_EQ(core::IndexError_CreateFile, probe->merge({source}, {}));
    replace_allocs = g_new_count;
    testing::staged_replace_failures() = 0;
    ASSERT_EQ(0, probe->close());
  }
  ASSERT_GT(replace_allocs, 20);

  int pre_commit_retry_succeeded = 0;
  const int start_fail = std::max(0, replace_allocs - 15);
  for (int fail_at = start_fail; fail_at < replace_allocs; ++fail_at) {
    const fs::path dst_path =
        directory_ / ("merge_oom_" + std::to_string(fail_at) + ".ivf");
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);
    seed_target(dst_path);

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(dst_utf8,
                              {StorageOptions::StorageType::kMMAP, true}));
    int merge_ret = 0;
    ASSERT_NO_THROW({
      ScopedNewFailure fail_new(fail_at);
      merge_ret = target->merge({source}, {});
    }) << "fail_at=" << fail_at;

    if (merge_ret == 0) {
      ASSERT_EQ(0, target->close());
      continue;
    }
    EXPECT_FALSE(target->is_trained());

    // Pre-commit OOM must leave the existing target untouched and readable;
    // post-replace OOM during reopen leaves the complete new target on disk.
    bool preserved_old = false;
    {
      auto verify_disk = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, verify_disk);
      ASSERT_EQ(0, verify_disk->open(
                       dst_utf8,
                       {StorageOptions::StorageType::kMMAP, false, true}));
      const uint32_t disk_count = verify_disk->get_doc_count();
      ASSERT_TRUE(disk_count == kOldCount || disk_count == kNewCount)
          << "fail_at=" << fail_at << " disk_count=" << disk_count;
      preserved_old = (disk_count == kOldCount);
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify_disk->fetch(0, &fetched));
      const auto expected_disk =
          make_row(0, preserved_old ? 10.0F : 300.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected_disk.data()),
                            sizeof(expected_disk)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify_disk->close());
    }
    if (preserved_old) {
      EXPECT_EQ(core::IndexError_NoMemory, merge_ret) << "fail_at=" << fail_at;
    }

    // Retry via train() on the same object must publish/reopen the merge output.
    ASSERT_EQ(0, target->train()) << "fail_at=" << fail_at;
    if (preserved_old) {
      ++pre_commit_retry_succeeded;
    }
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(kNewCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());

    auto verify_new = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, verify_new);
    ASSERT_EQ(0, verify_new->open(
                     dst_utf8,
                     {StorageOptions::StorageType::kMMAP, false, true}));
    ASSERT_EQ(kNewCount, verify_new->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, verify_new->fetch(0, &fetched));
    const auto expected_new = make_row(0, 300.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected_new.data()),
                          sizeof(expected_new)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, verify_new->close());
  }
  EXPECT_GT(pre_commit_retry_succeeded, 0);
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       IvfMmapHighFilterRateSucceedsUnder25KBWithSingleFilterScan) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kTotalCount = 262144;
  constexpr uint32_t kStride = kTotalCount / 128;  // Keep exactly 128 rows.
  constexpr uint32_t kExpectedKept = 128;
  // Full 262,144-bit bitmap would need 32,768 B > 25,000 B. Sparse tracking
  // must fit well inside 25,000 B while evaluating the filter once per row.
  constexpr size_t kRemainingBudget = 25000;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 97) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const auto src_path = directory_ / "high_filter_25kb_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t id = 0; id < kTotalCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->flush());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();
  const auto dst_path = directory_ / "high_filter_25kb_dst.ivf";
  std::atomic<uint64_t> filter_calls{0};
  IndexFilter filter;
  filter.set([&](uint64_t key) {
    filter_calls.fetch_add(1, std::memory_order_relaxed);
    return (key % kStride) != 0;
  });

  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({source}, filter));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kExpectedKept, target->get_doc_count());
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(kTotalCount, filter_calls.load());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, false, true}));
  ASSERT_EQ(kExpectedKept, reopened->get_doc_count());
  for (uint32_t i = 0; i < kExpectedKept; ++i) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(i, &fetched)) << "out_id=" << i;
    const auto expected = make_row(i * kStride);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "out_id=" << i;
  }
  ASSERT_EQ(0, reopened->close());
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       RestrictiveUmaskAllowsPrivateBuildInputAndStagedPublish) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kCount = 64;

  const fs::path work_dir = directory_ / "umask_0200_case";
  ASSERT_TRUE(fs::create_directories(work_dir));
  const fs::path bp_dst = work_dir / "direct_bp.ivf";
  const fs::path mmap_src = work_dir / "src.flat";
  const fs::path mmap_dst = work_dir / "overwrite_mmap.ivf";

  auto make_row = [](uint32_t id, float offset) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = offset + static_cast<float>(id + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .with_n_iters(2)
                       .build();

  // Prepare an existing readable IVF target and mmap Flat source before fork.
  {
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, src);
    ASSERT_EQ(0, src->open(ailego::FileHelper::PathToUtf8(mmap_src),
                           {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 500.0F);
      ASSERT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, src->close());

    auto existing = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, existing);
    ASSERT_EQ(0, existing->open(ailego::FileHelper::PathToUtf8(mmap_dst),
                                {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t i = 0; i < 8; ++i) {
      const auto row = make_row(i, 0.0F);
      ASSERT_EQ(0, existing->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, existing->train());
    ASSERT_EQ(0, existing->close());
  }

  const pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    ::umask(0200);
    // 1. Buffer Pool direct build: first add() creates private staging dir/file.
    auto direct = IndexFactory::CreateAndInitIndex(*ivf_param);
    if (!direct ||
        direct->open(ailego::FileHelper::PathToUtf8(bp_dst),
                     {StorageOptions::StorageType::kBufferPool, true}) != 0) {
      _exit(10);
    }
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 100.0F);
      if (direct->add(VectorData{DenseVector{row.data()}}, i) != 0) {
        _exit(11);
      }
    }
    if (direct->train() != 0 || direct->close() != 0) {
      _exit(12);
    }

    // 2. mmap IVF merge overwriting an existing target via StagedPath.
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    if (!src ||
        src->open(ailego::FileHelper::PathToUtf8(mmap_src),
                  {StorageOptions::StorageType::kMMAP, false, true}) != 0) {
      _exit(20);
    }
    auto merged = IndexFactory::CreateAndInitIndex(*ivf_param);
    if (!merged ||
        merged->open(ailego::FileHelper::PathToUtf8(mmap_dst),
                     {StorageOptions::StorageType::kMMAP, true}) != 0) {
      _exit(21);
    }
    if (merged->merge({src}, {}) != 0 || merged->close() != 0 ||
        src->close() != 0) {
      _exit(22);
    }
    _exit(0);
  }

  int child_status = 0;
  ASSERT_EQ(pid, ::waitpid(pid, &child_status, 0));
  ASSERT_TRUE(WIFEXITED(child_status));
  ASSERT_EQ(0, WEXITSTATUS(child_status));

  // Verify both outputs and ensure no leftover private staging directories.
  for (const auto &entry : fs::directory_iterator(work_dir)) {
    const std::string name = entry.path().filename().string();
    EXPECT_EQ(std::string::npos, name.find(".zvec-create-")) << name;
    EXPECT_EQ(std::string::npos, name.find(".zvec-buffer-build-")) << name;
  }

  auto verify_index = [&](const fs::path &path, float offset) {
    auto idx = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                           {StorageOptions::StorageType::kMMAP, false, true}));
    ASSERT_EQ(kCount, idx->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, idx->fetch(0, &fetched));
    const auto expected = make_row(0, offset);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, idx->close());
  };
  verify_index(bp_dst, 100.0F);
  verify_index(mmap_dst, 500.0F);
}

TEST_F(SharedBuildInputTest,
       DanglingSymlinkRespectsMissingVsExistingTargetParentDirectory) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 24;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  struct TargetSpec {
    const char *name;
    BaseIndexParam::Pointer param;
  };
  const std::vector<TargetSpec> specs = {
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(2)
                  .with_n_iters(2)
                  .build()},
      {"diskann", DiskAnnIndexParamBuilder()
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_dimension(kDimension)
                      .with_max_degree(8)
                      .with_list_size(16)
                      .with_pq_chunk_num(4)
                      .build()},
  };

  for (const auto &spec : specs) {
    SCOPED_TRACE(spec.name);
    const fs::path case_dir =
        directory_ / (std::string("dangling_parent_") + spec.name);
    ASSERT_TRUE(fs::create_directories(case_dir));

    // 1. Dangling symlink pointing into a MISSING parent directory must fail
    // with CreateFile without creating the missing directory or deleting link.
    {
      const fs::path missing_dir = fs::absolute(case_dir / "missing_mount");
      const fs::path missing_target = missing_dir / "real.index";
      const fs::path link_path = case_dir / "missing_link.index";
      fs::create_symlink(missing_target, link_path);
      ASSERT_TRUE(fs::is_symlink(link_path));
      ASSERT_FALSE(fs::exists(missing_dir));

      auto idx = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, idx);
      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(link_path),
                             {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i);
        ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, i));
      }
      EXPECT_EQ(core::IndexError_CreateFile, idx->train());
      EXPECT_FALSE(idx->is_trained());
      EXPECT_FALSE(fs::exists(missing_dir));
      EXPECT_TRUE(fs::is_symlink(link_path));
      ASSERT_EQ(0, idx->close());
    }

    // 2. Dangling symlink whose target parent directory EXISTS must succeed,
    // creating the target file while keeping the symlink intact.
    {
      const fs::path existing_dir = fs::absolute(case_dir / "existing_dir");
      ASSERT_TRUE(fs::create_directories(existing_dir));
      const fs::path real_target = existing_dir / "real.index";
      const fs::path link_path = case_dir / "valid_link.index";
      fs::create_symlink(real_target, link_path);
      ASSERT_TRUE(fs::is_symlink(link_path));
      ASSERT_FALSE(fs::exists(real_target));

      auto idx = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, idx);
      ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(link_path),
                             {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i);
        ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, idx->train());
      EXPECT_TRUE(idx->is_trained());
      EXPECT_TRUE(fs::is_symlink(link_path));
      EXPECT_TRUE(fs::is_regular_file(real_target));
      ASSERT_EQ(0, idx->close());

      auto reopened = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(
                       ailego::FileHelper::PathToUtf8(link_path),
                       {StorageOptions::StorageType::kMMAP, false, true}));
      ASSERT_EQ(kCount, reopened->get_doc_count());
      ASSERT_EQ(0, reopened->close());
    }
  }
}

TEST_F(SharedBuildInputTest,
       SetgidParentDirectoryPreservesGroupOnCreateNewIndex) {
  using namespace core_interface;
  namespace fs = std::filesystem;

  // Find a supplementary group distinct from a newly created file's default GID.
  const fs::path default_probe = directory_ / "default_gid_probe";
  {
    std::ofstream out(default_probe);
    ASSERT_TRUE(out.good());
  }
  struct stat default_st {};
  ASSERT_EQ(0, ::stat(default_probe.c_str(), &default_st));
  fs::remove(default_probe);

  const fs::path setgid_dir = directory_ / "setgid_parent";
  ASSERT_TRUE(fs::create_directories(setgid_dir));

  gid_t alt_gid = default_st.st_gid;
  const int ngroups = ::getgroups(0, nullptr);
  if (ngroups > 0) {
    std::vector<gid_t> groups(static_cast<size_t>(ngroups));
    const int n = ::getgroups(ngroups, groups.data());
    for (int i = 0; i < n; ++i) {
      if (groups[i] != default_st.st_gid &&
          ::chown(setgid_dir.c_str(), static_cast<uid_t>(-1), groups[i]) == 0) {
        alt_gid = groups[i];
        break;
      }
    }
  }
  if (alt_gid == default_st.st_gid) {
    GTEST_SKIP() << "Process has no distinct supplementary group to chown";
  }

  // Attempt to enable S_ISGID on setgid_dir (required for group inheritance on
  // Linux; on macOS BSD semantics inherit parent GID even when sandbox policy
  // disallows setting S_ISGID).
  const bool chmod_setgid_ok =
      (::chmod(setgid_dir.c_str(), S_ISGID | 0755) == 0);
  struct stat parent_st {};
  ASSERT_EQ(0, ::stat(setgid_dir.c_str(), &parent_st));
  ASSERT_EQ(alt_gid, parent_st.st_gid);
  const bool parent_has_setgid =
      chmod_setgid_ok && ((parent_st.st_mode & S_ISGID) != 0);

  // Check whether a direct file in setgid_dir inherits alt_gid.
  bool direct_file_inherits_gid = false;
  {
    const fs::path file_probe = setgid_dir / "direct_file_probe";
    {
      std::ofstream out(file_probe);
      ASSERT_TRUE(out.good());
    }
    struct stat file_probe_st {};
    ASSERT_EQ(0, ::stat(file_probe.c_str(), &file_probe_st));
    direct_file_inherits_gid = (file_probe_st.st_gid == alt_gid);
    fs::remove(file_probe);
  }
  if (!parent_has_setgid && !direct_file_inherits_gid) {
    GTEST_SKIP() << "Filesystem/environment does not support setgid or parent "
                    "GID inheritance";
  }

  // Probe whether this OS/FS propagates S_ISGID to subdirectories created via
  // mkdir() (Linux ext4/tmpfs does; BSD/macOS inherits GID directly).
  bool os_propagates_setgid = false;
  {
    const fs::path probe = setgid_dir / "mkdir_probe";
    ASSERT_EQ(0, ::mkdir(probe.c_str(), S_IRWXU));
    struct stat probe_st {};
    ASSERT_EQ(0, ::stat(probe.c_str(), &probe_st));
    os_propagates_setgid = (probe_st.st_mode & S_ISGID) != 0;
    ASSERT_EQ(0, ::rmdir(probe.c_str()));
  }

  // Direct check: StagedPath must preserve inherited S_ISGID and group on its
  // private staging directory so files created inside inherit alt_gid.
  {
    ailego::StagedPath staged;
    ASSERT_TRUE(
        staged.prepare_in_directory(ailego::FileHelper::PathToUtf8(setgid_dir)));
    const fs::path staging_dir =
        ailego::FileHelper::PathFromUtf8(staged.path()).parent_path();
    struct stat staged_st {};
    ASSERT_EQ(0, ::stat(staging_dir.c_str(), &staged_st));
    EXPECT_EQ(alt_gid, staged_st.st_gid);
    EXPECT_EQ(static_cast<mode_t>(S_IRWXU), staged_st.st_mode & S_IRWXU);
    if (os_propagates_setgid) {
      EXPECT_NE(0u, staged_st.st_mode & S_ISGID);
    }
  }

  // End-to-end: creating new Flat indexes with MMapFileStorage and
  // BufferStorage inside the setgid directory must preserve alt_gid.
  constexpr size_t kDimension = 8;
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const std::array<float, kDimension> row{1.0F, 2.0F, 3.0F, 4.0F,
                                          5.0F, 6.0F, 7.0F, 8.0F};
  for (auto storage_type : {StorageOptions::StorageType::kMMAP,
                            StorageOptions::StorageType::kBufferPool}) {
    const std::string tag =
        storage_type == StorageOptions::StorageType::kMMAP ? "mmap" : "bp";
    SCOPED_TRACE(tag);
    const fs::path idx_path = setgid_dir / ("flat_new_" + tag + ".index");
    auto idx = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(idx_path),
                           {storage_type, true}));
    ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, 0));
    ASSERT_EQ(0, idx->close());

    struct stat file_st {};
    ASSERT_EQ(0, ::stat(idx_path.c_str(), &file_st));
    EXPECT_EQ(alt_gid, file_st.st_gid);
  }
}
#endif

TEST_F(SharedBuildInputTest,
       IvfMmapChunkedFilterPromotionSucceedsUnderTightBudget) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kTotalCount = 262144;
  // A flat 262,144-bit bitmap is 32,768 B; chunked per-block sparse->bitmap
  // promotion must keep peak dual-representation memory well inside 39,500 B
  // across sparse, mixed, and full-bitmap kept counts.
  constexpr size_t kRemainingBudget = 39500;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 113) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const auto src_path = directory_ / "sparse_promote_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t id = 0; id < kTotalCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->flush());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  struct CaseSpec {
    const char *tag;
    uint32_t kept_count;
    uint32_t stride;
  };
  const std::vector<CaseSpec> cases = {
      {"spread_1025", 1025u, kTotalCount / 1025u},
      {"spread_2048", 2048u, kTotalCount / 2048u},
      {"spread_2049", 2049u, kTotalCount / 2049u},
      {"spread_8192", 8192u, kTotalCount / 8192u},
      // 1,024 kept per 16,384-row chunk forces every chunk to promote to bitmap.
      {"all_bitmap_16384", 16384u, kTotalCount / 16384u},
      // First 8,192 rows kept (chunk 0 bitmap, remaining chunks empty sparse).
      {"clustered_8192", 8192u, 1u},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(c.tag);
    ASSERT_LE(static_cast<uint64_t>(c.kept_count - 1) * c.stride,
              static_cast<uint64_t>(kTotalCount - 1));
    const auto dst_path =
        directory_ / (std::string("chunked_filter_") + c.tag + ".ivf");
    std::atomic<uint64_t> filter_calls{0};
    IndexFilter filter;
    filter.set([&, kept_count = c.kept_count, stride = c.stride](uint64_t key) {
      filter_calls.fetch_add(1, std::memory_order_relaxed);
      return !(key < static_cast<uint64_t>(kept_count) * stride &&
               (key % stride) == 0);
    });

    {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kRemainingBudget));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, filter));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(c.kept_count, target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(kTotalCount, filter_calls.load());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(c.kept_count, reopened->get_doc_count());
    for (uint32_t i = 0; i < c.kept_count; ++i) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(i, &fetched)) << "out_id=" << i;
      const auto expected = make_row(i * c.stride);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
          << "out_id=" << i;
    }
    ASSERT_EQ(0, reopened->close());
  }
  // Also verify tight 5,000 B budget on 262,144 rows keeping first 513 rows
  // (and 513 spread rows), ensuring flat sparse doubling does not exhaust the
  // 5,000 B budget at item #257 before switching to non-empty chunks.
  {
    constexpr size_t kFiveKbBudget = 5000;
    const std::vector<CaseSpec> five_kb_cases = {
        {"first_513_5kb", 513u, 1u},
        {"spread_513_5kb", 513u, kTotalCount / 513u},
    };
    for (const auto &c : five_kb_cases) {
      SCOPED_TRACE(c.tag);
      const auto dst_path =
          directory_ / (std::string("chunked_filter_") + c.tag + ".ivf");
      std::atomic<uint64_t> filter_calls{0};
      IndexFilter filter;
      filter.set(
          [&, kept_count = c.kept_count, stride = c.stride](uint64_t key) {
            filter_calls.fetch_add(1, std::memory_order_relaxed);
            return !(key < static_cast<uint64_t>(kept_count) * stride &&
                     (key % stride) == 0);
          });

      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + kFiveKbBudget);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(
            filler.add(pool.capacity() - pool.used() - kFiveKbBudget));

        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                  {mmap, true}));
        ASSERT_EQ(0, target->merge({source}, filter))
            << "filter_calls=" << filter_calls.load();
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(c.kept_count, target->get_doc_count());
        ASSERT_EQ(0, target->close());
      }
      EXPECT_EQ(kTotalCount, filter_calls.load());

      auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                  {mmap, false, true}));
      ASSERT_EQ(c.kept_count, reopened->get_doc_count());
      for (uint32_t i = 0; i < c.kept_count; ++i) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(i, &fetched)) << "out_id=" << i;
        const auto expected = make_row(i * c.stride);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                              sizeof(expected)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
            << "out_id=" << i;
      }
      ASSERT_EQ(0, reopened->close());
    }
  }
  // Verify exact 256 kept per 16,384-row chunk (4,096 kept across 16 chunks)
  // stays in packed 16-bit sparse pages (8,192 B payload) and fits inside a
  // tight 12,000 B budget, plus near-100% kept across all 16 chunks under
  // 5,000 B via merged kAllKept and kFilteredSparse blocks.
  {
    struct PredCase {
      const char *tag;
      size_t budget;
      uint32_t expected_kept;
      std::function<bool(uint64_t)> keep_pred;
      std::vector<std::pair<uint32_t, uint32_t>> samples;  // {out_id, src_id}
    };
    const std::vector<PredCase> pred_cases = {
        {"256_per_chunk_contiguous_12kb",
         12000u,
         16u * 256u,
         [](uint64_t key) { return (key % 16384u) < 256u; },
         {{0u, 0u},
          {255u, 255u},
          {256u, 16384u},
          {2048u, 8u * 16384u},
          {4095u, 15u * 16384u + 255u}}},
        {"256_per_chunk_scattered_12kb",
         12000u,
         16u * 256u,
         [](uint64_t key) { return (key % 64u) == 0u; },
         {{0u, 0u},
          {255u, 255u * 64u},
          {256u, 16384u},
          {2048u, 8u * 16384u},
          {4095u, 15u * 16384u + 255u * 64u}}},
        {"near_all_kept_1_drop_per_chunk_5kb",
         5000u,
         kTotalCount - 16u,
         [](uint64_t key) { return (key % 16384u) != 300u; },
         {{0u, 0u},
          {299u, 299u},
          {300u, 301u},
          {16383u, 16384u},
          {kTotalCount - 17u, kTotalCount - 1u}}},
        {"near_all_kept_tail_drop_5kb",
         5000u,
         kTotalCount - 1u,
         [](uint64_t key) { return key != kTotalCount - 10u; },
         {{0u, 0u},
          {16384u, 16384u},
          {kTotalCount - 11u, kTotalCount - 11u},
          {kTotalCount - 10u, kTotalCount - 9u},
          {kTotalCount - 2u, kTotalCount - 1u}}},
        // Drop 1 row every 258 rows inside each 16,384-row chunk (63 drops per
        // chunk = 1,008 drops across 16 chunks) -> kFilteredSparse (~152 B per
        // chunk) fits in 6,000 B including IVF training.
        {"periodic_drop_every_258_16chunks_6kb",
         6000u,
         kTotalCount - 16u * 63u,
         [](uint64_t key) { return ((key % 16384u) % 258u) != 257u; },
         {{0u, 0u},
          {256u, 256u},
          {257u, 258u},
          {16384u - 63u, 16384u},
          {kTotalCount - 16u * 63u - 1u, kTotalCount - 1u}}},
    };
    for (const auto &c : pred_cases) {
      SCOPED_TRACE(c.tag);
      const auto dst_path =
          directory_ / (std::string("chunked_filter_") + c.tag + ".ivf");
      std::atomic<uint64_t> filter_calls{0};
      IndexFilter filter;
      filter.set([&](uint64_t key) {
        filter_calls.fetch_add(1, std::memory_order_relaxed);
        return !c.keep_pred(key);
      });

      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + c.budget);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - c.budget));

        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                  {mmap, true}));
        ASSERT_EQ(0, target->merge({source}, filter))
            << "filter_calls=" << filter_calls.load();
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(c.expected_kept, target->get_doc_count());
        ASSERT_EQ(0, target->close());
      }
      EXPECT_EQ(kTotalCount, filter_calls.load());

      auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                  {mmap, false, true}));
      ASSERT_EQ(c.expected_kept, reopened->get_doc_count());
      for (const auto &[out_id, src_id] : c.samples) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
        const auto expected = make_row(src_id);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                              sizeof(expected)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
            << "out_id=" << out_id << " src_id=" << src_id;
      }
      ASSERT_EQ(0, reopened->close());
    }
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       IvfMmapNearAllKeptAndDenseSecondChunkSucceedUnder5KB) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kTotalCount = 32768;  // 2 full 16,384-row chunks.
  constexpr size_t kFiveKbBudget = 5000;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] =
          static_cast<float>((id % 97) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  const fs::path src_path = directory_ / "two_chunk_tight_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t i = 0; i < kTotalCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, source->flush());
  ASSERT_EQ(kTotalCount, source->get_doc_count());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  struct CaseSpec {
    const char *tag;
    size_t budget;
    uint32_t expected_kept;
    std::function<bool(uint64_t)> keep_pred;
    std::vector<std::pair<uint32_t, uint32_t>> samples;
  };
  const std::vector<CaseSpec> cases = {
      {"all_kept_32768",
       kFiveKbBudget,
       kTotalCount,
       [](uint64_t) { return true; },
       {{0u, 0u}, {16383u, 16383u}, {16384u, 16384u}, {32767u, 32767u}}},
      {"near_all_kept_32767",
       kFiveKbBudget,
       kTotalCount - 1u,
       [](uint64_t k) { return k != 16384u + 300u; },
       {{0u, 0u},
        {16384u, 16384u},
        {16384u + 299u, 16384u + 299u},
        {16384u + 300u, 16384u + 301u},
        {32766u, 32767u}}},
      // Exact P2 periodic-drop repro: drop 1 every 258 rows inside each 16K
      // chunk (63 drops/chunk = 126 total) under 3,500 B budget.
      {"periodic_drop_every_258_3500b",
       3500u,
       kTotalCount - 2u * 63u,
       [](uint64_t k) { return ((k % 16384u) % 258u) != 257u; },
       {{0u, 0u},
        {256u, 256u},
        {257u, 258u},
        {16384u - 63u, 16384u},
        {kTotalCount - 2u * 63u - 1u, kTotalCount - 1u}}},
      // Exact P2 two-run repro: 2 contiguous kept runs per 16K chunk
      // ([0, 4096) and [12288, 16384)) -> kRunSparse (8 B payload/chunk) fits
      // easily under 3,500 B.
      {"two_runs_per_chunk_3500b",
       3500u,
       kTotalCount / 2u,
       [](uint64_t k) {
         const uint64_t loc = k % 16384u;
         return loc < 4096u || loc >= 12288u;
       },
       {{0u, 0u},
        {4095u, 4095u},
        {4096u, 12288u},
        {8191u, 16383u},
        {8192u, 16384u},
        {12288u, 16384u + 12288u},
        {16383u, 32767u}}},
      // Multi-run per chunk (8 contiguous kept runs per 16K chunk) ->
      // kRunSparse (32 B payload/chunk) under 3,500 B.
      {"eight_runs_per_chunk_3500b",
       3500u,
       kTotalCount / 2u,
       [](uint64_t k) { return ((k % 16384u) % 2048u) < 1024u; },
       {{0u, 0u},
        {1023u, 1023u},
        {1024u, 2048u},
        {8192u, 16384u},
        {16383u, 32767u - 1024u}}},
      {"filtered_sparse_both_chunks",
       kFiveKbBudget,
       kTotalCount - 160u,
       [](uint64_t k) {
         const uint64_t loc = k % 16384u;
         return !(loc >= 400u && loc < 480u);
       },
       {{0u, 0u},
        {399u, 399u},
        {400u, 480u},
        {16304u, 16384u},
        {kTotalCount - 161u, kTotalCount - 1u}}},
      // Both chunks promote to kBitmap (2 * 2,072 B = 4,144 B) plus ~1.2 KB
      // for IVF centroid index; fits in 6,000 B only with zero promotion
      // overlap.
      {"half_kept_dense_two_bitmaps",
       6000u,
       kTotalCount / 2u,
       [](uint64_t k) { return (k % 2u) == 0u; },
       {{0u, 0u}, {8191u, 16382u}, {8192u, 16384u}, {16383u, 32766u}}},
      // Chunk 0 is kBitmap (50% kept); chunk 1 enters kAllKept, splits to
      // kFilteredSparse, then promotes to kBitmap at filtered #129 with zero
      // overlap under 6,000 B.
      {"chunk1_filtered_sparse_to_bitmap",
       6000u,
       8192u + (16384u - 200u),
       [](uint64_t k) {
         if (k < 16384u) return (k % 2u) == 0u;
         const uint64_t loc = k - 16384u;
         return !(loc >= 500u && loc < 700u);
       },
       {{0u, 0u},
        {8191u, 16382u},
        {8192u, 16384u},
        {8192u + 499u, 16384u + 499u},
        {8192u + 500u, 16384u + 700u},
        {8192u + (16384u - 200u) - 1u, 32767u}}},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(c.tag);
    const auto dst_path =
        directory_ / (std::string("two_chunk_tight_") + c.tag + ".ivf");
    std::atomic<uint64_t> filter_calls{0};
    IndexFilter filter;
    filter.set([&](uint64_t key) {
      filter_calls.fetch_add(1, std::memory_order_relaxed);
      return !c.keep_pred(key);
    });

    {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_GT(pool.capacity(), pool.used() + c.budget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - c.budget));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, filter))
          << "filter_calls=" << filter_calls.load();
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(c.expected_kept, target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(kTotalCount, filter_calls.load());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(c.expected_kept, reopened->get_doc_count());
    for (const auto &[out_id, src_id] : c.samples) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
      const auto expected = make_row(src_id);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
          << "out_id=" << out_id << " src_id=" << src_id;
    }
    ASSERT_EQ(0, reopened->close());
  }
  // Verify genuinely incompressible 50%-alternating 32,768-row filter (requires
  // two 2,048 B bitmaps = 4,144 B > 3,500 B) cleanly returns NoMemory.
  {
    const auto dst_path = directory_ / "two_chunk_over_budget_oom.ivf";
    IndexFilter filter;
    filter.set([](uint64_t key) { return (key % 2u) != 0u; });
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + 3500u);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 3500u));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, filter));
    EXPECT_FALSE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       IvfMmapKeptPrefixWithLongFilteredTailSucceedsUnderTightBudgets) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kTotalCount = 16384;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] =
          static_cast<float>((id % 97) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  const fs::path src_path = directory_ / "prefix_long_tail_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  for (uint32_t i = 0; i < kTotalCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, source->flush());
  ASSERT_EQ(kTotalCount, source->get_doc_count());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  struct CaseSpec {
    const char *tag;
    size_t budget;
    std::function<bool(uint64_t)> keep_pred;
  };
  const std::vector<CaseSpec> cases = {
      // Exact P2 repro: contiguous 257-row kept prefix + 16,127 filtered tail
      // across tight budgets (2,000 B / 2,300 B / 2,500 B / 3,000 B).
      {"prefix_257_2000b", 2000u, [](uint64_t k) { return k < 257u; }},
      {"prefix_257_2300b", 2300u, [](uint64_t k) { return k < 257u; }},
      {"prefix_257_2500b", 2500u, [](uint64_t k) { return k < 257u; }},
      {"prefix_257_3000b", 3000u, [](uint64_t k) { return k < 257u; }},
      // Single gap at 256 chooses word-trimmed kBitmap [0, 320) (~40 B) under
      // 2,300 B and 2,500 B.
      {"gapped_prefix_257_2300b",
       2300u,
       [](uint64_t k) { return k < 256u || k == 257u; }},
      {"gapped_prefix_257_2500b",
       2500u,
       [](uint64_t k) { return k < 256u || k == 257u; }},
      // 390 kept rows with 10 drops in [0, 400) followed by 15,984 filtered
      // rows chooses word-trimmed kBitmap [0, 448) (~56 B).
      {"scattered_prefix_390_2500b",
       2500u,
       [](uint64_t k) { return k < 400u && (k % 40u) != 39u; }},
      // Partial-span dense prefix [0, 4096) at 50% kept + 12,288 filtered tail
      // chooses word-trimmed kBitmap [0, 4096) (512 B) under 2,500 B.
      {"partial_span_dense_prefix_2500b",
       2500u,
       [](uint64_t k) { return k < 4096u && (k % 2u) == 0u; }},
      // Oscillating 257 kept / 129 dropped repeating chooses kRunSparse (43
      // runs = 176 B payload) and fits well under 2,500 B.
      {"oscillating_257_129_2500b",
       2500u,
       [](uint64_t k) { return (k % 386u) < 257u; }},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(c.tag);
    std::vector<uint32_t> expected_ids;
    for (uint32_t id = 0; id < kTotalCount; ++id) {
      if (c.keep_pred(id)) expected_ids.push_back(id);
    }
    const auto dst_path =
        directory_ / (std::string("prefix_tail_") + c.tag + ".ivf");
    std::atomic<uint64_t> filter_calls{0};
    IndexFilter filter;
    filter.set([&](uint64_t key) {
      filter_calls.fetch_add(1, std::memory_order_relaxed);
      return !c.keep_pred(key);
    });

    {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      ASSERT_GT(pool.capacity(), pool.used() + c.budget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - c.budget));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, filter))
          << "filter_calls=" << filter_calls.load();
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(expected_ids.size(), target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(kTotalCount, filter_calls.load());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(expected_ids.size(), reopened->get_doc_count());
    for (uint32_t out_id = 0; out_id < expected_ids.size(); ++out_id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
      const auto expected = make_row(expected_ids[out_id]);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
          << "out_id=" << out_id;
    }
    ASSERT_EQ(0, reopened->close());
  }
  ASSERT_EQ(0, source->close());

  // Also verify 65,536 rows (4 full 16K chunks) under 5,000 B budget across
  // periodic drops (1 every 258 rows), 2 kept runs per chunk, and 16 kept runs
  // per chunk, reopening and verifying every single kept vector.
  {
    constexpr uint32_t kFourChunkCount = 65536;
    constexpr size_t kBudget = 5000;
    const fs::path src64_path = directory_ / "four_chunk_matrix_64k_src.flat";
    auto src64 = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, src64);
    ASSERT_EQ(0, src64->open(ailego::FileHelper::PathToUtf8(src64_path),
                             {mmap, true}));
    for (uint32_t i = 0; i < kFourChunkCount; ++i) {
      const auto row = make_row(i);
      ASSERT_EQ(0, src64->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, src64->flush());

    struct FourChunkCase {
      const char *tag;
      std::function<bool(uint64_t)> keep_pred;
    };
    const std::vector<FourChunkCase> four_chunk_cases = {
        {"periodic_drop_every_258_64k_5kb",
         [](uint64_t k) { return ((k % 16384u) % 258u) != 257u; }},
        {"two_runs_per_chunk_64k_5kb",
         [](uint64_t k) {
           const uint64_t loc = k % 16384u;
           return loc < 4096u || loc >= 12288u;
         }},
        {"sixteen_runs_per_chunk_64k_5kb",
         [](uint64_t k) { return ((k % 16384u) % 1024u) < 512u; }},
    };

    for (const auto &fc : four_chunk_cases) {
      SCOPED_TRACE(fc.tag);
      std::vector<uint32_t> expected_ids;
      expected_ids.reserve(kFourChunkCount);
      for (uint32_t id = 0; id < kFourChunkCount; ++id) {
        if (fc.keep_pred(id)) expected_ids.push_back(id);
      }
      const fs::path dst64_path =
          directory_ / (std::string(fc.tag) + ".ivf");
      std::atomic<uint64_t> filter_calls{0};
      IndexFilter filter;
      filter.set([&](uint64_t key) {
        filter_calls.fetch_add(1, std::memory_order_relaxed);
        return !fc.keep_pred(key);
      });
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + kBudget);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kBudget));

        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst64_path),
                                  {mmap, true}));
        ASSERT_EQ(0, target->merge({src64}, filter))
            << "filter_calls=" << filter_calls.load();
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(expected_ids.size(), target->get_doc_count());
        ASSERT_EQ(0, target->close());
      }
      EXPECT_EQ(kFourChunkCount, filter_calls.load());

      auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst64_path),
                                  {mmap, false, true}));
      ASSERT_EQ(expected_ids.size(), reopened->get_doc_count());
      for (uint32_t out_id = 0; out_id < expected_ids.size(); ++out_id) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
        const auto expected = make_row(expected_ids[out_id]);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                              sizeof(expected)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
            << "out_id=" << out_id;
      }
      ASSERT_EQ(0, reopened->close());
    }
    ASSERT_EQ(0, src64->close());
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapMergeTopLevelDirGrowthExactPeakAdmission) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kTotalCount = 4194304;  // 256 * 16,384 chunks.
  constexpr size_t kRemainingBudget = 18250;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 1024u) + 1u) * 0.25F +
               static_cast<float>(id / 1024u) * 0.03125F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };
  auto keep_pred = [](uint64_t key) -> bool {
    const uint64_t chunk = key / 16384u;
    const uint64_t loc = key % 16384u;
    if (chunk < 255u) {
      return loc >= 16320u;  // 64 trailing kept rows -> 255 kAllKept blocks.
    }
    // 257 isolated kept rows (2 sparse pages) crossing dir.pages 32 -> 64
    // reallocation requires 2,176 B peak while ~2,170 B remain, so exact peak
    // admission skips kKeptSparse and selects kBitmap (<= 2,072 B).
    return (loc % 44u) == 0u && (loc / 44u) < 257u;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const fs::path src_path = directory_ / "top_dir_growth_4m_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  std::vector<uint32_t> expected_ids;
  expected_ids.reserve(16577u);
  for (uint32_t i = 0; i < kTotalCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
    if (keep_pred(i)) {
      expected_ids.push_back(i);
    }
  }
  ASSERT_EQ(16577u, expected_ids.size());
  ASSERT_EQ(0, source->flush());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  const fs::path dst_path = directory_ / "top_dir_growth_4m_dst.ivf";
  std::atomic<uint64_t> filter_calls{0};
  IndexFilter filter;
  filter.set([&](uint64_t key) {
    filter_calls.fetch_add(1, std::memory_order_relaxed);
    return !keep_pred(key);
  });

  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({source}, filter))
        << "filter_calls=" << filter_calls.load();
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(expected_ids.size(), target->get_doc_count());
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(kTotalCount, filter_calls.load());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, false, true}));
  ASSERT_EQ(expected_ids.size(), reopened->get_doc_count());
  for (uint32_t out_id = 0; out_id < expected_ids.size(); ++out_id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
    const auto expected = make_row(expected_ids[out_id]);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "out_id=" << out_id;
  }
  ASSERT_EQ(0, reopened->close());
}

TEST_F(SharedBuildInputTest, IvfMmapMergeManyShortRunsPerChunk) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  constexpr uint32_t kTotalCount = 262144;  // 16 * 16,384 chunks.
  constexpr size_t kRemainingBudget = 1UL << 20;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 256u) + 1u) * 0.5F +
               static_cast<float>(id / 256u) * 0.125F +
               static_cast<float>(d) * 0.0625F;
    }
    return row;
  };
  // 443 short runs per 16K chunk -> selects kRunSparse + kept_per_group.
  auto keep_pred = [](uint64_t key) -> bool {
    return ((key % 16384u) % 37u) < 18u;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  const fs::path src_path = directory_ / "many_short_runs_256k_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  std::vector<uint32_t> expected_ids;
  expected_ids.reserve(127584u);
  for (uint32_t i = 0; i < kTotalCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, i));
    if (keep_pred(i)) {
      expected_ids.push_back(i);
    }
  }
  ASSERT_EQ(127584u, expected_ids.size());
  ASSERT_EQ(0, source->flush());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  const fs::path dst_path = directory_ / "many_short_runs_256k_dst.ivf";
  std::atomic<uint64_t> filter_calls{0};
  IndexFilter filter;
  filter.set([&](uint64_t key) {
    filter_calls.fetch_add(1, std::memory_order_relaxed);
    return !keep_pred(key);
  });

  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({source}, filter))
        << "filter_calls=" << filter_calls.load();
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(expected_ids.size(), target->get_doc_count());
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(kTotalCount, filter_calls.load());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, false, true}));
  ASSERT_EQ(expected_ids.size(), reopened->get_doc_count());
  for (uint32_t out_id = 0; out_id < expected_ids.size(); ++out_id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
    const auto expected = make_row(expected_ids[out_id]);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "out_id=" << out_id;
  }
  ASSERT_EQ(0, reopened->close());
}

TEST_F(SharedBuildInputTest,
       IvfMmapMergeMixedConsecutiveAndSparseKeySourcesDropsOptionalKeys) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 8;
  // Source 0: 524,288 consecutive-key rows (2,048 rank groups); keeping 1,600
  // alternating rows in chunk 0 selects a 424 B trimmed kBitmap with optional
  // per-row keys (1,600 * 8 = 12,800 B <= 2,048 * 8 B).
  // Source 1: 256 sparse-key rows (keys 0, 2, ..., 510) requiring 2,072 B
  // mandatory keys.
  // Under 9,000 B remaining budget, combined keys (14,896 B) do not fit, nor
  // does a 1,856-row stable fallback holder, so merge succeeds only when
  // build_ordinal_map() drops source 0's optional keys and retries with source
  // 1's mandatory 2,072 B key table.
  constexpr uint32_t kConsecCount = 524288;
  constexpr uint32_t kSparseCount = 256;
  constexpr size_t kRemainingBudget = 9000;

  auto make_consec_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 256u) + 1u) * 0.5F +
               static_cast<float>(id / 256u) * 0.125F +
               static_cast<float>(d) * 0.0625F;
    }
    return row;
  };
  auto make_sparse_row = [](uint32_t idx) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = 5000.0F + static_cast<float>(idx + 1u) * 0.75F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };
  auto keep_consec = [](uint64_t key) -> bool {
    return key < 3200u && (key % 2u) == 0u;
  };

  auto consec_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
  const fs::path src0_path = directory_ / "mixed_consec_src0.flat";
  auto src0 = IndexFactory::CreateAndInitIndex(*consec_param);
  ASSERT_NE(nullptr, src0);
  ASSERT_EQ(0, src0->open(ailego::FileHelper::PathToUtf8(src0_path),
                          {mmap, true}));
  std::vector<std::array<float, kDimension>> expected_rows;
  expected_rows.reserve(1600u + kSparseCount);
  for (uint32_t i = 0; i < kConsecCount; ++i) {
    const auto row = make_consec_row(i);
    ASSERT_EQ(0, src0->add(VectorData{DenseVector{row.data()}}, i));
    if (keep_consec(i)) {
      expected_rows.push_back(row);
    }
  }
  ASSERT_EQ(1600u, expected_rows.size());
  ASSERT_EQ(0, src0->flush());

  auto sparse_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_use_id_map(true)
                          .build();
  const fs::path src1_path = directory_ / "mixed_sparse_src1.flat";
  auto src1 = IndexFactory::CreateAndInitIndex(*sparse_param);
  ASSERT_NE(nullptr, src1);
  ASSERT_EQ(0, src1->open(ailego::FileHelper::PathToUtf8(src1_path),
                          {mmap, true}));
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);
  auto streamer1 = src1->index_searcher();
  ASSERT_NE(nullptr, streamer1);
  auto ctx1 = streamer1->create_context();
  ASSERT_NE(nullptr, ctx1);
  for (uint32_t i = 0; i < kSparseCount; ++i) {
    const auto row = make_sparse_row(i);
    ASSERT_EQ(0, streamer1->add_impl(static_cast<uint64_t>(i) * 2u, row.data(),
                                     qmeta, ctx1));
    expected_rows.push_back(row);
  }
  ASSERT_EQ(1856u, expected_rows.size());
  ASSERT_EQ(0, src1->flush());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  const fs::path dst_path = directory_ / "mixed_consec_sparse_dst.ivf";
  std::atomic<uint64_t> filter_calls{0};
  IndexFilter filter;
  filter.set([&](uint64_t logical_key) {
    filter_calls.fetch_add(1, std::memory_order_relaxed);
    if (logical_key < kConsecCount) {
      return !keep_consec(logical_key);
    }
    return false;
  });

  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + kRemainingBudget);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kRemainingBudget));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({src0, src1}, filter))
        << "filter_calls=" << filter_calls.load();
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(expected_rows.size(), target->get_doc_count());
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(static_cast<uint64_t>(kConsecCount) + kSparseCount,
            filter_calls.load());
  ASSERT_EQ(0, src0->close());
  ASSERT_EQ(0, src1->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, false, true}));
  ASSERT_EQ(expected_rows.size(), reopened->get_doc_count());
  for (uint32_t out_id = 0; out_id < expected_rows.size(); ++out_id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
    const auto &expected = expected_rows[out_id];
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "out_id=" << out_id;
  }
  ASSERT_EQ(0, reopened->close());

  // Also cover real consecutive-key Flat (262,144 rows, 400 kept -> optional
  // 32-bit keys) + non-consecutive-key IVF source (500 kept -> 2,024 B
  // mandatory 32-bit keys, no stable-pointer fallback):
  //   - 6,000 B, 7,000 B, 8,000 B, and 3,500 B (drops optional slice) succeed
  //     and read back all 900 vectors and output IDs identically;
  //   - 2,000 B completes init() (all 262,644 rows filtered, filter blocks and
  //     source dir admitted) and fails specifically at mandatory keys32 with
  //     IndexError_NoMemory.
  {
    constexpr uint32_t kFlatCount = 262144;  // 1,024 rank groups (> 400 kept)
    constexpr uint32_t kIvfSrcCount = 500;
    auto keep_flat = [](uint64_t key) -> bool {
      return key < 800u && (key % 2u) == 0u;  // 400 alternating rows -> kBitmap
    };

    const fs::path flat_src_path = directory_ / "mixed_flat_ivf_flat_src.flat";
    auto flat_src = IndexFactory::CreateAndInitIndex(*consec_param);
    ASSERT_NE(nullptr, flat_src);
    ASSERT_EQ(0, flat_src->open(ailego::FileHelper::PathToUtf8(flat_src_path),
                                {mmap, true}));
    std::vector<std::array<float, kDimension>> flat_kept_rows;
    flat_kept_rows.reserve(400u);
    for (uint32_t i = 0; i < kFlatCount; ++i) {
      const auto row = make_consec_row(i);
      ASSERT_EQ(0, flat_src->add(VectorData{DenseVector{row.data()}}, i));
      if (keep_flat(i)) {
        flat_kept_rows.push_back(row);
      }
    }
    ASSERT_EQ(400u, flat_kept_rows.size());
    ASSERT_EQ(0, flat_src->flush());

    const fs::path ivf_src_path = directory_ / "mixed_flat_ivf_ivf_src.ivf";
    auto ivf_src = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, ivf_src);
    ASSERT_EQ(0, ivf_src->open(ailego::FileHelper::PathToUtf8(ivf_src_path),
                               {mmap, true}));
    for (uint32_t i = 0; i < kIvfSrcCount; ++i) {
      std::array<float, kDimension> row;
      const float cluster_base = static_cast<float>((i % 4u) * 1000u) + 8000.0F;
      for (size_t d = 0; d < kDimension; ++d) {
        row[d] = cluster_base + static_cast<float>(i) * 0.25F +
                 static_cast<float>(d) * 0.0625F;
      }
      ASSERT_EQ(0, ivf_src->add(VectorData{DenseVector{row.data()}},
                                static_cast<uint32_t>(i * 2u)));
    }
    ASSERT_EQ(0, ivf_src->train());

    std::vector<std::array<float, kDimension>> expected_mixed_rows =
        flat_kept_rows;
    expected_mixed_rows.reserve(400u + kIvfSrcCount);
    {
      auto ivf_provider = ivf_src->index_searcher()->create_provider();
      ASSERT_NE(nullptr, ivf_provider);
      auto it = ivf_provider->create_iterator();
      ASSERT_NE(nullptr, it);
      bool saw_non_consecutive = false;
      uint64_t first_key = 0;
      size_t ord = 0;
      for (; it->is_valid(); it->next(), ++ord) {
        if (ord == 0) first_key = it->key();
        if (it->key() < ord || it->key() - ord != first_key) {
          saw_non_consecutive = true;
        }
        std::array<float, kDimension> row{};
        std::memcpy(row.data(), it->data(), sizeof(row));
        expected_mixed_rows.push_back(row);
      }
      ASSERT_TRUE(saw_non_consecutive);
    }
    ASSERT_EQ(900u, expected_mixed_rows.size());

    for (size_t budget :
         {size_t{3500}, size_t{6000}, size_t{7000}, size_t{8000}}) {
      SCOPED_TRACE(budget);
      const fs::path mixed_dst =
          directory_ / ("mixed_flat_ivf_dst_" + std::to_string(budget) + ".ivf");
      std::atomic<uint64_t> calls{0};
      IndexFilter f;
      f.set([&](uint64_t logical_key) {
        calls.fetch_add(1, std::memory_order_relaxed);
        if (logical_key < kFlatCount) {
          return !keep_flat(logical_key);
        }
        return false;
      });
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + budget);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - budget));

        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(mixed_dst),
                                  {mmap, true}));
        ASSERT_EQ(0, target->merge({flat_src, ivf_src}, f))
            << "budget=" << budget << " calls=" << calls.load();
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(900u, target->get_doc_count());
        ASSERT_EQ(0, target->close());
      }
      EXPECT_EQ(static_cast<uint64_t>(kFlatCount) + kIvfSrcCount, calls.load());

      auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(mixed_dst),
                                {mmap, false, true}));
      ASSERT_EQ(900u, verify->get_doc_count());
      for (uint32_t out_id = 0; out_id < expected_mixed_rows.size(); ++out_id) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, verify->fetch(out_id, &fetched)) << "out_id=" << out_id;
        const auto &exp = expected_mixed_rows[out_id];
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(exp.data()),
                              sizeof(exp)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
            << "out_id=" << out_id;
      }
      ASSERT_EQ(0, verify->close());
    }

    // Also verify a wide-spread 400-row distribution across the 16K chunk
    // (~1 KiB filter blocks + 368 B sources + 2,024 B mandatory keys32):
    // succeeds at 6,000 B (900 rows verified), and fails specifically at
    // mandatory keys32 admission at 2,500 B AFTER init() finishes filtering
    // every single input row (262,644 filter calls).
    {
      auto keep_spread = [](uint64_t key) -> bool {
        return key < 16000u && (key % 40u) == 0u;
      };
      std::vector<std::array<float, kDimension>> spread_expected;
      spread_expected.reserve(900u);
      for (uint32_t i = 0; i < kFlatCount; ++i) {
        if (keep_spread(i)) spread_expected.push_back(make_consec_row(i));
      }
      ASSERT_EQ(400u, spread_expected.size());
      spread_expected.insert(spread_expected.end(),
                             expected_mixed_rows.begin() + 400,
                             expected_mixed_rows.end());
      ASSERT_EQ(900u, spread_expected.size());

      const fs::path spread_ok_dst =
          directory_ / "mixed_flat_ivf_spread_6000.ivf";
      std::atomic<uint64_t> ok_calls{0};
      IndexFilter f_ok;
      f_ok.set([&](uint64_t logical_key) {
        ok_calls.fetch_add(1, std::memory_order_relaxed);
        return logical_key < kFlatCount ? !keep_spread(logical_key) : false;
      });
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + 6000u);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 6000u));
        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(spread_ok_dst),
                                  {mmap, true}));
        ASSERT_EQ(0, target->merge({flat_src, ivf_src}, f_ok));
        ASSERT_EQ(900u, target->get_doc_count());
        ASSERT_EQ(0, target->close());
      }
      EXPECT_EQ(static_cast<uint64_t>(kFlatCount) + kIvfSrcCount,
                ok_calls.load());
      auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(spread_ok_dst),
                                {mmap, false, true}));
      ASSERT_EQ(900u, verify->get_doc_count());
      for (uint32_t out_id = 0; out_id < spread_expected.size(); ++out_id) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, verify->fetch(out_id, &fetched)) << "out_id=" << out_id;
        const auto &exp = spread_expected[out_id];
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(exp.data()),
                              sizeof(exp)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
            << "out_id=" << out_id;
      }
      ASSERT_EQ(0, verify->close());

      // Tighter budget (2,500 B): init() admits sources + filter blocks (~1.6
      // KiB) and filters all 262,644 rows, then build_ordinal_map() rejects
      // the 2,024 B mandatory keys32 table with IndexError_NoMemory.
      const fs::path spread_oom_dst =
          directory_ / "mixed_flat_ivf_spread_oom.ivf";
      std::atomic<uint64_t> oom_calls{0};
      IndexFilter f_oom;
      f_oom.set([&](uint64_t logical_key) {
        oom_calls.fetch_add(1, std::memory_order_relaxed);
        return logical_key < kFlatCount ? !keep_spread(logical_key) : false;
      });
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        ASSERT_GT(pool.capacity(), pool.used() + 2500u);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - 2500u));
        auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0,
                  target->open(ailego::FileHelper::PathToUtf8(spread_oom_dst),
                               {mmap, true}));
        EXPECT_EQ(core::IndexError_NoMemory,
                  target->merge({flat_src, ivf_src}, f_oom));
        EXPECT_FALSE(target->is_trained());
        ASSERT_EQ(0, target->close());
      }
      // Every single row was filtered => init() succeeded and the OOM came from
      // mandatory keys32 admission in build_ordinal_map().
      EXPECT_EQ(static_cast<uint64_t>(kFlatCount) + kIvfSrcCount,
                oom_calls.load());
    }
    ASSERT_EQ(0, flat_src->close());
    ASSERT_EQ(0, ivf_src->close());
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapStableFallbackProviderAllocFailureIsRetryable) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kCount = 128;

  // Non-allocating logger hook that arms a single operator-new failure right
  // after "Begin IVFBuilder::dump", deterministically targeting
  // validate_stable_data(true) -> FlatStreamer::create_provider().
  class DumpProviderAllocInjector : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "Begin IVFBuilder::build") != nullptr) {
        build_begins_.fetch_add(1, std::memory_order_relaxed);
      }
      if (std::strstr(format, "Begin IVFBuilder::dump") != nullptr) {
        dump_begins_.fetch_add(1, std::memory_order_relaxed);
        const int skip = arm_skip_.exchange(-1, std::memory_order_relaxed);
        if (skip >= 0) {
          g_fail_new_countdown = skip;
        }
      }
    }

    void arm(int skip_after_dump_begin) {
      arm_skip_.store(skip_after_dump_begin, std::memory_order_relaxed);
    }
    int build_begins() const {
      return build_begins_.load(std::memory_order_relaxed);
    }
    int dump_begins() const {
      return dump_begins_.load(std::memory_order_relaxed);
    }
    void reset_counts() {
      build_begins_.store(0, std::memory_order_relaxed);
      dump_begins_.store(0, std::memory_order_relaxed);
    }

   private:
    std::atomic<int> arm_skip_{-1};
    std::atomic<int> build_begins_{0};
    std::atomic<int> dump_begins_{0};
  };

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    row[0] = static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 67) + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  // InnerProduct sets IVFBuilder's MIPS converter, so IVFBuilder legally uses
  // retain_stable_data() instead of OrdinalAccessHolder.
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kInnerProduct)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  const fs::path src_path = directory_ / "stable_retry_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                            {mmap, true}));
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);
  auto streamer = source->index_searcher();
  ASSERT_NE(nullptr, streamer);
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  for (uint32_t i = 0; i < kCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2, row.data(),
                                    qmeta, ctx));
  }
  ASSERT_EQ(0, source->flush());
  ASSERT_EQ(kCount, source->get_doc_count());

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kInnerProduct)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  const fs::path dst_path = directory_ / "stable_retry_dst.ivf";
  // Block the first publish with a directory at dst_path so merge() builds in
  // stable mmap borrow mode and preserves builder_ for retry via train().
  ASSERT_TRUE(fs::create_directory(dst_path));

  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                            {mmap, true}));
  {
    ScopedLogCapture logs;
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_TRUE(logs.contains("Using stable source vectors for IVF"));
  }
  EXPECT_FALSE(target->is_trained());

  // Unblock dst_path while keeping source intact.
  ASSERT_TRUE(fs::remove(dst_path));

  auto injector = std::make_shared<DumpProviderAllocInjector>();
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(injector);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  struct LoggerGuard {
    int level;
    ailego::Logger::Pointer prev;
    ~LoggerGuard() {
      g_fail_new_countdown = -1;
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(prev));
    }
  } logger_guard{previous_level, std::move(previous_logger)};

  // Fail each allocation inside validate_stable_data(true) ->
  // FlatStreamer::create_provider() (skip 0: nothrow provider object; skip 1:
  // provider block_buffer_ resize; skip 2: shared_ptr control block). Every
  // transient OOM must return retryable NoMemory without poisoning the holder.
  for (int skip_after_dump_begin : {0, 1, 2}) {
    SCOPED_TRACE(skip_after_dump_begin);
    injector->reset_counts();
    injector->arm(skip_after_dump_begin);
    const int ret = target->train();
    const bool triggered = (g_fail_new_countdown < 0);
    g_fail_new_countdown = -1;

    EXPECT_TRUE(triggered);
    EXPECT_EQ(0, injector->build_begins());
    EXPECT_EQ(1, injector->dump_begins());
    EXPECT_EQ(core::IndexError_NoMemory, ret);
    EXPECT_FALSE(target->is_trained());
    EXPECT_FALSE(fs::exists(dst_path));
  }

  // With the fault cleared, the next train() must succeed using the original
  // build without rebuilding and publish all 128 vectors.
  injector->reset_counts();
  ASSERT_EQ(0, target->train());
  EXPECT_EQ(0, injector->build_begins());
  EXPECT_EQ(1, injector->dump_begins());
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, false, true}));
  ASSERT_EQ(kCount, reopened->get_doc_count());
  for (uint32_t sample : {0u, kCount / 2, kCount - 1}) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(sample, &fetched)) << "sample=" << sample;
    const auto expected = make_row(sample);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "sample=" << sample;
  }
  ASSERT_EQ(0, reopened->close());
}

TEST_F(SharedBuildInputTest,
       IvfFailedPublishReleasesKeyTableForReplacementMergeAndRetainsAOnBFailure) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 4;
  constexpr uint32_t kCount = 32768;
  // 32,768 sparse uint32_t keys need 128 KiB for keys32. Under 192 KiB free
  // budget, A and B cannot coexist, so A must release its key table when its
  // publish fails so B succeeds on the first attempt.
  constexpr size_t kBudget192KiB = 192UL << 10;
  constexpr size_t kTooTightForB = 96UL << 10;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    row[0] = base + static_cast<float>(id + 1);
    for (size_t d = 1; d < kDimension; ++d) {
      row[d] = base + static_cast<float>((id % 89) + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .with_use_id_map(true)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();
  const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                   kDimension);

  auto build_sparse_source = [&](const fs::path &path, float base) {
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    EXPECT_EQ(0, src->open(ailego::FileHelper::PathToUtf8(path), {mmap, true}));
    auto streamer = src->index_searcher();
    EXPECT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    EXPECT_NE(nullptr, ctx);
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, base);
      EXPECT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2, row.data(),
                                      qmeta, ctx));
    }
    EXPECT_EQ(0, src->flush());
    EXPECT_EQ(kCount, src->get_doc_count());
    return src;
  };

  auto src_a = build_sparse_source(directory_ / "replace_src_a.flat", 0.0F);
  auto src_b =
      build_sparse_source(directory_ / "replace_src_b.flat", 100000.0F);

  auto &pool = ailego::MemoryLimitPool::get_instance();

  // Case 1: Publish failure on A releases A's 128 KiB key table so merge(B)
  // succeeds on the very first attempt under 192 KiB remaining budget.
  {
    const fs::path dst_path = directory_ / "replace_case1_dst.ivf";
    ASSERT_TRUE(fs::create_directory(dst_path));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));
    ASSERT_GT(pool.capacity(), pool.used() + kBudget192KiB);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kBudget192KiB));
    const size_t used_before_a = pool.used();

    EXPECT_EQ(core::IndexError_CreateFile, target->merge({src_a}, {}));
    EXPECT_FALSE(target->is_trained());
    // A's 128 KiB key table must already be released back to the pool.
    EXPECT_LT(pool.used() - used_before_a, 16UL << 10);

    ASSERT_TRUE(fs::remove(dst_path));
    ASSERT_EQ(0, target->merge({src_b}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id : {0u, 1234u, kCount - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched));
      const auto expected = make_row(id, 100000.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // Case 2: If replacement merge(B) fails mid-build, A remains publishable via
  // train() without re-running A's filter.
  {
    const fs::path dst_path = directory_ / "replace_case2_dst.ivf";
    ASSERT_TRUE(fs::create_directory(dst_path));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));

    std::atomic<uint64_t> filter_a_calls{0};
    IndexFilter filter_a;
    filter_a.set([&](uint64_t key) {
      filter_a_calls.fetch_add(1, std::memory_order_relaxed);
      return (key / 2) % 16 == 0;
    });
    std::vector<uint32_t> kept_a;
    kept_a.reserve(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
      if (i % 16 != 0) kept_a.push_back(i);
    }

    {
      ASSERT_GT(pool.capacity(), pool.used() + kBudget192KiB);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kBudget192KiB));
      EXPECT_EQ(core::IndexError_CreateFile, target->merge({src_a}, filter_a));
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(kCount, filter_a_calls.load());
    }

    // Valid-argument replacement merge(B) fails mid-build under 96 KiB budget.
    {
      ASSERT_GT(pool.capacity(), pool.used() + kTooTightForB);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kTooTightForB));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({src_b}, {}));
      EXPECT_FALSE(target->is_trained());
    }

    // Unblock dst_path and resume A via train() under 192 KiB budget: A's key
    // table rebuilds from its retained filter plan without re-running filter_a.
    ASSERT_TRUE(fs::remove(dst_path));
    {
      ASSERT_GT(pool.capacity(), pool.used() + kBudget192KiB);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kBudget192KiB));
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      EXPECT_EQ(kCount, filter_a_calls.load());
      ASSERT_EQ(kept_a.size(), target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(kept_a.size(), reopened->get_doc_count());
    for (uint32_t out_id :
         {0u, 1u, static_cast<uint32_t>(kept_a.size() / 2),
          static_cast<uint32_t>(kept_a.size() - 1)}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(out_id, &fetched));
      const auto expected = make_row(kept_a[out_id], 0.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  ASSERT_EQ(0, src_a->close());
  ASSERT_EQ(0, src_b->close());
}

TEST_F(SharedBuildInputTest,
       NewTargetDumpOomCleansUpUnreadableFileAndAllowsRetry) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;

  class DumpOomInjector final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "Begin IVFBuilder::dump") != nullptr ||
          std::strstr(format, "Begin DiskAnnBuilder::dump") != nullptr) {
        dump_begins_.fetch_add(1, std::memory_order_relaxed);
        const int mode = armed_mode_.exchange(0, std::memory_order_relaxed);
        if (mode == 1) {
          g_fail_new_countdown = 0;
        } else if (mode == 2) {
          g_fail_new_sustained = true;
        }
      }
    }
    void arm_once() {
      armed_mode_.store(1, std::memory_order_relaxed);
    }
    void arm_sustained() {
      armed_mode_.store(2, std::memory_order_relaxed);
    }
    int dump_begins() const {
      return dump_begins_.load(std::memory_order_relaxed);
    }
    void reset_counts() {
      dump_begins_.store(0, std::memory_order_relaxed);
    }

   private:
    std::atomic<int> armed_mode_{0};
    std::atomic<int> dump_begins_{0};
  };

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id + 1) + static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> targets;
  targets.emplace_back("ivf", IVFIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .with_n_list(4)
                                  .with_n_iters(2)
                                  .build());
#if DISKANN_SUPPORTED
  targets.emplace_back("diskann", DiskAnnIndexParamBuilder()
                                      .with_data_type(DataType::DT_FP32)
                                      .with_metric_type(MetricType::kL2sq)
                                      .with_dimension(kDimension)
                                      .with_max_degree(8)
                                      .with_list_size(16)
                                      .with_pq_chunk_num(4)
                                      .build());
#endif

  auto injector = std::make_shared<DumpOomInjector>();
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(injector);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  struct LoggerGuard {
    int level;
    ailego::Logger::Pointer prev;
    ~LoggerGuard() {
      g_fail_new_sustained = false;
      g_fail_new_countdown = -1;
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(prev));
    }
  } logger_guard{previous_level, std::move(previous_logger)};

  const std::vector<bool> symlink_modes =
#if !defined(_WIN32)
      {false, true};
#else
      {false};
#endif

  for (const auto &[tag, param] : targets) {
    for (bool use_symlink : symlink_modes) {
      for (bool sustained : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << tag << " symlink=" << use_symlink
                     << " sustained=" << sustained);
        const fs::path case_dir =
            directory_ /
            (std::string("new_dump_oom_") + tag +
             (use_symlink ? "_sym" : "_plain") + (sustained ? "_sust" : "_once"));
        ASSERT_TRUE(fs::create_directories(case_dir));
        const fs::path resolved_dest = case_dir / "real_target.index";
        const fs::path target_path =
            use_symlink ? (case_dir / "link_target.index") : resolved_dest;
#if !defined(_WIN32)
        if (use_symlink) {
          fs::create_symlink(resolved_dest.filename(), target_path);
          ASSERT_TRUE(fs::is_symlink(target_path));
          ASSERT_FALSE(fs::exists(resolved_dest));
        }
#endif
        auto index = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, index);
        ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(target_path),
                                 {mmap, true}));
        for (uint32_t i = 0; i < kCount; ++i) {
          const auto row = make_row(i);
          ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
        }

        injector->reset_counts();
        g_fail_new_hits = 0;
        if (sustained) {
          injector->arm_sustained();
        } else {
          injector->arm_once();
        }
        const int ret = index->train();
        g_fail_new_sustained = false;
        g_fail_new_countdown = -1;

        EXPECT_EQ(core::IndexError_NoMemory, ret);
        EXPECT_GT(g_fail_new_hits, 0);
        EXPECT_EQ(1, injector->dump_begins());
        EXPECT_FALSE(index->is_trained());
        EXPECT_FALSE(fs::exists(resolved_dest));
        if (use_symlink) {
          EXPECT_TRUE(fs::is_symlink(target_path));
        } else {
          EXPECT_FALSE(fs::exists(target_path));
        }

        // Same index object must succeed on retry once OOM clears.
        injector->reset_counts();
        ASSERT_EQ(0, index->train());
        EXPECT_EQ(1, injector->dump_begins());
        EXPECT_TRUE(index->is_trained());
        EXPECT_TRUE(fs::exists(resolved_dest));
        ASSERT_EQ(kCount, index->get_doc_count());
        for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
          VectorDataBuffer fetched;
          ASSERT_EQ(0, index->fetch(id, &fetched));
          const auto expected = make_row(id);
          EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                                sizeof(expected)),
                    std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
        }
        ASSERT_EQ(0, index->close());
      }
    }
  }
}

TEST_F(SharedBuildInputTest,
       StagedReplaceSustainedOomPreservesOldTargetAndCleansPrivateDir) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bufpool = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kOldCount = 64;
  constexpr uint32_t kNewCount = 128;

  class SustainedDumpOom final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "Begin IVFBuilder::dump") != nullptr ||
          std::strstr(format, "Begin DiskAnnBuilder::dump") != nullptr) {
        if (armed_.exchange(false, std::memory_order_relaxed)) {
          g_fail_new_sustained = true;
        }
      }
    }
    void arm() {
      armed_.store(true, std::memory_order_relaxed);
    }

   private:
    std::atomic<bool> armed_{false};
  };

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };

  auto has_staging_dir = [](const fs::path &dir) {
    for (const auto &entry : fs::directory_iterator(dir)) {
      if (entry.path().filename().string().rfind(".zvec-create-", 0) == 0) {
        return true;
      }
    }
    return false;
  };

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> targets;
  targets.emplace_back("ivf", IVFIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .with_n_list(4)
                                  .with_n_iters(2)
                                  .build());
#if DISKANN_SUPPORTED
  targets.emplace_back("diskann", DiskAnnIndexParamBuilder()
                                      .with_data_type(DataType::DT_FP32)
                                      .with_metric_type(MetricType::kL2sq)
                                      .with_dimension(kDimension)
                                      .with_max_degree(8)
                                      .with_list_size(16)
                                      .with_pq_chunk_num(4)
                                      .build());
#endif

  auto injector = std::make_shared<SustainedDumpOom>();
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(injector);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  struct LoggerGuard {
    int level;
    ailego::Logger::Pointer prev;
    ~LoggerGuard() {
      g_fail_new_sustained = false;
      g_fail_new_countdown = -1;
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(prev));
    }
  } logger_guard{previous_level, std::move(previous_logger)};

  for (const auto &entry : targets) {
    const char *tag = entry.first;
    const auto &param = entry.second;
    SCOPED_TRACE(tag);
    const fs::path case_dir = directory_ / (std::string("staged_oom_") + tag);
    ASSERT_TRUE(fs::create_directories(case_dir));
    const fs::path dst_path = case_dir / "existing.index";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);

    // Seed existing readable index (64 rows).
    {
      auto old_idx = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, old_idx);
      ASSERT_EQ(0, old_idx->open(dst_utf8, {mmap, true}));
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(i, 1000.0F);
        ASSERT_EQ(0, old_idx->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, old_idx->train());
      ASSERT_EQ(0, old_idx->close());
    }
    const std::string old_bytes = read_bytes(dst_path);
    ASSERT_FALSE(old_bytes.empty());

    // Open with BufferPool so direct train() reads external paged input and
    // takes the staged replacement branch.
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(dst_utf8, {bufpool, true}));
    for (uint32_t i = 0; i < kNewCount; ++i) {
      const auto row = make_row(i, 50000.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
    }

    g_fail_new_hits = 0;
    injector->arm();
    const int ret = target->train();
    g_fail_new_sustained = false;

    EXPECT_EQ(core::IndexError_NoMemory, ret);
    EXPECT_GT(g_fail_new_hits, 0);
    EXPECT_FALSE(target->is_trained());
    // Existing target must remain byte-for-byte intact and readable, and no
    // private staging directory may be left behind.
    EXPECT_EQ(old_bytes, read_bytes(dst_path));
    EXPECT_FALSE(has_staging_dir(case_dir));
    {
      auto verify_old = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, verify_old);
      ASSERT_EQ(0, verify_old->open(dst_utf8, {mmap, false, true}));
      ASSERT_EQ(kOldCount, verify_old->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify_old->fetch(0, &fetched));
      const auto expected_old = make_row(0, 1000.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected_old.data()),
                            sizeof(expected_old)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify_old->close());
    }

    // Retry on the same target succeeds and replaces with 128 new rows.
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(kNewCount, target->get_doc_count());
    EXPECT_FALSE(has_staging_dir(case_dir));
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(kNewCount - 1, &fetched));
    const auto expected_new = make_row(kNewCount - 1, 50000.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected_new.data()),
                          sizeof(expected_new)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, target->close());
  }
}

TEST_F(SharedBuildInputTest,
       DirectBuildReleasesInputBeforeBufferPoolOpenAndPreservesKDumpedSemantics) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bufpool = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 16;

  class InspectableIvf : public IVFIndex {
   public:
    int initialize(const BaseIndexParam &param) {
      return init(param);
    }
    std::weak_ptr<core::IndexBuilder> builder_ref() const {
      return builder_;
    }
    std::weak_ptr<core::IndexConverter> converter_ref() const {
      return converter_;
    }
    std::weak_ptr<BufferedInput> buffered_input_ref() const {
      return buffered_input_;
    }
    core::IndexStorage::Pointer storage_ref() const {
      return storage_;
    }
    core::IndexReformer::Pointer replace_reformer(
        core::IndexReformer::Pointer next) {
      return std::exchange(reformer_, std::move(next));
    }
  };

  class InspectableLegacyIvf : public InspectableIvf {
   protected:
    int create_and_init_converter_reformer(
        const QuantizerParam &param,
        const BaseIndexParam &index_param) override {
      return Index::create_and_init_converter_reformer(param, index_param);
    }
  };

#if DISKANN_SUPPORTED
  class InspectableDiskAnn : public DiskAnnIndex {
   public:
    int initialize(const BaseIndexParam &param) {
      return init(param);
    }
    std::weak_ptr<core::IndexBuilder> builder_ref() const {
      return builder_;
    }
    std::weak_ptr<core::IndexConverter> converter_ref() const {
      return converter_;
    }
    std::weak_ptr<BufferedInput> buffered_input_ref() const {
      return buffered_input_;
    }
    core::IndexStorage::Pointer storage_ref() const {
      return storage_;
    }
    core::IndexReformer::Pointer replace_reformer(
        core::IndexReformer::Pointer next) {
      return std::exchange(reformer_, std::move(next));
    }
  };
#endif

  class FailingLoadReformer final : public core::IndexReformer {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    int unload() override {
      return 0;
    }
    int load(core::IndexStorage::Pointer) override {
      return core::IndexError_ReadData;
    }
  };

  // Logger hook that captures bypass-only notices, counts build/dump starts,
  // and applies external MemoryReservation right at dump tail before kDumped
  // releases BufferedInput and BufferReadStorage::open() evaluates admission.
  class DumpTailPressureLogger final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "bypass-only mode") != nullptr) {
        saw_bypass_only_.store(true, std::memory_order_relaxed);
      }
      if (std::strstr(format, "Begin IVFBuilder::build") != nullptr ||
          std::strstr(format, "Start DiskAnnBuilder::build") != nullptr) {
        build_begins_.fetch_add(1, std::memory_order_relaxed);
      }
      if (std::strstr(format, "Begin IVFBuilder::dump") != nullptr ||
          std::strstr(format, "Begin DiskAnnBuilder::dump") != nullptr) {
        dump_begins_.fetch_add(1, std::memory_order_relaxed);
      }
      if (std::strstr(format, "End IVFBuilder::dump") != nullptr ||
          std::strstr(format, "DiskAnn Index File Dumped") != nullptr) {
        if (arm_pressure_.exchange(false, std::memory_order_relaxed)) {
          auto &pool = ailego::MemoryLimitPool::get_instance();
          const size_t avail = pool.available();
          if (avail > target_free_while_input_held_) {
            const size_t grab = avail - target_free_while_input_held_;
            pressure_.add(grab);
            pressure_applied_.store(true, std::memory_order_relaxed);
            held_at_dump_tail_.store(pool.used() - base_used_ - grab,
                                     std::memory_order_relaxed);
          }
        }
      }
    }

    void arm(size_t base_used, size_t target_free_while_input_held) {
      pressure_ = {};
      base_used_ = base_used;
      target_free_while_input_held_ = target_free_while_input_held;
      pressure_applied_.store(false, std::memory_order_relaxed);
      held_at_dump_tail_.store(0, std::memory_order_relaxed);
      saw_bypass_only_.store(false, std::memory_order_relaxed);
      arm_pressure_.store(true, std::memory_order_relaxed);
    }
    void release_pressure() {
      arm_pressure_.store(false, std::memory_order_relaxed);
      pressure_ = {};
    }
    void reset_counts() {
      build_begins_.store(0, std::memory_order_relaxed);
      dump_begins_.store(0, std::memory_order_relaxed);
      saw_bypass_only_.store(false, std::memory_order_relaxed);
    }
    bool pressure_applied() const {
      return pressure_applied_.load(std::memory_order_relaxed);
    }
    size_t held_at_dump_tail() const {
      return held_at_dump_tail_.load(std::memory_order_relaxed);
    }
    bool saw_bypass_only() const {
      return saw_bypass_only_.load(std::memory_order_relaxed);
    }
    int build_begins() const {
      return build_begins_.load(std::memory_order_relaxed);
    }
    int dump_begins() const {
      return dump_begins_.load(std::memory_order_relaxed);
    }

   private:
    std::atomic<bool> arm_pressure_{false};
    std::atomic<bool> pressure_applied_{false};
    std::atomic<bool> saw_bypass_only_{false};
    std::atomic<int> build_begins_{0};
    std::atomic<int> dump_begins_{0};
    std::atomic<size_t> held_at_dump_tail_{0};
    size_t base_used_{0};
    size_t target_free_while_input_held_{0};
    ailego::MemoryReservation pressure_;
  };

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>((id % 127) + 1) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };

  auto logger = std::make_shared<DumpTailPressureLogger>();
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(logger);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  struct LoggerGuard {
    int level;
    ailego::Logger::Pointer prev;
    std::shared_ptr<DumpTailPressureLogger> hook;
    ~LoggerGuard() {
      hook->release_pressure();
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(prev));
    }
  } logger_guard{previous_level, std::move(previous_logger), logger};

  // Part A: Dump-tail pressure leaves < (output_metadata + page_size) free
  // while BufferedInput is still held, and >= (output_metadata + page_size)
  // once kDumped releases BufferedInput + converter_ before storage_->open().
  enum class CaseKind { kIvfFp32, kIvfLegacyFp16, kDiskAnnFp32, kDiskAnnFp16 };
  std::vector<CaseKind> cases = {CaseKind::kIvfFp32, CaseKind::kIvfLegacyFp16};
#if DISKANN_SUPPORTED
  cases.push_back(CaseKind::kDiskAnnFp32);
  cases.push_back(CaseKind::kDiskAnnFp16);
#endif
  auto &pool = ailego::MemoryLimitPool::get_instance();

  for (CaseKind kind : cases) {
    const bool is_ivf =
        (kind == CaseKind::kIvfFp32 || kind == CaseKind::kIvfLegacyFp16);
    const bool expect_converter =
        (kind == CaseKind::kIvfLegacyFp16 || kind == CaseKind::kDiskAnnFp16);
    const uint32_t row_count = is_ivf ? 4096u : 1024u;
    SCOPED_TRACE(static_cast<int>(kind));

    const fs::path path =
        directory_ /
        ("bufpool_cache_admit_" + std::to_string(static_cast<int>(kind)) + ".idx");
    const std::string path_utf8 = ailego::FileHelper::PathToUtf8(path);

    Index::Pointer idx;
    std::weak_ptr<core::IndexConverter> conv_ref;
    std::weak_ptr<BufferedInput> input_ref;
    std::function<core::IndexStorage::Pointer()> get_storage;

    if (is_ivf) {
      auto param =
          IVFIndexParamBuilder()
              .with_data_type(DataType::DT_FP32)
              .with_metric_type(MetricType::kL2sq)
              .with_dimension(kDimension)
              .with_n_list(8)
              .with_n_iters(2)
              .with_quantizer_param(QuantizerParam(
                  expect_converter ? QuantizerType::kFP16 : QuantizerType::kNone))
              .build();
      std::shared_ptr<InspectableIvf> ivf =
          expect_converter ? std::make_shared<InspectableLegacyIvf>()
                           : std::make_shared<InspectableIvf>();
      ASSERT_EQ(0, ivf->initialize(*param));
      idx = ivf;
      ASSERT_EQ(0, idx->open(path_utf8, {bufpool, true}));
      conv_ref = ivf->converter_ref();
      input_ref = ivf->buffered_input_ref();
      get_storage = [ivf]() { return ivf->storage_ref(); };
    } else {
#if DISKANN_SUPPORTED
      auto param =
          DiskAnnIndexParamBuilder()
              .with_data_type(DataType::DT_FP32)
              .with_metric_type(MetricType::kL2sq)
              .with_dimension(kDimension)
              .with_max_degree(8)
              .with_list_size(16)
              .with_pq_chunk_num(4)
              .with_quantizer_param(QuantizerParam(
                  expect_converter ? QuantizerType::kFP16 : QuantizerType::kNone))
              .build();
      auto diskann = std::make_shared<InspectableDiskAnn>();
      ASSERT_EQ(0, diskann->initialize(*param));
      idx = diskann;
      ASSERT_EQ(0, idx->open(path_utf8, {bufpool, true}));
      conv_ref = diskann->converter_ref();
      input_ref = diskann->buffered_input_ref();
      get_storage = [diskann]() { return diskann->storage_ref(); };
#endif
    }

    ASSERT_FALSE(input_ref.expired());
    if (expect_converter) {
      ASSERT_FALSE(conv_ref.expired());
    }

    const size_t base_used = pool.used();
    for (uint32_t i = 0; i < row_count; ++i) {
      const auto row = make_row(i);
      ASSERT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, i));
    }
    const size_t input_held = pool.used() - base_used;
    ASSERT_GT(input_held, 0u);

    // Leave strictly less than one vector page (kVectorPageSize) free while
    // BufferedInput is still held, so BufferReadStorage::open() would be forced
    // into bypass-only if BufferedInput (or converter_->result() -> BufferedInput)
    // were not released at kDumped; once released, input_held + half page easily
    // covers output metadata + one vector page.
    logger->arm(base_used, ailego::kVectorPageSize / 2);
    ASSERT_EQ(0, idx->train());
    EXPECT_TRUE(logger->pressure_applied());
    EXPECT_GT(logger->held_at_dump_tail(), 0u);
    EXPECT_TRUE(idx->is_trained());
    EXPECT_TRUE(input_ref.expired());
    if (expect_converter) {
      EXPECT_TRUE(conv_ref.expired());
    }
    EXPECT_FALSE(logger->saw_bypass_only());
    auto storage = get_storage();
    ASSERT_NE(nullptr, storage);
    auto vbp = storage->vec_buffer_pool();
    ASSERT_NE(nullptr, vbp);
    EXPECT_TRUE(vbp->cache_enabled());
    EXPECT_EQ(row_count, idx->get_doc_count());
    EXPECT_NE(nullptr, idx->create_index_provider());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, idx->fetch(row_count - 1, &fetched));
    ASSERT_EQ(0, idx->close());
    logger->release_pressure();
  }

  // Part B: BufferPool kDumped open failure releases build inputs, enforces
  // fetch=NoReady / get_doc_count=published / provider=nullptr /
  // merge(non-empty)=Unsupported / merge(empty)=0 / as-source=NoReady, and
  // retry train() only reopens the published file with page cache enabled.
  auto other_flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .build();
  const fs::path other_path = directory_ / "kdumped_other.flat";
  auto other = IndexFactory::CreateAndInitIndex(*other_flat_param);
  ASSERT_NE(nullptr, other);
  ASSERT_EQ(0, other->open(ailego::FileHelper::PathToUtf8(other_path),
                           {StorageOptions::StorageType::kMMAP, true}));
  {
    const auto row0 = make_row(0);
    ASSERT_EQ(0, other->add(VectorData{DenseVector{row0.data()}}, 0));
  }

  for (bool is_ivf : {true
#if DISKANN_SUPPORTED
                      ,
                      false
#endif
       }) {
    SCOPED_TRACE(is_ivf ? "ivf_kdumped" : "diskann_kdumped");
    const uint32_t row_count = 128;
    const fs::path path =
        directory_ / (is_ivf ? "kdumped_ivf.idx" : "kdumped_diskann.idx");
    const std::string path_utf8 = ailego::FileHelper::PathToUtf8(path);

    Index::Pointer target;
    std::weak_ptr<core::IndexBuilder> builder_ref;
    std::weak_ptr<core::IndexConverter> conv_ref;
    std::weak_ptr<BufferedInput> input_ref;
    core::IndexReformer::Pointer saved_reformer;
    std::function<void()> restore_reformer;
    std::function<core::IndexStorage::Pointer()> get_storage;

    if (is_ivf) {
      auto param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                       .build();
      auto ivf = std::make_shared<InspectableLegacyIvf>();
      ASSERT_EQ(0, ivf->initialize(*param));
      saved_reformer =
          ivf->replace_reformer(std::make_shared<FailingLoadReformer>());
      target = ivf;
      ASSERT_EQ(0, target->open(path_utf8, {bufpool, true}));
      builder_ref = ivf->builder_ref();
      conv_ref = ivf->converter_ref();
      input_ref = ivf->buffered_input_ref();
      restore_reformer = [ivf, &saved_reformer]() {
        ivf->replace_reformer(std::move(saved_reformer));
      };
      get_storage = [ivf]() { return ivf->storage_ref(); };
    } else {
#if DISKANN_SUPPORTED
      auto param = DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                       .build();
      auto diskann = std::make_shared<InspectableDiskAnn>();
      ASSERT_EQ(0, diskann->initialize(*param));
      saved_reformer =
          diskann->replace_reformer(std::make_shared<FailingLoadReformer>());
      target = diskann;
      ASSERT_EQ(0, target->open(path_utf8, {bufpool, true}));
      builder_ref = diskann->builder_ref();
      conv_ref = diskann->converter_ref();
      input_ref = diskann->buffered_input_ref();
      restore_reformer = [diskann, &saved_reformer]() {
        diskann->replace_reformer(std::move(saved_reformer));
      };
      get_storage = [diskann]() { return diskann->storage_ref(); };
#endif
    }

    ASSERT_FALSE(conv_ref.expired());
    ASSERT_FALSE(input_ref.expired());
    for (uint32_t i = 0; i < row_count; ++i) {
      const auto row = make_row(i);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
    }

    logger->reset_counts();
    EXPECT_EQ(core::IndexError_ReadData, target->train());
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(builder_ref.expired());
    EXPECT_TRUE(conv_ref.expired());
    EXPECT_TRUE(input_ref.expired());
    EXPECT_EQ(row_count, target->get_doc_count());
    EXPECT_EQ(nullptr, target->create_index_provider());
    VectorDataBuffer fetched;
    EXPECT_EQ(core::IndexError_NoReady, target->fetch(0, &fetched));
    EXPECT_EQ(0, target->merge({}, {}));
    EXPECT_EQ(core::IndexError_Unsupported, target->merge({other}, {}));
    EXPECT_EQ(core::IndexError_NoReady, other->merge({target}, {}));

    const std::string published_bytes = read_bytes(path);
    ASSERT_FALSE(published_bytes.empty());

    // Restore reformer and retry train(): must only reopen the published file
    // without rebuilding or redumping, enable page cache, and restore reads.
    restore_reformer();
    logger->reset_counts();
    ASSERT_EQ(0, target->train());
    EXPECT_EQ(0, logger->build_begins());
    EXPECT_EQ(0, logger->dump_begins());
    EXPECT_EQ(published_bytes, read_bytes(path));
    EXPECT_TRUE(target->is_trained());
    EXPECT_NE(nullptr, target->create_index_provider());
    EXPECT_EQ(row_count, target->get_doc_count());
    auto storage = get_storage();
    ASSERT_NE(nullptr, storage);
    auto vbp = storage->vec_buffer_pool();
    ASSERT_NE(nullptr, vbp);
    EXPECT_TRUE(vbp->cache_enabled());
    ASSERT_EQ(0, target->fetch(row_count - 1, &fetched));
    ASSERT_EQ(0, target->close());
  }

  ASSERT_EQ(0, other->close());
}

namespace {

struct FlatProviderFaultControl {
  std::function<bool()> fail_provider_when{};
  std::function<bool()> fail_iterator_when{};
  int fail_iterator_skip{0};
  size_t provider_calls{0};
  size_t iterator_calls{0};
  size_t rows_iterated{0};
  size_t completed_iters{0};
  bool provider_oom_fired{false};
  bool iterator_oom_fired{false};
  bool iterator_null_oom_fired{false};

  void reset_phase() {
    fail_provider_when = {};
    fail_iterator_when = {};
    fail_iterator_skip = 0;
    provider_calls = 0;
    iterator_calls = 0;
    rows_iterated = 0;
    completed_iters = 0;
    provider_oom_fired = false;
    iterator_oom_fired = false;
    iterator_null_oom_fired = false;
  }
};

class ObservingProviderIterator final : public core::IndexProvider::Iterator {
 public:
  ObservingProviderIterator(core::IndexProvider::Iterator::Pointer delegate,
                            std::shared_ptr<FlatProviderFaultControl> ctrl)
      : delegate_(std::move(delegate)), ctrl_(std::move(ctrl)) {
    if (!delegate_ || !delegate_->is_valid()) {
      mark_done();
    }
  }

  const void *data() const override {
    return delegate_->data();
  }
  bool is_valid() const override {
    const bool valid = delegate_->is_valid();
    if (!valid) {
      mark_done();
    }
    return valid;
  }
  uint64_t key() const override {
    return delegate_->key();
  }
  void next() override {
    ++ctrl_->rows_iterated;
    delegate_->next();
    if (!delegate_->is_valid()) {
      mark_done();
    }
  }
  int status() const override {
    return delegate_->status();
  }

 private:
  void mark_done() const {
    if (!done_) {
      done_ = true;
      ++ctrl_->completed_iters;
    }
  }

  core::IndexProvider::Iterator::Pointer delegate_{};
  std::shared_ptr<FlatProviderFaultControl> ctrl_{};
  mutable bool done_{false};
};

class ObservingFlatProvider final : public core::IndexProvider,
                                    public core::StableVectorHolder {
 public:
  ObservingFlatProvider(core::IndexProvider::Pointer delegate,
                        std::shared_ptr<FlatProviderFaultControl> ctrl)
      : delegate_(std::move(delegate)), ctrl_(std::move(ctrl)) {}

  size_t count() const override {
    return delegate_->count();
  }
  size_t dimension() const override {
    return delegate_->dimension();
  }
  core::IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }
  size_t element_size() const override {
    return delegate_->element_size();
  }
  const void *get_vector(uint64_t key) const override {
    return delegate_->get_vector(key);
  }
  int get_vector(uint64_t key,
                 core::IndexStorage::MemoryBlock &block) const override {
    return delegate_->get_vector(key, block);
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    auto *stable = dynamic_cast<core::StableVectorHolder *>(delegate_.get());
    if (!stable) return core::IndexError_NotImplemented;
    return stable->retain_stable_data(lifetime);
  }
  const std::string &owner_class() const override {
    return delegate_->owner_class();
  }
  core::IndexProvider::Iterator::Pointer create_iterator() override {
    ++ctrl_->iterator_calls;
    if (ctrl_->fail_iterator_when && ctrl_->fail_iterator_when()) {
      ctrl_->fail_iterator_when = {};
      struct CountdownGuard {
        ~CountdownGuard() {
          g_fail_new_countdown = -1;
        }
      } guard;
      g_fail_new_countdown = ctrl_->fail_iterator_skip;
      core::IndexProvider::Iterator::Pointer iter;
      try {
        iter = delegate_->create_iterator();
      } catch (const std::bad_alloc &) {
        ctrl_->iterator_oom_fired = true;
        throw;
      }
      g_fail_new_countdown = -1;
      ctrl_->iterator_null_oom_fired = (iter == nullptr);
      ctrl_->iterator_oom_fired = (iter == nullptr);
      return iter;
    }
    auto iter = delegate_->create_iterator();
    if (!iter) return nullptr;
    return std::make_unique<ObservingProviderIterator>(std::move(iter), ctrl_);
  }

 private:
  core::IndexProvider::Pointer delegate_{};
  std::shared_ptr<FlatProviderFaultControl> ctrl_{};
};

class ObservingFlatStreamer final : public core::IndexStreamer {
 public:
  ObservingFlatStreamer(core::IndexStreamer::Pointer delegate,
                        std::shared_ptr<FlatProviderFaultControl> ctrl)
      : delegate_(std::move(delegate)), ctrl_(std::move(ctrl)) {}

  int open(core::IndexStorage::Pointer stg) override {
    return delegate_->open(std::move(stg));
  }
  int flush(uint64_t check_point) override {
    return delegate_->flush(check_point);
  }
  int close() override {
    return delegate_->close();
  }
  int cleanup() override {
    return delegate_->cleanup();
  }
  const Stats &stats() const override {
    return delegate_->stats();
  }
  const core::IndexMeta &meta() const override {
    return delegate_->meta();
  }
  core::IndexProvider::Pointer create_provider() const override {
    ++ctrl_->provider_calls;
    if (ctrl_->fail_provider_when && ctrl_->fail_provider_when()) {
      ctrl_->fail_provider_when = {};
      struct CountdownGuard {
        ~CountdownGuard() {
          g_fail_new_countdown = -1;
        }
      } guard;
      g_fail_new_countdown = 0;
      auto provider = delegate_->create_provider();
      g_fail_new_countdown = -1;
      ctrl_->provider_oom_fired = (provider == nullptr);
      return provider;
    }
    auto provider = delegate_->create_provider();
    if (!provider) return nullptr;
    return std::make_shared<ObservingFlatProvider>(std::move(provider), ctrl_);
  }

 private:
  core::IndexStreamer::Pointer delegate_{};
  std::shared_ptr<FlatProviderFaultControl> ctrl_{};
};

class FaultInjectingFlatIndex final : public core_interface::FlatIndex {
 public:
  using core_interface::Index::init;

  void install_observer(const std::shared_ptr<FlatProviderFaultControl> &ctrl) {
    ASSERT_NE(nullptr, streamer_);
    streamer_ = std::make_shared<ObservingFlatStreamer>(streamer_, ctrl);
  }
};

}  // namespace

TEST_F(SharedBuildInputTest,
       IvfMergeDumpRetryRecoversFromProviderAndIteratorAllocFailure) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  for (bool consecutive_keys : {false, true}) {
    SCOPED_TRACE(consecutive_keys ? "consecutive_keys" : "sparse_keys");
    const fs::path case_dir =
        directory_ / (consecutive_keys ? "ivf_prov_oom_consec"
                                       : "ivf_prov_oom_sparse");
    ASSERT_TRUE(fs::create_directories(case_dir));

    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_use_id_map(true)
                          .build();
    auto source = std::make_shared<FaultInjectingFlatIndex>();
    ASSERT_EQ(0, source->init(*flat_param));
    Index::Pointer source_base = source;
    ASSERT_EQ(0, source_base->open(
                     ailego::FileHelper::PathToUtf8(case_dir / "src.flat"),
                     {mmap, true}));
    auto streamer = source_base->index_searcher();
    ASSERT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                     kDimension);
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i);
      const uint64_t key = consecutive_keys ? i : static_cast<uint64_t>(i) * 2;
      ASSERT_EQ(0, streamer->add_impl(key, row.data(), qmeta, ctx));
    }
    ASSERT_EQ(0, source_base->train());
    ASSERT_EQ(kCount, source_base->get_doc_count());

    auto ctrl = std::make_shared<FlatProviderFaultControl>();
    source->install_observer(ctrl);

    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(4)
                         .with_n_iters(2)
                         .build();
    const fs::path dst_path = case_dir / "dst.ivf";
    ASSERT_TRUE(fs::create_directory(dst_path));

    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {mmap, true}));

    size_t filter_calls = 0;
    std::vector<uint32_t> expected_ids;
    IndexFilter filter;
    filter.set([&](uint64_t logical_id) {
      ++filter_calls;
      const uint64_t ord = consecutive_keys ? logical_id : (logical_id / 2);
      return (ord % 4) == 3;  // keep 48 of 64
    });
    for (uint32_t i = 0; i < kCount; ++i) {
      if ((i % 4) != 3) expected_ids.push_back(i);
    }

    // Initial merge builds IVF and fails dump on blocked dst_path, releasing
    // source_reader_ so subsequent train() retries must rebuild OrdinalMap.
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source_base}, filter));
    EXPECT_FALSE(target->is_trained());
    const size_t planned_filter_calls = filter_calls;
    EXPECT_EQ(kCount, planned_filter_calls);
    ASSERT_TRUE(fs::remove(dst_path));

    // 1. Real FlatStreamer::create_provider() nothrow OOM during OrdinalMap
    //    rebuild.
    ctrl->reset_phase();
    ctrl->fail_provider_when = []() { return true; };
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_TRUE(ctrl->provider_oom_fired);
    EXPECT_EQ(0u, ctrl->completed_iters);
    EXPECT_FALSE(target->is_trained());
    EXPECT_FALSE(fs::exists(dst_path));
    EXPECT_EQ(planned_filter_calls, filter_calls);

    // 2. Real FlatStreamerEntity::creater_iterator() OOM during OrdinalMap
    //    rebuild — sweep allocation steps until the nothrow null-return path
    //    fires (covering both throwing clone allocations and nothrow nullptr).
    bool saw_null_iterator = false;
    for (int skip = 0; skip < 16 && !saw_null_iterator; ++skip) {
      SCOPED_TRACE(::testing::Message() << "ivf_iter_skip=" << skip);
      ctrl->reset_phase();
      ctrl->fail_iterator_skip = skip;
      ctrl->fail_iterator_when = []() { return true; };
      const int ret = target->train();
      EXPECT_EQ(core::IndexError_NoMemory, ret);
      EXPECT_TRUE(ctrl->iterator_oom_fired);
      EXPECT_EQ(0u, ctrl->completed_iters);
      EXPECT_FALSE(target->is_trained());
      EXPECT_FALSE(fs::exists(dst_path));
      EXPECT_EQ(planned_filter_calls, filter_calls);
      if (ctrl->iterator_null_oom_fired) {
        saw_null_iterator = true;
      }
    }
    EXPECT_TRUE(saw_null_iterator);

    // 3. Let OrdinalMap rebuild complete, then inject real create_provider()
    //    OOM on the first OrdinalReader::select_source() vector read.
    ctrl->reset_phase();
    ctrl->fail_provider_when = [&]() { return ctrl->completed_iters > 0; };
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_EQ(1u, ctrl->completed_iters);
    EXPECT_TRUE(ctrl->provider_oom_fired);
    EXPECT_FALSE(target->is_trained());
    EXPECT_FALSE(fs::exists(dst_path));
    EXPECT_EQ(planned_filter_calls, filter_calls);

    // 4. With faults cleared, retrying train() on the same target succeeds
    //    without re-running filter and publishes all kept vectors intact.
    ctrl->reset_phase();
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(planned_filter_calls, filter_calls);
    ASSERT_EQ(expected_ids.size(), target->get_doc_count());
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {mmap, false, true}));
    ASSERT_EQ(expected_ids.size(), reopened->get_doc_count());
    for (uint32_t out_id = 0; out_id < expected_ids.size(); ++out_id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(out_id, &fetched)) << "out_id=" << out_id;
      const auto expected = make_row(expected_ids[out_id]);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
          << "out_id=" << out_id;
    }
    ASSERT_EQ(0, reopened->close());

    // 5. Closing the source before retry still returns IndexError_NoReady.
    const fs::path closed_dst = case_dir / "closed_dst.ivf";
    ASSERT_TRUE(fs::create_directory(closed_dst));
    auto target_closed = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target_closed);
    ASSERT_EQ(0, target_closed->open(ailego::FileHelper::PathToUtf8(closed_dst),
                                     {mmap, true}));
    EXPECT_EQ(core::IndexError_CreateFile,
              target_closed->merge({source_base}, filter));
    ASSERT_TRUE(fs::remove(closed_dst));
    ASSERT_EQ(0, source_base->close());
    EXPECT_EQ(core::IndexError_NoReady, target_closed->train());
    EXPECT_FALSE(fs::exists(closed_dst));
    ASSERT_EQ(0, target_closed->close());
  }
}

#if DISKANN_SUPPORTED
TEST_F(
    SharedBuildInputTest,
    DiskAnnMergeDumpSequentialSourceSwitchRecoversFromProviderAndIteratorAllocFailure) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDimension = 16;
  constexpr uint32_t kSource0Count = 1280;
  constexpr uint32_t kSource1Count = 1280;

  auto make_row = [](uint32_t src_idx, uint32_t row_idx) {
    std::array<float, kDimension> row;
    const float base = src_idx == 0 ? 10.0F : 5000.0F;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(row_idx + 1) +
               static_cast<float>(d) * 0.25F;
    }
    return row;
  };

  const fs::path case_dir = directory_ / "diskann_seq_switch_oom";
  ASSERT_TRUE(fs::create_directories(case_dir));

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .with_use_id_map(true)
                              .build();

  auto make_flat_source = [&](uint32_t src_idx, uint32_t count,
                              const std::string &name,
                              std::shared_ptr<FlatProviderFaultControl> *out_c)
      -> Index::Pointer {
    auto src = std::make_shared<FaultInjectingFlatIndex>();
    EXPECT_EQ(0, src->init(*flat_param));
    Index::Pointer base = src;
    EXPECT_EQ(
        0, base->open(ailego::FileHelper::PathToUtf8(case_dir / name),
                      {mmap, true}));
    auto streamer = base->index_searcher();
    EXPECT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    EXPECT_NE(nullptr, ctx);
    const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32,
                                     kDimension);
    for (uint32_t i = 0; i < count; ++i) {
      const auto row = make_row(src_idx, i);
      // Non-consecutive keys force an ordinal key map larger than the 6 KiB
      // dump budget below.
      EXPECT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2, row.data(),
                                      qmeta, ctx));
    }
    EXPECT_EQ(0, base->train());
    EXPECT_EQ(count, base->get_doc_count());
    *out_c = std::make_shared<FlatProviderFaultControl>();
    src->install_observer(*out_c);
    return base;
  };

  std::shared_ptr<FlatProviderFaultControl> ctrl0;
  std::shared_ptr<FlatProviderFaultControl> ctrl1;
  auto src0 = make_flat_source(0, kSource0Count, "src0.flat", &ctrl0);
  auto src1 = make_flat_source(1, kSource1Count, "src1.flat", &ctrl1);

  const auto diskann_param = DiskAnnIndexParamBuilder()
                                 .with_data_type(DataType::DT_FP32)
                                 .with_metric_type(MetricType::kL2sq)
                                 .with_dimension(kDimension)
                                 .with_max_degree(8)
                                 .with_list_size(16)
                                 .with_pq_chunk_num(4)
                                 .build();
  const fs::path dst_path = case_dir / "merged.diskann";
  ASSERT_TRUE(fs::create_directory(dst_path));
  auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                            {bp, true}));

  size_t filter_calls = 0;
  std::vector<std::pair<uint32_t, uint32_t>> expected_rows;
  IndexFilter filter;
  filter.set([&](uint64_t logical_id) {
    ++filter_calls;
    return ((logical_id / 2) % 8) == 7;  // keep 7/8 of each source -> 2240 kept
  });
  for (uint32_t i = 0; i < kSource0Count; ++i) {
    const uint64_t logical_id = static_cast<uint64_t>(i) * 2;
    if (((logical_id / 2) % 8) != 7) expected_rows.emplace_back(0u, i);
  }
  for (uint32_t i = 0; i < kSource1Count; ++i) {
    const uint64_t logical_id =
        static_cast<uint64_t>(kSource0Count) + static_cast<uint64_t>(i) * 2;
    if (((logical_id / 2) % 8) != 7) expected_rows.emplace_back(1u, i);
  }

  // Build DiskANN graph first and fail initial publish on blocked dst_path.
  EXPECT_EQ(core::IndexError_CreateFile,
            target->merge({src0, src1}, filter));
  EXPECT_FALSE(target->is_trained());
  const size_t planned_filter_calls = filter_calls;
  EXPECT_EQ(kSource0Count + kSource1Count, planned_filter_calls);
  ASSERT_TRUE(fs::remove(dst_path));

  // Leave 6 KiB of BP budget: too small for the ~9 KiB ordinal key map,
  // forcing DiskAnnBuilderEntity::dump() to fall back to sequential iteration.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kRemaining = 6UL << 10;
  ASSERT_GT(pool.capacity(), pool.used() + kRemaining);
  ailego::MemoryReservation filler;
  ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kRemaining));

  // 1. Inject real create_provider() OOM specifically when sequential
  //    iteration finishes source 0 and transitions to source 1.
  ctrl0->reset_phase();
  ctrl1->reset_phase();
  ctrl1->fail_provider_when = [&]() {
    return ctrl0->completed_iters == 1 && ctrl1->rows_iterated == 0;
  };
  EXPECT_EQ(core::IndexError_NoMemory, target->train());
  EXPECT_EQ(1u, ctrl0->completed_iters);
  EXPECT_EQ(kSource0Count, ctrl0->rows_iterated);
  EXPECT_EQ(0u, ctrl1->rows_iterated);
  EXPECT_TRUE(ctrl1->provider_oom_fired);
  EXPECT_FALSE(target->is_trained());
  EXPECT_FALSE(fs::exists(dst_path));
  EXPECT_EQ(planned_filter_calls, filter_calls);

  // 2. Inject real create_iterator() OOM at the exact same source 0 -> source
  //    1 transition, sweeping until the nothrow null-return branch fires.
  bool saw_null_iterator = false;
  for (int skip = 0; skip < 16 && !saw_null_iterator; ++skip) {
    SCOPED_TRACE(::testing::Message() << "diskann_src1_iter_skip=" << skip);
    ctrl0->reset_phase();
    ctrl1->reset_phase();
    ctrl1->fail_iterator_skip = skip;
    ctrl1->fail_iterator_when = [&]() {
      return ctrl0->completed_iters == 1 && ctrl1->rows_iterated == 0;
    };
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_EQ(1u, ctrl0->completed_iters);
    EXPECT_EQ(kSource0Count, ctrl0->rows_iterated);
    EXPECT_EQ(0u, ctrl1->rows_iterated);
    EXPECT_TRUE(ctrl1->iterator_oom_fired);
    EXPECT_FALSE(target->is_trained());
    EXPECT_FALSE(fs::exists(dst_path));
    EXPECT_EQ(planned_filter_calls, filter_calls);
    if (ctrl1->iterator_null_oom_fired) {
      saw_null_iterator = true;
    }
  }
  EXPECT_TRUE(saw_null_iterator);

  // 3. Clear faults and retry train() on the same target under the same low
  //    budget: must finish sequential dump across both sources without
  //    re-running filter and publish all vectors intact.
  ctrl0->reset_phase();
  ctrl1->reset_phase();
  ASSERT_EQ(0, target->train());
  EXPECT_EQ(1u, ctrl0->completed_iters);
  EXPECT_EQ(1u, ctrl1->completed_iters);
  EXPECT_EQ(planned_filter_calls, filter_calls);
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(expected_rows.size(), target->get_doc_count());
  filler = {};
  ASSERT_EQ(0, target->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(dst_path),
                              {bp, false, true}));
  ASSERT_EQ(expected_rows.size(), reopened->get_doc_count());
  for (uint32_t sample :
       {0u, 1119u, 1120u, static_cast<uint32_t>(expected_rows.size() - 1)}) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(sample, &fetched)) << "sample=" << sample;
    const auto [src_idx, row_idx] = expected_rows[sample];
    const auto expected = make_row(src_idx, row_idx);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data)
        << "sample=" << sample;
  }
  ASSERT_EQ(0, reopened->close());

  // 4. Closing source 1 before retry still returns IndexError_NoReady on
  //    source switch.
  const fs::path closed_dst = case_dir / "closed.diskann";
  ASSERT_TRUE(fs::create_directory(closed_dst));
  auto target_closed = IndexFactory::CreateAndInitIndex(*diskann_param);
  ASSERT_NE(nullptr, target_closed);
  ASSERT_EQ(0, target_closed->open(ailego::FileHelper::PathToUtf8(closed_dst),
                                   {bp, true}));
  EXPECT_EQ(core::IndexError_CreateFile,
            target_closed->merge({src0, src1}, filter));
  ASSERT_TRUE(fs::remove(closed_dst));
  ASSERT_EQ(0, src1->close());
  ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kRemaining));
  EXPECT_EQ(core::IndexError_NoReady, target_closed->train());
  EXPECT_FALSE(fs::exists(closed_dst));
  filler = {};
  ASSERT_EQ(0, target_closed->close());
  ASSERT_EQ(0, src0->close());
}
#endif

TEST_F(SharedBuildInputTest,
       MergeRejectsUnreadySourcesWithNoReadyAcrossStorageTypesAndPreservesReadyOom) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDim = 64;
  constexpr uint32_t kCount = 48;

  auto make_row = [](uint32_t i) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = static_cast<float>(i + 1) + static_cast<float>(d) * 0.125F;
    }
    return row;
  };

  const fs::path case_dir = directory_ / "unready_merge_sources";
  ASSERT_TRUE(fs::create_directories(case_dir));

  const auto target_ivf_param = IVFIndexParamBuilder()
                                    .with_data_type(DataType::DT_FP32)
                                    .with_metric_type(MetricType::kL2sq)
                                    .with_dimension(kDim)
                                    .with_n_list(4)
                                    .with_n_iters(2)
                                    .build();

  // 1. Untrained IVF and DiskANN sources across BOTH mmap and Buffer Pool must
  //    report nullptr from create_index_provider() and IndexError_NoReady from
  //    merge(), then merge cleanly into the same target after train().
  struct SourceCase {
    std::string tag;
    BaseIndexParam::Pointer param;
    StorageOptions::StorageType storage;
  };
  std::vector<SourceCase> builder_cases;
  for (auto st : {mmap, bp}) {
    const std::string st_tag = st == mmap ? "mmap" : "bp";
    builder_cases.push_back({"ivf_" + st_tag, target_ivf_param, st});
#if DISKANN_SUPPORTED
    builder_cases.push_back(
        {"diskann_" + st_tag,
         DiskAnnIndexParamBuilder()
             .with_data_type(DataType::DT_FP32)
             .with_metric_type(MetricType::kL2sq)
             .with_dimension(kDim)
             .with_max_degree(8)
             .with_list_size(16)
             .with_pq_chunk_num(4)
             .build(),
         st});
#endif
  }
#if RABITQ_SUPPORTED
  builder_cases.push_back({"ivf_rabitq_mmap",
                           IVFRabitqIndexParamBuilder()
                               .with_data_type(DataType::DT_FP32)
                               .with_metric_type(MetricType::kL2sq)
                               .with_dimension(kDim)
                               .with_n_list(2)
                               .build(),
                           mmap});
#endif

  for (const auto &sc : builder_cases) {
    SCOPED_TRACE(sc.tag);
    auto src = IndexFactory::CreateAndInitIndex(*sc.param);
    ASSERT_NE(nullptr, src);
    ASSERT_EQ(0, src->open(ailego::FileHelper::PathToUtf8(
                               case_dir / (sc.tag + "_src.idx")),
                           {sc.storage, true}));

    auto dst = IndexFactory::CreateAndInitIndex(*target_ivf_param);
    ASSERT_NE(nullptr, dst);
    ASSERT_EQ(0, dst->open(ailego::FileHelper::PathToUtf8(
                               case_dir / (sc.tag + "_dst.ivf")),
                           {mmap, true}));

    // Empty untrained source -> not ready.
    EXPECT_EQ(nullptr, src->create_index_provider());
    EXPECT_EQ(core::IndexError_NoReady, dst->merge({src}, {}));
    EXPECT_FALSE(dst->is_trained());

    // After add() but before train() -> still not ready.
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i);
      ASSERT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, i));
    }
    EXPECT_EQ(nullptr, src->create_index_provider());
    EXPECT_EQ(core::IndexError_NoReady, dst->merge({src}, {}));
    EXPECT_FALSE(dst->is_trained());

    // Once source finishes train(), provider is ready and the SAME target
    // merges cleanly.
    ASSERT_EQ(0, src->train());
    EXPECT_NE(nullptr, src->create_index_provider());
    if (sc.param->index_type != IndexType::kIVFRabitq) {
      ASSERT_EQ(0, dst->merge({src}, {}));
      EXPECT_TRUE(dst->is_trained());
      EXPECT_EQ(kCount, dst->get_doc_count());
    }
    ASSERT_EQ(0, dst->close());
    ASSERT_EQ(0, src->close());
  }

  // 2. Pending-quantizer-training HNSW (PQ) as source returns NoReady and
  //    nullptr provider, while HNSW as target still trains its quantizer via
  //    merge() and then becomes mergeable as a source into the same target.
  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDim)
                              .with_use_id_map(true)
                              .build();
  auto ready_flat_impl = std::make_shared<FaultInjectingFlatIndex>();
  ASSERT_EQ(0, ready_flat_impl->init(*flat_param));
  Index::Pointer ready_flat = ready_flat_impl;
  ASSERT_EQ(0, ready_flat->open(
                   ailego::FileHelper::PathToUtf8(case_dir / "ready.flat"),
                   {mmap, true}));
  for (uint32_t i = 0; i < kCount; ++i) {
    const auto row = make_row(i);
    ASSERT_EQ(0, ready_flat->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, ready_flat->flush());

  const auto pq_hnsw_param = HNSWIndexParamBuilder()
                                 .with_data_type(DataType::DT_FP32)
                                 .with_metric_type(MetricType::kL2sq)
                                 .with_dimension(kDim)
                                 .with_m(16)
                                 .with_ef_construction(64)
                                 .with_quantizer_param(PqQuantizerParam(8, 4))
                                 .build();
  for (auto st : {mmap, bp}) {
    const std::string st_tag = st == mmap ? "mmap" : "bp";
    SCOPED_TRACE("pq_hnsw_" + st_tag);
    auto pq_hnsw = IndexFactory::CreateAndInitIndex(*pq_hnsw_param);
    ASSERT_NE(nullptr, pq_hnsw);
    ASSERT_EQ(0, pq_hnsw->open(ailego::FileHelper::PathToUtf8(
                                   case_dir / ("pq_hnsw_" + st_tag + ".idx")),
                               {st, true}));

    auto dst = IndexFactory::CreateAndInitIndex(*target_ivf_param);
    ASSERT_NE(nullptr, dst);
    ASSERT_EQ(0, dst->open(ailego::FileHelper::PathToUtf8(
                               case_dir / ("pq_hnsw_dst_" + st_tag + ".ivf")),
                           {mmap, true}));

    EXPECT_EQ(nullptr, pq_hnsw->create_index_provider());
    EXPECT_EQ(core::IndexError_NoReady, dst->merge({pq_hnsw}, {}));
    EXPECT_FALSE(dst->is_trained());

    // PQ HNSW as merge target still trains its quantizer from ready_flat.
    ASSERT_EQ(0, pq_hnsw->merge({ready_flat}, {}));
    EXPECT_NE(nullptr, pq_hnsw->create_index_provider());
    EXPECT_EQ(kCount, pq_hnsw->get_doc_count());

    // Now ready, the SAME target merges from pq_hnsw cleanly.
    ASSERT_EQ(0, dst->merge({pq_hnsw}, {}));
    EXPECT_TRUE(dst->is_trained());
    EXPECT_EQ(kCount, dst->get_doc_count());

    ASSERT_EQ(0, dst->close());
    ASSERT_EQ(0, pq_hnsw->close());
  }

  // 3. A ready Flat source hitting real nothrow OOM during
  //    MergedProviderIndexHolder::init() still reports IndexError_NoMemory
  //    (not Runtime or NoReady), and the same target succeeds once OOM clears.
  auto ctrl = std::make_shared<FlatProviderFaultControl>();
  ready_flat_impl->install_observer(ctrl);
  auto oom_dst = IndexFactory::CreateAndInitIndex(*target_ivf_param);
  ASSERT_NE(nullptr, oom_dst);
  ASSERT_EQ(0, oom_dst->open(
                   ailego::FileHelper::PathToUtf8(case_dir / "oom_init.ivf"),
                   {mmap, true}));

  ctrl->reset_phase();
  ctrl->fail_provider_when = []() { return true; };
  EXPECT_EQ(core::IndexError_NoMemory, oom_dst->merge({ready_flat}, {}));
  EXPECT_TRUE(ctrl->provider_oom_fired);
  EXPECT_FALSE(oom_dst->is_trained());

  ctrl->reset_phase();
  ASSERT_EQ(0, oom_dst->merge({ready_flat}, {}));
  EXPECT_TRUE(oom_dst->is_trained());
  EXPECT_EQ(kCount, oom_dst->get_doc_count());

  ASSERT_EQ(0, oom_dst->close());
  ASSERT_EQ(0, ready_flat->close());
}

#if defined(__linux__) || defined(ZVEC_TEST_MACOS_ACL)
TEST_F(SharedBuildInputTest,
       AtomicPublishPreservesAclAbsenceAndAbortsOnAclRestoreFailure) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 24;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };
  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  auto get_mode = [](const fs::path &p) -> mode_t {
    struct stat st {};
    EXPECT_EQ(0, ::stat(p.c_str(), &st));
    return st.st_mode & 07777;
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  auto seed_target = [&](const fs::path &path) {
    auto seed = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, seed);
    ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(path), {mmap, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 10.0F);
      ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, seed->train());
    ASSERT_EQ(0, seed->close());
  };

  auto prepare_bp_overwrite = [&](const fs::path &path, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(*ivf_param);
    EXPECT_NE(nullptr, idx);
    EXPECT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path), {bp, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, base);
      EXPECT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, i));
    }
    return idx;
  };

  struct AclFailReset {
    ~AclFailReset() {
      core_interface::testing::acl_restore_failures() = 0;
    }
  } acl_fail_reset;

#if defined(__linux__)
  struct PosixAclEntry {
    uint16_t tag;
    uint16_t perm;
    uint32_t id;
  };
  struct PosixAclHeader {
    uint32_t version;
  };
  auto build_posix_acl = [](uint16_t user_obj, uint16_t extra_user,
                            uint16_t group_obj, uint16_t mask, uint16_t other) {
    constexpr uint16_t kTagUserObj = 0x01;
    constexpr uint16_t kTagUser = 0x02;
    constexpr uint16_t kTagGroupObj = 0x04;
    constexpr uint16_t kTagMask = 0x10;
    constexpr uint16_t kTagOther = 0x20;
    constexpr uint32_t kUndefinedId = 0xFFFFFFFFu;
    std::vector<char> blob;
    PosixAclHeader hdr{2u};
    const PosixAclEntry entries[] = {
        {kTagUserObj, user_obj, kUndefinedId},
        {kTagUser, extra_user, static_cast<uint32_t>(::geteuid())},
        {kTagGroupObj, group_obj, kUndefinedId},
        {kTagMask, mask, kUndefinedId},
        {kTagOther, other, kUndefinedId},
    };
    blob.resize(sizeof(hdr) + sizeof(entries));
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + sizeof(hdr), entries, sizeof(entries));
    return blob;
  };
  auto read_access_acl = [](const fs::path &p, bool *present,
                            std::vector<char> *out) {
    out->clear();
    const ssize_t sz =
        ::getxattr(p.c_str(), "system.posix_acl_access", nullptr, 0);
    if (sz < 0 && errno == ENODATA) {
      *present = false;
      return true;
    }
    if (sz < 0) return false;
    out->resize(static_cast<size_t>(sz));
    const ssize_t got =
        ::getxattr(p.c_str(), "system.posix_acl_access", out->data(), sz);
    if (got < 0) return false;
    out->resize(static_cast<size_t>(got));
    *present = true;
    return true;
  };

  const fs::path dir = directory_ / "linux_acl_publish";
  ASSERT_TRUE(fs::create_directories(dir));
  const auto default_acl = build_posix_acl(7, 7, 5, 7, 0);
  if (::setxattr(dir.c_str(), "system.posix_acl_default", default_acl.data(),
                 default_acl.size(), 0) != 0) {
    if (errno == ENOTSUP || errno == EOPNOTSUPP || errno == ENOSYS) {
      GTEST_SKIP() << "Filesystem does not support Linux POSIX ACLs";
    }
    FAIL() << "Failed to set system.posix_acl_default: " << std::strerror(errno);
  }

  // Verify a staged sibling subdir + file actually inherits an access ACL so
  // the absence-preservation test cannot pass vacuously.
  {
    const fs::path probe_sub = dir / ".probe-inherit";
    ASSERT_TRUE(fs::create_directory(probe_sub));
    const fs::path probe_file = probe_sub / "data";
    ailego::File f;
    ASSERT_TRUE(f.create_exclusive(ailego::FileHelper::PathToUtf8(probe_file).c_str()));
    f.close();
    bool probe_has_acl = false;
    std::vector<char> probe_acl;
    ASSERT_TRUE(read_access_acl(probe_file, &probe_has_acl, &probe_acl));
    ASSERT_TRUE(probe_has_acl);
    ASSERT_TRUE(fs::remove(probe_file));
    ASSERT_TRUE(fs::remove(probe_sub));
  }

  // Case A: Old file has NO extended access ACL, while parent dir has default
  // ACL. Restore failure preserves old inode/bytes/mode/no-ACL; retry clears
  // inherited ACL and preserves mode.
  {
    const fs::path dst = dir / "no_acl_target.ivf";
    seed_target(dst);
    ASSERT_TRUE(::removexattr(dst.c_str(), "system.posix_acl_access") == 0 ||
                errno == ENODATA);
    ASSERT_EQ(0, ::chmod(dst.c_str(), 0640));
    bool has_acl = true;
    std::vector<char> acl_bytes;
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &acl_bytes));
    ASSERT_FALSE(has_acl);
    ASSERT_EQ(static_cast<mode_t>(0640), get_mode(dst));

    const auto old_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst));
    const std::string old_bytes = read_bytes(dst);

    auto target = prepare_bp_overwrite(dst, 200.0F);
    core_interface::testing::acl_restore_failures() = 1;
    EXPECT_EQ(core::IndexError_CreateFile, target->train());
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(old_id,
              ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst)));
    EXPECT_EQ(old_bytes, read_bytes(dst));
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &acl_bytes));
    EXPECT_FALSE(has_acl);

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &acl_bytes));
    EXPECT_FALSE(has_acl);
  }

  // Case B: Old file has explicit extended access ACL. Restore failure
  // preserves old inode/bytes/ACL/mode; retry preserves exact ACL and mode.
  {
    const fs::path dst = dir / "explicit_acl_target.ivf";
    seed_target(dst);
    const auto explicit_acl = build_posix_acl(6, 4, 4, 4, 0);
    ASSERT_EQ(0, ::setxattr(dst.c_str(), "system.posix_acl_access",
                            explicit_acl.data(), explicit_acl.size(), 0));
    bool has_acl = false;
    std::vector<char> before_acl;
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &before_acl));
    ASSERT_TRUE(has_acl);
    const mode_t before_mode = get_mode(dst);
    const auto old_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst));
    const std::string old_bytes = read_bytes(dst);

    auto target = prepare_bp_overwrite(dst, 300.0F);
    core_interface::testing::acl_restore_failures() = 1;
    EXPECT_EQ(core::IndexError_CreateFile, target->train());
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(old_id,
              ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst)));
    EXPECT_EQ(old_bytes, read_bytes(dst));
    EXPECT_EQ(before_mode, get_mode(dst));
    std::vector<char> after_fail_acl;
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &after_fail_acl));
    ASSERT_TRUE(has_acl);
    EXPECT_EQ(before_acl, after_fail_acl);

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    EXPECT_EQ(before_mode, get_mode(dst));
    std::vector<char> after_acl;
    ASSERT_TRUE(read_access_acl(dst, &has_acl, &after_acl));
    ASSERT_TRUE(has_acl);
    EXPECT_EQ(before_acl, after_acl);
  }
#elif defined(ZVEC_TEST_MACOS_ACL)
  uuid_t user_uuid{};
  ASSERT_EQ(0, ::mbr_uid_to_uuid(::geteuid(), user_uuid));
  auto make_acl = [&](bool inheritable) -> acl_t {
    acl_t acl = ::acl_init(1);
    if (!acl) return nullptr;
    acl_entry_t entry = nullptr;
    acl_permset_t perms = nullptr;
    if (::acl_create_entry(&acl, &entry) != 0 ||
        ::acl_set_tag_type(entry, ACL_EXTENDED_ALLOW) != 0 ||
        ::acl_set_qualifier(entry, user_uuid) != 0 ||
        ::acl_get_permset(entry, &perms) != 0 ||
        ::acl_add_perm(perms, ACL_READ_DATA) != 0 ||
        ::acl_set_permset(entry, perms) != 0) {
      ::acl_free(acl);
      return nullptr;
    }
    if (inheritable) {
      acl_flagset_t flags = nullptr;
      if (::acl_get_flagset_np(entry, &flags) != 0 ||
          ::acl_add_flag_np(flags, ACL_ENTRY_FILE_INHERIT) != 0 ||
          ::acl_add_flag_np(flags, ACL_ENTRY_DIRECTORY_INHERIT) != 0 ||
          ::acl_set_flagset_np(entry, flags) != 0) {
        ::acl_free(acl);
        return nullptr;
      }
    }
    return acl;
  };
  auto acl_text = [](const fs::path &p) -> std::string {
    acl_t acl = ::acl_get_file(p.c_str(), ACL_TYPE_EXTENDED);
    if (!acl) return {};
    char *txt = ::acl_to_text(acl, nullptr);
    std::string out = txt ? txt : "";
    if (txt) ::acl_free(txt);
    ::acl_free(acl);
    return out;
  };
  auto clear_acl = [](const fs::path &p) -> bool {
    acl_t empty = ::acl_init(0);
    if (!empty) return false;
    const int rc = ::acl_set_file(p.c_str(), ACL_TYPE_EXTENDED, empty);
    ::acl_free(empty);
    return rc == 0;
  };

  const fs::path dir = directory_ / "macos_acl_publish";
  ASSERT_TRUE(fs::create_directories(dir));
  acl_t dir_acl = make_acl(/*inheritable=*/true);
  ASSERT_NE(nullptr, dir_acl);
  const int set_dir_rc = ::acl_set_file(dir.c_str(), ACL_TYPE_EXTENDED, dir_acl);
  ::acl_free(dir_acl);
  if (set_dir_rc != 0) {
    GTEST_SKIP() << "Filesystem does not support macOS extended ACLs";
  }

  // Verify a staged sibling subdir + file actually inherits the ACL so the
  // absence-preservation test cannot pass vacuously.
  {
    const fs::path probe_sub = dir / ".probe-inherit";
    ASSERT_TRUE(fs::create_directory(probe_sub));
    const fs::path probe_file = probe_sub / "data";
    ailego::File f;
    ASSERT_TRUE(
        f.create_exclusive(ailego::FileHelper::PathToUtf8(probe_file).c_str()));
    f.close();
    ASSERT_FALSE(acl_text(probe_file).empty());
    ASSERT_TRUE(fs::remove(probe_file));
    ASSERT_TRUE(fs::remove(probe_sub));
  }

  // Case A: Old file has NO ACL while parent dir has inheritable ACL.
  {
    const fs::path dst = dir / "no_acl_target.ivf";
    seed_target(dst);
    ASSERT_TRUE(clear_acl(dst));
    ASSERT_EQ(0, ::chmod(dst.c_str(), 0640));
    ASSERT_TRUE(acl_text(dst).empty());
    ASSERT_EQ(static_cast<mode_t>(0640), get_mode(dst));

    const auto old_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst));
    const std::string old_bytes = read_bytes(dst);

    auto target = prepare_bp_overwrite(dst, 200.0F);
    core_interface::testing::acl_restore_failures() = 1;
    EXPECT_EQ(core::IndexError_CreateFile, target->train());
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(old_id,
              ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst)));
    EXPECT_EQ(old_bytes, read_bytes(dst));
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    EXPECT_TRUE(acl_text(dst).empty());

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    EXPECT_TRUE(acl_text(dst).empty());
  }

  // Case B: Old file has explicit ACL; restore failure preserves old inode,
  // bytes, mode, and ACL; retry succeeds and preserves exact ACL.
  {
    const fs::path plain_dir = directory_ / "macos_acl_explicit";
    ASSERT_TRUE(fs::create_directories(plain_dir));
    const fs::path dst = plain_dir / "explicit_acl_target.ivf";
    seed_target(dst);
    acl_t file_acl = make_acl(/*inheritable=*/false);
    ASSERT_NE(nullptr, file_acl);
    ASSERT_EQ(0, ::acl_set_file(dst.c_str(), ACL_TYPE_EXTENDED, file_acl));
    ::acl_free(file_acl);
    ASSERT_EQ(0, ::chmod(dst.c_str(), 0640));
    const std::string before_acl = acl_text(dst);
    ASSERT_FALSE(before_acl.empty());
    const auto old_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst));
    const std::string old_bytes = read_bytes(dst);

    auto target = prepare_bp_overwrite(dst, 300.0F);
    core_interface::testing::acl_restore_failures() = 1;
    EXPECT_EQ(core::IndexError_CreateFile, target->train());
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(old_id,
              ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(dst)));
    EXPECT_EQ(old_bytes, read_bytes(dst));
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    EXPECT_EQ(before_acl, acl_text(dst));

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    EXPECT_EQ(static_cast<mode_t>(0640), get_mode(dst));
    EXPECT_EQ(before_acl, acl_text(dst));
  }
#endif
}
#endif

TEST_F(SharedBuildInputTest,
       DirectBuildInPlaceFallbackPreservesTruncationBoundaryAndMergePolicy) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kOldCount = 32;
  constexpr uint32_t kNewCount = 48;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };
  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> targets;
  targets.emplace_back("ivf", IVFIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDim)
                                  .with_n_list(4)
                                  .with_n_iters(2)
                                  .build());
#if DISKANN_SUPPORTED
  targets.emplace_back("diskann", DiskAnnIndexParamBuilder()
                                      .with_data_type(DataType::DT_FP32)
                                      .with_metric_type(MetricType::kL2sq)
                                      .with_dimension(kDim)
                                      .with_max_degree(8)
                                      .with_list_size(16)
                                      .with_pq_chunk_num(4)
                                      .build());
#endif

  const auto flat_param = FlatIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDim)
                              .build();

  for (const auto &entry : targets) {
    const char *tag = entry.first;
    const auto &param = entry.second;
    SCOPED_TRACE(tag);
    const fs::path case_dir = directory_ / (std::string("inplace_policy_") + tag);
    ASSERT_TRUE(fs::create_directories(case_dir));

    auto seed_hard_linked = [&](const fs::path &sub, fs::path *primary,
                                fs::path *alias, std::string *orig_bytes,
                                ailego::File::Identity *orig_id) {
      ASSERT_TRUE(fs::create_directories(sub));
      *primary = sub / "primary.index";
      *alias = sub / "alias.index";
      auto seed = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, seed);
      ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(*primary),
                              {mmap, true}));
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(i, 10.0F);
        ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, seed->train());
      ASSERT_EQ(0, seed->close());
      fs::create_hard_link(*primary, *alias);
      *orig_bytes = read_bytes(*primary);
      *orig_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(*primary));
    };

    // Part A: Failure during staged dump (before truncation boundary) leaves
    // existing hard-linked target byte-for-byte intact and allows same-object
    // retry to succeed and update both aliases.
    {
      fs::path primary, alias;
      std::string orig_bytes;
      ailego::File::Identity orig_id{};
      seed_hard_linked(case_dir / "dump_boundary", &primary, &alias,
                       &orig_bytes, &orig_id);

      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                                {bp, true}));
      for (uint32_t i = 0; i < kNewCount; ++i) {
        const auto row = make_row(i, 200.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
      }

      // Inject a read failure during staged dump (OrdinalReader read of
      // BufferedInput inside dump()); must fail before touching primary/alias.
      struct ResetReadFail {
        ~ResetReadFail() {
          core_interface::testing::buffered_ordinal_read_skip() = 0;
          core_interface::testing::buffered_ordinal_read_failures() = 0;
          core_interface::testing::staged_size_query_failures() = 0;
        }
      } reset_fail;
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_bytes, read_bytes(primary));
      EXPECT_EQ(orig_bytes, read_bytes(alias));

      // Inject a staged-file size query failure after complete dump (still
      // before truncation); must NOT truncate target to 0 bytes or enter
      // kDumped, and must preserve both hard-link aliases byte-for-byte.
      core_interface::testing::staged_size_query_failures() = 1;
      EXPECT_EQ(core::IndexError_ReadData, target->train());
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(orig_bytes, read_bytes(primary));
      EXPECT_EQ(orig_bytes, read_bytes(alias));

      // Retry on the same target succeeds and updates both hard-link aliases.
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kNewCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(read_bytes(primary), read_bytes(alias));

      auto verify = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(alias),
                                {bp, false, true}));
      ASSERT_EQ(kNewCount, verify->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify->fetch(0, &fetched));
      const auto expected = make_row(0, 200.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify->close());
    }

    // Part B: Target accepts direct BufferedInput first, then merge() builds
    // kBuilt and fails publish on a hard-linked target. Calling train() next
    // MUST still obey merge's atomic-only publish policy (NOT fooled by the
    // retained buffered_input_), and removing the alias lets train() publish
    // the merged vectors.
    {
      fs::path primary, alias;
      std::string orig_bytes;
      ailego::File::Identity orig_id{};
      seed_hard_linked(case_dir / "merge_policy_kbuilt", &primary, &alias,
                       &orig_bytes, &orig_id);

      auto merge_src = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, merge_src);
      ASSERT_EQ(0, merge_src->open(ailego::FileHelper::PathToUtf8(
                                       case_dir / "merge_src.flat"),
                                   {mmap, true}));
      for (uint32_t i = 0; i < kNewCount; ++i) {
        const auto row = make_row(i, 700.0F);
        ASSERT_EQ(0, merge_src->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, merge_src->train());

      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                                {bp, true}));
      // Accept direct input so buffered_input_ is populated on target.
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(i, 300.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
      }

      // merge() commits kBuilt from borrowed merge_src while retaining
      // buffered_input_ until publication succeeds.
      EXPECT_EQ(core::IndexError_Unsupported, target->merge({merge_src}, {}));
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(orig_bytes, read_bytes(primary));
      EXPECT_EQ(orig_bytes, read_bytes(alias));

      // train() resuming kBuilt must STILL enforce merge's atomic-only policy.
      EXPECT_EQ(core::IndexError_Unsupported, target->train());
      EXPECT_FALSE(target->is_trained());
      EXPECT_EQ(orig_bytes, read_bytes(primary));
      EXPECT_EQ(orig_bytes, read_bytes(alias));

      // Removing the hard-link alias allows atomic publish of the merged build.
      ASSERT_TRUE(fs::remove(alias));
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kNewCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      ASSERT_EQ(0, merge_src->close());

      auto verify = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, verify);
      ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(primary),
                                {bp, false, true}));
      ASSERT_EQ(kNewCount, verify->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, verify->fetch(0, &fetched));
      const auto expected = make_row(0, 700.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, verify->close());
    }
  }
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       PublishDumpedIndexRespectsPlatformSymlinkLimitsAndPrechecksEloop) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 24;
#if defined(__linux__)
  constexpr int kMaxHops = 40;
#elif defined(__APPLE__)
  constexpr int kMaxHops = 32;
#else
  constexpr int kMaxHops = 32;
#endif

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };
  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  auto make_leaf_chain = [](const fs::path &dir, const std::string &real_name,
                            int hops) -> fs::path {
    fs::path prev = real_name;
    for (int i = 1; i <= hops; ++i) {
      const fs::path link = dir / ("link_" + std::to_string(i));
      fs::create_symlink(prev, link);
      prev = link.filename();
    }
    return dir / ("link_" + std::to_string(hops));
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  // 1. Leaf symlink chains of (kMaxHops - 1), kMaxHops, and (kMaxHops + 1),
  //    covering both existing targets (BufferPool staged overwrite) and missing
  //    targets (dangling symlink creation).
  for (bool existing : {false, true}) {
    for (int hops : {kMaxHops - 1, kMaxHops, kMaxHops + 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "existing=" << existing << " hops=" << hops);
      const fs::path dir =
          directory_ /
          ("sym_hops_" + std::string(existing ? "exist_" : "new_") +
           std::to_string(hops));
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path real_file = dir / "real.ivf";
      std::string orig_bytes;
      ailego::File::Identity orig_id{};
      if (existing) {
        auto seed = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, seed);
        ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(real_file),
                                {mmap, true}));
        for (uint32_t i = 0; i < kCount; ++i) {
          const auto row = make_row(i, 10.0F);
          ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
        }
        ASSERT_EQ(0, seed->train());
        ASSERT_EQ(0, seed->close());
        orig_bytes = read_bytes(real_file);
        orig_id = ailego::File::IdentifyPath(
            ailego::FileHelper::PathToUtf8(real_file));
      }

      const fs::path entry_link = make_leaf_chain(dir, "real.ivf", hops);
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(entry_link),
                                {bp, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i, 200.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
      }

      if (hops <= kMaxHops) {
        ASSERT_EQ(0, target->train());
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(0, target->close());

        auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, verify);
        ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(entry_link),
                                  {bp, false, true}));
        ASSERT_EQ(kCount, verify->get_doc_count());
        VectorDataBuffer fetched;
        ASSERT_EQ(0, verify->fetch(0, &fetched));
        const auto expected = make_row(0, 200.0F);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                              sizeof(expected)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
        ASSERT_EQ(0, verify->close());
      } else {
        EXPECT_EQ(core::IndexError_CreateFile, target->train());
        EXPECT_FALSE(target->is_trained());
        ASSERT_EQ(0, target->close());
        if (existing) {
          EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                                 ailego::FileHelper::PathToUtf8(real_file)));
          EXPECT_EQ(orig_bytes, read_bytes(real_file));
        } else {
          EXPECT_FALSE(fs::exists(real_file));
        }
      }
    }
  }

  // 2. Symlink hops split across parent directory symlinks and leaf symlinks:
  //    total == kMaxHops succeeds; total == kMaxHops + 1 triggers OS ELOOP
  //    pre-check before modifying an existing target or creating a new file.
  for (bool existing : {false, true}) {
    for (int total_hops : {kMaxHops, kMaxHops + 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "split existing=" << existing
                   << " total_hops=" << total_hops);
      const fs::path base_dir =
          directory_ /
          ("sym_split_" + std::string(existing ? "exist_" : "new_") +
           std::to_string(total_hops));
      const fs::path real_dir = base_dir / "real_dir";
      ASSERT_TRUE(fs::create_directories(real_dir));
      const int dir_hops = kMaxHops / 2;
      const int leaf_hops = total_hops - dir_hops;

      fs::path prev_dir = "real_dir";
      for (int i = 1; i <= dir_hops; ++i) {
        const fs::path dlink = base_dir / ("dlink_" + std::to_string(i));
        fs::create_symlink(prev_dir, dlink);
        prev_dir = dlink.filename();
      }
      const fs::path entry_dir = base_dir / ("dlink_" + std::to_string(dir_hops));

      const fs::path real_file = real_dir / "real.ivf";
      std::string orig_bytes;
      ailego::File::Identity orig_id{};
      if (existing) {
        auto seed = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, seed);
        ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(real_file),
                                {mmap, true}));
        for (uint32_t i = 0; i < kCount; ++i) {
          const auto row = make_row(i, 10.0F);
          ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
        }
        ASSERT_EQ(0, seed->train());
        ASSERT_EQ(0, seed->close());
        orig_bytes = read_bytes(real_file);
        orig_id = ailego::File::IdentifyPath(
            ailego::FileHelper::PathToUtf8(real_file));
      }

      (void)make_leaf_chain(real_dir, "real.ivf", leaf_hops);
      const fs::path entry_path =
          entry_dir / ("link_" + std::to_string(leaf_hops));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(entry_path),
                                {bp, true}));
      for (uint32_t i = 0; i < kCount; ++i) {
        const auto row = make_row(i, 300.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
      }

      if (total_hops <= kMaxHops) {
        ASSERT_EQ(0, target->train());
        EXPECT_TRUE(target->is_trained());
        ASSERT_EQ(0, target->close());

        auto verify = IndexFactory::CreateAndInitIndex(*ivf_param);
        ASSERT_NE(nullptr, verify);
        ASSERT_EQ(0, verify->open(ailego::FileHelper::PathToUtf8(entry_path),
                                  {bp, false, true}));
        ASSERT_EQ(kCount, verify->get_doc_count());
        ASSERT_EQ(0, verify->close());
      } else {
        EXPECT_EQ(core::IndexError_CreateFile, target->train());
        EXPECT_FALSE(target->is_trained());
        ASSERT_EQ(0, target->close());
        if (existing) {
          EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                                 ailego::FileHelper::PathToUtf8(real_file)));
          EXPECT_EQ(orig_bytes, read_bytes(real_file));
        } else {
          EXPECT_FALSE(fs::exists(real_file));
        }
      }
    }
  }
}
#endif

#if defined(__linux__) || defined(ZVEC_TEST_MACOS_ACL)
TEST_F(SharedBuildInputTest,
       InPlaceFallbackRestrictsTempStagingAclBeforeFirstWrite) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kOldCount = 24;
  constexpr uint32_t kNewCount = 32;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };
  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  auto has_any_acl = [](const fs::path &p, bool is_dir) -> bool {
#if defined(__linux__)
    if (is_dir &&
        ::getxattr(p.c_str(), "system.posix_acl_default", nullptr, 0) >= 0) {
      return true;
    }
    return ::getxattr(p.c_str(), "system.posix_acl_access", nullptr, 0) >= 0;
#elif defined(ZVEC_TEST_MACOS_ACL)
    (void)is_dir;
    acl_t acl = ::acl_get_file(p.c_str(), ACL_TYPE_EXTENDED);
    if (!acl) return false;
    ::acl_free(acl);
    return true;
#endif
  };

  const fs::path tmp_parent = fs::absolute(directory_ / "tmp_inheritable_acl");
  ASSERT_TRUE(fs::create_directories(tmp_parent));

#if defined(__linux__)
  struct PosixAclEntry {
    uint16_t tag;
    uint16_t perm;
    uint32_t id;
  };
  struct PosixAclHeader {
    uint32_t version;
  };
  const PosixAclHeader hdr{2u};
  const PosixAclEntry entries[] = {
      {0x01, 7, 0xFFFFFFFFu},
      {0x02, 7, static_cast<uint32_t>(::geteuid())},
      {0x04, 5, 0xFFFFFFFFu},
      {0x10, 7, 0xFFFFFFFFu},
      {0x20, 0, 0xFFFFFFFFu},
  };
  std::vector<char> default_acl(sizeof(hdr) + sizeof(entries));
  std::memcpy(default_acl.data(), &hdr, sizeof(hdr));
  std::memcpy(default_acl.data() + sizeof(hdr), entries, sizeof(entries));
  if (::setxattr(tmp_parent.c_str(), "system.posix_acl_default",
                 default_acl.data(), default_acl.size(), 0) != 0) {
    if (errno == ENOTSUP || errno == EOPNOTSUPP || errno == ENOSYS) {
      GTEST_SKIP() << "Filesystem does not support Linux POSIX ACLs";
    }
    FAIL() << "Failed to set system.posix_acl_default: "
           << std::strerror(errno);
  }
#elif defined(ZVEC_TEST_MACOS_ACL)
  uuid_t user_uuid{};
  ASSERT_EQ(0, ::mbr_uid_to_uuid(::geteuid(), user_uuid));
  acl_t dir_acl = ::acl_init(1);
  ASSERT_NE(nullptr, dir_acl);
  acl_entry_t entry = nullptr;
  acl_permset_t perms = nullptr;
  acl_flagset_t flags = nullptr;
  ASSERT_EQ(0, ::acl_create_entry(&dir_acl, &entry));
  ASSERT_EQ(0, ::acl_set_tag_type(entry, ACL_EXTENDED_ALLOW));
  ASSERT_EQ(0, ::acl_set_qualifier(entry, user_uuid));
  ASSERT_EQ(0, ::acl_get_permset(entry, &perms));
  ASSERT_EQ(0, ::acl_add_perm(perms, ACL_READ_DATA));
  ASSERT_EQ(0, ::acl_set_permset(entry, perms));
  ASSERT_EQ(0, ::acl_get_flagset_np(entry, &flags));
  ASSERT_EQ(0, ::acl_add_flag_np(flags, ACL_ENTRY_FILE_INHERIT));
  ASSERT_EQ(0, ::acl_add_flag_np(flags, ACL_ENTRY_DIRECTORY_INHERIT));
  ASSERT_EQ(0, ::acl_set_flagset_np(entry, flags));
  const int set_rc =
      ::acl_set_file(tmp_parent.c_str(), ACL_TYPE_EXTENDED, dir_acl);
  ::acl_free(dir_acl);
  if (set_rc != 0) {
    GTEST_SKIP() << "Filesystem does not support macOS extended ACLs";
  }
#endif

  // Verify a plain probe subdir + file inside tmp_parent actually inherits
  // the ACL so the test cannot pass vacuously.
  {
    const fs::path probe_sub = tmp_parent / ".probe-sub";
    ASSERT_TRUE(fs::create_directory(probe_sub));
    const fs::path probe_file = probe_sub / "data";
    ailego::File f;
    ASSERT_TRUE(
        f.create_exclusive(ailego::FileHelper::PathToUtf8(probe_file).c_str()));
    f.close();
    ASSERT_TRUE(has_any_acl(probe_sub, true));
    ASSERT_TRUE(has_any_acl(probe_file, false));
    ASSERT_TRUE(fs::remove(probe_file));
    ASSERT_TRUE(fs::remove(probe_sub));
  }

  const char *previous_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = previous_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? previous_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", tmp_parent.c_str(), 1));

  // Logger hook that inspects the live TMPDIR staging directory & data file
  // right when dump starts (before the first index payload byte is written).
  class StagingAclObserver final : public ailego::Logger {
   public:
    StagingAclObserver(fs::path tmp_dir,
                       std::function<bool(const fs::path &, bool)> check_acl)
        : tmp_dir_(std::move(tmp_dir)), check_acl_(std::move(check_acl)) {}
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "Begin IVFBuilder::dump") != nullptr ||
          std::strstr(format, "Begin DiskAnnBuilder::dump") != nullptr) {
        ++dump_begins_;
        size_t found_dirs = 0;
        for (const auto &it : fs::directory_iterator(tmp_dir_)) {
          const std::string name = it.path().filename().string();
          if (name.rfind(".zvec-create-", 0) == 0) {
            ++found_dirs;
            struct stat dir_st {};
            if (::lstat(it.path().c_str(), &dir_st) == 0) {
              dir_mode_ok_ = ((dir_st.st_mode & 0777) == 0700);
            }
            dir_has_acl_ = check_acl_(it.path(), true);
            const fs::path data_file = it.path() / "data";
            struct stat file_st {};
            if (::lstat(data_file.c_str(), &file_st) == 0) {
              file_mode_ok_ = ((file_st.st_mode & 0777) == 0600);
            }
            file_has_acl_ = check_acl_(data_file, false);
          }
        }
        observed_staging_dirs_ = found_dirs;
      }
    }
    void reset() {
      dump_begins_ = 0;
      observed_staging_dirs_ = 0;
      dir_mode_ok_ = false;
      file_mode_ok_ = false;
      dir_has_acl_ = true;
      file_has_acl_ = true;
    }

    int dump_begins_{0};
    size_t observed_staging_dirs_{0};
    bool dir_mode_ok_{false};
    bool file_mode_ok_{false};
    bool dir_has_acl_{true};
    bool file_has_acl_{true};

   private:
    fs::path tmp_dir_;
    std::function<bool(const fs::path &, bool)> check_acl_;
  };

  auto observer = std::make_shared<StagingAclObserver>(tmp_parent, has_any_acl);
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(observer);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  const auto restore_logger = ailego::ScopeGuard::Make([&] {
    core_interface::testing::acl_restore_failures() = 0;
    ailego::LoggerBroker::SetLevel(previous_level);
    ailego::LoggerBroker::Register(std::move(previous_logger));
  });

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> targets;
  targets.emplace_back("ivf", IVFIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDim)
                                  .with_n_list(4)
                                  .with_n_iters(2)
                                  .build());
#if DISKANN_SUPPORTED
  targets.emplace_back("diskann", DiskAnnIndexParamBuilder()
                                      .with_data_type(DataType::DT_FP32)
                                      .with_metric_type(MetricType::kL2sq)
                                      .with_dimension(kDim)
                                      .with_max_degree(8)
                                      .with_list_size(16)
                                      .with_pq_chunk_num(4)
                                      .build());
#endif

  for (const auto &entry : targets) {
    const char *tag = entry.first;
    const auto &param = entry.second;
    SCOPED_TRACE(tag);
    const fs::path work_dir = directory_ / (std::string("tmp_acl_hl_") + tag);
    ASSERT_TRUE(fs::create_directories(work_dir));
    const fs::path primary = work_dir / "primary.index";
    const fs::path alias = work_dir / "alias.index";

    auto seed = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, seed);
    ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(primary),
                            {mmap, true}));
    for (uint32_t i = 0; i < kOldCount; ++i) {
      const auto row = make_row(i, 10.0F);
      ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
    }
    ASSERT_EQ(0, seed->train());
    ASSERT_EQ(0, seed->close());
    fs::create_hard_link(primary, alias);
    const std::string orig_bytes = read_bytes(primary);
    const auto orig_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(primary));

    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                              {bp, true}));
    for (uint32_t i = 0; i < kNewCount; ++i) {
      const auto row = make_row(i, 400.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
    }

    // 1. Failure restricting the inherited ACL on TMPDIR staging aborts before
    //    dump starts, cleans up the staging dir, and leaves old file intact.
    observer->reset();
    core_interface::testing::acl_restore_failures() = 1;
    EXPECT_EQ(core::IndexError_CreateFile, target->train());
    EXPECT_EQ(0, observer->dump_begins_);
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(fs::is_empty(tmp_parent));
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                           ailego::FileHelper::PathToUtf8(primary)));
    EXPECT_EQ(orig_bytes, read_bytes(primary));
    EXPECT_EQ(orig_bytes, read_bytes(alias));

    // 2. Retry succeeds: live TMPDIR staging dir & file are 0700/0600 with NO
    //    inherited ACL before first index byte is written, tmp_parent is clean
    //    after publish, and both hard-link aliases contain the new vectors.
    observer->reset();
    ASSERT_EQ(0, target->train());
    EXPECT_EQ(1, observer->dump_begins_);
    EXPECT_EQ(1u, observer->observed_staging_dirs_);
    EXPECT_TRUE(observer->dir_mode_ok_);
    EXPECT_FALSE(observer->dir_has_acl_);
    EXPECT_TRUE(observer->file_mode_ok_);
    EXPECT_FALSE(observer->file_has_acl_);
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kNewCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    EXPECT_TRUE(fs::is_empty(tmp_parent));
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                           ailego::FileHelper::PathToUtf8(primary)));
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                           ailego::FileHelper::PathToUtf8(alias)));
    EXPECT_EQ(read_bytes(primary), read_bytes(alias));
  }
}
#endif

}  // namespace
}  // namespace zvec
