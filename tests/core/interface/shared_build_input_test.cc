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
#include "utility/temporary_buffer_storage.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/xattr.h>
#endif
#endif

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
  static constexpr uint32_t kDimension = 64;
  static constexpr uint32_t kSourceCount = 8;
  static constexpr uint32_t kDirectId = 100;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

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

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, BuildOverwritesFileInReadOnlyDirectory) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDimension = 64;
  static constexpr uint32_t kCount = 64;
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

      // Merge overwriting an existing writable file in a read-only parent
      // directory also uses the legacy in-memory + in-place overwrite path,
      // preserving the existing inode and leaving TMPDIR untouched.
      const auto flat_param = FlatIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .build();
      auto merge_src = IndexFactory::CreateAndInitIndex(*flat_param);
      ASSERT_NE(nullptr, merge_src);
      const fs::path src_path =
          directory_ / ("ro_merge_src_" +
                        std::to_string(static_cast<int>(param->index_type)));
      ASSERT_EQ(0, merge_src->open(ailego::FileHelper::PathToUtf8(src_path),
                                   {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t id = 0; id < kCount; ++id) {
        row.fill(static_cast<float>(id) + 201.0F);
        ASSERT_EQ(0, merge_src->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, merge_src->train());

      const auto before_merge_id = ailego::File::IdentifyPath(path);
      auto merge_dst = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, merge_dst);
      ASSERT_EQ(0, merge_dst->open(path, {bp, true}));
      ASSERT_EQ(0, merge_dst->merge({merge_src}, {}));
      EXPECT_TRUE(merge_dst->is_trained());
      ASSERT_EQ(0, merge_dst->close());
      ASSERT_EQ(0, merge_src->close());
      EXPECT_TRUE(fs::is_empty(scratch_directory));
      EXPECT_EQ(before_merge_id, ailego::File::IdentifyPath(path));

      ASSERT_EQ(0, merge_dst->open(path, {bp, false, true}));
      EXPECT_EQ(kCount, merge_dst->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, merge_dst->fetch(0, &fetched));
      row.fill(201.0F);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      ASSERT_EQ(0, merge_dst->close());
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

#endif

TEST_F(SharedBuildInputTest, FailedMergePreservesPendingBuiltResult) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr uint32_t kDimension = 64;
  static constexpr uint32_t kCount = 64;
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
        directory_ /
        ("blocked_" + std::to_string(static_cast<int>(param->index_type)));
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

#if !defined(_WIN32)

#endif

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest,
       DiskAnnMergeDumpFallsBackToSequentialIteratorUnderLowBudget) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr uint32_t kDimension = 16;
  static constexpr uint32_t kCount = 2048;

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
  static constexpr size_t kRemaining = 8UL << 10;
  ASSERT_GT(pool.capacity(), pool.used() + kRemaining);
  ailego::MemoryReservation filler;
  ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kRemaining));

  ASSERT_EQ(0, target->train());
  EXPECT_TRUE(target->is_trained());
  EXPECT_EQ(kCount, target->get_doc_count());
  filler = {};

  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  ASSERT_EQ(
      0, target->open(ailego::FileHelper::PathToUtf8(target_path),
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
       DeferredMergeDumpRejectsClosedReopenedOrMutatedSource) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr uint32_t kDimension = 32;
  static constexpr uint32_t kCount = 48;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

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
        ASSERT_EQ(
            0, source->open(alternate_path,
                            {StorageOptions::StorageType::kMMAP, false, true}));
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

  static constexpr size_t kDimension = 64;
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
    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    float value = 0.0F;
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    ASSERT_EQ(0, fetch_first(reader, &value));
    EXPECT_FLOAT_EQ(11.0F, value);

    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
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
    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
    EXPECT_EQ(48u, reader->get_doc_count());

    core_interface::testing::open_session_alloc_failures() = 1;
    EXPECT_EQ(
        core::IndexError_NoMemory,
        reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
    EXPECT_EQ(48u, reader->get_doc_count());

    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_b), kReadOnlyMmap));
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
    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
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
    ASSERT_EQ(
        0, reader->open(ailego::FileHelper::PathToUtf8(path_a), kReadOnlyMmap));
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
    EXPECT_EQ(core::IndexError_NoMemory,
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
    ASSERT_EQ(0,
              reader->open(ailego::FileHelper::PathToUtf8(path_a), read_only));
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

TEST_F(SharedBuildInputTest,
       MergeSequentialIteratorNoMemoryPropagatesAndRetries) {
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

  static constexpr size_t kDimension = 8;
  static constexpr uint32_t kIvfCount = 32;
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
    ASSERT_EQ(
        0, source->open(ailego::FileHelper::PathToUtf8(directory_ / "ivf_src"),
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
    static constexpr uint32_t kDiskAnnCount = 2048;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .with_use_id_map(true)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(
        0, source->open(ailego::FileHelper::PathToUtf8(directory_ / "da_src"),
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
      static constexpr size_t kLeaveBytes = 8UL << 10;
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
       PublishCommitsDumpedStageWithoutResettingBuilderBeforeReopen) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr size_t kDimension = 16;
  static constexpr uint32_t kCount = 32;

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
      row[d] =
          base + static_cast<float>(id) * 0.5F + static_cast<float>(d) * 0.125F;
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

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       OverwritePreservesXattrHardLinksParamsAndDanglingSymlinkRetries) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr size_t kDimension = 16;
  static constexpr uint32_t kOldCount = 16;
  static constexpr uint32_t kNewCount = 32;
  static constexpr uint32_t kIvfNList = 3;
  static constexpr uint32_t kIvfNIters = 17;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;

  struct FaultGuard {
    ~FaultGuard() {
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 0;
    }
  } fault_guard;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] =
          base + static_cast<float>(id) * 0.5F + static_cast<float>(d) * 0.125F;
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
    ASSERT_EQ(
        0, idx->open(ailego::FileHelper::PathToUtf8(p), {mmap, false, true}));
    ASSERT_EQ(count, idx->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, idx->fetch(0u, &fetched));
    const auto row = make_row(0u, base);
    EXPECT_EQ(
        std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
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

    // 1. Overwriting an existing target writes in-place, preserving inode,
    // 0600 permissions, POSIX xattrs, and non-default IVF builder params.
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
      static constexpr const char *kXattrName = "user.zvec.test_tag";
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
      EXPECT_EQ(old_id, new_id);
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
      if (std::string_view(name) == "ivf") {
        auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
        ASSERT_NE(nullptr, storage);
        ASSERT_EQ(0, storage->init(ailego::Params()));
        ASSERT_EQ(0, storage->open(target_utf8, false));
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

    // 2. Hard-linked target: direct builds (MMAP & BufferPool) AND merge
    // overwrite the existing inode in-place, updating both aliases
    // consistently.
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
      ASSERT_EQ(0, merge_target->merge({merge_src}, {}));
      EXPECT_TRUE(merge_target->is_trained());
      ASSERT_EQ(0, merge_target->close());
      ASSERT_EQ(0, merge_src->close());
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(read_bytes(primary), read_bytes(alias));
      verify_vectors(param, primary, kNewCount, 600.0F);
      verify_vectors(param, alias, kNewCount, 600.0F);
    }

    // 3. Dangling relative symlink + dump failure must preserve the symlink,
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

TEST_F(
    SharedBuildInputTest,
    ExistingTargetOverwriteRespectsMemoryBudgetAndPreservesTargetOnNoMemory) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr uint32_t kDim = 64;  // 256 bytes / vector
  static constexpr uint32_t kOldCount = 16;
  static constexpr uint32_t kNewCount = 512;  // 128 KB raw vector payload
  static constexpr size_t kTightBudget = 64 * 1024;  // < 128 KB payload

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] =
          base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
    }
    return row;
  };
  auto read_bytes = [](const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .build();
  const fs::path src_path = directory_ / "overwrite_budget_src.flat";
  auto merge_src = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, merge_src);
  ASSERT_EQ(0, merge_src->open(ailego::FileHelper::PathToUtf8(src_path),
                               {mmap, true}));
  for (uint32_t i = 0; i < kNewCount; ++i) {
    const auto row = make_row(i, 500.0F);
    ASSERT_EQ(0, merge_src->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, merge_src->flush());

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

  auto &pool = ailego::MemoryLimitPool::get_instance();
  for (const auto &entry : targets) {
    const char *tag = entry.first;
    const auto &param = entry.second;
    SCOPED_TRACE(tag);
    const fs::path work_dir =
        directory_ / (std::string("overwrite_budget_") + tag);
    ASSERT_TRUE(fs::create_directories(work_dir));
    const fs::path primary = work_dir / "primary.index";
    const fs::path alias = work_dir / "alias.index";

    // Seed an existing hard-linked target.
    {
      auto seed = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, seed);
      ASSERT_EQ(
          0, seed->open(ailego::FileHelper::PathToUtf8(primary), {mmap, true}));
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(i, 10.0F);
        ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, seed->train());
      ASSERT_EQ(0, seed->close());
    }
    fs::create_hard_link(primary, alias);
    const std::string orig_bytes = read_bytes(primary);
    const auto orig_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(primary));
    const size_t baseline_used = pool.used();

    // 0. MMAP overwrite preserves baseline MemoryLimitPool contract: add()
    //    accepts all 512 vectors (> 64 KiB budget) while the pool filler is
    //    held, and train() succeeds in-place once the filler is released.
    {
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                                {mmap, true}));
      {
        ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
        ailego::MemoryReservation filler;
        ASSERT_NO_THROW(
            filler.add(pool.capacity() - pool.used() - kTightBudget));
        for (uint32_t i = 0; i < kNewCount; ++i) {
          const auto row = make_row(i, 200.0F);
          ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i))
              << "MMAP overwrite add() failed at doc " << i;
        }
      }
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kNewCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(read_bytes(primary), read_bytes(alias));
    }
    EXPECT_EQ(baseline_used, pool.used());

    // 0b. MMAP merge() overwrite does not charge MaterializeMergedInput against
    //     MemoryLimitPool: under the same 64 KiB remaining budget (half the
    //     128 KiB raw vector payload), merge() overwrites in-place and
    //     succeeds.
    {
      ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(primary),
                                {mmap, true}));
      ASSERT_EQ(0, target->merge({merge_src}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kNewCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(read_bytes(primary), read_bytes(alias));
    }
    EXPECT_EQ(baseline_used, pool.used());

    // Re-snapshot bytes after MMAP overwrite for the BufferPool assertions.
    const std::string bp_orig_bytes = read_bytes(primary);

    // 1. Direct BufferPool overwrite falls back to budgeted in-memory
    // doc_cache:
    //    must reject with NoMemory when budget < payload, leaving target
    //    intact.
    {
      ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(primary), {bp, true}));
      int add_ret = 0;
      for (uint32_t i = 0; i < kNewCount; ++i) {
        const auto row = make_row(i, 300.0F);
        add_ret = target->add(VectorData{DenseVector{row.data()}}, i);
        if (add_ret != 0) break;
      }
      EXPECT_EQ(core::IndexError_NoMemory, add_ret);
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(bp_orig_bytes, read_bytes(primary));
      EXPECT_EQ(bp_orig_bytes, read_bytes(alias));
    }
    EXPECT_EQ(baseline_used, pool.used());

    // 2. Merge overwrite falls back to budgeted MaterializeMergedInput on
    //    BufferPool: must reject with NoMemory when budget < payload, leaving
    //    target intact.
    {
      ASSERT_GT(pool.capacity(), pool.used() + kTightBudget);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - kTightBudget));

      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(primary), {bp, true}));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({merge_src}, {}));
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(bp_orig_bytes, read_bytes(primary));
      EXPECT_EQ(bp_orig_bytes, read_bytes(alias));
    }
    EXPECT_EQ(baseline_used, pool.used());

    // 3. With sufficient budget, merge overwrite succeeds in-place (preserving
    //    inode & hard-link aliases) and releases the materialized snapshot
    //    reservation on close() (allowing at most 1 BufferPool page of pool
    //    metadata retention).
    {
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(primary), {bp, true}));
      ASSERT_EQ(0, target->merge({merge_src}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kNewCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(primary)));
      EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                             ailego::FileHelper::PathToUtf8(alias)));
      EXPECT_EQ(read_bytes(primary), read_bytes(alias));
    }
    EXPECT_LE(pool.used(), baseline_used + 32 * 1024);
  }
  ASSERT_EQ(0, merge_src->close());
}

TEST_F(SharedBuildInputTest,
       NewTargetDumpFailureDoesNotUnlinkConcurrentlySwappedFile) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 48;

  struct FaultGuard {
    ~FaultGuard() {
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 0;
    }
  } fault_guard;

  class DumpConcurrentSwapHook final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!format) return;
      if (std::strstr(format, "Begin IVFBuilder::dump") == nullptr &&
          std::strstr(format, "Begin DiskAnnBuilder::dump") == nullptr) {
        return;
      }
      if (!armed_.exchange(false, std::memory_order_acq_rel)) return;
      // Atomically swap a new file into target_path_ while dump() is running.
      const fs::path tmp = target_path_.parent_path() / "concurrent_swap.tmp";
      {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << payload_;
      }
      std::error_code ec;
      fs::rename(tmp, target_path_, ec);
      if (!ec) {
        swapped_id_ = ailego::File::IdentifyPath(
            ailego::FileHelper::PathToUtf8(target_path_));
        swapped_.store(true, std::memory_order_release);
      }
    }

    void arm(const fs::path &target_path, std::string payload) {
      target_path_ = target_path;
      payload_ = std::move(payload);
      swapped_id_ = {};
      swapped_.store(false, std::memory_order_release);
      armed_.store(true, std::memory_order_release);
    }
    bool swapped() const {
      return swapped_.load(std::memory_order_acquire);
    }
    ailego::File::Identity swapped_id() const {
      return swapped_id_;
    }

   private:
    std::atomic<bool> armed_{false};
    std::atomic<bool> swapped_{false};
    fs::path target_path_;
    std::string payload_;
    ailego::File::Identity swapped_id_{};
  };

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] =
          base + static_cast<float>(id + 1) + static_cast<float>(d) * 0.25F;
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

  auto hook = std::make_shared<DumpConcurrentSwapHook>();
  int previous_level = ailego::Logger::LEVEL_DEBUG;
  while (previous_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(previous_level)) {
    ++previous_level;
  }
  auto previous_logger = ailego::LoggerBroker::Register(hook);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  struct LoggerGuard {
    int level;
    ailego::Logger::Pointer prev;
    ~LoggerGuard() {
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(prev));
    }
  } logger_guard{previous_level, std::move(previous_logger)};

  for (const auto &[tag, param] : targets) {
    SCOPED_TRACE(tag);
    const fs::path case_dir =
        directory_ / (std::string("concurrent_swap_") + tag);
    ASSERT_TRUE(fs::create_directories(case_dir));
    const fs::path target_path = case_dir / "index.bin";
    const std::string target_utf8 = ailego::FileHelper::PathToUtf8(target_path);

    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(target_utf8, {bp, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(i, 100.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
    }

    // 1. Concurrent file swapped into target_path during dump() + dump failure:
    //    Core aborts and closes its handle without unlinking target_path by
    //    name, so the concurrently swapped file keeps its exact inode and
    //    bytes.
    {
      const std::string payload = "swapped-during-dump-rollback";
      hook->arm(target_path, payload);
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 1;
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_FALSE(target->is_trained());
      ASSERT_TRUE(hook->swapped());
      ASSERT_TRUE(hook->swapped_id().valid);
      ASSERT_TRUE(fs::exists(target_path));
      EXPECT_EQ(hook->swapped_id(), ailego::File::IdentifyPath(target_utf8));
      EXPECT_EQ(payload, read_bytes(target_path));
      ASSERT_TRUE(fs::remove(target_path));
    }

    // 2. Retrying train() on the same object publishes cleanly and reopens with
    //    all vectors readable.
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());

    auto verify = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, verify);
    ASSERT_EQ(0, verify->open(target_utf8, {mmap, false, true}));
    ASSERT_EQ(kCount, verify->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, verify->fetch(0u, &fetched));
    const auto expected = make_row(0u, 100.0F);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                          sizeof(expected)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, verify->close());
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapBuildAndNonConsecutiveMergeSucceedUnderLowPoolBudget) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr size_t kDim = 8;
  static constexpr size_t kLowPoolRemaining = 6UL
                                              << 10;  // 6 KiB in 64 MiB pool.
  static constexpr uint32_t kDirectCount = 512;
  static constexpr uint32_t kMergeCount = 4096;

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDim> row;
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = base + static_cast<float>((id % 128u) + 1u) * 0.5F +
               static_cast<float>(id / 128u) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };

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

  auto &pool = ailego::MemoryLimitPool::get_instance();

  // 1. Plain MMAP IVF direct build (512 vectors) succeeds when only 6 KiB
  //    remain in the global 64 MiB MemoryLimitPool (512 * 16 B = 8 KiB
  //    borrowed pointer/key tables must stay unbudgeted on MMAP).
  {
    const fs::path dst_path = directory_ / "low_pool_mmap_direct.ivf";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);
    {
      ASSERT_GT(pool.capacity(), pool.used() + kLowPoolRemaining);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kLowPoolRemaining));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst_utf8, {mmap, true}));
      for (uint32_t id = 0; id < kDirectCount; ++id) {
        const auto row = make_row(id, 10.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kDirectCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    ASSERT_TRUE(fs::exists(dst_path));

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(dst_utf8, {mmap, false, true}));
    ASSERT_EQ(kDirectCount, reopened->get_doc_count());
    for (uint32_t id : {0u, 1u, kDirectCount / 2u, kDirectCount - 1u}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
      const auto expected = make_row(id, 10.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // 2. Plain MMAP IVF merge with 4096 non-consecutive source keys succeeds
  //    when only 6 KiB remain in the global pool (4096 * 4 B = 16 KiB ordinal
  //    key table and 64 KiB borrowed tables must stay unbudgeted on MMAP).
  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_use_id_map(true)
                        .build();
  const fs::path src_path = directory_ / "low_pool_nonconsec_src.flat";
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(ailego::FileHelper::PathToUtf8(src_path), {mmap, true}));
  {
    const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32, kDim);
    auto streamer = source->index_searcher();
    ASSERT_NE(nullptr, streamer);
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    for (uint32_t i = 0; i < kMergeCount; ++i) {
      const auto row = make_row(i, 200.0F);
      ASSERT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2u, row.data(),
                                      qmeta, ctx));
    }
    ASSERT_EQ(0, source->flush());
    ASSERT_EQ(kMergeCount, source->get_doc_count());
  }

  {
    const fs::path dst_path = directory_ / "low_pool_mmap_merge.ivf";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst_path);
    {
      ASSERT_GT(pool.capacity(), pool.used() + kLowPoolRemaining);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(
          filler.add(pool.capacity() - pool.used() - kLowPoolRemaining));

      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst_utf8, {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(kMergeCount, target->get_doc_count());
      ASSERT_EQ(0, target->close());
    }
    ASSERT_TRUE(fs::exists(dst_path));

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(dst_utf8, {mmap, false, true}));
    ASSERT_EQ(kMergeCount, reopened->get_doc_count());
    for (uint32_t id : {0u, 1u, kMergeCount / 2u, kMergeCount - 1u}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
      const auto expected = make_row(id, 200.0F);
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // 3. Contrast: BufferPool IVF merge still enforces MemoryLimitPool on both
  //    the non-consecutive ordinal key table (16 KiB > 6 KiB) and the borrowed
  //    pointer/key tables (4096 * 16 B = 64 KiB > 6 KiB on InnerProduct).
  {
    const fs::path bp_ordinal_dst = directory_ / "low_pool_bp_ordinal.ivf";
    const fs::path bp_borrow_dst = directory_ / "low_pool_bp_borrow.ivf";
    ASSERT_GT(pool.capacity(), pool.used() + kLowPoolRemaining);
    ailego::MemoryReservation filler;
    ASSERT_NO_THROW(
        filler.add(pool.capacity() - pool.used() - kLowPoolRemaining));

    auto bp_ordinal = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, bp_ordinal);
    ASSERT_EQ(0,
              bp_ordinal->open(ailego::FileHelper::PathToUtf8(bp_ordinal_dst),
                               {bp, true}));
    EXPECT_EQ(core::IndexError_NoMemory, bp_ordinal->merge({source}, {}));
    EXPECT_FALSE(bp_ordinal->is_trained());
    EXPECT_FALSE(fs::exists(bp_ordinal_dst));
    ASSERT_EQ(0, bp_ordinal->close());

    auto bp_borrow = IndexFactory::CreateAndInitIndex(*ivf_ip_param);
    ASSERT_NE(nullptr, bp_borrow);
    ASSERT_EQ(0, bp_borrow->open(ailego::FileHelper::PathToUtf8(bp_borrow_dst),
                                 {bp, true}));
    EXPECT_EQ(core::IndexError_NoMemory, bp_borrow->merge({source}, {}));
    EXPECT_FALSE(bp_borrow->is_trained());
    EXPECT_FALSE(fs::exists(bp_borrow_dst));
    ASSERT_EQ(0, bp_borrow->close());
  }
  ASSERT_EQ(0, source->close());
}

}  // namespace
}  // namespace zvec
