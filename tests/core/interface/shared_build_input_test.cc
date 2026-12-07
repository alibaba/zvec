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
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "interface/indexes/buffered_input.h"
#include "utility/temporary_buffer_storage.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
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
int &builder_reset_skip();
int &builder_reset_failures();
int &post_publish_open_failures();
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
  } reset_guard;

  auto make_row = [](uint32_t id, uint32_t version) {
    std::array<float, kDimension> row;
    uint32_t state = version * 2654435761u + (id + 1u) * 2246822519u;
    for (size_t d = 0; d < kDimension; ++d) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      row[d] = static_cast<float>(static_cast<int32_t>(state % 2001u) - 1000) /
                   500.0F +
               static_cast<float>(version) * 0.25F;
    }
    return row;
  };
  auto read_file_bytes = [](const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  };
  auto make_query_param = [](IndexType type) -> BaseIndexQueryParam::Pointer {
    if (type == IndexType::kIVF) {
      auto qp = std::make_shared<IVFQueryParam>();
      qp->topk = 5;
      qp->nprobe = 2;
      return qp;
    }
    auto qp = std::make_shared<DiskAnnQueryParam>();
    qp->topk = 5;
    qp->list_size = 64;
    return qp;
  };
  auto verify_queryable = [&](const BaseIndexParam &param, const fs::path &path,
                              uint32_t count, uint32_t version) {
    auto reader = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(path),
                              {bp, false, true}));
    ASSERT_EQ(count, reader->get_doc_count());
    for (uint32_t id : {0u, count / 2, count - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reader->fetch(id, &fetched)) << "doc_id=" << id;
      const auto row = make_row(id, version);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      SearchResult result;
      ASSERT_EQ(0, reader->search(VectorData{DenseVector{row.data()}},
                                  make_query_param(param.index_type), &result));
      bool found = false;
      for (const auto &doc : result.doc_list_) {
        if (doc.key() == id) found = true;
      }
      EXPECT_TRUE(found) << "Missing doc_id " << id;
    }
    ASSERT_EQ(0, reader->close());
  };

  std::vector<std::pair<BaseIndexParam::Pointer, const char *>> specs{
      {IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kL2sq)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build(),
       "Begin IVFBuilder::dump"}};
#if DISKANN_SUPPORTED
  specs.push_back({DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(32)
                       .with_list_size(64)
                       .with_pq_chunk_num(16)
                       .build(),
                   "Begin DiskAnnBuilder::dump"});
#endif

  ScopedLogCapture logs;
  for (bool readonly_parent : {false, true}) {
#if defined(_WIN32)
    if (readonly_parent) continue;
#endif
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto &param = *specs[i].first;
      const char *dump_log = specs[i].second;
      SCOPED_TRACE(readonly_parent ? "readonly_parent" : "writable_parent");
      SCOPED_TRACE(static_cast<int>(param.index_type));

      const auto case_dir =
          directory_ /
          ("dump_preserve_" + std::to_string(readonly_parent ? 1 : 0) + "_" +
           std::to_string(i));
      const auto out_dir = case_dir / "out";
      const auto tmp_dir = fs::absolute(case_dir / "tmp");
      ASSERT_TRUE(fs::create_directories(out_dir));
      ASSERT_TRUE(fs::create_directories(tmp_dir));
      const auto target_path = out_dir / "index";
      const auto target_utf8 = ailego::FileHelper::PathToUtf8(target_path);

      // 1. Build and verify an existing queryable index on disk.
      {
        auto existing = IndexFactory::CreateAndInitIndex(param);
        ASSERT_NE(nullptr, existing);
        ASSERT_EQ(0, existing->open(target_utf8, {bp, true}));
        for (uint32_t id = 0; id < kOldCount; ++id) {
          const auto row = make_row(id, 1u);
          ASSERT_EQ(0, existing->add(VectorData{DenseVector{row.data()}}, id));
        }
        ASSERT_EQ(0, existing->train());
        ASSERT_EQ(0, existing->close());
      }
      verify_queryable(param, target_path, kOldCount, 1u);
      const std::string original_bytes = read_file_bytes(target_path);
      ASSERT_FALSE(original_bytes.empty());

      // Optionally lock parent directory (keeping the existing file writable)
      // to exercise the temp-dir staging + overwrite fallback path.
      auto saved_perms = fs::status(out_dir).permissions();
      bool locked_parent = false;
      const auto unlock_parent = ailego::ScopeGuard::Make([&] {
        if (locked_parent) {
          std::error_code ec;
          fs::permissions(out_dir, saved_perms, ec);
          EXPECT_FALSE(ec);
        }
      });
#if !defined(_WIN32)
      const char *prev_tmpdir = std::getenv("TMPDIR");
      const bool had_tmpdir = prev_tmpdir != nullptr;
      const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
      const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
        if (readonly_parent) {
          EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                                  : unsetenv("TMPDIR"));
        }
      });
      if (readonly_parent) {
        fs::permissions(target_path,
                        fs::perms::owner_read | fs::perms::owner_write);
        fs::permissions(out_dir, static_cast<fs::perms>(0555));
        locked_parent = true;
        std::error_code probe_ec;
        if (fs::create_directory(out_dir / "perm-probe", probe_ec)) {
          fs::remove(out_dir / "perm-probe", probe_ec);
          continue;
        }
        ASSERT_EQ(std::errc::permission_denied, probe_ec);
        ASSERT_EQ(0, setenv("TMPDIR", tmp_dir.c_str(), 1));
      }
#endif

      // 2. Build a replacement index targeting the same file path.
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
        SCOPED_TRACE(fail_skip == 0 ? "first_row_dump_oom"
                                    : "last_row_dump_oom");
        logs.clear();
        core_interface::testing::buffered_ordinal_read_skip() = fail_skip;
        core_interface::testing::buffered_ordinal_read_failures() = 1;
        EXPECT_EQ(core::IndexError_NoMemory, target->train());
        EXPECT_EQ(0, core_interface::testing::buffered_ordinal_read_skip());
        EXPECT_EQ(0, core_interface::testing::buffered_ordinal_read_failures());
        EXPECT_FALSE(target->is_trained());
        EXPECT_TRUE(logs.contains(dump_log));

        EXPECT_EQ(original_bytes, read_file_bytes(target_path));
        verify_queryable(param, target_path, kOldCount, 1u);

        size_t entry_count = 0;
        for (const auto &entry : fs::directory_iterator(out_dir)) {
          (void)entry;
          ++entry_count;
        }
        EXPECT_EQ(1u, entry_count);
        EXPECT_TRUE(fs::is_empty(tmp_dir));
      }

      // 4. Retry on the same target after budget recovers: publishes new index.
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
      EXPECT_TRUE(fs::is_empty(tmp_dir));

      verify_queryable(param, target_path, kNewCount, 2u);
    }
  }
}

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

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       StagedPublishPreservesSymlinksPermissionsAndNoTmpdirFallback) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;
  const fs::perms mode_0400 = fs::perms::owner_read;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;
  const fs::perms mode_0700 = fs::perms::owner_all;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core_interface::testing::buffered_ordinal_read_skip() = 0;
      core_interface::testing::buffered_ordinal_read_failures() = 0;
    }
  } reset_faults;

  // Observes staged directories/files during builder::dump() (before publish)
  // to verify the private directory is 0700 and the staged file is 0600 before
  // and after index bytes are written.
  class StagingPermissionObserver {
   public:
    explicit StagingPermissionObserver(fs::path watch_dir)
        : logger_(std::make_shared<ObserverLogger>(std::move(watch_dir))) {
      previous_level_ = ailego::Logger::LEVEL_DEBUG;
      while (previous_level_ < ailego::Logger::LEVEL_FATAL &&
             !ailego::LoggerBroker::IsLevelEnabled(previous_level_)) {
        ++previous_level_;
      }
      previous_ = ailego::LoggerBroker::Register(logger_);
      ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
    }

    ~StagingPermissionObserver() {
      ailego::LoggerBroker::SetLevel(previous_level_);
      ailego::LoggerBroker::Register(std::move(previous_));
    }

    size_t observed_checks() const {
      return logger_->observed_checks();
    }
    bool observed_nonzero_0600_file() const {
      return logger_->observed_nonzero_0600_file();
    }
    bool all_dirs_0700() const {
      return logger_->all_dirs_0700();
    }
    bool all_files_0600() const {
      return logger_->all_files_0600();
    }

   private:
    class ObserverLogger : public ailego::Logger {
     public:
      explicit ObserverLogger(fs::path watch_dir)
          : watch_dir_(std::move(watch_dir)) {}
      int init(const ailego::Params &) override {
        return 0;
      }
      int cleanup() override {
        return 0;
      }
      void log(int, const char *, int, const char *format,
               va_list args) override {
        char buf[256];
        va_list copy;
        va_copy(copy, args);
        const int n = std::vsnprintf(buf, sizeof(buf), format, copy);
        va_end(copy);
        const std::string_view msg(
            buf, n > 0 ? std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1)
                       : 0);
        if (msg.find("Begin IVFBuilder::dump") == std::string_view::npos &&
            msg.find("End IVFBuilder::dump") == std::string_view::npos &&
            msg.find("Begin DiskAnnBuilder::dump") == std::string_view::npos &&
            msg != "DiskAnnBuilder::dump") {
          return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        std::error_code ec;
        for (const auto &entry : fs::directory_iterator(watch_dir_, ec)) {
          if (ec) break;
          const auto name = entry.path().filename().string();
          if (name.rfind(".zvec-create-", 0) != 0) continue;
          const auto dir_mode =
              fs::status(entry.path(), ec).permissions() & fs::perms::mask;
          if (ec || dir_mode != fs::perms::owner_all) {
            all_dirs_0700_ = false;
          }
          const fs::path data_path = entry.path() / "data";
          const auto file_status = fs::status(data_path, ec);
          if (ec || !fs::is_regular_file(file_status)) continue;
          ++observed_checks_;
          const auto file_mode = file_status.permissions() & fs::perms::mask;
          if (file_mode != (fs::perms::owner_read | fs::perms::owner_write)) {
            all_files_0600_ = false;
          }
          const auto sz = fs::file_size(data_path, ec);
          if (!ec && sz > 0 &&
              file_mode == (fs::perms::owner_read | fs::perms::owner_write)) {
            observed_nonzero_0600_file_ = true;
          }
        }
      }

      size_t observed_checks() const {
        std::lock_guard<std::mutex> lk(mu_);
        return observed_checks_;
      }
      bool observed_nonzero_0600_file() const {
        std::lock_guard<std::mutex> lk(mu_);
        return observed_nonzero_0600_file_;
      }
      bool all_dirs_0700() const {
        std::lock_guard<std::mutex> lk(mu_);
        return all_dirs_0700_;
      }
      bool all_files_0600() const {
        std::lock_guard<std::mutex> lk(mu_);
        return all_files_0600_;
      }

     private:
      fs::path watch_dir_;
      mutable std::mutex mu_;
      size_t observed_checks_{0};
      bool observed_nonzero_0600_file_{false};
      bool all_dirs_0700_{true};
      bool all_files_0600_{true};
    };

    std::shared_ptr<ObserverLogger> logger_;
    ailego::Logger::Pointer previous_;
    int previous_level_{ailego::Logger::LEVEL_WARN};
  };

  auto make_row = [](uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  };
  auto read_file_bytes = [](const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  };
  auto build_direct = [&](const BaseIndexParam &param, const fs::path &path,
                          StorageOptions::StorageType storage_type,
                          uint32_t count, float base) -> int {
    auto idx = IndexFactory::CreateAndInitIndex(param);
    if (!idx) return core::IndexError_Runtime;
    int ret = idx->open(ailego::FileHelper::PathToUtf8(path),
                        {storage_type, true});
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
  auto build_flat_source = [&](MetricType metric, const fs::path &path,
                               uint32_t count, float base) -> Index::Pointer {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(metric)
                          .with_dimension(kDimension)
                          .build();
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    EXPECT_EQ(0,
              src->open(ailego::FileHelper::PathToUtf8(path), {mmap, true}));
    for (uint32_t id = 0; id < count; ++id) {
      const auto row = make_row(id, base);
      EXPECT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, id));
    }
    EXPECT_EQ(0, src->train());
    return src;
  };
  auto verify_vectors = [&](const BaseIndexParam &param, const fs::path &path,
                            uint32_t count, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0,
              idx->open(ailego::FileHelper::PathToUtf8(path), {bp, false, true}));
    ASSERT_EQ(count, idx->get_doc_count());
    for (uint32_t id : {0u, count / 2, count - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(id, &fetched)) << "doc_id=" << id;
      const auto row = make_row(id, base);
      const auto &raw = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      ASSERT_EQ(sizeof(row), raw.size());
      std::array<float, kDimension> actual;
      std::memcpy(actual.data(), raw.data(), sizeof(actual));
      for (size_t d = 0; d < kDimension; ++d) {
        EXPECT_NEAR(row[d], actual[d], 1e-3F) << "doc_id=" << id << " d=" << d;
      }
    }
    ASSERT_EQ(0, idx->close());
  };

  // 0. StagedPath::prepare_in_directory preserves short relative paths, creates
  // a 0700 private directory, replaces an existing file, and cleans up on exit.
  {
    const auto rel_case = directory_ / "staged_rel_case";
    ASSERT_TRUE(fs::create_directories(rel_case));
    const fs::path saved_cwd = fs::current_path();
    const auto restore_cwd = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::current_path(saved_cwd, ec);
      EXPECT_FALSE(ec);
    });
    fs::current_path(rel_case);
    ASSERT_TRUE(fs::create_directories("sub"));
    {
      std::ofstream out("sub/target.bin", std::ios::binary);
      out << "old";
    }
    std::string staged_dir;
    {
      ailego::StagedPath staged;
      ASSERT_TRUE(staged.prepare_in_directory("sub"));
      EXPECT_FALSE(fs::path(staged.path()).is_absolute());
      EXPECT_EQ(0u, staged.path().rfind("sub/.zvec-create-", 0));
      const fs::path dir_path = fs::path(staged.path()).parent_path();
      staged_dir = dir_path.string();
      EXPECT_EQ(mode_0700, fs::status(dir_path).permissions() & fs::perms::mask);
      {
        std::ofstream out(staged.path(), std::ios::binary);
        out << "new-payload";
      }
      ASSERT_TRUE(staged.replace("sub/target.bin"));
    }
    EXPECT_FALSE(fs::exists(staged_dir));
    EXPECT_EQ("new-payload", read_file_bytes("sub/target.bin"));
  }

  struct IndexSpec {
    const char *name;
    MetricType metric;
    bool bp_direct_reads_external;
    bool bp_dump_uses_ordinal_reader;
    bool mmap_merge_reads_external;
    BaseIndexParam::Pointer param;
  };
  std::vector<IndexSpec> specs;
  specs.push_back(
      {"ivf_l2", MetricType::kL2sq, /*bp_direct_reads_external=*/true,
       /*bp_dump_uses_ordinal_reader=*/true,
       /*mmap_merge_reads_external=*/true,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kL2sq)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build()});
  // IVF IP merge borrows source mmap vectors via RandomAccessIndexHolder
  // (MipsConverter skips source_reader_, while IP Flat source needs no revert).
  specs.push_back(
      {"ivf_ip", MetricType::kInnerProduct, /*bp_direct_reads_external=*/false,
       /*bp_dump_uses_ordinal_reader=*/false,
       /*mmap_merge_reads_external=*/true,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kInnerProduct)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build()});
  // IVF Cosine direct MMAP overwrite is pure in-memory; Cosine Flat -> Cosine
  // IVF merge reverts vectors into owned RandomAccessIndexHolder RAM.
  specs.push_back(
      {"ivf_cosine", MetricType::kCosine, /*bp_direct_reads_external=*/false,
       /*bp_dump_uses_ordinal_reader=*/false,
       /*mmap_merge_reads_external=*/false,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kCosine)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build()});
#if DISKANN_SUPPORTED
  specs.push_back(
      {"diskann_l2", MetricType::kL2sq, /*bp_direct_reads_external=*/true,
       /*bp_dump_uses_ordinal_reader=*/true,
       /*mmap_merge_reads_external=*/true,
       DiskAnnIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kL2sq)
           .with_dimension(kDimension)
           .with_max_degree(8)
           .with_list_size(16)
           .with_pq_chunk_num(4)
           .build()});
  specs.push_back(
      {"diskann_cosine", MetricType::kCosine, /*bp_direct_reads_external=*/true,
       /*bp_dump_uses_ordinal_reader=*/false,
       /*mmap_merge_reads_external=*/true,
       DiskAnnIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kCosine)
           .with_dimension(kDimension)
           .with_max_degree(8)
           .with_list_size(16)
           .with_pq_chunk_num(4)
           .build()});
#endif

  for (size_t i = 0; i < specs.size(); ++i) {
    const auto &spec = specs[i];
    const auto &param = *spec.param;
    SCOPED_TRACE(spec.name);
    const auto case_dir = directory_ / ("publish_sem_" + std::string(spec.name));
    ASSERT_TRUE(fs::create_directories(case_dir));

    // 1. Symlink target: preserve the symlink and update the underlying file.
    {
      const auto real_path = case_dir / "real.index";
      const auto link_path = case_dir / "link.index";
      ASSERT_EQ(0, build_direct(param, real_path, bp, kOldCount, 10.0F));
      fs::create_symlink(real_path.filename(), link_path);
      ASSERT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));

      ASSERT_EQ(0, build_direct(param, link_path, bp, kNewCount, 200.0F));
      EXPECT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      EXPECT_EQ(real_path.filename(), fs::read_symlink(link_path));
      verify_vectors(param, real_path, kNewCount, 200.0F);
      verify_vectors(param, link_path, kNewCount, 200.0F);
    }

    // 2. Existing regular file with 0600 permissions: staging directory is 0700
    // and staging file is 0600 before/during dump; final file stays 0600.
    if (spec.bp_direct_reads_external) {
      const auto perm_dir = case_dir / "sibling_perm";
      ASSERT_TRUE(fs::create_directories(perm_dir));
      const auto perm_path = perm_dir / "secret.index";
      ASSERT_EQ(0, build_direct(param, perm_path, bp, kOldCount, 10.0F));
      fs::permissions(perm_path, mode_0600, fs::perm_options::replace);
      ASSERT_EQ(mode_0600,
                fs::status(perm_path).permissions() & fs::perms::mask);

      {
        StagingPermissionObserver observer(perm_dir);
        ASSERT_EQ(0, build_direct(param, perm_path, bp, kNewCount, 300.0F));
        EXPECT_GE(observer.observed_checks(), 2u);
        EXPECT_TRUE(observer.observed_nonzero_0600_file());
        EXPECT_TRUE(observer.all_dirs_0700());
        EXPECT_TRUE(observer.all_files_0600());
      }
      EXPECT_EQ(mode_0600,
                fs::status(perm_path).permissions() & fs::perms::mask);
      verify_vectors(param, perm_path, kNewCount, 300.0F);

      // Read-only (0400) existing file in writable directory must fail with
      // CreateFile instead of replacing it via rename.
      const std::string ro_file_bytes = read_file_bytes(perm_path);
      fs::permissions(perm_path, mode_0400, fs::perm_options::replace);
      const auto restore_file_perms = ailego::ScopeGuard::Make([&] {
        std::error_code ec;
        fs::permissions(perm_path, mode_0600, fs::perm_options::replace, ec);
      });
      EXPECT_EQ(core::IndexError_CreateFile,
                build_direct(param, perm_path, bp, kOldCount, 50.0F));
      EXPECT_EQ(ro_file_bytes, read_file_bytes(perm_path));
    }

    // 3. Read-only parent directory contrast (unavailable TMPDIR vs available
    // TMPDIR). Skip permission assertions only if running as root.
    const auto ro_dir = case_dir / "ro_parent";
    ASSERT_TRUE(fs::create_directories(ro_dir));
    const auto mmap_direct_path = ro_dir / "mmap_direct.index";
    const auto bp_direct_path = ro_dir / "bp_direct.index";
    const auto mmap_merge_path = ro_dir / "mmap_merge.index";
    ASSERT_EQ(0, build_direct(param, mmap_direct_path, mmap, kOldCount, 10.0F));
    ASSERT_EQ(0, build_direct(param, bp_direct_path, mmap, kOldCount, 10.0F));
    ASSERT_EQ(0, build_direct(param, mmap_merge_path, mmap, kOldCount, 10.0F));
    fs::permissions(mmap_direct_path, mode_0600, fs::perm_options::replace);
    fs::permissions(bp_direct_path, mode_0600, fs::perm_options::replace);
    fs::permissions(mmap_merge_path, mode_0600, fs::perm_options::replace);
    const std::string bp_old_bytes = read_file_bytes(bp_direct_path);
    const std::string merge_old_bytes = read_file_bytes(mmap_merge_path);

    auto merge_source = build_flat_source(
        spec.metric, case_dir / "merge_src.flat", kNewCount, 500.0F);
    ASSERT_NE(nullptr, merge_source);
    const auto close_source = ailego::ScopeGuard::Make([&] {
      if (merge_source) merge_source->close();
    });

    const auto saved_dir_perms = fs::status(ro_dir).permissions();
    const auto restore_dir = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::permissions(ro_dir, saved_dir_perms, ec);
      EXPECT_FALSE(ec);
    });
    fs::permissions(ro_dir, static_cast<fs::perms>(0555));
    std::error_code probe_ec;
    if (fs::create_directory(ro_dir / "perm-probe", probe_ec)) {
      fs::remove(ro_dir / "perm-probe", probe_ec);
      continue;
    }
    ASSERT_EQ(std::errc::permission_denied, probe_ec);

    const char *prev_tmpdir = std::getenv("TMPDIR");
    const bool had_tmpdir = prev_tmpdir != nullptr;
    const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
    const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
      EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                              : unsetenv("TMPDIR"));
    });

    const auto writable_tmp = fs::absolute(case_dir / "writable_tmp");
    ASSERT_TRUE(fs::create_directories(writable_tmp));

    // Prepare the BP paged build while TMPDIR is writable so BufferedInput's
    // scratch file is created, then switch TMPDIR to an unwritable path before
    // train() to verify PublishDumpedIndex refuses to truncate the old file.
    Index::Pointer bp_target;
    if (spec.bp_direct_reads_external) {
      ASSERT_EQ(0, setenv("TMPDIR", writable_tmp.c_str(), 1));
      bp_target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, bp_target);
      ASSERT_EQ(0, bp_target->open(
                       ailego::FileHelper::PathToUtf8(bp_direct_path),
                       {bp, true}));
      for (uint32_t id = 0; id < kNewCount; ++id) {
        const auto row = make_row(id, 450.0F);
        ASSERT_EQ(0, bp_target->add(VectorData{DenseVector{row.data()}}, id));
      }
    }
    const auto close_bp_target = ailego::ScopeGuard::Make([&] {
      if (bp_target) bp_target->close();
    });

    // 3a. Unavailable TMPDIR:
    // - Pure in-memory MMAP direct overwrite (including COSINE) still succeeds.
    // - Buffer Pool paged direct overwrite (when dump reads external input)
    //   returns CreateFile and leaves old file byte-for-byte intact.
    // - MMAP deferred merge (IVF ordinal-read L2, IVF RandomAccess-borrowing
    //   IP, and DiskANN L2/COSINE) returns CreateFile and leaves old file
    //   byte-for-byte intact.
    const auto missing_tmp = fs::absolute(ro_dir / "unwritable_tmp");
    ASSERT_EQ(0, setenv("TMPDIR", missing_tmp.c_str(), 1));

    ASSERT_EQ(0, build_direct(param, mmap_direct_path, mmap, kNewCount, 400.0F));
    EXPECT_EQ(mode_0600,
              fs::status(mmap_direct_path).permissions() & fs::perms::mask);
    verify_vectors(param, mmap_direct_path, kNewCount, 400.0F);

    if (spec.bp_direct_reads_external) {
      EXPECT_EQ(core::IndexError_CreateFile, bp_target->train());
      EXPECT_FALSE(bp_target->is_trained());
      EXPECT_EQ(bp_old_bytes, read_file_bytes(bp_direct_path));
      verify_vectors(param, bp_direct_path, kOldCount, 10.0F);
    }

    {
      auto merge_target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, merge_target);
      ASSERT_EQ(0, merge_target->open(
                       ailego::FileHelper::PathToUtf8(mmap_merge_path),
                       {mmap, true}));
      if (spec.mmap_merge_reads_external) {
        EXPECT_EQ(core::IndexError_CreateFile,
                  merge_target->merge({merge_source}, {}));
        EXPECT_FALSE(merge_target->is_trained());
        EXPECT_EQ(merge_old_bytes, read_file_bytes(mmap_merge_path));
        verify_vectors(param, mmap_merge_path, kOldCount, 10.0F);

        // 3b. Make TMPDIR available: retry publish on the same deferred merge
        // target -> stages in 0700 dir / 0600 file inside TMPDIR, overwrites in
        // place, preserves 0600, updates vectors, and cleans up TMPDIR.
        ASSERT_EQ(0, setenv("TMPDIR", writable_tmp.c_str(), 1));
        {
          StagingPermissionObserver observer(writable_tmp);
          ASSERT_EQ(0, merge_target->train());
          EXPECT_TRUE(merge_target->is_trained());
          EXPECT_GE(observer.observed_checks(), 2u);
          EXPECT_TRUE(observer.observed_nonzero_0600_file());
          EXPECT_TRUE(observer.all_dirs_0700());
          EXPECT_TRUE(observer.all_files_0600());
        }
        ASSERT_EQ(0, merge_target->close());
        EXPECT_EQ(mode_0600,
                  fs::status(mmap_merge_path).permissions() & fs::perms::mask);
        verify_vectors(param, mmap_merge_path, kNewCount, 500.0F);
      } else {
        // Materialized merge does not read external sources during dump and
        // succeeds directly even without TMPDIR.
        ASSERT_EQ(0, merge_target->merge({merge_source}, {}));
        EXPECT_TRUE(merge_target->is_trained());
        ASSERT_EQ(0, merge_target->close());
        EXPECT_EQ(mode_0600,
                  fs::status(mmap_merge_path).permissions() & fs::perms::mask);
        verify_vectors(param, mmap_merge_path, kNewCount, 500.0F);
      }

      // 3c. With TMPDIR available, BP paged direct build dump read failure
      // preserves old file byte-for-byte, cleans up staged dir, and retry
      // succeeds with in-place overwrite.
      if (spec.bp_direct_reads_external) {
        ASSERT_EQ(0, setenv("TMPDIR", writable_tmp.c_str(), 1));
        if (spec.bp_dump_uses_ordinal_reader) {
          core_interface::testing::buffered_ordinal_read_skip() = 0;
          core_interface::testing::buffered_ordinal_read_failures() = 1;
          EXPECT_EQ(core::IndexError_NoMemory, bp_target->train());
          EXPECT_FALSE(bp_target->is_trained());
          EXPECT_EQ(bp_old_bytes, read_file_bytes(bp_direct_path));
          verify_vectors(param, bp_direct_path, kOldCount, 10.0F);
        }

        {
          StagingPermissionObserver observer(writable_tmp);
          ASSERT_EQ(0, bp_target->train());
          EXPECT_TRUE(bp_target->is_trained());
          EXPECT_GE(observer.observed_checks(), 2u);
          EXPECT_TRUE(observer.observed_nonzero_0600_file());
          EXPECT_TRUE(observer.all_dirs_0700());
          EXPECT_TRUE(observer.all_files_0600());
        }
        ASSERT_EQ(0, bp_target->close());
        bp_target.reset();
        EXPECT_TRUE(fs::is_empty(writable_tmp));
        EXPECT_EQ(mode_0600,
                  fs::status(bp_direct_path).permissions() & fs::perms::mask);
        verify_vectors(param, bp_direct_path, kNewCount, 450.0F);
      }
      if (!bp_target) {
        EXPECT_TRUE(fs::is_empty(writable_tmp));
      }
    }
  }
}
#endif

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

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest,
       StagedPublishFallsBackToTmpdirWhenStagedFilePathExceedsLimit) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;

  // Measure the current private staging directory name length so we can craft a
  // parent path where mkdir("<parent>/.zvec-create-...") succeeds while
  // creating "<parent>/.zvec-create-.../data" fails with ENAMETOOLONG.
  size_t staged_dir_name_len = 0;
  {
    ailego::StagedPath probe;
    ASSERT_TRUE(
        probe.prepare_in_directory(ailego::FileHelper::PathToUtf8(directory_)));
    staged_dir_name_len =
        fs::path(probe.path()).parent_path().filename().string().size();
  }

  constexpr size_t kPathLimit = PATH_MAX - 1;
  // Target: parent + "/" + staged_dir_name <= kPathLimit - 1, while
  //         parent + "/" + staged_dir_name + "/data" > kPathLimit.
  const size_t target_parent_len = kPathLimit - 1 - staged_dir_name_len - 1;
  fs::path long_parent = fs::absolute(directory_ / "lp");
  ASSERT_TRUE(fs::create_directories(long_parent));
  while (long_parent.string().size() + 1 < target_parent_len) {
    const size_t remaining = target_parent_len - long_parent.string().size() - 1;
    const size_t seg_len = std::min<size_t>(remaining, 200u);
    long_parent /= std::string(seg_len, 'a');
    ASSERT_TRUE(fs::create_directories(long_parent));
  }
  const std::string long_parent_utf8 = ailego::FileHelper::PathToUtf8(long_parent);
  ASSERT_EQ(target_parent_len, long_parent_utf8.size());

  // Confirm the exact boundary: private dir succeeds, "/data" file fails.
  {
    ailego::StagedPath probe;
    if (!probe.prepare_in_directory(long_parent_utf8)) {
      GTEST_SKIP() << "Filesystem path limit differs from PATH_MAX";
    }
    ailego::File data_probe;
    if (data_probe.create_exclusive(probe.path().c_str())) {
      data_probe.close();
      GTEST_SKIP() << "Filesystem allows paths longer than PATH_MAX";
    }
  }
  ASSERT_TRUE(fs::is_empty(long_parent));

  // Create a short writable TMPDIR outside the deep path.
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path short_tmp =
      fs::path("/tmp") / ("zvec-pt-" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directories(short_tmp));
  const auto cleanup_short_tmp = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    fs::remove_all(short_tmp, ec);
  });

  const char *prev_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = prev_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", short_tmp.c_str(), 1));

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
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(
                   ailego::FileHelper::PathToUtf8(directory_ / "lp_src.flat"),
                   {mmap, true}));
  for (uint32_t id = 0; id < kNewCount; ++id) {
    const auto row = make_row(id, 500.0F);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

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

  for (size_t i = 0; i < target_params.size(); ++i) {
    const auto &param = *target_params[i];
    SCOPED_TRACE(static_cast<int>(param.index_type));
    const fs::path target_path = long_parent / ("i" + std::to_string(i));
    const std::string target_utf8 = ailego::FileHelper::PathToUtf8(target_path);

    // Build initial index at target_path so merge overwrites an existing file.
    {
      auto existing = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, existing);
      ASSERT_EQ(0, existing->open(target_utf8, {mmap, true}));
      for (uint32_t id = 0; id < kOldCount; ++id) {
        const auto row = make_row(id, 10.0F);
        ASSERT_EQ(0, existing->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, existing->train());
      ASSERT_EQ(0, existing->close());
    }

    // Merge overwrites target_path: sibling staging dir succeeds but its /data
    // file exceeds PATH_MAX -> cleans up sibling dir and falls back to TMPDIR.
    {
      auto target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(target_utf8, {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }

    // Reopen and verify updated vectors.
    {
      auto reopened = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(target_utf8, {mmap, false, true}));
      ASSERT_EQ(kNewCount, reopened->get_doc_count());
      for (uint32_t id : {0u, kNewCount / 2, kNewCount - 1}) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(id, &fetched)) << "doc_id=" << id;
        const auto row = make_row(id, 500.0F);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, reopened->close());
    }

    // Verify neither long_parent nor short_tmp has any staging leftover.
    for (const auto &entry : fs::directory_iterator(long_parent)) {
      const auto name = entry.path().filename().string();
      EXPECT_EQ(std::string::npos, name.find(".zvec-create-")) << name;
    }
    EXPECT_TRUE(fs::is_empty(short_tmp));
    ASSERT_TRUE(fs::remove(target_path));
  }
  ASSERT_EQ(0, source->close());
}
#endif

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

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core_interface::testing::builder_reset_skip() = 0;
      core_interface::testing::builder_reset_failures() = 0;
      core_interface::testing::post_publish_open_failures() = 0;
    }
  } reset_faults;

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
  };
  std::vector<TargetSpec> specs;
  specs.push_back({"ivf", "Begin IVFBuilder::dump",
                   IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build()});
#if DISKANN_SUPPORTED
  specs.push_back({"diskann", "Begin DiskAnnBuilder::dump",
                   DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build()});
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
      auto target = IndexFactory::CreateAndInitIndex(*spec.param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {storage_type, true}));

      // Allow the pre-merge reset_builder() (skip=1), then arm a fault that
      // fails if dump_and_open() initializes a fresh builder after publishing
      // and before reopening. Also inject a one-shot reopen failure.
      logs.clear();
      core_interface::testing::builder_reset_skip() = 1;
      core_interface::testing::builder_reset_failures() = 1;
      core_interface::testing::post_publish_open_failures() = 1;

      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());
      EXPECT_TRUE(fs::exists(target_path));
      EXPECT_TRUE(logs.contains(spec.dump_log));

      // On the old implementation, dump_and_open() called reset_builder() right
      // after PublishDumpedIndex() and before storage_->open(), consuming
      // builder_reset_failures (0) and never reaching post_publish_open_failures
      // (still 1) or kDumped.
      EXPECT_EQ(0, core_interface::testing::builder_reset_skip());
      EXPECT_EQ(1, core_interface::testing::builder_reset_failures());
      EXPECT_EQ(0, core_interface::testing::post_publish_open_failures());

      // Close the merge source so any re-dump attempt would fail with NoReady.
      ASSERT_EQ(0, source->close());

      // Retry train() with builder_reset_failures still armed: must only reopen
      // the already-published file without dumping or initializing a builder.
      logs.clear();
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      EXPECT_FALSE(logs.contains(spec.dump_log));
      EXPECT_EQ(1, core_interface::testing::builder_reset_failures());
      core_interface::testing::builder_reset_failures() = 0;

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

}  // namespace
}  // namespace zvec
