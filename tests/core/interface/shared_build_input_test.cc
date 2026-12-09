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
#include <cstdarg>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "interface/indexes/buffered_input.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/xattr.h>
#endif
#endif

namespace zvec {
namespace core_interface::testing {
int &buffered_ordinal_read_skip();
int &buffered_ordinal_read_failures();
}  // namespace core_interface::testing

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
    auto directory = fs::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directory(directory));
    directory_ = std::move(directory);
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
      EXPECT_NE(nullptr, streamer);
      auto ctx = streamer->create_context();
      EXPECT_NE(nullptr, ctx);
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
  ASSERT_NE(nullptr, unprepared);
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  unprepared.reset();

  ASSERT_EQ(0, input->prepare());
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
  EXPECT_TRUE(fs::is_empty(directory_));
}

TEST_F(SharedBuildInputTest,
       FailedMergeAndDumpRetryPreservesInputAndPendingBuild) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 32;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  class FailingOpenStorage final : public core::IndexStorage {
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

  class InspectableIVFIndex final : public IVFIndex {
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

  auto source =
      build_flat_source(directory_ / "retry_src.flat", kDim, kCount, 10.0F, bp);
  auto ivf_param = IVFIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();

  // 1. Failed merge (output path blocked by directory) keeps accepted direct
  //    input readable and publishes the pending built result once unblocked.
  {
    const fs::path dst = directory_ / "blocked_target.ivf";
    ASSERT_TRUE(fs::create_directory(dst));
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    const auto direct = make_row(kDim, 0u, 99.0F);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{direct.data()}}, 100u));
    ASSERT_EQ(1u, target->get_doc_count());

    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(1u, target->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(100u, &fetched));
    EXPECT_EQ(as_bytes(direct),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

    ASSERT_TRUE(fs::remove(dst));
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kCount, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    verify_reopened(*ivf_param, dst, bp, kDim, kCount, 10.0F);
  }

  // 2. If reopen fails after dump (kDumped), builder state is already released
  //    and subsequent train() only reopens the dumped file without rebuilding.
  {
    const fs::path dst = directory_ / "kdumped_target.ivf";
    auto target = std::make_shared<InspectableIVFIndex>();
    Index::Pointer idx = target;
    ASSERT_EQ(0, target->initialize(*ivf_param));
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    auto real_storage =
        target->replace_storage(std::make_shared<FailingOpenStorage>());
    ASSERT_NE(nullptr, real_storage);

    EXPECT_NE(0, idx->merge({source}, {}));
    EXPECT_FALSE(idx->is_trained());
    EXPECT_TRUE(target->build_state().expired());
    EXPECT_TRUE(fs::exists(dst));

    target->replace_storage(std::move(real_storage));
    ASSERT_EQ(0, idx->train());
    EXPECT_TRUE(idx->is_trained());
    ASSERT_EQ(kCount, idx->get_doc_count());
    ASSERT_EQ(0, idx->close());
    verify_reopened(*ivf_param, dst, bp, kDim, kCount, 10.0F);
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
  static constexpr uint32_t kNewCount = 512;  // 128 KiB raw payload.
  static constexpr size_t kTightBudget = 64UL << 10;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> targets;
  targets.emplace_back("ivf", ivf_param);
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

  auto merge_src = build_flat_source(directory_ / "overwrite_src.flat", kDim,
                                     kNewCount, 200.0F, mmap);

  // 1. BufferPool overwrite (both direct add and merge) enforces
  //    MemoryLimitPool and preserves existing target bytes & identity on OOM.
  for (const auto &[tag, param] : targets) {
    SCOPED_TRACE(tag);
    const fs::path case_dir = directory_ / (std::string("ow_budget_") + tag);
    ASSERT_TRUE(fs::create_directories(case_dir));
    const fs::path dst = case_dir / "index.bin";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst);

    {
      auto seed = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, seed);
      ASSERT_EQ(0, seed->open(dst_utf8, {mmap, true}));
      for (uint32_t i = 0; i < kOldCount; ++i) {
        const auto row = make_row(kDim, i, 10.0F);
        ASSERT_EQ(0, seed->add(VectorData{DenseVector{row.data()}}, i));
      }
      ASSERT_EQ(0, seed->train());
      ASSERT_EQ(0, seed->close());
    }
    const auto orig_id = ailego::File::IdentifyPath(dst_utf8);
    const std::string orig_bytes = read_file_bytes(dst);

    // Direct overwrite exceeds tight budget during add().
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, kTightBudget);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst_utf8, {bp, true}));
      int add_ret = 0;
      for (uint32_t i = 0; i < kNewCount; ++i) {
        const auto row = make_row(kDim, i, 100.0F);
        add_ret = target->add(VectorData{DenseVector{row.data()}}, i);
        if (add_ret != 0) break;
      }
      EXPECT_EQ(core::IndexError_NoMemory, add_ret);
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(dst_utf8));
    EXPECT_EQ(orig_bytes, read_file_bytes(dst));

    // Merge overwrite exceeds tight budget during materialization.
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, kTightBudget);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst_utf8, {bp, true}));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({merge_src}, {}));
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(dst_utf8));
    EXPECT_EQ(orig_bytes, read_file_bytes(dst));

#if !defined(_WIN32)
    // 2. With ample budget inside a read-only directory, overwriting an
    //    existing target succeeds in place while preserving inode, mode,
    //    hard link, and xattr.
    const fs::path alias = case_dir / "alias.bin";
    fs::create_hard_link(dst, alias);
    const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;
    fs::permissions(dst, mode_0600, fs::perm_options::replace);
#if defined(__APPLE__) || defined(__linux__)
    static constexpr const char *kXattrName = "user.zvec.test_tag";
    const std::string xattr_val = "preserved-xattr";
#if defined(__APPLE__)
    const bool xattr_ok =
        ::setxattr(dst_utf8.c_str(), kXattrName, xattr_val.data(),
                   xattr_val.size(), 0, 0) == 0;
#else
    const bool xattr_ok =
        ::setxattr(dst_utf8.c_str(), kXattrName, xattr_val.data(),
                   xattr_val.size(), 0) == 0;
#endif
#endif
    ASSERT_EQ(0, ::chmod(case_dir.c_str(), 0555));
    auto restore_dir = ailego::ScopeGuard::Make(
        [&] { (void)::chmod(case_dir.c_str(), 0755); });
#endif

    {
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(dst_utf8, {bp, true}));
      ASSERT_EQ(0, target->merge({merge_src}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(dst_utf8));
#if !defined(_WIN32)
    EXPECT_EQ(orig_id, ailego::File::IdentifyPath(
                           ailego::FileHelper::PathToUtf8(alias)));
    EXPECT_EQ(mode_0600, fs::status(dst).permissions() & fs::perms::mask);
#if defined(__APPLE__) || defined(__linux__)
    if (xattr_ok) {
      char buf[64]{};
#if defined(__APPLE__)
      const ssize_t n =
          ::getxattr(dst_utf8.c_str(), kXattrName, buf, sizeof(buf), 0, 0);
#else
      const ssize_t n =
          ::getxattr(dst_utf8.c_str(), kXattrName, buf, sizeof(buf));
#endif
      EXPECT_EQ(static_cast<ssize_t>(xattr_val.size()), n);
      if (n > 0) {
        EXPECT_EQ(xattr_val, std::string(buf, static_cast<size_t>(n)));
      }
    }
#endif
#endif
    verify_reopened(*param, dst, mmap, kDim, kNewCount, 200.0F);
  }
  ASSERT_EQ(0, merge_src->close());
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
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  ASSERT_TRUE(fs::remove(dst));

  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kRemaining);
    ASSERT_EQ(0, target->train());
  }
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  verify_reopened(*da_param, dst, StorageOptions::StorageType::kMMAP, kDim,
                  kCount, 1.0F);
}
#endif

TEST_F(SharedBuildInputTest,
       DeferredMergeDumpRejectsClosedReopenedOrMutatedSource) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 48;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;

  std::vector<BaseIndexParam::Pointer> targets{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDim)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  targets.push_back(DiskAnnIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_max_degree(8)
                        .with_list_size(16)
                        .with_pq_chunk_num(4)
                        .build());
#endif

  enum class Mutation { kClose, kReopen, kAppend };
  for (size_t t = 0; t < targets.size(); ++t) {
    for (Mutation m :
         {Mutation::kClose, Mutation::kReopen, Mutation::kAppend}) {
      SCOPED_TRACE(::testing::Message()
                   << "target=" << t << " mutation=" << static_cast<int>(m));
      const fs::path src_path =
          directory_ / ("sess_src_" + std::to_string(t) + "_" +
                        std::to_string(static_cast<int>(m)) + ".flat");
      const fs::path dst_path =
          directory_ / ("sess_dst_" + std::to_string(t) + "_" +
                        std::to_string(static_cast<int>(m)) + ".idx");
      auto source = build_flat_source(src_path, kDim, kCount, 1.0F, mmap,
                                      /*sparse_keys=*/false,
                                      /*keep_open_writable=*/true);
      ASSERT_TRUE(fs::create_directory(dst_path));
      auto target = IndexFactory::CreateAndInitIndex(*targets[t]);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst_path),
                                {bp, true}));
      EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
      ASSERT_TRUE(fs::remove(dst_path));

      int expected_err = core::IndexError_NoReady;
      if (m == Mutation::kClose) {
        ASSERT_EQ(0, source->close());
      } else if (m == Mutation::kReopen) {
        ASSERT_EQ(0, source->close());
        ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                                  {mmap, false, true}));
      } else {
        const auto extra = make_row(kDim, kCount, 1.0F);
        ASSERT_EQ(0,
                  source->add(VectorData{DenseVector{extra.data()}}, kCount));
        ASSERT_EQ(0, source->flush());
        expected_err = core::IndexError_Mismatch;
      }

      EXPECT_EQ(expected_err, target->train());
      EXPECT_FALSE(target->is_trained());
      ASSERT_EQ(0, target->close());
      if (m != Mutation::kClose) {
        ASSERT_EQ(0, source->close());
      }
    }
  }
}

TEST_F(SharedBuildInputTest,
       NewTargetDumpFailureDoesNotUnlinkConcurrentlySwappedFile) {
  using namespace core_interface;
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
      if ((std::strstr(format, "Begin IVFBuilder::dump") != nullptr ||
           std::strstr(format, "Begin DiskAnnBuilder::dump") != nullptr) &&
          armed_.exchange(false, std::memory_order_acq_rel)) {
        const fs::path replacement =
            target_path_.parent_path() / "concurrent_replacement.tmp";
        {
          std::ofstream out(replacement, std::ios::binary | std::ios::trunc);
          out.write(payload_.data(),
                    static_cast<std::streamsize>(payload_.size()));
        }
        std::error_code ec;
        fs::rename(replacement, target_path_, ec);
        if (!ec) {
          swapped_id_ = ailego::File::IdentifyPath(
              ailego::FileHelper::PathToUtf8(target_path_));
          swapped_.store(true, std::memory_order_release);
        }
      }
    }

    void arm(fs::path path, std::string payload) {
      target_path_ = std::move(path);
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
  int prev_level = ailego::Logger::LEVEL_DEBUG;
  while (prev_level < ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(prev_level)) {
    ++prev_level;
  }
  auto prev_logger = ailego::LoggerBroker::Register(hook);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  auto restore_logger = ailego::ScopeGuard::Make([&] {
    ailego::LoggerBroker::SetLevel(prev_level);
    ailego::LoggerBroker::Register(std::move(prev_logger));
  });

  for (const auto &[tag, param] : targets) {
    SCOPED_TRACE(tag);
    const fs::path case_dir = directory_ / (std::string("swap_") + tag);
    ASSERT_TRUE(fs::create_directories(case_dir));
    const fs::path dst = case_dir / "index.bin";
    const std::string dst_utf8 = ailego::FileHelper::PathToUtf8(dst);

    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(dst_utf8, {bp, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto row = make_row(kDim, i, 100.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, i));
    }

    const std::string payload = "swapped-during-dump-rollback";
    hook->arm(dst, payload);
    core_interface::testing::buffered_ordinal_read_skip() = 0;
    core_interface::testing::buffered_ordinal_read_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_FALSE(target->is_trained());
    ASSERT_TRUE(hook->swapped());
    ASSERT_TRUE(fs::exists(dst));
    EXPECT_EQ(hook->swapped_id(), ailego::File::IdentifyPath(dst_utf8));
    EXPECT_EQ(payload, read_file_bytes(dst));
    ASSERT_TRUE(fs::remove(dst));

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    verify_reopened(*param, dst, mmap, kDim, kCount, 100.0F);
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapBuildAndNonConsecutiveMergeSucceedUnderLowPoolBudget) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 8;
  static constexpr size_t kLowPoolRemaining = 6UL << 10;  // 6 KiB in 64 MiB.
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
  {
    const fs::path dst = directory_ / "low_pool_mmap_direct.ivf";
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, kLowPoolRemaining);
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(dst), {mmap, true}));
      for (uint32_t id = 0; id < kDirectCount; ++id) {
        const auto row = make_row(kDim, id, 10.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }
    ASSERT_TRUE(fs::exists(dst));
    verify_reopened(*ivf_param, dst, mmap, kDim, kDirectCount, 10.0F);
  }

  // 2. Plain MMAP IVF merge (4096 non-consecutive keys) succeeds with 6 KiB.
  auto source = build_flat_source(directory_ / "low_pool_nonconsec.flat", kDim,
                                  kMergeCount, 200.0F, mmap,
                                  /*sparse_keys=*/true);
  {
    const fs::path dst = directory_ / "low_pool_mmap_merge.ivf";
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, kLowPoolRemaining);
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(dst), {mmap, true}));
      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());
    }
    ASSERT_TRUE(fs::exists(dst));
    verify_reopened(*ivf_param, dst, mmap, kDim, kMergeCount, 200.0F);
  }

  // 3. Contrast: BufferPool IVF merge still rejects over-budget ordinal key
  //    table (16 KiB > 6 KiB) and borrowed pointer/key tables (64 KiB > 6 KiB).
  {
    const fs::path bp_ordinal_dst = directory_ / "low_pool_bp_ordinal.ivf";
    const fs::path bp_borrow_dst = directory_ / "low_pool_bp_borrow.ivf";
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);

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
