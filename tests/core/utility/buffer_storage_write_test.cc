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

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_mapping.h>
#include <zvec/core/framework/index_unpacker.h>
#include "utility/reusable_read_scratch.h"
#include "utility/staged_write_segment.h"
#include "utility/temporary_buffer_storage.h"
#include "utility/utility_params.h"
#include "../../ailego/buffer/pool_payload_budget.h"

using namespace zvec;
using namespace zvec::core;

class BufferStorageWriteTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    // Initialize the memory limit pool with 64MB - enough for all tests.
    ailego::PoolPayloadBudget::get_instance().init(64 * 1024UL * 1024UL);
  }

  void SetUp() override {
    file_path_ = "buffer_storage_write_test_dir/test_" +
                 std::to_string(reinterpret_cast<uintptr_t>(this));
    ailego::File::Delete(file_path_);
    ailego::File::MakePath("buffer_storage_write_test_dir");
  }

  void TearDown() override {
    ailego::File::Delete(file_path_);
  }

  // Open BufferStorage in writable mode, creating it when missing.
  IndexStorage::Pointer open_writable() {
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    if (!storage) return nullptr;
    ailego::Params params;
    storage->init(params);
    if (storage->open(file_path_, IndexStorage::OpenOptions{true, false}) !=
        0) {
      return nullptr;
    }
    return storage;
  }

  // Open BufferStorage in read-only mode
  IndexStorage::Pointer open_read_only() {
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    if (!storage) return nullptr;
    ailego::Params params;
    storage->init(params);
    if (storage->open(file_path_, IndexStorage::OpenOptions{false, true}) !=
        0) {
      return nullptr;
    }
    return storage;
  }

  void check_shared_cache_reserve(size_t capacity);
  void check_resident_batch_budget(bool mixed);

  std::string file_path_;
};

TEST_F(BufferStorageWriteTest, TrainingScratchPreservesDataAcrossPageBoundary) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_rss = pool.process_rss_limit();
  ASSERT_TRUE(pool.configure_process_rss_limit(1ULL << 40));
  AILEGO_DEFER(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(previous_rss)); });
  const size_t before_meta = pool.metadata_used();
  const size_t before_ext = pool.external_used();
  const size_t bytes = 2 * ailego::kVectorPageSize + 17;
  const size_t io_staging =
      ailego::VecBufferPool::kWritebackBatchPages * ailego::kVectorPageSize;
  ASSERT_GE(pool.available(), io_staging + 4 * ailego::kVectorPageSize);
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", bytes, &scratch));
  const size_t pages = (bytes + 4096U - 1) / ailego::kVectorPageSize + 1;
  const size_t mandatory_meta =
      ailego::VecBufferPool::metadata_bytes_for_page_count(pages, true, true);
  // Temporary discard-on-close storage must not lock optional Linux io_uring
  // writeback staging or spawn a background writeback thread (which would
  // charge and retain WorkerMemoryLease under a configured process RSS limit).
  EXPECT_LT(pool.metadata_used() - before_meta, mandatory_meta + io_staging);
  const auto stats = scratch->storage()->vec_buffer_pool()->stats();
  EXPECT_EQ(0u, stats.writeback_staging_bytes);
  EXPECT_EQ(0u, stats.writeback_io_staging_bytes);
  EXPECT_LT(pool.external_used() - before_ext, 256UL << 10);
  std::array<char, 32> row{}, actual{};
  std::iota(row.begin(), row.end(), 1);
  ASSERT_EQ(0, scratch->write(bytes - row.size(), row.data(), row.size()));
  ASSERT_EQ(0, scratch->flush());
  EXPECT_EQ(IndexError_InvalidArgument,
            scratch->write(bytes - 1, row.data(), row.size()));
  EXPECT_EQ(IndexError_InvalidArgument, scratch->read(bytes, actual.data(), 1));
  ASSERT_EQ(0, scratch->read(bytes - row.size(), actual.data(), actual.size()));
  EXPECT_EQ(row, actual);
  scratch.reset();
  EXPECT_EQ(before_ext, pool.external_used());
}

TEST_F(BufferStorageWriteTest, SealRetiresWriterBeforeReadOnlyAdmission) {
  const size_t page = ailego::kVectorPageSize;
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 3 * page, &scratch));
  const std::string payload(page + 17, 'a');
  ASSERT_EQ(0, scratch->write(page - 8, payload.data(), payload.size()));
  auto writer = scratch->storage()->vec_buffer_pool();
  const auto backend = writer->io_backend_type();
  const auto identity = std::weak_ptr<ailego::VecBufferPool>(writer);
  ASSERT_NE(0, scratch->seal());
  writer.reset();
  auto segment = scratch->storage()->get("workspace");
  IndexStorage::MemoryBlock pin;
  ASSERT_EQ(1u, segment->read_immutable(0, pin, 1));
  ASSERT_NE(0, scratch->seal());
  pin.reset();
  segment.reset();

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t held = pool.available();
  ASSERT_TRUE(pool.try_charge_external(held));
  AILEGO_DEFER([&] { pool.release_external(held); });
  ASSERT_EQ(0, scratch->seal());
  ASSERT_TRUE(identity.expired());
  auto reader = scratch->storage()->vec_buffer_pool();
  ASSERT_TRUE(reader);
  EXPECT_FALSE(reader->writable());
  EXPECT_TRUE(reader->cache_enabled());
  EXPECT_EQ(backend, reader->io_backend_type());
  EXPECT_EQ(0u, reader->stats().page_lock_metadata_bytes);
#if !defined(_WIN32)
  const int flags = ::fcntl(reader->file_descriptor(), F_GETFD);
  ASSERT_NE(-1, flags);
  EXPECT_TRUE(flags & FD_CLOEXEC);
  struct stat info {};
  ASSERT_EQ(0, ::fstat(reader->file_descriptor(), &info));
  EXPECT_EQ(0u, info.st_nlink);
#endif
  EXPECT_NE(0, scratch->seal());
  EXPECT_NE(0, scratch->write(0, "b", 1));
  std::string actual(payload.size(), '\0');
  ASSERT_EQ(0, scratch->read(page - 8, actual.data(), actual.size()));
  EXPECT_EQ(payload, actual);
}

TEST_F(BufferStorageWriteTest, SealFlushesDirtyPagesWithCleanDirectory) {
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 32, &scratch));
  ASSERT_EQ(0, scratch->write(0, "a", 1));
  ASSERT_EQ(0, scratch->flush());
  const auto &storage = scratch->storage();
  ASSERT_FALSE(storage->is_dirty());
  {
    // White-box fault injection only. Direct pool writes are unsupported.
    // Dirty a data page without notifying the storage directory.
    auto segment = storage->get("workspace");
    ASSERT_TRUE(segment);
    ailego::VecBufferPoolHandle handle(storage->vec_buffer_pool());
    ASSERT_EQ(0, handle.write_range(segment->data_offset(), 1, "b"));
  }
  ASSERT_FALSE(storage->is_dirty());
  ASSERT_EQ(0, scratch->seal());
  char actual = 0;
  ASSERT_EQ(0, scratch->read(0, &actual, 1));
  EXPECT_EQ('b', actual);
#if defined(_WIN32)
  const auto path = ailego::FileHelper::PathFromUtf8(storage->file_path());
  ASSERT_TRUE(std::filesystem::exists(path));
  scratch.reset();
  EXPECT_FALSE(std::filesystem::exists(path));
  EXPECT_TRUE(std::filesystem::is_directory(path.parent_path()));
#endif
}

TEST_F(BufferStorageWriteTest, SealedReadOutlivesTemporaryStorage) {
  namespace fs = std::filesystem;
  const fs::path root(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  AILEGO_DEFER([&] {
    std::error_code error;
    fs::remove_all(root, error);
  });
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_ + "/scratch", "zvec-test", 32, &scratch));
  ASSERT_EQ(0, scratch->write(0, "abc", 3));
  ASSERT_EQ(0, scratch->seal());
#if defined(_WIN32)
  const auto path =
      ailego::FileHelper::PathFromUtf8(scratch->storage()->file_path());
  ASSERT_TRUE(fs::equivalent(root, path.parent_path()));
  ASSERT_TRUE(fs::is_regular_file(path));
#endif
  std::weak_ptr<ailego::VecBufferPool> reader =
      scratch->storage()->vec_buffer_pool();
  IndexStorage::MemoryBlock block;
  auto segment = scratch->storage()->get("workspace");
  ASSERT_TRUE(segment);
  ASSERT_EQ(3u, segment->read(0, block, 3));
  ASSERT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);
  segment.reset();
  scratch.reset();
  EXPECT_FALSE(reader.expired());
  EXPECT_EQ(0, std::memcmp("abc", block.data(), 3));
  block.reset();
  EXPECT_TRUE(reader.expired());
  EXPECT_TRUE(fs::is_empty(root));
}

TEST_F(BufferStorageWriteTest, SealReparsesMultipleSegments) {
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(file_path_, &scratch));
  const auto &storage = scratch->storage();
  ASSERT_EQ(0, storage->append("data", 32));
  ASSERT_EQ(0, storage->append("keys", 8));
  ASSERT_EQ(3u, storage->get("keys")->write(1, "key", 3));
  ASSERT_EQ(0, scratch->seal());
  EXPECT_TRUE(storage->has("data"));
  auto keys = storage->get("keys");
  ASSERT_TRUE(keys);
  char actual[3];
  ASSERT_EQ(3u, keys->fetch(1, actual, 3));
  EXPECT_EQ("key", std::string(actual, 3));
  EXPECT_NE(0, storage->append("other", 8));
}

TEST_F(BufferStorageWriteTest, SealRejectsSegmentMutationsAndReopen) {
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 32, &scratch));
  const auto &storage = scratch->storage();
  ASSERT_EQ(0, scratch->write(0, "abc", 3));
  storage->get("workspace")->update_data_crc(17);
  ASSERT_EQ(0, scratch->seal());
  auto segment = storage->get("workspace");
  ASSERT_TRUE(segment);
  const size_t padding = segment->padding_size();
  EXPECT_EQ(IndexError_NoReady, scratch->write(0, "x", 1));
  EXPECT_EQ(IndexError_NoReady, scratch->write(0, nullptr, 0));
  EXPECT_EQ(0u, segment->write(0, "x", 1));
  EXPECT_EQ(IndexError_NoReady, segment->write_error());
  char value = 'x';
  const IndexStorage::SegmentData fragment{0, 1, &value};
  EXPECT_FALSE(segment->write_batch(&fragment, 1));
  bool called = false;
  EXPECT_FALSE(WriteSegmentBatchStaged(segment.get(), &fragment, 1,
                                       [&] { called = true; }));
  EXPECT_FALSE(called);
  std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared;
  EXPECT_NE(0, segment->prepare_write_batch(&fragment, 1, &prepared));
  EXPECT_FALSE(prepared);
  segment->resize(0);
  EXPECT_EQ(3u, segment->data_size());
  segment->resize(segment->capacity());
  segment->update_data_crc(42);
  EXPECT_EQ(3u, segment->data_size());
  EXPECT_EQ(padding, segment->padding_size());
  EXPECT_EQ(17u, segment->data_crc());
  EXPECT_FALSE(storage->is_dirty());

  EXPECT_EQ(IndexError_NoReady, storage->open(file_path_, true));
  EXPECT_FALSE(ailego::File::IsExist(file_path_));
  EXPECT_EQ(IndexError_NoReady,
            storage->open(file_path_, IndexStorage::OpenOptions{false, true}));
  char actual[3];
  ASSERT_EQ(0, scratch->read(0, actual, sizeof(actual)));
  EXPECT_EQ("abc", std::string(actual, sizeof(actual)));
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(IndexError_NoReady, storage->open(file_path_, true));
}

TEST_F(BufferStorageWriteTest, SealCanRetryAfterPreparedWriteReleased) {
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 32, &scratch));
  auto segment = scratch->storage()->get("workspace");
  ASSERT_TRUE(segment);
  char value = 'a';
  const IndexStorage::SegmentData fragment{0, 1, &value};
  std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared;
  ASSERT_EQ(0, segment->prepare_write_batch(&fragment, 1, &prepared));
  ASSERT_TRUE(prepared);
  segment.reset();
  ASSERT_EQ(IndexError_Runtime, scratch->seal());
  prepared->commit();
  prepared.reset();
  ASSERT_EQ(0, scratch->write(1, "b", 1));
  ASSERT_EQ(0, scratch->seal());
  char actual[2];
  ASSERT_EQ(0, scratch->read(0, actual, sizeof(actual)));
  EXPECT_EQ("ab", std::string(actual, sizeof(actual)));
}

TEST_F(BufferStorageWriteTest, SealClosesStorageWhenReparseFails) {
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 32, &scratch));
  ASSERT_EQ(0, scratch->flush());
  {
    ailego::VecBufferPoolHandle handle(scratch->storage()->vec_buffer_pool());
    std::array<char, 64> invalid{};
    ASSERT_EQ(0, handle.write_meta(0, invalid.size(), invalid.data()));
  }
  ASSERT_NE(0, scratch->seal());
  EXPECT_FALSE(scratch->storage()->vec_buffer_pool());
  EXPECT_NE(0, scratch->seal());
  EXPECT_NE(0, scratch->write(0, "x", 1));
  EXPECT_EQ(IndexError_NoReady, scratch->storage()->open(file_path_, true));
}

TEST_F(BufferStorageWriteTest, TemporaryMappingRejectsReplacementBeforeWrite) {
  namespace fs = std::filesystem;
  const auto root = ailego::FileHelper::PathFromUtf8(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  AILEGO_DEFER([&] {
    std::error_code error;
    fs::remove_all(root, error);
  });
  ailego::File owner, replacement;
  ailego::File::TemporaryPath scratch;
  std::error_code error;
  ASSERT_TRUE(owner.create_temporary(root, scratch, error));
  const auto path = root / ailego::FileHelper::PathFromUtf8(scratch.path);
  auto saved = path;
  saved += ".original";
  fs::rename(path, saved);
  const auto name = ailego::FileHelper::PathToUtf8(path);
  ASSERT_TRUE(replacement.create_exclusive(name.c_str()));
  IndexMapping mapping;
  EXPECT_EQ(IndexError_OpenFile,
            mapping.init_temporary(scratch.path, 4096, scratch.identity,
                                   scratch.parent_fd));
  EXPECT_EQ(0u, replacement.size());
  owner.detach_temporary(scratch, true);
  EXPECT_TRUE(replacement.identity() == ailego::File::IdentifyPath(name));
#if defined(_WIN32)
  EXPECT_FALSE(fs::exists(saved));
#endif
}

#if defined(_WIN32)
#if GTEST_HAS_DEATH_TEST
TEST_F(BufferStorageWriteTest, TemporaryFileRemovedOnProcessExit) {
  namespace fs = std::filesystem;
  // A re-executed child has a different fixture address. Use a common parent.
  const std::string root = "buffer_storage_write_test_dir/exit_without_close";
  ASSERT_EXIT(
      {
        if (!fs::create_directory(root)) std::_Exit(1);
        TemporaryBufferStorage::Pointer scratch;
        if (TemporaryBufferStorage::CreateEmpty(root + "/scratch", &scratch))
          std::_Exit(2);
        std::_Exit(0);  // Skip the storage and pool destructors.
      },
      testing::ExitedWithCode(0), "");
  EXPECT_TRUE(fs::is_empty(root));
  EXPECT_TRUE(fs::remove(root));
}
#endif

TEST_F(BufferStorageWriteTest, SealRejectsAndPreservesReplacementFile) {
  namespace fs = std::filesystem;
  const fs::path root(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  AILEGO_DEFER([&] {
    std::error_code error;
    fs::remove_all(root, error);
  });
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(file_path_ + "/scratch",
                                                   &scratch));
  const auto path = scratch->storage()->file_path();
  const auto original = ailego::File::IdentifyPath(path);
  ASSERT_TRUE(original.valid);
  auto &hook = TemporaryBufferStorage::before_reopen_hook();
  AILEGO_DEFER([&] { hook = nullptr; });
  // Keep the original alive and put a valid, byte-identical copy in its place.
  hook = [](const std::string &name) {
    const auto data = ailego::FileHelper::PathFromUtf8(name);
    const auto saved = data.parent_path() / "original";
    fs::rename(data, saved);
    // The source requires delete sharing even when copying its contents.
    ailego::File source, copy;
    ASSERT_TRUE(source.open(ailego::FileHelper::PathToUtf8(saved), true));
    std::vector<char> bytes(source.size());
    ASSERT_FALSE(bytes.empty());
    ASSERT_EQ(bytes.size(), source.read(bytes.data(), bytes.size()));
    ASSERT_TRUE(copy.create_exclusive(name.c_str()));
    ASSERT_EQ(bytes.size(), copy.write(bytes.data(), bytes.size()));
  };
  EXPECT_EQ(IndexError_OpenFile, scratch->seal());
  EXPECT_FALSE(scratch->storage()->vec_buffer_pool());
  const auto replacement = ailego::File::IdentifyPath(path);
  ASSERT_TRUE(replacement.valid);
  ASSERT_FALSE(original == replacement);
  scratch.reset();
  EXPECT_TRUE(replacement == ailego::File::IdentifyPath(path));
  EXPECT_FALSE(fs::exists(root / "original"));
}
#else
#if GTEST_HAS_DEATH_TEST && !defined(__ANDROID__)
TEST_F(BufferStorageWriteTest, TemporaryDirectoryCleanupOnEmfile) {
  const auto run = [this] {
    namespace fs = std::filesystem;
    struct rlimit original {};
    ASSERT_EQ(0, ::getrlimit(RLIMIT_NOFILE, &original));
    ASSERT_TRUE(fs::create_directory(file_path_));
    AILEGO_DEFER([&] {
      ::setrlimit(RLIMIT_NOFILE, &original);
      std::error_code error;
      fs::remove_all(file_path_, error);
    });
    // dup returns the lowest free descriptor. Leave just that slot for the
    // parent so mkdirat succeeds but opening the new directory hits EMFILE.
    const int slot = ::dup(STDERR_FILENO);
    ASSERT_GE(slot, 0);
    auto limit = original;
    limit.rlim_cur = static_cast<rlim_t>(slot) + 1;
    ASSERT_EQ(0, ::setrlimit(RLIMIT_NOFILE, &limit));
    ASSERT_EQ(0, ::close(slot));
    for (int i = 0; i < 3; ++i) {
      TemporaryBufferStorage::Pointer scratch;
      ASSERT_EQ(IndexError_CreateFile, TemporaryBufferStorage::CreateEmpty(
                                           file_path_ + "/scratch", &scratch));
    }
    EXPECT_TRUE(fs::is_empty(file_path_));
  };
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        run();
        std::_Exit(HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0), "");
}
#endif

TEST_F(BufferStorageWriteTest, TemporaryUnlinkPreservesReplacement) {
  namespace fs = std::filesystem;
  const fs::path root(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  auto &hook = TemporaryBufferStorage::before_early_unlink_hook();
  AILEGO_DEFER([&] {
    hook = nullptr;
    std::error_code error;
    fs::remove_all(root, error);
  });
  hook = [](int parent, const std::string &dir, const std::string &path) {
    ASSERT_EQ(0, ::renameat(parent, path.c_str(), parent,
                            (dir + "/original").c_str()));
    ailego::File replacement;
    ASSERT_TRUE(replacement.create_exclusive_at(parent, path.c_str()));
  };
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(file_path_ + "/scratch",
                                                   &scratch));
  const auto data = root / scratch->storage()->file_path();
  ASSERT_TRUE(fs::exists(data));
  ASSERT_FALSE(fs::equivalent(data, data.parent_path() / "original"));
  ASSERT_EQ(0, scratch->seal());
  scratch.reset();
  EXPECT_TRUE(fs::exists(data));
}

TEST_F(BufferStorageWriteTest, TemporaryUnlinkRechecksIdentityOnRetry) {
  if (::geteuid() == 0) GTEST_SKIP() << "root bypasses directory permissions";
  namespace fs = std::filesystem;
  const fs::path root(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  auto &hook = TemporaryBufferStorage::before_early_unlink_hook();
  AILEGO_DEFER([&] {
    hook = nullptr;
    std::error_code error;
    fs::remove_all(root, error);
  });
  hook = [](int parent, const std::string &dir, const std::string &) {
    ASSERT_EQ(0, ::fchmodat(parent, dir.c_str(), 0500, 0));
  };
  for (bool replace : {false, true}) {
    SCOPED_TRACE(replace);
    TemporaryBufferStorage::Pointer scratch;
    ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(file_path_ + "/scratch",
                                                     &scratch));
    const auto data = root / scratch->storage()->file_path();
    const auto dir = data.parent_path();
    ASSERT_EQ(0, ::chmod(dir.c_str(), 0700));
    ASSERT_TRUE(fs::exists(data));
    if (replace) {
      fs::rename(data, dir / "original");
      // Following this link would report the original inode.
      fs::create_symlink("original", data);
    }
    scratch.reset();
    EXPECT_EQ(replace, fs::exists(dir));
    if (replace) EXPECT_TRUE(fs::is_symlink(data));
  }
}
#endif

TEST_F(BufferStorageWriteTest, TemporaryOpenFailureRemovesOnlyOwnedFiles) {
  namespace fs = std::filesystem;
  const fs::path root(file_path_);
  ASSERT_TRUE(fs::create_directory(root));
  AILEGO_DEFER([&] {
    std::error_code error;
    fs::remove_all(root, error);
  });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  // Fail first during mapping initialization, then during pool admission.
  const size_t metadata =
      ailego::VecBufferPool::metadata_bytes_for_page_count(1, true, true);
  for (size_t room : {size_t{0}, metadata / 2}) {
    SCOPED_TRACE(room);
    ASSERT_GT(pool.available(), room);
    const size_t held = pool.available() - room;
    ASSERT_TRUE(pool.try_charge_external(held));
    AILEGO_DEFER([&] { pool.release_external(held); });
    TemporaryBufferStorage::Pointer scratch;
    EXPECT_EQ(IndexError_NoMemory, TemporaryBufferStorage::CreateEmpty(
                                       file_path_ + "/scratch", &scratch));
    EXPECT_FALSE(scratch);
    EXPECT_TRUE(fs::is_empty(root));
  }
}

TEST_F(BufferStorageWriteTest, TemporaryAdmissionExcludesWritebackStaging) {
  using Pool = ailego::VecBufferPool;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t page = ailego::kVectorPageSize;
  const size_t temporary = Pool::metadata_bytes_for_page_count(1, true, true);
  const size_t persistent = Pool::metadata_bytes_for_page_count(1, true);
  ASSERT_EQ(temporary + Pool::kWritebackBatchPages * page, persistent);
  const size_t budget = TemporaryBufferStorage::EstimatedOverheadBytes(page);
  ASSERT_LT(budget, persistent);
  ASSERT_GT(pool.available(), budget);
  const size_t held = pool.available() - budget;
  ASSERT_TRUE(pool.try_charge_external(held));
  AILEGO_DEFER([&] { pool.release_external(held); });
  EXPECT_EQ(nullptr, open_writable());
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", page, &scratch));
  ASSERT_EQ(0, scratch->write(0, "x", 1));
  EXPECT_EQ(0, scratch->flush());
}

TEST_F(BufferStorageWriteTest, TemporaryFlushCoalescesRunsAndShortTail) {
  const size_t page = ailego::kVectorPageSize;
  const size_t count = ailego::VecBufferPool::kWritebackBatchPages + 5;
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", (count + 1) * page, &scratch));
  auto segment = scratch->storage()->get("workspace");
  ASSERT_TRUE(segment);
  const size_t start = (page - segment->data_offset() % page) % page;
  auto cache = scratch->storage()->vec_buffer_pool();
  const auto before = cache->stats();
  for (size_t i = 0; i < count; ++i) {
    if (i == 3) continue;
    ASSERT_EQ(0, scratch->write(start + i * page, "x", 1));
  }
  ASSERT_EQ(0, scratch->flush());
  const auto after = cache->stats();
  EXPECT_EQ(count - 1, after.writeback_pages - before.writeback_pages);
  EXPECT_EQ(3u, after.writeback_batches - before.writeback_batches);
}

TEST_F(BufferStorageWriteTest, TemporaryFlushWithNoStagingHeadroom) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t page = ailego::kVectorPageSize;
  TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   file_path_, "zvec-test", 3 * page, &scratch));
  auto segment = scratch->storage()->get("workspace");
  ASSERT_TRUE(segment);
  const size_t start = (page - segment->data_offset() % page) % page;
  auto cache = scratch->storage()->vec_buffer_pool();
  // Keep both dirty pages resident while denying optional staging.
  std::array<IndexStorage::MemoryBlock, 2> pins;
  for (size_t i = 0; i < pins.size(); ++i) {
    ASSERT_EQ(0, scratch->write(start + i * page, "y", 1));
    ASSERT_EQ(1u, segment->read_immutable(start + i * page, pins[i], 1));
  }
  const size_t held = pool.available();
  ASSERT_TRUE(pool.try_charge_external(held));
  AILEGO_DEFER([&] { pool.release_external(held); });
  const auto before = cache->stats();
  ASSERT_EQ(0, scratch->flush());
  EXPECT_EQ(2u, cache->stats().writeback_batches - before.writeback_batches);
}

#if !defined(_WIN32)
TEST_F(BufferStorageWriteTest,
       TemporaryBufferStorageFallsBackWhenTmpDirReadOnly) {
  if (::geteuid() == 0) GTEST_SKIP() << "root bypasses directory permissions";
  const auto ro_dir = std::filesystem::u8path(file_path_ + "-ro-tmp");
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::create_directory(ro_dir));
  const char *prev_tmp = std::getenv("TMPDIR");
  const std::string saved_tmp = prev_tmp ? prev_tmp : "";
  const bool had_tmp = prev_tmp != nullptr;
  AILEGO_DEFER([&] {
    if (had_tmp) {
      ::setenv("TMPDIR", saved_tmp.c_str(), 1);
    } else {
      ::unsetenv("TMPDIR");
    }
    ::chmod(ro_dir.c_str(), 0755);
    std::filesystem::remove(ro_dir, ec);
  });
  ASSERT_EQ(0, ::chmod(ro_dir.c_str(), 0555));
  ASSERT_EQ(0, ::setenv("TMPDIR", ro_dir.c_str(), 1));

  TemporaryBufferStorage::Pointer denied;
  EXPECT_EQ(IndexError_OpenFile,
            TemporaryBufferStorage::CreateEmptyWithDefault(
                "", "zvec-build-test", &denied, /*allow_current_dir=*/false));
  const std::array<char, 32> payload{'0', '1', '2', '3', '4', '5', '6', '7',
                                     '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
                                     'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n',
                                     'o', 'p', 'q', 'r', 's', 't', 'u', 'v'};
  TemporaryBufferStorage::Pointer storage;
  ASSERT_EQ(0, TemporaryBufferStorage::CreateWithDefault(
                   "", "zvec-build-test", payload.size(), &storage));
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->write(0, payload.data(), payload.size()));
  std::array<char, 32> actual{};
  ASSERT_EQ(0, storage->read(0, actual.data(), actual.size()));
  EXPECT_EQ(payload, actual);
}
#endif

TEST_F(BufferStorageWriteTest, WritableReopenWithoutCreationPersistsChanges) {
  {
    auto storage = open_writable();
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->append("payload", 4096));
    auto segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
    const std::string original = "original";
    ASSERT_EQ(original.size(),
              segment->write(0, original.data(), original.size()));
    ASSERT_EQ(0, storage->close());
  }

  const std::string expected = "updated after writable reopen";
  {
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(ailego::Params{}));
    ASSERT_EQ(
        0, storage->open(file_path_, IndexStorage::OpenOptions{false, false}));
    ASSERT_TRUE(storage->vec_buffer_pool()->writable());
    auto segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
    ASSERT_EQ(expected.size(),
              segment->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, storage->append("appended", 4096));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_NE(nullptr, storage);
  EXPECT_FALSE(storage->vec_buffer_pool()->writable());
  EXPECT_TRUE(storage->has("appended"));
  auto segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  std::string actual(expected.size(), '\0');
  ASSERT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(expected, actual);
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest,
       WritableOpenWithoutCreationRequiresExistingFile) {
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  EXPECT_EQ(IndexError_OpenFile,
            storage->open(file_path_, IndexStorage::OpenOptions{false, false}));
  EXPECT_FALSE(ailego::File::IsExist(file_path_));
  EXPECT_EQ(nullptr, storage->vec_buffer_pool());

  ASSERT_EQ(0,
            storage->open(file_path_, IndexStorage::OpenOptions{true, false}));
  EXPECT_TRUE(storage->vec_buffer_pool()->writable());
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ReadOnlyOpenCannotCreateFile) {
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  EXPECT_EQ(IndexError_InvalidArgument,
            storage->open(file_path_, IndexStorage::OpenOptions{true, true}));
  EXPECT_FALSE(ailego::File::IsExist(file_path_));
  EXPECT_EQ(nullptr, storage->vec_buffer_pool());
}

TEST_F(BufferStorageWriteTest, LegacyOpenPreservesAccessModes) {
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  ASSERT_EQ(0, storage->open(file_path_, true));
  EXPECT_TRUE(storage->vec_buffer_pool()->writable());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(file_path_, false));
  EXPECT_FALSE(storage->vec_buffer_pool()->writable());
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ExplicitOpenRequiresImplementationSupport) {
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  EXPECT_EQ(IndexError_Unsupported,
            storage->open(file_path_, IndexStorage::OpenOptions{true, false}));
  EXPECT_FALSE(ailego::File::IsExist(file_path_));
}

TEST_F(BufferStorageWriteTest, NewIdentityBelongsToThePublishedFile) {
  for (const auto *backend : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    const auto path = file_path_ + backend;
    AILEGO_DEFER([&] { ailego::File::Delete(path); });
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(ailego::Params{}));
    ailego::File::Identity created;
    EXPECT_EQ(0, storage->open(
                     path, IndexStorage::OpenOptions{true, false, &created}));
    EXPECT_TRUE(created == ailego::File::IdentifyPath(path));
    EXPECT_EQ(0, storage->close());
  }
}

TEST_F(BufferStorageWriteTest, DeferredCreationDoesNotReplaceAnotherWriter) {
  if (!ailego::StagedPath::supported()) GTEST_SKIP();
  for (const auto *backend : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    const auto path = file_path_ + backend;
    AILEGO_DEFER([&] { ailego::File::Delete(path); });
    auto pending = IndexFactory::CreateStorage(backend);
    auto winner = IndexFactory::CreateStorage(backend);
    ASSERT_NE(nullptr, pending);
    ASSERT_NE(nullptr, winner);
    ASSERT_EQ(0, pending->init(ailego::Params{}));
    ASSERT_EQ(0, winner->init(ailego::Params{}));
    ASSERT_EQ(0, pending->open(path, IndexStorage::OpenOptions{true, false,
                                                               nullptr, true}));
    ASSERT_FALSE(ailego::File::IsExist(path));
    ASSERT_EQ(0, pending->append("loser", ailego::kVectorPageSize));

    ASSERT_EQ(0, winner->open(path, true));
    ASSERT_EQ(0, winner->append("winner", ailego::kVectorPageSize));
    ASSERT_EQ(0, winner->flush());
    const auto identity = ailego::File::IdentifyPath(path);
    ASSERT_TRUE(identity.valid);
    EXPECT_EQ(IndexError_CreateFile, pending->publish_creation());
    EXPECT_EQ(0, pending->close());
    ASSERT_EQ(0, winner->close());

    ASSERT_EQ(0, winner->open(path, false));
    EXPECT_TRUE(winner->has("winner"));
    EXPECT_FALSE(winner->has("loser"));
    EXPECT_TRUE(identity == ailego::File::IdentifyPath(path));
    EXPECT_EQ(0, winner->close());
  }
}

TEST_F(BufferStorageWriteTest, WritableReopenNeedsCacheAndAllowsRetry) {
  {
    auto storage = open_writable();
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->close());
  }
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  AILEGO_DEFER([&]() { EXPECT_EQ(0, pool.init(64UL * 1024UL * 1024UL)); });
  ASSERT_EQ(0, pool.init(ailego::kVectorPageSize));
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  EXPECT_EQ(IndexError_NoMemory,
            storage->open(file_path_, IndexStorage::OpenOptions{false, false}));
  EXPECT_EQ(nullptr, storage->vec_buffer_pool());
  EXPECT_EQ(0u, pool.used());

  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  ASSERT_EQ(0,
            storage->open(file_path_, IndexStorage::OpenOptions{false, false}));
  EXPECT_TRUE(storage->vec_buffer_pool()->writable());
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, MappingOpenRefusalReleasesPendingMapping) {
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.create(file_path_, 128));
  const size_t mapping_bytes = mapping.index_size();
  mapping.close();

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t baseline = pool.external_used();
  bool refused = false;
  bool opened = false;
  for (size_t slack = 0; slack <= 1024 && !opened; slack += 8) {
    const size_t available = mapping_bytes + slack;
    ASSERT_GT(pool.available(), available);
    const size_t held = pool.available() - available;
    ASSERT_TRUE(pool.try_charge_external(held));
    const int ret = mapping.open(file_path_, false, true);
    mapping.close();
    pool.release_external(held);
    ASSERT_EQ(baseline, pool.external_used()) << "slack=" << slack;
    ASSERT_TRUE(ret == 0 || ret == IndexError_NoMemory) << ret;
    refused |= ret == IndexError_NoMemory;
    opened |= ret == 0;
  }
  EXPECT_TRUE(refused);
  EXPECT_TRUE(opened);
}

TEST_F(BufferStorageWriteTest, MappingAppendRefusalKeepsDirectoryAndFile) {
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.create(file_path_, 128));
  const size_t initial_size = mapping.index_size();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  bool refused = false;
  bool appended = false;
  for (size_t available = 0; available <= 1024 && !appended; available += 8) {
    ASSERT_GT(pool.available(), available);
    const size_t held = pool.available() - available;
    ASSERT_TRUE(pool.try_charge_external(held));
    const int ret = mapping.append("payload", 32);
    pool.release_external(held);
    ASSERT_TRUE(ret == 0 || ret == IndexError_NoMemory) << ret;
    if (ret == IndexError_NoMemory) {
      refused = true;
      EXPECT_FALSE(mapping.has("payload"));
      ASSERT_EQ(initial_size, mapping.index_size())
          << "available=" << available;
      EXPECT_EQ(0u, mapping.footer().segment_count);
    } else {
      appended = true;
    }
  }
  EXPECT_TRUE(refused);
  ASSERT_TRUE(appended);
  ASSERT_EQ(0, mapping.flush());
  mapping.close();
  ASSERT_EQ(0, mapping.open(file_path_, false, true));
  EXPECT_TRUE(mapping.has("payload"));
  EXPECT_EQ(1u, mapping.segment_count());
}

TEST_F(BufferStorageWriteTest, MissingFileReturnsErrorAndAllowsRetry) {
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params{}));
  int result = 0;
  ASSERT_NO_THROW(result = storage->open(file_path_, false));
  EXPECT_EQ(IndexError_OpenFile, result);
  EXPECT_EQ(nullptr, storage->vec_buffer_pool());
  EXPECT_TRUE(storage->file_path().empty());

  {
    auto writer = open_writable();
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->close());
  }
  ASSERT_EQ(0, storage->open(file_path_, false));
  EXPECT_NE(nullptr, storage->vec_buffer_pool());
  EXPECT_EQ(file_path_, storage->file_path());
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, FailedFileCapturePreservesPublishedState) {
  const std::string expected = "original storage survives failed reopen";
  {
    auto writer = open_writable();
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->append("payload", 4096));
    auto segment = writer->get("payload");
    ASSERT_NE(nullptr, segment);
    ASSERT_EQ(expected.size(),
              segment->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, writer->flush());
    ASSERT_EQ(0, writer->close());
  }
  auto storage = open_read_only();
  ASSERT_NE(nullptr, storage);
  auto published_pool = storage->vec_buffer_pool();
  auto published_segment = storage->get("payload");
  ASSERT_NE(nullptr, published_pool);
  ASSERT_NE(nullptr, published_segment);
  const std::string missing_path = file_path_ + ".missing";
  ailego::File::Delete(missing_path);
  int result = 0;
  ASSERT_NO_THROW(result = storage->open(missing_path, false));
  EXPECT_EQ(IndexError_OpenFile, result);
  EXPECT_EQ(file_path_, storage->file_path());
  EXPECT_EQ(published_pool, storage->vec_buffer_pool());
  EXPECT_TRUE(storage->has("payload"));

  std::string actual(expected.size(), '\0');
  ASSERT_EQ(actual.size(),
            published_segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(expected, actual);
  auto segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  std::fill(actual.begin(), actual.end(), '\0');
  ASSERT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(expected, actual);
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, BudgetRefusedReopenPreservesPublishedState) {
  auto storage = open_writable();
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->append("old", 4096));
  constexpr char payload[] = "pending writes survive same-file reopen";
  auto writable = storage->get("old");
  ASSERT_NE(nullptr, writable);
  ASSERT_EQ(sizeof(payload), writable->write(0, payload, sizeof(payload)));
  writable.reset();
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto original = storage->get("old");
  ASSERT_NE(nullptr, original);
  char actual[sizeof(payload)]{};
  ASSERT_EQ(sizeof(actual), original->fetch(0, actual, sizeof(actual)));
  EXPECT_STREQ(payload, actual);
  const auto original_pool = storage->vec_buffer_pool();

  const std::string candidate_path = file_path_ + "-candidate";
  AILEGO_DEFER([&] { ailego::File::Delete(candidate_path); });
  auto candidate = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, candidate);
  ASSERT_EQ(0, candidate->init(ailego::Params{}));
  ASSERT_EQ(0, candidate->open(candidate_path, true));
  ASSERT_EQ(0, candidate->append("new", 4096));
  ASSERT_EQ(0, candidate->close());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t held = pool.available();
  ASSERT_TRUE(pool.try_charge_external(held));
  const int ret = storage->open(candidate_path, false);
  pool.release_external(held);
  ASSERT_EQ(IndexError_NoMemory, ret);
  ASSERT_EQ(original_pool, storage->vec_buffer_pool());
  EXPECT_EQ(file_path_, storage->file_path());
  EXPECT_TRUE(storage->has("old"));
  ASSERT_EQ(sizeof(actual), original->fetch(0, actual, sizeof(actual)));
  EXPECT_STREQ(payload, actual);
  original.reset();

  ASSERT_EQ(0, storage->open(candidate_path, false));
  EXPECT_EQ(candidate_path, storage->file_path());
  EXPECT_TRUE(storage->has("new"));
  EXPECT_FALSE(storage->has("old"));
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, SameFileReopenKeepsExistingSegmentAndBorrow) {
  auto storage = open_writable();
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->append("payload", 4096));
  auto retained = storage->get("payload");
  ASSERT_NE(nullptr, retained);
  constexpr char value[] = "retained segment";
  ASSERT_EQ(sizeof(value), retained->write(0, value, sizeof(value)));
  retained->update_data_crc(123);
  const auto offset = retained->data_offset();
  std::weak_ptr<ailego::VecBufferPool> original_pool =
      storage->vec_buffer_pool();
  IndexStorage::MemoryBlock before_reopen;
  ASSERT_EQ(sizeof(value),
            retained->read_borrowed_immutable(0, before_reopen, sizeof(value)));
  ASSERT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, before_reopen.type_);
  EXPECT_NE(nullptr, before_reopen.buffer_pool_handle_owner_);

  ASSERT_EQ(0, storage->open(file_path_, false));
  EXPECT_EQ(offset, retained->data_offset());
  EXPECT_EQ(sizeof(value), retained->data_size());
  EXPECT_EQ(123u, retained->data_crc());
  char fetched[sizeof(value)]{};
  ASSERT_EQ(sizeof(fetched), retained->fetch(0, fetched, sizeof(fetched)));
  EXPECT_STREQ(value, fetched);
  EXPECT_STREQ(value, static_cast<const char *>(before_reopen.data()));
  IndexStorage::MemoryBlock after_reopen;
  ASSERT_EQ(sizeof(value),
            retained->read_borrowed(0, after_reopen, sizeof(value)));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, after_reopen.type_);
  EXPECT_NE(nullptr, after_reopen.buffer_pool_handle_owner_);
  EXPECT_STREQ(value, static_cast<const char *>(after_reopen.data()));
  EXPECT_FALSE(original_pool.expired());
  before_reopen.reset();
  EXPECT_TRUE(original_pool.expired());
  after_reopen.reset();
  std::weak_ptr<ailego::VecBufferPool> reopened_pool =
      storage->vec_buffer_pool();
  EXPECT_EQ(0, storage->close());
  EXPECT_TRUE(reopened_pool.expired());
}

TEST_F(BufferStorageWriteTest, ReplacementInvalidatesRetainedSegment) {
  auto storage = open_writable();
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->append("payload", 4096));
  auto stale = storage->get("payload");
  ASSERT_NE(nullptr, stale);
  constexpr char old_value[] = "old file";
  ASSERT_EQ(sizeof(old_value), stale->write(0, old_value, sizeof(old_value)));

  const std::string replacement_path = file_path_ + "-replacement";
  AILEGO_DEFER([&] { ailego::File::Delete(replacement_path); });
  auto replacement = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, replacement);
  ASSERT_EQ(0, replacement->init(ailego::Params{}));
  ASSERT_EQ(0, replacement->open(replacement_path, true));
  ASSERT_EQ(0, replacement->append("payload", 4096));
  auto new_segment = replacement->get("payload");
  ASSERT_NE(nullptr, new_segment);
  constexpr char new_value[] = "replacement file";
  ASSERT_EQ(sizeof(new_value),
            new_segment->write(0, new_value, sizeof(new_value)));
  new_segment.reset();
  ASSERT_EQ(0, replacement->close());

  ASSERT_EQ(0, storage->open(replacement_path, false));
  ASSERT_EQ(0u, stale->write(0, old_value, sizeof(old_value)));
  EXPECT_EQ(0u, stale->data_size());
  EXPECT_EQ(nullptr, stale->clone());
  IndexStorage::MemoryBlock block;
  EXPECT_EQ(0u, stale->read(0, block, sizeof(old_value)));
  EXPECT_EQ(nullptr, block.data());
  auto current = storage->get("payload");
  ASSERT_NE(nullptr, current);
  char actual[sizeof(new_value)]{};
  ASSERT_EQ(sizeof(actual), current->fetch(0, actual, sizeof(actual)));
  EXPECT_STREQ(new_value, actual);
  current.reset();
  storage.reset();
  EXPECT_EQ(0u, stale->write(0, old_value, sizeof(old_value)));
}

TEST_F(BufferStorageWriteTest, PreparedWritesCommitAcrossSegmentsAtFullBudget) {
  auto storage = open_writable();
  ASSERT_NE(nullptr, storage);
  const size_t page = ailego::kVectorPageSize;
  ASSERT_EQ(0, storage->append("first", 2 * page));
  ASSERT_EQ(0, storage->append("second", page));
  auto first = storage->get("first");
  auto second = storage->get("second");
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);

  const size_t cross_page = page - 2;
  constexpr char existing[] = "old";
  ASSERT_EQ(sizeof(existing),
            first->write(cross_page, existing, sizeof(existing)));
  ASSERT_EQ(0, storage->flush());

  using PreparedWrite = IndexStorage::Segment::PreparedWrite;
  std::unique_ptr<PreparedWrite> first_write, second_write;
  char first_input[] = "new";
  char second_input[] = "second segment";
  const IndexStorage::SegmentData first_fragment = {
      cross_page, sizeof(first_input), first_input};
  const IndexStorage::SegmentData second_fragment = {8, sizeof(second_input),
                                                     second_input};
  ASSERT_EQ(0, first->prepare_write_batch(&first_fragment, 1, &first_write));
  ASSERT_NE(nullptr, first_write);
  EXPECT_EQ(IndexError_Runtime, storage->close());
  EXPECT_EQ(IndexError_Runtime, storage->open(file_path_, false));
  ASSERT_EQ(0, storage->append("third", page));
  auto &pool = ailego::MemoryLimitPool::get_instance();
  {
    const size_t held = pool.available();
    ASSERT_TRUE(pool.try_charge_external(held));
    AILEGO_DEFER([&] { pool.release_external(held); });
    EXPECT_EQ(IndexError_NoMemory,
              second->prepare_write_batch(&second_fragment, 1, &second_write));
  }
  EXPECT_EQ(nullptr, second_write);
  EXPECT_FALSE(storage->is_dirty());
  first_write.reset();
  char before[sizeof(existing)]{};
  ASSERT_EQ(sizeof(before), first->fetch(cross_page, before, sizeof(before)));
  EXPECT_STREQ(existing, before);
  EXPECT_EQ(0u, second->data_size());

  ASSERT_EQ(0, first->prepare_write_batch(&first_fragment, 1, &first_write));
  ASSERT_EQ(0, second->prepare_write_batch(&second_fragment, 1, &second_write));
  ASSERT_NE(nullptr, first_write);
  ASSERT_NE(nullptr, second_write);
  first_input[0] = second_input[0] = 'X';
  {
    const size_t held = pool.available();
    ASSERT_TRUE(pool.try_charge_external(held));
    AILEGO_DEFER([&] { pool.release_external(held); });
    first_write->commit();
    second_write->commit();
  }
  first_write.reset();
  second_write.reset();
  EXPECT_TRUE(storage->is_dirty());
  EXPECT_EQ(8 + sizeof(second_input), second->data_size());
  char actual_first[sizeof(first_input)]{};
  char actual_second[sizeof(second_input)]{};
  ASSERT_EQ(sizeof(actual_first),
            first->fetch(cross_page, actual_first, sizeof(actual_first)));
  ASSERT_EQ(sizeof(actual_second),
            second->fetch(8, actual_second, sizeof(actual_second)));
  EXPECT_STREQ("new", actual_first);
  EXPECT_STREQ("second segment", actual_second);
  EXPECT_EQ(0, storage->close());
}

// ===== Basic Write Tests =====

// Test: Create new index via BufferStorage, append segment, write data, read
// back
TEST_F(BufferStorageWriteTest, WriteBasicCreateAndWrite) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  std::string data = "Hello BufferStorage Write!";
  EXPECT_EQ(data.size(), seg->write(0, data.data(), data.size()));

  // Verify data via fetch
  std::vector<char> buf(data.size());
  EXPECT_EQ(data.size(), seg->fetch(0, buf.data(), buf.size()));
  EXPECT_EQ(data, std::string(buf.data(), buf.size()));

  // data_size should reflect the written bytes
  EXPECT_EQ(data.size(), seg->data_size());
  EXPECT_EQ(0, storage->close());
}

// Test: Write at non-zero offset within the segment
TEST_F(BufferStorageWriteTest, WriteAtNonZeroOffset) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 8192));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  // First write at offset 0
  std::string first = "AAAA";
  EXPECT_EQ(first.size(), seg->write(0, first.data(), first.size()));

  // Second write at offset 100
  std::string second = "BBBB";
  EXPECT_EQ(second.size(), seg->write(100, second.data(), second.size()));

  // data_size should be max(first.end, second.end) = 104
  EXPECT_EQ(104u, seg->data_size());

  // Verify both writes
  std::vector<char> buf1(first.size());
  EXPECT_EQ(first.size(), seg->fetch(0, buf1.data(), buf1.size()));
  EXPECT_EQ(first, std::string(buf1.data(), buf1.size()));

  std::vector<char> buf2(second.size());
  EXPECT_EQ(second.size(), seg->fetch(100, buf2.data(), buf2.size()));
  EXPECT_EQ(second, std::string(buf2.data(), buf2.size()));

  EXPECT_EQ(0, storage->close());
}

// Test: Write to multiple independent segments
TEST_F(BufferStorageWriteTest, WriteMultipleSegments) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg_a", 4096));
  ASSERT_EQ(0, storage->append("seg_b", 4096));
  ASSERT_EQ(0, storage->append("seg_c", 4096));

  auto seg_a = storage->get("seg_a");
  auto seg_b = storage->get("seg_b");
  auto seg_c = storage->get("seg_c");
  ASSERT_TRUE(seg_a);
  ASSERT_TRUE(seg_b);
  ASSERT_TRUE(seg_c);

  std::string da = "data_for_a";
  std::string db = "data_for_b_longer";
  std::string dc = "c";

  EXPECT_EQ(da.size(), seg_a->write(0, da.data(), da.size()));
  EXPECT_EQ(db.size(), seg_b->write(0, db.data(), db.size()));
  EXPECT_EQ(dc.size(), seg_c->write(0, dc.data(), dc.size()));

  // Verify independently
  std::vector<char> buf(db.size());
  EXPECT_EQ(da.size(), seg_a->fetch(0, buf.data(), da.size()));
  EXPECT_EQ(da, std::string(buf.data(), da.size()));

  EXPECT_EQ(db.size(), seg_b->fetch(0, buf.data(), db.size()));
  EXPECT_EQ(db, std::string(buf.data(), db.size()));

  EXPECT_EQ(dc.size(), seg_c->fetch(0, buf.data(), dc.size()));
  EXPECT_EQ(dc, std::string(buf.data(), dc.size()));

  EXPECT_EQ(0, storage->close());
}

// Test: Overwrite existing data at the same offset
TEST_F(BufferStorageWriteTest, WriteOverwrite) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  std::string first = "XXXXXXXX";
  EXPECT_EQ(first.size(), seg->write(0, first.data(), first.size()));

  IndexStorage::MemoryBlock snapshot;
  IndexStorage::Segment::BorrowedRead read[] = {
      {seg.get(), 0, first.size(), &snapshot}};
  ASSERT_TRUE(seg->read_borrowed_batch(read, 1));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, snapshot.type_);

  std::string second = "YYYYYYYY";
  EXPECT_EQ(second.size(), seg->write(0, second.data(), second.size()));

  // Second write should overwrite
  std::vector<char> buf(second.size());
  EXPECT_EQ(second.size(), seg->fetch(0, buf.data(), buf.size()));
  EXPECT_EQ(second, std::string(buf.data(), buf.size()));

  EXPECT_EQ(0, storage->close());
  seg.reset();
  storage.reset();
  EXPECT_EQ(first, std::string(static_cast<const char *>(snapshot.data()),
                               first.size()));
}

TEST_F(BufferStorageWriteTest, WriteBatchSamePagePersists) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("batch_seg", 8192));
  auto segment = storage->get("batch_seg");
  ASSERT_TRUE(segment);

  const size_t base_in_page = segment->data_offset() % ailego::kVectorPageSize;
  const size_t offset = base_in_page + 128 <= ailego::kVectorPageSize
                            ? 0
                            : ailego::kVectorPageSize - base_in_page;
  const uint32_t payload = 0x12345678u;
  const uint32_t published_count = 7;
  const IndexStorage::SegmentData writes[] = {
      {offset + 64, sizeof(payload), &payload},
      {offset, sizeof(published_count), &published_count},
  };
  ASSERT_TRUE(segment->write_batch(writes, 2));
  EXPECT_EQ(offset + 64 + sizeof(payload), segment->data_size());

  uint32_t got_count = 0;
  uint32_t got_payload = 0;
  EXPECT_EQ(sizeof(got_count),
            segment->fetch(offset, &got_count, sizeof(got_count)));
  EXPECT_EQ(sizeof(got_payload),
            segment->fetch(offset + 64, &got_payload, sizeof(got_payload)));
  EXPECT_EQ(published_count, got_count);
  EXPECT_EQ(payload, got_payload);

  ASSERT_EQ(0, storage->close());
  storage = open_read_only();
  ASSERT_TRUE(storage);
  segment = storage->get("batch_seg");
  ASSERT_TRUE(segment);
  got_count = 0;
  got_payload = 0;
  EXPECT_EQ(sizeof(got_count),
            segment->fetch(offset, &got_count, sizeof(got_count)));
  EXPECT_EQ(sizeof(got_payload),
            segment->fetch(offset + 64, &got_payload, sizeof(got_payload)));
  EXPECT_EQ(published_count, got_count);
  EXPECT_EQ(payload, got_payload);
  EXPECT_EQ(0, storage->close());
}

// ===== Boundary / Error Tests =====

// Test: Write exceeding segment capacity returns 0
TEST_F(BufferStorageWriteTest, WriteExceedsCapacity) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  // Append a small segment (page-aligned, so at least 4096 bytes capacity)
  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  size_t cap = seg->capacity();
  ASSERT_GT(cap, 0u);

  // Write at an offset that causes overflow: offset + len > capacity
  std::vector<char> big_data(cap + 1, 'Z');
  EXPECT_EQ(0u, seg->write(0, big_data.data(), big_data.size()));

  // Write at offset that exceeds capacity
  std::string small = "small";
  EXPECT_EQ(0u, seg->write(cap + 1, small.data(), small.size()));

  EXPECT_EQ(0, storage->close());
}

// Test: Write with zero length (edge case)
TEST_F(BufferStorageWriteTest, WriteZeroLength) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  // Writing zero bytes should succeed (no-op but valid)
  EXPECT_EQ(0u, seg->write(0, "x", 0));
  EXPECT_EQ(0u, seg->data_size());

  EXPECT_EQ(0, storage->close());
}

// ===== Persistence Tests =====

// Test: Write, flush, close, reopen, verify data persisted
TEST_F(BufferStorageWriteTest, WriteFlushReopenVerify) {
  std::string data = "Persistent data that survives close/reopen";

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("persist_seg", 8192));
    auto seg = storage->get("persist_seg");
    ASSERT_TRUE(seg);
    EXPECT_EQ(data.size(), seg->write(0, data.data(), data.size()));
    EXPECT_EQ(0, storage->flush());
    EXPECT_EQ(0, storage->close());
  }

  // Reopen in read-only mode and verify
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("persist_seg");
    ASSERT_TRUE(seg);
    EXPECT_EQ(data.size(), seg->data_size());

    std::vector<char> buf(data.size());
    EXPECT_EQ(data.size(), seg->fetch(0, buf.data(), buf.size()));
    EXPECT_EQ(data, std::string(buf.data(), buf.size()));
    EXPECT_EQ(0, storage->close());
  }
}

// Test: Multiple write-flush cycles persist all data
TEST_F(BufferStorageWriteTest, WriteMultipleFlushCycles) {
  std::string data1 = "first_write";
  std::string data2 = "second_write_longer";

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);

    // First write + flush
    EXPECT_EQ(data1.size(), seg->write(0, data1.data(), data1.size()));
    EXPECT_EQ(0, storage->flush());

    // Second write at a different offset + flush
    EXPECT_EQ(data2.size(), seg->write(200, data2.data(), data2.size()));
    EXPECT_EQ(0, storage->flush());
    EXPECT_EQ(0, storage->close());
  }

  // Verify persistence
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);

    std::vector<char> buf1(data1.size());
    EXPECT_EQ(data1.size(), seg->fetch(0, buf1.data(), buf1.size()));
    EXPECT_EQ(data1, std::string(buf1.data(), buf1.size()));

    std::vector<char> buf2(data2.size());
    EXPECT_EQ(data2.size(), seg->fetch(200, buf2.data(), buf2.size()));
    EXPECT_EQ(data2, std::string(buf2.data(), buf2.size()));

    EXPECT_EQ(0, storage->close());
  }
}

// Test: Close without explicit flush still persists (close_index does flush)
TEST_F(BufferStorageWriteTest, WriteCloseWithoutExplicitFlush) {
  std::string data = "should_persist_on_close";

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    EXPECT_EQ(data.size(), seg->write(0, data.data(), data.size()));
    // No explicit flush - close should handle it
    EXPECT_EQ(0, storage->close());
  }

  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    std::vector<char> buf(data.size());
    EXPECT_EQ(data.size(), seg->fetch(0, buf.data(), buf.size()));
    EXPECT_EQ(data, std::string(buf.data(), buf.size()));
    EXPECT_EQ(0, storage->close());
  }
}

// ===== Read-Only Behavior =====

// Test: Write to read-only storage is a silent no-op (returns len)
TEST_F(BufferStorageWriteTest, WriteReadOnlyNoOp) {
  // First create an index file with a segment
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    std::string init_data = "initial";
    seg->write(0, init_data.data(), init_data.size());
    EXPECT_EQ(0, storage->flush());
    EXPECT_EQ(0, storage->close());
  }

  // Open read-only and attempt write
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);

    std::string new_data = "overwrite_attempt";
    // Should return len (silent no-op)
    EXPECT_EQ(new_data.size(), seg->write(0, new_data.data(), new_data.size()));
    const auto crc = seg->data_crc();
    seg->resize(0);
    seg->update_data_crc(crc + 1);
    EXPECT_EQ(7u, seg->data_size());
    EXPECT_EQ(crc, seg->data_crc());
    EXPECT_FALSE(storage->is_dirty());

    // Data should remain unchanged (still "initial")
    std::vector<char> buf(7);
    EXPECT_EQ(7u, seg->fetch(0, buf.data(), 7));
    EXPECT_EQ("initial", std::string(buf.data(), 7));

    EXPECT_EQ(0, storage->close());
  }
}

// ===== Resize Tests =====

// Test: Resize increases data_size without writing
TEST_F(BufferStorageWriteTest, ResizeGrow) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  EXPECT_EQ(0u, seg->data_size());
  size_t new_size = seg->resize(512);
  EXPECT_EQ(512u, new_size);
  EXPECT_EQ(512u, seg->data_size());
  EXPECT_EQ(seg->capacity() - 512, seg->padding_size());

  EXPECT_EQ(0, storage->close());
}

// Test: Resize shrinks data_size
TEST_F(BufferStorageWriteTest, ResizeShrink) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  // Write to grow data_size to 100
  std::vector<char> buf(100, 'X');
  seg->write(0, buf.data(), buf.size());
  EXPECT_EQ(100u, seg->data_size());

  // Resize to smaller
  size_t new_size = seg->resize(50);
  EXPECT_EQ(50u, new_size);
  EXPECT_EQ(50u, seg->data_size());

  EXPECT_EQ(0, storage->close());
}

// Test: Resize beyond capacity is clamped
TEST_F(BufferStorageWriteTest, ResizeBeyondCapacityClamped) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  size_t cap = seg->capacity();
  size_t result = seg->resize(cap + 1000);
  EXPECT_EQ(cap, result);
  EXPECT_EQ(cap, seg->data_size());
  EXPECT_EQ(0u, seg->padding_size());

  EXPECT_EQ(0, storage->close());
}

// ===== CRC Tests =====

// Test: update_data_crc reflects in data_crc() getter
TEST_F(BufferStorageWriteTest, UpdateDataCrc) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  uint32_t new_crc = 0xDEADBEEF;
  seg->update_data_crc(new_crc);
  EXPECT_EQ(new_crc, seg->data_crc());

  EXPECT_EQ(0, storage->close());
}

// Test: CRC persists after flush and reopen
TEST_F(BufferStorageWriteTest, UpdateDataCrcPersistence) {
  uint32_t crc_val = 0x12345678;
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    std::string data = "crc_test_data";
    seg->write(0, data.data(), data.size());
    seg->update_data_crc(crc_val);
    EXPECT_EQ(0, storage->flush());
    EXPECT_EQ(0, storage->close());
  }

  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    EXPECT_EQ(crc_val, seg->data_crc());
    EXPECT_EQ(0, storage->close());
  }
}

// ===== Concurrency Tests =====

// Test: Multiple threads writing to different segments concurrently
TEST_F(BufferStorageWriteTest, ConcurrentWriteDifferentSegments) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  const int kNumSegments = 8;
  for (int i = 0; i < kNumSegments; ++i) {
    ASSERT_EQ(0, storage->append("seg_" + std::to_string(i), 16384));
  }

  std::vector<std::thread> threads;
  std::atomic<int> errors{0};

  for (int i = 0; i < kNumSegments; ++i) {
    threads.emplace_back([&, i]() {
      auto seg = storage->get("seg_" + std::to_string(i));
      if (!seg) {
        errors.fetch_add(1);
        return;
      }
      // Each thread writes its own pattern to its own segment
      std::vector<char> data(1024, static_cast<char>('A' + i));
      for (int j = 0; j < 10; ++j) {
        size_t offset = j * 1024;
        if (seg->write(offset, data.data(), data.size()) != data.size()) {
          errors.fetch_add(1);
        }
      }
    });
  }

  for (auto &t : threads) t.join();
  EXPECT_EQ(0, errors.load());

  // Verify each segment's data
  for (int i = 0; i < kNumSegments; ++i) {
    auto seg = storage->get("seg_" + std::to_string(i));
    ASSERT_TRUE(seg);
    // Last write was at offset 9*1024, so data_size >= 10*1024
    EXPECT_GE(seg->data_size(), 10u * 1024u);

    std::vector<char> buf(1024);
    seg->fetch(0, buf.data(), 1024);
    EXPECT_EQ(buf[0], static_cast<char>('A' + i));
  }

  EXPECT_EQ(0, storage->close());
}

// Test: Multiple threads writing to the same segment at different offsets
TEST_F(BufferStorageWriteTest, ConcurrentWriteSameSegment) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  // Need large enough segment for all threads
  ASSERT_EQ(0, storage->append("shared_seg", 65536));
  auto seg = storage->get("shared_seg");
  ASSERT_TRUE(seg);

  const int kNumThreads = 8;
  const size_t kChunkSize = 256;
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;

  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      // Each thread writes to its own non-overlapping region
      size_t offset = i * kChunkSize * 10;
      std::vector<char> data(kChunkSize, static_cast<char>('A' + i));
      for (int j = 0; j < 10; ++j) {
        if (seg->write(offset + j * kChunkSize, data.data(), data.size()) !=
            data.size()) {
          errors.fetch_add(1);
        }
      }
    });
  }

  for (auto &t : threads) t.join();
  EXPECT_EQ(0, errors.load());

  // Verify each thread's region
  for (int i = 0; i < kNumThreads; ++i) {
    size_t offset = i * kChunkSize * 10;
    std::vector<char> buf(kChunkSize);
    seg->fetch(offset, buf.data(), kChunkSize);
    for (size_t b = 0; b < kChunkSize; ++b) {
      EXPECT_EQ(buf[b], static_cast<char>('A' + i))
          << "Mismatch at thread " << i << " byte " << b;
    }
  }

  EXPECT_EQ(0, storage->close());
}

// Test: Concurrent writers + flush (simulates real workload)
TEST_F(BufferStorageWriteTest, ConcurrentWriteWithFlush) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 65536));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  std::atomic<bool> stop{false};
  std::atomic<int> write_errors{0};

  // Writer threads
  std::vector<std::thread> writers;
  for (int i = 0; i < 4; ++i) {
    writers.emplace_back([&, i]() {
      std::vector<char> data(128, static_cast<char>('0' + i));
      int iter = 0;
      while (!stop.load(std::memory_order_relaxed) && iter < 100) {
        size_t offset = (i * 128 + (iter % 10) * 128) % 4096;
        if (seg->write(offset, data.data(), data.size()) != data.size()) {
          write_errors.fetch_add(1);
        }
        ++iter;
      }
    });
  }

  // Flush thread
  std::thread flusher([&]() {
    for (int i = 0; i < 5; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      storage->flush();
    }
    stop.store(true);
  });

  for (auto &w : writers) w.join();
  flusher.join();

  EXPECT_EQ(0, write_errors.load());
  EXPECT_EQ(0, storage->close());
}

// ===== Append + Write Integration =====

// Test: Append multiple segments then write to each
TEST_F(BufferStorageWriteTest, AppendThenWriteSequence) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  for (int i = 0; i < 5; ++i) {
    std::string seg_name = "seg_" + std::to_string(i);
    ASSERT_EQ(0, storage->append(seg_name, 4096));
    auto seg = storage->get(seg_name);
    ASSERT_TRUE(seg);

    std::string data = "content_of_segment_" + std::to_string(i);
    EXPECT_EQ(data.size(), seg->write(0, data.data(), data.size()));
  }

  // Verify all segments have correct data
  for (int i = 0; i < 5; ++i) {
    std::string seg_name = "seg_" + std::to_string(i);
    auto seg = storage->get(seg_name);
    ASSERT_TRUE(seg);
    std::string expected = "content_of_segment_" + std::to_string(i);
    std::vector<char> buf(expected.size());
    EXPECT_EQ(expected.size(), seg->fetch(0, buf.data(), buf.size()));
    EXPECT_EQ(expected, std::string(buf.data(), buf.size()));
  }

  EXPECT_EQ(0, storage->close());
}

// Test: Write to a segment, append another, write to both, verify all
TEST_F(BufferStorageWriteTest, InterleavedAppendAndWrite) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  // Append and write first segment
  ASSERT_EQ(0, storage->append("seg1", 4096));
  auto seg1 = storage->get("seg1");
  ASSERT_TRUE(seg1);
  std::string d1 = "first_data";
  EXPECT_EQ(d1.size(), seg1->write(0, d1.data(), d1.size()));

  // Append second segment (triggers flush_index internally)
  ASSERT_EQ(0, storage->append("seg2", 4096));
  auto seg2 = storage->get("seg2");
  ASSERT_TRUE(seg2);
  std::string d2 = "second_data";
  EXPECT_EQ(d2.size(), seg2->write(0, d2.data(), d2.size()));

  // Re-get seg1 (pointer stability) and write more
  auto seg1_again = storage->get("seg1");
  ASSERT_TRUE(seg1_again);
  std::string d1_extra = "extra";
  EXPECT_EQ(d1_extra.size(),
            seg1_again->write(d1.size(), d1_extra.data(), d1_extra.size()));

  // Verify all data
  std::vector<char> buf(d1.size() + d1_extra.size());
  EXPECT_EQ(buf.size(), seg1_again->fetch(0, buf.data(), buf.size()));
  EXPECT_EQ(d1 + d1_extra, std::string(buf.data(), buf.size()));

  std::vector<char> buf2(d2.size());
  EXPECT_EQ(d2.size(), seg2->fetch(0, buf2.data(), buf2.size()));
  EXPECT_EQ(d2, std::string(buf2.data(), buf2.size()));

  EXPECT_EQ(0, storage->close());
}

// ===== Large Write Tests =====

// Test: Fill entire segment capacity with data
TEST_F(BufferStorageWriteTest, WriteLargeBuffer) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  // Request 16KB segment (will be page-aligned)
  ASSERT_EQ(0, storage->append("big_seg", 16384));
  auto seg = storage->get("big_seg");
  ASSERT_TRUE(seg);

  size_t cap = seg->capacity();
  ASSERT_GE(cap, 16384u);

  // Fill with a pattern
  std::vector<char> data(cap);
  std::iota(data.begin(), data.end(), static_cast<char>(0));
  EXPECT_EQ(cap, seg->write(0, data.data(), data.size()));
  EXPECT_EQ(cap, seg->data_size());
  EXPECT_EQ(0u, seg->padding_size());

  // Verify a portion
  std::vector<char> verify(1024);
  EXPECT_EQ(1024u, seg->fetch(0, verify.data(), 1024));
  EXPECT_EQ(0, std::memcmp(data.data(), verify.data(), 1024));

  EXPECT_EQ(0, storage->close());
}

// Test: Large write persistence across close/reopen
TEST_F(BufferStorageWriteTest, WriteLargeBufferPersistence) {
  const size_t kSize = 8192;
  std::vector<char> data(kSize);
  for (size_t i = 0; i < kSize; ++i) {
    data[i] = static_cast<char>(i % 256);
  }

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("large_seg", kSize));
    auto seg = storage->get("large_seg");
    ASSERT_TRUE(seg);
    EXPECT_EQ(kSize, seg->write(0, data.data(), data.size()));
    EXPECT_EQ(0, storage->close());
  }

  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("large_seg");
    ASSERT_TRUE(seg);
    EXPECT_EQ(kSize, seg->data_size());

    std::vector<char> buf(kSize);
    EXPECT_EQ(kSize, seg->fetch(0, buf.data(), kSize));
    EXPECT_EQ(0, std::memcmp(data.data(), buf.data(), kSize));
    EXPECT_EQ(0, storage->close());
  }
}

// ===== Refresh / Checkpoint Tests =====

TEST_F(BufferStorageWriteTest, RefreshCheckpoint) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->append("seg1", 4096));

  storage->refresh(42);
  EXPECT_TRUE(storage->is_dirty());
  EXPECT_EQ(42u, storage->check_point());
  EXPECT_EQ(IndexError_Duplicate, storage->append("seg1", 4096));
  EXPECT_TRUE(storage->is_dirty());
  EXPECT_EQ(42u, storage->check_point());
  ASSERT_EQ(0, storage->flush());
  EXPECT_EQ(42u, storage->check_point());

  storage->refresh(100);
  ASSERT_EQ(0, storage->flush());
  EXPECT_EQ(100u, storage->check_point());

  storage->refresh(50);
  ASSERT_EQ(0, storage->flush());
  EXPECT_EQ(50u, storage->check_point());
  ASSERT_EQ(0, storage->close());
  storage->refresh(200);
  EXPECT_FALSE(storage->is_dirty());

  storage = open_writable();
  ASSERT_NE(nullptr, storage);
  EXPECT_EQ(50u, storage->check_point());
  storage->refresh(90);
  storage->refresh(40);
  ASSERT_EQ(0, storage->flush());
  EXPECT_EQ(40u, storage->check_point());
  ASSERT_EQ(0, storage->close());
}

// ===== Duplicate / Error Handling =====

// Test: Appending a duplicate segment ID returns error
TEST_F(BufferStorageWriteTest, AppendDuplicateSegment) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("dup_seg", 4096));
  // Second append with same ID should fail
  EXPECT_NE(0, storage->append("dup_seg", 4096));

  EXPECT_EQ(0, storage->close());
}

// Test: Appending a zero-size segment returns error
TEST_F(BufferStorageWriteTest, AppendZeroSize) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  EXPECT_NE(0, storage->append("zero_seg", 0));

  EXPECT_EQ(0, storage->close());
}

// ===== Code Review Issue Tests =====
// The following tests target specific bugs/races found during code review.

// PR#414 Issue: data_size concurrent race on same segment.
// Multiple threads calling write() with different offsets should not corrupt
// the (data_size, padding_size) pair. Their sum must equal capacity when
// observed after all writers quiesce (individual unsynchronized reads during
// concurrent writes may appear torn, which is expected).
TEST_F(BufferStorageWriteTest, CR_DataSizePaddingSizeInvariant) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 8192));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);
  const size_t cap = seg->capacity();

  const int kNumThreads = 8;
  const int kIters = 200;
  std::atomic<int> write_failures{0};
  std::vector<std::thread> threads;

  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      char buf[64];
      std::memset(buf, 'A' + i, sizeof(buf));
      for (int j = 0; j < kIters; ++j) {
        // Write at various offsets within capacity to exercise data_size growth
        size_t offset = ((i * 64) + j * 7) % (cap - 64);
        if (seg->write(offset, buf, sizeof(buf)) != sizeof(buf)) {
          write_failures.fetch_add(1);
        }
      }
    });
  }

  for (auto &t : threads) t.join();
  EXPECT_EQ(0, write_failures.load());
  // After all writers stop, the invariant MUST hold
  EXPECT_EQ(cap, seg->data_size() + seg->padding_size());
  EXPECT_GT(seg->data_size(), 0u);
  EXPECT_EQ(0, storage->close());
}

// PR#414 Issue: Concurrent write() + resize() on same segment.
// meta_mtx_ must serialize so that (data_size, padding_size) stays consistent.
// The invariant is verified after all threads stop (reads without meta_mtx_
// during concurrent mutation may observe a torn pair, which is expected).
TEST_F(BufferStorageWriteTest, CR_ConcurrentWriteAndResize) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 8192));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);
  const size_t cap = seg->capacity();

  std::atomic<bool> stop{false};
  std::atomic<int> write_failures{0};

  // Writer thread: grows data_size by writing at increasing offsets
  std::thread writer([&]() {
    char buf[128];
    std::memset(buf, 'W', sizeof(buf));
    for (int j = 0; j < 300 && !stop.load(std::memory_order_relaxed); ++j) {
      size_t offset = j % (cap - 128);
      if (seg->write(offset, buf, sizeof(buf)) != sizeof(buf)) {
        write_failures.fetch_add(1);
      }
    }
  });

  // Resizer thread: constantly resizes
  std::thread resizer([&]() {
    for (int j = 0; j < 300 && !stop.load(std::memory_order_relaxed); ++j) {
      size_t new_size = (j * 37) % cap;
      seg->resize(new_size);
    }
    stop.store(true);
  });

  writer.join();
  resizer.join();

  EXPECT_EQ(0, write_failures.load());
  // After quiescence, invariant must hold
  EXPECT_EQ(cap, seg->data_size() + seg->padding_size());
  EXPECT_EQ(0, storage->close());
}

// Chain-split bug: Many appends exhaust segment_meta capacity, triggering
// chain split. After reopen, ALL segments must be findable.
// (Tests fix for reserve()-induced dangling pointer in append_segment.)
TEST_F(BufferStorageWriteTest, CR_ChainSplitAllSegmentsAccessible) {
  // The names alone exceed the directory capacity on 4 and 16 KiB pages.
  const int kNumSegments = 50;
  const std::string prefix(400, 's');

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);

    for (int i = 0; i < kNumSegments; ++i) {
      std::string name = prefix + std::to_string(i);
      ASSERT_EQ(0, storage->append(name, 4096))
          << "Failed to append segment " << i;
      auto seg = storage->get(name);
      ASSERT_TRUE(seg) << "Failed to get segment " << name
                       << " right after append";
      // Write a marker so we can verify on reopen
      std::string marker = "marker_" + std::to_string(i);
      EXPECT_EQ(marker.size(), seg->write(0, marker.data(), marker.size()));
    }
    EXPECT_EQ(0, storage->flush());
    EXPECT_EQ(0, storage->close());
  }

  // All read-only backends must follow the main-format directory chain.
  for (const char *backend :
       {"BufferStorage", "BufferReadStorage", "MMapFileReadStorage"}) {
    SCOPED_TRACE(backend);
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->init({}));
    const int opened =
        std::strcmp(backend, "BufferStorage") == 0
            ? storage->open(file_path_, IndexStorage::OpenOptions{false, true})
            : storage->open(file_path_, false);
    ASSERT_EQ(0, opened);
    for (int i = 0; i < kNumSegments; ++i) {
      std::string name = prefix + std::to_string(i);
      auto seg = storage->get(name);
      ASSERT_TRUE(seg) << "Segment " << name
                       << " missing after reopen (chain-split bug?)";
      std::string expected = "marker_" + std::to_string(i);
      std::vector<char> buf(expected.size());
      EXPECT_EQ(expected.size(), seg->fetch(0, buf.data(), buf.size()));
      EXPECT_EQ(expected, std::string(buf.data(), buf.size()))
          << "Data mismatch for " << name;
    }
    EXPECT_EQ(0, storage->close());
  }
}

TEST_F(BufferStorageWriteTest, UnpackLimitsSpanChainedDirectories) {
  auto writer = open_writable();
  ASSERT_TRUE(writer);
  ASSERT_EQ(0, writer->close());

  IndexMapping mapping;
  ASSERT_EQ(0, mapping.open(file_path_, false, true));
  const size_t directory_bytes = mapping.footer().segments_meta_size;
  // Two half-directory names force the second segment into a new directory.
  ASSERT_EQ(0, mapping.append(std::string(directory_bytes / 2, 'a'), 1));
  ASSERT_EQ(0, mapping.append(std::string(directory_bytes / 2, 'b'), 1));
  ASSERT_EQ(1u, mapping.footer().segment_count);
  ASSERT_EQ(0, mapping.flush());
  mapping.close();

  for (const char *backend : {"BufferReadStorage", "MMapFileReadStorage"}) {
    SCOPED_TRACE(backend);
    auto reader = IndexFactory::CreateStorage(backend);
    ASSERT_TRUE(reader);
    IndexUnpacker::Limits limits;
    limits.max_segments = 3;  // IndexVersion and the two appended segments.
    limits.max_directory_bytes = 2 * directory_bytes;
    ailego::Params params;
    params.set(READ_STORAGE_UNPACK_LIMITS, limits);
    ASSERT_EQ(0, reader->init(params));
    ASSERT_EQ(0, reader->open(file_path_, false));

    auto fewer_segments = limits;
    --fewer_segments.max_segments;
    auto fewer_bytes = limits;
    --fewer_bytes.max_directory_bytes;
    for (const auto &insufficient : {fewer_segments, fewer_bytes}) {
      params.set(READ_STORAGE_UNPACK_LIMITS, insufficient);
      ASSERT_EQ(0, reader->init(params));
      EXPECT_EQ(IndexError_NoMemory, reader->open(file_path_, false));
    }
  }
}

// mapping_shard_id bug: Multiple BufferStorage instances opened on the
// same thread must work correctly (the old thread_local shard_id would
// map them to the same shard, causing potential conflicts).
TEST_F(BufferStorageWriteTest, CR_MultipleInstancesSameThread) {
  std::string path2 = file_path_ + "_second";
  ailego::File::Delete(path2);

  auto storage1 = open_writable();
  ASSERT_TRUE(storage1);

  // Open a second independent BufferStorage instance
  auto storage2 = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_TRUE(storage2);
  ailego::Params params;
  storage2->init(params);
  ASSERT_EQ(0, storage2->open(path2, true));

  // Append and write to both concurrently from the SAME thread
  ASSERT_EQ(0, storage1->append("seg_a", 4096));
  ASSERT_EQ(0, storage2->append("seg_b", 4096));

  auto seg_a = storage1->get("seg_a");
  auto seg_b = storage2->get("seg_b");
  ASSERT_TRUE(seg_a);
  ASSERT_TRUE(seg_b);

  std::string da = "instance_one_data";
  std::string db = "instance_two_data";
  EXPECT_EQ(da.size(), seg_a->write(0, da.data(), da.size()));
  EXPECT_EQ(db.size(), seg_b->write(0, db.data(), db.size()));

  // Verify data isolation
  std::vector<char> buf1(da.size());
  EXPECT_EQ(da.size(), seg_a->fetch(0, buf1.data(), buf1.size()));
  EXPECT_EQ(da, std::string(buf1.data(), buf1.size()));

  std::vector<char> buf2(db.size());
  EXPECT_EQ(db.size(), seg_b->fetch(0, buf2.data(), buf2.size()));
  EXPECT_EQ(db, std::string(buf2.data(), buf2.size()));

  EXPECT_EQ(0, storage1->close());
  EXPECT_EQ(0, storage2->close());
  ailego::File::Delete(path2);
}

// Cross-page read/write: Write data spanning page boundaries (4KB pages),
// then read back via both fetch() and read(MemoryBlock&) to verify the
// cross-page buffer allocation path. (Tests fix for UAF in cross-page read.)
TEST_F(BufferStorageWriteTest, CR_CrossPageWriteAndRead) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  // Segment large enough to span multiple pages
  ASSERT_EQ(0, storage->append("cross_page_seg", 16384));
  auto seg = storage->get("cross_page_seg");
  ASSERT_TRUE(seg);

  // Write 5000 bytes starting at offset 2000, which crosses the first
  // page boundary at 4096 (relative to segment data start in the file).
  const size_t kWriteOffset = 2000;
  const size_t kWriteLen = 5000;
  std::vector<char> write_data(kWriteLen);
  for (size_t i = 0; i < kWriteLen; ++i) {
    write_data[i] = static_cast<char>((i * 7 + 13) % 256);
  }
  EXPECT_EQ(kWriteLen, seg->write(kWriteOffset, write_data.data(), kWriteLen));

  // Read back via fetch (uses read_range internally for cross-page)
  std::vector<char> fetch_buf(kWriteLen);
  EXPECT_EQ(kWriteLen, seg->fetch(kWriteOffset, fetch_buf.data(), kWriteLen));
  EXPECT_EQ(write_data, fetch_buf);

  // Read back via read(MemoryBlock&) - exercises the cross-page alloc path on
  // 4K hosts and the writable-pool snapshot path on large-page hosts.
  {
    IndexStorage::MemoryBlock mb;
    EXPECT_EQ(kWriteLen, seg->read(kWriteOffset, mb, kWriteLen));
    EXPECT_EQ(0, std::memcmp(write_data.data(), mb.data(), kWriteLen));
  }

  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ImmutableReadPinsWritablePageWithoutCopy) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("immutable_read_seg", 8192));
  auto segment = storage->get("immutable_read_seg");
  ASSERT_TRUE(segment);
  const size_t page_offset = segment->data_offset() % ailego::kVectorPageSize;
  const size_t offset = page_offset + 256 <= ailego::kVectorPageSize
                            ? 0
                            : ailego::kVectorPageSize - page_offset;
  const std::string expected = "immutable-vector-bytes";
  ASSERT_EQ(expected.size(),
            segment->write(offset, expected.data(), expected.size()));

  IndexStorage::MemoryBlock snapshot;
  ASSERT_EQ(expected.size(), segment->read(offset, snapshot, expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_REUSABLE_SCRATCH, snapshot.type_);

  IndexStorage::MemoryBlock pinned;
  ASSERT_EQ(expected.size(),
            segment->read_immutable(offset, pinned, expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, pinned.type_);
  EXPECT_TRUE(pinned.buffer_pool_handle_owner_);
  EXPECT_EQ(expected, std::string(static_cast<const char *>(pinned.data()),
                                  expected.size()));

  IndexStorage::MemoryBlock borrowed;
  ASSERT_EQ(expected.size(), segment->read_borrowed_immutable(offset, borrowed,
                                                              expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, borrowed.type_);
  EXPECT_TRUE(borrowed.buffer_pool_handle_owner_);

  borrowed.reset();
  pinned.reset();
  snapshot.reset();
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ImmutableReadCopiesCrossPageRange) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  const size_t page_size = ailego::kVectorPageSize;
  ASSERT_EQ(0, storage->append("immutable_cross_page", 3 * page_size));
  auto segment = storage->get("immutable_cross_page");
  ASSERT_TRUE(segment);

  const size_t aligned_offset =
      (page_size - segment->data_offset() % page_size) % page_size;
  const size_t offset = aligned_offset + page_size - 128;
  std::vector<char> expected(3072);
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<char>((i * 17 + 11) % 251);
  }
  ASSERT_EQ(expected.size(),
            segment->write(offset, expected.data(), expected.size()));

  IndexStorage::MemoryBlock snapshot;
  ASSERT_EQ(expected.size(),
            segment->read_immutable(offset, snapshot, expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_REUSABLE_SCRATCH, snapshot.type_);
  EXPECT_EQ(0, std::memcmp(expected.data(), snapshot.data(), expected.size()));
  snapshot.reset();
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ImmutableFallbackPreservesUnflushedPrefix) {
  auto &memory_pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory_pool.init(256UL << 20));
  size_t metadata_charge = 0;
  AILEGO_DEFER([&] {
    memory_pool.release_metadata(metadata_charge);
    EXPECT_EQ(0, memory_pool.init(64UL << 20));
  });
  auto storage = open_writable();
  ASSERT_TRUE(storage);
  const size_t page_size = ailego::kVectorPageSize;
  ASSERT_EQ(0, storage->append("dirty_fallback", 3 * page_size));
  auto segment = storage->get("dirty_fallback");
  ASSERT_TRUE(segment);
  ASSERT_EQ(3 * page_size, segment->resize(3 * page_size));
  ASSERT_EQ(0, storage->flush());

  const size_t aligned_offset =
      (page_size - segment->data_offset() % page_size) % page_size;
  const size_t offset = aligned_offset + page_size - 64;
  const std::string changed(64, 'Z');
  ASSERT_EQ(changed.size(),
            segment->write(offset, changed.data(), changed.size()));
  IndexStorage::MemoryBlock pin;
  ASSERT_EQ(changed.size(),
            segment->read_immutable(offset, pin, changed.size()));

  // Only the first page is dirty/resident. Exhaust page-admission capacity,
  // but retain honest workspace for the owned result and O_DIRECT bounce.
  auto vec_pool = storage->vec_buffer_pool();
  ASSERT_TRUE(vec_pool);
  const size_t cold_page = (segment->data_offset() + offset + 64) / page_size;
  ASSERT_FALSE(vec_pool->is_page_resident(cold_page));
  ASSERT_GT(memory_pool.page_admission_reserve(), 3 * page_size);
  ASSERT_GT(memory_pool.available(), 3 * page_size);
  const size_t pressure = memory_pool.available() - 3 * page_size;
  ASSERT_TRUE(memory_pool.try_charge_metadata(pressure));
  metadata_charge = pressure;
  ASSERT_TRUE(memory_pool.is_page_full());

  IndexStorage::MemoryBlock result;
  ASSERT_EQ(128u, segment->read_immutable(offset, result, 128));
  EXPECT_EQ(changed, std::string(static_cast<const char *>(result.data()), 64));
  EXPECT_EQ(std::string(64, '\0'),
            std::string(static_cast<const char *>(result.data()) + 64, 64));
  EXPECT_FALSE(vec_pool->is_page_resident(cold_page));
}

TEST_F(BufferStorageWriteTest, ImmutableBatchReadUsesWritableCache) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);
  const size_t page_size = ailego::kVectorPageSize;
  ASSERT_EQ(0, storage->append("immutable_batch", 3 * page_size));
  auto segment = storage->get("immutable_batch");
  ASSERT_TRUE(segment);

  EXPECT_FALSE(segment->prefer_borrowed_batch_for(
      std::max<size_t>(1, page_size / 8) - 1));
  EXPECT_TRUE(
      segment->prefer_borrowed_batch_for(std::max<size_t>(1, page_size / 8)));

  std::vector<char> payload(3 * page_size);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>((i * 31 + 7) % 251);
  }
  ASSERT_EQ(payload.size(), segment->write(0, payload.data(), payload.size()));

  const size_t aligned_offset =
      (page_size - segment->data_offset() % page_size) % page_size;
  const size_t cross_offset = aligned_offset + page_size - 64;
  IndexStorage::MemoryBlock blocks[2];
  IndexStorage::Segment::BorrowedRead reads[] = {
      {segment.get(), aligned_offset, 128, &blocks[0]},
      {segment.get(), cross_offset, 128, &blocks[1]},
  };
  ASSERT_TRUE(segment->read_borrowed_batch_immutable(reads, 2));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, blocks[0].type_);
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, blocks[1].type_);
  EXPECT_EQ(0, std::memcmp(payload.data() + aligned_offset, blocks[0].data(),
                           reads[0].length));
  EXPECT_EQ(0, std::memcmp(payload.data() + cross_offset, blocks[1].data(),
                           reads[1].length));
  blocks[0].reset();
  blocks[1].reset();
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest,
       SharedBatchArenaLeaseRejectsCallerWritableReuse) {
  ReusableReadScratch scratch;
  using Block = IndexStorage::MemoryBlock;
  auto allocate_shared = [] {
    auto arena = std::make_shared<std::vector<char>>(256, 's');
    return Block::MakeSharedView(arena->data(), arena);
  };
  auto allocate_owned = [] { return Block::AllocateOwned(256, 64); };

  // Dedicated kSharedSliceArena: bounds checks, slice copy sharing, and
  // ScratchLease::reusable() == false even when only one slice remains.
  const void *arena_base = nullptr;
  Block last_slice;
  {
    auto arena = scratch.acquire_slice_arena(256, 1, allocate_shared);
    ASSERT_NE(nullptr, arena.data());
    arena_base = arena.data();
    EXPECT_EQ(nullptr, arena.slice(256, 1).data());
    EXPECT_EQ(nullptr, arena.slice(200, 57).data());

    Block first = arena.slice(0, 64);
    Block second = arena.slice(65, 17);
    ASSERT_EQ(Block::MBT_SHARED_SCRATCH, first.type_);
    ASSERT_EQ(Block::MBT_SHARED_SCRATCH, second.type_);
    ASSERT_EQ(static_cast<const char *>(arena_base) + 65, second.data());
    last_slice = second;
    EXPECT_EQ(second.data(), last_slice.data());
    first.reset();
    second.reset();
  }
  // Root arena and all other slices are gone; last_slice is now the sole
  // reader on the pooled kSharedSliceArena slot and must still reject reuse.
  EXPECT_FALSE(last_slice.can_reuse_scratch(17, /*alignment=*/0));
  EXPECT_FALSE(last_slice.can_reuse_scratch(256, /*alignment=*/0));
  EXPECT_EQ('s', static_cast<const char *>(last_slice.data())[16]);
  last_slice.reset();

  // Releasing the last slice makes the kSharedSliceArena slot reusable for the
  // next batch.
  {
    auto reused = scratch.acquire_slice_arena(256, 1, allocate_shared);
    EXPECT_EQ(arena_base, reused.data());
  }

  // Exclusive shared-copy whole buffer (used by >=2-page BufferReadStorage
  // reads) allows in-place reuse when sole reader and rejects reuse while a
  // shared copy is alive.
  {
    Block exclusive_shared =
        scratch.acquire(256, 1, /*deep_copy=*/false, allocate_shared);
    ASSERT_EQ(Block::MBT_REUSABLE_SCRATCH, exclusive_shared.type_);
    EXPECT_TRUE(exclusive_shared.can_reuse_scratch(256, /*alignment=*/0));
    Block alias = exclusive_shared;
    EXPECT_EQ(exclusive_shared.data(), alias.data());
    EXPECT_FALSE(exclusive_shared.can_reuse_scratch(256, /*alignment=*/0));
    alias.reset();
    EXPECT_TRUE(exclusive_shared.can_reuse_scratch(256, /*alignment=*/0));
  }

  // Exclusive deep-copy whole buffer keeps caller reuse.
  {
    Block exclusive =
        scratch.acquire(256, 64, /*deep_copy=*/true, allocate_owned);
    ASSERT_EQ(Block::MBT_REUSABLE_SCRATCH, exclusive.type_);
    EXPECT_TRUE(exclusive.can_reuse_scratch(128, /*alignment=*/0));
    EXPECT_TRUE(exclusive.can_reuse_scratch(256, /*alignment=*/64));
  }
}

void BufferStorageWriteTest::check_resident_batch_budget(bool mixed) {
  constexpr size_t kCount = 65;
  const size_t page = ailego::kVectorPageSize;
  const size_t length = std::min<size_t>(8192, page);
  std::vector<char> payload((kCount + 2) * page);
  for (size_t i = 0; i < payload.size(); ++i)
    payload[i] = static_cast<char>((i / page * 31 + i) % 251);
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg", payload.size()));
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    ASSERT_EQ(payload.size(),
              segment->write(0, payload.data(), payload.size()));
    ASSERT_EQ(0, storage->close());
  }

  // HNSW prune uses the writable immutable entry; read-only callers use the
  // ordinary batch entry. Neither should require a full-batch copy buffer.
  for (bool writable : {false, true}) {
    SCOPED_TRACE(writable);
    auto storage = writable ? open_writable() : open_read_only();
    ASSERT_TRUE(storage);
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    const size_t first = (page - segment->data_offset() % page) % page;
    std::vector<IndexStorage::MemoryBlock> pins(kCount + 1), blocks(kCount);
    std::vector<IndexStorage::Segment::BorrowedRead> reads;
    for (size_t i = 0; i < pins.size(); ++i) {
      ASSERT_EQ(length, segment->read_borrowed_immutable(first + i * page,
                                                         pins[i], length));
      ASSERT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, pins[i].type_);
      if (i < kCount)
        reads.emplace_back(segment.get(), first + i * page, length, &blocks[i]);
    }
    if (mixed) {
      reads.back().offset += page - 64;
      reads.back().length = 128;
    }
    auto read_batch = [&](IndexStorage::Segment::BorrowedRead *requests,
                          size_t count) {
      return writable ? segment->read_borrowed_batch_immutable(requests, count)
                      : segment->read_borrowed_batch(requests, count);
    };
    auto &memory = ailego::PoolPayloadBudget::get_instance();
    constexpr size_t kSlack = 64UL << 10;
    ASSERT_GT(memory.available(), kSlack);
    const size_t pressure = memory.available() - kSlack;
    ASSERT_TRUE(memory.try_charge_external(pressure));
    AILEGO_DEFER([&] { memory.release_external(pressure); });

    // Establish that the same reads fit scalar and in small batches first.
    for (const auto &request : reads) {
      IndexStorage::MemoryBlock scalar;
      ASSERT_EQ(request.length, segment->read_borrowed_immutable(
                                    request.offset, scalar, request.length));
    }
    for (size_t begin = 0; begin < kCount; begin += 32)
      ASSERT_TRUE(read_batch(reads.data() + begin,
                             std::min<size_t>(32, kCount - begin)));
    const size_t before = memory.available();
    for (size_t count : {size_t{33}, size_t{64}, kCount}) {
      if (mixed && count != kCount) continue;
      ASSERT_TRUE(read_batch(reads.data(), count))
          << "count=" << count << " error=" << segment->read_error();
      for (size_t i = 0; i < count; ++i) {
        ASSERT_NE(nullptr, blocks[i].data());
        EXPECT_EQ(0, std::memcmp(payload.data() + reads[i].offset,
                                 blocks[i].data(), reads[i].length));
      }
    }
    if (!mixed) {
      EXPECT_EQ(before, memory.available());
      // Repeated output handles may alias across the 32-request boundary.
      IndexStorage::MemoryBlock alias;
      auto aliased = reads;
      for (auto &request : aliased) request.block = &alias;
      ASSERT_TRUE(read_batch(aliased.data(), aliased.size()));
      EXPECT_EQ(0, std::memcmp(payload.data() + reads.back().offset,
                               alias.data(), reads.back().length));
      alias.reset();
    }
    {
      const size_t remaining = memory.available();
      ASSERT_TRUE(memory.try_charge_external(remaining));
      AILEGO_DEFER([&] { memory.release_external(remaining); });
      if (mixed) {
        // Real output allocation failure must still report NoMemory and
        // release all earlier scalar results after the optional retry.
        reads.back().offset = first + page - 64;
        reads.back().length = page;
        EXPECT_FALSE(read_batch(reads.data(), reads.size()));
        EXPECT_EQ(IndexError_NoMemory, segment->read_error());
        for (const auto &block : blocks) EXPECT_EQ(nullptr, block.data());
      } else {
        // Fully resident results need no budget for descriptors or an arena.
        EXPECT_TRUE(read_batch(reads.data(), reads.size()));
      }
    }
    // A late invalid request must release any results produced by earlier
    // resident chunks before falling back to the general validation path.
    reads.back().offset = segment->data_size() + 1;
    EXPECT_FALSE(read_batch(reads.data(), reads.size()));
    for (const auto &block : blocks) EXPECT_EQ(nullptr, block.data());
    pins.clear();
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(BufferStorageWriteTest, ResidentBatchOver32NeedsNoScratchBudget) {
  check_resident_batch_budget(false);
}

TEST_F(BufferStorageWriteTest, MixedBatchFallsBackWhenOptionalArenaDoesNotFit) {
  check_resident_batch_budget(true);
}

TEST_F(BufferStorageWriteTest, ReadOnlyBatchFallsBackWhenPinsExceedBudget) {
  constexpr size_t kSegmentBytes = 68UL * 1024UL * 1024UL;
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("batch_pressure", kSegmentBytes));
    auto segment = storage->get("batch_pressure");
    ASSERT_TRUE(segment);
    const char marker = 'Z';
    ASSERT_EQ(1U, segment->write(kSegmentBytes - 1, &marker, 1));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("batch_pressure");
  ASSERT_TRUE(segment);

  const size_t page_size = ailego::kVectorPageSize;
  const size_t first =
      (page_size - segment->data_offset() % page_size) % page_size;
  const size_t count = (segment->data_size() - first) / page_size;
  ASSERT_GT(count * page_size, 64UL * 1024UL * 1024UL);

  // Repeat the final (necessarily cold) page to verify fallback is deduplicated
  // by page rather than issued once per vector occurrence.
  constexpr size_t kDuplicateTailReads = 2;
  std::vector<IndexStorage::MemoryBlock> blocks(count + kDuplicateTailReads);
  std::vector<IndexStorage::Segment::BorrowedRead> reads;
  reads.reserve(blocks.size());
  for (size_t i = 0; i < count; ++i) {
    reads.emplace_back(segment.get(), first + i * page_size, 1, &blocks[i]);
  }
  for (size_t i = 0; i < kDuplicateTailReads; ++i) {
    reads.emplace_back(segment.get(), first + (count - 1) * page_size, 1,
                       &blocks[count + i]);
  }

  auto pool = storage->vec_buffer_pool();
  ASSERT_TRUE(pool);
  const auto before = pool->stats();
  ASSERT_TRUE(
      segment->read_borrowed_batch_immutable(reads.data(), reads.size()));
  size_t cached_unique = 0;
  size_t bypassed_unique = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &block = blocks[i];
    if (block.type_ == IndexStorage::MemoryBlock::MBT_BUFFERPOOL) {
      ++cached_unique;
    } else {
      EXPECT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, block.type_);
      ++bypassed_unique;
    }
    ASSERT_NE(nullptr, block.data());
    EXPECT_EQ(0, *static_cast<const unsigned char *>(block.data()));
  }
  EXPECT_GT(cached_unique, 0U);
  EXPECT_GT(bypassed_unique, 0U);
  for (size_t i = 0; i < kDuplicateTailReads; ++i) {
    EXPECT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH,
              blocks[count + i].type_);
    ASSERT_NE(nullptr, blocks[count + i].data());
    EXPECT_EQ(0, *static_cast<const unsigned char *>(blocks[count + i].data()));
  }
  const auto after = pool->stats();
  EXPECT_EQ(bypassed_unique, after.bypass_reads - before.bypass_reads);
  blocks.clear();
  EXPECT_EQ(0, storage->close());
}

void BufferStorageWriteTest::check_shared_cache_reserve(size_t capacity) {
  auto &memory_pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory_pool.init(capacity));
  size_t metadata_charge = 0;
  AILEGO_DEFER([&] {
    memory_pool.release_metadata(metadata_charge);
    EXPECT_EQ(0, memory_pool.init(64UL << 20));
  });
  constexpr size_t kSegmentBytes = 64UL * 1024UL * 1024UL;
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("batch_reserve", kSegmentBytes));
    auto segment = storage->get("batch_reserve");
    ASSERT_TRUE(segment);
    const char marker = 'R';
    ASSERT_EQ(1U, segment->write(kSegmentBytes - 1, &marker, 1));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("batch_reserve");
  ASSERT_TRUE(segment);

  const size_t page_size = ailego::kVectorPageSize;
  const size_t first =
      (page_size - segment->data_offset() % page_size) % page_size;
  // Use the pool's real reserve policy, which is disabled for tiny pools.
  // Metadata pressure keeps this physically small without consuming the
  // headroom reserved specifically for non-page workspaces.
  ASSERT_GT(memory_pool.available(), 64UL << 20);
  const size_t pressure = memory_pool.available() - (64UL << 20);
  ASSERT_TRUE(memory_pool.try_charge_metadata(pressure));
  metadata_charge = pressure;
  const size_t shared_reserve = memory_pool.page_admission_reserve();
  const size_t available_before = memory_pool.available();
  ASSERT_GT(shared_reserve, page_size);
  ASSERT_GT(available_before, shared_reserve);
  // Request substantially more pages than page admission permits. A one-page
  // excess combined with a one-page tolerance cannot detect a missing reserve.
  const size_t count = (available_before - shared_reserve / 2) / page_size + 1;
  ASSERT_LT(first + count * page_size, segment->data_size());

  std::vector<IndexStorage::MemoryBlock> blocks(count);
  std::vector<IndexStorage::Segment::BorrowedRead> reads;
  reads.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    reads.emplace_back(segment.get(), first + i * page_size, 1, &blocks[i]);
  }

  const auto before = ailego::MemoryLimitPool::get_instance().stats();
  ASSERT_TRUE(
      segment->read_borrowed_batch_immutable(reads.data(), reads.size()));
  const auto after = ailego::MemoryLimitPool::get_instance().stats();
  SCOPED_TRACE(::testing::Message()
               << "pages=" << count << " reserve=" << shared_reserve
               << " available=" << available_before << "->"
               << memory_pool.available()
               << " metadata=" << before.metadata_used << "->"
               << after.metadata_used << " queue=" << before.queue_metadata_used
               << "->" << after.queue_metadata_used << " slab_headers="
               << before.slab_header_bytes << "->" << after.slab_header_bytes
               << " external=" << before.external_used << "->"
               << after.external_used);
  const size_t external = after.external_used;
  const size_t remaining_reserve =
      shared_reserve > external ? shared_reserve - external : 0;
  const size_t allocator_before =
      before.queue_metadata_used + before.slab_header_bytes;
  const size_t allocator_after =
      after.queue_metadata_used + after.slab_header_bytes;
  const size_t allocator_growth =
      allocator_after - std::min(allocator_after, allocator_before);
  // New queue mappings and slab headers are non-page consumers too. Account
  // for their measured growth rather than attributing it to cached pages.
  EXPECT_GT(remaining_reserve, 0u);
  const size_t available_after =
      after.pool_size - std::min(after.pool_size, after.used);
  RecordProperty("shared_reserve_bytes", std::to_string(shared_reserve));
  RecordProperty("allocator_growth_bytes", std::to_string(allocator_growth));
  RecordProperty("available_after_bytes", std::to_string(available_after));
  RecordProperty("external_after_bytes", std::to_string(external));
  EXPECT_GE(available_after + allocator_growth, remaining_reserve);
  EXPECT_LE(after.used, after.pool_size);
  blocks.clear();
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ReadOnlyBatchPreservesSharedCacheReserve) {
  check_shared_cache_reserve(256UL << 20);
}

// Writable reads own independent snapshots and release them with each block.
TEST_F(BufferStorageWriteTest,
       CR_WritableMemoryBlockReadsKeepIndependentSnapshots) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("memory_block_seg", 8192));
  auto seg = storage->get("memory_block_seg");
  ASSERT_TRUE(seg);

  constexpr size_t kReadLen = 64;
  const size_t data_offset_in_page =
      seg->data_offset() % ailego::kVectorPageSize;
  const size_t read_offset =
      (ailego::kVectorPageSize - data_offset_in_page) % ailego::kVectorPageSize;
  ASSERT_LE(read_offset + kReadLen, seg->capacity());

  std::vector<char> expected(kReadLen, 'P');
  ASSERT_EQ(kReadLen,
            seg->write(read_offset, expected.data(), expected.size()));

  IndexStorage::MemoryBlock first;
  ASSERT_EQ(kReadLen, seg->read(read_offset, first, kReadLen));
  ASSERT_NE(nullptr, first.data());
  EXPECT_EQ(0, std::memcmp(expected.data(), first.data(), expected.size()));

  for (size_t i = 0; i < 128; ++i) {
    IndexStorage::MemoryBlock again;
    ASSERT_EQ(kReadLen, seg->read(read_offset, again, kReadLen));
    EXPECT_NE(first.data(), again.data());
    EXPECT_EQ(0, std::memcmp(expected.data(), again.data(), expected.size()));
    EXPECT_EQ(0, std::memcmp(expected.data(), first.data(), expected.size()));
  }

  EXPECT_EQ(0, storage->close());
}

// Dirty flag race: write() after flush_index() must re-set the dirty flag.
// If the write lands between CAS(dirty, false) and the end of flush,
// the next flush must still persist it. Verified by close→reopen→read.
TEST_F(BufferStorageWriteTest, CR_DirtyFlagNotLostAfterFlush) {
  std::string early_data = "early";
  std::string late_data = "late_write_after_flush";

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);

    // Write and flush
    EXPECT_EQ(early_data.size(),
              seg->write(0, early_data.data(), early_data.size()));
    EXPECT_EQ(0, storage->flush());

    // Write again AFTER flush - dirty flag must be re-set
    EXPECT_EQ(late_data.size(),
              seg->write(100, late_data.data(), late_data.size()));
    // Close without explicit flush (close_index will flush)
    EXPECT_EQ(0, storage->close());
  }

  // Reopen and verify the late write persisted
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);

    std::vector<char> buf(late_data.size());
    EXPECT_EQ(late_data.size(), seg->fetch(100, buf.data(), buf.size()));
    EXPECT_EQ(late_data, std::string(buf.data(), buf.size()));
    EXPECT_EQ(0, storage->close());
  }
}

// Stress test: Concurrent flush + write interleaving to expose dirty flag
// races. All writes that return successfully MUST be visible after final
// close+reopen.
TEST_F(BufferStorageWriteTest, CR_ConcurrentFlushWriteDirtyFlagStress) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 65536));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  // Track the highest offset+len successfully written
  std::atomic<size_t> max_committed_end{0};
  std::atomic<bool> stop{false};

  // Writer: writes sequentially increasing offsets
  std::thread writer([&]() {
    char pattern[64];
    std::memset(pattern, 'P', sizeof(pattern));
    for (int i = 0; i < 500 && !stop.load(std::memory_order_relaxed); ++i) {
      size_t offset = i * 64;
      if (offset + 64 > 65536) break;
      if (seg->write(offset, pattern, 64) == 64) {
        // Update max committed end
        size_t end = offset + 64;
        size_t cur = max_committed_end.load(std::memory_order_relaxed);
        while (end > cur) {
          if (max_committed_end.compare_exchange_weak(
                  cur, end, std::memory_order_relaxed)) {
            break;
          }
        }
      }
    }
  });

  // Flusher: repeatedly flushes to trigger the CAS(dirty, false) path
  std::thread flusher([&]() {
    for (int i = 0; i < 50; ++i) {
      storage->flush();
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    stop.store(true);
  });

  writer.join();
  flusher.join();

  size_t final_data_size = seg->data_size();
  EXPECT_GE(final_data_size, max_committed_end.load());
  EXPECT_EQ(0, storage->close());
}

// Pointer stability after append: WrappedSegment obtained BEFORE a new
// append must still work correctly AFTER the append (unordered_map address
// stability guarantee). This tests the fix for reserve()-based invalidation.
TEST_F(BufferStorageWriteTest, CR_PointerStabilityAcrossAppend) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg_first", 4096));
  auto seg_first = storage->get("seg_first");
  ASSERT_TRUE(seg_first);

  // Write initial data
  std::string initial = "before_append";
  EXPECT_EQ(initial.size(),
            seg_first->write(0, initial.data(), initial.size()));

  // Append many more segments (may trigger internal rehash/resize)
  for (int i = 0; i < 20; ++i) {
    ASSERT_EQ(0, storage->append("new_seg_" + std::to_string(i), 4096));
  }

  // The original segment handle must still be valid and writable
  std::string after = "_after_appends";
  EXPECT_EQ(after.size(),
            seg_first->write(initial.size(), after.data(), after.size()));

  // Verify full data
  std::string expected = initial + after;
  std::vector<char> buf(expected.size());
  EXPECT_EQ(expected.size(), seg_first->fetch(0, buf.data(), buf.size()));
  EXPECT_EQ(expected, std::string(buf.data(), buf.size()));

  EXPECT_EQ(0, storage->close());
}

// update_data_crc concurrent with write: CRC update must be serialized
// with data_size changes via meta_mtx_. Invariant verified post-quiescence.
TEST_F(BufferStorageWriteTest, CR_ConcurrentWriteAndCrcUpdate) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);

  ASSERT_EQ(0, storage->append("seg1", 8192));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);
  const size_t cap = seg->capacity();

  std::atomic<bool> stop{false};
  std::atomic<int> write_failures{0};

  // Writer thread
  std::thread writer([&]() {
    char buf[128];
    std::memset(buf, 'X', sizeof(buf));
    for (int i = 0; i < 500 && !stop.load(std::memory_order_relaxed); ++i) {
      size_t offset = (i * 128) % (cap - 128);
      if (seg->write(offset, buf, sizeof(buf)) != sizeof(buf)) {
        write_failures.fetch_add(1);
      }
    }
  });

  // CRC updater thread: concurrently updates CRC
  std::thread crc_updater([&]() {
    for (int i = 0; i < 500 && !stop.load(std::memory_order_relaxed); ++i) {
      seg->update_data_crc(static_cast<uint32_t>(i));
    }
    stop.store(true);
  });

  writer.join();
  crc_updater.join();

  EXPECT_EQ(0, write_failures.load());
  // After all threads stop, invariant must hold
  EXPECT_EQ(cap, seg->data_size() + seg->padding_size());
  // CRC should have been updated (last writer wins)
  // Just verify it doesn't crash and the value is readable
  (void)seg->data_crc();
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, CR_ConcurrentSamePageReadSeesWholeWrite) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->append("seg1", 2 * ailego::kVectorPageSize));
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);

  constexpr size_t kPayloadSize = 256;
  const size_t page_offset = seg->data_offset() % ailego::kVectorPageSize;
  const size_t offset = page_offset + kPayloadSize <= ailego::kVectorPageSize
                            ? 0
                            : ailego::kVectorPageSize - page_offset;
  std::vector<char> pattern_a(kPayloadSize, static_cast<char>(0x55));
  std::vector<char> pattern_b(kPayloadSize, static_cast<char>(0xAA));
  ASSERT_EQ(kPayloadSize,
            seg->write(offset, pattern_a.data(), pattern_a.size()));

  std::atomic<bool> start{false};
  std::atomic<bool> failed{false};
  std::thread writer([&] {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (size_t i = 0; i < 10000; ++i) {
      const auto &pattern = (i & 1U) == 0 ? pattern_b : pattern_a;
      if (seg->write(offset, pattern.data(), pattern.size()) != kPayloadSize) {
        failed.store(true, std::memory_order_release);
        return;
      }
    }
  });
  std::thread reader([&] {
    std::vector<char> observed(kPayloadSize);
    start.store(true, std::memory_order_release);
    for (size_t i = 0; i < 10000; ++i) {
      IndexStorage::MemoryBlock snapshot;
      const size_t read =
          (i & 1U) == 0 ? seg->fetch(offset, observed.data(), observed.size())
                        : seg->read(offset, snapshot, observed.size());
      if ((i & 1U) != 0 && read == kPayloadSize)
        std::memcpy(observed.data(), snapshot.data(), observed.size());
      if (read != kPayloadSize ||
          (observed != pattern_a && observed != pattern_b)) {
        failed.store(true, std::memory_order_release);
        return;
      }
    }
  });
  writer.join();
  reader.join();
  EXPECT_FALSE(failed.load(std::memory_order_acquire));
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ConcurrentMutableBatchSeesWholePageWrite) {
  auto storage = open_writable();
  ASSERT_TRUE(storage);
  const size_t page_size = ailego::kVectorPageSize;
  ASSERT_EQ(0, storage->append("seg", 3 * page_size));
  auto segment = storage->get("seg");
  ASSERT_TRUE(segment);
  ASSERT_TRUE(storage->vec_buffer_pool()->cache_enabled());

  const size_t length = page_size / 2;
  const size_t offset =
      (page_size - segment->data_offset() % page_size) % page_size + page_size -
      length;
  const std::vector<char> pattern_a(length, '\x55');
  const std::vector<char> pattern_b(length, '\x2a');
  const std::string next_page(128, 't');
  ASSERT_EQ(length, segment->write(offset, pattern_a.data(), length));
  ASSERT_EQ(next_page.size(), segment->write(offset + length, next_page.data(),
                                             next_page.size()));

  std::atomic<bool> start{false};
  std::atomic<bool> stop{false};
  std::atomic<size_t> writes{0};
  std::atomic<size_t> write_failures{0};
  std::thread writer([&] {
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (size_t i = 0; !stop.load(std::memory_order_acquire); ++i) {
      const auto &pattern = (i & 1U) == 0 ? pattern_b : pattern_a;
      // All three write APIs protect a same-page update with the page latch.
      bool ok;
      if (i % 3 == 0) {
        ok = segment->write(offset, pattern.data(), length) == length;
      } else {
        const IndexStorage::SegmentData fragments[] = {
            {offset, length / 2, pattern.data()},
            {offset + length / 2, length / 2, pattern.data() + length / 2},
        };
        if (i % 3 == 1) {
          ok = segment->write_batch(fragments, 2);
        } else {
          std::unique_ptr<IndexStorage::Segment::PreparedWrite> prepared;
          ok = segment->prepare_write_batch(fragments, 2, &prepared) == 0 &&
               prepared != nullptr;
          if (ok) prepared->commit();
        }
      }
      if (!ok) {
        write_failures.fetch_add(1, std::memory_order_relaxed);
        break;
      }
      writes.fetch_add(1, std::memory_order_release);
    }
  });

  start.store(true, std::memory_order_release);
  while (writes.load(std::memory_order_acquire) < 3 &&
         write_failures.load(std::memory_order_relaxed) == 0)
    std::this_thread::yield();
  size_t read_failures = 0;
  size_t torn_snapshots = 0;
  size_t inconsistent_fragments = 0;
  for (size_t i = 0; i < 20000; ++i) {
    IndexStorage::MemoryBlock blocks[4];
    // Overlapping requests share a resident page and must be scattered while
    // holding one read latch. The writer must not interleave their copies.
    IndexStorage::Segment::BorrowedRead reads[] = {
        {segment.get(), offset, length, &blocks[0]},
        {segment.get(), offset + 64, 128, &blocks[1]},
        {segment.get(), offset, length, &blocks[2]},
        {segment.get(), offset, length + next_page.size(), &blocks[3]},
    };
    if (!segment->read_borrowed_batch(reads, 4)) {
      ++read_failures;
      break;
    }
    if (std::memcmp(blocks[0].data(), pattern_a.data(), length) != 0 &&
        std::memcmp(blocks[0].data(), pattern_b.data(), length) != 0)
      ++torn_snapshots;
    if (std::memcmp(blocks[0].data(), blocks[2].data(), length) != 0 ||
        std::memcmp(static_cast<const char *>(blocks[0].data()) + 64,
                    blocks[1].data(), 128) != 0 ||
        std::memcmp(blocks[0].data(), blocks[3].data(), length) != 0 ||
        std::memcmp(static_cast<const char *>(blocks[3].data()) + length,
                    next_page.data(), next_page.size()) != 0)
      ++inconsistent_fragments;
    if (torn_snapshots) break;
  }
  stop.store(true, std::memory_order_release);
  writer.join();
  EXPECT_GE(writes.load(std::memory_order_relaxed), 3U);
  EXPECT_EQ(0U, write_failures.load(std::memory_order_relaxed));
  EXPECT_EQ(0U, read_failures);
  EXPECT_EQ(0U, torn_snapshots);
  EXPECT_EQ(0U, inconsistent_fragments);
  EXPECT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, CR_MemoryBlockOutlivesReadOnlyStorage) {
  const std::string expected = "lifetime";
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    ASSERT_EQ(expected.size(), seg->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  IndexStorage::MemoryBlock block;
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    ASSERT_EQ(expected.size(), seg->read(0, block, expected.size()));
    ASSERT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);
    ASSERT_EQ(0, storage->close());
    seg.reset();
    storage.reset();
    EXPECT_EQ(0, std::memcmp(expected.data(), block.data(), expected.size()));
  }
  block.reset();
}

TEST_F(BufferStorageWriteTest, CR_BorrowedReadOwnsItsPinnedPage) {
  const std::string expected = "borrowed";
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    ASSERT_EQ(expected.size(), seg->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto seg = storage->get("seg1");
  ASSERT_TRUE(seg);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(expected.size(), seg->read_borrowed(0, block, expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);
  EXPECT_NE(nullptr, block.buffer_pool_handle_owner_);
  EXPECT_NE(nullptr, block.buffer_pool_handle_);
  EXPECT_EQ(0, std::memcmp(expected.data(), block.data(), expected.size()));

  block.reset();
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, BorrowedReadUsesOneColdPageLoadSequence) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(256UL << 20));
  size_t metadata_charge = 0;
  AILEGO_DEFER([&] {
    pool.release_metadata(metadata_charge);
    EXPECT_EQ(0, pool.init(64UL << 20));
  });
  const std::string expected = "borrowed pressure fallback";
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", 4096));
    auto segment = storage->get("seg1");
    ASSERT_TRUE(segment);
    ASSERT_EQ(expected.size(),
              segment->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("seg1");
  ASSERT_TRUE(segment);

  const size_t workspace = 2 * ailego::kVectorPageSize;
  ASSERT_GT(pool.page_admission_reserve(), workspace);
  ASSERT_GT(pool.available(), workspace);
  const size_t pressure = pool.available() - workspace;
  ASSERT_TRUE(pool.try_charge_metadata(pressure));
  metadata_charge = pressure;
  ASSERT_TRUE(pool.is_page_full());
  const uint64_t high_watermark_hits_before = pool.stats().high_watermark_hits;

  IndexStorage::MemoryBlock block;
  ASSERT_EQ(expected.size(), segment->read_borrowed(0, block, expected.size()));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_REUSABLE_SCRATCH, block.type_);
  EXPECT_EQ(0, std::memcmp(expected.data(), block.data(), expected.size()));
  // get_single_page() performs one initial attempt plus at most 50 retries.
  EXPECT_LE(pool.stats().high_watermark_hits - high_watermark_hits_before, 51u);

  // Borrowed blocks do not own the handle: release before closing storage.
  block.reset();
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, ReadOnlyPrefetchPreservesCachePriority) {
  const size_t page_size = ailego::kVectorPageSize;
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("hot", 3 * page_size));
    auto segment = storage->get("hot");
    ASSERT_TRUE(segment);
    ASSERT_EQ(3 * page_size, segment->resize(3 * page_size));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("hot");
  ASSERT_TRUE(segment);
  auto pool = storage->vec_buffer_pool();
  ASSERT_TRUE(pool);

  const size_t first_page = segment->data_offset() / page_size;
  segment->prefetch(0, 1, IndexStorage::Segment::CachePriority::kHigh);
  EXPECT_TRUE(pool->is_page_resident(first_page));
  EXPECT_EQ(ailego::VecBufferPool::kHighPriority,
            pool->page_table_.eviction_priority(first_page));

  // A later, colder hint must not demote an already protected page.
  segment->prefetch(0, 1, IndexStorage::Segment::CachePriority::kNormal);
  EXPECT_EQ(ailego::VecBufferPool::kHighPriority,
            pool->page_table_.eviction_priority(first_page));

  const size_t second_page_offset =
      page_size - (segment->data_offset() % page_size);
  const size_t second_page =
      (segment->data_offset() + second_page_offset) / page_size;
  segment->prefetch(second_page_offset, 1,
                    IndexStorage::Segment::CachePriority::kNormal);
  EXPECT_TRUE(pool->is_page_resident(second_page));
  EXPECT_EQ(ailego::VecBufferPool::kNormalPriority,
            pool->page_table_.eviction_priority(second_page));

  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, BatchBorrowedReadAcrossSegments) {
  const size_t page_size = ailego::kVectorPageSize;
  std::vector<char> payload_a(3 * page_size);
  std::vector<char> payload_b(2 * page_size);
  for (size_t i = 0; i < payload_a.size(); ++i) {
    payload_a[i] = static_cast<char>((i * 17 + 3) % 251);
  }
  for (size_t i = 0; i < payload_b.size(); ++i) {
    payload_b[i] = static_cast<char>((i * 29 + 11) % 251);
  }

  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg_a", payload_a.size()));
    ASSERT_EQ(0, storage->append("seg_b", payload_b.size()));
    auto seg_a = storage->get("seg_a");
    auto seg_b = storage->get("seg_b");
    ASSERT_TRUE(seg_a);
    ASSERT_TRUE(seg_b);
    ASSERT_EQ(payload_a.size(),
              seg_a->write(0, payload_a.data(), payload_a.size()));
    ASSERT_EQ(payload_b.size(),
              seg_b->write(0, payload_b.data(), payload_b.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto seg_a = storage->get("seg_a");
  auto seg_b = storage->get("seg_b");
  ASSERT_TRUE(seg_a);
  ASSERT_TRUE(seg_b);

  const size_t a_page_aligned_offset =
      (page_size - seg_a->data_offset() % page_size) % page_size;
  const size_t a_cross_page_offset =
      (2 * page_size - 32 - seg_a->data_offset() % page_size) % page_size;
  const size_t b_page_aligned_offset =
      (page_size - seg_b->data_offset() % page_size) % page_size;
  ASSERT_LE(a_page_aligned_offset + 64, payload_a.size());
  ASSERT_LE(a_cross_page_offset + 128, payload_a.size());
  ASSERT_LE(b_page_aligned_offset + 96, payload_b.size());

  IndexStorage::MemoryBlock blocks[4];
  IndexStorage::Segment::BorrowedRead reads[] = {
      {seg_a.get(), a_page_aligned_offset, 64, &blocks[0]},
      {seg_a.get(), a_page_aligned_offset + 8, 32, &blocks[1]},
      {seg_a.get(), a_cross_page_offset, 128, &blocks[2]},
      {seg_b.get(), b_page_aligned_offset, 96, &blocks[3]},
  };
  ASSERT_TRUE(seg_a->read_borrowed_batch(reads, 4));

  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, blocks[0].type_);
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, blocks[1].type_);
  // Cross-page reads share ownership of the batch allocation.
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, blocks[2].type_);
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, blocks[3].type_);
  EXPECT_EQ(0, std::memcmp(payload_a.data() + a_page_aligned_offset,
                           blocks[0].data(), 64));
  EXPECT_EQ(0, std::memcmp(payload_a.data() + a_page_aligned_offset + 8,
                           blocks[1].data(), 32));
  EXPECT_EQ(0, std::memcmp(payload_a.data() + a_cross_page_offset,
                           blocks[2].data(), 128));
  EXPECT_EQ(0, std::memcmp(payload_b.data() + b_page_aligned_offset,
                           blocks[3].data(), 96));

  for (auto &block : blocks) {
    block.reset();
  }
  ASSERT_EQ(0, storage->close());
}

TEST_F(BufferStorageWriteTest, CR_ReadOnlyMetadataPressureFallsBackToBypass) {
  const std::string expected = "bypass";
  // A compact read-only page table must still exceed the metadata allowance.
  // The sparse segment's extent supplies pressure without resident data pages.
  const size_t segment_bytes = 16384 * ailego::kVectorPageSize;
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg1", segment_bytes));
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    ASSERT_EQ(expected.size(), seg->write(0, expected.data(), expected.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  auto &pool = ailego::PoolPayloadBudget::get_instance();
  AILEGO_DEFER([&] { EXPECT_EQ(0, pool.init(64UL * 1024UL * 1024UL)); });
  // Own the segment metadata slab and directory, while remaining far below
  // page-table admission. Bypass mode does not exempt this live metadata.
  const size_t metadata_budget =
      std::max<size_t>(2 * ailego::kVectorPageSize, 256UL << 10);
  ASSERT_LT(metadata_budget,
            ailego::VecBufferPool::metadata_bytes_for_page_count(
                segment_bytes / ailego::kVectorPageSize, false));
  ASSERT_EQ(0, pool.init(metadata_budget));
  {
    auto storage = open_read_only();
    ASSERT_TRUE(storage);
    ASSERT_NE(nullptr, storage->vec_buffer_pool());
    EXPECT_FALSE(storage->vec_buffer_pool()->cache_enabled());
    EXPECT_GE(storage->vec_buffer_pool()->file_descriptor(), 0);
    EXPECT_EQ(0u, pool.stats().metadata_used);
    auto seg = storage->get("seg1");
    ASSERT_TRUE(seg);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(expected.size(), seg->read(0, block, expected.size()));
    EXPECT_EQ(IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH, block.type_);
    EXPECT_EQ(0, std::memcmp(expected.data(), block.data(), expected.size()));
    EXPECT_EQ(0u, pool.stats().page_used);
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(BufferStorageWriteTest, BatchScratchResultsSurviveLaterBatches) {
  const size_t page_size = ailego::kVectorPageSize;
  std::vector<char> payload(6 * page_size);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>((i * 17 + i / page_size * 31) % 251);
  }
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg", payload.size()));
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    ASSERT_EQ(payload.size(),
              segment->write(0, payload.data(), payload.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }

  // Exercise both the read-only batch and writable immutable batch paths.
  for (bool immutable : {false, true}) {
    auto storage = immutable ? open_writable() : open_read_only();
    ASSERT_TRUE(storage);
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    const size_t offset =
        (2 * page_size - 32 - segment->data_offset() % page_size) % page_size;
    auto read_batch = [&](IndexStorage::Segment::BorrowedRead *reads,
                          size_t count) {
      return immutable ? segment->read_borrowed_batch_immutable(reads, count)
                       : segment->read_borrowed_batch(reads, count);
    };

    IndexStorage::MemoryBlock first[3];
    IndexStorage::Segment::BorrowedRead batch_a[] = {
        {segment.get(), offset, 128, &first[0]},
        {segment.get(), offset + page_size, 192, &first[1]},
        {segment.get(), offset + 2 * page_size, 65, &first[2]},
    };
    ASSERT_TRUE(read_batch(batch_a, 3));
    for (size_t i = 0; i < 3; ++i) {
      ASSERT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, first[i].type_);
      EXPECT_EQ(0U, reinterpret_cast<uintptr_t>(first[i].data()) %
                        AILEGO_CACHE_LINE_SIZE);
      EXPECT_EQ(0, std::memcmp(payload.data() + batch_a[i].offset,
                               first[i].data(), batch_a[i].length));
    }
    EXPECT_EQ(first[0].scratch_owner_, first[1].scratch_owner_);
    auto retained = first[0];
    IndexStorage::MemoryBlock assigned;
    assigned = first[1];
    auto moved = std::move(assigned);
    first[0].reset();
    first[1].reset();
    first[2].reset();

    // Reusing the same sized arena must not overwrite live copies from A.
    IndexStorage::MemoryBlock second[2];
    IndexStorage::Segment::BorrowedRead batch_b[] = {
        {segment.get(), offset + 2 * page_size, 128, &second[0]},
        {segment.get(), offset + 3 * page_size, 192, &second[1]},
    };
    ASSERT_TRUE(read_batch(batch_b, 2));
    EXPECT_NE(retained.scratch_owner_, second[0].scratch_owner_);
    EXPECT_EQ(0, std::memcmp(payload.data() + offset, retained.data(), 128));
    EXPECT_EQ(
        0, std::memcmp(payload.data() + offset + page_size, moved.data(), 192));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 2 * page_size,
                             second[0].data(), 128));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 3 * page_size,
                             second[1].data(), 192));

    // A growing batch must likewise leave all earlier results valid.
    IndexStorage::MemoryBlock larger;
    IndexStorage::Segment::BorrowedRead growth[] = {
        {segment.get(), offset + 2 * page_size, page_size + 256, &larger},
    };
    ASSERT_TRUE(read_batch(growth, 1));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset, retained.data(), 128));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 3 * page_size,
                             second[1].data(), 192));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 2 * page_size,
                             larger.data(), page_size + 256));

    // A second storage must own its scratch independently.
    auto other_storage = open_read_only();
    ASSERT_TRUE(other_storage);
    auto other_segment = other_storage->get("seg");
    ASSERT_TRUE(other_segment);
    IndexStorage::MemoryBlock other;
    IndexStorage::Segment::BorrowedRead cross_storage[] = {
        {other_segment.get(), offset + 3 * page_size, 128, &other},
    };
    ASSERT_TRUE(other_segment->read_borrowed_batch(cross_storage, 1));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset, retained.data(), 128));
    EXPECT_EQ(
        0, std::memcmp(payload.data() + offset + page_size, moved.data(), 192));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 2 * page_size,
                             larger.data(), page_size + 256));

    // The first read can use a cold, temporary arena. Repeated warm reads
    // may retain a bounded lease through storage close.
    auto &memory = ailego::PoolPayloadBudget::get_instance();
    const size_t charged = memory.external_used();
    other.reset();
    EXPECT_LE(memory.external_used(), charged);
    ASSERT_TRUE(other_segment->read_borrowed_batch(cross_storage, 1));
    const size_t warm_charge = memory.external_used();
    other.reset();
    ASSERT_TRUE(other_segment->read_borrowed_batch(cross_storage, 1));
    EXPECT_EQ(warm_charge, memory.external_used());
    ASSERT_EQ(0, other_storage->close());
    ASSERT_EQ(0, storage->close());
    EXPECT_EQ(0, std::memcmp(payload.data() + offset, retained.data(), 128));
    EXPECT_EQ(0, std::memcmp(payload.data() + offset + 3 * page_size,
                             other.data(), 128));
  }
}

TEST_F(BufferStorageWriteTest, BatchScratchResultsSurviveReadingThreadExit) {
  const size_t page_size = ailego::kVectorPageSize;
  std::vector<char> payload(3 * page_size, 't');
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg", payload.size()));
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    ASSERT_EQ(payload.size(),
              segment->write(0, payload.data(), payload.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }
  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("seg");
  ASSERT_TRUE(segment);
  const size_t offset =
      (2 * page_size - 32 - segment->data_offset() % page_size) % page_size;
  IndexStorage::MemoryBlock retained;
  bool succeeded = false;
  std::thread reader([&]() {
    IndexStorage::Segment::BorrowedRead reads[] = {
        {segment.get(), offset, 128, &retained},
    };
    succeeded = segment->read_borrowed_batch(reads, 1);
  });
  reader.join();
  ASSERT_TRUE(succeeded);
  ASSERT_EQ(IndexStorage::MemoryBlock::MBT_SHARED_SCRATCH, retained.type_);
  auto copy = retained;
  retained.reset();
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(0, std::memcmp(payload.data() + offset, copy.data(), 128));
}

TEST_F(BufferStorageWriteTest, OversizedBatchScratchKeepsOwnedFallback) {
  const size_t length = (2UL << 20) + 128;
  std::vector<char> payload(length + 2 * ailego::kVectorPageSize, 'f');
  {
    auto storage = open_writable();
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->append("seg", payload.size()));
    auto segment = storage->get("seg");
    ASSERT_TRUE(segment);
    ASSERT_EQ(payload.size(),
              segment->write(0, payload.data(), payload.size()));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, storage->close());
  }
  auto storage = open_read_only();
  ASSERT_TRUE(storage);
  auto segment = storage->get("seg");
  ASSERT_TRUE(segment);
  IndexStorage::MemoryBlock retained;
  IndexStorage::Segment::BorrowedRead reads[] = {
      {segment.get(), 0, length, &retained},
  };
  ASSERT_TRUE(segment->read_borrowed_batch(reads, 1));
  ASSERT_NE(nullptr, retained.data());
  auto copy = retained;
  EXPECT_NE(retained.data(), copy.data());
  ASSERT_TRUE(segment->read_borrowed_batch(reads, 1));
  EXPECT_EQ(0, std::memcmp(payload.data(), copy.data(), length));
  retained.reset();
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(0, std::memcmp(payload.data(), copy.data(), length));
}
