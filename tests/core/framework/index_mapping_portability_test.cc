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

#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/io/mmap_file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_mapping.h>
#if defined(_WIN32)
#include <Windows.h>
#elif defined(__APPLE__)
#include <sys/mman.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cerrno>
#endif

#if defined(__APPLE__)
namespace {
thread_local bool fail_next_file_mapping = false;
thread_local off_t fail_truncate_to = 0;
thread_local off_t observe_truncate_to = 0;
thread_local std::function<void()> after_truncate;
thread_local size_t short_directory_write = 0;
thread_local off_t fail_write_at = 0;
thread_local bool fail_directory_restore = false;
thread_local off_t directory_write_start = 0;
thread_local bool fail_read_after_write_error = false;
thread_local bool fail_next_read = false;
}  // namespace

// The File implementation is linked into this test. Fail one native file
// mapping after IndexMapping has written its new, still unlinked section.
extern "C" void *mmap(void *addr, size_t size, int prot, int flags, int fd,
                      off_t offset) {
  if (fd >= 0 && fail_next_file_mapping) {
    fail_next_file_mapping = false;
    errno = ENOMEM;
    return MAP_FAILED;
  }
  static const auto map =
      reinterpret_cast<decltype(&mmap)>(dlsym(RTLD_NEXT, "mmap"));
  return map(addr, size, prot, flags, fd, offset);
}

extern "C" int ftruncate(int fd, off_t len) {
  if (fail_truncate_to && len == fail_truncate_to) {
    fail_truncate_to = 0;
    errno = EIO;
    return -1;
  }
  static const auto truncate =
      reinterpret_cast<decltype(&ftruncate)>(dlsym(RTLD_NEXT, "ftruncate"));
  const int ret = truncate(fd, len);
  if (ret == 0 && observe_truncate_to && len == observe_truncate_to) {
    observe_truncate_to = 0;
    after_truncate();
  }
  return ret;
}

extern "C" ssize_t pread(int fd, void *data, size_t size, off_t offset) {
  static const auto read =
      reinterpret_cast<decltype(&pread)>(dlsym(RTLD_NEXT, "pread"));
  if (fail_next_read) {
    fail_next_read = false;
    errno = EIO;
    return -1;
  }
  return read(fd, data, size, offset);
}

extern "C" ssize_t pwrite(int fd, const void *data, size_t size, off_t offset) {
  static const auto write =
      reinterpret_cast<decltype(&pwrite)>(dlsym(RTLD_NEXT, "pwrite"));
  if (fail_directory_restore && offset == directory_write_start &&
      !short_directory_write) {
    fail_directory_restore = false;
    errno = EIO;
    return -1;
  }
  if (offset >= 0 && static_cast<size_t>(offset) < short_directory_write &&
      size > short_directory_write - static_cast<size_t>(offset)) {
    directory_write_start = offset;
    const size_t prefix = short_directory_write - offset;
    short_directory_write = 0;
    const ssize_t written = write(fd, data, prefix, offset);
    if (written > 0) fail_write_at = offset + written;
    return written;
  }
  if (fail_write_at && offset == fail_write_at) {
    fail_write_at = 0;
    if (fail_read_after_write_error) {
      fail_read_after_write_error = false;
      fail_next_read = true;
    }
    errno = EIO;
    return -1;
  }
  return write(fd, data, size, offset);
}
#endif

namespace zvec {
namespace core {

namespace {

constexpr uint64_t kOriginal = 1234567;

void WriteForeignIndex(const std::string &path, size_t writer_page,
                       uint32_t first_id_offset = 58,
                       bool legacy_short_footer = false) {
  ailego::File file;
  ASSERT_TRUE(file.create(path, writer_page * 2));
  IndexFormat::MetaHeader header;
  IndexFormat::SetupMetaHeader(
      &header, writer_page - sizeof(IndexFormat::MetaFooter), writer_page);
  ASSERT_EQ(sizeof(header), file.write(0, &header, sizeof(header)));
  std::vector<char> table(first_id_offset + sizeof("first"), 0);
  IndexFormat::SegmentMeta meta{};
  meta.segment_id_offset = first_id_offset;
  meta.data_size = sizeof(uint64_t);
  meta.padding_size = writer_page - meta.data_size;
  std::memcpy(table.data(), &meta, sizeof(meta));
  std::memcpy(table.data() + meta.segment_id_offset, "first", 6);
  ASSERT_EQ(table.size(), file.write(header.meta_footer_offset - table.size(),
                                     table.data(), table.size()));
  IndexFormat::MetaFooter footer;
  IndexFormat::SetupMetaFooter(&footer);
  footer.segment_count = 1;
  footer.segments_meta_size = table.size();
  footer.segments_meta_crc =
      ailego::Crc32c::Hash(table.data(), table.size(), 0);
  footer.content_size = legacy_short_footer ? sizeof(kOriginal) : writer_page;
  footer.total_size = writer_page + footer.content_size;
  IndexFormat::UpdateMetaFooter(&footer, 0);
  ASSERT_EQ(sizeof(footer),
            file.write(header.meta_footer_offset, &footer, sizeof(footer)));
  ASSERT_EQ(sizeof(kOriginal),
            file.write(writer_page, &kOriginal, sizeof(kOriginal)));
  file.close();
}

size_t MappedExtent(size_t offset, size_t len) {
  const size_t page = ailego::MemoryHelper::PageSize();
#if defined(_WIN32)
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  const size_t alignment = info.dwAllocationGranularity;
#else
  const size_t alignment = page;
#endif
  return ((offset % alignment + len + page - 1) / page) * page;
}

}  // namespace

TEST(IndexMappingPortability, WritablePrivateViewOfReadOnlyFile) {
  const std::string path = "index_mapping_private_readonly.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, 4096));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.open(path, true, false));
  auto *segment = mapping.map("first", false, false);
  ASSERT_NE(nullptr, segment);
  *static_cast<uint64_t *>(segment->data()) = kOriginal + 1;
  mapping.close();
  ASSERT_EQ(0, mapping.open(path, true, false));
  segment = mapping.map("first", false, false);
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(segment->data()));
}

TEST(IndexMappingPortability, ForeignPageAppendMetadataChainAndReopen) {
  for (size_t writer_page : {4096u, 65536u}) {
    const std::string path =
        "index_mapping_portability_" + std::to_string(writer_page) + ".tmp";
    ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, writer_page));

    IndexMapping mapping;
    ASSERT_EQ(0, mapping.open(path, false, false));
    auto *first = mapping.map("first", false, false);
    ASSERT_NE(nullptr, first);
    EXPECT_EQ(kOriginal, *static_cast<uint64_t *>(first->data()));
    ASSERT_EQ(0, mapping.append("second", 4096));
    auto *second = mapping.map("second", false, false);
    ASSERT_NE(nullptr, second);
    *static_cast<uint64_t *>(second->data()) = 7654321;
    second->meta()->data_size = sizeof(uint64_t);
    second->meta()->padding_size -= sizeof(uint64_t);
    second->set_dirty();
    mapping.refresh(1);
    ASSERT_EQ(0, mapping.flush());
    const size_t committed_size = mapping.index_size();
    mapping.close();

    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    ASSERT_TRUE(file.truncate(committed_size + writer_page));
    file.close();

    ASSERT_EQ(0, mapping.open(path, false, false));
    EXPECT_EQ(committed_size, mapping.index_size());
    ASSERT_TRUE(file.open(path, true));
    EXPECT_EQ(committed_size, file.size());
    file.close();
    first = mapping.map("first", false, false);
    second = mapping.map("second", false, false);
    ASSERT_NE(nullptr, first);
    ASSERT_NE(nullptr, second);
    EXPECT_EQ(kOriginal, *static_cast<uint64_t *>(first->data()));
    EXPECT_EQ(7654321u, *static_cast<uint64_t *>(second->data()));
    mapping.close();
    ASSERT_TRUE(ailego::File::Delete(path));
  }
}

TEST(IndexMappingPortability, TailRecoveryPreservesReservedSegmentPadding) {
  constexpr size_t kWriterPage = 4096;
  constexpr uint32_t kFirstIdOffset = 2 * sizeof(IndexFormat::SegmentMeta) + 16;
  const std::string path = "index_mapping_legacy_padding.tmp";
  ASSERT_NO_FATAL_FAILURE(
      WriteForeignIndex(path, kWriterPage, kFirstIdOffset, true));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  ASSERT_TRUE(file.truncate(3 * kWriterPage));
  file.close();

  IndexMapping mapping;
  ASSERT_EQ(0, mapping.open(path, false, false));
  EXPECT_EQ(2 * kWriterPage, mapping.index_size());
  ASSERT_EQ(0, mapping.append("retry", kWriterPage));
  auto *retry = mapping.map("retry", false, false);
  ASSERT_NE(nullptr, retry);
  constexpr uint64_t kValue = 42;
  std::memcpy(retry->data(), &kValue, sizeof(kValue));
  retry->meta()->data_size = sizeof(kValue);
  retry->meta()->padding_size -= sizeof(kValue);
  retry->set_dirty();
  mapping.refresh(1);
  ASSERT_EQ(0, mapping.flush());
  mapping.close();

  ASSERT_EQ(0, mapping.open(path, false, false));
  const auto *first = mapping.map("first", false, false);
  retry = mapping.map("retry", false, false);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, retry);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  EXPECT_EQ(kWriterPage - sizeof(kOriginal), first->meta()->padding_size);
  EXPECT_EQ(kValue, *static_cast<const uint64_t *>(retry->data()));
}

#if defined(_WIN32)
TEST(IndexMappingPortability, MappedReaderDefersTailRecovery) {
  constexpr size_t kWriterPage = 4096;
  const std::string path = "index_mapping_mapped_reader.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  ASSERT_TRUE(file.truncate(3 * kWriterPage));

  ailego::MMapFile reader;
  ASSERT_TRUE(reader.open(file, true, false));
  IndexMapping writable;
  ASSERT_EQ(0, writable.open(path, false, false));
  auto *segment = writable.map("first", false, false);
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(segment->data()));
  EXPECT_EQ(3 * kWriterPage, file.size());
  writable.close();

  reader.close();
  ASSERT_EQ(0, writable.open(path, false, false));
  EXPECT_EQ(2 * kWriterPage, file.size());
  EXPECT_TRUE(writable.has("first"));
}
#endif

#if defined(__APPLE__)
TEST(IndexMappingPortability, WritableOpenCannotRecoverAnActiveAppend) {
  const size_t page = ailego::MemoryHelper::PageSize();
  constexpr uint32_t kFirstIdOffset = 2 * sizeof(IndexFormat::SegmentMeta) + 16;
  const std::string path = "index_mapping_active_append.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, kFirstIdOffset));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping writer;
  IndexMapping other;
  ASSERT_EQ(0, writer.open(path, false, false));

  // While append is paused after extending but before updating its footer,
  // a second file handle attempts writable recovery of the same path.
  int other_status = 0;
  observe_truncate_to = page * 3;
  after_truncate = [&] {
    other_status = other.open(path, false, false);
    other.close();
    ailego::File file;
    ASSERT_TRUE(file.open(path, true));
    EXPECT_EQ(page * 3, file.size());
  };
  const int append_status = writer.append("second", page);
  after_truncate = {};
  EXPECT_EQ(0, observe_truncate_to);
  observe_truncate_to = 0;
  ASSERT_EQ(0, append_status);
  ASSERT_EQ(IndexError_Busy, other_status);

  constexpr uint64_t kValue = 42;
  auto *second = writer.map("second", false, false);
  ASSERT_NE(nullptr, second);
  std::memcpy(second->data(), &kValue, sizeof(kValue));
  ASSERT_EQ(0, writer.flush());
  ASSERT_EQ(0, other.open(path, false, false));
  second = other.map("second", false, false);
  ASSERT_NE(nullptr, second);
  EXPECT_EQ(kValue, *static_cast<const uint64_t *>(second->data()));
}

TEST(IndexMappingPortability, CowDirectoryShortWritePreservesCommittedIndex) {
  constexpr size_t kWriterPage = 4096;
  const std::string path = "index_mapping_cow_short_write.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping writer;
  IndexMapping reader;
  ASSERT_EQ(0, writer.open(path, true, true));

  // Persist the replacement CRC but stop before the link to the next header.
  short_directory_write =
      kWriterPage - sizeof(IndexFormat::MetaFooter) +
      offsetof(IndexFormat::MetaFooter, next_meta_header_offset);
  const int status = writer.append("second", kWriterPage);
  EXPECT_EQ(0, short_directory_write);
  EXPECT_EQ(0, fail_write_at);
  short_directory_write = 0;
  fail_write_at = 0;
  EXPECT_EQ(IndexError_WriteData, status);
  EXPECT_EQ(2 * kWriterPage, writer.index_size());
  EXPECT_FALSE(writer.has("second"));
  EXPECT_EQ(0u, writer.footer().next_meta_header_offset);

  // Open from disk while the writer is still live, then retry on that writer.
  ASSERT_EQ(0, reader.open(path, true, false));
  EXPECT_FALSE(reader.has("second"));
  auto *first = reader.map("first", false, false);
  ASSERT_NE(nullptr, first);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  reader.close();
  ASSERT_EQ(0, writer.append("second", kWriterPage));
  auto *second = writer.map("second", false, false);
  ASSERT_NE(nullptr, second);
  constexpr uint64_t kValue = 42;
  std::memcpy(second->data(), &kValue, sizeof(kValue));
  second->set_dirty();
  ASSERT_EQ(0, writer.flush());
  writer.close();

  ASSERT_EQ(0, reader.open(path, true, false));
  first = reader.map("first", false, false);
  second = reader.map("second", false, false);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  EXPECT_EQ(kValue, *static_cast<const uint64_t *>(second->data()));
}

TEST(IndexMappingPortability, CowDirectoryShortWriteKeepsPendingDataForRetry) {
  constexpr size_t kWriterPage = 4096;
  constexpr uint32_t kFirstIdOffset = 2 * sizeof(IndexFormat::SegmentMeta) + 16;
  const std::string path = "index_mapping_cow_pending_write.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage, kFirstIdOffset));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping writer;
  ASSERT_EQ(0, writer.open(path, true, true));
  ASSERT_EQ(0, writer.append("pending", kWriterPage));
  const size_t size_before_split = writer.index_size();
  auto *pending = writer.map("pending", false, false);
  ASSERT_NE(nullptr, pending);
  constexpr uint64_t kValue = 42;
  std::memcpy(pending->data(), &kValue, sizeof(kValue));
  pending->set_dirty();

  short_directory_write =
      kWriterPage - sizeof(IndexFormat::MetaFooter) +
      offsetof(IndexFormat::MetaFooter, next_meta_header_offset);
  const int status = writer.append("split", kWriterPage);
  EXPECT_EQ(0, short_directory_write);
  EXPECT_EQ(0, fail_write_at);
  short_directory_write = 0;
  fail_write_at = 0;
  ASSERT_EQ(IndexError_WriteData, status);
  EXPECT_EQ(size_before_split, writer.index_size());
  EXPECT_TRUE(pending->dirty());
  EXPECT_FALSE(writer.has("split"));

  IndexMapping reader;
  ASSERT_EQ(0, reader.open(path, true, false));
  EXPECT_FALSE(reader.has("pending"));
  reader.close();
  ASSERT_EQ(0, writer.append("split", kWriterPage));
  ASSERT_EQ(0, writer.flush());
  writer.close();

  ASSERT_EQ(0, reader.open(path, true, false));
  pending = reader.map("pending", false, false);
  ASSERT_NE(nullptr, pending);
  EXPECT_EQ(kValue, *static_cast<const uint64_t *>(pending->data()));
  EXPECT_TRUE(reader.has("split"));
}

TEST(IndexMappingPortability, PublishedTailFailureLogsReopenGuidance) {
  constexpr size_t kWriterPage = 4096;
  const std::string path = "index_mapping_published_tail_failure.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage));
  const auto cleanup = ailego::ScopeGuard::Make([&] {
    short_directory_write = 0;
    fail_write_at = 0;
    fail_directory_restore = false;
    EXPECT_TRUE(ailego::File::Delete(path));
  });
  IndexMapping writer;
  ASSERT_EQ(0, writer.open(path, true, true));

  // The last byte of total_size is already zero. A short write stopping there
  // still publishes a complete, valid footer, including the new directory link.
  short_directory_write = kWriterPage - 1;
  fail_directory_restore = true;
  testing::internal::CaptureStderr();
  const int status = writer.append("second", kWriterPage);
  const std::string diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_EQ(0, short_directory_write);
  EXPECT_EQ(0, fail_write_at);
  EXPECT_FALSE(fail_directory_restore);
  ASSERT_EQ(IndexError_Busy, status);
  const std::string guidance = "reopen " + path + " before writing";
  EXPECT_NE(std::string::npos, diagnostic.find(guidance));
  EXPECT_EQ(2 * kWriterPage, writer.index_size());
  EXPECT_EQ(0u, writer.footer().next_meta_header_offset);
  EXPECT_FALSE(writer.has("second"));

  ailego::File file;
  ASSERT_TRUE(file.open(path, true));
  const size_t published_size = file.size();
  IndexFormat::MetaFooter committed;
  ASSERT_EQ(sizeof(committed), file.read(kWriterPage - sizeof(committed),
                                         &committed, sizeof(committed)));
  ASSERT_EQ(2 * kWriterPage, committed.next_meta_header_offset);
  ASSERT_EQ(committed.footer_crc,
            ailego::Crc32c::Hash(&committed, sizeof(committed),
                                 committed.footer_crc));

  // Retrying must preserve the published tail and explain how to recover.
  for (int retry = 0; retry < 2; ++retry) {
    testing::internal::CaptureStderr();
    const int flush_status = writer.flush();
    const std::string flush_diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_EQ(IndexError_Busy, flush_status);
    EXPECT_NE(std::string::npos, flush_diagnostic.find(guidance));
    testing::internal::CaptureStderr();
    const int append_status = writer.append("second", kWriterPage);
    const std::string append_diagnostic =
        testing::internal::GetCapturedStderr();
    EXPECT_EQ(IndexError_Busy, append_status);
    EXPECT_NE(std::string::npos, append_diagnostic.find(guidance));
    EXPECT_EQ(published_size, file.size());
  }
  file.close();

  ASSERT_EQ(0, writer.open(path, true, true));
  EXPECT_EQ(published_size, writer.index_size());
  auto *first = writer.map("first", false, false);
  ASSERT_NE(nullptr, first);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  ASSERT_EQ(0, writer.append("second", kWriterPage));
  auto *second = writer.map("second", false, false);
  ASSERT_NE(nullptr, second);
  constexpr uint64_t kValue = 42;
  std::memcpy(second->data(), &kValue, sizeof(kValue));
  second->set_dirty();
  ASSERT_EQ(0, writer.flush());
  writer.close();

  ASSERT_EQ(0, writer.open(path, true, false));
  first = writer.map("first", false, false);
  second = writer.map("second", false, false);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  EXPECT_EQ(kValue, *static_cast<const uint64_t *>(second->data()));
}

TEST(IndexMappingPortability,
     PrivateFlushRecoversAfterTransientWriteAndReadErrors) {
  constexpr size_t page = 4096;
  const std::string path = "index_mapping_retry_transient.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, 200));
  const auto cleanup = ailego::ScopeGuard::Make([&] {
    fail_write_at = 0;
    fail_read_after_write_error = false;
    fail_next_read = false;
    EXPECT_TRUE(ailego::File::Delete(path));
  });
  IndexMapping writer;
  ASSERT_EQ(0, writer.open(path, true, true));
  ASSERT_EQ(0, writer.append("pending", page));
  auto *pending = writer.map("pending", false, false);
  ASSERT_NE(nullptr, pending);
  *static_cast<char *>(pending->data()) = 'A';
  pending->set_dirty();
  fail_write_at = 2 * page;
  fail_read_after_write_error = true;
  ASSERT_EQ(IndexError_WriteData, writer.flush());
  ASSERT_FALSE(fail_read_after_write_error);
  // The next footer read may occur during failure cleanup or at retry.
  if (fail_next_read) EXPECT_NE(0, writer.flush());
  EXPECT_FALSE(fail_next_read);
  ASSERT_EQ(0, writer.flush());
  writer.close();
  ASSERT_EQ(0, writer.open(path, true, false));
  pending = writer.map("pending", false, false);
  ASSERT_NE(nullptr, pending);
  EXPECT_EQ('A', *static_cast<const char *>(pending->data()));
}

TEST(IndexMappingPortability, PrivateFlushRetriesAfterWritingOnlyPartOfFooter) {
  constexpr size_t page = 4096;
  const std::string path = "index_mapping_torn_private_footer.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, 200));
  const auto cleanup = ailego::ScopeGuard::Make([&] {
    short_directory_write = 0;
    fail_write_at = 0;
    EXPECT_TRUE(ailego::File::Delete(path));
  });
  IndexMapping writer;
  ASSERT_EQ(0, writer.open(path, true, true));
  ASSERT_EQ(0, writer.append("pending", page));
  auto *segment = writer.map("pending", false, false);
  ASSERT_NE(nullptr, segment);
  *static_cast<char *>(segment->data()) = 'A';
  segment->set_dirty();
  short_directory_write = page - sizeof(IndexFormat::MetaFooter) +
                          offsetof(IndexFormat::MetaFooter, segment_count);
  ASSERT_EQ(IndexError_WriteData, writer.flush());
  ASSERT_EQ(0u, short_directory_write);
  ASSERT_EQ(0, fail_write_at);
  ASSERT_EQ(0, writer.flush());
  writer.close();
  ASSERT_EQ(0, writer.open(path, true, false));
  segment = writer.map("pending", false, false);
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ('A', *static_cast<const char *>(segment->data()));
}

TEST(IndexMappingPortability,
     PrivateFlushRewritesDataAfterUnpublishedPeerWrite) {
  constexpr size_t page = 4096;
  const std::string path = "index_mapping_retry_unpublished_peer.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, 200));
  const auto cleanup = ailego::ScopeGuard::Make([&] {
    short_directory_write = 0;
    fail_write_at = 0;
    EXPECT_TRUE(ailego::File::Delete(path));
  });
  IndexMapping writer, peer;
  auto stage = [&](IndexMapping &mapping, const char *name, char value) {
    ASSERT_EQ(0, mapping.open(path, true, true));
    ASSERT_EQ(0, mapping.append(name, page));
    auto *segment = mapping.map(name, false, false);
    ASSERT_NE(nullptr, segment);
    *static_cast<char *>(segment->data()) = value;
    segment->set_dirty();
    // Payload pwrite succeeds, then stop before publishing the directory.
    short_directory_write = 1;
    ASSERT_EQ(IndexError_WriteData, mapping.flush());
    ASSERT_EQ(0u, short_directory_write);
    ASSERT_EQ(0, fail_write_at);
  };
  ASSERT_NO_FATAL_FAILURE(stage(writer, "first-pending", 'A'));
  ASSERT_NO_FATAL_FAILURE(stage(peer, "second-pending", 'B'));
  peer.close();
  ASSERT_EQ(0, writer.flush());
  writer.close();

  ASSERT_EQ(0, peer.open(path, true, false));
  EXPECT_FALSE(peer.has("second-pending"));
  auto *segment = peer.map("first-pending", false, false);
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ('A', *static_cast<const char *>(segment->data()));
}

TEST(IndexMappingPortability,
     PrivateFlushInitializesResizedSegmentAfterPeerWrite) {
  constexpr size_t page = 4096;
  const std::string path = "index_mapping_resize_unpublished_peer.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, 200));
  const auto cleanup = ailego::ScopeGuard::Make([&] {
    short_directory_write = 0;
    fail_write_at = 0;
    EXPECT_TRUE(ailego::File::Delete(path));
  });
  IndexMapping writer, peer;
  auto stage = [&](IndexMapping &mapping, const char *name, char value) {
    ASSERT_EQ(0, mapping.open(path, true, true));
    ASSERT_EQ(0, mapping.append(name, page));
    auto *segment = mapping.map(name, false, false);
    ASSERT_NE(nullptr, segment);
    if (value) {
      *static_cast<char *>(segment->data()) = value;
      segment->set_dirty();
    } else {
      segment->meta()->data_size = 1;
      --segment->meta()->padding_size;
      mapping.refresh(0);
      EXPECT_EQ(0, *static_cast<const char *>(segment->data()));
    }
    // Payload pwrite succeeds, then stop before publishing the directory.
    short_directory_write = 1;
    ASSERT_EQ(IndexError_WriteData, mapping.flush());
    ASSERT_EQ(0u, short_directory_write);
    ASSERT_EQ(0, fail_write_at);
  };
  ASSERT_NO_FATAL_FAILURE(stage(writer, "first-pending", 0));
  ASSERT_NO_FATAL_FAILURE(stage(peer, "second-pending", 'B'));
  peer.close();
  ASSERT_EQ(0, writer.flush());
  writer.close();

  ASSERT_EQ(0, peer.open(path, true, false));
  EXPECT_FALSE(peer.has("second-pending"));
  auto *segment = peer.map("first-pending", false, false);
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ(0, *static_cast<const char *>(segment->data()));
}

TEST(IndexMappingPortability, FailedPrivateFlushCannotOverwriteReusedTail) {
  constexpr size_t page = 4096;
  const std::string path = "index_mapping_private_retry.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, page, 200));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping writer, peer;
  ASSERT_EQ(0, writer.open(path, true, true));
  ASSERT_EQ(0, writer.append("pending", page));
  auto *pending = writer.map("pending", false, false);
  ASSERT_NE(nullptr, pending);
  *static_cast<char *>(pending->data()) = 'A';
  pending->set_dirty();
  fail_write_at = 2 * page;
  ASSERT_EQ(IndexError_WriteData, writer.flush());
  ASSERT_EQ(0, fail_write_at);

  ASSERT_EQ(0, peer.open(path, false, false));
  ASSERT_EQ(0, peer.append("committed", page));
  auto *committed = peer.map("committed", false, false);
  ASSERT_NE(nullptr, committed);
  *static_cast<char *>(committed->data()) = 'B';
  committed->set_dirty();
  ASSERT_EQ(0, peer.flush());
  peer.close();
  EXPECT_EQ(IndexError_Busy, writer.flush());
  EXPECT_EQ(IndexError_Busy, writer.append("another", page));
  writer.close();

  ASSERT_EQ(0, peer.open(path, true, false));
  EXPECT_FALSE(peer.has("pending"));
  committed = peer.map("committed", false, false);
  ASSERT_NE(nullptr, committed);
  EXPECT_EQ('B', *static_cast<const char *>(committed->data()));
}

TEST(IndexMappingPortability, TailRecoveryCannotTruncateReusedSpace) {
  constexpr size_t kWriterPage = 4096;
  constexpr uint32_t kFirstIdOffset = 2 * sizeof(IndexFormat::SegmentMeta) + 16;
  const std::string path = "index_mapping_reused_tail.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage, kFirstIdOffset));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  IndexMapping writer;
  ASSERT_EQ(0, writer.open(path, true, true));
  fail_next_file_mapping = true;
  fail_truncate_to = kWriterPage * 2;
  const int status =
      writer.append("segment_id_that_requires_a_metadata_split", kWriterPage);
  EXPECT_FALSE(fail_next_file_mapping);
  EXPECT_EQ(0, fail_truncate_to);
  fail_next_file_mapping = false;
  fail_truncate_to = 0;
  ASSERT_EQ(IndexError_TruncateFile, status);
  ailego::File file;
  ASSERT_TRUE(file.open(path, true));
  const size_t abandoned_size = file.size();

  IndexMapping other;
  ASSERT_EQ(0, other.open(path, false, false));
  ASSERT_EQ(0, other.append("second", kWriterPage));
  ASSERT_EQ(abandoned_size, file.size());
  EXPECT_EQ(IndexError_Busy, writer.flush());
  EXPECT_EQ(abandoned_size, file.size());
  writer.close();
  other.close();
  ASSERT_EQ(0, other.open(path, true, false));
  EXPECT_TRUE(other.has("second"));
}

enum class TailRecovery { kImmediate, kReopen, kSameMapping };

static void CheckMetadataMapRecovery(TailRecovery recovery) {
  constexpr size_t kWriterPage = 4096;
  constexpr uint32_t kFirstIdOffset = 2 * sizeof(IndexFormat::SegmentMeta) + 16;
  const bool fail_rollback = recovery != TailRecovery::kImmediate;
  for (bool cow : {false, true}) {
    SCOPED_TRACE(cow);
    const std::string path = "index_mapping_failed_metadata_map.tmp";
    ASSERT_NO_FATAL_FAILURE(
        WriteForeignIndex(path, kWriterPage, kFirstIdOffset));
    const auto cleanup = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
    IndexMapping mapping;
    ASSERT_EQ(0, mapping.open(path, cow, cow));

    const std::string split_id = "segment_id_that_requires_a_metadata_split";
    fail_next_file_mapping = true;
    if (fail_rollback) fail_truncate_to = kWriterPage * 2;
    const int append_status = mapping.append(split_id, kWriterPage);
    EXPECT_FALSE(fail_next_file_mapping);
    fail_next_file_mapping = false;
    EXPECT_EQ(0, fail_truncate_to);
    fail_truncate_to = 0;
    EXPECT_EQ(fail_rollback ? IndexError_TruncateFile : IndexError_MMapFile,
              append_status);
    EXPECT_EQ(0u, mapping.footer().next_meta_header_offset);
    EXPECT_EQ(kWriterPage * 2, mapping.index_size());
    EXPECT_FALSE(mapping.has(split_id));
    if (recovery != TailRecovery::kSameMapping) mapping.close();

    ailego::File file;
    ASSERT_TRUE(file.open(path, true));
    if (fail_rollback) {
      EXPECT_GT(file.size(), kWriterPage * 2);
    } else {
      EXPECT_EQ(kWriterPage * 2, file.size());
    }
    file.close();

    if (recovery == TailRecovery::kReopen) {
      fail_truncate_to = kWriterPage * 2;
      const int reopen_status = mapping.open(path, cow, cow);
      EXPECT_EQ(0, fail_truncate_to);
      fail_truncate_to = 0;
      EXPECT_EQ(IndexError_TruncateFile, reopen_status);
      EXPECT_EQ(0u, mapping.index_size());
    }
    if (recovery == TailRecovery::kSameMapping) {
      fail_truncate_to = kWriterPage * 2;
      EXPECT_EQ(IndexError_TruncateFile, mapping.flush());
      EXPECT_EQ(0, fail_truncate_to);
      fail_truncate_to = kWriterPage * 2;
      EXPECT_EQ(IndexError_TruncateFile, mapping.append("retry", kWriterPage));
      EXPECT_EQ(0, fail_truncate_to);
      fail_truncate_to = 0;
      EXPECT_FALSE(mapping.has("retry"));
    } else {
      ASSERT_EQ(0, mapping.open(path, cow, cow));
      ASSERT_TRUE(file.open(path, true));
      EXPECT_EQ(kWriterPage * 2, file.size());
      file.close();
    }
    // The shorter ID fits in the original directory. Any unlinked tail left
    // on disk would shift the segment past the directory's declared content.
    ASSERT_EQ(0, mapping.append("retry", kWriterPage));
    ASSERT_EQ(0u, mapping.footer().next_meta_header_offset);
    auto *retry = mapping.map("retry", false, false);
    ASSERT_NE(nullptr, retry);
    constexpr uint64_t kValue = 42;
    std::memcpy(retry->data(), &kValue, sizeof(kValue));
    retry->meta()->data_size = sizeof(kValue);
    retry->meta()->padding_size -= sizeof(kValue);
    retry->set_dirty();
    mapping.refresh(1);
    ASSERT_EQ(0, mapping.flush());
    mapping.close();

    ASSERT_EQ(0, mapping.open(path, cow, cow));
    const auto *first = mapping.map("first", false, false);
    retry = mapping.map("retry", false, false);
    ASSERT_NE(nullptr, first);
    ASSERT_NE(nullptr, retry);
    EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
    EXPECT_EQ(kValue, *static_cast<const uint64_t *>(retry->data()));
  }
}

TEST(IndexMappingPortability, FailedMetadataMapRestoresFileBeforeReopen) {
  CheckMetadataMapRecovery(TailRecovery::kImmediate);
}

TEST(IndexMappingPortability, FailedRollbackTruncateIsRetriedOnOpen) {
  CheckMetadataMapRecovery(TailRecovery::kReopen);
}

TEST(IndexMappingPortability,
     FailedRollbackTruncateBlocksWritesUntilRecovered) {
  CheckMetadataMapRecovery(TailRecovery::kSameMapping);
}
#endif

TEST(IndexMappingPortability, PrivateSplitOfCleanDirectoryFitsOneNewMapping) {
  constexpr size_t writer_page = 65536;
  const std::string path = "index_mapping_clean_split_budget.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, writer_page));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 20));
  const auto reset_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(0)); });
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.open(path, true, true));
  const size_t extent =
      MappedExtent(2 * writer_page, ailego::MemoryHelper::PageSize());
  const size_t remaining = extent + 4096;
  ASSERT_GT(pool.available(), remaining);
  const size_t held = pool.available() - remaining;
  ASSERT_TRUE(pool.try_charge_external(held));
  {
    const auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    ASSERT_EQ(0, mapping.append("second", writer_page));
  }
  ASSERT_EQ(0, mapping.flush());
  mapping.close();
  ASSERT_EQ(0, mapping.open(path, true, false));
  EXPECT_TRUE(mapping.has("second"));
  auto *first = mapping.map("first", false, false);
  ASSERT_NE(nullptr, first);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
}

TEST(IndexMappingPortability, PrivateSplitOfDirtyDirectoryFitsOneNewMapping) {
  constexpr size_t writer_page = 65536;
  const std::string path = "index_mapping_dirty_split_budget.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, writer_page));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 20));
  const auto reset_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(0)); });
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.open(path, true, true));
  auto *first = mapping.map("first", false, false);
  ASSERT_NE(nullptr, first);
  constexpr char extra = 'X';
  static_cast<char *>(first->data())[sizeof(kOriginal)] = extra;
  ++first->meta()->data_size;
  --first->meta()->padding_size;
  first->set_dirty();
  mapping.refresh(0);
  const size_t extent =
      MappedExtent(2 * writer_page, ailego::MemoryHelper::PageSize());
  const size_t remaining = extent + 4096;
  ASSERT_GT(pool.available(), remaining);
  const size_t held = pool.available() - remaining;
  ASSERT_TRUE(pool.try_charge_external(held));
  {
    const auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    ASSERT_EQ(0, mapping.append("second", writer_page));
  }
  ASSERT_EQ(0, mapping.flush());
  mapping.close();
  ASSERT_EQ(0, mapping.open(path, true, false));
  EXPECT_TRUE(mapping.has("second"));
  first = mapping.map("first", false, false);
  ASSERT_NE(nullptr, first);
  EXPECT_EQ(kOriginal, *static_cast<const uint64_t *>(first->data()));
  ASSERT_EQ(sizeof(kOriginal) + 1, first->meta()->data_size);
  EXPECT_EQ(extra, static_cast<const char *>(first->data())[sizeof(kOriginal)]);
}

TEST(IndexMappingPortability,
     PrivateSplitWithDenseEditsFitsOneDirectoryBackup) {
  const std::string path = "index_mapping_dense_split_budget.tmp";
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 20));
  const auto reset_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(0)); });
  const auto page = ailego::MemoryHelper::PageSize();
  IndexMapping mapping;
  ASSERT_EQ(0, mapping.create(path, page / 2));
  constexpr size_t segment_entry_size = sizeof(IndexFormat::SegmentMeta) + 5;
  const size_t count = mapping.footer().segments_meta_size / segment_entry_size;
  for (size_t i = 0; i < count; ++i) {
    ASSERT_EQ(0, mapping.append(std::to_string(1000 + i), page));
  }
  ASSERT_EQ(0, mapping.flush());
  mapping.close();

  ASSERT_EQ(0, mapping.open(path, true, true));
  for (size_t i = 0; i < count; ++i) {
    auto *segment = mapping.map(std::to_string(1000 + i), false, false);
    ASSERT_NE(nullptr, segment);
    segment->meta()->data_size = 1;
    --segment->meta()->padding_size;
  }
  const size_t directory_size = mapping.header().content_offset;
  const size_t extent = MappedExtent(mapping.index_size(), directory_size);
  const size_t remaining = extent + directory_size + 3072;
  ASSERT_GT(pool.available(), remaining);
  const size_t held = pool.available() - remaining;
  ASSERT_TRUE(pool.try_charge_external(held));
  {
    const auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    ASSERT_EQ(0, mapping.append("next", page));
  }
  ASSERT_EQ(0, mapping.flush());
  mapping.close();
  ASSERT_EQ(0, mapping.open(path, true, false));
  EXPECT_TRUE(mapping.has("next"));
  for (const auto &id : {std::to_string(1000), std::to_string(999 + count)}) {
    auto *segment = mapping.map(id, false, false);
    ASSERT_NE(nullptr, segment);
    EXPECT_EQ(1u, segment->meta()->data_size);
  }
}

TEST(IndexMappingPortability, MetadataBudgetUsesNativeMappingExtent) {
  constexpr size_t kWriterPage = 4096;
  const std::string path = "index_mapping_metadata_budget.tmp";
  ASSERT_NO_FATAL_FAILURE(WriteForeignIndex(path, kWriterPage));
  const auto cleanup = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(ailego::File::Delete(path)); });

  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(128UL << 20));
  const auto reset_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(0)); });
  const size_t baseline = pool.external_used();
  const size_t host_page = ailego::MemoryHelper::PageSize();
  const size_t root_extent = MappedExtent(0, kWriterPage);
  const size_t next_extent = MappedExtent(kWriterPage * 2, host_page);
  {
    IndexMapping mapping;
    ASSERT_EQ(0, mapping.open(path, true, true));
    EXPECT_GE(pool.external_used() - baseline, root_extent);
    const size_t before_append = pool.external_used();
    ASSERT_GT(pool.available(), next_extent);
    {
      const size_t held = pool.available() - (next_extent - 1);
      ASSERT_TRUE(pool.try_charge_external(held));
      const auto release =
          ailego::ScopeGuard::Make([&] { pool.release_external(held); });
      EXPECT_EQ(IndexError_NoMemory, mapping.append("second", kWriterPage));
      ASSERT_FALSE(mapping.has("second"));
      EXPECT_EQ(kWriterPage * 2, mapping.index_size());
      EXPECT_EQ(0u, mapping.footer().next_meta_header_offset);
      ailego::File file;
      ASSERT_TRUE(file.open(path, true));
      EXPECT_EQ(kWriterPage * 2, file.size());
    }
    EXPECT_EQ(before_append, pool.external_used());
    ASSERT_EQ(0, mapping.append("second", kWriterPage));
    EXPECT_GE(pool.external_used() - before_append, next_extent);
    auto *second = mapping.map("second", false, false);
    ASSERT_NE(nullptr, second);
    const uint64_t value = 42;
    std::memcpy(second->data(), &value, sizeof(value));
    second->meta()->data_size = sizeof(value);
    second->meta()->padding_size -= sizeof(value);
    second->set_dirty();
    mapping.refresh(1);
    ASSERT_EQ(0, mapping.flush());
  }
  EXPECT_EQ(baseline, pool.external_used());

  {
    ASSERT_GT(pool.available(), root_extent + next_extent);
    const size_t held = pool.available() - (root_extent + next_extent - 1);
    ASSERT_TRUE(pool.try_charge_external(held));
    const auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(held); });
    {
      IndexMapping mapping;
      EXPECT_EQ(IndexError_NoMemory, mapping.open(path, true, true));
      EXPECT_EQ(0u, mapping.segment_count());
    }
    EXPECT_EQ(baseline + held, pool.external_used());
  }

  {
    IndexMapping mapping;
    ASSERT_EQ(0, mapping.open(path, true, true));
    EXPECT_GE(pool.external_used() - baseline, root_extent + next_extent);
    auto *second = mapping.map("second", false, false);
    ASSERT_NE(nullptr, second);
    EXPECT_EQ(42u, *static_cast<const uint64_t *>(second->data()));
  }
  EXPECT_EQ(baseline, pool.external_used());
}

}  // namespace core
}  // namespace zvec
