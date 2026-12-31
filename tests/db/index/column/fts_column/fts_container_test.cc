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

#include "db/index/column/fts_column/fts_container.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <gtest/gtest.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/core/framework/index_factory.h>
#include "core/utility/utility_params.h"
#include "db/index/column/fts_column/fts_container_publication.h"
#include "db/index/column/fts_column/fts_dictionary.h"
#include "db/index/column/fts_column/fts_field.h"
#include "db/index/column/fts_column/fts_file_lifetime.h"
#include "db/index/column/fts_column/fts_positions.h"
#include "db/index/column/fts_column/fts_stream.h"
#include "db/index/column/fts_column/fts_types.h"
#include "fts_workspace_test.h"

namespace zvec::fts {
namespace {

using FtsSpoolTest = FtsWorkspaceTest;

TEST_F(FtsSpoolTest, RefusesMissingWorkspaceBeforeFirstWrite) {
  auto spool = FtsSpool::Create(nullptr);
  ASSERT_FALSE(spool);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, spool.error().code());
}

#ifndef _WIN32
TEST_F(FtsSpoolTest, ScratchDirectoriesArePrivateOnCreation) {
  auto nested = FtsSpoolWorkspace::Create(workspace_->directory(), 1024, 1);
  ASSERT_TRUE(nested);
  const auto task = std::filesystem::u8path((*nested)->directory());
  for (const auto &directory : {task.parent_path(), task}) {
    const auto mode = std::filesystem::status(directory).permissions();
    EXPECT_EQ(mode & (std::filesystem::perms::group_all |
                      std::filesystem::perms::others_all),
              std::filesystem::perms::none);
  }
}
#endif

TEST_F(FtsSpoolTest, PreservesBytesAcrossSequentialAndMixedIo) {
  auto spool = FtsSpool::Create(workspace_);
  ASSERT_TRUE(spool.has_value());
  std::string expected;
  for (size_t i = 0; i < 3000; ++i) {
    const auto bytes = std::to_string(i) + '\0';
    ASSERT_TRUE((*spool)->append(bytes).ok());
    expected += bytes;
  }
  auto prefix = (*spool)->read(0, 4096);
  ASSERT_TRUE(prefix.has_value());
  EXPECT_EQ(expected.substr(0, 4096), *prefix);
  // Read-to-write at exactly the current offset still needs a stdio barrier.
  ASSERT_TRUE((*spool)->overwrite(4096, "changed").ok());
  expected.replace(4096, 7, "changed");
  auto next = (*spool)->read(4103, 33);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(expected.substr(4103, 33), *next);
  auto suffix = (*spool)->read(4136, expected.size() - 4136);
  ASSERT_TRUE(suffix.has_value());
  EXPECT_EQ(expected.substr(4136), *suffix);
  ASSERT_TRUE((*spool)->append("tail").ok());
  expected += "tail";
  auto all = (*spool)->read(0, expected.size());
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(expected, *all);
  EXPECT_EQ(expected.size(), (*spool)->size());
  EXPECT_FALSE((*spool)->overwrite(expected.size(), "outside").ok());
  auto unchanged = (*spool)->read(0, expected.size());
  ASSERT_TRUE(unchanged.has_value());
  EXPECT_EQ(expected, *unchanged);
}

TEST_F(FtsSpoolTest, SmallStreamsStayInMemoryAndSpillOnlyUnderTheirWorkspace) {
  auto workspace = FtsSpoolWorkspace::Create(".", 32768, 0, 8192);
  ASSERT_TRUE(workspace);
  std::vector<std::unique_ptr<FtsSpool>> streams;
  for (unsigned i = 0; i < 16; ++i) {
    auto stream = FtsSpool::Create(*workspace);
    ASSERT_TRUE(stream);
    ASSERT_TRUE((*stream)->append("data").ok());
    streams.push_back(std::move(*stream));
  }
  EXPECT_EQ(streams.front()->append(std::string(8192, 'x')).code(),
            StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(*streams.back()->read(0, 4), "data");
}

TEST_F(FtsSpoolTest, SharesMemoryAcrossStreamsAndReturnsItOnRelease) {
  auto workspace = FtsSpoolWorkspace::Create(".", 128u << 10, 1, 32u << 10);
  ASSERT_TRUE(workspace);
  auto first = FtsSpool::Create(*workspace);
  auto spill = FtsSpool::Create(*workspace);
  auto reused = FtsSpool::Create(*workspace);
  ASSERT_TRUE(first && spill && reused);
  const std::string data(24u << 10, 'a');
  ASSERT_TRUE((*first)->append(data).ok());
  EXPECT_EQ((*workspace)->stats().written_bytes, 0u);
  ASSERT_TRUE((*spill)->append(data).ok());
  EXPECT_EQ((*workspace)->stats().written_bytes, data.size());
  first->reset();
  ASSERT_TRUE((*reused)->append(data).ok());
  EXPECT_EQ((*workspace)->stats().written_bytes, data.size());
  ASSERT_TRUE((*spill)->overwrite(1024, "disk").ok());
  ASSERT_TRUE((*reused)->overwrite(1024, "heap").ok());
  EXPECT_EQ(*(*spill)->read(1024, 4), "disk");
  EXPECT_EQ(*(*reused)->read(1024, 4), "heap");
}

TEST_F(FtsSpoolTest, LargeStreamsReopenAtTheRequestedOffset) {
  const auto dir = std::filesystem::path("fts-spool-rotation");
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  {
    auto workspace = FtsSpoolWorkspace::Create(dir.u8string(), 1u << 20, 20, 0);
    ASSERT_TRUE(workspace);
    std::vector<std::unique_ptr<FtsSpool>> streams;
    for (char id = 'a'; id <= 't'; ++id) {
      auto spool = FtsSpool::Create(*workspace);
      ASSERT_TRUE(spool);
      ASSERT_TRUE((*spool)->append(std::string(10000, id)).ok());
      streams.push_back(std::move(*spool));
    }
    for (size_t i = 0; i < streams.size(); ++i) {
      ASSERT_TRUE(streams[i]->overwrite(15, "!").ok());
      ASSERT_TRUE(streams[i]->append("end").ok());
      auto bytes = streams[i]->read(14, 3);
      ASSERT_TRUE(bytes);
      const auto id = static_cast<char>('a' + i);
      EXPECT_EQ(std::string(1, id) + "!" + id, *bytes);
    }
  }
  EXPECT_TRUE(std::filesystem::is_empty(dir / ".fts-tmp"));
  EXPECT_TRUE(std::filesystem::remove(dir / ".fts-tmp"));
  EXPECT_TRUE(std::filesystem::remove(dir));
}

class ShortWriteDumper : public core::IndexDumper {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int create(const std::string &) override {
    return 0;
  }
  int close() override {
    return 0;
  }
  int append(const std::string &, size_t, size_t, uint32_t) override {
    return 0;
  }
  size_t write(const void *, size_t length) override {
    return length == 0 ? 0 : length - 1;
  }
  uint32_t magic() const override {
    return 0;
  }
};

using FtsContainerWriterTest = FtsWorkspaceTest;

TEST_F(FtsContainerWriterTest, AShortWritePermanentlyFailsTheCandidate) {
  auto writer = FtsContainerWriter::Create(std::make_shared<ShortWriteDumper>(),
                                           4096, workspace_);
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->begin_section("field.0.terms").ok());
  EXPECT_EQ((*writer)->append("term").code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ((*writer)->append("retry").code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ((*writer)->end_section().code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ((*writer)->finish({}).code(), StatusCode::UNAVAILABLE);
}

TEST_F(FtsContainerWriterTest, RefusesToOverflowOuterContainerSize) {
  class FullDumper : public ShortWriteDumper {
   public:
    size_t size() const override {
      return std::numeric_limits<size_t>::max();
    }
  };
  auto writer = FtsContainerWriter::Create(std::make_shared<FullDumper>(), 4096,
                                           workspace_);
  ASSERT_FALSE(writer);
  EXPECT_EQ(writer.error().code(), StatusCode::RESOURCE_EXHAUSTED);
}

TEST_F(FtsContainerWriterTest, RejectsReservedAndEmbeddedNulSectionNames) {
  for (const auto &name :
       {std::string("IndexVersion"), std::string("field.0.terms\0extra", 19)}) {
    auto writer = FtsContainerWriter::Create(
        std::make_shared<ShortWriteDumper>(), 4096, workspace_);
    ASSERT_TRUE(writer);
    EXPECT_EQ((*writer)->begin_section(name).code(),
              StatusCode::INVALID_ARGUMENT);
  }
}

class FtsContainerTest : public FtsWorkspaceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(FtsWorkspaceTest::SetUp());
    ASSERT_EQ(0,
              ailego::MemoryLimitPool::get_instance().init(16 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = "fts_container_test_" + std::to_string(stamp) + ".zfts";
    payload_.resize(1050001);  // Includes a partial second CRC table page.
    for (size_t i = 0; i < payload_.size(); ++i) {
      payload_[i] = static_cast<char>(i % 251);
    }
    write_container(1024);
  }
  void write_container(uint32_t granule, const std::string &payload_section =
                                             "field.0.postings") {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(dumper, nullptr);
    ASSERT_EQ(dumper->create(path_), 0);
    auto writer = FtsContainerWriter::Create(dumper, granule, workspace_);
    ASSERT_TRUE(writer.has_value());
    ASSERT_TRUE((*writer)->begin_section(payload_section).ok());
    for (size_t i = 0; i < payload_.size(); i += 333) {
      ASSERT_TRUE(
          (*writer)->append(std::string_view(payload_).substr(i, 333)).ok());
    }
    ASSERT_TRUE((*writer)->end_section().ok());
    ASSERT_TRUE((*writer)->begin_section("field.0.positions").ok());
    ASSERT_TRUE((*writer)->end_section().ok());
    format::Metadata meta;
    meta.base_id[0] = 1;
    meta.base_generation = 9;
    meta.layout_granule = granule;
    ASSERT_TRUE((*writer)->finish(meta).ok());
    EXPECT_FALSE((*writer)->begin_section("after.finish").ok());
  }

  void TearDown() override {
    std::remove(path_.c_str());
  }

  void corrupt_section(const std::string &name) {
    auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(storage, nullptr);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path_, false));
    auto section = storage->get(name);
    ASSERT_NE(section, nullptr);
    const size_t offset = section->data_offset();
    section.reset();
    ASSERT_EQ(0, storage->close());
    std::fstream file(path_, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.is_open());
    file.seekg(static_cast<std::streamoff>(offset));
    char byte = 0;
    file.read(&byte, 1);
    ASSERT_TRUE(file.good());
    byte ^= 1;
    file.seekp(static_cast<std::streamoff>(offset));
    file.write(&byte, 1);
    ASSERT_TRUE(file.good());
  }

  void write_dictionary(const std::vector<std::string> &terms,
                        uint32_t doc = 0) {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    auto dictionary = FtsDictionaryWriter::Create(workspace_);
    ASSERT_TRUE(container);
    ASSERT_TRUE(dictionary);
    format::TermMetadata term;
    term.document_frequency = term.total_frequency = term.inline_tf = 1;
    term.inline_doc = doc;
    for (const auto &text : terms) {
      ASSERT_TRUE((*dictionary)->add(text, term).ok());
    }
    auto term_count = (*dictionary)->finish(container->get(), 0);
    ASSERT_TRUE(term_count);
    EXPECT_FALSE((*dictionary)->add("after.finish", term).ok());
    format::Metadata metadata;
    metadata.base_id[0] = 1;
    metadata.row_count = 1;
    metadata.fields.emplace_back();
    auto &field = metadata.fields[0];
    field.id[0] = 2;
    field.incarnation[0] = 3;
    field.name = "text";
    field.present_count = field.scoring_document_count = 1;
    field.total_tokens = terms.size();
    field.term_count = *term_count;
    ASSERT_TRUE((*container)->finish(metadata).ok());
  }

  std::string path_;
  std::string payload_;
};

TEST_F(FtsContainerTest, FullSectionDirectoryPreservesOrderAndScanLookups) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto writer = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(writer);
  for (size_t i = 0; i < format::kMaxSections; ++i) {
    std::string name = "s" + std::to_string(i);
    ASSERT_TRUE((*writer)->begin_section(name).ok());
    ASSERT_TRUE((*writer)->append(name).ok());
    ASSERT_TRUE((*writer)->end_section().ok());
    if (i == format::kMaxSections - 2) {
      EXPECT_EQ(StatusCode::INVALID_ARGUMENT,
                (*writer)->begin_section("s0").code());
    }
  }
  format::Metadata meta;
  meta.base_id[0] = 1;
  ASSERT_TRUE((*writer)->finish(meta).ok());
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path_, false));
  for (size_t i = 0; i < format::kMaxSections; ++i) {
    const std::string name = "s" + std::to_string(i);
    const auto section = storage->get(name);
    ASSERT_NE(nullptr, section);
    EXPECT_EQ(0u, section->data_offset() % 16);
    EXPECT_EQ(name.size(), section->data_size());
  }
  ASSERT_EQ(0, storage->close());
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap, 64u << 20);
    ASSERT_TRUE(reader);
    for (const auto &view : {*reader, (*reader)->scan_view()}) {
      ASSERT_EQ(format::kMaxSections, view->metadata().sections.size());
      for (size_t i : {size_t{0}, format::kMaxSections - 1}) {
        std::string name = "s" + std::to_string(i);
        EXPECT_EQ(name, view->metadata().sections[i].name);
        auto data = view->read(name, 0, name.size());
        ASSERT_TRUE(data);
        EXPECT_EQ(name, data->view());
      }
      auto missing = view->read("absent", 0, 0);
      ASSERT_FALSE(missing);
      EXPECT_EQ(StatusCode::NOT_FOUND, missing.error().code());
    }
  }
}

TEST_F(FtsContainerTest, RetiredFileSurvivesUntilLastRangeReleasesStorage) {
  auto queue = FtsRetirementQueue::Create();
  for (bool mmap : {false, true}) {
    const std::string generation = path_ + (mmap ? ".mmap" : ".buffer");
    ASSERT_TRUE(std::filesystem::copy_file(path_, generation));
    auto owner = queue->track(generation, false, false);
    FtsReadRange pinned;
    {
      auto opened =
          FtsContainerReader::Open(generation, mmap, 1024 * 1024, owner);
      ASSERT_TRUE(opened.has_value());
      auto range = (*opened)->read("field.0.postings", 13, 23);
      ASSERT_TRUE(range.has_value());
      pinned = std::move(*range);
      owner->retire();
      owner.reset();
    }
    EXPECT_TRUE(std::filesystem::exists(generation));
    EXPECT_EQ(payload_.substr(13, 23), pinned.view());
    pinned = FtsReadRange{};
    // Releasing the final query pin cannot perform disk I/O.
    EXPECT_TRUE(std::filesystem::exists(generation));
    EXPECT_EQ(1u, queue->pending());
    EXPECT_EQ(1u, queue->retry());
    EXPECT_FALSE(std::filesystem::exists(generation));
    EXPECT_EQ(0u, queue->pending());
  }
}

TEST_F(FtsContainerTest, RetirementFailureIsRetriedWithoutChangingGeneration) {
  bool fail = true;
  auto queue = FtsRetirementQueue::Create([&](const std::string &) {
    return fail ? Status::InternalError("Injected occupied-file failure")
                : Status::OK();
  });
  const std::string generation = path_ + ".retired";
  ASSERT_TRUE(std::filesystem::copy_file(path_, generation));
  auto owner = queue->track(generation, false, true);
  owner->preserve();  // Committed (or uncertain): last release must not delete.
  owner.reset();
  EXPECT_TRUE(std::filesystem::exists(generation));
  EXPECT_EQ(0u, queue->pending());
  owner = queue->track(generation, false, false);
  owner->retire();
  owner.reset();
  EXPECT_TRUE(std::filesystem::exists(generation));
  EXPECT_EQ(1u, queue->pending());
  EXPECT_EQ(0u, queue->retry());
  fail = false;
  EXPECT_EQ(1u, queue->retry());
  EXPECT_EQ(0u, queue->pending());
  EXPECT_FALSE(std::filesystem::exists(generation));
}

TEST_F(FtsContainerTest, ReadoptingNameCancelsDeferredUnlink) {
  bool occupied = true;
  auto queue = FtsRetirementQueue::Create([&](const std::string &) {
    return occupied ? Status::InternalError("occupied") : Status::OK();
  });
  auto retired = queue->track(path_, false, false);
  retired->register_bytes(19);
  retired->retire();
  retired.reset();
  ASSERT_EQ(1u, queue->pending());
  auto replacement = queue->track(path_, false, false);
  EXPECT_EQ(0u, queue->retired_bytes());
  occupied = false;
  replacement.reset();
  EXPECT_EQ(0u, queue->retry());
  EXPECT_TRUE(std::filesystem::exists(path_));
}

TEST_F(FtsContainerTest, BothBackendsReadCrossPageAndEmptyRanges) {
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(reader);
    EXPECT_EQ((*reader)->metadata().base_generation, 9u);
    EXPECT_TRUE((*reader)->verify_all().ok());
    for (size_t offset : {0u, 1u, 1023u, 1024u, 16381u, 699993u}) {
      const size_t length = std::min<size_t>(4098, payload_.size() - offset);
      auto range = (*reader)->read("field.0.postings", offset, length);
      ASSERT_TRUE(range);
      EXPECT_EQ(range->view(),
                std::string_view(payload_).substr(offset, length));
    }
    auto empty = (*reader)->read("field.0.positions", 0, 0);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->view().empty());
    EXPECT_EQ((*reader)->read("missing", 0, 0).error().code(),
              StatusCode::NOT_FOUND);
    EXPECT_FALSE((*reader)->read("field.0.postings", UINT64_MAX - 2, 8));
  }
}

TEST_F(FtsContainerTest, RangeKeepsGenerationAliveAfterReaderRelease) {
  for (bool mmap : {false, true}) {
    auto opened = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(opened);
    auto reader = std::move(*opened);
    auto range = reader->read("field.0.postings", 27, 13);
    ASSERT_TRUE(range);
    reader.reset();
    EXPECT_EQ(range->view(), std::string_view(payload_).substr(27, 13));
  }
}

TEST_F(FtsContainerTest, AdjacentQueryBytesShareTheSamePin) {
  const std::string name = "field.0.postings";
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path_, false));
  const auto section = storage->get(name);
  ASSERT_TRUE(section);
  const size_t page = ailego::kVectorPageSize;
  const size_t boundary = 2 * page - section->data_offset() % page;
  for (bool mmap : {false, true}) {
    const size_t budget = sizeof(FtsReadRange) + (mmap ? 0 : page);
    auto file = FtsContainerReader::Open(path_, mmap, budget);
    ASSERT_TRUE(file);
    for (size_t offset : {boundary - 1, boundary}) {
      const auto bytes = (*file)->read(name, offset, 1, 1);
      ASSERT_TRUE(bytes);
      const size_t expected = (mmap || offset == boundary) ? 2 : 1;
      EXPECT_EQ(std::string_view(payload_).substr(offset, expected),
                bytes->view());
    }
    auto scan_file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(scan_file);
    auto scan = (*scan_file)->scan_view();
    const auto verified = scan->read(name, boundary, 1, 1);
    ASSERT_TRUE(verified);
    EXPECT_EQ(std::string_view(payload_).substr(boundary, 1), verified->view());
  }
}

TEST_F(FtsContainerTest, SectionWindowsReuseNativePagesAcrossChecksumChunks) {
  uint64_t physical;
  {
    auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(storage, nullptr);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path_, false));
    const auto section = storage->get("field.0.postings");
    ASSERT_NE(section, nullptr);
    physical = section->data_offset();
  }
  const uint64_t page = ailego::kVectorPageSize;
  // Find a checksum boundary whose adjacent bytes occupy the same native
  // page. Buffer reads must retain one window, including bypass-only pools;
  // mmap retains its existing checksum-chunk window boundaries.
  uint64_t boundary = 1024;
  while ((physical + boundary - 1) / page != (physical + boundary) / page) {
    boundary += 1024;
  }
  ASSERT_LT(boundary, payload_.size());
  for (size_t budget : {size_t{0}, size_t{16 * 1024 * 1024}}) {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(budget));
    for (bool mmap : {false, true}) {
      auto owner = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(owner);
      auto reader = FtsSectionReader::Open(*owner, "field.0.postings");
      ASSERT_TRUE(reader);
      const auto before = (*owner)->start_read_stats().range_reads;
      for (uint64_t offset : {boundary - 1, boundary}) {
        auto bytes = (*reader)->read(offset, 1);
        ASSERT_TRUE(bytes);
        EXPECT_EQ(payload_.substr(offset, 1), *bytes);
      }
      EXPECT_EQ(before + (mmap ? 2 : 1), (*owner)->read_stats().range_reads);
      // Also exercise a native-page crossing, the maximum request, and the
      // unaligned final window without reading outside the section.
      const uint64_t crossing = 2 * page - physical % page - 1;
      for (const auto &range :
           {format::ByteRange{crossing, 2}, format::ByteRange{0, 65536},
            format::ByteRange{payload_.size() - 3, 3}}) {
        auto bytes = (*reader)->read(range.offset, range.length);
        ASSERT_TRUE(bytes);
        EXPECT_EQ(payload_.substr(range.offset, range.length), *bytes);
        if (range.length == 65536) {
          // Reject an oversized request without discarding the retained view.
          const auto reads = (*owner)->read_stats().range_reads;
          auto oversized = (*reader)->read(0, 65537);
          ASSERT_FALSE(oversized);
          EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, oversized.error().code());
          auto cached = (*reader)->read(1, 31);
          ASSERT_TRUE(cached);
          EXPECT_EQ(payload_.substr(1, 31), *cached);
          EXPECT_EQ(reads, (*owner)->read_stats().range_reads);
        }
      }
      EXPECT_TRUE((*reader)->read(payload_.size(), 0)->empty());
      EXPECT_FALSE((*reader)->read(payload_.size(), 1));
      EXPECT_FALSE((*reader)->read(UINT64_MAX, 1));
      // One native window fits the ordinary one-page range allowance, even
      // when it contains multiple wire-format checksum chunks.
      const size_t charge = sizeof(FtsReadRange) + (mmap ? 0 : page);
      auto bounded = FtsContainerReader::Open(path_, mmap, charge);
      ASSERT_TRUE(bounded);
      auto window = FtsSectionReader::Open(*bounded, "field.0.postings");
      ASSERT_TRUE(window);
      auto bytes = (*window)->read(boundary, 1);
      ASSERT_TRUE(bytes);
      EXPECT_EQ(payload_.substr(boundary, 1), *bytes);
    }
  }
}

TEST_F(FtsContainerTest, ResolvedSectionWindowsKeepIndependentPinsAndLeases) {
  for (bool mmap : {false, true}) {
    const size_t charge =
        sizeof(FtsReadRange) + (mmap ? 0 : ailego::kVectorPageSize);
    auto file = FtsContainerReader::Open(path_, mmap, charge);
    ASSERT_TRUE(file);
    auto layout = FtsSectionReader::Resolve(*file, "field.0.postings");
    ASSERT_TRUE(layout);
    FtsSectionReader first(*layout);
    FtsSectionReader second(std::move(*layout));
    file->reset();
    constexpr size_t offset = 131072;
    for (size_t pos : {size_t{0}, offset}) {
      auto bytes = first.read(pos, 17);
      ASSERT_TRUE(bytes);
      EXPECT_EQ(payload_.substr(pos, 17), *bytes);
      auto blocked = second.read(pos, 17);
      ASSERT_FALSE(blocked);
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, blocked.error().code());
    }
    first.release_window();
    auto bytes = second.read(0, 17);
    ASSERT_TRUE(bytes);
    EXPECT_EQ(payload_.substr(0, 17), *bytes);
    EXPECT_FALSE(first.read(offset, 17));
    EXPECT_EQ(payload_.substr(0, 17), *bytes);
  }
}

TEST_F(FtsContainerTest, FlatDocumentLengthCodesBorrowOneChargedPage) {
  const std::string name = "field.0.doclen";
  write_container(1024, name);
  const size_t page = ailego::kVectorPageSize;
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_TRUE(storage && storage->init({}) == 0 &&
              storage->open(path_, false) == 0);
  const auto section = storage->get(name);
  ASSERT_NE(section, nullptr);
  ASSERT_EQ(0u, section->data_offset() % 4);
  const size_t boundary = page - section->data_offset() % page;
  auto file =
      FtsContainerReader::Open(path_, false, sizeof(FtsReadRange) + page);
  ASSERT_TRUE(file);
  auto reader = FtsSectionReader::Open(*file, name);
  auto other = FtsSectionReader::Open(*file, name);
  ASSERT_TRUE(reader && other);
  const auto before = (*file)->start_read_stats().range_reads;
  for (size_t offset :
       {boundary - 4, boundary, boundary + 4, boundary + page - 4}) {
    auto bytes = (*reader)->read(offset, 4);
    ASSERT_TRUE(bytes);
    EXPECT_EQ(payload_.substr(offset, 4), *bytes);
    EXPECT_FALSE((*other)->read(offset, 4));
  }
  EXPECT_EQ(before + 2, (*file)->read_stats().range_reads);
  (*reader)->release_window();
  ASSERT_TRUE((*other)->read(boundary, 4));
}

TEST_F(FtsContainerTest, PageChangesAreCountedOnlyDuringDiagnostics) {
  const size_t page = ailego::kVectorPageSize;
  auto file =
      FtsContainerReader::Open(path_, false, sizeof(FtsReadRange) + page);
  ASSERT_TRUE(file);
  auto reader = FtsSectionReader::Open(*file, "field.0.postings");
  ASSERT_TRUE(reader);
  for (size_t offset : {page, 3 * page}) {
    auto range = (*reader)->read(offset, 1);
    ASSERT_TRUE(range);
    EXPECT_EQ(payload_.substr(offset, 1), *range);
  }
  EXPECT_EQ(0u, (*file)->read_stats().range_reads);
  const auto before = (*file)->start_read_stats().range_reads;
  (*reader)->release_window();
  auto independent = (*file)->read("field.0.postings", page, 1);
  ASSERT_TRUE(independent);
  EXPECT_FALSE((*reader)->read(3 * page, 1));
  EXPECT_EQ(payload_.substr(page, 1), independent->view());
  *independent = FtsReadRange{};
  auto range = (*reader)->read(0, 1);
  ASSERT_TRUE(range);
  EXPECT_EQ(payload_.substr(0, 1), *range);
  EXPECT_EQ(before + 2, (*file)->read_stats().range_reads);
}

TEST_F(FtsContainerTest, BypassAndConcurrentRangeBudgetAreBounded) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(0));
  for (bool mmap : {false, true}) {
    const size_t charge =
        sizeof(FtsReadRange) + (mmap ? 0 : ailego::kVectorPageSize);
    auto reader = FtsContainerReader::Open(path_, mmap, charge);
    ASSERT_TRUE(reader);
    auto first = (*reader)->read("field.0.postings", 0, 100);
    ASSERT_TRUE(first);
    EXPECT_EQ((*reader)->read("field.0.postings", 2048, 10).error().code(),
              StatusCode::RESOURCE_EXHAUSTED);
    FtsReadRange moved = std::move(*first);
    EXPECT_TRUE(first->view().empty());
    EXPECT_EQ(moved.view(), std::string_view(payload_).substr(0, 100));
    moved = FtsReadRange();
    auto next = (*reader)->read("field.0.postings", 2048, 10);
    ASSERT_TRUE(next);
    EXPECT_EQ(next->view(), std::string_view(payload_).substr(2048, 10));
  }
}

TEST_F(FtsContainerTest, RetirementQueueSurvivesCollectionDirectoryCreation) {
  const auto name = path_ + ".collection";
  const auto absolute = std::filesystem::absolute(name);
  auto queue = FtsRetirementQueue::ForDirectory(name);
  ASSERT_TRUE(std::filesystem::create_directory(absolute));
  EXPECT_EQ(queue, FtsRetirementQueue::ForDirectory(absolute.u8string()));
  ASSERT_TRUE(std::filesystem::remove(absolute));
}

TEST_F(FtsContainerTest, RunRangeBudgetIsSharedAcrossContainers) {
  for (bool mmap : {false, true}) {
    auto directory = FtsRetirementQueue::ForDirectory(path_);
    auto budget = directory->read_budget();
    EXPECT_EQ(budget, FtsRetirementQueue::ForDirectory(path_)->read_budget());
    const size_t charge =
        sizeof(FtsReadRange) + (mmap ? 0 : ailego::kVectorPageSize);
    auto occupied = budget->reserve((64u << 20) - charge);
    ASSERT_TRUE(occupied);
    auto first = FtsContainerReader::Open(path_, mmap, budget, {});
    auto second = FtsContainerReader::Open(path_, mmap, budget, {});
    ASSERT_TRUE(first && second);
    auto range = (*first)->read("field.0.postings", 0, 1);
    ASSERT_TRUE(range);
    first->reset();
    EXPECT_EQ((*second)->read("field.0.postings", 0, 1).error().code(),
              StatusCode::RESOURCE_EXHAUSTED);
    *range = FtsReadRange();
    EXPECT_TRUE((*second)->read("field.0.postings", 0, 1));
  }
}

TEST_F(FtsContainerTest, CrossPageRangeRetainsOneContiguousCopy) {
  const size_t page = ailego::kVectorPageSize;
  for (size_t cache : {size_t{0}, size_t{16u << 20}}) {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(cache));
    auto storage = core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path_, false));
    auto section = storage->get("field.0.postings");
    ASSERT_TRUE(section);
    const auto boundary = page - section->data_offset() % page;
    core::IndexStorage::MemoryBlock block;
    ASSERT_EQ(2u, section->read(boundary - 1, block, 2));
    EXPECT_NE(core::IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);

    const size_t charge = sizeof(FtsReadRange) + core::kBufferReadCopyAlignment;
    auto file = FtsContainerReader::Open(path_, false, charge);
    ASSERT_TRUE(file);
    auto read = (*file)->read("field.0.postings", boundary - 1, 2);
    ASSERT_TRUE(read);
    EXPECT_EQ(read->view(), std::string_view(payload_).substr(boundary - 1, 2));
    auto held = (*file)->read("field.0.postings", boundary - 1, 2);
    ASSERT_FALSE(held);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, held.error().code());
    *read = FtsReadRange();
    auto window = FtsSectionReader::Open(*file, "field.0.postings");
    ASSERT_TRUE(window);
    auto record = (*window)->read(boundary - 1, 2);
    ASSERT_TRUE(record);
    EXPECT_EQ(*record, std::string_view(payload_).substr(boundary - 1, 2));
    // Exceed the copy budget even when a native page fits in it exactly.
    auto larger = (*window)->read(2 * page, core::kBufferReadCopyAlignment + 1);
    ASSERT_FALSE(larger);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, larger.error().code());
    EXPECT_TRUE((*file)->read("field.0.postings", boundary - 1, 2));
    auto tight = FtsContainerReader::Open(path_, false, charge - 1);
    ASSERT_TRUE(tight);
    auto denied = (*tight)->read("field.0.postings", boundary - 1, 2);
    ASSERT_FALSE(denied);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, denied.error().code());
  }
}

TEST_F(FtsContainerTest, DefaultScanBudgetCachesWindowsWith64KiBChunks) {
  write_container(65536);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 64u << 20);
    ASSERT_TRUE(file);
    auto scan = (*file)->scan_view();
    const auto before = scan->start_read_stats().range_reads;
    auto first = scan->read("field.0.postings", 65535, 2);
    auto second = scan->read("field.0.postings", 65537, 1);
    ASSERT_TRUE(first && second);
    EXPECT_EQ(first->view(), std::string_view(payload_).substr(65535, 2));
    EXPECT_EQ(second->view(), std::string_view(payload_).substr(65537, 1));
    EXPECT_EQ(before + 1, scan->read_stats().range_reads);
  }
}

TEST_F(FtsContainerTest, MergeScanReusesRangeAndKeepsOldSlicesAlive) {
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 128u << 20);
    ASSERT_TRUE(file);
    auto scan = (*file)->scan_view();
    ASSERT_NE(scan, *file);
    const auto before = (*file)->start_read_stats().range_reads;
    auto first = scan->read("field.0.postings", 300, 500);
    auto second = scan->read("field.0.postings", 4900, 95);
    ASSERT_TRUE(first && second);
    EXPECT_EQ((*file)->read_stats().range_reads, before + 1);
    EXPECT_EQ(scan->read_stats().range_reads, before + 1);
    ASSERT_TRUE(scan->read("field.0.postings", 40000, 10));
    EXPECT_FALSE(scan->read("field.0.postings", UINT64_MAX, 1));
    scan.reset();
    file->reset();
    EXPECT_EQ(first->view(), std::string_view(payload_).substr(300, 500));
    EXPECT_EQ(second->view(), std::string_view(payload_).substr(4900, 95));
  }
}

TEST_F(FtsContainerTest, QueryReadsSkipChecksumsButRunScansVerifyWholeChunks) {
  corrupt_section("field.0.postings");
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(reader);
    EXPECT_TRUE((*reader)->read("field.0.postings", 0, 1));
    EXPECT_EQ(0u, (*reader)->read_stats().hashed_bytes);
    EXPECT_FALSE((*reader)->verify_all().ok());
    for (size_t budget : {1u << 20, 128u << 20}) {
      auto file = FtsContainerReader::Open(path_, mmap, budget);
      ASSERT_TRUE(file);
      auto scan = (*file)->scan_view();
      // The requested slice omits the flipped byte but overlaps its chunk.
      EXPECT_FALSE(scan->read("field.0.postings", 1021, 6));
      auto intact = scan->read("field.0.postings", 2047, 6);
      ASSERT_TRUE(intact);
      EXPECT_EQ(std::string_view(payload_).substr(2047, 6), intact->view());
    }
  }
}

TEST_F(FtsContainerTest, RangeReadsSkipHashingAndPreserveOwnedLifetimes) {
  for (bool mmap : {false, true}) {
    const auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto initial_external = pool.external_used();
    auto opened = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(opened);
    auto reader = std::move(*opened);
    const auto reader_external = pool.external_used();
    auto retained = reader->read("field.0.postings", 17, 20);
    ASSERT_TRUE(retained);
    const auto before = reader->read_stats();
    EXPECT_EQ(0u, before.hashed_bytes);
    {
      auto repeated = reader->read("field.0.postings", 30, 40);
      ASSERT_TRUE(repeated);
      EXPECT_EQ(std::string_view(payload_).substr(30, 40), repeated->view());
    }
    EXPECT_EQ(before.hashed_bytes, reader->read_stats().hashed_bytes);
    for (size_t offset = 1024; offset < payload_.size(); offset += 1024) {
      auto next = reader->read("field.0.postings", offset, 1);
      ASSERT_TRUE(next);
      EXPECT_EQ(payload_[offset], next->view()[0]);
    }
    EXPECT_EQ(0u, reader->read_stats().hashed_bytes);
    // Mmap ranges pin the native mapping without separate checksum copies.
    if (mmap) {
      EXPECT_EQ(reader_external, pool.external_used());
    }
    reader.reset();
    EXPECT_EQ(std::string_view(payload_).substr(17, 20), retained->view());
    retained = FtsReadRange{};
    EXPECT_EQ(initial_external, pool.external_used());
  }
}

TEST_F(FtsContainerTest, FlatChecksumsUseFourBytesPerChunkAndOneTableCrc) {
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path_, false));
  auto section = storage->get("checksums");
  ASSERT_TRUE(section);
  const size_t chunks = (payload_.size() + 1023) / 1024;
  ASSERT_EQ(section->data_size(), (chunks + 1) * sizeof(uint32_t));
  std::string checksums(section->data_size(), '\0');
  ASSERT_EQ(checksums.size(),
            section->fetch(0, checksums.data(), checksums.size()));
  format::Decoder words(checksums);
  for (size_t begin = 0; begin < payload_.size(); begin += 1024) {
    EXPECT_EQ(
        words.u32(),
        ailego::Crc32c::Hash(payload_.data() + begin,
                             std::min<size_t>(payload_.size() - begin, 1024)));
  }
  EXPECT_EQ(words.u32(), ailego::Crc32c::Hash(checksums.data(), chunks * 4));
  EXPECT_TRUE(words.done());
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(reader);
    const auto &data = (*reader)->metadata().sections[0];
    ASSERT_TRUE((*reader)->read_verified_chunk(data, 0));
    const auto hashed = (*reader)->read_stats().hashed_bytes;
    EXPECT_EQ(hashed, chunks * sizeof(uint32_t) + 1024);
    ASSERT_TRUE((*reader)->read_verified_chunk(data, 1024));
    EXPECT_EQ((*reader)->read_stats().hashed_bytes, hashed + 1024);
    const size_t last = (chunks - 1) * 1024;
    ASSERT_TRUE((*reader)->read_verified_chunk(data, last));
    const auto last_hashed = (*reader)->read_stats().hashed_bytes;
    EXPECT_EQ(last_hashed,
              hashed + 1024 + (chunks * 4 - 4096) + payload_.size() - last);
    ASSERT_TRUE((*reader)->read_verified_chunk(data, 0));
    EXPECT_EQ((*reader)->read_stats().hashed_bytes, last_hashed + 4096 + 1024);
  }
}

TEST_F(FtsContainerTest, ChecksumDirectoryPayloadIsOnlyCheckedExplicitly) {
  corrupt_section("checksums");
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(reader);
    EXPECT_TRUE((*reader)->read("field.0.postings", 0, 1));
    EXPECT_EQ(0u, (*reader)->read_stats().hashed_bytes);
    EXPECT_FALSE((*reader)->verify_all().ok());
  }
}

TEST_F(FtsContainerTest, ShortReadFailsInsteadOfReturningPartialSuccess) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(0));
  auto reader = FtsContainerReader::Open(path_, false);
  ASSERT_TRUE(reader);
  std::error_code error;
  std::filesystem::resize_file(path_, 0, error);
  ASSERT_FALSE(error);
  EXPECT_EQ((*reader)->read("field.0.postings", 0, 1).error().code(),
            StatusCode::UNAVAILABLE);
}

TEST_F(FtsContainerTest, CacheIdentityIncludesFileEvenWithSameGeneration) {
  struct TemporaryFile {
    std::string path;
    ~TemporaryFile() {
      std::remove(path.c_str());
    }
  } other{path_ + ".other"};
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  ASSERT_EQ(0, dumper->create(other.path));
  auto writer = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->begin_section("field.0.postings").ok());
  ASSERT_TRUE((*writer)->append("other base").ok());
  ASSERT_TRUE((*writer)->end_section().ok());
  format::Metadata meta;
  meta.base_id[0] = 2;
  meta.base_generation = 9;
  ASSERT_TRUE((*writer)->finish(meta).ok());
  for (bool mmap : {false, true}) {
    auto first = FtsContainerReader::Open(path_, mmap);
    auto second = FtsContainerReader::Open(other.path, mmap);
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    auto a = (*first)->read("field.0.postings", 0, 10);
    auto b = (*second)->read("field.0.postings", 0, 10);
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_EQ(a->view(), std::string_view(payload_).substr(0, 10));
    EXPECT_EQ(b->view(), "other base");
  }
}

TEST_F(FtsContainerTest, DictionarySupportsOrdinalSeekAndBinaryTerms) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  auto dictionary = FtsDictionaryWriter::Create(workspace_);
  ASSERT_TRUE(container);
  ASSERT_TRUE(dictionary);
  const std::vector<std::string> terms{"", std::string("a\0b", 3), "alpha",
                                       "beta", std::string(1, '\xff')};
  for (size_t i = 0; i < terms.size(); ++i) {
    format::TermMetadata term;
    term.document_frequency = term.total_frequency = term.inline_tf = 1;
    term.inline_doc = static_cast<uint32_t>(i);
    ASSERT_TRUE((*dictionary)->add(terms[i], term).ok());
  }
  auto term_count = (*dictionary)->finish(container->get(), 0);
  ASSERT_TRUE(term_count);
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.row_count = terms.size();
  metadata.fields.emplace_back();
  metadata.fields[0].id[0] = 2;
  metadata.fields[0].incarnation[0] = 3;
  metadata.fields[0].name = "text";
  metadata.fields[0].term_count = *term_count;
  ASSERT_TRUE((*container)->finish(metadata).ok());
  for (bool mmap : {false, true}) {
    auto opened = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(opened);
    auto reader = FtsDictionaryReader::Open(*opened, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify().ok());
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto before = (*opened)->start_read_stats().range_reads;
      auto entry = (*reader)->at(i);
      ASSERT_TRUE(entry);
      // One range for the index page and one for both halves of this leaf.
      EXPECT_EQ(before + 2, (*opened)->read_stats().range_reads);
      EXPECT_EQ(entry->ordinal(), i);
      EXPECT_EQ(entry->metadata().inline_doc, i);
      EXPECT_EQ(entry->term(), terms[i]);
      const auto before_seek = (*opened)->read_stats().range_reads;
      auto found = (*reader)->seek(terms[i]);
      ASSERT_TRUE(found);
      EXPECT_EQ(found->ordinal(), i);
      EXPECT_EQ(before_seek + 2, (*opened)->read_stats().range_reads);
    }
    EXPECT_EQ((*reader)->seek("al").error().code(), StatusCode::NOT_FOUND);
    auto next = (*reader)->seek_ge("al");
    ASSERT_TRUE(next);
    EXPECT_EQ(next->ordinal(), 2u);
    EXPECT_EQ((*reader)->at(terms.size()).error().code(),
              StatusCode::NOT_FOUND);
    EXPECT_EQ((*reader)->seek_ge(std::string(2, '\xff')).error().code(),
              StatusCode::NOT_FOUND);
  }
}

TEST_F(FtsContainerTest, DictionaryCachesZeroPrefixesAndComparesTiesExactly) {
  std::vector<std::string> terms;
  const std::string zeros(8, '\0');
  for (size_t i = 0; i < 458; ++i) {
    terms.push_back(zeros + std::to_string(10000 + i));
  }
  // The first eight bytes encode one, adjacent to the zero-valued fences.
  terms.push_back(std::string(7, '\0') + "\1");
  write_dictionary(terms);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsDictionaryReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    const auto before = (*file)->start_read_stats().range_reads;
    EXPECT_EQ((*reader)->seek("z").error().code(), StatusCode::NOT_FOUND);
    const auto first_reads = (*file)->read_stats().range_reads - before;
    // Persisted fence prefixes resolve zero-prefix fences on the first seek
    // without reading intermediate leaf blocks.
    EXPECT_LE(first_reads, 3u);
    const auto warm = (*file)->read_stats().range_reads;
    EXPECT_EQ((*reader)->seek("z").error().code(), StatusCode::NOT_FOUND);
    EXPECT_EQ((*file)->read_stats().range_reads - warm, first_reads);
    for (size_t i : {size_t{64}, terms.size() - 1}) {
      auto match = (*reader)->seek(terms[i]);
      ASSERT_TRUE(match);
      EXPECT_EQ(i, match->ordinal());
    }
  }
}

TEST_F(FtsContainerTest, DictionaryPagesAndMaxLengthTermsKeepGenerationAlive) {
  std::vector<std::string> terms;
  for (size_t i = 0; i < 9000; ++i) {
    terms.push_back(std::to_string(100000 + i));
  }
  terms.push_back("z" + std::string(kMaxTokenBytes - 2, 'a'));
  terms.push_back(terms.back() + "b");
  write_dictionary(terms);
  for (bool mmap : {false, true}) {
    auto container = FtsContainerReader::Open(path_, mmap, 256 * 1024);
    ASSERT_TRUE(container);
    auto reader = FtsDictionaryReader::Open(*container, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify().ok());
    for (size_t ordinal : {0u, 63u, 64u, 8191u, 8192u, 8999u, 9000u, 9001u}) {
      auto entry = (*reader)->at(ordinal);
      ASSERT_TRUE(entry);
      EXPECT_EQ(entry->term(), terms[ordinal]);
      auto found = (*reader)->seek(terms[ordinal]);
      ASSERT_TRUE(found);
      EXPECT_EQ(found->ordinal(), ordinal);
    }
    auto between = (*reader)->seek_ge("108191x");
    ASSERT_TRUE(between);
    EXPECT_EQ(between->ordinal(), 8192u);
    auto held = (*reader)->at(9000);
    ASSERT_TRUE(held);
    reader->reset();
    container->reset();
    EXPECT_EQ(held->term(), terms[9000]);
  }
}

TEST_F(FtsContainerTest, EmptyDictionaryAndSemanticValidation) {
  write_dictionary({});
  for (bool mmap : {false, true}) {
    auto container = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(container);
    auto reader = FtsDictionaryReader::Open(*container, 0);
    ASSERT_TRUE(reader);
    EXPECT_TRUE((*reader)->verify().ok());
    EXPECT_EQ((*reader)->at(0).error().code(), StatusCode::NOT_FOUND);
    EXPECT_EQ((*reader)->seek_ge("").error().code(), StatusCode::NOT_FOUND);
  }
  write_dictionary({"alpha"}, UINT32_MAX - 1);
  for (bool mmap : {false, true}) {
    auto container = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(container);
    auto reader = FtsDictionaryReader::Open(*container, 0);
    ASSERT_TRUE(reader);
    EXPECT_EQ((*reader)->at(0).error().code(), StatusCode::INTERNAL_ERROR);
  }
}

using FtsDictionaryWriterTest = FtsWorkspaceTest;

TEST_F(FtsDictionaryWriterTest,
       RejectsUnsortedDuplicateAndOversizedTermsBeforeMutation) {
  auto writer = FtsDictionaryWriter::Create(workspace_);
  ASSERT_TRUE(writer);
  format::TermMetadata term;
  term.document_frequency = term.total_frequency = term.inline_tf = 1;
  const std::string max_term(kMaxTokenBytes, 'b');
  const std::string too_long(kMaxTokenBytes + 1, 'b');
  ASSERT_TRUE((*writer)->add("a", term).ok());
  EXPECT_EQ((*writer)->add(too_long, term).code(),
            StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE((*writer)->add(max_term, term).ok());
  EXPECT_EQ((*writer)->add(max_term, term).code(),
            StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ((*writer)->add("b", term).code(), StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE((*writer)->add("c", term).ok());
}

TEST_F(FtsContainerTest, DictionaryRejectsMalformedDataWithValidChecksums) {
  struct Mutation {
    const char *section;
    size_t offset;
    char value;
    StatusCode code;
  };
  const Mutation mutations[] = {
      {"term_index", 16, 2, StatusCode::INTERNAL_ERROR},
      {"term_index", 40, 127, StatusCode::INTERNAL_ERROR},  // terms_offset
      {"term_index", 58, 1, StatusCode::INTERNAL_ERROR},    // metadata_bytes
      {"term_index", 62, 1, StatusCode::INTERNAL_ERROR},    // reserved != 0
      {"terms", 0, 1, StatusCode::INTERNAL_ERROR},
      {"terms", 12, 2, StatusCode::NOT_SUPPORTED},
      {"terms", 23, 127, StatusCode::INTERNAL_ERROR},  // invalid end offset
      {"terms", 25, 9, StatusCode::NOT_SUPPORTED},     // unknown term tag
      {"terms", 30, 127,
       StatusCode::INTERNAL_ERROR}  // out-of-range inline DocID
  };
  for (const auto &mutation : mutations) {
    write_dictionary({"alpha"});
    format::Metadata metadata;
    std::vector<std::pair<std::string, std::string>> sections;
    {
      auto source = FtsContainerReader::Open(path_, false);
      ASSERT_TRUE(source);
      metadata = (*source)->metadata();
      for (const auto &section : metadata.sections) {
        auto range = (*source)->read(section.name, 0, section.length);
        ASSERT_TRUE(range);
        sections.emplace_back(section.name, range->view());
      }
    }
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto writer = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(writer);
    for (auto &section : sections) {
      if (section.first == std::string("field.0.") + mutation.section) {
        ASSERT_LT(mutation.offset, section.second.size());
        section.second[mutation.offset] = mutation.value;
      }
      ASSERT_TRUE((*writer)->begin_section(section.first).ok());
      ASSERT_TRUE((*writer)->append(section.second).ok());
      ASSERT_TRUE((*writer)->end_section().ok());
    }
    metadata.sections.clear();
    ASSERT_TRUE((*writer)->finish(metadata).ok());
    for (bool mmap : {false, true}) {
      auto container = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(container);
      ASSERT_TRUE((*container)->verify_all().ok());
      auto reader = FtsDictionaryReader::Open(*container, 0);
      if (!reader) {
        EXPECT_EQ(reader.error().code(), mutation.code);
      } else {
        auto entry = (*reader)->at(0);
        ASSERT_FALSE(entry);
        EXPECT_EQ(entry.error().code(), mutation.code);
        EXPECT_EQ((*reader)->verify().code(), mutation.code);
      }
    }
  }
}

TEST_F(FtsContainerTest, LongPositionCursorPreservesDuplicatesAndSeeks) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  auto writer = FtsPositionsWriter::Create(workspace_);
  ASSERT_TRUE(container);
  ASSERT_TRUE(writer);
  uint32_t ordinal = 0;
  auto range = (*writer)->append_document(
      1001, [&]() -> Result<std::optional<uint32_t>> {
        if (ordinal == 1001) {
          return std::optional<uint32_t>{};
        }
        const uint32_t value = ordinal == 1000 ? UINT32_MAX : ordinal / 2;
        ++ordinal;
        return std::optional<uint32_t>{value};
      });
  ASSERT_TRUE(range);
  ASSERT_TRUE((*writer)->finish(container->get(), 0).ok());
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.fields.emplace_back();
  metadata.fields[0].id[0] = 2;
  metadata.fields[0].incarnation[0] = 3;
  metadata.fields[0].name = "text";
  ASSERT_TRUE((*container)->finish(metadata).ok());
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto header = (*file)->read("field.0.positions", 0, 32);
    ASSERT_TRUE(header);
    // Eight subblocks. Six absolute starts and the last position use extra
    // varint bytes, for an encoded payload of 1001 + 6 + 4 = 1011 bytes.
    const unsigned char expected_header[] = {
        2, 0, 0, 0, 233, 3, 0, 0, 0,   0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0,   0, 0, 0, 243, 3, 0, 0, 0, 0, 0, 0};
    EXPECT_EQ(header->view(),
              std::string_view(reinterpret_cast<const char *>(expected_header),
                               sizeof(expected_header)));
    auto first_record = (*file)->read("field.0.position_index", 0, 32);
    ASSERT_TRUE(first_record);
    const unsigned char expected_record[] = {
        0,  0, 0, 0, 63, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0,
        32, 0, 0, 0, 0,  0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_EQ(first_record->view(),
              std::string_view(reinterpret_cast<const char *>(expected_record),
                               sizeof(expected_record)));
    auto cursor = FtsPositionCursor::Open(*file, 0, *range, 1001);
    ASSERT_TRUE(cursor);
    file->reset();
    for (uint32_t i = 0; i < 1001; ++i) {
      auto value = (*cursor)->next();
      ASSERT_TRUE(value);
      ASSERT_TRUE(value->has_value());
      EXPECT_EQ(**value, i == 1000 ? UINT32_MAX : i / 2);
    }
    auto end = (*cursor)->next();
    ASSERT_TRUE(end);
    EXPECT_FALSE(end->has_value());
    file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    cursor = FtsPositionCursor::Open(*file, 0, *range, 1001);
    ASSERT_TRUE(cursor);
    for (uint32_t target : {0u, 63u, 64u, 128u, 499u, 500u, UINT32_MAX}) {
      auto value = (*cursor)->seek_ge(target);
      ASSERT_TRUE(value);
      ASSERT_TRUE(value->has_value());
      EXPECT_EQ(**value, target <= 499 ? target : UINT32_MAX);
    }
  }
}

TEST_F(FtsContainerTest, FieldRoundTripKeepsStatisticsGapsAndTailPostings) {
  format::FieldMetadata field;
  field.id[0] = 2;
  field.incarnation[0] = 3;
  field.name = "text";
  field.present_count = field.scoring_document_count = 130;
  field.total_tokens = 258;
  auto writer = FtsFieldWriter::Create(260, field, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t i = 0; i < 129; ++i) {
    ASSERT_TRUE((*writer)->add_document(i * 2, true, i % 3 + 1).ok());
  }
  ASSERT_TRUE((*writer)->add_document(258, true, 0).ok());
  ASSERT_TRUE((*writer)->finish_documents().ok());
  ASSERT_TRUE((*writer)->begin_term("alpha").ok());
  for (uint32_t i = 0; i < 129; ++i) {
    uint32_t position = 0;
    const uint32_t tf = i % 3 + 1;
    ASSERT_TRUE((*writer)
                    ->add_posting(i * 2, tf,
                                  [&]() -> Result<std::optional<uint32_t>> {
                                    if (position == tf) {
                                      return std::optional<uint32_t>{};
                                    }
                                    return std::optional<uint32_t>{position++};
                                  })
                    .ok());
  }
  ASSERT_TRUE((*writer)->end_term().ok());
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  auto completed = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(completed);
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.row_count = 260;
  metadata.fields.push_back(*completed);
  ASSERT_TRUE((*container)->finish(metadata).ok());
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    auto term = (*reader)->lookup("alpha");
    ASSERT_TRUE(term);
    EXPECT_EQ(term->metadata().document_frequency, 129u);
    EXPECT_EQ(term->metadata().total_frequency, 258u);
    auto postings = (*reader)->postings(*term);
    ASSERT_TRUE(postings);
    for (uint32_t i = 0; i < 129; ++i) {
      auto next = (*postings)->next();
      ASSERT_TRUE(next);
      ASSERT_TRUE(next->has_value());
      EXPECT_EQ((**next).doc, i * 2);
      EXPECT_EQ((**next).tf, i % 3 + 1);
      auto length = (*postings)->doc_length();
      ASSERT_TRUE(length);
      EXPECT_EQ(*length, i % 3 + 1);
      auto positions = (*postings)->positions();
      ASSERT_TRUE(positions);
      for (uint32_t p = 0; p < i % 3 + 1; ++p) {
        auto position = (*positions)->next();
        ASSERT_TRUE(position);
        ASSERT_TRUE(position->has_value());
        EXPECT_EQ(**position, p);
      }
    }
    auto end = (*postings)->next();
    ASSERT_TRUE(end);
    EXPECT_FALSE(end->has_value());
    postings = (*reader)->postings(*term);
    ASSERT_TRUE(postings);
    auto advanced = (*postings)->advance(129);
    ASSERT_TRUE(advanced);
    ASSERT_TRUE(advanced->has_value());
    EXPECT_EQ((**advanced).doc, 130u);
    auto missing = (*reader)->document(1);
    auto empty = (*reader)->document(258);
    ASSERT_TRUE(missing);
    ASSERT_TRUE(empty);
    EXPECT_FALSE(missing->present);
    EXPECT_EQ(missing->length, 0u);
    EXPECT_TRUE(empty->present);
    EXPECT_EQ(empty->length, 0u);
  }
}

TEST_F(FtsContainerTest, LargeDictionaryUsesFlatDirectory) {
  std::vector<std::string> terms;
  for (uint32_t i = 0; i < 8193; ++i) {
    terms.push_back(std::to_string(100000 + i));
  }
  write_dictionary(terms);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    uint64_t size = 0;
    for (const auto &section : (*file)->metadata().sections) {
      if (section.name == "field.0.term_index") {
        size = section.length;
      }
    }
    // 129 leaf records, each 32 bytes, with a 32-byte header.
    ASSERT_EQ(size, 32u + 129u * 32u);
    auto dictionary = FtsDictionaryReader::Open(*file, 0);
    ASSERT_TRUE(dictionary);
    ASSERT_TRUE((*dictionary)->verify().ok());
    for (uint32_t ordinal : {0u, 63u, 64u, 8191u, 8192u}) {
      auto entry = (*dictionary)->at(ordinal);
      ASSERT_TRUE(entry);
      auto found = (*dictionary)->seek(terms[ordinal]);
      ASSERT_TRUE(found);
      EXPECT_EQ(found->ordinal(), ordinal);
    }
  }
}

TEST_F(FtsContainerTest, RejectsOuterDirectoryBudgetBeforeDirectoryRead) {
  core::IndexFormat::MetaFooter footer{};
  std::fstream file(path_, std::ios::binary | std::ios::in | std::ios::out);
  ASSERT_TRUE(file.is_open());
  file.seekg(-static_cast<std::streamoff>(sizeof(footer)), std::ios::end);
  file.read(reinterpret_cast<char *>(&footer), sizeof(footer));
  ASSERT_TRUE(file.good());
  footer.segment_count = format::kMaxSections + 4;
  core::IndexFormat::UpdateMetaFooter(&footer, 0);
  file.seekp(-static_cast<std::streamoff>(sizeof(footer)), std::ios::end);
  file.write(reinterpret_cast<const char *>(&footer), sizeof(footer));
  file.close();
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_FALSE(reader);
    EXPECT_EQ(reader.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
}

TEST_F(FtsContainerTest, RejectsUnknownOuterVersion) {
  core::IndexFormat::MetaHeader header{};
  std::fstream file(path_, std::ios::binary | std::ios::in | std::ios::out);
  ASSERT_TRUE(file.is_open());
  file.read(reinterpret_cast<char *>(&header), sizeof(header));
  ASSERT_TRUE(file.good());
  ++header.version;
  core::IndexFormat::UpdateMetaHeader(&header);
  file.seekp(0);
  file.write(reinterpret_cast<const char *>(&header), sizeof(header));
  file.close();
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_FALSE(reader);
    EXPECT_EQ(reader.error().code(), StatusCode::NOT_SUPPORTED);
  }
}

TEST_F(FtsContainerTest, RejectsChainedOuterContainer) {
  core::IndexFormat::MetaFooter footer{};
  std::fstream file(path_, std::ios::binary | std::ios::in | std::ios::out);
  file.seekg(-static_cast<std::streamoff>(sizeof(footer)), std::ios::end);
  file.read(reinterpret_cast<char *>(&footer), sizeof(footer));
  ASSERT_TRUE(file.good());
  footer.next_meta_header_offset = 64;
  core::IndexFormat::UpdateMetaFooter(&footer, 0);
  file.seekp(-static_cast<std::streamoff>(sizeof(footer)), std::ios::end);
  file.write(reinterpret_cast<const char *>(&footer), sizeof(footer));
  file.close();
  for (bool mmap : {false, true}) {
    auto reader = FtsContainerReader::Open(path_, mmap);
    ASSERT_FALSE(reader);
    EXPECT_EQ(reader.error().code(), StatusCode::NOT_SUPPORTED);
  }
}

TEST_F(FtsContainerTest, LargeDictionaryBinarySearchAcrossManyPages) {
  std::vector<std::string> terms;
  for (uint32_t i = 0; i < 16385; ++i) {
    std::string term(2100, 'x');
    term[0] = static_cast<char>(i >> 8);
    term[1] = static_cast<char>(i);
    terms.push_back(std::move(term));
  }
  write_dictionary(terms);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 256 * 1024);
    ASSERT_TRUE(file);
    uint64_t size = 0;
    for (const auto &section : (*file)->metadata().sections) {
      if (section.name == "field.0.term_index") {
        size = section.length;
      }
    }
    ASSERT_EQ(size, 32u + 16385u * 32u);
    auto dictionary = FtsDictionaryReader::Open(*file, 0);
    ASSERT_TRUE(dictionary);
    ASSERT_TRUE((*dictionary)->verify().ok());
    for (uint32_t ordinal : {0u, 127u, 128u, 16383u, 16384u}) {
      auto entry = (*dictionary)->at(ordinal);
      ASSERT_TRUE(entry);
      EXPECT_EQ(entry->term(), terms[ordinal]);
      auto found = (*dictionary)->seek(terms[ordinal]);
      ASSERT_TRUE(found);
      EXPECT_EQ(found->ordinal(), ordinal);
    }
    auto between = terms[127];
    between.back() = 'y';
    auto next = (*dictionary)->seek_ge(between);
    ASSERT_TRUE(next);
    EXPECT_EQ(next->ordinal(), 128u);
  }
}

TEST_F(FtsContainerTest, PersistedFencePrefixAvoidsLeafReadsAndVerifies) {
  std::vector<std::string> terms;
  for (uint32_t i = 0; i < 4096; ++i) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "t%06u", i);
    terms.emplace_back(buf);
  }
  write_dictionary(terms);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 256 * 1024);
    ASSERT_TRUE(file);
    auto dictionary = FtsDictionaryReader::Open(*file, 0);
    ASSERT_TRUE(dictionary);
    // Cold seek over 64 blocks (~6 binary search steps) should touch only the
    // single term_index page and the final target leaf, not intermediate
    // leaves.
    const auto before = (*file)->start_read_stats().range_reads;
    auto found = (*dictionary)->seek("t002345");
    ASSERT_TRUE(found);
    EXPECT_EQ(2345u, found->ordinal());
    const auto reads = (*file)->read_stats().range_reads - before;
    // 1 term_index page + 1 target terms leaf + 1 metadata slice (or merged)
    EXPECT_LE(reads, 4u);
  }
  // Corrupting a persisted fence prefix must be caught by verify().
  format::Metadata metadata;
  std::vector<std::pair<std::string, std::string>> sections;
  {
    auto source = FtsContainerReader::Open(path_, false);
    ASSERT_TRUE(source);
    metadata = (*source)->metadata();
    for (const auto &section : metadata.sections) {
      auto range = (*source)->read(section.name, 0, section.length);
      ASSERT_TRUE(range);
      sections.emplace_back(section.name, range->view());
    }
  }
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto writer = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(writer);
  for (auto &section : sections) {
    if (section.first == "field.0.term_index") {
      section.second[48] ^= 0x01;  // Mutate block 0 fence_prefix.
    }
    ASSERT_TRUE((*writer)->begin_section(section.first).ok());
    ASSERT_TRUE((*writer)->append(section.second).ok());
    ASSERT_TRUE((*writer)->end_section().ok());
  }
  metadata.sections.clear();
  ASSERT_TRUE((*writer)->finish(metadata).ok());
  auto file = FtsContainerReader::Open(path_, false);
  ASSERT_TRUE(file);
  auto dictionary = FtsDictionaryReader::Open(*file, 0);
  ASSERT_TRUE(dictionary);
  EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*dictionary)->verify().code());
}

TEST_F(FtsContainerTest, DirectoryRetirementDoesNotDoubleChargeRetiredOnly) {
  const std::string dir = workspace_->directory() + "/retire_dir_charge";
  ASSERT_TRUE(std::filesystem::create_directories(dir));
  const std::string child_path = dir + "/child.run";
  {
    std::ofstream out(child_path, std::ios::binary);
    out << std::string(1024, 'z');
  }
  auto queue = FtsRetirementQueue::Create();
  auto dir_owner = queue->track(dir, true, false);
  auto child_owner = queue->track(child_path, false, true);
  child_owner->register_bytes(1024, FtsFileOwner::Charge::kRetiredOnly);
  // Child is tracked as kRetiredOnly (entry.bytes == 0, file_bytes_ == 1024)
  // and marked for removal; retiring the parent directory must exclude it.
  dir_owner->retire_from_disk();
  EXPECT_EQ(0u, queue->retired_bytes());
  child_owner->retire();
  EXPECT_EQ(1024u, queue->retired_bytes());
  child_owner.reset();
  dir_owner.reset();
  queue->retry();
  EXPECT_EQ(0u, queue->retired_bytes());
}

TEST_F(FtsContainerTest, PublishFtsContainerRejectsUnfinishedEncoder) {
  auto queue = FtsRetirementQueue::Create();
  auto budget = std::make_shared<FtsReadBudget>(1024 * 1024);
  const std::string target = workspace_->directory() + "/unfinished.zfts";
  auto published =
      PublishFtsContainer(target, false, queue, budget, 1024 * 1024, 8,
                          [](FtsContainerWriter *writer) {
                            auto status = writer->begin_section("field.0.docs");
                            if (!status.ok()) {
                              return status;
                            }
                            status = writer->append("partial");
                            if (!status.ok()) {
                              return status;
                            }
                            return writer->end_section();
                            // Deliberately omit writer->finish(...).
                          });
  ASSERT_FALSE(published);
  EXPECT_EQ(StatusCode::FAILED_PRECONDITION, published.error().code());
  EXPECT_FALSE(std::filesystem::exists(target));
}

}  // namespace
}  // namespace zvec::fts
