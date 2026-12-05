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

#include <zvec/db/status.h>
#ifdef _MSC_VER
#define _ALLOW_KEYWORD_MACROS
#endif
#define private public
#define protected public
#include "db/index/storage/wal/wal_file.h"
#undef private
#undef protected

#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <stdio.h>
#include <fstream>
#include <iterator>
#include <gtest/gtest.h>
#if GTEST_HAS_DEATH_TEST && !defined(_WIN32)
#include <sys/resource.h>
#include <csignal>
#include <cstdlib>
#endif
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_format.h"
#include "tests/test_util.h"

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

using namespace zvec;
using SegmentID = uint32_t;

class WalFileTest : public testing::Test {
 protected:
  void SetUp() override {
    zvec::test_util::RemoveTestFiles("./data.wal.*");
  }

  void TearDown() override {}
};

TEST_F(WalFileTest, ReadOnlyRejectsWritesAndPreservesRecords) {
  const std::string path = "./data.wal.readonly";
  auto wal = WalFile::Create(path);
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->append("record"));
  ASSERT_EQ(0, wal->flush());
  ASSERT_EQ(0, wal->close());
  auto snapshot = [&]() {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file),
                       std::istreambuf_iterator<char>());
  };
  const auto before = snapshot();

  options.create_new = false;
  options.read_only = true;
  ASSERT_EQ(0, wal->open(options));
  ASSERT_TRUE(wal->has_record());
  EXPECT_NE(0, wal->append("forbidden"));
  EXPECT_NE(0, wal->flush());
  EXPECT_NE(0, wal->remove());
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("record", wal->next());
  EXPECT_TRUE(wal->next().empty());
  ASSERT_EQ(0, wal->close());
  EXPECT_NE(0, wal->remove());
  EXPECT_EQ(before, snapshot());

  options.read_only = false;
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->append("writable again"));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("record", wal->next());
  EXPECT_EQ("writable again", wal->next());
  EXPECT_TRUE(wal->next().empty());
  EXPECT_EQ(0, wal->remove());
}

TEST_F(WalFileTest, ReadOnlyCannotCreateWal) {
  const std::string path = "./data.wal.readonly_create";
  auto wal = WalFile::Create(path);
  WalOptions options;
  options.create_new = true;
  options.read_only = true;
  EXPECT_NE(0, wal->open(options));
  EXPECT_FALSE(FileHelper::FileExists(path));
}

#if GTEST_HAS_DEATH_TEST && !defined(_WIN32)
TEST_F(WalFileTest, IncompleteEpochHeaderCanBeRetriedAtTheSamePath) {
  const std::string path = "./data.wal.partial_epoch";
  WalOptions options;
  options.create_new = true;
  options.epoch = 1;
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  // Limit only the child so the real header write fails after creating a file.
  ASSERT_EXIT(
      {
        struct rlimit limit {};
        if (getrlimit(RLIMIT_FSIZE, &limit) != 0 ||
            std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
          std::_Exit(2);
        }
        limit.rlim_cur = 1;
        if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
          std::_Exit(2);
        }
        std::_Exit(WalFile::Create(path)->open(options) == 0 ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
  ASSERT_FALSE(FileHelper::FileExists(path));
  WalFilePtr wal;
  ASSERT_EQ(0, WalFile::CreateAndOpen(path, options, &wal));
  ASSERT_EQ(0, wal->append("first"));
  EXPECT_NE(0, WalFile::Create(path)->open(options));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("first", wal->next());
  EXPECT_EQ(0, wal->remove());
}

TEST_F(WalFileTest, ShortEpochAppendRollsBackAndStopsFurtherWrites) {
  const std::string path = "./data.wal.short_append";
  WalOptions options;
  options.create_new = true;
  options.epoch = 1;
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        WalFilePtr wal;
        struct rlimit limit {};
        if (WalFile::CreateAndOpen(path, options, &wal) != 0 ||
            wal->append("first") != 0 || wal->flush() != 0 ||
            getrlimit(RLIMIT_FSIZE, &limit) != 0 ||
            std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
          std::_Exit(2);
        }
        const auto original = limit;
        limit.rlim_cur = wal->size_bytes() + 13;
        if (setrlimit(RLIMIT_FSIZE, &limit) != 0 ||
            wal->append("partial") == 0 ||
            setrlimit(RLIMIT_FSIZE, &original) != 0) {
          std::_Exit(2);
        }
        std::_Exit(wal->append("later") != 0 && wal->flush() != 0 ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
  options.create_new = false;
  WalFilePtr wal;
  ASSERT_EQ(0, WalFile::CreateAndOpen(path, options, &wal));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("first", wal->next());
  auto end = wal->next_checked();
  ASSERT_TRUE(end);
  EXPECT_EQ(WalReadResult::State::kEnd, end->state);
  EXPECT_EQ(0, wal->append("later"));
  EXPECT_EQ(0, wal->remove());
}
#endif

TEST_F(WalFileTest, EpochOperationChecksIdentityAndWireLayout) {
  WalOperation op;
  op.epoch = 0x102;
  op.sequence = 8;
  op.kind = WalOperation::Kind::kReplace;
  op.old_id = 11;
  op.new_id = 15;
  op.parent_row = 3;
  op.schema_identity[0] = 22;
  op.payload = std::string_view("a\0z", 3);
  auto encoded = op.encode();
  ASSERT_TRUE(encoded.has_value());
  std::string expected(84, '\0');
  expected.replace(0, 8, "ZVWALOP1");
  expected[8] = 2;
  expected[9] = 1;
  expected[16] = 8;
  expected[24] = 2;
  expected[28] = 22;
  expected[60] = 11;
  expected[68] = 15;
  expected[76] = 3;
  expected[80] = 3;
  expected.append(op.payload);
  EXPECT_EQ(expected, *encoded);
  auto decoded = WalOperation::Decode(*encoded);
  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(op.payload, decoded->payload);
  EXPECT_EQ(op.schema_identity, decoded->schema_identity);
  EXPECT_EQ(op.parent_row, decoded->parent_row);
  for (size_t i = 0; i < encoded->size(); ++i) {
    EXPECT_FALSE(WalOperation::Decode(std::string_view(*encoded).substr(0, i)));
  }
  op.old_id = op.new_id;
  EXPECT_FALSE(op.encode());
}

TEST_F(WalFileTest, EpochReaderSeparatesTailDamageFromChecksumFailure) {
  const std::string path = "data.wal.epoch";
  WalOptions options;
  options.create_new = true;
  options.epoch = 4;
  auto wal = WalFile::Create(path);
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->append("first"));
  ASSERT_EQ(0, wal->append("second"));
  ASSERT_EQ(0, wal->close());
  options.create_new = false;
  options.epoch = 5;
  EXPECT_NE(0, wal->open(options));
  wal = WalFile::Create(path);
  options.epoch = 4;
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  ASSERT_TRUE(file.truncate(file.size() - 1));
  file.close();
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->prepare_for_read());
  auto result = wal->next_checked();
  ASSERT_TRUE(result);
  EXPECT_EQ("first", result->data);
  result = wal->next_checked();
  ASSERT_TRUE(result);
  EXPECT_EQ(WalReadResult::State::kTruncatedTail, result->state);
  ASSERT_TRUE(wal->discard_truncated_tail().ok());
  ASSERT_EQ(0, wal->append("third"));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("first", wal->next());
  EXPECT_EQ("third", wal->next());
  result = wal->next_checked();
  ASSERT_TRUE(result);
  EXPECT_EQ(WalReadResult::State::kEnd, result->state);
  ASSERT_EQ(0, wal->close());
  ASSERT_TRUE(file.open(path, false));
  const char other = 'X';
  ASSERT_EQ(1u, file.write(64 + 12, &other, 1));
  file.close();
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_FALSE(wal->next_checked());
  EXPECT_FALSE(wal->discard_truncated_tail().ok());
  EXPECT_EQ(0, wal->remove());
}

TEST_F(WalFileTest, EpochReaderRepairsOnlyAnEntirelyZeroSuffix) {
  const std::string path = "zero-tail.epoch";
  WalOptions options;
  options.epoch = 7;
  options.create_new = true;
  auto wal = WalFile::Create(path);
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->append("committed"));
  ASSERT_EQ(0, wal->close());
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  const auto valid_size = file.size();
  const std::string zeros(9000, '\0');
  ASSERT_EQ(zeros.size(), file.write(valid_size, zeros.data(), zeros.size()));
  ASSERT_EQ(1u, file.write(valid_size + zeros.size(), "x", 1));
  file.close();
  options.create_new = false;
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->prepare_for_read());
  ASSERT_EQ("committed", wal->next());
  EXPECT_FALSE(wal->next_checked());
  EXPECT_FALSE(wal->discard_truncated_tail().ok());
  ASSERT_EQ(0, wal->close());
  ASSERT_TRUE(file.open(path, false));
  ASSERT_TRUE(file.truncate(valid_size + zeros.size()));
  file.close();
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->prepare_for_read());
  ASSERT_EQ("committed", wal->next());
  auto tail = wal->next_checked();
  ASSERT_TRUE(tail);
  EXPECT_EQ(WalReadResult::State::kTruncatedTail, tail->state);
  EXPECT_TRUE(wal->discard_truncated_tail().ok());
  EXPECT_EQ(valid_size, wal->size_bytes());
  EXPECT_EQ(0, wal->remove());
}

TEST_F(WalFileTest, CrossPageEpochTailRequiresAnUnfinishedTrailer) {
  enum class Damage { kTornTail, kTornInterior, kIntactTrailer };
  for (auto damage :
       {Damage::kTornTail, Damage::kTornInterior, Damage::kIntactTrailer}) {
    const std::string path = "./data.wal.page_tail";
    WalOptions options;
    options.create_new = true;
    options.epoch = 9;
    WalFilePtr wal;
    ASSERT_EQ(0, WalFile::CreateAndOpen(path, options, &wal));
    constexpr size_t page = 16384;
    // Place the second frame header at the end of a page and its entire
    // payload on the following page.
    const std::string first(page - wal->size_bytes() - 12 - 4 - 12, 'f');
    ASSERT_EQ(0, wal->append(std::string(first)));
    ASSERT_EQ(0, wal->flush());
    const size_t second = wal->size_bytes();
    ASSERT_EQ(page, second + 12);
    ASSERT_EQ(0, wal->append(std::string(4096, 's')));
    const auto size = wal->size_bytes();
    if (damage == Damage::kTornInterior) {
      ASSERT_EQ(0, wal->append("later"));
    }
    const auto file_size = wal->size_bytes();
    ASSERT_EQ(0, wal->close());
    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    // Model a partial last sector or a corrupt payload with an intact marker.
    const auto keep = damage == Damage::kIntactTrailer ? 4 : 0;
    const std::string zeros(size - page - 128 - keep, '\0');
    ASSERT_EQ(zeros.size(), file.write(page + 128, zeros.data(), zeros.size()));
    file.close();
    options.create_new = false;
    ASSERT_EQ(0, wal->open(options));
    ASSERT_EQ(0, wal->prepare_for_read());
    ASSERT_EQ(first, wal->next());
    auto result = wal->next_checked();
    if (damage == Damage::kTornTail) {
      ASSERT_TRUE(result);
      EXPECT_EQ(WalReadResult::State::kTruncatedTail, result->state);
      ASSERT_TRUE(wal->discard_truncated_tail().ok());
      EXPECT_EQ(second, wal->size_bytes());
      ASSERT_EQ(0, wal->append("replacement"));
      ASSERT_EQ(0, wal->prepare_for_read());
      EXPECT_EQ(first, wal->next());
      EXPECT_EQ("replacement", wal->next());
    } else {
      EXPECT_FALSE(result);
      EXPECT_FALSE(wal->discard_truncated_tail().ok());
      EXPECT_EQ(file_size, wal->size_bytes());
    }
    ASSERT_EQ(0, wal->remove());
  }
}

TEST_F(WalFileTest, TornEpochHeaderAndTrailerRequireAZeroSuffix) {
  constexpr size_t page = 16384;
  constexpr size_t header = 12, trailer = 4, payload = 513;
  const std::string path = "./data.wal.zero_suffix";
  auto check = [&](size_t persisted, bool later_record, bool invalid_prefix) {
    SCOPED_TRACE(testing::Message()
                 << persisted << " " << later_record << " " << invalid_prefix);
    WalOptions options;
    options.epoch = 1;
    options.create_new = true;
    WalFilePtr wal;
    ASSERT_EQ(0, WalFile::CreateAndOpen(path, options, &wal));
    const std::string first(
        page - wal->size_bytes() - header - trailer - persisted, 'f');
    ASSERT_EQ(0, wal->append(std::string(first)));
    ASSERT_EQ(0, wal->flush());
    const auto boundary = wal->size_bytes();
    ASSERT_EQ(page, boundary + persisted);
    ASSERT_EQ(0, wal->append(std::string(payload, 'x')));
    const auto frame_end = wal->size_bytes();
    if (later_record || persisted < header) {
      ASSERT_EQ(0, wal->append(std::string(page, 'y')));
    }
    const auto end = wal->size_bytes();
    ASSERT_EQ(0, wal->close());

    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    const std::string zeros((later_record ? frame_end : end) - page, '\0');
    ASSERT_EQ(zeros.size(), file.write(page, zeros.data(), zeros.size()));
    if (invalid_prefix) {
      ASSERT_EQ(1u, file.write(page - 1, "!", 1));
    }
    file.close();
    options.create_new = false;
    ASSERT_EQ(0, wal->open(options));
    ASSERT_EQ(0, wal->prepare_for_read());
    ASSERT_EQ(first, wal->next());
    auto result = wal->next_checked();
    if (later_record || invalid_prefix) {
      EXPECT_FALSE(result);
      EXPECT_FALSE(wal->discard_truncated_tail().ok());
      EXPECT_EQ(end, wal->size_bytes());
    } else {
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(WalReadResult::State::kTruncatedTail, result->state);
      ASSERT_TRUE(wal->discard_truncated_tail().ok());
      EXPECT_EQ(boundary, wal->size_bytes());
      ASSERT_EQ(0, wal->append("replacement"));
      ASSERT_EQ(0, wal->prepare_for_read());
      EXPECT_EQ(first, wal->next());
      EXPECT_EQ("replacement", wal->next());
    }
    ASSERT_EQ(0, wal->remove());
  };
  for (size_t n = 1; n < header; ++n) {
    ASSERT_NO_FATAL_FAILURE(check(n, false, false));
    ASSERT_NO_FATAL_FAILURE(check(n, true, false));
  }
  for (size_t n = 0; n < trailer; ++n) {
    ASSERT_NO_FATAL_FAILURE(check(header + payload + n, false, false));
    ASSERT_NO_FATAL_FAILURE(check(header + payload + n, true, false));
  }
  ASSERT_NO_FATAL_FAILURE(check(5, false, true));
  ASSERT_NO_FATAL_FAILURE(check(header + payload + 2, false, true));
}

TEST_F(WalFileTest, ReopenedVersionOneEpochKeepsItsOriginalFrameLayout) {
  const std::string path = "./data.wal.epoch_v1";
  WalOptions options;
  options.epoch = 11;
  std::string header("ZVWALE01");
  fts::format::AppendU64(options.epoch, &header);
  header.resize(32, '\0');
  fts::format::Sha256 hash;
  hash.update(header);
  const auto digest = hash.digest();
  header.append(reinterpret_cast<const char *>(digest.data()), digest.size());
  ailego::File file;
  ASSERT_TRUE(file.create_exclusive(path.c_str()));
  ASSERT_EQ(header.size(), file.write(header.data(), header.size()));
  file.close();
  WalFilePtr wal;
  ASSERT_EQ(0, WalFile::CreateAndOpen(path, options, &wal));
  ASSERT_EQ(0, wal->append("record"));
  EXPECT_EQ(header.size() + 12 + 6, wal->size_bytes());
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("record", wal->next());
  EXPECT_EQ(0, wal->remove());
}

TEST_F(WalFileTest, TestGeneral) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);

  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 0;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 100 same record
  for (size_t i = 0; i < 100; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // add 100-200 record
  wal_option.create_new = false;
  wal_option.max_docs_wal_flush = 1;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 100; i < 200; i++) {
    std::string record = "hello";
    ret = wal_file->append(record + std::to_string(i));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // reopen and add next 100 record
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 200; i < 300; i++) {
    std::string record = "hello";
    ret = wal_file->append(record + std::to_string(i));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // reopen and add batch model 100 record
  wal_option.max_docs_wal_flush = 10;
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 300; i < 400; i++) {
    std::string record = "hello";
    ret = wal_file->append(record + std::to_string(i));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    if (idx < 100) {
      ASSERT_EQ(record, "hello");
    } else {
      ASSERT_EQ(record, std::string("hello") + std::to_string(idx));
    }
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 400);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}

void do_append(WalFile *wal_file, size_t number) {
  std::string record = "hello" + std::to_string(number);
  int ret = wal_file->append(std::move(record));
  ASSERT_EQ(ret, 0);
}

TEST_F(WalFileTest, TestMultiThread) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  ailego::ThreadPool pool(10, false);
  for (size_t i = 0; i < 10000; i++) {
    pool.execute(do_append, wal_file.get(), i);
  }
  pool.wait_finish();
  wal_file->flush();
  wal_file->close();

  // reopen for batch model
  wal_option.create_new = false;
  wal_option.max_docs_wal_flush = 1000;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 10000; i < 20000; i++) {
    pool.execute(do_append, wal_file.get(), i);
  }
  pool.wait_finish();
  wal_file->flush();
  wal_file->close();

  // reopen for batch model
  wal_option.create_new = false;
  wal_option.max_docs_wal_flush = 0;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 20000; i < 30000; i++) {
    pool.execute(do_append, wal_file.get(), i);
  }
  pool.wait_finish();
  wal_file->flush();
  wal_file->close();

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 30000);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestBoundaryCondition) {
  // read empty file
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  uint32_t idx = 0;
  std::string record = wal_file->next();
  while (!record.empty()) {
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // write and read binary struct
  std::vector<uint8_t> bin_v{0, 1, 2, 3};
  std::string str(bin_v.begin(), bin_v.end());
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  ret = wal_file->append(std::move(str));
  ASSERT_EQ(ret, 0);
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record.size(), 4);
    for (size_t i = 0; i < 4; i++) {
      ASSERT_EQ(record[i], i);
    }
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 1);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);


  // write very large record 4Mb
  size_t big_data_size = 4 * 1024 * 1024;
  std::vector<uint8_t> big_data(big_data_size);
  for (size_t i = 0; i < big_data_size; i++) {
    big_data[i] = i % 256;
  }
  str.clear();
  str.assign((const char *)big_data.data(), big_data_size);
  wal_option.create_new = true;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  ret = wal_file->append(std::move(str));
  ASSERT_EQ(ret, 0);
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record.size(), big_data_size);
    for (size_t i = 0; i < big_data_size; i++) {
      ASSERT_EQ((uint8_t)record[i], i % 256);
    }
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 1);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);

  // batch model 100, just add 99 record and close
  wal_option.max_docs_wal_flush = 100;
  wal_option.create_new = true;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  for (size_t i = 0; i < 99; i++) {
    std::string record = "hello";
    ret = wal_file->append(record + std::to_string(i));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);
  idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, std::string("hello") + std::to_string(idx));
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 99);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}

TEST_F(WalFileTest, TestNotExistErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  // reopen for read
  WalOptions wal_option;
  wal_option.create_new = false;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, -1);
}


TEST_F(WalFileTest, TestFirstErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  // destory first record
  lseek(wal_fd, 64 + 8, SEEK_SET);
  // write err data
  char buf[6] = "nihao";
  write(wal_fd, buf, 5);
  close(wal_fd);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 0);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestMiddleErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  // destory middle record
  lseek(wal_fd, 64 + 13 * 5 + 8, SEEK_SET);
  // write err data
  char buf[6] = "nihao";
  write(wal_fd, buf, 5);
  close(wal_fd);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 5);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestLastErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // destory last record
  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  off_t fsize = lseek(wal_fd, 0, SEEK_END);
  close(wal_fd);
  truncate(wal_path.c_str(), (fsize - 4));

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 9);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestLengthSmallErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // write error length
  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  uint32_t err_length = 2;
  lseek(wal_fd, 64, SEEK_SET);
  write(wal_fd, (const void *)&err_length, 4);
  close(wal_fd);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 0);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestLengthBigErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // write error length
  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  uint32_t err_length = 200;  // exceed file size 130

  lseek(wal_fd, 64, SEEK_SET);
  write(wal_fd, (const void *)&err_length, 4);
  close(wal_fd);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 0);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}


TEST_F(WalFileTest, TestCRCErrorCase) {
  std::string dir_path = "./";
  SegmentID segment_id = 0;
  std::string wal_file_path =
      FileHelper::MakeFilePath(dir_path, FileID::WAL_FILE, segment_id);
  WalFilePtr wal_file = WalFile::Create(wal_file_path);
  ASSERT_TRUE(wal_file != nullptr);

  WalOptions wal_option;
  wal_option.create_new = true;
  wal_option.max_docs_wal_flush = 1;
  int ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  // add 10 same record
  for (size_t i = 0; i < 10; i++) {
    ret = wal_file->append(std::string("hello"));
    ASSERT_EQ(ret, 0);
  }
  ret = wal_file->flush();
  ASSERT_EQ(ret, 0);
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);

  // write error crc
  std::string wal_path = ailego::StringHelper::Concat(
      dir_path, "data.wal.", std::to_string(segment_id));
  int wal_fd = open(wal_path.c_str(), O_RDWR, 0644);
  ASSERT_GT(wal_fd, 0);
  // second record crc 64+(4+4+len(hello))+4
  lseek(wal_fd, 64 + 17, SEEK_SET);
  uint32_t err_crc = 123;
  write(wal_fd, (const void *)&err_crc, 4);
  close(wal_fd);

  // reopen for read
  wal_option.create_new = false;
  ret = wal_file->open(wal_option);
  ASSERT_EQ(ret, 0);

  uint32_t idx = 0;
  ret = wal_file->prepare_for_read();
  ASSERT_EQ(ret, 0);
  std::string record = wal_file->next();
  while (!record.empty()) {
    ASSERT_EQ(record, "hello");
    record = wal_file->next();
    idx++;
  }
  ASSERT_EQ(idx, 1);
  // close
  ret = wal_file->close();
  ASSERT_EQ(ret, 0);
  // remove
  ret = wal_file->remove();
  ASSERT_EQ(ret, 0);
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
