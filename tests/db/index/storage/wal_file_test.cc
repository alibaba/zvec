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
#include <atomic>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <gtest/gtest.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include "db/common/file_helper.h"
#include "db/index/storage/wal/local_wal_file.h"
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

namespace {
class ObservedWal : public LocalWalFile {
 public:
  using LocalWalFile::LocalWalFile;
  ~ObservedWal() override {
    close();
  }

  bool wait_for_sync() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, std::chrono::seconds(5),
                             [&] { return calls > 0; });
  }

  std::atomic<size_t> calls{0};
  bool fail{false};
  size_t directory_calls{0};
  ailego::File::Identity synced_directory;
  bool fail_directory{false};
  std::function<void()> before_sync;

 protected:
  bool sync_file(ailego::File &file) override {
    if (file.read_only()) {
      synced_directory = file.identity();
      ++directory_calls;
      return !fail_directory && LocalWalFile::sync_file(file);
    }
    if (before_sync) {
      before_sync();
    }
    const bool ok = !fail && LocalWalFile::sync_file(file);
    std::lock_guard lock(mutex_);
    ++calls;
    changed_.notify_all();
    return ok;
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
};
}  // namespace

#ifndef _WIN32
TEST_F(WalFileTest, FirstSyncPersistsOriginalParentDirectoryOnce) {
  const std::string parent = "./data.wal.parent";
  ASSERT_TRUE(FileHelper::CreateDirectory(parent));
  const auto original = ailego::File::IdentifyPath(parent);
  ObservedWal wal(parent + "/records.wal");
  ASSERT_EQ(0, wal.open(WalOptions{0, true}));
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(0u, wal.directory_calls);

  // A later lookup by path would sync the replacement directory.
  ASSERT_TRUE(FileHelper::MoveFile(parent, parent + ".moved"));
  ASSERT_TRUE(FileHelper::CreateDirectory(parent));
  ASSERT_EQ(0, wal.append("first"));
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(original, wal.synced_directory);
  ASSERT_EQ(0, wal.append("second"));
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(2u, wal.calls.load());
  EXPECT_EQ(1u, wal.directory_calls);
}

TEST_F(WalFileTest, BackgroundDirectorySyncFailureLeavesPrefixUnconfirmed) {
  ObservedWal wal("data.wal.failed_directory");
  wal.fail_directory = true;
  const auto before = LocalWalFile::TotalSyncCount();
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 10}));
  ASSERT_EQ(0, wal.append("record"));
  ASSERT_TRUE(wal.wait_for_sync());
  EXPECT_NE(0, wal.sync(wal.last_sequence()));
  EXPECT_EQ(1u, wal.calls.load());
  EXPECT_EQ(1u, wal.directory_calls);
  EXPECT_EQ(ailego::File::IdentifyPath("."), wal.synced_directory);
  EXPECT_EQ(before, LocalWalFile::TotalSyncCount());
  EXPECT_NE(0, wal.append("after failure"));
  EXPECT_NE(0, wal.remove());
  EXPECT_TRUE(FileHelper::FileExists("data.wal.failed_directory"));
}
#endif

TEST_F(WalFileTest, IdleWriterSyncsOnceAndReusesDurablePrefix) {
  ObservedWal wal("./data.wal.timer");
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 15}));
  ASSERT_EQ(0, wal.append("first"));
  ASSERT_TRUE(wal.wait_for_sync());
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(1u, wal.calls.load());
  ASSERT_EQ(0, wal.append("second"));
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(2u, wal.calls.load());
}

TEST_F(WalFileTest, DisabledTimerStillAllowsExplicitSync) {
  ObservedWal wal("./data.wal.manual");
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 0}));
  ASSERT_EQ(0, wal.append("record"));
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(0u, wal.calls.load());
  ASSERT_EQ(0, wal.flush());
  ASSERT_EQ(0, wal.flush());
  EXPECT_EQ(1u, wal.calls.load());
}

TEST_F(WalFileTest, BackgroundFailureStopsWritesAndExplicitSync) {
  ObservedWal wal("./data.wal.failed");
  wal.fail = true;
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 10}));
  ASSERT_EQ(0, wal.append("record"));
  ASSERT_TRUE(wal.wait_for_sync());
  EXPECT_NE(0, wal.flush());
  EXPECT_NE(0, wal.append("after failure"));
  EXPECT_EQ(1u, wal.calls.load());
}

TEST_F(WalFileTest, AppendDuringSyncNeedsAnotherSync) {
  std::promise<void> started;
  std::promise<void> resume;
  auto resume_signal = resume.get_future();
  ObservedWal wal("./data.wal.inflight");
  wal.before_sync = [&] {
    if (wal.calls == 0) {
      started.set_value();
      EXPECT_EQ(resume_signal.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
    }
  };
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 15}));
  ASSERT_EQ(0, wal.append("first"));
  ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(0, wal.append("second"));
  resume.set_value();
  EXPECT_EQ(0, wal.flush());
  EXPECT_EQ(2u, wal.calls.load());
}

TEST_F(WalFileTest, WaiterDoesNotSyncWritesAfterItsTarget) {
  std::promise<void> started;
  std::promise<void> resume;
  auto resume_signal = resume.get_future();
  ObservedWal wal("./data.wal.group");
  wal.before_sync = [&] {
    if (wal.calls == 0) {
      started.set_value();
      EXPECT_EQ(resume_signal.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
    }
  };
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 0}));
  ASSERT_EQ(0, wal.append("first"));
  auto leader = std::async(std::launch::async, [&] { return wal.flush(); });
  ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  const auto target = wal.last_sequence();
  auto waiter = std::async(std::launch::async,
                           [&wal, target] { return wal.sync(target); });
  EXPECT_EQ(0, wal.append("second"));
  resume.set_value();
  EXPECT_EQ(0, leader.get());
  EXPECT_EQ(0, waiter.get());
  EXPECT_EQ(1u, wal.calls.load());
  EXPECT_EQ(0, wal.flush());
  EXPECT_EQ(2u, wal.calls.load());
}

TEST_F(WalFileTest, ClosingRejectsNewSyncWhileWorkerFinishes) {
  std::promise<void> started;
  std::promise<void> resume;
  auto resume_signal = resume.get_future();
  ObservedWal wal("./data.wal.closing");
  wal.before_sync = [&] {
    if (wal.calls == 1) {
      started.set_value();
      EXPECT_EQ(resume_signal.wait_for(std::chrono::seconds(10)),
                std::future_status::ready);
    }
  };
  ASSERT_EQ(0, wal.open(WalOptions{0, true, false, 10}));
  ASSERT_EQ(0, wal.append("durable"));
  ASSERT_EQ(0, wal.flush());
  const auto durable = wal.last_sequence();
  ASSERT_EQ(0, wal.append("first"));
  ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  ASSERT_EQ(0, wal.append("second"));
  const auto target = wal.last_sequence();
  auto waiter =
      std::async(std::launch::async, [&] { return wal.sync(target); });
  auto closing = std::async(std::launch::async, [&] { return wal.close(); });
  EXPECT_EQ(waiter.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(0, wal.sync(durable));
  resume.set_value();
  EXPECT_NE(0, waiter.get());
  EXPECT_EQ(0, closing.get());
  EXPECT_EQ(2u, wal.calls.load());
}

TEST_F(WalFileTest, PinnedWalAcknowledgesOnlySuccessfullySyncedRecords) {
  const std::string path = "./data.wal.retired";
  auto writer = WalFile::Create(path);
  ASSERT_EQ(0, writer->open(WalOptions{0, true}));
  ASSERT_EQ(0, writer->append("old"));
  // Pause a caller after it releases the segment lock with this WAL and target.
  auto pinned = writer;
  const auto target = pinned->last_sequence();
  ASSERT_EQ(0, writer->flush());
  ASSERT_EQ(0, writer->remove());
  writer = WalFile::Create(path);
  ASSERT_EQ(0, writer->open(WalOptions{0, true}));
  ASSERT_EQ(0, writer->append("new"));
  const auto before = LocalWalFile::TotalSyncCount();
  EXPECT_EQ(0, pinned->sync(target));
  EXPECT_EQ(before, LocalWalFile::TotalSyncCount());
  ASSERT_EQ(0, writer->flush());
  EXPECT_EQ(before + 1, LocalWalFile::TotalSyncCount());

  ObservedWal failed("./data.wal.retire_failure");
  ASSERT_EQ(0, failed.open(WalOptions{1, true}));
  failed.fail = true;
  EXPECT_NE(0, failed.append("threshold sync fails"));
  const auto failed_target = failed.last_sequence();
  EXPECT_NE(0, failed.remove());
  EXPECT_NE(0, failed.sync(failed_target));
  EXPECT_TRUE(FileHelper::FileExists("./data.wal.retire_failure"));
}

TEST_F(WalFileTest, ReopenedDirtyWalCanSyncWithTimerDisabled) {
  ObservedWal wal("./data.wal.reopen_manual");
  ASSERT_EQ(0, wal.open(WalOptions{0, true}));
  ASSERT_EQ(0, wal.append("record"));
  ASSERT_EQ(0, wal.close());
  ASSERT_EQ(0, wal.open(WalOptions{}));
  EXPECT_EQ(0u, wal.calls.load());
  EXPECT_EQ(0u, wal.directory_calls);
  EXPECT_EQ(0, wal.sync(wal.last_sequence()));
  EXPECT_EQ(1u, wal.calls.load());
#ifndef _WIN32
  EXPECT_EQ(1u, wal.directory_calls);
#endif
}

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
