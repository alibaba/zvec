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

#include "db/index/storage/wal/wal_file.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <sys/resource.h>
#include <signal.h>
#endif
#include <gtest/gtest.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/common/file_helper.h"
#include "db/index/storage/wal/local_wal_file.h"
#include "tests/test_util.h"

using namespace zvec;
using SegmentID = uint32_t;

class WalFileTest : public testing::Test {
 protected:
  void SetUp() override {
    zvec::test_util::RemoveTestFiles("./data.wal.*");
  }

  void TearDown() override {
    zvec::test_util::RemoveTestFiles("./data.wal.*");
  }

  std::string read_record(const WalFilePtr &wal_file) {
    auto result = wal_file->next();
    EXPECT_TRUE(result.has_value())
        << (result.has_value() ? "" : result.error().message());
    if (!result.has_value() || !result.value().has_value()) return {};
    return std::move(result.value().value());
  }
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
  EXPECT_EQ("record", read_record(wal));
  EXPECT_TRUE(read_record(wal).empty());
  ASSERT_EQ(0, wal->close());
  EXPECT_NE(0, wal->remove());
  EXPECT_EQ(before, snapshot());

  options.read_only = false;
  ASSERT_EQ(0, wal->open(options));
  ASSERT_EQ(0, wal->append("writable again"));
  ASSERT_EQ(0, wal->prepare_for_read());
  EXPECT_EQ("record", read_record(wal));
  EXPECT_EQ("writable again", read_record(wal));
  EXPECT_TRUE(read_record(wal).empty());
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
  std::string record = read_record(wal_file);
  while (!record.empty()) {
    if (idx < 100) {
      ASSERT_EQ(record, "hello");
    } else {
      ASSERT_EQ(record, std::string("hello") + std::to_string(idx));
    }
    record = read_record(wal_file);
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
  int ret = wal_file->append(record);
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
  std::string record = read_record(wal_file);
  std::unordered_set<std::string> records;
  while (!record.empty()) {
    ASSERT_TRUE(records.insert(std::move(record)).second);
    record = read_record(wal_file);
    idx++;
  }
  ASSERT_EQ(idx, 30000);
  for (size_t i = 0; i < idx; ++i) {
    ASSERT_EQ(records.count("hello" + std::to_string(i)), 1u);
  }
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
  ASSERT_EQ(wal_file->prepare_for_read(), 0);
  uint32_t idx = 0;
  std::string record = read_record(wal_file);
  while (!record.empty()) {
    record = read_record(wal_file);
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
  ret = wal_file->append(str);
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
  record = read_record(wal_file);
  while (!record.empty()) {
    ASSERT_EQ(record.size(), 4);
    for (size_t i = 0; i < 4; i++) {
      ASSERT_EQ(record[i], i);
    }
    record = read_record(wal_file);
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
  ret = wal_file->append(str);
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
  record = read_record(wal_file);
  while (!record.empty()) {
    ASSERT_EQ(record.size(), big_data_size);
    for (size_t i = 0; i < big_data_size; i++) {
      ASSERT_EQ((uint8_t)record[i], i % 256);
    }
    record = read_record(wal_file);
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
  record = read_record(wal_file);
  while (!record.empty()) {
    ASSERT_EQ(record, std::string("hello") + std::to_string(idx));
    record = read_record(wal_file);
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


TEST_F(WalFileTest, CorruptRecordStopsReadingAndBlocksAppends) {
  const std::string path = "./data.wal.bad";
  constexpr size_t header = 64;
  constexpr size_t frame = 8 + 5;
  struct Damage {
    size_t index;
    size_t offset;
    uint32_t value;
  };
  // First, middle and last payloads, a short length and a bad checksum.
  for (const auto damage : {Damage{0, 8, 0}, Damage{5, 8, 0}, Damage{9, 8, 0},
                            Damage{0, 0, 2}, Damage{1, 4, 123}}) {
    SCOPED_TRACE(damage.index);
    auto wal = WalFile::Create(path);
    ASSERT_EQ(wal->open(WalOptions{0, true}), 0);
    for (int i = 0; i < 10; ++i) ASSERT_EQ(wal->append("hello"), 0);
    ASSERT_EQ(wal->close(), 0);

    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    const auto pos = header + damage.index * frame + damage.offset;
    ASSERT_EQ(file.write(pos, &damage.value, sizeof(damage.value)),
              sizeof(damage.value));
    file.close();
    ASSERT_EQ(wal->open(WalOptions{}), 0);
    ASSERT_EQ(wal->prepare_for_read(), 0);
    for (size_t i = 0; i < damage.index; ++i) {
      ASSERT_EQ(read_record(wal), "hello");
    }
    auto result = wal->next();
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
    const auto &message = result.error().message();
    EXPECT_NE(message.find("CRC mismatch"), std::string::npos) << message;
    EXPECT_NE(message.find("byte offset " +
                           std::to_string(header + damage.index * frame)),
              std::string::npos)
        << message;
    EXPECT_NE(wal->append("after corruption"), 0);
    EXPECT_NE(wal->flush(), 0);
    ASSERT_EQ(wal->close(), 0);

    // An append after reopen must not bypass validation of the existing log.
    ASSERT_EQ(wal->open(WalOptions{}), 0);
    EXPECT_NE(wal->append("after reopen"), 0);
    ASSERT_EQ(wal->close(), 0);
    ASSERT_TRUE(file.open(path, true));
    EXPECT_EQ(file.size(), header + 10 * frame);
    file.close();
    ASSERT_EQ(wal->remove(), 0);
  }
}

TEST_F(WalFileTest, IncompleteLargeFrameDoesNotAllocateDeclaredSize) {
  const std::string path = "./data.wal.length";
  auto wal = WalFile::Create(path);
  ASSERT_EQ(wal->open(WalOptions{0, true}), 0);
  ASSERT_EQ(wal->append("prefix"), 0);
  ASSERT_EQ(wal->append("partial"), 0);
  ASSERT_EQ(wal->close(), 0);

  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  const auto length = std::numeric_limits<uint32_t>::max();
  ASSERT_EQ(file.write(64 + 8 + 6, &length, sizeof(length)), sizeof(length));
  file.close();

  ASSERT_EQ(wal->open(WalOptions{}), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "prefix");
  auto end = wal->next();
  ASSERT_TRUE(end.has_value());
  EXPECT_FALSE(end.value().has_value());
}

TEST_F(WalFileTest, AppendAfterReopenRepairsOnlyIncompleteTail) {
  const std::string path = "./data.wal.reopen";
  for (const bool read_first : {false, true}) {
    SCOPED_TRACE(read_first);
    auto wal = WalFile::Create(path);
    ASSERT_EQ(wal->open(WalOptions{0, true}), 0);
    ASSERT_EQ(wal->append("a"), 0);
    ASSERT_EQ(wal->append("unread"), 0);
    ASSERT_EQ(wal->append("incomplete"), 0);
    ASSERT_EQ(wal->close(), 0);
    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    ASSERT_TRUE(file.truncate(file.size() - 1));
    file.close();

    ASSERT_EQ(wal->open(WalOptions{}), 0);
    if (read_first) {
      ASSERT_EQ(wal->prepare_for_read(), 0);
      ASSERT_EQ(read_record(wal), "a");
    }
    ASSERT_EQ(wal->append("new"), 0);
    ASSERT_EQ(wal->append("last"), 0);
    ASSERT_EQ(wal->prepare_for_read(), 0);
    EXPECT_EQ(read_record(wal), "a");
    EXPECT_EQ(read_record(wal), "unread");
    EXPECT_EQ(read_record(wal), "new");
    EXPECT_EQ(read_record(wal), "last");
    EXPECT_TRUE(read_record(wal).empty());
    ASSERT_EQ(wal->remove(), 0);
  }
}

#if !defined(_WIN32) && GTEST_HAS_DEATH_TEST
TEST_F(WalFileTest, FailedAppendRestoresPreviousBoundary) {
  // Keep the file size limit and SIGXFSZ disposition in a child process.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  const std::string path = "./data.wal.shortwrite";
  ASSERT_EXIT(
      {
        auto wal = WalFile::Create(path);
        if (wal->open(WalOptions{0, true}) || wal->append("before")) {
          std::_Exit(1);
        }
        struct rlimit original;
        if (getrlimit(RLIMIT_FSIZE, &original) != 0 ||
            signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
          std::_Exit(2);
        }
        auto limit = original;
        // Force the write to stop inside the header, at the header boundary,
        // and inside the payload. The retry cannot exceed the same limit.
        for (size_t available : {3, 8, 10}) {
          limit.rlim_cur = 64 + 8 + 6 + available;
          if (setrlimit(RLIMIT_FSIZE, &limit) != 0) std::_Exit(3);
          if (wal->append("too large") == 0) std::_Exit(4);
        }
        if (setrlimit(RLIMIT_FSIZE, &original) != 0) std::_Exit(5);
        if (wal->append("after") || wal->flush()) std::_Exit(6);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  auto wal = WalFile::Create(path);
  ASSERT_EQ(wal->open(WalOptions{}), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "before");
  EXPECT_EQ(read_record(wal), "after");
  EXPECT_TRUE(read_record(wal).empty());
}
#endif

TEST_F(WalFileTest, FailedOpenDoesNotPublishAnUnusableHandle) {
  const std::string path = "./data.wal.retry";
  WalFilePtr wal;
  ASSERT_NE(WalFile::CreateAndOpen(path, WalOptions{}, &wal), 0);
  EXPECT_EQ(wal, nullptr);
  ASSERT_EQ(WalFile::CreateAndOpen(path, WalOptions{0, true}, &wal), 0);
  ASSERT_EQ(wal->append("preserved"), 0);
  ASSERT_NE(WalFile::CreateAndOpen(path, WalOptions{0, true}, &wal), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "preserved");
}

TEST_F(WalFileTest, RecordLargerThanFourMiBPreservesFollowingRecord) {
  const std::string path = "./data.wal.large";
  auto wal = WalFile::Create(path);
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(wal->open(options), 0);
  const std::string large(4 * 1024 * 1024 + 1024, 'x');
  ASSERT_EQ(wal->append("prefix"), 0);
  ASSERT_EQ(wal->append(large), 0);
  ASSERT_EQ(wal->append("suffix"), 0);
  ASSERT_EQ(wal->close(), 0);

  // Check the version-zero bytes independently of the new reader.
  {
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.is_open());
    uint64_t version = 1;
    file.read(reinterpret_cast<char *>(&version), sizeof(version));
    ASSERT_EQ(version, 0u);
    file.seekg(64);
    for (const auto payload :
         {std::string_view("prefix"), std::string_view(large),
          std::string_view("suffix")}) {
      uint32_t header[2]{};
      file.read(reinterpret_cast<char *>(header), sizeof(header));
      ASSERT_TRUE(file.good());
      ASSERT_EQ(header[0], payload.size());
      EXPECT_EQ(header[1],
                ailego::Crc32c::Hash(payload.data(), payload.size()));
      std::string bytes(header[0], '\0');
      file.read(bytes.data(), bytes.size());
      ASSERT_TRUE(file.good());
      EXPECT_TRUE(bytes == payload);
    }
    EXPECT_EQ(file.peek(), std::char_traits<char>::eof());
  }
  options.create_new = false;
  ASSERT_EQ(wal->open(options), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "prefix");
  EXPECT_EQ(read_record(wal), large);
  EXPECT_EQ(read_record(wal), "suffix");
  auto end = wal->next();
  ASSERT_TRUE(end.has_value());
  EXPECT_FALSE(end.value().has_value());
}

TEST_F(WalFileTest, IncompleteTailIsRemovedOnlyBeforeAppend) {
  const std::string path = "./data.wal.tail";
  constexpr size_t prefix_end = 64 + 8 + 6;
  // Exercise every partial header and partial payload boundary.
  for (size_t tail_size = 1; tail_size < 8 + 4; ++tail_size) {
    SCOPED_TRACE(tail_size);
    auto wal = WalFile::Create(path);
    WalOptions options;
    options.create_new = true;
    ASSERT_EQ(wal->open(options), 0);
    ASSERT_EQ(wal->append("prefix"), 0);
    ASSERT_EQ(wal->append("torn"), 0);
    ASSERT_EQ(wal->close(), 0);
    ailego::File file;
    ASSERT_TRUE(file.open(path, false));
    ASSERT_TRUE(file.truncate(prefix_end + tail_size));
    file.close();

    options.create_new = false;
    ASSERT_EQ(wal->open(options), 0);
    ASSERT_EQ(wal->prepare_for_read(), 0);
    EXPECT_EQ(read_record(wal), "prefix");
    auto end = wal->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_FALSE(end.value().has_value());
    ASSERT_TRUE(file.open(path, true));
    EXPECT_EQ(file.size(), prefix_end + tail_size);
    file.close();

    ASSERT_EQ(wal->append("suffix"), 0);
    ASSERT_EQ(wal->close(), 0);
    ASSERT_EQ(wal->open(options), 0);
    ASSERT_EQ(wal->prepare_for_read(), 0);
    EXPECT_EQ(read_record(wal), "prefix");
    EXPECT_EQ(read_record(wal), "suffix");
    end = wal->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_FALSE(end.value().has_value());
    ASSERT_EQ(wal->remove(), 0);
  }
}

TEST_F(WalFileTest, ClosedReaderReturnsError) {
  auto wal = WalFile::Create("./data.wal.closed");
  auto result = wal->next();
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
}

TEST_F(WalFileTest, AppendRequiresReadCursorToBePreparedAgain) {
  auto wal = WalFile::Create("./data.wal.cursor");
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(wal->open(options), 0);
  ASSERT_EQ(wal->append("first"), 0);
  ASSERT_EQ(wal->append("second"), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "first");
  ASSERT_EQ(wal->append("third"), 0);
  EXPECT_FALSE(wal->next().has_value());
  ASSERT_EQ(wal->prepare_for_read(), 0);
  EXPECT_EQ(read_record(wal), "first");
  EXPECT_EQ(read_record(wal), "second");
  EXPECT_EQ(read_record(wal), "third");
}

TEST_F(WalFileTest, RemoveReportsFilesystemFailure) {
  const std::string path = "./data.wal.remove";
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  auto wal = WalFile::Create(path);
  EXPECT_NE(wal->remove(), 0);
  ASSERT_TRUE(FileHelper::RemoveDirectory(path));
}

TEST_F(WalFileTest, ZeroLengthRecordIsCorruption) {
  const std::string path = "./data.wal.zero";
  auto wal = WalFile::Create(path);
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(wal->open(options), 0);
  EXPECT_NE(wal->append(""), 0);
  ASSERT_EQ(wal->append("payload"), 0);
  ASSERT_EQ(wal->close(), 0);
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  const uint32_t length = 0;
  ASSERT_EQ(file.write(64, &length, sizeof(length)), sizeof(length));
  file.close();
  options.create_new = false;
  ASSERT_EQ(wal->open(options), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  auto result = wal->next();
  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().message().find("zero length"), std::string::npos);
}

TEST_F(WalFileTest, TruncatedFileHeaderReturnsError) {
  const std::string path = "./data.wal.header";
  auto wal = WalFile::Create(path);
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(wal->open(options), 0);
  ASSERT_EQ(wal->close(), 0);
  ailego::File file;
  ASSERT_TRUE(file.open(path, false));
  ASSERT_TRUE(file.truncate(63));
  file.close();
  options.create_new = false;
  ASSERT_EQ(wal->open(options), 0);
  EXPECT_NE(wal->prepare_for_read(), 0);
}
