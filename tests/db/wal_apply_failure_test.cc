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


#include <cstdlib>
#include <filesystem>
#include <new>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"

namespace {
constexpr size_t kPayload = 128 * 1024;
struct WalFault {
  std::filesystem::path path;
  uintmax_t before;
  bool fired{false};
};
thread_local WalFault *armed = nullptr;
}  // namespace

// This test has its own executable. Fail one payload copy on the writer
// thread only after the WAL grows, leaving serialization and replay intact.
void *operator new(size_t size) {
  if (armed && size >= kPayload && size < 2 * kPayload) {
    auto *fault = armed;
    armed = nullptr;
    std::error_code ec;
    auto length = std::filesystem::file_size(fault->path, ec);
    if (!ec && length > fault->before) {
      fault->fired = true;
      throw std::bad_alloc();
    }
    armed = fault;
  }
  if (auto *ptr = std::malloc(size ? size : 1)) return ptr;
  throw std::bad_alloc();
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, size_t) noexcept {
  std::free(ptr);
}

namespace zvec::test {
TEST(WalApplyFailureTest, PendingUpdateSurvivesCheckpointPressure) {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = MIN_MEMORY_LIMIT_BYTES;
  config.query_thread_count = 4;
  ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());

  const std::string path = "wal_apply_failure_test_data";
  FileHelper::RemoveDirectory(path);
  AILEGO_DEFER([&]() { FileHelper::RemoveDirectory(path); });
  CollectionOptions options(false, false, DEFAULT_MAX_BUFFER_SIZE, 0);
  CollectionSchema schema("wal_apply");
  schema.add_field(
      std::make_shared<FieldSchema>("label", DataType::STRING, false,
                                    std::make_shared<InvertIndexParams>(true)));
  auto c = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(c);
  std::vector<Doc> docs(1);
  docs[0].set_pk("seed");
  docs[0].set<std::string>("label", "original");
  auto seed = (*c)->insert(docs);
  ASSERT_TRUE(seed && seed->at(0).ok());

  const auto wal = FileHelper::MakeWalPath(path, 0, 0);
  WalFault fault{wal, std::filesystem::file_size(wal)};
  docs[0] = Doc();
  docs[0].set_pk("seed");
  docs[0].set<std::string>("label", std::string(kPayload, 'X'));
  {
    armed = &fault;
    AILEGO_DEFER([&]() { armed = nullptr; });
    auto update = (*c)->update(docs);
    ASSERT_TRUE(fault.fired);
    ASSERT_TRUE(update);
    EXPECT_EQ(update->at(0).code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  ASSERT_TRUE((*c)->sync_wal().ok());
  const auto pending = std::filesystem::file_size(wal);
  ASSERT_GT(pending, fault.before);
  auto read = (*c)->fetch({"seed"});
  EXPECT_FALSE(read);
  if (!read) EXPECT_EQ(read.error().code(), StatusCode::FAILED_PRECONDITION);

  // A subsequent large write used to checkpoint the partially applied row
  // and discard the only WAL record that could recover it.
  docs[0] = Doc();
  docs[0].set_pk("later");
  docs[0].set<std::string>("label", std::string(kPayload, 'Y'));
  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    constexpr size_t headroom = 1600 * 1024;
    const auto available = pool.available();
    ASSERT_GT(available, headroom);
    const auto charge = available - headroom;
    ASSERT_TRUE(pool.try_charge_external(charge));
    AILEGO_DEFER([&]() { pool.release_external(charge); });
    auto later = (*c)->insert(docs);
    ASSERT_TRUE(later);
    EXPECT_EQ(later->at(0).code(), StatusCode::FAILED_PRECONDITION);
  }
  EXPECT_EQ((*c)->flush().code(), StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ((*c)->close().code(), StatusCode::FAILED_PRECONDITION);
  c->reset();
  ASSERT_TRUE(std::filesystem::exists(wal));
  ASSERT_EQ(std::filesystem::file_size(wal), pending);

  auto recovered = Collection::Open(path, options);
  ASSERT_TRUE(recovered);
  auto rows = (*recovered)->fetch({"seed", "later"});
  ASSERT_TRUE(rows);
  auto doc = (*rows)["seed"];
  ASSERT_TRUE(doc);
  EXPECT_EQ(doc->pk_ref(), "seed");
  EXPECT_EQ(doc->doc_id(), 1u);
  EXPECT_EQ(doc->get_ref<std::string>("label"), std::string(kPayload, 'X'));
  EXPECT_FALSE((*rows)["later"]);
  auto retry = (*recovered)->insert(docs);
  ASSERT_TRUE(retry && retry->at(0).ok());
  ASSERT_TRUE((*recovered)->flush().ok());
  recovered->reset();
  auto reopened = Collection::Open(path, options);
  ASSERT_TRUE(reopened);
  auto saved = (*reopened)->fetch({"seed", "later"});
  ASSERT_TRUE(saved);
  for (const auto &key : {"seed", "later"}) {
    auto row = (*saved)[key];
    ASSERT_TRUE(row);
    EXPECT_EQ(row->pk_ref(), key);
    const bool first = row->pk_ref() == "seed";
    EXPECT_EQ(row->doc_id(), first ? 1u : 2u);
    EXPECT_EQ(row->get_ref<std::string>("label"),
              std::string(kPayload, first ? 'X' : 'Y'));
  }
}
}  // namespace zvec::test
