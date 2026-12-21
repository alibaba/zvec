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
#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/query_params.h>
#include <zvec/db/schema.h>
#include "db/common/file_helper.h"

namespace zvec::test {

struct FtsRolloverTestOptions {
  std::string schema_name;
  bool enable_mmap{true};
  bool filter_all_readers{false};
  std::function<void()> on_readers_ready;
  std::function<void()> after_readers_stopped;
  bool close_collection{true};
};

inline void RunConcurrentFtsRolloverNoDeadlockTest(
    const std::string &collection_path, const FtsRolloverTestOptions &opts,
    Collection::Ptr *out_collection = nullptr) {
  CollectionSchema schema(opts.schema_name);
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());
  auto created = Collection::CreateAndOpen(
      collection_path, schema, CollectionOptions{false, opts.enable_mmap});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();
  if (out_collection != nullptr) {
    *out_collection = col;
  }

  {
    std::vector<Doc> init;
    init.reserve(980);
    for (int i = 0; i < 980; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      d.set<std::string>("content", "alpha common document");
      init.push_back(std::move(d));
    }
    auto ins = col->insert(init);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }

  // Watchdog aborts loudly if a deadlock ever regresses instead of hanging CI.
  std::atomic<bool> test_done{false};
  std::thread watchdog([&]() {
    for (int i = 0; i < 600 && !test_done.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!test_done.load(std::memory_order_acquire)) {
      std::abort();
    }
  });
  auto stop_watchdog = ailego::ScopeGuard::Make([&]() {
    test_done.store(true, std::memory_order_release);
    if (watchdog.joinable()) {
      watchdog.join();
    }
  });

  std::atomic<bool> stop{false};
  std::atomic<bool> writing_active{false};
  std::atomic<int> ready_readers{0};
  std::atomic<int> query_errors{0};
  std::atomic<int> bad_results{0};
  std::atomic<int> completed_queries{0};
  std::atomic<int> queries_during_rollover{0};
  std::vector<std::thread> readers;
  auto join_readers = ailego::ScopeGuard::Make([&]() {
    stop.store(true, std::memory_order_release);
    for (auto &th : readers) {
      if (th.joinable()) {
        th.join();
      }
    }
  });

  constexpr int kReaderCount = 2;
  for (int t = 0; t < kReaderCount; ++t) {
    readers.emplace_back([&, t]() {
      SearchQuery q;
      q.topk_ = 10;
      q.output_fields_ = std::vector<std::string>{"age"};
      q.target_.field_name_ = "content";
      q.target_.clause_ = FtsClause{"alpha OR common", ""};
      if (opts.filter_all_readers || t == 1) {
        q.filter_ = "age >= 0";
      }
      bool signaled_ready = false;
      while (!stop.load(std::memory_order_acquire)) {
        const bool started_during_write =
            writing_active.load(std::memory_order_acquire);
        auto r = col->query(q);
        const bool ended_during_write =
            writing_active.load(std::memory_order_acquire);
        if (!r.has_value()) {
          query_errors.fetch_add(1, std::memory_order_relaxed);
        } else {
          if (r->empty()) {
            bad_results.fetch_add(1, std::memory_order_relaxed);
          } else {
            for (const auto &doc : *r) {
              if (!doc || doc->pk().rfind("pk_", 0) != 0 || !doc->has("age") ||
                  doc->get<int32_t>("age").value() < 0) {
                bad_results.fetch_add(1, std::memory_order_relaxed);
                break;
              }
            }
          }
          completed_queries.fetch_add(1, std::memory_order_relaxed);
          if (started_during_write || ended_during_write) {
            queries_during_rollover.fetch_add(1, std::memory_order_release);
          }
        }
        if (!signaled_ready) {
          signaled_ready = true;
          ready_readers.fetch_add(1, std::memory_order_release);
        }
      }
    });
  }

  // Wait until every reader is actively running FTS queries before rollover.
  while (ready_readers.load(std::memory_order_acquire) < kReaderCount) {
    std::this_thread::yield();
  }
  if (opts.on_readers_ready) {
    opts.on_readers_ready();
  }

  // Trigger first delete via upsert and automatic segment rollover across the
  // 1000-doc threshold (dump() -> dump_fts_indexers() -> reset_side_cfs())
  // concurrently with active FTS queries.
  writing_active.store(true, std::memory_order_release);
  for (int round = 0; round < 60; ++round) {
    std::vector<Doc> batch;
    Doc d;
    d.set_pk("pk_" + std::to_string(round % 20));
    d.set<int32_t>("age", round);
    d.set<std::string>("content", "alpha common updated");
    batch.push_back(std::move(d));
    auto up = col->upsert(batch);
    ASSERT_TRUE(up.has_value()) << up.error().message();
    for (const auto &st : *up) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    if (round == 20) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (queries_during_rollover.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
    }
  }
  writing_active.store(false, std::memory_order_release);

  stop.store(true, std::memory_order_release);
  for (auto &th : readers) {
    th.join();
  }
  if (opts.after_readers_stopped) {
    opts.after_readers_stopped();
  }

  EXPECT_EQ(query_errors.load(), 0);
  EXPECT_EQ(bad_results.load(), 0);
  EXPECT_GT(completed_queries.load(), 0);
  EXPECT_GT(queries_during_rollover.load(), 0);
  // Confirm automatic segment rollover actually created segment 1.
  EXPECT_TRUE(FileHelper::DirectoryExists(
      FileHelper::MakeSegmentPath(collection_path, 1)));

  // Quiescent post-rollover verification: updated docs appear once with their
  // final age values (40..59) and superseded versions are invisible.
  SearchQuery verify;
  verify.topk_ = 30;
  if (opts.filter_all_readers) {
    verify.filter_ = "age >= 0";
  }
  verify.output_fields_ = std::vector<std::string>{"age"};
  verify.target_.field_name_ = "content";
  verify.target_.clause_ = FtsClause{"updated", ""};
  auto verify_res = col->query(verify);
  ASSERT_TRUE(verify_res.has_value()) << verify_res.error().message();
  ASSERT_EQ(verify_res->size(), 20u);
  std::unordered_map<std::string, int32_t> seen_ages;
  for (const auto &doc : *verify_res) {
    ASSERT_NE(doc, nullptr);
    EXPECT_TRUE(
        seen_ages.emplace(doc->pk(), doc->get<int32_t>("age").value()).second)
        << "Duplicate PK returned: " << doc->pk();
  }
  for (int i = 0; i < 20; ++i) {
    const std::string pk = "pk_" + std::to_string(i);
    auto it = seen_ages.find(pk);
    ASSERT_NE(it, seen_ages.end()) << "Missing updated PK: " << pk;
    EXPECT_EQ(it->second, 40 + i);
  }

  if (opts.close_collection) {
    ASSERT_TRUE(col->close().ok());
  }
}

}  // namespace zvec::test
