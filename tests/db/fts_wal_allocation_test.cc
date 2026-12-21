// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/query_params.h>
#include "db/common/file_helper.h"
#include "db/fts_writing_collection.h"
#include "db/index/storage/wal/wal_file.h"
#include "../lloyd_allocation_probe.h"

namespace zvec {
TEST(FtsWalAllocationTest, FailedEnvelopeAllocationCancelsPreparedRow) {
  const std::string path = "./wal_allocation.fixture";
  FileHelper::RemoveDirectory(path);
  CollectionSchema schema("fts");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  auto db = Collection::CreateAndOpen(path, schema, {});
  ASSERT_TRUE(db);
  std::vector<Doc> docs(1);
  auto &doc = docs.front();
  doc.set_pk("row");
  doc.set_operator(Operator::INSERT);
  doc.set("body", std::string("searchable"));
  doc.set("payload", std::string(73923, 'x'));
  // Measure the string allocator's actual rounding on this platform.
  const auto size = doc.serialize().size() + WalOperation::kHeaderBytes;
  const auto request = AllocationProbe::Measure<std::string>(
      [&](auto &buffer) { buffer.reserve(size); });
  AllocationProbe probe{request, false, 1};
  const int failed = probe.run([&] {
    auto status = (*db)->insert(docs);
    return int(status && status->size() == 1 &&
               status->front().code() == StatusCode::RESOURCE_EXHAUSTED &&
               status->front().message().find("allocate WAL operation") !=
                   std::string::npos);
  });
  EXPECT_EQ(1, failed);
  ASSERT_TRUE((*db)->flush().ok());
  auto retry = (*db)->insert(docs);
  ASSERT_TRUE(retry && retry->front().ok());
  ASSERT_TRUE((*db)->close().ok());
  db = Collection::Open(path, {});
  ASSERT_TRUE(db);
  auto rows = (*db)->fetch({"row"});
  ASSERT_TRUE(rows && rows->at("row"));
  ASSERT_TRUE((*db)->destroy().ok());
}

TEST(FtsWalAllocationTest,
     PostWalAllocationFailureRequiresRecoveryAndReopenRecovers) {
  // Prime initial row count so reopening calls doc_ids_.reserve(kInitialRows)
  // and the next doc_ids_.push_back() performs a unique non-power-of-two
  // reallocation after append_wal() has already succeeded.
  constexpr size_t kInitialRows = 313;
  const auto growth_bytes =
      AllocationProbe::Measure<std::vector<uint64_t>>([&](auto &v) {
        v.reserve(kInitialRows);
        v.resize(kInitialRows, 0);
        v.push_back(1);
      });
  ASSERT_GT(growth_bytes, kInitialRows * sizeof(uint64_t));

  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy ? "legacy" : "native");
    const std::string path = legacy ? "./wal_post_alloc_legacy.fixture"
                                    : "./wal_post_alloc_native.fixture";
    FileHelper::RemoveDirectory(path);
    CollectionSchema schema("fts_post_wal");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "body", DataType::STRING, false,
                        std::make_shared<FtsIndexParams>()))
                    .ok());
    auto db = legacy ? internal::CreateLegacyFtsCollection(path, schema, {})
                     : Collection::CreateAndOpen(path, schema, {});
    ASSERT_TRUE(db) << db.error().message();

    std::vector<Doc> seed;
    seed.reserve(kInitialRows);
    for (size_t i = 0; i < kInitialRows; ++i) {
      Doc d;
      d.set_pk("seed_" + std::to_string(i));
      d.set("body", std::string("initial term"));
      seed.push_back(std::move(d));
    }
    auto seeded = (*db)->insert(seed);
    ASSERT_TRUE(seeded && seeded->size() == kInitialRows);
    for (const auto &st : *seeded) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    ASSERT_TRUE((*db)->flush().ok());
    ASSERT_TRUE((*db)->close().ok());
    db->reset();

    db = Collection::Open(path, {});
    ASSERT_TRUE(db) << db.error().message();

    std::vector<Doc> trigger(1);
    trigger.front().set_pk("post_wal_row");
    trigger.front().set("body", std::string("postwalunique"));

    AllocationProbe probe{growth_bytes, false, 1};
    const int threw = probe.run([&] {
      try {
        (void)(*db)->insert(trigger);
        return 0;
      } catch (const std::bad_alloc &) {
        return 1;
      }
    });
    EXPECT_EQ(1, threw);
    EXPECT_EQ(1, probe.hits.load());

    // Subsequent writes and flushes must be rejected until reopen.
    std::vector<Doc> follow_up(1);
    follow_up.front().set_pk("blocked_row");
    follow_up.front().set("body", std::string("blockedtoken"));
    auto blocked_insert = (*db)->insert(follow_up);
    ASSERT_FALSE(blocked_insert.has_value());
    EXPECT_EQ(StatusCode::FAILED_PRECONDITION, blocked_insert.error().code());
    EXPECT_EQ(StatusCode::FAILED_PRECONDITION, (*db)->flush().code());

    // Close fails because flush is blocked while recovery is required; drop
    // the handle directly to simulate process restart before reopening.
    EXPECT_EQ(StatusCode::FAILED_PRECONDITION, (*db)->close().code());
    db->reset();

    // Reopening replays the WAL-logged row cleanly and resumes normal writes.
    db = Collection::Open(path, {});
    ASSERT_TRUE(db) << db.error().message();
    auto rows = (*db)->fetch({"seed_0", "post_wal_row", "blocked_row"});
    ASSERT_TRUE(rows) << rows.error().message();
    ASSERT_TRUE(rows->at("seed_0"));
    ASSERT_TRUE(rows->at("post_wal_row"));
    EXPECT_EQ("postwalunique",
              rows->at("post_wal_row")->get_ref<std::string>("body"));
    EXPECT_FALSE(rows->at("blocked_row"));

    SearchQuery query;
    query.topk_ = 5;
    query.target_.field_name_ = "body";
    query.target_.clause_ = FtsClause{"postwalunique", ""};
    auto hits = (*db)->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ("post_wal_row", (*hits)[0]->pk());

    auto resumed = (*db)->insert(follow_up);
    ASSERT_TRUE(resumed && resumed->size() == 1 && resumed->front().ok());
    ASSERT_TRUE((*db)->destroy().ok());
  }
}
}  // namespace zvec
