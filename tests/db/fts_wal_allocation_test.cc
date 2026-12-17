// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include "db/common/file_helper.h"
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
}  // namespace zvec
