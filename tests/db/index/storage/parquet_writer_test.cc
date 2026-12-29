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

#include "db/index/storage/parquet_writer.h"
#include <cstdio>
#include <iostream>
#include <arrow/array/builder_nested.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/io/memory.h>
#include <arrow/record_batch.h>
#include <arrow/status.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>
#include "db/index/storage/parquet_encoder.h"

using namespace zvec;

std::shared_ptr<arrow::RecordBatchReader> CreateTestReader(int start_id,
                                                           int count) {
  auto schema = arrow::schema({arrow::field("id", arrow::int32()),
                               arrow::field("name", arrow::utf8())});

  arrow::Int32Builder id_builder;
  arrow::StringBuilder name_builder;

  arrow::Status s;

  for (int i = 0; i < count; ++i) {
    s = id_builder.Append(start_id + i);
    if (!s.ok()) {
      return nullptr;
    }
    s = name_builder.Append("User" + std::to_string(start_id + i));
    if (!s.ok()) {
      return nullptr;
    }
  }

  std::shared_ptr<arrow::Array> id_array, name_array;
  s = id_builder.Finish(&id_array);
  if (!s.ok()) {
    return nullptr;
  }
  s = name_builder.Finish(&name_array);
  if (!s.ok()) {
    return nullptr;
  }

  auto batch = arrow::RecordBatch::Make(schema, count, {id_array, name_array});
  auto maybe_reader = arrow::RecordBatchReader::Make({batch}, schema);
  if (!maybe_reader.ok()) {
    return nullptr;
  }
  return *maybe_reader;
}

TEST(ParquetEncoder, RejectsRequiredListElementsBeforeWriting) {
  // Nullable list + required element has max_def=2 and max_rep=1, just
  // like a required list + nullable element. Empty has a different level.
  auto type = arrow::list(arrow::field("item", arrow::int32(), false));
  auto schema = arrow::schema({arrow::field("items", type, true)});
  auto out = std::make_shared<arrow::io::MockOutputStream>();
  detail::ParquetEncoder encoder;
  auto status = encoder.open(out, *schema);
  ASSERT_TRUE(status.IsInvalid()) << status.ToString();
  EXPECT_NE(status.message().find("items"), std::string::npos);
  auto position = out->Tell();
  ASSERT_TRUE(position.ok());
  EXPECT_EQ(*position, 0);
}

TEST(ParquetEncoder, RoundTripsEmptyAndNullListsWithArrow) {
  for (bool nullable : {false, true}) {
    SCOPED_TRACE(nullable);
    auto values = std::make_shared<arrow::Int32Builder>();
    arrow::ListBuilder lists(arrow::default_memory_pool(), values);
    ASSERT_TRUE(lists.Append().ok());  // Empty, including for required lists.
    if (nullable) ASSERT_TRUE(lists.AppendNull().ok());
    ASSERT_TRUE(lists.Append().ok());
    ASSERT_TRUE(values->Append(42).ok());
    std::shared_ptr<arrow::Array> array;
    ASSERT_TRUE(lists.Finish(&array).ok());
    auto schema =
        arrow::schema({arrow::field("items", array->type(), nullable)});
    auto batch = arrow::RecordBatch::Make(schema, array->length(), {array});
    auto out = arrow::io::BufferOutputStream::Create();
    ASSERT_TRUE(out.ok());
    detail::ParquetEncoder encoder;
    ASSERT_TRUE(encoder.open(*out, *schema).ok());
    ASSERT_TRUE(encoder.write(batch).ok());
    ASSERT_TRUE(encoder.close().ok());

    auto buffer = (*out)->Finish();
    ASSERT_TRUE(buffer.ok());
    auto reader = parquet::arrow::OpenFile(
        std::make_shared<arrow::io::BufferReader>(*buffer),
        arrow::default_memory_pool());
    ASSERT_TRUE(reader.ok()) << reader.status().ToString();
    std::shared_ptr<arrow::Table> table;
    ASSERT_TRUE((*reader)->ReadTable(&table).ok());
    ASSERT_EQ(table->num_rows(), array->length());
    ASSERT_EQ(table->column(0)->num_chunks(), 1);
    EXPECT_TRUE(table->column(0)->chunk(0)->Equals(*array));
  }
}

TEST(ParquetWriter, CoalescesSmallBatchesWithoutExceedingRowLimit) {
  const std::string path = "bounded.parquet";
  ParquetWriter writer(path, 4);
  for (int i = 0; i < 9; ++i) {
    ASSERT_TRUE(writer.insert(CreateTestReader(i, 1)).ok());
  }
  ASSERT_TRUE(writer.finalize().ok());
  auto file = parquet::ParquetFileReader::OpenFile(path, false);
  auto meta = file->metadata();
  ASSERT_EQ(meta->num_rows(), 9);
  ASSERT_EQ(meta->num_row_groups(), 3);
  EXPECT_EQ(meta->RowGroup(0)->num_rows(), 4);
  EXPECT_EQ(meta->RowGroup(1)->num_rows(), 4);
  EXPECT_EQ(meta->RowGroup(2)->num_rows(), 1);
  file->Close();
  std::remove(path.c_str());
}

TEST(ParquetWriter, General) {
  ParquetWriter writer("output.parquet");
  // writer.SetMaxRowsPerGroup(1000); // 可选：控制每组行数

  // 第一次插入
  {
    auto reader1 = CreateTestReader(1, 3);
    ASSERT_NE(reader1, nullptr);
    auto status = writer.insert(reader1);
    ASSERT_TRUE(status.ok());
    std::cout << "Inserted batch 1" << std::endl;
  }

  // 第二次插入
  {
    auto reader2 = CreateTestReader(4, 2);
    ASSERT_NE(reader2, nullptr);
    auto status = writer.insert(reader2);
    ASSERT_TRUE(status.ok());
    std::cout << "Inserted batch 2" << std::endl;
  }

  // 第三次插入
  {
    auto reader3 = CreateTestReader(6, 4);
    ASSERT_NE(reader3, nullptr);
    auto status = writer.insert(reader3);
    ASSERT_TRUE(status.ok());
    std::cout << "Inserted batch 3" << std::endl;
  }

  // 最后关闭文件
  auto status = writer.finalize();
  if (!status.ok()) {
    std::cerr << "Finalize failed: " << status.ToString() << std::endl;
  }

  std::cout << "Parquet file written successfully to output.parquet"
            << std::endl;
}
