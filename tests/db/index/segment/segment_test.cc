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

#include <future>
#include <iostream>
#include <sstream>  // NOLINT(misc-include-cleaner): protects <sstream> from the private/public test macro below.
#define private public
#define protected public
#include "db/index/segment/segment.h"
#undef private
#undef protected
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <ailego/pattern/scope_guard.h>
#include <arrow/array/array_binary.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <arrow/pretty_print.h>
#include <arrow/result.h>
#include <arrow/table.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/index/column/vector_column/engine_helper.hpp"
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/wal_file.h"
#include "utils/utils.h"
#include "zvec/db/options.h"
#include "segment_test_fixture.h"

using namespace zvec;

TEST_P(SegmentTest, EmptySchema) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);
  EXPECT_EQ(segment->id(), 0);

  segment.reset();
}


TEST_P(SegmentTest, General) {
  options_.max_buffer_size_ = 1 * 1024;

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 25);
  ASSERT_TRUE(segment != nullptr);

  auto combined_reader = segment->scan({LOCAL_ROW_ID, "id", "name", "age"});
  ASSERT_TRUE(combined_reader != nullptr);
  EXPECT_TRUE(combined_reader->schema() != nullptr);

  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto status = combined_reader->ReadNext(&batch);
    if (status.ok() == false) break;
    if (batch == nullptr) break;

    EXPECT_EQ(batch->num_columns(), 4);

    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, 25);

  std::vector<int> segment_doc_ids = {0, 3, 6, 1, 0, 14, 12, 21};
  auto combined_table =
      segment
          ->fetch({LOCAL_ROW_ID, "id", "name", "age", "binary", "array_binary"},
                  segment_doc_ids)
          .ValueOrDie();
  ASSERT_TRUE(combined_table != nullptr);
  EXPECT_EQ(combined_table->num_columns(), 6);
  EXPECT_EQ(combined_table->num_rows(), 8);

  auto field = combined_table->schema()->field(0);
  EXPECT_EQ(field->name(), LOCAL_ROW_ID);

  // Get data from the LOCAL_ROW_ID column for each row
  auto id_column = combined_table->column(0);
  auto id_array =
      std::dynamic_pointer_cast<arrow::UInt64Array>(id_column->chunk(0));

  std::vector<int32_t> &expected_ids = segment_doc_ids;
  std::vector<int32_t> actual_ids;

  for (int i = 0; i < id_array->length(); ++i) {
    actual_ids.push_back(id_array->Value(i));
  }

  EXPECT_EQ(actual_ids, expected_ids)
      << "ID column values don't match expected order";
}

TEST_P(SegmentTest, TokenizerFailureBeforeWrite) {
  schema_->add_field(
      std::make_shared<FieldSchema>("content", DataType::STRING, true,
                                    std::make_shared<FtsIndexParams>("jieba")));
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_NE(segment, nullptr);
  auto column = segment->get_fts_indexer("content");
  ASSERT_NE(column, nullptr);
  auto fail_to_load = []() -> Result<fts::TokenizerPipelinePtr> {
    return tl::make_unexpected(
        Status::InternalError("injected tokenizer failure"));
  };
  column->tokenizer_pipeline_ =
      std::async(std::launch::deferred, fail_to_load).share();

  auto doc = test::TestHelper::CreateDoc(0, *schema_);
  EXPECT_FALSE(segment->insert(doc).ok());
  EXPECT_FALSE(segment->has_record());
  uint64_t mapped_id = 0;
  ASSERT_TRUE(id_map_->get(doc.pk_ref(), &mapped_id).ok());
  EXPECT_EQ(mapped_id, INVALID_DOC_ID);

  auto existing = test::TestHelper::CreateDoc(1, *schema_);
  existing.set_null("content");
  ASSERT_TRUE(segment->insert(existing).ok());
  ASSERT_TRUE(segment->flush().ok());
  const auto wal_path = FileHelper::MakeWalPath(
      col_path_, segment->id(), segment->meta()->writing_forward_block()->id());
  const auto old_id = existing.doc_id();
  existing.set<std::string>("content", "replacement");
  EXPECT_FALSE(segment->update(existing).ok());
  existing.set_doc_id(old_id + 1);
  EXPECT_FALSE(segment->upsert(existing).ok());
  EXPECT_EQ(existing.doc_id(), old_id + 1);
  EXPECT_EQ(existing.get_operator(), Operator::UPSERT);
  EXPECT_FALSE(FileHelper::FileExists(wal_path));
  ASSERT_TRUE(id_map_->get(existing.pk_ref(), &mapped_id).ok());
  EXPECT_EQ(mapped_id, old_id);
  EXPECT_FALSE(delete_store_->is_deleted(old_id));
  EXPECT_EQ(segment->doc_count(), 1);

  column.reset();
  segment.reset();
  auto version = version_manager_->get_current_version();
  auto reopened =
      Segment::Open(col_path_, *schema_, *version.writing_segment_meta(),
                    id_map_, delete_store_, version_manager_, options_);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  segment = std::move(*reopened);
  auto stored = segment->fetch(old_id);
  ASSERT_NE(stored, nullptr);
  EXPECT_FALSE(stored->has_value("content"));
  EXPECT_TRUE(segment->insert(doc).ok());
  EXPECT_TRUE(segment->update(existing).ok());
  EXPECT_TRUE(segment->upsert(existing).ok());
}

TEST_P(SegmentTest, InsertMoreData) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);

  uint64_t max_doc = 1000;
  auto start = std::chrono::system_clock::now();
  test::TestHelper::SegmentInsertDoc(segment, *schema_, 0, max_doc);
  auto end = std::chrono::system_clock::now();
  auto cost = std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                  .count();
  std::cout << "insert cost " << cost << "ms" << std::endl;

  auto combined_reader = segment->scan({"id", "name", "age"});
  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto status = combined_reader->ReadNext(&batch);
    if (status.ok() == false) break;
    if (batch == nullptr) break;
    total_doc += batch->num_rows();
  }

  EXPECT_EQ(total_doc, max_doc);
}

TEST_P(SegmentTest, InsertScalarTypes) {
  auto tmp_schema =
      test::TestHelper::CreateSchemaWithScalarIndex(true, true, col_name_);

  auto invert_params = std::make_shared<InvertIndexParams>(false);
  schema_->add_field(std::make_shared<FieldSchema>("binary", DataType::BINARY,
                                                   false, invert_params));

  schema_->add_field(std::make_shared<FieldSchema>(
      "array_binary", DataType::ARRAY_BINARY, false, invert_params));

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);
}

TEST_P(SegmentTest, InsertVectorTypes) {
  auto tmp_schema = test::TestHelper::CreateSchemaWithVectorIndex(
      false, col_name_,
      std::make_shared<HnswIndexParams>(MetricType::IP, 16, 20,
                                        QuantizeType::FP16));

  // first insert 100 doc
  int doc_count = 100;
  {
    auto segment = test::TestHelper::CreateSegmentWithDoc(
        col_path_, *tmp_schema, 0, 0, id_map_, delete_store_, version_manager_,
        options_, 0, doc_count);
    ASSERT_TRUE(segment != nullptr);
  }

  // Open
  {
    Version v = version_manager_->get_current_version();
    auto result =
        Segment::Open(col_path_, *tmp_schema, *v.writing_segment_meta(),
                      id_map_, delete_store_, version_manager_, options_);
    ASSERT_TRUE(result.has_value());
    auto segment = result.value();

    EXPECT_GT(segment->get_vector_indexer("dense_fp32").size(), 0);
    EXPECT_GT(segment->get_quant_vector_indexer("dense_fp32").size(), 0);
  }
}

TEST_P(SegmentTest, FlatWriterMemoryLayout) {
  CollectionSchema schema(col_name_);
  auto add_flat = [&](const std::string &name, QuantizeType quantize,
                      bool field_memory, bool index_memory) {
    auto params = std::make_shared<FlatIndexParams>(
        MetricType::L2, quantize, QuantizerParam(), index_memory);
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                name, DataType::VECTOR_FP32, 32, false, params, field_memory))
            .ok());
  };
  add_flat("plain", QuantizeType::UNDEFINED, false, true);
  add_flat("shared", QuantizeType::UNDEFINED, true, false);
  add_flat("raw_only", QuantizeType::INT8, true, false);
  add_flat("codes_only", QuantizeType::INT8, false, true);
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 2);
  ASSERT_NE(segment, nullptr);
  ASSERT_TRUE(segment->flush().ok());

  auto check = [](const auto &blocks, bool contiguous) {
    ASSERT_EQ(blocks.size(), 1u);
    auto engine = ProximaEngineHelper::convert_to_engine_index_param(
        blocks.front()->field_schema());
    ASSERT_TRUE(engine.has_value());
    auto *flat = dynamic_cast<core_interface::FlatIndexParam *>(engine->get());
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(flat->use_contiguous_memory, contiguous);
  };
  for (const auto *name : {"plain", "shared"}) {
    check(segment->get_vector_indexer(name), true);
    EXPECT_TRUE(segment->get_quant_vector_indexer(name).empty());
  }
  check(segment->get_vector_indexer("raw_only"), true);
  check(segment->get_quant_vector_indexer("raw_only"), false);
  check(segment->get_vector_indexer("codes_only"), false);
  check(segment->get_quant_vector_indexer("codes_only"), true);
}

TEST_P(SegmentTest, FetchByGlobalDocID) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 1);
  ASSERT_TRUE(segment != nullptr);

  auto ret_doc = segment->fetch(0);
  EXPECT_TRUE(ret_doc != nullptr);
  EXPECT_EQ(ret_doc->doc_id(), 0);
  EXPECT_EQ(ret_doc->pk(), "pk_0");
}

TEST_P(SegmentTest, DefaultProjectionPreservesConcurrentReads) {
  CollectionSchema schema(col_name_);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "number", DataType::INT64, false))
                  .ok());
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 100, id_map_, delete_store_, version_manager_,
      options_, 100, 8);
  ASSERT_NE(segment, nullptr);
  std::atomic<bool> correct{true};
  auto check = [&]() {
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
      readers.emplace_back([&, t]() {
        for (int n = 0; n < 32; ++n) {
          const int id = 100 + (n + t) % 8;
          auto expected = test::TestHelper::CreateDoc(id, schema);
          auto doc = segment->fetch(id, std::nullopt, false);
          if (!doc || doc->pk_ref() != expected.pk_ref() ||
              doc->doc_id() != static_cast<uint64_t>(id) ||
              doc->get<std::string>("text") !=
                  expected.get<std::string>("text") ||
              doc->get<int64_t>("number") != expected.get<int64_t>("number"))
            correct.store(false);
        }
      });
    for (auto &reader : readers) reader.join();
    EXPECT_TRUE(correct.load());
  };
  check();
  ASSERT_TRUE(segment->dump().ok());
  check();
  auto projected = segment->fetch(
      103, std::vector<std::string>{"text", "unknown", "text"}, false);
  ASSERT_NE(projected, nullptr);
  EXPECT_FALSE(projected->has("number"));
  EXPECT_EQ(projected->get<std::string>("text"),
            test::TestHelper::CreateDoc(103, schema).get<std::string>("text"));
}

TEST_P(SegmentTest, FetchSingleRow) {
  int doc_count = 10;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  auto func = [&](int index) -> void {
    ExecBatchPtr batch =
        segment->fetch({"id", "name", "age"}, index).ValueOrDie();
    ASSERT_TRUE(batch != nullptr);
    EXPECT_EQ(batch->length, 1);
    EXPECT_EQ(batch->values.size(), 3);

    auto id_scalar = batch->values[0].scalar();
    ASSERT_TRUE(id_scalar != nullptr);
    auto id_value = std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
    ASSERT_TRUE(id_value != nullptr);
    EXPECT_EQ(id_value->value, index);
  };

  for (int i = 0; i < doc_count; ++i) {
    func(i);
  }
}

TEST_P(SegmentTest, FetchSingleRowWithPersistStore) {
  // first insert 1000 doc
  int doc_count = 1000;
  {
    auto segment = test::TestHelper::CreateSegmentWithDoc(
        col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
        options_, 0, doc_count);
    ASSERT_TRUE(segment != nullptr);
  }

  // Open
  {
    Version v = version_manager_->get_current_version();
    SegmentOptions open_options;
    open_options.read_only_ = false;
    auto result =
        Segment::Open(col_path_, *schema_, *v.writing_segment_meta(), id_map_,
                      delete_store_, version_manager_, open_options);
    ASSERT_TRUE(result.has_value());
    auto segment = result.value();

    test::TestHelper::SegmentInsertDoc(segment, *schema_, doc_count,
                                       doc_count * 2);

    auto func = [&](int index) -> void {
      ExecBatchPtr batch =
          segment->fetch({"id", "name", "age"}, index).ValueOrDie();
      ASSERT_TRUE(batch != nullptr);
      EXPECT_EQ(batch->length, 1);
      EXPECT_EQ(batch->values.size(), 3);

      auto id_scalar = batch->values[0].scalar();
      ASSERT_TRUE(id_scalar != nullptr);
      auto id_value = std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
      ASSERT_TRUE(id_value != nullptr);
      EXPECT_EQ(id_value->value, index);
    };

    for (int i = 0; i < doc_count * 2; ++i) {
      func(i);
    }
  }
}

TEST_P(SegmentTest, FetchSingleRowWithUserID) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  ExecBatchPtr batch = segment->fetch({USER_ID, "id", "name"}, 2).ValueOrDie();
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto user_id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(user_id_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::StringScalar>(user_id_scalar) !=
              nullptr);
}

TEST_P(SegmentTest, FetchSingleRowWithGlobalDocID) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  ExecBatchPtr batch =
      segment->fetch({GLOBAL_DOC_ID, "id", "name"}, 4).ValueOrDie();
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto global_doc_id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(global_doc_id_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::UInt64Scalar>(
                  global_doc_id_scalar) != nullptr);
}

TEST_P(SegmentTest, FetchSingleRowWithNegativeIndex) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  auto batch = segment->fetch({"id", "name"}, -1);
  EXPECT_FALSE(batch.ok());
}

TEST_P(SegmentTest, FetchSingleRowWithOutOfRangeIndex) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  auto batch = segment->fetch({"id", "name"}, 15);
  EXPECT_FALSE(batch.ok());
}

TEST_P(SegmentTest, FetchSingleRowWithInvalidColumn) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  auto batch = segment->fetch({"id", "invalid_column"}, 0);
  EXPECT_FALSE(batch.ok());
}

TEST_P(SegmentTest, FetchSingleRowWithEmptyColumns) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  auto batch = segment->fetch({}, 0);
  EXPECT_FALSE(batch.ok());
}

TEST_P(SegmentTest, FetchSingleRowFromEmptySegment) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);

  auto batch = segment->fetch({"id", "name"}, 0);
  EXPECT_FALSE(batch.ok());
}

TEST_P(SegmentTest, FetchSingleRowWithBinaryFields) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  ExecBatchPtr batch =
      segment->fetch({"binary", "array_binary"}, 1).ValueOrDie();
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 2);

  auto binary_scalar = batch->values[0].scalar();
  ASSERT_TRUE(binary_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::BinaryScalar>(binary_scalar) !=
              nullptr);

  auto array_binary_scalar = batch->values[1].scalar();
  ASSERT_TRUE(array_binary_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::ListScalar>(
                  array_binary_scalar) != nullptr);
}

TEST_P(SegmentTest, Recover) {
  // first insert 100 doc
  int doc_count = 100;
  {
    auto segment = test::TestHelper::CreateSegmentWithDoc(
        col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
        options_, 0, doc_count);
    ASSERT_TRUE(segment != nullptr);
  }

  // simulate wal file
  {
    Version v = version_manager_->get_current_version();
    auto writing_block_id =
        v.writing_segment_meta()->writing_forward_block_->id();
    auto wal_path = FileHelper::MakeWalPath(col_path_, 0, writing_block_id);
    WalOptions wal_option{0, true};
    WalFilePtr wal_file;
    WalFile::CreateAndOpen(wal_path, wal_option, &wal_file);
    ASSERT_TRUE(wal_file != nullptr);

    for (int i = doc_count; i < doc_count + 100; i++) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      doc.set_operator(Operator::INSERT);
      std::vector<uint8_t> buf = doc.serialize();
      auto ret = wal_file->append(std::string(buf.begin(), buf.end()));
      ASSERT_EQ(ret, 0);
    }

    for (int i = 0; i < doc_count; i++) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      doc.set_doc_id(i);  // global doc id
      doc.set_operator(Operator::UPDATE);
      std::vector<uint8_t> buf = doc.serialize();
      auto ret = wal_file->append(std::string(buf.begin(), buf.end()));
      ASSERT_EQ(ret, 0);
    }

    // Upserting the same keys again replaces the rows from the first update.
    for (int i = 0; i < doc_count; i++) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      doc.set_doc_id(2 * doc_count + i);
      doc.set_operator(Operator::UPDATE);
      std::vector<uint8_t> buf = doc.serialize();
      auto ret = wal_file->append(std::string(buf.begin(), buf.end()));
      ASSERT_EQ(ret, 0);
    }

    for (int i = 0; i < doc_count; i++) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      doc.set_doc_id(3 * doc_count + i);
      doc.set_operator(Operator::DELETE);
      std::vector<uint8_t> buf = doc.serialize();
      auto ret = wal_file->append(std::string(buf.begin(), buf.end()));
      ASSERT_EQ(ret, 0);
    }
  }

  // recover
  {
    Version v = version_manager_->get_current_version();
    SegmentOptions open_options;
    open_options.read_only_ = false;
    auto result =
        Segment::Open(col_path_, *schema_, *v.writing_segment_meta(), id_map_,
                      delete_store_, version_manager_, open_options);
    ASSERT_TRUE(result.has_value());
    auto segment = result.value();

    auto combined_reader = segment->scan({"id"});
    std::shared_ptr<arrow::RecordBatch> batch;
    uint32_t total_doc = 0;
    while (true) {
      auto status = combined_reader->ReadNext(&batch);
      if (status.ok() == false) break;
      if (batch == nullptr) break;

      total_doc += batch->num_rows();
      EXPECT_EQ(batch->num_columns(), 1);
    }
    // Why 400 ? because in segment we just mark deleted doc
    EXPECT_EQ(total_doc, 400);

    auto filter = delete_store_->make_filter();
    auto actual_doc_count = segment->doc_count(filter);
    EXPECT_EQ(actual_doc_count, 100);
  }
}

TEST_P(SegmentTest, UpdateDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 10);

  // Create a new document to update
  Doc update_doc = test::TestHelper::CreateDoc(5, *schema_);
  update_doc.set_doc_id(1);
  update_doc.set<std::string>("name", "updated_name");
  update_doc.set<uint32_t>("age", 99);

  // Update the document
  auto status = segment->update(update_doc);
  EXPECT_TRUE(status.ok()) << "Update failed: " << status.message();
  EXPECT_TRUE(delete_store_->is_deleted(5));
  EXPECT_FALSE(delete_store_->is_deleted(1));

  // after update
  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 10);

  // Fetch the updated document and verify changes
  // Note: The parameter here is the internal global_doc_id, not user-specified
  auto ret_doc = segment->fetch(10);
  EXPECT_TRUE(ret_doc != nullptr);
  EXPECT_EQ(ret_doc->get<std::string>("name"), "updated_name");
  EXPECT_EQ(ret_doc->get<uint32_t>("age"), 99);
}

TEST_P(SegmentTest, UpdateDocBatch) {
  int doc_count = 10;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);
  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, doc_count);

  // Create a new document to update
  for (int i = 0; i < doc_count; i++) {
    Doc update_doc = test::TestHelper::CreateDoc(i, *schema_);
    // Update the document
    auto status = segment->update(update_doc);
    EXPECT_TRUE(status.ok()) << "Update failed: " << status.message();
  }

  // after update
  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, doc_count);

  // Fetch the updated document and verify changes
  // Note: The parameter here is the internal global_doc_id, not user-specified
  auto ret_doc = segment->fetch(doc_count * 2 - 1);
  EXPECT_TRUE(ret_doc != nullptr);
  EXPECT_EQ(ret_doc->get<std::string>("name"),
            "value_" + std::to_string(doc_count - 1));
}

TEST_P(SegmentTest, DeleteDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 10);

  // Delete a document by primary key
  auto status = segment->Delete("pk_5");
  EXPECT_TRUE(status.ok()) << "Delete by pk failed: " << status.message();

  // after delete
  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 9);

  // Delete a document by global doc id
  status = segment->Delete(3);
  EXPECT_TRUE(status.ok()) << "Delete by global doc id failed: "
                           << status.message();

  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 8);
}

TEST_P(SegmentTest, DeletePropagatesIdMapFailureAndRetriesOnReplay) {
  auto segment = create_segment_with_docs(2);
  ASSERT_NE(segment, nullptr);
  ASSERT_TRUE(segment->flush().ok());
  const auto meta = segment->meta();
  const auto path = id_map_->working_dir();
  ASSERT_TRUE(id_map_->close().ok());
  ASSERT_TRUE(id_map_->open(path, false, true).ok());

  // A doc-ID delete has no key to remove. A keyed delete must report the error.
  ASSERT_TRUE(segment->Delete(1).ok());
  auto status = segment->Delete("pk_0");
  ASSERT_EQ(StatusCode::INTERNAL_ERROR, status.code());
  EXPECT_FALSE(delete_store_->is_deleted(0));
  uint64_t id;
  ASSERT_TRUE(id_map_->get("pk_0", &id).ok());
  EXPECT_EQ(0u, id);

  // The read-only map prevents a checkpoint on close, leaving the WAL intact.
  segment.reset();
  auto reopen = [&] {
    delete_store_ = std::make_shared<DeleteStore>(col_name_);
    return Segment::Open(col_path_, *schema_, *meta, id_map_, delete_store_,
                         version_manager_, options_);
  };
  auto failed = reopen();
  ASSERT_FALSE(failed.has_value());
  EXPECT_NE(failed.error().message().find(status.message()), std::string::npos);
  ASSERT_TRUE(id_map_->close().ok());
  ASSERT_TRUE(id_map_->open(path, false, false).ok());
  auto recovered = reopen();
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  EXPECT_TRUE(delete_store_->is_deleted(0));
  EXPECT_TRUE(delete_store_->is_deleted(1));
  ASSERT_TRUE(id_map_->get("pk_0", &id).ok());
  EXPECT_EQ(INVALID_DOC_ID, id);
}

TEST_P(SegmentTest, DeleteBatch) {
  int doc_count = 10;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, doc_count);

  for (int i = 0; i < doc_count; i++) {
    auto status = segment->Delete("pk_" + std::to_string(i));
    EXPECT_TRUE(status.ok()) << "Delete by pk failed: " << status.message();
  }

  // after delete
  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 0);
}


TEST_P(SegmentTest, UpsertDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 5);

  // Upsert an existing document
  Doc upsert_doc1 = test::TestHelper::CreateDoc(3, *schema_);
  upsert_doc1.set<std::string>("name", "upserted_name");
  auto status = segment->upsert(upsert_doc1);
  EXPECT_TRUE(status.ok()) << "Upsert existing doc failed: "
                           << status.message();

  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 5);

  // Verify the update
  auto ret_doc = segment->fetch(5);
  EXPECT_TRUE(ret_doc != nullptr);
  EXPECT_EQ(ret_doc->get<std::string>("name"), "upserted_name");

  // Upsert a new document
  Doc upsert_doc2 = test::TestHelper::CreateDoc(6, *schema_);
  upsert_doc2.set<std::string>("name", "new_upserted_doc");
  status = segment->upsert(upsert_doc2);
  EXPECT_TRUE(status.ok()) << "Upsert new doc failed: " << status.message();

  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 6);

  // Verify the new document was inserted
  ret_doc = segment->fetch(6);
  EXPECT_TRUE(ret_doc != nullptr);
  EXPECT_EQ(ret_doc->get<std::string>("name"), "new_upserted_doc");
}

TEST_P(SegmentTest, UpsertDocBatch) {
  int doc_count = 10;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  // before update
  uint64_t count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, doc_count);

  for (int i = 0; i < doc_count; i++) {
    // Upsert existing document
    Doc upsert_doc1 = test::TestHelper::CreateDoc(i, *schema_);
    upsert_doc1.set<std::string>("name", "upserted_name" + std::to_string(i));
    auto status = segment->upsert(upsert_doc1);
    EXPECT_TRUE(status.ok())
        << "Upsert existing doc failed: " << status.message();

    // Upsert new document
    Doc upsert_doc2 = test::TestHelper::CreateDoc(doc_count + i, *schema_);
    upsert_doc2.set<std::string>("name",
                                 "new_upserted_doc" + std::to_string(i));
    status = segment->upsert(upsert_doc2);
    EXPECT_TRUE(status.ok()) << "Upsert new doc failed: " << status.message();
  }

  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, doc_count * 2);

  int incr_idx = 0;
  for (int i = doc_count; i < doc_count + doc_count * 2; i += 2) {
    // Verify the update
    auto ret_doc = segment->fetch(i);
    EXPECT_TRUE(ret_doc != nullptr);
    EXPECT_EQ(ret_doc->get<std::string>("name"),
              "upserted_name" + std::to_string(incr_idx));

    // Verify the new document was inserted
    ret_doc = segment->fetch(i + 1);
    EXPECT_EQ(ret_doc->get<std::string>("name"),
              "new_upserted_doc" + std::to_string(incr_idx));
    incr_idx++;
  }
}

TEST_P(SegmentTest, Flush) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 100);
  ASSERT_TRUE(segment != nullptr);

  // Flush the segment
  auto status = segment->flush();
  EXPECT_TRUE(status.ok()) << "Flush failed: " << status.message();
}

TEST_P(SegmentTest, RetryDeletionSnapshotAfterManifestFailure) {
  auto segment = create_segment_with_docs(2);
  ASSERT_NE(segment, nullptr);
  ASSERT_TRUE(segment->Delete("pk_0").ok());
  ASSERT_TRUE(segment->flush().ok());

  // Block the next manifest write after the bitmap has been prepared.
  const auto manifest =
      FileHelper::MakeFilePath(col_path_, FileID::MANIFEST_FILE, 1);
  const auto bitmap =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 2);
  auto writing_meta = [&] {
    return version_manager_->get_current_version().writing_segment_meta();
  };
  ASSERT_TRUE(writing_meta());
  const auto committed = *writing_meta();
  auto replacement = test::TestHelper::CreateDoc(1, *schema_);
  ASSERT_TRUE(segment->upsert(replacement).ok());
  EXPECT_EQ(committed, *writing_meta());
  ASSERT_TRUE(FileHelper::CreateDirectory(manifest));
  ASSERT_FALSE(segment->flush().ok());
  EXPECT_TRUE(delete_store_->modified_since_last_flush());
  EXPECT_EQ(1u, version_manager_->delete_snapshot_path_suffix());
  EXPECT_EQ(committed, *writing_meta());

  // Discard the uncommitted file so the retry must recreate it.
  ASSERT_TRUE(FileHelper::RemoveFile(bitmap));
  ASSERT_TRUE(FileHelper::RemoveDirectory(manifest));
  ASSERT_TRUE(segment->flush().ok());
  EXPECT_FALSE(delete_store_->modified_since_last_flush());
  EXPECT_TRUE(FileHelper::FileExists(manifest));
  auto recovered = VersionManager::Recovery(col_path_);
  ASSERT_TRUE(recovered.has_value());
  ASSERT_EQ(2u, (*recovered)->delete_snapshot_path_suffix());
  const auto version = (*recovered)->get_current_version();
  ASSERT_TRUE(version.writing_segment_meta());
  EXPECT_EQ(*segment->meta(), *version.writing_segment_meta());
  auto reopened = DeleteStore::CreateAndLoad(col_name_, bitmap);
  ASSERT_NE(reopened, nullptr);
  EXPECT_TRUE(reopened->is_deleted(0));
  EXPECT_TRUE(reopened->is_deleted(1));
}

TEST_P(SegmentTest, FlushAfterInsert) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 100);
  ASSERT_TRUE(segment != nullptr);

  // Flush the segment
  auto status = segment->flush();
  EXPECT_TRUE(status.ok()) << "Flush failed: " << status.message();

  test::TestHelper::SegmentInsertDoc(segment, *schema_, 100, 150);

  ASSERT_EQ(segment->doc_count(), 150);

  for (int i = 0; i < 150; i++) {
    auto ret_doc = segment->fetch(i);
    EXPECT_TRUE(ret_doc != nullptr);

    Doc verify_doc = test::TestHelper::CreateDoc(i, *schema_);
    auto vv = verify_doc.get<std::vector<float>>("dense_fp32").value();
    auto v = ret_doc->get<std::vector<float>>("dense_fp32").value();
    for (uint32_t j = 0; j < vv.size(); j++) {
      ASSERT_FLOAT_EQ(v[j], vv[j]);
    }
  }
}

TEST_P(SegmentTest, Dump) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 100);
  ASSERT_TRUE(segment != nullptr);

  // Dump the segment
  auto status = segment->dump();
  EXPECT_TRUE(status.ok()) << "Flush failed: " << status.message();

  status = segment->dump();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::NOT_SUPPORTED);
}

TEST_P(SegmentTest, FreezeBeforePreparingForReuse) {
  auto segment = create_segment_with_docs(4);
  ASSERT_TRUE(segment);
  EXPECT_FALSE(segment->is_frozen());
  EXPECT_FALSE(segment->requires_writer_switch());
  auto active = segment->prepare_for_reuse(nullptr);
  ASSERT_FALSE(active.has_value());
  EXPECT_EQ(active.error().code(), StatusCode::NOT_SUPPORTED);

  ASSERT_TRUE(segment->dump(Segment::DumpMode::kFreeze).ok());
  EXPECT_TRUE(segment->is_frozen());
  EXPECT_TRUE(segment->requires_writer_switch());
  auto column = segment->get_scalar_indexer("int32");
  ASSERT_TRUE(column);
  EXPECT_FALSE(column->is_sealed());
  auto doc = test::TestHelper::CreateDoc(4, *schema_);
  EXPECT_EQ(segment->insert(doc).code(), StatusCode::NOT_SUPPORTED);
  // The old writer is frozen but the switch has not finished yet.
  auto switching = segment->prepare_for_reuse(nullptr);
  ASSERT_FALSE(switching.has_value());
  EXPECT_EQ(switching.error().code(), StatusCode::NOT_SUPPORTED);
  segment->remove_writing_forward_block();

  std::atomic<bool> stop{true};
  auto cancelled = segment->prepare_for_reuse(&stop);
  ASSERT_FALSE(cancelled.has_value());
  EXPECT_EQ(cancelled.error().code(), StatusCode::CANCELLED);
  EXPECT_FALSE(column->is_sealed());

  stop.store(false);
  auto decision = segment->prepare_for_reuse(&stop);
  ASSERT_TRUE(decision.has_value()) << decision.error().message();
  EXPECT_EQ(*decision, Segment::ReuseDecision::kReuse);
  EXPECT_TRUE(column->is_sealed());
}

TEST_P(SegmentTest, PartiallySealedWriterStillNeedsFreeze) {
  auto segment = create_segment_with_docs(4);
  ASSERT_TRUE(segment);
  ASSERT_TRUE(segment->flush().ok());
  auto column = segment->get_scalar_indexer("int32");
  ASSERT_TRUE(column);
  ASSERT_TRUE(column->seal().ok());
  EXPECT_TRUE(segment->requires_writer_switch());
  EXPECT_FALSE(segment->is_frozen());
  auto doc = test::TestHelper::CreateDoc(4, *schema_);
  EXPECT_EQ(segment->insert(doc).code(), StatusCode::NOT_SUPPORTED);
  ASSERT_TRUE(segment->dump().ok());
  EXPECT_TRUE(segment->is_frozen());
}

TEST_P(SegmentTest, ReopenedFrozenInputNeedsRebuildWithoutSealMarker) {
  auto segment = create_segment_with_docs(4);
  ASSERT_TRUE(segment);
  ASSERT_TRUE(segment->dump(Segment::DumpMode::kFreeze).ok());
  segment->remove_writing_forward_block();
  auto meta = segment->meta();
  segment.reset();

  options_.read_only_ = true;
  auto reopened = Segment::Open(col_path_, *schema_, *meta, id_map_,
                                delete_store_, version_manager_, options_);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_TRUE((*reopened)->is_frozen());
  auto decision = (*reopened)->prepare_for_reuse(nullptr);
  ASSERT_TRUE(decision.has_value()) << decision.error().message();
  EXPECT_EQ(*decision, Segment::ReuseDecision::kRebuild);
}

TEST_P(SegmentTest, DocCount) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 50);
  ASSERT_TRUE(segment != nullptr);

  // Get document count
  uint64_t count = segment->doc_count();
  EXPECT_EQ(count, 50);

  // Delete some documents
  segment->Delete("pk_10");
  segment->Delete("pk_20");
  segment->Delete("pk_30");

  // Get document count again
  count = segment->doc_count(delete_store_->make_filter());
  EXPECT_EQ(count, 47);
}

// TEST_P(SegmentTest, Insert100WData) {
//   options_.max_buffer_size_ = 8 * 1024 * 1024;

//   auto segment = test::TestHelper::CreateSegmentWithDoc(
//       col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
//       options_, 0, 0);
//   ASSERT_TRUE(segment != nullptr);

//   uint64_t MAX_DOC = 1000000;
//   auto start = std::chrono::system_clock::now();
//   test::TestHelper::SegmentInsertDoc(segment, *schema_, 0, MAX_DOC);
//   auto end = std::chrono::system_clock::now();
//   auto cost = std::chrono::duration_cast<std::chrono::milliseconds>(end -
//   start)
//                   .count();
//   std::cout << "insert cost " << cost << "ms" << std::endl;

//   start = std::chrono::system_clock::now();
//   ;
//   auto combined_reader = segment->scan(
//       {"id", "name", "age", USER_ID, GLOBAL_DOC_ID, LOCAL_ROW_ID});
//   std::shared_ptr<arrow::RecordBatch> batch;
//   uint32_t total_doc = 0;
//   while (true) {
//     auto status = combined_reader->ReadNext(&batch);
//     if (status.ok() == false) break;
//     if (batch == nullptr) break;
//     total_doc += batch->num_rows();
//   }
//   end = std::chrono::system_clock::now();
//   cost = std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
//              .count();
//   std::cout << "scan cost " << cost << "ms" << std::endl;

//   EXPECT_EQ(total_doc, MAX_DOC);
// }

TEST_P(SegmentTest, CombinedVectorColumnIndexer) {
  options_.max_buffer_size_ = 10 * 1024;

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);


  uint64_t max_doc = 1000;
  test::TestHelper::SegmentInsertDoc(segment, *schema_, 0, max_doc);

  Doc new_doc = test::TestHelper::CreateDoc(1000, *schema_);
  auto status = segment->insert(new_doc);
  ASSERT_TRUE(status.ok());

  auto combined_indexer = segment->get_combined_vector_indexer("dense_fp32");
  ASSERT_TRUE(combined_indexer != nullptr);

  // fetch
  auto fetched_data = combined_indexer->fetch(1000);
  ASSERT_TRUE(fetched_data);
  const float *dense_vector = reinterpret_cast<const float *>(
      std::get<vector_column_params::DenseVectorBuffer>(
          fetched_data->vector_buffer)
          .data.data());

  auto vv = new_doc.get<std::vector<float>>("dense_fp32").value();

  for (uint32_t i = 0; i < vv.size(); i++) {
    ASSERT_FLOAT_EQ(dense_vector[i], vv[i]);
  }

  // query
  auto dense_fp32_field = schema_->get_field("dense_fp32");
  auto query_vector = new_doc.get<std::vector<float>>("dense_fp32").value();
  auto query = vector_column_params::VectorData{
      vector_column_params::DenseVector{query_vector.data()}};
  vector_column_params::QueryParams query_params;
  query_params.dimension = dense_fp32_field->dimension();
  query_params.topk = 10;
  query_params.filter = nullptr;
  query_params.fetch_vector = false;
  auto results = combined_indexer->search(query, query_params);
  ASSERT_TRUE(results.has_value());

  auto vector_results =
      dynamic_cast<VectorIndexResults *>(results.value().get());
  ASSERT_TRUE(vector_results);
  ASSERT_EQ(vector_results->count(), 10);

  int count = 0;
  auto iter = vector_results->create_iterator();
  while (iter->valid()) {
    count++;
    iter->next();
  }
  ASSERT_EQ(count, 10);
}

TEST_P(SegmentTest, CombinedVectorColumnIndexerWithQuantVectorIndex) {
  options_.max_buffer_size_ = 10 * 1024;

  auto tmp_schema = test::TestHelper::CreateSchemaWithVectorIndex(
      false, "demo",
      std::make_shared<HnswIndexParams>(MetricType::IP, 16, 20,
                                        QuantizeType::FP16));

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *tmp_schema, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);


  uint64_t max_doc = 1000;
  test::TestHelper::SegmentInsertDoc(segment, *schema_, 0, max_doc);

  Doc new_doc = test::TestHelper::CreateDoc(1000, *schema_);
  auto status = segment->insert(new_doc);
  ASSERT_TRUE(status.ok());

  auto combined_indexer =
      segment->get_quant_combined_vector_indexer("dense_fp32");
  ASSERT_TRUE(combined_indexer != nullptr);

  // fetch
  auto fetched_data = combined_indexer->fetch(1000);
  ASSERT_TRUE(fetched_data);
  const float *dense_vector = reinterpret_cast<const float *>(
      std::get<vector_column_params::DenseVectorBuffer>(
          fetched_data->vector_buffer)
          .data.data());

  auto vv = new_doc.get<std::vector<float>>("dense_fp32").value();

  for (uint32_t i = 0; i < vv.size(); i++) {
    EXPECT_NEAR(dense_vector[i], vv[i], 0.1);
  }

  // query
  auto dense_fp32_field = schema_->get_field("dense_fp32");
  auto query_vector = new_doc.get<std::vector<float>>("dense_fp32").value();
  auto query = vector_column_params::VectorData{
      vector_column_params::DenseVector{query_vector.data()}};
  vector_column_params::QueryParams query_params;
  query_params.dimension = dense_fp32_field->dimension();
  query_params.topk = 10;
  query_params.filter = nullptr;
  query_params.fetch_vector = false;
  query_params.query_params =
      std::make_shared<zvec::QueryParams>(IndexType::HNSW);
  query_params.query_params->set_is_using_refiner(true);

  auto results = combined_indexer->search(query, query_params);
  ASSERT_TRUE(results.has_value());

  auto vector_results =
      dynamic_cast<VectorIndexResults *>(results.value().get());
  ASSERT_TRUE(vector_results);
  ASSERT_EQ(vector_results->count(), 10);

  int count = 0;
  auto iter = vector_results->create_iterator();
  while (iter->valid()) {
    count++;
    iter->next();
  }
  ASSERT_EQ(count, 10);
}

TEST_P(SegmentTest, CombinedVectorColumnIndexerQueryWithPks) {
  options_.max_buffer_size_ = 10 * 1024;

  auto tmp_schema = test::TestHelper::CreateSchemaWithVectorIndex(
      false, "demo", std::make_shared<HnswIndexParams>(MetricType::IP));

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *tmp_schema, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);


  uint64_t max_doc = 1000;
  test::TestHelper::SegmentInsertDoc(segment, *schema_, 0, max_doc);

  auto combined_indexer = segment->get_combined_vector_indexer("dense_fp32");
  ASSERT_TRUE(combined_indexer != nullptr);

  Doc verify_doc = test::TestHelper::CreateDoc(999, *schema_);
  std::vector<std::vector<uint64_t>> bf_pks = {
      {10, 20, 30, 40, 50, 60, 70, 80, 90, 999}};
  // query
  auto dense_fp32_field = schema_->get_field("dense_fp32");
  auto query_vector = verify_doc.get<std::vector<float>>("dense_fp32").value();
  auto query = vector_column_params::VectorData{
      vector_column_params::DenseVector{query_vector.data()}};
  vector_column_params::QueryParams query_params;
  query_params.data_type = dense_fp32_field->data_type();
  query_params.dimension = dense_fp32_field->dimension();
  query_params.topk = 10;
  query_params.filter = nullptr;
  query_params.fetch_vector = false;
  query_params.query_params =
      std::make_shared<zvec::QueryParams>(IndexType::HNSW);
  query_params.bf_pks = bf_pks;

  auto results = combined_indexer->search(query, query_params);
  ASSERT_TRUE(results.has_value());

  auto vector_results =
      dynamic_cast<VectorIndexResults *>(results.value().get());
  ASSERT_TRUE(vector_results);
  ASSERT_EQ(vector_results->count(), 10);

  int count = 0;
  std::vector<uint64_t> result_doc_ids;
  auto iter = vector_results->create_iterator();
  while (iter->valid()) {
    count++;
    result_doc_ids.push_back(iter->doc_id());
    iter->next();
  }
  ASSERT_EQ(count, 10);
  // need reverse result_doc_ids
  std::reverse(result_doc_ids.begin(), result_doc_ids.end());
  ASSERT_EQ(result_doc_ids, bf_pks[0]);
}


TEST_P(SegmentTest, ConcurrentInsertOperations) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);

  const int num_threads = 4;
  const int docs_per_thread = 50;
  std::vector<std::thread> threads;

  // Launch multiple threads to insert documents concurrently
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < docs_per_thread; ++i) {
        int doc_id = t * docs_per_thread + i;
        Doc doc = test::TestHelper::CreateDoc(doc_id, *schema_);
        auto status = segment->insert(doc);
        EXPECT_TRUE(status.ok())
            << "Thread " << t << " insert failed for doc " << doc_id;
      }
    });
  }

  // Wait for all threads to complete
  for (auto &thread : threads) {
    thread.join();
  }

  // Verify total document count
  uint64_t count = segment->doc_count();
  EXPECT_EQ(count, num_threads * docs_per_thread);
}

TEST_P(SegmentTest, ConcurrentMixedOperations) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 100);
  ASSERT_TRUE(segment != nullptr);

  std::vector<std::thread> threads;

  // Thread 1: Insert new documents
  threads.emplace_back([&]() {
    for (int i = 100; i < 120; ++i) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      auto status = segment->insert(doc);
      EXPECT_TRUE(status.ok() || status.code() == StatusCode::ALREADY_EXISTS);
    }
  });

  // Thread 2: Update existing documents
  threads.emplace_back([&]() {
    for (int i = 0; i < 50; i += 5) {
      Doc doc = test::TestHelper::CreateDoc(i, *schema_);
      doc.set<std::string>("name", "updated_concurrent_" + std::to_string(i));
      auto status = segment->update(doc);
      EXPECT_TRUE(status.ok() || status.code() == StatusCode::NOT_FOUND);
    }
  });

  // Thread 3: Delete documents
  threads.emplace_back([&]() {
    for (int i = 50; i < 100; i += 10) {
      auto status = segment->Delete("pk_" + std::to_string(i));
      EXPECT_TRUE(status.ok() || status.code() == StatusCode::NOT_FOUND);
    }
  });

  // Wait for all threads to complete
  for (auto &thread : threads) {
    thread.join();
  }
}

// corner cases
TEST_P(SegmentTest, DuplicateInsert) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);

  Doc doc1 = test::TestHelper::CreateDoc(0, *schema_);
  auto status1 = segment->insert(doc1);
  EXPECT_TRUE(status1.ok()) << "First insert failed: " << status1.message();

  auto meta = segment->meta();
  ASSERT_TRUE(meta != nullptr);
  auto &mem_block = meta->writing_forward_block().value();
  EXPECT_EQ(mem_block.doc_count_, 1);
  EXPECT_EQ(mem_block.min_doc_id_, 0);
  EXPECT_EQ(mem_block.max_doc_id_, 0);

  auto doc = segment->fetch(0);
  EXPECT_TRUE(doc != nullptr);
  EXPECT_EQ(*doc, doc1);

  auto status2 = segment->insert(doc1);
  EXPECT_FALSE(status2.ok()) << "Duplicate insert should fail";

  auto fetched_doc = segment->fetch(0);
  ASSERT_TRUE(fetched_doc != nullptr);
  EXPECT_NE(fetched_doc->get<std::string>("name").value(), "duplicate_name");
}

TEST_P(SegmentTest, DuplicateDelete) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  auto status1 = segment->Delete("pk_2");
  EXPECT_TRUE(status1.ok()) << "First delete failed: " << status1.message();

  auto status2 = segment->Delete("pk_2");
  EXPECT_FALSE(status2.ok()) << "Duplicate delete should fail";

  auto status3 = segment->Delete(2);
  EXPECT_FALSE(status3.ok())
      << "Delete by doc_id of already deleted doc should fail";
}

TEST_P(SegmentTest, DeleteNonExistentDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  auto status1 = segment->Delete("pk_999");
  EXPECT_FALSE(status1.ok()) << "Delete non-existent pk should fail";
}

TEST_P(SegmentTest, UpdateNonExistentDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  Doc doc = test::TestHelper::CreateDoc(999, *schema_);
  doc.set<std::string>("name", "non_existent_doc");

  auto status = segment->update(doc);
  EXPECT_FALSE(status.ok()) << "Update non-existent doc should fail";
}

TEST_P(SegmentTest, UpsertNonExistentDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  Doc doc = test::TestHelper::CreateDoc(999, *schema_);
  doc.set<std::string>("name", "new_upserted_doc");

  auto status = segment->upsert(doc);
  EXPECT_TRUE(status.ok()) << "Upsert non-existent doc should succeed: "
                           << status.message();

  auto filter = delete_store_->make_filter();
  uint64_t count = segment->doc_count(filter);
  EXPECT_EQ(count, 6);
}

TEST_P(SegmentTest, ScanWithEmptyColumns) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  auto reader = segment->scan({});
  ASSERT_TRUE(reader == nullptr);
}

TEST_P(SegmentTest, ScanWithInvalidColumns) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  // Try to scan with invalid column name
  auto reader = segment->scan({"invalid_column"});
  EXPECT_TRUE(reader == nullptr);
}

TEST_P(SegmentTest, FetchNonExistentDoc) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  auto doc = segment->fetch(999);
  EXPECT_TRUE(doc == nullptr) << "Fetch non-existent doc should return nullptr";
}

TEST_P(SegmentTest, FetchWithInvalidSegmentDocIDs) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  std::vector<int> invalid_segment_doc_ids = {999, 1000};
  auto table = segment->fetch({"id", "name"}, invalid_segment_doc_ids);

  ASSERT_FALSE(table.ok());
}

TEST_P(SegmentTest, FetchWithInvalidColumns) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 10);
  ASSERT_TRUE(segment != nullptr);

  // Try to fetch with invalid column name
  std::vector<int> segment_doc_ids = {0, 1, 2};
  auto table = segment->fetch({"invalid_column"}, segment_doc_ids);
  EXPECT_FALSE(table.ok());
}

TEST_P(SegmentTest, InsertEmptyDocWithNullableSchema) {
  auto nullable_schema = test::TestHelper::CreateNormalSchema(true, col_name_);

  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *nullable_schema, 0, 0, id_map_, delete_store_,
      version_manager_, options_, 0, 0);
  ASSERT_TRUE(segment != nullptr);

  Doc empty_doc;
  empty_doc.set_pk("pk_empty");
  auto status = segment->insert(empty_doc);
  EXPECT_TRUE(status.ok());
}

TEST_P(SegmentTest, MultipleDuplicateDeletes) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 5);
  ASSERT_TRUE(segment != nullptr);

  auto status1 = segment->Delete("pk_1");
  EXPECT_TRUE(status1.ok());

  for (int i = 0; i < 10; ++i) {
    auto status = segment->Delete("pk_1");
    EXPECT_FALSE(status.ok()) << "Delete iteration " << i << " should fail";
  }

  auto filter = delete_store_->make_filter();
  uint64_t count = segment->doc_count(filter);
  EXPECT_EQ(count, 4);
}

TEST_P(SegmentTest, FetchWithTwoVectorFields) {
  schema_->add_field(std::make_shared<FieldSchema>(
      "dense2_fp32", DataType::VECTOR_FP32, 128, false,
      std::make_shared<FlatIndexParams>(MetricType::IP)));

  int doc_count = 1000;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);
  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  auto v = recover_version_mgr->get_current_version();

  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  int incr_doc_count = 1000;
  auto result = Segment::Open(col_path_, *schema_, *v.writing_segment_meta(),
                              recover_id_map, recover_delete_store,
                              recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  auto s = test::TestHelper::SegmentInsertDoc(
      segment, *schema_, doc_count, doc_count + incr_doc_count, false);
  ASSERT_TRUE(s.ok());

  for (int i = 0; i < doc_count + incr_doc_count; i++) {
    auto expect_doc = test::TestHelper::CreateDoc(i, *schema_);
    auto ret_doc = segment->fetch(i);
    if (*ret_doc != expect_doc) {
      std::cout << "   ret_doc: " << ret_doc->to_string() << std::endl;
      std::cout << "expect_doc: " << expect_doc.to_string() << std::endl;
    }
    ASSERT_EQ(*ret_doc, expect_doc);
  }
}

TEST_P(SegmentTest, FetchPerf) {
  // create segment
  int doc_count = 1000;
  options_.max_buffer_size_ = 100 * 1024;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  // convert writing segment meta to persisted segment meta
  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();
  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // open persist segment
  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  s = segment->add_column(
      std::make_shared<FieldSchema>("add_int32", DataType::INT32, false),
      "int32 + 1", AddColumnOptions());
  EXPECT_TRUE(s.ok());

  std::vector<int> segment_doc_ids = {0, 3, 6, 1, 0, 501, 999};
  auto func = [&](const std::vector<std::string> columns,
                  int local_row_id_idx) -> void {
    auto combined_table = segment->fetch(columns, segment_doc_ids).ValueOrDie();
    ASSERT_TRUE(combined_table != nullptr);
    EXPECT_EQ(combined_table->num_columns(), columns.size());
    EXPECT_EQ(combined_table->num_rows(), segment_doc_ids.size());

    auto field = combined_table->schema()->field(local_row_id_idx);
    EXPECT_EQ(field->name(), LOCAL_ROW_ID);

    // Get data from the LOCAL_ROW_ID column for each row
    auto id_column = combined_table->column(local_row_id_idx);
    auto id_array =
        std::dynamic_pointer_cast<arrow::UInt64Array>(id_column->chunk(0));

    std::vector<int32_t> &expected_ids = segment_doc_ids;
    std::vector<int32_t> actual_ids;

    for (int i = 0; i < id_array->length(); ++i) {
      actual_ids.push_back(id_array->Value(i));
    }

    EXPECT_EQ(actual_ids, expected_ids)
        << "ID column values don't match expected order";
  };

  func({LOCAL_ROW_ID, "id", "name", "add_int32"}, 0);
  func(
      {
          "id",
          LOCAL_ROW_ID,
          "name",
          "add_int32",
      },
      1);
  func({"id", "name", "add_int32", LOCAL_ROW_ID}, 3);
}

TEST_P(SegmentTest, AddColumn) {
  // create segment
  options_.max_buffer_size_ = 10 * 1024 * 1024;
  int doc_count = 1000;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  auto s = segment->add_column(
      std::make_shared<FieldSchema>("add_int32", DataType::INT32, false),
      "int32 + 1", AddColumnOptions());
  EXPECT_FALSE(s.ok());

  segment->dump();
  auto writing_segment_meta = segment->meta();

  // convert writing segment meta to persisted segment meta
  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();
  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // open persist segment
  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  s = segment->add_column(
      std::make_shared<FieldSchema>("add_int32", DataType::INT32, false), "",
      AddColumnOptions());
  EXPECT_FALSE(s.ok());

  s = segment->add_column(std::make_shared<FieldSchema>(
                              "add_undefined", DataType::UNDEFINED, false),
                          "", AddColumnOptions());
  EXPECT_FALSE(s.ok());

  // before add column
  auto meta = segment->meta();
  auto &persist_blocks = meta->persisted_blocks();
  int old_scalar_blocks_cnt = 0;
  for (auto &block : persist_blocks) {
    if (block.type() == BlockType::SCALAR) {
      old_scalar_blocks_cnt++;
    }
  }

  int add_column_cnt = 0;
  auto func = [&](const std::shared_ptr<FieldSchema> &field_schema,
                  const std::string &expression) {
    auto &column_name = field_schema->name();
    AddColumnOptions add_options;
    status = segment->add_column(field_schema, expression, add_options);
    EXPECT_TRUE(status.ok());

    // after add column
    int new_scalar_blocks_cnt = 0;
    for (auto &block : persist_blocks) {
      if (block.type() == BlockType::SCALAR) {
        new_scalar_blocks_cnt++;
      }
    }
    EXPECT_EQ(
        new_scalar_blocks_cnt,
        old_scalar_blocks_cnt + old_scalar_blocks_cnt * (++add_column_cnt));
    auto combined_reader = segment->scan({"id", "name", "age", column_name});
    ASSERT_TRUE(combined_reader != nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    uint32_t total_doc = 0;
    while (true) {
      auto status = combined_reader->ReadNext(&batch);
      if (status.ok() == false) break;
      if (batch == nullptr) break;

      EXPECT_EQ(batch->num_columns(), 4);

      total_doc += batch->num_rows();
    }
    EXPECT_EQ(total_doc, doc_count);

    auto new_schema = *schema_;
    new_schema.add_field(field_schema);

    auto check_doc = [&](int doc_count) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = test::TestHelper::CreateDoc(i, new_schema);
        auto doc = segment->fetch(i);
        ASSERT_EQ(doc->pk(), expect_doc.pk());

        // column in same persist block
        {
          ExecBatchPtr exec_batch =
              segment->fetch({"id", "name", "age"}, i).ValueOrDie();
          ASSERT_TRUE(exec_batch != nullptr);
          EXPECT_EQ(exec_batch->length, 1);
          EXPECT_EQ(exec_batch->values.size(), 3);

          auto id_scalar = exec_batch->values[0].scalar();
          ASSERT_TRUE(id_scalar != nullptr);
          auto id_value =
              std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
          ASSERT_TRUE(id_value != nullptr);
          EXPECT_EQ(id_value->value, i);
        }

        {
          ExecBatchPtr exec_batch =
              segment->fetch({column_name}, i).ValueOrDie();
          ASSERT_TRUE(exec_batch != nullptr);
          EXPECT_EQ(exec_batch->length, 1);
          EXPECT_EQ(exec_batch->values.size(), 1);

          auto id_scalar = exec_batch->values[0].scalar();
          ASSERT_TRUE(id_scalar != nullptr);
        }

        // column in different persist block
        {
          ExecBatchPtr exec_batch =
              segment->fetch({"id", "name", "age", column_name}, i)
                  .ValueOrDie();
          ASSERT_TRUE(exec_batch != nullptr);
          EXPECT_EQ(exec_batch->length, 1);
          EXPECT_EQ(exec_batch->values.size(), 4);

          auto id_scalar = exec_batch->values[0].scalar();
          ASSERT_TRUE(id_scalar != nullptr);
          auto id_value =
              std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
          ASSERT_TRUE(id_value != nullptr);
          EXPECT_EQ(id_value->value, i);
        }
      }
    };
    check_doc(doc_count);
  };

  auto index_param = std::make_shared<InvertIndexParams>();
  std::vector<std::pair<std::string, std::shared_ptr<FieldSchema>>>
      test_column_schemas = {
          {"add_int32", std::make_shared<FieldSchema>("", DataType::INT32,
                                                      false, index_param)},
          {"add_int64", std::make_shared<FieldSchema>("", DataType::INT64,
                                                      false, index_param)},
          {"add_uint32", std::make_shared<FieldSchema>("", DataType::UINT32,
                                                       false, index_param)},
          {"add_uint64", std::make_shared<FieldSchema>("", DataType::UINT64,
                                                       false, index_param)},
          {"add_float", std::make_shared<FieldSchema>("", DataType::FLOAT,
                                                      false, index_param)},
          {"add_double", std::make_shared<FieldSchema>("", DataType::DOUBLE,
                                                       false, index_param)},
          {"add_int32_nullable", std::make_shared<FieldSchema>(
                                     "", DataType::INT32, true, index_param)},
          {"add_int64_nullable", std::make_shared<FieldSchema>(
                                     "", DataType::INT64, true, index_param)},
          {"add_uint32_nullable", std::make_shared<FieldSchema>(
                                      "", DataType::UINT32, true, index_param)},
          {"add_uint64_nullable", std::make_shared<FieldSchema>(
                                      "", DataType::UINT64, true, index_param)},
          {"add_float_nullable", std::make_shared<FieldSchema>(
                                     "", DataType::FLOAT, true, index_param)},
          {"add_double_nullable", std::make_shared<FieldSchema>(
                                      "", DataType::DOUBLE, true, index_param)},
      };

  std::unordered_map<std::string, std::vector<std::string>> test_expressions = {
      {"add_int32", {"int32 + 1", "-int32", "+int32", "1", "-1"}},
      {"add_int64", {"int64 + 1", "-int64", "+int64", "1", "-1"}},
      {"add_uint32", {"uint32 + 1", "-uint32", "+int32", "1", "0"}},
      {"add_uint64", {"uint64 + 1", "-uint64", "+uint64", "1", "0"}},
      {"add_float", {"float + 1.0", "-float", "+float", "0.1", "-0.1"}},
      {"add_double", {"double + 1.0", "-double", "+double", "0.1", "-0.1"}},
      {"add_int32_nullable", {""}},
      {"add_int64_nullable", {""}},
      {"add_uint32_nullable", {""}},
      {"add_uint64_nullable", {""}},
      {"add_float_nullable", {""}},
      {"add_double_nullable", {""}},
  };

  for (auto &[column_name, field_schema] : test_column_schemas) {
    auto expressions = test_expressions[column_name];
    for (auto &expression : expressions) {
      std::string generated_col_name =
          column_name + "_" +
          std::to_string(
              ailego::Crc32c::Hash(expression.data(), expression.size()));
      auto new_field_schema = std::make_shared<FieldSchema>(
          field_schema->name(), field_schema->data_type(),
          field_schema->nullable(), field_schema->index_params());
      new_field_schema->set_name(generated_col_name);
      func(new_field_schema, expression);
    }
  }
}

TEST_P(SegmentTest, AddNullableColumnWithoutExpressionMultiBlock) {
  // Use small buffer to force multiple scalar blocks within a single segment
  options_.max_buffer_size_ = 1 * 1024;
  int doc_count = 100;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // Verify we have multiple scalar blocks
  int scalar_block_count = 0;
  for (auto &block : persist_metas[0]->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      scalar_block_count++;
    }
  }
  ASSERT_GT(scalar_block_count, 1);

  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  // Add nullable columns without expression — this used to crash on
  // multi-block segments
  std::vector<std::pair<std::string, DataType>> nullable_types = {
      {"add_int32_null", DataType::INT32},
      {"add_uint32_null", DataType::UINT32},
      {"add_int64_null", DataType::INT64},
  };
  for (auto &[nullable_col_name, data_type] : nullable_types) {
    auto field_schema =
        std::make_shared<FieldSchema>(nullable_col_name, data_type, true);
    s = segment->add_column(field_schema, "", AddColumnOptions());
    ASSERT_TRUE(s.ok()) << "Failed to add nullable column " << nullable_col_name
                        << ": " << s.message();

    auto combined_reader =
        segment->scan({"id", "name", "age", nullable_col_name});
    ASSERT_TRUE(combined_reader != nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    uint32_t total_doc = 0;
    while (true) {
      auto st = combined_reader->ReadNext(&batch);
      if (!st.ok()) break;
      if (batch == nullptr) break;
      EXPECT_EQ(batch->num_columns(), 4);
      total_doc += batch->num_rows();
    }
    EXPECT_EQ(total_doc, doc_count);
  }
}

TEST_P(SegmentTest, AddColumnWithExpressionMultiBlock) {
  // Use small buffer to force multiple scalar blocks within a single segment
  options_.max_buffer_size_ = 1 * 1024;
  int doc_count = 100;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // Verify we have multiple scalar blocks
  int scalar_block_count = 0;
  for (auto &block : persist_metas[0]->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      scalar_block_count++;
    }
  }
  ASSERT_GT(scalar_block_count, 1);

  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  // Add column with expression on multi-block segment
  auto field_schema =
      std::make_shared<FieldSchema>("add_expr_col", DataType::INT32, false);
  s = segment->add_column(field_schema, "id + 1", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "Failed to add column with expression: "
                      << s.message();

  auto combined_reader = segment->scan({"id", "name", "age", "add_expr_col"});
  ASSERT_TRUE(combined_reader != nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 4);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);

  // Add nullable column without expression on the same multi-block segment
  auto nullable_field =
      std::make_shared<FieldSchema>("add_null_col", DataType::INT64, true);
  s = segment->add_column(nullable_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok())
      << "Failed to add nullable column after expression column: "
      << s.message();

  combined_reader = segment->scan({"id", "add_expr_col", "add_null_col"});
  ASSERT_TRUE(combined_reader != nullptr);
  total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 3);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);
}

TEST_P(SegmentTest, AlterColumnMultiBlock) {
  options_.max_buffer_size_ = 1 * 1024;
  int doc_count = 100;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());
  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  int scalar_block_count = 0;
  for (auto &block : persist_metas[0]->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      scalar_block_count++;
    }
  }
  ASSERT_GT(scalar_block_count, 1);

  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  ASSERT_NE(segment->fetch(0, std::nullopt, false), nullptr);
  // Alter column type: int32 -> int64 on multi-block segment
  auto new_field = std::make_shared<FieldSchema>("id", DataType::INT64, false);
  s = segment->alter_column("id", new_field, AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "alter_column failed: " << s.message();
  auto after_change = segment->fetch(0, std::nullopt, false);
  ASSERT_NE(after_change, nullptr);
  EXPECT_TRUE(after_change->get<int64_t>("id").has_value());
  EXPECT_FALSE(after_change->get<int32_t>("id").has_value());


  auto combined_reader = segment->scan({"id", "name", "age"});
  ASSERT_TRUE(combined_reader != nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 3);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);
}

TEST_P(SegmentTest, DropColumnMultiBlock) {
  options_.max_buffer_size_ = 1 * 1024;
  int doc_count = 100;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());
  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  int scalar_block_count = 0;
  for (auto &block : persist_metas[0]->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      scalar_block_count++;
    }
  }
  ASSERT_GT(scalar_block_count, 1);

  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  ASSERT_NE(segment->fetch(0, std::nullopt, false), nullptr);
  // Drop column on multi-block segment
  s = segment->drop_column("id");
  ASSERT_TRUE(s.ok()) << "drop_column failed: " << s.message();
  auto after_change = segment->fetch(0, std::nullopt, false);
  ASSERT_NE(after_change, nullptr);
  EXPECT_FALSE(after_change->has("id"));
  EXPECT_TRUE(after_change->has("name"));


  auto combined_reader = segment->scan({"id"});
  ASSERT_TRUE(combined_reader == nullptr);

  // Remaining columns should still be scannable
  combined_reader = segment->scan({"name", "age"});
  ASSERT_TRUE(combined_reader != nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 2);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);
}

TEST_P(SegmentTest, AddNullableThenAlterDropMultiBlock) {
  options_.max_buffer_size_ = 1 * 1024;
  int doc_count = 100;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  segment->dump();
  auto writing_segment_meta = segment->meta();

  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  auto s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());
  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  // 1) Add nullable column without expression
  auto nullable_field =
      std::make_shared<FieldSchema>("nullable_col", DataType::INT32, true);
  s = segment->add_column(nullable_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "add nullable column failed: " << s.message();

  // 2) Alter the nullable column type: INT32 -> INT64
  auto altered_field =
      std::make_shared<FieldSchema>("nullable_col", DataType::INT64, true);
  s = segment->alter_column("nullable_col", altered_field,
                            AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "alter nullable column failed: " << s.message();

  auto combined_reader = segment->scan({"id", "nullable_col"});
  ASSERT_TRUE(combined_reader != nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  uint32_t total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 2);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);

  // 3) Drop the altered nullable column
  s = segment->drop_column("nullable_col");
  ASSERT_TRUE(s.ok()) << "drop nullable column failed: " << s.message();

  combined_reader = segment->scan({"nullable_col"});
  ASSERT_TRUE(combined_reader == nullptr);

  // 4) Add it back again to verify structure is still consistent
  auto re_add_field =
      std::make_shared<FieldSchema>("nullable_col_v2", DataType::FLOAT, true);
  s = segment->add_column(re_add_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "re-add nullable column failed: " << s.message();

  combined_reader = segment->scan({"id", "name", "nullable_col_v2"});
  ASSERT_TRUE(combined_reader != nullptr);
  total_doc = 0;
  while (true) {
    auto st = combined_reader->ReadNext(&batch);
    if (!st.ok()) break;
    if (batch == nullptr) break;
    EXPECT_EQ(batch->num_columns(), 3);
    total_doc += batch->num_rows();
  }
  EXPECT_EQ(total_doc, doc_count);
}

TEST_P(SegmentTest, AlterColumn) {
  // create segment
  int doc_count = 1000;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  auto s = segment->alter_column(
      "alter_int32",
      std::make_shared<FieldSchema>("alter_int32", DataType::INT32, false),
      AlterColumnOptions());
  EXPECT_FALSE(s.ok());

  segment->dump();
  auto writing_segment_meta = segment->meta();

  // convert writing segment meta to persisted segment meta
  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();

  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // open persist segment
  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  s = segment->alter_column(
      "alter_int32",
      std::make_shared<FieldSchema>("alter_int32", DataType::INT32, false),
      AlterColumnOptions());
  EXPECT_FALSE(s.ok());  // not found

  s = segment->alter_column(
      "int32",
      std::make_shared<FieldSchema>("int32", DataType::UNDEFINED, false),
      AlterColumnOptions());
  EXPECT_FALSE(s.ok());  // undefined type

  auto func = [&](const std::string &column_name,
                  const std::shared_ptr<FieldSchema> &field_schema) {
    AlterColumnOptions alter_options;
    status = segment->alter_column(column_name, field_schema, alter_options);
    EXPECT_TRUE(status.ok());

    auto combined_reader = segment->scan({"id", "name", "age", column_name});
    ASSERT_TRUE(combined_reader != nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    uint32_t total_doc = 0;
    while (true) {
      auto status = combined_reader->ReadNext(&batch);
      if (status.ok() == false) break;
      if (batch == nullptr) break;

      EXPECT_EQ(batch->num_columns(), 4);

      total_doc += batch->num_rows();
    }
    EXPECT_EQ(total_doc, doc_count);
  };

  std::vector<std::string> test_alter_columns = {"int32",  "int64", "uint32",
                                                 "uint64", "float", "double"};

  for (auto &column_name : test_alter_columns) {
    // std::string column_name = "int32";
    for (auto &dest_column : test_alter_columns) {
      if (column_name == dest_column) continue;
      auto field_schema = schema_->get_field(dest_column);
      auto new_field_schema = std::make_shared<FieldSchema>(*field_schema);
      new_field_schema->set_name(column_name);
      func(column_name, new_field_schema);
    }
  }
}

TEST_P(SegmentTest, DropColumn) {
  // create segment
  int doc_count = 1000;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, doc_count);
  ASSERT_TRUE(segment != nullptr);

  auto s = segment->drop_column("int32");
  EXPECT_FALSE(s.ok());

  segment->dump();
  auto writing_segment_meta = segment->meta();

  // convert writing segment meta to persisted segment meta
  Version version = version_manager_->get_current_version();
  writing_segment_meta->remove_writing_forward_block();
  s = version.add_persisted_segment_meta(writing_segment_meta);
  ASSERT_TRUE(s.ok());

  s = version_manager_->apply(version);
  ASSERT_TRUE(s.ok());
  s = version_manager_->flush();
  ASSERT_TRUE(s.ok());

  segment.reset();
  version_manager_.reset();
  id_map_->flush();
  id_map_.reset();

  std::string delete_store_path =
      FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE, 0);
  delete_store_->flush(delete_store_path);
  delete_store_.reset();

  auto recover_version_manager = VersionManager::Recovery(col_path_);
  auto recover_version_mgr = recover_version_manager.value();
  ASSERT_TRUE(recover_version_mgr != nullptr);

  Version v = recover_version_mgr->get_current_version();
  const auto &persist_metas = v.persisted_segment_metas();
  // idmap
  std::string idmap_path = FileHelper::MakeFilePath(col_path_, FileID::ID_FILE,
                                                    v.id_map_path_suffix());
  IDMap::Ptr recover_id_map = std::make_shared<IDMap>(col_name_);
  auto status = recover_id_map->open(idmap_path, false, false);
  ASSERT_TRUE(status.ok());

  delete_store_path = FileHelper::MakeFilePath(col_path_, FileID::DELETE_FILE,
                                               v.delete_snapshot_path_suffix());
  auto recover_delete_store =
      DeleteStore::CreateAndLoad(col_name_, delete_store_path);
  ASSERT_TRUE(recover_delete_store != nullptr);

  // open persist segment
  options_.read_only_ = true;
  auto result =
      Segment::Open(col_path_, *schema_, *persist_metas[0], recover_id_map,
                    recover_delete_store, recover_version_mgr, options_);
  ASSERT_TRUE(result.has_value());
  segment = std::move(result).value();
  ASSERT_TRUE(segment != nullptr);

  auto meta = segment->meta();
  auto &persist_blocks = meta->persisted_blocks();

  auto func = [&](const std::string &column_name) {
    status = segment->drop_column(column_name);
    EXPECT_TRUE(status.ok());

    // after drop column
    bool col_exit = false;
    for (auto &block : persist_blocks) {
      if (block.type() == BlockType::SCALAR) {
        if (block.contain_column(column_name)) {
          col_exit = true;
          break;
        }
      }
    }

    EXPECT_EQ(col_exit, false);

    auto combined_reader = segment->scan({column_name});
    ASSERT_TRUE(combined_reader == nullptr);
  };

  std::vector<std::string> test_drop_columns = {"int32",  "int64", "uint32",
                                                "uint64", "float", "double"};

  for (auto &column_name : test_drop_columns) {
    func(column_name);
  }
}


INSTANTIATE_TEST_SUITE_P(MMapTest, SegmentTest, testing::Values(true, false));

TEST_P(SegmentTest, FetchBatchPreservesMissingAndDuplicateGlobalIDs) {
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 8);
  ASSERT_NE(segment, nullptr);
  const std::vector<uint64_t> ids{6, 1, UINT64_MAX, 6, 0};
  auto check = [&]() {
    auto docs = segment->fetch_batch(
        ids, std::vector<std::string>{"id", "name", "binary", "array_binary"},
        false);
    ASSERT_EQ(docs.size(), ids.size());
    EXPECT_EQ(docs[2], nullptr);
    for (size_t i : {0u, 1u, 3u, 4u}) {
      auto expected = segment->fetch(
          ids[i],
          std::vector<std::string>{"id", "name", "binary", "array_binary"},
          false);
      ASSERT_NE(docs[i], nullptr);
      ASSERT_NE(expected, nullptr);
      EXPECT_EQ(docs[i]->pk(), expected->pk());
      EXPECT_EQ(docs[i]->doc_id(), expected->doc_id());
      EXPECT_EQ(docs[i]->get<int32_t>("id"), expected->get<int32_t>("id"));
      EXPECT_EQ(docs[i]->get<std::string>("name"),
                expected->get<std::string>("name"));
      EXPECT_EQ(docs[i]->get<std::string>("binary"),
                expected->get<std::string>("binary"));
      EXPECT_EQ(docs[i]->get<std::vector<std::string>>("array_binary"),
                expected->get<std::vector<std::string>>("array_binary"));
    }
  };
  check();
  ASSERT_TRUE(segment->dump().ok());
  check();
}

TEST_P(SegmentTest, FetchSharedBlockAndCrossBlockRowsPreserveOrder) {
  options_.max_buffer_size_ = 64 * 1024 * 1024;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 8);
  ASSERT_NE(segment, nullptr);
  auto check = [&](const std::vector<int> &rows) {
    auto table = segment->fetch({"name", GLOBAL_DOC_ID, "id", USER_ID}, rows)
                     .ValueOrDie();
    ASSERT_NE(table, nullptr);
    ASSERT_TRUE(table->ValidateFull().ok());
    ASSERT_EQ(table->num_rows(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      auto expected = test::TestHelper::CreateDoc(rows[i], *schema_);
      auto name = table->column(0)->GetScalar(i);
      auto global_id = table->column(1)->GetScalar(i);
      auto id = table->column(2)->GetScalar(i);
      auto pk = table->column(3)->GetScalar(i);
      ASSERT_TRUE(name.ok() && global_id.ok() && id.ok() && pk.ok());
      EXPECT_TRUE((*name)->Equals(
          arrow::StringScalar(expected.get<std::string>("name").value())));
      EXPECT_TRUE((*global_id)->Equals(arrow::UInt64Scalar(rows[i])));
      EXPECT_TRUE((*id)->Equals(
          arrow::Int32Scalar(expected.get<int32_t>("id").value())));
      EXPECT_TRUE((*pk)->Equals(arrow::StringScalar(expected.pk())));
    }
  };
  check({7, 1, 7, 0});
  ASSERT_TRUE(segment->flush().ok());
  check({7, 1, 7, 0});
  ASSERT_TRUE(
      test::TestHelper::SegmentInsertDoc(segment, *schema_, 8, 16).ok());
  check({12, 8, 15, 12});
  check({15, 0, 8, 3});
  ASSERT_TRUE(segment->dump().ok());
  check({12, 8, 15, 12});
  check({15, 0, 8, 3});
}

TEST_P(SegmentTest, SharedLayoutCrossBlockOwnsReorderedArraysAndLocalIDs) {
  options_.max_buffer_size_ = 64 * 1024 * 1024;
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, *schema_, 0, 0, id_map_, delete_store_, version_manager_,
      options_, 0, 8);
  ASSERT_NE(segment, nullptr);
  ASSERT_TRUE(segment->flush().ok());
  ASSERT_TRUE(
      test::TestHelper::SegmentInsertDoc(segment, *schema_, 8, 16).ok());
  const std::vector<int> rows{15, 0, 8, 3, 15, 0, 7, 9};
  const std::vector<std::string> columns{"array_binary", LOCAL_ROW_ID, "name",
                                         "id"};
  auto check = [&]() {
    auto result = segment->fetch(columns, rows).ValueOrDie();
    EXPECT_NE(result, nullptr);
    if (!result) return result;
    EXPECT_TRUE(result->ValidateFull().ok());
    for (size_t row = 0; row < rows.size(); ++row) {
      auto point =
          segment->fetch(columns, std::vector<int>{rows[row]}).ValueOrDie();
      EXPECT_NE(point, nullptr);
      if (!point) continue;
      for (size_t col = 0; col < columns.size(); ++col) {
        EXPECT_TRUE(result->column(col)->GetScalar(row).ValueOrDie()->Equals(
            *point->column(col)->GetScalar(0).ValueOrDie()));
      }
    }
    return result;
  };
  check();  // Mixed persisted and mutable blocks.
  ASSERT_TRUE(segment->dump().ok());
  auto retained = check();
  ASSERT_NE(retained, nullptr);
  segment.reset();
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  ASSERT_TRUE(retained->ValidateFull().ok());
  for (size_t row = 0; row < rows.size(); ++row) {
    EXPECT_TRUE(retained->column(1)->GetScalar(row).ValueOrDie()->Equals(
        arrow::UInt64Scalar(rows[row])));
  }
}

TEST_P(SegmentTest, BufferedDirectDocFetchPreservesConcurrentReads) {
  CollectionSchema schema(col_name_);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "number", DataType::INT64, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "items", DataType::ARRAY_INT32, false))
                  .ok());
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 100, id_map_, delete_store_, version_manager_,
      options_, 100, 4);
  ASSERT_NE(segment, nullptr);
  ASSERT_TRUE(segment->flush().ok());
  ASSERT_TRUE(
      test::TestHelper::SegmentInsertDoc(segment, schema, 104, 108).ok());
  std::atomic<bool> correct{true};
  auto check = [&]() {
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
      readers.emplace_back([&, t]() {
        for (int n = 0; n < 32; ++n) {
          const int id = 100 + (n + t) % 8;
          auto expected = test::TestHelper::CreateDoc(id, schema);
          auto doc = segment->fetch(id, std::nullopt, false);
          if (!doc || doc->pk_ref() != expected.pk_ref() ||
              doc->doc_id() != static_cast<uint64_t>(id) ||
              doc->get<std::string>("text") !=
                  expected.get<std::string>("text") ||
              doc->get<int64_t>("number") != expected.get<int64_t>("number") ||
              doc->get<std::vector<int32_t>>("items") !=
                  expected.get<std::vector<int32_t>>("items"))
            correct.store(false);
        }
      });
    for (auto &reader : readers) reader.join();
    EXPECT_TRUE(correct.load());
  };
  check();
  ASSERT_TRUE(segment->dump().ok());
  size_t scalar_blocks = 0;
  for (const auto &block : segment->meta()->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) ++scalar_blocks;
  }
  ASSERT_GT(scalar_blocks, 1u);
  check();
  auto projected = segment->fetch(
      103, std::vector<std::string>{"text", "unknown", "text"}, false);
  ASSERT_NE(projected, nullptr);
  EXPECT_FALSE(projected->has("number"));
  EXPECT_EQ(projected->get<std::string>("text"),
            test::TestHelper::CreateDoc(103, schema).get<std::string>("text"));
}

TEST_P(SegmentTest, FetchWhileScanRetainsCacheSpace) {
  CollectionSchema schema(col_name_);
  for (const auto &name : {"a", "b"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, false))
                    .ok());
  }
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 100, id_map_, delete_store_, version_manager_,
      options_, 100, 0);
  ASSERT_NE(segment, nullptr);
  auto expected = [](int row) {
    return std::string(72 * 1024, 'a' + row % 26);
  };
  uint64_t doc_id = 0;
  for (int row = 0; row < 64; ++row) {
    Doc doc;
    doc.set_pk("key" + std::to_string(row));
    doc.set<std::string>("a", std::string(16 * 1024, 'x'));
    doc.set<std::string>("b", expected(row));
    ASSERT_TRUE(segment->insert(doc).ok());
    if (row == 7) doc_id = doc.doc_id();
  }
  ASSERT_TRUE(segment->dump().ok());

  // Either column fits in 5 MiB. Retaining the 1 MiB scan prevents
  // admission of the 4.5 MiB column while both reads are live.
  for (int i = 0; i < 4; ++i)
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t available = pool.available();
  ASSERT_GT(available, 5UL << 20);
  const size_t pressure = available - (5UL << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto reader = segment->scan({"a"});
  ASSERT_NE(reader, nullptr);
  auto batch = reader->Next();
  ASSERT_TRUE(batch.ok());
  ASSERT_NE(*batch, nullptr);
  reader.reset();
  if (!options_.enable_mmap_) {
    EXPECT_LT(pool.available(), 64UL * 72 * 1024);
  }

  auto doc = segment->fetch(doc_id, std::vector<std::string>{"b"}, false);
  ASSERT_NE(doc, nullptr);
  EXPECT_EQ(doc->get<std::string>("b"), expected(7));
  auto table = segment->fetch({"b"}, std::vector<int>{7, 8}).ValueOrDie();
  ASSERT_NE(table, nullptr);
  ASSERT_EQ(table->column(0)->null_count(), 0);
  for (int row = 0; row < 2; ++row)
    EXPECT_TRUE(table->column(0)->GetScalar(row).ValueOrDie()->Equals(
        arrow::StringScalar(expected(7 + row))));
  EXPECT_TRUE((*batch)->ValidateFull().ok());
}

TEST_P(SegmentTest, BufferedBatchFetchSplitsAtArrowOffsetLimit) {
  if (options_.enable_mmap_) GTEST_SKIP() << "Parquet batch retry only";
  CollectionSchema schema(col_name_);
  for (const auto &name : {"text", "wide"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, false))
                    .ok());
  }
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 100, id_map_, delete_store_, version_manager_,
      options_, 100, 0);
  ASSERT_NE(segment, nullptr);
  Doc doc;
  doc.set_pk("key");
  doc.set<std::string>("text", std::string(64 << 10, 'x'));
  doc.set<std::string>("wide", std::string(4 << 20, 'y'));
  ASSERT_TRUE(segment->insert(doc).ok());
  ASSERT_TRUE(segment->dump().ok());

  // Keep the second field too large even for a point read. This stops the
  // retry before materializing 2 GiB of duplicate documents.
  for (int i = 0; i < 4; ++i)
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto available = pool.available();
  ASSERT_GT(available, 2u << 20);
  const auto pressure = available - (2u << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto single = segment->fetch_doc_result(doc.doc_id(), std::nullopt, false);
  ASSERT_FALSE(single.has_value());
  ASSERT_EQ(single.error().code(), StatusCode::RESOURCE_EXHAUSTED);

  // The first field alone hits Arrow's 32-bit offset limit in ReserveData.
  // Segment accepts duplicate IDs, so only one physical row is needed.
  constexpr size_t kRows = 1u << 15;
  auto table = segment->fetch({"text"}, std::vector<int>(kRows, 0));
  ASSERT_TRUE(table.status().IsCapacityError()) << table.status().ToString();
  auto batch = segment->fetch_batch_result(
      std::vector<uint64_t>(kRows, doc.doc_id()), std::nullopt, false);
  ASSERT_FALSE(batch.has_value());
  EXPECT_EQ(batch.error().code(), single.error().code())
      << batch.error().message();
}

TEST_P(SegmentTest, BufferedBatchFetchPreservesBlockOrderAndOwnership) {
  CollectionSchema schema(col_name_);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, true))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "items", DataType::ARRAY_INT32, true))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "bytes", DataType::BINARY, false))
                  .ok());
  auto segment = test::TestHelper::CreateSegmentWithDoc(
      col_path_, schema, 0, 100, id_map_, delete_store_, version_manager_,
      options_, 100, 0);
  ASSERT_NE(segment, nullptr);
  for (int row = 0; row < 20; ++row) {
    Doc doc;
    doc.set_pk("row-" + std::to_string(row));
    doc.set<std::string>(
        "bytes", std::string("\0\xff", 2) + std::string(row * 19, 'a' + row));
    if (row % 3 != 0) {
      doc.set<std::string>("text", std::string(row * 37, 'a' + row));
      doc.set<std::vector<int32_t>>("items", {row, -row});
    }
    ASSERT_TRUE(segment->insert(doc).ok());
    if (row == 7 || row == 15) {
      auto status = segment->flush();
      ASSERT_TRUE(status.ok()) << status.message();
    }
  }
  const std::vector<std::string> columns{"items", LOCAL_ROW_ID,  USER_ID,
                                         "bytes", GLOBAL_DOC_ID, "text"};
  TablePtr retained;
  for (const std::vector<int> &rows :
       {std::vector<int>{0, 2, 7, 8, 9, 14, 15, 16, 19},
        std::vector<int>{19, 0, 8, 0, 15, 16, 7, 19, 3},
        std::vector<int>{0, 2, 7, 7, 8, 9, 14, 15},
        std::vector<int>{15, 0, 8, 0, 7, 9, 14, 8},
        std::vector<int>{7, 2, 0, 7}}) {
    auto result = segment->fetch(columns, rows).ValueOrDie();
    ASSERT_NE(result, nullptr);
    ASSERT_TRUE(result->ValidateFull().ok());
    ASSERT_EQ(result->num_rows(), rows.size());
    for (size_t row = 0; row < rows.size(); ++row) {
      auto expected = segment->fetch(columns, rows[row]).ValueOrDie();
      ASSERT_NE(expected, nullptr);
      for (size_t col = 0; col < columns.size(); ++col) {
        auto actual = result->column(col)->GetScalar(row);
        ASSERT_TRUE(actual.ok());
        ASSERT_TRUE(expected->values[col].is_scalar());
        EXPECT_TRUE((*actual)->Equals(*expected->values[col].scalar()));
      }
    }
    retained = std::move(result);
  }
  segment.reset();
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  ASSERT_TRUE(retained->ValidateFull().ok());
  const std::vector<int> rows{7, 2, 0, 7};
  for (size_t row = 0; row < rows.size(); ++row) {
    auto actual = retained->GetColumnByName("bytes")->GetScalar(row);
    ASSERT_TRUE(actual.ok());
    EXPECT_TRUE((*actual)->Equals(
        arrow::BinaryScalar(std::string("\0\xff", 2) +
                            std::string(rows[row] * 19, 'a' + rows[row]))));
  }
}
