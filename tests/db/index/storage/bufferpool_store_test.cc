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
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <thread>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/io/memory.h>
#include <arrow/result.h>
#include <arrow/table.h>
#include <arrow/util/byte_size.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/doc.h>
#include "db/index/segment/column_merging_reader.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/lazy_record_batch_reader.h"
#include "db/index/storage/parquet_buffer_pool.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "db/index/storage/selected_rows_plan.h"
#include "utils/utils.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

using namespace zvec;

namespace zvec::ailego {
struct ExternalCacheTestPeer {
  static size_t active_loads() {
    auto &pool = ParquetBufferPool::get_instance();
    std::lock_guard lock(pool.load_mutex_);
    return pool.active_loads_;
  }

  static size_t lease_count(const ParquetFileContext &context) {
    auto &registry = *context.scan_leases_;
    std::lock_guard lock(registry.mutex);
    return registry.leases.size();
  }

  static size_t joined_readers(const ParquetBufferID &key) {
    auto &cache = ParquetBufferPool::get_instance().cache_for(key);
    std::shared_lock lock(cache.mutex_);
    auto iter = cache.table_.find(key);
    if (iter == cache.table_.end() || !iter->second.loading) return 0;
    return iter->second.load_state->waiters;
  }
};
}  // namespace zvec::ailego

class BufferPoolStoreTest : public testing::Test {
 protected:
  void SetUp() override {
    auto s = test::TestHelper::WriteTestFile(parquet_path, FileFormat::PARQUET);
    if (!s.ok()) {
      std::cout << "err: " << s.message() << std::endl;
      exit(1);
    }
    ::zvec::ailego::PoolPayloadBudget::get_instance().init(10 * 1024 * 1024);
  }

  void TearDown() override {
    if (std::filesystem::exists(parquet_path)) {
      std::filesystem::remove(parquet_path);
    }
  }
  std::string parquet_path = "test.parquet";
};

TEST_F(BufferPoolStoreTest, ParquetFetch) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({"id", "name", "score"}, {0, 1, 2});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 3);
}


TEST_F(BufferPoolStoreTest, ParquetFetchWithSelectColumns) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({"id", "name"}, {0, 1, 2});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 3);
  EXPECT_EQ(table->num_columns(), 2);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWithUID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto table = store->fetch({USER_ID, "id", "name"}, {0, 1, 2});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 3);
  EXPECT_EQ(table->num_columns(), 3);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWithGlobalDocID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto table = store->fetch({GLOBAL_DOC_ID, "id", "name"}, {0, 1, 2});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 3);
  EXPECT_EQ(table->num_columns(), 3);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWitEmptyColumns) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({}, std::vector<int>{});
  EXPECT_EQ(table, nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWitEmptyIndices) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({"id", "name"}, std::vector<int>{});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 0);
  EXPECT_EQ(table->num_columns(), 2);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWithMoreIndices) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({"id"}, {0, 1, 2, 3, 6, 2, 1, 7});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 8);
  EXPECT_EQ(table->num_columns(), 1);
}

TEST_F(BufferPoolStoreTest, ParquetFetchWithInvalidIndices) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table = store->fetch({"id"}, {0, 1, 30});
  ASSERT_TRUE(table == nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchCheckOrderWithLocalRowIDMiddle) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table =
      store->fetch({"id", "name", LOCAL_ROW_ID, "score"}, {0, 3, 6, 1, 0});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 5);
  EXPECT_EQ(table->num_columns(), 4);
  auto field = table->schema()->field(2);
  EXPECT_EQ(field->name(), LOCAL_ROW_ID);

  // Get data from the _zvec_row_id_ column for each row
  auto id_column = table->column(2);
  auto id_array =
      std::dynamic_pointer_cast<arrow::UInt64Array>(id_column->chunk(0));

  std::vector<int32_t> expected_ids = {0, 3, 6, 1, 0};
  std::vector<int32_t> actual_ids;

  for (int i = 0; i < id_array->length(); ++i) {
    actual_ids.push_back(id_array->Value(i));
  }

  EXPECT_EQ(actual_ids, expected_ids)
      << "ID column values don't match expected order";
}


TEST_F(BufferPoolStoreTest, ParquetFetchCheckOrderWithLocalRowIDEnd) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  TablePtr table =
      store->fetch({"id", "name", "score", LOCAL_ROW_ID}, {0, 3, 6, 1, 0});
  ASSERT_TRUE(table != nullptr);
  EXPECT_EQ(table->num_rows(), 5);
  EXPECT_EQ(table->num_columns(), 4);
  auto field = table->schema()->field(3);
  EXPECT_EQ(field->name(), LOCAL_ROW_ID);

  // Get data from the _zvec_row_id_ column for each row
  auto id_column = table->column(3);
  auto id_array =
      std::dynamic_pointer_cast<arrow::UInt64Array>(id_column->chunk(0));

  std::vector<int32_t> expected_ids = {0, 3, 6, 1, 0};
  std::vector<int32_t> actual_ids;

  for (int i = 0; i < id_array->length(); ++i) {
    actual_ids.push_back(id_array->Value(i));
  }

  EXPECT_EQ(actual_ids, expected_ids)
      << "ID column values don't match expected order";
}


TEST_F(BufferPoolStoreTest, ParquetScan) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto reader = store->scan({"id", "name", "score"});
  int batch_count = 0;
  int total_rows = 0;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader->ReadNext(&batch);
    ASSERT_TRUE(status.ok());
    if (batch == nullptr) {
      break;
    }
    EXPECT_GT(batch->num_rows(), 0);
    EXPECT_EQ(batch->num_columns(), 3);
    batch_count++;
    total_rows += batch->num_rows();
  }
  EXPECT_GT(batch_count, 0);
  EXPECT_EQ(total_rows, 10);
}

TEST_F(BufferPoolStoreTest, ParquetScanWithSelectColumns) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto reader = store->scan({"id", "name"});
  int batch_count = 0;
  int total_rows = 0;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader->ReadNext(&batch);
    ASSERT_TRUE(status.ok());
    if (batch == nullptr) {
      break;
    }
    EXPECT_GT(batch->num_rows(), 0);
    EXPECT_EQ(batch->num_columns(), 2);
    batch_count++;
    total_rows += batch->num_rows();
  }
  EXPECT_GT(batch_count, 0);
  EXPECT_EQ(total_rows, 10);
}

TEST_F(BufferPoolStoreTest, ParquetScanWithInvalidColumn) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto reader = store->scan({"id", "unknown_column"});
  ASSERT_TRUE(reader == nullptr);
}


TEST_F(BufferPoolStoreTest, ParquetScanWithUserID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto reader = store->scan({USER_ID, "id", "name", "score"});
  int batch_count = 0;
  int total_rows = 0;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader->ReadNext(&batch);
    ASSERT_TRUE(status.ok());
    if (batch == nullptr) {
      break;
    }
    EXPECT_GT(batch->num_rows(), 0);
    EXPECT_EQ(batch->num_columns(), 4);
    batch_count++;
    total_rows += batch->num_rows();
  }
  EXPECT_GT(batch_count, 0);
  EXPECT_EQ(total_rows, 10);
}

TEST_F(BufferPoolStoreTest, ParquetScanWithGlobalDocID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());
  auto reader = store->scan({GLOBAL_DOC_ID, "id", "name", "score"});
  int batch_count = 0;
  int total_rows = 0;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader->ReadNext(&batch);
    ASSERT_TRUE(status.ok());
    if (batch == nullptr) {
      break;
    }
    EXPECT_GT(batch->num_rows(), 0);
    EXPECT_EQ(batch->num_columns(), 4);
    batch_count++;
    total_rows += batch->num_rows();
  }
  EXPECT_GT(batch_count, 0);
  EXPECT_EQ(total_rows, 10);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRow) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "name", "score"}, 0);
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(id_scalar != nullptr);
  auto id_value = std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
  ASSERT_TRUE(id_value != nullptr);
  EXPECT_EQ(id_value->value, 1);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSpecificRow) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "name", "score"}, 3);
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(id_scalar != nullptr);
  auto id_value = std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
  ASSERT_TRUE(id_value != nullptr);
  EXPECT_EQ(id_value->value, 4);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithUserID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({USER_ID, "id", "name"}, 1);
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto user_id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(user_id_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::StringScalar>(user_id_scalar) !=
              nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithGlobalDocID) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({GLOBAL_DOC_ID, "id", "name"}, 4);
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 3);

  auto global_doc_id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(global_doc_id_scalar != nullptr);
  EXPECT_TRUE(std::dynamic_pointer_cast<arrow::UInt64Scalar>(
                  global_doc_id_scalar) != nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithNegativeIndex) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "name"}, -1);
  EXPECT_EQ(batch, nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithOutOfRangeIndex) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "name"}, 15);
  EXPECT_EQ(batch, nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithInvalidColumn) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "invalid_column"}, 0);
  EXPECT_EQ(batch, nullptr);
}

TEST_F(BufferPoolStoreTest, ParquetFetchSingleRowWithEmptyColumns) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({}, 0);
  EXPECT_EQ(batch, nullptr);
}

TEST_F(BufferPoolStoreTest, AllDataTypeFetchSingleRow) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  EXPECT_TRUE(store->open().ok());

  ExecBatchPtr batch = store->fetch({"id", "list_int32"}, 2);
  ASSERT_TRUE(batch != nullptr);
  EXPECT_EQ(batch->length, 1);
  EXPECT_EQ(batch->values.size(), 2);

  auto id_scalar = batch->values[0].scalar();
  ASSERT_TRUE(id_scalar != nullptr);
  auto id_value = std::dynamic_pointer_cast<arrow::Int32Scalar>(id_scalar);
  ASSERT_TRUE(id_value != nullptr);
  EXPECT_EQ(id_value->value, 3);

  auto list_scalar = batch->values[1].scalar();
  ASSERT_TRUE(list_scalar != nullptr);
  auto list_value = std::dynamic_pointer_cast<arrow::ListScalar>(list_scalar);
  ASSERT_TRUE(list_value != nullptr);
  EXPECT_EQ(list_value->value->length(), 128);

  auto list_array =
      std::dynamic_pointer_cast<arrow::Int32Array>(list_value->value);
  ASSERT_TRUE(list_array != nullptr);
  for (int i = 0; i < 10 && i < list_array->length(); ++i) {
    EXPECT_EQ(list_array->Value(i), 2 * 10 + i);
  }
}

TEST_F(BufferPoolStoreTest, AllDataType) {
  auto mmap_store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(mmap_store->open().ok());

  std::vector<std::string> columns = {"id", "list_int32"};
  std::vector<int> indices = {0, 3, 6, 1, 0};

  TablePtr mmap_table = mmap_store->fetch(columns, indices);
  ASSERT_TRUE(mmap_table != nullptr);
  EXPECT_EQ(mmap_table->num_rows(), 5);
  EXPECT_EQ(mmap_table->num_columns(), 2);

  for (size_t j = 0; j < columns.size(); ++j) {
    auto column = mmap_table->column(j);
    for (int k = 0; k < column->num_chunks(); ++k) {
      auto array = column->chunk(k);
      if (array->type()->id() == arrow::Type::INT32) {
        auto int_array = std::static_pointer_cast<arrow::Int32Array>(array);
        for (int i = 0; i < array->length(); ++i) {
          int32_t value = int_array->Value(i);
          EXPECT_EQ(value, indices[i] + 1);
        }
      } else if (array->type()->id() == arrow::Type::LIST) {
        auto list_array = std::static_pointer_cast<arrow::ListArray>(array);
        for (int i = 0; i < array->length(); ++i) {
          auto list_value = list_array->value_slice(i);
          auto list_value_array =
              std::static_pointer_cast<arrow::Int32Array>(list_value);
          EXPECT_EQ(list_value_array->length(), 128);
          for (int m = 0; m < list_value_array->length(); ++m) {
            int32_t value = list_value_array->Value(m);
            EXPECT_EQ(value, indices[i] * 10 + m);
          }
        }
      }
    }
  }
}

TEST_F(BufferPoolStoreTest, DeleteDestructs) {
  BufferPoolForwardStore *store = new BufferPoolForwardStore(parquet_path);
  delete store;
}

TEST_F(BufferPoolStoreTest, PhysicSchema) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_NE(store, nullptr);
  EXPECT_TRUE(store->open().ok());
  EXPECT_NE(store->physic_schema(), nullptr);
}

namespace {

arrow::Status WriteParquetTable(const std::string &path,
                                const arrow::Table &table, int64_t chunk_size) {
  ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::FileOutputStream::Open(path));
  ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
      table, arrow::default_memory_pool(), out, chunk_size));
  return out->Close();
}

arrow::Status WriteContextFile(const std::string &path, int64_t base) {
  arrow::Int64Builder values;
  for (int64_t r = 0; r < 8; ++r) ARROW_RETURN_NOT_OK(values.Append(base + r));
  ARROW_ASSIGN_OR_RAISE(auto arr, values.Finish());
  auto tbl = arrow::Table::Make(
      arrow::schema({arrow::field("value", arrow::int64())}), {arr});
  return WriteParquetTable(path, *tbl, 4);
}

void RecycleCache() {
  for (int i = 0; i < 4; ++i)
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
}

struct ColdReadBarrier {
  arrow::Status before_read() {
    std::unique_lock<std::mutex> lock(mutex);
    ++calls;
    const bool first = armed && hold_first && calls == 1;
    if (first) cv.wait(lock, [&] { return !hold_first || released; });
    if (fail || calls == fail_on_call)
      return arrow::Status::IOError("injected parquet read failure");
    if (!armed || released || first) return arrow::Status::OK();
    readers.insert(std::this_thread::get_id());
    cv.notify_all();
    cv.wait(lock, [&] { return released; });
    return arrow::Status::OK();
  }
  std::mutex mutex;
  std::condition_variable cv;
  std::set<std::thread::id> readers;
  int calls{0};
  int fail_on_call{-1};
  bool hold_first{false};
  bool armed{false};
  bool released{false};
  bool fail{false};
};

class BlockingReadFile : public arrow::io::RandomAccessFile {
 public:
  BlockingReadFile(std::shared_ptr<arrow::io::RandomAccessFile> source,
                   std::shared_ptr<ColdReadBarrier> barrier)
      : source_(std::move(source)), barrier_(std::move(barrier)) {}
  arrow::Status Close() override { return source_->Close(); }
  bool closed() const override { return source_->closed(); }
  arrow::Result<int64_t> Tell() const override { return source_->Tell(); }
  arrow::Status Seek(int64_t pos) override { return source_->Seek(pos); }
  arrow::Result<int64_t> GetSize() override { return source_->GetSize(); }
  arrow::Result<int64_t> Read(int64_t n, void *out) override {
    return source_->Read(n, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t n) override {
    return source_->Read(n);
  }
  arrow::Result<int64_t> ReadAt(int64_t pos, int64_t n, void *out) override {
    ARROW_RETURN_NOT_OK(barrier_->before_read());
    return source_->ReadAt(pos, n, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos,
                                                       int64_t n) override {
    ARROW_RETURN_NOT_OK(barrier_->before_read());
    return source_->ReadAt(pos, n);
  }

 private:
  std::shared_ptr<arrow::io::RandomAccessFile> source_;
  std::shared_ptr<ColdReadBarrier> barrier_;
};

}  // namespace

TEST_F(BufferPoolStoreTest, SelectedRowsPlanLayoutsAndBounds) {
  arrow::Int64Builder b0, b1;
  for (int64_t r = 0; r < 8; ++r) {
    ASSERT_TRUE(b0.Append(r).ok());
    ASSERT_TRUE(b1.Append(100 + r).ok());
  }
  auto a0 = b0.Finish().ValueOrDie();
  auto a1 = b1.Finish().ValueOrDie();
  const detail::SelectedRowsPlan::Rows rows{7, 0, 3, 7};
  detail::SelectedRowsPlan plan(rows);
  auto check = [&](const arrow::ArrayVector &chunks, int64_t base) {
    arrow::ChunkedArray col(chunks);
    ASSERT_TRUE(plan.prepare(col).ok());
    std::vector<int64_t> got;
    ASSERT_TRUE(plan.visit<arrow::Int64Array>(
                        col,
                        [&](const arrow::Int64Array &c, int64_t r, int) {
                          got.push_back(c.Value(r));
                          return arrow::Status::OK();
                        })
                    .ok());
    EXPECT_EQ(got, (std::vector<int64_t>{base + 7, base, base + 3, base + 7}));
  };
  check({a0->Slice(0, 3), a0->Slice(3)}, 0);
  check({a1->Slice(0, 3), a1->Slice(3)}, 100);
  check({a1->Slice(0, 5), a1->Slice(5)}, 100);
  check({a0}, 0);
  arrow::ChunkedArray short_col(a0->Slice(0, 5));
  EXPECT_TRUE(plan.prepare(short_col).IsIndexError());
  arrow::ChunkedArray empty_col(arrow::ArrayVector{}, arrow::int64());
  const detail::SelectedRowsPlan::Rows empty_rows;
  detail::SelectedRowsPlan empty_plan(empty_rows);
  EXPECT_TRUE(empty_plan.prepare(empty_col).ok());
  EXPECT_TRUE(plan.prepare(empty_col).IsIndexError());
}

TEST_F(BufferPoolStoreTest, OwnedScalarBatchAndDocReadsMatchAllTypes) {
  arrow::BooleanBuilder f;
  arrow::Int32Builder i32;
  arrow::Int64Builder i64;
  arrow::UInt32Builder u32;
  arrow::UInt64Builder u64, doc_ids;
  arrow::FloatBuilder flt;
  arrow::DoubleBuilder dbl;
  arrow::StringBuilder str, pks;
  arrow::BinaryBuilder bin;
  std::vector<arrow::ArrayBuilder *> builders{&f,   &i32, &i64, &u32, &u64,
                                              &flt, &dbl, &str, &bin};
  for (int r = 0; r < 6; ++r) {
    ASSERT_TRUE(doc_ids.Append(100 + r).ok());
    ASSERT_TRUE(pks.Append(std::string(256, 'p') + std::to_string(r)).ok());
    if (r == 2) {
      for (auto *b : builders) ASSERT_TRUE(b->AppendNull().ok());
      continue;
    }
    ASSERT_TRUE(f.Append(r % 2 != 0).ok());
    ASSERT_TRUE(i32.Append(-100 - r).ok());
    ASSERT_TRUE(i64.Append(-(int64_t{1} << 40) - r).ok());
    ASSERT_TRUE(u32.Append(4000000000u + r).ok());
    ASSERT_TRUE(u64.Append((uint64_t{1} << 63) + r).ok());
    ASSERT_TRUE(flt.Append(r + 0.5f).ok());
    ASSERT_TRUE(dbl.Append(r + 0.125).ok());
    ASSERT_TRUE(str.Append(r ? std::string("a\0b", 3) : "").ok());
    ASSERT_TRUE(bin.Append(r ? std::string("\0\xff", 2) : "").ok());
  }
  arrow::ArrayVector arrays{doc_ids.Finish().ValueOrDie(),
                            pks.Finish().ValueOrDie()};
  arrow::FieldVector fields{arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                            arrow::field(USER_ID, arrow::utf8())};
  std::vector<std::string> cols{GLOBAL_DOC_ID, USER_ID};
  for (size_t c = 0; c < builders.size(); ++c) {
    auto arr = builders[c]->Finish().ValueOrDie();
    cols.push_back("c" + std::to_string(c));
    fields.push_back(arrow::field(cols.back(), arr->type()));
    arrays.push_back(std::move(arr));
  }
  const auto path = std::filesystem::absolute(parquet_path).string();
  auto src = arrow::Table::Make(arrow::schema(fields), arrays);
  ASSERT_TRUE(WriteParquetTable(path, *src, 2).ok());
  auto store = std::make_shared<BufferPoolForwardStore>(path);
  ASSERT_TRUE(store->open().ok());

  const std::vector<int> rows{5, 0, 2, 3, 1, 4, 5};
  auto batch_cols = cols;
  batch_cols.push_back(LOCAL_ROW_ID);
  auto tbl = store->fetch(batch_cols, rows);
  ASSERT_NE(tbl, nullptr);
  ASSERT_TRUE(tbl->ValidateFull().ok());
  for (size_t c = 0; c < batch_cols.size(); ++c) {
    for (size_t r = 0; r < rows.size(); ++r) {
      auto got = tbl->column(c)->GetScalar(r).ValueOrDie();
      if (batch_cols[c] == LOCAL_ROW_ID) {
        EXPECT_TRUE(got->Equals(arrow::UInt64Scalar(rows[r])));
      } else {
        auto exp = src->column(c)->GetScalar(rows[r]).ValueOrDie();
        EXPECT_TRUE(got->Equals(*exp));
      }
    }
  }
  auto point = store->fetch(cols, 5);
  ASSERT_NE(point, nullptr);
  for (size_t c = 0; c < cols.size(); ++c)
    EXPECT_TRUE(point->values[c].scalar()->Equals(
        *src->column(c)->GetScalar(5).ValueOrDie()));
  auto doc0 = store->fetch_doc(cols, src->schema(), 0);
  auto doc2 = store->fetch_doc(cols, src->schema(), 2);
  auto doc5 = store->fetch_doc(cols, src->schema(), 5);
  ASSERT_NE(doc0, nullptr);
  ASSERT_NE(doc2, nullptr);
  ASSERT_NE(doc5, nullptr);
  EXPECT_FALSE(doc2->has("c0"));
  EXPECT_EQ(doc5->get<bool>("c0"), true);
  EXPECT_EQ(doc5->get<std::string>("c7"), std::string("a\0b", 3));
  EXPECT_EQ(doc5->get<std::string>("c8"), std::string("\0\xff", 2));

  auto file = arrow::io::ReadableFile::Open(path).ValueOrDie();
  auto ctx = ParquetFileContext::make(path, file).ValueOrDie();
  std::weak_ptr<arrow::Buffer> cached;
  {
    auto key = ctx->buffer_id;
    key.column = 1;
    auto h = ParquetBufferPool::get_instance().acquire_buffer(key);
    ASSERT_NE(h.data(), nullptr);
    cached = h.data()->chunk(0)->data()->buffers[2];
  }
  store.reset();
  RecycleCache();
  EXPECT_TRUE(cached.expired());
  EXPECT_EQ(doc0->pk_ref(), std::string(256, 'p') + "0");
}

TEST_F(BufferPoolStoreTest,
       BatchAndCrossBlockFetchHandlesListsAndMixedResidency) {
  auto make_tbl = [](const std::string &prefix) {
    arrow::Int32Builder ids;
    arrow::StringBuilder text;
    auto child = std::make_shared<arrow::Int32Builder>();
    arrow::ListBuilder items(arrow::default_memory_pool(), child);
    for (int i = 0; i < 12; ++i) {
      EXPECT_TRUE(ids.Append(i).ok());
      if (i % 3 == 0) {
        EXPECT_TRUE(text.AppendNull().ok());
        EXPECT_TRUE(items.AppendNull().ok());
      } else {
        EXPECT_TRUE(text.Append(prefix + std::string(4096, 'a' + i)).ok());
        EXPECT_TRUE(items.Append().ok());
        EXPECT_TRUE(child->Append(i).ok());
        EXPECT_TRUE(child->AppendNull().ok());
      }
    }
    return arrow::Table::Make(
        arrow::schema({arrow::field("id", arrow::int32()),
                       arrow::field("text", arrow::utf8()),
                       arrow::field("items", arrow::list(arrow::int32()))}),
        {ids.Finish().ValueOrDie(), text.Finish().ValueOrDie(),
         items.Finish().ValueOrDie()});
  };
  const auto other = parquet_path + ".second.parquet";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(other, ec);
  });
  auto src_a = make_tbl("A:");
  auto src_b = make_tbl("B:");
  ASSERT_TRUE(WriteParquetTable(parquet_path, *src_a, 4).ok());
  ASSERT_TRUE(WriteParquetTable(other, *src_b, 4).ok());
  auto s0 = std::make_shared<BufferPoolForwardStore>(parquet_path);
  auto s1 = std::make_shared<BufferPoolForwardStore>(other);
  ASSERT_TRUE(s0->open().ok() && s1->open().ok());
  // Leave "text" cold while "id" and "items" are resident.
  ASSERT_NE(s0->fetch({"id", "items"}, {0, 4, 8}), nullptr);
  ASSERT_NE(s1->fetch({"id", "items"}, {0, 4, 8}), nullptr);
  auto tbl = BufferPoolForwardStore::fetch_blocks(
      {"items", "text", "id"},
      {{s0.get(), {{3, 0}, {0, 11}, {4, 5}}}, {s1.get(), {{1, 4}, {2, 9}}}}, 5);
  ASSERT_NE(tbl, nullptr);
  ASSERT_TRUE(tbl->ValidateFull().ok());
  s0.reset();
  s1.reset();
  RecycleCache();
  EXPECT_TRUE(tbl->column(2)->GetScalar(0).ValueOrDie()->Equals(
      arrow::Int32Scalar(11)));
  EXPECT_TRUE(tbl->column(1)->GetScalar(2).ValueOrDie()->Equals(
      *src_b->GetColumnByName("text")->GetScalar(9).ValueOrDie()));
  EXPECT_FALSE(tbl->column(0)->GetScalar(3).ValueOrDie()->is_valid);
  EXPECT_TRUE(tbl->column(0)->GetScalar(4).ValueOrDie()->Equals(
      *src_a->GetColumnByName("items")->GetScalar(5).ValueOrDie()));
}

TEST_F(BufferPoolStoreTest, DirectDocOwnsArraysAndDeclinesUnsupported) {
  arrow::UInt64Builder ids;
  arrow::StringBuilder pks;
  auto bvals = std::make_shared<arrow::BooleanBuilder>();
  auto svals = std::make_shared<arrow::StringBuilder>();
  auto uvals = std::make_shared<arrow::Int16Builder>();
  arrow::ListBuilder blist(arrow::default_memory_pool(), bvals);
  arrow::ListBuilder slist(arrow::default_memory_pool(), svals);
  arrow::ListBuilder ulist(arrow::default_memory_pool(), uvals);
  const std::vector<std::string> big{"", std::string("a\0b", 3),
                                     std::string(4096, 'x')};
  for (int r = 0; r < 4; ++r) {
    ASSERT_TRUE(ids.Append(10 + r).ok());
    ASSERT_TRUE(pks.Append("pk" + std::to_string(r)).ok());
    ASSERT_TRUE(ulist.Append().ok() && uvals->Append(r).ok());
    if (r == 1) {
      ASSERT_TRUE(blist.AppendNull().ok() && slist.AppendNull().ok());
      continue;
    }
    ASSERT_TRUE(blist.Append().ok() && slist.Append().ok());
    if (r == 0) {
      ASSERT_TRUE(bvals->Append(true).ok() && bvals->Append(false).ok());
      for (const auto &v : big) ASSERT_TRUE(svals->Append(v).ok());
    } else if (r == 3) {
      ASSERT_TRUE(svals->AppendNull().ok());
    }
  }
  auto src = arrow::Table::Make(
      arrow::schema({arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                     arrow::field(USER_ID, arrow::utf8()),
                     arrow::field("bl", arrow::list(arrow::boolean())),
                     arrow::field("sl", arrow::list(arrow::utf8())),
                     arrow::field("ul", arrow::list(arrow::int16()))}),
      {ids.Finish().ValueOrDie(), pks.Finish().ValueOrDie(),
       blist.Finish().ValueOrDie(), slist.Finish().ValueOrDie(),
       ulist.Finish().ValueOrDie()});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *src, 2).ok());
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(store->open().ok());
  const std::vector<std::string> ok_cols{GLOBAL_DOC_ID, USER_ID, "bl", "sl"};
  auto ok_schema = arrow::schema(SelectFields(src->schema(), ok_cols));
  // Unsupported element type (INT16) declines before pinning.
  const auto before = ailego::MemoryLimitPool::get_instance().used();
  const std::vector<std::string> bad_cols{GLOBAL_DOC_ID, USER_ID, "ul"};
  EXPECT_EQ(
      store->fetch_doc(bad_cols,
                       arrow::schema(SelectFields(src->schema(), bad_cols)), 0),
      nullptr);
  EXPECT_EQ(ailego::MemoryLimitPool::get_instance().used(), before);

  auto d0 = store->fetch_doc(ok_cols, ok_schema, 0);
  auto d1 = store->fetch_doc(ok_cols, ok_schema, 1);
  auto d2 = store->fetch_doc(ok_cols, ok_schema, 2);
  // Null child element declines and falls back to Arrow scalar path.
  EXPECT_EQ(store->fetch_doc(ok_cols, ok_schema, 3), nullptr);
  ASSERT_NE(store->fetch(ok_cols, 3), nullptr);
  store.reset();
  RecycleCache();
  ASSERT_NE(d0, nullptr);
  EXPECT_EQ(d0->get<std::vector<bool>>("bl"), (std::vector<bool>{true, false}));
  EXPECT_EQ(d0->get<std::vector<std::string>>("sl"), big);
  ASSERT_NE(d1, nullptr);
  EXPECT_FALSE(d1->has("sl"));
  ASSERT_NE(d2, nullptr);
  EXPECT_EQ(d2->get<std::vector<std::string>>("sl"),
            std::vector<std::string>{});
}

TEST_F(BufferPoolStoreTest, ReaderPoolAdmitsBackingBeforeGrowth) {
  RecycleCache();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  auto *pool = detail::parquet_memory_pool();
  const auto baseline = budget.external_used();
  const auto live = pool->bytes_allocated();
  uint8_t *data = nullptr;
  ASSERT_TRUE(pool->Allocate(4096, 128, &data).ok());
  int64_t size = 4096;
  auto free_buffer =
      ailego::ScopeGuard::Make([&] { pool->Free(data, size, 128); });
  EXPECT_EQ(reinterpret_cast<uintptr_t>(data) % 128, 0u);
  EXPECT_GE(budget.external_used(), baseline + 4096);
  data[0] = 42;
  ASSERT_TRUE(pool->Reallocate(size, 1 << 20, 128, &data).ok());
  size = 1 << 20;
  EXPECT_EQ(data[0], 42);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(data) % 128, 0u);
  const auto held = budget.external_used();
  EXPECT_GE(held, baseline + size);
  const auto *original = data;
  EXPECT_TRUE(
      pool->Reallocate(size, budget.capacity(), 128, &data).IsOutOfMemory());
  ASSERT_EQ(data, original);
  EXPECT_EQ(data[0], 42);
  EXPECT_EQ(budget.external_used(), held);
  ASSERT_TRUE(pool->Reallocate(size, 64, 128, &data).ok());
  size = 64;
  EXPECT_EQ(pool->bytes_allocated(), live + size);
  EXPECT_EQ(budget.external_used(), held);
  pool->Free(data, size, 128);
  data = nullptr;
  EXPECT_EQ(pool->bytes_allocated(), live);
  EXPECT_EQ(budget.external_used(), baseline);
}

TEST_F(BufferPoolStoreTest, ReaderPoolHonorsRssPressure) {
  RecycleCache();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const auto before = budget.external_used();
  const auto previous = budget.process_rss_limit();
  ASSERT_TRUE(budget.configure_process_rss_limit(1));
  auto restore = ailego::ScopeGuard::Make(
      [&] { budget.configure_process_rss_limit(previous); });
  auto *pool = detail::parquet_memory_pool();
  for (int64_t size : {4096, 1024 * 1024}) {
    uint8_t *data = nullptr;
    EXPECT_TRUE(pool->Allocate(size, &data).IsOutOfMemory());
    if (data) pool->Free(data, size);
    EXPECT_EQ(budget.external_used(), before);
  }
}

TEST_F(BufferPoolStoreTest, FooterBudgetFollowsSharedMetadata) {
  ASSERT_TRUE(WriteContextFile(parquet_path, 0).ok());
  RecycleCache();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const auto before = budget.external_used();
  auto input = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  std::unique_ptr<parquet::arrow::FileReader> reader;
  auto ctx =
      ParquetFileContext::make(parquet_path, input, &reader).ValueOrDie();
  const auto with_footer = budget.external_used();
  EXPECT_GT(with_footer, before);
  // While reader is alive, the footer cache entry remains pinned across
  // reclamation so a second reader shares the exact same metadata and budget.
  RecycleCache();
  EXPECT_EQ(budget.external_used(), with_footer);
  auto second = ctx->buffer_id.open_reader().ValueOrDie();
  EXPECT_EQ(second->parquet_reader()->metadata(),
            reader->parquet_reader()->metadata());
  EXPECT_EQ(budget.external_used(), with_footer);
  reader.reset();
  // Active second reader still keeps the cache entry pinned across eviction.
  RecycleCache();
  EXPECT_EQ(budget.external_used(), with_footer);
  second.reset();
  // Once all readers release, eviction reclaims the footer even while ctx stays
  // open.
  RecycleCache();
  EXPECT_EQ(budget.external_used(), before);
  // Cold reopen re-parses and re-charges the footer on demand.
  auto third = ctx->buffer_id.open_reader().ValueOrDie();
  EXPECT_EQ(budget.external_used(), with_footer);
  third.reset();
  ctx.reset();
  RecycleCache();
  EXPECT_EQ(budget.external_used(), before);
}

TEST_F(BufferPoolStoreTest, DecodeAndCacheShareOneReservation) {
  arrow::Int64Builder builder;
  constexpr int kRows = 32768;
  for (int i = 0; i < kRows; ++i) ASSERT_TRUE(builder.Append(i).ok());
  auto src =
      arrow::Table::Make(arrow::schema({arrow::field("v", arrow::int64())}),
                         {builder.Finish().ValueOrDie()});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *src, kRows).ok());
  RecycleCache();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  auto input = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  std::unique_ptr<parquet::arrow::FileReader> reader;
  auto ctx =
      ParquetFileContext::make(parquet_path, input, &reader).ValueOrDie();
  auto &cache = ParquetBufferPool::get_instance();
  const auto baseline = budget.external_used();
  size_t direct = 0;
  {
    detail::ParquetBufferLoader loader;
    detail::ParquetBufferPayload payload;
    size_t size = 0;
    ASSERT_TRUE(loader.load(ctx->buffer_id, payload, size));
    direct = budget.external_used() - baseline;
    EXPECT_GE(direct, kRows * sizeof(int64_t));
  }
  ASSERT_EQ(budget.external_used(), baseline);
  {
    auto pin = cache.acquire_buffer(ctx->buffer_id);
    ASSERT_NE(pin.borrowed_data(), nullptr);
    EXPECT_EQ(budget.external_used(), baseline + direct);
    auto hit = cache.try_acquire_buffer(ctx->buffer_id);
    ASSERT_NE(hit.borrowed_data(), nullptr);
    EXPECT_EQ(budget.external_used(), baseline + direct);
  }
  RecycleCache();
  EXPECT_EQ(budget.external_used(), baseline);
}

TEST_F(BufferPoolStoreTest, RefusedFooterAndDecodeCanRetry) {
  ASSERT_TRUE(WriteContextFile(parquet_path, 100).ok());
  RecycleCache();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  BufferPoolForwardStore store(parquet_path);
  {
    const auto pressure = budget.available() - 1024;
    ASSERT_TRUE(budget.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_external(pressure); });
    auto s = store.open();
    EXPECT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED) << s.message();
  }
  ASSERT_TRUE(store.open().ok());
  auto reader = store.scan({"value"});
  ASSERT_NE(reader, nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  {
    // Reclaim the idle footer from open() so only 1024 B of headroom remains.
    RecycleCache();
    const auto pressure = budget.available() - 1024;
    ASSERT_TRUE(budget.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_external(pressure); });
    const auto charged = budget.external_used();
    const auto s = reader->ReadNext(&batch);
    EXPECT_TRUE(s.IsOutOfMemory()) << s.ToString();
    EXPECT_EQ(batch, nullptr);
    EXPECT_EQ(budget.external_used(), charged);
    EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
  }
  ASSERT_TRUE(reader->ReadNext(&batch).ok());
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(
      std::static_pointer_cast<arrow::Int64Array>(batch->column(0))->Value(0),
      100);
}

TEST_F(BufferPoolStoreTest, StreamingLimitAppliesOnlyToTheNextBatch) {
  arrow::StringBuilder values;
  const std::string text(4096, 'x');
  for (int i = 0; i < 2048; ++i) ASSERT_TRUE(values.Append(text).ok());
  auto table =
      arrow::Table::Make(arrow::schema({arrow::field("text", arrow::utf8())}),
                         {values.Finish().ValueOrDie()});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *table, 2048).ok());
  RecycleCache();
  BufferPoolForwardStore store(parquet_path);
  ASSERT_TRUE(store.open().ok());

  // Force the 8 MiB column to stream. A short tail in a sibling must
  // neither over-read this batch nor shrink subsequent batches.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_GT(pool.available(), 5u << 20);
  const auto pressure = pool.available() - (5u << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto reader =
      std::dynamic_pointer_cast<ParquetRecordBatchReader>(store.scan({"text"}));
  ASSERT_NE(reader, nullptr);
  for (int rows : {8, 32, 4}) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader->read_next(&batch, rows);
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->num_rows(), rows);
  }
}

TEST_F(BufferPoolStoreTest, MergedScanPreservesRowsAcrossDecoderOrders) {
  constexpr int kRows = 8192;
  arrow::Int64Builder ids;
  arrow::StringBuilder labels;
  const std::string prefix(4096, 'x');
  for (int i = 0; i < kRows; ++i) {
    ASSERT_TRUE(ids.Append(i).ok());
    ASSERT_TRUE(labels.Append(prefix + std::to_string(i % 3)).ok());
  }
  auto schema = arrow::schema({arrow::field("id", arrow::int64()),
                               arrow::field("label", arrow::utf8())});
  auto src = arrow::RecordBatch::Make(
      schema, kRows, {ids.Finish().ValueOrDie(), labels.Finish().ValueOrDie()});
  auto table = arrow::Table::FromRecordBatches({src}).ValueOrDie();
  ASSERT_TRUE(WriteParquetTable(parquet_path, *table, kRows).ok());
  BufferPoolForwardStore store(parquet_path);
  ASSERT_TRUE(store.open().ok());

  // Starting the ID dictionary after the wide decoder may exceed the
  // budget. Release pressure and retry the same reader at the same row.
  for (bool wide_first : {false, true}) {
    SCOPED_TRACE(wide_first);
    RecycleCache();
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t headroom = 224u << 10;
    ASSERT_GT(pool.available(), headroom);
    auto pressure = pool.available() - headroom;
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release = ailego::ScopeGuard::Make([&] {
      if (pressure) pool.release_external(pressure);
    });
    std::vector<RecordBatchReaderPtr> inputs{store.scan({"id"}),
                                             store.scan({"label"})};
    if (wide_first) std::swap(inputs[0], inputs[1]);
    auto reader = ColumnMergingReader::Make(schema, std::move(inputs));
    int64_t row = 0;
    for (;;) {
      auto batch = reader->Next();
      if (!batch.ok() && wide_first && pressure) {
        ASSERT_TRUE(batch.status().IsOutOfMemory())
            << batch.status().ToString();
        pool.release_external(pressure);
        pressure = 0;
        continue;
      }
      ASSERT_TRUE(batch.ok()) << batch.status().ToString();
      if (!*batch) break;
      ASSERT_TRUE((*batch)->Equals(*src->Slice(row, (*batch)->num_rows())));
      row += (*batch)->num_rows();
    }
    EXPECT_EQ(row, kRows);
  }
}

TEST_F(BufferPoolStoreTest, MergedScanRetriesAtFirstUnconsumedRow) {
  const auto other = parquet_path + ".second.parquet";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::remove(other, ec);
  });
  arrow::Int64Builder ids, values, mirrors;
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(ids.Append(i).ok());
    ASSERT_TRUE(values.Append(100 + i).ok());
    ASSERT_TRUE((i % 3 ? mirrors.Append(-i) : mirrors.AppendNull()).ok());
  }
  auto id = arrow::field("id", arrow::int64());
  auto value = arrow::field("value", arrow::int64());
  auto mirror = arrow::field("mirror", arrow::int64());
  auto keys = ids.Finish().ValueOrDie();
  auto data = values.Finish().ValueOrDie();
  auto nullable = mirrors.Finish().ValueOrDie();
  auto left =
      arrow::Table::Make(arrow::schema({mirror, value}), {nullable, data});
  auto right = arrow::Table::Make(arrow::schema({id}), {keys});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *left, 4).ok());
  ASSERT_TRUE(WriteParquetTable(other, *right, 3).ok());
  RecycleCache();

  // Physical, scan and output orders differ. Both stores are destroyed
  // before the scan starts.
  auto schema = arrow::schema({id, mirror, value, value});
  auto expected =
      arrow::RecordBatch::Make(schema, 8, {keys, nullable, data, data});
  RecordBatchReaderPtr reader;
  {
    BufferPoolForwardStore a(parquet_path), b(other);
    ASSERT_TRUE(a.open().ok() && b.open().ok());
    reader = ColumnMergingReader::Make(
        schema, {a.scan({"value", "mirror"}), b.scan({"id"})});
  }
  int row = 0;
  auto read_until = [&](int end) {
    while (row < end) {
      auto batch = reader->Next();
      ASSERT_TRUE(batch.ok()) << batch.status().ToString();
      ASSERT_NE(*batch, nullptr);
      ASSERT_GT((*batch)->num_rows(), 0);
      ASSERT_TRUE(
          (*batch)->Equals(*expected->Slice(row, (*batch)->num_rows())));
      row += (*batch)->num_rows();
    }
    ASSERT_EQ(row, end);
  };

  // Groups of four and three leave two unread values in the second
  // group when the other file needs its third group. Refuse even one row.
  ASSERT_NO_FATAL_FAILURE(read_until(6));
  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto previous = pool.process_rss_limit();
    ASSERT_TRUE(pool.configure_process_rss_limit(1));
    auto restore = ailego::ScopeGuard::Make(
        [&] { pool.configure_process_rss_limit(previous); });
    auto failed = reader->Next();
    ASSERT_TRUE(failed.status().IsOutOfMemory()) << failed.status().ToString();
  }
  ASSERT_NO_FATAL_FAILURE(read_until(8));
  auto end = reader->Next();
  ASSERT_TRUE(end.ok()) << end.status().ToString();
  EXPECT_EQ(*end, nullptr);
}

TEST_F(BufferPoolStoreTest,
       MergedScanDowngradesPinnedSiblingsAcrossOrdersAndRowGroups) {
  const auto wide_path = parquet_path + ".wide_downgrade.parquet";
  const auto small_path = parquet_path + ".small_downgrade.parquet";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    FileHelper::RemoveFile(wide_path);
    FileHelper::RemoveFile(small_path);
  });

  // 2048 rows with mismatched row-group boundaries:
  //   wide_path:  4 KiB strings, RG size = 1024 (2 RGs, ~4 MiB each)
  //   small_path: 1 KiB strings, RG size = 700  (3 RGs: 700, 700, 648)
  constexpr int kRows = 2048;
  auto make_wide = [](int r) {
    std::string p = "w_" + std::to_string(r % 16) + "_";
    p.append(4096 - p.size(), static_cast<char>('a' + (r % 16)));
    return p;
  };
  auto make_small = [](int r) {
    std::string p = "s_" + std::to_string(r) + "_";
    p.append(1024 - p.size(), static_cast<char>('A' + (r % 26)));
    return p;
  };

  {
    arrow::StringBuilder wb, sb;
    arrow::Int64Builder idb;
    for (int i = 0; i < kRows; ++i) {
      ASSERT_TRUE(wb.Append(make_wide(i)).ok());
      ASSERT_TRUE(sb.Append(make_small(i)).ok());
      ASSERT_TRUE(idb.Append(i).ok());
    }
    auto wide_arr = wb.Finish().ValueOrDie();
    auto small_arr = sb.Finish().ValueOrDie();
    auto id_arr = idb.Finish().ValueOrDie();

    auto wide_tbl = arrow::Table::Make(
        arrow::schema({arrow::field("id", arrow::int64()),
                       arrow::field("wide", arrow::utf8())}),
        {id_arr, wide_arr});
    auto small_tbl = arrow::Table::Make(
        arrow::schema({arrow::field("small", arrow::utf8())}), {small_arr});

    auto props = parquet::WriterProperties::Builder()
                     .disable_dictionary()
                     ->data_pagesize(64 * 1024)
                     ->write_batch_size(16)
                     ->build();
    auto wout = arrow::io::FileOutputStream::Open(wide_path).ValueOrDie();
    ASSERT_TRUE(parquet::arrow::WriteTable(
                    *wide_tbl, arrow::default_memory_pool(), wout, 1024, props)
                    .ok());
    ASSERT_TRUE(wout->Close().ok());

    auto sout = arrow::io::FileOutputStream::Open(small_path).ValueOrDie();
    ASSERT_TRUE(parquet::arrow::WriteTable(
                    *small_tbl, arrow::default_memory_pool(), sout, 700, props)
                    .ok());
    ASSERT_TRUE(sout->Close().ok());
  }

  BufferPoolForwardStore wide_store(wide_path);
  BufferPoolForwardStore small_store(small_path);
  ASSERT_TRUE(wide_store.open().ok());
  ASSERT_TRUE(small_store.open().ok());

  auto merged_schema = arrow::schema({arrow::field("id", arrow::int64()),
                                      arrow::field("wide", arrow::utf8()),
                                      arrow::field("small", arrow::utf8())});
  auto run_order = [&](bool small_first, bool warm_small_cache,
                       size_t headroom_bytes) {
    SCOPED_TRACE(std::string(small_first ? "small_first" : "wide_first") +
                 (warm_small_cache ? "+hot_small" : "+cold_small"));
    RecycleCache();
    if (warm_small_cache) {
      // Warm small_store's column cache (RG 0..2) so sibling starts hot-cached.
      auto warm = small_store.scan({"small"});
      ASSERT_NE(warm, nullptr);
      std::shared_ptr<arrow::RecordBatch> wb;
      while (warm->ReadNext(&wb).ok() && wb != nullptr) {
      }
    }

    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t avail = pool.available();
    ASSERT_GT(avail, headroom_bytes);
    const size_t charge = avail - headroom_bytes;
    ASSERT_TRUE(pool.try_charge_external(charge));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(charge); });

    std::vector<RecordBatchReaderPtr> inputs;
    if (small_first) {
      inputs = {small_store.scan({"small"}), wide_store.scan({"id", "wide"})};
    } else {
      inputs = {wide_store.scan({"id", "wide"}), small_store.scan({"small"})};
    }
    auto merger = ColumnMergingReader::Make(merged_schema, std::move(inputs));

    int row = 0;
    while (true) {
      auto batch_res = merger->Next();
      ASSERT_TRUE(batch_res.ok())
          << "at row " << row << ": " << batch_res.status().ToString();
      if (!*batch_res) break;
      auto &b = *batch_res;
      auto ids = std::static_pointer_cast<arrow::Int64Array>(b->column(0));
      auto wides = std::static_pointer_cast<arrow::StringArray>(b->column(1));
      auto smalls = std::static_pointer_cast<arrow::StringArray>(b->column(2));
      for (int64_t i = 0; i < b->num_rows(); ++i) {
        ASSERT_EQ(ids->Value(i), row);
        ASSERT_EQ(wides->GetString(i), make_wide(row));
        ASSERT_EQ(smalls->GetString(i), make_small(row));
        ++row;
      }
    }
    EXPECT_EQ(row, kRows);
  };

  // 1 MiB headroom: small_store's 700 KiB RG fits as a full column, while
  // wide_store's 4 MiB RG must stream. Covers both reader orders, hot cached
  // small sibling downgrade, and mismatched RG boundaries (700 vs 1024).
  run_order(/*small_first=*/true, /*warm_small_cache=*/false, 1024UL << 10);
  run_order(/*small_first=*/false, /*warm_small_cache=*/false, 1024UL << 10);
  run_order(/*small_first=*/true, /*warm_small_cache=*/true, 1024UL << 10);
  run_order(/*small_first=*/false, /*warm_small_cache=*/true, 1024UL << 10);

  // Genuine insufficient budget after downgrade returns OutOfMemory cleanly
  // (finite retry, no spin) even after partial consumption.
  {
    RecycleCache();
    auto merger = ColumnMergingReader::Make(
        merged_schema,
        {small_store.scan({"small"}), wide_store.scan({"id", "wide"})});
    // Consume one batch first under ample budget (partial consumption), then
    // drop headroom to 4 KiB so downgrade + retry must fail cleanly with OOM.
    auto first = merger->Next();
    ASSERT_TRUE(first.ok()) << first.status().ToString();
    ASSERT_NE(*first, nullptr);
    ASSERT_LT((*first)->num_rows(), kRows);

    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t avail = pool.available();
    ASSERT_GT(avail, 4096u);
    const size_t charge = avail - 4096u;
    ASSERT_TRUE(pool.try_charge_external(charge));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(charge); });

    auto failed = merger->Next();
    ASSERT_TRUE(failed.status().IsOutOfMemory()) << failed.status().ToString();
  }

  // Partial consumption while already in streaming mode: force wide_store to
  // stream at 64 rows, consume 12 rows via a non-Parquet sibling slice, then
  // tighten headroom so the next sibling triggers streaming-to-streaming
  // downgrade from emitted_rows_ == 12 without losing or duplicating any rows.
  {
    RecycleCache();
    auto &pool = ailego::MemoryLimitPool::get_instance();
    class ScriptedSiblingReader : public arrow::RecordBatchReader {
     public:
      ScriptedSiblingReader(std::shared_ptr<arrow::Schema> schema,
                            int total_rows)
          : schema_(std::move(schema)), total_rows_(total_rows) {}
      std::shared_ptr<arrow::Schema> schema() const override { return schema_; }
      arrow::Status ReadNext(
          std::shared_ptr<arrow::RecordBatch> *out) override {
        *out = nullptr;
        if (offset_ >= total_rows_) return arrow::Status::OK();
        if (offset_ == 12 && oom_remaining_ > 0) {
          --oom_remaining_;
          ++oom_attempts;
          return arrow::Status::OutOfMemory("scripted sibling pressure");
        }
        const int take = std::min(offset_ == 0 ? 12 : 64, total_rows_ - offset_);
        arrow::Int64Builder b;
        for (int i = 0; i < take; ++i) {
          ARROW_RETURN_NOT_OK(b.Append(offset_ + i));
        }
        ARROW_ASSIGN_OR_RAISE(auto arr, b.Finish());
        *out = arrow::RecordBatch::Make(schema_, take, {arr});
        offset_ += take;
        return arrow::Status::OK();
      }
      int oom_attempts = 0;

     private:
      std::shared_ptr<arrow::Schema> schema_;
      int total_rows_;
      int offset_ = 0;
      int oom_remaining_ = 2;
    };

    auto tag_schema = arrow::schema({arrow::field("tag", arrow::int64())});
    auto combo_schema = arrow::schema({arrow::field("id", arrow::int64()),
                                       arrow::field("wide", arrow::utf8()),
                                       arrow::field("tag", arrow::int64())});
    // 1 MiB headroom forces wide_store (4 MiB RG) directly into streaming mode.
    const size_t avail = pool.available();
    ASSERT_GT(avail, 1024UL << 10);
    const size_t charge = avail - (1024UL << 10);
    ASSERT_TRUE(pool.try_charge_external(charge));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(charge); });

    auto scripted = std::make_shared<ScriptedSiblingReader>(tag_schema, kRows);
    auto merger = ColumnMergingReader::Make(
        combo_schema, {wide_store.scan({"id", "wide"}), scripted});
    int row = 0;
    while (true) {
      auto batch_res = merger->Next();
      ASSERT_TRUE(batch_res.ok())
          << "at row " << row << ": " << batch_res.status().ToString();
      if (!*batch_res) break;
      auto &b = *batch_res;
      auto ids = std::static_pointer_cast<arrow::Int64Array>(b->column(0));
      auto wides = std::static_pointer_cast<arrow::StringArray>(b->column(1));
      auto tags = std::static_pointer_cast<arrow::Int64Array>(b->column(2));
      for (int64_t i = 0; i < b->num_rows(); ++i) {
        ASSERT_EQ(ids->Value(i), row);
        ASSERT_EQ(wides->GetString(i), make_wide(row));
        ASSERT_EQ(tags->Value(i), row);
        ++row;
      }
    }
    EXPECT_EQ(row, kRows);
    EXPECT_EQ(scripted->oom_attempts, 2);
  }

  // Persistent sibling OOM must terminate finitely once streaming reaches 1 row
  // instead of re-expanding to 4096.
  {
    RecycleCache();
    class AlwaysOomReader : public arrow::RecordBatchReader {
     public:
      explicit AlwaysOomReader(std::shared_ptr<arrow::Schema> schema)
          : schema_(std::move(schema)) {}
      std::shared_ptr<arrow::Schema> schema() const override { return schema_; }
      arrow::Status ReadNext(
          std::shared_ptr<arrow::RecordBatch> *out) override {
        *out = nullptr;
        ++attempts;
        return arrow::Status::OutOfMemory("persistent sibling OOM");
      }
      int attempts = 0;

     private:
      std::shared_ptr<arrow::Schema> schema_;
    };
    auto tag_schema = arrow::schema({arrow::field("tag", arrow::int64())});
    auto combo_schema = arrow::schema({arrow::field("id", arrow::int64()),
                                       arrow::field("wide", arrow::utf8()),
                                       arrow::field("tag", arrow::int64())});
    auto always_oom = std::make_shared<AlwaysOomReader>(tag_schema);
    auto merger = ColumnMergingReader::Make(
        combo_schema, {wide_store.scan({"id", "wide"}), always_oom});
    auto failed = merger->Next();
    ASSERT_TRUE(failed.status().IsOutOfMemory()) << failed.status().ToString();
    // Bounded by FULL -> 4096 -> 512 -> 64 -> 8 -> 1 (at most 6 attempts).
    EXPECT_LE(always_oom->attempts, 6);
  }
}

TEST_F(BufferPoolStoreTest, SparseReadReleasesUnselectedDecodeBatches) {
  arrow::StringBuilder values;
  auto value = [](int row) {
    return std::to_string(row) + std::string(4096, 'a' + row % 26);
  };
  constexpr int kRows = 2048;
  for (int i = 0; i < kRows; ++i) ASSERT_TRUE(values.Append(value(i)).ok());
  auto src =
      arrow::Table::Make(arrow::schema({arrow::field("text", arrow::utf8())}),
                         {values.Finish().ValueOrDie()});
  {
    // Keep individual pages small so only the full column exceeds the budget.
    auto out = arrow::io::FileOutputStream::Open(parquet_path).ValueOrDie();
    parquet::WriterProperties::Builder options;
    options.disable_dictionary()->data_pagesize(64 * 1024)->write_batch_size(
        16);
    ASSERT_TRUE(parquet::arrow::WriteTable(*src, arrow::default_memory_pool(),
                                           out, kRows, options.build())
                    .ok());
    ASSERT_TRUE(out->Close().ok());
  }
  RecycleCache();
  BufferPoolForwardStore store(parquet_path);
  ASSERT_TRUE(store.open().ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_GT(pool.available(), 5u << 20);
  const size_t pressure = pool.available() - (5u << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  // The full 8 MiB column cannot fit. Touch every decode batch, including
  // duplicates and a backwards jump, with less than one column available.
  std::vector<int> rows{2047, 0, 2047};
  for (int i = 0; i < kRows; i += 32) rows.push_back(i);
  auto table = store.fetch({"text"}, rows);
  ASSERT_NE(table, nullptr);
  ASSERT_EQ(table->num_rows(), static_cast<int64_t>(rows.size()));
  for (size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(table->column(0)->GetScalar(i).ValueOrDie()->ToString(),
              value(rows[i]));
  }

  // A retry after a partial scan must resume at the next unread row,
  // including when the same physical column is requested twice.
  auto scan = store.scan({"text", "text"});
  ASSERT_NE(scan, nullptr);
  std::shared_ptr<arrow::RecordBatch> batch;
  ASSERT_TRUE(scan->ReadNext(&batch).ok());
  ASSERT_NE(batch, nullptr);
  ASSERT_GT(batch->num_rows(), 0);
  ASSERT_LT(batch->num_rows(), kRows);
  EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
  {
    ASSERT_GT(pool.available(), 1024u);
    const size_t extra = pool.available() - 1024;
    ASSERT_TRUE(pool.try_charge_external(extra));
    auto restore =
        ailego::ScopeGuard::Make([&] { pool.release_external(extra); });
    auto next = scan->Next();
    EXPECT_TRUE(next.status().IsOutOfMemory()) << next.status().ToString();
    EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
  }
  int row = 0;
  while (batch) {
    ASSERT_EQ(batch->num_columns(), 2);
    ASSERT_TRUE(batch->column(0)->Equals(batch->column(1)));
    auto text = std::static_pointer_cast<arrow::StringArray>(batch->column(0));
    for (int i = 0; i < batch->num_rows(); ++i) {
      ASSERT_EQ(text->GetString(i), value(row++));
    }
    ASSERT_TRUE(scan->ReadNext(&batch).ok());
  }
  EXPECT_EQ(row, kRows);
}

TEST_F(BufferPoolStoreTest, ListReadsRetryWhenEvenOnePageCannotFit) {
  auto child = std::make_shared<arrow::StringBuilder>();
  arrow::ListBuilder lists(arrow::default_memory_pool(), child);
  arrow::UInt64Builder ids;
  arrow::StringBuilder keys;
  auto val = [](int r) { return std::string(32768, 'a' + r); };
  for (int r = 0; r < 8; ++r) {
    ASSERT_TRUE(ids.Append(100 + r).ok() &&
                keys.Append(std::to_string(r)).ok());
    if (r == 1) {
      ASSERT_TRUE(lists.AppendNull().ok());
    } else {
      ASSERT_TRUE(lists.Append().ok() && child->Append(val(r)).ok());
    }
  }
  auto items = lists.Finish().ValueOrDie();
  auto schema = arrow::schema({arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                               arrow::field(USER_ID, arrow::utf8()),
                               arrow::field("items", items->type())});
  auto src = arrow::Table::Make(
      schema, {ids.Finish().ValueOrDie(), keys.Finish().ValueOrDie(), items});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *src, 4).ok());

  RecycleCache();
  auto &mem = ailego::PoolPayloadBudget::get_instance();
  constexpr size_t pressure = (10UL << 20) - (64UL << 10);
  BufferPoolForwardStore store(parquet_path);
  ASSERT_TRUE(store.open().ok());
  {
    // A dictionary page with four 32 KiB values cannot fit in the
    // remaining 64 KiB. An uncached retry must use the same pool.
    ASSERT_TRUE(mem.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });
    auto scan = store.scan({"items"});
    ASSERT_NE(scan, nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = scan->ReadNext(&batch);
    EXPECT_TRUE(status.IsOutOfMemory()) << status.ToString();
    auto doc_res =
        store.fetch_doc_result({GLOBAL_DOC_ID, USER_ID, "items"}, schema, 5);
    EXPECT_TRUE(doc_res.status().IsOutOfMemory())
        << doc_res.status().ToString();
    auto pt_res = store.fetch_result({"items"}, 3);
    EXPECT_TRUE(pt_res.status().IsOutOfMemory()) << pt_res.status().ToString();
    auto tbl_res = store.fetch_result({"items"}, {7, 1, 4, 0, 7});
    EXPECT_TRUE(tbl_res.status().IsOutOfMemory())
        << tbl_res.status().ToString();
    EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
  }
  auto doc = store.fetch_doc({GLOBAL_DOC_ID, USER_ID, "items"}, schema, 5);
  ASSERT_NE(doc, nullptr);
  EXPECT_EQ(doc->get<std::vector<std::string>>("items"),
            std::vector<std::string>{val(5)});
  auto pt = store.fetch({"items"}, 3);
  ASSERT_NE(pt, nullptr);
  EXPECT_TRUE(
      pt->values[0].scalar()->Equals(*items->GetScalar(3).ValueOrDie()));
  auto tbl = store.fetch({"items"}, {7, 1, 4, 0, 7});
  ASSERT_NE(tbl, nullptr);
  EXPECT_TRUE(tbl->column(0)->GetScalar(0).ValueOrDie()->Equals(
      *items->GetScalar(7).ValueOrDie()));
  EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
}

TEST_F(BufferPoolStoreTest, ParquetCacheChargesAndOwnsArrayChildren) {
  auto vals = std::make_shared<arrow::StringBuilder>();
  arrow::ListBuilder builder(arrow::default_memory_pool(), vals);
  for (int r = 0; r < 128; ++r) {
    ASSERT_TRUE(builder.Append().ok());
    for (int i = 0; i < 16; ++i)
      ASSERT_TRUE(vals->Append(std::string(64, 'x')).ok());
  }
  auto arr = builder.Finish().ValueOrDie();
  auto tbl = arrow::Table::Make(
      arrow::schema({arrow::field("v", arr->type())}), {arr});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *tbl, 128).ok());
  auto input = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto ctx = ParquetFileContext::make(parquet_path, input).ValueOrDie();
  detail::ParquetBufferLoader loader;
  detail::ParquetBufferPayload payload;
  size_t charged = 0;
  ASSERT_TRUE(loader.load(ctx->buffer_id, payload, charged));
  EXPECT_GE(charged,
            static_cast<size_t>(arrow::util::TotalBufferSize(*payload.arrow)));
  const auto *buf =
      payload.arrow->chunk(0)->data()->child_data.at(0)->buffers.at(2).get();
  auto owned = std::find_if(payload.arrow_refs.begin(),
                            payload.arrow_refs.end(),
                            [buf](const auto &b) { return b.get() == buf; });
  ASSERT_NE(owned, payload.arrow_refs.end());
  std::weak_ptr<arrow::Buffer> weak = *owned;
  payload.arrow.reset();
  EXPECT_FALSE(weak.expired());
  payload.arrow_refs.clear();
  EXPECT_TRUE(weak.expired());
}

#if !defined(_WIN32) && !defined(_WIN64)
TEST_F(BufferPoolStoreTest, OpenedFileSurvivesReplacementAndEviction) {
  ASSERT_TRUE(WriteContextFile(parquet_path, 100).ok());
  auto orig = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(orig->open().ok());
  auto kept = orig->fetch({"value"}, 0);
  ASSERT_NE(kept, nullptr);
  const auto tmp = parquet_path + ".new";
  ASSERT_TRUE(WriteContextFile(tmp, 200).ok());
  std::filesystem::rename(tmp, parquet_path);
  auto repl = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(repl->open().ok());
  EXPECT_EQ(std::static_pointer_cast<arrow::Int64Scalar>(
                orig->fetch({"value"}, 6)->values[0].scalar())
                ->value,
            106);
  EXPECT_EQ(std::static_pointer_cast<arrow::Int64Scalar>(
                repl->fetch({"value"}, 6)->values[0].scalar())
                ->value,
            206);
  auto scan = orig->scan({"value"});
  orig.reset();
  RecycleCache();
  std::shared_ptr<arrow::RecordBatch> batch;
  int64_t rows = 0;
  while (scan->ReadNext(&batch).ok() && batch) {
    auto arr = std::static_pointer_cast<arrow::Int64Array>(batch->column(0));
    for (int64_t r = 0; r < arr->length(); ++r)
      EXPECT_EQ(arr->Value(r), 100 + rows++);
  }
  EXPECT_EQ(rows, 8);
}
#endif

TEST_F(BufferPoolStoreTest, ScanLeaseSharingQuotaAndFallback) {
  RecycleCache();
  arrow::StringBuilder builder;
  for (int i = 0; i < 12; ++i)
    ASSERT_TRUE(builder.Append(std::string(131072, 'a' + i)).ok());
  auto arr = builder.Finish().ValueOrDie();
  auto src = arrow::Table::Make(
      arrow::schema({arrow::field("a", arrow::utf8()),
                     arrow::field("b", arrow::utf8())}),
      {arr, arr});
  const auto path = std::filesystem::absolute(parquet_path).string();
  ASSERT_TRUE(WriteParquetTable(path, *src, 12).ok());
  auto input = arrow::io::ReadableFile::Open(path).ValueOrDie();
  auto ctx = ParquetFileContext::make(path, input).ValueOrDie();
  std::weak_ptr<arrow::Buffer> cached;
  const uint8_t *addr_a = nullptr;
  const uint8_t *addr_b = nullptr;
  {
    auto h0 = ParquetBufferPool::get_instance().acquire_buffer(ctx->buffer_id);
    cached = h0.data()->chunk(0)->data()->buffers[2];
    addr_a = cached.lock()->data();
    auto k1 = ctx->buffer_id;
    k1.column = 1;
    auto h1 = ParquetBufferPool::get_instance().acquire_buffer(k1);
    addr_b = h1.data()->chunk(0)->data()->buffers[2]->data();
  }
  // Concurrent scans of "a" share one lease on ctx; distinct column "b"
  // exceeds the 1/4-pool quota and falls back to an owned copy.
  std::shared_ptr<arrow::RecordBatch> copied;
  std::shared_ptr<arrow::Array> slice;
  {
    std::shared_ptr<arrow::RecordBatch> b0, b1;
    ParquetRecordBatchReader r0({"a"}, src->schema(), ctx, {12});
    ParquetRecordBatchReader r1({"a"}, src->schema(), ctx, {12});
    ParquetRecordBatchReader r2({"b"}, src->schema(), ctx, {12});
    ASSERT_TRUE(r0.ReadNext(&b0).ok());
    ASSERT_TRUE(r1.ReadNext(&b1).ok());
    ASSERT_TRUE(r2.ReadNext(&copied).ok());
    EXPECT_EQ(b0->column(0)->data()->buffers[2]->data(), addr_a);
    EXPECT_EQ(b1->column(0)->data()->buffers[2]->data(), addr_a);
    EXPECT_NE(copied->column(0)->data()->buffers[2]->data(), addr_b);
    EXPECT_EQ(ailego::ExternalCacheTestPeer::lease_count(*ctx), 1u);
    slice = b0->column(0)->Slice(1, 1);
  }
  RecycleCache();
  EXPECT_FALSE(cached.expired());
  EXPECT_EQ(ailego::ExternalCacheTestPeer::lease_count(*ctx), 1u);
  slice.reset();
  RecycleCache();
  EXPECT_TRUE(cached.expired());
  EXPECT_EQ(ailego::ExternalCacheTestPeer::lease_count(*ctx), 0u);
  EXPECT_TRUE(copied->column(0)->Equals(arr));
}

TEST_F(BufferPoolStoreTest, CachedLargeRowGroupSplitsAndRetainsSlices) {
  arrow::StringBuilder vals;
  for (int r = 0; r < 10003; ++r) {
    ASSERT_TRUE((r % 7 == 0 ? vals.AppendNull()
                            : vals.Append(std::string(512, 'x') +
                                          std::to_string(r)))
                    .ok());
  }
  auto src = arrow::Table::Make(
      arrow::schema({arrow::field("v", arrow::utf8())}),
      {vals.Finish().ValueOrDie()});
  ASSERT_TRUE(WriteParquetTable(parquet_path, *src, 10003).ok());
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  {
    auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
    ASSERT_TRUE(store->open().ok());
    auto reader = store->scan({"v"});
    std::shared_ptr<arrow::RecordBatch> batch;
    while (reader->ReadNext(&batch).ok() && batch) {
      EXPECT_LE(batch->num_rows(), 4096);
      batches.push_back(std::move(batch));
    }
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    EXPECT_EQ(batch, nullptr);
  }
  RecycleCache();
  ASSERT_EQ(batches.size(), 3u);
  EXPECT_TRUE(
      arrow::Table::FromRecordBatches(batches).ValueOrDie()->Equals(*src));
}

TEST_F(BufferPoolStoreTest, PointReadsShareColdLoadLimitWithBufferPins) {
  constexpr int kWorkers = 8;
  auto file = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto bytes = file->Read(file->GetSize().ValueOrDie()).ValueOrDie();
  auto barrier = std::make_shared<ColdReadBarrier>();
  std::shared_ptr<arrow::io::RandomAccessFile> input =
      std::make_shared<BlockingReadFile>(
          std::make_shared<arrow::io::BufferReader>(bytes), barrier);
  auto &pool = ParquetBufferPool::get_instance();
  ParquetFileContext hot_file("gate-hot", input);
  auto warm = pool.acquire_buffer(hot_file.buffer_id);
  ASSERT_NE(warm.borrowed_data(), nullptr);
  auto ok_col = [](const arrow::ChunkedArray &c) { return c.length() > 0; };
  barrier->armed = true;
  std::atomic<bool> ok{true};
  std::vector<std::thread> workers;
  for (int i = 0; i < kWorkers; ++i) {
    workers.emplace_back([&, i] {
      ParquetFileContext ctx("gate-cold-" + std::to_string(i), input);
      if (i < 4) {
        if (!pool.read_owned_column(ctx, 0, 0, ok_col, 0)) ok.store(false);
      } else {
        auto h = pool.acquire_buffer(ctx.buffer_id);
        if (!h.borrowed_data() || !ok_col(*h.borrowed_data())) ok.store(false);
      }
    });
  }
  std::unique_lock<std::mutex> lock(barrier->mutex);
  const bool four =
      barrier->cv.wait_for(lock, std::chrono::seconds(5),
                           [&] { return barrier->readers.size() >= 4; });
  std::atomic<bool> hot_done{false};
  std::thread hot([&] {
    auto h = pool.acquire_buffer(hot_file.buffer_id);
    if (!h.borrowed_data() || !pool.read_owned_column(hot_file, 0, 0, ok_col))
      ok.store(false);
    {
      std::lock_guard<std::mutex> hot_lock(barrier->mutex);
      hot_done.store(true);
    }
    barrier->cv.notify_all();
  });
  const bool hot_ok = barrier->cv.wait_for(lock, std::chrono::seconds(1),
                                           [&] { return hot_done.load(); });
  const bool exceeded =
      barrier->cv.wait_for(lock, std::chrono::milliseconds(100),
                           [&] { return barrier->readers.size() > 4; });
  const auto n = barrier->readers.size();
  barrier->released = true;
  lock.unlock();
  barrier->cv.notify_all();
  hot.join();
  for (auto &w : workers) w.join();
  EXPECT_TRUE(four && hot_ok && ok.load());
  EXPECT_FALSE(exceeded);
  EXPECT_EQ(n, 4u);
}

TEST_F(BufferPoolStoreTest, SameKeyWaitersLeaveRoomForAnotherColdLoad) {
  auto file = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto barrier = std::make_shared<ColdReadBarrier>();
  auto blocked = std::make_shared<BlockingReadFile>(file, barrier);
  ParquetFileContext first("blocked", blocked);
  auto bytes = file->ReadAt(0, file->GetSize().ValueOrDie()).ValueOrDie();
  ParquetFileContext other("independent",
                           std::make_shared<arrow::io::BufferReader>(bytes));
  auto &pool = ParquetBufferPool::get_instance();
  barrier->armed = true;
  std::array<std::future<bool>, 4> readers;
  for (auto &r : readers) {
    r = std::async(std::launch::async, [&] {
      return pool.read_owned_column(
          first, 0, 0, [](const arrow::ChunkedArray &d) {
            return d.length() > 0;
          },
          0);
    });
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (ailego::ExternalCacheTestPeer::joined_readers(first.buffer_id) != 3 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  const auto joined =
      ailego::ExternalCacheTestPeer::joined_readers(first.buffer_id);
  auto indep = std::async(std::launch::async, [&] {
    auto h = pool.acquire_buffer(other.buffer_id);
    return h.borrowed_data() != nullptr;
  });
  const auto status = indep.wait_for(std::chrono::seconds(5));
  {
    std::lock_guard<std::mutex> lock(barrier->mutex);
    barrier->released = true;
  }
  barrier->cv.notify_all();
  for (auto &r : readers) EXPECT_TRUE(r.get());
  EXPECT_TRUE(indep.get());
  EXPECT_EQ(joined, 3u);
  EXPECT_EQ(status, std::future_status::ready);
}

TEST_F(BufferPoolStoreTest, IOErrorPropagationAndScanRetry) {
  ASSERT_TRUE(WriteContextFile(parquet_path, 100).ok());
  auto file = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto schema = arrow::schema({arrow::field("value", arrow::int64())});
  using Peer = ailego::ExternalCacheTestPeer;

  // 1) Fetch does not retry an I/O error as an admission miss.
  {
    auto barrier = std::make_shared<ColdReadBarrier>();
    auto input = std::make_shared<BlockingReadFile>(file, barrier);
    std::unique_ptr<parquet::arrow::FileReader> dec;
    auto ctx = ParquetFileContext::make(parquet_path, input, &dec).ValueOrDie();
    auto ok = [](const arrow::ChunkedArray &d) { return d.length() == 4; };
    barrier->calls = 0;
    barrier->fail_on_call = 1;
    EXPECT_FALSE(
        ParquetBufferPool::get_instance().read_owned_column(*ctx, 0, 0, ok, 0));
    EXPECT_EQ(barrier->calls, 1);
    EXPECT_EQ(Peer::active_loads(), 0u);
    EXPECT_TRUE(
        ParquetBufferPool::get_instance().read_owned_column(*ctx, 0, 0, ok, 0));
  }

  // 2) Concurrent scan waiters all receive the single-flight I/O error.
  {
    auto barrier = std::make_shared<ColdReadBarrier>();
    auto input = std::make_shared<BlockingReadFile>(file, barrier);
    std::unique_ptr<parquet::arrow::FileReader> dec;
    auto ctx = ParquetFileContext::make(parquet_path, input, &dec).ValueOrDie();
    barrier->calls = 0;
    barrier->armed = true;
    barrier->hold_first = true;
    barrier->fail_on_call = 1;
    std::array<std::future<bool>, 4> futs;
    for (auto &f : futs) {
      f = std::async(std::launch::async, [&] {
        ParquetRecordBatchReader r({"value"}, schema, ctx, {4, 4});
        std::shared_ptr<arrow::RecordBatch> b;
        return r.ReadNext(&b).IsIOError() && !b;
      });
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (Peer::joined_readers(ctx->buffer_id) != 3 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    {
      std::lock_guard lock(barrier->mutex);
      barrier->released = true;
    }
    barrier->cv.notify_all();
    for (auto &f : futs) EXPECT_TRUE(f.get());
    EXPECT_EQ(barrier->calls, 1);
    EXPECT_EQ(Peer::active_loads(), 0u);
  }

  // 3) Failed ReadNext returns IOError (no throw) and retries same row group.
  {
    auto barrier = std::make_shared<ColdReadBarrier>();
    auto input = std::make_shared<BlockingReadFile>(file, barrier);
    auto ctx = ParquetFileContext::make(parquet_path, input).ValueOrDie();
    ParquetRecordBatchReader r({"value"}, schema, ctx, {4, 4});
    std::shared_ptr<arrow::RecordBatch> b;
    barrier->fail = true;
    arrow::Status st;
    ASSERT_NO_THROW(st = r.ReadNext(&b));
    EXPECT_TRUE(st.IsIOError());
    EXPECT_EQ(b, nullptr);
    EXPECT_EQ(Peer::active_loads(), 0u);
    barrier->fail = false;
    for (int rg = 0; rg < 2; ++rg) {
      ASSERT_TRUE(r.ReadNext(&b).ok() && b);
      EXPECT_EQ(
          std::static_pointer_cast<arrow::Int64Array>(b->column(0))->Value(0),
          100 + rg * 4);
    }
    ASSERT_TRUE(r.ReadNext(&b).ok());
    EXPECT_EQ(b, nullptr);
  }
}

TEST_F(BufferPoolStoreTest, ConcurrentDocReadersSurviveCacheReclamation) {
  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(store->open().ok());
  const std::vector<std::string> cols{GLOBAL_DOC_ID, USER_ID, "name"};
  auto schema = arrow::schema(SelectFields(store->physic_schema(), cols));
  auto exp = store->fetch_doc(cols, schema, 0);
  ASSERT_NE(exp, nullptr);
  std::atomic<bool> go{false};
  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      for (int i = 0; i < 200; ++i) {
        auto d = store->fetch_doc(cols, schema, 0);
        if (!d || d->doc_id() != exp->doc_id() || d->pk() != exp->pk() ||
            d->get<std::string>("name") != exp->get<std::string>("name"))
          bad.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  go.store(true, std::memory_order_release);
  for (int i = 0; i < 32; ++i)
    ailego::BlockEvictionQueue::get_instance().batch_recycle(4096);
  for (auto &t : threads) t.join();
  EXPECT_EQ(bad.load(), 0);
}

TEST_F(BufferPoolStoreTest, SparseSelectionOrderParityAndDuplicates) {
  auto write_paged = [](const std::string &path, const arrow::Table &table,
                        int64_t row_group_size) -> arrow::Status {
    ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::FileOutputStream::Open(path));
    auto props = parquet::WriterProperties::Builder()
                     .disable_dictionary()
                     ->data_pagesize(64 * 1024)
                     ->write_batch_size(16)
                     ->build();
    ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
        table, arrow::default_memory_pool(), out, row_group_size, props));
    return out->Close();
  };

  constexpr int kRows = 2048;
  constexpr int kSelect = 480;
  auto make_value = [](int row) {
    std::string prefix = "r" + std::to_string(row) + "_";
    return prefix +
           std::string(4096 - prefix.size(), static_cast<char>('a' + (row % 26)));
  };

  arrow::StringBuilder builder;
  ASSERT_TRUE(builder.Reserve(kRows).ok());
  for (int i = 0; i < kRows; ++i) {
    ASSERT_TRUE(builder.Append(make_value(i)).ok());
  }
  auto arr = builder.Finish().ValueOrDie();
  auto schema = arrow::schema({arrow::field("label", arrow::utf8())});
  auto tbl = arrow::Table::Make(schema, {arr});
  const std::string path = parquet_path + ".sparse_order.parquet";
  ASSERT_TRUE(write_paged(path, *tbl, kRows).ok());
  auto cleanup = ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });

  std::vector<int> ascending;
  ascending.reserve(kSelect);
  for (int i = 0; i < kSelect; ++i) {
    ascending.push_back(i * 4);
  }
  std::vector<int> descending(ascending.rbegin(), ascending.rend());
  std::vector<int> random_order = ascending;
  std::mt19937 rng(42);
  std::shuffle(random_order.begin(), random_order.end(), rng);
  // Duplicate-heavy request: 240 unique rows repeated twice in scrambled order.
  std::vector<int> duplicates;
  duplicates.reserve(kSelect);
  for (int i = 0; i < kSelect / 2; ++i) {
    duplicates.push_back(ascending[i]);
    duplicates.push_back(ascending[kSelect / 2 - 1 - i]);
  }

  BufferPoolForwardStore store(path);
  ASSERT_TRUE(store.open().ok());
  RecycleCache();

  // Leave 4.5 MiB headroom: full 8 MiB column cannot fit in cache, and
  // double-materializing 480 * 4 KiB = 1.92 MiB (plus builder doubling) would
  // exhaust budget on unordered requests.
  auto &mem = ailego::PoolPayloadBudget::get_instance();
  const size_t avail = mem.available();
  constexpr size_t kHeadroom = (9UL << 19);  // 4.5 MiB
  ASSERT_GT(avail, kHeadroom);
  const size_t pressure = avail - kHeadroom;
  ASSERT_TRUE(mem.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

  auto verify = [&](const std::vector<int> &rows, const char *label) {
    SCOPED_TRACE(label);
    auto res = store.fetch_result({"label"}, rows);
    ASSERT_TRUE(res.ok()) << res.status().ToString();
    ASSERT_EQ((*res)->num_rows(), static_cast<int64_t>(rows.size()));
    auto combined = (*res)->column(0)->chunk(0);
    auto strings = std::static_pointer_cast<arrow::StringArray>(combined);
    for (size_t i = 0; i < rows.size(); ++i) {
      ASSERT_EQ(strings->GetString(static_cast<int64_t>(i)),
                make_value(rows[i]));
    }
  };

  verify(ascending, "ascending");
  verify(descending, "descending");
  verify(random_order, "random");
  verify(duplicates, "duplicates");
  EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
}

TEST_F(BufferPoolStoreTest, SparseSelectionCrossRowGroupAndCrossBlock) {
  auto make_value = [](int block, int row) {
    std::string prefix =
        "b" + std::to_string(block) + "_r" + std::to_string(row) + "_";
    return prefix + std::string(4096 - prefix.size(), 'm');
  };
  auto write_block = [&](int block_id,
                         const std::string &path) -> arrow::Status {
    arrow::StringBuilder builder;
    for (int i = 0; i < 1024; ++i) {
      ARROW_RETURN_NOT_OK(builder.Append(make_value(block_id, i)));
    }
    auto schema = arrow::schema({arrow::field("label", arrow::utf8())});
    ARROW_ASSIGN_OR_RAISE(auto arr, builder.Finish());
    auto tbl = arrow::Table::Make(schema, {arr});
    ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::FileOutputStream::Open(path));
    auto props = parquet::WriterProperties::Builder()
                     .disable_dictionary()
                     ->data_pagesize(64 * 1024)
                     ->write_batch_size(16)
                     ->build();
    // Two 512-row row groups per block.
    ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
        *tbl, arrow::default_memory_pool(), out, 512, props));
    return out->Close();
  };

  const std::string p0 = parquet_path + ".cross_b0.parquet";
  const std::string p1 = parquet_path + ".cross_b1.parquet";
  ASSERT_TRUE(write_block(0, p0).ok());
  ASSERT_TRUE(write_block(1, p1).ok());
  auto cleanup = ailego::ScopeGuard::Make([&] {
    FileHelper::RemoveFile(p0);
    FileHelper::RemoveFile(p1);
  });

  BufferPoolForwardStore s0(p0), s1(p1);
  ASSERT_TRUE(s0.open().ok());
  ASSERT_TRUE(s1.open().ok());
  RecycleCache();

  // Pressure so a single 2 MiB row group does not fit in cache.
  auto &mem = ailego::PoolPayloadBudget::get_instance();
  const size_t avail = mem.available();
  constexpr size_t kHeadroom = 1536UL << 10;  // 1.5 MiB
  ASSERT_GT(avail, kHeadroom);
  const size_t pressure = avail - kHeadroom;
  ASSERT_TRUE(mem.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

  // Interleaved across blocks, across row groups, unordered, with duplicates.
  std::vector<std::pair<int, int>> expected_order = {
      {1, 900}, {0, 800}, {1, 10}, {0, 20},  {1, 900},
      {0, 600}, {1, 512}, {0, 20}, {1, 100}, {0, 1023}};
  BufferPoolForwardStore::FetchBlock fb0{&s0, {}};
  BufferPoolForwardStore::FetchBlock fb1{&s1, {}};
  for (int out = 0; out < static_cast<int>(expected_order.size()); ++out) {
    if (expected_order[out].first == 0) {
      fb0.rows.emplace_back(out, expected_order[out].second);
    } else {
      fb1.rows.emplace_back(out, expected_order[out].second);
    }
  }
  auto res = BufferPoolForwardStore::fetch_blocks_result(
      {"label"}, {fb0, fb1}, static_cast<int>(expected_order.size()));
  ASSERT_TRUE(res.ok()) << res.status().ToString();
  auto strings =
      std::static_pointer_cast<arrow::StringArray>((*res)->column(0)->chunk(0));
  ASSERT_EQ(strings->length(), static_cast<int64_t>(expected_order.size()));
  for (size_t i = 0; i < expected_order.size(); ++i) {
    EXPECT_EQ(strings->GetString(static_cast<int64_t>(i)),
              make_value(expected_order[i].first, expected_order[i].second));
  }
}

TEST_F(BufferPoolStoreTest, SparseSelectionUnrecoverableOomDoesNotRetryDecode) {
  constexpr int kRows = 1024;
  arrow::StringBuilder str_builder;
  arrow::Int64Builder int_builder;
  for (int i = 0; i < kRows; ++i) {
    ASSERT_TRUE(str_builder.Append(std::string(4096, 'z')).ok());
    ASSERT_TRUE(int_builder.Append(i).ok());
  }
  auto schema = arrow::schema({arrow::field("label", arrow::utf8()),
                               arrow::field("id", arrow::int64())});
  auto tbl = arrow::Table::Make(
      schema,
      {str_builder.Finish().ValueOrDie(), int_builder.Finish().ValueOrDie()});
  const std::string path = parquet_path + ".unrecoverable.parquet";
  {
    auto out = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    auto props = parquet::WriterProperties::Builder()
                     .disable_dictionary()
                     ->data_pagesize(64 * 1024)
                     ->write_batch_size(16)
                     ->build();
    ASSERT_TRUE(parquet::arrow::WriteTable(*tbl, arrow::default_memory_pool(),
                                           out, kRows, props)
                    .ok());
    ASSERT_TRUE(out->Close().ok());
  }
  auto cleanup = ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });

  auto raw_file = arrow::io::ReadableFile::Open(path).ValueOrDie();
  std::unique_ptr<parquet::arrow::FileReader> init_reader;
  auto ctx = ParquetFileContext::make(path, raw_file, &init_reader).ValueOrDie();
  init_reader.reset();
  RecycleCache();

  // Case 1: Fixed-width Reserve(target_count) exceeds budget -> fails before
  // decoding any data page at all.
  {
    std::vector<uint64_t> all_rows;
    all_rows.reserve(kRows);
    for (int i = kRows - 1; i >= 0; --i) {
      all_rows.push_back(static_cast<uint64_t>(i));
    }
    auto &mem = ailego::PoolPayloadBudget::get_instance();
    const size_t avail = mem.available();
    constexpr size_t kTinyHeadroom = 24UL << 10;
    ASSERT_GT(avail, kTinyHeadroom);
    const size_t pressure = avail - kTinyHeadroom;
    ASSERT_TRUE(mem.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

    auto *arrow_pool = detail::parquet_memory_pool();
    const int64_t before_total = arrow_pool->total_bytes_allocated();
    auto res =
        ParquetBufferPool::get_instance().read_selected(*ctx, 1, 0, all_rows);
    const int64_t delta = arrow_pool->total_bytes_allocated() - before_total;
    ASSERT_TRUE(res.status().IsOutOfMemory()) << res.status().ToString();
    EXPECT_LT(delta, 32LL << 10);
  }

  // Case 2: String selection of 480 * 4 KiB = 1.92 MiB with 1152 KiB headroom.
  // Decode batches fit, but growing the accumulated result from 512 KiB to
  // 1 MiB cannot fit even with no active decode batch, so read_selected aborts
  // on the first attempt without retrying smaller decode batches.
  {
    class CountingFile final : public arrow::io::RandomAccessFile {
     public:
      explicit CountingFile(std::shared_ptr<arrow::io::RandomAccessFile> inner)
          : inner_(std::move(inner)) {}
      arrow::Status Close() override {
        return inner_->Close();
      }
      bool closed() const override {
        return inner_->closed();
      }
      arrow::Result<int64_t> Tell() const override {
        return inner_->Tell();
      }
      arrow::Status Seek(int64_t pos) override {
        return inner_->Seek(pos);
      }
      arrow::Result<int64_t> GetSize() override {
        return inner_->GetSize();
      }
      arrow::Result<int64_t> Read(int64_t nbytes, void *out) override {
        ARROW_ASSIGN_OR_RAISE(auto n, inner_->Read(nbytes, out));
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        return n;
      }
      arrow::Result<std::shared_ptr<arrow::Buffer>> Read(
          int64_t nbytes) override {
        ARROW_ASSIGN_OR_RAISE(auto buf, inner_->Read(nbytes));
        bytes_read.fetch_add(buf->size(), std::memory_order_relaxed);
        return buf;
      }
      arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes,
                                    void *out) override {
        ARROW_ASSIGN_OR_RAISE(auto n, inner_->ReadAt(pos, nbytes, out));
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        return n;
      }
      arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(
          int64_t pos, int64_t nbytes) override {
        ARROW_ASSIGN_OR_RAISE(auto buf, inner_->ReadAt(pos, nbytes));
        bytes_read.fetch_add(buf->size(), std::memory_order_relaxed);
        return buf;
      }
      std::atomic<int64_t> bytes_read{0};

     private:
      std::shared_ptr<arrow::io::RandomAccessFile> inner_;
    };

    auto counting = std::make_shared<CountingFile>(raw_file);
    std::unique_ptr<parquet::arrow::FileReader> r;
    auto counting_ctx =
        ParquetFileContext::make(path + "#counting", counting, &r).ValueOrDie();
    r.reset();
    counting->bytes_read.store(0, std::memory_order_relaxed);

    std::vector<uint64_t> reverse_rows;
    reverse_rows.reserve(480);
    for (int i = 479; i >= 0; --i) {
      reverse_rows.push_back(static_cast<uint64_t>(i * 2));
    }
    auto &mem = ailego::PoolPayloadBudget::get_instance();
    const size_t avail = mem.available();
    constexpr size_t kHeadroom = 1450UL << 10;
    ASSERT_GT(avail, kHeadroom);
    const size_t pressure = avail - kHeadroom;
    ASSERT_TRUE(mem.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

    auto res = ParquetBufferPool::get_instance().read_selected(
        *counting_ctx, 0, 0, reverse_rows);
    ASSERT_TRUE(res.status().IsOutOfMemory()) << res.status().ToString();
    EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
    // Only the prefix up to the unrecoverable growth (~256 rows = ~1 MiB) is
    // read once; retrying smaller batches would re-read from row 0 multiple
    // times (> 2 MiB).
    EXPECT_LT(counting->bytes_read.load(), 1536LL << 10);
  }

  // Case 3: ARRAY_INT32 (List<Int32>) selection where the child Int32Builder
  // growth (~2 MiB) cannot fit even after releasing the decode stream. Must
  // abort on the first pass instead of retrying smaller decode batches.
  {
    const std::string list_path = parquet_path + ".unrecoverable_list.parquet";
    constexpr int kListRows = 512;
    constexpr int kElemsPerRow = 1024;  // 4 KiB per row -> 2 MiB total
    {
      auto int_builder = std::make_shared<arrow::Int32Builder>();
      arrow::ListBuilder list_builder(arrow::default_memory_pool(),
                                      int_builder);
      for (int r = 0; r < kListRows; ++r) {
        ASSERT_TRUE(list_builder.Append().ok());
        for (int e = 0; e < kElemsPerRow; ++e) {
          ASSERT_TRUE(int_builder->Append(r * kElemsPerRow + e).ok());
        }
      }
      auto list_arr = list_builder.Finish().ValueOrDie();
      auto tbl = arrow::Table::Make(
          arrow::schema({arrow::field("arr", arrow::list(arrow::int32()))}),
          {list_arr});
      auto out = arrow::io::FileOutputStream::Open(list_path).ValueOrDie();
      auto props = parquet::WriterProperties::Builder()
                       .disable_dictionary()
                       ->data_pagesize(64 * 1024)
                       ->write_batch_size(16)
                       ->build();
      ASSERT_TRUE(parquet::arrow::WriteTable(
                      *tbl, arrow::default_memory_pool(), out, kListRows, props)
                      .ok());
      ASSERT_TRUE(out->Close().ok());
    }
    auto list_cleanup =
        ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(list_path); });

    class ListCountingFile final : public arrow::io::RandomAccessFile {
     public:
      explicit ListCountingFile(
          std::shared_ptr<arrow::io::RandomAccessFile> inner)
          : inner_(std::move(inner)) {}
      arrow::Status Close() override {
        return inner_->Close();
      }
      bool closed() const override {
        return inner_->closed();
      }
      arrow::Result<int64_t> Tell() const override {
        return inner_->Tell();
      }
      arrow::Status Seek(int64_t pos) override {
        return inner_->Seek(pos);
      }
      arrow::Result<int64_t> GetSize() override {
        return inner_->GetSize();
      }
      arrow::Result<int64_t> Read(int64_t nbytes, void *out) override {
        ARROW_ASSIGN_OR_RAISE(auto n, inner_->Read(nbytes, out));
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        return n;
      }
      arrow::Result<std::shared_ptr<arrow::Buffer>> Read(
          int64_t nbytes) override {
        ARROW_ASSIGN_OR_RAISE(auto buf, inner_->Read(nbytes));
        bytes_read.fetch_add(buf->size(), std::memory_order_relaxed);
        return buf;
      }
      arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes,
                                    void *out) override {
        ARROW_ASSIGN_OR_RAISE(auto n, inner_->ReadAt(pos, nbytes, out));
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        return n;
      }
      arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(
          int64_t pos, int64_t nbytes) override {
        ARROW_ASSIGN_OR_RAISE(auto buf, inner_->ReadAt(pos, nbytes));
        bytes_read.fetch_add(buf->size(), std::memory_order_relaxed);
        return buf;
      }
      std::atomic<int64_t> bytes_read{0};

     private:
      std::shared_ptr<arrow::io::RandomAccessFile> inner_;
    };

    auto raw = arrow::io::ReadableFile::Open(list_path).ValueOrDie();
    auto counting = std::make_shared<ListCountingFile>(raw);
    std::unique_ptr<parquet::arrow::FileReader> r;
    auto counting_ctx =
        ParquetFileContext::make(list_path + "#counting", counting, &r)
            .ValueOrDie();
    r.reset();
    RecycleCache();
    counting->bytes_read.store(0, std::memory_order_relaxed);

    // Select 400 rows (~1.6 MiB). At row 256 (1 MiB accumulated), Int32Builder
    // attempts to grow to 2 MiB (~2,097,239 B), leaving ~1.7 MiB free under
    // 2.75 MiB headroom even with no active decode batch.
    std::vector<uint64_t> rows;
    rows.reserve(400);
    for (int i = 399; i >= 0; --i) {
      rows.push_back(static_cast<uint64_t>(i));
    }
    auto &mem = ailego::PoolPayloadBudget::get_instance();
    const size_t avail = mem.available();
    constexpr size_t kHeadroom = 2800UL << 10;  // 2.73 MiB
    ASSERT_GT(avail, kHeadroom);
    size_t actual_charged = 0;
    {
      const size_t pressure = avail - kHeadroom;
      ASSERT_TRUE(mem.try_charge_external(pressure));
      auto release =
          ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

      auto res = ParquetBufferPool::get_instance().read_selected(*counting_ctx,
                                                                 0, 0, rows);
      ASSERT_TRUE(res.status().IsOutOfMemory()) << res.status().ToString();
      EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
      actual_charged = detail::last_parquet_allocation_failure_bytes();
      EXPECT_GE(actual_charged,
                ailego::MemoryLimitPool::workspace_buffer_charge((2UL << 20) +
                                                                 1));
      // Single pass reads only the prefix up to the ~1 MiB growth boundary;
      // retrying 64 -> 8 -> 1 would re-read from row 0 three times (> 2.5 MiB).
      EXPECT_LT(counting->bytes_read.load(), 1536LL << 10);
    }

    // Measure the exact live budget held at the 256-row 1 MiB growth boundary
    // on this platform's page size so we can place available headroom strictly
    // inside [requested_bytes, actual_charged_bytes).
    size_t live_at_boundary = 0;
    {
      RecycleCache();
      const size_t before_live = mem.available();
      auto int_b =
          std::make_shared<arrow::Int32Builder>(detail::parquet_memory_pool());
      arrow::ListBuilder list_b(detail::parquet_memory_pool(), int_b);
      ASSERT_TRUE(list_b.Reserve(static_cast<int64_t>(rows.size())).ok());
      std::vector<uint64_t, ailego::BudgetedAllocator<uint64_t>> urows(
          rows.size());
      std::vector<size_t, ailego::BudgetedAllocator<size_t>> mapping(
          rows.size());
      for (int r = 0; r < 256; ++r) {
        ASSERT_TRUE(list_b.Append().ok());
        for (int e = 0; e < kElemsPerRow; ++e) {
          ASSERT_TRUE(int_b->Append(e).ok());
        }
      }
      live_at_boundary = before_live - mem.available();
      (void)urows;
      (void)mapping;
    }

    // Dynamic page-alignment boundary: requested_bytes <= available_after_reset
    // < actual_charged_bytes. Must still abort on the first pass.
    {
      RecycleCache();
      counting->bytes_read.store(0, std::memory_order_relaxed);
      const size_t raw_upper = (2UL << 20) + 128;
      ASSERT_GT(actual_charged, raw_upper);
      const size_t boundary_avail = raw_upper + (actual_charged - raw_upper) / 2;
      const size_t boundary_headroom = live_at_boundary + boundary_avail;
      const size_t cur_avail = mem.available();
      ASSERT_GT(cur_avail, boundary_headroom);
      const size_t pressure = cur_avail - boundary_headroom;
      ASSERT_TRUE(mem.try_charge_external(pressure));
      auto release =
          ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

      auto res = ParquetBufferPool::get_instance().read_selected(*counting_ctx,
                                                                 0, 0, rows);
      ASSERT_TRUE(res.status().IsOutOfMemory()) << res.status().ToString();
      EXPECT_EQ(ailego::ExternalCacheTestPeer::active_loads(), 0u);
      EXPECT_LT(counting->bytes_read.load(), 1536LL << 10);
    }

    // Recoverable headroom above actual_charged_bytes: down-batching succeeds
    // and returns all 400 rows in requested order.
    {
      RecycleCache();
      const size_t recoverable_headroom =
          live_at_boundary + actual_charged + (512UL << 10);
      const size_t cur_avail = mem.available();
      ASSERT_GT(cur_avail, recoverable_headroom);
      const size_t pressure = cur_avail - recoverable_headroom;
      ASSERT_TRUE(mem.try_charge_external(pressure));
      auto release =
          ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

      auto res = ParquetBufferPool::get_instance().read_selected(*counting_ctx,
                                                                 0, 0, rows);
      ASSERT_TRUE(res.ok()) << res.status().ToString();
      EXPECT_EQ(res->values->length(), 400);
      EXPECT_EQ(res->request_to_unique.size(), 400u);
      auto list_arr = std::static_pointer_cast<arrow::ListArray>(res->values);
      auto vals =
          std::static_pointer_cast<arrow::Int32Array>(list_arr->values());
      for (size_t i = 0; i < rows.size(); ++i) {
        const size_t u = res->request_to_unique[i];
        const int64_t off = list_arr->value_offset(static_cast<int64_t>(u));
        ASSERT_EQ(list_arr->value_length(static_cast<int64_t>(u)),
                  kElemsPerRow);
        EXPECT_EQ(vals->Value(off),
                  static_cast<int32_t>(rows[i] * kElemsPerRow));
      }
    }
  }
}

TEST_F(BufferPoolStoreTest, MappingReclaimsAcrossMultipleSmallEvictionPasses) {
  // Populate many small evictable column entries (< 1 system page each) so a
  // single reclaim_for_allocation(needed) pass (capped by ceil(needed / page))
  // cannot free enough bytes for a >= 256 KiB workspace mapping.
  constexpr int kCols = 96;
  constexpr int kRows = 512;  // 512 * 8 B = 4 KiB per column (< 16 KiB page).
  arrow::FieldVector fields;
  arrow::ArrayVector arrays;
  fields.reserve(kCols);
  arrays.reserve(kCols);
  for (int c = 0; c < kCols; ++c) {
    fields.push_back(arrow::field("c" + std::to_string(c), arrow::int64()));
    arrow::Int64Builder b;
    ASSERT_TRUE(b.Reserve(kRows).ok());
    for (int r = 0; r < kRows; ++r) {
      ASSERT_TRUE(b.Append(static_cast<int64_t>(c) * 1000 + r).ok());
    }
    arrays.push_back(b.Finish().ValueOrDie());
  }
  const std::string small_path = parquet_path + ".many_small.parquet";
  {
    auto out = arrow::io::FileOutputStream::Open(small_path).ValueOrDie();
    auto props = parquet::WriterProperties::Builder().build();
    auto writer = parquet::arrow::FileWriter::Open(
                      *arrow::schema(fields), arrow::default_memory_pool(), out,
                      props)
                      .ValueOrDie();
    ASSERT_TRUE(writer->WriteTable(*arrow::Table::Make(arrow::schema(fields),
                                                       arrays, kRows))
                    .ok());
    ASSERT_TRUE(writer->Close().ok());
  }
  auto cleanup =
      ailego::ScopeGuard::Make([&] { std::remove(small_path.c_str()); });

  BufferPoolForwardStore store(small_path);
  ASSERT_TRUE(store.open().ok());
  std::vector<std::string> col_names;
  col_names.reserve(kCols);
  for (int c = 0; c < kCols; ++c) col_names.push_back("c" + std::to_string(c));

  RecycleCache();
  // Warm all 96 small 4 KiB columns (~384 KiB evictable across 96 entries).
  {
    auto reader = store.scan(col_names);
    ASSERT_NE(reader, nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_rows(), kRows);
  }

  auto &mem = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kRequestBytes = 288u << 10;  // >= 256 KiB mapping threshold.
  constexpr size_t kInitialHeadroom = 128u << 10;
  const size_t avail = mem.available();
  ASSERT_GT(avail, kInitialHeadroom);
  const size_t charge = avail - kInitialHeadroom;
  ASSERT_TRUE(mem.try_charge_external(charge));
  auto release =
      ailego::ScopeGuard::Make([&] { mem.release_external(charge); });

  auto *arrow_pool = detail::parquet_memory_pool();
  uint8_t *buf = nullptr;
  // Multi-pass reclamation must evict enough 4 KiB entries to satisfy the
  // 288 KiB mapping (including page alignment + WorkspaceBuffer overhead).
  ASSERT_TRUE(arrow_pool->Allocate(kRequestBytes, &buf).ok());
  ASSERT_NE(buf, nullptr);
  arrow_pool->Free(buf, kRequestBytes);

  // With nothing left to evict and insufficient headroom, Allocate must fail
  // finitely with OutOfMemory.
  RecycleCache();
  const size_t avail2 = mem.available();
  ASSERT_GT(avail2, 64u << 10);
  const size_t charge2 = avail2 - (64u << 10);
  ASSERT_TRUE(mem.try_charge_external(charge2));
  auto release2 =
      ailego::ScopeGuard::Make([&] { mem.release_external(charge2); });
  uint8_t *buf2 = nullptr;
  auto oom = arrow_pool->Allocate(kRequestBytes, &buf2);
  EXPECT_TRUE(oom.IsOutOfMemory()) << oom.ToString();
  EXPECT_EQ(buf2, nullptr);
}

TEST_F(BufferPoolStoreTest, ConcurrentFooterRefusalPropagation) {
  // Hold the first loader inside ReadAt briefly so concurrent threads join the
  // exact same FooterCache flight and verify Arrow StatusDetail propagates the
  // fixed footer requirement to every waiter (no TLS reliance).
  class FlightGateFile final : public arrow::io::RandomAccessFile {
   public:
    explicit FlightGateFile(std::shared_ptr<arrow::io::RandomAccessFile> inner)
        : inner_(std::move(inner)) {}
    arrow::Status Close() override {
      return inner_->Close();
    }
    bool closed() const override {
      return inner_->closed();
    }
    arrow::Result<int64_t> Tell() const override {
      return inner_->Tell();
    }
    arrow::Status Seek(int64_t pos) override {
      return inner_->Seek(pos);
    }
    arrow::Result<int64_t> GetSize() override {
      return inner_->GetSize();
    }
    arrow::Result<int64_t> Read(int64_t nbytes, void *out) override {
      return inner_->Read(nbytes, out);
    }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(
        int64_t nbytes) override {
      return inner_->Read(nbytes);
    }
    arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes,
                                  void *out) override {
      if (nbytes == 8) {
        footer_probes.fetch_add(1, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lock(mu);
        entered = true;
        cv.notify_all();
        cv.wait_for(lock, std::chrono::seconds(5), [&] { return release; });
      }
      return inner_->ReadAt(pos, nbytes, out);
    }
    arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(
        int64_t pos, int64_t nbytes) override {
      return inner_->ReadAt(pos, nbytes);
    }
    std::atomic<int> footer_probes{0};
    std::mutex mu;
    std::condition_variable cv;
    bool entered{false};
    bool release{false};

   private:
    std::shared_ptr<arrow::io::RandomAccessFile> inner_;
  };

  auto raw = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto gated = std::make_shared<FlightGateFile>(raw);
  std::unique_ptr<parquet::arrow::FileReader> r;
  {
    std::lock_guard<std::mutex> lock(gated->mu);
    gated->release = true;
  }
  auto ctx =
      ParquetFileContext::make(parquet_path + "#concurrent_footer", gated, &r)
          .ValueOrDie();
  r.reset();
  RecycleCache();
  {
    std::lock_guard<std::mutex> lock(gated->mu);
    gated->entered = false;
    gated->release = false;
  }
  gated->footer_probes.store(0, std::memory_order_relaxed);

  auto &mem = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kHeadroom = 4u << 10;  // Smaller than 8 KiB footer overhead.
  const size_t avail = mem.available();
  ASSERT_GT(avail, kHeadroom);
  const size_t pressure = avail - kHeadroom;
  ASSERT_TRUE(mem.try_charge_external(pressure));
  auto release_mem =
      ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

  constexpr int kThreads = 4;
  std::vector<arrow::Status> statuses(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  // Launch thread 0 first and wait until it is inside the FooterCache load.
  workers.emplace_back([&] {
    auto res = ParquetBufferPool::get_instance().acquire_footer(ctx->buffer_id);
    statuses[0] = res.status();
  });
  {
    std::unique_lock<std::mutex> lock(gated->mu);
    ASSERT_TRUE(gated->cv.wait_for(lock, std::chrono::seconds(5),
                                   [&] { return gated->entered; }));
  }
  // Launch the remaining waiters so they join the in-flight load.
  for (int i = 1; i < kThreads; ++i) {
    workers.emplace_back([&, i] {
      auto res =
          ParquetBufferPool::get_instance().acquire_footer(ctx->buffer_id);
      statuses[i] = res.status();
    });
  }
  // Wait briefly for waiters to enqueue on the shared flight, then release.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    std::lock_guard<std::mutex> lock(gated->mu);
    gated->release = true;
  }
  gated->cv.notify_all();
  for (auto &t : workers) t.join();

  EXPECT_EQ(gated->footer_probes.load(), 1);
  for (int i = 0; i < kThreads; ++i) {
    EXPECT_TRUE(statuses[i].IsOutOfMemory())
        << "thread " << i << ": " << statuses[i].ToString();
    EXPECT_GE(detail::parquet_footer_refusal_bytes(statuses[i]), 8192u)
        << "thread " << i << ": " << statuses[i].ToString();
  }
}

TEST_F(BufferPoolStoreTest, StreamingFooterRefusalDoesNotRetryByBatchSize) {
  class FooterProbeFile final : public arrow::io::RandomAccessFile {
   public:
    explicit FooterProbeFile(
        std::shared_ptr<arrow::io::RandomAccessFile> inner)
        : inner_(std::move(inner)) {}
    arrow::Status Close() override {
      return inner_->Close();
    }
    bool closed() const override {
      return inner_->closed();
    }
    arrow::Result<int64_t> Tell() const override {
      return inner_->Tell();
    }
    arrow::Status Seek(int64_t pos) override {
      return inner_->Seek(pos);
    }
    arrow::Result<int64_t> GetSize() override {
      return inner_->GetSize();
    }
    arrow::Result<int64_t> Read(int64_t nbytes, void *out) override {
      return inner_->Read(nbytes, out);
    }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(
        int64_t nbytes) override {
      return inner_->Read(nbytes);
    }
    arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes,
                                  void *out) override {
      if (nbytes == 8) {
        footer_probes.fetch_add(1, std::memory_order_relaxed);
      }
      return inner_->ReadAt(pos, nbytes, out);
    }
    arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(
        int64_t pos, int64_t nbytes) override {
      return inner_->ReadAt(pos, nbytes);
    }
    std::atomic<int> footer_probes{0};

   private:
    std::shared_ptr<arrow::io::RandomAccessFile> inner_;
  };

  auto raw = arrow::io::ReadableFile::Open(parquet_path).ValueOrDie();
  auto probe_file = std::make_shared<FooterProbeFile>(raw);
  std::unique_ptr<parquet::arrow::FileReader> r;
  auto ctx =
      ParquetFileContext::make(parquet_path + "#stream_footer", probe_file, &r)
          .ValueOrDie();
  std::shared_ptr<arrow::Schema> schema;
  ASSERT_TRUE(r->GetSchema(&schema).ok());
  std::vector<int64_t> rg_rows;
  int64_t total_rows = 0;
  {
    const auto meta_info = r->parquet_reader()->metadata();
    for (int rg = 0; rg < meta_info->num_row_groups(); ++rg) {
      rg_rows.push_back(meta_info->RowGroup(rg)->num_rows());
    }
    total_rows = meta_info->num_rows();
  }
  r.reset();

  // 1. Direct-streaming path (max_stream_rows < kMaxRecordBatchNumRows) must
  // stop after a single footer refusal without retrying 8 -> 1.
  RecycleCache();
  probe_file->footer_probes.store(0, std::memory_order_relaxed);
  {
    auto &mem = ailego::MemoryLimitPool::get_instance();
    constexpr size_t kHeadroom = 4u << 10;
    const size_t avail = mem.available();
    ASSERT_GT(avail, kHeadroom);
    const size_t pressure = avail - kHeadroom;
    ASSERT_TRUE(mem.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

    ParquetRecordBatchReader reader({"id", "name"}, schema, ctx, rg_rows);
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader.read_next(&batch, 8);
    EXPECT_TRUE(status.IsOutOfMemory()) << status.ToString();
    EXPECT_GE(detail::parquet_footer_refusal_bytes(status), 8192u);
    EXPECT_EQ(probe_file->footer_probes.load(), 1);
  }

  // 2. Full-column scan path must also stop after a single footer refusal
  // without falling back to streaming and retrying the footer.
  RecycleCache();
  probe_file->footer_probes.store(0, std::memory_order_relaxed);
  {
    auto &mem = ailego::MemoryLimitPool::get_instance();
    constexpr size_t kHeadroom = 4u << 10;
    const size_t avail = mem.available();
    ASSERT_GT(avail, kHeadroom);
    const size_t pressure = avail - kHeadroom;
    ASSERT_TRUE(mem.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

    ParquetRecordBatchReader reader({"id", "name"}, schema, ctx, rg_rows);
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = reader.ReadNext(&batch);
    EXPECT_TRUE(status.IsOutOfMemory()) << status.ToString();
    EXPECT_GE(detail::parquet_footer_refusal_bytes(status), 8192u);
    EXPECT_EQ(probe_file->footer_probes.load(), 1);
  }

  // 3. Final non-empty row group (even followed by trailing empty row groups)
  // must release reader_'s FooterPin immediately without requiring an extra
  // ReadNext() EOF call so the footer becomes evictable while reader is alive.
  RecycleCache();
  {
    std::vector<int64_t> rg_rows_with_trailing_empty = rg_rows;
    rg_rows_with_trailing_empty.push_back(0);
    ParquetRecordBatchReader reader({"id", "name"}, schema, ctx,
                                    rg_rows_with_trailing_empty);
    int64_t seen_rows = 0;
    std::shared_ptr<arrow::RecordBatch> last_batch;
    while (seen_rows < total_rows) {
      std::shared_ptr<arrow::RecordBatch> batch;
      ASSERT_TRUE(reader.read_next(&batch, 2).ok());
      ASSERT_NE(batch, nullptr);
      seen_rows += batch->num_rows();
      last_batch = std::move(batch);
    }
    EXPECT_EQ(seen_rows, total_rows);
    // Keep both `reader` and `last_batch` alive without calling ReadNext() for
    // EOF; footer must already be unpinned and evictable from FooterCache.
    RecycleCache();
    probe_file->footer_probes.store(0, std::memory_order_relaxed);
    auto meta =
        ParquetBufferPool::get_instance().acquire_footer(ctx->buffer_id);
    ASSERT_TRUE(meta.ok()) << meta.status().ToString();
    EXPECT_EQ(probe_file->footer_probes.load(), 1);
    // Subsequent ReadNext() cleanly signals EOF.
    std::shared_ptr<arrow::RecordBatch> eof;
    ASSERT_TRUE(reader.ReadNext(&eof).ok());
    EXPECT_EQ(eof, nullptr);
  }
}

TEST_F(BufferPoolStoreTest, SingleRowAndMultiKeyFixedFooterRefusalStopsOnce) {
  struct FooterRefusalCounter final : public ailego::Logger {
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char buf[512];
      vsnprintf(buf, sizeof(buf), format, args);
      if (std::string(buf).find("Parquet footer budget refused:") !=
          std::string::npos) {
        ++refusals;
      }
    }
    std::atomic<int> refusals{0};
  };

  auto store = std::make_shared<BufferPoolForwardStore>(parquet_path);
  ASSERT_TRUE(store->open().ok());
  RecycleCache();

  auto counter = std::make_shared<FooterRefusalCounter>();
  auto prev_logger = ailego::LoggerBroker::Register(counter);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  auto restore_logger = ailego::ScopeGuard::Make([&] {
    ailego::LoggerBroker::Register(prev_logger);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  });

  auto &mem = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kHeadroom = 4u << 10;
  const size_t avail = mem.available();
  ASSERT_GT(avail, kHeadroom);
  const size_t pressure = avail - kHeadroom;
  ASSERT_TRUE(mem.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { mem.release_external(pressure); });

  // Single-row fetch_result (ReadRow) must not fall back to read_selected.
  counter->refusals.store(0, std::memory_order_relaxed);
  auto single = store->fetch_result({"id", "name"}, 0);
  EXPECT_TRUE(single.status().IsOutOfMemory()) << single.status().ToString();
  EXPECT_GE(detail::parquet_footer_refusal_bytes(single.status()), 8192u);
  EXPECT_EQ(counter->refusals.load(), 1);

  // Multi-row fetch_result (GatherColumn/GatherColumnArray) must also stop
  // after a single footer refusal without retrying read_selected.
  counter->refusals.store(0, std::memory_order_relaxed);
  auto batch = store->fetch_result({"id", "name"}, {0, 1, 2, 3, 4});
  EXPECT_TRUE(batch.status().IsOutOfMemory()) << batch.status().ToString();
  EXPECT_GE(detail::parquet_footer_refusal_bytes(batch.status()), 8192u);
  EXPECT_EQ(counter->refusals.load(), 1);
}

TEST_F(BufferPoolStoreTest, ReclaimParquetBudgetUsesSingleSnapshotNoOverEvict) {
  // Warm 96 small INT32 columns into ParquetBufferPool, then verify
  // reclaim_parquet_budget() uses a single budget.available() snapshot per pass
  // so a concurrent budget refund never underflows `needed - before` and wipes
  // out all 96 hot entries.
  constexpr int kCols = 96;
  constexpr int kRows = 256;
  arrow::FieldVector fields;
  arrow::ArrayVector arrays;
  fields.reserve(kCols);
  arrays.reserve(kCols);
  std::vector<std::string> col_names;
  col_names.reserve(kCols);
  for (int c = 0; c < kCols; ++c) {
    const std::string name = "c" + std::to_string(c);
    col_names.push_back(name);
    fields.push_back(arrow::field(name, arrow::int32()));
    arrow::Int32Builder b;
    ASSERT_TRUE(b.Reserve(kRows).ok());
    for (int r = 0; r < kRows; ++r) {
      ASSERT_TRUE(b.Append(c * 1000 + r).ok());
    }
    arrays.push_back(b.Finish().ValueOrDie());
  }
  const std::string wide_path = parquet_path + ".reclaim_snapshot.parquet";
  {
    auto out = arrow::io::FileOutputStream::Open(wide_path).ValueOrDie();
    auto props = parquet::WriterProperties::Builder().build();
    auto writer = parquet::arrow::FileWriter::Open(
                      *arrow::schema(fields), arrow::default_memory_pool(), out,
                      props)
                      .ValueOrDie();
    ASSERT_TRUE(writer->WriteTable(*arrow::Table::Make(arrow::schema(fields),
                                                       arrays, kRows))
                    .ok());
    ASSERT_TRUE(writer->Close().ok());
  }
  auto cleanup =
      ailego::ScopeGuard::Make([&] { std::remove(wide_path.c_str()); });

  BufferPoolForwardStore store(wide_path);
  ASSERT_TRUE(store.open().ok());
  auto &mem = ailego::MemoryLimitPool::get_instance();

  auto warm_all = [&] {
    RecycleCache();
    auto reader = store.scan(col_names);
    ASSERT_NE(reader, nullptr);
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_rows(), kRows);
  };

  // 1. When available() already satisfies `needed`, reclaim_parquet_budget must
  // perform zero evictions and preserve all hot cache entries.
  warm_all();
  const size_t used_before = mem.used();
  ASSERT_GT(mem.available(), 64u << 10);
  detail::reclaim_parquet_budget(48u << 10);
  EXPECT_EQ(mem.used(), used_before);

  // 2. Concurrent refund race: repeatedly hold headroom just below `needed`
  // (48 KiB) while a helper thread refunds the reservation right as
  // reclaim_parquet_budget(48 KiB) runs. Even across 32 races, a single pass
  // requesting <= 48 KiB can at most evict ceil(48 KiB / page) <= 12 entries,
  // never underflowing to ~SIZE_MAX and wiping all 96 entries.
  constexpr size_t kNeeded = 48u << 10;
  constexpr size_t kTight = 32u << 10;
  for (int iter = 0; iter < 32; ++iter) {
    warm_all();
    const size_t warm_used = mem.used();
    const size_t avail = mem.available();
    ASSERT_GT(avail, kTight);
    const size_t pressure = avail - kTight;
    ASSERT_TRUE(mem.try_charge_external(pressure));
    std::atomic<bool> go{false};
    std::thread refunder([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      mem.release_external(pressure);
    });
    go.store(true, std::memory_order_release);
    detail::reclaim_parquet_budget(kNeeded);
    refunder.join();

    // At least half of the 96 cached columns (~96 KiB+) must survive (an
    // underflowed reclaim_for_allocation(~UINT64_MAX) would wipe all 96).
    const size_t surviving = mem.used();
    EXPECT_GT(surviving, warm_used / 2)
        << "iter=" << iter << " warm_used=" << warm_used
        << " surviving=" << surviving;
  }

  // Verify data remains completely intact after reclamation.
  auto tbl = store.fetch_result({"c0", "c95"}, {0, kRows - 1});
  ASSERT_TRUE(tbl.ok()) << tbl.status().ToString();
  ASSERT_EQ((*tbl)->num_rows(), 2);
  auto c0 =
      std::static_pointer_cast<arrow::Int32Array>((*tbl)->column(0)->chunk(0));
  auto c95 =
      std::static_pointer_cast<arrow::Int32Array>((*tbl)->column(1)->chunk(0));
  EXPECT_EQ(c0->Value(0), 0);
  EXPECT_EQ(c0->Value(1), kRows - 1);
  EXPECT_EQ(c95->Value(0), 95 * 1000);
  EXPECT_EQ(c95->Value(1), 95 * 1000 + kRows - 1);
}
