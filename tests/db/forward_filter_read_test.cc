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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <arrow/compute/api.h>
#include <arrow/util/byte_size.h>
#include <gtest/gtest.h>
#include <zvec/db/config.h>
#include "db/common/file_helper.h"
#include "db/index/column/vector_column/engine_helper.hpp"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/group_key_reader.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/executor/scalar_scan.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "db/sqlengine/planner/op_register.h"
#include "db/sqlengine/planner/ops/contain_op.h"
#include "index/utils/utils.h"
#include "sqlengine/mock_segment.h"

namespace zvec::test {
namespace cp = arrow::compute;

namespace {
class CaptureBarrier final : public ailego::Logger {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  void log(int, const char *, int, const char *format, va_list) override {
    if (!std::strstr(format, "Forward read captured:")) return;
    std::unique_lock<std::mutex> lock(mutex_);
    ++entered_;
    cv_.notify_all();
    cv_.wait(lock, [&] { return released_; });
  }
  bool wait_entered(size_t count = 1) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(10),
                        [&] { return entered_ >= count; });
  }
  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  size_t entered_{0};
  bool released_{false};
};

arrow::Status EnsureContainOpRegistered() {
  static const arrow::Status status = []() {
    auto init = cp::Initialize();
    if (!init.ok()) {
      return init;
    }
    auto reg = sqlengine::OpRegister::register_ops();
    if (reg.ok() || reg.IsKeyError()) {
      return arrow::Status::OK();
    }
    return reg;
  }();
  return status;
}

thread_local std::vector<int64_t> *g_recorded_bf_batch_sizes = nullptr;

arrow::Status RecordBfBatchEval(cp::KernelContext *ctx,
                                const cp::ExecSpan &batch,
                                cp::ExecResult *out) {
  if (g_recorded_bf_batch_sizes) {
    g_recorded_bf_batch_sizes->push_back(batch.length);
  }
  arrow::BooleanBuilder builder(ctx->memory_pool());
  ARROW_RETURN_NOT_OK(builder.Reserve(batch.length));
  for (int64_t i = 0; i < batch.length; ++i) {
    builder.UnsafeAppend((i % 2) == 0);
  }
  std::shared_ptr<arrow::Array> arr;
  ARROW_RETURN_NOT_OK(builder.Finish(&arr));
  out->value = std::move(arr->data());
  return arrow::Status::OK();
}

arrow::Status EnsureTestRecordBfBatchOpRegistered() {
  static const arrow::Status status = []() {
    auto init = EnsureContainOpRegistered();
    if (!init.ok()) {
      return init;
    }
    auto func = std::make_shared<cp::ScalarFunction>(
        "test_record_bf_batch", cp::Arity::Unary(), cp::FunctionDoc::Empty());
    for (const auto &type :
         {arrow::list(arrow::boolean()), arrow::list(arrow::utf8())}) {
      cp::ScalarKernel kernel({type}, arrow::boolean(), RecordBfBatchEval);
      kernel.mem_allocation = cp::MemAllocation::NO_PREALLOCATE;
      kernel.null_handling = cp::NullHandling::COMPUTED_NO_PREALLOCATE;
      ARROW_RETURN_NOT_OK(func->AddKernel(std::move(kernel)));
    }
    auto reg = cp::GetFunctionRegistry()->AddFunction(std::move(func));
    if (reg.ok() || reg.IsKeyError()) {
      return arrow::Status::OK();
    }
    return reg;
  }();
  return status;
}
}  // namespace

class ForwardFilterReadTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
    ailego::MemoryLimitPool::get_instance().init(MIN_MEMORY_LIMIT_BYTES);
    ASSERT_TRUE(cp::Initialize().ok());

    // Keep the path relative so the IPC store exercises the mmap path.
    static std::atomic<uint64_t> sequence{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch();
    const auto path = "./forward_filter_read_" + std::to_string(stamp.count()) +
                      "_" + std::to_string(sequence.fetch_add(1));
    std::error_code error;
    ASSERT_TRUE(std::filesystem::create_directory(path, error))
        << path << ": " << error.message();
    path_ = path;

    schema_ = std::make_shared<CollectionSchema>("forward_reader");
    const std::vector<std::pair<std::string, DataType>> fields = {
        {"i32", DataType::INT32},        {"i64", DataType::INT64},
        {"u32", DataType::UINT32},       {"u64", DataType::UINT64},
        {"f32", DataType::FLOAT},        {"f64", DataType::DOUBLE},
        {"text", DataType::STRING},      {"flag", DataType::BOOL},
        {"items", DataType::ARRAY_INT32}};
    for (const auto &[name, type] : fields) {
      schema_->add_field(std::make_shared<FieldSchema>(name, type, true));
    }
    id_map_ = IDMap::CreateAndOpen(
        "forward_reader", FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0),
        true, false);
    ASSERT_NE(id_map_, nullptr);
    deletes_ = std::make_shared<DeleteStore>("forward_reader");
    Version version;
    version.set_schema(*schema_);
    version.set_enable_mmap(GetParam());
    auto vm = VersionManager::Create(path_, version);
    ASSERT_TRUE(vm.has_value()) << vm.error().message();
    versions_ = vm.value();
    options_.enable_mmap_ = GetParam();
    options_.max_buffer_size_ = 16 * 1024;
  }

  void TearDown() override {
    segment_.reset();
    versions_.reset();
    deletes_.reset();
    id_map_.reset();
    if (!path_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(path_, error);
#ifdef _WIN32
      // A transient file lock can delay cleanup after the segment closes.
      for (int retry = 0; error && retry < 5; ++retry) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::filesystem::remove_all(path_, error);
      }
#endif
      EXPECT_FALSE(error) << path_ << ": " << error.message();
    }
  }

  ForwardReadView::Ptr capture(const std::vector<std::string> &columns) {
    auto result = segment_->prepare_forward_read(columns, false);
    EXPECT_TRUE(result.ok()) << result.status().ToString();
    return result.ok() ? std::move(result->view) : nullptr;
  }

  void create(int count = 2053) {
    auto created = Segment::CreateAndOpen(path_, *schema_, 0, 10000, id_map_,
                                          deletes_, versions_, options_);
    ASSERT_TRUE(created.has_value()) << created.error().message();
    segment_ = created.value();
    for (int i = 0; i < count; ++i) {
      auto doc = i % 11 == 0 ? TestHelper::CreateDocNull(i, *schema_)
                             : TestHelper::CreateDoc(i, *schema_);
      if (i % 11 != 0) {
        doc.set<int32_t>("i32",
                         i % 2 ? std::numeric_limits<int32_t>::min() : i);
        doc.set<int64_t>("i64",
                         i % 2 ? std::numeric_limits<int64_t>::min() : i);
        doc.set<uint32_t>("u32", std::numeric_limits<uint32_t>::max() - i);
        doc.set<uint64_t>("u64", std::numeric_limits<uint64_t>::max() - i);
        doc.set<float>("f32",
                       i % 2 ? -0.0f : std::numeric_limits<float>::max());
        doc.set<double>("f64",
                        i % 2 ? -0.0 : std::numeric_limits<double>::max());
      }
      ASSERT_TRUE(segment_->insert(doc).ok());
    }
  }

  void reopen_persisted(bool dump = true) {
    if (dump) {
      ASSERT_TRUE(segment_->dump().ok());
      segment_->remove_writing_forward_block();
    }
    auto meta = *segment_->meta();
    segment_.reset();
    auto options = options_;
    options.read_only_ = true;
    auto opened = Segment::Open(path_, *schema_, meta, id_map_, deletes_,
                                versions_, options);
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    segment_ = opened.value();
  }

  static bool uses_view(const sqlengine::DocFilter &filter) {
    return filter.forward_view_ != nullptr;
  }

  static bool uses_row_interpreter(const sqlengine::DocFilter &filter) {
    return filter.interpreted_predicate_ != nullptr;
  }

  static row_interpreter::ColumnBinding::Ptr bound_column(
      const sqlengine::DocFilter &filter, const std::string &name) {
    const auto &table = filter.interpreted_predicate_->table();
    const auto index = table->schema()->GetFieldIndex(name);
    return index < 0 ? nullptr : table->column(index);
  }

  static std::unique_ptr<row_interpreter::CompiledPredicate> take_predicate(
      sqlengine::DocFilter &filter) {
    return std::move(filter.interpreted_predicate_);
  }

  static void replace_expression(sqlengine::DocFilter &filter,
                                 cp::Expression expression) {
    filter.forward_filter_expr_ =
        std::make_unique<cp::Expression>(std::move(expression));
  }

  static void simulate_missing_view_row(sqlengine::DocFilter &filter) {
    // Let the bounds check pass for a row that read_row cannot supply.
    filter.interpreted_predicate_.reset();
    ++filter.forward_rows_;
  }

  std::unique_ptr<sqlengine::DocFilter> filter(
      const std::vector<std::string> &columns, cp::Expression expression) {
    static const FieldSchema kLocalRowId(LOCAL_ROW_ID, DataType::UINT64);
    auto info = std::make_shared<sqlengine::QueryInfo>();
    for (const auto &column : columns) {
      const auto *field =
          column == LOCAL_ROW_ID ? &kLocalRowId : schema_->get_field(column);
      info->add_forward_filter_schema_ptr(column, field);
    }
    return std::make_unique<sqlengine::DocFilter>(
        segment_, info, std::make_unique<cp::Expression>(expression),
        sqlengine::ForwardFilterMode::kPerCandidate);
  }

  static ForwardReadView::Ptr make_owned_view(TablePtr table) {
    return ForwardReadView::Make(std::move(table));
  }

  static arrow::Result<std::unique_ptr<row_interpreter::CompiledPredicate>>
  try_compile_row_predicate(const cp::Expression &bound,
                            const ForwardReadView &view) {
    return sqlengine::DocFilter::TryCompileRowPredicate(bound, view);
  }

  // The view's physical columns as a table (virtual columns excluded).
  static TablePtr view_table(const ForwardReadView &view) {
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    for (int i = 0; i < view.num_columns(); ++i) {
      columns.push_back(view.column(i)->data());
    }
    return arrow::Table::Make(view.schema(), columns, view.num_rows());
  }

  // Reads a non-null value through the raw spans, as a compiled evaluator
  // would, without touching any Arrow object.
  static std::string raw_value(const ForwardColumn &column, uint64_t row) {
    const auto location = column.locate(row);
    EXPECT_TRUE(location.has_value());
    if (!location) return {};
    const auto &span = column.spans().at(location->chunk_index);
    const int64_t i = span.offset + location->offset;
    if (span.validity && !arrow::bit_util::GetBit(span.validity, i)) {
      return "null";
    }
    switch (column.layout()) {
      case ForwardColumn::Layout::kBitmap:
        return arrow::bit_util::GetBit(span.values, i) ? "true" : "false";
      case ForwardColumn::Layout::kBinary: {
        const auto *offsets = reinterpret_cast<const int32_t *>(span.offsets);
        return std::string(
            reinterpret_cast<const char *>(span.values) + offsets[i],
            offsets[i + 1] - offsets[i]);
      }
      case ForwardColumn::Layout::kLargeBinary: {
        const auto *offsets = reinterpret_cast<const int64_t *>(span.offsets);
        return std::string(
            reinterpret_cast<const char *>(span.values) + offsets[i],
            offsets[i + 1] - offsets[i]);
      }
      case ForwardColumn::Layout::kFixedWidth:
        if (column.type()->id() == arrow::Type::INT32) {
          return std::to_string(
              reinterpret_cast<const int32_t *>(span.values)[i]);
        }
        if (column.type()->id() == arrow::Type::INT64) {
          return std::to_string(
              reinterpret_cast<const int64_t *>(span.values)[i]);
        }
        break;
      default:
        break;
    }
    ADD_FAILURE() << "unsupported layout in test";
    return {};
  }

  void expect_independent_chunk_boundaries(bool skewed);

  std::string path_;
  CollectionSchema::Ptr schema_;
  IDMap::Ptr id_map_;
  DeleteStore::Ptr deletes_;
  VersionManager::Ptr versions_;
  SegmentOptions options_{};
  Segment::Ptr segment_;
};

class IpcForwardFilterReadTest : public ForwardFilterReadTest {};

TEST_P(IpcForwardFilterReadTest, ConstantPredicateView) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto constant = capture({});
  ASSERT_NE(constant, nullptr);
  EXPECT_EQ(constant->num_rows(), 24);
  EXPECT_EQ(constant->read_row(0)->values.size(), 0u);
}

TEST_P(IpcForwardFilterReadTest, InvalidDeleteMetadataKeepsLiveFilter) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  deletes_->mark_deleted(10023);
  auto check = [&] {
    ASSERT_NO_FATAL_FAILURE(reopen_persisted(false));
    auto state = segment_->prepare_forward_read({}, true);
    ASSERT_TRUE(state.ok()) << state.status().ToString();
    ASSERT_NE(state->deletion_filter, nullptr);
    EXPECT_FALSE(state->deletion_filter->range_is_clean());
    EXPECT_TRUE(state->deletion_filter->is_filtered(23));
  };

  // There is no hole in the physical IDs that could explain this tombstone.
  segment_->meta()->set_compacted_deletes(1);
  ASSERT_NO_FATAL_FAILURE(check());
  // A narrower manifest range would miss the deleted last row entirely.
  segment_->meta()->set_compacted_deletes(0);
  for (auto &block : segment_->meta()->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) block.set_max_doc_id(10022);
  }
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_P(IpcForwardFilterReadTest, SealedViewIsReusedAcrossQueriesAndDeletes) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  // Activate the existing live deletion filter before preparing queries.
  ASSERT_TRUE(segment_->Delete(uint64_t{10023}).ok());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto first = capture({"i32"});
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(capture({"i32"})->column(0), first->column(0));
  auto equals = filter({"i32"}, cp::call("equal", {cp::field_ref("i32"),
                                                   cp::literal(int32_t{2})}));
  auto greater = filter(
      {"i32"},
      cp::call("greater", {cp::field_ref("i32"), cp::literal(int32_t{2})}));
  ASSERT_TRUE(equals->compute_filter().ok());
  ASSERT_TRUE(greater->compute_filter().ok());
  EXPECT_FALSE(equals->is_filtered(2));
  EXPECT_TRUE(greater->is_filtered(2));
  EXPECT_FALSE(greater->is_filtered(4));
  EXPECT_EQ(capture({"i32"})->column(0), first->column(0));

  // Sealed scalar data does not change when the live delete mask changes.
  // Collection writes update this shared mask through the writing segment.
  deletes_->mark_deleted(uint64_t{10002});
  EXPECT_TRUE(equals->is_filtered(2));
  EXPECT_EQ(capture({"i32"})->column(0), first->column(0));
  EXPECT_EQ(first->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value,
            2);
}

TEST_P(IpcForwardFilterReadTest, ColumnsAreSharedAcrossProjections) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto first = capture({"text", "i32"});
  ASSERT_NE(first, nullptr);
  auto text = std::weak_ptr<const ForwardColumn>(first->column(0));
  auto i32 = std::weak_ptr<const ForwardColumn>(first->column(1));
  first.reset();
  // The segment, not the query, owns built columns.
  EXPECT_FALSE(text.expired());
  EXPECT_FALSE(i32.expired());
  // Another order, a subset and a superset compose the same columns; only
  // the genuinely new column is built.
  auto second = capture({"i32", "text"});
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->column(0), i32.lock());
  EXPECT_EQ(second->column(1), text.lock());
  auto subset = capture({"i32"});
  ASSERT_NE(subset, nullptr);
  EXPECT_EQ(subset->column(0), i32.lock());
  auto superset = capture({"i64", "text", "i32"});
  ASSERT_NE(superset, nullptr);
  EXPECT_EQ(superset->column(1), text.lock());
  EXPECT_EQ(superset->column(2), i32.lock());
  EXPECT_EQ(capture({"i64"})->column(0), superset->column(0));

  // Each view keeps its own column order and schema.
  auto expected = segment_->fetch({"i32", "text"}, 2).ValueOrDie();
  auto row = second->read_row(2);
  ASSERT_NE(row, nullptr);
  ASSERT_NE(expected, nullptr);
  EXPECT_EQ(row->ToString(), expected->ToString());
  EXPECT_EQ(second->schema()->field(0)->name(), "i32");
  EXPECT_EQ(superset->schema()->field(0)->name(), "i64");

  auto constant = capture({});
  ASSERT_NE(constant, nullptr);
  EXPECT_EQ(constant->num_columns(), 0);
  // A failed projection leaves published columns available.
  EXPECT_FALSE(segment_->prepare_forward_read({"i32", "missing"}, false).ok());
  EXPECT_EQ(capture({"i32"})->column(0), i32.lock());
  EXPECT_EQ(second->read_row(2)->ToString(), expected->ToString());
}

TEST_P(IpcForwardFilterReadTest, RowIdIsVirtualAndCopiesNoData) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const auto bytes = arrow::default_memory_pool()->bytes_allocated();
  auto view = capture({LOCAL_ROW_ID, "i32"});
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(arrow::default_memory_pool()->bytes_allocated(), bytes);
  EXPECT_EQ(view->column(0)->layout(), ForwardColumn::Layout::kRowId);
  EXPECT_EQ(view->column(0)->data(), nullptr);
  EXPECT_EQ(capture({LOCAL_ROW_ID})->column(0), view->column(0));
  EXPECT_FALSE(view->locate(0, 5).has_value());
  for (uint64_t row : {0u, 5u, 23u}) {
    auto batch = view->read_row(row);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->values[0].scalar_as<arrow::UInt64Scalar>().value, row);
    auto expected = segment_->fetch({LOCAL_ROW_ID, "i32"}, row).ValueOrDie();
    ASSERT_NE(expected, nullptr);
    EXPECT_TRUE(batch->values[1].Equals(expected->values[1]));
  }
  EXPECT_EQ(view->read_row(24), nullptr);
}

TEST_P(IpcForwardFilterReadTest, RawSpansMatchArrowValues) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto view = capture({"i32", "i64", "flag", "text", "items"});
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view->column(0)->layout(), ForwardColumn::Layout::kFixedWidth);
  EXPECT_EQ(view->column(0)->byte_width(), 4);
  EXPECT_EQ(view->column(1)->byte_width(), 8);
  EXPECT_EQ(view->column(2)->layout(), ForwardColumn::Layout::kBitmap);
  EXPECT_EQ(view->column(3)->layout(), ForwardColumn::Layout::kBinary);
  // Nested values stay Arrow-only: chunks are located, but no raw spans.
  EXPECT_EQ(view->column(4)->layout(), ForwardColumn::Layout::kOpaque);
  EXPECT_TRUE(view->column(4)->spans().empty());
  EXPECT_FALSE(view->column(4)->arrays().empty());
  for (int c = 0; c < 4; ++c) {
    const auto &column = *view->column(c);
    ASSERT_EQ(column.spans().size(), column.arrays().size());
    ASSERT_EQ(column.spans().size(), column.chunk_ends().size());
    EXPECT_EQ(column.chunk_ends().back(), view->num_rows());
  }
  for (uint64_t row = 0; row < static_cast<uint64_t>(view->num_rows()); ++row) {
    for (int c = 0; c < 4; ++c) {
      auto scalar = view->column(c)->scalar(row);
      ASSERT_TRUE(scalar.ok());
      const auto expected =
          (*scalar)->is_valid ? (*scalar)->ToString() : "null";
      ASSERT_EQ(raw_value(*view->column(c), row), expected)
          << "row " << row << " column " << c;
    }
  }
}

TEST_P(IpcForwardFilterReadTest, IncompleteBlockFallsBackToLockedFetch) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  auto good = std::make_shared<SegmentMeta>(*segment_->meta());
  auto bad = std::make_shared<SegmentMeta>(*good);
  auto &blocks = bad->persisted_blocks();
  const auto block = std::find_if(
      blocks.begin(), blocks.end(),
      [](const BlockMeta &b) { return b.type() == BlockType::SCALAR; });
  ASSERT_NE(block, blocks.end());
  block->set_doc_count(block->doc_count() + 1);
  segment_.reset();
  auto options = options_;
  options.read_only_ = true;
  // The read state is an optimization; it never makes a segment unopenable.
  auto opened = Segment::Open(path_, *schema_, *bad, id_map_, deletes_,
                              versions_, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  segment_ = opened.value();
  auto state = segment_->prepare_forward_read({"i32"}, false);
  ASSERT_TRUE(state.ok()) << state.status().ToString();
  EXPECT_EQ(state->view, nullptr);

  // A reload whose state cannot be prepared still succeeds, and a later
  // reload with consistent metadata restores the sealed view.
  const std::unordered_map<std::string, VectorColumnIndexer::Ptr> none;
  ASSERT_TRUE(segment_->reload_vector_index(*schema_, good, none, none).ok());
  EXPECT_NE(capture({"i32"}), nullptr);
  ASSERT_TRUE(segment_->reload_scalar_index(*schema_, bad, nullptr).ok());
  state = segment_->prepare_forward_read({"i32"}, false);
  ASSERT_TRUE(state.ok()) << state.status().ToString();
  EXPECT_EQ(state->view, nullptr);
  ASSERT_TRUE(segment_->reload_fts_index(*schema_, good, nullptr).ok());
  EXPECT_NE(capture({"i32"}), nullptr);
}

TEST_P(IpcForwardFilterReadTest, FailedDdlKeepsThePublishedState) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(segment_->add_column(extra, "7", AddColumnOptions()).ok());
  auto before = capture({"i32", "extra"});
  ASSERT_NE(before, nullptr);
  // Fail during staged preparation after writing candidate blocks, and
  // discard a prepared drop before publication.
  EXPECT_FALSE(segment_->add_column(extra, "9", AddColumnOptions()).ok());
  auto conflict = std::make_shared<FieldSchema>("i32", DataType::INT32, true);
  auto alter = segment_->alter_column("extra", conflict, AlterColumnOptions());
  EXPECT_FALSE(alter.ok());
  Segment::PreparedColumnChange prepared;
  ASSERT_TRUE(segment_->drop_column("extra", &prepared).ok());
  prepared = {};
  // Failed or uncommitted DDL leaves the published sealed fast path intact.
  auto view = capture({"i32", "extra"});
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view->column(0), before->column(0));
  EXPECT_EQ(view->column(1), before->column(1));
  auto row = view->read_row(2);
  ASSERT_NE(row, nullptr);
  EXPECT_EQ(row->values[0].scalar_as<arrow::Int32Scalar>().value, 2);
  EXPECT_EQ(row->values[1].scalar_as<arrow::Int32Scalar>().value, 7);
}

TEST_P(IpcForwardFilterReadTest,
       InvalidColumnDoesNotBlockIndependentProjections) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  // Reopen an INT32 column with incompatible schema metadata.
  ASSERT_TRUE(schema_
                  ->alter_field("i32", std::make_shared<FieldSchema>(
                                           "i32", DataType::INT64, true))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted(false));
  EXPECT_FALSE(segment_->prepare_forward_read({"i32"}, false).ok());
  auto view = capture({"text", GLOBAL_DOC_ID});
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view->read_row(2)->values[1].scalar_as<arrow::UInt64Scalar>().value,
            10002u);
}

TEST_P(IpcForwardFilterReadTest, ConcurrentProjectionsSharePublishedColumns) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto existing = capture({"u64"});
  ASSERT_NE(existing, nullptr);
  const std::vector<std::vector<std::string>> projections{
      {"i32", "text"}, {"text", "i32"}, {"i32", "i64"}};
  auto barrier = std::make_shared<CaptureBarrier>();
  auto previous = ailego::LoggerBroker::Register(barrier);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  constexpr int kReaders = 8;
  std::vector<std::future<arrow::Result<Segment::ForwardReadState>>> pending;
  for (int i = 0; i < kReaders; ++i) {
    pending.push_back(std::async(std::launch::async, [&, i] {
      return segment_->prepare_forward_read(projections[i % projections.size()],
                                            false);
    }));
  }
  // Pause all readers after capturing the state, before projecting columns.
  EXPECT_TRUE(barrier->wait_entered(kReaders));
  barrier->release();
  std::vector<arrow::Result<Segment::ForwardReadState>> states;
  for (auto &reader : pending) {
    states.push_back(reader.get());
  }
  ailego::LoggerBroker::Register(previous);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  // Every projection, including the first, uses the columns published at open.
  auto later = capture({"i32", "text", "i64"});
  ASSERT_NE(later, nullptr);
  EXPECT_EQ(capture({"u64"})->column(0), existing->column(0));
  for (int i = 0; i < kReaders; ++i) {
    const auto &state = states[i];
    ASSERT_TRUE(state.ok()) << state.status().ToString();
    ASSERT_NE(state->view, nullptr);
    const auto &projection = projections[i % projections.size()];
    ASSERT_EQ(state->view->num_columns(), projection.size());
    for (size_t c = 0; c < projection.size(); ++c) {
      const int index = later->schema()->GetFieldIndex(projection[c]);
      EXPECT_EQ(state->view->column(c), later->column(index));
      EXPECT_EQ(state->schema->field(c)->name(), projection[c]);
    }
    EXPECT_EQ(state->num_rows, 2053u);
    auto expected = segment_->fetch(projection, 2).ValueOrDie();
    auto row = state->view->read_row(2);
    ASSERT_NE(expected, nullptr);
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->ToString(), expected->ToString());
  }
}

TEST_P(IpcForwardFilterReadTest, DdlReleasesColumnsAndRetainsOldReaders) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto first = capture({"i32"});
  ASSERT_NE(first, nullptr);
  auto weak = std::weak_ptr<const ForwardColumn>(first->column(0));
  ASSERT_TRUE(segment_
                  ->alter_column("i32",
                                 std::make_shared<FieldSchema>(
                                     "i32", DataType::INT64, true),
                                 AlterColumnOptions())
                  .ok());
  // A reader that captured before the DDL keeps its own owned buffers.
  EXPECT_EQ(first->schema()->field(0)->type()->id(), arrow::Type::INT32);
  EXPECT_EQ(first->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value,
            2);
  first.reset();
  // DDL replaced the segment's state before the next capture.
  EXPECT_TRUE(weak.expired());
  auto replacement = capture({"i32"});
  ASSERT_NE(replacement, nullptr);
  EXPECT_EQ(replacement->schema()->field(0)->type()->id(), arrow::Type::INT64);
  EXPECT_EQ(
      replacement->read_row(2)->values[0].scalar_as<arrow::Int64Scalar>().value,
      2);
  EXPECT_EQ(capture({"i32"})->column(0), replacement->column(0));

  // Dropping the column removes its single-column block file. No segment
  // entry may keep that file mapped; only this explicit reader does.
  auto dropped = std::weak_ptr<const ForwardColumn>(replacement->column(0));
  auto text = std::weak_ptr<const ForwardColumn>(capture({"text"})->column(0));
  ASSERT_TRUE(segment_->drop_column("i32").ok());
  EXPECT_FALSE(segment_->prepare_forward_read({"i32"}, false).ok());
  EXPECT_TRUE(text.expired());  // Unrelated columns are released as well.
  ASSERT_TRUE(segment_
                  ->add_column(std::make_shared<FieldSchema>(
                                   "i32", DataType::INT32, true),
                               "42", AddColumnOptions())
                  .ok());
  auto added = capture({"i32"});
  ASSERT_NE(added, nullptr);
  EXPECT_EQ(added->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value,
            42);
  EXPECT_EQ(capture({"i32"})->column(0), added->column(0));
  EXPECT_EQ(
      replacement->read_row(2)->values[0].scalar_as<arrow::Int64Scalar>().value,
      2);  // Earlier queries keep their original owned buffers.
  replacement.reset();
  EXPECT_TRUE(dropped.expired());
}

TEST_P(IpcForwardFilterReadTest, LifecycleChangesReplacePublishedColumns) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const std::unordered_map<std::string, VectorColumnIndexer::Ptr> none;
  const std::vector<std::pair<std::string, std::function<Status()>>>
      invalidations = {
          {"reload_vector_index",
           [&] {
             return segment_->reload_vector_index(*schema_, segment_->meta(),
                                                  none, none);
           }},
          {"reload_scalar_index",
           [&] {
             return segment_->reload_scalar_index(*schema_, segment_->meta(),
                                                  nullptr);
           }},
          {"reload_fts_index",
           [&] {
             return segment_->reload_fts_index(*schema_, segment_->meta(),
                                               nullptr);
           }},
          {"add_column",
           [&] {
             return segment_->add_column(
                 std::make_shared<FieldSchema>("extra", DataType::INT32, true),
                 "7", AddColumnOptions());
           }},
      };
  for (const auto &[name, invalidate] : invalidations) {
    SCOPED_TRACE(name);
    std::weak_ptr<const ForwardColumn> weak;
    {
      auto view = capture({"i32"});
      ASSERT_NE(view, nullptr);
      weak = view->column(0);
    }
    ASSERT_FALSE(weak.expired());  // Only the segment's catalog holds it.
    auto status = invalidate();
    ASSERT_TRUE(status.ok()) << status.message();
    // The writer replaced the state before returning.
    EXPECT_TRUE(weak.expired());
    auto view = capture({"i32"});
    ASSERT_NE(view, nullptr);
    EXPECT_EQ(
        view->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value, 2);
  }
}

TEST_P(IpcForwardFilterReadTest,
       DdlBetweenCaptureAndProjectionKeepsCapturedSchema) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto barrier = std::make_shared<CaptureBarrier>();
  auto previous = ailego::LoggerBroker::Register(barrier);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  auto pending = std::async(std::launch::async, [&] {
    return segment_->prepare_forward_read({"i32"}, false);
  });
  EXPECT_TRUE(barrier->wait_entered());
  auto changing = std::async(std::launch::async, [&] {
    return segment_->alter_column(
        "i32", std::make_shared<FieldSchema>("i32", DataType::INT64, true),
        AlterColumnOptions());
  });
  EXPECT_EQ(changing.wait_for(std::chrono::seconds(10)),
            std::future_status::ready);
  barrier->release();
  auto changed = changing.get();
  auto old = pending.get();
  ailego::LoggerBroker::Register(previous);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  ASSERT_TRUE(changed.ok()) << changed.message();
  ASSERT_TRUE(old.ok()) << old.status().ToString();
  ASSERT_NE(old->view, nullptr);
  EXPECT_EQ(old->view->schema()->field(0)->type()->id(), arrow::Type::INT32);
  auto weak = std::weak_ptr<const ForwardColumn>(old->view->column(0));
  old->view.reset();
  EXPECT_TRUE(weak.expired());  // Only the overlapping query retained it.
  auto current = capture({"i32"});
  ASSERT_NE(current, nullptr);
  EXPECT_EQ(current->schema()->field(0)->type()->id(), arrow::Type::INT64);
  EXPECT_EQ(capture({"i32"})->column(0), current->column(0));
}

TEST_P(IpcForwardFilterReadTest,
       CloseReleasesColumnsWithoutInvalidatingReaders) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto view = capture({"i32"});
  ASSERT_NE(view, nullptr);
  auto weak = std::weak_ptr<const ForwardColumn>(view->column(0));
  ASSERT_TRUE(segment_->destroy().ok());
  EXPECT_FALSE(segment_->prepare_forward_read({"i32"}, false).ok());
  EXPECT_EQ(view->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value,
            2);
  view.reset();
  EXPECT_TRUE(weak.expired());
}

TEST_P(ForwardFilterReadTest, HybridEligibilityAcrossFlushSealAndReopen) {
  options_.max_buffer_size_ = 100 * 1024 * 1024;
  ASSERT_NO_FATAL_FAILURE(create(24));
  auto verify = [&](bool expected_view) {
    const std::vector<std::string> columns{"text", "i32", "items"};
    const auto bytes = arrow::default_memory_pool()->bytes_allocated();
    auto state = segment_->prepare_forward_read(columns, false);
    ASSERT_TRUE(state.ok()) << state.status().ToString();
    EXPECT_EQ(state->view != nullptr, expected_view);
    EXPECT_EQ(state->num_rows, 24u);
    EXPECT_TRUE(state->schema->Equals(
        *segment_->fetch(columns, std::vector<int>{}).ValueOrDie()->schema()));
    // Hybrid preparation never copies the mutable tail or decodes Parquet.
    EXPECT_EQ(arrow::default_memory_pool()->bytes_allocated(), bytes);
    auto candidate = filter({"i32"}, cp::literal(true));
    ASSERT_TRUE(candidate->compute_filter().ok());
    EXPECT_EQ(uses_view(*candidate), expected_view);
    EXPECT_EQ(uses_row_interpreter(*candidate), expected_view);
    EXPECT_FALSE(candidate->is_filtered(2));
    // Only an owning view has a boundary; it holds rows 0..23.
    if (expected_view) EXPECT_TRUE(candidate->is_filtered(24));
  };
  verify(false);
  ASSERT_TRUE(segment_->flush().ok());
  verify(false);  // No live tail, but the writing block can grow again.
  ASSERT_TRUE(segment_->dump().ok());
  verify(false);  // Publication has not yet removed the writing block.
  segment_->remove_writing_forward_block();
  verify(GetParam());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted(false));
  verify(GetParam());  // Reopened segments do not rely on an in-memory flag.
  EXPECT_FALSE(segment_->prepare_forward_read({"missing"}, false).ok());
}

TEST_P(ForwardFilterReadTest, SealingPublishesOwningViews) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  EXPECT_EQ(capture({"i32"}), nullptr);
  ASSERT_TRUE(segment_->dump().ok());
  EXPECT_EQ(capture({"i32"}), nullptr);  // The writing block still exists.
  segment_->remove_writing_forward_block();
  EXPECT_FALSE(segment_->meta()->has_writing_forward_block());
  auto view = capture({"i32"});
  EXPECT_EQ(view != nullptr, GetParam());
  if (view) {
    EXPECT_EQ(
        view->read_row(2)->values[0].scalar_as<arrow::Int32Scalar>().value, 2);
  }
}

TEST_P(ForwardFilterReadTest, LockedDecisionSurvivesSealingAndReadsLive) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  auto expression = cp::call("greater_equal",
                             {cp::field_ref("i32"), cp::literal(int32_t{0})});
  auto candidate = filter({"i32"}, expression);
  auto constant = filter({}, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  ASSERT_TRUE(constant->compute_filter().ok());
  EXPECT_FALSE(uses_view(*candidate));
  auto added = TestHelper::CreateDoc(24, *schema_);
  ASSERT_TRUE(segment_->insert(added).ok());
  ASSERT_TRUE(segment_->flush().ok());
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  EXPECT_FALSE(uses_view(*candidate));
  EXPECT_FALSE(candidate->is_filtered(2));
  EXPECT_TRUE(candidate->is_filtered(1));
  EXPECT_TRUE(candidate->is_filtered(0));
  // Locked fetch reads the live segment: the appended row is evaluated.
  EXPECT_FALSE(candidate->is_filtered(24));
  EXPECT_FALSE(constant->is_filtered(2));
  EXPECT_FALSE(constant->is_filtered(24));
  auto next = filter({"i32"}, expression);
  ASSERT_TRUE(next->compute_filter().ok());
  EXPECT_EQ(uses_view(*next), GetParam());
  EXPECT_FALSE(next->is_filtered(24));
}

TEST_P(ForwardFilterReadTest, HybridPreparationRacesAppendAndFlush) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  std::atomic<bool> start{false};
  auto writer = std::async(std::launch::async, [&] {
    while (!start.load()) std::this_thread::yield();
    for (int i = 24; i < 124; ++i) {
      auto doc = TestHelper::CreateDoc(i, *schema_);
      if (!segment_->insert(doc).ok()) return false;
      if (i % 10 == 0 && !segment_->flush().ok()) return false;
    }
    return true;
  });
  start = true;
  for (int i = 0; i < 100; ++i) {
    auto candidate = filter(
        {"i32"},
        cp::call("equal", {cp::field_ref("i32"), cp::literal(int32_t{2})}));
    ASSERT_TRUE(candidate->compute_filter().ok());
    EXPECT_FALSE(uses_view(*candidate));
    EXPECT_FALSE(candidate->is_filtered(2));
    EXPECT_TRUE(candidate->is_filtered(1));
  }
  EXPECT_TRUE(writer.get());
}

TEST_P(ForwardFilterReadTest, FailedReprepareClearsPreviousReadState) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto candidate = filter({"i32"}, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_view(*candidate), GetParam());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  ASSERT_TRUE(segment_->destroy().ok());
  EXPECT_FALSE(candidate->compute_filter().ok());
  EXPECT_FALSE(uses_view(*candidate));
  EXPECT_FALSE(uses_row_interpreter(*candidate));
  EXPECT_TRUE(candidate->is_filtered(2));
}

TEST_P(ForwardFilterReadTest, MutableLockedReadsSeeAppendsAndDeletes) {
  options_.max_buffer_size_ = 1024 * 1024;
  ASSERT_NO_FATAL_FAILURE(create(97));
  // Seed an unrelated tombstone so the existing live delete filter is active.
  ASSERT_TRUE(segment_->Delete(uint64_t{10096}).ok());
  auto candidate = filter({"i32"}, cp::literal(true));
  auto constant = filter({}, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  ASSERT_TRUE(constant->compute_filter().ok());
  // A writing segment keeps the locked deletion lookup.
  EXPECT_EQ(candidate->deletion_filter(), segment_->get_deletion_filter());
  auto added = TestHelper::CreateDoc(97, *schema_);
  ASSERT_TRUE(segment_->insert(added).ok());
  EXPECT_FALSE(candidate->is_filtered(97));
  EXPECT_FALSE(constant->is_filtered(97));
  EXPECT_FALSE(candidate->is_filtered(1));
  ASSERT_TRUE(segment_->Delete(uint64_t{10001}).ok());
  EXPECT_TRUE(candidate->is_filtered(1));
  ASSERT_TRUE(segment_->flush().ok());
  EXPECT_FALSE(uses_view(*candidate));
  EXPECT_FALSE(candidate->is_filtered(2));
  EXPECT_TRUE(candidate->is_filtered(1));
  EXPECT_FALSE(candidate->is_filtered(97));
  auto next = filter({"i32"}, cp::literal(true));
  ASSERT_TRUE(next->compute_filter().ok());
  EXPECT_FALSE(uses_view(*next));
  EXPECT_FALSE(next->is_filtered(97));
}

TEST_P(IpcForwardFilterReadTest, RetirementBetweenCaptureAndProjection) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const std::vector<std::string> columns{GLOBAL_DOC_ID, "text", "items"};
  std::vector<std::string> expected;
  for (int row = 0; row < 2053; ++row) {
    auto batch = segment_->fetch(columns, row).ValueOrDie();
    ASSERT_NE(batch, nullptr);
    expected.push_back(batch->ToString());
  }
  auto barrier = std::make_shared<CaptureBarrier>();
  auto previous = ailego::LoggerBroker::Register(barrier);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  auto pending = std::async(std::launch::async, [&] {
    return segment_->prepare_forward_read(columns, false);
  });
  EXPECT_TRUE(barrier->wait_entered());
  // Explicit retirement clears the segment's store owners even though the
  // capture still retains the segment. shared_ptr<Segment> alone is not enough.
  auto retiring =
      std::async(std::launch::async, [&] { return segment_->destroy(); });
  EXPECT_EQ(retiring.wait_for(std::chrono::seconds(10)),
            std::future_status::ready);
  barrier->release();
  auto retired = retiring.get();
  auto captured = pending.get();
  ailego::LoggerBroker::Register(previous);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  ASSERT_TRUE(retired.ok()) << retired.message();
  ASSERT_TRUE(captured.ok()) << captured.status().ToString();
  // A new capture cannot use the retired stores; only the earlier retained
  // publication may complete. This distinguishes ownership from live access.
  EXPECT_FALSE(segment_->prepare_forward_read(columns, false).ok());
  auto view = std::move(captured->view);
  ASSERT_NE(view, nullptr);
  segment_.reset();
  for (int row = 0; row < 2053; ++row) {
    auto batch = view->read_row(row);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->ToString(), expected[row]);
  }
}

TEST_P(ForwardFilterReadTest,
       ConcurrentWideMultiSegmentProjectionsReleaseMemory) {
  constexpr int kSegments = 3, kRows = 257, kColumns = 6, kReaders = 4;
  std::vector<std::string> columns{GLOBAL_DOC_ID};
  for (int c = 0; c < kColumns; ++c) {
    auto name = "wide_" + std::to_string(c);
    columns.push_back(name);
    schema_->add_field(std::make_shared<FieldSchema>(name, DataType::STRING));
  }
  auto value = [](int s, int row, int c) {
    return std::to_string(s) + ":" + std::to_string(row) + ":" +
           std::string(1024, static_cast<char>('a' + c));
  };
  options_.max_buffer_size_ = 1024 * 1024;
  std::vector<Segment::Ptr> segments;
  for (int s = 0; s < kSegments; ++s) {
    auto created =
        Segment::CreateAndOpen(path_, *schema_, s, 10000 + s * kRows, id_map_,
                               deletes_, versions_, options_);
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto segment = created.value();
    for (int row = 0; row < kRows; ++row) {
      Doc doc;
      doc.set_pk("wide_" + std::to_string(s) + "_" + std::to_string(row));
      for (int c = 0; c < kColumns; ++c)
        doc.set<std::string>(columns[c + 1], value(s, row, c));
      ASSERT_TRUE(segment->insert(doc).ok());
    }
    ASSERT_TRUE(segment->dump().ok());
    segment->remove_writing_forward_block();
    segments.push_back(std::move(segment));
  }
  using Views = std::vector<ForwardReadView::Ptr>;
  const auto before = arrow::default_memory_pool()->bytes_allocated();
  std::vector<std::future<arrow::Result<Views>>> pending;
  for (int reader = 0; reader < kReaders; ++reader) {
    pending.push_back(
        std::async(std::launch::async, [&]() -> arrow::Result<Views> {
          Views views;
          for (const auto &segment : segments) {
            ARROW_ASSIGN_OR_RAISE(
                auto state, segment->prepare_forward_read(columns, false));
            views.push_back(std::move(state.view));
          }
          return views;
        }));
  }
  std::vector<Views> held;
  for (auto &future : pending) {
    auto captured = future.get();
    ASSERT_TRUE(captured.ok()) << captured.status().ToString();
    held.push_back(captured.MoveValueUnsafe());
  }
  EXPECT_EQ(arrow::default_memory_pool()->bytes_allocated(), before);
  for (const auto &views : held) {
    for (int s = 0; s < kSegments; ++s) {
      ASSERT_EQ(views[s] != nullptr, GetParam());
      if (!views[s]) continue;
      ASSERT_TRUE(view_table(*views[s])->ValidateFull().ok());
      for (int row : {0, 128, kRows - 1}) {
        auto batch = views[s]->read_row(row);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->values[0].scalar_as<arrow::UInt64Scalar>().value,
                  uint64_t{10000} + s * kRows + row);
        for (int c = 0; c < kColumns; ++c)
          EXPECT_EQ(batch->values[c + 1].scalar()->ToString(),
                    value(s, row, c));
      }
    }
  }
  held.clear();
  EXPECT_EQ(arrow::default_memory_pool()->bytes_allocated(), before);
}

TEST_P(ForwardFilterReadTest, EmptySegmentAndMutableTail) {
  options_.max_buffer_size_ = 16 * 1024 * 1024;
  ASSERT_NO_FATAL_FAILURE(create(0));
  auto empty = segment_->prepare_forward_read({"i32"}, false);
  ASSERT_TRUE(empty.ok());
  EXPECT_EQ(empty->view, nullptr);
  EXPECT_EQ(empty->num_rows, 0u);
  auto candidate = filter({"i32"}, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_FALSE(uses_view(*candidate));
  auto doc = TestHelper::CreateDoc(1, *schema_);
  ASSERT_TRUE(segment_->insert(doc).ok());
  EXPECT_FALSE(candidate->is_filtered(0));
  auto next = filter({"i32"}, cp::literal(true));
  ASSERT_TRUE(next->compute_filter().ok());
  EXPECT_FALSE(uses_view(*next));
  EXPECT_FALSE(next->is_filtered(0));
  ASSERT_TRUE(segment_->flush().ok());
  EXPECT_FALSE(candidate->is_filtered(0));
  EXPECT_FALSE(next->is_filtered(0));
  EXPECT_FALSE(uses_view(*next));
}

TEST_P(ForwardFilterReadTest, ReorderedProjectionBoundariesAndOwnedView) {
  create();
  reopen_persisted();
  ASSERT_FALSE(segment_->has_identity_doc_ids());
  ASSERT_GT(segment_->meta()->persisted_blocks().size(), 1u);
  auto columns = schema_->forward_field_names();
  std::reverse(columns.begin(), columns.end());
  auto view = capture(columns);
  ASSERT_EQ(view != nullptr, GetParam());
  if (view) {
    EXPECT_EQ(view->num_rows(), 2053);
    EXPECT_TRUE(view->schema()->Equals(
        *segment_->fetch(columns, std::vector<int>{}).ValueOrDie()->schema()));
    EXPECT_EQ(view->read_row(2053), nullptr);
    EXPECT_EQ(view->read_row(UINT64_MAX), nullptr);
  }
  for (int row = 0; row < 2053; ++row) {
    auto baseline = segment_->fetch(columns, row).ValueOrDie();
    ASSERT_NE(baseline, nullptr) << row;
    ASSERT_EQ(baseline->values.size(), columns.size());
    if (view) {
      auto projected = view->read_row(row);
      ASSERT_NE(projected, nullptr) << row;
      EXPECT_EQ(projected->length, 1);
      ASSERT_EQ(projected->values.size(), columns.size());
      for (size_t c = 0; c < columns.size(); ++c) {
        ASSERT_TRUE(projected->values[c].is_scalar());
        EXPECT_TRUE(baseline->values[c].Equals(projected->values[c]))
            << row << ": " << columns[c];
      }
    }
  }
  EXPECT_FALSE(segment_->fetch(columns, 2053).ok());
  auto weak = std::weak_ptr<Segment>(segment_);
  segment_.reset();
  EXPECT_TRUE(weak.expired());
  if (view) EXPECT_NE(view->read_row(1024), nullptr);
}

TEST_P(ForwardFilterReadTest, ArrowPredicateParityAndGlobalIdDeletes) {
  create();
  // The delete filter maps local row 7 to global ID 10007, not global ID 7.
  ASSERT_TRUE(segment_->Delete(uint64_t{10007}).ok());
  reopen_persisted();
  const auto columns = schema_->forward_field_names();
  arrow::Int32Builder members;
  ASSERT_TRUE(
      members.AppendValues({0, 2, std::numeric_limits<int32_t>::min()}).ok());
  std::shared_ptr<arrow::Array> member_array;
  ASSERT_TRUE(members.Finish(&member_array).ok());
  auto in = cp::call("is_in", {cp::field_ref("i32")},
                     cp::SetLookupOptions(member_array));
  const auto arrow_only = cp::call("is_finite", {cp::field_ref("f32")});
  const auto suffix_like = cp::call("match_like", {cp::field_ref("text")},
                                    cp::MatchSubstringOptions("%10"));
  const auto regex_like = cp::call("match_like", {cp::field_ref("text")},
                                   cp::MatchSubstringOptions("value_1%"));
  const std::vector<cp::Expression> expressions = {
      in,
      cp::call("invert", {in}),
      cp::call("less", {cp::field_ref("i32"), cp::literal(int32_t{0})}),
      cp::call("less", {cp::field_ref("i64"), cp::literal(int64_t{0})}),
      cp::call("greater", {cp::field_ref("u32"), cp::literal(uint32_t{1})}),
      cp::call("greater", {cp::field_ref("u64"), cp::literal(uint64_t{1})}),
      cp::call("equal", {cp::field_ref("f32"), cp::literal(-0.0f)}),
      cp::call("greater", {cp::field_ref("f64"), cp::literal(0.0)}),
      cp::call("equal", {cp::field_ref("text"), cp::literal("value_10")}),
      cp::field_ref("flag"),
      cp::call("is_null", {cp::field_ref("i32")}),
      cp::call("greater",
               {cp::call("list_value_length", {cp::field_ref("items")}),
                cp::literal(int32_t{0})}),
      cp::call("less", {cp::call("cast", {cp::field_ref("i32")},
                                 cp::CastOptions::Safe(arrow::int64())),
                        cp::literal(int64_t{0})}),
      cp::call("and_kleene", {cp::call("less", {cp::field_ref("i32"),
                                                cp::literal(int32_t{0})}),
                              cp::call("invert", {cp::field_ref("flag")})}),
      arrow_only,
      suffix_like,
      regex_like};
  for (const auto &expr : expressions) {
    SCOPED_TRACE(expr.ToString());
    auto candidate = filter(columns, expr);
    auto status = candidate->compute_filter();
    ASSERT_TRUE(status.ok()) << status.message();
    const bool arrow_fallback =
        expr.Equals(arrow_only) || expr.Equals(regex_like);
    EXPECT_EQ(uses_view(*candidate), GetParam());
    EXPECT_EQ(uses_row_interpreter(*candidate), GetParam() && !arrow_fallback);
    auto bound = expr.Bind(
        *segment_->fetch(columns, std::vector<int>{}).ValueOrDie()->schema());
    ASSERT_TRUE(bound.ok());
    for (int row = 0; row < 2053; ++row) {
      auto batch = segment_->fetch(columns, row).ValueOrDie();
      ASSERT_NE(batch, nullptr);
      auto result = cp::ExecuteScalarExpression(*bound, *batch);
      ASSERT_TRUE(result.ok());
      const auto &value = result->scalar_as<arrow::BooleanScalar>();
      EXPECT_EQ(row == 7 || !value.is_valid || !value.value,
                candidate->is_filtered(row))
          << row;
    }
    EXPECT_TRUE(candidate->is_filtered(7));
  }
  auto negative = filter({"i32"}, expressions[2]);
  ASSERT_TRUE(negative->compute_filter().ok());
  EXPECT_FALSE(negative->is_filtered(1));
  EXPECT_TRUE(negative->is_filtered(2));
  EXPECT_TRUE(negative->is_filtered(0));
  EXPECT_TRUE(negative->is_filtered(7));
}

TEST_P(IpcForwardFilterReadTest, ListContainmentFallsBackToArrow) {
  const auto registered = EnsureContainOpRegistered();
  ASSERT_TRUE(registered.ok()) << registered;
  // Row 0 is NULL. The other rows contain {1}, {2}, {3}, or both set members.
  ASSERT_NO_FATAL_FAILURE(create(4));
  auto both = TestHelper::CreateDoc(4, *schema_);
  both.set<std::vector<int32_t>>("items", {1, 2});
  ASSERT_TRUE(segment_->insert(both).ok());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());

  arrow::Int32Builder builder;
  ASSERT_TRUE(builder.AppendValues({1, 2}).ok());
  auto members = builder.Finish();
  ASSERT_TRUE(members.ok());
  const auto positive =
      cp::call("greater", {cp::field_ref("i32"), cp::literal(int32_t{0})});
  for (const auto &name : {sqlengine::kContainAny, sqlengine::kContainAll}) {
    const auto contain = cp::call(
        name, {cp::field_ref("items")},
        sqlengine::ContainOp::Options({*members, DataType::ARRAY_INT32}));
    for (bool with_comparison : {false, true}) {
      auto expression = with_comparison ? cp::and_(positive, contain) : contain;
      SCOPED_TRACE(expression.ToString());
      auto candidate = filter({"items", "i32"}, expression);
      const auto status = candidate->compute_filter();
      ASSERT_TRUE(status.ok()) << status.message();
      ASSERT_TRUE(uses_view(*candidate));
      EXPECT_FALSE(uses_row_interpreter(*candidate));
      for (int row = 0; row < 5; ++row) {
        const bool matches_list = row == 4 || (name == sqlengine::kContainAny &&
                                               (row == 1 || row == 2));
        const bool matches_comparison = row == 2 || row == 4;
        EXPECT_EQ(candidate->is_filtered(row),
                  !(matches_list && (!with_comparison || matches_comparison)))
            << row;
      }
    }
  }
}

TEST_P(ForwardFilterReadTest, ReprepareRejectsInvalidRootsAndRecovers) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto supported =
      cp::call("equal", {cp::field_ref("i32"), cp::literal(int32_t{2})});
  auto candidate = filter({"i32"}, supported);
  for (const auto &invalid : {cp::field_ref("missing"), cp::field_ref("i32"),
                              cp::literal(int32_t{1})}) {
    ASSERT_TRUE(candidate->compute_filter().ok());
    EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
    EXPECT_FALSE(candidate->is_filtered(2));
    replace_expression(*candidate, invalid);
    EXPECT_FALSE(candidate->compute_filter().ok());
    EXPECT_FALSE(uses_row_interpreter(*candidate));
    for (uint64_t row : {0u, 1u, 2u, 23u})
      EXPECT_TRUE(candidate->is_filtered(row));
    replace_expression(*candidate, supported);
  }
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  EXPECT_FALSE(candidate->is_filtered(2));
  EXPECT_TRUE(candidate->is_filtered(4));
}

TEST_P(ForwardFilterReadTest, PartialSupportFallsBackAsAWhole) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const std::vector<std::string> columns{"i32", "f32"};
  const auto supported =
      cp::call("equal", {cp::field_ref("i32"), cp::literal(int32_t{2})});
  const auto unsupported = cp::call("is_finite", {cp::field_ref("f32")});
  auto candidate = filter(columns, supported);
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  for (const auto *op : {"and", "or", "and_kleene", "or_kleene"}) {
    for (bool reverse : {false, true}) {
      const auto expression = cp::call(
          op, reverse ? std::vector<cp::Expression>{unsupported, supported}
                      : std::vector<cp::Expression>{supported, unsupported});
      SCOPED_TRACE(expression.ToString());
      replace_expression(*candidate, expression);
      ASSERT_TRUE(candidate->compute_filter().ok());
      EXPECT_EQ(uses_view(*candidate), GetParam());
      EXPECT_FALSE(uses_row_interpreter(*candidate));
      auto schema =
          segment_->fetch(columns, std::vector<int>{}).ValueOrDie()->schema();
      auto bound = expression.Bind(*schema);
      ASSERT_TRUE(bound.ok());
      for (int row = 0; row < 24; ++row) {
        auto batch = segment_->fetch(columns, row).ValueOrDie();
        ASSERT_NE(batch, nullptr);
        auto result = cp::ExecuteScalarExpression(*bound, *batch);
        ASSERT_TRUE(result.ok());
        const auto &value = result->scalar_as<arrow::BooleanScalar>();
        EXPECT_EQ(candidate->is_filtered(row), !value.is_valid || !value.value);
      }
    }
  }
  replace_expression(*candidate, supported);
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  EXPECT_FALSE(candidate->is_filtered(2));
}

TEST_P(ForwardFilterReadTest, CollidingSetsFallBackToArrow) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  constexpr uint64_t inverse = UINT64_C(0xf1de83e19937733d);
  arrow::UInt64Builder builder;
  for (uint64_t i = 0; i < 65; ++i)
    ASSERT_TRUE(builder.Append(i * inverse).ok());
  ASSERT_TRUE(builder.Append(2).ok());
  auto members = builder.Finish();
  ASSERT_TRUE(members.ok());
  const auto expression = cp::call("is_in", {cp::field_ref(LOCAL_ROW_ID)},
                                   cp::SetLookupOptions(*members));
  auto candidate = filter({LOCAL_ROW_ID}, expression);
  auto status = candidate->compute_filter();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(uses_view(*candidate), GetParam());
  EXPECT_FALSE(uses_row_interpreter(*candidate));
  for (uint64_t row = 0; row < 24; ++row)
    EXPECT_EQ(candidate->is_filtered(row), row != 0 && row != 2) << row;

  // Exceeding the probe budget only falls back for this predicate; later
  // queries on the same column can still compile.
  replace_expression(*candidate, cp::equal(cp::field_ref(LOCAL_ROW_ID),
                                           cp::literal(uint64_t{2})));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  EXPECT_TRUE(candidate->is_filtered(0));
  EXPECT_FALSE(candidate->is_filtered(2));
}

TEST_P(ForwardFilterReadTest, LongLikeSubstringFallsBackAndRecovers) {
  ASSERT_NO_FATAL_FAILURE(create(0));
  const std::string literal = std::string(32, 'a') + "b" + std::string(32, 'a');
  const std::vector<std::string> texts{literal, "x" + literal + "y",
                                       std::string(1024, 'a'), ""};
  for (size_t row = 0; row < texts.size(); ++row) {
    auto doc = TestHelper::CreateDoc(row, *schema_);
    doc.set<std::string>("text", texts[row]);
    ASSERT_TRUE(segment_->insert(doc).ok());
  }
  auto null_doc = TestHelper::CreateDocNull(texts.size(), *schema_);
  ASSERT_TRUE(segment_->insert(null_doc).ok());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const auto expression =
      cp::call("match_like", {cp::field_ref("text")},
               cp::MatchSubstringOptions("%" + literal + "%"));
  auto candidate = filter({"text"}, expression);
  // Cover direct fallback, NULL semantics under NOT, and fallback for the
  // entire boolean expression.
  for (const auto &expr :
       {expression, cp::not_(expression),
        cp::and_(cp::is_valid(cp::field_ref("text")), expression)}) {
    replace_expression(*candidate, expr);
    auto status = candidate->compute_filter();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(uses_view(*candidate), GetParam());
    EXPECT_FALSE(uses_row_interpreter(*candidate));
    auto bound = expr.Bind(
        *segment_->fetch({"text"}, std::vector<int>{}).ValueOrDie()->schema());
    ASSERT_TRUE(bound.ok());
    for (size_t row = 0; row <= texts.size(); ++row) {
      auto batch =
          segment_->fetch({"text"}, static_cast<int>(row)).ValueOrDie();
      ASSERT_NE(batch, nullptr);
      auto result = cp::ExecuteScalarExpression(*bound, *batch);
      ASSERT_TRUE(result.ok());
      const auto &value = result->scalar_as<arrow::BooleanScalar>();
      EXPECT_EQ(candidate->is_filtered(row), !value.is_valid || !value.value)
          << row;
    }
    EXPECT_TRUE(candidate->is_filtered(texts.size()));
  }
  replace_expression(*candidate, cp::call("match_like", {cp::field_ref("text")},
                                          cp::MatchSubstringOptions("%b%")));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*candidate), GetParam());
  for (size_t row = 0; row <= texts.size(); ++row)
    EXPECT_EQ(candidate->is_filtered(row), row >= 2) << row;
}

TEST_P(IpcForwardFilterReadTest, ConcurrentPredicatesBorrowForwardColumns) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto view = capture({"i32"});
  ASSERT_NE(view, nullptr);
  constexpr size_t kReaders = 8;
  const std::vector<std::string> columns{"i32", LOCAL_ROW_ID};
  std::vector<std::unique_ptr<sqlengine::DocFilter>> candidates;
  for (size_t i = 0; i < kReaders; ++i) {
    candidates.push_back(filter(
        columns,
        cp::call(
            "and_kleene",
            {cp::is_valid(cp::field_ref("i32")),
             cp::call("equal", {cp::field_ref(LOCAL_ROW_ID),
                                cp::literal(static_cast<uint64_t>(i + 1))})})));
  }
  std::promise<void> start;
  auto gate = start.get_future().share();
  std::vector<std::future<Status>> pending;
  for (const auto &candidate : candidates) {
    pending.push_back(
        std::async(std::launch::async, [gate, filter = candidate.get()] {
          gate.wait();
          return filter->compute_filter();
        }));
  }
  start.set_value();
  for (size_t i = 0; i < kReaders; ++i) {
    const auto status = pending[i].get();
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(uses_row_interpreter(*candidates[i]));
    const auto column = bound_column(*candidates[i], "i32");
    ASSERT_NE(column, nullptr);
    EXPECT_EQ(&column->chunk_ends(), &view->column(0)->chunk_ends());
    EXPECT_EQ(&column->arrays(), &view->column(0)->arrays());
    EXPECT_EQ(&column->spans(), &view->column(0)->spans());
    EXPECT_EQ(column->data(), view->column(0)->data());
    EXPECT_FALSE(candidates[i]->is_filtered(i + 1));
    EXPECT_TRUE(candidates[i]->is_filtered(i + 2));
  }
  std::weak_ptr<const row_interpreter::ColumnBinding> wrapper =
      bound_column(*candidates.front(), "i32");
  candidates.clear();
  EXPECT_TRUE(wrapper.expired());
  auto later = filter({"i32"}, cp::is_valid(cp::field_ref("i32")));
  ASSERT_TRUE(later->compute_filter().ok());
  ASSERT_TRUE(uses_row_interpreter(*later));
  EXPECT_EQ(&bound_column(*later, "i32")->chunk_ends(),
            &view->column(0)->chunk_ends());
}

TEST_P(IpcForwardFilterReadTest, CompiledPredicateSurvivesRetirementAndDdl) {
  ASSERT_NO_FATAL_FAILURE(create(97));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto candidate =
      filter({"i32"},
             cp::call("less", {cp::field_ref("i32"), cp::literal(int32_t{0})}));
  ASSERT_TRUE(candidate->compute_filter().ok());
  ASSERT_TRUE(uses_row_interpreter(*candidate));
  std::weak_ptr<const row_interpreter::ColumnBinding> old_binding =
      bound_column(*candidate, "i32");
  ASSERT_FALSE(old_binding.expired());
  std::weak_ptr<const ForwardColumn> original_column;
  {
    auto view = capture({"i32"});
    ASSERT_NE(view, nullptr);
    original_column = view->column(0);
  }
  ASSERT_TRUE(segment_
                  ->alter_column("i32",
                                 std::make_shared<FieldSchema>(
                                     "i32", DataType::INT64, true),
                                 AlterColumnOptions())
                  .ok());
  auto replacement =
      filter({"i32"},
             cp::call("less", {cp::field_ref("i32"), cp::literal(int64_t{0})}));
  ASSERT_TRUE(replacement->compute_filter().ok());
  ASSERT_TRUE(uses_row_interpreter(*replacement));
  const auto new_binding = bound_column(*replacement, "i32");
  ASSERT_NE(new_binding, nullptr);
  EXPECT_NE(new_binding, old_binding.lock());
  EXPECT_EQ(new_binding->type()->id(), arrow::Type::INT64);
  EXPECT_EQ(old_binding.lock()->type()->id(), arrow::Type::INT32);
  EXPECT_FALSE(replacement->is_filtered(1));
  EXPECT_TRUE(replacement->is_filtered(2));
  auto predicate = take_predicate(*candidate);
  candidate.reset();
  replacement.reset();
  ASSERT_TRUE(segment_->destroy().ok());
  segment_.reset();
  ASSERT_FALSE(original_column.expired());
  // Only the detached predicate retains the original INT32 snapshot.
  std::vector<std::future<bool>> readers;
  for (int reader = 0; reader < 4; ++reader) {
    readers.push_back(std::async(std::launch::async, [&] {
      for (int repeat = 0; repeat < 20; ++repeat) {
        for (uint64_t row = 0; row < 97; ++row) {
          const bool matches = row % 2 != 0 && row % 11 != 0;
          if (predicate->matches(row) != matches) return false;
        }
      }
      return !predicate->matches(97) && !predicate->matches(-1);
    }));
  }
  for (auto &reader : readers) EXPECT_TRUE(reader.get());
  predicate.reset();
  EXPECT_TRUE(old_binding.expired());
  EXPECT_TRUE(original_column.expired());
}

TEST_P(IpcForwardFilterReadTest, OversizedSetUsesArrow) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  arrow::Int32Builder builder;
  // The interpreter bounds the set cardinality before deduplication.
  ASSERT_TRUE(builder.AppendValues(std::vector<int32_t>(65537, 2)).ok());
  std::shared_ptr<arrow::Array> members;
  ASSERT_TRUE(builder.Finish(&members).ok());
  auto expression =
      cp::call("is_in", {cp::field_ref("i32")}, cp::SetLookupOptions(members));
  auto candidate = filter({"i32"}, std::move(expression));
  auto status = candidate->compute_filter();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(uses_view(*candidate));
  EXPECT_FALSE(uses_row_interpreter(*candidate));
  EXPECT_FALSE(candidate->is_filtered(2));
  EXPECT_TRUE(candidate->is_filtered(4));
  EXPECT_TRUE(candidate->is_filtered(0));
}

void ForwardFilterReadTest::expect_independent_chunk_boundaries(bool skewed) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  auto meta = *segment_->meta();
  segment_.reset();
  // A separately persisted column has different record-batch/row-group
  // boundaries from the original wide scalar blocks, as after schema DDL.
  arrow::Int32Builder builder;
  for (int i = 0; i < 2053; ++i) {
    ASSERT_TRUE((i % 13 ? builder.Append(i) : builder.AppendNull()).ok());
  }
  std::shared_ptr<arrow::Array> array;
  ASSERT_TRUE(builder.Finish(&array).ok());
  auto arrow_schema = arrow::schema({arrow::field("other", arrow::int32())});
  const auto file =
      FileHelper::MakeForwardBlockPath(path_, 0, 100000, !GetParam());
  auto output = arrow::io::FileOutputStream::Open(file).ValueOrDie();
  if (GetParam()) {
    auto writer = arrow::ipc::MakeFileWriter(output, arrow_schema).ValueOrDie();
    int row = 0;
    while (row < 2053) {
      const int chunk_size =
          skewed ? (row < 48 ? 1 : 128) : (row % 2 ? 101 : 7);
      const int size = std::min(chunk_size, 2053 - row);
      auto batch = arrow::RecordBatch::Make(arrow_schema, size,
                                            {array->Slice(row, size)});
      ASSERT_TRUE(writer->WriteRecordBatch(*batch).ok());
      row += size;
    }
    ASSERT_TRUE(writer->Close().ok());
  } else {
    auto table = arrow::Table::Make(
        arrow_schema, {std::make_shared<arrow::ChunkedArray>(array)});
    ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(),
                                           output, 101)
                    .ok());
  }
  ASSERT_TRUE(output->Close().ok());
  meta.add_persisted_block(
      {100000, BlockType::SCALAR, 10000, 12052, 2053, {"other"}});
  schema_->add_field(
      std::make_shared<FieldSchema>("other", DataType::INT32, true));
  auto options = options_;
  options.read_only_ = true;
  auto opened = Segment::Open(path_, *schema_, meta, id_map_, deletes_,
                              versions_, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  segment_ = opened.value();
  const std::vector<std::string> columns{"other", "i32", "text", LOCAL_ROW_ID};
  auto view = capture(columns);
  ASSERT_EQ(view != nullptr, GetParam());
  if (view) {
    EXPECT_EQ(view->num_rows(), 2053);
    EXPECT_NE(view->column(0)->data()->num_chunks(),
              view->column(1)->data()->num_chunks());
    EXPECT_EQ(view->column(0)->stride(), 0);
    EXPECT_FALSE(view->column(0)->chunk_buckets().empty());
    EXPECT_NE(&view->column(0)->chunk_ends(), &view->column(1)->chunk_ends());
  }
  constexpr int kMinOther = 10;
  constexpr int kRowLimit = 2048;
  auto other = cp::call(
      "greater", {cp::field_ref("other"), cp::literal(int32_t{kMinOther})});
  auto i32 = cp::call("less", {cp::field_ref("i32"), cp::literal(int32_t{0})});
  auto row_id = cp::call(
      "less", {cp::field_ref(LOCAL_ROW_ID), cp::literal(uint64_t{kRowLimit})});
  auto candidate = filter(
      columns,
      cp::call("and_kleene", {cp::call("and_kleene", {other, i32}), row_id}));
  auto status = candidate->compute_filter();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(uses_row_interpreter(*candidate), GetParam());
  const auto bound = view ? bound_column(*candidate, "other") : nullptr;
  if (view) {
    ASSERT_NE(bound, nullptr);
    EXPECT_EQ(&bound->chunk_ends(), &view->column(0)->chunk_ends());
  }
  for (int row = 0; row < 2053; ++row) {
    auto a = segment_->fetch(columns, row).ValueOrDie();
    ASSERT_NE(a, nullptr);
    ASSERT_EQ(a->values.size(), columns.size());
    if (view) {
      int64_t local;
      const size_t chunk = bound->locate(row, &local);
      ASSERT_LT(chunk, bound->arrays().size());
      const auto &part =
          static_cast<const arrow::Int32Array &>(*bound->arrays()[chunk]);
      ASSERT_GE(local, 0);
      ASSERT_LT(local, part.length());
      EXPECT_EQ(part.IsValid(local), row % 13 != 0);
      if (row % 13) EXPECT_EQ(part.Value(local), row);
      auto projected = view->read_row(row);
      ASSERT_NE(projected, nullptr) << row;
      ASSERT_EQ(projected->values.size(), a->values.size());
      EXPECT_EQ(projected->length, 1);
      for (size_t c = 0; c < a->values.size(); ++c) {
        ASSERT_TRUE(projected->values[c].is_scalar());
        EXPECT_TRUE(a->values[c].Equals(projected->values[c]))
            << row << ": " << c;
      }
    }
    const auto &value = a->values[0].scalar_as<arrow::Int32Scalar>();
    EXPECT_EQ(value.is_valid, row % 13 != 0);
    if (value.is_valid) EXPECT_EQ(value.value, row);
    const bool matches = row > kMinOther && row < kRowLimit && row % 2 != 0 &&
                         row % 11 != 0 && row % 13 != 0;
    EXPECT_EQ(candidate->is_filtered(row), !matches) << row;
  }
}

TEST_P(ForwardFilterReadTest, IndependentColumnChunkBoundaries) {
  expect_independent_chunk_boundaries(false);
}

TEST_P(IpcForwardFilterReadTest, BorrowedPredicateLocatesSkewedChunks) {
  expect_independent_chunk_boundaries(true);
}

TEST_P(IpcForwardFilterReadTest, ViewOwnsBuffersAfterSegmentClose) {
  ASSERT_NO_FATAL_FAILURE(create());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  const auto columns = schema_->forward_field_names();
  auto view = capture(columns);
  ASSERT_NE(view, nullptr);
  // Keep serialized expectations, not scalars/arrays that could accidentally
  // retain the buffers whose ownership this test exercises.
  std::vector<std::vector<std::string>> expected(2053);
  for (int row = 0; row < 2053; ++row) {
    auto batch = segment_->fetch(columns, row).ValueOrDie();
    ASSERT_NE(batch, nullptr);
    for (const auto &value : batch->values)
      expected[row].push_back(value.ToString());
  }
  auto weak = std::weak_ptr<Segment>(segment_);
  // SegmentImpl's destructor closes stores and releases their Arrow owners.
  segment_.reset();
  ASSERT_TRUE(weak.expired());
  auto sliced = view_table(*view)->Slice(1, 2051);
  view.reset();
  view = make_owned_view(sliced);
  sliced.reset();
  // No store, original table, view, or unsliced array remains as a hidden
  // owner.
  for (int row = 1; row < 2052; ++row) {
    auto batch = view->read_row(row - 1);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->length, 1);
    ASSERT_EQ(batch->values.size(), expected[row].size());
    for (size_t c = 0; c < batch->values.size(); ++c)
      EXPECT_EQ(batch->values[c].ToString(), expected[row][c])
          << row << ": " << c;
  }
}

TEST_P(IpcForwardFilterReadTest, ViewLocatesIndependentEmptyAndSlicedChunks) {
  arrow::Int32Builder integers;
  arrow::StringBuilder strings;
  for (int i = 0; i < 10; ++i) {
    ASSERT_TRUE((i == 4 ? integers.AppendNull() : integers.Append(i)).ok());
    ASSERT_TRUE((i == 5 ? strings.AppendNull()
                        : strings.Append("text_" + std::to_string(i)))
                    .ok());
  }
  std::shared_ptr<arrow::Array> integer_array, string_array;
  ASSERT_TRUE(integers.Finish(&integer_array).ok());
  ASSERT_TRUE(strings.Finish(&string_array).ok());
  auto sliced = integer_array->Slice(2, 6);
  auto text = string_array->Slice(2, 6);
  ASSERT_EQ(sliced->offset(), 2);
  ASSERT_EQ(text->offset(), 2);
  auto schema = arrow::schema(
      {arrow::field("i", arrow::int32()), arrow::field("s", arrow::utf8())});
  auto table = arrow::Table::Make(
      schema,
      {std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
           sliced->Slice(0, 0), sliced->Slice(0, 2), sliced->Slice(2, 0),
           sliced->Slice(2, 4), sliced->Slice(6, 0)}),
       std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
           text->Slice(0, 1), text->Slice(1, 0), text->Slice(1, 4),
           text->Slice(5, 1), text->Slice(6, 0)})});
  auto view = make_owned_view(table);
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view->num_rows(), 6);
  // Chunk indices count non-empty chunks only (parallel to spans/arrays).
  const int chunks[2][6] = {{0, 0, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 2}};
  const int offsets[2][6] = {{0, 1, 0, 1, 2, 3}, {0, 0, 1, 2, 3, 0}};
  ASSERT_EQ(view->column(0)->spans().size(), 2u);
  ASSERT_EQ(view->column(1)->spans().size(), 3u);
  // Spans keep Arrow's array offset: slicing never copies or re-bases.
  EXPECT_EQ(view->column(0)->spans()[0].offset, 2);
  EXPECT_EQ(view->column(0)->spans()[1].offset, 4);
  EXPECT_EQ(view->column(1)->spans()[1].offset, 3);
  EXPECT_EQ(view->column(0)->stride(), 0);  // 2 then 4 rows: irregular.
  for (int row = 0; row < 6; ++row) {
    auto expected = sliced->GetScalar(row).ValueOrDie();
    EXPECT_EQ(raw_value(*view->column(0), row),
              expected->is_valid ? expected->ToString() : "null");
    expected = text->GetScalar(row).ValueOrDie();
    EXPECT_EQ(raw_value(*view->column(1), row),
              expected->is_valid ? expected->ToString() : "null");
  }
  for (int row = 0; row < 6; ++row) {
    auto batch = view->read_row(row);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->length, 1);
    ASSERT_EQ(batch->values.size(), 2u);
    for (size_t c = 0; c < 2; ++c) {
      auto location = view->locate(c, row);
      ASSERT_TRUE(location.has_value());
      EXPECT_EQ(location->chunk_index, chunks[c][row]);
      EXPECT_EQ(location->offset, offsets[c][row]);
      ASSERT_TRUE(batch->values[c].is_scalar());
      auto expected = (c == 0 ? sliced : text)->GetScalar(row);
      ASSERT_TRUE(expected.ok());
      EXPECT_TRUE(batch->values[c].Equals(arrow::Datum(expected.ValueOrDie())));
    }
  }
  EXPECT_FALSE(view->locate(2, 0).has_value());
  EXPECT_FALSE(view->locate(0, 6).has_value());
  EXPECT_FALSE(view->locate(0, UINT64_MAX).has_value());
  EXPECT_EQ(view->read_row(6), nullptr);
  EXPECT_EQ(view->read_row(UINT64_MAX), nullptr);

  EXPECT_EQ(make_owned_view(nullptr), nullptr);
  EXPECT_NE(make_owned_view(
                arrow::Table::Make(arrow::schema({}), arrow::ArrayVector{}, 0)),
            nullptr);
  EXPECT_EQ(make_owned_view(arrow::Table::Make(
                schema, arrow::ArrayVector{sliced, text->Slice(0, 5)})),
            nullptr);
  EXPECT_EQ(make_owned_view(
                arrow::Table::Make(schema, arrow::ArrayVector{text, sliced})),
            nullptr);
  auto empty = make_owned_view(table->Slice(0, 0));
  ASSERT_NE(empty, nullptr);
  EXPECT_EQ(empty->num_rows(), 0);
  EXPECT_EQ(empty->read_row(0), nullptr);
  EXPECT_FALSE(empty->locate(0, 0).has_value());
}

TEST_P(IpcForwardFilterReadTest, BorrowedAndOwnedPredicatesReadSlicedBuffers) {
  auto check = [&](const std::shared_ptr<arrow::Array> &array) {
    SCOPED_TRACE(array->type()->ToString());
    // Both slices start on non-byte boundaries for Boolean and validity bits.
    auto chunks = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
        array->Slice(3, 4), array->Slice(7, 0), array->Slice(9, 6)});
    auto schema = arrow::schema({arrow::field("v", array->type())});
    auto table = arrow::Table::Make(schema, {chunks});
    auto view = make_owned_view(table);
    ASSERT_NE(view, nullptr);
    auto literal = array->GetScalar(3).ValueOrDie();
    auto bound = cp::equal(cp::field_ref("v"), cp::literal(literal))
                     .Bind(*schema)
                     .ValueOrDie();
    auto borrowed = try_compile_row_predicate(bound, *view).ValueOrDie();
    ASSERT_NE(borrowed, nullptr);
    auto binding =
        row_interpreter::TableBinding::Make(table, true).ValueOrDie();
    auto owned = row_interpreter::CompiledPredicate::Compile(bound, binding)
                     .ValueOrDie();
    for (int64_t row = 0; row < chunks->length(); ++row) {
      const auto value = chunks->GetScalar(row).ValueOrDie();
      using row_interpreter::Truth;
      const Truth expected = !value->is_valid          ? Truth::kNull
                             : value->Equals(*literal) ? Truth::kTrue
                                                       : Truth::kFalse;
      EXPECT_EQ(borrowed->evaluate(row), expected) << row;
      EXPECT_EQ(owned->evaluate(row), expected) << row;
    }
  };

  arrow::Int32Builder numbers;
  arrow::BooleanBuilder flags;
  arrow::StringBuilder strings;
  for (int i = 0; i < 16; ++i) {
    if (i == 5 || i == 11) {
      ASSERT_TRUE(numbers.AppendNull().ok());
      ASSERT_TRUE(flags.AppendNull().ok());
      ASSERT_TRUE(strings.AppendNull().ok());
    } else {
      ASSERT_TRUE(numbers.Append(i % 4).ok());
      ASSERT_TRUE(flags.Append(i % 3 == 0).ok());
      ASSERT_TRUE(
          strings.Append(i % 3 == 0 ? std::string("a\0b", 3) : "").ok());
    }
  }
  ASSERT_NO_FATAL_FAILURE(check(numbers.Finish().ValueOrDie()));
  ASSERT_NO_FATAL_FAILURE(check(flags.Finish().ValueOrDie()));
  auto words = strings.Finish().ValueOrDie();
  for (const auto &type : {arrow::utf8(), arrow::large_utf8(), arrow::binary(),
                           arrow::large_binary()}) {
    auto array = cp::Cast(words, type).ValueOrDie().make_array();
    ASSERT_NO_FATAL_FAILURE(check(array));
  }
}

TEST_P(IpcForwardFilterReadTest, MisalignedBuffersFallBackToArrow) {
  arrow::Int32Builder builder;
  ASSERT_TRUE(builder.AppendValues({0, 1, 2}).ok());
  auto offsets = builder.Finish().ValueOrDie();
  auto aligned = offsets->Slice(0, 2);
  // NULLs let Arrow evaluate is_valid on the misaligned chunk without
  // dereferencing its int32 values.
  std::shared_ptr<arrow::Buffer> bytes = arrow::AllocateBuffer(9).ValueOrDie();
  auto nulls = arrow::Buffer::FromString(std::string(1, '\0'));
  auto misaligned = std::make_shared<arrow::Int32Array>(
      2, arrow::SliceBuffer(bytes, 1, 8), nulls, 2);
  auto lists = [&](const std::shared_ptr<arrow::Array> &values) {
    return arrow::ListArray::FromArrays(*offsets, *values).ValueOrDie();
  };

  auto ids = std::make_shared<arrow::ChunkedArray>(
      arrow::ArrayVector{aligned, aligned});
  auto expression =
      cp::and_(cp::equal(cp::field_ref("id"), cp::literal(int32_t{1})),
               cp::is_valid(cp::field_ref("v")));
  auto check = [&](arrow::ArrayVector chunks, bool expect_interpreter,
                   const std::vector<bool> &expected) {
    auto values = std::make_shared<arrow::ChunkedArray>(std::move(chunks));
    auto schema = arrow::schema(
        {arrow::field("id", ids->type()), arrow::field("v", values->type())});
    auto view = make_owned_view(arrow::Table::Make(schema, {ids, values}));
    ASSERT_NE(view, nullptr);
    ASSERT_EQ(&view->column(0)->chunk_ends(), &view->column(1)->chunk_ends());
    EXPECT_TRUE(view->column(0)->supports_typed_cpu_reads());
    EXPECT_EQ(view->column(1)->supports_typed_cpu_reads(), expect_interpreter);
    auto bound = expression.Bind(*schema).ValueOrDie();
    auto compiled = try_compile_row_predicate(bound, *view);
    ASSERT_TRUE(compiled.ok()) << compiled.status().ToString();
    ASSERT_EQ(*compiled != nullptr, expect_interpreter);
    ASSERT_EQ(static_cast<int64_t>(expected.size()), view->num_rows());
    for (int64_t row = 0; row < view->num_rows(); ++row) {
      auto batch = view->read_row(row);
      ASSERT_NE(batch, nullptr);
      auto result = cp::ExecuteScalarExpression(bound, *batch).ValueOrDie();
      EXPECT_EQ(result.scalar_as<arrow::BooleanScalar>().value, expected[row]);
      if (*compiled) EXPECT_EQ((*compiled)->matches(row), expected[row]);
    }
  };

  // Only the second chunk is misaligned. List offsets remain aligned even
  // when the values buffer of their child is misaligned.
  check({aligned, misaligned}, false, {false, true, false, false});
  check({lists(aligned), lists(misaligned)}, false, {false, true, false, true});
  check({aligned, aligned}, true, {false, true, false, true});
  check({lists(aligned), lists(aligned)}, true, {false, true, false, true});
}

TEST_P(IpcForwardFilterReadTest, SharesBoundariesAndBucketsByLayout) {
  arrow::Int32Builder builder;
  for (int i = 0; i <= 128; ++i) ASSERT_TRUE(builder.Append(i).ok());
  auto values = builder.Finish().ValueOrDie();
  std::vector<int> near_uniform;
  for (int i = 0; i < 8; ++i) {
    near_uniform.push_back(7);
    near_uniform.push_back(9);
  }
  std::vector<int> skew(15, 1);
  skew.push_back(113);
  auto chunks = [&](const std::vector<int> &sizes, int start) {
    arrow::ArrayVector parts;
    if (start != 0) parts.push_back(values->Slice(start, 0));
    for (int size : sizes) {
      parts.push_back(values->Slice(start, size));
      start += size;
    }
    return std::make_shared<arrow::ChunkedArray>(std::move(parts));
  };
  auto schema = arrow::schema(
      {arrow::field("a", arrow::int32()), arrow::field("b", arrow::int32()),
       arrow::field("c", arrow::int32()), arrow::field("d", arrow::int32())});
  auto view = make_owned_view(arrow::Table::Make(
      schema, {chunks(near_uniform, 0), chunks(near_uniform, 1),
               chunks(skew, 0), chunks(skew, 1)}));
  ASSERT_NE(view, nullptr);
  const auto &a = *view->column(0);
  const auto &b = *view->column(1);
  const auto &c = *view->column(2);
  const auto &d = *view->column(3);
  EXPECT_EQ(a.stride(), 0);
  EXPECT_FALSE(a.chunk_buckets().empty());
  EXPECT_EQ(&a.chunk_buckets(), &b.chunk_buckets());
  EXPECT_NE(&a.chunk_buckets(), &c.chunk_buckets());
  EXPECT_EQ(&a.chunk_ends(), &b.chunk_ends());
  EXPECT_NE(&a.chunk_ends(), &c.chunk_ends());
  EXPECT_FALSE(c.chunk_buckets().empty());
  EXPECT_EQ(&c.chunk_ends(), &d.chunk_ends());
  EXPECT_EQ(&c.chunk_buckets(), &d.chunk_buckets());
  for (int row = 0; row < view->num_rows(); ++row) {
    for (int i = 0; i < view->num_columns(); ++i) {
      EXPECT_EQ(raw_value(*view->column(i), row), std::to_string(row + i % 2));
    }
  }
}

TEST_P(IpcForwardFilterReadTest, UniformChunksLocateByStride) {
  arrow::Int64Builder builder;
  for (int64_t i = 0; i < 8; ++i) ASSERT_TRUE(builder.Append(i * 10).ok());
  std::shared_ptr<arrow::Array> array;
  ASSERT_TRUE(builder.Finish(&array).ok());
  auto schema = arrow::schema({arrow::field("v", arrow::int64())});
  auto uniform = make_owned_view(arrow::Table::Make(
      schema, {std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
                  array->Slice(0, 3), array->Slice(3, 0), array->Slice(3, 3),
                  array->Slice(6, 2)})}));
  ASSERT_NE(uniform, nullptr);
  const auto &column = *uniform->column(0);
  EXPECT_EQ(column.stride(), 3);  // Empty chunks do not break uniformity.
  EXPECT_TRUE(column.chunk_buckets().empty());
  for (uint64_t row = 0; row < 8; ++row) {
    auto location = column.locate(row);
    ASSERT_TRUE(location.has_value());
    EXPECT_EQ(location->chunk_index, static_cast<int>(row / 3));
    EXPECT_EQ(location->offset, static_cast<int64_t>(row % 3));
    EXPECT_EQ(raw_value(column, row), std::to_string(row * 10));
  }
  EXPECT_FALSE(column.locate(8).has_value());
  // A larger last chunk cannot be located by division.
  auto irregular = make_owned_view(arrow::Table::Make(
      schema, {std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
                  array->Slice(0, 3), array->Slice(3, 5)})}));
  ASSERT_NE(irregular, nullptr);
  EXPECT_EQ(irregular->column(0)->stride(), 0);
  EXPECT_EQ(irregular->column(0)->locate(7)->chunk_index, 1);
  EXPECT_EQ(irregular->column(0)->locate(7)->offset, 4);
}

// A literal predicate projects no columns. Both access paths evaluate it;
// on main, preparing it failed the whole query.
TEST_P(ForwardFilterReadTest, LiteralPredicatesAreEvaluatedOnBothPaths) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  for (bool sealed : {false, true}) {
    SCOPED_TRACE(sealed ? "sealed" : "writing");
    if (sealed) ASSERT_NO_FATAL_FAILURE(reopen_persisted());
    auto never = filter({}, cp::literal(false));
    auto always = filter({}, cp::literal(true));
    ASSERT_TRUE(never->compute_filter().ok());
    ASSERT_TRUE(always->compute_filter().ok());
    EXPECT_EQ(uses_view(*always), sealed && GetParam());
    EXPECT_EQ(uses_row_interpreter(*always), sealed && GetParam());
    for (uint64_t row = 0; row < 24; ++row) {
      EXPECT_TRUE(never->is_filtered(row)) << row;
      EXPECT_FALSE(always->is_filtered(row)) << row;
    }
  }
}

namespace {
void ExpectBatchParity(const IndexFilter &filter,
                       const std::vector<uint64_t> &ids,
                       bool expect_fast_batch = true) {
  ASSERT_EQ(filter.has_fast_batch_filter(), expect_fast_batch);
  std::vector<uint8_t> actual(ids.size(), 2);
  filter.is_filtered_batch(nullptr, 0, nullptr);
  filter.is_filtered_batch(ids.data(), ids.size(), actual.data());
  for (size_t i = 0; i < ids.size(); ++i) {
    ASSERT_EQ(actual[i], filter.is_filtered(ids[i])) << i << " row " << ids[i];
  }
}
}  // namespace

TEST_P(ForwardFilterReadTest, BatchForwardAndLiveDeletesMatchScalar) {
  ASSERT_NO_FATAL_FAILURE(create(257));
  ASSERT_TRUE(segment_->Delete(uint64_t{10003}).ok());
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  std::vector<uint64_t> ids{3, 3, 7, 256, 1, 0};
  for (size_t i = 0; i < 257; ++i) {
    ids.push_back((i * 97) % 257);
  }
  auto interpreted =
      filter({"i32"}, cp::less(cp::field_ref("i32"), cp::literal(int32_t{0})));
  auto arrow_only =
      filter({"f32"}, cp::call("is_finite", {cp::field_ref("f32")}));
  ASSERT_TRUE(interpreted->compute_filter().ok());
  ASSERT_TRUE(arrow_only->compute_filter().ok());
  EXPECT_EQ(uses_row_interpreter(*interpreted), GetParam());
  EXPECT_FALSE(uses_row_interpreter(*arrow_only));
  auto engine =
      ProximaEngineHelper::convert_to_engine_filter(interpreted.get());
  EXPECT_EQ(engine->has_batch(), GetParam());
  auto arrow_engine =
      ProximaEngineHelper::convert_to_engine_filter(arrow_only.get());
  EXPECT_FALSE(arrow_engine->has_batch());
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      deletes_->mark_deleted(uint64_t{10007});
    }
    EXPECT_EQ((*engine)(7), pass != 0);
    ExpectBatchParity(*interpreted, ids, GetParam());
    ExpectBatchParity(*arrow_only, ids, false);
    std::vector<uint8_t> flags(ids.size());
    engine->filter_batch(ids.data(), ids.size(), flags.data());
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(flags[i], (*engine)(ids[i]));
    }
    EXPECT_TRUE(interpreted->callback_error().ok());
    EXPECT_TRUE(arrow_only->callback_error().ok());
  }
  if (GetParam()) {
    ExpectBatchParity(*interpreted, {UINT64_MAX, 257, 1});
    EXPECT_TRUE(interpreted->callback_error().ok());
  }
}

TEST(BatchFilter, ScalarFallbackCopyMoveAndReset) {
  EasyIndexFilter scalar([](uint64_t id) { return id == 1; });
  const uint64_t ids[] = {0, 1, 2};
  uint8_t out[3]{};
  scalar.is_filtered_batch(ids, 3, out);
  EXPECT_EQ(out[1], 1);
  auto engine = ProximaEngineHelper::convert_to_engine_filter(&scalar);
  ASSERT_FALSE(engine->has_batch());
  engine->filter_batch(ids, 3, out);
  EXPECT_EQ(out[1], 1);
  size_t calls = 0;
  engine->set_batch([&](const uint64_t *keys, size_t n, uint8_t *flags) {
    ++calls;
    scalar.is_filtered_batch(keys, n, flags);
  });
  core::IndexFilter copy = *engine;
  core::IndexFilter moved(std::move(copy));
  core::IndexFilter target;
  target = std::move(moved);
  target.filter_batch(ids, 3, out);
  EXPECT_EQ(calls, 1u);
  EXPECT_TRUE(target(1));
  target.reset();
  EXPECT_FALSE(target.has_batch());
  EXPECT_FALSE(target.is_valid());
  target.filter_batch(ids, 3, out);
  EXPECT_EQ(out[1], 0);
  target.set(*engine);
  EXPECT_TRUE(target.has_batch());
  target.set([](uint64_t) { return false; });
  EXPECT_FALSE(target.has_batch());
}

TEST_P(ForwardFilterReadTest, BitmapRejectsRowsInsertedAfterScan) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  auto info = std::make_shared<sqlengine::QueryInfo>();
  info->add_forward_filter_schema_ptr("flag", schema_->get_field("flag"));
  sqlengine::DocFilter candidate(
      segment_, info, std::make_unique<cp::Expression>(cp::field_ref("flag")),
      sqlengine::ForwardFilterMode::kPrecomputed);
  ASSERT_TRUE(candidate.compute_filter().ok());
  auto doc = TestHelper::CreateDoc(24, *schema_);
  doc.set<bool>("flag", false);
  ASSERT_TRUE(segment_->insert(doc).ok());
  const uint64_t ids[] = {1, 2, 24, 1, 2};
  const bool first = candidate.is_filtered(1);
  const bool second = candidate.is_filtered(2);
  uint8_t flags[5]{};
  candidate.is_filtered_batch(ids, 5, flags);
  EXPECT_EQ(flags[0], first);
  EXPECT_EQ(flags[1], second);
  EXPECT_EQ(flags[2], 1);
  EXPECT_EQ(flags[3], 1);
  EXPECT_EQ(flags[4], 1);
  EXPECT_EQ(candidate.callback_error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_TRUE(candidate.is_filtered(24));
  EXPECT_EQ(candidate.callback_error().code(), StatusCode::INTERNAL_ERROR);
}

TEST_P(IpcForwardFilterReadTest, MissingViewRowFailsRecall) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  auto candidate = filter({"i32"}, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  ASSERT_TRUE(uses_view(*candidate));
  EXPECT_TRUE(candidate->is_filtered(24));
  EXPECT_TRUE(candidate->callback_error().ok());

  simulate_missing_view_row(*candidate);
  EXPECT_TRUE(candidate->is_filtered(24));
  EXPECT_EQ(candidate->callback_error().code(), StatusCode::INTERNAL_ERROR);
}

TEST_P(ForwardFilterReadTest, ExpressionFailureClearsOnRecompute) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  auto quotient = cp::call("divide_checked",
                           {cp::field_ref("i32"), cp::literal(int32_t{0})});
  auto candidate =
      filter({"i32"}, cp::call("equal", {quotient, cp::literal(int32_t{1})}));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_FALSE(candidate->has_fast_batch_filter());
  const uint64_t ids[] = {2, 4, 6};
  uint8_t flags[3]{};
  candidate->is_filtered_batch(ids, 3, flags);
  EXPECT_EQ(candidate->callback_error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_EQ(flags[0], 1);
  EXPECT_EQ(flags[1], 1);
  EXPECT_EQ(flags[2], 1);
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_TRUE(candidate->is_filtered(2));
  EXPECT_EQ(candidate->callback_error().code(), StatusCode::INTERNAL_ERROR);

  replace_expression(*candidate, cp::literal(true));
  ASSERT_TRUE(candidate->compute_filter().ok());
  EXPECT_TRUE(candidate->callback_error().ok());
  EXPECT_FALSE(candidate->is_filtered(2));
}

TEST_P(ForwardFilterReadTest, SealedDeletionMatchesSegmentFilter) {
  ASSERT_NO_FATAL_FAILURE(create());
  for (uint64_t doc_id : {10000u, 10007u, 10100u, 11024u, 12052u}) {
    ASSERT_TRUE(segment_->Delete(doc_id).ok());
  }
  // First the dumped segment object a writable collection keeps using, then
  // the same data reopened from disk.
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  uint64_t next_delete = 10003;
  for (bool reopened : {false, true}) {
    SCOPED_TRACE(reopened ? "reopened" : "dumped");
    if (reopened) ASSERT_NO_FATAL_FAILURE(reopen_persisted(false));
    const auto live = segment_->get_deletion_filter();
    ASSERT_NE(live, nullptr);
    auto filtered = filter({"i32"}, cp::literal(true));
    auto info = std::make_shared<sqlengine::QueryInfo>();
    sqlengine::DocFilter unfiltered(segment_, info, nullptr,
                                    sqlengine::ForwardFilterMode::kNone);
    ASSERT_TRUE(filtered->compute_filter().ok());
    ASSERT_TRUE(unfiltered.compute_filter().ok());
    // Sealed IPC replaces the locked segment lookup; Parquet keeps it.
    auto state = segment_->prepare_forward_read({}, true);
    ASSERT_TRUE(state.ok());
    const auto &expected = GetParam() ? state->deletion_filter : live;
    EXPECT_EQ(filtered->deletion_filter(), expected);
    EXPECT_EQ(unfiltered.deletion_filter(), expected);
    EXPECT_EQ(state->deletion_filter != nullptr, GetParam());
    EXPECT_EQ(state->deletion_filter,
              segment_->prepare_forward_read({}, true)->deletion_filter);
    EXPECT_EQ(segment_->prepare_forward_read({}, false)->deletion_filter,
              nullptr);  // Only built on request.
    auto expect_parity = [&] {
      std::vector<uint64_t> ids{2053, UINT64_MAX, 3, 4, 7, 7, 1024, 2052};
      for (size_t i = 0; i < 135; ++i) {
        ids.push_back(i);
      }
      ExpectBatchParity(*live, ids);
      ExpectBatchParity(unfiltered, ids);
      if (state->deletion_filter) {
        ExpectBatchParity(*state->deletion_filter, ids);
      }
      ExpectBatchParity(*deletes_->make_filter(),
                        {10000, 10003, 10007, 0, UINT64_MAX});
      for (uint64_t row = 0; row < 2053; ++row) {
        const bool deleted = live->is_filtered(row);
        ASSERT_EQ(filtered->is_filtered(row), deleted) << row;
        ASSERT_EQ(unfiltered.is_filtered(row), deleted) << row;
        if (state->deletion_filter) {
          ASSERT_EQ(state->deletion_filter->is_filtered(row), deleted) << row;
        }
      }
      // Both filters treat rows outside the segment as undeleted.
      EXPECT_EQ(unfiltered.is_filtered(2053), live->is_filtered(2053));
      EXPECT_FALSE(unfiltered.is_filtered(UINT64_MAX));
    };
    expect_parity();
    EXPECT_TRUE(unfiltered.is_filtered(0));
    EXPECT_TRUE(unfiltered.is_filtered(2052));
    EXPECT_FALSE(unfiltered.is_filtered(1));
    // The bitmap stays live: deletes after preparation are still observed.
    const auto row = next_delete - 10000;
    EXPECT_FALSE(unfiltered.is_filtered(row));
    deletes_->mark_deleted(next_delete++);
    EXPECT_TRUE(filtered->is_filtered(row));
    EXPECT_TRUE(unfiltered.is_filtered(row));
    expect_parity();
  }
}

TEST_P(ForwardFilterReadTest, OnlyCleanSealedRangesSkipDeletionChecks) {
  ASSERT_NO_FATAL_FAILURE(create(24));
  // This segment covers [10000, 10023]. An adjacent tombstone keeps the
  // collection-wide filter live throughout the test.
  deletes_->mark_deleted(9999);
  auto check = [&](bool sealed) {
    auto deletion = segment_->prepare_deletion_filter();
    ASSERT_NE(deletion, nullptr);
    EXPECT_EQ(deletion->range_is_clean(), sealed && GetParam());
    if (!sealed) return;

    auto even = filter({"i32"}, cp::call("greater", {cp::field_ref("i32"),
                                                     cp::literal(int32_t{0})}));
    ASSERT_TRUE(even->compute_filter().ok());
    EXPECT_EQ(even->deletion_filter(), deletion);
    deletes_->mark_deleted(10024);
    EXPECT_EQ(deletion->range_is_clean(), GetParam());

    // An in-range deletion invalidates the clean proof. The predicate itself
    // stays unchanged, so the retry can use the original, complete filter.
    const sqlengine::DocFilter::PredicateOnly predicate(*even);
    EXPECT_TRUE(predicate.is_filtered(1));
    EXPECT_FALSE(predicate.is_filtered(2));
    deletes_->mark_deleted(10002);
    EXPECT_FALSE(deletion->range_is_clean());
    EXPECT_FALSE(predicate.is_filtered(2));
    EXPECT_TRUE(even->is_filtered(2));
    ExpectBatchParity(predicate, {1, 2, 2, 3}, GetParam());
    ExpectBatchParity(*even, {1, 2, 2, 3}, GetParam());
  };
  ASSERT_NO_FATAL_FAILURE(check(false));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  ASSERT_NO_FATAL_FAILURE(check(true));
}

namespace {
// Keep the real IPC view and live delete store while controlling the candidates
// and the precise point where a concurrent delete becomes visible.
class RecallTestSegment final : public MockSegment {
 public:
  RecallTestSegment(Segment::Ptr inner, CombinedVectorColumnIndexer::Ptr index)
      : inner_(std::move(inner)), index_(std::move(index)) {}

  DeletionFilter::Ptr get_deletion_filter() override {
    return inner_->get_deletion_filter();
  }
  uint64_t doc_count_snapshot() const override {
    return inner_->doc_count_snapshot();
  }
  arrow::Result<ForwardReadState> prepare_forward_read(
      const std::vector<std::string> &columns, bool with_deletion) override {
    return inner_->prepare_forward_read(columns, with_deletion);
  }
  CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
      const std::string &) const override {
    return index_;
  }
  InvertedColumnIndexer::Ptr get_scalar_indexer(
      const std::string &) const override {
    return inverted;
  }
  InvertedColumnIndexer::Ptr inverted;

 private:
  Segment::Ptr inner_;
  CombinedVectorColumnIndexer::Ptr index_;
};

sqlengine::QueryInfo::Ptr make_inverted_recall_query(FieldSchema &vec) {
  auto info = std::make_shared<sqlengine::QueryInfo>();
  const std::string term(sizeof(float), '\0');
  info->set_vector_cond_info(
      std::make_shared<sqlengine::QueryInfo::QueryVectorCondInfo>(
          &vec, term, core::IndexMeta::DataType::DT_FP32, 1, "", "", nullptr));
  info->set_query_topn(2);
  auto cond = std::make_shared<sqlengine::QueryRelNode>();
  cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
  auto field = std::make_shared<sqlengine::QueryIDNode>("i32");
  field->set_op(sqlengine::QueryNodeOp::Q_ID);
  auto term_node = std::make_shared<sqlengine::QueryConstantNode>("1");
  term_node->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
  cond->set_left(field);
  cond->set_right(term_node);
  info->set_invert_cond(cond);
  return info;
}
}  // namespace

TEST_P(IpcForwardFilterReadTest, VectorRecallRetriesOnlyOnLocalFirstDelete) {
  // Inject a deletion after selecting the leading candidate. Use the real
  // sealed segment for filtering and a stub only for vector index lookup.
  class Index final : public MockVectorIndexer {
   public:
    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &,
        const vector_column_params::QueryParams &params) override {
      ++calls;
      const bool deleted = params.filter && params.filter->is_filtered(0);
      if (calls == 1) {
        EXPECT_EQ(params.filter, nullptr);
        on_first_search();
      } else {
        EXPECT_TRUE(deleted);
      }
      return std::make_shared<MockIndexResult>(
          std::vector<idx_t>{deleted ? 1u : 0u}, std::vector<float>{0.f});
    }
    int calls{0};
    std::function<void()> on_first_search;
  };

  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  deletes_->mark_deleted(9999);
  FieldSchema vec("vec", DataType::VECTOR_FP32, 1, false,
                  std::make_shared<FlatIndexParams>(MetricType::L2));
  auto info = std::make_shared<sqlengine::QueryInfo>();
  const std::string term(sizeof(float), '\0');
  info->set_vector_cond_info(
      std::make_shared<sqlengine::QueryInfo::QueryVectorCondInfo>(
          &vec, term, core::IndexMeta::DataType::DT_FP32, 1, "", "", nullptr));
  info->set_query_topn(1);
  for (bool local : {false, true}) {
    auto index = std::make_shared<Index>();
    index->on_first_search = [&] {
      deletes_->mark_deleted(local ? 10000 : 9998);
    };
    auto lookup = std::make_shared<RecallTestSegment>(segment_, index);
    auto result = sqlengine::NativeExecutor::execute(*schema_, {lookup}, info);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(index->calls, local ? 2 : 1);
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front()->pk(), local ? "pk_1" : "pk_0");
  }
}

TEST_P(IpcForwardFilterReadTest, VectorRecallRetryKeepsGroupBy) {
  // The retry must reuse the group-by callback; the first search must not
  // consume it.
  class Index final : public MockVectorIndexer {
   public:
    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &,
        const vector_column_params::QueryParams &params) override {
      ++calls;
      EXPECT_NE(params.group_by, nullptr);
      if (!params.group_by) {
        return tl::make_unexpected(Status::InternalError("no group_by"));
      }
      // Row 2 holds i32 == 2.
      groups.push_back(params.group_by->group_by(2));
      const bool deleted = params.filter && params.filter->is_filtered(0);
      if (calls == 1) {
        EXPECT_EQ(params.filter, nullptr);
        deletes->mark_deleted(10000);
      } else {
        EXPECT_TRUE(deleted);
      }
      return std::make_shared<MockIndexResult>(
          std::vector<idx_t>{deleted ? 2u : 0u}, std::vector<float>{0.f},
          std::vector<std::string>{groups.back()});
    }
    int calls{0};
    std::vector<std::string> groups;
    DeleteStore::Ptr deletes;
  };

  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  deletes_->mark_deleted(9999);
  FieldSchema vec("vec", DataType::VECTOR_FP32, 1, false,
                  std::make_shared<FlatIndexParams>(MetricType::L2));
  auto info = std::make_shared<sqlengine::QueryInfo>();
  const std::string term(sizeof(float), '\0');
  info->set_vector_cond_info(
      std::make_shared<sqlengine::QueryInfo::QueryVectorCondInfo>(
          &vec, term, core::IndexMeta::DataType::DT_FP32, 1, "", "", nullptr));
  info->set_query_topn(1);
  info->set_group_by(std::make_shared<sqlengine::GroupBy>("i32", 1, 1));
  info->set_group_by_schema_ptr(schema_->get_field("i32"));

  auto index = std::make_shared<Index>();
  index->deletes = deletes_;
  auto lookup = std::make_shared<RecallTestSegment>(segment_, index);
  auto result =
      sqlengine::NativeExecutor::execute_group_by(*schema_, {lookup}, info);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_EQ(index->calls, 2);
  EXPECT_EQ(index->groups, (std::vector<std::string>{"2", "2"}));
  ASSERT_EQ(result->size(), 1u);
  EXPECT_EQ(result->front().group_by_value_, "2");
  ASSERT_EQ(result->front().docs_.size(), 1u);
  EXPECT_EQ(result->front().docs_.front().pk(), "pk_2");
}

TEST_P(IpcForwardFilterReadTest, VectorRecallBruteForceKeysSkipCleanRange) {
  // Extracting the keys satisfies the predicate. Retry with the same keys
  // and the live deletion filter directly, without another DocFilter lookup.
  class Index final : public MockVectorIndexer {
   public:
    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &,
        const vector_column_params::QueryParams &params) override {
      ++calls;
      EXPECT_EQ(params.bf_pks, (std::vector<std::vector<uint64_t>>{{2, 5}}));
      EXPECT_EQ(params.filter, calls == 1 ? nullptr : deletion.get());
      std::vector<idx_t> ids;
      for (idx_t id : {2u, 5u}) {
        if (!params.filter || !params.filter->is_filtered(id)) {
          ids.push_back(id);
        }
      }
      if (calls == 1) deletes->mark_deleted(10005);
      return std::make_shared<MockIndexResult>(
          ids, std::vector<float>(ids.size(), 0.f));
    }
    int calls{0};
    DeleteStore::Ptr deletes;
    Segment::DeletionFilter::Ptr deletion;
  };

  class TwoKeys final : public MockInvertIndexer {
   public:
    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      auto *bitmap = roaring_bitmap_create();
      roaring_bitmap_add(bitmap, 2);
      roaring_bitmap_add(bitmap, 5);
      return std::make_shared<InvertedSearchResult>(bitmap);
    }
  };

  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  deletes_->mark_deleted(9999);
  FieldSchema vec("vec", DataType::VECTOR_FP32, 1, false,
                  std::make_shared<FlatIndexParams>(MetricType::L2));
  auto info = make_inverted_recall_query(vec);
  // Two of 24 rows stay below the default brute-force ratio.
  ASSERT_LE(2.0f, 24 * GlobalConfig::Instance().brute_force_by_keys_ratio());

  auto index = std::make_shared<Index>();
  index->deletes = deletes_;
  index->deletion = segment_->prepare_deletion_filter();
  ASSERT_NE(index->deletion, nullptr);
  auto lookup = std::make_shared<RecallTestSegment>(segment_, index);
  lookup->inverted = std::make_shared<TwoKeys>();
  for (int expected_calls : {2, 3}) {
    auto result = sqlengine::NativeExecutor::execute(*schema_, {lookup}, info);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(index->calls, expected_calls);
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front()->pk(), "pk_2");
  }
}

TEST_P(IpcForwardFilterReadTest, VectorRecallRetryKeepsResidualPredicate) {
  class EvenKeys final : public MockInvertIndexer {
   public:
    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      auto *bitmap = roaring_bitmap_create();
      for (uint32_t id = 0; id < 24; id += 2) roaring_bitmap_add(bitmap, id);
      return std::make_shared<InvertedSearchResult>(bitmap);
    }
  };

  class Index final : public MockVectorIndexer {
   public:
    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &,
        const vector_column_params::QueryParams &params) override {
      ++calls;
      EXPECT_TRUE(params.bf_pks.empty());
      if (!params.filter) {
        return tl::make_unexpected(Status::InternalError("missing predicate"));
      }
      if (calls == 1) deletes->mark_deleted(10002);
      // The first pass uses only the inverted bitmap. The retry must
      // keep that bitmap and also exclude the newly deleted even row.
      EXPECT_TRUE(params.filter->is_filtered(1));
      EXPECT_FALSE(params.filter->is_filtered(4));
      const bool excluded = params.filter->is_filtered(2);
      EXPECT_EQ(excluded, calls == 2);
      return std::make_shared<MockIndexResult>(
          std::vector<idx_t>{excluded ? 4u : 2u}, std::vector<float>{0.f});
    }
    int calls{0};
    DeleteStore::Ptr deletes;
  };

  ASSERT_NO_FATAL_FAILURE(create(24));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  deletes_->mark_deleted(9999);
  FieldSchema vec("vec", DataType::VECTOR_FP32, 1, false,
                  std::make_shared<FlatIndexParams>(MetricType::L2));
  auto index = std::make_shared<Index>();
  index->deletes = deletes_;
  auto lookup = std::make_shared<RecallTestSegment>(segment_, index);
  lookup->inverted = std::make_shared<EvenKeys>();
  auto result = sqlengine::NativeExecutor::execute(
      *schema_, {lookup}, make_inverted_recall_query(vec));
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_EQ(index->calls, 2);
  ASSERT_EQ(result->size(), 1u);
  EXPECT_EQ(result->front()->pk(), "pk_4");
}

TEST_P(ForwardFilterReadTest, BindFailureAndUnfilteredDeletionRemainUnchanged) {
  create(24);
  ASSERT_TRUE(segment_->Delete(uint64_t{10007}).ok());
  reopen_persisted();
  auto invalid = filter({"i32"}, cp::field_ref("missing"));
  EXPECT_FALSE(invalid->compute_filter().ok());
  EXPECT_TRUE(invalid->is_filtered(1));
  auto missing_info = std::make_shared<sqlengine::QueryInfo>();
  // Simulate analyzed metadata whose column cannot be captured by the segment.
  missing_info->add_forward_filter_schema_ptr("missing",
                                              schema_->get_field("i32"));
  auto missing = std::make_unique<sqlengine::DocFilter>(
      segment_, missing_info,
      std::make_unique<cp::Expression>(cp::literal(true)),
      sqlengine::ForwardFilterMode::kPerCandidate);
  auto status = missing->compute_filter();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("Prepare forward read failed"),
            std::string::npos);
  EXPECT_TRUE(missing->is_filtered(1));
  auto info = std::make_shared<sqlengine::QueryInfo>();
  sqlengine::DocFilter unfiltered(segment_, info, nullptr,
                                  sqlengine::ForwardFilterMode::kNone);
  ASSERT_TRUE(unfiltered.compute_filter().ok());
  EXPECT_FALSE(unfiltered.is_filtered(1));
  EXPECT_TRUE(unfiltered.is_filtered(7));
}

TEST_P(IpcForwardFilterReadTest, IpcMaterializerRejectsNullSystemColumns) {
  class ViewSegment : public MockSegment {
   public:
    explicit ViewSegment(ForwardReadView::Ptr view) : view_(std::move(view)) {}
    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      ForwardReadState st;
      st.schema = view_->schema();
      st.num_rows = static_cast<uint64_t>(view_->num_rows());
      st.view = view_;
      return st;
    }

   private:
    ForwardReadView::Ptr view_;
  };

  for (bool null_user_id : {true, false}) {
    SCOPED_TRACE(null_user_id ? "null_user_id" : "null_doc_id");
    arrow::StringBuilder uid_b;
    arrow::UInt64Builder did_b;
    if (null_user_id) {
      ASSERT_TRUE(uid_b.AppendNull().ok());
      ASSERT_TRUE(did_b.Append(42).ok());
    } else {
      ASSERT_TRUE(uid_b.Append("pk_0").ok());
      ASSERT_TRUE(did_b.AppendNull().ok());
    }
    std::shared_ptr<arrow::Array> uid_arr, did_arr;
    ASSERT_TRUE(uid_b.Finish(&uid_arr).ok());
    ASSERT_TRUE(did_b.Finish(&did_arr).ok());
    auto sch = arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                              arrow::field(GLOBAL_DOC_ID, arrow::uint64())});
    auto tbl = arrow::Table::Make(sch, {uid_arr, did_arr}, 1);
    auto view = make_owned_view(tbl);
    ASSERT_NE(view, nullptr);

    ViewSegment seg(view);
    sqlengine::QueryInfo qinfo;
    qinfo.set_include_doc_id(true);
    Doc doc;
    Doc *doc_ptr = &doc;
    auto st = sqlengine::DocMaterializer::materialize_single_segment(
        seg, qinfo, {0}, nullptr, &doc_ptr);
    EXPECT_FALSE(st.ok());
  }
}

TEST_P(IpcForwardFilterReadTest, GroupKeyReaderIpcRejectsMismatchedColumnType) {
  class MismatchedTypeViewSegment : public MockSegment {
   public:
    explicit MismatchedTypeViewSegment(ForwardReadView::Ptr view)
        : view_(std::move(view)) {}
    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      ForwardReadState st;
      st.schema = view_->schema();
      st.num_rows = static_cast<uint64_t>(view_->num_rows());
      st.view = view_;
      return st;
    }

   private:
    ForwardReadView::Ptr view_;
  };

  // Backing IPC ForwardColumn stores INT32 (4 bytes), while query schema asks
  // for INT64 (8 bytes). GroupKeyReader must reject the mismatch instead of
  // reading with an 8-byte stride.
  arrow::Int32Builder b;
  ASSERT_TRUE(b.Append(123).ok());
  std::shared_ptr<arrow::Array> arr;
  ASSERT_TRUE(b.Finish(&arr).ok());
  auto sch = arrow::schema({arrow::field("grp", arrow::int32())});
  auto tbl = arrow::Table::Make(sch, {arr}, 1);
  auto view = make_owned_view(tbl);
  ASSERT_NE(view, nullptr);

  auto seg = std::make_shared<MismatchedTypeViewSegment>(view);
  auto schema_field =
      std::make_shared<FieldSchema>("grp", DataType::INT64, false);
  auto reader =
      sqlengine::GroupKeyReader::Create(seg, "grp", schema_field.get());
  ASSERT_NE(reader, nullptr);
  EXPECT_FALSE(reader->uses_forward_column());
  EXPECT_FALSE(reader->error().ok());
  EXPECT_EQ(reader->read(0), "");
  EXPECT_FALSE(reader->error().ok());
}

TEST_P(IpcForwardFilterReadTest,
       ScalarScanAndDocFilterRejectOutOfRangeInvertedCandidateId) {
  class OobInvertIndexer : public InvertedColumnIndexer {
   public:
    explicit OobInvertIndexer(std::vector<uint32_t> ids)
        : InvertedColumnIndexer(ctx_), ids_(std::move(ids)) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *bm = roaring_bitmap_create();
      for (uint32_t id : ids_) {
        roaring_bitmap_add(bm, id);
      }
      return std::make_shared<InvertedSearchResult>(bm);
    }

   private:
    RocksdbContext ctx_;
    std::vector<uint32_t> ids_;
  };

  class OobViewSegment : public MockSegment {
   public:
    OobViewSegment(TablePtr table, std::vector<uint32_t> inv_ids)
        : table_(std::move(table)),
          inv_(std::make_shared<OobInvertIndexer>(std::move(inv_ids))) {}

    DeletionFilter::Ptr get_deletion_filter() override {
      return nullptr;
    }

    bool zero_doc_count_snapshot{false};

    uint64_t doc_count_snapshot() const override {
      return zero_doc_count_snapshot
                 ? 0u
                 : static_cast<uint64_t>(table_->num_rows());
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "tag" ? inv_ : nullptr;
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) return nullptr;
        col_indices.push_back(idx);
      }
      auto sub = table_->SelectColumns(col_indices);
      if (!sub.ok()) return nullptr;
      return std::make_shared<arrow::TableBatchReader>(sub.MoveValueUnsafe());
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool) override {
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) {
          return arrow::Status::Invalid("Unknown column: ", name);
        }
        col_indices.push_back(idx);
      }
      ARROW_ASSIGN_OR_RAISE(auto sub, table_->SelectColumns(col_indices));
      auto projected = make_owned_view(std::move(sub));
      if (!projected) {
        return arrow::Status::Invalid("Failed to build projected view");
      }
      ForwardReadState st;
      st.schema = projected->schema();
      st.num_rows = static_cast<uint64_t>(projected->num_rows());
      st.view = std::move(projected);
      return st;
    }

   private:
    TablePtr table_;
    InvertedColumnIndexer::Ptr inv_;
  };

  // Build a 100-row sealed IPC view so both ScalarScan compiled predicate and
  // DocFilter's precomputed fast path (inv_count * 8 < total_rows) and early
  // BF path are exercised.
  constexpr int kRows = 100;
  arrow::StringBuilder uid_b;
  arrow::UInt64Builder did_b;
  arrow::Int32Builder tag_b;
  arrow::Int32Builder val_b;
  for (int i = 0; i < kRows; ++i) {
    ASSERT_TRUE(uid_b.Append("pk_" + std::to_string(i)).ok());
    ASSERT_TRUE(did_b.Append(1000ULL + static_cast<uint64_t>(i)).ok());
    ASSERT_TRUE(tag_b.Append(1).ok());
    ASSERT_TRUE(val_b.Append(i + 1).ok());
  }
  std::shared_ptr<arrow::Array> uid_arr, did_arr, tag_arr, val_arr;
  ASSERT_TRUE(uid_b.Finish(&uid_arr).ok());
  ASSERT_TRUE(did_b.Finish(&did_arr).ok());
  ASSERT_TRUE(tag_b.Finish(&tag_arr).ok());
  ASSERT_TRUE(val_b.Finish(&val_arr).ok());
  auto tbl = arrow::Table::Make(
      arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                     arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                     arrow::field("tag", arrow::int32()),
                     arrow::field("val", arrow::int32())}),
      {uid_arr, did_arr, tag_arr, val_arr}, kRows);
  // Inverted index returns valid row 0 and out-of-range row 150 (>= 100).
  auto seg =
      std::make_shared<OobViewSegment>(tbl, std::vector<uint32_t>{0, 150});

  auto schema = std::make_shared<CollectionSchema>("oob_invert_test");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(false)))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "val", DataType::INT32, false))
                  .ok());

  auto make_qinfo = [&](bool with_select_val) {
    auto qinfo = std::make_shared<sqlengine::QueryInfo>();
    qinfo->set_query_topn(10);
    qinfo->set_include_doc_id(true);
    auto inv_cond = std::make_shared<sqlengine::QueryRelNode>();
    inv_cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
    auto inv_lhs = std::make_shared<sqlengine::QueryIDNode>("tag");
    inv_lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto inv_rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
    inv_rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(inv_lhs);
    inv_cond->set_right(inv_rhs);
    qinfo->set_invert_cond(inv_cond);

    auto fwd_cond = std::make_shared<sqlengine::QueryRelNode>();
    fwd_cond->set_op(sqlengine::QueryNodeOp::Q_GT);
    auto fwd_lhs = std::make_shared<sqlengine::QueryIDNode>("val");
    fwd_lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto fwd_rhs = std::make_shared<sqlengine::QueryConstantNode>("0");
    fwd_rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    fwd_cond->set_left(fwd_lhs);
    fwd_cond->set_right(fwd_rhs);
    qinfo->set_filter_cond(fwd_cond);

    qinfo->add_forward_filter_schema_ptr("val", schema->get_field("val"));
    if (with_select_val) {
      qinfo->add_select_item_schema_ptr("val", schema->get_field("val"));
    }
    return qinfo;
  };

  auto exec_res =
      sqlengine::ScalarScanExecutor::execute(*schema, {seg}, make_qinfo(true));
  ASSERT_FALSE(exec_res.has_value());
  EXPECT_EQ(exec_res.error().code(), StatusCode::INTERNAL_ERROR);

  // delete_by_filter uses execute_doc_ids: must also error instead of silently
  // returning partial doc IDs.
  auto ids_res = sqlengine::ScalarScanExecutor::execute_doc_ids(
      *schema, {seg}, make_qinfo(false));
  ASSERT_FALSE(ids_res.has_value());
  EXPECT_EQ(ids_res.error().code(), StatusCode::INTERNAL_ERROR);

  auto valid = std::make_shared<OobViewSegment>(
      tbl, std::vector<uint32_t>{0, 5, 7, 42, 63, 99});
  for (auto mode : {sqlengine::ForwardFilterMode::kPrecomputed,
                    sqlengine::ForwardFilterMode::kPerCandidate}) {
    sqlengine::DocFilter hybrid(
        valid, make_qinfo(false),
        std::make_unique<cp::Expression>(
            cp::greater(cp::field_ref("val"), cp::literal(int32_t{6}))),
        mode);
    ASSERT_TRUE(hybrid.compute_filter().ok());
    std::vector<uint64_t> ids{99, 0, 63, 42, 100, UINT64_MAX, 7};
    for (int i = 0; i < kRows; ++i) {
      ids.push_back(i);
    }
    ExpectBatchParity(hybrid, ids);
    EXPECT_TRUE(hybrid.callback_error().ok());
    EXPECT_FALSE(hybrid.is_filtered(7));
    EXPECT_TRUE(hybrid.is_filtered(5));
    EXPECT_TRUE(hybrid.is_filtered(8));
  }

  // DocFilter precomputed IPC compiled predicate & early BF paths must also
  // reject out-of-range inverted candidate IDs.
  for (float bf_ratio : {-1.0f, 1.0f}) {
    SCOPED_TRACE(bf_ratio);
    sqlengine::DocFilter df(seg, make_qinfo(false),
                            std::make_unique<cp::Expression>(cp::greater(
                                cp::field_ref("val"), cp::literal(int32_t{0}))),
                            sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = df.compute_filter(bf_ratio);
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.code(), StatusCode::INTERNAL_ERROR);
  }

  // Pure inverted BF path (no forward filter) must also reject out-of-range
  // inverted candidate IDs.
  {
    auto pure_inv_qinfo = std::make_shared<sqlengine::QueryInfo>();
    auto inv_cond = std::make_shared<sqlengine::QueryRelNode>();
    inv_cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
    auto inv_lhs = std::make_shared<sqlengine::QueryIDNode>("tag");
    inv_lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto inv_rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
    inv_rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(inv_lhs);
    inv_cond->set_right(inv_rhs);
    pure_inv_qinfo->set_invert_cond(inv_cond);
    sqlengine::DocFilter df(seg, pure_inv_qinfo, nullptr,
                            sqlengine::ForwardFilterMode::kNone);
    auto st = df.compute_filter(/*bf_ratio=*/1.0f);
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.code(), StatusCode::INTERNAL_ERROR);
  }

  // Full-bitmap intersection path (high inverted cardinality: inv_count * 8 >=
  // total_rows -> evaluate_precomputed_via_arrow) must also reject OOB IDs
  // against the scanned forward row count even when doc_count_snapshot is 0.
  {
    std::vector<uint32_t> dense_ids;
    for (uint32_t i = 0; i < 25; ++i) {
      dense_ids.push_back(i);
    }
    dense_ids.push_back(150);
    auto dense_seg = std::make_shared<OobViewSegment>(tbl, dense_ids);
    dense_seg->zero_doc_count_snapshot = true;
    sqlengine::DocFilter df(dense_seg, make_qinfo(false),
                            std::make_unique<cp::Expression>(cp::greater(
                                cp::field_ref("val"), cp::literal(int32_t{0}))),
                            sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = df.compute_filter(/*bf_ratio=*/-1.0f);
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.code(), StatusCode::INTERNAL_ERROR);
  }
}

TEST_P(IpcForwardFilterReadTest,
       EmptyDeleteSealedIpcSkipsDeletionLookupAndObservesLiveDelete) {
  class CountingFilter : public Segment::DeletionFilter {
   public:
    bool range_is_clean() const override {
      return false;
    }
    bool is_filtered(uint64_t id) const override {
      calls.fetch_add(1, std::memory_order_relaxed);
      return id == 0;
    }
    mutable std::atomic<int> calls{0};
  };

  class ZeroDeleteViewSegment : public MockSegment {
   public:
    explicit ZeroDeleteViewSegment(TablePtr table)
        : table_(std::move(table)),
          counting_filter_(std::make_shared<CountingFilter>()) {}

    bool has_deletes{false};
    mutable std::atomic<int> with_deletion_requests{0};

    DeletionFilter::Ptr get_deletion_filter() override {
      return has_deletes ? counting_filter_ : nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool with_deletion) override {
      if (with_deletion) {
        with_deletion_requests.fetch_add(1, std::memory_order_relaxed);
      }
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) {
          return arrow::Status::Invalid("Unknown column: ", name);
        }
        col_indices.push_back(idx);
      }
      ARROW_ASSIGN_OR_RAISE(auto sub, table_->SelectColumns(col_indices));
      auto projected = make_owned_view(std::move(sub));
      if (!projected) {
        return arrow::Status::Invalid("Failed to build projected view");
      }
      ForwardReadState st;
      st.schema = projected->schema();
      st.num_rows = static_cast<uint64_t>(projected->num_rows());
      st.view = std::move(projected);
      if (with_deletion) {
        st.deletion_filter = counting_filter_;
      }
      return st;
    }

    int filter_calls() const {
      return counting_filter_->calls.load(std::memory_order_relaxed);
    }

   private:
    TablePtr table_;
    std::shared_ptr<CountingFilter> counting_filter_;
  };

  // Part A: ScalarScanExecutor takes the zero-deletion fast path when the
  // segment has no deletions (never requesting SealedDeletionFilter or calling
  // is_filtered), and still applies deletion filtering once deletes exist.
  arrow::StringBuilder uid_b;
  arrow::UInt64Builder did_b;
  arrow::Int32Builder val_b;
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(uid_b.Append("pk_" + std::to_string(i)).ok());
    ASSERT_TRUE(did_b.Append(100ULL + static_cast<uint64_t>(i)).ok());
    ASSERT_TRUE(val_b.Append(i).ok());
  }
  std::shared_ptr<arrow::Array> uid_arr, did_arr, val_arr;
  ASSERT_TRUE(uid_b.Finish(&uid_arr).ok());
  ASSERT_TRUE(did_b.Finish(&did_arr).ok());
  ASSERT_TRUE(val_b.Finish(&val_arr).ok());
  auto tbl = arrow::Table::Make(
      arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                     arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                     arrow::field("val", arrow::int32())}),
      {uid_arr, did_arr, val_arr}, 4);
  auto seg = std::make_shared<ZeroDeleteViewSegment>(tbl);
  auto schema = std::make_shared<CollectionSchema>("zero_delete_fast_path");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "val", DataType::INT32, false))
                  .ok());

  auto make_scan_qinfo = [&]() {
    auto qinfo = std::make_shared<sqlengine::QueryInfo>();
    qinfo->set_query_topn(4);
    qinfo->add_select_item_schema_ptr("val", schema->get_field("val"));
    return qinfo;
  };

  auto res =
      sqlengine::ScalarScanExecutor::execute(*schema, {seg}, make_scan_qinfo());
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res.value().size(), 4u);
  EXPECT_EQ(seg->with_deletion_requests.load(), 0);
  EXPECT_EQ(seg->filter_calls(), 0);

  seg->has_deletes = true;
  auto res_del =
      sqlengine::ScalarScanExecutor::execute(*schema, {seg}, make_scan_qinfo());
  ASSERT_TRUE(res_del.has_value()) << res_del.error().message();
  ASSERT_EQ(res_del.value().size(), 3u);
  EXPECT_GT(seg->with_deletion_requests.load(), 0);
  EXPECT_GT(seg->filter_calls(), 0);
  EXPECT_EQ(res_del.value()[0]->pk(), "pk_1");

  // Part B: On a real sealed IPC segment with zero initial deletions,
  // SealedDeletionFilter short-circuits via DeleteStore::empty() yet still
  // observes a subsequent live mark_deleted().
  ASSERT_NO_FATAL_FAILURE(create(16));
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  ASSERT_NO_FATAL_FAILURE(reopen_persisted(false));
  EXPECT_EQ(segment_->get_deletion_filter(), nullptr);
  auto state = segment_->prepare_forward_read({}, true);
  ASSERT_TRUE(state.ok());
  ASSERT_NE(state->deletion_filter, nullptr);
  EXPECT_FALSE(state->deletion_filter->is_filtered(0));
  deletes_->mark_deleted(10000);
  EXPECT_TRUE(state->deletion_filter->is_filtered(0));
  EXPECT_FALSE(state->deletion_filter->is_filtered(1));
}

TEST_P(IpcForwardFilterReadTest,
       BfUncompilableMultiChunkAndWideConcatByteBudget) {
  const auto reg_s = EnsureContainOpRegistered();
  ASSERT_TRUE(reg_s.ok()) << reg_s.ToString();

  class RangeInvertIndexer : public InvertedColumnIndexer {
   public:
    explicit RangeInvertIndexer(size_t count)
        : InvertedColumnIndexer(ctx_), count_(count) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *bm = roaring_bitmap_create();
      for (size_t i = 0; i < count_; ++i) {
        roaring_bitmap_add(bm, static_cast<uint32_t>(i));
      }
      return std::make_shared<InvertedSearchResult>(bm);
    }

   private:
    RocksdbContext ctx_;
    size_t count_;
  };

  class MultiChunkViewSegment : public MockSegment {
   public:
    MultiChunkViewSegment(TablePtr table, size_t inv_count)
        : table_(std::move(table)),
          inv_(std::make_shared<RangeInvertIndexer>(inv_count)) {}

    DeletionFilter::Ptr get_deletion_filter() override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return static_cast<uint64_t>(table_->num_rows());
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "tag" ? inv_ : nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool) override {
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) {
          return arrow::Status::Invalid("Unknown column: ", name);
        }
        col_indices.push_back(idx);
      }
      ARROW_ASSIGN_OR_RAISE(auto sub, table_->SelectColumns(col_indices));
      auto view = make_owned_view(std::move(sub));
      if (!view) {
        return arrow::Status::Invalid("Failed to build ForwardReadView");
      }
      ForwardReadState st;
      st.schema = view->schema();
      st.num_rows = static_cast<uint64_t>(view->num_rows());
      st.view = std::move(view);
      return st;
    }

   private:
    TablePtr table_;
    InvertedColumnIndexer::Ptr inv_;
  };

  auto make_bf_qinfo = [](const std::string &fwd_col, DataType fwd_type) {
    auto qinfo = std::make_shared<sqlengine::QueryInfo>();
    auto inv_cond = std::make_shared<sqlengine::QueryRelNode>();
    inv_cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
    auto lhs = std::make_shared<sqlengine::QueryIDNode>("tag");
    lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
    rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(lhs);
    inv_cond->set_right(rhs);
    qinfo->set_invert_cond(inv_cond);
    auto field = std::make_shared<FieldSchema>(fwd_col, fwd_type, false);
    qinfo->add_forward_filter_schema_ptr(fwd_col, field.get());
    return std::make_pair(qinfo, field);
  };

  // Part A: True multi-chunk (4 distinct chunks) ForwardReadView for both
  // complex LIKE (with '_') and ARRAY_INT32 contain_any (> 16 BF candidates).
  {
    constexpr int kChunks = 4;
    constexpr int kRowsPerChunk = 25;
    constexpr int kTotal = kChunks * kRowsPerChunk;
    arrow::ArrayVector text_chunks;
    arrow::ArrayVector tag_chunks;
    for (int c = 0; c < kChunks; ++c) {
      arrow::StringBuilder sb;
      auto val_builder = std::make_shared<arrow::Int32Builder>();
      arrow::ListBuilder lb(arrow::default_memory_pool(), val_builder);
      for (int r = 0; r < kRowsPerChunk; ++r) {
        const int row = c * kRowsPerChunk + r;
        const std::string s = (row % 3 == 0 ? "hit_" : "mis_") +
                              std::to_string(row % 10) + "_end";
        ASSERT_TRUE(sb.Append(s).ok());
        ASSERT_TRUE(lb.Append().ok());
        ASSERT_TRUE(val_builder->Append(row % 5).ok());
        ASSERT_TRUE(val_builder->Append((row + 2) % 5).ok());
      }
      std::shared_ptr<arrow::Array> s_arr, l_arr;
      ASSERT_TRUE(sb.Finish(&s_arr).ok());
      ASSERT_TRUE(lb.Finish(&l_arr).ok());
      text_chunks.push_back(std::move(s_arr));
      tag_chunks.push_back(std::move(l_arr));
    }
    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("text", arrow::utf8()),
                       arrow::field("tags", arrow::list(arrow::int32()))}),
        {std::make_shared<arrow::ChunkedArray>(std::move(text_chunks)),
         std::make_shared<arrow::ChunkedArray>(std::move(tag_chunks))},
        kTotal);
    auto full_view = make_owned_view(tbl);
    ASSERT_NE(full_view, nullptr);
    ASSERT_EQ(full_view->column(0)->arrays().size(),
              static_cast<size_t>(kChunks));
    ASSERT_EQ(full_view->column(1)->arrays().size(),
              static_cast<size_t>(kChunks));

    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kTotal);

    // Uncompilable complex LIKE ('hit___end' has '_' wildcard).
    {
      auto [qinfo, field_keepalive] = make_bf_qinfo("text", DataType::STRING);
      auto expr = std::make_unique<cp::Expression>(
          cp::call("match_like", {cp::field_ref("text")},
                   cp::MatchSubstringOptions("hit___end")));
      sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                  sqlengine::ForwardFilterMode::kPrecomputed);
      ASSERT_TRUE(filter.compute_filter(1.0f).ok());
      auto bf = filter.get_bf_by_keys_and_update(1.0f);
      ASSERT_TRUE(bf.has_value());
      std::vector<uint64_t> expected;
      for (int i = 0; i < kTotal; ++i) {
        if (i % 3 == 0) expected.push_back(static_cast<uint64_t>(i));
      }
      EXPECT_EQ(*bf, expected);
    }

    // Uncompilable ARRAY_INT32 contain_any across 4 chunks.
    {
      auto [qinfo, field_keepalive] =
          make_bf_qinfo("tags", DataType::ARRAY_INT32);
      arrow::Int32Builder vb;
      ASSERT_TRUE(vb.Append(1).ok());
      std::shared_ptr<arrow::Array> val_set;
      ASSERT_TRUE(vb.Finish(&val_set).ok());
      auto opts = std::make_shared<sqlengine::ContainOp::Options>(
          sqlengine::ContainOp::Args{std::move(val_set),
                                     DataType::ARRAY_INT32});
      auto expr = std::make_unique<cp::Expression>(
          cp::call("contain_any", {cp::field_ref("tags")}, opts));
      sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                  sqlengine::ForwardFilterMode::kPrecomputed);
      ASSERT_TRUE(filter.compute_filter(1.0f).ok());
      auto bf = filter.get_bf_by_keys_and_update(1.0f);
      ASSERT_TRUE(bf.has_value());
      std::vector<uint64_t> expected;
      for (int i = 0; i < kTotal; ++i) {
        if ((i % 5) == 1 || ((i + 2) % 5) == 1) {
          expected.push_back(static_cast<uint64_t>(i));
        }
      }
      EXPECT_EQ(*bf, expected);
    }
  }

  // Part B: Virtual >2 GiB cross-chunk STRING candidates (200 shared 16 MiB
  // chunks = 3,200 rows = 3.2 GiB total, using only 16 MiB RAM). Without
  // proactive 64 MiB byte-budget splitting, arrow::Concatenate overflows 32-bit
  // string offsets (> INT32_MAX) and fails with Status::Invalid.
  {
    constexpr int kChunks = 200;
    constexpr int kRowsPerChunk = 16;
    constexpr int kTotal = kChunks * kRowsPerChunk;
    const std::string pad(1024 * 1024 - 6, 'x');
    arrow::StringBuilder sb;
    for (int r = 0; r < kRowsPerChunk; ++r) {
      const std::string prefix = (r % 2 == 0 ? "hit_0_" : "mis_0_");
      ASSERT_TRUE(sb.Append(prefix + pad).ok());
    }
    std::shared_ptr<arrow::Array> shared_chunk;
    ASSERT_TRUE(sb.Finish(&shared_chunk).ok());
    arrow::ArrayVector chunks(kChunks, shared_chunk);
    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("payload", arrow::utf8())}),
        {std::make_shared<arrow::ChunkedArray>(std::move(chunks))}, kTotal);
    auto full_view = make_owned_view(tbl);
    ASSERT_NE(full_view, nullptr);
    ASSERT_EQ(full_view->column(0)->arrays().size(),
              static_cast<size_t>(kChunks));

    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kTotal);
    auto [qinfo, field_keepalive] = make_bf_qinfo("payload", DataType::STRING);
    auto expr = std::make_unique<cp::Expression>(
        cp::call("match_like", {cp::field_ref("payload")},
                 cp::MatchSubstringOptions("hit___%")));
    sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = filter.compute_filter(1.0f);
    ASSERT_TRUE(st.ok()) << st.message();
    auto bf = filter.get_bf_by_keys_and_update(1.0f);
    ASSERT_TRUE(bf.has_value());
    std::vector<uint64_t> expected;
    expected.reserve(kTotal / 2);
    for (int i = 0; i < kTotal; i += 2) {
      expected.push_back(static_cast<uint64_t>(i));
    }
    EXPECT_EQ(*bf, expected);
  }

  // Part C: Virtual >2 GiB cross-chunk nested ARRAY_STRING (List<String>)
  // candidates (200 shared 16 MiB chunks = 3,200 rows = 3.2 GiB child strings).
  // Proves nested kOpaque columns enforce pre-Take byte budgets and split
  // before Take/Concatenate can OOM or overflow 32-bit child offsets.
  {
    constexpr int kChunks = 200;
    constexpr int kRowsPerChunk = 16;
    constexpr int kTotal = kChunks * kRowsPerChunk;
    const std::string pad(1024 * 1024 - 6, 'y');
    const std::string hit_val = "hit_0_" + pad;
    const std::string mis_val = "mis_0_" + pad;
    auto val_builder = std::make_shared<arrow::StringBuilder>();
    arrow::ListBuilder lb(arrow::default_memory_pool(), val_builder);
    for (int r = 0; r < kRowsPerChunk; ++r) {
      ASSERT_TRUE(lb.Append().ok());
      ASSERT_TRUE(val_builder->Append(r % 2 == 0 ? hit_val : mis_val).ok());
    }
    std::shared_ptr<arrow::Array> shared_chunk;
    ASSERT_TRUE(lb.Finish(&shared_chunk).ok());
    arrow::ArrayVector chunks(kChunks, shared_chunk);
    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("tags", arrow::list(arrow::utf8()))}),
        {std::make_shared<arrow::ChunkedArray>(std::move(chunks))}, kTotal);
    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kTotal);
    auto [qinfo, field_keepalive] =
        make_bf_qinfo("tags", DataType::ARRAY_STRING);

    arrow::StringBuilder vb;
    ASSERT_TRUE(vb.Append(hit_val).ok());
    std::shared_ptr<arrow::Array> val_set;
    ASSERT_TRUE(vb.Finish(&val_set).ok());
    auto opts = std::make_shared<sqlengine::ContainOp::Options>(
        sqlengine::ContainOp::Args{std::move(val_set), DataType::ARRAY_STRING});
    auto expr = std::make_unique<cp::Expression>(
        cp::call("contain_any", {cp::field_ref("tags")}, opts));
    sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = filter.compute_filter(1.0f);
    ASSERT_TRUE(st.ok()) << st.message();
    auto bf = filter.get_bf_by_keys_and_update(1.0f);
    ASSERT_TRUE(bf.has_value());
    std::vector<uint64_t> expected;
    expected.reserve(kTotal / 2);
    for (int i = 0; i < kTotal; i += 2) {
      expected.push_back(static_cast<uint64_t>(i));
    }
    EXPECT_EQ(*bf, expected);
  }

  // Part D: Multi-column exact-64 MiB exhaustion edge case.
  // Column 0 (`col_a`) consumes exact 64 MiB (67,108,864 bytes) on n = 64 rows,
  // leaving remaining_budget == 0 for Column 1 (`col_b`, 64 shared 34 MiB
  // chunks = 2.176 GiB virtual). Column 1 must still enforce the budget and
  // split instead of disabling budget checks and overflowing 2 GiB Concatenate.
  {
    constexpr int kTotal = 64;
    constexpr int64_t kExact64MiB = 64LL * 1024 * 1024;
    constexpr int64_t kOffsetsBytes =
        (kTotal + 1) * static_cast<int64_t>(sizeof(int32_t));
    constexpr int64_t kRow0Len = 1024 * 1024 - kOffsetsBytes;
    constexpr int64_t kOtherLen = 1024 * 1024;
    const std::string pad0(static_cast<size_t>(kRow0Len - 6), 'a');
    const std::string pad1(static_cast<size_t>(kOtherLen - 6), 'a');
    arrow::StringBuilder sb_a;
    for (int r = 0; r < kTotal; ++r) {
      const std::string prefix = (r % 2 == 0 ? "hit_0_" : "mis_0_");
      ASSERT_TRUE(sb_a.Append(prefix + (r == 0 ? pad0 : pad1)).ok());
    }
    std::shared_ptr<arrow::Array> col_a_arr;
    ASSERT_TRUE(sb_a.Finish(&col_a_arr).ok());
    ASSERT_EQ(arrow::util::TotalBufferSize(*col_a_arr), kExact64MiB);

    arrow::StringBuilder sb_b;
    const std::string pad_b(34 * 1024 * 1024 - 6, 'b');
    ASSERT_TRUE(sb_b.Append("hit_0_" + pad_b).ok());
    std::shared_ptr<arrow::Array> col_b_chunk;
    ASSERT_TRUE(sb_b.Finish(&col_b_chunk).ok());
    arrow::ArrayVector col_b_chunks(kTotal, col_b_chunk);

    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("col_a", arrow::utf8()),
                       arrow::field("col_b", arrow::utf8())}),
        {std::make_shared<arrow::ChunkedArray>(col_a_arr),
         std::make_shared<arrow::ChunkedArray>(std::move(col_b_chunks))},
        kTotal);
    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kTotal);

    auto [qinfo, field_a] = make_bf_qinfo("col_a", DataType::STRING);
    auto field_b =
        std::make_shared<FieldSchema>("col_b", DataType::STRING, false);
    qinfo->add_forward_filter_schema_ptr("col_b", field_b.get());
    auto expr = std::make_unique<cp::Expression>(
        cp::and_(cp::call("match_like", {cp::field_ref("col_a")},
                          cp::MatchSubstringOptions("hit___%")),
                 cp::call("match_like", {cp::field_ref("col_b")},
                          cp::MatchSubstringOptions("hit___%"))));
    sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = filter.compute_filter(1.0f);
    ASSERT_TRUE(st.ok()) << st.message();
    auto bf = filter.get_bf_by_keys_and_update(1.0f);
    ASSERT_TRUE(bf.has_value());
    std::vector<uint64_t> expected;
    for (int i = 0; i < kTotal; i += 2) {
      expected.push_back(static_cast<uint64_t>(i));
    }
    EXPECT_EQ(*bf, expected);
  }

  // Part E: Single-chunk ARRAY_BOOL (64 rows x 1,048,576 bools = 8 MiB
  // bit-packed payload, 256 MiB temporary int32 child-indices in Arrow
  // ListTake). Post-Take TotalBufferSize is only 8 MiB (<< 64 MiB), so this
  // can ONLY split if pre-Take nested estimation includes child-index overhead.
  {
    ASSERT_TRUE(EnsureTestRecordBfBatchOpRegistered().ok());
    constexpr int kRows = 64;
    constexpr int64_t kBoolsPerRow = 1024 * 1024;
    constexpr int64_t kTotalBools = static_cast<int64_t>(kRows) * kBoolsPerRow;
    auto bool_buf_res = arrow::AllocateBuffer((kTotalBools + 7) / 8);
    ASSERT_TRUE(bool_buf_res.ok());
    std::memset((*bool_buf_res)->mutable_data(), 0xAA,
                static_cast<size_t>((*bool_buf_res)->size()));
    auto bool_arr = std::make_shared<arrow::BooleanArray>(
        kTotalBools, std::move(*bool_buf_res));
    auto off_buf_res = arrow::AllocateBuffer(
        (kRows + 1) * static_cast<int64_t>(sizeof(int32_t)));
    ASSERT_TRUE(off_buf_res.ok());
    auto *offsets = reinterpret_cast<int32_t *>((*off_buf_res)->mutable_data());
    for (int r = 0; r <= kRows; ++r) {
      offsets[r] = static_cast<int32_t>(r * kBoolsPerRow);
    }
    auto list_arr = std::make_shared<arrow::ListArray>(
        arrow::list(arrow::boolean()), kRows, std::move(*off_buf_res),
        std::move(bool_arr));
    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("flags", arrow::list(arrow::boolean()))}),
        {std::make_shared<arrow::ChunkedArray>(std::move(list_arr))}, kRows);
    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kRows);
    auto [qinfo, field_keepalive] =
        make_bf_qinfo("flags", DataType::ARRAY_BOOL);
    auto expr = std::make_unique<cp::Expression>(
        cp::call("test_record_bf_batch", {cp::field_ref("flags")}));

    std::vector<int64_t> batch_sizes;
    g_recorded_bf_batch_sizes = &batch_sizes;
    sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = filter.compute_filter(1.0f);
    g_recorded_bf_batch_sizes = nullptr;
    ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_GE(batch_sizes.size(), 4u);
    int64_t total_seen = 0;
    for (int64_t sz : batch_sizes) {
      EXPECT_LE(sz, 16)
          << "Expected pre-Take child-index budget to split ARRAY_BOOL batch";
      total_seen += sz;
    }
    EXPECT_EQ(total_seen, kRows);
  }

  // Part F: Single-chunk 128 MiB ARRAY_STRING (128 rows x 1 MiB string in ONE
  // chunk). Proves pre-Take estimation rejects n=128 BEFORE Arrow Take
  // allocates a 128 MiB throwaway copy (without pre-Take, n=128 allocates
  // >= 128 MiB before post-Take discards it, pushing total allocations >= 256
  // MiB instead of ~128 MiB).
  {
    ASSERT_TRUE(EnsureTestRecordBfBatchOpRegistered().ok());
    constexpr int kRows = 128;
    const std::string payload(1024 * 1024, 'z');
    auto val_builder = std::make_shared<arrow::StringBuilder>();
    arrow::ListBuilder lb(arrow::default_memory_pool(), val_builder);
    for (int r = 0; r < kRows; ++r) {
      ASSERT_TRUE(lb.Append().ok());
      ASSERT_TRUE(val_builder->Append(payload).ok());
    }
    std::shared_ptr<arrow::Array> single_chunk;
    ASSERT_TRUE(lb.Finish(&single_chunk).ok());
    auto tbl = arrow::Table::Make(
        arrow::schema({arrow::field("tags", arrow::list(arrow::utf8()))}),
        {std::make_shared<arrow::ChunkedArray>(std::move(single_chunk))},
        kRows);
    auto seg = std::make_shared<MultiChunkViewSegment>(tbl, kRows);
    auto [qinfo, field_keepalive] =
        make_bf_qinfo("tags", DataType::ARRAY_STRING);
    auto expr = std::make_unique<cp::Expression>(
        cp::call("test_record_bf_batch", {cp::field_ref("tags")}));

    std::vector<int64_t> batch_sizes;
    g_recorded_bf_batch_sizes = &batch_sizes;
    const int64_t alloc_before =
        arrow::default_memory_pool()->total_bytes_allocated();
    sqlengine::DocFilter filter(seg, qinfo, std::move(expr),
                                sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = filter.compute_filter(1.0f);
    const int64_t alloc_after =
        arrow::default_memory_pool()->total_bytes_allocated();
    g_recorded_bf_batch_sizes = nullptr;
    ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_GE(batch_sizes.size(), 2u);
    int64_t total_seen = 0;
    for (int64_t sz : batch_sizes) {
      EXPECT_LE(sz, 64)
          << "Expected pre-Take nested budget to split 128 MiB ARRAY_STRING";
      total_seen += sz;
    }
    EXPECT_EQ(total_seen, kRows);
    EXPECT_LT(alloc_after - alloc_before, 192LL * 1024 * 1024)
        << "Pre-Take check should avoid allocating a throwaway 128 MiB Take";
  }
}

TEST_P(IpcForwardFilterReadTest,
       SmallTopkRowInterpreterToArrowSimdSwitchAt8192) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  class InstrumentedSealedViewSegment : public MockSegment {
   public:
    explicit InstrumentedSealedViewSegment(TablePtr table)
        : table_(std::move(table)) {}

    mutable std::atomic<int> scan_calls{0};

    DeletionFilter::Ptr get_deletion_filter() override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return static_cast<uint64_t>(table_->num_rows());
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool) override {
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) {
          return arrow::Status::Invalid("Unknown column: ", name);
        }
        col_indices.push_back(idx);
      }
      ARROW_ASSIGN_OR_RAISE(auto sub, table_->SelectColumns(col_indices));
      auto view = make_owned_view(std::move(sub));
      if (!view) {
        return arrow::Status::Invalid("Failed to build ForwardReadView");
      }
      ForwardReadState st;
      st.schema = view->schema();
      st.num_rows = static_cast<uint64_t>(view->num_rows());
      st.view = std::move(view);
      return st;
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      scan_calls.fetch_add(1, std::memory_order_relaxed);
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) return nullptr;
        col_indices.push_back(idx);
      }
      auto sub = table_->SelectColumns(col_indices);
      if (!sub.ok()) return nullptr;
      auto reader = std::make_shared<arrow::TableBatchReader>(*sub);
      reader->set_chunksize(4096);
      return reader;
    }

   private:
    TablePtr table_;
  };

  constexpr int kNumRows = 12000;
  const std::unordered_set<int> kHitRows{100, 8191, 8192, 8193, 11999};
  arrow::StringBuilder uid_b;
  arrow::UInt64Builder did_b;
  arrow::Int32Builder spec_b;
  arrow::Int32Builder num_b;
  for (int i = 0; i < kNumRows; ++i) {
    ASSERT_TRUE(uid_b.Append("p" + std::to_string(i)).ok());
    ASSERT_TRUE(did_b.Append(static_cast<uint64_t>(i)).ok());
    ASSERT_TRUE(spec_b.Append(kHitRows.count(i) ? 1 : 0).ok());
    ASSERT_TRUE(num_b.Append(i).ok());
  }
  std::shared_ptr<arrow::Array> uid_arr, did_arr, spec_arr, num_arr;
  ASSERT_TRUE(uid_b.Finish(&uid_arr).ok());
  ASSERT_TRUE(did_b.Finish(&did_arr).ok());
  ASSERT_TRUE(spec_b.Finish(&spec_arr).ok());
  ASSERT_TRUE(num_b.Finish(&num_arr).ok());
  auto tbl = arrow::Table::Make(
      arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                     arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                     arrow::field("special", arrow::int32()),
                     arrow::field("row_num", arrow::int32())}),
      {uid_arr, did_arr, spec_arr, num_arr}, kNumRows);
  auto seg = std::make_shared<InstrumentedSealedViewSegment>(tbl);

  auto schema = std::make_shared<CollectionSchema>(
      "probe_switch",
      std::vector<FieldSchema::Ptr>{
          std::make_shared<FieldSchema>("special", DataType::INT32, false),
          std::make_shared<FieldSchema>("row_num", DataType::INT32, false),
      });

  auto run_topk = [&](int topk) {
    seg->scan_calls.store(0, std::memory_order_relaxed);
    auto qinfo = std::make_shared<sqlengine::QueryInfo>();
    qinfo->set_query_topn(static_cast<size_t>(topk));
    qinfo->add_select_item_schema_ptr("row_num", schema->get_field("row_num"));
    qinfo->add_forward_filter_schema_ptr("special",
                                         schema->get_field("special"));
    auto cond = std::make_shared<sqlengine::QueryRelNode>();
    cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
    auto lhs = std::make_shared<sqlengine::QueryIDNode>("special");
    lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
    rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    cond->set_left(lhs);
    cond->set_right(rhs);
    qinfo->set_filter_cond(cond);

    auto res = sqlengine::ScalarScanExecutor::execute(*schema, {seg}, qinfo);
    EXPECT_TRUE(res.has_value())
        << (res.has_value() ? "" : res.error().message());
    std::vector<int32_t> out;
    if (res.has_value()) {
      for (const auto &doc : *res) {
        out.push_back(doc->get<int32_t>("row_num").value());
      }
    }
    return out;
  };

  // topk=1 and topk=2 are satisfied wholly within [0, 8192) -> stays in
  // row_interpreter with 0 calls to segment->scan().
  EXPECT_EQ(run_topk(1), (std::vector<int32_t>{100}));
  EXPECT_EQ(seg->scan_calls.load(), 0);
  EXPECT_EQ(run_topk(2), (std::vector<int32_t>{100, 8191}));
  EXPECT_EQ(seg->scan_calls.load(), 0);

  // topk=3 and topk=10 cross row 8192 -> switches seamlessly to Arrow SIMD
  // (scan_calls == 1) with zero skips or duplicates across 8191 -> 8192.
  EXPECT_EQ(run_topk(3), (std::vector<int32_t>{100, 8191, 8192}));
  EXPECT_EQ(seg->scan_calls.load(), 1);
  EXPECT_EQ(run_topk(10), (std::vector<int32_t>{100, 8191, 8192, 8193, 11999}));
  EXPECT_EQ(seg->scan_calls.load(), 1);
}

TEST_P(IpcForwardFilterReadTest,
       ParallelIpcDeleteByFilterCrosses4096FlushBatch) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  class SealedViewDeleteSegment : public MockSegment {
   public:
    SealedViewDeleteSegment(size_t total_rows, size_t hit_count,
                            uint64_t gid_base) {
      arrow::UInt64Builder gid_b;
      arrow::Int32Builder tag_b;
      EXPECT_TRUE(gid_b.Reserve(static_cast<int64_t>(total_rows)).ok());
      EXPECT_TRUE(tag_b.Reserve(static_cast<int64_t>(total_rows)).ok());
      for (size_t i = 0; i < total_rows; ++i) {
        gid_b.UnsafeAppend(gid_base + static_cast<uint64_t>(i));
        tag_b.UnsafeAppend(i < hit_count ? 1 : 0);
      }
      std::shared_ptr<arrow::Array> gid_arr, tag_arr;
      EXPECT_TRUE(gid_b.Finish(&gid_arr).ok());
      EXPECT_TRUE(tag_b.Finish(&tag_arr).ok());
      table_ = arrow::Table::Make(
          arrow::schema({arrow::field(GLOBAL_DOC_ID, arrow::uint64()),
                         arrow::field("tag", arrow::int32())}),
          {std::move(gid_arr), std::move(tag_arr)},
          static_cast<int64_t>(total_rows));
    }

    mutable std::atomic<int> gid_materialize_flushes{0};

    DeletionFilter::Ptr get_deletion_filter() override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return static_cast<uint64_t>(table_->num_rows());
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool) override {
      if (columns.size() == 1 && columns[0] == GLOBAL_DOC_ID) {
        gid_materialize_flushes.fetch_add(1, std::memory_order_relaxed);
      }
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) {
          return arrow::Status::Invalid("Unknown column: ", name);
        }
        col_indices.push_back(idx);
      }
      ARROW_ASSIGN_OR_RAISE(auto sub, table_->SelectColumns(col_indices));
      auto view = make_owned_view(std::move(sub));
      if (!view) {
        return arrow::Status::Invalid("Failed to build ForwardReadView");
      }
      ForwardReadState st;
      st.schema = view->schema();
      st.num_rows = static_cast<uint64_t>(view->num_rows());
      st.view = std::move(view);
      return st;
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      std::vector<int> col_indices;
      col_indices.reserve(columns.size());
      for (const auto &name : columns) {
        const int idx = table_->schema()->GetFieldIndex(name);
        if (idx < 0) return nullptr;
        col_indices.push_back(idx);
      }
      auto sub = table_->SelectColumns(col_indices);
      if (!sub.ok()) return nullptr;
      return std::make_shared<arrow::TableBatchReader>(*sub);
    }

   private:
    TablePtr table_;
  };

  auto schema = std::make_shared<CollectionSchema>(
      "parallel_ipc_delete_4096",
      std::vector<FieldSchema::Ptr>{
          std::make_shared<FieldSchema>("tag", DataType::INT32, false)});
  auto qinfo = std::make_shared<sqlengine::QueryInfo>();
  qinfo->set_query_topn(
      static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  qinfo->add_select_item_schema_ptr("tag", schema->get_field("tag"));
  qinfo->add_forward_filter_schema_ptr("tag", schema->get_field("tag"));
  auto cond = std::make_shared<sqlengine::QueryRelNode>();
  cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
  auto lhs = std::make_shared<sqlengine::QueryIDNode>("tag");
  lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
  auto rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
  rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
  cond->set_left(lhs);
  cond->set_right(rhs);
  qinfo->set_filter_cond(cond);

  // 3 segments x 25,000 rows = 75,000 rows (>= 65,536 parallel threshold).
  // seg1 & seg0 each match 5,000 rows, crossing MatchedRowCollector's 4,096-row
  // flush threshold twice (4,096 + 904) via ForwardReadView fast path.
  constexpr size_t kSegRows = 25000;
  constexpr size_t kHitsPerSeg = 5000;
  auto seg0 =
      std::make_shared<SealedViewDeleteSegment>(kSegRows, kHitsPerSeg, 100000);
  auto seg1 =
      std::make_shared<SealedViewDeleteSegment>(kSegRows, kHitsPerSeg, 200000);
  auto seg2 = std::make_shared<SealedViewDeleteSegment>(kSegRows, 0, 300000);

  auto ids = sqlengine::ScalarScanExecutor::execute_doc_ids(
      *schema, {seg0, seg1, seg2}, qinfo);
  ASSERT_TRUE(ids.has_value()) << ids.error().message();
  ASSERT_EQ(ids->size(), kHitsPerSeg * 2);
  for (size_t i = 0; i < kHitsPerSeg; ++i) {
    EXPECT_EQ((*ids)[i], 200000u + i);
    EXPECT_EQ((*ids)[kHitsPerSeg + i], 100000u + i);
  }
  EXPECT_EQ(seg1->gid_materialize_flushes.load(), 2);
  EXPECT_EQ(seg0->gid_materialize_flushes.load(), 2);
  EXPECT_EQ(seg2->gid_materialize_flushes.load(), 0);
}

TEST_P(ForwardFilterReadTest,
       AddColumnPreservesDocCountSnapshotAndRejectsOobInvertId) {
  constexpr size_t kRows = 24;
  ASSERT_NO_FATAL_FAILURE(create(kRows));
  ASSERT_NO_FATAL_FAILURE(reopen_persisted());
  EXPECT_EQ(segment_->doc_count_snapshot(), kRows);

  // add_column appends an extra BlockType::SCALAR block of kRows docs.
  // doc_count_snapshot() must still return kRows (not 2 * kRows).
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  ASSERT_TRUE(segment_->add_column(extra, "7", AddColumnOptions()).ok());
  EXPECT_EQ(segment_->doc_count_snapshot(), kRows);

  auto extra2 = std::make_shared<FieldSchema>("extra2", DataType::INT32, true);
  ASSERT_TRUE(segment_->add_column(extra2, "9", AddColumnOptions()).ok());
  EXPECT_EQ(segment_->doc_count_snapshot(), kRows);

  class CustomIdsInvertIndexer : public InvertedColumnIndexer {
   public:
    explicit CustomIdsInvertIndexer(std::vector<uint32_t> ids)
        : InvertedColumnIndexer(ctx_), ids_(std::move(ids)) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *bm = roaring_bitmap_create();
      for (uint32_t id : ids_) {
        roaring_bitmap_add(bm, id);
      }
      return std::make_shared<InvertedSearchResult>(bm);
    }

   private:
    RocksdbContext ctx_;
    std::vector<uint32_t> ids_;
  };

  class PostDdlInvertProxySegment : public MockSegment {
   public:
    using MockSegment::fetch;
    PostDdlInvertProxySegment(Segment::Ptr inner, std::vector<uint32_t> ids)
        : inner_(std::move(inner)),
          inv_(std::make_shared<CustomIdsInvertIndexer>(std::move(ids))) {}

    DeletionFilter::Ptr get_deletion_filter() override {
      return inner_->get_deletion_filter();
    }

    uint64_t doc_count_snapshot() const override {
      return inner_->doc_count_snapshot();
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "i32" ? inv_ : nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool with_deletions) override {
      return inner_->prepare_forward_read(columns, with_deletions);
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      return inner_->fetch(columns, indices);
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      return inner_->scan(columns);
    }

   private:
    Segment::Ptr inner_;
    InvertedColumnIndexer::Ptr inv_;
  };

  auto make_qinfo = [&]() {
    auto qinfo = std::make_shared<sqlengine::QueryInfo>();
    qinfo->set_query_topn(10);
    qinfo->add_select_item_schema_ptr("i32", schema_->get_field("i32"));
    auto inv_cond = std::make_shared<sqlengine::QueryRelNode>();
    inv_cond->set_op(sqlengine::QueryNodeOp::Q_EQ);
    auto lhs = std::make_shared<sqlengine::QueryIDNode>("i32");
    lhs->set_op(sqlengine::QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<sqlengine::QueryConstantNode>("1");
    rhs->set_op(sqlengine::QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(lhs);
    inv_cond->set_right(rhs);
    qinfo->set_invert_cond(inv_cond);
    return qinfo;
  };

  // Row ID 24 is out of range for a 24-row segment (even though adding 2
  // scalar columns previously inflated segment_meta_->doc_count() to 72).
  {
    auto oob_seg = std::make_shared<PostDdlInvertProxySegment>(
        segment_, std::vector<uint32_t>{0, static_cast<uint32_t>(kRows)});
    sqlengine::DocFilter df(oob_seg, make_qinfo(), nullptr,
                            sqlengine::ForwardFilterMode::kPrecomputed);
    EXPECT_FALSE(df.compute_filter(1.0f).ok());

    auto scan_res = sqlengine::ScalarScanExecutor::execute(*schema_, {oob_seg},
                                                           make_qinfo());
    EXPECT_FALSE(scan_res.has_value());
  }

  // In-bounds row IDs {0, 23} still succeed cleanly on the post-DDL segment.
  {
    auto ok_seg = std::make_shared<PostDdlInvertProxySegment>(
        segment_, std::vector<uint32_t>{0, static_cast<uint32_t>(kRows - 1)});
    sqlengine::DocFilter df(ok_seg, make_qinfo(), nullptr,
                            sqlengine::ForwardFilterMode::kPrecomputed);
    auto st = df.compute_filter(1.0f);
    ASSERT_TRUE(st.ok()) << st.message();
    auto bf = df.get_bf_by_keys_and_update(1.0f);
    ASSERT_TRUE(bf.has_value());
    EXPECT_EQ(*bf, (std::vector<uint64_t>{0, kRows - 1}));

    auto scan_res = sqlengine::ScalarScanExecutor::execute(*schema_, {ok_seg},
                                                           make_qinfo());
    ASSERT_TRUE(scan_res.has_value()) << scan_res.error().message();
    EXPECT_EQ(scan_res->size(), 2u);
  }
}

INSTANTIATE_TEST_SUITE_P(PersistedStores, ForwardFilterReadTest,
                         testing::Bool());
INSTANTIATE_TEST_SUITE_P(SealedIpc, IpcForwardFilterReadTest,
                         testing::Values(true));
}  // namespace zvec::test
