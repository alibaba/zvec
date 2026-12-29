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
#include <arrow/api.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/db/doc_iterator.h>
#include "db/common/constants.h"
#include "db/common/read_doc_budget.h"
#include "db/doc_iterator_internal.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/segment/filtering_reader.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec {

namespace {

// Resolve and validate column indices from the reader's schema, once per
// segment reader (the schema is stable across all its batches).
Status resolve_reader_columns(DocIterator::Impl *impl,
                              const arrow::Schema &schema) {
  impl->uid_col = schema.GetFieldIndex(USER_ID);
  if (impl->uid_col < 0 ||
      schema.field(impl->uid_col)->type()->id() != arrow::Type::STRING) {
    return Status::InternalError(
        "Iterator reader is missing the string uid column");
  }
  impl->gdoc_col = schema.GetFieldIndex(GLOBAL_DOC_ID);
  if (impl->gdoc_col < 0 ||
      schema.field(impl->gdoc_col)->type()->id() != arrow::Type::UINT64) {
    return Status::InternalError(
        "Iterator reader is missing the uint64 global doc id column");
  }
  impl->row_id_col = -1;
  if (impl->include_vector && !impl->schema->vector_fields().empty()) {
    impl->row_id_col = schema.GetFieldIndex(LOCAL_ROW_ID);
    if (impl->row_id_col < 0 ||
        schema.field(impl->row_id_col)->type()->id() != arrow::Type::UINT64) {
      return Status::InternalError(
          "Iterator reader is missing the uint64 segment row-id column");
    }
  }
  impl->forward_cols.clear();
  for (const auto &field : impl->schema->forward_fields()) {
    int col = schema.GetFieldIndex(field->name());
    if (col >= 0) {
      impl->forward_cols.emplace_back(field.get(), col);
    }
  }
  return Status::OK();
}

// Materialize rows [begin, end) of the current batch column by column.
// Windows (not batches) bound doc memory, because a Parquet ReadNext
// returns a whole row group (up to ~1M rows).
Status materialize_window(DocIterator::Impl *impl, int64_t begin,
                          int64_t end) try {
  const auto &batch = *impl->current_batch;
  const int64_t num_rows = end - begin;
  const bool can_retry = num_rows > 1 || !impl->force_streaming;
  detail::ReadDocBudget budget(impl->buffered,
                               /*wait_for_reclaim=*/!can_retry);
  if (impl->buffered) {
    budget.reserve_rows(
        num_rows,
        impl->forward_cols.size() +
            (impl->row_id_col >= 0 ? impl->schema->vector_fields().size() : 0));
    budget.reserve_payload(*batch.Slice(begin, num_rows));
    if (can_retry) {
      ailego::ReserveVectorCapacity<false>(impl->batch_docs,
                                           impl->window_memory, num_rows);
    } else {
      ailego::ReserveVectorCapacity(impl->batch_docs, impl->window_memory,
                                    num_rows);
    }
  } else {
    impl->batch_docs.reserve(num_rows);
  }
  for (int64_t i = 0; i < num_rows; i++) {
    impl->batch_docs.push_back(std::make_shared<Doc>());
  }

  const auto *uids = static_cast<const arrow::StringArray *>(
      batch.columns()[impl->uid_col].get());
  const auto *gdocs = static_cast<const arrow::UInt64Array *>(
      batch.columns()[impl->gdoc_col].get());
  for (int64_t i = 0; i < num_rows; i++) {
    impl->batch_docs[i]->set_pk(std::string(uids->GetView(begin + i)));
    impl->batch_docs[i]->set_doc_id(gdocs->Value(begin + i));
  }

  for (const auto &[field, col] : impl->forward_cols) {
    auto s = ConvertArrowColumnToDocFields(
        batch.columns()[col]->Slice(begin, num_rows).get(), *field,
        impl->batch_docs.begin());
    if (!s.ok()) {
      return s;
    }
  }

  if (impl->row_id_col >= 0) {
    const auto *row_ids = static_cast<const arrow::UInt64Array *>(
        batch.columns()[impl->row_id_col].get());
    const auto &seg = impl->segments[impl->current_segment_index];
    for (const auto &field : impl->schema->vector_fields()) {
      auto indexer = seg->get_combined_vector_indexer(field->name());
      if (!indexer) {
        return Status::InternalError("vector indexer missing for field: ",
                                     field->name());
      }
      for (int64_t i = 0; i < num_rows; i++) {
        auto fetched =
            indexer->fetch(static_cast<uint32_t>(row_ids->Value(begin + i)));
        if (!fetched.has_value()) {
          if (fetched.error().code() == StatusCode::RESOURCE_EXHAUSTED)
            return fetched.error();
          // Docs without a value for a vector field are accepted by insert
          // (the write path only warns and skips them, regardless of the
          // schema's nullable flag) — no placeholder, no presence bitmap,
          // and the engine folds "key has no vector" into the same error
          // as a corrupted index, so a missing vector cannot be told apart
          // here: iteration with include_vector fails on such docs
          // (fetch() likewise returns null for them).
          // TODO: propagate the engine's not-exist signal as
          // Status::NotFound and leave the vector field unset instead of
          // failing.
          return Status::InternalError(
              "vector fetch failed, field: ", field->name(), ": ",
              fetched.error().message());
        }
        auto scratch = budget.reserve_vector(*fetched);
        auto s = ConvertVectorDataBufferToDocField(field, fetched.value(),
                                                   impl->batch_docs[i].get());
        if (!s.ok()) {
          return s;
        }
      }
    }
  }

  if (impl->buffered) {
    for (auto &doc : impl->batch_docs) doc = budget.retain(std::move(doc));
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient memory to materialize iterator rows");
}

void release_window(DocIterator::Impl *impl) {
  std::vector<Doc::Ptr>().swap(impl->batch_docs);
  impl->window_memory.retain_at_most(0);
  impl->current_row = 0;
}

// A reader can consume input or hold a column needed for its own output.
// Drop all leases before replaying accepted live rows, at most once per
// segment. A failed streaming attempt can still be retried by the caller.
bool retry_streaming(DocIterator::Impl *impl) {
  release_window(impl);
  impl->current_batch.reset();
  impl->current_reader.reset();
  if (impl->force_streaming) return false;
  impl->force_streaming = true;
  return true;
}

}  // namespace

DocIterator::DocIterator(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

DocIterator::~DocIterator() {
  close();
}

void DocIterator::close() {
  // Idempotent: teardown (slot release, then resources in reverse
  // declaration order) lives in ~Impl, see doc_iterator_internal.h.
  impl_.reset();
}

Result<Doc::Ptr> DocIterator::next() try {
  if (!impl_) {
    return tl::make_unexpected(Status::InternalError("Iterator is closed"));
  }
  if (!impl_->error.ok()) {
    return tl::make_unexpected(impl_->error);
  }

  auto fail = [&](Status status) -> Result<Doc::Ptr> {
    impl_->error = std::move(status);
    impl_->current_reader.reset();
    impl_->current_batch.reset();
    release_window(impl_.get());
    return tl::make_unexpected(impl_->error);
  };

  // Materialize a new window when the current one is exhausted. Readers are
  // opened lazily, at most one segment's reader at a time.
  while (impl_->current_row >= impl_->batch_docs.size()) {
    impl_->batch_docs.clear();
    impl_->current_row = 0;
    if (!impl_->current_batch ||
        impl_->batch_offset >= impl_->current_batch->num_rows()) {
      impl_->current_batch.reset();
      bool loaded = false;
      while (impl_->current_segment_index < impl_->segments.size()) {
        if (!impl_->current_reader) {
          const auto &segment = impl_->segments[impl_->current_segment_index];
          auto scalar_reader =
              impl_->force_streaming
                  ? segment->scan_streaming(impl_->iterator_columns)
                  : segment->scan(impl_->iterator_columns);
          if (!scalar_reader) {
            return fail(
                Status::InternalError("Segment::scan failed during iteration"));
          }
          // Deleted rows are filtered only when the snapshot's delete
          // bitmap is non-empty; otherwise read the segment as-is.
          if (impl_->filter) {
            impl_->current_reader = FilteringReader::Make(
                std::move(scalar_reader), impl_->filter,
                impl_->buffered ? detail::parquet_memory_pool()
                                : arrow::default_memory_pool());
          } else {
            impl_->current_reader = std::move(scalar_reader);
          }
          impl_->replay_rows = impl_->accepted_rows;
          auto rs = resolve_reader_columns(impl_.get(),
                                           *impl_->current_reader->schema());
          if (!rs.ok()) {
            return fail(std::move(rs));
          }
        }
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = impl_->current_reader->ReadNext(&batch);
        if (!status.ok()) {
          if (impl_->buffered && status.IsOutOfMemory()) {
            if (retry_streaming(impl_.get())) continue;
            return tl::make_unexpected(
                Status(StatusCode::RESOURCE_EXHAUSTED, status.message()));
          }
          return fail(
              status.IsOutOfMemory()
                  ? Status(StatusCode::RESOURCE_EXHAUSTED, status.message())
                  : Status::InternalError("ReadNext failed: ",
                                          status.ToString()));
        }
        if (batch && batch->num_rows() > 0) {
          if (impl_->replay_rows >= batch->num_rows()) {
            impl_->replay_rows -= batch->num_rows();
            continue;
          }
          if (impl_->replay_rows > 0) {
            batch = batch->Slice(impl_->replay_rows);
            impl_->replay_rows = 0;
          }
          impl_->current_batch = std::move(batch);
          impl_->batch_offset = 0;
          impl_->window_limit = kMaxRecordBatchNumRows;
          impl_->successful_windows = 0;
          loaded = true;
          break;
        }
        if (!batch) {
          // EOF for this segment: release the reader and advance.
          if (impl_->replay_rows != 0)
            return fail(
                Status::InternalError("Iterator snapshot changed on retry"));
          impl_->current_reader.reset();
          impl_->accepted_rows = 0;
          impl_->force_streaming = false;
          impl_->current_segment_index++;
        }
      }
      if (!loaded) {
        release_window(impl_.get());
        return Doc::Ptr(nullptr);  // all segments consumed
      }
    }

    const int64_t begin = impl_->batch_offset;
    int64_t end =
        std::min(begin + impl_->window_limit, impl_->current_batch->num_rows());
    for (;;) {
      auto ms = materialize_window(impl_.get(), begin, end);
      if (ms.ok()) break;
      if (!impl_->buffered || ms.code() != StatusCode::RESOURCE_EXHAUSTED)
        return fail(std::move(ms));
      if (end - begin == 1) {
        if (retry_streaming(impl_.get())) break;
        return tl::make_unexpected(std::move(ms));
      }
      // No row from a refused window has escaped. Retry a smaller slice
      // without advancing the cursor or pinning the larger slot array.
      release_window(impl_.get());
      impl_->successful_windows = 0;
      impl_->window_limit = std::max<int64_t>(1, (end - begin) / 2);
      end = begin + impl_->window_limit;
    }
    if (!impl_->current_batch) continue;
    impl_->accepted_rows += end - begin;
    // Keep the smaller window under pressure. Probe for recovery after a
    // run of successes so a single wide row does not force single-row reads.
    if (impl_->window_limit < kMaxRecordBatchNumRows &&
        ++impl_->successful_windows == 4) {
      impl_->window_limit =
          std::min(2 * impl_->window_limit, kMaxRecordBatchNumRows);
      impl_->successful_windows = 0;
    }
    impl_->batch_offset = end;
    if (end >= impl_->current_batch->num_rows()) {
      impl_->current_batch.reset();
    }
    impl_->current_row = 0;
  }

  return std::move(impl_->batch_docs[impl_->current_row++]);
} catch (const std::bad_alloc &) {
  if (impl_) {
    release_window(impl_.get());
    impl_->current_batch.reset();
    impl_->current_reader.reset();
  }
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient memory during iteration"));
}

}  // namespace zvec
