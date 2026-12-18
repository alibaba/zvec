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

#include "db/sqlengine/executor/scalar_scan.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>
#include <arrow/array/array_primitive.h>
#include <arrow/compute/api.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/filter_expr_builder.h"
#include "db/sqlengine/executor/flat_bitset.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "db/sqlengine/planner/invert_search.h"
#include "db/sqlengine/planner/optimizer.h"

namespace zvec::sqlengine {
namespace cp = ::arrow::compute;
namespace {

Status status_from_arrow(const arrow::Status &status, const char *prefix) {
  if (status.IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
  }
  return Status::InternalError(prefix, status.ToString());
}

// Extracts up to `max_take` non-deleted matching row offsets from a RecordBatch
// evaluated by `bound_expr` (or all non-deleted rows if `bound_expr` is null).
Status extract_batch_selected_offsets(const arrow::RecordBatch &batch,
                                      uint64_t base_row,
                                      const cp::Expression *bound_expr,
                                      cp::ExecContext *exec_ctx,
                                      const IndexFilter *live_del,
                                      size_t max_take,
                                      std::vector<uint32_t> *out_offsets) {
  out_offsets->clear();
  const int64_t num_rows = batch.num_rows();
  if (num_rows <= 0 || max_take == 0) {
    return Status::OK();
  }

  if (!bound_expr) {
    const size_t cap = std::min(max_take, static_cast<size_t>(num_rows));
    out_offsets->reserve(std::min<size_t>(cap, 4096));
    if (!live_del) {
      out_offsets->resize(cap);
      for (size_t i = 0; i < cap; ++i) {
        (*out_offsets)[i] = static_cast<uint32_t>(i);
      }
      return Status::OK();
    }
    for (int64_t i = 0; i < num_rows && out_offsets->size() < max_take; ++i) {
      if (!live_del->is_filtered(base_row + static_cast<uint64_t>(i))) {
        out_offsets->push_back(static_cast<uint32_t>(i));
      }
    }
    return Status::OK();
  }

  cp::ExecBatch exec_batch(batch);
  auto eval_res =
      cp::ExecuteScalarExpression(*bound_expr, exec_batch, exec_ctx);
  if (!eval_res.ok()) {
    return status_from_arrow(eval_res.status(),
                             "Execute forward filter expression failed: ");
  }
  arrow::Datum datum = eval_res.MoveValueUnsafe();
  if (datum.is_scalar()) {
    if (datum.type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Forward filter expression is not boolean");
    }
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    if (!scalar.is_valid || !scalar.value) {
      return Status::OK();
    }
    const size_t cap = std::min(max_take, static_cast<size_t>(num_rows));
    out_offsets->reserve(std::min<size_t>(cap, 4096));
    if (!live_del) {
      out_offsets->resize(cap);
      for (size_t i = 0; i < cap; ++i) {
        (*out_offsets)[i] = static_cast<uint32_t>(i);
      }
    } else {
      for (int64_t i = 0; i < num_rows && out_offsets->size() < max_take; ++i) {
        if (!live_del->is_filtered(base_row + static_cast<uint64_t>(i))) {
          out_offsets->push_back(static_cast<uint32_t>(i));
        }
      }
    }
    return Status::OK();
  }

  if (!datum.is_array() || datum.type()->id() != arrow::Type::BOOL) {
    return Status::InternalError("Forward filter expression is not boolean");
  }
  auto bool_arr =
      std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
  if (bool_arr->length() != num_rows) {
    return Status::InternalError("Forward filter result length mismatch");
  }

  for (int64_t pos = 0; pos < num_rows && out_offsets->size() < max_take;
       pos += 64) {
    const size_t n = static_cast<size_t>(std::min<int64_t>(64, num_rows - pos));
    uint64_t word = bit_detail::load_arrow_bool_match_word(*bool_arr, pos, n);
    while (word != 0 && out_offsets->size() < max_take) {
      const uint32_t bit = bit_detail::ctz64(word);
      const uint32_t local_row = static_cast<uint32_t>(pos) + bit;
      if (!live_del || !live_del->is_filtered(base_row + local_row)) {
        out_offsets->push_back(local_row);
      }
      word &= (word - 1);
    }
  }
  return Status::OK();
}

// Appends materialized Docs for `rows` from `segment` into `out_docs`.
Status materialize_rows_into_docs(const Segment &segment,
                                  const QueryInfo &query_info,
                                  const std::vector<int> &rows,
                                  DocPtrList *out_docs) {
  if (rows.empty()) {
    return Status::OK();
  }
  const size_t start = out_docs->size();
  out_docs->resize(start + rows.size());
  std::vector<Doc *> ptrs(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    auto doc = std::make_shared<Doc>();
    ptrs[i] = doc.get();
    (*out_docs)[start + i] = std::move(doc);
  }
  return DocMaterializer::materialize_single_segment(segment, query_info, rows,
                                                     nullptr, ptrs.data());
}

// Bounded row collector shared across scalar scan paths.
// When materializing global doc IDs (e.g. delete_by_filter), flushes in chunks
// of at most kDocIdFlushBatch rows so working memory stays bounded even on
// full-segment deletes.
struct MatchedRowCollector {
  static constexpr size_t kDocIdFlushBatch = 4096;

  const Segment *segment{nullptr};
  size_t limit{0};
  std::vector<uint64_t> *out_doc_ids{nullptr};
  std::vector<int> rows;
  size_t total_collected{0};
  Status status{Status::OK()};

  MatchedRowCollector(const Segment *seg, size_t max_rows,
                      std::vector<uint64_t> *doc_ids, size_t reserve_hint)
      : segment(seg), limit(max_rows), out_doc_ids(doc_ids) {
    rows.reserve(reserve_hint);
  }

  size_t remaining() const {
    return total_collected < limit ? limit - total_collected : 0;
  }

  bool push(int row) {
    if (!status.ok() || total_collected >= limit) {
      return false;
    }
    rows.push_back(row);
    ++total_collected;
    if (out_doc_ids && rows.size() >= kDocIdFlushBatch) {
      status = DocMaterializer::materialize_global_doc_ids(*segment, rows,
                                                           out_doc_ids);
      rows.clear();
      if (!status.ok()) {
        return false;
      }
    }
    return total_collected < limit;
  }

  Status finish(const QueryInfo &seg_info, DocPtrList *out_docs) {
    if (!status.ok()) {
      return status;
    }
    if (out_doc_ids) {
      status = DocMaterializer::materialize_global_doc_ids(*segment, rows,
                                                           out_doc_ids);
      rows.clear();
      return status;
    }
    return materialize_rows_into_docs(*segment, seg_info, rows, out_docs);
  }
};

Status validate_invert_max_id(const InvertedSearchResult &inv,
                              uint64_t num_rows) {
  if (inv.count() == 0) {
    return Status::OK();
  }
  uint64_t max_id = 0;
  if (const auto *rb = inv.roaring_bitmap()) {
    max_id = roaring_bitmap_maximum(rb);
  } else {
    auto iter = const_cast<InvertedSearchResult &>(inv).create_iterator();
    for (; iter && iter->valid(); iter->next()) {
      max_id = std::max<uint64_t>(max_id, iter->doc_id());
    }
  }
  if (max_id >= num_rows ||
      max_id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::InternalError("Inverted candidate row ID out of range: id=",
                                 max_id, " num_rows=", num_rows);
  }
  return Status::OK();
}

// Evaluates a batch of candidate row IDs fetched from `segment` against
// `forward_filter` using Arrow Compute (fallback for Writing/Parquet or
// predicates outside row_interpreter). Backs off on Arrow CapacityError so
// wide filter columns never fail due to the 2 GiB StringBuilder offset limit.
Status filter_candidate_ids_via_arrow(
    const Segment &segment, const std::vector<std::string> &filter_cols,
    const cp::Expression &forward_filter, const std::vector<int> &candidate_ids,
    size_t max_take, std::vector<int> *out_matched) {
  if (candidate_ids.empty() || max_take == 0) {
    return Status::OK();
  }
  constexpr size_t kTargetFilterBatchBytes = 32 * 1024 * 1024;
  std::vector<int> sub_ids;
  cp::ExecContext exec_ctx(arrow::default_memory_pool());
  std::optional<cp::Expression> bound;
  std::vector<uint32_t> local_offsets;

  size_t batch_limit = candidate_ids.size();
  size_t off = 0;
  while (off < candidate_ids.size() && out_matched->size() < max_take) {
    const size_t n = std::min(batch_limit, candidate_ids.size() - off);
    const std::vector<int> *req_ids = &candidate_ids;
    if (off != 0 || n != candidate_ids.size()) {
      sub_ids.assign(
          candidate_ids.begin() + static_cast<std::ptrdiff_t>(off),
          candidate_ids.begin() + static_cast<std::ptrdiff_t>(off + n));
      req_ids = &sub_ids;
    }

    auto table_res = segment.fetch(filter_cols, *req_ids);
    if (!table_res.ok()) {
      if (table_res.status().IsCapacityError() && n > 1) {
        batch_limit = std::max<size_t>(1, n / 2);
        continue;
      }
      return status_from_arrow(table_res.status(),
                               "Fetch forward filter columns failed: ");
    }
    auto table = std::move(*table_res);
    if (!table || table->num_rows() != static_cast<int64_t>(n)) {
      return Status::InternalError("Fetch forward filter columns failed");
    }
    if (!bound.has_value()) {
      auto bind_res = forward_filter.Bind(*table->schema());
      if (!bind_res.ok()) {
        return Status::InternalError("Bind forward filter failed: ",
                                     bind_res.status().ToString());
      }
      bound = bind_res.MoveValueUnsafe();
      if (!bound->type() || bound->type()->id() != arrow::Type::BOOL) {
        return Status::InternalError(
            "Forward filter expression is not boolean");
      }
    }

    arrow::TableBatchReader reader(*table);
    std::shared_ptr<arrow::RecordBatch> batch;
    size_t base = 0;
    while (out_matched->size() < max_take) {
      auto s = reader.ReadNext(&batch);
      if (!s.ok()) {
        return status_from_arrow(s, "Read filter table batch failed: ");
      }
      if (!batch) {
        break;
      }
      const size_t need = max_take - out_matched->size();
      auto st = extract_batch_selected_offsets(*batch, 0, &(*bound), &exec_ctx,
                                               nullptr, need, &local_offsets);
      if (!st.ok()) return st;
      for (uint32_t local_off : local_offsets) {
        out_matched->push_back(candidate_ids[off + base + local_off]);
      }
      base += static_cast<size_t>(batch->num_rows());
    }

    const int64_t table_bytes = arrow::util::TotalBufferSize(*table);
    table.reset();
    off += n;
    if (off < candidate_ids.size() && table_bytes > 0) {
      const size_t bytes = static_cast<size_t>(table_bytes);
      const size_t avg_row_bytes = std::max<size_t>(1, (bytes + n - 1) / n);
      const size_t target_rows = kTargetFilterBatchBytes / avg_row_bytes;
      batch_limit =
          std::clamp<size_t>(target_rows, size_t{1}, candidate_ids.size());
    }
  }
  return Status::OK();
}

// Runs InvertScan on a single segment, producing up to `remaining` matching
// local row IDs (and materializing into either `out_docs` or `out_doc_ids`).
Status run_invert_scan_segment(const Segment::Ptr &segment, QueryInfo &seg_info,
                               const cp::Expression *forward_filter,
                               size_t remaining, DocPtrList *out_docs,
                               std::vector<uint64_t> *out_doc_ids) {
  if (remaining == 0) {
    return Status::OK();
  }
  InvertSearch search(segment.get());
  auto invert_res = search.exec_invert_cond_tree(seg_info.invert_cond().get());
  if (!invert_res) {
    return invert_res.error();
  }
  auto &inv = invert_res.value();
  if (!inv || inv->count() == 0) {
    return Status::OK();
  }

  const uint64_t doc_count = segment->doc_count_snapshot();
  if (doc_count > 0 || segment->meta() != nullptr) {
    auto range_status = validate_invert_max_id(*inv, doc_count);
    if (!range_status.ok()) {
      return range_status;
    }
  }

  // Re-check deletion state after inverted search to minimize race window.
  IndexFilter::Ptr live_del = segment->get_filter();
  if (live_del) {
    auto prep = segment->prepare_forward_read({}, true);
    if (prep.ok() && prep->deletion_filter) {
      live_del = std::move(prep->deletion_filter);
    }
  }
  const IndexFilter *del_ptr = live_del.get();

  // Check pure constant forward filter once up front.
  const auto &filter_cols = seg_info.get_forward_filter_field_names();
  if (forward_filter && filter_cols.empty()) {
    auto const_match = FilterExprBuilder::EvalConstantBool(*forward_filter);
    if (!const_match) return const_match.error();
    if (!const_match.value()) return Status::OK();
    forward_filter = nullptr;
  }

  MatchedRowCollector collector(segment.get(), remaining, out_doc_ids,
                                std::min<size_t>(remaining, 1024));

  if (!forward_filter) {
    auto accept = [&](uint64_t id) -> bool {
      if (id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        collector.status = Status::InternalError(
            "Inverted candidate row ID out of range: id=", id);
        return false;
      }
      if (del_ptr && del_ptr->is_filtered(id)) {
        return true;
      }
      return collector.push(static_cast<int>(id));
    };
    if (inv->roaring_bitmap() != nullptr) {
      inv->visit_bitmap_ids([&](uint32_t id) { return accept(id); });
    } else {
      auto iter = inv->create_iterator();
      for (; iter && iter->valid(); iter->next()) {
        if (!accept(iter->doc_id())) break;
      }
    }
    if (!collector.status.ok()) return collector.status;
  } else {
    // Try zero-copy compiled row predicate on sealed IPC segments first.
    std::unique_ptr<row_interpreter::CompiledPredicate> pred;
    uint64_t view_rows = 0;
    auto prepared = segment->prepare_forward_read(filter_cols, false);
    if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    prepared.status().message());
    }
    if (prepared.ok() && prepared->view) {
      view_rows = prepared->num_rows;
      auto bind_res = forward_filter->Bind(*prepared->schema);
      if (!bind_res.ok()) {
        return Status::InternalError("Bind forward filter failed: ",
                                     bind_res.status().ToString());
      }
      auto bound = bind_res.MoveValueUnsafe();
      if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
        return Status::InternalError(
            "Forward filter expression is not boolean");
      }
      auto compiled = DocFilter::TryCompileRowPredicate(bound, *prepared->view);
      if (!compiled.ok()) {
        return status_from_arrow(compiled.status(),
                                 "Compile forward filter failed: ");
      }
      pred = compiled.MoveValueUnsafe();
    }

    if (pred) {
      int64_t batch_rows[64];
      bool batch_matches[64];
      size_t batch_len = 0;
      auto flush_pred = [&]() -> bool {
        if (batch_len == 0) {
          return collector.status.ok() && collector.remaining() > 0;
        }
        if (pred->match_many(batch_rows, batch_len, batch_matches) > 0) {
          for (size_t i = 0; i < batch_len && collector.remaining() > 0; ++i) {
            if (batch_matches[i]) {
              if (!collector.push(static_cast<int>(batch_rows[i]))) {
                batch_len = 0;
                return false;
              }
            }
          }
        }
        batch_len = 0;
        return collector.status.ok() && collector.remaining() > 0;
      };
      auto visit = [&](uint64_t id) -> bool {
        if (id >= view_rows ||
            id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
          collector.status = Status::InternalError(
              "Inverted candidate row ID out of range: id=", id,
              " num_rows=", view_rows);
          return false;
        }
        if (del_ptr && del_ptr->is_filtered(id)) {
          return true;
        }
        batch_rows[batch_len++] = static_cast<int64_t>(id);
        if (batch_len == 64) {
          return flush_pred();
        }
        return true;
      };
      if (inv->roaring_bitmap() != nullptr) {
        inv->visit_bitmap_ids([&](uint32_t id) { return visit(id); });
      } else {
        auto iter = inv->create_iterator();
        for (; iter && iter->valid(); iter->next()) {
          if (!visit(iter->doc_id())) break;
        }
      }
      if (collector.status.ok() && collector.remaining() > 0) {
        flush_pred();
      }
      if (!collector.status.ok()) return collector.status;
    } else {
      // Fallback (Writing/Parquet or complex expressions such as CONTAIN_*):
      // stream inverted IDs in bounded batches and fetch ONLY filter columns.
      const size_t batch_cap =
          std::min<size_t>(std::max<size_t>(remaining, 256),
                           MatchedRowCollector::kDocIdFlushBatch);
      std::vector<int> batch_ids;
      batch_ids.reserve(batch_cap);
      std::vector<int> batch_matched;
      batch_matched.reserve(batch_cap);
      Status batch_status = Status::OK();

      auto flush_arrow = [&]() -> bool {
        if (batch_ids.empty()) {
          return collector.status.ok() && collector.remaining() > 0;
        }
        batch_matched.clear();
        batch_status = filter_candidate_ids_via_arrow(
            *segment, filter_cols, *forward_filter, batch_ids,
            collector.remaining(), &batch_matched);
        batch_ids.clear();
        if (!batch_status.ok()) return false;
        for (int row : batch_matched) {
          if (!collector.push(row)) {
            return false;
          }
        }
        return collector.status.ok() && collector.remaining() > 0;
      };
      auto visit = [&](uint64_t id) -> bool {
        if (id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
          batch_status = Status::InternalError(
              "Inverted candidate row ID out of range: id=", id);
          return false;
        }
        if (del_ptr && del_ptr->is_filtered(id)) {
          return true;
        }
        batch_ids.push_back(static_cast<int>(id));
        if (batch_ids.size() >= batch_cap) {
          return flush_arrow();
        }
        return true;
      };
      if (inv->roaring_bitmap() != nullptr) {
        inv->visit_bitmap_ids([&](uint32_t id) { return visit(id); });
      } else {
        auto iter = inv->create_iterator();
        for (; iter && iter->valid(); iter->next()) {
          if (!visit(iter->doc_id())) break;
        }
      }
      if (batch_status.ok() && collector.status.ok() &&
          collector.remaining() > 0) {
        flush_arrow();
      }
      if (!batch_status.ok()) {
        return batch_status;
      }
    }
  }

  return collector.finish(seg_info, out_docs);
}

// Single-pass scan path for Writing/Parquet segments (and MockSegment):
// avoids double-reading row groups or calling arrow::compute::Filter to copy
// full output batches. Also handles the internal ID-only path cleanly.
Status run_single_pass_forward_scan(const Segment::Ptr &segment,
                                    QueryInfo &seg_info,
                                    const cp::Expression *forward_filter,
                                    size_t remaining, DocPtrList *out_docs,
                                    std::vector<uint64_t> *out_doc_ids) {
  std::vector<std::string> scan_cols;
  std::unordered_set<std::string> seen;
  auto add_col = [&](const std::string &col) {
    if (col != LOCAL_ROW_ID && seen.insert(col).second) {
      scan_cols.push_back(col);
    }
  };
  if (out_doc_ids) {
    add_col(GLOBAL_DOC_ID);
  } else {
    for (const auto &col : seg_info.get_selected_scalar_field_names()) {
      add_col(col);
    }
  }
  if (forward_filter) {
    for (const auto &col : seg_info.get_forward_filter_field_names()) {
      add_col(col);
    }
  }

  auto reader = segment->scan(scan_cols);
  if (!reader || !reader->schema()) {
    return Status::InternalError("Scan forward columns failed");
  }
  // Re-check deletion state AFTER scan() captures its snapshot so a concurrent
  // first delete arriving before scan() is never missed.
  IndexFilter::Ptr live_del = segment->get_filter();
  const IndexFilter *del_ptr = live_del.get();

  std::optional<cp::Expression> bound_expr;
  if (forward_filter) {
    auto bind_res = forward_filter->Bind(*reader->schema());
    if (!bind_res.ok()) {
      return Status::InternalError("Bind forward filter failed: ",
                                   bind_res.status().ToString());
    }
    bound_expr = bind_res.MoveValueUnsafe();
    if (!bound_expr->type() || bound_expr->type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Forward filter expression is not boolean");
    }
  }

  cp::ExecContext exec_ctx(arrow::default_memory_pool());
  std::shared_ptr<arrow::RecordBatch> batch;
  std::vector<uint32_t> selected_offsets;
  uint64_t base_row = 0;
  size_t produced = 0;

  while (produced < remaining) {
    auto s = reader->ReadNext(&batch);
    if (!s.ok()) {
      return status_from_arrow(s, "Read forward scan batch failed: ");
    }
    if (!batch) {
      break;
    }
    const int64_t num_rows = batch->num_rows();
    if (num_rows <= 0) {
      continue;
    }
    const size_t need = remaining - produced;
    auto st = extract_batch_selected_offsets(
        *batch, base_row, bound_expr ? &(*bound_expr) : nullptr, &exec_ctx,
        del_ptr, need, &selected_offsets);
    if (!st.ok()) {
      return st;
    }
    if (!selected_offsets.empty()) {
      if (out_doc_ids) {
        auto id_col = batch->GetColumnByName(GLOBAL_DOC_ID);
        if (!id_col) {
          return Status::InternalError("Column not found in scan batch: [",
                                       GLOBAL_DOC_ID, "]");
        }
        if (id_col->type()->id() != arrow::Type::UINT64) {
          return Status::InternalError("Invalid GLOBAL_DOC_ID column type: ",
                                       id_col->type()->ToString());
        }
        if (id_col->length() != num_rows) {
          return Status::InternalError(
              "GLOBAL_DOC_ID column length mismatch in scan batch: expected=",
              num_rows, " actual=", id_col->length());
        }
        const auto *id_arr =
            static_cast<const arrow::UInt64Array *>(id_col.get());
        for (uint32_t off : selected_offsets) {
          const int64_t idx = static_cast<int64_t>(off);
          if (id_arr->IsNull(idx)) {
            return Status::InternalError(
                "Null GLOBAL_DOC_ID encountered in scan batch");
          }
          out_doc_ids->push_back(id_arr->Value(idx));
        }
      } else {
        auto ms = DocMaterializer::materialize_batch_rows(
            *segment, seg_info, *batch, base_row, selected_offsets.data(),
            selected_offsets.size(), out_docs);
        if (!ms.ok()) {
          return ms;
        }
      }
      produced += selected_offsets.size();
    }
    base_row += static_cast<uint64_t>(num_rows);
  }
  return Status::OK();
}

// Runs ForwardScan on a single segment. Uses zero-copy ID-first materialization
// on sealed IPC segments (with ForwardReadView) and single-pass streaming
// materialization on Writing/Parquet segments.
Status run_forward_scan_segment(const Segment::Ptr &segment,
                                QueryInfo &seg_info,
                                const cp::Expression *forward_filter,
                                size_t remaining, DocPtrList *out_docs,
                                std::vector<uint64_t> *out_doc_ids) {
  if (remaining == 0) {
    return Status::OK();
  }
  const auto &filter_cols = seg_info.get_forward_filter_field_names();
  if (forward_filter && filter_cols.empty()) {
    auto const_match = FilterExprBuilder::EvalConstantBool(*forward_filter);
    if (!const_match) return const_match.error();
    if (!const_match.value()) return Status::OK();
    forward_filter = nullptr;
  }

  // Probe for a sealed IPC owning view (fast ID-first path). Only request
  // SealedDeletionFilter when deletions exist so zero-delete scans hit the
  // no-deletion fast path; re-check below so a concurrent first delete stays
  // visible.
  const std::vector<std::string> empty_cols;
  const auto &probe_cols = forward_filter ? filter_cols : empty_cols;
  const bool had_deletions = segment->get_filter() != nullptr;
  auto prepared = segment->prepare_forward_read(probe_cols, had_deletions);
  if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, prepared.status().message());
  }
  if (!prepared.ok() || !prepared->view) {
    return run_single_pass_forward_scan(segment, seg_info, forward_filter,
                                        remaining, out_docs, out_doc_ids);
  }

  auto state = prepared.MoveValueUnsafe();
  // Re-check deletion state after capturing the view so a concurrent first
  // delete is still observed, upgrading to SealedDeletionFilter if available.
  IndexFilter::Ptr live_del = state.deletion_filter;
  if (!live_del) {
    live_del = segment->get_filter();
    if (live_del) {
      auto del_prep = segment->prepare_forward_read({}, true);
      if (del_prep.ok() && del_prep->deletion_filter) {
        live_del = std::move(del_prep->deletion_filter);
      }
    }
  }
  const IndexFilter *del_ptr = live_del.get();

  const uint64_t total_rows = state.num_rows;
  if (total_rows == 0) {
    return Status::OK();
  }

  MatchedRowCollector collector(
      segment.get(), remaining, out_doc_ids,
      std::min<size_t>(remaining, std::min<size_t>(total_rows, 1024)));

  if (!forward_filter) {
    // Unfiltered sealed IPC scan: read ZERO forward columns!
    const uint64_t limit = std::min<uint64_t>(
        total_rows, static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    if (!del_ptr) {
      const size_t take =
          static_cast<size_t>(std::min<uint64_t>(remaining, limit));
      if (!out_doc_ids) {
        collector.rows.resize(take);
        for (size_t i = 0; i < take; ++i) {
          collector.rows[i] = static_cast<int>(i);
        }
        collector.total_collected = take;
      } else {
        for (size_t i = 0; i < take; ++i) {
          if (!collector.push(static_cast<int>(i))) break;
        }
      }
    } else {
      for (uint64_t row = 0; row < limit && collector.remaining() > 0; ++row) {
        if (!del_ptr->is_filtered(row)) {
          if (!collector.push(static_cast<int>(row))) break;
        }
      }
    }
  } else {
    // Small topK on sealed IPC: try row_interpreter directly over the view
    // (avoids creating a RecordBatchReader and temporary BooleanArrays).
    std::unique_ptr<row_interpreter::CompiledPredicate> pred;
    if (remaining <= 256) {
      auto bind_res = forward_filter->Bind(*state.schema);
      if (!bind_res.ok()) {
        return Status::InternalError("Bind forward filter failed: ",
                                     bind_res.status().ToString());
      }
      auto bound = bind_res.MoveValueUnsafe();
      if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
        return Status::InternalError(
            "Forward filter expression is not boolean");
      }
      auto compiled = DocFilter::TryCompileRowPredicate(bound, *state.view);
      if (!compiled.ok()) {
        return status_from_arrow(compiled.status(),
                                 "Compile forward filter failed: ");
      }
      pred = compiled.MoveValueUnsafe();
    }

    if (pred) {
      int64_t batch_rows[64];
      bool batch_matches[64];
      const uint64_t limit = std::min<uint64_t>(
          total_rows,
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
      for (uint64_t base = 0; base < limit && collector.remaining() > 0;
           base += 64) {
        const size_t n =
            static_cast<size_t>(std::min<uint64_t>(64, limit - base));
        for (size_t i = 0; i < n; ++i) {
          batch_rows[i] = static_cast<int64_t>(base + i);
        }
        if (pred->match_many(batch_rows, n, batch_matches) > 0) {
          for (size_t i = 0; i < n && collector.remaining() > 0; ++i) {
            if (batch_matches[i]) {
              const uint64_t row = base + i;
              if (!del_ptr || !del_ptr->is_filtered(row)) {
                if (!collector.push(static_cast<int>(row))) break;
              }
            }
          }
        }
        if (!collector.status.ok()) break;
      }
    } else {
      // Large topK or expressions outside row_interpreter: scan ONLY filter
      // columns using native Arrow Compute SIMD batches (no output columns, no
      // LOCAL_ROW_ID), then materialize only the winning rows from the view.
      auto reader = segment->scan(filter_cols);
      if (!reader || !reader->schema()) {
        return Status::InternalError("Scan forward filter columns failed");
      }
      auto bind_res = forward_filter->Bind(*reader->schema());
      if (!bind_res.ok()) {
        return Status::InternalError("Bind forward filter failed: ",
                                     bind_res.status().ToString());
      }
      auto bound = bind_res.MoveValueUnsafe();
      if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
        return Status::InternalError(
            "Forward filter expression is not boolean");
      }

      cp::ExecContext exec_ctx(arrow::default_memory_pool());
      std::shared_ptr<arrow::RecordBatch> batch;
      std::vector<uint32_t> local_offsets;
      uint64_t base_row = 0;
      while (collector.status.ok() && collector.remaining() > 0) {
        auto s = reader->ReadNext(&batch);
        if (!s.ok()) {
          return status_from_arrow(s, "Read forward filter batch failed: ");
        }
        if (!batch) {
          break;
        }
        const int64_t num_rows = batch->num_rows();
        if (num_rows <= 0) continue;
        auto st = extract_batch_selected_offsets(
            *batch, base_row, &bound, &exec_ctx, del_ptr, collector.remaining(),
            &local_offsets);
        if (!st.ok()) return st;
        for (uint32_t off : local_offsets) {
          const uint64_t row = base_row + off;
          if (row <=
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            if (!collector.push(static_cast<int>(row))) break;
          }
        }
        base_row += static_cast<uint64_t>(num_rows);
      }
    }
  }

  return collector.finish(seg_info, out_docs);
}

Status execute_scalar_impl(const CollectionSchema &schema,
                           const std::vector<Segment::Ptr> &segments,
                           const QueryInfo::Ptr &base_query_info,
                           DocPtrList *out_docs,
                           std::vector<uint64_t> *out_doc_ids) {
  if (!base_query_info) {
    return Status::InvalidArgument("query_info is null");
  }
  const size_t topn = base_query_info->query_topn();
  if (topn == 0 || segments.empty()) {
    return Status::OK();
  }

  // Validate requested vector indexers up front before lazy early-stop so
  // invalid-argument errors are still surfaced consistently.
  if (out_docs && base_query_info->is_include_vector()) {
    for (const auto &seg : segments) {
      for (const auto &vec_field : base_query_info->selected_vector_fields()) {
        if (!seg->get_combined_vector_indexer(vec_field.field_name)) {
          return Status::InvalidArgument("vector indexer not found:",
                                         vec_field.field_name);
        }
      }
    }
  }

  auto optimizer = InvertCondOptimizer::CreateInvertCondOptimizer(
      const_cast<CollectionSchema *>(&schema));
  const bool clone_per_segment =
      (segments.size() > 1) && (base_query_info->invert_cond() != nullptr);
  // Cache ONLY the unbound base Arrow expression for non-rewritten segments.
  std::optional<cp::Expression> cached_base_filter;

  // Traverse segments lazily in reverse order (matching legacy SegmentNode
  // LIFO traversal), stopping immediately once `topn` results are collected.
  for (size_t i = segments.size(); i > 0; --i) {
    const size_t current_count =
        out_doc_ids ? out_doc_ids->size() : out_docs->size();
    if (current_count >= topn) {
      break;
    }
    const size_t remaining = topn - current_count;
    const auto &segment = segments[i - 1];

    QueryInfo::Ptr seg_info =
        clone_per_segment ? base_query_info->clone() : base_query_info;
    bool rewritten = false;
    if (optimizer && seg_info->invert_cond()) {
      rewritten = optimizer->optimize(segment.get(), seg_info.get());
    }

    std::optional<cp::Expression> local_filter;
    const cp::Expression *forward_filter_ptr = nullptr;
    if (seg_info->filter_cond()) {
      if (!rewritten && cached_base_filter.has_value()) {
        forward_filter_ptr = &(*cached_base_filter);
      } else {
        auto parsed =
            FilterExprBuilder::Build(schema, seg_info->filter_cond().get());
        if (!parsed) {
          return parsed.error();
        }
        if (!rewritten) {
          cached_base_filter = std::move(parsed.value());
          forward_filter_ptr = &(*cached_base_filter);
        } else {
          local_filter = std::move(parsed.value());
          forward_filter_ptr = &(*local_filter);
        }
      }
    }

    Status s;
    if (seg_info->invert_cond()) {
      s = run_invert_scan_segment(segment, *seg_info, forward_filter_ptr,
                                  remaining, out_docs, out_doc_ids);
    } else {
      s = run_forward_scan_segment(segment, *seg_info, forward_filter_ptr,
                                   remaining, out_docs, out_doc_ids);
    }
    if (!s.ok()) {
      return s;
    }
  }
  return Status::OK();
}

}  // namespace

Result<DocPtrList> ScalarScanExecutor::execute(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    const QueryInfo::Ptr &base_query_info) {
  DocPtrList docs;
  auto s =
      execute_scalar_impl(schema, segments, base_query_info, &docs, nullptr);
  if (!s.ok()) {
    return tl::make_unexpected(s);
  }
  return docs;
}

Result<std::vector<uint64_t>> ScalarScanExecutor::execute_doc_ids(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    const QueryInfo::Ptr &base_query_info) {
  std::vector<uint64_t> ids;
  auto s =
      execute_scalar_impl(schema, segments, base_query_info, nullptr, &ids);
  if (!s.ok()) {
    return tl::make_unexpected(s);
  }
  return ids;
}

}  // namespace zvec::sqlengine
