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
#include <atomic>
#include <cstdint>
#include <exception>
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
#include "db/common/global_resource.h"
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
  std::vector<int> *out_local_rows{nullptr};
  std::vector<int> rows;
  size_t total_collected{0};
  Status status{Status::OK()};

  MatchedRowCollector(const Segment *seg, size_t max_rows,
                      std::vector<uint64_t> *doc_ids,
                      std::vector<int> *local_rows, size_t reserve_hint)
      : segment(seg),
        limit(max_rows),
        out_doc_ids(doc_ids),
        out_local_rows(local_rows) {
    target_rows().reserve(target_rows().size() + reserve_hint);
  }

  std::vector<int> &target_rows() {
    return out_local_rows ? *out_local_rows : rows;
  }

  size_t remaining() const {
    return total_collected < limit ? limit - total_collected : 0;
  }

  bool push(int row) {
    if (!status.ok() || total_collected >= limit) {
      return false;
    }
    auto &dst = target_rows();
    dst.push_back(row);
    ++total_collected;
    if (!out_local_rows && out_doc_ids && dst.size() >= kDocIdFlushBatch) {
      status = DocMaterializer::materialize_global_doc_ids(*segment, dst,
                                                           out_doc_ids);
      dst.clear();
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
    if (out_local_rows) {
      return Status::OK();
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
// predicates outside row_interpreter). Backs off on Arrow CapacityError and
// persists the 32 MiB byte-budget row cap across calls via
// `byte_budget_row_cap` so wide filter columns stay memory-bounded.
Status filter_candidate_ids_via_arrow(
    const Segment &segment, const std::vector<std::string> &filter_cols,
    const cp::Expression &forward_filter, const std::vector<int> &candidate_ids,
    size_t max_take, size_t max_batch_rows, size_t *byte_budget_row_cap,
    std::vector<int> *out_matched) {
  if (candidate_ids.empty() || max_take == 0) {
    return Status::OK();
  }
  constexpr size_t kTargetFilterBatchBytes = 32 * 1024 * 1024;
  std::vector<int> sub_ids;
  cp::ExecContext exec_ctx(arrow::default_memory_pool());
  std::optional<cp::Expression> bound;
  std::vector<uint32_t> local_offsets;

  size_t cap = (byte_budget_row_cap && *byte_budget_row_cap > 0)
                   ? *byte_budget_row_cap
                   : max_batch_rows;
  size_t batch_limit = std::min(candidate_ids.size(), cap);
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
        if (byte_budget_row_cap) {
          *byte_budget_row_cap = std::min(*byte_budget_row_cap, batch_limit);
        }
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
        return status_from_arrow(bind_res.status(),
                                 "Bind forward filter failed: ");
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
    if (table_bytes > 0) {
      const size_t bytes = static_cast<size_t>(table_bytes);
      const size_t avg_row_bytes = std::max<size_t>(1, (bytes + n - 1) / n);
      const size_t target_rows = std::clamp<size_t>(
          kTargetFilterBatchBytes / avg_row_bytes, size_t{1}, max_batch_rows);
      if (byte_budget_row_cap) {
        *byte_budget_row_cap = target_rows;
      }
      batch_limit = std::min(candidate_ids.size(), target_rows);
    }
  }
  return Status::OK();
}

// Runs InvertScan on a single segment, producing up to `remaining` matching
// local row IDs (and either materializing into `out_docs`/`out_doc_ids` or
// returning raw local row IDs via `out_local_rows` for deferred parallel
// materialization).
Status run_invert_scan_segment(const Segment::Ptr &segment, QueryInfo &seg_info,
                               const cp::Expression *forward_filter,
                               size_t remaining, DocPtrList *out_docs,
                               std::vector<uint64_t> *out_doc_ids,
                               std::vector<int> *out_local_rows = nullptr) {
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
                                out_local_rows,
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
        return status_from_arrow(bind_res.status(),
                                 "Bind forward filter failed: ");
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
      // stream inverted IDs in bounded batches and fetch ONLY filter columns,
      // starting conservatively (<= 1024 rows) until the first batch measures
      // row width, then ramping up while respecting the persistent 32 MiB
      // byte-budget row cap across batches.
      constexpr size_t kMaxInvertArrowBatch = 16384;
      constexpr size_t kInitialInvertArrowBatchMax = 1024;
      size_t byte_budget_row_cap = kMaxInvertArrowBatch;
      size_t batch_cap = std::min<size_t>(std::max<size_t>(remaining, 256),
                                          kInitialInvertArrowBatchMax);
      std::vector<int> batch_ids;
      batch_ids.reserve(batch_cap);
      std::vector<int> batch_matched;
      batch_matched.reserve(batch_cap);
      Status batch_status = Status::OK();

      auto flush_arrow = [&]() -> bool {
        if (batch_ids.empty()) {
          return collector.status.ok() && collector.remaining() > 0;
        }
        const size_t evaluated = batch_ids.size();
        batch_matched.clear();
        batch_status = filter_candidate_ids_via_arrow(
            *segment, filter_cols, *forward_filter, batch_ids,
            collector.remaining(), kMaxInvertArrowBatch, &byte_budget_row_cap,
            &batch_matched);
        batch_ids.clear();
        // Flush already-validated matches from completed sub-batches before
        // returning an error so deferred parallel merging preserves exact
        // serial early-stop semantics when an older segment errors late.
        for (int row : batch_matched) {
          if (!collector.push(row)) {
            return false;
          }
        }
        if (!batch_status.ok()) return false;
        if (collector.status.ok() && collector.remaining() > 0 &&
            batch_matched.size() * 4 < evaluated &&
            batch_cap < byte_budget_row_cap) {
          batch_cap = std::min<size_t>(batch_cap * 2, byte_budget_row_cap);
        } else if (batch_cap > byte_budget_row_cap) {
          batch_cap = byte_budget_row_cap;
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
// full output batches. When `out_local_rows` is non-null (parallel
// multi-segment scan phase), scans ONLY filter columns and returns local row
// IDs so documents are materialized only after LIFO truncation.
Status run_single_pass_forward_scan(
    const Segment::Ptr &segment, QueryInfo &seg_info,
    const cp::Expression *forward_filter, size_t remaining,
    DocPtrList *out_docs, std::vector<uint64_t> *out_doc_ids,
    std::vector<int> *out_local_rows = nullptr) {
  std::vector<std::string> scan_cols;
  std::unordered_set<std::string> seen;
  auto add_col = [&](const std::string &col) {
    if (col != LOCAL_ROW_ID && seen.insert(col).second) {
      scan_cols.push_back(col);
    }
  };
  if (out_local_rows) {
    if (forward_filter) {
      for (const auto &col : seg_info.get_forward_filter_field_names()) {
        add_col(col);
      }
    }
    if (scan_cols.empty()) {
      add_col(GLOBAL_DOC_ID);
    }
  } else {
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
      return status_from_arrow(bind_res.status(),
                               "Bind forward filter failed: ");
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
      if (out_local_rows) {
        for (uint32_t off : selected_offsets) {
          const uint64_t row = base_row + off;
          if (row <=
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            out_local_rows->push_back(static_cast<int>(row));
            ++produced;
          }
        }
      } else if (out_doc_ids) {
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
        produced += selected_offsets.size();
      } else {
        auto ms = DocMaterializer::materialize_batch_rows(
            *segment, seg_info, *batch, base_row, selected_offsets.data(),
            selected_offsets.size(), out_docs);
        if (!ms.ok()) {
          return ms;
        }
        produced += selected_offsets.size();
      }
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
                                std::vector<uint64_t> *out_doc_ids,
                                std::vector<int> *out_local_rows = nullptr) {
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
                                        remaining, out_docs, out_doc_ids,
                                        out_local_rows);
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
      segment.get(), remaining, out_doc_ids, out_local_rows,
      std::min<size_t>(remaining, std::min<size_t>(total_rows, 1024)));

  if (!forward_filter) {
    // Unfiltered sealed IPC scan: read ZERO forward columns!
    const uint64_t limit = std::min<uint64_t>(
        total_rows, static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    if (!del_ptr) {
      const size_t take =
          static_cast<size_t>(std::min<uint64_t>(remaining, limit));
      if (!out_doc_ids || out_local_rows) {
        auto &dst = collector.target_rows();
        const size_t base = dst.size();
        dst.resize(base + take);
        for (size_t i = 0; i < take; ++i) {
          dst[base + i] = static_cast<int>(i);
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
    // Small topK on sealed IPC: probe the leading rows with row_interpreter
    // directly over the view (avoids RecordBatchReader startup for selective
    // early hits). If the probe budget is exhausted without filling
    // `remaining`, switch seamlessly to Arrow Compute SIMD batch scanning for
    // the tail.
    constexpr uint64_t kRowInterpreterProbeRows = 8192;
    std::unique_ptr<row_interpreter::CompiledPredicate> pred;
    if (remaining <= 256) {
      auto bind_res = forward_filter->Bind(*state.schema);
      if (!bind_res.ok()) {
        return status_from_arrow(bind_res.status(),
                                 "Bind forward filter failed: ");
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

    const uint64_t limit = std::min<uint64_t>(
        total_rows, static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    uint64_t resume_row = 0;

    if (pred) {
      int64_t batch_rows[64];
      bool batch_matches[64];
      const uint64_t probe_limit =
          std::min<uint64_t>(limit, kRowInterpreterProbeRows);
      for (uint64_t base = 0; base < probe_limit && collector.remaining() > 0;
           base += 64) {
        const size_t n =
            static_cast<size_t>(std::min<uint64_t>(64, probe_limit - base));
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
      resume_row = probe_limit;
    }

    if (collector.status.ok() && collector.remaining() > 0 &&
        resume_row < limit) {
      // Large topK, expressions outside row_interpreter, or low-selectivity
      // small-topK tail: scan ONLY filter columns using native Arrow Compute
      // SIMD batches, then materialize only the winning rows from the view.
      auto reader = segment->scan(filter_cols);
      if (!reader || !reader->schema()) {
        return Status::InternalError("Scan forward filter columns failed");
      }
      auto bind_res = forward_filter->Bind(*reader->schema());
      if (!bind_res.ok()) {
        return status_from_arrow(bind_res.status(),
                                 "Bind forward filter failed: ");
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
        const uint64_t batch_end = base_row + static_cast<uint64_t>(num_rows);
        if (batch_end <= resume_row) {
          base_row = batch_end;
          continue;
        }
        std::shared_ptr<arrow::RecordBatch> eval_batch = batch;
        uint64_t eval_base = base_row;
        if (base_row < resume_row) {
          const int64_t skip = static_cast<int64_t>(resume_row - base_row);
          eval_batch = batch->Slice(skip);
          eval_base = resume_row;
        }
        auto st = extract_batch_selected_offsets(
            *eval_batch, eval_base, &bound, &exec_ctx, del_ptr,
            collector.remaining(), &local_offsets);
        if (!st.ok()) return st;
        for (uint32_t off : local_offsets) {
          const uint64_t row = eval_base + off;
          if (row <=
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            if (!collector.push(static_cast<int>(row))) break;
          }
        }
        base_row = batch_end;
      }
    }
  }

  return collector.finish(seg_info, out_docs);
}

struct PreparedScalarSegment {
  Segment::Ptr segment;
  QueryInfo::Ptr seg_info;
  std::optional<cp::Expression> forward_filter;
  Status status{Status::OK()};
};

PreparedScalarSegment prepare_scalar_segment(
    const CollectionSchema &schema, const Segment::Ptr &segment,
    const QueryInfo::Ptr &base_query_info, bool clone_per_segment,
    Optimizer *optimizer, std::optional<cp::Expression> *cached_base_filter) {
  PreparedScalarSegment plan;
  plan.segment = segment;
  plan.seg_info =
      clone_per_segment ? base_query_info->clone() : base_query_info;
  bool rewritten = false;
  if (optimizer && plan.seg_info->invert_cond()) {
    rewritten = optimizer->optimize(segment.get(), plan.seg_info.get());
  }
  if (plan.seg_info->filter_cond()) {
    if (!rewritten && cached_base_filter->has_value()) {
      plan.forward_filter = *cached_base_filter;
    } else {
      auto parsed =
          FilterExprBuilder::Build(schema, plan.seg_info->filter_cond().get());
      if (!parsed) {
        plan.status = parsed.error();
        return plan;
      }
      if (!rewritten) {
        *cached_base_filter = parsed.value();
      }
      plan.forward_filter = std::move(parsed.value());
    }
  }
  return plan;
}

Status run_prepared_scalar_segment(PreparedScalarSegment &plan,
                                   size_t remaining, DocPtrList *out_docs,
                                   std::vector<uint64_t> *out_doc_ids,
                                   std::vector<int> *out_local_rows = nullptr) {
  if (!plan.status.ok()) {
    return plan.status;
  }
  const cp::Expression *filter_ptr =
      plan.forward_filter.has_value() ? &(*plan.forward_filter) : nullptr;
  if (plan.seg_info->invert_cond()) {
    return run_invert_scan_segment(plan.segment, *plan.seg_info, filter_ptr,
                                   remaining, out_docs, out_doc_ids,
                                   out_local_rows);
  }
  return run_forward_scan_segment(plan.segment, *plan.seg_info, filter_ptr,
                                  remaining, out_docs, out_doc_ids,
                                  out_local_rows);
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

  auto current_size = [&]() -> size_t {
    return out_doc_ids ? out_doc_ids->size() : out_docs->size();
  };

  auto run_serial_range = [&](size_t end_exclusive) -> Status {
    for (size_t i = end_exclusive; i > 0; --i) {
      const size_t cur = current_size();
      if (cur >= topn) {
        break;
      }
      auto plan = prepare_scalar_segment(schema, segments[i - 1],
                                         base_query_info, clone_per_segment,
                                         optimizer.get(), &cached_base_filter);
      auto s =
          run_prepared_scalar_segment(plan, topn - cur, out_docs, out_doc_ids);
      if (!s.ok()) {
        return s;
      }
    }
    return Status::OK();
  };

  constexpr uint64_t kParallelScalarMinRows = 65536;
  constexpr size_t kParallelDocMaxRemaining = 10000;
  auto *pool = GlobalResource::Instance().query_thread_pool();
  const bool has_predicate = (base_query_info->filter_cond() != nullptr) ||
                             (base_query_info->invert_cond() != nullptr);
  const bool can_parallel = (segments.size() > 1) && has_predicate && pool &&
                            pool->count() > 1 && pool->indexof_this() < 0;

  if (!can_parallel) {
    return run_serial_range(segments.size());
  }

  uint64_t total_docs = 0;
  for (const auto &seg : segments) {
    total_docs += seg->doc_count_snapshot();
  }
  if (total_docs < kParallelScalarMinRows) {
    return run_serial_range(segments.size());
  }

  size_t end = segments.size();
  size_t window = pool->count() * 4;

  // For normal bounded queries, probe the newest segment inline first so
  // selective queries that satisfy `topn` in one segment pay zero thread
  // dispatch overhead. For `delete_by_filter` (`out_doc_ids`), all segments
  // must be scanned anyway so dispatch immediately across work-stealing workers
  // to avoid per-wave barrier stalls on heterogeneous cores.
  if (out_docs != nullptr) {
    auto first_plan = prepare_scalar_segment(
        schema, segments[end - 1], base_query_info, clone_per_segment,
        optimizer.get(), &cached_base_filter);
    auto first_status =
        run_prepared_scalar_segment(first_plan, topn, out_docs, nullptr);
    if (!first_status.ok()) {
      return first_status;
    }
    --end;
    const size_t first_hits = out_docs->size();
    if (first_hits >= topn || end == 0) {
      return Status::OK();
    }
    const size_t remaining = topn - first_hits;
    if (end == 1 ||
        (remaining > kParallelDocMaxRemaining && first_hits * 4 >= remaining)) {
      return run_serial_range(end);
    }
    // Start with a smaller window when the first segment already produced hits
    // so early-stopping queries don't overscan distant segments; when the first
    // segment produced zero hits with a small `remaining`, use a 2x-pool
    // work-stealing window so faster cores don't idle behind slower cores.
    if (first_hits == 0) {
      window = (remaining <= 256) ? (pool->count() * 2) : pool->count();
    } else {
      window = std::min<size_t>(pool->count(), size_t{4});
    }
  }

  // Unbounded doc-ID scans (delete_by_filter, topn == INT32_MAX) stream
  // global doc IDs in 4,096-row flushes per worker without accumulating
  // full-segment local_rows vectors. Bounded scans defer materialization until
  // after LIFO truncation so parallel windows never amplify Doc memory.
  const bool stream_parallel_doc_ids =
      (out_doc_ids != nullptr) &&
      (topn >= static_cast<size_t>(std::numeric_limits<int32_t>::max()));

  struct SlotResult {
    Status status{Status::OK()};
    std::vector<int> local_rows;
    std::vector<uint64_t> doc_ids;
    std::exception_ptr exception;
  };

  while (end > 0 && current_size() < topn) {
    const size_t remaining = topn - current_size();
    const size_t count = std::min(window, end);
    if (count == 1) {
      return run_serial_range(end);
    }

    // Prepare plans on the calling thread so each worker owns its own
    // QueryInfo and unbound Arrow expression with zero shared mutable state.
    std::vector<PreparedScalarSegment> plans;
    plans.reserve(count);
    for (size_t k = 0; k < count; ++k) {
      plans.push_back(prepare_scalar_segment(
          schema, segments[end - 1 - k], base_query_info, clone_per_segment,
          optimizer.get(), &cached_base_filter));
    }

    std::vector<SlotResult> slots(count);
    std::atomic<size_t> next_k{0};
    auto worker = [&]() {
      while (true) {
        const size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
        if (k >= count) {
          break;
        }
        try {
          if (!plans[k].status.ok()) {
            slots[k].status = plans[k].status;
            continue;
          }
          if (stream_parallel_doc_ids) {
            slots[k].status = run_prepared_scalar_segment(
                plans[k], remaining, nullptr, &slots[k].doc_ids, nullptr);
          } else {
            slots[k].status = run_prepared_scalar_segment(
                plans[k], remaining, nullptr, nullptr, &slots[k].local_rows);
          }
        } catch (...) {
          slots[k].exception = std::current_exception();
        }
      }
    };

    const size_t num_workers = std::min<size_t>(pool->count(), count);
    auto group = pool->make_group();
    try {
      for (size_t w = 0; w < num_workers; ++w) {
        group->execute(worker);
      }
    } catch (...) {
      group->wait_finish();
      throw;
    }
    group->wait_finish();

    // Merge in strict reverse-segment (LIFO) order, truncating local row IDs
    // before materializing documents. If a segment errored or threw only after
    // already collecting >= `need` validated rows from earlier batches, serial
    // execution with `remaining = need` would have stopped before reading the
    // failing batch, so take those `need` rows and succeed cleanly.
    for (size_t k = 0; k < count; ++k) {
      if (current_size() >= topn) {
        return Status::OK();
      }
      const size_t need = topn - current_size();
      if (stream_parallel_doc_ids) {
        if (slots[k].exception) {
          std::rethrow_exception(slots[k].exception);
        }
        if (!slots[k].status.ok()) {
          return slots[k].status;
        }
        if (!slots[k].doc_ids.empty()) {
          if (out_doc_ids->empty() && slots[k].doc_ids.size() <= need) {
            out_doc_ids->swap(slots[k].doc_ids);
          } else {
            const size_t take = std::min(need, slots[k].doc_ids.size());
            out_doc_ids->insert(
                out_doc_ids->end(), slots[k].doc_ids.begin(),
                slots[k].doc_ids.begin() + static_cast<std::ptrdiff_t>(take));
          }
          std::vector<uint64_t>().swap(slots[k].doc_ids);
        }
        continue;
      }

      if (slots[k].local_rows.size() < need) {
        if (slots[k].exception) {
          std::rethrow_exception(slots[k].exception);
        }
        if (!slots[k].status.ok()) {
          return slots[k].status;
        }
      }
      const size_t take = std::min(need, slots[k].local_rows.size());
      if (take > 0) {
        slots[k].local_rows.resize(take);
        Status ms;
        if (out_doc_ids) {
          ms = DocMaterializer::materialize_global_doc_ids(
              *plans[k].segment, slots[k].local_rows, out_doc_ids);
        } else {
          ms = materialize_rows_into_docs(*plans[k].segment, *plans[k].seg_info,
                                          slots[k].local_rows, out_docs);
        }
        std::vector<int>().swap(slots[k].local_rows);
        if (!ms.ok()) {
          return ms;
        }
      }
    }

    end -= count;
    if (window < pool->count()) {
      window = std::min<size_t>(window * 2, pool->count());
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
