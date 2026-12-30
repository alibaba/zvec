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

#include "db/sqlengine/executor/doc_materializer.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <arrow/array/array_binary.h>
#include <arrow/array/array_primitive.h>
#include <arrow/table.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/segment/cached_forward_columns.h"
#include "db/index/segment/forward_read_view.h"
#include "db/sqlengine/common/arrow_status.h"
#include "db/sqlengine/common/fetch_retry.h"
#include "db/sqlengine/executor/query_buffer.h"

namespace zvec::sqlengine {
namespace {

enum class ViewColKind : uint8_t { kSkip, kUserId, kDocId, kUserField };

struct ViewColMeta {
  ViewColKind kind{ViewColKind::kSkip};
  const FieldSchema *schema{nullptr};
};

// Cap the speculative field-map reservation for partially-null nullable columns
// so wide sparse/all-null projections do not retain full hash bucket arrays per
// document, while dense non-nullable / zero-null projections avoid rehashing.
constexpr size_t kMaxNullableFieldReserveHint = 8;

void accumulate_vector_reserve_counts(const QueryInfo &query_info,
                                      size_t *guaranteed,
                                      size_t *partial_nullable) {
  if (!query_info.is_include_vector()) {
    return;
  }
  for (const auto &vf : query_info.selected_vector_fields()) {
    if (!vf.field_schema_ptr) {
      continue;
    }
    if (vf.field_schema_ptr->nullable()) {
      ++(*partial_nullable);
    } else {
      ++(*guaranteed);
    }
  }
}

void reserve_doc_fields(Doc *const *docs, size_t count, size_t guaranteed,
                        size_t partial_nullable) {
  const size_t hint =
      guaranteed +
      std::min<size_t>(partial_nullable, kMaxNullableFieldReserveHint);
  if (hint == 0) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    docs[i]->reserve_fields(hint);
  }
}

template <typename T>
inline T load_typed(const void *values, int64_t abs_idx) {
  T v{};
  std::memcpy(&v,
              static_cast<const uint8_t *>(values) +
                  abs_idx * static_cast<int64_t>(sizeof(T)),
              sizeof(T));
  return v;
}

Status fill_user_id_from_column(
    const ForwardColumn &col, const std::vector<ForwardColumn::Location> &locs,
    Doc *const *docs) {
  if (!col.type() || (col.type()->id() != arrow::Type::STRING &&
                      col.type()->id() != arrow::Type::LARGE_STRING)) {
    return Status::InternalError(
        "Invalid USER_ID column type in forward view: ",
        col.type() ? col.type()->ToString() : "null");
  }
  const auto &spans = col.spans();
  const auto layout = col.layout();
  if (col.supports_typed_cpu_reads() &&
      layout == ForwardColumn::Layout::kBinary) {
    for (size_t i = 0; i < locs.size(); ++i) {
      const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
      const int64_t abs_idx = span.offset + locs[i].offset;
      if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
        return Status::InternalError(
            "Null USER_ID encountered in forward view");
      }
      const auto *offsets = reinterpret_cast<const int32_t *>(span.offsets);
      const int32_t start = offsets[abs_idx];
      const int32_t end = offsets[abs_idx + 1];
      docs[i]->set_pk(
          std::string(reinterpret_cast<const char *>(span.values) + start,
                      static_cast<size_t>(end - start)));
    }
    return Status::OK();
  }
  if (col.supports_typed_cpu_reads() &&
      layout == ForwardColumn::Layout::kLargeBinary) {
    for (size_t i = 0; i < locs.size(); ++i) {
      const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
      const int64_t abs_idx = span.offset + locs[i].offset;
      if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
        return Status::InternalError(
            "Null USER_ID encountered in forward view");
      }
      const auto *offsets = reinterpret_cast<const int64_t *>(span.offsets);
      const int64_t start = offsets[abs_idx];
      const int64_t end = offsets[abs_idx + 1];
      docs[i]->set_pk(
          std::string(reinterpret_cast<const char *>(span.values) + start,
                      static_cast<size_t>(end - start)));
    }
    return Status::OK();
  }
  if (col.type()->id() != arrow::Type::STRING) {
    return Status::InternalError("Unsupported USER_ID column type: ",
                                 col.type()->ToString());
  }
  const auto &arrays = col.arrays();
  for (size_t i = 0; i < locs.size(); ++i) {
    const auto *arr = static_cast<const arrow::StringArray *>(
        arrays[static_cast<size_t>(locs[i].chunk_index)]);
    if (arr->IsNull(locs[i].offset)) {
      return Status::InternalError("Null USER_ID encountered in forward view");
    }
    auto view = arr->GetView(locs[i].offset);
    docs[i]->set_pk(std::string(view.data(), view.size()));
  }
  return Status::OK();
}

Status fill_doc_id_from_column(const ForwardColumn &col,
                               const std::vector<ForwardColumn::Location> &locs,
                               Doc *const *docs) {
  if (!col.type() || col.type()->id() != arrow::Type::UINT64) {
    return Status::InternalError(
        "Invalid GLOBAL_DOC_ID column type in forward view: ",
        col.type() ? col.type()->ToString() : "null");
  }
  if (col.supports_typed_cpu_reads() &&
      col.layout() == ForwardColumn::Layout::kFixedWidth &&
      col.byte_width() == static_cast<int>(sizeof(uint64_t))) {
    const auto &spans = col.spans();
    for (size_t i = 0; i < locs.size(); ++i) {
      const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
      const int64_t abs_idx = span.offset + locs[i].offset;
      if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
        return Status::InternalError(
            "Null GLOBAL_DOC_ID encountered in forward view");
      }
      docs[i]->set_doc_id(load_typed<uint64_t>(span.values, abs_idx));
    }
    return Status::OK();
  }
  const auto &arrays = col.arrays();
  for (size_t i = 0; i < locs.size(); ++i) {
    const auto *arr = static_cast<const arrow::UInt64Array *>(
        arrays[static_cast<size_t>(locs[i].chunk_index)]);
    if (arr->IsNull(locs[i].offset)) {
      return Status::InternalError(
          "Null GLOBAL_DOC_ID encountered in forward view");
    }
    docs[i]->set_doc_id(arr->Value(locs[i].offset));
  }
  return Status::OK();
}

template <typename T>
Status fill_fixed_field_from_column(
    const ForwardColumn &col, const std::string &name,
    const std::vector<ForwardColumn::Location> &locs, Doc *const *docs) {
  const auto &spans = col.spans();
  for (size_t i = 0; i < locs.size(); ++i) {
    const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
    const int64_t abs_idx = span.offset + locs[i].offset;
    if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
      continue;
    }
    docs[i]->set(name, load_typed<T>(span.values, abs_idx));
  }
  return Status::OK();
}

Status fill_binary_field_from_column(
    const ForwardColumn &col, const std::string &name,
    const std::vector<ForwardColumn::Location> &locs, Doc *const *docs) {
  const auto &spans = col.spans();
  if (col.layout() == ForwardColumn::Layout::kBinary) {
    for (size_t i = 0; i < locs.size(); ++i) {
      const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
      const int64_t abs_idx = span.offset + locs[i].offset;
      if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
        continue;
      }
      const auto *offsets = reinterpret_cast<const int32_t *>(span.offsets);
      const int32_t start = offsets[abs_idx];
      const int32_t end = offsets[abs_idx + 1];
      docs[i]->set(
          name, std::string(reinterpret_cast<const char *>(span.values) + start,
                            static_cast<size_t>(end - start)));
    }
    return Status::OK();
  }
  if (col.layout() == ForwardColumn::Layout::kLargeBinary) {
    for (size_t i = 0; i < locs.size(); ++i) {
      const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
      const int64_t abs_idx = span.offset + locs[i].offset;
      if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
        continue;
      }
      const auto *offsets = reinterpret_cast<const int64_t *>(span.offsets);
      const int64_t start = offsets[abs_idx];
      const int64_t end = offsets[abs_idx + 1];
      docs[i]->set(
          name, std::string(reinterpret_cast<const char *>(span.values) + start,
                            static_cast<size_t>(end - start)));
    }
    return Status::OK();
  }
  return Status::InvalidArgument("Unexpected binary layout for column: ", name);
}

Status fill_bool_field_from_column(
    const ForwardColumn &col, const std::string &name,
    const std::vector<ForwardColumn::Location> &locs, Doc *const *docs) {
  const auto &spans = col.spans();
  for (size_t i = 0; i < locs.size(); ++i) {
    const auto &span = spans[static_cast<size_t>(locs[i].chunk_index)];
    const int64_t abs_idx = span.offset + locs[i].offset;
    if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
      continue;
    }
    const bool v = arrow::bit_util::GetBit(
        static_cast<const uint8_t *>(span.values), abs_idx);
    docs[i]->set(name, v);
  }
  return Status::OK();
}

Status fill_user_field_from_column(
    const ForwardColumn &col, const FieldSchema &field,
    const std::vector<ForwardColumn::Location> &locs, Doc *const *docs) {
  const auto &name = field.name();
  const auto col_type = col.type() ? col.type()->id() : arrow::Type::NA;
  if (col.supports_typed_cpu_reads() &&
      col.layout() != ForwardColumn::Layout::kOpaque &&
      col.layout() != ForwardColumn::Layout::kRowId) {
    switch (field.data_type()) {
      case DataType::INT32:
        if (col_type != arrow::Type::INT32) break;
        return fill_fixed_field_from_column<int32_t>(col, name, locs, docs);
      case DataType::UINT32:
        if (col_type != arrow::Type::UINT32) break;
        return fill_fixed_field_from_column<uint32_t>(col, name, locs, docs);
      case DataType::INT64:
        if (col_type != arrow::Type::INT64) break;
        return fill_fixed_field_from_column<int64_t>(col, name, locs, docs);
      case DataType::UINT64:
        if (col_type != arrow::Type::UINT64) break;
        return fill_fixed_field_from_column<uint64_t>(col, name, locs, docs);
      case DataType::FLOAT:
        if (col_type != arrow::Type::FLOAT) break;
        return fill_fixed_field_from_column<float>(col, name, locs, docs);
      case DataType::DOUBLE:
        if (col_type != arrow::Type::DOUBLE) break;
        return fill_fixed_field_from_column<double>(col, name, locs, docs);
      case DataType::BOOL:
        if (col_type != arrow::Type::BOOL) break;
        return fill_bool_field_from_column(col, name, locs, docs);
      case DataType::STRING:
        if (col_type != arrow::Type::STRING &&
            col_type != arrow::Type::LARGE_STRING) {
          break;
        }
        return fill_binary_field_from_column(col, name, locs, docs);
      case DataType::BINARY:
        if (col_type != arrow::Type::BINARY &&
            col_type != arrow::Type::LARGE_BINARY) {
          break;
        }
        return fill_binary_field_from_column(col, name, locs, docs);
      default:
        break;
    }
  }
  // Arrow Array fallback (ARRAY_* list columns and any non-typed layout):
  // single field-type dispatch per column, zero per-row slice allocations.
  return ConvertArrowChunkRowsToDocPtrs(col.arrays(), field, locs.data(),
                                        locs.size(), docs);
}

// Compute locations once for a group of columns sharing identical chunk
// boundaries. Uses a single pass; rejects out-of-range row IDs.
Status locate_rows_for_column(const ForwardColumn &col,
                              const std::vector<int> &rows,
                              std::vector<ForwardColumn::Location> *locs) {
  locs->clear();
  locs->reserve(rows.size());
  for (int row : rows) {
    if (row < 0) {
      return Status::InternalError("Negative local row ID during materialize");
    }
    auto loc = col.locate(static_cast<uint64_t>(row));
    if (!loc) {
      return Status::InternalError("Row ID out of range in ForwardReadView: ",
                                   row);
    }
    locs->push_back(*loc);
  }
  return Status::OK();
}

Status materialize_scalars_from_view(const ForwardReadView &view,
                                     const QueryInfo &query_info,
                                     const std::vector<int> &rows,
                                     Doc *const *docs) {
  const auto &selected_cols = query_info.get_selected_scalar_field_names();
  if (static_cast<size_t>(view.num_columns()) != selected_cols.size()) {
    return Status::InternalError("ForwardReadView column count mismatch");
  }

  // Map each selected column index directly to its role/schema in O(1) average
  // time via QueryInfo's pre-built schema map.
  const auto &fetched_schemas = query_info.all_fetched_schemas();
  std::vector<ViewColMeta> col_metas(selected_cols.size());
  size_t guaranteed_fields = 0;
  size_t partial_nullable_fields = 0;
  for (size_t c = 0; c < selected_cols.size(); ++c) {
    const auto &name = selected_cols[c];
    if (name == USER_ID) {
      col_metas[c].kind = ViewColKind::kUserId;
    } else if (name == GLOBAL_DOC_ID) {
      col_metas[c].kind = ViewColKind::kDocId;
    } else {
      auto it = fetched_schemas.find(name);
      if (it != fetched_schemas.end() && it->second &&
          !FieldSchema::is_vector_field(it->second->data_type())) {
        col_metas[c].kind = ViewColKind::kUserField;
        col_metas[c].schema = it->second;
        const auto &col = *view.column(static_cast<int>(c));
        const int64_t len = col.length();
        const int64_t nulls = col.data() ? col.data()->null_count() : 0;
        if (len > 0 && nulls == len) {
          continue;
        }
        if (!it->second->nullable() || nulls == 0) {
          ++guaranteed_fields;
        } else {
          ++partial_nullable_fields;
        }
      }
    }
  }
  accumulate_vector_reserve_counts(query_info, &guaranteed_fields,
                                   &partial_nullable_fields);
  reserve_doc_fields(docs, rows.size(), guaranteed_fields,
                     partial_nullable_fields);

  // Group columns by identical ChunkLayout so each distinct layout locates
  // rows only once.
  struct LayoutGroup {
    const ForwardColumn *rep{nullptr};
    std::vector<int> col_indices;
  };
  std::vector<LayoutGroup> groups;
  groups.reserve(static_cast<size_t>(view.num_columns()));
  for (int c = 0; c < view.num_columns(); ++c) {
    const auto *col = view.column(c).get();
    bool placed = false;
    for (auto &g : groups) {
      if (g.rep->same_chunk_layout(*col)) {
        g.col_indices.push_back(c);
        placed = true;
        break;
      }
    }
    if (!placed) {
      groups.push_back(LayoutGroup{col, {c}});
    }
  }

  std::vector<ForwardColumn::Location> locs;
  for (const auto &group : groups) {
    auto s = locate_rows_for_column(*group.rep, rows, &locs);
    if (!s.ok()) return s;

    for (int col_idx : group.col_indices) {
      const auto &col = *view.column(col_idx);
      const auto &meta = col_metas[static_cast<size_t>(col_idx)];
      switch (meta.kind) {
        case ViewColKind::kUserId:
          s = fill_user_id_from_column(col, locs, docs);
          break;
        case ViewColKind::kDocId:
          s = fill_doc_id_from_column(col, locs, docs);
          break;
        case ViewColKind::kUserField:
          s = fill_user_field_from_column(col, *meta.schema, locs, docs);
          break;
        case ViewColKind::kSkip:
          continue;
      }
      if (!s.ok()) return s;
    }
  }
  return Status::OK();
}

// Bounds per-fetch batch size on fallback (Parquet / Writing) paths so
// intermediate Arrow Tables stay well below Arrow's 2 GiB StringBuilder offset
// limit and keep peak memory bounded.
constexpr size_t kMaxFetchBatchRows = 4096;
constexpr size_t kTargetFetchBatchBytes = 32 * 1024 * 1024;  // 32 MiB

Status materialize_scalars_from_table(const arrow::Table &table,
                                      const QueryInfo &query_info,
                                      Doc *const *docs, size_t count) {
  if (static_cast<size_t>(table.num_rows()) != count) {
    return Status::InternalError("Fetched table row count mismatch: expected=",
                                 count, " actual=", table.num_rows());
  }

  auto fill_chunked_pk = [&](const std::shared_ptr<arrow::ChunkedArray> &col) {
    size_t offset = 0;
    for (const auto &chunk : col->chunks()) {
      const auto *arr = static_cast<const arrow::StringArray *>(chunk.get());
      for (int64_t i = 0; i < arr->length(); ++i, ++offset) {
        auto view = arr->GetView(i);
        docs[offset]->set_pk(std::string(view.data(), view.size()));
      }
    }
  };

  auto fill_chunked_doc_id =
      [&](const std::shared_ptr<arrow::ChunkedArray> &col) {
        size_t offset = 0;
        for (const auto &chunk : col->chunks()) {
          const auto *arr =
              static_cast<const arrow::UInt64Array *>(chunk.get());
          for (int64_t i = 0; i < arr->length(); ++i, ++offset) {
            docs[offset]->set_doc_id(arr->Value(i));
          }
        }
      };

  auto user_id_col = table.GetColumnByName(USER_ID);
  if (!user_id_col) {
    return Status::InternalError("Column not found in fetched table: [",
                                 USER_ID, "]");
  }
  if (user_id_col->type()->id() != arrow::Type::STRING ||
      user_id_col->length() != static_cast<int64_t>(count) ||
      user_id_col->null_count() != 0) {
    return Status::InternalError("Invalid USER_ID column in fetched table");
  }
  fill_chunked_pk(user_id_col);

  if (query_info.is_include_doc_id()) {
    auto doc_id_col = table.GetColumnByName(GLOBAL_DOC_ID);
    if (!doc_id_col) {
      return Status::InternalError("Column not found in fetched table: [",
                                   GLOBAL_DOC_ID, "]");
    }
    if (doc_id_col->type()->id() != arrow::Type::UINT64 ||
        doc_id_col->length() != static_cast<int64_t>(count) ||
        doc_id_col->null_count() != 0) {
      return Status::InternalError(
          "Invalid GLOBAL_DOC_ID column in fetched table");
    }
    fill_chunked_doc_id(doc_id_col);
  }

  struct ResolvedTableCol {
    const FieldSchema *schema{nullptr};
    std::shared_ptr<arrow::ChunkedArray> col;
  };
  std::vector<ResolvedTableCol> user_cols;
  user_cols.reserve(query_info.select_item_schema_ptrs().size());
  size_t guaranteed_fields = 0;
  size_t partial_nullable_fields = 0;
  for (const auto &[field_name, field_schema] :
       query_info.select_item_schema_ptrs()) {
    if (!field_schema ||
        FieldSchema::is_vector_field(field_schema->data_type())) {
      continue;
    }
    auto col = table.GetColumnByName(field_name);
    if (!col) {
      return Status::InternalError("Column not found in fetched table: [",
                                   field_name, "]");
    }
    if (col->length() != static_cast<int64_t>(count)) {
      return Status::InternalError("Column length mismatch in fetched table: [",
                                   field_name, "] expected=", count,
                                   " actual=", col->length());
    }
    const int64_t nulls = col->null_count();
    if (!(count > 0 && nulls == static_cast<int64_t>(count))) {
      if (!field_schema->nullable() || nulls == 0) {
        ++guaranteed_fields;
      } else {
        ++partial_nullable_fields;
      }
    }
    user_cols.push_back(ResolvedTableCol{field_schema, std::move(col)});
  }
  accumulate_vector_reserve_counts(query_info, &guaranteed_fields,
                                   &partial_nullable_fields);
  reserve_doc_fields(docs, count, guaranteed_fields, partial_nullable_fields);

  for (const auto &entry : user_cols) {
    size_t offset = 0;
    for (const auto &chunk : entry.col->chunks()) {
      if (!chunk || chunk->length() == 0) continue;
      if (offset + static_cast<size_t>(chunk->length()) > count) {
        return Status::InternalError(
            "Column chunk length overflow in fetched table: [",
            entry.schema->name(), "]");
      }
      auto s = ConvertArrowColumnToDocPtrs(chunk.get(), *entry.schema,
                                           docs + offset);
      if (!s.ok()) return s;
      offset += static_cast<size_t>(chunk->length());
    }
    if (offset != count) {
      return Status::InternalError(
          "Column chunk total length mismatch in fetched table: [",
          entry.schema->name(), "] expected=", count, " actual=", offset);
    }
  }
  return Status::OK();
}

Status fetch_and_materialize_scalars_batched(
    const Segment &segment, const std::vector<std::string> &selected_cols,
    const QueryInfo &query_info, const std::vector<int> &rows,
    Doc *const *docs) {
  const size_t total = rows.size();
  if (total == 0) {
    return Status::OK();
  }

  // For multi-batch fetches (either initially > kMaxFetchBatchRows or when a
  // smaller request splits due to Arrow CapacityError), sort by local row ID
  // (keeping each target Doc* attached) so Parquet row groups are accessed
  // monotonically without extra reordering copies, while preserving the
  // caller's exact output order.
  const std::vector<int> *ordered_rows = &rows;
  Doc *const *ordered_docs = docs;
  const bool buffered = segment.uses_buffer_storage();
  QueryBuffer<int> sorted_rows(buffered);
  QueryBuffer<Doc *> sorted_docs(buffered);
  bool sorted_applied = false;
  auto ensure_sorted = [&]() {
    if (sorted_applied || std::is_sorted(rows.begin(), rows.end())) {
      sorted_applied = true;
      return;
    }
    QueryBuffer<size_t> order(buffered, total);
    auto &perm = order.values;
    std::iota(perm.begin(), perm.end(), 0);
    // Break ties by input position without stable_sort's temporary buffer.
    std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
      return rows[a] != rows[b] ? rows[a] < rows[b] : a < b;
    });
    sorted_rows.resize(total);
    sorted_docs.resize(total);
    for (size_t i = 0; i < total; ++i) {
      sorted_rows.values[i] = rows[perm[i]];
      sorted_docs.values[i] = docs[perm[i]];
    }
    ordered_rows = &sorted_rows.values;
    ordered_docs = sorted_docs.values.data();
    sorted_applied = true;
  };
  if (total > kMaxFetchBatchRows) {
    ensure_sorted();
  }

  QueryBuffer<int> batch_rows(segment.uses_buffer_storage());
  size_t max_batch_rows = kMaxFetchBatchRows;
  size_t batch_limit = std::min(total, max_batch_rows);
  size_t offset = 0;
  while (offset < total) {
    const size_t count = std::min(batch_limit, total - offset);
    const std::vector<int> *req_rows = nullptr;
    if (offset == 0 && count == total) {
      req_rows = ordered_rows;
    } else {
      batch_rows.reserve(count);
      batch_rows.values.assign(
          ordered_rows->begin() + static_cast<std::ptrdiff_t>(offset),
          ordered_rows->begin() + static_cast<std::ptrdiff_t>(offset + count));
      req_rows = &batch_rows.values;
    }

    auto table_res = segment.fetch(selected_cols, *req_rows);
    if (!table_res.ok()) {
      if (should_retry_multirow_fetch(table_res.status(), count)) {
        if (offset == 0) {
          ensure_sorted();
        }
        batch_limit = std::max<size_t>(1, count / 2);
        max_batch_rows = std::min(max_batch_rows, batch_limit);
        continue;
      }
      return status_from_arrow(table_res.status(),
                               "Cannot fetch winning scalar rows: ");
    }
    auto table = std::move(*table_res);
    if (!table) {
      return Status::InternalError("Cannot fetch winning scalar rows");
    }
    auto s = materialize_scalars_from_table(*table, query_info,
                                            ordered_docs + offset, count);
    if (!s.ok()) {
      return s;
    }

    // Adapt subsequent batch row count to actual fetched Arrow buffer bytes so
    // wide rows stay well below Arrow's 2 GiB builder capacity limit and
    // respect any tightened OOM ceiling.
    const int64_t table_bytes = arrow::util::TotalBufferSize(*table);
    table.reset();
    offset += count;

    if (offset < total && table_bytes > 0) {
      const size_t bytes = static_cast<size_t>(table_bytes);
      const size_t avg_row_bytes =
          std::max<size_t>(1, (bytes + count - 1) / count);
      const size_t target_rows = kTargetFetchBatchBytes / avg_row_bytes;
      batch_limit = std::clamp<size_t>(target_rows, size_t{1}, max_batch_rows);
    }
  }
  return Status::OK();
}

Status materialize_vectors_for_segment(const Segment &segment,
                                       const QueryInfo &query_info,
                                       const std::vector<int> &rows,
                                       Doc *const *docs) {
  if (!query_info.is_include_vector()) {
    if (!query_info.selected_vector_fields().empty()) {
      return Status::InternalError(
          "Column not found in output without include_vector: [",
          query_info.selected_vector_fields().front().field_name, "]");
    }
    return Status::OK();
  }
  for (const auto &field : query_info.selected_vector_fields()) {
    auto indexer = segment.get_combined_vector_indexer(field.field_name);
    if (!indexer) {
      return Status::InvalidArgument("vector index not found:",
                                     field.field_name);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      auto fetched = indexer->fetch(static_cast<uint32_t>(rows[i]));
      if (!fetched) {
        return fetched.error();
      }
      auto s = ConvertVectorDataBufferToDocFieldChecked(
          *field.field_schema_ptr, fetched.value(), docs[i]);
      if (!s.ok()) {
        return s;
      }
    }
  }
  return Status::OK();
}

// Small results can read fixed-width values and short primary keys directly
// from resident columns. Decide whether to fall back before touching any Doc.
Result<bool> try_materialize_cached(const Segment &segment,
                                    const arrow::Schema &schema,
                                    const QueryInfo &query_info,
                                    const std::vector<int> &rows,
                                    Doc *const *docs) {
  constexpr size_t kMaxRows = 256;
  if (rows.size() > kMaxRows) return false;
  CachedForwardColumns pinned;
  if (!segment.try_pin_forward(schema, &pinned)) return false;
  const int pk = schema.GetFieldIndex(USER_ID);
  const int global =
      query_info.is_include_doc_id() ? schema.GetFieldIndex(GLOBAL_DOC_ID) : -1;
  if (pk < 0 || pinned.column(pk).type_id() != arrow::Type::STRING ||
      (query_info.is_include_doc_id() &&
       (global < 0 ||
        pinned.column(global).type_id() != arrow::Type::UINT64))) {
    return false;
  }
  const auto &keys = static_cast<const arrow::StringArray &>(pinned.column(pk));
  const auto *doc_ids =
      global < 0
          ? nullptr
          : static_cast<const arrow::UInt64Array *>(&pinned.column(global));
  uint32_t selected[kMaxRows];
  for (size_t i = 0; i < rows.size(); ++i) {
    const int row = rows[i];
    if (row < 0 || row >= keys.length() || keys.IsNull(row) ||
        keys.value_length(row) > ParquetBufferPool::kMaxInlineValueBytes ||
        (doc_ids && doc_ids->IsNull(row)))
      return false;
    selected[i] = static_cast<uint32_t>(row);
  }
  size_t guaranteed = 0, partial = 0;
  const FieldSchema *fields[CachedForwardColumns::kMaxColumns]{};
  for (const auto &[name, field] : query_info.select_item_schema_ptrs()) {
    if (!field || FieldSchema::is_vector_field(field->data_type())) continue;
    int index = schema.GetFieldIndex(name);
    if (index < 0 || !arrow::is_primitive(pinned.column(index).type_id()))
      return false;
    fields[index] = field;
    if (field->nullable())
      ++partial;
    else
      ++guaranteed;
  }
  accumulate_vector_reserve_counts(query_info, &guaranteed, &partial);
  reserve_doc_fields(docs, rows.size(), guaranteed, partial);
  for (size_t i = 0; i < rows.size(); ++i) {
    docs[i]->set_pk(std::string(keys.GetView(rows[i])));
    if (doc_ids) docs[i]->set_doc_id(doc_ids->Value(rows[i]));
  }
  for (int i = 0; i < schema.num_fields(); ++i) {
    if (!fields[i]) continue;
    auto s = ConvertArrowColumnRowsToDocPtrs(&pinned.column(i), *fields[i],
                                             selected, rows.size(), docs);
    if (!s.ok()) return tl::make_unexpected(s);
  }
  return true;
}

Status materialize_segment_rows(const Segment &segment,
                                const QueryInfo &query_info,
                                const std::vector<int> &rows,
                                Doc *const *docs) {
  if (rows.empty()) {
    return Status::OK();
  }

  const auto &selected_scalar_cols =
      query_info.get_selected_scalar_field_names();
  // Try zero-copy sealed IPC ForwardReadView first (no segment lock or Table).
  auto &mutable_seg = const_cast<Segment &>(segment);
  auto prepared = mutable_seg.prepare_forward_read(selected_scalar_cols, false);
  if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, prepared.status().message());
  }
  Status s;
  if (prepared.ok() && prepared->view) {
    s = materialize_scalars_from_view(*prepared->view, query_info, rows, docs);
  } else {
    Result<bool> done = false;
    if (prepared.ok() && prepared->schema && segment.uses_buffer_storage()) {
      done = try_materialize_cached(segment, *prepared->schema, query_info,
                                    rows, docs);
      if (!done) return done.error();
    }
    if (!*done) {
      s = fetch_and_materialize_scalars_batched(segment, selected_scalar_cols,
                                                query_info, rows, docs);
    }
  }
  if (!s.ok()) {
    return s;
  }
  return materialize_vectors_for_segment(segment, query_info, rows, docs);
}

}  // namespace

Status DocMaterializer::materialize_single_segment(const Segment &segment,
                                                   const QueryInfo &query_info,
                                                   const std::vector<int> &rows,
                                                   const float *scores,
                                                   Doc *const *out_docs) try {
  if (rows.empty()) {
    return Status::OK();
  }
  if (scores) {
    for (size_t i = 0; i < rows.size(); ++i) {
      out_docs[i]->set_score(scores[i]);
    }
  }
  return materialize_segment_rows(segment, query_info, rows, out_docs);
} catch (const QueryBufferAllocationError &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED, std::string{});
}

Status DocMaterializer::materialize(const std::vector<Segment::Ptr> &segments,
                                    const QueryInfo &query_info,
                                    const std::vector<RowTarget> &targets,
                                    bool write_scores,
                                    Doc *const *out_docs) try {
  if (targets.empty()) {
    return Status::OK();
  }
  if (write_scores) {
    for (const auto &t : targets) {
      out_docs[t.out_idx]->set_score(t.score);
    }
  }

  // Fast path when all targets come from one segment (no bucketing overhead).
  const size_t first_seg = targets.front().segment;
  bool single_seg = true;
  for (size_t i = 1; i < targets.size(); ++i) {
    if (targets[i].segment != first_seg) {
      single_seg = false;
      break;
    }
  }
  if (single_seg) {
    if (first_seg >= segments.size() || !segments[first_seg]) {
      return Status::InternalError("Invalid segment index in materializer");
    }
    const bool buffered = segments[first_seg]->uses_buffer_storage();
    QueryBuffer<int> rows(buffered);
    QueryBuffer<Doc *> docs(buffered);
    rows.reserve(targets.size());
    docs.reserve(targets.size());
    for (const auto &t : targets) {
      rows.values.push_back(t.row);
      docs.values.push_back(out_docs[t.out_idx]);
    }
    return materialize_segment_rows(*segments[first_seg], query_info,
                                    rows.values, docs.values.data());
  }

  // Group targets by segment so each segment is accessed once; output order is
  // preserved via direct out_docs[t.out_idx] pointers (no Arrow Take copy).
  constexpr size_t kNoGroup = std::numeric_limits<size_t>::max();
  const bool buffered = any_buffered_segment(segments);
  QueryBuffer<size_t> seg_to_group(buffered);
  seg_to_group.reserve(segments.size());
  seg_to_group.values.assign(segments.size(), kNoGroup);
  struct SegGroup {
    size_t segment;
    size_t count;
    QueryBuffer<int> rows;
    QueryBuffer<Doc *> docs;
  };
  QueryBuffer<SegGroup> groups(buffered);
  groups.reserve(std::min(targets.size(), segments.size()));

  // Count first, so each segment's rows and pointers have one allocation.
  for (const auto &t : targets) {
    if (t.segment >= segments.size() || !segments[t.segment]) {
      return Status::InternalError("Invalid segment index in materializer");
    }
    auto &g = seg_to_group.values[t.segment];
    if (g == kNoGroup) {
      g = groups.values.size();
      const bool charge = segments[t.segment]->uses_buffer_storage();
      groups.values.push_back(SegGroup{t.segment, 0, QueryBuffer<int>(charge),
                                       QueryBuffer<Doc *>(charge)});
    }
    ++groups.values[g].count;
  }
  for (auto &group : groups.values) {
    group.rows.reserve(group.count);
    group.docs.reserve(group.count);
  }
  for (const auto &t : targets) {
    auto &group = groups.values[seg_to_group.values[t.segment]];
    group.rows.values.push_back(t.row);
    group.docs.values.push_back(out_docs[t.out_idx]);
  }
  seg_to_group.release();

  for (const auto &group : groups.values) {
    auto s =
        materialize_segment_rows(*segments[group.segment], query_info,
                                 group.rows.values, group.docs.values.data());
    if (!s.ok()) {
      return s;
    }
  }
  return Status::OK();
} catch (const QueryBufferAllocationError &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED, std::string{});
}

Status DocMaterializer::materialize_batch_rows(
    const Segment &segment, const QueryInfo &query_info,
    const arrow::RecordBatch &batch, uint64_t base_row, const uint32_t *rows,
    size_t count, DocPtrList *docs) try {
  if (count == 0) {
    return Status::OK();
  }
  const size_t start_idx = docs->size();
  docs->resize(start_idx + count);
  QueryBuffer<Doc *> pointers(segment.uses_buffer_storage(), count);
  auto &batch_docs = pointers.values;
  for (size_t i = 0; i < count; ++i) {
    auto doc = std::make_shared<Doc>();
    batch_docs[i] = doc.get();
    (*docs)[start_idx + i] = std::move(doc);
  }

  auto user_id_col = batch.GetColumnByName(USER_ID);
  if (!user_id_col) {
    return Status::InternalError("Column not found in scan batch: [", USER_ID,
                                 "]");
  }
  if (user_id_col->type()->id() != arrow::Type::STRING ||
      user_id_col->length() != batch.num_rows()) {
    return Status::InternalError("Invalid USER_ID column in scan batch");
  }
  const auto *pk_arr =
      static_cast<const arrow::StringArray *>(user_id_col.get());
  const bool pk_no_null = pk_arr->null_count() == 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t row = static_cast<int64_t>(rows[i]);
    if (!pk_no_null && pk_arr->IsNull(row)) {
      return Status::InternalError("Null USER_ID encountered in scan batch");
    }
    auto view = pk_arr->GetView(row);
    batch_docs[i]->set_pk(std::string(view.data(), view.size()));
  }

  if (query_info.is_include_doc_id()) {
    auto doc_id_col = batch.GetColumnByName(GLOBAL_DOC_ID);
    if (!doc_id_col) {
      return Status::InternalError("Column not found in scan batch: [",
                                   GLOBAL_DOC_ID, "]");
    }
    if (doc_id_col->type()->id() != arrow::Type::UINT64 ||
        doc_id_col->length() != batch.num_rows()) {
      return Status::InternalError(
          "Invalid GLOBAL_DOC_ID column in scan batch");
    }
    const auto *id_arr =
        static_cast<const arrow::UInt64Array *>(doc_id_col.get());
    const bool id_no_null = id_arr->null_count() == 0;
    for (size_t i = 0; i < count; ++i) {
      const int64_t row = static_cast<int64_t>(rows[i]);
      if (!id_no_null && id_arr->IsNull(row)) {
        return Status::InternalError(
            "Null GLOBAL_DOC_ID encountered in scan batch");
      }
      batch_docs[i]->set_doc_id(id_arr->Value(row));
    }
  }

  struct ResolvedBatchCol {
    const FieldSchema *schema{nullptr};
    std::shared_ptr<arrow::Array> col;
  };
  std::vector<ResolvedBatchCol> user_cols;
  user_cols.reserve(query_info.select_item_schema_ptrs().size());
  size_t guaranteed_fields = 0;
  size_t partial_nullable_fields = 0;
  for (const auto &[field_name, field_schema] :
       query_info.select_item_schema_ptrs()) {
    if (!field_schema ||
        FieldSchema::is_vector_field(field_schema->data_type())) {
      continue;
    }
    auto col = batch.GetColumnByName(field_name);
    if (!col) {
      return Status::InternalError("Column not found in scan batch: [",
                                   field_name, "]");
    }
    if (col->length() != batch.num_rows()) {
      return Status::InternalError("Column length mismatch in scan batch: [",
                                   field_name, "] expected=", batch.num_rows(),
                                   " actual=", col->length());
    }
    const int64_t nulls = col->null_count();
    if (!(batch.num_rows() > 0 && nulls == batch.num_rows())) {
      if (!field_schema->nullable() || nulls == 0) {
        ++guaranteed_fields;
      } else {
        ++partial_nullable_fields;
      }
    }
    user_cols.push_back(ResolvedBatchCol{field_schema, std::move(col)});
  }
  accumulate_vector_reserve_counts(query_info, &guaranteed_fields,
                                   &partial_nullable_fields);
  reserve_doc_fields(batch_docs.data(), count, guaranteed_fields,
                     partial_nullable_fields);

  for (const auto &entry : user_cols) {
    auto s = ConvertArrowColumnRowsToDocPtrs(entry.col.get(), *entry.schema,
                                             rows, count, batch_docs.data());
    if (!s.ok()) {
      return s;
    }
  }

  if (query_info.is_include_vector()) {
    QueryBuffer<int> local_rows(segment.uses_buffer_storage(), count);
    for (size_t i = 0; i < count; ++i) {
      local_rows.values[i] = static_cast<int>(base_row + rows[i]);
    }
    auto s = materialize_vectors_for_segment(
        segment, query_info, local_rows.values, batch_docs.data());
    if (!s.ok()) {
      return s;
    }
  } else if (!query_info.selected_vector_fields().empty()) {
    return Status::InternalError(
        "Column not found in output without include_vector: [",
        query_info.selected_vector_fields().front().field_name, "]");
  }
  return Status::OK();
} catch (const QueryBufferAllocationError &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED, std::string{});
}

Status DocMaterializer::materialize_global_doc_ids(
    const Segment &segment, const std::vector<int> &rows,
    std::vector<uint64_t> *out_ids) try {
  if (rows.empty()) {
    return Status::OK();
  }
  auto &mutable_seg = const_cast<Segment &>(segment);
  auto prepared = mutable_seg.prepare_forward_read({GLOBAL_DOC_ID}, false);
  if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, prepared.status().message());
  }
  if (prepared.ok() && prepared->view && prepared->view->num_columns() == 1) {
    const auto &col = *prepared->view->column(0);
    if (col.type()->id() != arrow::Type::UINT64) {
      return Status::InternalError("Invalid GLOBAL_DOC_ID column type: ",
                                   col.type()->ToString());
    }
    if (col.supports_typed_cpu_reads() &&
        col.layout() == ForwardColumn::Layout::kFixedWidth &&
        col.byte_width() == static_cast<int>(sizeof(uint64_t))) {
      const auto &spans = col.spans();
      for (int row : rows) {
        if (row < 0) {
          return Status::InternalError(
              "Negative local row ID during materialize");
        }
        auto loc = col.locate(static_cast<uint64_t>(row));
        if (!loc) {
          return Status::InternalError(
              "Row ID out of range in ForwardReadView: ", row);
        }
        const auto &span = spans[static_cast<size_t>(loc->chunk_index)];
        const int64_t abs_idx = span.offset + loc->offset;
        if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
          return Status::InternalError("Null GLOBAL_DOC_ID encountered");
        }
        out_ids->push_back(load_typed<uint64_t>(span.values, abs_idx));
      }
    } else {
      const auto &arrays = col.arrays();
      for (int row : rows) {
        if (row < 0) {
          return Status::InternalError(
              "Negative local row ID during materialize");
        }
        auto loc = col.locate(static_cast<uint64_t>(row));
        if (!loc) {
          return Status::InternalError(
              "Row ID out of range in ForwardReadView: ", row);
        }
        const auto *arr = static_cast<const arrow::UInt64Array *>(
            arrays[static_cast<size_t>(loc->chunk_index)]);
        if (arr->IsNull(loc->offset)) {
          return Status::InternalError("Null GLOBAL_DOC_ID encountered");
        }
        out_ids->push_back(arr->Value(loc->offset));
      }
    }
    return Status::OK();
  }

  QueryBuffer<int> batch_rows(segment.uses_buffer_storage());
  for (size_t offset = 0; offset < rows.size(); offset += kMaxFetchBatchRows) {
    const size_t count = std::min(kMaxFetchBatchRows, rows.size() - offset);
    const std::vector<int> *req_rows = &rows;
    if (offset != 0 || count != rows.size()) {
      batch_rows.reserve(count);
      batch_rows.values.assign(
          rows.begin() + static_cast<std::ptrdiff_t>(offset),
          rows.begin() + static_cast<std::ptrdiff_t>(offset + count));
      req_rows = &batch_rows.values;
    }

    auto table_res = segment.fetch({GLOBAL_DOC_ID}, *req_rows);
    if (!table_res.ok()) {
      return status_from_arrow(table_res.status(),
                               "Cannot fetch GLOBAL_DOC_ID rows: ");
    }
    auto table = std::move(*table_res);
    if (!table) {
      return Status::InternalError("Cannot fetch GLOBAL_DOC_ID rows");
    }
    if (table->num_rows() != static_cast<int64_t>(count)) {
      return Status::InternalError(
          "GLOBAL_DOC_ID row count mismatch: expected=", count,
          " actual=", table->num_rows());
    }
    auto doc_id_col = table->GetColumnByName(GLOBAL_DOC_ID);
    if (!doc_id_col) {
      return Status::InternalError("Column not found in fetched table: [",
                                   GLOBAL_DOC_ID, "]");
    }
    if (doc_id_col->type()->id() != arrow::Type::UINT64) {
      return Status::InternalError("Invalid GLOBAL_DOC_ID column type: ",
                                   doc_id_col->type()->ToString());
    }
    if (doc_id_col->length() != static_cast<int64_t>(count)) {
      return Status::InternalError(
          "GLOBAL_DOC_ID column length mismatch: expected=", count,
          " actual=", doc_id_col->length());
    }
    if (doc_id_col->null_count() != 0) {
      return Status::InternalError("Null GLOBAL_DOC_ID encountered in table");
    }
    for (const auto &chunk : doc_id_col->chunks()) {
      const auto *arr = static_cast<const arrow::UInt64Array *>(chunk.get());
      for (int64_t i = 0; i < arr->length(); ++i) {
        out_ids->push_back(arr->Value(i));
      }
    }
  }
  return Status::OK();
} catch (const QueryBufferAllocationError &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED, std::string{});
}

}  // namespace zvec::sqlengine
