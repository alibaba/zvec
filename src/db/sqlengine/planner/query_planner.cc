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

#include "query_planner.h"
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include <arrow/acero/api.h>
#include <arrow/compute/api.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include <zvec/db/type.h>
#include "db/common/constants.h"
#include "db/common/global_resource.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/analyzer/query_node.h"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/fts_recall_node.h"
#include "db/sqlengine/planner/invert_recall_node.h"
#include "db/sqlengine/planner/ops/check_not_filtered_op.h"
#include "db/sqlengine/planner/ops/contain_op.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"
#include "db/sqlengine/planner/ops/in_op.h"
#include "db/sqlengine/planner/plan_info.h"
#include "db/sqlengine/planner/segment_node.h"
#include "db/sqlengine/planner/topk_merge_node.h"
#include "db/sqlengine/planner/vector_recall_node.h"
#include "optimizer.h"

namespace zvec::sqlengine {

namespace cp = ::arrow::compute;
namespace ac = ::arrow::acero;

static const char *FilterFactory(const Segment &segment) {
  return segment.uses_buffer_storage() ? PlanInfo::kBufferedFilter : "filter";
}

static Status RecallSchemaError(const arrow::Status &status) {
  if (status.IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
  }
  return Status::InternalError("Cannot build recall schema");
}

QueryPlanner::QueryPlanner(CollectionSchema *schema) : schema_(schema) {}

template <typename T>
auto convert_node_to_value(const QueryNode::Ptr &node) {
  const std::string &str = node->text();
  T value;
  if constexpr (std::is_same_v<T, int32_t>) {
    ailego::StringHelper::ToInt32(str, &value);
  } else if constexpr (std::is_same_v<T, int64_t>) {
    ailego::StringHelper::ToInt64(str, &value);
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    ailego::StringHelper::ToUint32(str, &value);
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    ailego::StringHelper::ToUint64(str, &value);
  } else if constexpr (std::is_same_v<T, float>) {
    ailego::StringHelper::ToFloat(str, &value);
  } else if constexpr (std::is_same_v<T, double>) {
    ailego::StringHelper::ToDouble(str, &value);
  } else {
    static_assert(!std::is_same_v<T, T>, "Unsupported type for conversion");
  }
  return value;
}


template <typename ArrowType>
arrow::Result<std::shared_ptr<arrow::Array>> to_arrow_array(
    const std::vector<QueryNode::Ptr> &input, arrow::MemoryPool *pool) {
  using CType = typename ArrowType::c_type;
  typename arrow::TypeTraits<ArrowType>::BuilderType builder(pool);
  ARROW_RETURN_NOT_OK(builder.Reserve(input.size()));

  for (auto &s : input) {
    ARROW_RETURN_NOT_OK(builder.Append(convert_node_to_value<CType>(s)));
  }

  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> to_arrow_string_array(
    const std::vector<QueryNode::Ptr> &input, arrow::MemoryPool *pool) {
  arrow::StringBuilder builder(pool);
  ARROW_RETURN_NOT_OK(builder.Reserve(input.size()));

  for (auto &s : input) {
    ARROW_RETURN_NOT_OK(builder.Append(s->text()));
  }

  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> to_arrow_bool_array(
    const std::vector<QueryNode::Ptr> &input, arrow::MemoryPool *pool) {
  arrow::BooleanBuilder builder(pool);
  ARROW_RETURN_NOT_OK(builder.Reserve(input.size()));

  for (auto &s : input) {
    // input is normalized to "true" or "false"
    ARROW_RETURN_NOT_OK(builder.Append(s->text() == "true"));
  }

  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> create_array_from_list_node(
    DataType data_type, const QueryListNode *list_node,
    arrow::MemoryPool *pool) {
  auto const &value_expr_list = list_node->value_expr_list();
  switch (data_type) {
    case DataType::INT32:
      return to_arrow_array<arrow::Int32Type>(value_expr_list, pool);
    case DataType::UINT32:
      return to_arrow_array<arrow::UInt32Type>(value_expr_list, pool);
    case DataType::INT64:
      return to_arrow_array<arrow::Int64Type>(value_expr_list, pool);
    case DataType::UINT64:
      return to_arrow_array<arrow::UInt64Type>(value_expr_list, pool);
    case DataType::FLOAT:
      return to_arrow_array<arrow::FloatType>(value_expr_list, pool);
    case DataType::DOUBLE:
      return to_arrow_array<arrow::DoubleType>(value_expr_list, pool);
    case DataType::STRING:
      return to_arrow_string_array(value_expr_list, pool);
    case DataType::BOOL:
      return to_arrow_bool_array(value_expr_list, pool);
    default:
      LOG_ERROR("Unsupported data type for list node. %d", (int)data_type);
      return arrow::Status::Invalid("Unsupported data type for list node.");
  }
}

Result<cp::Expression> QueryPlanner::create_filter_node(
    const QueryNode *query_node, const Segment &segment) {
  const QueryNode *left = query_node->left_node();
  const QueryNode *right = query_node->right_node();

  arrow::Expression left_exp;
  DataType data_type;
  if (left->op() == QueryNodeOp::Q_ID) {
    left_exp = cp::field_ref(left->text());
    auto field_schema = schema_->get_forward_field(left->text());
    data_type = field_schema->data_type();
  } else if (left->op() == QueryNodeOp::Q_FUNCTION_CALL) {
    const QueryFuncNode *func_node = dynamic_cast<const QueryFuncNode *>(left);
    const auto &func_name = func_node->get_func_name_node()->text();
    const auto &arguments = func_node->arguments();
    if (func_name == kFuncArrayLength) {
      left_exp =
          cp::call("list_value_length", {cp::field_ref(arguments[0]->text())});
      // assume array_length argument is uint32
      data_type = DataType::UINT32;
    } else {
      return tl::make_unexpected(
          Status::InvalidArgument("unexpected function call", func_name));
    }
  } else {
    LOG_ERROR("Unexpected left op. expr[%s]", query_node->text().c_str());
    return tl::make_unexpected(
        Status::InvalidArgument("unexpected left op", left->text()));
  }

  cp::Expression right_exp;
  const std::string &filter_value = right->text();
  auto op = query_node->op();
  if (op == QueryNodeOp::Q_IS_NULL) {
    return cp::is_null(std::move(left_exp));
  } else if (op == QueryNodeOp::Q_IS_NOT_NULL) {
    return cp::is_valid(std::move(left_exp));
  }

  // TODO: check invalid filter
  if (op == QueryNodeOp::Q_IN || op == QueryNodeOp::Q_CONTAIN_ALL ||
      op == QueryNodeOp::Q_CONTAIN_ANY) {
    const QueryListNode *list_node = dynamic_cast<const QueryListNode *>(right);
    auto array_res = create_array_from_list_node(
        FieldSchema::get_element_data_type(data_type), list_node,
        segment.query_memory_pool());
    if (!array_res.ok()) {
      if (array_res.status().IsOutOfMemory()) {
        return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                          array_res.status().message()));
      }
      return tl::make_unexpected(Status::InvalidArgument(
          "create array failed", array_res.status().ToString()));
    }
    if (op == QueryNodeOp::Q_IN) {
      // Keep NULL inputs inconclusive so NOT IN cannot select them.
      auto in_filter = cp::call(
          segment.uses_buffer_storage() ? kBufferedIn : "is_in",
          {std::move(left_exp)},
          std::make_shared<cp::SetLookupOptions>(
              array_res.MoveValueUnsafe(), cp::SetLookupOptions::INCONCLUSIVE));
      if (list_node->exclude()) {
        return cp::not_(std::move(in_filter));
      }
      return in_filter;
    }
    auto contain_filter =
        cp::call(op == QueryNodeOp::Q_CONTAIN_ALL ? kContainAll : kContainAny,
                 {std::move(left_exp)},
                 std::make_shared<ContainOp::Options>(
                     ContainOp::Args{array_res.MoveValueUnsafe(), data_type}));
    if (list_node->exclude()) {
      return cp::not_(std::move(contain_filter));
    }
    return contain_filter;
  }

  switch (data_type) {
    case DataType::STRING: {
      if (op == sqlengine::QueryNodeOp::Q_LIKE) {
        return cp::call("match_like", {std::move(left_exp)},
                        cp::MatchSubstringOptions(filter_value));
      } else {
        right_exp = cp::literal(filter_value);
      }
      break;
    }
    case DataType::INT32: {
      int32_t int32_value;
      ailego::StringHelper::ToInt32(filter_value, &int32_value);
      right_exp = cp::literal(int32_value);
      break;
    }
    case DataType::UINT32: {
      uint32_t uint32_value;
      ailego::StringHelper::ToUint32(filter_value, &uint32_value);
      right_exp = cp::literal(uint32_value);
      break;
    }
    case DataType::INT64: {
      int64_t int64_value;
      ailego::StringHelper::ToInt64(filter_value, &int64_value);
      right_exp = cp::literal(int64_value);
      break;
    }
    case DataType::UINT64: {
      uint64_t uint64_value;
      ailego::StringHelper::ToUint64(filter_value, &uint64_value);
      right_exp = cp::literal(uint64_value);
      break;
    }
    case DataType::FLOAT: {
      float float_value;
      ailego::StringHelper::ToFloat(filter_value, &float_value);
      right_exp = cp::literal(float_value);
      break;
    }
    case DataType::DOUBLE: {
      double double_value;
      ailego::StringHelper::ToDouble(filter_value, &double_value);
      right_exp = cp::literal(double_value);
      break;
    }
    case DataType::BOOL: {
      std::string lower_filter_value;
      lower_filter_value.resize(filter_value.size());
      bool bool_value;
      std::transform(filter_value.begin(), filter_value.end(),
                     lower_filter_value.begin(), ::tolower);
      if (lower_filter_value == "true") {
        bool_value = true;
      } else if (lower_filter_value == "false") {
        bool_value = false;
      } else {
        LOG_ERROR("Unrecognized bool value: %s", filter_value.c_str());
        return tl::make_unexpected(
            Status::InvalidArgument("unexpected bool value", filter_value));
      }
      right_exp = cp::literal(bool_value);
      break;
    }
    default: {
      LOG_ERROR("filter to data type is not supported.");
      return tl::make_unexpected(Status::InvalidArgument(
          "filter to data type is not supported", data_type));
      break;
    }
  }

  switch (op) {
    case sqlengine::QueryNodeOp::Q_EQ:
      return cp::equal(std::move(left_exp), std::move(right_exp));
    case sqlengine::QueryNodeOp::Q_NE:
      return cp::not_equal(std::move(left_exp), std::move(right_exp));
    case sqlengine::QueryNodeOp::Q_GT:
      return cp::greater(std::move(left_exp), std::move(right_exp));
    case sqlengine::QueryNodeOp::Q_LT:
      return cp::less(std::move(left_exp), std::move(right_exp));
    case sqlengine::QueryNodeOp::Q_GE:
      return cp::greater_equal(std::move(left_exp), std::move(right_exp));
    case sqlengine::QueryNodeOp::Q_LE:
      return cp::less_equal(std::move(left_exp), std::move(right_exp));
      // NOTE: Q_LIKE already handled above

    default:
      return tl::make_unexpected(Status::InvalidArgument("unexpected op", op));
      break;
  }
  return tl::make_unexpected(Status::InvalidArgument("unexpected op", op));
}

Result<cp::Expression> QueryPlanner::parse_filter(const QueryNode *query_node,
                                                  const Segment &segment) {
  if (!query_node) {
    return cp::literal(true);
  }
  if (query_node->type() == QueryNode::QueryNodeType::REL_EXPR) {
    return create_filter_node(query_node, segment);
  }
  if (query_node->type() == QueryNode::QueryNodeType::LOGIC_EXPR) {
    auto left = parse_filter(query_node->left_node(), segment);
    if (!left) {
      return left;
    }
    auto right = parse_filter(query_node->right_node(), segment);
    if (!right) {
      return right;
    }
    if (query_node->op() == QueryNodeOp::Q_AND) {
      return cp::and_(std::move(left.value()), std::move(right.value()));
    } else if (query_node->op() == QueryNodeOp::Q_OR) {
      return cp::or_(std::move(left.value()), std::move(right.value()));
    }
  }
  return tl::make_unexpected(
      Status::InvalidArgument("unexpected ", query_node->text()));
}


Result<PlanInfo::Ptr> QueryPlanner::make_plan(
    const std::vector<Segment::Ptr> &segments, const std::string &trace_id,
    sqlengine::QueryInfo::Ptr query_info) {
  // make logic plan from query_info
  // PlanInfo::Ptr logical_plan = make_logical_plan(query_info);

  // do logic optimization here

  // as we don't have logic optimization in a period of time,
  // simply make physical plan directly from query info
  return make_physical_plan(segments, trace_id, std::move(query_info));
}

static Status validate_segment_schemas(
    const std::vector<PlanInfo::Ptr> &segment_plans) {
  const auto base_schema = segment_plans.front()->schema();
  for (size_t idx = 1; idx < segment_plans.size(); ++idx) {
    const auto seg_schema = segment_plans[idx]->schema();
    if (!base_schema || !seg_schema ||
        base_schema->num_fields() != seg_schema->num_fields()) {
      return Status::InternalError(
          "Segment plan schema mismatch: segment[0] fields=",
          base_schema ? base_schema->num_fields() : -1, " vs segment[", idx,
          "] fields=", seg_schema ? seg_schema->num_fields() : -1);
    }
    for (int f = 0; f < base_schema->num_fields(); ++f) {
      const auto &base_field = base_schema->field(f);
      const auto &seg_field = seg_schema->field(f);
      if (base_field->name() != seg_field->name() ||
          !base_field->type()->Equals(*seg_field->type())) {
        return Status::InternalError(
            "Segment plan field mismatch at index ", f, ": segment[0]=(",
            base_field->name(), ":", base_field->type()->ToString(),
            ") vs segment[", idx, "]=(", seg_field->name(), ":",
            seg_field->type()->ToString(), ")");
      }
    }
  }
  return Status::OK();
}

Result<std::shared_ptr<arrow::Schema>> append_output_projection(
    const Segment &seg, QueryInfo &query_info,
    const std::shared_ptr<arrow::Schema> &input_schema, ac::Declaration *node) {
  const auto &selected_scalars = query_info.get_selected_scalar_field_names();
  std::vector<cp::Expression> expressions;
  std::vector<std::string> names;
  arrow::FieldVector output_fields;
  const size_t vector_count = query_info.is_include_vector()
                                  ? query_info.selected_vector_fields().size()
                                  : 0;
  expressions.reserve(selected_scalars.size() + vector_count);
  names.reserve(selected_scalars.size() + vector_count);
  output_fields.reserve(selected_scalars.size() + vector_count);

  for (const auto &field_name : selected_scalars) {
    auto field = input_schema->GetFieldByName(field_name);
    if (!field) {
      return tl::make_unexpected(Status::InternalError(
          "Selected scalar field not found in input schema: ", field_name));
    }
    expressions.emplace_back(cp::field_ref(field_name));
    names.emplace_back(field_name);
    output_fields.emplace_back(std::move(field));
  }

  if (query_info.is_include_vector()) {
    for (const auto &vector_field : query_info.selected_vector_fields()) {
      auto indexer = seg.get_combined_vector_indexer(vector_field.field_name);
      if (!indexer) {
        return tl::make_unexpected(Status::InvalidArgument(
            "vector indexer not found:", vector_field.field_name));
      }
      if (vector_field.field_schema_ptr->is_dense_vector()) {
        expressions.emplace_back(
            cp::call("fetch_vector", {cp::field_ref(LOCAL_ROW_ID)},
                     std::make_shared<FetchVectorOp::Options>(indexer, true)));
        output_fields.emplace_back(
            arrow::field(vector_field.field_name, arrow::binary()));
      } else {
        expressions.emplace_back(
            cp::call("fetch_sparse_vector", {cp::field_ref(LOCAL_ROW_ID)},
                     std::make_shared<FetchVectorOp::Options>(indexer, false)));
        output_fields.emplace_back(
            arrow::field(vector_field.field_name, Util::sparse_type()));
      }
      names.emplace_back(vector_field.field_name);
    }
  }

  *node = ac::Declaration{
      "project",
      {std::move(*node)},
      ac::ProjectNodeOptions{std::move(expressions), std::move(names)}};
  return arrow::schema(std::move(output_fields));
}

Result<PlanInfo::Ptr> QueryPlanner::make_physical_plan(
    const std::vector<Segment::Ptr> &segments, const std::string & /*trace_id*/,
    sqlengine::QueryInfo::Ptr query_info) {
  const std::string &table_name = schema_->name();
  if (segments.empty()) {
    LOG_ERROR("Segment not found [%s]", table_name.c_str());
    return tl::make_unexpected(
        Status::InvalidArgument("segment not found:", table_name));
  }
  if (!query_info) {
    return tl::make_unexpected(
        Status::InvalidArgument("query_info is null:", table_name));
  }

  LOG_DEBUG("Making plan for collection[%s] query_info[%s]", table_name.c_str(),
            query_info->to_string().c_str());
  int topn = query_info->query_topn();
  bool has_vector = query_info->vector_cond_info() != nullptr;
  bool has_fts = query_info->fts_cond_info() != nullptr;
  bool vector_is_reverse =
      has_vector && query_info->vector_cond_info()->is_reverse_sort();
  bool has_group_by = query_info->group_by() != nullptr;
  const bool merge_topk =
      (has_vector || has_fts) && !has_group_by && segments.size() > 1;

  // optimize plan by instrument query info condition, eg adjust invert cond
  Optimizer::Ptr optimizer =
      InvertCondOptimizer::CreateInvertCondOptimizer(schema_);
  int num_segments = segments.size();
  std::vector<PlanInfo::Ptr> segment_plans;
  std::vector<TopKMergeNode::RecallTask> recall_tasks;
  if (merge_topk) {
    recall_tasks.resize(segments.size());
  } else {
    segment_plans.resize(segments.size());
  }
  // Only segments with an inverted condition can be mutated by
  // InvertCondOptimizer. Clone per segment for multi-segment queries so the
  // template query_info remains unmodified and each segment optimizes
  // independently; otherwise share the immutable query_info across segments.
  const bool clone_per_segment =
      (segments.size() > 1) && (query_info->invert_cond() != nullptr);
  // Cache ONLY the unbound Arrow compute::Expression built from the shared
  // base filter_cond. Every segment still binds and initializes its own
  // independent KernelState before execution; never cache a bound expression.
  std::optional<cp::Expression> parsed_base_forward_filter;
  for (int idx = 0; idx < num_segments; ++idx) {
    auto &segment = segments[idx];
    QueryInfo::Ptr segment_query_info =
        clone_per_segment ? query_info->clone() : query_info;
    bool only_invert_before_opt =
        segment_query_info->invert_cond() != nullptr &&
        segment_query_info->filter_cond() == nullptr;
    bool rewritten = false;
    if (optimizer) {
      rewritten = optimizer->optimize(segment.get(), segment_query_info.get());
      LOG_DEBUG(
          "Segment filter plan. collection[%s] segment[%zu] "
          "invert_to_forward_rewrite[%s] has_invert_filter[%d] "
          "has_forward_filter[%d]",
          table_name.c_str(), static_cast<size_t>(segment->id()),
          rewritten ? "applied" : "unchanged",
          segment_query_info->invert_cond() != nullptr,
          segment_query_info->filter_cond() != nullptr);
    }
    bool only_forward_after_opt =
        segment_query_info->invert_cond() == nullptr &&
        segment_query_info->filter_cond() != nullptr;
    // if only invert cond before opt and only forward cond after opt,
    // single stage search should be performed as large ratio of docs match
    // with filter
    bool single_stage_search = only_invert_before_opt && only_forward_after_opt;
    std::unique_ptr<arrow::compute::Expression> forward_filter;
    if (segment_query_info->filter_cond()) {
      if (!rewritten && parsed_base_forward_filter.has_value()) {
        forward_filter =
            std::make_unique<cp::Expression>(*parsed_base_forward_filter);
      } else {
        auto filter =
            parse_filter(segment_query_info->filter_cond().get(), *segment);
        if (!filter) {
          LOG_ERROR("Parse filter failed: %s", filter.error().c_str());
          return tl::make_unexpected(filter.error());
        }
        if (!rewritten) {
          parsed_base_forward_filter = filter.value();
        }
        forward_filter =
            std::make_unique<cp::Expression>(std::move(filter.value()));
      }
    }

    if (merge_topk) {
      auto doc_filter = build_doc_filter(segment, segment_query_info,
                                         forward_filter, single_stage_search);
      if (!doc_filter) {
        LOG_ERROR("Build doc filter failed: %s", doc_filter.error().c_str());
        return tl::make_unexpected(doc_filter.error());
      }
      auto recall = segment_query_info->vector_cond_info()
                        ? VectorRecallNode::Recall
                        : FtsRecallNode::Recall;
      recall_tasks[idx] = [segment, info = std::move(segment_query_info),
                           filter = std::move(doc_filter.value()),
                           recall] { return recall(segment, info, filter); };
      continue;
    }

    Result<PlanInfo::Ptr> seg_plan;
    if (segment_query_info->vector_cond_info()) {
      seg_plan = vector_scan(segment, std::move(segment_query_info),
                             std::move(forward_filter), single_stage_search);
    } else if (segment_query_info->fts_cond_info()) {
      seg_plan = fts_scan(segment, std::move(segment_query_info),
                          std::move(forward_filter), single_stage_search);
    } else if (segment_query_info->invert_cond()) {
      seg_plan = invert_scan(segment, std::move(segment_query_info),
                             std::move(forward_filter));
    } else {
      seg_plan = forward_scan(segment, std::move(segment_query_info),
                              std::move(forward_filter));
    }
    if (!seg_plan) {
      LOG_ERROR("Make plan failed: %s", seg_plan.error().c_str());
      return seg_plan;
    }
    if (segments.size() == 1) {
      return seg_plan;
    }
    segment_plans[idx] = std::move(seg_plan.value());
  }

  ailego::ThreadPool *pool = GlobalResource::Instance().query_thread_pool();
  if (merge_topk) {
    const bool descending = has_vector ? vector_is_reverse : true;
    auto merge_res = TopKMergeNode::Create(std::move(recall_tasks), segments,
                                           query_info, descending, pool);
    if (!merge_res) {
      return tl::make_unexpected(merge_res.error());
    }
    return std::make_shared<PlanInfo>(std::move(merge_res.value()));
  }

  // Scalar-only multi-segment queries can diverge in schema when segments take
  // different scan paths (e.g. forward_scan vs invert_scan, or different
  // optimizer/deletion filter shapes). Project them to selected_scalars only
  // when divergence occurs, after per-segment fetch(topn), so uniform queries
  // pay zero extra Acero project-node overhead.
  auto schema_status = validate_segment_schemas(segment_plans);
  if (!schema_status.ok() && !has_vector && !has_fts &&
      !query_info->is_include_vector()) {
    const auto &selected_scalars =
        query_info->get_selected_scalar_field_names();
    for (size_t idx = 0; idx < segment_plans.size(); ++idx) {
      const auto &seg_schema = segment_plans[idx]->schema();
      if (!seg_schema) {
        return tl::make_unexpected(Status::InternalError(
            "Segment plan schema is null at index ", idx));
      }
      bool already_aligned = static_cast<size_t>(seg_schema->num_fields()) ==
                             selected_scalars.size();
      for (size_t c = 0; already_aligned && c < selected_scalars.size(); ++c) {
        if (seg_schema->field(static_cast<int>(c))->name() !=
            selected_scalars[c]) {
          already_aligned = false;
        }
      }
      if (already_aligned) {
        continue;
      }

      auto projected = segment_plans[idx]->take_plan();
      auto projected_schema = append_output_projection(
          *segments[idx], *query_info, seg_schema, &projected);
      if (!projected_schema) {
        return tl::make_unexpected(
            Status::InternalError("Failed to project segment[", idx,
                                  "]: ", projected_schema.error().message()));
      }
      segment_plans[idx] = std::make_shared<PlanInfo>(
          std::move(projected), std::move(projected_schema.value()),
          segments[idx]->query_memory_pool());
    }
    schema_status = validate_segment_schemas(segment_plans);
  }
  if (!schema_status.ok()) {
    return tl::make_unexpected(std::move(schema_status));
  }

  auto recall_node =
      std::make_shared<SegmentNode>(std::move(segment_plans), pool);
  auto source_node_options =
      arrow::acero::SourceNodeOptions{recall_node->schema(), recall_node->gen(),
                                      arrow::compute::Ordering::Implicit()};
  ac::Declaration node{"source", source_node_options};

  if (has_vector) {
    node = ac::Declaration{
        "order_by",
        {std::move(node)},
        ac::OrderByNodeOptions{cp::Ordering{{cp::SortKey{
            FIELD_SCORE, vector_is_reverse ? cp::SortOrder::Descending
                                           : cp::SortOrder::Ascending}}}}};
  } else if (has_fts) {
    // FTS uses BM25 where higher score = more relevant. Per-segment results
    // are already in descending score order; merging multiple segments
    // requires a global re-sort to keep the contract.
    node = ac::Declaration{"order_by",
                           {std::move(node)},
                           ac::OrderByNodeOptions{cp::Ordering{{cp::SortKey{
                               FIELD_SCORE, cp::SortOrder::Descending}}}}};
  }

  // group by need to collect all docs
  if (!has_group_by) {
    node = ac::Declaration{
        "fetch", {std::move(node)}, ac::FetchNodeOptions{0, topn}};
  }
  return std::make_shared<PlanInfo>(std::move(node), recall_node->schema(),
                                    segments.front()->query_memory_pool());
}

Result<PlanInfo::Ptr> QueryPlanner::forward_scan(
    Segment::Ptr seg, QueryInfo::Ptr query_info,
    std::unique_ptr<arrow::compute::Expression> forward_filter) {
  const bool need_extra_columns = (forward_filter != nullptr) ||
                                  query_info->is_include_vector() ||
                                  (seg->get_filter() != nullptr);
  auto reader = seg->scan(need_extra_columns
                              ? query_info->get_all_fetched_scalar_field_names()
                              : query_info->get_selected_scalar_field_names());
  if (!reader) {
    return tl::make_unexpected(
        Status::InternalError("Segment scan failed for segment ", seg->id()));
  }
  // Re-check deletion state after scan() takes its segment-locked snapshot:
  // if the first deletion arrived concurrently before scan(), rescan with
  // LOCAL_ROW_ID so check_not_filtered drops the superseded row.
  auto seg_filter = seg->get_filter();
  if (seg_filter && !need_extra_columns) {
    reader = seg->scan(query_info->get_all_fetched_scalar_field_names());
    if (!reader) {
      return tl::make_unexpected(
          Status::InternalError("Segment scan failed for segment ", seg->id()));
    }
  }
  auto schema = reader->schema();
  if (!schema) {
    return tl::make_unexpected(Status::InternalError(
        "Segment scan returned null schema for segment ", seg->id()));
  }
  ac::Declaration node{
      "record_batch_reader_source",
      ac::RecordBatchReaderSourceNodeOptions{std::move(reader)}};

  if (seg_filter) {
    cp::Expression check_not_filtered =
        cp::call(kCheckNotFiltered, {cp::field_ref(LOCAL_ROW_ID)},
                 std::make_shared<CheckNotFilteredOp::Options>(seg_filter));
    node =
        ac::Declaration{FilterFactory(*seg),
                        {std::move(node)},
                        ac::FilterNodeOptions(std::move(check_not_filtered))};
  }

  if (forward_filter) {
    node = ac::Declaration{FilterFactory(*seg),
                           {std::move(node)},
                           ac::FilterNodeOptions(std::move(*forward_filter))};
  }

  if (query_info->is_include_vector()) {
    auto projected_schema =
        append_output_projection(*seg, *query_info, schema, &node);
    if (!projected_schema) {
      return tl::make_unexpected(projected_schema.error());
    }
    schema = std::move(projected_schema.value());
  }

  node = ac::Declaration{"fetch",
                         {std::move(node)},
                         ac::FetchNodeOptions{0, query_info->query_topn()}};
  return std::make_shared<PlanInfo>(std::move(node), std::move(schema),
                                    seg->query_memory_pool());
}

Result<DocFilter::Ptr> QueryPlanner::build_doc_filter(
    const Segment::Ptr &seg, const QueryInfo::Ptr &query_info,
    std::unique_ptr<arrow::compute::Expression> &forward_filter,
    bool single_stage_search) {
  std::unique_ptr<ac::Declaration> forward_filter_plan;
  // if single stage search is not enabled, first run acero plan to get
  // forward bitmap, then filter during search. otherwise, filter forward
  // during search.
  if (forward_filter && !single_stage_search) {
    auto reader = seg->scan(query_info->get_forward_filter_field_names());
    if (!reader || !reader->schema()) {
      return tl::make_unexpected(Status::InternalError(
          "Segment scan failed for forward filter on segment ", seg->id()));
    }
    ac::RecordBatchReaderSourceNodeOptions source_options{std::move(reader)};
    forward_filter_plan.reset(new ac::Declaration{ac::Declaration::Sequence({
        {"record_batch_reader_source", std::move(source_options)},
        {
            "project",
            ac::ProjectNodeOptions{{std::move(*forward_filter)},
                                   {kFieldIsValid}},
        },
    })});
    forward_filter.reset();
  }
  return std::make_shared<DocFilter>(seg, query_info,
                                     std::move(forward_filter_plan),
                                     std::move(forward_filter));
}

Result<PlanInfo::Ptr> QueryPlanner::vector_scan(
    Segment::Ptr seg, QueryInfo::Ptr query_info,
    std::unique_ptr<arrow::compute::Expression> forward_filter,
    bool single_stage_search) {
  auto doc_filter =
      build_doc_filter(seg, query_info, forward_filter, single_stage_search);
  if (!doc_filter) {
    return tl::make_unexpected(doc_filter.error());
  }

  int topn = query_info->query_topn();
  int batch_size = get_batch_size(*query_info, false);
  auto recall_node = std::make_shared<VectorRecallNode>(
      seg, std::move(query_info), std::move(doc_filter.value()), batch_size);
  if (!recall_node->schema()) {
    return tl::make_unexpected(RecallSchemaError(recall_node->schema_status()));
  }

  auto source_node_options =
      arrow::acero::SourceNodeOptions{recall_node->schema(), recall_node->gen(),
                                      arrow::compute::Ordering::Implicit()};
  ac::Declaration node{"source", source_node_options};
  // group by need to collect all docs
  if (!recall_node->query_info()->group_by()) {
    node = ac::Declaration{
        "fetch", {std::move(node)}, ac::FetchNodeOptions{0, topn}};
  }
  return std::make_shared<PlanInfo>(std::move(node), recall_node->schema(),
                                    seg->query_memory_pool());
}

Result<PlanInfo::Ptr> QueryPlanner::invert_scan(
    Segment::Ptr seg, QueryInfo::Ptr query_info,
    std::unique_ptr<arrow::compute::Expression> forward_filter) {
  auto topn = query_info->query_topn();
  int batch_size = get_batch_size(*query_info, forward_filter != nullptr);
  const bool need_extra_columns =
      (forward_filter != nullptr) || query_info->is_include_vector();
  auto recall_node = std::make_shared<InvertRecallNode>(
      seg, query_info, batch_size, need_extra_columns);
  if (!recall_node->schema()) {
    return tl::make_unexpected(RecallSchemaError(recall_node->schema_status()));
  }

  auto source_node_options =
      arrow::acero::SourceNodeOptions{recall_node->schema(), recall_node->gen(),
                                      arrow::compute::Ordering::Implicit()};
  ac::Declaration node{"source", source_node_options};
  if (forward_filter) {
    node = ac::Declaration{FilterFactory(*seg),
                           {std::move(node)},
                           ac::FilterNodeOptions(std::move(*forward_filter))};
  }

  auto schema = recall_node->schema();
  if (query_info->is_include_vector()) {
    auto projected_schema =
        append_output_projection(*seg, *query_info, schema, &node);
    if (!projected_schema) {
      return tl::make_unexpected(projected_schema.error());
    }
    schema = std::move(projected_schema.value());
  }

  node = ac::Declaration{
      "fetch", {std::move(node)}, ac::FetchNodeOptions{0, topn}};
  return std::make_shared<PlanInfo>(std::move(node), std::move(schema),
                                    seg->query_memory_pool());
}

Result<PlanInfo::Ptr> QueryPlanner::fts_scan(
    Segment::Ptr seg, QueryInfo::Ptr query_info,
    std::unique_ptr<arrow::compute::Expression> forward_filter,
    bool single_stage_search) {
  auto doc_filter =
      build_doc_filter(seg, query_info, forward_filter, single_stage_search);
  if (!doc_filter) {
    return tl::make_unexpected(doc_filter.error());
  }

  auto topn = query_info->query_topn();
  int batch_size = get_batch_size(*query_info, false);
  auto recall_node = std::make_shared<FtsRecallNode>(
      seg, std::move(query_info), std::move(doc_filter.value()), batch_size);
  if (!recall_node->schema()) {
    return tl::make_unexpected(RecallSchemaError(recall_node->schema_status()));
  }

  auto source_node_options =
      arrow::acero::SourceNodeOptions{recall_node->schema(), recall_node->gen(),
                                      arrow::compute::Ordering::Implicit()};
  ac::Declaration node{"source", source_node_options};

  node = ac::Declaration{
      "fetch", {std::move(node)}, ac::FetchNodeOptions{0, topn}};
  return std::make_shared<PlanInfo>(std::move(node), recall_node->schema(),
                                    seg->query_memory_pool());
}

int QueryPlanner::get_batch_size(const QueryInfo &info, bool has_later_filter) {
  // ref https://arrow.apache.org/docs/developers/cpp/acero.html#batch-size
  if (!info.query_orderbys().empty() || has_later_filter) {
    return 32 * 1024;
  }
  return std::min(info.query_topn(), 32U * 1024);
}

}  // namespace zvec::sqlengine
