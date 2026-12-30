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

#include "db/sqlengine/executor/filter_expr_builder.h"
#include <algorithm>
#include <cctype>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/compute/api.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/db/type.h>
#include "db/common/constants.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/common/arrow_status.h"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/ops/contain_op.h"
#include "db/sqlengine/planner/ops/in_op.h"

namespace zvec::sqlengine {
namespace cp = ::arrow::compute;
namespace {

template <typename T>
auto convert_node_to_value(const QueryNode::Ptr &node) {
  const std::string &str = node->text();
  T value{};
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
  ARROW_RETURN_NOT_OK(builder.Reserve(static_cast<int64_t>(input.size())));
  for (const auto &s : input) {
    ARROW_RETURN_NOT_OK(builder.Append(convert_node_to_value<CType>(s)));
  }
  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> to_arrow_string_array(
    const std::vector<QueryNode::Ptr> &input, arrow::MemoryPool *pool) {
  arrow::StringBuilder builder(pool);
  ARROW_RETURN_NOT_OK(builder.Reserve(static_cast<int64_t>(input.size())));
  for (const auto &s : input) {
    ARROW_RETURN_NOT_OK(builder.Append(s->text()));
  }
  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> to_arrow_bool_array(
    const std::vector<QueryNode::Ptr> &input, arrow::MemoryPool *pool) {
  arrow::BooleanBuilder builder(pool);
  ARROW_RETURN_NOT_OK(builder.Reserve(static_cast<int64_t>(input.size())));
  for (const auto &s : input) {
    ARROW_RETURN_NOT_OK(builder.Append(s->text() == "true"));
  }
  std::shared_ptr<arrow::Array> array;
  ARROW_RETURN_NOT_OK(builder.Finish(&array));
  return array;
}

arrow::Result<std::shared_ptr<arrow::Array>> create_array_from_list_node(
    DataType data_type, const QueryListNode *list_node,
    arrow::MemoryPool *pool) {
  const auto &value_expr_list = list_node->value_expr_list();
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

}  // namespace

Result<cp::Expression> FilterExprBuilder::CreateFilterNode(
    const CollectionSchema &schema, const QueryNode *query_node,
    const Segment &segment) {
  const QueryNode *left = query_node->left_node();
  const QueryNode *right = query_node->right_node();

  cp::Expression left_exp;
  DataType data_type;
  if (left->op() == QueryNodeOp::Q_ID) {
    left_exp = cp::field_ref(left->text());
    auto field_schema = schema.get_forward_field(left->text());
    if (!field_schema) {
      return tl::make_unexpected(
          Status::InvalidArgument("field not found in schema:", left->text()));
    }
    data_type = field_schema->data_type();
  } else if (left->op() == QueryNodeOp::Q_FUNCTION_CALL) {
    const auto *func_node = dynamic_cast<const QueryFuncNode *>(left);
    const auto &func_name = func_node->get_func_name_node()->text();
    const auto &arguments = func_node->arguments();
    if (func_name == kFuncArrayLength) {
      left_exp =
          cp::call("list_value_length", {cp::field_ref(arguments[0]->text())});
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

  if (op == QueryNodeOp::Q_IN || op == QueryNodeOp::Q_CONTAIN_ALL ||
      op == QueryNodeOp::Q_CONTAIN_ANY) {
    const auto *list_node = dynamic_cast<const QueryListNode *>(right);
    auto array_res = create_array_from_list_node(
        FieldSchema::get_element_data_type(data_type), list_node,
        segment.query_memory_pool());
    if (!array_res.ok()) {
      if (array_res.status().IsOutOfMemory()) {
        return tl::make_unexpected(status_from_arrow(array_res.status(), ""));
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
      if (op == QueryNodeOp::Q_LIKE) {
        return cp::call("match_like", {std::move(left_exp)},
                        cp::MatchSubstringOptions(filter_value));
      }
      right_exp = cp::literal(filter_value);
      break;
    }
    case DataType::INT32: {
      int32_t int32_value = 0;
      ailego::StringHelper::ToInt32(filter_value, &int32_value);
      right_exp = cp::literal(int32_value);
      break;
    }
    case DataType::UINT32: {
      uint32_t uint32_value = 0;
      ailego::StringHelper::ToUint32(filter_value, &uint32_value);
      right_exp = cp::literal(uint32_value);
      break;
    }
    case DataType::INT64: {
      int64_t int64_value = 0;
      ailego::StringHelper::ToInt64(filter_value, &int64_value);
      right_exp = cp::literal(int64_value);
      break;
    }
    case DataType::UINT64: {
      uint64_t uint64_value = 0;
      ailego::StringHelper::ToUint64(filter_value, &uint64_value);
      right_exp = cp::literal(uint64_value);
      break;
    }
    case DataType::FLOAT: {
      float float_value = 0.0f;
      ailego::StringHelper::ToFloat(filter_value, &float_value);
      right_exp = cp::literal(float_value);
      break;
    }
    case DataType::DOUBLE: {
      double double_value = 0.0;
      ailego::StringHelper::ToDouble(filter_value, &double_value);
      right_exp = cp::literal(double_value);
      break;
    }
    case DataType::BOOL: {
      std::string lower_filter_value;
      lower_filter_value.resize(filter_value.size());
      std::transform(filter_value.begin(), filter_value.end(),
                     lower_filter_value.begin(), ::tolower);
      bool bool_value = false;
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
    default:
      LOG_ERROR("filter to data type is not supported.");
      return tl::make_unexpected(Status::InvalidArgument(
          "filter to data type is not supported", data_type));
  }

  switch (op) {
    case QueryNodeOp::Q_EQ:
      return cp::equal(std::move(left_exp), std::move(right_exp));
    case QueryNodeOp::Q_NE:
      return cp::not_equal(std::move(left_exp), std::move(right_exp));
    case QueryNodeOp::Q_GT:
      return cp::greater(std::move(left_exp), std::move(right_exp));
    case QueryNodeOp::Q_LT:
      return cp::less(std::move(left_exp), std::move(right_exp));
    case QueryNodeOp::Q_GE:
      return cp::greater_equal(std::move(left_exp), std::move(right_exp));
    case QueryNodeOp::Q_LE:
      return cp::less_equal(std::move(left_exp), std::move(right_exp));
    default:
      return tl::make_unexpected(Status::InvalidArgument("unexpected op", op));
  }
}

Result<cp::Expression> FilterExprBuilder::Build(const CollectionSchema &schema,
                                                const QueryNode *query_node,
                                                const Segment &segment) {
  if (!query_node) {
    return cp::literal(true);
  }
  if (query_node->type() == QueryNode::QueryNodeType::REL_EXPR) {
    return CreateFilterNode(schema, query_node, segment);
  }
  if (query_node->type() == QueryNode::QueryNodeType::LOGIC_EXPR) {
    auto left = Build(schema, query_node->left_node(), segment);
    if (!left) {
      return left;
    }
    auto right = Build(schema, query_node->right_node(), segment);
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

Result<bool> FilterExprBuilder::EvalConstantBool(const cp::Expression &expr,
                                                 cp::ExecContext *ctx) {
  auto empty_schema = arrow::schema({});
  auto bind_res = expr.Bind(*empty_schema, ctx);
  if (!bind_res.ok()) {
    return tl::make_unexpected(status_from_arrow(
        bind_res.status(), "Bind constant forward filter failed: "));
  }
  auto bound = bind_res.MoveValueUnsafe();
  if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
    return tl::make_unexpected(
        Status::InternalError("Forward filter expression is not boolean"));
  }
  cp::ExecBatch empty_batch(std::vector<arrow::Datum>{}, 1);
  auto eval_res = cp::ExecuteScalarExpression(bound, empty_batch, ctx);
  if (!eval_res.ok()) {
    return tl::make_unexpected(status_from_arrow(
        eval_res.status(), "Execute constant forward filter failed: "));
  }
  const auto datum = eval_res.MoveValueUnsafe();
  if (datum.is_scalar()) {
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    return scalar.is_valid && scalar.value;
  }
  if (datum.is_array()) {
    auto arr =
        std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
    return arr->length() > 0 && arr->IsValid(0) && arr->Value(0);
  }
  return tl::make_unexpected(
      Status::InternalError("Forward filter expression is not boolean"));
}

}  // namespace zvec::sqlengine
