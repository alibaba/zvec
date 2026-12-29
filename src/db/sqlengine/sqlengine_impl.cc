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
// limitations under the License

#include "db/sqlengine/sqlengine_impl.h"
#include <algorithm>
#include <mutex>
#include <new>
#include <arrow/compute/initialize.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/type.h>
#include "db/common/constants.h"
#include "db/index/column/fts_column/fts_ast_rewriter.h"
#include "db/index/column/fts_column/fts_pipeline.h"
#include "db/index/column/fts_column/fts_query_ast.h"
#include "db/sqlengine/analyzer/query_analyzer.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/parser/select_info.h"
#include "db/sqlengine/parser/sql_info_helper.h"
#include "db/sqlengine/parser/zvec_parser.h"
#include "db/sqlengine/planner/op_register.h"
#include "db/sqlengine/row_interpreter/predicate.h"

namespace zvec::sqlengine {

namespace {

bool contains_phrase(const fts::FtsAstNode &node) {
  switch (node.type()) {
    case fts::FtsNodeType::PHRASE:
      return true;
    case fts::FtsNodeType::AND:
      for (const auto &child :
           static_cast<const fts::AndNode &>(node).children) {
        if (contains_phrase(*child)) return true;
      }
      return false;
    case fts::FtsNodeType::OR:
      for (const auto &child :
           static_cast<const fts::OrNode &>(node).children) {
        if (contains_phrase(*child)) return true;
      }
      return false;
    case fts::FtsNodeType::TERM:
    case fts::FtsNodeType::EMPTY:
      return false;
  }
  return false;
}

// Rejects any raw parsed filter AST referencing a vector field or vector
// matrix literal before expression rewriting / constant folding can eliminate
// the branch (e.g. `((arr contain_any ()) and vec = 1) or age = 1`).
Status reject_vector_nodes_in_raw_filter(const CollectionSchema &schema,
                                         const Node::Ptr &node) {
  if (!node) {
    return Status::OK();
  }
  if (node->op() == NodeOp::T_VECTOR_MATRIX_VALUE) {
    return Status::InvalidArgument(
        "Document ID scans do not support vector literals in filter");
  }
  if (node->op() == NodeOp::T_ID) {
    const std::string name = node->text();
    if (schema.get_vector_field(name) != nullptr) {
      return Status::InvalidArgument(
          "Document ID scans do not support vector field in filter: ", name);
    }
  }
  if (auto s = reject_vector_nodes_in_raw_filter(schema, node->left());
      !s.ok()) {
    return s;
  }
  if (auto s = reject_vector_nodes_in_raw_filter(schema, node->right());
      !s.ok()) {
    return s;
  }
  if (node->op() == NodeOp::T_FUNCTION_CALL) {
    auto func = std::dynamic_pointer_cast<FuncNode>(node);
    if (func) {
      for (const auto &arg : func->arguments()) {
        if (auto s = reject_vector_nodes_in_raw_filter(schema, arg); !s.ok()) {
          return s;
        }
      }
    }
  } else if (node->op() == NodeOp::T_LIST_VALUE) {
    auto list = std::dynamic_pointer_cast<InValueExprListNode>(node);
    if (list) {
      for (const auto &item : list->in_value_expr_list()) {
        if (auto s = reject_vector_nodes_in_raw_filter(schema, item); !s.ok()) {
          return s;
        }
      }
    }
  }
  return Status::OK();
}

bool has_non_scalar_target(const QueryTarget &target) {
  if (!target.field_name_.empty() || target.get_fts_clause() != nullptr ||
      target.query_params_ != nullptr) {
    return true;
  }
  if (auto vv = target.get_vector_view(); vv.has_value()) {
    if (!vv->query_vector_.empty() || !vv->sparse_indices_.empty() ||
        !vv->sparse_values_.empty()) {
      return true;
    }
  }
  return false;
}

SearchQuery from_group_by(const GroupByVectorQuery &gq) {
  SearchQuery sq;
  sq.target_ = gq.target_;
  sq.filter_ = gq.filter_;
  sq.include_vector_ = gq.include_vector_;
  sq.output_fields_ = gq.output_fields_;
  sq.topk_ = 0;
  return sq;
}

}  // namespace

void global_init() {
  static std::once_flag once;
  // run once
  std::call_once(once, []() {
    auto status = arrow::compute::Initialize();
    if (!status.ok()) {
      LOG_ERROR("arrow compute init failed: [%s]", status.ToString().c_str());
      abort();
    }
    status = row_interpreter::Initialize();
    if (!status.ok()) {
      LOG_ERROR("Row interpreter initialization failed: [%s]",
                status.ToString().c_str());
      abort();
    }
    status = OpRegister::register_ops();
    if (!status.ok()) {
      LOG_ERROR("arrow compute register op failed: [%s]",
                status.ToString().c_str());
      abort();
    }
  });
}

SQLEngine::~SQLEngine() = default;

SQLEngineImpl::SQLEngineImpl(zvec::Profiler::Ptr profiler)
    : profiler_(std::move(profiler)) {}

Result<DocPtrList> SQLEngineImpl::execute(
    CollectionSchema::Ptr collection, SearchQuery query,
    const std::vector<Segment::Ptr> &segments) try {
  if (segments.empty()) {
    // FTS capability errors must not depend on whether documents exist.
    if (const auto *fts_clause = query.target_.get_fts_clause()) {
      auto parsed = parse_fts_query(collection, query.target_.field_name_,
                                    *fts_clause, query.target_.query_params_);
      if (!parsed) return tl::make_unexpected(parsed.error());
    }
    return DocPtrList{};
  }

  auto query_info = build_query_info(collection, query, nullptr);
  if (!query_info) {
    return tl::make_unexpected(query_info.error());
  }
  if (query_info.value()->is_filter_unsatisfiable()) {
    LOG_WARN("filter is unsatisfiable: %s",
             query_info.value()->to_string().c_str());
    return {};
  }

  global_init();
  ScopedProfilerStage stage_guard(profiler_, "native_execute");
  auto docs = NativeExecutor::execute(*collection, segments,
                                      std::move(query_info.value()));
  if (!docs) {
    if (query.target_.get_fts_clause() ||
        docs.error().code() == StatusCode::RESOURCE_EXHAUSTED ||
        (docs.error().code() == StatusCode::INTERNAL_ERROR &&
         docs.error().message().empty())) {
      return tl::make_unexpected(docs.error());
    }
    return tl::make_unexpected(Status::InternalError(
        "Execute plan failed (query): ", docs.error().c_str()));
  }
  if (ailego::LoggerBroker::IsLevelEnabled(ailego::Logger::LEVEL_DEBUG)) {
    for (const auto &doc : docs.value()) {
      LOG_DEBUG("Doc: %s", doc->to_detail_string().c_str());
    }
  }
  return docs;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::INTERNAL_ERROR, std::string{}));
}

Result<GroupResults> SQLEngineImpl::execute_group_by(
    CollectionSchema::Ptr collection, const GroupByVectorQuery &group_by_query,
    const std::vector<Segment::Ptr> &segments) try {
  // Apply the same FTS validation as ordinary queries, even on empty
  // collections.
  if (const auto *fts_clause = group_by_query.target_.get_fts_clause()) {
    auto parsed =
        parse_fts_query(collection, group_by_query.target_.field_name_,
                        *fts_clause, group_by_query.target_.query_params_);
    if (!parsed) {
      return tl::make_unexpected(parsed.error());
    }
    return tl::make_unexpected(
        Status::InvalidArgument("Group-by search requires a vector target"));
  }
  if (segments.empty()) {
    auto group_field = QueryAnalyzer::validate_group_by_field(
        *collection, group_by_query.group_by_field_name_);
    if (!group_field) {
      return tl::make_unexpected(group_field.error());
    }
    return GroupResults{};
  }

  SearchQuery query = from_group_by(group_by_query);
  auto query_info = build_query_info(
      collection, query,
      std::make_shared<GroupBy>(group_by_query.group_by_field_name_,
                                group_by_query.topk_per_group_,
                                group_by_query.group_count_));
  if (!query_info) {
    return tl::make_unexpected(query_info.error());
  }
  if (query_info.value()->is_filter_unsatisfiable()) {
    LOG_WARN("filter is unsatisfiable: %s",
             query_info.value()->to_string().c_str());
    return {};
  }

  global_init();
  ScopedProfilerStage stage_guard(profiler_, "native_execute_group_by");
  auto group_results = NativeExecutor::execute_group_by(
      *collection, segments, std::move(query_info.value()));
  if (!group_results) {
    if (group_results.error().code() == StatusCode::RESOURCE_EXHAUSTED ||
        (group_results.error().code() == StatusCode::INTERNAL_ERROR &&
         group_results.error().message().empty())) {
      return tl::make_unexpected(group_results.error());
    }
    return tl::make_unexpected(Status::InternalError(
        "Execute plan failed (group_by): ", group_results.error().c_str()));
  }
  if (ailego::LoggerBroker::IsLevelEnabled(ailego::Logger::LEVEL_DEBUG)) {
    for (const auto &group_result : group_results.value()) {
      LOG_DEBUG("Group: %s", group_result.group_by_value_.c_str());
      for (const auto &doc : group_result.docs_) {
        LOG_DEBUG("\tDoc: %s", doc.to_detail_string().c_str());
      }
    }
  }
  return group_results;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::INTERNAL_ERROR, std::string{}));
}

Result<std::vector<uint64_t>> SQLEngineImpl::execute_doc_ids(
    CollectionSchema::Ptr collection, SearchQuery query,
    const std::vector<Segment::Ptr> &segments) try {
  auto query_info = build_query_info(collection, query, nullptr,
                                     /*scalar_only=*/true);
  if (!query_info) {
    return tl::make_unexpected(query_info.error());
  }
  if (query_info.value()->vector_cond_info() ||
      query_info.value()->fts_cond_info() || query_info.value()->group_by()) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Document ID scans only support scalar filters"));
  }
  if (segments.empty()) {
    return std::vector<uint64_t>{};
  }
  if (query_info.value()->is_filter_unsatisfiable()) {
    LOG_WARN("filter is unsatisfiable: %s",
             query_info.value()->to_string().c_str());
    return std::vector<uint64_t>{};
  }

  global_init();
  ScopedProfilerStage stage_guard(profiler_, "native_execute_doc_ids");
  auto ids = NativeExecutor::execute_doc_ids(*collection, segments,
                                             std::move(query_info.value()));
  if (!ids) {
    if (ids.error().code() == StatusCode::RESOURCE_EXHAUSTED ||
        (ids.error().code() == StatusCode::INTERNAL_ERROR &&
         ids.error().message().empty())) {
      return tl::make_unexpected(ids.error());
    }
    return tl::make_unexpected(Status::InternalError(
        "Execute plan failed (doc_ids): ", ids.error().c_str()));
  }
  return ids;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::INTERNAL_ERROR, std::string{}));
}

Result<FtsCondInfo::Ptr> SQLEngineImpl::parse_fts_query(
    CollectionSchema::Ptr collection, const std::string &field_name,
    const FtsClause &fts, const QueryParams::Ptr &query_params) {
  // Exactly one of query_string_ or match_string_ must be provided.
  bool has_query = !fts.query_string_.empty();
  bool has_match_string = !fts.match_string_.empty();
  if (has_query == has_match_string) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Exactly one of query_string or match_string must be provided"));
  }

  auto *fts_query_param = dynamic_cast<FtsQueryParams *>(query_params.get());
  if (query_params && !fts_query_param) {
    return tl::make_unexpected(Status::InvalidArgument(
        "FTS query only accepts FtsQueryParam, got incompatible query param "
        "type"));
  }

  // Determine default operator once, shared by both query_string and
  // match_string paths. Accept "and"/"or" case-insensitively, empty means OR;
  // any other value is a user error and must be reported, not silently
  // downgraded to OR. strcasecmp is mapped to _stricmp on MSVC by platform.h.
  fts::FtsDefaultOperator default_op = fts::FtsDefaultOperator::OR;
  if (fts_query_param) {
    const auto &op_str = fts_query_param->default_operator();
    if (op_str.empty() || strcasecmp(op_str.c_str(), "or") == 0) {
      default_op = fts::FtsDefaultOperator::OR;
    } else if (strcasecmp(op_str.c_str(), "and") == 0) {
      default_op = fts::FtsDefaultOperator::AND;
    } else {
      return tl::make_unexpected(Status::InvalidArgument(
          "FTS default_operator must be empty, 'and' or 'or' (case-insensitive)"
          ", got: ",
          op_str));
    }
  }

  // Tokenizer pipeline is required by both branches: query_string needs it to
  // tokenize phrase contents and bare terms, match_string needs it to split
  // the natural-language input. Resolve once and share.
  auto *field_schema = collection->get_field(field_name);
  if (!field_schema) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS field not found: ", field_name));
  }
  auto fts_idx_param =
      std::dynamic_pointer_cast<FtsIndexParams>(field_schema->index_params());
  if (!fts_idx_param) {
    return tl::make_unexpected(Status::InvalidArgument(
        "FTS field has no FtsIndexParams: ", field_name));
  }
  auto pipeline_result = detail::AcquireFtsPipeline(*fts_idx_param);
  if (!pipeline_result.has_value()) {
    return tl::make_unexpected(Status::InternalError(
        "Failed to create tokenizer pipeline for field: ", field_name, " ",
        pipeline_result.error().message()));
  }
  auto &pipeline = pipeline_result.value();

  fts::FtsAstNodePtr ast;
  if (has_query) {
    // Structured query expression: parse via ANTLR grammar; phrase/term
    // bodies are tokenized through the same pipeline used at index time.
    fts::FtsQueryParser fts_parser;
    ast = fts_parser.parse(fts.query_string_, pipeline, default_op);
    if (!ast) {
      LOG_ERROR("FTS query parse failed: %s", fts_parser.err_msg().c_str());
      return tl::make_unexpected(Status::InvalidArgument(
          "FTS query parse failed: ", fts_parser.err_msg()));
    }

    // Reject every phrase, including negated or empty phrases, before AST
    // rewriting can remove them. Auxiliary code positions are not supported
    // by phrase matching yet; ordinary terms and match_string remain valid.
    const auto &filters = fts_idx_param->filters();
    if (std::find(filters.begin(), filters.end(), "code") != filters.end() &&
        contains_phrase(*ast)) {
      return tl::make_unexpected(Status::InvalidArgument(
          "Phrase queries are not supported on field '", field_name,
          "' with the 'code' token filter."));
    }
  } else {
    // Natural language match_string: tokenize and combine with default_op.
    auto tokens = pipeline->process(fts.match_string_);
    if (tokens.empty()) {
      // Analyzer dropped everything → zero-doc query, not an error.
      return std::make_shared<FtsCondInfo>(field_name,
                                           std::make_unique<fts::EmptyNode>());
    }
    if (tokens.size() == 1) {
      ast = std::make_unique<fts::TermNode>(std::move(tokens[0].text));
    } else {
      if (default_op == fts::FtsDefaultOperator::AND) {
        auto and_node = std::make_unique<fts::AndNode>();
        for (auto &token : tokens) {
          and_node->children.push_back(
              std::make_unique<fts::TermNode>(std::move(token.text)));
        }
        ast = std::move(and_node);
      } else {
        auto or_node = std::make_unique<fts::OrNode>();
        for (auto &token : tokens) {
          or_node->children.push_back(
              std::make_unique<fts::TermNode>(std::move(token.text)));
        }
        ast = std::move(or_node);
      }
    }
  }

  auto budget = fts::CheckQueryBudget(*ast);
  CHECK_RETURN_STATUS_EXPECTED(budget);

  // Structural rewrite: dedup repeated terms (collapsed into a single node
  // with summed boost), flatten same-type composites for better WAND pruning,
  // propagate EmptyNode, and detect must/must_not contradictions. The pre-
  // rewrite AST is logged at DEBUG so the transform is auditable. LOG_DEBUG
  // is gated by the configured log level, so ast->text() is only built when
  // debug logging is enabled.
  LOG_DEBUG("FTS AST before rewrite: %s", ast ? ast->text().c_str() : "<null>");
  fts::simplify(ast);
  // Summing otherwise valid boosts can overflow during deduplication.
  budget = fts::CheckQueryBudget(*ast);
  CHECK_RETURN_STATUS_EXPECTED(budget);
  LOG_DEBUG("FTS AST after rewrite : %s", ast ? ast->text().c_str() : "<null>");

  return std::make_shared<FtsCondInfo>(field_name, std::move(ast));
}

Result<QueryInfo::Ptr> SQLEngineImpl::parse_sql_info(
    const CollectionSchema &schema, const SQLInfo::Ptr &sql_info) {
  ScopedProfilerStage stage_guard(profiler_, "analyze_sql_info");
  QueryAnalyzer analyzer;
  auto query_info = analyzer.analyze(schema, sql_info);
  if (!query_info) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Analyze SQL info failed: ", query_info.error().c_str()));
  }
  LOG_DEBUG("query_info: [%s]", query_info.value()->to_string().c_str());
  return query_info.value();
}

Result<QueryInfo::Ptr> SQLEngineImpl::build_query_info(
    CollectionSchema::Ptr collection, const SearchQuery &request,
    std::shared_ptr<GroupBy> group_by, bool scalar_only) {
  ScopedProfilerStage stage_guard(profiler_, "build_sql_info");
  if (scalar_only &&
      (group_by != nullptr || has_non_scalar_target(request.target_))) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Document ID scans only support scalar filters"));
  }
  Node::Ptr filter_node;
  if (!request.filter_.empty()) {
    ZVecParser::Ptr parser = ZVecParser::create();
    filter_node = parser->parse_filter(request.filter_);
    if (filter_node == nullptr) {
      LOG_ERROR("parse filter failed. reason:[%s] filter:[%s]",
                parser->err_msg().c_str(), request.filter_.c_str());
      return tl::make_unexpected(Status::InvalidArgument(
          "Invalid filter [", request.filter_, "]: ", parser->err_msg()));
    }
    if (scalar_only) {
      auto raw_check =
          reject_vector_nodes_in_raw_filter(*collection, filter_node);
      if (!raw_check.ok()) {
        return tl::make_unexpected(raw_check);
      }
    }
  }
  FtsCondInfo::Ptr fts_cond_info;
  if (const auto *fts_clause = request.target_.get_fts_clause()) {
    auto fts_result =
        parse_fts_query(collection, request.target_.field_name_, *fts_clause,
                        request.target_.query_params_);
    if (!fts_result) {
      return tl::make_unexpected(fts_result.error());
    }
    fts_cond_info = std::move(fts_result.value());
  }

  auto sql_info = sqlengine::SQLInfoHelper::BuildSQLInfoFromSearchQuery(
      request, std::move(filter_node), std::move(group_by));
  if (!sql_info) {
    return tl::make_unexpected(sql_info.error());
  }

  // Attach FTS info to SelectInfo so query_analyzer can propagate it to
  // QueryInfo.
  if (fts_cond_info) {
    auto select_info =
        std::dynamic_pointer_cast<SelectInfo>(sql_info.value()->base_info());
    if (!select_info) {
      return tl::make_unexpected(Status::InternalError(
          "BuildSQLInfoFromSearchQuery did not produce SelectInfo"));
    }
    select_info->set_fts_cond_info(std::move(fts_cond_info));
  }

  LOG_DEBUG("Sql info is %s", sql_info.value()->to_string().c_str());
  stage_guard.close();
  return parse_sql_info(*collection, std::move(sql_info.value()));
}

}  // namespace zvec::sqlengine
