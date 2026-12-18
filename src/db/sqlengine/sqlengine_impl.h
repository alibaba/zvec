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

#pragma once

#include <memory>
#include <string>
#include <vector>
#include <zvec/db/query.h>
#include <zvec/db/schema.h>
#include "analyzer/query_info.h"
#include "common/group_by.h"
#include "db/index/column/fts_column/fts_query_ast.h"
#include "db/index/column/fts_column/parser/fts_query_parser.h"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/parser/sql_info.h"
#include "db/sqlengine/sqlengine.h"

namespace zvec::sqlengine {

class SQLEngineImpl : public SQLEngine {
 public:
  explicit SQLEngineImpl(zvec::Profiler::Ptr profiler);

  //! Build analyzed query info from a structured search query.
  Result<QueryInfo::Ptr> build_query_info(CollectionSchema::Ptr collection,
                                          const SearchQuery &request,
                                          std::shared_ptr<GroupBy> group_by,
                                          bool scalar_only = false);

  Result<DocPtrList> execute(
      CollectionSchema::Ptr collection, SearchQuery query,
      const std::vector<Segment::Ptr> &segments) override;

  Result<GroupResults> execute_group_by(
      CollectionSchema::Ptr collection,
      const GroupByVectorQuery &group_by_query,
      const std::vector<Segment::Ptr> &segments) override;

  Result<std::vector<uint64_t>> execute_doc_ids(
      CollectionSchema::Ptr collection, SearchQuery query,
      const std::vector<Segment::Ptr> &segments) override;

  const std::string &execution_time_info() {
    return execution_time_info_;
  }

 private:
  Result<QueryInfo::Ptr> parse_sql_info(const CollectionSchema &schema,
                                        const SQLInfo::Ptr &sql_info);

  //! Parse FTS query into a FtsCondInfo (AST + field name).
  Result<FtsCondInfo::Ptr> parse_fts_query(
      CollectionSchema::Ptr collection, const std::string &field_name,
      const FtsClause &fts, const QueryParams::Ptr &query_params);

 private:
  zvec::Profiler::Ptr profiler_;
  std::string execution_time_info_{};
};

}  // namespace zvec::sqlengine
