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

#pragma once

#include <arrow/compute/expression.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/sqlengine/analyzer/query_node.h"

namespace zvec {
class Segment;
}

namespace zvec::sqlengine {

class FilterExprBuilder {
 public:
  // Builds an unbound arrow::compute::Expression from a forward QueryNode tree.
  static Result<arrow::compute::Expression> Build(
      const CollectionSchema &schema, const QueryNode *node,
      const Segment &segment);

  // Evaluates a zero-column (constant) boolean Arrow compute::Expression.
  static Result<bool> EvalConstantBool(const arrow::compute::Expression &expr,
                                       arrow::compute::ExecContext *ctx);

 private:
  static Result<arrow::compute::Expression> CreateFilterNode(
      const CollectionSchema &schema, const QueryNode *node,
      const Segment &segment);
};

}  // namespace zvec::sqlengine
