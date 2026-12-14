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

#include "predicate.h"

namespace zvec::row_interpreter::internal {

class CompileChecks {
 public:
  explicit CompileChecks(const CompileOptions &options)
      : options_(options),
        values_(options.max_set_values),
        chunks_(options.max_set_chunks),
        bytes_(options.max_literal_bytes) {}
  arrow::Status check_tree(const arrow::compute::Expression &root);
  arrow::Status check_set_chunk(const arrow::ArrayData &chunk) const;

 private:
  arrow::Status check_node(const arrow::compute::Expression &expr);
  arrow::Status charge_set(const arrow::Datum &set);
  const CompileOptions &options_;
  size_t values_, chunks_, bytes_;
};
}  // namespace zvec::row_interpreter::internal
