// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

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
