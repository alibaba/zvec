// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string_view>
#include <zvec/db/schema.h>
#include "tokenizer/tokenizer_factory.h"
#include "fts_write_budget.h"

namespace zvec::fts {

struct FtsWritingAnalyzer {
  FtsWriteBudget::Lease lease;
  // Own the pipeline-manager reference for exactly the lifetime of its lease.
  std::shared_ptr<const zvec::FtsIndexParams> params;
  std::string identity;
  PreparedTokenizerPipeline pipeline;
  static Status CheckInputSize(size_t bytes, size_t limit);
  Result<std::vector<Token>> analyze(std::string_view text, size_t limit) const;
};

// A collection shares the admitted pipelines and field bindings across writer
// generations, including frozen readers, spill and concurrent DDL builders.
class FtsWritingSchema {
 public:
  using Ptr = std::shared_ptr<const FtsWritingSchema>;
  struct Field {
    std::string name;
    std::shared_ptr<const FtsWritingAnalyzer> analyzer;
  };
  static Result<Ptr> Open(const FieldSchemaPtrList &fields,
                          const std::shared_ptr<FtsWriteBudget> &budget);
  const std::vector<Field> &fields() const {
    return fields_;
  }
  size_t identity_bytes() const {
    return identity_bytes_;
  }

 private:
  FtsWriteBudget::Lease lease_;
  std::vector<Field> fields_;
  size_t identity_bytes_{0};
};

}  // namespace zvec::fts
