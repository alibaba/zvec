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

#include <memory>
#include <variant>
#include <vector>
#include <arrow/acero/api.h>
#include <arrow/acero/exec_plan.h>
#include <arrow/record_batch.h>
#include <zvec/db/status.h>

namespace zvec::sqlengine {

class PlanInfo {
 public:
  using Ptr = std::shared_ptr<PlanInfo>;
  using Reader = std::unique_ptr<arrow::RecordBatchReader>;

  static constexpr const char *kBufferedFilter = "zvec_buffered_filter";
  static const arrow::Status &register_factories();

  PlanInfo(arrow::acero::Declaration plan,
           std::shared_ptr<arrow::Schema> schema,
           arrow::MemoryPool *memory_pool = arrow::default_memory_pool())
      : plan_(std::move(plan)),
        schema_(std::move(schema)),
        memory_pool_(memory_pool) {}

  // A terminal merge already produces batches. Transfer its reader once.
  explicit PlanInfo(Reader reader)
      : plan_(std::move(reader)), schema_(std::get<Reader>(plan_)->schema()) {}

  Result<Reader> execute_to_reader();

  std::shared_ptr<arrow::Schema> schema() const {
    return schema_;
  }

  arrow::acero::Declaration take_plan() {
    return std::get<arrow::acero::Declaration>(std::move(plan_));
  }

 private:
  std::variant<arrow::acero::Declaration, Reader> plan_;
  std::shared_ptr<arrow::Schema> schema_;
  arrow::MemoryPool *memory_pool_{nullptr};
};

}  // namespace zvec::sqlengine
