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

#include "db/sqlengine/planner/op_register.h"
#include <arrow/status.h>
#include "db/sqlengine/planner/ops/check_not_filtered_op.h"
#include "db/sqlengine/planner/ops/contain_op.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"
#include "db/sqlengine/planner/plan_info.h"

namespace zvec::sqlengine {

arrow::Status OpRegister::register_ops() {
  // Acero's registry is unsynchronized. Register before query workers can
  // look up factories, including DocFilter's DeclarationToTable path.
  ARROW_RETURN_NOT_OK(PlanInfo::register_completion_factory());
  ARROW_RETURN_NOT_OK(CheckNotFilteredOp::register_op());
  ARROW_RETURN_NOT_OK(FetchVectorOp::register_op());
  ARROW_RETURN_NOT_OK(ContainOp::register_op());
  return arrow::Status::OK();
}

}  // namespace zvec::sqlengine
