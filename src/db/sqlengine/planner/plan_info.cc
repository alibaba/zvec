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

#include "plan_info.h"
#include <arrow/api.h>
#include <zvec/ailego/pattern/expected.hpp>

namespace zvec::sqlengine {
namespace {

constexpr char kCompletionFactory[] = "zvec_plan_completion";

arrow::Result<arrow::acero::ExecNode *> AttachCompletionCallback(
    arrow::acero::ExecPlan *plan, std::vector<arrow::acero::ExecNode *> inputs,
    const arrow::acero::ExecNodeOptions &) {
  if (inputs.size() != 1) {
    return arrow::Status::Invalid("Expected one plan root");
  }
  // Arrow 21 retains the future during notification only if it has callbacks.
  // A reader can release the plan as soon as is_finished() becomes true,
  // before notify_all() and unlock finish. Register before StartProducing()
  // without capturing the plan or adding a node to the execution graph.
  plan->finished().AddCallback([](const arrow::Status &) {});
  return inputs.front();
}

}  // namespace

const arrow::Status &PlanInfo::register_completion_factory() {
  static const auto status =
      arrow::acero::default_exec_factory_registry()->AddFactory(
          kCompletionFactory, AttachCompletionCallback);
  return status;
}

Status PlanInfo::project(const std::vector<std::string> &columns) {
  if (schema_->field_names() == columns) return Status::OK();
  auto *declaration = std::get_if<arrow::acero::Declaration>(&plan_);
  if (!declaration) {
    return Status::InternalError(
        "Cannot append projection on direct reader plan");
  }
  std::vector<arrow::compute::Expression> expressions;
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &name : columns) {
    auto field = schema_->GetFieldByName(name);
    if (!field) {
      return Status::InternalError("Segment output is missing field: ", name);
    }
    expressions.push_back(arrow::compute::field_ref(name));
    fields.push_back(std::move(field));
  }
  *declaration = arrow::acero::Declaration{
      "project",
      {std::move(*declaration)},
      arrow::acero::ProjectNodeOptions{std::move(expressions), columns}};
  schema_ = arrow::schema(std::move(fields));
  return Status::OK();
}

Result<PlanInfo::Reader> PlanInfo::execute_to_reader() {
  if (auto *reader = std::get_if<Reader>(&plan_)) {
    if (!*reader) {
      return tl::make_unexpected(
          Status::InternalError("Direct reader already consumed"));
    }
    return std::move(*reader);
  }
  // SQL initialization registers this before dispatch. Standalone PlanInfo
  // callers also share the same one-time registration.
  const auto &status = register_completion_factory();
  if (!status.ok()) {
    return tl::make_unexpected(Status::InternalError(
        "register plan completion failed: ", status.ToString()));
  }
  const auto &root = std::get<arrow::acero::Declaration>(plan_);
  arrow::acero::Declaration declaration{
      kCompletionFactory, {root}, arrow::acero::ExecNodeOptions{}, root.label};
  auto res = arrow::acero::DeclarationToReader(std::move(declaration));
  if (!res.ok()) {
    return tl::make_unexpected(Status::InternalError(
        "execute plan_info failed: ", res.status().ToString()));
  }
  return res.MoveValueUnsafe();
}

}  // namespace zvec::sqlengine
