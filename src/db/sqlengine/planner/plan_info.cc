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
#include <arrow/acero/map_node.h>
#include <arrow/acero/query_context.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <zvec/ailego/pattern/expected.hpp>
#include "db/sqlengine/planner/ops/in_op.h"

namespace zvec::sqlengine {
namespace {

namespace ac = arrow::acero;
namespace cp = arrow::compute;

constexpr char kCompletionFactory[] = "zvec_plan_completion";

// Arrow 21's filter node evaluates the predicate with the plan context but
// omits that context when filtering each output column. Keep both allocations
// on the query pool. MapNode preserves ordering and propagates backpressure.
class BufferedFilterNode final : public ac::MapNode {
 public:
  BufferedFilterNode(ac::ExecPlan *plan, ac::ExecNode *input,
                     cp::Expression filter)
      : MapNode(plan, {input}, input->output_schema()),
        filter_(std::move(filter)) {}

  static arrow::Result<ac::ExecNode *> Make(
      ac::ExecPlan *plan, std::vector<ac::ExecNode *> inputs,
      const ac::ExecNodeOptions &options) {
    const auto *filter = dynamic_cast<const ac::FilterNodeOptions *>(&options);
    if (inputs.size() != 1 || !filter) {
      return arrow::Status::Invalid("Invalid buffered filter inputs");
    }
    auto expr = filter->filter_expression;
    if (!expr.IsBound()) {
      ARROW_ASSIGN_OR_RAISE(expr,
                            expr.Bind(*inputs[0]->output_schema(),
                                      plan->query_context()->exec_context()));
    }
    if (!expr.type() || expr.type()->id() != arrow::Type::BOOL) {
      return arrow::Status::TypeError("Expected a boolean predicate");
    }
    return plan->EmplaceNode<BufferedFilterNode>(plan, inputs[0],
                                                 std::move(expr));
  }

  const char *kind_name() const override {
    return PlanInfo::kBufferedFilter;
  }

  arrow::Result<cp::ExecBatch> ProcessBatch(cp::ExecBatch batch) override {
    auto *ctx = plan()->query_context()->exec_context();
    ARROW_ASSIGN_OR_RAISE(auto expr,
                          cp::SimplifyWithGuarantee(filter_, batch.guarantee));
    ARROW_ASSIGN_OR_RAISE(auto mask,
                          cp::ExecuteScalarExpression(expr, batch, ctx));
    if (mask.is_scalar()) {
      const auto &value = mask.scalar_as<arrow::BooleanScalar>();
      if (value.is_valid && value.value) return batch;
      return batch.Slice(0, 0);
    }
    for (auto &column : batch.values) {
      if (column.is_scalar()) continue;
      ARROW_ASSIGN_OR_RAISE(
          column, cp::Filter(column, mask, cp::FilterOptions::Defaults(), ctx));
    }
    return cp::ExecBatch::Make(std::move(batch.values));
  }

 private:
  cp::Expression filter_;
};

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

const arrow::Status &PlanInfo::register_factories() {
  static const auto status = []() -> arrow::Status {
    ARROW_RETURN_NOT_OK(RegisterBufferedIn());
    auto *registry = ac::default_exec_factory_registry();
    ARROW_RETURN_NOT_OK(
        registry->AddFactory(kCompletionFactory, AttachCompletionCallback));
    return registry->AddFactory(kBufferedFilter, BufferedFilterNode::Make);
  }();
  return status;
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
  const auto &status = register_factories();
  if (!status.ok()) {
    return tl::make_unexpected(Status::InternalError(
        "register query nodes failed: ", status.ToString()));
  }
  const auto &root = std::get<arrow::acero::Declaration>(plan_);
  arrow::acero::Declaration declaration{
      kCompletionFactory, {root}, arrow::acero::ExecNodeOptions{}, root.label};
  auto res = arrow::acero::DeclarationToReader(std::move(declaration), true,
                                               memory_pool_);
  if (!res.ok()) {
    if (res.status().IsOutOfMemory()) {
      return tl::make_unexpected(
          Status(StatusCode::RESOURCE_EXHAUSTED, res.status().message()));
    }
    return tl::make_unexpected(Status::InternalError(
        "execute plan_info failed: ", res.status().ToString()));
  }
  return res.MoveValueUnsafe();
}

}  // namespace zvec::sqlengine
