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
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <new>
#include <optional>
#include <variant>
#include <arrow/acero/query_context.h>
#include <arrow/api.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/thread_pool.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include "db/common/error_code.h"

namespace zvec::sqlengine {
namespace {

constexpr char kSafeSourceFactory[] = "zvec_safe_source";

struct GeneratorFallbacks {
  using Batch = std::optional<arrow::compute::ExecBatch>;

  arrow::Future<Batch> oom;
  arrow::Future<Batch> execution_error;

  static GeneratorFallbacks Make() {
    return {arrow::Future<Batch>::MakeFinished(
                arrow::Status::OutOfMemory("Plan source allocation failed")),
            arrow::Future<Batch>::MakeFinished(
                arrow::Status::ExecutionError("Plan source execution failed"))};
  }
};

arrow::Future<std::optional<arrow::compute::ExecBatch>> InvokeGeneratorNoThrow(
    const arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>>
        &generator,
    const GeneratorFallbacks &fallbacks) noexcept {
  using Batch = std::optional<arrow::compute::ExecBatch>;
  try {
    return generator();
  } catch (const std::bad_alloc &) {
    return fallbacks.oom;
  } catch (const std::exception &error) {
    try {
      return arrow::Future<Batch>::MakeFinished(
          arrow::Status::ExecutionError(error.what()));
    } catch (...) {
      return fallbacks.oom;
    }
  } catch (...) {
    return fallbacks.execution_error;
  }
}

class SafeSourceOptions : public arrow::acero::ExecNodeOptions {
 public:
  using Batch = std::optional<arrow::compute::ExecBatch>;

  SafeSourceOptions(std::shared_ptr<arrow::Schema> output_schema,
                    arrow::AsyncGenerator<Batch> generator,
                    arrow::compute::Ordering ordering,
                    bool yield_for_backpressure)
      : output_schema(std::move(output_schema)),
        generator(std::move(generator)),
        ordering(std::move(ordering)),
        yield_for_backpressure(yield_for_backpressure) {}

  std::shared_ptr<arrow::Schema> output_schema;
  arrow::AsyncGenerator<Batch> generator;
  arrow::compute::Ordering ordering;
  bool yield_for_backpressure{false};
};

// Exception-safe replacement for Acero's SourceNode:
// 1. Evaluates the first generator batch before registering an external task
//    with AsyncTaskScheduler so an OOM during recall fails immediately without
//    entering Loop()/FutureImpl::Make() or leaking an external task.
// 2. Guards the registered external scan task with RAII so any exception
//    (such as a second std::bad_alloc in FutureImpl::Make()) completes the
//    external task and returns a preallocated Status rather than deadlocking
//    ~ExecPlanImpl().
// 3. Preserves value-captured mutable generator state by invoking a single
//    shared generator instance across executor dispatches.
class SafeSourceNode : public arrow::acero::ExecNode {
 public:
  using Batch = std::optional<arrow::compute::ExecBatch>;

  SafeSourceNode(arrow::acero::ExecPlan *plan,
                 std::shared_ptr<arrow::Schema> output_schema,
                 arrow::AsyncGenerator<Batch> generator,
                 arrow::compute::Ordering ordering, bool yield_for_backpressure)
      : ExecNode(plan, {}, {}, std::move(output_schema)),
        inner_(std::make_shared<arrow::AsyncGenerator<Batch>>(
            std::move(generator))),
        fallbacks_(GeneratorFallbacks::Make()),
        oom_status_(
            arrow::Status::OutOfMemory("Plan source allocation failed")),
        guard_oom_status_(
            arrow::Status::OutOfMemory("Plan source allocation failed")),
        exec_error_status_(
            arrow::Status::ExecutionError("Plan source execution failed")),
        ordering_(std::move(ordering)),
        yield_for_backpressure_(yield_for_backpressure) {}

  static arrow::Result<arrow::acero::ExecNode *> Make(
      arrow::acero::ExecPlan *plan,
      std::vector<arrow::acero::ExecNode *> inputs,
      const arrow::acero::ExecNodeOptions &options) {
    if (!inputs.empty()) {
      return arrow::Status::Invalid("SafeSourceNode takes no inputs");
    }
    const auto *opts = dynamic_cast<const SafeSourceOptions *>(&options);
    if (!opts) {
      return arrow::Status::Invalid("Invalid SafeSourceOptions");
    }
    return plan->EmplaceNode<SafeSourceNode>(plan, opts->output_schema,
                                             opts->generator, opts->ordering,
                                             opts->yield_for_backpressure);
  }

  const char *kind_name() const override {
    return "SafeSourceNode";
  }

  const arrow::compute::Ordering &ordering() const override {
    return ordering_;
  }

  arrow::Status InputReceived(ExecNode *, arrow::compute::ExecBatch) override {
    return arrow::Status::Invalid("SafeSourceNode has no inputs");
  }

  arrow::Status InputFinished(ExecNode *, int) override {
    return arrow::Status::Invalid("SafeSourceNode has no inputs");
  }

  arrow::Status StartProducing() override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (stop_requested_) {
        return arrow::Status::OK();
      }
      started_ = true;
    }

    // Run the first batch inline on the calling worker thread before
    // registering any external task with AsyncTaskScheduler.
    arrow::Future<Batch> first_fut =
        InvokeGeneratorNoThrow(*inner_, fallbacks_);
    if (first_fut.is_finished()) {
      if (!first_fut.status().ok()) {
        if (first_fut.status().IsOutOfMemory()) {
          return std::move(oom_status_);
        }
        return first_fut.status();
      }
      if (!first_fut.result()->has_value()) {
        return output_->InputFinished(this, 0);
      }
    }

    struct ExternalTaskGuard {
      arrow::Future<> task;
      arrow::Status fallback_error;
      bool armed{false};

      ~ExternalTaskGuard() {
        if (armed && task.is_valid() && !task.is_finished()) {
          try {
            task.MarkFinished(std::move(fallback_error));
          } catch (...) {
          }
        }
      }
    };

    ExternalTaskGuard guard{{}, std::move(guard_oom_status_), false};
    try {
      ARROW_ASSIGN_OR_RAISE(
          guard.task,
          plan_->query_context()->BeginExternalTask("SourceNode::DatasetScan"));
      if (!guard.task.is_valid()) {
        return arrow::Status::OK();
      }
      guard.armed = true;

      arrow::CallbackOptions cb_options;
      cb_options.executor = plan_->query_context()->executor();
      cb_options.should_schedule = arrow::ShouldSchedule::IfDifferentExecutor;

      auto pending_first =
          std::make_shared<std::optional<arrow::Future<Batch>>>(
              std::move(first_fut));
      auto fut = arrow::Loop([this, cb_options, pending_first]() {
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (stop_requested_) {
            return arrow::Future<arrow::ControlFlow<int>>::MakeFinished(
                arrow::Break(batch_count_));
          }
        }
        arrow::Future<Batch> next_fut;
        if (pending_first->has_value()) {
          next_fut = std::move(**pending_first);
          pending_first->reset();
        } else {
          next_fut = next_batch(cb_options.executor);
        }
        return next_fut.Then(
            [this](const Batch &morsel_or_end)
                -> arrow::Future<arrow::ControlFlow<int>> {
              std::unique_lock<std::mutex> lock(mutex_);
              if (!morsel_or_end.has_value() || stop_requested_) {
                return arrow::Break(batch_count_);
              }
              lock.unlock();
              slice_and_deliver_morsel(*morsel_or_end);
              lock.lock();
              if (!backpressure_future_.is_finished()) {
                return backpressure_future_.Then(
                    []() -> arrow::ControlFlow<int> {
                      return arrow::Continue();
                    });
              }
              return arrow::Future<arrow::ControlFlow<int>>::MakeFinished(
                  arrow::Continue());
            },
            [](const arrow::Status &err)
                -> arrow::Future<arrow::ControlFlow<int>> { return err; },
            cb_options);
      });

      arrow::Future<> scan_task = guard.task;
      fut.AddCallback(
          [this, scan_task](arrow::Result<int> maybe_total_batches) mutable {
            if (maybe_total_batches.ok()) {
              plan_->query_context()->ScheduleTask(
                  [this, total_batches = *maybe_total_batches] {
                    return output_->InputFinished(this, total_batches);
                  },
                  "SourceNode::InputFinished");
            }
            scan_task.MarkFinished(maybe_total_batches.status());
          },
          cb_options);
      guard.armed = false;
      return arrow::Status::OK();
    } catch (const std::bad_alloc &) {
      return std::move(oom_status_);
    } catch (const std::exception &error) {
      try {
        return arrow::Status::ExecutionError(error.what());
      } catch (...) {
        return std::move(oom_status_);
      }
    } catch (...) {
      return std::move(exec_error_status_);
    }
  }

  void PauseProducing(ExecNode *, int32_t counter) override {
    std::lock_guard<std::mutex> lg(mutex_);
    if (counter <= backpressure_counter_) {
      return;
    }
    backpressure_counter_ = counter;
    if (!backpressure_future_.is_finished()) {
      return;
    }
    backpressure_future_ = arrow::Future<>::Make();
  }

  void ResumeProducing(ExecNode *, int32_t counter) override {
    arrow::Future<> to_finish;
    {
      std::lock_guard<std::mutex> lg(mutex_);
      if (counter <= backpressure_counter_) {
        return;
      }
      backpressure_counter_ = counter;
      if (backpressure_future_.is_finished()) {
        return;
      }
      to_finish = backpressure_future_;
      backpressure_future_ = arrow::Future<>::MakeFinished();
    }
    to_finish.MarkFinished();
  }

  arrow::Status StopProducing() override {
    arrow::Future<> to_finish;
    {
      std::lock_guard<std::mutex> lg(mutex_);
      if (!backpressure_future_.is_finished()) {
        to_finish = backpressure_future_;
        backpressure_future_ = arrow::Future<>::MakeFinished();
      }
    }
    if (to_finish.is_valid()) {
      to_finish.MarkFinished();
    }
    return ExecNode::StopProducing();
  }

  arrow::Status StopProducingImpl() override {
    std::unique_lock<std::mutex> lock(mutex_);
    stop_requested_ = true;
    return arrow::Status::OK();
  }

 private:
  arrow::Future<Batch> next_batch(
      ::arrow::internal::Executor *executor) const noexcept {
    if (!yield_for_backpressure_) {
      return InvokeGeneratorNoThrow(*inner_, fallbacks_);
    }
    try {
      auto scheduled =
          executor->Submit([inner = inner_, fallbacks = fallbacks_]() {
            return InvokeGeneratorNoThrow(*inner, fallbacks);
          });
      if (!scheduled.ok()) {
        try {
          return arrow::Future<Batch>::MakeFinished(scheduled.status());
        } catch (...) {
          return fallbacks_.oom;
        }
      }
      return std::move(*scheduled);
    } catch (const std::bad_alloc &) {
      return fallbacks_.oom;
    } catch (...) {
      return fallbacks_.execution_error;
    }
  }

  void slice_and_deliver_morsel(const arrow::compute::ExecBatch &morsel) {
    bool use_legacy_batching =
        plan_->query_context()->options().use_legacy_batching;
    int64_t morsel_length = static_cast<int64_t>(morsel.length);
    int initial_batch_index = batch_count_;
    if (use_legacy_batching || morsel_length == 0) {
      batch_count_++;
    } else {
      int num_batches = static_cast<int>(arrow::bit_util::CeilDiv(
          morsel_length,
          static_cast<int64_t>(arrow::acero::ExecPlan::kMaxBatchSize)));
      batch_count_ += num_batches;
    }
    plan_->query_context()->ScheduleTask(
        [this, morsel_length, use_legacy_batching, initial_batch_index, morsel,
         has_ordering = !ordering_.is_unordered()]() {
          int64_t offset = 0;
          int batch_index = initial_batch_index;
          do {
            int64_t batch_size = std::min<int64_t>(
                morsel_length - offset,
                static_cast<int64_t>(arrow::acero::ExecPlan::kMaxBatchSize));
            if (use_legacy_batching) {
              batch_size = morsel_length;
            }
            arrow::compute::ExecBatch batch = morsel.Slice(offset, batch_size);
            if (has_ordering) {
              batch.index = batch_index;
            }
            offset += batch_size;
            batch_index++;
            ARROW_RETURN_NOT_OK(output_->InputReceived(this, std::move(batch)));
          } while (offset < morsel.length);
          return arrow::Status::OK();
        },
        "SourceNode::ProcessMorsel");
  }

  std::mutex mutex_;
  std::atomic<int32_t> backpressure_counter_{0};
  arrow::Future<> backpressure_future_ = arrow::Future<>::MakeFinished();
  bool stop_requested_{false};
  bool started_{false};
  int batch_count_{0};
  std::shared_ptr<arrow::AsyncGenerator<Batch>> inner_;
  GeneratorFallbacks fallbacks_;
  arrow::Status oom_status_;
  arrow::Status guard_oom_status_;
  arrow::Status exec_error_status_;
  const arrow::compute::Ordering ordering_;
  const bool yield_for_backpressure_;
};

const arrow::Status &RegisterSafeSourceFactory() {
  static const auto registration =
      arrow::acero::default_exec_factory_registry()->AddFactory(
          kSafeSourceFactory, SafeSourceNode::Make);
  return registration;
}

arrow::acero::Declaration WrapSourceGenerators(arrow::acero::Declaration decl,
                                               bool yield_for_backpressure) {
  if (decl.factory_name == "source" && decl.options) {
    if (const auto *src = dynamic_cast<const arrow::acero::SourceNodeOptions *>(
            decl.options.get())) {
      decl.factory_name = kSafeSourceFactory;
      decl.options = std::make_shared<SafeSourceOptions>(
          src->output_schema, src->generator, src->ordering,
          yield_for_backpressure);
    }
  }
  for (auto &input : decl.inputs) {
    if (auto *child = std::get_if<arrow::acero::Declaration>(&input)) {
      *child = WrapSourceGenerators(std::move(*child), yield_for_backpressure);
    }
  }
  return decl;
}

struct BatchConverter {
  ~BatchConverter() {
    if (!exec_plan) return;
    if (exec_plan->finished().is_finished()) return;
    exec_plan->StopProducing();
    arrow::Status abandoned_status = exec_plan->finished().status();
    if (!abandoned_status.ok()) {
      abandoned_status.Warn();
    }
  }

  arrow::Future<std::shared_ptr<arrow::RecordBatch>> operator()() {
    return exec_batch_gen().Then(
        [this](const std::optional<arrow::compute::ExecBatch> &batch)
            -> arrow::Future<std::shared_ptr<arrow::RecordBatch>> {
          if (batch) {
            return batch->ToRecordBatch(schema);
          }
          return exec_plan->finished().Then(
              []() -> std::shared_ptr<arrow::RecordBatch> { return nullptr; });
        },
        [this](const arrow::Status &err) {
          return exec_plan->finished().Then(
              [err]() -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
                return err;
              });
        });
  }

  arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>>
      exec_batch_gen;
  std::shared_ptr<arrow::Schema> schema;
  std::shared_ptr<arrow::acero::ExecPlan> exec_plan;
};

arrow::Result<arrow::AsyncGenerator<std::shared_ptr<arrow::RecordBatch>>>
MakeRecordBatchGenerator(arrow::acero::Declaration declaration,
                         const PlanInfo::ReaderOptions &reader_options,
                         ::arrow::internal::Executor *cpu_executor,
                         std::shared_ptr<arrow::Schema> *out_schema,
                         std::shared_ptr<arrow::acero::ExecPlan> *out_plan) {
  auto converter = std::make_shared<BatchConverter>();
  arrow::acero::QueryOptions query_options;
  query_options.use_threads = reader_options.use_threads;
  arrow::compute::ExecContext exec_ctx(query_options.memory_pool, cpu_executor,
                                       query_options.function_registry);
  ARROW_RETURN_NOT_OK(RegisterSafeSourceFactory());
  ARROW_ASSIGN_OR_RAISE(auto plan,
                        arrow::acero::ExecPlan::Make(query_options, exec_ctx));
  declaration = WrapSourceGenerators(
      std::move(declaration),
      reader_options.backpressure.should_apply_backpressure());
  arrow::acero::SinkNodeOptions sink_options(&converter->exec_batch_gen,
                                             &converter->schema,
                                             reader_options.backpressure);
  arrow::acero::Declaration with_sink = arrow::acero::Declaration::Sequence(
      {std::move(declaration), {"sink", std::move(sink_options)}});
  ARROW_RETURN_NOT_OK(with_sink.AddToPlan(plan.get()));
  ARROW_RETURN_NOT_OK(plan->Validate());
  // Arrow 21's ConcreteFutureImpl::DoMarkFinishedOrFailed skips retaining self
  // via shared_from_this() when no callbacks are registered, while
  // ~ExecPlanImpl() checks lock-free is_finished() and can destroy finished_
  // before notify_all()/unlock() finish. Registering a no-op callback before
  // StartProducing keeps the completion state alive through notification
  // without capturing the plan or its future.
  plan->finished().AddCallback([](const arrow::Status &) {});
  auto start_oom_plan =
      arrow::Status::OutOfMemory("Plan start allocation failed");
  auto start_oom_ret =
      arrow::Status::OutOfMemory("Plan start allocation failed");
  auto start_err_ret = arrow::Status::ExecutionError("Plan start failed");
  try {
    plan->StartProducing();
  } catch (const std::bad_alloc &) {
    if (!plan->finished().is_finished()) {
      plan->finished().MarkFinished(std::move(start_oom_plan));
    }
    return std::move(start_oom_ret);
  } catch (const std::exception &error) {
    if (!plan->finished().is_finished()) {
      plan->finished().MarkFinished(std::move(start_oom_plan));
    }
    try {
      return arrow::Status::ExecutionError(error.what());
    } catch (...) {
      return std::move(start_oom_ret);
    }
  } catch (...) {
    if (!plan->finished().is_finished()) {
      plan->finished().MarkFinished(std::move(start_oom_plan));
    }
    return std::move(start_err_ret);
  }
  converter->exec_plan = plan;
  *out_plan = std::move(plan);
  *out_schema = converter->schema;
  return [conv = std::move(converter)] { return (*conv)(); };
}

}  // namespace

Status PlanInfo::project(const std::vector<std::string> &columns) {
  if (schema_->field_names() == columns) return Status::OK();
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
  plan_ = arrow::acero::Declaration{
      "project",
      {std::move(plan_)},
      arrow::acero::ProjectNodeOptions{std::move(expressions), columns}};
  schema_ = arrow::schema(std::move(fields));
  return Status::OK();
}

Result<std::unique_ptr<arrow::RecordBatchReader>>
PlanInfo::execute_to_reader() {
  return execute_to_reader(ReaderOptions{});
}

Result<std::unique_ptr<arrow::RecordBatchReader>> PlanInfo::execute_to_reader(
    ReaderOptions options) {
  std::shared_ptr<arrow::Schema> schema;
  std::shared_ptr<arrow::acero::ExecPlan> plan;
  auto declaration = plan_;
  auto batch_iterator =
      std::make_unique<arrow::Iterator<std::shared_ptr<arrow::RecordBatch>>>(
          ::arrow::internal::IterateSynchronously<
              std::shared_ptr<arrow::RecordBatch>>(
              [&](::arrow::internal::Executor *executor)
                  -> arrow::Result<arrow::AsyncGenerator<
                      std::shared_ptr<arrow::RecordBatch>>> {
                return MakeRecordBatchGenerator(std::move(declaration), options,
                                                executor, &schema, &plan);
              },
              options.use_threads));

  struct PlanReader : arrow::RecordBatchReader {
    PlanReader(
        std::shared_ptr<arrow::acero::ExecPlan> plan,
        std::shared_ptr<arrow::Schema> schema,
        std::unique_ptr<arrow::Iterator<std::shared_ptr<arrow::RecordBatch>>>
            iterator,
        bool serial_mode)
        : plan_(std::move(plan)),
          schema_(std::move(schema)),
          iterator_(std::move(iterator)),
          serial_mode_(serial_mode) {}

    ~PlanReader() override {
      // A SerialExecutor iterator drains remaining work on destruction; stop
      // the plan first so early abandonment does not materialize unread rows.
      if (serial_mode_ && iterator_) {
        (void)Close();
      }
    }

    std::shared_ptr<arrow::Schema> schema() const override {
      return schema_;
    }

    arrow::Status ReadNext(
        std::shared_ptr<arrow::RecordBatch> *record_batch) override {
      if (!iterator_) {
        return arrow::Status::Invalid(
            "call to ReadNext on already closed "
            "reader");
      }
      return iterator_->Next().Value(record_batch);
    }

    arrow::Status Close() override {
      if (!iterator_) {
        return arrow::Status::OK();
      }
      if (plan_) {
        plan_->StopProducing();
      }
      std::shared_ptr<arrow::RecordBatch> batch;
      do {
        arrow::Status st = ReadNext(&batch);
        if (!st.ok()) {
          if (st.IsCancelled()) break;
          iterator_.reset();
          return st;
        }
      } while (batch != nullptr);
      iterator_.reset();
      return arrow::Status::OK();
    }

    std::shared_ptr<arrow::acero::ExecPlan> plan_;
    std::shared_ptr<arrow::Schema> schema_;
    std::unique_ptr<arrow::Iterator<std::shared_ptr<arrow::RecordBatch>>>
        iterator_;
    bool serial_mode_{false};
  };

  return std::make_unique<PlanReader>(std::move(plan), std::move(schema),
                                      std::move(batch_iterator),
                                      !options.use_threads);
}

}  // namespace zvec::sqlengine
