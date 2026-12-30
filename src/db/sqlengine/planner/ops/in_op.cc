// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "in_op.h"
#include <algorithm>
#include <memory>
#include <string_view>
#include <vector>
#include <arrow/compute/api.h>
#include <arrow/stl_allocator.h>
#include <arrow/util/bitmap_ops.h>
#include <arrow/util/bitmap_writer.h>
#include <arrow/util/hashing.h>
#include <arrow/visit_data_inline.h>
#include "db/sqlengine/row_interpreter/value_index.h"

namespace zvec::sqlengine {
namespace {

namespace cp = arrow::compute;
namespace ri = row_interpreter::internal;

struct StringHash {
  uint64_t operator()(std::string_view value) const {
    return arrow::internal::ComputeStringHash(value.data(), value.size());
  }
};

// Arrow 21's is_in ignores allocation failure when constructing the hash
// table. Bind a read-only index whose allocations can fail under pressure.
template <typename Type>
struct InState final : cp::KernelState {
  using Value = typename arrow::internal::ArraySpanInlineVisitor<Type>::c_type;
  using Key = std::conditional_t<std::is_same_v<Value, std::string_view>,
                                 std::string_view, uint64_t>;

  static Key key(Value value) {
    if constexpr (std::is_same_v<Key, uint64_t>) {
      return ri::Bits(value);
    } else {
      return value;
    }
  }

  // Bind can hold the reader and the literal array. Use the same pool as
  // Compute, which can reclaim cache entries without waiting on the reader.
  InState(const arrow::Datum &set, arrow::MemoryPool *pool)
      : values(set.array()),
        index(values->length, arrow::stl::allocator<uint64_t>(pool)),
        overflow(arrow::stl::allocator<Key>(pool)) {
    arrow::VisitArraySpanInline<Type>(
        *values,
        [&](Value value) {
          auto k = key(value);
          if (!index.try_insert(k)) overflow.push_back(k);
        },
        [&] { has_null = true; });
    // Preserve the interpreter's probe bound even for colliding lists.
    // The buffered path cannot fall back to Arrow's unchecked hash table.
    std::sort(overflow.begin(), overflow.end());
    index.finish();
  }

  static arrow::Result<std::unique_ptr<cp::KernelState>> Init(
      cp::KernelContext *ctx, const cp::KernelInitArgs &args) try {
    const auto *options =
        dynamic_cast<const cp::SetLookupOptions *>(args.options);
    if (!options || !options->value_set.is_array() ||
        options->GetNullMatchingBehavior() !=
            cp::SetLookupOptions::INCONCLUSIVE ||
        !options->value_set.type()->Equals(*args.inputs[0].type)) {
      return arrow::Status::Invalid("Invalid buffered IN value set");
    }
    return std::make_unique<InState>(options->value_set, ctx->memory_pool());
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("IN lookup exceeds query budget");
  } catch (const std::length_error &e) {
    return arrow::Status::CapacityError(e.what());
  }

  static arrow::Status Execute(cp::KernelContext *ctx,
                               const cp::ExecSpan &batch, cp::ExecResult *out) {
    const auto &state = *static_cast<const InState *>(ctx->state());
    const auto &input = batch[0].array;
    auto *result = out->array_span_mutable();
    if (result->length == 0) return arrow::Status::OK();
    arrow::internal::FirstTimeBitmapWriter matches(
        result->buffers[1].data, result->offset, result->length);
    arrow::VisitArraySpanInline<Type>(
        input,
        [&](Value value) {
          const auto k = key(value);
          if (state.index.contains(k) ||
              (!state.overflow.empty() &&
               std::binary_search(state.overflow.begin(), state.overflow.end(),
                                  k))) {
            matches.Set();
          }
          matches.Next();
        },
        [&] { matches.Next(); });
    matches.Finish();
    // INCONCLUSIVE preserves input nulls. If the list itself contains NULL,
    // only a match is conclusive. Copy validity once per batch in either case.
    auto *valid = result->buffers[0].data;
    if (state.has_null) {
      arrow::internal::CopyBitmap(result->buffers[1].data, result->offset,
                                  result->length, valid, result->offset);
    } else if (input.MayHaveNulls()) {
      arrow::internal::CopyBitmap(input.buffers[0].data, input.offset,
                                  input.length, valid, result->offset);
    } else {
      arrow::bit_util::SetBitsTo(valid, result->offset, result->length, true);
    }
    return arrow::Status::OK();
  }

  // String views borrow the already budgeted list for the kernel's lifetime.
  std::shared_ptr<arrow::ArrayData> values;
  ri::BasicKeyIndex<Key, arrow::stl::allocator, StringHash> index;
  std::vector<Key, arrow::stl::allocator<Key>> overflow;
  bool has_null = false;
};

template <typename Type>
arrow::Status AddKernel(cp::ScalarFunction *func) {
  cp::ScalarKernel kernel({arrow::TypeTraits<Type>::type_singleton()},
                          arrow::boolean(), InState<Type>::Execute,
                          InState<Type>::Init);
  kernel.null_handling = cp::NullHandling::COMPUTED_PREALLOCATE;
  return func->AddKernel(std::move(kernel));
}

}  // namespace

arrow::Status RegisterBufferedIn() {
  static const cp::FunctionDoc doc{"Test SQL IN membership",
                                   "Return null for inconclusive membership",
                                   {"values"},
                                   "SetLookupOptions"};
  auto func = std::make_shared<cp::ScalarFunction>(kBufferedIn,
                                                   cp::Arity::Unary(), doc);
  ARROW_RETURN_NOT_OK(AddKernel<arrow::Int32Type>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::UInt32Type>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::Int64Type>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::UInt64Type>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::FloatType>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::DoubleType>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::BooleanType>(func.get()));
  ARROW_RETURN_NOT_OK(AddKernel<arrow::StringType>(func.get()));
  return cp::GetFunctionRegistry()->AddFunction(std::move(func));
}

}  // namespace zvec::sqlengine
