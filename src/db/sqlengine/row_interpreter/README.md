# Arrow row expression interpreter

The zvec SQL engine uses this interpreter to evaluate a bound Arrow expression
at a particular row of an Arrow table. It currently supports **boolean
predicates**. It prepares an immutable tree of typed operations once, then
reads the Arrow column buffers directly for each candidate row. This saves
the cost of constructing Arrow scalars and an `ExecBatch` and calling
`ExecuteScalarExpression` for each candidate.

## When a query uses the interpreter

The query planner first chooses how to apply a filter. For per-candidate
forward filtering in vector or full-text search, `DocFilter` binds the
predicate to the projected Arrow schema and checks that it returns a boolean.
It then selects an evaluator for that segment.

| Condition | How `DocFilter` evaluates a candidate |
| --- | --- |
| A sealed IPC segment supplies a `ForwardReadView`, all referenced columns support typed CPU reads, and the predicate compiles | Call `CompiledPredicate::matches(row)` on the interpreter. |
| The view is available, but a column lacks CPU-readable, naturally aligned buffers or the interpreter declines the predicate | Read the row from the view and evaluate the whole bound expression with Arrow Compute. |
| The segment supplies no owning view (e.g. a writable segment) | Fetch the row through the existing locked path and evaluate it with Arrow Compute. |

Deletion checks and inverted-index filters still compose with the forward
filter. Plans that build a bitmap before retrieval evaluate it separately.
To see which evaluator handled a per-candidate predicate, look for
`backend[row_interpreter]` or `backend[arrow]` in the `Forward filter evaluator`
debug message emitted during filter preparation. See [DocFilter](../planner/doc_filter.cc).

## Binding and row access

`ColumnBinding` maps a table-local row number to an Arrow chunk and an offset.
`TableBinding` puts equal-length columns under a single schema. When binding
a sealed view, `DocFilter` borrows the arrays, chunk boundaries and buffer
metadata already held by each `ForwardColumn`. It reads the column's cached
CPU-readability and alignment flag once at binding time. Columns can share
chunk boundaries while keeping their own values and validity buffers.

Regular chunks use a stride, including a possibly shorter final chunk.
For irregular chunks, the sealed view builds one bucket table per distinct
set of chunk boundaries. Columns and queries sharing that layout reuse the
table. Each bucket identifies the chunk containing its first row.
Empty chunks, different chunk boundaries across columns, and sliced arrays
with nonzero offsets are supported.
`ColumnBinding::MakeRowNumberChecked()` exposes a virtual `uint64` row number
without allocating a value per row.

A compiled predicate retains its table binding and the buffers it reads.
Queries can keep using a captured view after DDL replaces a column. Keep
the shared buffers immutable while they are in use and the expression
and compile options stable during compilation. Once
published, a predicate supports concurrent reads. The collection still
coordinates DDL, close and worker lifetimes.

## Evaluating a predicate

The module is internal to zvec and uses Arrow and the C++ standard library.
The SQL engine initializes both Arrow Compute and the row interpreter at
startup. When calling the interpreter directly, call `Initialize()` before
binding expressions, replacing Arrow built-ins or starting workers that
use Arrow `LIKE`. Initialization captures built-in function identities and
warms up Arrow's `LIKE` kernels. Repeated and concurrent calls are safe.

```cpp
#include <cstdint>
#include <iostream>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include "db/sqlengine/row_interpreter/predicate.h"

arrow::Status PrintMatches() {
  namespace cp = arrow::compute;
  namespace ri = zvec::row_interpreter;
  ARROW_RETURN_NOT_OK(ri::Initialize());

  arrow::Int32Builder builder;
  ARROW_RETURN_NOT_OK(builder.AppendValues({8, 42}));
  ARROW_RETURN_NOT_OK(builder.AppendNull());
  ARROW_ASSIGN_OR_RAISE(auto values, builder.Finish());
  auto table = arrow::Table::Make(
      arrow::schema({arrow::field("value", arrow::int32())}),
      arrow::ArrayVector{values});
  ARROW_ASSIGN_OR_RAISE(auto binding, ri::TableBinding::Make(table, true));

  auto expression = cp::call(
      "greater_equal", {cp::field_ref("value"), cp::literal(int32_t{20})});
  ARROW_ASSIGN_OR_RAISE(auto bound, expression.Bind(*table->schema()));
  ARROW_ASSIGN_OR_RAISE(auto predicate,
                        ri::CompiledPredicate::Compile(bound, binding));
  for (int64_t row = 0; row < predicate->num_rows(); ++row) {
    if (predicate->matches(row)) std::cout << row << '\n';
  }
  return arrow::Status::OK();
}

int main() {
  auto status = PrintMatches();
  if (status.ok()) return 0;
  std::cerr << status.ToString() << '\n';
  return 1;
}
```

This prints `1`, the row containing 42. `matches()` returns true only for
a true result. False, null and out-of-range rows produce false.
`evaluate()` preserves Arrow's three possible results and requires a valid
row number. The batch forms, `match_many()` and `evaluate_many()`, follow
the same rules and take input and output arrays of at least `count` entries.

HNSW collects a group of neighbors when it expands a node. A future batch
filter callback could pass candidate row numbers from that group to
`match_many()`, which prefetches column data for several rows before
evaluating them. As in the current search, neighbors that fail the predicate
can still be explored even though they cannot enter the result set.
The current search callback passes one key at a time to
`DocFilter`, so per-candidate query benchmarks exercise `matches()`.

## Supported expressions and fallback

The interpreter supports boolean fields and literals, comparisons against
a literal, `and` / `or` and their Kleene variants, `invert`, null checks,
scalar `is_in` and selected lossless numeric casts. Support depends on the bound
kernel, types, options and layout. Plain and Kleene boolean operators each
follow their Arrow null semantics.

- **`LIKE`** supports case-sensitive prefix, suffix and substring patterns
  such as `abc%`, `%abc` and `%abc%`. Substring literals are limited to
  64 bytes. Other patterns, including those with `_` or without wildcards,
  use Arrow.
- **Set and list predicates.** A scalar `pid IN (3, 5)` uses Arrow's built-in
  `is_in`. SQL `CONTAIN_ANY` and `CONTAIN_ALL` operate on list elements.
  When either appears in a per-candidate forward predicate, `DocFilter`
  evaluates the whole predicate with Arrow Compute. The interpreter can
  still test a list for null or compare its length with a literal.
- **Fallback** applies to the whole expression when compilation returns
  `NotImplemented` or `CapacityError`. `DocFilter` reports binding,
  validation and other compilation errors to the caller.
- **Validation** of arbitrary input arrays is available through
  `TableBinding::Make(table, true)` or `ColumnBinding::Make(..., true)`.
  `CompileOptions::validate_full` independently validates literals and sets.

[CompileOptions](predicate.h) sets the default budgets at 64 levels of
boolean nesting, 16,384 nodes, 4,096 operands per flattened AND/OR,
65,536 set values before deduplication, 65,536 set chunks including empty
chunks, and 64 MiB of literals. The physical expression tree has a hard
depth limit of 256. Once comparison fusion spends its separate 4,096-pair
budget, the remaining comparisons compile individually.

## Tests

Run these tests from the repository root with a configured test build.

```sh
cmake --build build --target row_interpreter_predicate_test forward_filter_read_test forward_filter_collection_test
ctest --test-dir build -R '^(row_interpreter_predicate_test|forward_filter_(read|collection)_test)$' --output-on-failure
```

For new operators, compare results against Arrow and test fallback for
unsupported forms. The interpreter targets Arrow 21 and requires IEEE
floating-point semantics. When upgrading Arrow, recheck kernel identities,
function options, casts, NaN, signed zero, nulls and `LIKE` initialization.
