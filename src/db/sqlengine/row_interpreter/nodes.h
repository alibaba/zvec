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

// Evaluation nodes. Each reproduces one Arrow function on a single row and
// returns its truth in the two-bit encoding of detail::Tf.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <arrow/array.h>
#include <arrow/compute/api_scalar.h>
#include <arrow/type_traits.h>
#include "accessors.h"
#include "like.h"
#include "value_index.h"

namespace zvec::row_interpreter::internal {

using detail::kTfFalse;
using detail::kTfNull;
using detail::kTfTrue;
using detail::Node;
using detail::Tf;

ZVEC_ROW_INTERPRETER_INLINE Tf ToTf(bool value) {
  return static_cast<Tf>(2 - static_cast<int>(value));
}
// NULL unless valid; without a branch.
ZVEC_ROW_INTERPRETER_INLINE Tf ToTf(bool valid, bool value) {
  return static_cast<Tf>(static_cast<unsigned>(valid) << (value ? 0 : 1));
}
ZVEC_ROW_INTERPRETER_INLINE Tf NotTf(Tf value) {
  return static_cast<Tf>(((value & 1) << 1) | (value >> 1));
}
inline Tf ToTf(Truth truth) {
  constexpr Tf kTf[3] = {kTfFalse, kTfTrue, kTfNull};
  return kTf[static_cast<int>(truth)];
}

// Costs: a column read is 1; logic sums its children.
constexpr int kCheapCost = 4;

// A leaf: one value per row. Derived defines `Tf eval_one(const Row &)` and
// optionally `void prefetch_one(const Row &)` and `int cost()`; the batch
// loops call them without virtual dispatch.
template <typename Derived>
class Leaf : public Node {
 public:
  Tf eval(const Row &row) const final {
    return self().eval_one(row);
  }
  void eval_batch(const Row *rows, size_t count, Tf *out) const final {
    for (size_t i = 0; i < count; ++i) out[i] = self().eval_one(rows[i]);
  }
  void prefetch(const Row *rows, size_t count) const final {
    for (size_t i = 0; i < count; ++i) self().prefetch_one(rows[i]);
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &) const {}

 private:
  const Derived &self() const {
    return static_cast<const Derived &>(*this);
  }
};

class Constant final : public Leaf<Constant> {
 public:
  explicit Constant(Tf value) : value_(value) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &) const {
    return value_;
  }
  int cost() const override {
    return 0;
  }

 private:
  Tf value_;
};

template <typename ColumnT>
class BooleanColumn final : public Leaf<BooleanColumn<ColumnT>> {
 public:
  explicit BooleanColumn(ColumnT column) : column_(std::move(column)) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    bool value = false;
    const bool valid = column_.load(row, &value);
    return ToTf(valid, value);
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }

 private:
  ColumnT column_;
};

// Costs of reading one value: fixed-width data is one load, variable-width
// data an offset and the bytes, lists go through Arrow's list arrays.
template <typename ColumnT>
constexpr int ReadCost() {
  return std::is_same_v<typename ColumnT::Value, std::string_view> ? 3 : 1;
}

// Arrow compares numbers with the C++ operators (IEEE NaN semantics),
// booleans as false < true and binary values bytewise as unsigned chars.
template <typename ColumnT, typename Op>
class Compare final : public Leaf<Compare<ColumnT, Op>> {
 public:
  using Value = typename ColumnT::Value;
  Compare(ColumnT column, typename ColumnT::Literal literal)
      : column_(std::move(column)), literal_(std::move(literal)) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    Value value{};
    const bool valid = column_.load(row, &value);
    return ToTf(valid, Op{}(value, static_cast<Value>(literal_)));
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }
  int cost() const override {
    return ReadCost<ColumnT>();
  }

 private:
  ColumnT column_;
  typename ColumnT::Literal literal_;
};

// `low <(=) value AND value <(=) high` on one value: two comparisons of the
// same column fused so the value is read once.
template <typename ColumnT>
class Between final : public Leaf<Between<ColumnT>> {
 public:
  using Value = typename ColumnT::Value;
  using Literal = typename ColumnT::Literal;
  Between(ColumnT column, Literal low, bool low_inclusive, Literal high,
          bool high_inclusive)
      : column_(std::move(column)),
        low_(std::move(low)),
        high_(std::move(high)),
        low_inclusive_(low_inclusive),
        high_inclusive_(high_inclusive) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    Value value{};
    const bool valid = column_.load(row, &value);
    const auto low = static_cast<Value>(low_);
    const auto high = static_cast<Value>(high_);
    const bool above = low_inclusive_ ? value >= low : value > low;
    const bool below = high_inclusive_ ? value <= high : value < high;
    return ToTf(valid, above && below);
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }
  int cost() const override {
    return ReadCost<ColumnT>();
  }

 private:
  ColumnT column_;
  Literal low_, high_;
  bool low_inclusive_, high_inclusive_;
};

template <typename ColumnT>
class IsNull final : public Leaf<IsNull<ColumnT>> {
 public:
  IsNull(ColumnT column, bool nan_is_null)
      : column_(std::move(column)), nan_is_null_(nan_is_null) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    using Value = typename ColumnT::Value;
    if constexpr (std::is_floating_point_v<Value>) {
      if (nan_is_null_) {
        Value value{};
        const bool valid = column_.load(row, &value);
        return ToTf(!valid || std::isnan(value));
      }
    }
    return ToTf(!column_.valid(row));
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }

 private:
  ColumnT column_;
  bool nan_is_null_;
};

template <typename ColumnT>
class IsValid final : public Leaf<IsValid<ColumnT>> {
 public:
  explicit IsValid(ColumnT column) : column_(std::move(column)) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    return ToTf(column_.valid(row));
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }

 private:
  ColumnT column_;
};

class Not final : public Node {
 public:
  explicit Not(NodePtr child) : child_(std::move(child)) {}
  Tf eval(const Row &row) const override {
    return NotTf(child_->eval(row));
  }
  void eval_batch(const Row *rows, size_t count, Tf *out) const override {
    child_->eval_batch(rows, count, out);
    for (size_t i = 0; i < count; ++i) out[i] = NotTf(out[i]);
  }
  void prefetch(const Row *rows, size_t count) const override {
    child_->prefetch(rows, count);
  }
  int cost() const override {
    return child_->cost();
  }

 private:
  NodePtr child_;
};

// AND / OR over any number of children, each optionally negated.
//
// Kleene: a definite false (AND) or true (OR) decides. Plain: NULL whenever
// any child is NULL. Both are commutative, so children run cheapest first.
// Cheap children are combined without branches, which avoids mispredicted
// short-circuit branches on unpredictable data; costlier ones are skipped
// once the result is decided.
class Logic final : public Node {
 public:
  enum class Kind { kKleeneAnd, kKleeneOr, kPlainAnd, kPlainOr };
  struct Child {
    NodePtr node;
    bool negate = false;
  };

  Logic(Kind kind, std::vector<Child> children)
      : and_(kind == Kind::kKleeneAnd || kind == Kind::kPlainAnd),
        plain_(kind == Kind::kPlainAnd || kind == Kind::kPlainOr),
        children_(std::move(children)) {
    std::stable_sort(children_.begin(), children_.end(),
                     [](const Child &a, const Child &b) {
                       return a.node->cost() < b.node->cost();
                     });
    while (cheap_ < children_.size() &&
           children_[cheap_].node->cost() <= kCheapCost) {
      ++cheap_;
    }
    for (const auto &child : children_) cost_ += child.node->cost();
    pair_ = children_.size() == 2 && cheap_ == 2;
  }

  Tf eval(const Row &row) const override {
    if (pair_) {  // The common shape: two cheap children, no loop.
      State state;
      state.add(child_value(0, row), and_);
      state.add(child_value(1, row), and_);
      return state.result(and_, plain_);
    }
    // AND: all_ tracks "every child true", any_ "some child false"; OR the
    // reverse. known_ tracks "no child NULL" for plain logic.
    State state;
    for (size_t i = 0; i < cheap_; ++i) state.add(child_value(i, row), and_);
    for (size_t i = cheap_; i < children_.size(); ++i) {
      if (decided(state)) break;
      state.add(child_value(i, row), and_);
    }
    return state.result(and_, plain_);
  }

  void eval_batch(const Row *rows, size_t count, Tf *out) const override {
    State states[kMaxBatch];
    Tf values[kMaxBatch];
    for (size_t i = 0; i < cheap_; ++i) {
      children_[i].node->eval_batch(rows, count, values);
      negate(i, values, count);
      for (size_t r = 0; r < count; ++r) states[r].add(values[r], and_);
    }
    Row pending[kMaxBatch];
    uint8_t where[kMaxBatch];
    for (size_t i = cheap_; i < children_.size(); ++i) {
      size_t open = 0;
      for (size_t r = 0; r < count; ++r) {
        if (decided(states[r])) continue;
        pending[open] = rows[r];
        where[open++] = static_cast<uint8_t>(r);
      }
      if (open == 0) break;
      children_[i].node->eval_batch(pending, open, values);
      negate(i, values, open);
      for (size_t k = 0; k < open; ++k) states[where[k]].add(values[k], and_);
    }
    for (size_t r = 0; r < count; ++r) out[r] = states[r].result(and_, plain_);
  }

  void prefetch(const Row *rows, size_t count) const override {
    for (const auto &child : children_) child.node->prefetch(rows, count);
  }
  int cost() const override {
    return cost_;
  }

 private:
  struct State {
    // Bit 0 of `all` and bit 1 of `any`, as in Tf; `known` in bit 0.
    uint8_t all = kTfTrue | kTfFalse, any = 0, known = 1;
    void add(Tf value, bool is_and) {
      // AND keeps "all true" and "any false"; OR "any true" and "all false".
      const uint8_t truth = is_and ? value : NotTf(value);
      all &= truth;
      any |= truth;
      known &= static_cast<uint8_t>((value | (value >> 1)) & 1);
    }
    Tf result(bool is_and, bool plain) const {
      const Tf kleene = static_cast<Tf>((all & kTfTrue) | (any & kTfFalse));
      const Tf result = is_and ? kleene : NotTf(kleene);
      return plain ? static_cast<Tf>(result & (0u - known)) : result;
    }
  };

  Tf child_value(size_t i, const Row &row) const {
    const Tf value = children_[i].node->eval(row);
    return children_[i].negate ? NotTf(value) : value;
  }
  void negate(size_t i, Tf *values, size_t count) const {
    if (!children_[i].negate) return;
    for (size_t r = 0; r < count; ++r) values[r] = NotTf(values[r]);
  }
  // Kleene logic is decided by one deciding child; plain logic only by a
  // NULL child, since a later NULL turns any result into NULL.
  bool decided(const State &state) const {
    return plain_ ? state.known == 0 : (state.any & kTfFalse) != 0;
  }

  bool and_, plain_, pair_ = false;
  std::vector<Child> children_;
  size_t cheap_ = 0;
  int cost_ = 0;
};

template <typename ColumnT>
class Like final : public Leaf<Like<ColumnT>> {
 public:
  Like(ColumnT column, LikeMatcher matcher)
      : column_(std::move(column)), matcher_(std::move(matcher)) {}
  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    std::string_view value;
    if (!column_.read(row, &value)) return kTfNull;
    return ToTf(matcher_.match(value));
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }
  int cost() const override {
    return matcher_.kind() == LikeMatcher::Kind::kSubstring ? 8 : 4;
  }

 private:
  ColumnT column_;
  LikeMatcher matcher_;
};

// is_in. Arrow's set lookup hashes the bit pattern of numbers, so distinct
// NaN payloads and +0/-0 are distinct members; binary values compare
// bytewise.
template <typename ColumnT>
class In final : public Leaf<In<ColumnT>> {
 public:
  using Value = typename ColumnT::Value;
  using Behavior = arrow::compute::SetLookupOptions::NullMatchingBehavior;
  static constexpr bool kBinary = std::is_same_v<Value, std::string_view>;

  In(ColumnT column, Behavior behavior, size_t max_values)
      : column_(std::move(column)), behavior_(behavior), set_(max_values) {}

  void add(const arrow::Array &values) {
    for (int64_t i = 0; i < values.length(); ++i) {
      if (values.IsNull(i)) {
        set_has_null_ |= behavior_ != Behavior::SKIP;
      } else if constexpr (kBinary) {
        set_.insert(static_cast<const typename ColumnT::Access::Array &>(values)
                        .GetView(i));
      } else {
        using ArrayType = typename arrow::TypeTraits<
            typename arrow::CTypeTraits<Value>::ArrowType>::ArrayType;
        set_.insert(Bits(static_cast<const ArrayType &>(values).Value(i)));
      }
    }
  }

  void finish() {
    set_.finish();
  }

  ZVEC_ROW_INTERPRETER_INLINE Tf eval_one(const Row &row) const {
    Value value;
    if (!column_.read(row, &value)) {
      if (behavior_ == Behavior::MATCH) return ToTf(set_has_null_);
      return behavior_ == Behavior::SKIP ? kTfFalse : kTfNull;
    }
    bool found;
    if constexpr (kBinary) {
      found = set_.contains(value);
    } else {
      found = set_.contains(Bits(value));
    }
    if (found) return kTfTrue;
    return behavior_ == Behavior::INCONCLUSIVE && set_has_null_ ? kTfNull
                                                                : kTfFalse;
  }
  ZVEC_ROW_INTERPRETER_INLINE void prefetch_one(const Row &row) const {
    column_.prefetch(row);
  }
  int cost() const override {
    return kBinary ? 8 : 3;
  }

 private:
  ColumnT column_;
  Behavior behavior_;
  bool set_has_null_ = false;
  IndexFor<Value> set_;
};

}  // namespace zvec::row_interpreter::internal
