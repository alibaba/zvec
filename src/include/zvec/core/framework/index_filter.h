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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

namespace zvec {
namespace core {

/*! Index Filter
 */
class IndexFilter {
 public:
  //! Batch filter callback: writes one flag per key in `keys[0..count)` to
  //! `out[0..count)` in request order (non-zero = excluded, 0 = kept).
  using BatchFilterFunc =
      std::function<void(const uint64_t *, size_t, uint8_t *)>;

  //! Constructor
  IndexFilter() = default;

  //! Constructor
  IndexFilter(const IndexFilter &rhs) = default;

  //! Constructor
  IndexFilter(IndexFilter &&rhs) = default;

  //! Copy assignment operator
  IndexFilter &operator=(const IndexFilter &rhs) = default;

  //! Move assignment operator
  IndexFilter &operator=(IndexFilter &&rhs) = default;

  //! Function call
  bool operator()(uint64_t key) const {
    return (filter_ ? filter_(key) : false);
  }

  //! Set the filter function
  template <typename T>
  void set(T &&func) {
    // IndexContext forwards an entire filter through this setter.
    if constexpr (std::is_same_v<std::decay_t<T>, IndexFilter>) {
      *this = std::forward<T>(func);
    } else {
      filter_ = std::forward<T>(func);
      batch_filter_ = nullptr;
    }
  }

  //! Install an optional batch accelerator matching the predicate set by set().
  //! Callers may evaluate candidate batches speculatively before dynamic
  //! threshold tightening or early exit, so predicates with side effects or
  //! strict short-circuit error semantics should leave batch filtering unset.
  void set_batch(BatchFilterFunc func) {
    batch_filter_ = std::move(func);
  }

  //! Test whether a batch filter accelerator is installed.
  bool has_batch() const {
    return static_cast<bool>(batch_filter_);
  }

  //! Evaluate `keys[0..count)` into `out[0..count)` (non-zero = excluded,
  //! 0 = kept). Falls back to scalar operator() when no batch callback is set.
  void filter_batch(const uint64_t *keys, size_t count, uint8_t *out) const {
    if (batch_filter_) {
      batch_filter_(keys, count, out);
      return;
    }
    for (size_t i = 0; i < count; ++i) {
      out[i] = (*this)(keys[i]);
    }
  }

  //! Reset the filter function
  void reset() {
    filter_ = nullptr;
    batch_filter_ = nullptr;
  }

  //! Test if the function is valid
  bool is_valid() const {
    return (!!filter_);
  }

 private:
  //! Members
  std::function<bool(uint64_t key)> filter_{};
  BatchFilterFunc batch_filter_{};
};

}  // namespace core
}  // namespace zvec
