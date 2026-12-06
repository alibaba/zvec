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

#include <cmath>
#include <limits>

// The SearchHeap distance contract compares NaN and infinity with IEEE
// semantics. Finite-only math lets the compiler remove those checks.
#if (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    defined(_M_FP_FAST)
#error "SearchHeap requires IEEE NaN and infinity semantics"
#endif

namespace zvec::core::search_heap_detail {

// Rule 1 of the SearchHeap distance contract (see search_heap.h) for the
// pools that search_heap.h includes. Search algorithms use
// SearchHeap::ranked_distance instead.
template <typename T>
inline T rank_distance(T distance) {
  return std::isnan(distance) ? std::numeric_limits<T>::infinity() : distance;
}

}  // namespace zvec::core::search_heap_detail
