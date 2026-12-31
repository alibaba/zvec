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

#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>

namespace zvec::fts {

// Check that IEEE-754 binary32/binary64 round-to-nearest assumptions hold.
inline bool SupportsFiniteScoreBounds() {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || FLT_EVAL_METHOD != 0 || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
  return false;
#else
  return std::numeric_limits<float>::is_iec559 &&
         std::numeric_limits<float>::digits == 24 &&
         std::numeric_limits<double>::digits >= 53 &&
         std::fegetround() == FE_TONEAREST;
#endif
}

// Maximum term count for which (1 - u64)^n * (1 + n * FLT_EPSILON) strictly
// exceeds (1 + u32)^(n - 1) under IEEE-754 round-to-nearest.
constexpr size_t kMaxScoreBoundTerms = size_t{1} << 20;

// Pre-scaled FP64 threshold for hot-loop upper-bound comparisons.
// When an ordinary FP64 sum of at most max_terms valid nonnegative FP32 bounds
// is strictly less than the returned threshold, any FP32 summation order of the
// corresponding scores is strictly less than min_score.
// Returns 0.0 whenever competitive pruning must be disabled.
inline double ScaledCompetitiveThreshold(float min_score, size_t max_terms) {
  if (!SupportsFiniteScoreBounds() || !std::isfinite(min_score) ||
      !(min_score > 0.0f) || max_terms == 0 ||
      max_terms > kMaxScoreBoundTerms) {
    return 0.0;
  }
  const double factor =
      1.0 + static_cast<double>(max_terms + 1) *
                static_cast<double>(std::numeric_limits<float>::epsilon());
  return std::nextafter(static_cast<double>(min_score) / factor, 0.0);
}

// Upper bound for sums of nonnegative FP32 scores in any accumulation order.
// With n <= 2^20 and IEEE-754 round-to-nearest:
//   sum_d >= (1 - u64)^(n - 1) * sum_exact,
//   S_fp32 <= (1 + u32)^(n - 1) * sum_exact,
//   fl64(sum_d * (1 + n * FLT_EPSILON)) >= S_fp32.
// Because S_fp32 is an exact FP32 value and round-to-nearest is monotone,
// static_cast<float>(upper) >= S_fp32 without per-step nextafter calls.
class ScoreUpperBound {
 public:
  void add(float score) {
    if (!std::isfinite(score) || score < 0.0f ||
        ++count_ > kMaxScoreBoundTerms) {
      sum_ = std::numeric_limits<double>::infinity();
      return;
    }
    sum_ += static_cast<double>(score);
  }

  float value() const {
    if (!SupportsFiniteScoreBounds() || !std::isfinite(sum_)) {
      return std::numeric_limits<float>::infinity();
    }
    if (sum_ == 0.0) {
      return 0.0f;
    }
    if (count_ == 1) {
      return static_cast<float>(sum_);
    }
    const double factor =
        1.0 + static_cast<double>(count_) *
                  static_cast<double>(std::numeric_limits<float>::epsilon());
    const double upper = sum_ * factor;
    if (upper > static_cast<double>(std::numeric_limits<float>::max())) {
      return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(upper);
  }

  double raw_sum() const {
    return sum_;
  }

 private:
  double sum_{0.0};
  size_t count_{0};
};

}  // namespace zvec::fts
