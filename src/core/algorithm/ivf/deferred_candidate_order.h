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

#include <cstdint>
#include <vector>

namespace zvec::core {

// A compact refiner can consume candidates in heap order if its final
// winners have distinct scores. Restore rank order before any fallback.
class DeferredCandidateOrder {
 public:
  virtual ~DeferredCandidateOrder() = default;
  void defer_pq_order(bool enable) {
    defer_order_ = enable;
    if (enable) order_pending_ = false;
  }

  bool order_pending() const {
    return order_pending_;
  }

  virtual void restore_pq_order(std::vector<uint64_t> &keys) = 0;

 protected:
  bool defer_order_{false};
  bool order_pending_{false};
};

}  // namespace zvec::core
