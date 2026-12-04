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

#include "beam.h"
#include <stdexcept>

namespace zvec::turbo {

template <unsigned Lanes>
void FlatBeamStorage<Lanes>::reset(int32_t capacity, int32_t /*block_size*/) {
  if (static_cast<unsigned>(capacity) > kMaxCapacity) {
    throw std::length_error("flat beam capacity out of range");
  }
  if (capacity && !state_.storage) state_.storage = std::make_unique<Storage>();
  state_.capacity = static_cast<unsigned>(capacity);
  state_.size = state_.cursor = 0;
  state_.blocks = (state_.capacity + Lanes - 1) / Lanes;
  if (!state_.capacity) return;
  std::fill_n(state_.storage->scores, state_.blocks * Lanes,
              std::numeric_limits<float>::infinity());
  std::fill_n(state_.storage->ids, state_.blocks * Lanes, kChecked);
}

template <unsigned DirectoryWidth>
void BlockBeamStorage<DirectoryWidth>::reset(int32_t capacity,
                                             int32_t /*block_size*/) {
  if (static_cast<unsigned>(capacity) > kMaxCapacity) {
    throw std::length_error("block beam capacity out of range");
  }
  if (capacity == 0) {
    capacity_ = size_ = count_ = cursor_ = 0;
    return;
  }
  // Splitting leaves eight records in either half. Only the last block can
  // later shrink below eight since eviction always removes the global worst.
  // One packet may temporarily add kWidth entries before the tail is trimmed.
  const size_t needed = (capacity + kWidth) / (kWidth / 2) + 2;
  if (needed > storage_.size()) {
    // Growing storage invalidates block pointers. Rebuild the directory
    // before starting a new query, including after a failed allocation.
    order_.resize(needed);
    maxima_.resize((needed + DirectoryWidth - 1) / DirectoryWidth *
                   DirectoryWidth);
    // An unaligned SIMD load of consecutive group keys may start in the
    // last group. Pad past the final key even for the widest window.
    const size_t group_count = (needed + DirectoryWidth - 1) / DirectoryWidth;
    group_maxima_.resize(group_count + DirectoryWidth);
    storage_.resize(needed);
    for (size_t i = 0; i < needed; ++i) order_[i] = &storage_[i];
  }
  capacity_ = static_cast<unsigned>(capacity);
  size_ = 0;
  count_ = 1;
  cursor_ = 1;
  order_[0]->size = order_[0]->pending = 0;
  // Unused lanes sort after any finite score.
  std::fill_n(order_[0]->scores, kWidth,
              std::numeric_limits<float>::infinity());
  maxima_[0] = std::numeric_limits<float>::infinity();
}

#if defined(ZVEC_BEAM_AVX2)
template void FlatBeamStorage<8>::reset(int32_t, int32_t);
template void BlockBeamStorage<8>::reset(int32_t, int32_t);
#endif
#if defined(ZVEC_BEAM_AVX512)
template void FlatBeamStorage<16>::reset(int32_t, int32_t);
template void BlockBeamStorage<16>::reset(int32_t, int32_t);
#endif
#if defined(AILEGO_ARM64_NEON)
template void FlatBeamStorage<4>::reset(int32_t, int32_t);
template void BlockBeamStorage<4>::reset(int32_t, int32_t);
#endif

}  // namespace zvec::turbo
