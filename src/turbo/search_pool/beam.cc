// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "beam.h"
#include <stdexcept>
#include "turbo_simd_config.h"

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

#if defined(ZVEC_TURBO_HAVE_AVX2)
template void FlatBeamStorage<8>::reset(int32_t, int32_t);
template void BlockBeamStorage<8>::reset(int32_t, int32_t);
#endif
#if defined(ZVEC_TURBO_HAVE_AVX512)
template void FlatBeamStorage<16>::reset(int32_t, int32_t);
template void BlockBeamStorage<16>::reset(int32_t, int32_t);
#endif
#if defined(AILEGO_ARM64_GNU_LIKE)
template void FlatBeamStorage<4>::reset(int32_t, int32_t);
template void BlockBeamStorage<4>::reset(int32_t, int32_t);
#endif

}  // namespace zvec::turbo
