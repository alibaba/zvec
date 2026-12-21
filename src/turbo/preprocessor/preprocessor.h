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

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/turbo/turbo.h>

namespace zvec {
namespace turbo {

using SerializationSink = std::function<int(const void *, size_t)>;

inline int WriteSerialized(const SerializationSink &sink, const void *data,
                           size_t bytes) {
  if (!sink) return core::IndexError_InvalidArgument;
  const auto *p = static_cast<const char *>(data);
  while (bytes) {
    const size_t n = std::min<size_t>(bytes, 64 * 1024);
    const int ret = sink(p, n);
    if (ret != 0) return ret;
    p += n;
    bytes -= n;
  }
  return 0;
}

// Charge the temporary string until publication. The caller owns the result.
// Persistence should stream through serialize_to() to avoid a full copy.
template <typename Emit>
int SerializeString(size_t bytes, const Emit &emit, std::string *out,
                    bool budgeted = false) try {
  if (!out) return core::IndexError_InvalidArgument;
  ailego::MemoryReservation reservation;
  std::string candidate;
  if (bytes > candidate.max_size() ||
      bytes > std::numeric_limits<size_t>::max() - 32)
    return core::IndexError_Overflow;
  if (budgeted && bytes > candidate.capacity()) {
    reservation.add_for_allocation(bytes + 32,
                                   [&] { candidate.resize(bytes); });
    const size_t actual = candidate.capacity() + 1;
    if (actual > reservation.bytes())
      reservation.add(actual - reservation.bytes());
    reservation.retain_at_most(actual);
  } else {
    candidate.resize(bytes);
  }
  size_t offset = 0;
  int ret = emit([&](const void *data, size_t n) -> int {
    if (n > bytes - offset) return core::IndexError_InvalidLength;
    if (n) std::memcpy(candidate.data() + offset, data, n);
    offset += n;
    return 0;
  });
  if (ret != 0) return ret;
  if (offset != bytes) return core::IndexError_InvalidLength;
  out->swap(candidate);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

// A sizing hint, not a reservation: BudgetedAllocator still arbitrates
// concurrent allocations. Leave room for I/O pages and nested workspaces.
inline size_t TrainingTileRows(size_t rows, size_t row_bytes,
                               size_t simultaneous_buffers,
                               size_t byte_limit = 256 * 1024) {
  if (!rows || !row_bytes || !simultaneous_buffers) return 0;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  size_t available = pool.capacity();
  if (available) {
    for (size_t fixed : {pool.metadata_used(), pool.external_used()})
      available = fixed >= available ? 0 : available - fixed;
    constexpr size_t kIoReserve = 64 * 1024;
    available = available > kIoReserve ? available - kIoReserve : 0;
    byte_limit = std::min(byte_limit, available / simultaneous_buffers / 2);
  }
  return std::min(rows, std::max<size_t>(1, byte_limit / row_bytes));
}

//! Magic number ('ROTR') stamped at the start of a serialized rotator blob.
constexpr uint32_t kRotatorMagic = 0x52544F52u;
//! Current rotator serialization format version.
constexpr uint16_t kRotatorSerVersion = 1;

//! Self-describing, fixed-size header that prefixes every serialized rotator.
//! The type-specific payload (flip signs, rotation matrix, ...) follows
//! immediately after this header.
struct RotatorSerHeader {
  uint32_t magic;         // kRotatorMagic
  uint16_t version;       // kRotatorSerVersion
  uint16_t rotator_type;  // RotateType
  uint32_t in_dim;        // input dimensionality
  uint32_t out_dim;       // output dimensionality
  uint32_t payload_size;  // bytes following the header
  uint32_t reserved;      // 0, for future use / alignment
};
static_assert(sizeof(RotatorSerHeader) == 24,
              "RotatorSerHeader must be 24 bytes");

//! Abstract preprocessor interface.
//!
//! A Preprocessor applies a deterministic, invertible transform to each
//! vector (e.g. random rotation).  Concrete subclasses (FhtRotator, ...)
//! implement the actual algorithm.
class Preprocessor {
 public:
  using Pointer = std::shared_ptr<Preprocessor>;

  virtual ~Preprocessor() = default;

  //! Input dimensionality accepted by apply().
  virtual int in_dim() const = 0;

  //! Output dimensionality produced by apply().  A future preprocessor may
  //! change dimensionality (out_dim() != in_dim()), but FhtRotator keeps it
  //! unchanged: it operates on floor_pow2(in_dim) via the Hadamard transform
  //! plus a Kac's walk over the remainder, so out_dim() == in_dim().
  virtual int out_dim() const = 0;

  //! Forward transform: map an input vector to the preprocessed space.
  //! \p out must hold at least out_dim() elements.
  virtual void apply(const float *in, float *out) const = 0;

  //! Inverse transform: recover the original-space vector from a preprocessed
  //! one.  \p out must hold at least in_dim() elements.
  virtual void apply_inverse(const float *in, float *out) const = 0;

  //! Fit / initialize the preprocessor from a contiguous batch of training
  //! data.  For FhtRotator this generates the random flip-sign arrays.
  //! \p data  pointer to the first element of the batch.
  //! \p num   number of vectors in the batch.
  //! \p stride byte offset between consecutive vectors (0 => packed).
  virtual void train(const void *data, size_t num, size_t stride) = 0;

  //! Two-input training: \p ctx is an opaque, implementation-specific second
  //! input.  For OpqRotator it is the reconstruction matrix x_hat (num x
  //! out_dim floats, packed) produced by the caller's current codebook, and
  //! \p data is the original-space training batch; preprocessors that train
  //! from \p data alone (or not at all) ignore \p ctx.
  //! \p data  pointer to the first element of the batch.
  //! \p ctx   opaque second input, see above.
  //! \p num   number of vectors in the batch.
  //! \p stride byte offset between consecutive \p data vectors (0 => packed).
  virtual void train(const void *data, void *ctx, size_t num,
                     size_t stride) = 0;

  //! Serialize the preprocessor into a self-contained blob
  //! (RotatorSerHeader + payload).
  virtual int serialize(std::string *out) const = 0;

  //! Deserialize the preprocessor from a raw, possibly mmap-backed buffer.
  virtual int deserialize(const void *data, size_t len) = 0;
};

}  // namespace turbo
}  // namespace zvec
