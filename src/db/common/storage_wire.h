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

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <zvec/db/status.h>

namespace zvec::storage_wire {

using Digest = std::array<uint8_t, 32>;

// Wire primitives deliberately do not serialize host structs. Decode failures
// are sticky. A caller must check done() after decoding an entire record.
void AppendU32(uint32_t value, std::string *out);
void AppendU64(uint64_t value, std::string *out);

class Decoder {
 public:
  explicit Decoder(std::string_view bytes) : bytes_(bytes) {}
  uint32_t u32();
  uint64_t u64();
  std::string_view take(uint64_t length);
  bool ok() const {
    return ok_;
  }
  bool done() const {
    return ok_ && bytes_.empty();
  }
  size_t remaining() const {
    return bytes_.size();
  }

 protected:
  void invalidate() {
    ok_ = false;
  }

 private:
  std::string_view bytes_;
  bool ok_{true};
};

// FIPS 180-4 SHA-256 for persistent storage identities and checksums.
// Fixed workspace; digest() is non-destructive. No platform crypto dependency.
class Sha256 {
 public:
  Status update(std::string_view bytes);
  Digest digest() const;

 private:
  void transform(const uint8_t *block);

  std::array<uint32_t, 8> state_{{0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                  0xa54ff53a, 0x510e527f, 0x9b05688c,
                                  0x1f83d9ab, 0x5be0cd19}};
  std::array<uint8_t, 64> block_{};
  uint64_t bytes_{0};
  size_t used_{0};
};

}  // namespace zvec::storage_wire
