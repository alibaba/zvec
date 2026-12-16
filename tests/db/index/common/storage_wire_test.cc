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

#include "db/common/storage_wire.h"
#include <gtest/gtest.h>

namespace zvec::storage_wire {
namespace {
std::string Hex(const Digest &digest) {
  const char *digits = "0123456789abcdef";
  std::string out;
  for (uint8_t byte : digest) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 15]);
  }
  return out;
}

TEST(StorageWireTest, Sha256KnownVectorsAndStreaming) {
  Sha256 hash;
  EXPECT_EQ(Hex(hash.digest()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  ASSERT_TRUE(hash.update("a").ok());
  ASSERT_TRUE(hash.update("bc").ok());
  EXPECT_EQ(Hex(hash.digest()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  Sha256 million;
  for (size_t i = 0; i < 1000; ++i) {
    ASSERT_TRUE(million.update(std::string(1000, 'a')).ok());
  }
  EXPECT_EQ(Hex(million.digest()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(StorageWireTest, FixedIntegersHaveStableBytesAndRejectShortInput) {
  std::string bytes;
  AppendU32(0x89abcdef, &bytes);
  AppendU64(0x0123456789abcdef, &bytes);
  EXPECT_EQ(bytes, std::string(
                       "\xef\xcd\xab\x89\xef\xcd\xab\x89\x67\x45\x23\x01", 12));
  Decoder reader(bytes);
  EXPECT_EQ(0x89abcdefu, reader.u32());
  EXPECT_EQ(UINT64_C(0x0123456789abcdef), reader.u64());
  EXPECT_TRUE(reader.done());

  // Exercise unaligned offset decoding after a 1-byte prefix.
  std::string unaligned(1, '\x7f');
  unaligned.append(bytes);
  Decoder unaligned_reader(unaligned);
  EXPECT_EQ(std::string_view("\x7f", 1), unaligned_reader.take(1));
  EXPECT_EQ(12u, unaligned_reader.remaining());
  EXPECT_EQ(0x89abcdefu, unaligned_reader.u32());
  EXPECT_EQ(UINT64_C(0x0123456789abcdef), unaligned_reader.u64());
  EXPECT_TRUE(unaligned_reader.done());

  for (size_t cut = 0; cut < bytes.size(); ++cut) {
    Decoder short_input(std::string_view(bytes).substr(0, cut));
    short_input.u32();
    short_input.u64();
    EXPECT_FALSE(short_input.done());
    EXPECT_FALSE(short_input.ok());
  }
}

}  // namespace
}  // namespace zvec::storage_wire
