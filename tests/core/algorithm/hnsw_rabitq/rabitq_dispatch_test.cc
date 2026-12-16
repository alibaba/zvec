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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <rabitqlib/core/data_layout.hpp>
#include <rabitqlib/core/detail/simd/rotator_dispatch.hpp>
#include <rabitqlib/core/rotator.hpp>
#include <rabitqlib/utils/cpu_features.hpp>
#include <rabitqlib/utils/space.hpp>

namespace zvec {
namespace core {

TEST(RabitqDispatchTest, ScoresPackedExcodesThroughPublicDispatch) {
  constexpr size_t kExBits = 2;
  const auto kernel = rabitqlib::select_excode_ipfunc(kExBits);
  ASSERT_NE(nullptr, kernel);
  for (size_t dim : {64U, 96U, 128U}) {
    // Every two-bit code is one, independent of the packing permutation.
    std::vector<char> storage(
        rabitqlib::ExDataMap<float>::data_bytes(dim, kExBits), 0x55);
    rabitqlib::ExDataMap<float> record(storage.data(), dim, kExBits);
    std::vector<float> query(dim);
    float expected = 0;
    for (size_t i = 0; i < dim; ++i) {
      query[i] = static_cast<float>(i % 11) * 0.25f;
      expected += query[i];
    }
    EXPECT_FLOAT_EQ(expected, kernel(query.data(), record.ex_code(), dim));
  }
}

#if defined(__x86_64__) || defined(_M_X64)
TEST(RabitqDispatchTest, RestoredFhtRotationMatchesNativeResults) {
  if (!rabitqlib::cpu::has_avx512_core() || !rabitqlib::cpu::has_avx2()) {
    GTEST_SKIP() << "Requires AVX-512 dispatch and the AVX2 reference";
  }
  std::mt19937 random(7812);
  std::normal_distribution<float> gaussian;
  // Exercise both sides of the specialized range and both supported paddings.
  const std::pair<size_t, size_t> shapes[] = {
      {64, 64},   {65, 96},     {65, 128},    {511, 512},
      {512, 512}, {513, 544},   {513, 576},   {544, 544},
      {735, 736}, {735, 768},   {959, 960},   {960, 960},
      {992, 992}, {1023, 1024}, {1024, 1024}, {2049, 2112}};
  for (const auto &shape : shapes) {
    // C++17 lambdas cannot capture structured bindings, so name the fields.
    const size_t dim = shape.first;
    const size_t padded = shape.second;
    SCOPED_TRACE(::testing::Message()
                 << "dim " << dim << ", padded " << padded);
    const size_t trunc = size_t{1} << rabitqlib::floor_log2(dim);
    const float factor = 1.0f / std::sqrt(static_cast<float>(trunc));
    auto restored = rabitqlib::rotator_impl::make_rotator_for_loading(
        dim, rabitqlib::RotatorType::FhtKacRotator, padded);
    std::vector<uint8_t> signs(restored->dump_bytes());
    for (auto &byte : signs) byte = static_cast<uint8_t>(random());
    restored->load(reinterpret_cast<const char *>(signs.data()));

    std::vector<float> query(dim + 1), expected(padded),
        actual(padded + 2, 42.0f), in_place(padded + 2, 42.0f);
    float *input = query.data() + 1;
    auto check = [&](const char *sample) {
      SCOPED_TRACE(sample);
      rabitqlib::simd::fht_rotate_avx2(input, expected.data(), dim, padded,
                                       trunc, factor, signs.data());
      restored->rotate(input, actual.data() + 1);
      ASSERT_EQ(actual.front(), 42.0f);
      ASSERT_EQ(actual.back(), 42.0f);
      // Nonzero padding must be discarded even when src and dst coincide.
      std::fill(in_place.begin(), in_place.end(), 42.0f);
      std::copy_n(input, dim, in_place.data() + 1);
      restored->rotate(in_place.data() + 1, in_place.data() + 1);
      ASSERT_EQ(in_place.front(), 42.0f);
      ASSERT_EQ(in_place.back(), 42.0f);
      ASSERT_EQ(0, std::memcmp(in_place.data() + 1, actual.data() + 1,
                               padded * sizeof(float)));
      for (size_t i = 0; i < padded; ++i) {
        if (std::isnan(expected[i])) {
          ASSERT_TRUE(std::isnan(actual[i + 1])) << i;
        } else {
          ASSERT_EQ(std::memcmp(&actual[i + 1], &expected[i], sizeof(float)), 0)
              << i;
        }
      }
    };

    for (size_t i = 0; i < dim; ++i) input[i] = gaussian(random);
    check("ordinary");
    input[0] = std::numeric_limits<float>::max();
    check("large finite coordinate");
    std::fill_n(input, dim, -0.0f);
    input[dim - 1] = std::numeric_limits<float>::denorm_min();
    check("signed zero and subnormal");
    std::fill_n(input, dim, std::numeric_limits<float>::max());
    check("overflow");
    std::fill_n(input, dim, 0.0f);
    input[dim / 2] = std::numeric_limits<float>::infinity();
    check("infinite coordinate");
  }
}
#endif

}  // namespace core
}  // namespace zvec
