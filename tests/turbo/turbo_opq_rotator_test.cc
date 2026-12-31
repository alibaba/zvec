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

#if defined(__linux__) || defined(__APPLE__)
#include <pthread.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <random>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_error.h>
#include "preprocessor/opq_rotator/opq_rotator.h"
#include "zvec/turbo/turbo.h"

namespace zvec::turbo {
class OpqRotatorTestAccess {
 public:
  static int FitRowsWithWritebackHook(
      OpqRotator &rotator, size_t num, const OpqRotator::ReadPairs &read,
      const std::function<void(size_t)> &on_block) {
    return rotator.fit_rows_impl(num, read, on_block);
  }
};
}  // namespace zvec::turbo

namespace {

using zvec::turbo::CpuArchType;
using zvec::turbo::RotateType;

TEST(OpqRotator, FromSerializedRestoresStoredMatrix) {
  zvec::turbo::RotatorSerHeader header{};
  header.magic = zvec::turbo::kRotatorMagic;
  header.version = zvec::turbo::kRotatorSerVersion;
  header.rotator_type = static_cast<uint16_t>(RotateType::kOpq);
  header.in_dim = 2;
  header.out_dim = 2;
  const float matrix[] = {0, -1, 1, 0};
  header.payload_size = sizeof(matrix);
  std::string blob(reinterpret_cast<const char *>(&header), sizeof(header));
  blob.append(reinterpret_cast<const char *>(matrix), sizeof(matrix));

  auto rotator =
      zvec::turbo::OpqRotator::from_serialized(blob.data(), blob.size());
  ASSERT_TRUE(rotator);
  EXPECT_EQ(2, rotator->in_dim());
  const float input[] = {2, 3};
  float rotated[2];
  rotator->apply(input, rotated);
  EXPECT_FLOAT_EQ(-3, rotated[0]);
  EXPECT_FLOAT_EQ(2, rotated[1]);
  float restored[2];
  rotator->apply_inverse(rotated, restored);
  EXPECT_FLOAT_EQ(input[0], restored[0]);
  EXPECT_FLOAT_EQ(input[1], restored[1]);
  std::string saved;
  ASSERT_EQ(0, rotator->serialize(&saved));
  EXPECT_EQ(blob, saved);

  EXPECT_EQ(nullptr, zvec::turbo::OpqRotator::from_serialized(blob.data(),
                                                              blob.size() - 1));
  header.out_dim = 3;
  std::memcpy(&blob[0], &header, sizeof(header));
  EXPECT_EQ(nullptr,
            zvec::turbo::OpqRotator::from_serialized(blob.data(), blob.size()));
}

TEST(OpqRotator, FromSerializedRejectsEmptyInput) {
  EXPECT_EQ(nullptr, zvec::turbo::OpqRotator::from_serialized(nullptr, 0));
}

#if (defined(__linux__) || defined(__APPLE__)) && !defined(__SANITIZE_ADDRESS__)
TEST(OpqRotator, BudgetedProductsFitMuslThreadStack) {
  using zvec::turbo::OpqRotator;
  auto &pool = zvec::ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous)); });
  pthread_attr_t attr;
  ASSERT_EQ(0, pthread_attr_init(&attr));
  auto destroy = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pthread_attr_destroy(&attr)); });
  ASSERT_EQ(0, pthread_attr_setstacksize(&attr, 128 * 1024));

  // Exercise both covariance and rotation writeback at sizes where Eigen
  // used to pack large panels on the worker's stack.
  for (size_t dim : {192U, 384U}) {
    SCOPED_TRACE(dim);
    OpqRotator::Pointer rotator;
    ASSERT_EQ(
        0, OpqRotator::create_for_training(
               dim, &rotator, 42, zvec::ailego::AllocationBudget::kWorkspace));
    std::vector<float> x(dim * dim);
    for (size_t i = 0; i < dim; ++i) x[i * dim + i] = 1.0f;
    int status = -1;
    auto fit = [&] {
      status = rotator->fit(x.data(), x.data(), dim);
      if (status != 0) return;
      status = rotator->fit_rows(
          dim, [&](size_t first, size_t count, float *a, float *b) {
            std::copy_n(x.data() + first * dim, count * dim, a);
            std::copy_n(a, count * dim, b);
            return 0;
          });
    };
    pthread_t thread;
    auto run = [](void *job) -> void * {
      (*static_cast<decltype(fit) *>(job))();
      return nullptr;
    };
    ASSERT_EQ(0, pthread_create(&thread, &attr, run, &fit));
    ASSERT_EQ(0, pthread_join(thread, nullptr));
    ASSERT_EQ(0, status);
    std::vector<float> out(dim);
    rotator->apply(x.data(), out.data());
    EXPECT_NEAR(1.0f, out[0], 1e-5f);
  }
}
#endif

TEST(OpqRotator, BudgetedTrainingIsAtomicAndRetriesWithSmallTiles) {
  using zvec::ailego::MemoryReservation;
  using zvec::core::IndexError_NoMemory;
  using zvec::turbo::OpqRotator;
  constexpr size_t kDim = 128;
  constexpr size_t kRows = 2 * kDim;
  constexpr size_t kMatrixBytes = kDim * kDim * sizeof(float);
  constexpr size_t kQrBytes = 2 * kMatrixBytes + 2 * kDim * sizeof(float);
  constexpr size_t kSolverBytes = (4 * kDim * kDim + kDim) * sizeof(double);
  auto &pool = zvec::ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(16 * 1024 * 1024));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });
  auto leave = [&](MemoryReservation &filler, size_t bytes) {
    ASSERT_GT(pool.available(), bytes);
    filler.add(pool.available() - bytes);
  };

  OpqRotator::Pointer rotator;
  const size_t before = pool.external_used();
  {
    MemoryReservation filler;
    leave(filler, kQrBytes - 512);
    EXPECT_EQ(
        IndexError_NoMemory,
        OpqRotator::create_for_training(
            kDim, &rotator, 42, zvec::ailego::AllocationBudget::kWorkspace));
    EXPECT_EQ(nullptr, rotator);
  }
  {
    MemoryReservation filler;
    leave(filler, kQrBytes + 512);
    ASSERT_EQ(
        0, OpqRotator::create_for_training(
               kDim, &rotator, 42, zvec::ailego::AllocationBudget::kWorkspace));
  }
  const size_t resident = pool.external_used();
  EXPECT_GE(resident, before + kMatrixBytes);
  EXPECT_LT(resident, before + kMatrixBytes + 1024);

  // The exact rotation swaps adjacent coordinates.
  std::vector<float> x(kRows * kDim), y(kRows * kDim);
  for (size_t row = 0; row < kRows; ++row) {
    x[row * kDim + row % kDim] = 1.0f;
    y[row * kDim + ((row % kDim) ^ 1)] = 1.0f;
  }
  size_t reads = 0;
  auto read = [&](size_t first, size_t count, float *ox, float *oy) {
    ++reads;
    std::copy_n(x.data() + first * kDim, count * kDim, ox);
    std::copy_n(y.data() + first * kDim, count * kDim, oy);
    return 0;
  };
  std::string initial, after;
  ASSERT_EQ(0, rotator->serialize(&initial));
  {
    MemoryReservation filler;
    leave(filler, kSolverBytes - 64);
    EXPECT_EQ(IndexError_NoMemory, rotator->fit_rows(kRows, read));
    EXPECT_EQ(0u, reads);
    EXPECT_EQ(IndexError_NoMemory, rotator->fit(x.data(), y.data(), kRows));
  }
  ASSERT_EQ(0, rotator->serialize(&after));
  EXPECT_EQ(initial, after);
  EXPECT_EQ(IndexError_NoMemory,
            zvec::turbo::OpqRotatorTestAccess::FitRowsWithWritebackHook(
                *rotator, kRows, read, [](size_t block) {
                  if (block == 1) throw std::bad_alloc();
                }));
  ASSERT_EQ(0, rotator->serialize(&after));
  EXPECT_EQ(initial, after);

  // Both APIs must fit below the cost of five square double matrices.
  constexpr size_t kHeadroom = kSolverBytes + 64 * 1024;
  static_assert(kHeadroom < 5 * kDim * kDim * sizeof(double));
  for (bool tiled : {true, false}) {
    SCOPED_TRACE(tiled);
    MemoryReservation filler;
    leave(filler, kHeadroom);
    if (tiled) {
      reads = 0;
      ASSERT_EQ(0, rotator->fit_rows(kRows, read));
      EXPECT_GT(reads, 1u);
    } else {
      // Require the second fit to replace the first rotation with identity.
      y = x;
      ASSERT_EQ(0, rotator->fit(x.data(), y.data(), kRows));
    }
    std::vector<float> result(kDim);
    for (size_t row = 0; row < kDim; ++row) {
      rotator->apply(x.data() + row * kDim, result.data());
      for (size_t d = 0; d < kDim; ++d)
        ASSERT_NEAR(y[row * kDim + d], result[d], 1e-5f);
    }
  }
  EXPECT_EQ(resident, pool.external_used());
}

// Dense GEMV equivalence: the ISA kernels must match the scalar kernel
// element-wise for any square matrix (orthogonality is irrelevant to the
// kernel math).  Dimensions span SIMD lane boundaries and odd tails.
static void check_opq_kernels_match_scalar(CpuArchType arch) {
  const auto simd = zvec::turbo::get_rotator_kernels(RotateType::kOpq, arch);
  const auto scalar =
      zvec::turbo::get_rotator_kernels(RotateType::kOpq, CpuArchType::kScalar);
  ASSERT_TRUE(simd.rotate && simd.unrotate);
  ASSERT_TRUE(scalar.rotate && scalar.unrotate);
  if (simd.rotate == scalar.rotate) {
    GTEST_SKIP() << "No ISA-specific OPQ kernel selected for this CPU";
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t dims[] = {1, 7, 8, 31, 32, 33, 63, 64, 65, 128, 960, 963};
  for (const size_t dim : dims) {
    SCOPED_TRACE(testing::Message() << "dim=" << dim);
    std::vector<float> matrix(dim * dim);
    std::vector<float> x(dim);
    for (auto &v : matrix) v = dist(rng);
    for (auto &v : x) v = dist(rng);

    std::vector<float> expected(dim), got(dim);

    scalar.rotate(x.data(), expected.data(), dim, dim, matrix.data());
    simd.rotate(x.data(), got.data(), dim, dim, matrix.data());
    for (size_t r = 0; r < dim; ++r) {
      EXPECT_NEAR(expected[r], got[r], 1e-2f) << "rotate row " << r;
    }

    scalar.unrotate(x.data(), expected.data(), dim, dim, matrix.data());
    simd.unrotate(x.data(), got.data(), dim, dim, matrix.data());
    for (size_t r = 0; r < dim; ++r) {
      EXPECT_NEAR(expected[r], got[r], 1e-2f) << "unrotate row " << r;
    }
  }
}

TEST(OpqRotateKernels, InterleavedQueriesMatchIndividualRotations) {
  using zvec::turbo::OpqRotator;
  constexpr size_t width = OpqRotator::kTile;
  std::mt19937 random(92);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (size_t dim : {7u, 8u, 16u, 17u, 128u}) {
    SCOPED_TRACE(dim);
    auto opq = OpqRotator::create(dim);
    ASSERT_NE(nullptr, opq);
    std::vector<float> tile(dim * width), result(tile.size());
    std::vector<float> row(dim), expected(dim);
    for (auto &v : tile) v = value(random);
    opq->apply_tile(tile.data(), result.data());
    for (size_t i = 0; i < width; ++i) {
      for (size_t j = 0; j < dim; ++j) row[j] = tile[j * width + i];
      opq->apply(row.data(), expected.data());
      for (size_t j = 0; j < dim; ++j) {
#if defined(AILEGO_ARM64_NEON)
        // Residual PQ uses tiles for these dimensions in filtered searches.
        if (dim % 16 == 0) {
          EXPECT_EQ(expected[j], result[i * dim + j]);
          continue;
        }
#endif
        EXPECT_NEAR(expected[j], result[i * dim + j], 1e-5f);
      }
    }
  }
}

TEST(OpqRotateKernels, Avx2MatchesScalar) {
  check_opq_kernels_match_scalar(CpuArchType::kAVX2);
}

TEST(OpqRotateKernels, Avx512MatchesScalar) {
  check_opq_kernels_match_scalar(CpuArchType::kAVX512);
}

// Round trip through the dispatched kernels: unrotate(rotate(x)) == x, which
// also catches a transposed-matrix mix-up between the two directions.
TEST(OpqRotateKernels, RoundTripIsIdentityOnAutoDispatch) {
  const auto kernels =
      zvec::turbo::get_rotator_kernels(RotateType::kOpq, CpuArchType::kAuto);
  ASSERT_TRUE(kernels.rotate && kernels.unrotate);

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t dim = 960;
  // Random orthogonal matrix via Gram-Schmidt on random rows.
  std::vector<float> matrix(dim * dim);
  for (auto &v : matrix) v = dist(rng);
  for (size_t r = 0; r < dim; ++r) {
    float *row = matrix.data() + r * dim;
    for (size_t p = 0; p < r; ++p) {
      const float *prev = matrix.data() + p * dim;
      float dot = 0.0f;
      for (size_t c = 0; c < dim; ++c) dot += row[c] * prev[c];
      for (size_t c = 0; c < dim; ++c) row[c] -= dot * prev[c];
    }
    float norm = 0.0f;
    for (size_t c = 0; c < dim; ++c) norm += row[c] * row[c];
    norm = std::sqrt(norm);
    for (size_t c = 0; c < dim; ++c) row[c] /= norm;
  }

  std::vector<float> x(dim), rotated(dim), back(dim);
  for (auto &v : x) v = dist(rng);

  kernels.rotate(x.data(), rotated.data(), dim, dim, matrix.data());
  kernels.unrotate(rotated.data(), back.data(), dim, dim, matrix.data());
  for (size_t r = 0; r < dim; ++r) {
    EXPECT_NEAR(x[r], back[r], 1e-3f) << "row " << r;
  }
}

}  // namespace
