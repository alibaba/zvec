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

#include "opq_rotator.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <random>
#include <zvec/ailego/internal/platform.h>
#if defined(AILEGO_ARM64_NEON)
#include <arm_neon.h>
#endif
#include <zvec/ailego/buffer/budgeted_buffer.h>
// Eigen stays inside this translation unit (baseline ISA flags) to avoid the
// ODR hazard described in src/core/quantizer/rotator/matrix_rotator.cc.
// Keep Eigen preprocessor macros identical to other production TUs that
// include Eigen via rabitqlib (e.g. rabitq_converter/reformer).
#include <rabitqlib/third/Eigen/Dense>
#include "opq_rotator_qr.h"

namespace zvec {
namespace turbo {

namespace {

using RowMajorMatrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstRowMajorMap = Eigen::Map<const RowMajorMatrix>;
using RowMajorMap = Eigen::Map<RowMajorMatrix>;

//! Rows per block when accumulating the cross-covariance in double; a plain
//! float GEMM over many rows loses enough precision to break orthogonality.
constexpr Eigen::Index kAccumBlockRows = 1024;

//! Random orthogonal dim x dim matrix (Q factor of a Gaussian Householder QR).
//! Keep the original Eigen path for unbudgeted training.
void random_orthogonal_matrix(float *out, int dim, uint64_t seed,
                              ailego::AllocationBudget budget) {
  if (budget == ailego::AllocationBudget::kHeap) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    RowMajorMatrix rand(dim, dim);
    for (Eigen::Index i = 0; i < rand.size(); ++i) {
      rand.data()[i] = dist(gen);
    }

    Eigen::HouseholderQR<RowMajorMatrix> qr(rand);
    RowMajorMap(out, dim, dim) = qr.householderQ();
    return;
  }
  const size_t width = static_cast<size_t>(dim);
  ailego::ConditionalBudgetedVector<float> qr_buf(
      width * width, ailego::ConditionalBudgetedAllocator<float>(budget));
  ailego::ConditionalBudgetedVector<float> h_coeffs(
      width, ailego::ConditionalBudgetedAllocator<float>(budget));
  ailego::ConditionalBudgetedVector<float> temp(
      width, ailego::ConditionalBudgetedAllocator<float>(budget));

  GenerateRandomOrthogonalMatrixInPlace(out, qr_buf.data(), h_coeffs.data(),
                                        temp.data(), dim, seed);
}

}  // namespace

OpqRotator::Pointer OpqRotator::create(int dim, uint64_t seed) {
  Pointer rotator;
  create_for_training(dim, &rotator, seed);
  return rotator;
}

int OpqRotator::create_for_training(int dim, Pointer *out, uint64_t seed,
                                    ailego::AllocationBudget budget) try {
  if (dim <= 0 || !out) return kErrInvalidArgument;
  const size_t width = static_cast<size_t>(dim);
  if (width > std::numeric_limits<size_t>::max() / sizeof(float) / width)
    return kErrInvalidArgument;

  Pointer r(new OpqRotator(budget));
  r->dim_ = dim;
  r->matrix_.resize(width * width);
  random_orthogonal_matrix(r->matrix_.data(), dim, seed, budget);
  r->kernels_ = get_rotator_kernels(RotateType::kOpq);
  *out = std::move(r);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
}

OpqRotator::Pointer OpqRotator::from_serialized(const void *data, size_t len) {
  Pointer rotator;
  from_serialized(data, len, &rotator);
  return rotator;
}

int OpqRotator::from_serialized(const void *data, size_t len, Pointer *out,
                                ailego::AllocationBudget budget) try {
  if (!out) return kErrInvalidArgument;
  Pointer rotator(new OpqRotator(budget));
  const int ret = rotator->deserialize(data, len);
  if (ret == 0) *out = std::move(rotator);
  return ret;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

// OPQ step 1: fixed codebook -> rotation matrix.  data/ctx are packed fp32
// (x, x_hat) pairs; stride must be 0.
void OpqRotator::train(const void *data, void *ctx, size_t num, size_t stride) {
  assert(data && ctx && num > 0 && dim_ > 0 && stride == 0);
  (void)stride;  // assert compiles out under NDEBUG
  const float *x = reinterpret_cast<const float *>(data);
  const float *x_hat = reinterpret_cast<const float *>(ctx);
  const Eigen::Index dim = static_cast<Eigen::Index>(dim_);
  const Eigen::Index rows = static_cast<Eigen::Index>(num);

  // M = X^T * X_hat
  Eigen::MatrixXd m = Eigen::MatrixXd::Zero(dim, dim);
  for (Eigen::Index begin = 0; begin < rows; begin += kAccumBlockRows) {
    const Eigen::Index block = std::min(kAccumBlockRows, rows - begin);
    ConstRowMajorMap xb(x + begin * dim, block, dim);
    ConstRowMajorMap xhb(x_hat + begin * dim, block, dim);
    m.noalias() += xb.cast<double>().transpose() * xhb.cast<double>();
  }

  // Orthogonal Procrustes: R = V * U^T for the SVD M = U * S * V^T.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      m, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::MatrixXd r = svd.matrixV() * svd.matrixU().transpose();

  RowMajorMap(matrix_.data(), dim, dim) = r.cast<float>();
}

namespace {

// Eigen may put both packed GEMM panels on the stack. Bound all three
// dimensions, including the reduction, so each panel is at most 8 KiB.
constexpr Eigen::Index kProductTile = 32;

template <class Left, class Right>
void AccumulateProduct(Eigen::MatrixXd &out, const Left &lhs, const Right &rhs,
                       const std::function<void(size_t)> &on_block = {}) {
  size_t block = 0;
  for (Eigen::Index i = 0; i < out.rows(); i += kProductTile) {
    const auto rows = std::min(kProductTile, out.rows() - i);
    for (Eigen::Index j = 0; j < out.cols(); j += kProductTile) {
      const auto cols = std::min(kProductTile, out.cols() - j);
      if (on_block) on_block(block++);
      auto dest = out.block(i, j, rows, cols);
      for (Eigen::Index k = 0; k < lhs.cols(); k += kProductTile) {
        const auto depth = std::min(kProductTile, lhs.cols() - k);
        dest.noalias() += lhs.block(i, k, rows, depth).template cast<double>() *
                          rhs.block(k, j, depth, cols).template cast<double>();
      }
    }
  }
}

void AccumulateCovariance(Eigen::MatrixXd &m, const float *x,
                          const float *x_hat, size_t count) {
  ConstRowMajorMap xb(x, count, m.rows()), xhb(x_hat, count, m.cols());
  AccumulateProduct(m, xb.transpose(), xhb);
}

template <class Fill>
int FitBudgeted(int dim, float *matrix, Fill fill,
                const std::function<void(size_t)> &on_block = {}) try {
  // M, SVD workspace, U, V and singular values. Allow two converted
  // operands and two packing buffers for one product tile.
  const size_t width = static_cast<size_t>(dim);
  const size_t tile = std::min<size_t>(width, kProductTile);
  // In X^T * X_hat the reduction spans samples even when dim < kProductTile.
  const size_t scratch = 4 * tile * kProductTile;
  constexpr size_t kMaxDoubles =
      std::numeric_limits<size_t>::max() / sizeof(double);
  if (width > kMaxDoubles - scratch ||
      width > (kMaxDoubles - scratch - width) / 4 / width)
    return kErrInvalidArgument;
  ailego::MemoryReservation solver_memory;
  solver_memory.add((4 * width * width + width + scratch) * sizeof(double));
  Eigen::MatrixXd m = Eigen::MatrixXd::Zero(dim, dim);
  if (int ret = fill(m); ret != 0) return ret;

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      m, Eigen::ComputeFullU | Eigen::ComputeFullV);
  // Reuse M for V * U^T. Publish only after every block succeeds.
  m.setZero();
  AccumulateProduct(m, svd.matrixV(), svd.matrixU().transpose(), on_block);
  RowMajorMap(matrix, dim, dim) = m.cast<float>();
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
}

}  // namespace

int OpqRotator::fit(const float *x, const float *x_hat, size_t num) try {
  if (!x || !x_hat || num == 0 || dim_ <= 0) return kErrInvalidArgument;
  if (!budget_memory()) {
    train(x, const_cast<float *>(x_hat), num, 0);
    return 0;
  }
  return FitBudgeted(dim_, matrix_.data(), [&](Eigen::MatrixXd &m) {
    AccumulateCovariance(m, x, x_hat, num);
    return 0;
  });
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
}

int OpqRotator::fit_rows(size_t num, const ReadPairs &read) {
  return fit_rows_impl(num, read, {});
}

int OpqRotator::fit_rows_impl(
    size_t num, const ReadPairs &read,
    const std::function<void(size_t)> &on_writeback_block) {
  if (!read || num == 0 || dim_ <= 0) return kErrInvalidArgument;
  auto fill = [&](Eigen::MatrixXd &m) {
    const size_t tile = TrainingTileRows(std::min<size_t>(num, kAccumBlockRows),
                                         dim_ * sizeof(float), 2);
    ailego::BudgetedVector<float> x(tile * dim_), x_hat(x.size());
    for (size_t first = 0; first < num; first += tile) {
      const size_t count = std::min(tile, num - first);
      int ret = read(first, count, x.data(), x_hat.data());
      if (ret != 0) return ret;
      AccumulateCovariance(m, x.data(), x_hat.data(), count);
    }
    return 0;
  };
  return FitBudgeted(dim_, matrix_.data(), fill, on_writeback_block);
}

void OpqRotator::train(const void * /*data*/, size_t /*num*/,
                       size_t /*stride*/) {
  // OPQ needs (x, x_hat) pairs, see the two-input train() overload.
}

void OpqRotator::apply(const float *in, float *out) const {
  void *ctx = const_cast<float *>(matrix_.data());
  kernels_.rotate(in, out, static_cast<size_t>(dim_), static_cast<size_t>(dim_),
                  ctx);
}

// Keep NEON multiply/add rounding consistent with scalar::opq_rotate.
#if defined(AILEGO_ARM64_NEON) && defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void OpqRotator::apply_tile(const float *in, float *out) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const size_t dim = static_cast<size_t>(dim_);
  // Accumulate each dot product in the same order as the scalar kernel.
  // Vector lanes represent independent queries, not partial reductions.
  for (size_t row = 0; row < dim; ++row) {
    const float *weights = matrix_.data() + row * dim;
    float sums[kTile]{};
#if defined(AILEGO_ARM64_NEON)
    float32x4_t acc[kTile / 4]{};
    for (size_t col = 0; col < dim; ++col) {
      const float *x = in + col * kTile;
      const auto weight = vdupq_n_f32(weights[col]);
      for (size_t i = 0; i < kTile / 4; ++i)
        acc[i] = vaddq_f32(acc[i], vmulq_f32(vld1q_f32(x + 4 * i), weight));
    }
    for (size_t i = 0; i < kTile / 4; ++i) vst1q_f32(sums + 4 * i, acc[i]);
#else
    for (size_t col = 0; col < dim; ++col)
      for (size_t i = 0; i < kTile; ++i)
        sums[i] += weights[col] * in[col * kTile + i];
#endif
    for (size_t i = 0; i < kTile; ++i) out[i * dim + row] = sums[i];
  }
}

void OpqRotator::apply_inverse(const float *in, float *out) const {
  void *ctx = const_cast<float *>(matrix_.data());
  kernels_.unrotate(in, out, static_cast<size_t>(dim_),
                    static_cast<size_t>(dim_), ctx);
}

int OpqRotator::serialize(std::string *out) const {
  return SerializeString(
      serialized_size(),
      [this](const auto &sink) { return serialize_to(sink); }, out,
      budget_memory());
}

size_t OpqRotator::serialized_size() const {
  return dim_ > 0 && !matrix_.empty()
             ? sizeof(RotatorSerHeader) +
                   static_cast<size_t>(dim_) * dim_ * sizeof(float)
             : 0;
}

int OpqRotator::serialize_to(const SerializationSink &sink) const {
  if (!sink) return kErrInvalidArgument;
  if (dim_ <= 0 || matrix_.empty()) return kErrRuntime;

  const size_t matrix_bytes = static_cast<size_t>(dim_) * dim_ * sizeof(float);
  if (matrix_bytes > std::numeric_limits<uint32_t>::max())
    return kErrInvalidArgument;

  RotatorSerHeader hdr{};
  hdr.magic = kRotatorMagic;
  hdr.version = kRotatorSerVersion;
  hdr.rotator_type = static_cast<uint16_t>(RotateType::kOpq);
  hdr.in_dim = static_cast<uint32_t>(dim_);
  hdr.out_dim = static_cast<uint32_t>(dim_);
  hdr.payload_size = static_cast<uint32_t>(matrix_bytes);
  hdr.reserved = 0;

  int ret = sink(&hdr, sizeof(hdr));
  if (ret != 0) return ret;
  return WriteSerialized(sink, matrix_.data(), matrix_bytes);
}

int OpqRotator::deserialize(const void *data, size_t len) try {
  if (!data || len < sizeof(RotatorSerHeader)) return kErrInvalidArgument;

  RotatorSerHeader hdr;
  std::memcpy(&hdr, data, sizeof(RotatorSerHeader));
  if (hdr.magic != kRotatorMagic) return kErrUnsupported;
  if (hdr.version != kRotatorSerVersion) return kErrUnsupported;
  if (static_cast<RotateType>(hdr.rotator_type) != RotateType::kOpq) {
    return kErrUnsupported;
  }
  if (hdr.in_dim == 0 ||
      hdr.in_dim > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
    return kErrInvalidArgument;
  }
  if (hdr.out_dim != hdr.in_dim) return kErrInvalidArgument;

  // Subtraction is safe: len >= sizeof(header) was checked above.
  if (hdr.payload_size > len - sizeof(RotatorSerHeader)) {
    return kErrInvalidArgument;
  }

  // apply() reads the whole matrix, so the payload must match exactly.
  const size_t width = hdr.in_dim;
  if (width > std::numeric_limits<size_t>::max() / sizeof(float) / width)
    return kErrInvalidArgument;
  const size_t elements = width * width;
  const size_t expected_bytes = elements * sizeof(float);
  if (hdr.payload_size != expected_bytes) return kErrInvalidArgument;

  // A persisted matrix is an immutable model, not a writable workspace.
  // Charge its single resident copy without requiring temporary storage.
  const void *payload =
      reinterpret_cast<const char *>(data) + sizeof(RotatorSerHeader);
  decltype(matrix_) new_matrix(elements, 0.0f, matrix_.get_allocator());
  std::memcpy(new_matrix.data(), payload, expected_bytes);
  matrix_.swap(new_matrix);
  dim_ = static_cast<int>(hdr.in_dim);
  kernels_ = get_rotator_kernels(RotateType::kOpq);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

}  // namespace turbo
}  // namespace zvec
