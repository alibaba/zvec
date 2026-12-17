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
#include <vector>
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

bool ComputeSolverBytes(size_t width, size_t *out) {
  constexpr size_t kMaxDoubles =
      std::numeric_limits<size_t>::max() / sizeof(double);
  if (width == 0 || width > kMaxDoubles ||
      width > (kMaxDoubles - width) / 4 / width) {
    return false;
  }
  *out = (4 * width * width + width) * sizeof(double);
  return true;
}

}  // namespace

void OpqRotator::accumulate_covariance(void *matrix, const float *x,
                                       const float *x_hat, size_t count) const {
  auto &m = *static_cast<Eigen::MatrixXd *>(matrix);
  const Eigen::Index dim = static_cast<Eigen::Index>(dim_);
  const size_t width = static_cast<size_t>(dim_);
  if (width <= 3) {
    for (size_t row = 0; row < count; ++row) {
      const float *xr = x + row * width;
      const float *xhr = x_hat + row * width;
      for (size_t i = 0; i < width; ++i) {
        const double xi = static_cast<double>(xr[i]);
        for (size_t j = 0; j < width; ++j) {
          m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +=
              xi * static_cast<double>(xhr[j]);
        }
      }
    }
    return;
  }
  const size_t accum_tile = std::max<size_t>(1, width / 2);
  for (size_t sub = 0; sub < count; sub += accum_tile) {
    const size_t sub_count = std::min(accum_tile, count - sub);
    ConstRowMajorMap xb(x + sub * width, static_cast<Eigen::Index>(sub_count),
                        dim);
    ConstRowMajorMap xhb(x_hat + sub * width,
                         static_cast<Eigen::Index>(sub_count), dim);
    m.noalias() += xb.cast<double>().transpose() * xhb.cast<double>();
  }
}

void OpqRotator::solve_and_commit_rotation(
    void *matrix, const std::function<void(size_t)> &on_writeback_block) {
  auto &m = *static_cast<Eigen::MatrixXd *>(matrix);
  const size_t width = static_cast<size_t>(dim_);
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      m, Eigen::ComputeFullU | Eigen::ComputeFullV);
  // Release M before building the float candidate matrix so peak payload stays
  // within (4 * d^2 + d) * sizeof(double) while preserving matrix_ on failure.
  m.resize(0, 0);
  std::vector<float> candidate(width * width);
  const auto &u = svd.matrixU();
  const auto &v = svd.matrixV();
  if (width <= 4) {
    for (size_t i = 0; i < width; ++i) {
      if (on_writeback_block) on_writeback_block(i);
      for (size_t j = 0; j < width; ++j) {
        double sum = 0.0;
        for (size_t k = 0; k < width; ++k) {
          sum += v(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(k)) *
                 u(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(k));
        }
        candidate[i * width + j] = static_cast<float>(sum);
      }
    }
  } else {
    const size_t block_size = std::min<size_t>(64, width / 5);
    Eigen::MatrixXd block(static_cast<Eigen::Index>(block_size),
                          static_cast<Eigen::Index>(block_size));
    size_t block_index = 0;
    for (size_t i = 0; i < width; i += block_size) {
      const size_t ib = std::min(block_size, width - i);
      for (size_t j = 0; j < width; j += block_size) {
        if (on_writeback_block) on_writeback_block(block_index++);
        const size_t jb = std::min(block_size, width - j);
        block
            .topLeftCorner(static_cast<Eigen::Index>(ib),
                           static_cast<Eigen::Index>(jb))
            .noalias() = v.middleRows(static_cast<Eigen::Index>(i),
                                      static_cast<Eigen::Index>(ib)) *
                         u.middleRows(static_cast<Eigen::Index>(j),
                                      static_cast<Eigen::Index>(jb))
                             .transpose();
        for (size_t r = 0; r < ib; ++r) {
          float *dst = candidate.data() + (i + r) * width + j;
          for (size_t c = 0; c < jb; ++c) {
            dst[c] = static_cast<float>(block(static_cast<Eigen::Index>(r),
                                              static_cast<Eigen::Index>(c)));
          }
        }
      }
    }
  }
  std::memcpy(matrix_.data(), candidate.data(), width * width * sizeof(float));
}

int OpqRotator::fit(const float *x, const float *x_hat, size_t num) try {
  if (!x || !x_hat || num == 0 || dim_ <= 0) return kErrInvalidArgument;
  if (!budget_memory()) {
    train(x, const_cast<float *>(x_hat), num, 0);
    return 0;
  }
  const Eigen::Index dim = static_cast<Eigen::Index>(dim_);
  const size_t width = static_cast<size_t>(dim_);
  size_t solver_bytes = 0;
  if (!ComputeSolverBytes(width, &solver_bytes)) return kErrInvalidArgument;
  ailego::MemoryReservation solver_memory;
  solver_memory.add(solver_bytes);
  Eigen::MatrixXd m = Eigen::MatrixXd::Zero(dim, dim);
  const size_t block_rows = static_cast<size_t>(kAccumBlockRows);
  for (size_t first = 0; first < num; first += block_rows) {
    const size_t count = std::min(block_rows, num - first);
    accumulate_covariance(&m, x + first * width, x_hat + first * width, count);
  }
  solve_and_commit_rotation(&m, {});
  return 0;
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
    const std::function<void(size_t)> &on_writeback_block) try {
  if (!read || num == 0 || dim_ <= 0) return kErrInvalidArgument;
  const Eigen::Index dim = static_cast<Eigen::Index>(dim_);
  const size_t width = static_cast<size_t>(dim_);
  const size_t row_bytes = width * sizeof(float);
  // Reserve the resident square-matrix solver payload:
  // - Phase 1 (covariance M = X^T * X_hat): M (d^2) + bounded tile GEMM
  //   operands/packing <= 3 * d^2 doubles (scalar loop for d <= 3).
  // - Phase 2 (square JacobiSVD without QR preconditioners): M (d^2) +
  //   m_workMatrix (d^2) + U (d^2) + V (d^2) + singularValues (d).
  // - Phase 3 (atomic writeback after freeing M): m_workMatrix + U + V + S
  //   (3 * d^2 + d) + float candidate (0.5 * d^2) + tiled GEMM scratch
  //   (<= 0.44 * d^2 for b <= d/5, scalar loop for d <= 4).
  size_t solver_bytes = 0;
  if (!ComputeSolverBytes(width, &solver_bytes)) return kErrInvalidArgument;
  ailego::MemoryReservation solver_memory;
  solver_memory.add(solver_bytes);
  const size_t tile = TrainingTileRows(
      std::min<size_t>(num, static_cast<size_t>(kAccumBlockRows)), row_bytes,
      2);
  ailego::BudgetedVector<float> x(tile * width), x_hat(x.size());
  Eigen::MatrixXd m = Eigen::MatrixXd::Zero(dim, dim);
  for (size_t first = 0; first < num; first += tile) {
    const size_t count = std::min(tile, num - first);
    int ret = read(first, count, x.data(), x_hat.data());
    if (ret != 0) return ret;
    accumulate_covariance(&m, x.data(), x_hat.data(), count);
  }
  // Release row tiles before SVD allocates its internal workspace and U/V.
  ailego::BudgetedVector<float>().swap(x);
  ailego::BudgetedVector<float>().swap(x_hat);
  solve_and_commit_rotation(&m, on_writeback_block);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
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
