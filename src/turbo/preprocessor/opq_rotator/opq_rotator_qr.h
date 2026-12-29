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
#include <random>
#include <rabitqlib/third/Eigen/Dense>

namespace zvec {
namespace turbo {

//! Generates a random orthogonal dim x dim matrix (Q factor of a Gaussian
//! Householder QR) directly into |out| (RowMajor) using caller-provided
//! scratch buffers (|qr_buf| of dim*dim floats, |h_coeffs| of dim floats,
//! |temp| of dim floats) with zero Eigen heap allocations.
//! Populates the Gaussian matrix in row-major order into a ColMajor QR buffer
//! so each Householder column is contiguous while matching the historical seed
//! stream.
inline void GenerateRandomOrthogonalMatrixInPlace(float *out, float *qr_buf,
                                                  float *h_coeffs, float *temp,
                                                  int dim, uint64_t seed) {
  using RowMajorMatrix =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ColMajorMatrix =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

  std::mt19937_64 gen(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  Eigen::Map<ColMajorMatrix> qr_mat(qr_buf, dim, dim);
  for (Eigen::Index r = 0; r < dim; ++r) {
    for (Eigen::Index c = 0; c < dim; ++c) {
      qr_mat(r, c) = dist(gen);
    }
  }

  Eigen::Map<Eigen::VectorXf> h_vec(h_coeffs, dim);
  Eigen::internal::householder_qr_inplace_unblocked(qr_mat, h_vec, temp);

  Eigen::Map<RowMajorMatrix> q_mat(out, dim, dim);
  q_mat.setIdentity();
  for (Eigen::Index k = dim - 1; k >= 0; --k) {
    const Eigen::Index remaining = dim - k;
    q_mat.bottomRightCorner(remaining, remaining)
        .applyHouseholderOnTheLeft(qr_mat.col(k).tail(remaining - 1),
                                   h_vec.coeff(k), temp);
  }
}

}  // namespace turbo
}  // namespace zvec
