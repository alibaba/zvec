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

#include "pq_opq.h"
#include <turbo/preprocessor/opq_rotator/opq_rotator.h>
#include <zvec/ailego/logger/logger.h>

namespace zvec {
namespace turbo {

int PqOpq::configure(uint32_t dim, DataType data_type,
                     const ailego::Params &params) {
  preprocessor_.reset();
  rotation_dim_ = 0;
  std::string type;
  params.get("rotate_type", &type);
  if (type.empty() || type == "none") return 0;
  if (type != "opq" || data_type != DataType::kFp32) return kErrUnsupported;

  params.get("opq_iter", &opq_iter_);
  params.get("opq_pq_iter", &opq_pq_iter_);
  if (opq_iter_ == 0 || opq_pq_iter_ == 0) return kErrInvalidArgument;
  if (dim > static_cast<uint32_t>(std::numeric_limits<int>::max()))
    return kErrInvalidArgument;
  rotation_dim_ = static_cast<int>(dim);
  return 0;
}

int PqOpq::initialize_rotation() {
  if (!rotation_dim_) return 0;
  return OpqRotator::create_for_training(rotation_dim_, &preprocessor_, 42,
                                         budget_);
}

PqOpq PqOpq::make_training_copy(ailego::AllocationBudget budget) const {
  PqOpq result = *this;
  result.budget_ = budget;
  if (enabled()) result.preprocessor_ = preprocessor_->clone(budget);
  return result;
}

bool PqOpq::converged(const char *name, uint32_t iteration, float mse,
                      float previous) const {
  LOG_INFO("%s OPQ round %u/%u: reconstruction mse=%f", name, iteration + 1,
           opq_iter_, mse);
  return iteration > 0 &&
         (mse >= previous || previous - mse <= previous * kMinImprovement);
}

int PqOpq::train(void *data, size_t num, const char *name,
                 const TrainCodebook &train_codebook,
                 const Reconstruct &reconstruct) {
  if (!enabled() || num == 0) return 0;
  float *rotated = reinterpret_cast<float *>(data);
  const size_t total = num * static_cast<size_t>(preprocessor_->in_dim());
  ailego::ConditionalBudgetedAllocator<float> alloc(budget_);
  ailego::ConditionalBudgetedVector<float> x(rotated, rotated + total, alloc);
  ailego::ConditionalBudgetedVector<float> x_hat(total, alloc);
  float prev_mse = 0.0f;

  for (uint32_t it = 0; it < opq_iter_; ++it) {
    rotate_batch(x.data(), num, rotated);
    if (int ret = train_codebook(opq_pq_iter_); ret != 0) return ret;
    float mse = reconstruct(rotated, num, x_hat.data());
    if (converged(name, it, mse, prev_mse)) break;
    prev_mse = mse;
    if (int ret = preprocessor_->fit(x.data(), x_hat.data(), num); ret != 0)
      return ret;
  }

  // The final PQ codebook must be trained using the final rotation.
  rotate_batch(x.data(), num, rotated);
  return 0;
}

void PqOpq::rotate_batch(const float *input, size_t num, float *output) const {
  const size_t dim = static_cast<size_t>(preprocessor_->in_dim());
  for (size_t i = 0; i < num; ++i) {
    rotate(input + i * dim, output + i * dim);
  }
}

int PqOpq::train_rows(size_t num, const char *name,
                      const ReadRows &read_original,
                      const WriteRows &write_rotated,
                      const TrainCodebook &train_codebook,
                      const ReconstructSum &reconstruct,
                      const ReadRows &read_reconstruction,
                      const WriteRows &write_reconstruction) try {
  if (!enabled() || num == 0) return 0;
  if (!read_original || !write_rotated || !train_codebook || !reconstruct ||
      !read_reconstruction || !write_reconstruction)
    return kErrInvalidArgument;
  const size_t dim = preprocessor_->in_dim();
  if (num > std::numeric_limits<size_t>::max() / sizeof(float) / dim)
    return kErrInvalidArgument;
  int ret = 0;
  const size_t row_bytes = dim * sizeof(float);
  const size_t tile =
      TrainingTileRows(std::min<size_t>(num, 1024), row_bytes, 3);
  using Workspace = std::vector<float, ailego::BudgetedAllocator<float>>;
  auto publish_rotation = [&]() -> int {
    Workspace original(tile * dim), rotated(original.size());
    for (size_t first = 0; first < num; first += tile) {
      const size_t count = std::min(tile, num - first);
      int status = read_original(first, count, original.data());
      if (status != 0) return status;
      rotate_batch(original.data(), count, rotated.data());
      status = write_rotated(first, count, rotated.data());
      if (status != 0) return status;
    }
    return 0;
  };
  float previous = 0.0f;
  for (uint32_t iter = 0; iter < opq_iter_; ++iter) {
    ret = publish_rotation();
    if (ret != 0) return ret;
    ret = train_codebook(opq_pq_iter_);
    if (ret != 0) return ret;
    double error = 0.0;
    {
      // These row tiles are only needed while reconstructing. Codebook
      // training and the rotation solver own separate scratch and I/O pages.
      Workspace original(tile * dim), rotated(original.size()),
          reconstructed(original.size());
      for (size_t first = 0; first < num; first += tile) {
        const size_t count = std::min(tile, num - first);
        ret = read_original(first, count, original.data());
        if (ret != 0) return ret;
        rotate_batch(original.data(), count, rotated.data());
        error += reconstruct(rotated.data(), count, reconstructed.data());
        ret = write_reconstruction(first, count, reconstructed.data());
        if (ret != 0) return ret;
      }
    }
    const float mse = static_cast<float>(error / num);
    if (converged(name, iter, mse, previous)) break;
    previous = mse;
    ret = preprocessor_->fit_rows(num, [&](size_t first, size_t count, float *x,
                                           float *x_hat) {
      int status = read_original(first, count, x);
      return status != 0 ? status : read_reconstruction(first, count, x_hat);
    });
    if (ret != 0) return ret;
  }
  return publish_rotation();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
}

void PqOpq::rotate(const float *input, float *output) const {
  preprocessor_->apply(input, output);
}

void PqOpq::rotate_inverse(const float *input, float *output) const {
  preprocessor_->apply_inverse(input, output);
}

int PqOpq::serialize(std::string *out) const {
  if (!out) return kErrInvalidArgument;
  out->clear();
  return enabled() ? preprocessor_->serialize(out) : 0;
}

int PqOpq::deserialize(uint8_t type, uint32_t dim, const void *data,
                       size_t len) {
  if (type == 0) {
    preprocessor_.reset();
    return 0;
  }
  if (type != static_cast<uint8_t>(RotateType::kOpq)) return kErrUnsupported;
  if (len == 0) return kErrInvalidArgument;
  int ret = OpqRotator::from_serialized(data, len, &preprocessor_, budget_);
  if (ret != 0) return ret;
  if (!preprocessor_ || preprocessor_->in_dim() != static_cast<int>(dim)) {
    preprocessor_.reset();
    return kErrInvalidArgument;
  }
  return 0;
}

}  // namespace turbo
}  // namespace zvec
