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
#include <limits>
#include <vector>
#include <ailego/pattern/defer.h>
#include <core/quantizer/quantizer_params.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/interface/index_param.h>
#include <zvec/turbo/turbo.h>
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "../metric/metric_params.h"

namespace zvec {
namespace core {

/*! Converter for Uniform Uint7 Quantization (Global Scale)
 *
 * Unlike IntegerStreamingConverter which uses per-vector scale/bias,
 * this converter computes a single global scale/bias from the entire dataset.
 * All vectors share the same quantization parameters, enabling direct int8
 * L2 distance computation without per-vector reconstruction.
 */
class UniformUint7Converter : public IndexConverter {
 public:
  //! Constructor.
  //! `dst_type` is required by the INDEX_FACTORY_REGISTER_CONVERTER_ALIAS
  //! macro signature but is unused here: the output type is always
  //! IndexMeta::DataType::DT_INT8, hard-coded in init().
  UniformUint7Converter(IndexMeta::DataType /*dst_type*/) {}

  //! Destructor
  ~UniformUint7Converter() override = default;

  //! Initialize Converter
  int init(const IndexMeta &index_meta, const ailego::Params &params) override {
    meta_ = index_meta;
    original_dimension_ = index_meta.dimension();
    scale_ = 0.0f;
    bias_ = 0.0f;
    holder_.reset();

    // Reset stats so a re-init() call does not leak counters from a
    // previous lifecycle.
    *stats_.mutable_trained_count() = 0;
    *stats_.mutable_transformed_count() = 0;

    if (original_dimension_ == 0 || original_dimension_ > MAX_DIMENSION) {
      LOG_ERROR("UniformUint7Converter: dimension=%zu must be in [1, %d]",
                original_dimension_, MAX_DIMENSION);
      return IndexError_InvalidArgument;
    }

    // Store converter info in meta
    meta_.set_converter("UniformUint7Converter", 0, params);

    // Set data type to INT8, dimension stays the same (no per-vector extras)
    meta_.set_meta(IndexMeta::DataType::DT_INT8, original_dimension_);

    // Set metric to our direct int8 L2 metric
    ailego::Params metric_params;
    metric_params.set(UNIFORM_UINT7_METRIC_ORIGIN_METRIC_NAME,
                      index_meta.metric_name());
    meta_.set_metric("UniformUint7", 0, metric_params);

    const bool has_scale = params.get(UNIFORM_UINT7_REFORMER_SCALE, &scale_);
    const bool has_bias = params.get(UNIFORM_UINT7_REFORMER_BIAS, &bias_);
    if (has_scale != has_bias ||
        (has_scale &&
         (!std::isfinite(scale_) || scale_ <= 0.0f || !std::isfinite(bias_)))) {
      LOG_ERROR("UniformUint7Converter: invalid scale/bias params");
      return IndexError_InvalidArgument;
    }

    if (has_scale) {
      ailego::Params reformer_params;
      reformer_params.set(UNIFORM_UINT7_REFORMER_SCALE, scale_);
      reformer_params.set(UNIFORM_UINT7_REFORMER_BIAS, bias_);
      meta_.set_reformer("UniformUint7Reformer", 0, reformer_params);
    }

    return 0;
  }

  //! Cleanup Converter
  int cleanup() override {
    *stats_.mutable_trained_count() = 0;
    *stats_.mutable_transformed_count() = 0;
    holder_.reset();
    scale_ = 0.0f;
    bias_ = 0.0f;
    return 0;
  }

  //! Train: compute global min/max and derive scale/bias
  int train(IndexHolder::Pointer holder) override {
    if (!holder) {
      LOG_ERROR("UniformUint7Converter: null holder in train");
      return IndexError_InvalidArgument;
    }
    if (holder->data_type() != IndexMeta::DataType::DT_FP32 ||
        holder->dimension() != original_dimension_) {
      return IndexError_Mismatch;
    }

    ailego::ElapsedTime timer;
    AILEGO_DEFER([&]() { stats_.set_trained_costtime(timer.milli_seconds()); });
    size_t trained_count = 0;

    float global_min = std::numeric_limits<float>::max();
    float global_max = std::numeric_limits<float>::lowest();

    IndexHolder::Iterator::Pointer iter;
    if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
        iter_ret != 0) {
      LOG_ERROR("UniformUint7Converter: failed to create iterator, ret=%d",
                iter_ret);
      return iter_ret;
    }

    bool all_integer = true;
    for (; iter->is_valid(); iter->next()) {
      const auto *vec = static_cast<const float *>(iter->data());
      if (const int ret = iter->status(); ret != 0) return ret;
      if (!vec) return IndexError_ReadData;
      for (size_t i = 0; i < original_dimension_; ++i) {
        float v = vec[i];
        if (!std::isfinite(v)) {
          LOG_ERROR(
              "UniformUint7Converter: non-finite value in training "
              "set (record_idx=%zu, dim_idx=%zu, value=%f)",
              trained_count, i, v);
          return IndexError_InvalidArgument;
        }
        global_min = std::min(global_min, v);
        global_max = std::max(global_max, v);
        if (all_integer && std::floor(v) != v) {
          all_integer = false;
        }
      }
      ++trained_count;
    }

    if (const int ret = iter->status(); ret != 0) return ret;

    // Reject empty training set: scale/bias would be undefined and would
    // silently produce all-clipped int8 vectors at search time.
    if (trained_count == 0) {
      LOG_ERROR("UniformUint7Converter: empty training set");
      return IndexError_InvalidArgument;
    }

    // Compute global scale and bias:
    //   forward:
    //     int8 = clip(round-to-nearest-even(float * scale + bias), 0, 127)
    //   inverse:  float ≈ (int8 - bias) / scale
    //
    // Values are mapped to [0, 127] to enable the VNNI abs trick in the
    // distance kernel (sub_epi8 + abs_epi8 + vpdpbusd), which requires
    // max |diff| ≤ 127 to avoid int8 overflow.
    //
    // Lossless integer fast-path: when all training values are integers and
    // the dynamic range fits within 127, we use scale=1 for exact mapping.
    constexpr float epsilon = std::numeric_limits<float>::epsilon();
    const float range = global_max - global_min;
    if (!std::isfinite(range)) {
      LOG_ERROR("UniformUint7Converter: non-finite training range");
      return IndexError_InvalidArgument;
    }
    stats_.set_trained_count(trained_count);
    if (all_integer && range <= 127.0f) {
      scale_ = 1.0f;
      bias_ = -global_min;  // global_min is integer — maps to 0
    } else {
      scale_ = 127.0f / std::max(range, epsilon);
      bias_ = -global_min * scale_;
    }

    LOG_INFO(
        "UniformUint7Converter train done: costtime %zums, "
        "global_min=%f, global_max=%f, scale=%f, bias=%f",
        (size_t)timer.milli_seconds(), global_min, global_max, scale_, bias_);

    // Now configure the reformer with the computed scale/bias
    ailego::Params reformer_params;
    reformer_params.set(UNIFORM_UINT7_REFORMER_SCALE, scale_);
    reformer_params.set(UNIFORM_UINT7_REFORMER_BIAS, bias_);
    meta_.set_reformer("UniformUint7Reformer", 0, reformer_params);

    // Publish scale/bias through converter params so IndexMeta can carry them.
    ailego::Params conv_params = meta_.converter_params();
    conv_params.set(UNIFORM_UINT7_REFORMER_SCALE, scale_);
    conv_params.set(UNIFORM_UINT7_REFORMER_BIAS, bias_);
    meta_.set_converter(meta_.converter_name(), meta_.converter_revision(),
                        conv_params);

    return 0;
  }

  //! Transform: wrap holder to produce quantized int8 data
  int transform(IndexHolder::Pointer holder) override {
    if (!holder || holder->data_type() != IndexMeta::DataType::DT_FP32 ||
        holder->dimension() != original_dimension_ || !std::isfinite(scale_) ||
        scale_ <= 0.0f || !std::isfinite(bias_)) {
      return IndexError_Mismatch;
    }

    *stats_.mutable_transformed_count() += holder->count();
    holder_ = std::make_shared<UniformUint7Holder>(holder, original_dimension_,
                                                   scale_, bias_);
    return 0;
  }

  //! Dump index into storage
  int dump(const IndexDumper::Pointer &dumper) override {
    (void)dumper;
    return 0;
  }

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  //! Retrieve a holder as result
  IndexHolder::Pointer result() const override {
    return holder_;
  }

  //! Retrieve Index Meta
  const IndexMeta &meta() const override {
    return meta_;
  }

 private:
  //! IndexHolder that applies uniform uint7 quantization on-the-fly
  class UniformUint7Holder : public IndexHolder,
                             public SequentialIteratorHolder,
                             public virtual BudgetedInputPolicy {
   public:
    class Iterator : public IndexHolder::Iterator {
     public:
      Iterator(const UniformUint7Holder *owner,
               IndexHolder::Iterator::Pointer &&iter)
          : owner_(owner),
            buffer_(owner->dimension(), 0),
            front_iter_(std::move(iter)) {
        this->encode_record();
      }

      ~Iterator() override = default;

      const void *data() const override {
        return buffer_.data();
      }

      bool is_valid() const override {
        return this->status() == 0 && front_iter_->is_valid();
      }

      int status() const override {
        return status_ != 0 ? status_ : front_iter_->status();
      }

      uint64_t key() const override {
        return front_iter_->key();
      }

      void next() override {
        front_iter_->next();
        this->encode_record();
      }

     private:
      void encode_record() {
        if (!this->is_valid()) {
          return;
        }
        const float *vec = reinterpret_cast<const float *>(front_iter_->data());
        status_ = front_iter_->status();
        if (vec == nullptr || status_ != 0) {
          if (status_ == 0) status_ = IndexError_Runtime;
          return;
        }
        int8_t *out = buffer_.data();
        const float scale = owner_->scale_;
        const float bias = owner_->bias_;
        const size_t dim = owner_->original_dim_;

        if (owner_->quantize_func_ != nullptr) {
          owner_->quantize_func_(vec, dim, scale, bias, out);
          return;
        }
        for (size_t i = 0; i < dim; ++i) {
          // Match _mm512_cvtps_epi32 used by the SIMD kernel under the
          // default floating-point rounding mode.
          float v = std::nearbyint(vec[i] * scale + bias);
          v = std::max(0.0f, std::min(127.0f, v));
          out[i] = static_cast<int8_t>(v);
        }
      }

      const UniformUint7Holder *owner_{nullptr};
      std::vector<int8_t> buffer_{};
      IndexHolder::Iterator::Pointer front_iter_{};
      int status_{0};
    };

    UniformUint7Holder(IndexHolder::Pointer front, size_t original_dim,
                       float scale, float bias)
        : front_(std::move(front)),
          original_dim_(original_dim),
          scale_(scale),
          bias_(bias),
          quantize_func_(
              turbo::get_uniform_quantize_func(turbo::DataType::kUint7)) {}

    size_t count() const override {
      return front_->count();
    }

    bool budget_workspace() const override {
      return ShouldBudgetWorkspace(front_.get());
    }

    size_t iterator_workspace_bytes() const noexcept override {
      return HolderIteratorWorkspaceBytes(front_.get());
    }

    size_t dimension() const override {
      return original_dim_;
    }

    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_INT8;
    }

    size_t element_size() const override {
      return IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                      original_dim_);
    }

    bool multipass() const override {
      return front_->multipass();
    }

    IndexHolder::Iterator::Pointer create_iterator() override {
      auto iter = front_->create_iterator();
      return iter ? IndexHolder::Iterator::Pointer(
                        new UniformUint7Holder::Iterator(this, std::move(iter)))
                  : IndexHolder::Iterator::Pointer();
    }

    int create_sequential_iterator(
        IndexHolder::Iterator::Pointer *out) override {
      if (!out) return IndexError_InvalidArgument;
      IndexHolder::Iterator::Pointer iter;
      const int ret = CreateHolderIterator(front_.get(), &iter);
      if (ret != 0) return ret;
      try {
        *out = IndexHolder::Iterator::Pointer(
            new UniformUint7Holder::Iterator(this, std::move(iter)));
        return 0;
      } catch (const std::bad_alloc &) {
        return IndexError_NoMemory;
      }
    }

   private:
    IndexHolder::Pointer front_{};
    size_t original_dim_{0};
    float scale_{0.0f};
    float bias_{0.0f};
    //! Resolved once at Holder construction; nullptr → use scalar fallback.
    turbo::UniformQuantizeFunc quantize_func_{nullptr};
  };

  //! Members
  IndexMeta meta_{};
  Stats stats_{};
  IndexHolder::Pointer holder_{};
  size_t original_dimension_{0};
  float scale_{0.0f};
  float bias_{0.0f};
};

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(UniformUint7Converter,
                                       UniformUint7Converter,
                                       IndexMeta::DataType::DT_INT8);

}  // namespace core
}  // namespace zvec
