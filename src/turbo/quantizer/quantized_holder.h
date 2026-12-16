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

#include <memory>
#include <string>
#include <utility>
#include "core/utility/budgeted_input_policy.h"
#include "core/utility/ordinal_access_holder.h"
#include "quantizer.h"

namespace zvec {
namespace turbo {

/*! Quantized Index Holder
 *
 */
class QuantizedIndexHolder : public core::IndexHolder,
                             public core::SequentialIteratorHolder,
                             public virtual core::BudgetedInputPolicy {
 public:
  //! Constructor. The layout is taken from the quantizer, which must already
  //! be initialized (and trained, if it requires training).
  QuantizedIndexHolder(core::IndexHolder::Pointer front,
                       Quantizer::Pointer quantizer)
      : front_(std::move(front)),
        quantizer_(std::move(quantizer)),
        type_(quantizer_->meta().data_type()),
        raw_dim_(quantizer_->meta().dimension()),
        code_bytes_(quantizer_->quantized_datapoint_vector_length()) {}

  //! Retrieve count of elements in holder (-1 indicates unknown)
  size_t count() const override {
    return front_->count();
  }

  //! Retrieve dimension (the raw, non-inflated dimension)
  size_t dimension() const override {
    return raw_dim_;
  }

  //! Retrieve type information
  core::IndexMeta::DataType data_type() const override {
    return type_;
  }

  //! Retrieve element size in bytes (the full encoded record length)
  size_t element_size() const override {
    return code_bytes_;
  }

  //! Retrieve if it can multi-pass
  bool multipass() const override {
    return front_->multipass();
  }

  bool budget_workspace() const override {
    return core::ShouldBudgetWorkspace(front_.get());
  }

  size_t iterator_workspace_bytes() const noexcept override {
    return core::HolderIteratorWorkspaceBytes(front_.get());
  }

  //! Create a new iterator
  core::IndexHolder::Iterator::Pointer create_iterator() override {
    core::IndexHolder::Iterator::Pointer iter = front_->create_iterator();
    if (!iter) {
      return core::IndexHolder::Iterator::Pointer();
    }
    return core::IndexHolder::Iterator::Pointer(
        new Iterator(quantizer_.get(), code_bytes_, std::move(iter)));
  }

  int create_sequential_iterator(
      core::IndexHolder::Iterator::Pointer *out) override {
    if (!out) return core::IndexError_InvalidArgument;
    core::IndexHolder::Iterator::Pointer iter;
    const int ret = core::CreateHolderIterator(front_.get(), &iter);
    if (ret != 0) return ret;
    try {
      *out = core::IndexHolder::Iterator::Pointer(
          new Iterator(quantizer_.get(), code_bytes_, std::move(iter)));
      return 0;
    } catch (const std::bad_alloc &) {
      return core::IndexError_NoMemory;
    }
  }

 private:
  class Iterator : public core::IndexHolder::Iterator {
   public:
    Iterator(const Quantizer *quantizer, size_t code_bytes,
             core::IndexHolder::Iterator::Pointer &&iter)
        : quantizer_(quantizer), front_iter_(std::move(iter)) {
      buffer_.resize(code_bytes, 0);
      this->quantize_record();
    }

    const void *data() const override {
      return buffer_.data();
    }

    bool is_valid() const override {
      return status_ == 0 && front_iter_->is_valid();
    }

    int status() const override {
      return status_ != 0 ? status_ : front_iter_->status();
    }

    uint64_t key() const override {
      return front_iter_->key();
    }

    void next() override {
      front_iter_->next();
      this->quantize_record();
    }

   private:
    void quantize_record() {
      if (!this->is_valid()) {
        return;
      }
      const void *src = front_iter_->data();
      status_ = front_iter_->status();
      if (!src || status_ != 0) {
        if (status_ == 0) status_ = core::IndexError_ReadData;
        return;
      }
      quantizer_->quantize_data(src, &buffer_[0]);
    }

    const Quantizer *quantizer_{nullptr};
    core::IndexHolder::Iterator::Pointer front_iter_{};
    std::string buffer_{};
    int status_{0};
  };

  core::IndexHolder::Pointer front_{};
  Quantizer::Pointer quantizer_{};
  core::IndexMeta::DataType type_{core::IndexMeta::DataType::DT_UNDEFINED};
  size_t raw_dim_{0};
  size_t code_bytes_{0};
};

}  // namespace turbo
}  // namespace zvec
