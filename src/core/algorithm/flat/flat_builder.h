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
#include <numeric>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_helper.h>
#include "flat_utility.h"

namespace zvec {
namespace core {

/*! Flat Builder
 */
template <size_t BATCH_SIZE>
class FlatBuilder : public IndexBuilder {
 public:
  //! Destructor
  ~FlatBuilder() override = default;

  //! Initialize the builder
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Initialize the builder with a turbo quantizer
  int init(const IndexMeta &meta, const ailego::Params &params,
           const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) override;

  //! Cleanup the builder
  int cleanup() override {
    holder_ = nullptr;
    slot_count_ = 0;
    return 0;
  }

  //! Train the data
  int train(IndexThreads::Pointer, IndexHolder::Pointer) override {
    stats_.set_trained_count(0u);
    stats_.set_trained_costtime(0u);
    return 0;
  }

  //! Train the data
  int train(const IndexTrainer::Pointer &) override {
    stats_.set_trained_count(0u);
    stats_.set_trained_costtime(0u);
    return 0;
  }

  //! Build the index
  int build(IndexThreads::Pointer, IndexHolder::Pointer holder) override;

  size_t slot_count() const override {
    return slot_count_;
  }

  //! Dump index into storage
  int dump(const IndexDumper::Pointer &dumper) override;

  //! Retrieve statistics
  const IndexBuilder::Stats &stats() const override {
    return stats_;
  }

 protected:
  using Keys = ailego::ConditionalBudgetedVector<uint64_t>;

  //! Dump index keys
  int write_keys(const Keys &keys, IndexDumper *dumper);

  //! Dump index keys mapping
  int write_mapping(const Keys &keys, IndexDumper *dumper);


 private:
  int init_impl(const IndexMeta &meta, const ailego::Params &params,
                bool verify_metric);

  IndexMeta meta_{};
  IndexBuilder::Stats stats_{};
  IndexHolder::Pointer holder_{};
  size_t slot_count_{0};
};

}  // namespace core
}  // namespace zvec
