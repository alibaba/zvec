// Copyright 2026-present the zvec project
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

#include <zvec/core/framework/index_builder.h>
#include "quantized_graph_builder_entity.h"
#include "quantized_graph_support.h"

namespace zvec::core {

class QuantizedGraphBuilder final : public IndexBuilder {
 public:
  using Options = QuantizedGraphBuilderEntity::Options;

  using IndexBuilder::build;
  using IndexBuilder::train;
  int init(const IndexMeta &meta, const ailego::Params &params) override;
  int train(IndexThreads::Pointer, IndexHolder::Pointer holder) override;
  int build(IndexThreads::Pointer, IndexHolder::Pointer holder) override;
  int dump(const IndexDumper::Pointer &dumper) override;
  int dump(IndexStorage &storage);
  int cleanup() override;

  const Stats &stats() const override {
    return stats_;
  }

 private:
  bool compatible(const IndexHolder::Pointer &holder) const;

 private:
  Stats stats_;
  IndexMeta meta_;
  Options options_;
  QuantizedGraphBuilderEntity entity_;
  bool initialized_ = false;
};

}  // namespace zvec::core
