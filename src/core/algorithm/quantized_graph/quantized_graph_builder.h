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
#include "quantized_graph_encoding_options.h"
#include "quantized_graph_support.h"

namespace zvec::core {

class QuantizedGraphBuilder final : public IndexBuilder {
 public:
  struct Options {
    QuantizedGraphEncodingOptions encoding;
    size_t search_list_size = 400;
    size_t threads = 2;
    size_t passes = 2;
    uint32_t seed = 20261120;
    size_t router_anchors = 65536;
    size_t router_dimension = 64;
    uint64_t router_seed = 202610261259;
    ailego::Params page_params;

    bool valid() const {
      return encoding.valid() && passes > 0 && passes <= 8 && threads > 0 &&
             threads <= 256 && search_list_size >= encoding.max_neighbors &&
             search_list_size <= (1u << 20) &&
             (!router_anchors || router_dimension);
    }
  };

  static int build(std::vector<float> vectors, size_t dimension, bool cosine,
                   const Options &options, QuantizedGraphBuilderEntity &entity,
                   std::vector<uint64_t> keys = {});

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
