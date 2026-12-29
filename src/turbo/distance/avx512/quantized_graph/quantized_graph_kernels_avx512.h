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

#include <turbo/quantized_graph/quantized_graph_kernels.h>

namespace zvec::turbo::avx512 {

decltype(::zvec::turbo::quantized_graph_h8_lut) quantized_graph_h8_lut;
decltype(::zvec::turbo::quantized_graph_rank_project)
    quantized_graph_rank_project;
decltype(::zvec::turbo::quantized_graph_rank_dot) quantized_graph_rank_dot;
decltype(::zvec::turbo::quantized_graph_block_mean_distance)
    quantized_graph_block_mean_distance;
decltype(::zvec::turbo::quantized_graph_block_lut) quantized_graph_block_lut;
decltype(::zvec::turbo::quantized_graph_lut_build) quantized_graph_lut_build;
decltype(::zvec::turbo::quantized_graph_hadamard) quantized_graph_hadamard;
decltype(::zvec::turbo::quantized_graph_hadamard768)
    quantized_graph_hadamard768;
decltype(::zvec::turbo::quantized_graph_mul) quantized_graph_mul;
decltype(::zvec::turbo::quantized_graph_scan) quantized_graph_scan;

}  // namespace zvec::turbo::avx512
