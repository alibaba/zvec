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
#include "quantized_graph_builder.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <zvec/core/framework/index_factory.h>
#include "quantized_graph_params.h"

namespace zvec::core {

bool QuantizedGraphSupported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("fma");
}

namespace {
template <class T>
bool read_build_param(const ailego::Params &params, const std::string &key,
                      T &out) {
  const auto *value = params.hypercube().get(key);
  if constexpr (std::is_enum_v<T>) {
    return value->compatible<std::string>() &&
           QuantizedGraphEncodingOptions::parse_name(
               value->unsafe_cast<std::string>(), out);
  } else {
    const bool unsigned_int = value->compatible<unsigned char>() ||
                              value->compatible<unsigned short>() ||
                              value->compatible<unsigned int>() ||
                              value->compatible<unsigned long>() ||
                              value->compatible<unsigned long long>();
    const bool signed_int = value->compatible<signed char>() ||
                            value->compatible<short>() || value->compatible<int>() ||
                            value->compatible<long>() ||
                            value->compatible<long long>();
    if constexpr (std::is_floating_point_v<T>) {
      return (signed_int || unsigned_int || value->compatible<double>() ||
              value->compatible<float>()) && params.get(key, &out);
    } else {
      uint64_t n;
      if (signed_int) {
        int64_t i;
        if (!params.get(key, &i) || i < 0) return false;
        n = static_cast<uint64_t>(i);
      } else if (!unsigned_int || !params.get(key, &n)) {
        return false;
      }
      if (n > std::numeric_limits<T>::max() || n > INT64_MAX) return false;
      out = static_cast<T>(n);
      return true;
    }
  }
}

bool read_build_params(const ailego::Params &params,
                       QuantizedGraphBuilder::Options &options) {
  size_t read = 0;
  auto load = [&](const std::string &key, auto &field) {
    if (params.has(key) && read_build_param(params, key, field)) ++read;
  };
  qg_build_params::build_fields(options, load);
  qg_build_params::encoding_fields(options.encoding, load);
  return read == params.hypercube().cubes().size() && options.valid();
}
}  // namespace

int QuantizedGraphBuilder::init(const IndexMeta &meta,
                                const ailego::Params &params) {
  Options options;
  if (!QuantizedGraphSupported()) return IndexError_Unsupported;
  if (!QuantizedGraphSupportsMeta(meta) ||
      !read_build_params(params, options))
    return IndexError_InvalidArgument;
  cleanup();
  meta_ = meta;
  meta_.set_builder(name().empty() ? "QuantizedGraphBuilder" : name(), 0,
                    params);
  meta_.set_searcher("QuantizedGraphSearcher", 0, ailego::Params{});
  meta_.set_streamer("QuantizedGraphStreamer", 0, ailego::Params{});
  options_ = std::move(options);
  initialized_ = true;
  return 0;
}

int QuantizedGraphBuilder::cleanup() {
  entity_ = {};
  stats_.clear();
  initialized_ = false;
  return 0;
}

bool QuantizedGraphBuilder::compatible(const IndexHolder::Pointer &h) const {
  return initialized_ && h && h->count() && h->count() < UINT32_MAX &&
         h->dimension() == meta_.dimension() &&
         h->data_type() == IndexMeta::DT_FP32 &&
         h->element_size() == meta_.element_size() &&
         h->count() <= SIZE_MAX / meta_.element_size();
}

int QuantizedGraphBuilder::train(IndexThreads::Pointer,
                                 IndexHolder::Pointer h) {
  return compatible(h) ? 0 : IndexError_InvalidArgument;
}

int QuantizedGraphBuilder::build(IndexThreads::Pointer,
                                 IndexHolder::Pointer h) {
  if (!compatible(h)) return IndexError_InvalidArgument;
  const auto n = h->count(), dim = h->dimension();
  std::vector<uint64_t> keys;
  std::vector<float> rows(n * dim);
  keys.reserve(n);
  auto it = h->create_iterator();
  if (!it) return IndexError_ReadData;
  for (; it->is_valid(); it->next()) {
    if (keys.size() >= n || !it->data()) return IndexError_ReadData;
    std::memcpy(rows.data() + keys.size() * dim, it->data(),
                dim * sizeof(float));
    keys.push_back(it->key());
  }
  if (it->status() || keys.size() != n) return IndexError_ReadData;
  if (!std::is_sorted(keys.begin(), keys.end())) {
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return keys[a] < keys[b]; });
    std::vector<float> sorted(rows.size());
    for (size_t i = 0; i < n; ++i)
      std::copy_n(rows.data() + order[i] * dim, dim, sorted.data() + i * dim);
    rows.swap(sorted);
    std::sort(keys.begin(), keys.end());
  }
  int rc = entity_.build(std::move(rows), dim, meta_.metric_name() == "Cosine",
                         options_, std::move(keys));
  if (rc) return rc;
  stats_.set_built_count(n);
  return 0;
}

int QuantizedGraphBuilder::dump(const IndexDumper::Pointer &dumper) {
  int rc = entity_.dump(meta_, dumper);
  if (!rc) stats_.set_dumped_count(entity_.keys().size());
  return rc;
}

int QuantizedGraphBuilder::dump(IndexStorage &storage) {
  int rc = entity_.dump(storage);
  if (!rc) stats_.set_dumped_count(entity_.keys().size());
  return rc;
}

INDEX_FACTORY_REGISTER_BUILDER(QuantizedGraphBuilder);
}  // namespace zvec::core
