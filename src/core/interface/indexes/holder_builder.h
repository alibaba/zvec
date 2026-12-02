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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_converter.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/interface/index.h>
#include "utility/stable_vector_holder.h"

namespace zvec::core_interface {

inline constexpr uint64_t kInvalidKey = std::numeric_limits<uint64_t>::max();

inline int AddCachedVector(
    const VectorData &vector, uint32_t doc_id, const core::IndexQueryMeta &meta,
    std::mutex &mutex, std::vector<std::pair<uint64_t, std::string>> &docs) {
  if (doc_id == UINT32_MAX) return core::IndexError_InvalidArgument;
  if (std::holds_alternative<NullVector>(vector.vector)) {
    std::lock_guard<std::mutex> lock(mutex);
    if (doc_id < docs.size()) return core::IndexError_InvalidArgument;
    docs.resize(doc_id + 1, {kInvalidKey, {}});
    return 0;
  }
  const auto *dense = std::get_if<DenseVector>(&vector.vector);
  if (!dense) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  std::string bytes(static_cast<const char *>(dense->data),
                    meta.dimension() * meta.unit_size());
  std::lock_guard<std::mutex> lock(mutex);
  if (doc_id >= docs.size()) docs.resize(doc_id + 1, {kInvalidKey, {}});
  docs[doc_id] = {doc_id, std::move(bytes)};
  return 0;
}

inline uint32_t CountCachedVectors(
    const std::vector<std::pair<uint64_t, std::string>> &docs) {
  return std::count_if(docs.begin(), docs.end(), [](const auto &doc) {
    return doc.first != kInvalidKey;
  });
}

// Populated before publishing as IndexHolder, then kept immutable while a
// builder borrows its vectors. Retaining the holder also retains every vector
// returned by its existing multi-pass iterators.
template <core::IndexMeta::DataType DT>
class StableMultiPassIndexHolder
    : public core::MultiPassIndexHolder<DT>,
      public core::StableVectorHolder,
      public std::enable_shared_from_this<StableMultiPassIndexHolder<DT>> {
 public:
  using core::MultiPassIndexHolder<DT>::MultiPassIndexHolder;

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return core::IndexError_InvalidArgument;
    auto owner = this->weak_from_this().lock();
    if (!owner) return core::IndexError_NoReady;
    *lifetime = std::move(owner);
    return 0;
  }
};

template <core::IndexMeta::DataType DT, typename T>
inline int BuildMultiPassHolderImpl(
    uint32_t dimension,
    const std::vector<std::pair<uint64_t, std::string>> &doc_cache,
    core::IndexHolder::Pointer *holder_out) {
  auto holder = std::make_shared<StableMultiPassIndexHolder<DT>>(dimension);
  for (const auto &doc : doc_cache) {
    if (doc.first == kInvalidKey) {
      continue;
    }
    ailego::NumericalVector<T> vec(doc.second);
    if (!holder->emplace(doc.first, vec)) {
      LOG_ERROR("Failed to add vector");
      return core::IndexError_Runtime;
    }
  }
  holder->set_slot_count(doc_cache.size());
  *holder_out = holder;
  return 0;
}

inline int BuildMultiPassHolder(
    DataType data_type, uint32_t dimension,
    const std::vector<std::pair<uint64_t, std::string>> &doc_cache,
    const core::IndexConverter::Pointer &converter,
    core::IndexHolder::Pointer *holder) {
  int ret = 0;
  switch (data_type) {
    case DataType::DT_FP16:
      ret = BuildMultiPassHolderImpl<DataType::DT_FP16, uint16_t>(
          dimension, doc_cache, holder);
      break;
    case DataType::DT_FP32:
      ret = BuildMultiPassHolderImpl<DataType::DT_FP32, float>(
          dimension, doc_cache, holder);
      break;
    case DataType::DT_INT8:
      ret = BuildMultiPassHolderImpl<DataType::DT_INT8, uint8_t>(
          dimension, doc_cache, holder);
      break;
    default:
      LOG_ERROR("data_type is not support");
      return core::IndexError_Runtime;
  }
  if (ret != 0) {
    return ret;
  }
  if (converter && (*holder)->count() != 0) {
    ret = core::IndexConverter::TrainAndTransform(converter, *holder);
    if (ret != 0) return ret;
    *holder = converter->result();
    if (!*holder) return core::IndexError_Runtime;
    (*holder)->set_slot_count(doc_cache.size());
  }
  return 0;
}

}  // namespace zvec::core_interface
