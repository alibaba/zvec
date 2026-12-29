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

#include <memory>
#include <string>
#include <vector>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

class QuantizedGraphIndex;

// Owned FP32 rows and single-layer adjacency used by QuantizedGraphIndex.
struct QuantizedGraphData {
  struct Vector {
    const float *values = nullptr;

    const void *data() const {
      return values;
    }
  };

  struct Neighbors {
    const uint32_t *values;
    size_t count;

    size_t size() const {
      return count;
    }

    uint32_t operator[](size_t i) const {
      return values[i];
    }
  };

  size_t dimension = 0;
  bool cosine = false;
  std::vector<float> vectors;
  std::vector<uint64_t> offsets;
  std::vector<uint32_t> edges;

  size_t size() const {
    return dimension ? vectors.size() / dimension : 0;
  }

  bool valid(uint32_t id) const {
    return id < size();
  }

  int get_vector(uint32_t id, Vector &out) const {
    if (!valid(id)) return IndexError_NoExist;
    out.values = vectors.data() + size_t(id) * dimension;
    return 0;
  }

  Neighbors neighbors(uint32_t id) const {
    const auto count = size_t(offsets[id + 1] - offsets[id]);
    return {count ? edges.data() + offsets[id] : nullptr, count};
  }
};

class QuantizedGraphEntity {
 public:
  const QuantizedGraphData *data() const {
    return data_.get();
  }

  const QuantizedGraphIndex *index() const {
    return index_.get();
  }

  const std::vector<uint64_t> &keys() const {
    return keys_;
  }

  int save(const std::string &path) const {
    return save(path, keys_);
  }

  int save(const std::string &path, const std::vector<uint64_t> &keys) const;

 protected:
  static bool unique_keys(const std::vector<uint64_t> &keys);

  std::shared_ptr<const QuantizedGraphData> data_;
  std::shared_ptr<const QuantizedGraphIndex> index_;
  std::vector<uint64_t> keys_;
  ailego::Params build_params_;
};

class QuantizedGraphSearcherEntity final : public QuantizedGraphEntity {
 public:
  int open(const std::string &path, const ailego::Params &pages = {});
  int load(IndexStorage &storage, const ailego::Params &pages = {});
};

}  // namespace zvec::core
