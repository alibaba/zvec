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

// Compile only against the pre-residual headers. See test_ivf_pq_abi.sh.
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <vector>
#include <zvec/db/collection.h>
#include <zvec/db/schema.h>

namespace {
using namespace zvec;

bool write_index(const std::string &path, int bits, int fill) {
  // Old inline constructors leave padding untouched. Model both fresh and
  // reused storage without inspecting any padding in the client.
  alignas(QuantizerParam) unsigned char storage[sizeof(QuantizerParam)];
  std::memset(storage, fill, sizeof(storage));
  auto *qp = new (storage) QuantizerParam(false, 4, bits, false, 5, 4);
  auto index = std::make_shared<IVFIndexParams>(MetricType::L2, 4, 3, false,
                                                QuantizeType::PQ, *qp);
  CollectionSchema schema("legacy");
  if (!schema
           .add_field(std::make_shared<FieldSchema>("v", DataType::VECTOR_FP32,
                                                    uint32_t{16}, false, index))
           .ok())
    return false;
  auto c = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  if (!c) {
    std::cerr << c.error().message() << std::endl;
    return false;
  }
  if (bits == 8) return true;

  std::mt19937 rng(42);
  std::normal_distribution<float> dist;
  for (int i = 0; i < 8192; i += 512) {
    std::vector<Doc> docs(512);
    for (size_t j = 0; j < docs.size(); ++j) {
      std::vector<float> v(16);
      for (auto &x : v) x = dist(rng) + 10 * ((i + j) % 4);
      docs[j].set_pk(std::to_string(i + j));
      if (!docs[j].set<std::vector<float>>("v", v)) return false;
    }
    auto result = c.value()->insert(docs);
    if (!result) return false;
    for (const auto &s : result.value())
      if (!s.ok()) return false;
  }
  return c.value()->optimize(OptimizeOptions{1}).ok();
}

bool read_index(const std::string &path) {
  CollectionOptions options;
  options.read_only_ = true;
  auto c = Collection::Open(path, options);
  if (!c) {
    std::cerr << c.error().message() << std::endl;
    return false;
  }
  SearchQuery query;
  query.topk_ = 10;
  query.target_.field_name_ = "v";
  query.target_.query_params_ = std::make_shared<IVFQueryParams>(4);
  std::vector<float> v(16, 1.0f);
  query.target_.set_vector(std::string(reinterpret_cast<const char *>(v.data()),
                                       v.size() * sizeof(float)));
  auto hits = c.value()->query(query);
  return hits && hits.value().size() == 10;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  const std::string action = argv[1];
  if (action != "write" && action != "read") return 2;
  bool ok = true;
  for (int fill : {0, 1}) {
    for (int bits : {4, 8}) {
      if (action == "read" && bits == 8) continue;
      const auto path = std::string(argv[2]) + "-" + std::to_string(fill) +
                        "-" + std::to_string(bits);
      const bool pass =
          action == "write" ? write_index(path, bits, fill) : read_index(path);
      std::cout << action << " PQ" << bits << " fill=" << fill
                << (pass ? " passed" : " FAILED") << std::endl;
      ok &= pass;
    }
  }
  return ok ? 0 : 1;
}
