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
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include "quantized_graph_builder_entity.h"
#include "quantized_graph_index.h"

namespace zvec::core {
namespace {
template <class Emit>
bool write_part(IndexStorage &store, const char *name, Emit emit) {
  size_t bytes = 0;
  auto count = [&](const void *, size_t n) {
    bytes += n;
    return true;
  };
  if (!emit(count) || store.append(name, std::max<size_t>(bytes, 1)) != 0)
    return false;
  auto seg = store.get(name);
  if (!seg) return false;
  uint32_t crc = 0;
  size_t pos = 0;
  auto write = [&](const void *p, size_t n) {
    if (!n) return true;
    if (seg->write(pos, p, n) != n) return false;
    pos += n;
    crc = ailego::Crc32c::Hash(p, n, crc);
    return true;
  };
  if (!emit(write) || pos != bytes || seg->resize(bytes) != bytes) return false;
  seg->update_data_crc(crc);
  return true;
}

template <class Buffer>
bool read_part(IndexStorage &s, const char *name, size_t max_count,
               Buffer &out) {
  auto seg = s.get(name);
  constexpr auto width = sizeof(typename Buffer::value_type);
  if (!seg || seg->data_size() % width || seg->data_size() / width > max_count)
    return false;
  out.resize(seg->data_size() / width);
  if (out.empty()) return seg->data_crc() == 0;
  core::quantized_graph_detail::SnapshotReader reader{seg};
  return reader(out.data(), seg->data_size()) && reader.crc == seg->data_crc();
}

template <class Part>
int serialize(const QuantizedGraphEntity &entity,
              const std::vector<uint64_t> &keys, Part part) {
  if (!entity.index() || !entity.data() || !entity.data()->size() ||
      (!keys.empty() && keys.size() != entity.data()->size()))
    return IndexError_InvalidArgument;
  auto write_buffer = [&](const char *name, const auto &values) {
    return part(name, [&](auto &write) {
      return write(values.data(), values.size() * sizeof(*values.data()));
    });
  };
  if (keys.empty() ||
      *std::max_element(keys.begin(), keys.end()) <= UINT32_MAX) {
    std::vector<uint32_t> compact(entity.data()->size());
    if (keys.empty())
      std::iota(compact.begin(), compact.end(), uint32_t{0});
    else
      std::copy(keys.begin(), keys.end(), compact.begin());
    if (!write_buffer(QuantizedGraphIndex::kKeysSegment, compact))
      return IndexError_WriteData;
  } else if (!write_buffer(QuantizedGraphIndex::kKeys64Segment, keys))
    return IndexError_WriteData;
  if (!write_buffer(QuantizedGraphIndex::kVectorsSegment,
                    entity.data()->vectors) ||
      !write_buffer(QuantizedGraphIndex::kOffsetsSegment,
                    entity.data()->offsets) ||
      !write_buffer(QuantizedGraphIndex::kEdgesSegment, entity.data()->edges) ||
      !write_buffer(QuantizedGraphIndex::kRouterSegment,
                    entity.index()->router_data()) ||
      !part(QuantizedGraphIndex::kSnapshotSegment,
            [&](auto &write) { return entity.index()->write_snapshot(write); }))
    return IndexError_WriteData;
  return 0;
}

int dump_snapshot(const QuantizedGraphEntity &entity,
                  const std::vector<uint64_t> &keys, const IndexMeta &meta,
                  const IndexDumper::Pointer &dumper) {
  if (!dumper || !entity.index()) return IndexError_InvalidArgument;
  int rc = IndexHelper::SerializeToDumper(meta, dumper.get());
  if (rc) return rc;
  return serialize(entity, keys, [&](const char *name, auto emit) {
    quantized_graph_detail::SnapshotWriter write{dumper};
    if (!emit(write)) return false;
    const size_t pad = (32 - write.bytes % 32) % 32;
    const char zeros[32]{};
    return (!pad || dumper->write(zeros, pad) == pad) &&
           dumper->append(name, write.bytes, pad, write.crc) == 0;
  });
}

}  // namespace

int QuantizedGraphBuilderEntity::dump(
    const IndexMeta &meta, const IndexDumper::Pointer &dumper) const {
  return dump_snapshot(*this, keys_, meta, dumper);
}

int QuantizedGraphBuilderEntity::dump(IndexStorage &storage) const {
  return serialize(*this, keys_, [&](const char *name, auto emit) {
    return write_part(storage, name, emit);
  });
}

bool QuantizedGraphEntity::unique_keys(const std::vector<uint64_t> &keys) {
  if (std::is_sorted(keys.begin(), keys.end()))
    return std::adjacent_find(keys.begin(), keys.end()) == keys.end();
  auto sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  return std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
}

int QuantizedGraphEntity::save(const std::string &path,
                               const std::vector<uint64_t> &keys) const {
  if (!data_ || !index_ || path.empty() ||
      (!keys.empty() && (keys.size() != data_->size() || !unique_keys(keys))))
    return IndexError_InvalidArgument;
  IndexMeta meta(IndexMeta::DT_FP32, data_->dimension);
  if (data_->cosine) meta.set_metric("Cosine", 0, ailego::Params{});
  meta.set_builder("QuantizedGraphBuilder", 0, build_params_);
  meta.set_searcher("QuantizedGraphSearcher", 0, ailego::Params{});
  meta.set_streamer("QuantizedGraphStreamer", 0, ailego::Params{});
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  if (!dumper) return IndexError_NoExist;
  int rc = dumper->init({});
  if (rc) return rc;

  std::string tmp = path + ".XXXXXX";
  int fd = mkstemp(tmp.data());
  if (fd < 0) return IndexError_CreateFile;
  struct Cleanup {
    const std::string &path;

    ~Cleanup() {
      std::remove(path.c_str());
    }
  } cleanup{tmp};
  if (::close(fd) != 0) return IndexError_CloseFile;
  if ((rc = dumper->create(tmp)) ||
      (rc = dump_snapshot(*this, keys, meta, dumper)) || (rc = dumper->close()))
    return rc;
  return std::rename(tmp.c_str(), path.c_str()) ? IndexError_WriteData : 0;
}

int QuantizedGraphSearcherEntity::load(IndexStorage &s,
                                       const ailego::Params &pages) {
  auto segment = s.get(QuantizedGraphIndex::kSnapshotSegment);
  quantized_graph_detail::SnapshotHeader header{};
  if (!segment ||
      !quantized_graph_detail::SnapshotReader{segment}(header.data(),
                                                       sizeof(header)) ||
      header[0] != quantized_graph_detail::kSnapshotMagic || header[2] == 0 ||
      header[2] > 4096 || header[4] > 1)
    return IndexError_InvalidFormat;
  const size_t dim = header[2];
  const bool cosine = header[4];
  std::vector<uint64_t> keys;
  if (s.get(QuantizedGraphIndex::kKeysSegment)) {
    std::vector<uint32_t> compact;
    if (!read_part(s, QuantizedGraphIndex::kKeysSegment, UINT32_MAX - 1,
                   compact))
      return IndexError_InvalidFormat;
    keys.assign(compact.begin(), compact.end());
  } else if (!read_part(s, QuantizedGraphIndex::kKeys64Segment, UINT32_MAX - 1,
                        keys))
    return IndexError_InvalidFormat;
  const auto n = keys.size();
  if (!unique_keys(keys)) return IndexError_InvalidFormat;
  auto data = std::make_shared<QuantizedGraphData>();
  data->dimension = dim;
  data->cosine = cosine;
  std::string router_data;
  if (!n || n > SIZE_MAX / (dim * sizeof(float)) ||
      !read_part(s, QuantizedGraphIndex::kVectorsSegment, n * dim,
                 data->vectors) ||
      data->vectors.size() != n * dim ||
      !read_part(s, QuantizedGraphIndex::kOffsetsSegment, n + 1,
                 data->offsets) ||
      data->offsets.size() != n + 1 ||
      !read_part(s, QuantizedGraphIndex::kEdgesSegment, n * 256, data->edges) ||
      data->offsets.front() != 0 ||
      data->offsets.back() != data->edges.size() ||
      !read_part(s, QuantizedGraphIndex::kRouterSegment, size_t{1} << 30,
                 router_data))
    return IndexError_InvalidFormat;
  for (size_t i = 0; i < n; ++i)
    if (data->offsets[i + 1] - data->offsets[i] > 256)
      return IndexError_InvalidFormat;
  for (auto edge : data->edges)
    if (edge >= n) return IndexError_InvalidFormat;
  std::shared_ptr<QuantizedGraphIndex> graph;
  int rc = QuantizedGraphIndex::load(*data, n, dim, cosine, dim * sizeof(float),
                                     router_data, false, segment, graph, pages);
  if (rc) return rc;
  data_ = std::move(data);
  index_ = std::move(graph);
  keys_ = std::move(keys);
  build_params_ = {};
  return 0;
}

int QuantizedGraphSearcherEntity::open(const std::string &path,
                                       const ailego::Params &pages) {
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  if (!storage) return IndexError_NoExist;
  int rc = storage->init({});
  if (rc || (rc = storage->open(path, false))) return rc;
  IndexMeta meta;
  if ((rc = IndexHelper::DeserializeFromStorage(storage.get(), &meta)))
    return rc;
  if (!QuantizedGraphSupportsMeta(meta) ||
      meta.searcher_name() != "QuantizedGraphSearcher")
    return IndexError_InvalidFormat;
  QuantizedGraphSearcherEntity next;
  if ((rc = next.load(*storage, pages))) return rc;
  if (meta.dimension() != next.data_->dimension ||
      (meta.metric_name() == "Cosine") != next.data_->cosine)
    return IndexError_InvalidFormat;
  if ((rc = storage->close())) return rc;
  next.build_params_ = meta.builder_params();
  *this = std::move(next);
  return 0;
}

}  // namespace zvec::core
