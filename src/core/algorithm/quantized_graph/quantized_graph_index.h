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
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <turbo/norm/normalizer.h>
#include <turbo/quantizer/quantized_graph_quantizer/quantized_graph_quantizer.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_storage.h>
#include "quantized_graph.h"
#include "quantized_graph_codec_builder.h"
#include "quantized_graph_encoding_options.h"
#include "quantized_graph_router_builder.h"
#include "quantized_graph_support.h"

namespace zvec::core {

struct QuantizedGraphData;
class QuantizedGraphQuery;

// The provider must remain alive and immutable during searches.
class QuantizedGraphIndex {
 public:
  static constexpr const char *kKeysSegment = "qg.keys";
  static constexpr const char *kKeys64Segment = "qg.keys64";
  static constexpr const char *kVectorsSegment = "qg.vectors";
  static constexpr const char *kOffsetsSegment = "qg.offsets";
  static constexpr const char *kEdgesSegment = "qg.edges";
  static constexpr const char *kRouterSegment = "qg.router";
  static constexpr const char *kSnapshotSegment = "quantized_graph.blocks";

  // Version 1 binds the Block layout and codec packing. Empty/RaBitQ and V1
  // codec payloads use one rotation; V2 payloads carry explicit rotation views.
  // All fields are little-endian uint64_t on the supported x86-64 platform.
  // Followed by codec bytes, graph {stride, count, entry}, then the raw arena.
  // Router bytes live in their existing segment; bind them by size and CRC.
  using SnapshotHeader = std::array<uint64_t, 10>;
  static constexpr uint64_t kSnapshotMagic = 0x3150414e53475153ULL;

  struct SnapshotReader {
    IndexStorage::Segment::Pointer segment;
    size_t offset = 0;
    uint32_t crc = 0;

    size_t remaining() const {
      return segment->data_size() - offset;
    }

    bool operator()(void *data, size_t bytes) {
      if (bytes > remaining()) return false;
      auto *out = static_cast<char *>(data);
      while (bytes) {
        const size_t chunk = std::min(bytes, size_t{1} << 20);
        IndexStorage::MemoryBlock block;
        if (segment->read(offset, block, chunk) != chunk || !block.data())
          return false;
        std::memcpy(out, block.data(), chunk);
        crc = ailego::Crc32c::Hash(out, chunk, crc);
        segment->release_read_cache(offset, chunk);
        offset += chunk;
        out += chunk;
        bytes -= chunk;
      }
      return true;
    }
  };

  struct SnapshotWriter {
    IndexDumper::Pointer dumper;
    size_t bytes = 0;
    uint32_t crc = 0;

    bool operator()(const void *data, size_t length) {
      const auto *input = static_cast<const char *>(data);
      while (length) {
        const size_t chunk = std::min(length, size_t{1} << 20);
        if (dumper->write(input, chunk) != chunk) return false;
        crc = ailego::Crc32c::Hash(input, chunk, crc);
        bytes += chunk;
        input += chunk;
        length -= chunk;
      }
      return true;
    }
  };

  static int create(size_t dimension, size_t max_neighbors, bool cosine,
                    size_t stored_vector_bytes, const std::string &router_data,
                    std::shared_ptr<QuantizedGraphIndex> &out,
                    bool fp16 = false, const std::string &quantizer_data = {}) {
    if (!QuantizedGraphSupported()) return IndexError_Unsupported;
    if (!dimension || dimension > 4096 || max_neighbors < 32 ||
        max_neighbors > 256 || max_neighbors % 32 ||
        stored_vector_bytes < dimension * (fp16 ? 2 : 4))
      return IndexError_InvalidArgument;

    std::optional<Codec> quantizer;
    const int ret = Codec::create(dimension, cosine, quantizer, quantizer_data);
    if (ret != 0) return ret;
    try {
      out.reset(new QuantizedGraphIndex(dimension, max_neighbors, cosine,
                                        stored_vector_bytes, router_data, fp16,
                                        std::move(*quantizer)));
      return 0;
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    }
  }

  template <class Graph>
  int build(const Graph &source, size_t count, size_t threads,
            const ailego::Params &page_params = {}) {
    try {
      if (fp16_)
        return graph_.build(DecodedGraph<Graph>{source, dimension_}, count,
                            threads, page_params);
      return graph_.build(source, count, threads, page_params);
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    } catch (const std::length_error &) {
      return IndexError_InvalidArgument;
    }
  }

  template <class Graph, class Context>
  int search(const Graph &source, Context &context) const {
    return search(entry(), source, context);
  }

  int search(uint32_t start, const QuantizedGraphData &source,
             QuantizedGraphQuery &context) const;

  template <class Graph, class Context>
  int search(uint32_t start, const Graph &source, Context &context) const {
    return graph_.search(start, source, context);
  }

  uint32_t entry() const {
    return graph_.entry();
  }

  template <class Graph>
  static int load(const Graph &source, size_t count, size_t dimension,
                  bool cosine, size_t stored_vector_bytes,
                  const std::string &router_data, bool fp16,
                  const IndexStorage::Segment::Pointer &segment,
                  std::shared_ptr<QuantizedGraphIndex> &out,
                  const ailego::Params &page_params = {}) {
    if (!QuantizedGraphSupported()) return IndexError_Unsupported;
    if (!segment) return IndexError_NoExist;

    SnapshotReader read{segment};
    SnapshotHeader header{};
    if (!read(header.data(), sizeof(header)) || header[0] != kSnapshotMagic ||
        header[1] != 1 || header[2] != dimension ||
        header[3] != stored_vector_bytes || header[4] != uint64_t(cosine) ||
        header[5] != uint64_t(fp16) || header[6] < 32 || header[6] > 256 ||
        header[6] % 32 || header[7] > Codec::kMaxModelBytes ||
        header[7] > read.remaining() || header[8] != router_data.size() ||
        header[9] !=
            ailego::Crc32c::Hash(router_data.data(), router_data.size()))
      return IndexError_InvalidFormat;

    try {
      std::string quantizer_data(size_t(header[7]), '\0');
      if (!read(quantizer_data.data(), quantizer_data.size()))
        return IndexError_ReadData;

      std::shared_ptr<QuantizedGraphIndex> index;
      int ret =
          create(dimension, size_t(header[6]), cosine, stored_vector_bytes,
                 router_data, index, fp16, quantizer_data);
      if (ret != 0)
        return ret == IndexError_InvalidArgument ? IndexError_InvalidFormat
                                                 : ret;

      ret = index->graph_.load(source, count, read, read.remaining(),
                               page_params);
      if (ret != 0) return ret;
      if (read.remaining() != 0 || read.crc != segment->data_crc())
        return IndexError_InvalidFormat;

      out = std::move(index);
      return 0;
    } catch (const std::bad_alloc &e) {
      LOG_ERROR("Quantized graph allocation failed: %s", e.what());
      return IndexError_NoMemory;
    } catch (const std::exception &e) {
      LOG_ERROR("Invalid quantized graph snapshot: %s", e.what());
      return IndexError_InvalidFormat;
    }
  }

  int dump(const IndexDumper::Pointer &dumper,
           const std::string &segment_name = kSnapshotSegment) const {
    if (!dumper) return IndexError_InvalidArgument;
    SnapshotWriter write{dumper};
    if (!write_snapshot(write)) return IndexError_WriteData;

    const size_t padding = (32 - write.bytes % 32) % 32;
    const char zero[32]{};
    if (padding && dumper->write(zero, padding) != padding)
      return IndexError_WriteData;
    return dumper->append(segment_name, write.bytes, padding, write.crc);
  }

  const std::string &router_data() const {
    return graph_.router_data();
  }

  const std::string &quantizer_data() const {
    return graph_.codec().quantizer_data();
  }

  template <class Writer>
  bool write_snapshot(Writer &write) const {
    const auto &quantizer_bytes = quantizer_data();
    const SnapshotHeader header{kSnapshotMagic,
                                1,
                                dimension_,
                                stored_vector_bytes_,
                                cosine_,
                                fp16_,
                                graph_.max_neighbors(),
                                quantizer_bytes.size(),
                                router_data_size_,
                                router_crc_};
    return write(header.data(), sizeof(header)) &&
           write(quantizer_bytes.data(), quantizer_bytes.size()) &&
           graph_.dump(write);
  }

  template <class Graph>
  static int train_codec(const Graph &source, size_t count, size_t dimension,
                         bool cosine, bool fp16,
                         const QuantizedGraphEncodingOptions &options,
                         std::string &quantizer_data) {
    if (!options.valid()) return IndexError_InvalidArgument;
    if (!QuantizedGraphSupported()) return IndexError_Unsupported;

    try {
      QuantizedGraphCodecBuilder::Result result;
      const int ret =
          fp16 ? QuantizedGraphCodecBuilder::train(
                     DecodedGraph<Graph>{source, dimension}, count, dimension,
                     cosine, options, result)
               : QuantizedGraphCodecBuilder::train(source, count, dimension,
                                                   cosine, options, result);
      if (ret != 0) {
        LOG_ERROR("Quantized graph codec training failed: %d", ret);
        return ret;
      }

      quantizer_data = std::move(result.data);
      LOG_INFO(
          "QuantizedGraph codec trained: samples=%zu lambda=%.9g "
          "rank_energy=%.6f "
          "bytes=%zu",
          result.samples, result.lambda, result.captured_energy,
          quantizer_data.size());
      return 0;
    } catch (const std::invalid_argument &e) {
      LOG_ERROR("Invalid codec training options: %s", e.what());
      return IndexError_InvalidArgument;
    } catch (const std::domain_error &e) {
      LOG_ERROR("Invalid codec training data: %s", e.what());
      return IndexError_Mismatch;
    } catch (const std::exception &e) {
      LOG_ERROR("Codec training failed: %s", e.what());
      return IndexError_Runtime;
    }
  }

  template <class Graph>
  static int train_router(const Graph &source, size_t count, size_t dimension,
                          bool cosine, size_t anchors, size_t projected,
                          uint64_t seed, std::string &router_data,
                          bool fp16 = false, size_t rotation_views = 1) {
    using Builder = QuantizedGraphRouterBuilder;
    if (!QuantizedGraphSupported()) return IndexError_Unsupported;
    if (!anchors || anchors > Builder::kMaxAnchors || !dimension ||
        dimension > 4096 || !count || count > uint32_t(INT32_MAX) ||
        !turbo::QuantizedGraphRotator::valid_views(rotation_views))
      return IndexError_InvalidArgument;

    try {
      typename Graph::Vector block;
      std::array<float, 4096> decoded;
      Builder::Data training;
      int ret = Builder::collect(
          count, dimension, cosine, anchors, training, [&](uint32_t id) {
            if (!source.valid(id) || source.get_vector(id, block) != 0 ||
                !block.data())
              return static_cast<const float *>(nullptr);
            if (fp16) {
              ailego::FloatHelper::ToFP32(
                  static_cast<const uint16_t *>(block.data()), dimension,
                  decoded.data());
              // FP16 rounding may move the norm outside the FP32 training
              // tolerance. Spherical clustering trains on unit directions.
              if (cosine) {
                float norm;
                turbo::Normalizer<float>::L2(decoded.data(), dimension, &norm);
              }
              return static_cast<const float *>(decoded.data());
            }
            return static_cast<const float *>(block.data());
          });
      if (ret != 0) return ret;

      Builder::Options options;
      options.projected = projected;
      options.seed = seed;
      options.rotation_views = rotation_views;
      Builder::Model model;
      ret = Builder::train(training, options, model);
      if (ret != 0) return ret;

      std::ostringstream out(std::ios::out | std::ios::binary);
      ret = model.write(out);
      if (ret != 0) return ret;
      router_data = out.str();
      return 0;
    } catch (const std::domain_error &e) {
      LOG_ERROR("Invalid router training data: %s", e.what());
      return IndexError_Mismatch;
    } catch (const std::exception &e) {
      LOG_ERROR("Router training failed: %s", e.what());
      return IndexError_Runtime;
    }
  }

 private:
  using Codec = turbo::QuantizedGraphBlockQuantizer;

  template <class Graph>
  struct DecodedGraph {
    const Graph &source;
    size_t dimension;

    struct Vector {
      typename Graph::Vector storage;
      std::array<float, 4096> values;

      const void *data() const {
        return values.data();
      }
    };

    bool valid(uint32_t id) const {
      return source.valid(id);
    }

    auto neighbors(uint32_t id) const {
      return source.neighbors(id);
    }

    int get_vector(uint32_t id, Vector &vector) const {
      const int ret = source.get_vector(id, vector.storage);
      if (ret != 0) return ret;
      if (!vector.storage.data()) return IndexError_Mismatch;

      ailego::FloatHelper::ToFP32(
          static_cast<const uint16_t *>(vector.storage.data()), dimension,
          vector.values.data());
      return 0;
    }
  };

  QuantizedGraphIndex(size_t dimension, size_t max_neighbors, bool cosine,
                      size_t stored_vector_bytes,
                      const std::string &router_data, bool fp16, Codec &&codec)
      : graph_(dimension, std::move(codec), max_neighbors, stored_vector_bytes,
               cosine, router_data),
        dimension_(dimension),
        cosine_(cosine),
        fp16_(fp16),
        stored_vector_bytes_(stored_vector_bytes),
        router_data_size_(router_data.size()),
        router_crc_(
            ailego::Crc32c::Hash(router_data.data(), router_data.size())) {}

 private:
  QuantizedGraph<Codec> graph_;
  size_t dimension_;
  bool cosine_, fp16_;
  size_t stored_vector_bytes_, router_data_size_;
  uint32_t router_crc_;
};

}  // namespace zvec::core
