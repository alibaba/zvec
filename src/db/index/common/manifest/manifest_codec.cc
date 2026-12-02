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

#include "db/index/common/manifest_codec.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "db/index/column/fts_column/fts_format.h"
#include "db/index/common/manifest/pb_wire.h"
#include "db/index/common/manifest_enum.h"
#include "db/index/common/type_helper.h"

namespace zvec {
namespace {

using pbwire::Reader;
using pbwire::Writer;

// Field numbers of the manifest wire format. Changing any of these
// breaks compatibility with existing manifest files.
namespace f_quantizer {
constexpr uint32_t kEnableRotate = 1;
constexpr uint32_t kTotalBits = 2;
constexpr uint32_t kNumClusters = 3;
constexpr uint32_t kSampleCount = 4;
constexpr uint32_t kNIters = 5;
constexpr uint32_t kNumChunk = 2;
constexpr uint32_t kNumBits = 3;
constexpr uint32_t kFastScan = 4;
constexpr uint32_t kOpqIter = 5;
constexpr uint32_t kOpqPqIter = 6;
}  // namespace f_quantizer
namespace f_base {
constexpr uint32_t kMetricType = 1;
constexpr uint32_t kQuantizeType = 2;
constexpr uint32_t kQuantizerParam = 4;
}  // namespace f_base
namespace f_invert {
constexpr uint32_t kEnableRangeOptimization = 1;
// Added after the protobuf dependency was dropped; old manifests simply lack
// this field and decode to the default (false).
constexpr uint32_t kEnableExtendedWildcard = 2;
}  // namespace f_invert
namespace f_hnsw {
constexpr uint32_t kBase = 1;
constexpr uint32_t kM = 2;
constexpr uint32_t kEfConstruction = 3;
constexpr uint32_t kUseContiguousMemory = 4;
constexpr uint32_t kUseFlatContiguousMemory = 5;
constexpr uint32_t kFlatDataType = 6;
}  // namespace f_hnsw
namespace f_hnsw_rabitq {
constexpr uint32_t kBase = 1;
constexpr uint32_t kM = 2;
constexpr uint32_t kEfConstruction = 3;
constexpr uint32_t kTotalBits = 4;
constexpr uint32_t kNumClusters = 5;
constexpr uint32_t kSampleCount = 6;
}  // namespace f_hnsw_rabitq
namespace f_ivf_rabitq {
constexpr uint32_t kBase = 1;
constexpr uint32_t kNList = 2;
constexpr uint32_t kTotalBits = 3;
constexpr uint32_t kSampleCount = 4;
}  // namespace f_ivf_rabitq
namespace f_flat {
constexpr uint32_t kBase = 1;
constexpr uint32_t kUseContiguousMemory = 2;
constexpr uint32_t kStorageDataType = 3;
}  // namespace f_flat
namespace f_ivf {
constexpr uint32_t kBase = 1;
constexpr uint32_t kNList = 2;
constexpr uint32_t kNIters = 3;
constexpr uint32_t kUseSoar = 4;
constexpr uint32_t kTotalBits = 5;
constexpr uint32_t kSampleCount = 6;
}  // namespace f_ivf
namespace f_diskann {
constexpr uint32_t kBase = 1;
constexpr uint32_t kMaxDegree = 2;
constexpr uint32_t kListSize = 3;
constexpr uint32_t kPqChunkNum = 4;
}  // namespace f_diskann
namespace f_vamana {
constexpr uint32_t kBase = 1;
constexpr uint32_t kMaxDegree = 2;
constexpr uint32_t kSearchListSize = 3;
constexpr uint32_t kAlpha = 4;
constexpr uint32_t kSaturateGraph = 5;
constexpr uint32_t kUseContiguousMemory = 6;
constexpr uint32_t kUseIdMap = 7;
constexpr uint32_t kTwoPassBuild = 8;
constexpr uint32_t kUseFlatContiguousMemory = 9;
constexpr uint32_t kFlatDataType = 10;
}  // namespace f_vamana
namespace f_fts {
constexpr uint32_t kTokenizerName = 1;
constexpr uint32_t kFilters = 2;
constexpr uint32_t kExtraParams = 3;
}  // namespace f_fts
namespace f_index_params {
constexpr uint32_t kInvert = 1;
constexpr uint32_t kHnsw = 2;
constexpr uint32_t kFlat = 3;
constexpr uint32_t kIvf = 4;
constexpr uint32_t kHnswRabitq = 5;
constexpr uint32_t kVamana = 6;
constexpr uint32_t kFts = 7;
constexpr uint32_t kDiskann = 8;
constexpr uint32_t kIvfRabitq = 9;
}  // namespace f_index_params
namespace f_field {
constexpr uint32_t kName = 1;
constexpr uint32_t kDataType = 2;
constexpr uint32_t kDimension = 3;
constexpr uint32_t kNullable = 4;
constexpr uint32_t kIndexParams = 5;
}  // namespace f_field
namespace f_collection {
constexpr uint32_t kName = 1;
constexpr uint32_t kFields = 2;
constexpr uint32_t kMaxDocCountPerSegment = 3;
}  // namespace f_collection
namespace f_block {
constexpr uint32_t kBlockId = 1;
constexpr uint32_t kBlockType = 2;
constexpr uint32_t kMinDocId = 3;
constexpr uint32_t kMaxDocId = 4;
constexpr uint32_t kDocCount = 5;
constexpr uint32_t kColumns = 6;
constexpr uint32_t kFtsBase = 7;
constexpr uint32_t kFtsWriting = 8;
constexpr uint32_t kManagedScalarDirectory = 9;
}  // namespace f_block
namespace f_segment {
constexpr uint32_t kSegmentId = 1;
constexpr uint32_t kPersistedBlocks = 2;
constexpr uint32_t kWritingForwardBlock = 3;
constexpr uint32_t kIndexedVectorFields = 4;
}  // namespace f_segment
namespace f_manifest {
constexpr uint32_t kVersion = 1;
constexpr uint32_t kSchema = 2;
constexpr uint32_t kEnableMmap = 3;
constexpr uint32_t kPersistedSegmentMetas = 4;
constexpr uint32_t kWritingSegmentMeta = 5;
constexpr uint32_t kIdMapPathSuffix = 6;
constexpr uint32_t kDeleteSnapshotPathSuffix = 7;
constexpr uint32_t kNextSegmentId = 8;
constexpr uint32_t kPreferSealedFts = 10;
constexpr uint32_t kUseFtsRuns = 9;
}  // namespace f_manifest

// The first byte is an illegal protobuf tag, including for historical
// decoders that ignore unknown fields. Never emit an ungated custom base.
constexpr char kFtsManifestMagic[] = "\0ZVEC_FTS_MANIFEST_V1\0";
constexpr std::string_view kFtsManifestPrefix(kFtsManifestMagic,
                                              sizeof(kFtsManifestMagic) - 1);
constexpr char kWritingManifestMagic[] = "\0ZVEC_FTS_MANIFEST_V2\0";
constexpr std::string_view kWritingManifestPrefix(
    kWritingManifestMagic, sizeof(kWritingManifestMagic) - 1);

Status ValidateWriting(const BlockMeta &block) {
  const auto &root = *block.fts_writing_;
  if (block.type() != BlockType::FTS_INDEX || block.fts_base_ ||
      root.row_frontier != block.doc_count() || root.wal_epoch == 0 ||
      root.schema_identity == std::array<uint8_t, 32>{} ||
      root.writer_id == std::array<uint8_t, 16>{} ||
      root.runs.size() > FtsWritingDescriptor::kMaxRuns) {
    return Status::InternalError("Invalid FTS writing checkpoint");
  }
  uint64_t frontier = 0;
  for (size_t i = 0; i < root.runs.size(); ++i) {
    const auto &run = root.runs[i];
    if (run.id == std::array<uint8_t, 16>{} ||
        run.metadata_digest == std::array<uint8_t, 32>{} ||
        run.generation == 0 || run.file_size == 0 || run.rows == 0 ||
        run.parent_begin != frontier ||
        !fts::format::ValidRange(frontier, run.rows, root.row_frontier)) {
      return Status::InternalError("Invalid FTS run identity or row domain");
    }
    for (size_t j = 0; j < i; ++j) {
      if (root.runs[j].id == run.id) {
        return Status::InternalError("Duplicate FTS run identity");
      }
    }
    frontier += run.rows;
  }
  return frontier == root.row_frontier
             ? Status::OK()
             : Status::InternalError("Incomplete FTS run coverage");
}

Status ValidateFtsBase(const BlockMeta &block) {
  if (block.managed_scalar_directory_ &&
      block.type() != BlockType::SCALAR_INDEX) {
    return Status::InternalError(
        "Managed scalar directory on non-scalar index block");
  }
  if (block.fts_writing_) {
    return ValidateWriting(block);
  }
  if (!block.fts_base_) {
    return Status::OK();
  }
  const auto &base = *block.fts_base_;
  if (base.format_version != fts::format::kContainerVersion ||
      base.minimum_reader_version != fts::format::kContainerVersion ||
      base.required_features != 0) {
    return Status::NotSupported("Unsupported FTS base descriptor");
  }
  if (block.type() != BlockType::FTS_INDEX || base.generation == 0 ||
      base.row_count > UINT32_MAX || base.row_count != block.doc_count() ||
      base.base_id == std::array<uint8_t, 16>{} ||
      base.metadata_digest == std::array<uint8_t, 32>{}) {
    return Status::InternalError(
        "Invalid FTS base identity or document domain");
  }
  return Status::OK();
}

Status ValidateFtsBases(const ManifestData &data, bool *has_custom,
                        bool *has_writing) {
  *has_custom = false;
  *has_writing = false;
  auto check_segment = [&](const SegmentMeta::Ptr &segment,
                           bool writing) -> Status {
    if (!segment) {
      return Status::OK();
    }
    uint64_t forward_rows = 0;
    uint32_t fts_blocks = 0;
    for (const auto &block : segment->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR) {
        forward_rows += block.doc_count();
      }
      if (block.type() == BlockType::FTS_INDEX) {
        ++fts_blocks;
      }
      auto status = ValidateFtsBase(block);
      if (!status.ok()) {
        return status;
      }
      *has_custom |=
          block.fts_base_.has_value() || block.managed_scalar_directory_;
      if (block.fts_writing_) {
        if (!writing || *has_writing || !data.schema ||
            block.fts_writing_->schema_identity !=
                ManifestCodec::SchemaIdentity(*data.schema)) {
          return Status::InternalError("Misplaced FTS writing descriptor");
        }
        *has_writing = true;
      }
    }
    if (segment->has_writing_forward_block() &&
        (segment->writing_forward_block()->fts_base_ ||
         segment->writing_forward_block()->fts_writing_ ||
         segment->writing_forward_block()->managed_scalar_directory_)) {
      return Status::InternalError("FTS base on a writing forward block");
    }
    if (const auto *root = segment->writing_fts_checkpoint()) {
      if (fts_blocks != 1 || forward_rows != root->row_frontier ||
          !segment->has_writing_forward_block() ||
          segment->writing_forward_block()->doc_count() != 0) {
        return Status::InternalError(
            "FTS checkpoint disagrees with forward frontier");
      }
    } else if (writing && data.use_fts_runs && data.schema &&
               data.schema->has_fts_field()) {
      return Status::InternalError("Missing committed FTS writing descriptor");
    }
    return Status::OK();
  };
  for (const auto &segment : data.persisted_segment_metas) {
    auto status = check_segment(segment, false);
    if (!status.ok()) {
      return status;
    }
  }
  return check_segment(data.writing_segment_meta, true);
}

template <size_t N>
void AppendIdentity(const std::array<uint8_t, N> &id, std::string *out) {
  out->append(reinterpret_cast<const char *>(id.data()), N);
}

template <size_t N>
void ReadIdentity(fts::format::Decoder *in, std::array<uint8_t, N> *id) {
  auto bytes = in->take(N);
  if (in->ok()) {
    std::copy(bytes.begin(), bytes.end(), id->begin());
  }
}

std::string EncodeWriting(const FtsWritingDescriptor &root) {
  std::string out;
  fts::format::AppendU32(1, &out);
  fts::format::AppendU64(root.wal_epoch, &out);
  fts::format::AppendU32(root.row_frontier, &out);
  AppendIdentity(root.schema_identity, &out);
  AppendIdentity(root.writer_id, &out);
  fts::format::AppendU32(static_cast<uint32_t>(root.runs.size()), &out);
  for (const auto &run : root.runs) {
    AppendIdentity(run.id, &out);
    AppendIdentity(run.metadata_digest, &out);
    fts::format::AppendU64(run.generation, &out);
    fts::format::AppendU64(run.file_size, &out);
    fts::format::AppendU32(run.parent_begin, &out);
    fts::format::AppendU32(run.rows, &out);
  }
  return out;
}

Status DecodeWriting(std::string_view bytes, FtsWritingDescriptor *root) {
  fts::format::Decoder in(bytes);
  if (in.u32() != 1) {
    return Status::NotSupported("Unknown FTS writing descriptor version");
  }
  root->wal_epoch = in.u64();
  root->row_frontier = in.u32();
  ReadIdentity(&in, &root->schema_identity);
  ReadIdentity(&in, &root->writer_id);
  const auto count = in.u32();
  if (!in.ok() || count > FtsWritingDescriptor::kMaxRuns ||
      in.remaining() != 72 * count) {
    return Status::InternalError("Invalid FTS run directory length");
  }
  root->runs.resize(count);
  for (auto &run : root->runs) {
    ReadIdentity(&in, &run.id);
    ReadIdentity(&in, &run.metadata_digest);
    run.generation = in.u64();
    run.file_size = in.u64();
    run.parent_begin = in.u32();
    run.rows = in.u32();
  }
  return Status::OK();
}

Status WrapManifest(std::string_view prefix, std::string_view payload,
                    std::string *out) {
  fts::format::Sha256 hash;
  auto status = hash.update(payload);
  if (!status.ok()) {
    return status;
  }
  out->append(prefix);
  fts::format::AppendU64(payload.size(), out);
  AppendIdentity(hash.digest(), out);
  out->append(payload);
  return Status::OK();
}

std::string EncodeFtsBase(const FtsBaseDescriptor &base) {
  std::string bytes;
  fts::format::AppendU32(base.format_version, &bytes);
  fts::format::AppendU32(base.minimum_reader_version, &bytes);
  fts::format::AppendU64(base.required_features, &bytes);
  fts::format::AppendU64(base.generation, &bytes);
  fts::format::AppendU64(base.row_count, &bytes);
  bytes.append(reinterpret_cast<const char *>(base.base_id.data()),
               base.base_id.size());
  bytes.append(reinterpret_cast<const char *>(base.metadata_digest.data()),
               base.metadata_digest.size());
  return bytes;
}

bool DecodeFtsBase(std::string_view bytes, FtsBaseDescriptor *base) {
  // Fixed v1 record within a length-delimited field. Future optional resource
  // entries use separate block fields, not trailing bytes in this record.
  if (bytes.size() != 80) {
    return false;
  }
  fts::format::Decoder decoder(bytes);
  base->format_version = decoder.u32();
  base->minimum_reader_version = decoder.u32();
  base->required_features = decoder.u64();
  base->generation = decoder.u64();
  base->row_count = decoder.u64();
  auto id = decoder.take(base->base_id.size());
  std::copy(id.begin(), id.end(), base->base_id.begin());
  auto digest = decoder.take(base->metadata_digest.size());
  std::copy(digest.begin(), digest.end(), base->metadata_digest.begin());
  return decoder.done();
}

//! Mirror of proto BaseIndexParams, shared by all vector index params.
struct BaseParams {
  MetricType metric_type{MetricType::UNDEFINED};
  QuantizeType quantize_type{QuantizeType::UNDEFINED};
  // Whether the quantizer_param sub-message is present. The protobuf-based
  // converter called mutable_quantizer_param() for every index type except
  // HNSW_RABITQ, so presence must be reproduced exactly to keep the encoded
  // bytes identical.
  bool has_quantizer_param{false};
  QuantizerParam quantizer_param{};
};

void EncodeBase(const BaseParams &base, std::string *out) {
  Writer w(out);
  w.put_varint(f_base::kMetricType,
               static_cast<uint64_t>(
                   wire::ToNumber(MetricTypeCodeBook::Get(base.metric_type))));
  w.put_varint(f_base::kQuantizeType,
               static_cast<uint64_t>(wire::ToNumber(
                   QuantizeTypeCodeBook::Get(base.quantize_type))));
  if (base.has_quantizer_param) {
    std::string quantizer;
    Writer qw(&quantizer);
    qw.put_bool(f_quantizer::kEnableRotate,
                base.quantizer_param.enable_rotate());
    if (base.quantize_type == QuantizeType::PQ) {
      qw.put_varint(f_quantizer::kNumChunk, base.quantizer_param.num_chunk(),
                    false);
      qw.put_varint(f_quantizer::kNumBits, base.quantizer_param.num_bits(),
                    false);
      qw.put_varint(f_quantizer::kFastScan, base.quantizer_param.fast_scan(),
                    false);
      qw.put_varint(f_quantizer::kOpqIter, base.quantizer_param.opq_iter(),
                    false);
      qw.put_varint(f_quantizer::kOpqPqIter, base.quantizer_param.opq_pq_iter(),
                    false);
    } else {
      // Omit defaults to preserve existing manifest bytes.
      if (base.quantizer_param.total_bits() != 7)
        qw.put_varint(f_quantizer::kTotalBits,
                      base.quantizer_param.total_bits());
      if (base.quantizer_param.num_clusters() != 16)
        qw.put_varint(f_quantizer::kNumClusters,
                      base.quantizer_param.num_clusters());
      if (base.quantizer_param.sample_count() != 0)
        qw.put_varint(f_quantizer::kSampleCount,
                      base.quantizer_param.sample_count());
      if (base.quantizer_param.n_iters() != 20)
        qw.put_varint(f_quantizer::kNIters, base.quantizer_param.n_iters());
    }
    w.put_message(f_base::kQuantizerParam, quantizer);
  }
}

BaseParams DecodeBase(std::string_view buf) {
  BaseParams base;
  std::vector<std::string_view> quantizer_messages;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_base::kMetricType:
        base.metric_type = MetricTypeCodeBook::Get(
            wire::FromNumber<wire::MetricType>(r.int32_value()));
        break;
      case f_base::kQuantizeType:
        base.quantize_type = QuantizeTypeCodeBook::Get(
            wire::FromNumber<wire::QuantizeType>(r.int32_value()));
        break;
      case f_base::kQuantizerParam:
        base.has_quantizer_param = true;
        quantizer_messages.push_back(r.bytes());
        break;
      default:
        break;
    }
  }
  // PQ and RaBitQ historically use the same nested field numbers. Decode
  // after reading the enclosing type, regardless of protobuf field order.
  for (const auto message : quantizer_messages) {
    Reader qr(message);
    auto &q = base.quantizer_param;
    while (qr.next()) {
      if (qr.field() == f_quantizer::kEnableRotate) {
        q.set_enable_rotate(qr.bool_value());
      } else if (base.quantize_type == QuantizeType::PQ) {
        switch (qr.field()) {
          case f_quantizer::kNumChunk:
            q.set_num_chunk(qr.int32_value());
            break;
          case f_quantizer::kNumBits:
            q.set_num_bits(qr.int32_value());
            break;
          case f_quantizer::kFastScan:
            q.set_fast_scan(qr.bool_value());
            break;
          case f_quantizer::kOpqIter:
            q.set_opq_iter(qr.uint32_value());
            break;
          case f_quantizer::kOpqPqIter:
            q.set_opq_pq_iter(qr.uint32_value());
            break;
          default:
            break;
        }
      } else {
        switch (qr.field()) {
          case f_quantizer::kTotalBits:
            q.set_total_bits(qr.int32_value());
            break;
          case f_quantizer::kNumClusters:
            q.set_num_clusters(qr.int32_value());
            break;
          case f_quantizer::kSampleCount:
            q.set_sample_count(qr.int32_value());
            break;
          case f_quantizer::kNIters:
            q.set_n_iters(qr.int32_value());
            break;
          default:
            break;
        }
      }
    }
  }
  return base;
}

//! Builds the base params of an index that carries a quantizer_param.
template <typename Params>
BaseParams MakeBase(const Params *params) {
  BaseParams base;
  base.metric_type = params->metric_type();
  base.quantize_type = params->quantize_type();
  base.has_quantizer_param = true;
  base.quantizer_param = params->quantizer_param();
  return base;
}

void EncodeHnsw(const HnswIndexParams *params, std::string *out) {
  std::string base;
  EncodeBase(MakeBase(params), &base);
  Writer w(out);
  w.put_message(f_hnsw::kBase, base);
  w.put_varint(f_hnsw::kM, static_cast<uint64_t>(params->m()));
  w.put_varint(f_hnsw::kEfConstruction,
               static_cast<uint64_t>(params->ef_construction()));
  w.put_bool(f_hnsw::kUseContiguousMemory, params->use_contiguous_memory());
  w.put_bool(f_hnsw::kUseFlatContiguousMemory,
             params->use_flat_contiguous_memory());
  if (params->flat_data_type() != DataType::VECTOR_FP32) {
    w.put_varint(f_hnsw::kFlatDataType,
                 static_cast<uint64_t>(wire::ToNumber(
                     DataTypeCodeBook::Get(params->flat_data_type()))));
  }
}

HnswIndexParams::OPtr DecodeHnsw(std::string_view buf) {
  BaseParams base;
  int32_t m = 0;
  int32_t ef_construction = 0;
  bool use_contiguous_memory = false;
  bool use_flat_contiguous_memory = false;
  DataType flat_data_type = DataType::VECTOR_FP32;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_hnsw::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_hnsw::kM:
        m = r.int32_value();
        break;
      case f_hnsw::kEfConstruction:
        ef_construction = r.int32_value();
        break;
      case f_hnsw::kUseContiguousMemory:
        use_contiguous_memory = r.bool_value();
        break;
      case f_hnsw::kUseFlatContiguousMemory:
        use_flat_contiguous_memory = r.bool_value();
        break;
      case f_hnsw::kFlatDataType:
        flat_data_type = DataTypeCodeBook::Get(
            wire::FromNumber<wire::DataType>(r.int32_value()));
        break;
      default:
        break;
    }
  }
  return std::make_shared<HnswIndexParams>(
      base.metric_type, m, ef_construction, base.quantize_type,
      use_contiguous_memory, base.quantizer_param, use_flat_contiguous_memory,
      flat_data_type);
}

void EncodeHnswRabitq(const HnswRabitqIndexParams *params, std::string *out) {
  // NOTE: unlike the other vector indexes, the protobuf converter never
  // touched quantizer_param here, so the sub-message must stay absent.
  BaseParams base;
  base.metric_type = params->metric_type();
  base.quantize_type = params->quantize_type();
  base.has_quantizer_param = false;

  std::string base_buf;
  EncodeBase(base, &base_buf);
  Writer w(out);
  w.put_message(f_hnsw_rabitq::kBase, base_buf);
  w.put_varint(f_hnsw_rabitq::kM, static_cast<uint64_t>(params->m()));
  w.put_varint(f_hnsw_rabitq::kEfConstruction,
               static_cast<uint64_t>(params->ef_construction()));
  w.put_varint(f_hnsw_rabitq::kTotalBits,
               static_cast<uint64_t>(params->total_bits()));
  w.put_varint(f_hnsw_rabitq::kNumClusters,
               static_cast<uint64_t>(params->num_clusters()));
  w.put_varint(f_hnsw_rabitq::kSampleCount,
               static_cast<uint64_t>(params->sample_count()));
}

HnswRabitqIndexParams::OPtr DecodeHnswRabitq(std::string_view buf) {
  BaseParams base;
  int32_t m = 0;
  int32_t ef_construction = 0;
  int32_t total_bits = 0;
  int32_t num_clusters = 0;
  int32_t sample_count = 0;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_hnsw_rabitq::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_hnsw_rabitq::kM:
        m = r.int32_value();
        break;
      case f_hnsw_rabitq::kEfConstruction:
        ef_construction = r.int32_value();
        break;
      case f_hnsw_rabitq::kTotalBits:
        total_bits = r.int32_value();
        break;
      case f_hnsw_rabitq::kNumClusters:
        num_clusters = r.int32_value();
        break;
      case f_hnsw_rabitq::kSampleCount:
        sample_count = r.int32_value();
        break;
      default:
        break;
    }
  }
  return std::make_shared<HnswRabitqIndexParams>(base.metric_type, total_bits,
                                                 num_clusters, m,
                                                 ef_construction, sample_count);
}

//! Like HNSW_RABITQ, the protobuf converter never touched quantizer_param
//! here, so the sub-message must stay absent to keep the bytes identical.
void EncodeIvfRabitq(const IvfRabitqIndexParams *params, std::string *out) {
  BaseParams base;
  base.metric_type = params->metric_type();
  base.quantize_type = params->quantize_type();
  base.has_quantizer_param = false;

  std::string base_buf;
  EncodeBase(base, &base_buf);
  Writer w(out);
  w.put_message(f_ivf_rabitq::kBase, base_buf);
  w.put_varint(f_ivf_rabitq::kNList, static_cast<uint64_t>(params->nlist()));
  w.put_varint(f_ivf_rabitq::kTotalBits,
               static_cast<uint64_t>(params->total_bits()));
  w.put_varint(f_ivf_rabitq::kSampleCount,
               static_cast<uint64_t>(params->sample_count()));
}

IvfRabitqIndexParams::OPtr DecodeIvfRabitq(std::string_view buf) {
  BaseParams base;
  int32_t nlist = 0;
  int32_t total_bits = 0;
  int32_t sample_count = 0;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_ivf_rabitq::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_ivf_rabitq::kNList:
        nlist = r.int32_value();
        break;
      case f_ivf_rabitq::kTotalBits:
        total_bits = r.int32_value();
        break;
      case f_ivf_rabitq::kSampleCount:
        sample_count = r.int32_value();
        break;
      default:
        break;
    }
  }
  return std::make_shared<IvfRabitqIndexParams>(base.metric_type, nlist,
                                                total_bits, sample_count);
}

void EncodeFlat(const FlatIndexParams *params, std::string *out) {
  std::string base;
  EncodeBase(MakeBase(params), &base);
  Writer w(out);
  w.put_message(f_flat::kBase, base);
  w.put_bool(f_flat::kUseContiguousMemory, params->use_contiguous_memory());
  if (params->storage_data_type() != DataType::UNDEFINED) {
    w.put_varint(f_flat::kStorageDataType,
                 static_cast<uint64_t>(wire::ToNumber(
                     DataTypeCodeBook::Get(params->storage_data_type()))));
  }
}

FlatIndexParams::OPtr DecodeFlat(std::string_view buf) {
  BaseParams base;
  bool use_contiguous_memory = false;
  DataType storage_data_type = DataType::UNDEFINED;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_flat::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_flat::kUseContiguousMemory:
        use_contiguous_memory = r.bool_value();
        break;
      case f_flat::kStorageDataType:
        storage_data_type = DataTypeCodeBook::Get(
            wire::FromNumber<wire::DataType>(r.int32_value()));
        break;
      default:
        break;
    }
  }
  return std::make_shared<FlatIndexParams>(
      base.metric_type, base.quantize_type, base.quantizer_param,
      use_contiguous_memory, storage_data_type);
}

void EncodeIvf(const IVFIndexParams *params, std::string *out) {
  std::string base;
  EncodeBase(MakeBase(params), &base);
  Writer w(out);
  w.put_message(f_ivf::kBase, base);
  w.put_varint(f_ivf::kNList, static_cast<uint64_t>(params->n_list()));
  w.put_varint(f_ivf::kNIters, static_cast<uint64_t>(params->n_iters()));
  w.put_bool(f_ivf::kUseSoar, params->use_soar());
  // Mirror canonical RaBitQ settings for older readers, retaining the legacy
  // field numbers and default omission. There is no second in-memory source.
  if (params->quantize_type() == QuantizeType::RABITQ &&
      params->quantizer_param().total_bits() !=
          core_interface::kDefaultRabitqTotalBits) {
    w.put_varint(f_ivf::kTotalBits,
                 static_cast<uint64_t>(params->quantizer_param().total_bits()));
  }
  if (params->quantize_type() == QuantizeType::RABITQ &&
      params->quantizer_param().sample_count() != 0) {
    w.put_varint(
        f_ivf::kSampleCount,
        static_cast<uint64_t>(params->quantizer_param().sample_count()));
  }
}

IVFIndexParams::OPtr DecodeIvf(std::string_view buf) {
  BaseParams base;
  int32_t n_list = 0;
  int32_t n_iters = 0;
  bool use_soar = false;
  int32_t total_bits = core_interface::kDefaultRabitqTotalBits;
  int32_t sample_count = 0;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_ivf::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_ivf::kNList:
        n_list = r.int32_value();
        break;
      case f_ivf::kNIters:
        n_iters = r.int32_value();
        break;
      case f_ivf::kTotalBits:
        total_bits = r.int32_value();
        break;
      case f_ivf::kSampleCount:
        sample_count = r.int32_value();
        break;
      case f_ivf::kUseSoar:
        use_soar = r.bool_value();
        break;
      default:
        break;
    }
  }
  if (base.quantize_type == QuantizeType::RABITQ) {
    // Old builds used the outer values even if the nested values differed.
    // Missing fields meant 7 bits / automatic sampling in those builds.
    base.quantizer_param.set_total_bits(total_bits);
    base.quantizer_param.set_sample_count(sample_count);
  }
  return std::make_shared<IVFIndexParams>(base.metric_type, n_list, n_iters,
                                          use_soar, base.quantize_type,
                                          base.quantizer_param);
}

void EncodeDiskAnn(const DiskAnnIndexParams *params, std::string *out) {
  std::string base;
  EncodeBase(MakeBase(params), &base);
  Writer w(out);
  w.put_message(f_diskann::kBase, base);
  w.put_varint(f_diskann::kMaxDegree,
               static_cast<uint64_t>(params->max_degree()));
  w.put_varint(f_diskann::kListSize,
               static_cast<uint64_t>(params->list_size()));
  w.put_varint(f_diskann::kPqChunkNum,
               static_cast<uint64_t>(params->pq_chunk_num()));
}

DiskAnnIndexParams::OPtr DecodeDiskAnn(std::string_view buf) {
  BaseParams base;
  int32_t max_degree = 0;
  int32_t list_size = 0;
  int32_t pq_chunk_num = 0;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_diskann::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_diskann::kMaxDegree:
        max_degree = r.int32_value();
        break;
      case f_diskann::kListSize:
        list_size = r.int32_value();
        break;
      case f_diskann::kPqChunkNum:
        pq_chunk_num = r.int32_value();
        break;
      default:
        break;
    }
  }
  return std::make_shared<DiskAnnIndexParams>(
      base.metric_type, max_degree, list_size, pq_chunk_num, base.quantize_type,
      base.quantizer_param);
}

void EncodeVamana(const VamanaIndexParams *params, std::string *out) {
  std::string base;
  EncodeBase(MakeBase(params), &base);
  Writer w(out);
  w.put_message(f_vamana::kBase, base);
  w.put_varint(f_vamana::kMaxDegree,
               static_cast<uint64_t>(params->max_degree()));
  w.put_varint(f_vamana::kSearchListSize,
               static_cast<uint64_t>(params->search_list_size()));
  w.put_float(f_vamana::kAlpha, params->alpha());
  w.put_bool(f_vamana::kSaturateGraph, params->saturate_graph());
  w.put_bool(f_vamana::kUseContiguousMemory, params->use_contiguous_memory());
  w.put_bool(f_vamana::kUseIdMap, params->use_id_map());
  w.put_bool(f_vamana::kTwoPassBuild, params->two_pass_build());
  w.put_bool(f_vamana::kUseFlatContiguousMemory,
             params->use_flat_contiguous_memory());
  if (params->flat_data_type() != DataType::VECTOR_FP32) {
    w.put_varint(f_vamana::kFlatDataType,
                 static_cast<uint64_t>(wire::ToNumber(
                     DataTypeCodeBook::Get(params->flat_data_type()))));
  }
}

VamanaIndexParams::OPtr DecodeVamana(std::string_view buf) {
  BaseParams base;
  int32_t max_degree = 0;
  int32_t search_list_size = 0;
  float alpha = 0.0f;
  bool saturate_graph = false;
  bool use_contiguous_memory = false;
  bool use_id_map = false;
  bool two_pass_build = false;
  bool use_flat_contiguous_memory = false;
  DataType flat_data_type = DataType::VECTOR_FP32;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_vamana::kBase:
        base = DecodeBase(r.bytes());
        break;
      case f_vamana::kMaxDegree:
        max_degree = r.int32_value();
        break;
      case f_vamana::kSearchListSize:
        search_list_size = r.int32_value();
        break;
      case f_vamana::kAlpha:
        alpha = r.float_value();
        break;
      case f_vamana::kSaturateGraph:
        saturate_graph = r.bool_value();
        break;
      case f_vamana::kUseContiguousMemory:
        use_contiguous_memory = r.bool_value();
        break;
      case f_vamana::kUseIdMap:
        use_id_map = r.bool_value();
        break;
      case f_vamana::kTwoPassBuild:
        two_pass_build = r.bool_value();
        break;
      case f_vamana::kUseFlatContiguousMemory:
        use_flat_contiguous_memory = r.bool_value();
        break;
      case f_vamana::kFlatDataType:
        flat_data_type = DataTypeCodeBook::Get(
            wire::FromNumber<wire::DataType>(r.int32_value()));
        break;
      default:
        break;
    }
  }
  return std::make_shared<VamanaIndexParams>(
      base.metric_type, max_degree, search_list_size, alpha, saturate_graph,
      use_contiguous_memory, use_id_map, base.quantize_type,
      base.quantizer_param, two_pass_build, use_flat_contiguous_memory,
      flat_data_type);
}

void EncodeInvert(const InvertIndexParams *params, std::string *out) {
  Writer w(out);
  w.put_bool(f_invert::kEnableRangeOptimization,
             params->enable_range_optimization());
  w.put_bool(f_invert::kEnableExtendedWildcard,
             params->enable_extended_wildcard());
}

InvertIndexParams::OPtr DecodeInvert(std::string_view buf) {
  bool enable_range_optimization = false;
  bool enable_extended_wildcard = false;
  Reader r(buf);
  while (r.next()) {
    if (r.field() == f_invert::kEnableRangeOptimization) {
      enable_range_optimization = r.bool_value();
    } else if (r.field() == f_invert::kEnableExtendedWildcard) {
      enable_extended_wildcard = r.bool_value();
    }
  }
  return std::make_shared<InvertIndexParams>(enable_range_optimization,
                                             enable_extended_wildcard);
}

void EncodeFts(const FtsIndexParams *params, std::string *out) {
  Writer w(out);
  w.put_string(f_fts::kTokenizerName, params->tokenizer_name());
  for (const auto &filter : params->filters()) {
    w.add_string(f_fts::kFilters, filter);
  }
  w.put_string(f_fts::kExtraParams, params->extra_params());
}

FtsIndexParams::Ptr DecodeFts(std::string_view buf) {
  std::string tokenizer_name;
  std::vector<std::string> filters;
  std::string extra_params;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_fts::kTokenizerName:
        tokenizer_name = r.string_value();
        break;
      case f_fts::kFilters:
        filters.push_back(r.string_value());
        break;
      case f_fts::kExtraParams:
        extra_params = r.string_value();
        break;
      default:
        break;
    }
  }
  return std::make_shared<FtsIndexParams>(tokenizer_name, std::move(filters),
                                          extra_params);
}

}  // namespace

void ManifestCodec::EncodeIndexParams(const IndexParams *params,
                                      std::string *out) {
  if (params == nullptr) {
    return;
  }
  Writer w(out);
  std::string payload;
  switch (params->type()) {
    case IndexType::INVERT:
      if (auto *p = dynamic_cast<const InvertIndexParams *>(params)) {
        EncodeInvert(p, &payload);
        w.put_message(f_index_params::kInvert, payload);
      }
      break;
    case IndexType::HNSW:
      if (auto *p = dynamic_cast<const HnswIndexParams *>(params)) {
        EncodeHnsw(p, &payload);
        w.put_message(f_index_params::kHnsw, payload);
      }
      break;
    case IndexType::FLAT:
      if (auto *p = dynamic_cast<const FlatIndexParams *>(params)) {
        EncodeFlat(p, &payload);
        w.put_message(f_index_params::kFlat, payload);
      }
      break;
    case IndexType::IVF:
      if (auto *p = dynamic_cast<const IVFIndexParams *>(params)) {
        EncodeIvf(p, &payload);
        w.put_message(f_index_params::kIvf, payload);
      }
      break;
    case IndexType::HNSW_RABITQ:
      if (auto *p = dynamic_cast<const HnswRabitqIndexParams *>(params)) {
        EncodeHnswRabitq(p, &payload);
        w.put_message(f_index_params::kHnswRabitq, payload);
      }
      break;
    case IndexType::IVF_RABITQ:
      if (auto *p = dynamic_cast<const IvfRabitqIndexParams *>(params)) {
        EncodeIvfRabitq(p, &payload);
        w.put_message(f_index_params::kIvfRabitq, payload);
      }
      break;
    case IndexType::VAMANA:
      if (auto *p = dynamic_cast<const VamanaIndexParams *>(params)) {
        EncodeVamana(p, &payload);
        w.put_message(f_index_params::kVamana, payload);
      }
      break;
    case IndexType::FTS:
      if (auto *p = dynamic_cast<const FtsIndexParams *>(params)) {
        EncodeFts(p, &payload);
        w.put_message(f_index_params::kFts, payload);
      }
      break;
    case IndexType::DISKANN:
      if (auto *p = dynamic_cast<const DiskAnnIndexParams *>(params)) {
        EncodeDiskAnn(p, &payload);
        w.put_message(f_index_params::kDiskann, payload);
      }
      break;
    default:
      break;
  }
}

std::optional<size_t> ManifestCodec::FtsIndexParamsSize(
    const FtsIndexParams &params, size_t limit) {
  // Each length-delimited tag in EncodeFts and its outer oneof fits one byte.
  static_assert(f_fts::kTokenizerName < 16 && f_fts::kFilters < 16 &&
                f_fts::kExtraParams < 16 && f_index_params::kFts < 16);
  size_t bytes = 0;
  auto add = [&](size_t length) {
    size_t header = 2;
    for (size_t n = length; n >= 128; n >>= 7) {
      ++header;
    }
    if (length > limit - bytes || header > limit - bytes - length) {
      return false;
    }
    bytes += header + length;
    return true;
  };
  if ((!params.tokenizer_name().empty() &&
       !add(params.tokenizer_name().size())) ||
      (!params.extra_params().empty() && !add(params.extra_params().size()))) {
    return std::nullopt;
  }
  for (const auto &filter : params.filters()) {
    if (!add(filter.size())) {
      return std::nullopt;
    }
  }
  const size_t payload = bytes;
  bytes = 0;
  return add(payload) ? std::optional<size_t>(bytes) : std::nullopt;
}

IndexParams::Ptr ManifestCodec::DecodeIndexParams(std::string_view buf) {
  // oneof semantics: the last branch present on the wire wins.
  IndexParams::Ptr params;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_index_params::kInvert:
        params = DecodeInvert(r.bytes());
        break;
      case f_index_params::kHnsw:
        params = DecodeHnsw(r.bytes());
        break;
      case f_index_params::kFlat:
        params = DecodeFlat(r.bytes());
        break;
      case f_index_params::kIvf:
        params = DecodeIvf(r.bytes());
        break;
      case f_index_params::kHnswRabitq:
        params = DecodeHnswRabitq(r.bytes());
        break;
      case f_index_params::kIvfRabitq:
        params = DecodeIvfRabitq(r.bytes());
        break;
      case f_index_params::kVamana:
        params = DecodeVamana(r.bytes());
        break;
      case f_index_params::kFts:
        params = DecodeFts(r.bytes());
        break;
      case f_index_params::kDiskann:
        params = DecodeDiskAnn(r.bytes());
        break;
      default:
        break;
    }
  }
  return params;
}

void ManifestCodec::EncodeFieldSchema(const FieldSchema &field,
                                      std::string *out) {
  Writer w(out);
  w.put_string(f_field::kName, field.name());
  w.put_varint(f_field::kDataType,
               static_cast<uint64_t>(
                   wire::ToNumber(DataTypeCodeBook::Get(field.data_type()))));
  w.put_varint(f_field::kDimension, field.dimension());
  w.put_bool(f_field::kNullable, field.nullable());
  auto index_params = field.index_params();
  if (index_params) {
    std::string payload;
    EncodeIndexParams(index_params.get(), &payload);
    w.put_message(f_field::kIndexParams, payload);
  }
}

FieldSchema::Ptr ManifestCodec::DecodeFieldSchema(std::string_view buf) {
  auto field = std::make_shared<FieldSchema>();
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_field::kName:
        field->set_name(r.string_value());
        break;
      case f_field::kDataType:
        field->set_data_type(DataTypeCodeBook::Get(
            wire::FromNumber<wire::DataType>(r.int32_value())));
        break;
      case f_field::kDimension:
        field->set_dimension(r.uint32_value());
        break;
      case f_field::kNullable:
        field->set_nullable(r.bool_value());
        break;
      case f_field::kIndexParams:
        field->set_index_params(DecodeIndexParams(r.bytes()));
        break;
      default:
        break;
    }
  }
  return field;
}

void ManifestCodec::EncodeCollectionSchema(const CollectionSchema &schema,
                                           std::string *out) {
  Writer w(out);
  w.put_string(f_collection::kName, schema.name());
  for (const auto &field : schema.fields()) {
    std::string payload;
    EncodeFieldSchema(*field, &payload);
    w.put_message(f_collection::kFields, payload);
  }
  w.put_varint(f_collection::kMaxDocCountPerSegment,
               schema.max_doc_count_per_segment());
}

CollectionSchema::Ptr ManifestCodec::DecodeCollectionSchema(
    std::string_view buf) {
  auto schema = std::make_shared<CollectionSchema>();
  // The protobuf-based converter read max_doc_count_per_segment straight from
  // the wire, so a message without the field decoded to zero rather than to
  // the C++ default. Mirror that to stay compatible with such manifests.
  schema->set_max_doc_count_per_segment(0);
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_collection::kName:
        schema->set_name(r.string_value());
        break;
      case f_collection::kFields:
        schema->add_field(DecodeFieldSchema(r.bytes()));
        break;
      case f_collection::kMaxDocCountPerSegment:
        schema->set_max_doc_count_per_segment(r.varint());
        break;
      default:
        break;
    }
  }
  return schema;
}

void ManifestCodec::EncodeBlockMeta(const BlockMeta &meta, std::string *out) {
  Writer w(out);
  w.put_varint(f_block::kBlockId, meta.id());
  w.put_varint(f_block::kBlockType, static_cast<uint64_t>(wire::ToNumber(
                                        BlockTypeCodeBook::Get(meta.type()))));
  w.put_varint(f_block::kMinDocId, meta.min_doc_id());
  w.put_varint(f_block::kMaxDocId, meta.max_doc_id());
  w.put_varint(f_block::kDocCount, meta.doc_count());
  for (const auto &column : meta.columns()) {
    w.add_string(f_block::kColumns, column);
  }
  if (meta.fts_base_) {
    w.put_message(f_block::kFtsBase, EncodeFtsBase(*meta.fts_base_));
  }
  if (meta.fts_writing_) {
    w.put_message(f_block::kFtsWriting, EncodeWriting(*meta.fts_writing_));
  }
  if (meta.managed_scalar_directory_) {
    w.put_bool(f_block::kManagedScalarDirectory, true);
  }
}

BlockMeta::Ptr ManifestCodec::DecodeBlockMeta(std::string_view buf,
                                              Status *error) {
  Status local_error;
  if (!error) {
    error = &local_error;
  }
  *error = Status::OK();
  auto meta = std::make_shared<BlockMeta>();
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_block::kBlockId:
        meta->set_id(r.uint32_value());
        break;
      case f_block::kBlockType:
        meta->set_type(BlockTypeCodeBook::Get(
            wire::FromNumber<wire::BlockType>(r.int32_value())));
        break;
      case f_block::kMinDocId:
        meta->set_min_doc_id(r.varint());
        break;
      case f_block::kMaxDocId:
        meta->set_max_doc_id(r.varint());
        break;
      case f_block::kDocCount:
        meta->set_doc_count(r.uint32_value());
        break;
      case f_block::kColumns:
        meta->add_column(r.string_value());
        break;
      case f_block::kManagedScalarDirectory:
        if (r.wire_type() != pbwire::kVarint || r.varint() != 1 ||
            meta->managed_scalar_directory_) {
          *error = Status::InternalError(
              "Malformed or duplicate scalar directory layout");
          return nullptr;
        }
        meta->managed_scalar_directory_ = true;
        break;
      case f_block::kFtsWriting:
        if (r.wire_type() != pbwire::kLenDelim || meta->fts_writing_) {
          *error = Status::InternalError("Malformed or duplicate FTS run set");
          return nullptr;
        }
        meta->fts_writing_.emplace();
        *error = DecodeWriting(r.bytes(), &*meta->fts_writing_);
        if (!error->ok()) {
          return nullptr;
        }
        break;
      case f_block::kFtsBase:
        if (r.wire_type() != pbwire::kLenDelim || meta->fts_base_) {
          *error = Status::InternalError("Malformed or duplicate FTS base");
          return nullptr;
        }
        meta->fts_base_.emplace();
        if (!DecodeFtsBase(r.bytes(), &*meta->fts_base_)) {
          *error = Status::InternalError("Malformed FTS base descriptor");
          return nullptr;
        }
        break;
      default:
        break;
    }
  }
  *error = r.ok() ? ValidateFtsBase(*meta)
                  : Status::InternalError("Malformed block metadata");
  return error->ok() ? meta : nullptr;
}

void ManifestCodec::EncodeSegmentMeta(const SegmentMeta &meta,
                                      std::string *out) {
  Writer w(out);
  w.put_varint(f_segment::kSegmentId, meta.id());
  for (const auto &block : meta.persisted_blocks()) {
    std::string payload;
    EncodeBlockMeta(block, &payload);
    w.put_message(f_segment::kPersistedBlocks, payload);
  }
  if (meta.has_writing_forward_block()) {
    std::string payload;
    EncodeBlockMeta(meta.writing_forward_block().value(), &payload);
    w.put_message(f_segment::kWritingForwardBlock, payload);
  }
  for (const auto &field : meta.indexed_vector_fields()) {
    w.add_string(f_segment::kIndexedVectorFields, field);
  }
}

SegmentMeta::Ptr ManifestCodec::DecodeSegmentMeta(std::string_view buf,
                                                  Status *error) {
  Status local_error;
  if (!error) {
    error = &local_error;
  }
  *error = Status::OK();
  auto meta = std::make_shared<SegmentMeta>(0);
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_segment::kSegmentId:
        meta->set_id(r.uint32_value());
        break;
      case f_segment::kPersistedBlocks: {
        auto block = DecodeBlockMeta(r.bytes(), error);
        if (!block) {
          return nullptr;
        }
        meta->add_persisted_block(*block);
        break;
      }
      case f_segment::kWritingForwardBlock: {
        auto block = DecodeBlockMeta(r.bytes(), error);
        if (!block) {
          return nullptr;
        }
        meta->set_writing_forward_block(*block);
        break;
      }
      case f_segment::kIndexedVectorFields:
        meta->add_indexed_vector_field(r.string_value());
        break;
      default:
        break;
    }
  }
  if (!r.ok()) {
    *error = Status::InternalError("Malformed segment metadata");
    return nullptr;
  }
  return meta;
}

std::array<uint8_t, 32> ManifestCodec::SchemaIdentity(
    const CollectionSchema &schema) {
  std::string bytes;
  EncodeCollectionSchema(schema, &bytes);
  fts::format::Sha256 hash;
  hash.update(bytes);
  return hash.digest();
}

Status ManifestCodec::Encode(const ManifestData &data, std::string *out) {
  bool custom = false;
  bool writing = false;
  auto status = ValidateFtsBases(data, &custom, &writing);
  if (!status.ok()) {
    return status;
  }
  std::string encoded;
  Writer w(&encoded);
  w.put_varint(f_manifest::kVersion, data.version);
  if (data.schema) {
    std::string payload;
    EncodeCollectionSchema(*data.schema, &payload);
    w.put_message(f_manifest::kSchema, payload);
  }
  w.put_bool(f_manifest::kEnableMmap, data.enable_mmap);
  if (data.prefer_sealed_fts) {
    w.put_bool(f_manifest::kPreferSealedFts, true);
  }
  for (const auto &meta : data.persisted_segment_metas) {
    if (!meta) {
      continue;
    }
    std::string payload;
    EncodeSegmentMeta(*meta, &payload);
    w.put_message(f_manifest::kPersistedSegmentMetas, payload);
  }
  if (data.writing_segment_meta) {
    std::string payload;
    EncodeSegmentMeta(*data.writing_segment_meta, &payload);
    w.put_message(f_manifest::kWritingSegmentMeta, payload);
  }
  w.put_varint(f_manifest::kIdMapPathSuffix, data.id_map_path_suffix);
  w.put_varint(f_manifest::kDeleteSnapshotPathSuffix,
               data.delete_snapshot_path_suffix);
  w.put_varint(f_manifest::kNextSegmentId, data.next_segment_id);
  w.put_bool(f_manifest::kUseFtsRuns, writing || data.use_fts_runs);
  if (writing || data.use_fts_runs || data.writing_protocol) {
    encoded.insert(encoded.begin(), '\0');  // Ordinary committed candidate.
    return WrapManifest(kWritingManifestPrefix, encoded, out);
  }
  if (custom || data.requires_commit_record) {
    return WrapManifest(kFtsManifestPrefix, encoded, out);
  }
  out->append(encoded);
  return Status::OK();
}

Result<std::string> ManifestCodec::GateLegacyBaseline(std::string_view bytes,
                                                      size_t limit) {
  ManifestData legacy;
  if (bytes.empty() || bytes.front() == '\0' || !Decode(bytes, &legacy).ok()) {
    return tl::make_unexpected(
        Status::FailedPrecondition("Bootstrap requires a legacy checkpoint"));
  }
  constexpr size_t overhead = kWritingManifestPrefix.size() + sizeof(uint64_t) +
                              fts::format::Digest{}.size() + 1;
  const size_t max_bytes = limit > overhead ? limit - overhead : 0;
  std::string canonical;
  if (bytes.size() > max_bytes) {
    auto status = Encode(legacy, &canonical);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    if (canonical.size() > max_bytes) {
      return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                        "Bootstrap exceeds manifest budget"});
    }
    bytes = canonical;
  }
  std::string payload(1, '\1');
  payload.append(bytes);
  std::string out;
  auto status = WrapManifest(kWritingManifestPrefix, payload, &out);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return out;
}

Status ManifestCodec::Decode(std::string_view buf, ManifestData *data) {
  bool gated = !buf.empty() && buf.front() == '\0';
  bool writing = false;
  bool baseline = false;
  if (gated) {
    writing =
        buf.substr(0, kWritingManifestPrefix.size()) == kWritingManifestPrefix;
    if (!writing &&
        buf.substr(0, kFtsManifestPrefix.size()) != kFtsManifestPrefix) {
      return Status::NotSupported("Unsupported manifest envelope");
    }
    fts::format::Decoder decoder(buf.substr(kFtsManifestPrefix.size()));
    uint64_t length = decoder.u64();
    auto digest = decoder.take(32);
    auto payload = decoder.take(length);
    if (!decoder.done()) {
      return Status::InternalError("Truncated manifest envelope");
    }
    fts::format::Sha256 hash;
    auto status = hash.update(payload);
    if (!status.ok()) {
      return status;
    }
    auto expected = hash.digest();
    if (digest !=
        std::string_view(reinterpret_cast<const char *>(expected.data()),
                         expected.size())) {
      return Status::InternalError("Manifest checksum mismatch");
    }
    buf = payload;
    if (writing) {
      if (buf.empty() || (buf.front() != '\0' && buf.front() != '\1')) {
        return Status::NotSupported("Unknown FTS writing manifest role");
      }
      baseline = buf.front() == '\1';
      buf.remove_prefix(1);
    }
  }
  // Decode into a candidate so failures cannot publish partial metadata.
  ManifestData candidate;
  candidate.requires_commit_record = gated;
  candidate.writing_protocol = writing;
  candidate.bootstrap_baseline = baseline;
  ManifestData *destination = data;
  data = &candidate;
  Status status;
  Reader r(buf);
  while (r.next()) {
    switch (r.field()) {
      case f_manifest::kVersion:
        data->version = r.uint32_value();
        break;
      case f_manifest::kSchema:
        data->schema = DecodeCollectionSchema(r.bytes());
        break;
      case f_manifest::kPreferSealedFts:
        data->prefer_sealed_fts = r.bool_value();
        break;
      case f_manifest::kEnableMmap:
        data->enable_mmap = r.bool_value();
        break;
      case f_manifest::kPersistedSegmentMetas: {
        auto segment = DecodeSegmentMeta(r.bytes(), &status);
        if (!segment) {
          return status;
        }
        data->persisted_segment_metas.push_back(std::move(segment));
        break;
      }
      case f_manifest::kWritingSegmentMeta:
        data->writing_segment_meta = DecodeSegmentMeta(r.bytes(), &status);
        if (!data->writing_segment_meta) {
          return status;
        }
        break;
      case f_manifest::kIdMapPathSuffix:
        data->id_map_path_suffix = r.uint32_value();
        break;
      case f_manifest::kDeleteSnapshotPathSuffix:
        data->delete_snapshot_path_suffix = r.uint32_value();
        break;
      case f_manifest::kNextSegmentId:
        data->next_segment_id = r.uint32_value();
        break;
      case f_manifest::kUseFtsRuns:
        if (!writing || baseline || data->use_fts_runs ||
            r.wire_type() != pbwire::kVarint || r.varint() != 1) {
          return Status::NotSupported("Invalid FTS writing backend selection");
        }
        data->use_fts_runs = true;
        break;
      default:
        break;
    }
  }
  if (!r.ok()) {
    return Status::InternalError("Malformed manifest data");
  }
  bool custom = false;
  bool has_writing = false;
  status = ValidateFtsBases(*data, &custom, &has_writing);
  if (!status.ok()) {
    return status;
  }
  if (custom && !gated) {
    return Status::NotSupported("FTS base requires a gated manifest");
  }
  if ((has_writing && !data->use_fts_runs) ||
      (baseline && (custom || has_writing))) {
    return Status::NotSupported("Incompatible FTS writing manifest role");
  }
  if (!data->schema) {
    // An absent schema means the file is not a valid manifest; the protobuf
    // parser accepted it but downstream code always expects a schema.
    // The old reader decoded the default (empty) protobuf message in that
    // case, yielding a schema whose max_doc_count_per_segment is zero.
    data->schema = std::make_shared<CollectionSchema>();
    data->schema->set_max_doc_count_per_segment(0);
  }
  *destination = std::move(candidate);
  return Status::OK();
}

}  // namespace zvec
