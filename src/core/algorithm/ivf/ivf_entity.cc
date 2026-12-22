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
#include "ivf_entity.h"
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <core/quantizer/distance_quantizer.h>
#include <core/quantizer/quantizer_params.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include "metric/metric_params.h"
#include "utility/chunk_read_storage.h"
#include "ivf_utility.h"
namespace zvec {
namespace core {

namespace {

// Release the metadata lease before a posting scan needs the same workspace.
std::optional<InvertedListMeta> read_scan_meta(const IVFEntity &entity,
                                               size_t id) {
  IndexStorage::MemoryBlock block;
  const auto *meta = entity.inverted_list_meta(id, block);
  if (!meta) return std::nullopt;
  return *meta;
}

//! Cursor over a scatter read. IVF blocks and vectors are logical byte
//! ranges, so neither needs to be aligned with an underlying storage page.
class ScatterCursor {
 public:
  explicit ScatterCursor(const IndexStorage::Segment::ScatterBlock &block)
      : spans_(block.spans) {}

  const uint8_t *data() {
    normalize();
    return span_index_ < spans_.size() ? spans_[span_index_].data + span_offset_
                                       : nullptr;
  }

  size_t contiguous_size() {
    normalize();
    return span_index_ < spans_.size() ? spans_[span_index_].size - span_offset_
                                       : 0;
  }

  bool skip(size_t size) {
    while (size != 0) {
      normalize();
      if (span_index_ == spans_.size()) {
        return false;
      }
      const size_t available = spans_[span_index_].size - span_offset_;
      const size_t consumed = std::min(size, available);
      span_offset_ += consumed;
      size -= consumed;
    }
    return true;
  }

  bool copy(void *output, size_t size) {
    auto *dst = static_cast<uint8_t *>(output);
    while (size != 0) {
      normalize();
      if (span_index_ == spans_.size()) {
        return false;
      }
      const auto &span = spans_[span_index_];
      const size_t available = span.size - span_offset_;
      const size_t copied = std::min(size, available);
      std::memcpy(dst, span.data + span_offset_, copied);
      dst += copied;
      span_offset_ += copied;
      size -= copied;
    }
    return true;
  }

 private:
  void normalize() {
    while (span_index_ < spans_.size() &&
           span_offset_ == spans_[span_index_].size) {
      ++span_index_;
      span_offset_ = 0;
    }
  }

  const IndexStorage::Segment::ScatterBlock::Spans &spans_;
  size_t span_index_{0};
  size_t span_offset_{0};
};

//! Hint mapped posting rows without allocating or copying an execution buffer.
void prefetch_posting_block(const uint8_t *data, size_t size) {
  for (size_t offset = 0; offset < size; offset += AILEGO_CACHE_LINE_SIZE) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(data + offset, 0, 2);
#else
    ailego_prefetch(data + offset);
#endif
  }
}

//! Calculate a row-major IVF block directly from its resident page spans.
//! Only a vector split by a page boundary is copied into scratch.
template <typename Distance>
bool calculate_row_major_block(ScatterCursor *cursor, const Distance &distance,
                               size_t vector_count, size_t element_size,
                               size_t serialized_size, uint8_t *scratch,
                               float *distances, bool calculate,
                               bool packed = false) {
  if (element_size == 0 ||
      vector_count > std::numeric_limits<size_t>::max() / element_size) {
    return false;
  }
  const size_t vector_bytes = vector_count * element_size;
  if (serialized_size < vector_bytes) {
    return false;
  }
  if (!calculate) {
    return cursor->skip(serialized_size);
  }

  if (packed) {
    if (cursor->contiguous_size() >= serialized_size) {
      distance(cursor->data(), vector_count, distances);
      return cursor->skip(serialized_size);
    }
    if (!scratch || !cursor->copy(scratch, serialized_size)) return false;
    distance(scratch, vector_count, distances);
    return true;
  }
  size_t processed = 0;
  while (processed < vector_count) {
    const size_t contiguous = cursor->contiguous_size();
    const size_t direct_count =
        std::min(vector_count - processed, contiguous / element_size);
    if (direct_count != 0) {
      distance(cursor->data(), direct_count, distances + processed);
      if (!cursor->skip(direct_count * element_size)) {
        return false;
      }
      processed += direct_count;
      continue;
    }

    if (!scratch || !cursor->copy(scratch, element_size)) {
      return false;
    }
    distance(scratch, 1, distances + processed);
    ++processed;
  }
  return cursor->skip(serialized_size - vector_bytes);
}

}  // namespace

//! Initialize
int IVFEntity::IVFReformerWrapper::init(const IndexMeta &imeta) {
  output_element_size_ = imeta.element_size();
  auto &name = imeta.reformer_name();

  if (name.empty()) {
    type_ = kReformerTpNone;
    return 0;
  }

  auto reformer = IndexFactory::CreateReformer(name);
  if (!reformer) {
    LOG_ERROR("Failed to create reformer %s", name.c_str());
    return IndexError_NoExist;
  }
  int ret = reformer->init(imeta.reformer_params());
  ivf_check_with_msg(ret, "Failed to init reformer %s", name.c_str());

  reformer_ = std::move(reformer);

  if (name == kInt8ReformerName) {
    if (imeta.metric_name() == kIPMetricName) {
      type_ = kReformerTpInnerProductInt8;
      return 0;
    }
    auto &key = INT8_QUANTIZER_REFORMER_SCALE;
    if (!imeta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = imeta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale);
    type_ = kReformerTpInt8;
  } else if (name == kInt4ReformerName) {
    if (imeta.metric_name() == kIPMetricName) {
      type_ = kReformerTpInnerProductInt4;
      return 0;
    }
    auto &key = INT4_QUANTIZER_REFORMER_SCALE;
    if (!imeta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = imeta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale);
    type_ = kReformerTpInt4;
  } else {
    type_ = kReformerTpDefault;
  }

  LOG_DEBUG("Init QcReformer with %s, type=%u", name.c_str(), type_);

  return 0;
}

//! Load reformer state (e.g. rotation matrix) from storage
int IVFEntity::IVFReformerWrapper::load(const IndexStorage::Pointer &storage) {
  if (!reformer_) {
    return 0;
  }
  int ret = reformer_->load(storage);
  ivf_check_with_msg(ret, "Failed to load reformer state");
  return 0;
}

//! Update the params, Called by gpu searcher only
int IVFEntity::IVFReformerWrapper::update(const IndexMeta &meta) {
  auto &name = meta.reformer_name();
  if (name == kInt4ReformerName && meta.metric_name() == kL2MetricName) {
    auto &key = INT4_QUANTIZER_REFORMER_SCALE;
    if (!meta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = meta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale / kNormalizeScaleFactor);
    type_ = kReformerTpInt8;

    ailego::Params params;
    float int8_scale = scale * kNormalizeScaleFactor;
    params.set(INT8_QUANTIZER_REFORMER_SCALE, int8_scale);
    float bias =
        meta.reformer_params().get_as_float(INT4_QUANTIZER_REFORMER_BIAS);
    params.set(INT8_QUANTIZER_REFORMER_BIAS, bias);
    params.set(
        INT4_QUANTIZER_REFORMER_METRIC,
        meta.reformer_params().get_as_string(INT4_QUANTIZER_REFORMER_METRIC));

    auto reformer = IndexFactory::CreateReformer(kInt8ReformerName);
    if (!reformer) {
      LOG_ERROR("Failed to create reformer %s", name.c_str());
      return IndexError_NoExist;
    }
    int ret = reformer->init(params);
    ivf_check_with_msg(ret, "Failed to init reformer %s", name.c_str());

    reformer_ = reformer;

    LOG_DEBUG("Init QcReformer with %s, type=%u", name.c_str(), type_);
  }

  return 0;
}

//! Transform a query
int IVFEntity::IVFReformerWrapper::transform(const void *query,
                                             const IndexQueryMeta &qmeta,
                                             const void **out,
                                             IndexQueryMeta *ometa) try {
  reserve_buffer(qmeta, 1);
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(1);
      buffer_.resize(IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      this->transform(0, static_cast<const float *>(query), qmeta.dimension(),
                      reinterpret_cast<int8_t *>(&buffer_[0]));
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInnerProductInt4:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(1);
      buffer_.resize(IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4,
                                              qmeta.dimension()));
      this->transform(0, static_cast<const float *>(query), qmeta.dimension(),
                      reinterpret_cast<uint8_t *>(&buffer_[0]));
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT4, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      /* FALLTHRU */
    case kReformerTpDefault:
      ret = reformer_->transform(query, qmeta, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform(const void *query,
                                             const IndexQueryMeta &qmeta,
                                             uint32_t count, const void **out,
                                             IndexQueryMeta *ometa) try {
  reserve_buffer(qmeta, count);
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension()]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInnerProductInt4:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        uint8_t *ovec = reinterpret_cast<uint8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension() / 2]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT4, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      /* FALLTHRU */
    case kReformerTpDefault:
      ret = reformer_->transform(query, qmeta, count, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform_gpu(const void *query,
                                                 const IndexQueryMeta &qmeta,
                                                 uint32_t count,
                                                 const void **out,
                                                 IndexQueryMeta *ometa) try {
  if (scales_.get_allocator().enabled() &&
      (type_ == kReformerTpInnerProductInt4 ||
       type_ == kReformerTpInnerProductInt8)) {
    if (qmeta.dimension() && count > SIZE_MAX / qmeta.dimension())
      return IndexError_Overflow;
    ailego::ReserveStringCapacity(buffer_, buffer_memory_,
                                  size_t{count} * qmeta.dimension());
  }
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
    case kReformerTpDefault:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt4:
    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension()]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      ret = reformer_->transform(query, qmeta, count, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}


//! Convert a record
int IVFEntity::IVFReformerWrapper::convert(const void *record,
                                           const IndexQueryMeta &rmeta,
                                           const void **out,
                                           IndexQueryMeta *ometa) try {
  reserve_buffer(rmeta, 1);
  if (type_ == kReformerTpNone) {
    *out = record;
    *ometa = rmeta;
    return 0;
  }

  int ret = reformer_->convert(record, rmeta, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Convert records
int IVFEntity::IVFReformerWrapper::convert(const void *records,
                                           const IndexQueryMeta &rmeta,
                                           uint32_t count, const void **out,
                                           IndexQueryMeta *ometa) try {
  reserve_buffer(rmeta, count);
  if (type_ == kReformerTpNone) {
    *out = records;
    *ometa = rmeta;
    return 0;
  }
  int ret = reformer_->convert(records, rmeta, count, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Normalize score
void IVFEntity::IVFReformerWrapper::normalize(size_t qidx,
                                              IndexDocumentHeap *heap) const {
  switch (type_) {
    case kReformerTpNone:
      return;

    case kReformerTpInnerProductInt8:
    case kReformerTpInnerProductInt4:
      ailego_assert_with(qidx < scales_.size(), "invalid index");
      {
        auto reciprocal = 1.0f / scales_[qidx];
        for (auto &it : heap->mutable_container()) {
          *it.mutable_score() *= reciprocal;
        }
      }
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      for (auto &it : heap->mutable_container()) {
        *it.mutable_score() *= reciprocal_;
      }
      break;

    default:
      // Not support
      break;
  }
}

//! Normalize score
void IVFEntity::IVFReformerWrapper::normalize(size_t qidx, const void *query,
                                              const IndexQueryMeta &qmeta,
                                              IndexDocumentHeap *heap) const {
  switch (type_) {
    case kReformerTpNone:
      return;

    case kReformerTpInnerProductInt8:
    case kReformerTpInnerProductInt4:
      ailego_assert_with(qidx < scales_.size(), "invalid index");
      {
        auto reciprocal = 1.0f / scales_[qidx];
        for (auto &it : heap->mutable_container()) {
          *it.mutable_score() *= reciprocal;
        }
      }
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      for (auto &it : heap->mutable_container()) {
        *it.mutable_score() *= reciprocal_;
      }
      break;

    case kReformerTpDefault:
      reformer_->normalize(query, qmeta, heap->mutable_container());
      break;

    default:
      // Not support
      LOG_ERROR("Not a supported type in QC reformer, type: %u", type_);
      break;
  }
}

void IVFEntity::IVFReformerWrapper::transform(size_t qidx, const float *in,
                                              size_t dim, int8_t *out) {
  ailego_assert_with(qidx < scales_.size(), "invalid index");

  float abs_max = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    auto abs = std::abs(in[i]);
    if (abs > abs_max) {
      abs_max = abs;
    }
  }

  if (abs_max > 0.0f) {
    float scale = 127 / abs_max;
    for (size_t i = 0; i < dim; ++i) {
      out[i] = static_cast<int8_t>(std::round(in[i] * scale));
    }
    scales_[qidx] = scale;
  } else {
    std::fill(out, out + dim, static_cast<int8_t>(1));
    scales_[qidx] = std::numeric_limits<float>::max();
  }
}

void IVFEntity::IVFReformerWrapper::transform(size_t qidx, const float *in,
                                              size_t dim, uint8_t *out) {
  ailego_assert_with(qidx < scales_.size(), "invalid index");
  ailego_assert_with(dim % 2 == 0, "invalid dim");

  float abs_max = 0.0f;
  float max = -std::numeric_limits<float>::max();
  for (size_t i = 0; i < dim; ++i) {
    float abs = std::abs(in[i]);
    abs_max = std::max(abs_max, abs);
    max = std::max(max, in[i]);
  }
  if (abs_max > 0.0f) {
    float scale = ((7 * abs_max > 8 * max) ? 8 : 7) / abs_max;
    for (size_t i = 0; i < dim; i += 2) {
      auto v1 = static_cast<int8_t>(std::round(in[i] * scale));
      auto v2 = static_cast<int8_t>(std::round(in[i + 1] * scale));
      out[i / 2] =
          (static_cast<uint8_t>(v1) & 0xF) | (static_cast<uint8_t>(v2) << 4);
    }
    scales_[qidx] = scale;
  } else {
    std::fill(out, out + dim / 2, static_cast<uint8_t>(9));
    scales_[qidx] = std::numeric_limits<float>::max();
  }
}

int IVFEntity::load_header(const IndexStorage::Pointer &container) {
  //! Load the Header Segment
  auto header = container->get(IVF_INVERTED_HEADER_SEG_ID);
  if (!header) {
    LOG_ERROR("Failed to get segment %s", IVF_INVERTED_HEADER_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  if (header->data_size() < sizeof(header_)) {
    LOG_ERROR("Invalid format for segment %s",
              IVF_INVERTED_HEADER_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  IndexStorage::MemoryBlock data;
  if (header->read(0, data, header->data_size()) != header->data_size()) {
    LOG_ERROR("Failed to read data, segment %s",
              IVF_INVERTED_HEADER_SEG_ID.c_str());
    return header->read_error();
  }
  std::memcpy(&header_, data.data(), sizeof(header_));
  if (header_.header_size < sizeof(header_) + header_.index_meta_size ||
      header_.header_size > header->data_size()) {
    LOG_ERROR("Invalid header size %u", header_.header_size);
    return IndexError_InvalidFormat;
  }

  //! Load the index meta
  if (!meta_.deserialize(
          reinterpret_cast<const uint8_t *>(data.data()) + sizeof(header_),
          header_.index_meta_size)) {
    LOG_ERROR("Failed to deserialize index meta");
    return IndexError_InvalidFormat;
  }
  data.reset();  // Loading the quantizer may need the same read workspace.

  if (header_.block_vector_count == 0 || meta_.element_size() == 0 ||
      header_.block_size < static_cast<uint64_t>(header_.block_vector_count) *
                               meta_.element_size()) {
    LOG_ERROR("Invalid IVF posting block layout");
    return IndexError_InvalidFormat;
  }

  distance_quantizer_.reset();
  packed_quantizer_ = nullptr;
  packed_query_ = {};
  const auto &attributes = meta_.attributes();
  if (attributes.has(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE)) {
    uint32_t version = 0;
    if (!attributes.get(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE, &version) ||
        version != kIVFTurboFormatVersion) {
      LOG_ERROR("Unsupported Turbo IVF posting format");
      return IndexError_InvalidFormat;
    }
    // A marked Turbo index must have its state segment, even for FP32.
    return load_quantizer(container);
  }
  // Earlier Turbo indexes have no version attribute but always contain this
  // segment. Legacy indexes may have a quantizer descriptor without Turbo
  // codes.
  if (container->has(IVF_TURBO_QUANTIZER_SEG_ID)) {
    return load_quantizer(container);
  }
  quantizer_.reset();
  query_distance_ = turbo::DistanceImpl{};

  int ret = reformer_.init(meta_);
  ivf_check_error_code(ret);

  //! Route plain fp32/fp16 postings through the Turbo batch distance kernels
  //! when the stored layout matches the distance quantizer contract: dense
  //! row-major rows with no legacy reformer (e.g. int8/int4 scales, OPQ
  //! rotation). Legacy column-major and reformed indexes keep the metric
  //! calculator below.
  if (meta_.major_order() == IndexMeta::MajorOrder::MO_ROW &&
      meta_.reformer_name().empty()) {
    auto distance_quantizer = CreateDistanceQuantizer(meta_);
    if (distance_quantizer) {
      distance_quantizer_ = std::move(distance_quantizer);
      calculator_ = std::make_shared<IVFDistanceCalculator>(
          meta_, nullptr, header_.block_vector_count);
      if (!calculator_) {
        return IndexError_NoMemory;
      }
      return 0;
    }
  }

  //! Create the distance calculator
  auto metric = IndexFactory::CreateMetric(meta_.metric_name());
  if (!metric) {
    LOG_ERROR("Failed to create metric %s", meta_.metric_name().c_str());
    return IndexError_NoExist;
  }
  ret = metric->init(meta_, meta_.metric_params());
  if (ret != 0) {
    LOG_ERROR("Failed to initialize metric %s", meta_.metric_name().c_str());
    return ret;
  }
  calculator_ = std::make_shared<IVFDistanceCalculator>(
      meta_, metric->query_metric() ? metric->query_metric() : metric,
      header_.block_vector_count);
  if (!calculator_) {
    return IndexError_NoMemory;
  }

  return 0;
}

size_t IVFEntity::posting_read_size(size_t offset, size_t blocks,
                                    size_t items) const {
  const size_t full = blocks - 1;
  const size_t prefix_vectors = full * header_.block_vector_count;
  if (items <= prefix_vectors || offset >= header_.inverted_body_size) return 0;
  const size_t tail_bytes = (items - prefix_vectors) * meta_.element_size();
  const size_t prefix_bytes = full * header_.block_size;
  const size_t remaining = header_.inverted_body_size - offset;
  if (remaining < prefix_bytes + tail_bytes) return 0;
  // Plain tails have only live rows and alignment padding. Packed tails
  // occupy an entire block even when they contain just one row.
  const size_t tail =
      packed_quantizer_ ? header_.block_size : ailego_align(tail_bytes, 32);
  return std::min(prefix_bytes + tail, remaining);
}

int IVFEntity::load_quantizer(const IndexStorage::Pointer &container) {
  if (meta_.quantizer_name().empty() ||
      meta_.major_order() != IndexMeta::MajorOrder::MO_ROW ||
      !meta_.reformer_name().empty() || header_.block_vector_count > 64) {
    LOG_ERROR("Turbo IVF requires row-major codes without a legacy reformer");
    return IndexError_InvalidFormat;
  }

  IndexMeta raw_meta;
  int ret = IndexHelper::DeserializeFromStorage(container.get(), &raw_meta);
  ivf_check_error_code(ret);
  raw_meta.set_quantizer(meta_.quantizer_name(), meta_.quantizer_revision(),
                         meta_.quantizer_params());
  auto quantizer = IndexFactory::CreateQuantizer(meta_.quantizer_name());
  if (!quantizer) {
    LOG_ERROR("Failed to create Turbo quantizer %s",
              meta_.quantizer_name().c_str());
    return IndexError_NoExist;
  }
  // The posting reader is attached after the quantizer is loaded. Chunk
  // storage shares the process budget without exposing a VecBufferPool.
  if ((container->vec_buffer_pool() ||
       container->name() == "ChunkReadStorage") &&
      (quantizer->type() == turbo::QuantizeType::kPQ ||
       quantizer->type() == turbo::QuantizeType::kPQFast))
    quantizer->set_memory_policy(ailego::AllocationBudget::kWorkspace);
  ret = quantizer->configure(raw_meta, meta_.quantizer_params());
  ivf_check_with_msg(ret, "Failed to initialize Turbo IVF quantizer");
  const bool matched_input =
      (raw_meta.data_type() == IndexMeta::DT_FP32 &&
       quantizer->input_data_type() == turbo::DataType::kFp32) ||
      (raw_meta.data_type() == IndexMeta::DT_FP16 &&
       quantizer->input_data_type() == turbo::DataType::kFp16);
  if (!matched_input || raw_meta.extra_meta_size() != 0) {
    LOG_ERROR("Turbo quantizer does not match IVF input metadata");
    return IndexError_InvalidFormat;
  }

  auto segment = container->get(IVF_TURBO_QUANTIZER_SEG_ID);
  if (!segment || (quantizer->require_train() && segment->data_size() == 0)) {
    LOG_ERROR("Missing Turbo IVF quantizer state");
    return IndexError_InvalidFormat;
  }
  if (segment->data_size() != 0) {
    IndexStorage::MemoryBlock data;
    if (segment->read(0, data, segment->data_size()) != segment->data_size()) {
      return segment->read_error();
    }
    ret = quantizer->deserialize(data.data(), segment->data_size());
    ivf_check_with_msg(ret, "Failed to restore Turbo IVF quantizer");
  }

  const auto &output = quantizer->meta();
  if (output.data_type() != meta_.data_type() ||
      output.dimension() != meta_.dimension() ||
      output.element_size() != meta_.element_size() ||
      output.extra_meta_size() != meta_.extra_meta_size() ||
      output.metric_name() != meta_.metric_name() ||
      quantizer->quantized_datapoint_vector_length() != meta_.element_size() ||
      quantizer->dim() != static_cast<int>(raw_meta.dimension())) {
    LOG_ERROR("Turbo quantizer does not match the persisted IVF code layout");
    return IndexError_InvalidFormat;
  }

  packed_quantizer_ =
      dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get());
  if (packed_quantizer_ &&
      (header_.block_vector_count != 32 ||
       header_.block_size != 32 * meta_.element_size() ||
       header_.inverted_body_size !=
           uint64_t{header_.block_count} * header_.block_size)) {
    return IndexError_InvalidFormat;
  }
  quantizer_ = std::move(quantizer);
  packed_query_ = {};
  query_distance_ = turbo::DistanceImpl{};
  calculator_ = std::make_shared<IVFDistanceCalculator>(
      meta_, nullptr, header_.block_vector_count);
  return 0;
}

int IVFEntity::bind_query(const void *query, const IndexQueryMeta &qmeta) try {
  (void)std::exchange(query_distance_, turbo::DistanceImpl{});
  distance_memory_ = {};
  const auto bind_distance = [&](const turbo::Quantizer::Pointer &quantizer,
                                 const void *data, const IndexQueryMeta &meta,
                                 size_t bytes) {
    auto bind = [&] { query_distance_ = quantizer->distance(data, meta); };
    if (uses_buffer_pool()) {
      distance_memory_.add_for_allocation<false>(bytes, bind);
    } else {
      bind();
    }
  };
  if (distance_quantizer_) {
    // The legacy pipeline has already converted the query to the posting
    // layout.
    bind_distance(distance_quantizer_, query, qmeta, qmeta.element_size());
    return query_distance_.valid() ? 0 : IndexError_Unsupported;
  }
  if (!quantizer_) {
    return 0;
  }
  packed_query_ = {};
  const size_t bytes = quantizer_->quantized_query_vector_length();
  if (quantizer_->type() == turbo::QuantizeType::kPQ) {
    const auto unit = quantizer_->input_data_type() == turbo::DataType::kFp16
                          ? sizeof(ailego::Float16)
                          : sizeof(float);
    if (qmeta.unit_size() != unit) return IndexError_Unsupported;
    auto lut = std::make_shared<ailego::ConditionalBudgetedString>(
        bytes, '\0',
        ailego::ConditionalBudgetedAllocator<char>(
            quantizer_->memory_policy()));
    quantizer_->quantize_query(query, lut->data());
    query_distance_ = quantizer_->distance_owned(std::move(lut), qmeta);
    return query_distance_.valid() ? 0 : IndexError_Unsupported;
  }
  if (uses_buffer_pool())
    query_encoding_.reserve(bytes);
  else
    query_encoding_.data.reserve(bytes);
  auto &encoded = query_encoding_.data;
  encoded.clear();
  IndexQueryMeta encoded_meta;
  int ret = quantizer_->quantize(query, qmeta, &encoded, &encoded_meta);
  if (ret != 0) {
    reset_query();
    LOG_ERROR("Failed to encode Turbo IVF query, ret=%d", ret);
    return ret;
  }
  if (encoded.size() != bytes) {
    reset_query();
    LOG_ERROR("Unexpected Turbo IVF query code size");
    return IndexError_InvalidArgument;
  }
  if (packed_quantizer_) {
    packed_query_ = std::string_view(encoded.data(), encoded.size());
    return 0;
  }
  bind_distance(quantizer_, encoded.data(), encoded_meta, encoded.size());
  if (!query_distance_.valid()) {
    reset_query();
    LOG_ERROR("Turbo quantizer does not support IVF posting distances");
    return IndexError_Unsupported;
  }
  return 0;
} catch (const std::bad_alloc &) {
  reset_query();
  return IndexError_NoMemory;
}

int IVFEntity::load(const IndexStorage::Pointer &container) {
  int ret = this->load_header(container);
  ivf_check_error_code(ret);

  //! Load the remaining segments
  container_ = container;

  //! Load reformer state (e.g. rotation matrix) from the main container,
  //! which holds the rotator segment dumped at build time.
  ret = reformer_.load(container);
  ivf_check_error_code(ret);

  size_t expect_size = header_.inverted_body_size;
  inverted_ = load_segment(IVF_INVERTED_BODY_SEG_ID, expect_size);
  if (!inverted_) {
    LOG_ERROR("Failed to load segment, inverted_size=%zu block_count=%u",
              static_cast<size_t>(header_.inverted_body_size),
              header_.block_count);
    return IndexError_InvalidFormat;
  }

  expect_size = header_.inverted_list_count * sizeof(InvertedListMeta);
  inverted_meta_ = load_segment(IVF_INVERTED_META_SEG_ID, expect_size);
  if (!inverted_meta_) {
    LOG_ERROR("Failed to load segment, inverted_lists=%u",
              header_.inverted_list_count);
    return IndexError_InvalidFormat;
  }

  expect_size = header_.total_vector_count * sizeof(uint64_t);
  keys_ = load_segment(IVF_KEYS_SEG_ID, expect_size);
  if (!keys_) {
    return IndexError_InvalidFormat;
  }

  expect_size = header_.total_vector_count * sizeof(InvertedVecLocation);
  offsets_ = load_segment(IVF_OFFSETS_SEG_ID, expect_size);
  if (!offsets_) {
    return IndexError_InvalidFormat;
  }

  expect_size = header_.total_vector_count * sizeof(uint32_t);
  mapping_ = load_segment(IVF_MAPPING_SEG_ID, expect_size);
  if (!mapping_) {
    return IndexError_InvalidFormat;
  }

  norm_value_sqrt_ =
      meta_.metric_name() == "Euclidean" || meta_.metric_name() == "Manhattan";
  if (container_->get(IVF_INT8_QUANTIZED_PARAMS_SEG_ID) ||
      container->get(IVF_INT4_QUANTIZED_PARAMS_SEG_ID)) {
    expect_size =
        header_.inverted_list_count * sizeof(InvertedIntegerQuantizerParams);
    auto &seg_id = meta_.reformer_name() == kInt8ReformerName
                       ? IVF_INT8_QUANTIZED_PARAMS_SEG_ID
                       : IVF_INT4_QUANTIZED_PARAMS_SEG_ID;
    integer_quantizer_params_ = load_segment(seg_id, expect_size);
    if (!integer_quantizer_params_) {
      return IndexError_InvalidFormat;
    }
    norm_value_ = 0.0f;
  } else if (meta_.reformer_name() == kInt8ReformerName ||
             meta_.reformer_name() == kInt4ReformerName) {
    auto &scale_key = meta_.reformer_name() == kInt8ReformerName
                          ? INT8_QUANTIZER_REFORMER_SCALE
                          : INT4_QUANTIZER_REFORMER_SCALE;
    auto scale = meta_.reformer_params().get_as_float(scale_key);
    norm_value_ = this->convert_to_normalize_value(scale);
  } else {
    norm_value_ = 1.0f;
  }

  if (container_->get(IVF_FEATURES_SEG_ID)) {
    features_ = load_segment(IVF_FEATURES_SEG_ID, 0);
    if (!features_) {
      return IndexError_InvalidFormat;
    }
    if ((vector_count() == 0 && features_->data_size() != 0) ||
        (vector_count() != 0 && features_->data_size() % vector_count() != 0)) {
      LOG_ERROR("Invalid featureSegment size=%zu, totalVecs=%zu",
                features_->data_size(), vector_count());
      return IndexError_InvalidFormat;
    }
  }

  if (packed_quantizer_ &&
      (!features_ ||
       features_->data_size() !=
           vector_count() * quantizer_->dim() *
               (quantizer_->input_data_type() == turbo::DataType::kFp16
                    ? 2u
                    : 4u))) {
    LOG_ERROR("Packed IVF requires original vectors for fetch and merge");
    return IndexError_InvalidFormat;
  }

  init_read_buffers();
  if (chunk_reader_) {
    ret = configure_posting_reads();
    ivf_check_error_code(ret);
  }

  LOG_DEBUG(
      "Load inverted index done, docs=%u invertedListCnt=%u "
      "elementSize=%u metric=%s reformer=%s",
      header_.total_vector_count, header_.inverted_list_count,
      meta_.element_size(), meta_.metric_name().c_str(),
      meta_.reformer_name().c_str());
  return 0;
}

void IVFEntity::init_read_buffers() {
  chunk_reader_ = std::dynamic_pointer_cast<ChunkReadSegment>(inverted_);
  const bool budget = uses_buffer_pool();
  reformer_.reset_workspace(budget);
  vector_ = ailego::ConditionalBudgetedString(
      ailego::ConditionalBudgetedAllocator<char>(budget));
  scatter_vector_ = ailego::ConditionalBudgetedVector<uint8_t>(
      ailego::ConditionalBudgetedAllocator<uint8_t>(budget));
  scatter_distances_ = ailego::ConditionalBudgetedVector<float>(
      ailego::ConditionalBudgetedAllocator<float>(budget));
}

// Register the actual serialized spans. Plain tails are aligned to 32 bytes,
// whereas the last packed PQ block is always full width.
int IVFEntity::configure_posting_reads() try {
  ChunkReadSegment::ReadChunks chunks;
  const size_t block_rows = header_.block_vector_count;
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  for (size_t id = 0; id < inverted_list_count(); ++id) {
    IndexStorage::MemoryBlock meta;
    const auto *list = inverted_list_meta(id, meta);
    if (!list) return inverted_meta_->read_error();
    const size_t rows = list->vector_count;
    if (list->block_count != rows / block_rows + (rows % block_rows != 0) ||
        list->id_offset > vector_count() ||
        rows > vector_count() - list->id_offset)
      return IndexError_InvalidFormat;
    for (size_t first = 0; first < list->block_count;) {
      const size_t blocks =
          row_major ? list->block_count
                    : std::min(kBatchBlocks, list->block_count - first);
      const size_t items =
          std::min(blocks * block_rows, rows - first * block_rows);
      const size_t offset = list->offset + first * header_.block_size;
      const size_t size = posting_read_size(offset, blocks, items);
      if (!size) return IndexError_InvalidFormat;
      chunks.push_back({offset, size});
      first += blocks;
    }
  }
  std::sort(chunks.begin(), chunks.end(),
            [](const auto &a, const auto &b) { return a.offset < b.offset; });
  return chunk_reader_->set_read_chunks(chunks);
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFEntity::search_lists(const IndexDocumentList &centroids,
                            size_t max_scan_count, const void *query,
                            const IndexFilter &filter, IndexDocumentHeap *heap,
                            IndexContext::Stats *stats) const {
  PostingWindow window;
  const bool prefetch = chunk_reader_ &&
                        meta_.major_order() == IndexMeta::MO_ROW &&
                        chunk_reader_->prefetch_enabled();
  auto release = ailego::ScopeGuard::Make([&] {
    if (window.requester) chunk_reader_->release_prefetch(window.requester);
  });
  size_t scanned = 0, hinted = 0, next = 0;
  for (size_t i = 0; i < centroids.size() && scanned < max_scan_count; ++i) {
    if (prefetch) {
      // A full queue leaves the next hint for the following iteration.
      if (next < i) {
        next = i;
        hinted = scanned;
      }
      while (next < centroids.size() && hinted < max_scan_count &&
             window.count < window.selected.size()) {
        window.add(nullptr);
        IndexStorage::MemoryBlock meta;
        const auto *list = inverted_list_meta(centroids[next].key(), meta);
        if (!list) break;  // Hints are optional. Demand reads report errors.
        if (list->block_count) {
          const size_t bytes = posting_read_size(
              list->offset, list->block_count, list->vector_count);
          if (!bytes ||
              !chunk_reader_->try_prefetch(
                  list->offset, bytes,
                  IndexStorage::Segment::CachePriority::kLow, &window))
            break;
        }
        hinted += list->vector_count;
        ++next;
        ++window.count;
      }
      if (window.prepared) chunk_reader_->submit_prefetch(window);
    }
    const auto id = centroids[i].key();
    uint32_t count = 0;
    const int ret =
        filter.is_valid()
            ? search(id, query, filter, &count, heap, stats, &window)
            : search(id, query, &count, heap, stats, &window);
    window.advance();
    ivf_check_error_code(ret);
    scanned += count;
  }
  return 0;
}

int IVFEntity::read_list(const InvertedListMeta &list, PostingScan &scan,
                         const PostingWindow *window) const {
  scan.blocks_per_batch = kBatchBlocks;
  if (!chunk_reader_ || !list.block_count ||
      meta_.major_order() != IndexMeta::MO_ROW)
    return 0;
  const size_t bytes =
      posting_read_size(list.offset, list.block_count, list.vector_count);
  if (!bytes) return IndexError_InvalidFormat;
  return chunk_reader_->open_posting(list.offset, bytes, header_.block_size,
                                     kBatchBlocks, scan, window);
}

const uint64_t *IVFEntity::read_scan_keys(
    size_t id, size_t count, IndexStorage::MemoryBlock &block,
    ailego::BudgetedVector<uint64_t> &copy) const {
  if (!chunk_reader_ || meta_.major_order() != IndexMeta::MO_COLUMN) {
    return get_keys(id, count, block);
  }
  // Column keys and vectors share the ordinary read workspace. Keep only
  // this batch's keys while reading the vectors. Row postings use a separate
  // workspace and can keep their zero-copy key view.
  copy.resize(count);
  const size_t bytes = count * sizeof(uint64_t);
  if (keys_->fetch(id * sizeof(uint64_t), copy.data(), bytes) != bytes) {
    return nullptr;
  }
  return copy.data();
}

int IVFEntity::read_batch(const InvertedListMeta &list, size_t block,
                          size_t bytes, const PostingScan &scan,
                          IndexStorage::Segment::ScatterBlock &batch) const {
  const size_t offset = block * header_.block_size;
  const auto &whole = scan.whole;
  if (whole.data()) {
    batch.reset();
    batch.spans.push_back(
        {static_cast<const uint8_t *>(whole.data()) + offset, bytes});
    batch.size = bytes;
  } else if (scan.workspace) {
    return chunk_reader_->read_stream(scan, list.offset + offset, bytes, batch);
  } else if (inverted_->read_scatter(list.offset + offset, batch, bytes) !=
             bytes) {
    return inverted_->read_error();
  }
  return 0;
}

int IVFEntity::search(size_t inverted_list_id, const void *query,
                      const IndexFilter &filter, uint32_t *scan_count,
                      IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats) const {
  return search(inverted_list_id, query, filter, scan_count, heap,
                context_stats, nullptr);
}

int IVFEntity::search(size_t inverted_list_id, const void *query,
                      const IndexFilter &filter, uint32_t *scan_count,
                      IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats,
                      const PostingWindow *window) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  const auto list_meta = read_scan_meta(*this, inverted_list_id);
  ivf_assert(list_meta, inverted_meta_->read_error());

  const size_t block_vecs = header_.block_vector_count;
  scatter_distances_.resize(block_vecs);
  auto &distances = scatter_distances_;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const auto distance = [this, query](const void *features, size_t count,
                                      float *out) {
    query_features_distance(query, features, count, out);
  };
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  if (row_major) {
    scatter_vector_.resize(packed_quantizer_ ? block_size : element_size);
  }
  float norm_val;
  const int ret = inverted_list_normalize_value(inverted_list_id, &norm_val);
  ivf_check_error_code(ret);
  PostingScan list_data;
  const int read_status = read_list(*list_meta, list_data, window);
  ivf_check_error_code(read_status);
  const size_t batch_size = list_data.blocks_per_batch;
  ailego::BudgetedVector<uint64_t> column_keys;
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    const auto *keys = read_scan_keys(list_meta->id_offset + i * block_vecs,
                                      items, keys_block, column_keys);
    if (!keys) {
      return keys_->read_error();
    }

    //! Read vectors after keys. A resident scatter read pins no pages while a
    //! second segment is faulted into a small buffer pool.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    IndexStorage::MemoryBlock data;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      const int status =
          read_batch(*list_meta, i, size, list_data, scatter_data);
      ivf_check_error_code(status);
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return inverted_->read_error();
    }
    ScatterCursor scatter_cursor(scatter_data);

    //! Compute distances for each block
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs_count =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      auto block_keys = keys + b * block_vecs;
      size_t keeps = 0;
      ailego_assert_with(block_vecs <= sizeof(keeps) * 8, "bits overflow");
      for (size_t k = 0; k < vecs_count; ++k) {
        if (!filter(block_keys[k])) {
          keeps |= (1ULL << k);
        } else {
          ++(*context_stats->mutable_filtered_count());
        }
      }
      const size_t block_offset = b * block_size;
      if (block_offset > size) {
        LOG_ERROR("Invalid IVF block range, off=%zu, size=%zu", block_offset,
                  size);
        return IndexError_ReadData;
      }
      const size_t serialized_size = std::min(block_size, size - block_offset);
      if (keeps == 0) {
        if (row_major &&
            !calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       false, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
        continue;
      }

      if (row_major) {
        if (!packed_quantizer_ && scatter_data.spans.size() == 1 &&
            (list_data.whole.data() || inverted_->base_data())) {
          prefetch_posting_block(scatter_data.spans[0].data + block_offset,
                                 serialized_size);
        }
        if (!calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       true, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
      } else {
        const void *block_data =
            static_cast<const char *>(data.data()) + block_offset;
        query_features_distance(query, block_data, vecs_count,
                                distances.data());
      }

      *(context_stats->mutable_dist_calced_count()) += vecs_count;

      uint32_t id_off = list_meta->id_offset + (i + b) * block_vecs;
      for (size_t k = 0; k < vecs_count; ++k) {
        if (keeps & (1ULL << k)) {
          if (block_keys[k] != kInvalidKey) {
            heap->emplace(block_keys[k], distances[k] * norm_val, id_off + k);
          }
        }
      }
    }
  }

  *scan_count = list_meta->vector_count;
  return 0;
}

//! search in inverted list without filter
int IVFEntity::search(size_t inverted_list_id, const void *query,
                      uint32_t *scan_count, IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats) const {
  return search(inverted_list_id, query, scan_count, heap, context_stats,
                nullptr);
}

int IVFEntity::search(size_t inverted_list_id, const void *query,
                      uint32_t *scan_count, IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats,
                      const PostingWindow *window) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  const auto list_meta = read_scan_meta(*this, inverted_list_id);
  ivf_assert(list_meta, inverted_meta_->read_error());

  const size_t block_vecs = header_.block_vector_count;
  scatter_distances_.resize(block_vecs);
  auto &distances = scatter_distances_;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const auto distance = [this, query](const void *features, size_t count,
                                      float *out) {
    query_features_distance(query, features, count, out);
  };
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  if (row_major) {
    scatter_vector_.resize(packed_quantizer_ ? block_size : element_size);
  }
  float norm_val;
  const int ret = inverted_list_normalize_value(inverted_list_id, &norm_val);
  ivf_check_error_code(ret);
  PostingScan list_data;
  const int read_status = read_list(*list_meta, list_data, window);
  ivf_check_error_code(read_status);
  const size_t batch_size = list_data.blocks_per_batch;
  ailego::BudgetedVector<uint64_t> column_keys;
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    const auto *keys = read_scan_keys(list_meta->id_offset + i * block_vecs,
                                      items, keys_block, column_keys);
    if (!keys) {
      return keys_->read_error();
    }

    //! Read vectors after keys so scatter-page pins cover computation only.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    IndexStorage::MemoryBlock data;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      const int status =
          read_batch(*list_meta, i, size, list_data, scatter_data);
      ivf_check_error_code(status);
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return inverted_->read_error();
    }
    ScatterCursor scatter_cursor(scatter_data);

    //! Compute distances for each block
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs_count =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      auto block_keys = keys + b * block_vecs;
      const size_t block_offset = b * block_size;
      if (block_offset > size) {
        LOG_ERROR("Invalid IVF block range, off=%zu, size=%zu", block_offset,
                  size);
        return IndexError_ReadData;
      }
      const size_t serialized_size = std::min(block_size, size - block_offset);
      if (row_major) {
        if (!packed_quantizer_ && scatter_data.spans.size() == 1 &&
            (list_data.whole.data() || inverted_->base_data())) {
          prefetch_posting_block(scatter_data.spans[0].data + block_offset,
                                 serialized_size);
        }
        if (!calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       true, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
      } else {
        const void *block_data =
            static_cast<const char *>(data.data()) + block_offset;
        query_features_distance(query, block_data, vecs_count,
                                distances.data());
      }
      for (size_t k = 0; k < vecs_count; ++k) {
        if (block_keys[k] != kInvalidKey) {
          uint32_t id = list_meta->id_offset + (i + b) * block_vecs + k;
          heap->emplace(block_keys[k], distances[k] * norm_val, id);
        }
      }
      *(context_stats->mutable_dist_calced_count()) += vecs_count;
    }
  }

  *scan_count = list_meta->vector_count;
  return 0;
}

turbo::ManyToManyDistanceFunc IVFEntity::many_distance() const {
  const auto &quantizer = quantizer_ ? quantizer_ : distance_quantizer_;
  if (!quantizer || meta_.major_order() != IndexMeta::MO_ROW ||
      packed_quantizer_ || !query_distance_.batch_valid())
    return {};
  const auto type = quantizer->type();
  if (type != turbo::QuantizeType::kFp16 && type != turbo::QuantizeType::kFp32)
    return {};
  return quantizer->many_distance();
}

int IVFEntity::search_many(
    size_t inverted_list_id,
    const std::vector<const turbo::DistanceImpl *> &queries,
    const turbo::ManyToManyDistanceFunc &distance,
    const std::vector<IndexDocumentHeap *> &heaps,
    const std::vector<IndexContext::Stats *> &stats,
    uint32_t *scan_count) const {
  const auto list_meta = read_scan_meta(*this, inverted_list_id);
  ivf_assert(list_meta, inverted_meta_->read_error());
  const size_t block_vecs = header_.block_vector_count;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const size_t n = queries.size();
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  const bool budget = uses_buffer_pool();
  const ailego::ConditionalBudgetedAllocator<float> scores(budget);
  const ailego::ConditionalBudgetedAllocator<const void *> pointers(budget);
  ailego::ConditionalBudgetedVector<float> distances(block_vecs * n, scores),
      tile(scores);
  ailego::ConditionalBudgetedVector<const void *> rows(block_vecs, pointers),
      query_ptrs(pointers);
  query_ptrs.reserve(n);
  for (const auto *q : queries) query_ptrs.push_back(q->query_storage().data());
  scatter_vector_.resize(element_size);
  const auto calculate = [&](const void *features, size_t m, float *out) {
    for (size_t i = 0; i < m; ++i) {
      rows[i] = static_cast<const char *>(features) + i * element_size;
    }
    if (n == 1) {
      queries[0]->batch(rows.data(), m, out);
      return;
    }
    // Full blocks already have the query-major output stride the kernel
    // expects. Only page fragments and the final partial block need a tile.
    if (m == block_vecs) {
      distance(rows.data(), query_ptrs.data(), m, n, queries[0]->dim(), out,
               nullptr);
      return;
    }
    tile.resize(m * n);
    distance(rows.data(), query_ptrs.data(), m, n, queries[0]->dim(),
             tile.data(), nullptr);
    const size_t offset = out - distances.data();
    for (size_t q = 0; q < n; ++q) {
      std::copy_n(tile.data() + q * m, m,
                  distances.data() + q * block_vecs + offset);
    }
  };
  float norm;
  const int ret = inverted_list_normalize_value(inverted_list_id, &norm);
  ivf_check_error_code(ret);
  PostingScan list_data;
  const int read_status = read_list(*list_meta, list_data);
  ivf_check_error_code(read_status);
  const size_t batch_size = list_data.blocks_per_batch;
  ailego::BudgetedVector<uint64_t> column_keys;
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    const size_t items =
        std::min(blocks * block_vecs, list_meta->vector_count - i * block_vecs);
    IndexStorage::MemoryBlock keys_block;
    const auto *keys = read_scan_keys(list_meta->id_offset + i * block_vecs,
                                      items, keys_block, column_keys);
    if (!keys) return keys_->read_error();
    // Keep the existing key-before-vector pin lifetime for paged storage.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    IndexStorage::Segment::ScatterBlock data;
    IndexStorage::MemoryBlock column_data;
    if (row_major) {
      const int status = read_batch(*list_meta, i, size, list_data, data);
      ivf_check_error_code(status);
    } else if (inverted_->read(off, column_data, size) != size) {
      return inverted_->read_error();
    }
    ScatterCursor cursor(data);
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      const size_t offset = b * block_size;
      if (offset > size) return IndexError_ReadData;
      if (!row_major) {
        // Full legacy blocks are interleaved; their partial tail is row-major.
        // Joint kernels consume the block directly and keep queries contiguous.
        // Unsupported metrics and partial blocks retain their M x 1 dispatch.
        const void *features =
            static_cast<const char *>(column_data.data()) + offset;
        calculator_->column_queries_distance(query_ptrs.data(), n, features,
                                             vecs, distances.data());
      } else if (!calculate_row_major_block(
                     &cursor, calculate, vecs, element_size,
                     std::min(block_size, size - offset),
                     scatter_vector_.data(), distances.data(), true, false))
        return IndexError_ReadData;
      for (size_t q = 0; q < n; ++q) {
        for (size_t k = 0; k < vecs; ++k) {
          const auto key = keys[b * block_vecs + k];
          if (key != kInvalidKey) {
            heaps[q]->emplace(key, distances[q * block_vecs + k] * norm,
                              list_meta->id_offset + (i + b) * block_vecs + k);
          }
        }
        *stats[q]->mutable_dist_calced_count() += vecs;
      }
    }
  }
  *scan_count = list_meta->vector_count;
  return 0;
}

int IVFEntity::search_by_keys(const std::vector<uint64_t> &keys,
                              const IndexFilter &filter,
                              IndexDocumentHeap *heap,
                              IndexContext::Stats *stats) const {
  if (!quantizer_) return IndexError_Unsupported;
  if (!query_distance_.valid() && packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  scatter_distances_.resize(header_.block_vector_count);
  auto &distances = scatter_distances_;
  // Consecutive candidates in the same packed block reuse its distance scan.
  uint64_t cached_block = std::numeric_limits<uint64_t>::max();
  for (uint64_t key : keys) {
    if (key == kInvalidKey) continue;
    if (filter.is_valid() && filter(key)) {
      ++(*stats->mutable_filtered_count());
      continue;
    }
    uint32_t id;
    int ret = key_to_id(key, &id);
    ivf_check_error_code(ret);
    if (id >= vector_count()) continue;
    InvertedVecLocation loc(0, false);
    if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc)) {
      return offsets_->read_error();
    }
    if (loc.column_major) return IndexError_InvalidFormat;
    float score = 0;
    IndexStorage::MemoryBlock data;
    if (packed_quantizer_) {
      // Packed offsets retain logical row positions for locating block/lane.
      const uint64_t block =
          loc.offset / header_.block_size * header_.block_size;
      const size_t lane = (loc.offset - block) / meta_.element_size();
      if (lane >= header_.block_vector_count) return IndexError_InvalidFormat;
      if (block != cached_block) {
        if (inverted_->read(block, data, header_.block_size) !=
            header_.block_size) {
          return inverted_->read_error();
        }
        query_features_distance(nullptr, data.data(),
                                header_.block_vector_count, distances.data());
        *stats->mutable_dist_calced_count() += header_.block_vector_count;
        cached_block = block;
      }
      score = distances[lane];
    } else {
      if (inverted_->read(loc.offset, data, meta_.element_size()) !=
          meta_.element_size()) {
        return inverted_->read_error();
      }
      query_features_distance(nullptr, data.data(), 1, &score);
      ++(*stats->mutable_dist_calced_count());
    }
    heap->emplace(key, score, id);
  }
  return 0;
}

//! search all inverted list with filter
int IVFEntity::search(const void *query, const IndexFilter &filter,
                      IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, filter, &scan_count, heap, context_stats);
    if (ret != 0) {
      return ret;
    }
  }

  return 0;
}

//! search all inverted list without filter
int IVFEntity::search(const void *query, IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, &scan_count, heap, context_stats);
    if (ret != 0) {
      return ret;
    }
  }

  return 0;
}

int IVFEntity::search_by_p_keys(const void *query,
                                const std::vector<uint64_t> &p_keys,
                                const IndexFilter &filter,
                                IndexDocumentHeap *heap,
                                IndexContext::Stats *context_stats) const {
  if (quantizer_) {
    // Packed PQ codes must be scored as blocks, not read as individual rows.
    return search_by_keys(p_keys, filter, heap, context_stats);
  }
  if (distance_quantizer_ && !query_distance_.valid()) {
    return IndexError_InvalidArgument;
  }
  for (uint64_t key : p_keys) {
    if (key == kInvalidKey) {
      continue;
    }
    if (filter.is_valid() && filter(key)) {
      ++(*context_stats->mutable_filtered_count());
      continue;
    }
    uint32_t id;
    int ret = key_to_id(key, &id);
    ivf_check_error_code(ret);
    if (id == std::numeric_limits<uint32_t>::max()) {
      continue;
    }
    float norm_value;
    ret = key_normalize_value(id, &norm_value);
    ivf_check_error_code(ret);
    IndexStorage::MemoryBlock vector;
    ret = read_posting_vector(id, vector);
    ivf_check_error_code(ret);
    float distance;
    if (distance_quantizer_) {
      calculator_->query_features_distance(query_distance_, vector.data(), 1,
                                           &distance);
    } else {
      // Column-major postings have been gathered into one row by the reader.
      calculator_->query_features_distance(query, vector.data(), false, 1,
                                           &distance);
    }
    ++(*context_stats->mutable_dist_calced_count());
    heap->emplace(key, distance * norm_value, id);
  }
  return 0;
}

int IVFEntity::key_normalize_value(uint32_t id, float *value) const {
  if (quantizer_ || !integer_quantizer_params_) {
    *value = quantizer_ ? 1.0f : norm_value_;
    return 0;
  }
  // Legacy per-centroid integer quantization uses a different posting scale
  // for each list. Local IDs are contiguous within each inverted list.
  size_t begin = 0;
  size_t end = inverted_list_count();
  while (begin < end) {
    const size_t mid = begin + (end - begin) / 2;
    size_t list_id = mid;
    auto list = read_scan_meta(*this, list_id);
    // Empty lists have no ID range. In particular, trailing lists in older
    // indexes can retain id_offset=0, so only compare nonempty lists.
    while (list && list->vector_count == 0 && list_id > begin) {
      list = read_scan_meta(*this, --list_id);
    }
    if (!list) {
      return inverted_meta_->read_error();
    }
    if (list->vector_count == 0) {
      begin = mid + 1;
      continue;
    }
    if (id < list->id_offset) {
      end = list_id;
    } else if (id - list->id_offset >= list->vector_count) {
      begin = mid + 1;
    } else {
      return inverted_list_normalize_value(list_id, value);
    }
  }
  return IndexError_InvalidFormat;
}

int IVFEntity::get_vector(size_t id, IndexStorage::MemoryBlock &block) const {
  if (id >= vector_count()) return IndexError_InvalidArgument;
  if (features_) {
    const size_t element_size = result_row_size();
    size_t off = id * element_size;
    if (features_->read(off, block, element_size) != element_size) {
      LOG_ERROR("Failed to read segment, off=%zu size=%zu", off, element_size);
      return features_->read_error();
    }
    return 0;
  }


  return read_posting_vector(id, block);
}

int IVFEntity::read_posting_vector(size_t id,
                                   IndexStorage::MemoryBlock &block) const {
  if (id >= vector_count()) {
    return IndexError_InvalidArgument;
  }
  if (chunk_reader_) block.reset();
  IndexStorage::MemoryBlock data_block;
  size_t size = sizeof(InvertedVecLocation);
  if (offsets_->read(id * size, data_block, size) != size) {
    LOG_ERROR("Failed to read offsets segment, id=%zu", id);
    return offsets_->read_error();
  }
  const auto loc = *static_cast<const InvertedVecLocation *>(data_block.data());
  data_block.reset();
  if (loc.column_major) {
    vector_.resize(meta_.element_size());
    auto unit_size = IndexMeta::AlignSizeof(meta_.data_type());
    size_t cols = meta_.element_size() / unit_size;
    size_t step = block_vector_count() * unit_size;
    size_t rd_size = step * (cols - 1) + unit_size;
    IndexStorage::MemoryBlock vector_block;
    if (inverted_->read(loc.offset, vector_block, rd_size) != rd_size) {
      LOG_ERROR("Failed to read data, off=%zu size=%zu",
                static_cast<size_t>(loc.offset), rd_size);
      return inverted_->read_error();
    }
    for (size_t c = 0; c < cols; ++c) {
      vector_.replace(
          c * unit_size, unit_size,
          reinterpret_cast<const char *>(vector_block.data()) + c * step,
          unit_size);
    }
    block.reset(vector_.data());
    return 0;
  } else {
    if (inverted_->read(loc.offset, block, meta_.element_size()) !=
        meta_.element_size()) {
      LOG_ERROR("Failed to read data, off=%zu size=%u",
                static_cast<size_t>(loc.offset), meta_.element_size());
      return inverted_->read_error();
    }
    return 0;
  }
}

uint32_t IVFEntity::key_to_id(uint64_t key) const {
  uint32_t id = std::numeric_limits<uint32_t>::max();
  if (key_to_id(key, &id) != 0) {
    return std::numeric_limits<uint32_t>::max();
  }
  return id;
}

int IVFEntity::key_to_id(uint64_t key, uint32_t *id) const {
  *id = std::numeric_limits<uint32_t>::max();
  //! Do binary search
  uint32_t start = 0UL;
  uint32_t end = vector_count();
  IndexStorage::MemoryBlock data;
  uint32_t idx = 0u;
  while (start < end) {
    idx = start + (end - start) / 2;
    if (ailego_unlikely(mapping_->read(idx * sizeof(uint32_t), data,
                                       sizeof(uint32_t)) != sizeof(uint32_t))) {
      LOG_ERROR("Failed to read mapping segment, idx=%u", idx);
      return mapping_->read_error();
    }
    IndexStorage::MemoryBlock key_block;
    uint32_t local_id = *reinterpret_cast<const uint32_t *>(data.data());
    data.reset();
    if (local_id >= vector_count()) {
      return IndexError_InvalidFormat;
    }
    const auto *key_data = get_keys(local_id, 1, key_block);
    if (!key_data) return keys_->read_error();
    const auto mkey = *key_data;
    if (mkey < key) {
      start = idx + 1;
    } else if (mkey > key) {
      end = idx;
    } else {
      *id = local_id;
      return 0;
    }
  }
  return 0;
}

int IVFEntity::get_vector_by_key(uint64_t key,
                                 IndexStorage::MemoryBlock &block) const {
  // A reused output may still own the workspace needed to look up this key.
  if (chunk_reader_) block.reset();
  uint32_t id;
  int ret = key_to_id(key, &id);
  if (ret != 0) return ret;
  if (id == std::numeric_limits<uint32_t>::max()) return IndexError_NoExist;
  return get_vector(id, block);
}

IVFEntity::Pointer IVFEntity::clone() const {
  auto entity = std::make_shared<IVFEntity>();
  return clone(entity);
}

IVFEntity::Pointer IVFEntity::clone(const IVFEntity::Pointer &entity) const {
  if (!entity) {
    LOG_ERROR("Failed to alloc IVFEntity");
    return nullptr;
  }

  auto inverted = inverted_->clone();
  ivf_assert_with_msg(inverted, nullptr, "Failed to clone inverted segment");

  auto inverted_meta = inverted_meta_->clone();
  ivf_assert_with_msg(inverted_meta, nullptr,
                      "Failed to clone inverted meta segment");

  auto keys = keys_->clone();
  ivf_assert_with_msg(keys, nullptr, "Failed to clone keys segment");

  auto offsets = offsets_->clone();
  ivf_assert_with_msg(offsets, nullptr, "Failed to clone offsets segment");

  auto mapping = mapping_->clone();
  ivf_assert_with_msg(mapping, nullptr, "Failed to clone mapping segment");

  IndexStorage::Segment::Pointer integer_quantizer_params;
  if (integer_quantizer_params_) {
    integer_quantizer_params = integer_quantizer_params_->clone();
    if (!integer_quantizer_params) {
      LOG_ERROR("Failed to clone integer quantizer params segment");
      return nullptr;
    }
  }
  IndexStorage::Segment::Pointer features;
  if (features_) {
    features = features_->clone();
    if (!features) {
      LOG_ERROR("Failed to clone features segment");
      return nullptr;
    }
  }

  entity->meta_ = this->meta_;
  entity->reformer_ = this->reformer_;
  entity->calculator_ = this->calculator_;
  entity->quantizer_ = this->quantizer_;
  entity->distance_quantizer_ = this->distance_quantizer_;
  entity->reset_query();
  entity->packed_quantizer_ = packed_quantizer_;
  entity->packed_query_ = {};
  entity->header_ = this->header_;
  entity->container_ = this->container_;

  entity->inverted_ = inverted;
  entity->init_read_buffers();
  entity->inverted_meta_ = inverted_meta;
  entity->keys_ = keys;
  entity->offsets_ = offsets;
  entity->mapping_ = mapping;
  entity->integer_quantizer_params_ = integer_quantizer_params;
  entity->features_ = features;
  entity->norm_value_ = this->norm_value_;
  entity->norm_value_sqrt_ = this->norm_value_sqrt_;

  return entity;
}

IndexStorage::Segment::Pointer IVFEntity::load_segment(
    const std::string &seg_id, size_t expect_size) const {
  auto segment = container_->get(seg_id);
  if (!segment) {
    LOG_ERROR("Failed to get segment %s", seg_id.c_str());
    return nullptr;
  }
  if (expect_size && segment->data_size() != expect_size) {
    LOG_ERROR("Invalid segment %s size=%zu, total_vecs=%u", seg_id.c_str(),
              segment->data_size(), header_.total_vector_count);
    return nullptr;
  }
  return segment;
}

}  // namespace core
}  // namespace zvec
