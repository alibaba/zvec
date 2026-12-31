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
#include <zvec/ailego/internal/platform.h>
#if defined(AILEGO_ARM64_NEON)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <ailego/pattern/scope_guard.h>
#include <core/quantizer/distance_quantizer.h>
#include <core/quantizer/quantizer_params.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include <turbo/quantizer/pq_int4_quantizer/pq_int4_quantizer.h>
#include "metric/metric_params.h"
#include "ivf_utility.h"
namespace zvec {
namespace core {

namespace {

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
                                             IndexQueryMeta *ometa) {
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
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform(const void *query,
                                             const IndexQueryMeta &qmeta,
                                             uint32_t count, const void **out,
                                             IndexQueryMeta *ometa) {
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
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform_gpu(const void *query,
                                                 const IndexQueryMeta &qmeta,
                                                 uint32_t count,
                                                 const void **out,
                                                 IndexQueryMeta *ometa) {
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
}


//! Convert a record
int IVFEntity::IVFReformerWrapper::convert(const void *record,
                                           const IndexQueryMeta &rmeta,
                                           const void **out,
                                           IndexQueryMeta *ometa) {
  if (type_ == kReformerTpNone) {
    *out = record;
    *ometa = rmeta;
    return 0;
  }

  int ret = reformer_->convert(record, rmeta, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
}

//! Convert records
int IVFEntity::IVFReformerWrapper::convert(const void *records,
                                           const IndexQueryMeta &rmeta,
                                           uint32_t count, const void **out,
                                           IndexQueryMeta *ometa) {
  if (type_ == kReformerTpNone) {
    *out = records;
    *ometa = rmeta;
    return 0;
  }
  int ret = reformer_->convert(records, rmeta, count, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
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
    return IndexError_ReadData;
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

  if (header_.block_vector_count == 0 || meta_.element_size() == 0 ||
      header_.block_size < static_cast<uint64_t>(header_.block_vector_count) *
                               meta_.element_size()) {
    LOG_ERROR("Invalid IVF posting block layout");
    return IndexError_InvalidFormat;
  }

  distance_quantizer_.reset();
  packed_quantizer_ = nullptr;
  residual_centers_.reset();
  reset_query();
  const bool residual = container->has(IVF_PQ_RESIDUAL_CENTERS_SEG_ID);
  const auto &attributes = meta_.attributes();
  if (attributes.has(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE)) {
    uint32_t version = 0;
    if (!attributes.get(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE, &version) ||
        version !=
            (residual ? kIVFResidualPqFormatVersion : kIVFTurboFormatVersion)) {
      LOG_ERROR("Unsupported Turbo IVF posting format");
      return IndexError_InvalidFormat;
    }
    // A marked Turbo index must have its state segment, even for FP32.
    return load_quantizer(container);
  }
  if (residual) return IndexError_InvalidFormat;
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
  if (container->vec_buffer_pool() &&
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
  if (container->has(IVF_PQ_RESIDUAL_CENTERS_SEG_ID)) {
    const size_t dim = raw_meta.dimension();
    const size_t count = header_.inverted_list_count;
    auto centers = container->get(IVF_PQ_RESIDUAL_CENTERS_SEG_ID);
    if (!centers || !dim || !count || count > SIZE_MAX / sizeof(float) / dim ||
        quantizer->type() != turbo::QuantizeType::kPQ ||
        raw_meta.data_type() != IndexMeta::DT_FP32 ||
        raw_meta.metric_name() != "SquaredEuclidean" ||
        meta_.data_type() != IndexMeta::DT_INT4 ||
        centers->data_size() != dim * count * sizeof(float)) {
      return IndexError_InvalidFormat;
    }
    try {
      auto values = std::make_shared<FloatBuffer>(
          dim * count, ailego::ConditionalBudgetedAllocator<float>(
                           quantizer->memory_policy()));
      const auto bytes = centers->data_size();
      if (centers->fetch(0, values->data(), bytes) != bytes)
        return centers->read_error();
      residual_centers_ = std::move(values);
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    }
  }
  quantizer_ = std::move(quantizer);
  packed_query_ = {};
  query_distance_ = turbo::DistanceImpl{};
  calculator_ = std::make_shared<IVFDistanceCalculator>(
      meta_, nullptr, header_.block_vector_count);
  return 0;
}

// For a posting encoded as x - c, score ||(q - c) - PQ(x - c)||^2.
// Fill the bound LUT in place, once per list, including keyed searches.
int IVFEntity::prepare_residual_list(size_t list) const try {
  if (list >= inverted_list_count() || !residual_lut_)
    return IndexError_InvalidArgument;
  if (list == residual_list_) return 0;
  residual_list_ = SIZE_MAX;
  const size_t dim = quantizer_->dim();
  const auto *center = residual_centers_->data() + list * dim;
  auto *scratch = residual_query_.data() + dim;
  for (size_t j = 0; j < dim; ++j) scratch[j] = residual_query_[j] - center[j];
  quantizer_->quantize_query(scratch, residual_lut_->data());
  residual_list_ = list;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFEntity::bind_query(const void *query, const IndexQueryMeta &qmeta) try {
  if (distance_quantizer_) {
    // The legacy pipeline has already converted the query to the posting
    // layout.
    query_distance_ = distance_quantizer_->distance(query, qmeta);
    return query_distance_.valid() ? 0 : IndexError_Unsupported;
  }
  if (!quantizer_) {
    return 0;
  }
  query_distance_ = turbo::DistanceImpl{};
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
    if (residual_centers_) {
      const size_t dim = quantizer_->dim();
      if (qmeta.dimension() != dim || !query) return IndexError_InvalidArgument;
      residual_query_ =
          FloatBuffer(2 * dim, ailego::ConditionalBudgetedAllocator<float>(
                                   quantizer_->memory_policy()));
      std::memcpy(residual_query_.data(), query, dim * sizeof(float));
      residual_lut_ = lut;
      residual_list_ = SIZE_MAX;
    } else {
      quantizer_->quantize_query(query, lut->data());
    }
    query_distance_ = quantizer_->distance_owned(std::move(lut), qmeta);
    return query_distance_.valid() ? 0 : IndexError_Unsupported;
  }
  if (quantizer_->memory_policy() == ailego::AllocationBudget::kWorkspace)
    query_encoding_.reserve(bytes);
  else
    query_encoding_.data.reserve(bytes);
  auto &encoded = query_encoding_.data;
  encoded.clear();
  IndexQueryMeta encoded_meta;
  int ret = quantizer_->quantize(query, qmeta, &encoded, &encoded_meta);
  ivf_check_with_msg(ret, "Failed to encode Turbo IVF query");
  if (encoded.size() != quantizer_->quantized_query_vector_length()) {
    LOG_ERROR("Unexpected Turbo IVF query code size");
    return IndexError_InvalidArgument;
  }
  if (packed_quantizer_) {
    packed_query_ = std::string_view(encoded.data(), encoded.size());
    return 0;
  }
  query_distance_ = quantizer_->distance(encoded.data(), encoded_meta);
  if (!query_distance_.valid()) {
    LOG_ERROR("Turbo quantizer does not support IVF posting distances");
    return IndexError_Unsupported;
  }
  return 0;
} catch (const std::bad_alloc &) {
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

  LOG_DEBUG(
      "Load inverted index done, docs=%u invertedListCnt=%u "
      "elementSize=%u metric=%s reformer=%s",
      header_.total_vector_count, header_.inverted_list_count,
      meta_.element_size(), meta_.metric_name().c_str(),
      meta_.reformer_name().c_str());
  return 0;
}

int IVFEntity::search(size_t inverted_list_id, const void *query,
                      const IndexFilter &filter, uint32_t *scan_count,
                      IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = this->inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, inverted_meta_->read_error());
  if (residual_centers_ && list_meta->vector_count) {
    const int rc = prepare_residual_list(inverted_list_id);
    ivf_check_error_code(rc);
  }

  IndexStorage::MemoryBlock data;
  const size_t block_vecs = header_.block_vector_count;
  scatter_distances_.resize(block_vecs);
  auto &distances = scatter_distances_;
  const size_t batch_size = kBatchBlocks;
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
  const auto norm_val = this->inverted_list_normalize_value(inverted_list_id);
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) {
      return keys_->read_error();
    }

    //! Read vectors after keys. A resident scatter read pins no pages while a
    //! second segment is faulted into a small buffer pool.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      if (inverted_->read_scatter(off, scatter_data, size) != size) {
        LOG_ERROR("Failed to scatter-read block, off=%zu, size=%zu", off, size);
        return inverted_->read_error();
      }
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return IndexError_ReadData;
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
            inverted_->base_data()) {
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

#if defined(AILEGO_ARM64_NEON) && !defined(__AARCH64EB__)
// Sift through FullLevels complete levels below the root and at most two
// more levels. Near the leaves both the stopping point and the presence
// of children are unpredictable, so use conditional selects there.
template <size_t FullLevels>
static inline void replace_pq_root(IVFPqHit *hits, size_t n, IVFPqHit value) {
  size_t hole = 0;
  for (size_t level = 0; level < FullLevels; ++level) {
    const size_t left = 2 * hole + 1;
    const float a = hits[left].score(), b = hits[left + 1].score();
    if (!(value.score() < std::max(a, b))) {
      hits[hole] = value;
      return;
    }
    const size_t child = left + (a < b);
    hits[hole] = hits[child];
    hole = child;
  }
  // Clamp both loads. A missing right child compares equal to the left
  // one. With no child, or after stopping, the hole stays put.
  for (size_t i = 0; i < 2; ++i) {
    const size_t left = 2 * hole + 1;
    const float a = hits[std::min(left, n - 1)].score();
    const float b = hits[std::min(left + 1, n - 1)].score();
    const size_t child = left < n ? left + (a < b) : hole;
    const size_t next = value.score() < std::max(a, b) ? child : hole;
    hits[hole] = hits[next];
    hole = next;
  }
  hits[hole] = value;
}
#endif

void IVFPqHeap::push_block(const uint64_t *keys, const float *scores,
                           size_t count) {
  size_t i = 0;
#if defined(AILEGO_ARM64_NEON) && !defined(__AARCH64EB__)
  if (!full()) {
    auto &heap = mutable_container();
    const size_t target = limit();
    while (i < count && heap.size() < target) {
      if (scores[i] <= threshold_ && keys[i] != kInvalidKey) {
        heap.emplace_back(keys[i], scores[i]);
        std::push_heap(heap.begin(), heap.end());
      }
      ++i;
    }
  }
  // After the heap fills the bound can only tighten. Visit surviving lanes
  // in posting order, rechecking the bound after each replacement.
  if (full()) {
    auto *const hits = mutable_container().data();
    const size_t n = size();
    for (; i + 16 <= count; i += 16) {
      // For small top-k most blocks contribute no hits. A numeric min
      // ignores NaNs, which must never hide a valid candidate.
      if (n <= 32 && i + 32 <= count) {
        const auto *p = scores + i;
        auto min8 = [](const float *x) {
          return vminnmq_f32(vld1q_f32(x), vld1q_f32(x + 4));
        };
        const auto m0 = vminnmq_f32(min8(p), min8(p + 8));
        const auto m1 = vminnmq_f32(min8(p + 16), min8(p + 24));
        if (vminnmvq_f32(vminnmq_f32(m0, m1)) >= hits[0].score()) {
          i += 16;
          continue;
        }
      }
      const auto bound = vdupq_n_f32(hits[0].score());
      auto mask8 = [&](const float *p) {
        return vcombine_u16(vmovn_u32(vcltq_f32(vld1q_f32(p), bound)),
                            vmovn_u32(vcltq_f32(vld1q_f32(p + 4), bound)));
      };
      const auto lanes = vcombine_u8(vmovn_u16(mask8(scores + i)),
                                     vmovn_u16(mask8(scores + i + 8)));
      // Pack the 16 comparisons into one bit per nibble.
      const auto bits = vshrn_n_u16(vreinterpretq_u16_u8(lanes), 4);
      uint64_t mask =
          vget_lane_u64(vreinterpret_u64_u8(bits), 0) & 0x1111111111111111ULL;
      while (mask) {
        const size_t j = i + ailego_ctz64(mask) / 4;
        if (scores[j] < hits[0].score() && keys[j] != kInvalidKey) {
          const IVFPqHit value(keys[j], scores[j]);
          // A heap with L full levels below the root needs 2^(L+1)-1
          // slots. Specialize in pairs of levels for common search sizes.
          if (n >= 31 && n < 127) {
            replace_pq_root<4>(hits, n, value);
          } else if (n >= 7 && n < 31) {
            replace_pq_root<2>(hits, n, value);
          } else if (n >= 127 && n < 511) {
            replace_pq_root<6>(hits, n, value);
          } else {
            emplace(keys[j], scores[j]);
          }
        }
        mask &= mask - 1;
      }
    }
  }
#endif
  for (; i < count; ++i) {
    if (scores[i] <= threshold_ && (!full() || scores[i] < front().score()) &&
        keys[i] != kInvalidKey)
      emplace(keys[i], scores[i]);
  }
}

//! search in inverted list without filter
int IVFEntity::search(size_t inverted_list_id, const void *query,
                      uint32_t *scan_count, IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats,
                      IVFPqHeap *pq_heap) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, inverted_meta_->read_error());
  if (residual_centers_ && list_meta->vector_count) {
    const int rc = prepare_residual_list(inverted_list_id);
    ivf_check_error_code(rc);
  }

  IndexStorage::MemoryBlock data;
  const size_t block_vecs = header_.block_vector_count;
  // The multi-block kernel advances by packed code bytes only. Cosine
  // reserves extra metadata space in the persisted stride, so read those
  // blocks individually on both mapped and scatter paths.
  const bool packed_batch =
      pq_heap && packed_quantizer_ && meta_.extra_meta_size() == 0;
  scatter_distances_.resize(block_vecs * (packed_batch ? kBatchBlocks : 1));
  auto &distances = scatter_distances_;
  const size_t batch_size = kBatchBlocks;
  const size_t block_size = header_.block_size;

  // Packed lists consist of complete, padded blocks. On stable mappings
  // the entire list is directly addressable, including the last block.
  // Keep small batches so the distance buffer stays hot in L1.
  if (packed_batch) {
    const auto *codes = inverted_->base_data();
    const auto *key_data = keys_->base_data();
    if (codes && key_data &&
        reinterpret_cast<uintptr_t>(key_data) % alignof(uint64_t) == 0) {
      const size_t count = list_meta->vector_count;
      const size_t start = list_meta->id_offset;
      const size_t offset = list_meta->offset;
      const size_t blocks = list_meta->block_count;
      const size_t key_count = keys_->data_size() / sizeof(uint64_t);
      const size_t bytes = inverted_->data_size();
      if (start > key_count || count > key_count - start || offset > bytes ||
          blocks > (bytes - offset) / block_size ||
          blocks != (count + block_vecs - 1) / block_vecs)
        return IndexError_InvalidFormat;
      const auto *ids = reinterpret_cast<const uint64_t *>(key_data) + start;
      for (size_t i = 0; i < blocks; i += batch_size) {
        const size_t items =
            std::min(batch_size * block_vecs, count - i * block_vecs);
        packed_quantizer_->calc_distance_packed_block(
            codes + offset + i * block_size, items, packed_query_.data(),
            distances.data());
        pq_heap->push_block(ids + i * block_vecs, distances.data(), items);
      }
      *(context_stats->mutable_dist_calced_count()) += count;
      *scan_count = count;
      return 0;
    }
  }
  const size_t element_size = meta_.element_size();
  const auto distance = [this, query](const void *features, size_t count,
                                      float *out) {
    query_features_distance(query, features, count, out);
  };
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  if (row_major) {
    scatter_vector_.resize(packed_quantizer_ ? block_size : element_size);
  }
  const auto norm_val = this->inverted_list_normalize_value(inverted_list_id);
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) {
      return keys_->read_error();
    }

    //! Read vectors after keys so scatter-page pins cover computation only.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      if (inverted_->read_scatter(off, scatter_data, size) != size) {
        LOG_ERROR("Failed to scatter-read block, off=%zu, size=%zu", off, size);
        return inverted_->read_error();
      }
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return IndexError_ReadData;
    }
    ScatterCursor scatter_cursor(scatter_data);

    // One packed LUT serves the entire contiguous run. Keep the per-block
    // gather path for split pages and never read an incomplete padded tail.
    if (packed_batch && row_major && size == blocks * block_size &&
        scatter_cursor.contiguous_size() >= size) {
      packed_quantizer_->calc_distance_packed_block(
          scatter_cursor.data(), items, packed_query_.data(), distances.data());
      pq_heap->push_block(keys, distances.data(), items);
      *(context_stats->mutable_dist_calced_count()) += items;
      continue;
    }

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
            inverted_->base_data()) {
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
      if (pq_heap) {
        pq_heap->push_block(block_keys, distances.data(), vecs_count);
      } else {
        for (size_t k = 0; k < vecs_count; ++k) {
          if (block_keys[k] != kInvalidKey) {
            uint32_t id = list_meta->id_offset + (i + b) * block_vecs + k;
            heap->emplace(block_keys[k], distances[k] * norm_val, id);
          }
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
  IndexStorage::MemoryBlock meta_block;
  const auto list_meta = inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, IndexError_ReadData);
  const size_t block_vecs = header_.block_vector_count;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const size_t n = queries.size();
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  std::vector<float> distances(block_vecs * n), tile;
  std::vector<const void *> rows(block_vecs), query_ptrs;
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
  const auto norm = inverted_list_normalize_value(inverted_list_id);
  for (size_t i = 0; i < list_meta->block_count; i += kBatchBlocks) {
    const size_t blocks = std::min(kBatchBlocks, list_meta->block_count - i);
    const size_t items =
        std::min(blocks * block_vecs, list_meta->vector_count - i * block_vecs);
    IndexStorage::MemoryBlock keys_block;
    const auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) return IndexError_ReadData;
    // Keep the existing key-before-vector pin lifetime for paged storage.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    IndexStorage::Segment::ScatterBlock data;
    IndexStorage::MemoryBlock column_data;
    if (row_major ? inverted_->read_scatter(off, data, size) != size
                  : inverted_->read(off, column_data, size) != size) {
      return IndexError_ReadData;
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

// A tile owns its LUTs separately. Do not overwrite the bound query's
// single-list cache when scoring a row from a tile.
int IVFEntity::score_keyed_row(uint32_t id, const float *lut,
                               float *score) const {
  InvertedVecLocation loc(0, false);
  if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc))
    return offsets_->read_error();
  if (loc.column_major) return IndexError_InvalidFormat;
  IndexStorage::MemoryBlock data;
  if (inverted_->read(loc.offset, data, meta_.element_size()) !=
      meta_.element_size())
    return inverted_->read_error();
  const void *code = data.data();
  if (lut) {
    quantizer_->calc_distance_dp_query_batch(&code, 1, lut, score);
  } else {
    query_features_distance(nullptr, code, 1, score);
  }
  return 0;
}

// Local IDs are contiguous per list. Visit them in posting order so that
// even interleaved keys need only one query rotation and LUT per touched list.
int IVFEntity::search_residual_keys(const std::vector<uint64_t> &keys,
                                    const IndexFilter &filter,
                                    IndexDocumentHeap *heap,
                                    IndexContext::Stats *stats) const try {
  struct Candidate {
    uint32_t id;
    uint32_t position;
  };
  struct Result {
    uint32_t id{UINT32_MAX};
    float score{0};
  };
  const auto budget = quantizer_->memory_policy();
  ailego::ConditionalBudgetedVector<Candidate> order{
      ailego::ConditionalBudgetedAllocator<Candidate>(budget)};
  ailego::ConditionalBudgetedVector<Result> results{
      ailego::ConditionalBudgetedAllocator<Result>(budget)};
  if (keys.size() > order.max_size() || keys.size() > results.max_size())
    return IndexError_Overflow;
  order.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto key = keys[i];
    if (key == kInvalidKey) continue;
    if (filter.is_valid() && filter(key)) {
      ++(*stats->mutable_filtered_count());
      continue;
    }
    uint32_t id;
    int ret = key_to_id(key, &id, /*probe_rank=*/true);
    ivf_check_error_code(ret);
    if (id < vector_count()) order.push_back({id, static_cast<uint32_t>(i)});
  }
  if (order.empty()) return 0;
  std::sort(order.begin(), order.end(),
            [](const Candidate &a, const Candidate &b) { return a.id < b.id; });
  results.resize(keys.size());
  // The tile contains different lists for this query. Keep the original
  // per-list arithmetic for quantizers without a matching batch kernel.
  constexpr size_t width = turbo::OpqRotator::kTile;
  const auto *pq =
      dynamic_cast<const turbo::PqInt4Quantizer *>(quantizer_.get());
  const bool tile =
      pq && pq->supports_residual_tile() && inverted_list_count() >= width / 2;
  const size_t stride = residual_lut_->size() / sizeof(float);
  FloatBuffer luts{ailego::ConditionalBudgetedAllocator<float>(budget)};
  size_t first = 0;
  while (first < order.size()) {
    size_t lists[width];
    const float *centers[width];
    size_t ends[width];
    size_t count = 0;
    size_t end = first;
    do {
      uint32_t list_end;
      int ret = list_for_id(order[end].id, &lists[count], &list_end);
      ivf_check_error_code(ret);
      centers[count] =
          residual_centers_->data() + lists[count] * quantizer_->dim();
      do {
        ++end;
      } while (end < order.size() && order[end].id < list_end);
      ends[count++] = end;
    } while (tile && count < width && end < order.size());
    const bool batched = tile && count >= width / 2;
    if (batched) {
      luts.resize(count * stride);
      pq->quantize_residual_tile(residual_query_.data(), centers, count,
                                 luts.data());
    }
    for (size_t i = 0; i < count; ++i) {
      if (!batched) {
        int ret = prepare_residual_list(lists[i]);
        ivf_check_error_code(ret);
      }
      const float *lut = batched ? luts.data() + i * stride : nullptr;
      for (; first < ends[i]; ++first) {
        const auto &candidate = order[first];
        auto &result = results[candidate.position];
        result.id = candidate.id;
        int ret = score_keyed_row(candidate.id, lut, &result.score);
        ivf_check_error_code(ret);
        ++(*stats->mutable_dist_calced_count());
      }
    }
  }
  // Replay in input order, including duplicates, to preserve tie breaking.
  for (size_t i = 0; i < results.size(); ++i) {
    if (results[i].id != UINT32_MAX)
      heap->emplace(keys[i], results[i].score, results[i].id);
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFEntity::search_by_keys(const std::vector<uint64_t> &keys,
                              const IndexFilter &filter,
                              IndexDocumentHeap *heap,
                              IndexContext::Stats *stats) const {
  if (!quantizer_) return IndexError_Unsupported;
  if (!query_distance_.valid() && packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  // Keep tiny selections on the direct path. Group positions use 32 bits.
  if (residual_centers_ && keys.size() > 8 && keys.size() <= UINT32_MAX) {
    return search_residual_keys(keys, filter, heap, stats);
  }
  if (packed_quantizer_) scatter_distances_.resize(header_.block_vector_count);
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
    int ret = key_to_id(key, &id, /*probe_rank=*/true);
    ivf_check_error_code(ret);
    if (id >= vector_count()) continue;
    if (residual_centers_) {
      size_t list;
      ret = list_for_id(id, &list);
      ivf_check_error_code(ret);
      ret = prepare_residual_list(list);
      ivf_check_error_code(ret);
    }
    float score = 0;
    if (packed_quantizer_) {
      InvertedVecLocation loc(0, false);
      if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc)) {
        return offsets_->read_error();
      }
      if (loc.column_major) return IndexError_InvalidFormat;
      IndexStorage::MemoryBlock data;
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
      ret = score_keyed_row(id, nullptr, &score);
      ivf_check_error_code(ret);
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
  size_t list_id;
  int ret = list_for_id(id, &list_id);
  ivf_check_error_code(ret);
  InvertedIntegerQuantizerParams params;
  if (integer_quantizer_params_->fetch(list_id * sizeof(params), &params,
                                       sizeof(params)) != sizeof(params)) {
    return IndexError_ReadData;
  }
  *value = convert_to_normalize_value(params.scale);
  return 0;
}

// Local IDs are contiguous within each inverted list.
int IVFEntity::list_for_id(uint32_t id, size_t *result,
                           uint32_t *list_end) const {
  size_t begin = 0;
  size_t end = inverted_list_count();
  while (begin < end) {
    const size_t mid = begin + (end - begin) / 2;
    size_t list_id = mid;
    IndexStorage::MemoryBlock meta_block;
    const auto *list = inverted_list_meta(list_id, meta_block);
    // Empty lists have no ID range. In particular, trailing lists in older
    // indexes can retain id_offset=0, so only compare nonempty lists.
    while (list && list->vector_count == 0 && list_id > begin) {
      list = inverted_list_meta(--list_id, meta_block);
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
      if (list_end) {
        if (list->vector_count > vector_count() - list->id_offset)
          return IndexError_InvalidFormat;
        *list_end = list->id_offset + list->vector_count;
      }
      *result = list_id;
      return 0;
    }
  }
  return IndexError_InvalidFormat;
}

int IVFEntity::get_vector(size_t id, IndexStorage::MemoryBlock &block) const {
  if (features_) {
    size_t element_size = features_->data_size() / vector_count();
    size_t off = id * element_size;
    if (features_->read(off, block, element_size) != element_size) {
      LOG_ERROR("Failed to read segment, off=%zu size=%zu", off, element_size);
      return features_->read_error();
    }
    return 0;
  }

  return read_posting_vector(id, block);
}

int IVFEntity::restore_residual(uint32_t id, std::string *decoded) const {
  if (!residual_centers_ || id >= vector_count() || !decoded)
    return IndexError_InvalidArgument;
  size_t list;
  int ret = list_for_id(id, &list);
  ivf_check_error_code(ret);
  const size_t dim = quantizer_->dim();
  if (decoded->size() != dim * sizeof(float)) return IndexError_InvalidFormat;
  const auto *center = residual_centers_->data() + list * dim;
  auto *row = reinterpret_cast<float *>(decoded->data());
  for (size_t j = 0; j < dim; ++j) row[j] += center[j];
  return 0;
}

int IVFEntity::read_posting_vector(size_t id,
                                   IndexStorage::MemoryBlock &block) const {
  if (id >= vector_count()) {
    return IndexError_InvalidArgument;
  }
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

int IVFEntity::key_to_id(uint64_t key, uint32_t *id, bool probe_rank) const {
  *id = std::numeric_limits<uint32_t>::max();
  //! Do binary search
  uint32_t start = 0UL;
  uint32_t end = vector_count();
  IndexStorage::MemoryBlock data;
  // Dense segment keys normally equal their sorted rank. Verify the key
  // before using the posting ID, and keep binary search for sparse keys.
  uint32_t idx = probe_rank && key < end ? static_cast<uint32_t>(key) : end / 2;
  while (start < end) {
    if (ailego_unlikely(mapping_->read(idx * sizeof(uint32_t), data,
                                       sizeof(uint32_t)) != sizeof(uint32_t))) {
      LOG_ERROR("Failed to read mapping segment, idx=%u", idx);
      return mapping_->read_error();
    }
    IndexStorage::MemoryBlock key_block;
    uint32_t local_id = *reinterpret_cast<const uint32_t *>(data.data());
    if (local_id >= vector_count()) {
      return IndexError_InvalidFormat;
    }
    if (ailego_unlikely(keys_->read(local_id * sizeof(uint64_t), key_block,
                                    sizeof(uint64_t)) != sizeof(uint64_t))) {
      LOG_ERROR("Read key from segment failed");
      return keys_->read_error();
    }
    const auto mkey = *static_cast<const uint64_t *>(key_block.data());
    if (mkey < key) {
      start = idx + 1;
    } else if (mkey > key) {
      end = idx;
    } else {
      *id = local_id;
      return 0;
    }
    idx = start + (end - start) / 2;
  }
  return 0;
}

int IVFEntity::get_vector_by_key(uint64_t key, IndexStorage::MemoryBlock &block,
                                 uint32_t *local_id) const {
  uint32_t id;
  int ret = key_to_id(key, &id);
  if (ret != 0) return ret;
  if (id == std::numeric_limits<uint32_t>::max()) return IndexError_NoExist;
  if (local_id) *local_id = id;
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
  entity->residual_centers_ = residual_centers_;
  entity->reset_query();
  entity->packed_quantizer_ = packed_quantizer_;
  entity->header_ = this->header_;
  entity->container_ = this->container_;

  entity->inverted_ = inverted;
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
