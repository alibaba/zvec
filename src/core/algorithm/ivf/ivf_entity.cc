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
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <ailego/pattern/scope_guard.h>
#include <core/quantizer/distance_quantizer.h>
#include <core/quantizer/quantizer_params.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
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
  ret = quantizer->init(raw_meta, meta_.quantizer_params());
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
      return IndexError_ReadData;
    }
    ret = quantizer->deserialize(data.data(), segment->data_size());
    ivf_check_with_msg(ret, "Failed to restore Turbo IVF quantizer");
  }

  if (quantizer->type() == turbo::QuantizeType::kRabit &&
      quantizer->require_train()) {
    return IndexError_NoReady;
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

int IVFEntity::bind_query(const void *query, const IndexQueryMeta &qmeta) {
  block_scanner_.reset();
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
  query_encoding_.reserve(quantizer_->quantized_query_vector_length());
  auto &encoded = query_encoding_;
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
  if (scan_blocks_) block_scanner_ = quantizer_->block_scanner(query_distance_);
  if (block_scanner_) {
    if (!block_scanner_->set_reuse_coarse_dot(packed_scan_reuse_dot_))
      return IndexError_Unsupported;
  }
  return 0;
}

int IVFEntity::load(const IndexStorage::Pointer &container, bool document_ids) {
  legacy_slot_count_ = 0;
  deleted_count_ = 0;
  block_scanner_.reset();
  scan_blocks_.reset();
  scan_list_offsets_.reset();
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

  scan_blocks_ = container->get(IVF_TURBO_SCAN_SEG_ID);
  if (scan_blocks_) {
    if (!quantizer_ || !quantizer_->scan_block_size() ||
        header_.block_vector_count > 32 ||
        scan_blocks_->data_size() !=
            header_.block_count * quantizer_->scan_block_size())
      return IndexError_InvalidFormat;
    auto offsets = std::make_shared<std::vector<size_t>>();
    offsets->reserve(header_.inverted_list_count);
    size_t total = 0;
    for (size_t i = 0; i < header_.inverted_list_count; ++i) {
      IndexStorage::MemoryBlock meta_block;
      const auto *list = inverted_list_meta(i, meta_block);
      if (!list ||
          list->block_count != (static_cast<size_t>(list->vector_count) +
                                header_.block_vector_count - 1) /
                                   header_.block_vector_count)
        return IndexError_InvalidFormat;
      offsets->push_back(total);
      total += list->block_count;
    }
    if (total != header_.block_count) return IndexError_InvalidFormat;
    scan_list_offsets_ = std::move(offsets);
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

  mapping_ = container->get(IVF_MAPPING_SEG_ID);
  if (!mapping_ || mapping_->data_size() < vector_count() * sizeof(uint32_t) ||
      mapping_->data_size() % sizeof(uint32_t) != 0 ||
      slot_count() > UINT32_MAX) {
    return IndexError_InvalidFormat;
  }

  if (slot_count() > vector_count()) {
    ret = validate_slot_mapping();
    ivf_check_error_code(ret);
  } else if (vector_count() != 0) {
    uint32_t id;
    uint64_t last_key;
    ret = read_ordered_key(vector_count() - 1, &id, &last_key);
    ivf_check_error_code(ret);
    if (last_key == kInvalidKey) {
      // Deleted postings sort after every live key in legacy mappings.
      size_t live_count;
      ret = find_ordered_key(kInvalidKey, &live_count, &id);
      ivf_check_error_code(ret);
      deleted_count_ = vector_count() - live_count;
      if (document_ids) {
        legacy_slot_count_ = vector_count();
        if (live_count != 0) {
          ret = read_ordered_key(live_count - 1, &id, &last_key);
          ivf_check_error_code(ret);
        }
      }
    }
    if (document_ids && last_key < UINT32_MAX && last_key >= vector_count())
      legacy_slot_count_ = last_key + 1;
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
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  if (block_scanner_)
    return search_packed(inverted_list_id, &filter, scan_count, heap,
                         context_stats, visitor);
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = this->inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, IndexError_ReadData);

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
      return IndexError_ReadData;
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
        return IndexError_ReadData;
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
            if (visitor)
              visitor(block_keys[k], distances[k] * norm_val);
            else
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
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  if (block_scanner_)
    return search_packed(inverted_list_id, nullptr, scan_count, heap,
                         context_stats, visitor);
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, IndexError_ReadData);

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
      return IndexError_ReadData;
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
        return IndexError_ReadData;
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
      for (size_t k = 0; k < vecs_count; ++k) {
        if (block_keys[k] != kInvalidKey) {
          uint32_t id = list_meta->id_offset + (i + b) * block_vecs + k;
          if (visitor)
            visitor(block_keys[k], distances[k] * norm_val);
          else
            heap->emplace(block_keys[k], distances[k] * norm_val, id);
        }
      }
      *(context_stats->mutable_dist_calced_count()) += vecs_count;
    }
  }

  *scan_count = list_meta->vector_count;
  return 0;
}

int IVFEntity::search_packed(size_t list_id, const IndexFilter *filter,
                             uint32_t *scan_count, IndexDocumentHeap *heap,
                             IndexContext::Stats *stats,
                             const CandidateVisitor &visitor) const {
  if (filter && filter->is_valid()) {
    return visitor ? search_packed_impl<true, true>(list_id, filter, scan_count,
                                                    heap, stats, visitor)
                   : search_packed_impl<true, false>(
                         list_id, filter, scan_count, heap, stats, visitor);
  }
  return visitor ? search_packed_impl<false, true>(list_id, nullptr, scan_count,
                                                   heap, stats, visitor)
                 : search_packed_impl<false, false>(
                       list_id, nullptr, scan_count, heap, stats, visitor);
}

// Stable mappings are scanned in place. Other backends fetch coarse codes and
// keys into bounded, reusable windows, releasing page pins before refinement.
// Full posting pages are still read only for blocks with surviving candidates.
template <bool HasFilter, bool HasVisitor>
int IVFEntity::search_packed_impl(size_t list_id, const IndexFilter *filter,
                                  uint32_t *scan_count, IndexDocumentHeap *heap,
                                  IndexContext::Stats *stats,
                                  const CandidateVisitor &visitor) const {
  if (list_id >= header_.inverted_list_count) return IndexError_OutOfRange;
  IndexStorage::MemoryBlock meta_block;
  const auto *stored_meta = inverted_list_meta(list_id, meta_block);
  if (!stored_meta) return IndexError_ReadData;
  const auto list = *stored_meta;
  meta_block.reset();
  *scan_count = 0;
  if (!list.vector_count) return 0;
  const size_t packed_size = quantizer_->scan_block_size();
  const size_t stride = meta_.element_size();
  const size_t block_vecs = header_.block_vector_count;
  const size_t coarse_offset = (*scan_list_offsets_)[list_id] * packed_size;
  const size_t key_offset = size_t(list.id_offset) * sizeof(uint64_t);
  const size_t row_bytes =
      size_t(list.block_count - 1) * header_.block_size +
      (size_t(list.vector_count) - size_t(list.block_count - 1) * block_vecs) *
          stride;
  const auto fits = [](size_t offset, size_t length, size_t total) {
    return offset <= total && length <= total - offset;
  };
  // The direct path bypasses Segment::read's range checks, so validate all
  // three list ranges once before constructing any mapped pointers.
  if (!fits(coarse_offset, size_t(list.block_count) * packed_size,
            scan_blocks_->data_size()) ||
      !fits(key_offset, size_t(list.vector_count) * sizeof(uint64_t),
            keys_->data_size()) ||
      !fits(list.offset, row_bytes, inverted_->data_size()))
    return IndexError_InvalidFormat;
  const auto *coarse_base = scan_blocks_->base_data();
  const auto *key_base = keys_->base_data();
  const auto *row_base = inverted_->base_data();
  const bool mapped_unfiltered = row_base && !HasFilter && !HasVisitor;
  const bool fused_candidates = mapped_unfiltered && packed_scan_pruning_;
  // At most 32 blocks and 64 KiB of coarse data. A single larger block is
  // allowed by the capability contract; RaBitQ blocks fit within 17 KiB.
  const size_t window_blocks =
      std::min(size_t(32), std::max(size_t(1), size_t(65536) / packed_size));
  if (!coarse_base) scan_buffer_.resize(window_blocks * packed_size);
  if (!key_base) scan_keys_.resize(window_blocks * block_vecs);
  if (!row_base) scatter_vector_.resize(stride);
  float worst = heap->full() ? heap->begin()->score()
                             : std::numeric_limits<float>::infinity();
  const auto rejected = [&](uint64_t key, float lower_bound) {
    if (!packed_scan_pruning_) return false;
    if constexpr (HasVisitor) {
      return visitor.threshold && lower_bound > visitor.threshold(key);
    } else {
      return lower_bound > worst;
    }
  };
  for (size_t first = 0; first < list.block_count; first += window_blocks) {
    const size_t blocks = std::min(window_blocks, list.block_count - first);
    const size_t items =
        std::min(blocks * block_vecs, list.vector_count - first * block_vecs);
    const size_t key_off = key_offset + first * block_vecs * sizeof(uint64_t);
    const uint64_t *window_keys;
    if (key_base) {
      window_keys = reinterpret_cast<const uint64_t *>(key_base + key_off);
    } else {
      const size_t bytes = items * sizeof(uint64_t);
      if (keys_->fetch(key_off, scan_keys_.data(), bytes) != bytes)
        return IndexError_ReadData;
      window_keys = scan_keys_.data();
    }
    // Delay coarse I/O until the first unfiltered candidate in the window.
    bool coarse_loaded = false;
    for (size_t b = 0; b < blocks; ++b) {
      const size_t block_id = first + b;
      const size_t id = list.id_offset + block_id * block_vecs;
      const size_t count = std::min(block_vecs, items - b * block_vecs);
      const uint64_t *keys = window_keys + b * block_vecs;
      uint32_t keeps = 0;
      for (size_t i = 0; i < count; ++i) {
        if (keys[i] == kInvalidKey) continue;
        // Mapped unfiltered scans can defer key checks until after pruning.
        // Stop at the first live key, retaining the all-deleted-block skip
        // without building a per-row mask for every live block.
        if (mapped_unfiltered) {
          keeps = 1;
          break;
        }
        if constexpr (HasFilter) {
          if ((*filter)(keys[i])) {
            ++(*stats->mutable_filtered_count());
            continue;
          }
        }
        keeps |= uint32_t(1) << i;
      }
      if (!keeps) {
        continue;
      }
      const void *packed;
      if (coarse_base) {
        packed = coarse_base + coarse_offset + block_id * packed_size;
      } else {
        if (!coarse_loaded) {
          const size_t bytes = blocks * packed_size;
          if (scan_blocks_->fetch(coarse_offset + first * packed_size,
                                  scan_buffer_.data(), bytes) != bytes)
            return IndexError_ReadData;
          coarse_loaded = true;
        }
        packed = scan_buffer_.data() + b * packed_size;
      }
      std::array<turbo::DistanceEstimate, 32> estimates;
      uint32_t candidates = 0;
      int ret = fused_candidates
                    ? block_scanner_->estimate_candidates(
                          packed, count, worst, estimates.data(), &candidates)
                    : block_scanner_->estimate(packed, count, estimates.data());
      if (ret != 0) return IndexError_InvalidFormat;
      *(stats->mutable_dist_calced_count()) += count;
      const auto consume = [&](const void *row, size_t i) {
        const float score = block_scanner_->refine(row, estimates[i]);
        if constexpr (HasVisitor) {
          visitor(keys[i], score);
        } else {
          heap->emplace(keys[i], score, id + i);
          if (heap->full()) worst = heap->begin()->score();
        }
      };
      const size_t off = list.offset + block_id * header_.block_size;
      if (row_base) {
        // No preliminary mask pass is needed when row access has no I/O cost.
        if (mapped_unfiltered) {
          if (packed_scan_pruning_) {
            while (candidates) {
              const size_t i = ailego_ctz32(candidates);
              candidates &= candidates - 1;
              if (estimates[i].lower_bound > worst) continue;
              if (keys[i] != kInvalidKey)
                consume(row_base + off + i * stride, i);
            }
          } else {
            for (size_t i = 0; i < count; ++i) {
              if (keys[i] != kInvalidKey)
                consume(row_base + off + i * stride, i);
            }
          }
        } else {
          for (size_t i = 0; i < count; ++i) {
            if ((keeps & (uint32_t(1) << i)) &&
                !rejected(keys[i], estimates[i].lower_bound))
              consume(row_base + off + i * stride, i);
          }
        }
      } else {
        for (size_t i = 0; i < count; ++i) {
          if ((keeps & (uint32_t(1) << i)) &&
              rejected(keys[i], estimates[i].lower_bound))
            keeps &= ~(uint32_t(1) << i);
        }
        if (!keeps) {
          continue;
        }
        IndexStorage::Segment::ScatterBlock rows;
        if (inverted_->read_scatter(off, rows, count * stride) !=
            count * stride)
          return IndexError_ReadData;
        ScatterCursor cursor(rows);
        for (size_t i = 0; i < count; ++i) {
          if (!(keeps & (uint32_t(1) << i)) ||
              rejected(keys[i], estimates[i].lower_bound)) {
            if (!cursor.skip(stride)) return IndexError_ReadData;
          } else if (cursor.contiguous_size() >= stride) {
            consume(cursor.data(), i);
            if (!cursor.skip(stride)) return IndexError_ReadData;
          } else {
            if (!cursor.copy(scatter_vector_.data(), stride))
              return IndexError_ReadData;
            consume(scatter_vector_.data(), i);
          }
        }
      }
    }
  }
  *scan_count = list.vector_count;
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

int IVFEntity::search_by_keys(const std::vector<uint64_t> &keys,
                              const IndexFilter &filter,
                              IndexDocumentHeap *heap,
                              IndexContext::Stats *stats,
                              const CandidateVisitor &visitor) const {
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
    uint32_t id;
    int ret = key_to_id(key, &id);
    ivf_check_error_code(ret);
    if (id >= vector_count()) continue;
    if (filter.is_valid() && filter(key)) {
      ++(*stats->mutable_filtered_count());
      continue;
    }
    InvertedVecLocation loc(0, false);
    if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc)) {
      return IndexError_ReadData;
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
          return IndexError_ReadData;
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
        return IndexError_ReadData;
      }
      query_features_distance(nullptr, data.data(), 1, &score);
      ++(*stats->mutable_dist_calced_count());
    }
    if (visitor)
      visitor(key, score);
    else
      heap->emplace(key, score, id);
  }
  return 0;
}

//! search all inverted list with filter
int IVFEntity::search(const void *query, const IndexFilter &filter,
                      IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, filter, &scan_count, heap, context_stats,
                           visitor);
    if (ret != 0) {
      return ret;
    }
  }

  return 0;
}

//! search all inverted list without filter
int IVFEntity::search(const void *query, IndexDocumentHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, &scan_count, heap, context_stats, visitor);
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
                                IndexContext::Stats *context_stats,
                                const CandidateVisitor &visitor) const {
  if (packed_quantizer_) {
    return search_by_keys(p_keys, filter, heap, context_stats, visitor);
  }
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid()) {
    return IndexError_InvalidArgument;
  }
  for (uint64_t key : p_keys) {
    if (key == kInvalidKey) {
      continue;
    }
    uint32_t id;
    int ret = key_to_id(key, &id);
    ivf_check_error_code(ret);
    if (id == std::numeric_limits<uint32_t>::max()) {
      continue;
    }
    if (filter.is_valid() && filter(key)) {
      ++(*context_stats->mutable_filtered_count());
      continue;
    }
    float norm_value;
    ret = key_normalize_value(id, &norm_value);
    ivf_check_error_code(ret);
    IndexStorage::MemoryBlock vector;
    ret = read_posting_vector(id, vector);
    ivf_check_error_code(ret);
    float distance;
    if (block_scanner_) {
      distance = block_scanner_->score_row(vector.data(), query_distance_);
    } else if (quantizer_ || distance_quantizer_) {
      calculator_->query_features_distance(query_distance_, vector.data(), 1,
                                           &distance);
    } else {
      // Column-major postings have been gathered into one row by the reader.
      calculator_->query_features_distance(query, vector.data(), false, 1,
                                           &distance);
    }
    ++(*context_stats->mutable_dist_calced_count());
    if (visitor)
      visitor(key, distance * norm_value);
    else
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
    IndexStorage::MemoryBlock meta_block;
    const auto *list = inverted_list_meta(list_id, meta_block);
    // Empty lists have no ID range. In particular, trailing lists in older
    // indexes can retain id_offset=0, so only compare nonempty lists.
    while (list && list->vector_count == 0 && list_id > begin) {
      list = inverted_list_meta(--list_id, meta_block);
    }
    if (!list) {
      return IndexError_ReadData;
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
      InvertedIntegerQuantizerParams params;
      if (integer_quantizer_params_->fetch(list_id * sizeof(params), &params,
                                           sizeof(params)) != sizeof(params)) {
        return IndexError_ReadData;
      }
      *value = convert_to_normalize_value(params.scale);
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
      return IndexError_Runtime;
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
  IndexStorage::MemoryBlock data_block;
  size_t size = sizeof(InvertedVecLocation);
  if (offsets_->read(id * size, data_block, size) != size) {
    LOG_ERROR("Failed to read offsets segment, id=%zu", id);
    return IndexError_ReadData;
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
      return IndexError_ReadData;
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
      return IndexError_ReadData;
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

int IVFEntity::validate_slot_mapping() const {
  // Keys are indexed by posting ID, so slot order can visit them randomly.
  // Keep one view of the compact keys and stream the potentially long NULL
  // tail.
  IndexStorage::MemoryBlock key_block;
  const size_t key_bytes = vector_count() * sizeof(uint64_t);
  if (key_bytes && keys_->read(0, key_block, key_bytes) != key_bytes) {
    const int err = keys_->read_error();
    if (err != IndexError_NoMemory) return err;
    // A small read budget can still validate live keys individually.
    key_block.reset();
  }

  std::array<uint32_t, 4096> ids;
  size_t values = 0;
  for (size_t start = 0; start < slot_count();) {
    const size_t count = std::min(ids.size(), slot_count() - start);
    const size_t bytes = count * sizeof(ids[0]);
    if (mapping_->fetch(start * sizeof(ids[0]), ids.data(), bytes) != bytes)
      return mapping_->read_error();
    for (size_t i = 0; i < count; ++i) {
      const uint32_t id = ids[i];
      if (id == UINT32_MAX) continue;
      if (id >= vector_count()) return IndexError_InvalidFormat;
      uint64_t key;
      const size_t offset = id * sizeof(key);
      if (key_block.data()) {
        std::memcpy(&key, static_cast<const char *>(key_block.data()) + offset,
                    sizeof(key));
      } else if (keys_->fetch(offset, &key, sizeof(key)) != sizeof(key)) {
        return keys_->read_error();
      }
      if (key != start + i) return IndexError_InvalidFormat;
      ++values;
    }
    start += count;
  }
  return values == vector_count() ? 0 : IndexError_InvalidFormat;
}

int IVFEntity::slot_to_id(size_t slot, uint32_t *id) const {
  if (slot >= slot_count()) return IndexError_OutOfRange;
  if (legacy_slot_count_) return key_to_id(slot, id);
  if (deleted_count_ && slot >= live_vector_count()) {
    *id = UINT32_MAX;
    return 0;
  }
  if (!mapping_ || mapping_->fetch(slot * sizeof(uint32_t), id, sizeof(*id)) !=
                       sizeof(*id)) {
    return IndexError_ReadData;
  }
  if (*id == UINT32_MAX && mapping_count() > vector_count()) return 0;
  return *id < vector_count() ? 0 : IndexError_InvalidFormat;
}

size_t IVFEntity::get_key_order_mapping(size_t rank, uint32_t *out,
                                        size_t count,
                                        bool include_empty) const {
  const size_t slots = key_order_mapping_count(include_empty);
  if (!mapping_ || !out || count == 0 || rank >= slots) return 0;
  count = std::min(count, slots - rank);
  if (!legacy_slot_count_ || !include_empty) {
    size_t mapped = count;
    if (deleted_count_ && include_empty) {
      mapped = rank < live_vector_count()
                   ? std::min(count, live_vector_count() - rank)
                   : 0;
      std::fill(out + mapped, out + count, UINT32_MAX);
    }
    const size_t bytes = mapped * sizeof(uint32_t);
    if (bytes && mapping_->fetch(rank * sizeof(uint32_t), out, bytes) != bytes)
      return 0;
    return count;
  }

  size_t ordered_rank;
  uint32_t id;
  if (find_ordered_key(rank, &ordered_rank, &id) != 0) return 0;
  std::fill_n(out, count, UINT32_MAX);
  for (; ordered_rank < live_vector_count(); ++ordered_rank) {
    uint64_t key;
    if (read_ordered_key(ordered_rank, &id, &key) != 0 || key < rank) return 0;
    if (key - rank >= count) break;
    out[key - rank] = id;
  }
  return count;
}

int IVFEntity::read_ordered_key(size_t rank, uint32_t *id,
                                uint64_t *key) const {
  if (mapping_->fetch(rank * sizeof(*id), id, sizeof(*id)) != sizeof(*id))
    return IndexError_ReadData;
  if (*id >= vector_count()) return IndexError_InvalidFormat;
  if (keys_->fetch(*id * sizeof(*key), key, sizeof(*key)) != sizeof(*key))
    return IndexError_ReadData;
  return 0;
}

int IVFEntity::find_ordered_key(uint64_t key, size_t *rank,
                                uint32_t *id) const {
  size_t start = 0;
  size_t end = live_vector_count();
  *id = UINT32_MAX;
  while (start < end) {
    size_t mid = start + (end - start) / 2;
    uint32_t local_id;
    uint64_t mid_key;
    int ret = read_ordered_key(mid, &local_id, &mid_key);
    if (ret != 0) return ret;
    if (mid_key < key) {
      start = mid + 1;
    } else if (mid_key > key || mid_key == kInvalidKey) {
      end = mid;
    } else {
      *rank = mid;
      *id = local_id;
      return 0;
    }
  }
  *rank = start;
  return 0;
}

int IVFEntity::key_to_id(uint64_t key, uint32_t *id) const {
  *id = UINT32_MAX;
  if (mapping_count() > vector_count()) {
    if (key >= mapping_count()) return 0;
    return slot_to_id(key, id);
  }
  size_t rank;
  return find_ordered_key(key, &rank, id);
}

int IVFEntity::get_vector_by_key(uint64_t key,
                                 IndexStorage::MemoryBlock &block) const {
  uint32_t id = this->key_to_id(key);
  if (id != std::numeric_limits<uint32_t>::max()) {
    return get_vector(id, block);
  } else {
    return IndexError_Runtime;
  }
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
  entity->query_distance_ = turbo::DistanceImpl{};
  entity->block_scanner_.reset();
  entity->packed_scan_pruning_ = packed_scan_pruning_;
  entity->packed_scan_reuse_dot_ = packed_scan_reuse_dot_;
  entity->scan_blocks_ = scan_blocks_ ? scan_blocks_->clone() : nullptr;
  if (scan_blocks_ && !entity->scan_blocks_) return nullptr;
  entity->scan_list_offsets_ = scan_list_offsets_;
  entity->packed_quantizer_ = packed_quantizer_;
  entity->packed_query_ = {};
  entity->header_ = this->header_;
  entity->container_ = this->container_;

  entity->inverted_ = inverted;
  entity->inverted_meta_ = inverted_meta;
  entity->keys_ = keys;
  entity->offsets_ = offsets;
  entity->mapping_ = mapping;
  entity->legacy_slot_count_ = legacy_slot_count_;
  entity->deleted_count_ = deleted_count_;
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
