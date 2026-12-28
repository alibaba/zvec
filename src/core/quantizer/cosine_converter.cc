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
#include <iterator>
#include <ailego/pattern/defer.h>
#include <core/quantizer/quantizer_params.h>
#include <turbo/norm/norm2_matrix.h>
#include <turbo/norm/normalizer.h>
#include <turbo/quantizer/entropy_integer_quantizer/integer_quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/turbo/turbo.h>
#include "rotator/rotator.h"
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "record_quantizer.h"
#include "../metric/metric_params.h"

namespace zvec {
namespace core {

namespace {

void Fp32ToFp16Fallback(const float *input, size_t dimension, void *output) {
  ailego::FloatHelper::ToFP16(input, dimension,
                              static_cast<uint16_t *>(output));
}

turbo::ConvertFunc ResolveFp16ConvertFunc() {
  auto convert = turbo::get_convert_func(turbo::DataType::kFp16);
  return convert ? convert : Fp32ToFp16Fallback;
}

}  // namespace

/*! Cosine Converter Holder
 */
class CosineConverterHolder : public IndexHolder,
                              public OrdinalAccessHolder,
                              public virtual BudgetedInputPolicy {
 public:
  static constexpr size_t NORM_SIZE = sizeof(float);

  class Iterator : public IndexHolder::Iterator {
   public:
    //! Constructor
    Iterator(const CosineConverterHolder *owner,
             IndexHolder::Iterator::Pointer &&iter,
             IndexMeta::DataType original_type, IndexMeta::DataType type)
        : owner_(owner),
          front_iter_(std::move(iter)),
          original_type_(original_type),
          type_(type) {
      dimension_ = owner_->dimension(),
      original_dimension_ = dimension_ - ExtraDimension(type_);
      size_t element_size = owner->element_size();

      if (original_type_ == IndexMeta::DataType::DT_FP16) {
        normalize_buffer_.resize(dimension_ * sizeof(ailego::Float16));
      } else {  // original_type_ == IndexMeta::DataType::DT_FP32
        if (type_ == IndexMeta::DataType::DT_FP16 ||
            type_ == IndexMeta::DataType::DT_INT4 ||
            type_ == IndexMeta::DataType::DT_INT8) {
          buffer_.resize(element_size, 0);
        }

        if (!owner_->raw_fp16_storage_) {
          normalize_buffer_.resize(dimension_ * sizeof(float));
        }

        if (owner_->rotator_) {
          rotate_buffer_.resize(owner_->rotator_->dimension());
        }
      }

      this->convert_record();
    }

    //! Destructor
    ~Iterator() override = default;

    //! Retrieve pointer of data
    const void *data() const override {
      return type_ == original_type_ ? normalize_buffer_.data()
                                     : buffer_.data();
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      return this->status() == 0 && front_iter_->is_valid();
    }

    int status() const override {
      return status_ != 0 ? status_ : front_iter_->status();
    }

    //! Retrieve primary key
    uint64_t key() const override {
      return front_iter_->key();
    }

    //! Next iterator
    void next() override {
      front_iter_->next();
      this->convert_record();
    }

   private:
    //! Encode the data by quantizer
    void convert_record() {
      if (!this->is_valid()) {
        return;
      }
      const void *source = front_iter_->data();
      status_ = front_iter_->status();
      if (source == nullptr || status_ != 0) {
        if (status_ == 0) status_ = IndexError_Runtime;
        return;
      }

      size_t element_size = owner_->element_size();
      size_t original_element_size =
          IndexMeta::ElementSizeof(original_type_, original_dimension_);

      if (original_type_ == IndexMeta::DataType::DT_FP16) {
        ::memcpy(reinterpret_cast<char *>(&normalize_buffer_[0]),
                 reinterpret_cast<const char *>(source), original_element_size);

        ailego::Float16 *buf =
            reinterpret_cast<ailego::Float16 *>(&normalize_buffer_[0]);

        float norm = 0.0f;
        turbo::Normalizer<ailego::Float16>::L2(buf, original_dimension_, &norm);

        ::memcpy(reinterpret_cast<uint16_t *>(&normalize_buffer_[0]) +
                     original_dimension_,
                 &norm, NORM_SIZE);
      } else if (owner_->raw_fp16_storage_) {
        auto *buf = reinterpret_cast<ailego::Float16 *>(buffer_.data());
        owner_->fp16_convert_func_(static_cast<const float *>(source),
                                   original_dimension_, buf);

        float norm = 0.0F;
        turbo::Normalizer<ailego::Float16>::L2(buf, original_dimension_, &norm);
        ::memcpy(buffer_.data() + element_size - NORM_SIZE, &norm, NORM_SIZE);
      } else {  // original_type_ == IndexMeta::DataType::DT_FP32
        ::memcpy(reinterpret_cast<char *>(&normalize_buffer_[0]),
                 reinterpret_cast<const char *>(source), original_element_size);

        float *buf = reinterpret_cast<float *>(&normalize_buffer_[0]);
        const float *vec = buf;

        if (owner_->rotator_) {
          owner_->rotator_->rotate(vec, rotate_buffer_.data());
          vec = rotate_buffer_.data();
        }

        float norm = 0.0f;
        turbo::Normalizer<float>::L2(const_cast<float *>(vec),
                                     original_dimension_, &norm);

        if (type_ == IndexMeta::DataType::DT_FP32) {
          ::memcpy(reinterpret_cast<float *>(&normalize_buffer_[0]), vec,
                   original_dimension_ * sizeof(float));
          ::memcpy(reinterpret_cast<float *>(&normalize_buffer_[0]) +
                       original_dimension_,
                   &norm, NORM_SIZE);
        } else if (type_ == IndexMeta::DataType::DT_FP16) {
          ailego::FloatHelper::ToFP16(
              const_cast<float *>(vec), original_dimension_,
              reinterpret_cast<uint16_t *>(&buffer_[0]));

          ::memcpy(
              reinterpret_cast<uint16_t *>(&buffer_[0]) + original_dimension_,
              &norm, NORM_SIZE);
        } else if (type_ == IndexMeta::DataType::DT_INT4 ||
                   type_ == IndexMeta::DataType::DT_INT8) {
          RecordQuantizer::quantize_record(vec, original_dimension_, type_,
                                           false, &buffer_[0]);

          ::memcpy(reinterpret_cast<uint8_t *>(&buffer_[0]) + element_size -
                       NORM_SIZE,
                   &norm, NORM_SIZE);
        }
      }
    }

    //! Members
    const CosineConverterHolder *owner_{nullptr};
    std::string buffer_{};
    std::string normalize_buffer_{};
    std::vector<float> rotate_buffer_;
    IndexHolder::Iterator::Pointer front_iter_{};
    int status_{0};
    size_t dimension_{0u};
    size_t original_dimension_{0u};
    IndexMeta::DataType original_type_{IndexMeta::DataType::DT_UNDEFINED};
    IndexMeta::DataType type_{IndexMeta::DataType::DT_UNDEFINED};
  };

  //! Constructor
  CosineConverterHolder(IndexHolder::Pointer front,
                        IndexMeta::DataType original_type,
                        IndexMeta::DataType type,
                        std::shared_ptr<Rotator> rotator = nullptr,
                        bool raw_fp16_storage = false,
                        turbo::ConvertFunc fp16_convert_func = nullptr)
      : front_(std::move(front)),
        original_type_(original_type),
        type_(type),
        dimension_(front_->dimension()),
        rotator_(std::move(rotator)),
        raw_fp16_storage_(raw_fp16_storage),
        fp16_convert_func_(fp16_convert_func) {}

  //! Retrieve count of elements in holder (-1 indicates unknown)
  size_t count() const override {
    return front_->count();
  }

  //! Retrieve dimension
  size_t dimension() const override {
    return dimension_ + ExtraDimension(type_);
  }

  //! Retrieve type information
  IndexMeta::DataType data_type() const override {
    return type_;
  }

  //! Retrieve element size in bytes
  size_t element_size() const override {
    return IndexMeta::ElementSizeof(this->data_type(), this->dimension());
  }

  //! Retrieve if it can multi-pass
  bool multipass() const override {
    return front_->multipass();
  }

  bool budget_workspace() const override {
    return ShouldBudgetWorkspace(front_.get());
  }

  //! Create a new iterator
  IndexHolder::Iterator::Pointer create_iterator() override {
    IndexHolder::Iterator::Pointer iter = front_->create_iterator();

    return iter ? IndexHolder::Iterator::Pointer(
                      new CosineConverterHolder::Iterator(this, std::move(iter),
                                                          this->original_type_,
                                                          this->type_))
                : IndexHolder::Iterator::Pointer();
  }

  int create_sequential_iterator(IndexHolder::Iterator::Pointer *out) override {
    if (!out) return IndexError_InvalidArgument;
    IndexHolder::Iterator::Pointer iter;
    const int ret = CreateHolderIterator(front_.get(), &iter);
    if (ret != 0) return ret;
    try {
      *out = IndexHolder::Iterator::Pointer(new CosineConverterHolder::Iterator(
          this, std::move(iter), this->original_type_, this->type_));
      return 0;
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    }
  }

  // Each training lane normalizes one source row into its own scratch.
  class OrdinalReader final : public OrdinalAccessHolder::Reader {
   public:
    OrdinalReader(IndexHolder::Pointer front, Reader::Pointer source)
        : front_(std::move(front)), source_(std::move(source)) {}

    size_t read_workspace_bytes() const override {
      const size_t bytes = front_->element_size() + NORM_SIZE;
      const size_t row =
          bytes < ailego::BudgetedAlignedBuffer::kRetainedThreshold
              ? bytes
              : ailego::MemoryLimitPool::retained_block_size(bytes);
      return source_->read_workspace_bytes() + row;
    }

    int read(size_t ordinal, uint64_t *key, const void **data) override try {
      if (data) *data = nullptr;
      if (!data || !key) return IndexError_InvalidArgument;
      if (ordinal >= front_->count()) return IndexError_OutOfRange;
      const size_t bytes = front_->element_size();
      row_.resize(bytes + NORM_SIZE, 64);
      uint64_t source_key = 0;
      const void *raw = nullptr;
      const int ret = source_->read(ordinal, &source_key, &raw);
      if (ret != 0) return ret;
      if (!raw) return IndexError_Runtime;
      std::memcpy(row_.data(), raw, bytes);
      float norm = 0.0f;
      if (front_->data_type() == IndexMeta::DT_FP32) {
        turbo::Normalizer<float>::L2(static_cast<float *>(row_.data()),
                                     front_->dimension(), &norm);
      } else {
        turbo::Normalizer<ailego::Float16>::L2(
            static_cast<ailego::Float16 *>(row_.data()), front_->dimension(),
            &norm);
      }
      std::memcpy(static_cast<char *>(row_.data()) + bytes, &norm, NORM_SIZE);
      *key = source_key;
      *data = row_.data();
      return 0;
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    }

    void reset() override {
      source_->reset();
      row_ = {};
    }

   private:
    // The underlying reader borrows its holder, including during teardown.
    IndexHolder::Pointer front_;
    Reader::Pointer source_;
    ailego::BudgetedAlignedBuffer row_;
  };

  int create_ordinal_reader(Reader::Pointer *out) override try {
    if (!out) return IndexError_InvalidArgument;
    if (!budget_workspace() || type_ != original_type_ ||
        front_->element_size() != element_size() - NORM_SIZE ||
        (type_ != IndexMeta::DT_FP32 && type_ != IndexMeta::DT_FP16)) {
      return IndexError_NotImplemented;
    }
    auto *source = dynamic_cast<OrdinalAccessHolder *>(front_.get());
    if (!source) return IndexError_NotImplemented;
    Reader::Pointer reader;
    const int ret = source->create_ordinal_reader(&reader);
    if (ret != 0) return ret;
    if (!reader) return IndexError_Runtime;
    *out = std::make_unique<OrdinalReader>(front_, std::move(reader));
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  static size_t ExtraDimension(IndexMeta::DataType type) {
    // The extra quantized params storage size to save for each vector
    if (type == IndexMeta::DataType::DT_INT4)
      return 40;  // 5 * sizeof(float) / sizeof(FT_INT4)
    else if (type == IndexMeta::DataType::DT_INT8)
      return 24;  // (5 * sizeof(float) + sizeof(int)) / sizeof(FT_INT8)
    else if (type == IndexMeta::DataType::DT_FP16)
      return 2;  // 2* sizeof(float) / sizeof(FT_FP16)
    else if (type == IndexMeta::DataType::DT_FP32) {
      return 1;  // sizeof(float) / sizeof(FT_FP32)
    } else {
      return 0;
    }
  }

 private:
  //! Members
  IndexHolder::Pointer front_{};
  IndexMeta::DataType original_type_{};
  IndexMeta::DataType type_{};
  uint32_t dimension_{0};
  std::shared_ptr<Rotator> rotator_{};
  bool raw_fp16_storage_{false};
  turbo::ConvertFunc fp16_convert_func_{nullptr};
};

/*! Converter of Cosine
 */
class CosineConverter : public IndexConverter {
 public:
  static constexpr size_t NORM_SIZE = sizeof(float);

 public:
  //! Constructor
  CosineConverter(IndexMeta::DataType original_type,
                  IndexMeta::DataType dst_type, bool raw_fp16_storage = false)
      : original_type_(original_type),
        dst_type_(dst_type),
        raw_fp16_storage_(raw_fp16_storage) {}

  //! Constructor
  CosineConverter(IndexMeta::DataType dst_type)
      : original_type_(IndexMeta::DataType::DT_FP32), dst_type_(dst_type) {}

  CosineConverter()
      : original_type_(IndexMeta::DataType::DT_UNDEFINED),
        dst_type_(IndexMeta::DataType::DT_UNDEFINED) {}

  //! Destructor
  ~CosineConverter() override = default;

  //! Initialize Converter
  int init(const IndexMeta &index_meta, const ailego::Params &params) override {
    meta_ = index_meta;

    IndexMeta::DataType type = meta_.data_type();

    if (type != original_type_) {
      LOG_ERROR("Orignal Type Not Matched: (%d, %d)", type, original_type_);
      return IndexError_Mismatch;
    }

    if (meta_.unit_size() != IndexMeta::UnitSizeof(type)) {
      LOG_ERROR("Unsupported type %d with unit size %u", type,
                meta_.unit_size());
      return IndexError_Unsupported;
    }

    params.get(COSINE_CONVERTER_ENABLE_ROTATE, &enable_rotate_);

    if (raw_fp16_storage_ && (original_type_ != IndexMeta::DataType::DT_FP32 ||
                              dst_type_ != IndexMeta::DataType::DT_FP16)) {
      LOG_ERROR("Raw FP16 cosine storage requires FP32 input and FP16 output");
      return IndexError_Unsupported;
    }
    if (raw_fp16_storage_) {
      fp16_convert_func_ = ResolveFp16ConvertFunc();
    }

    ailego::Params reformer_params;

    // Rotation only applies to integer quantization (INT8/INT4).
    if (enable_rotate_ && (dst_type_ == IndexMeta::DataType::DT_INT8 ||
                           dst_type_ == IndexMeta::DataType::DT_INT4)) {
      size_t dim = index_meta.dimension();
      int ret = Rotator::create(&rotator_, dim);
      if (ret != 0) {
        LOG_ERROR("CosineConverter: create rotator failed, ret=%d, dim=%zu",
                  ret, dim);
        return ret;
      }
      LOG_DEBUG("CosineConverter: rotation enabled, dim=%zu", dim);
    } else {
      enable_rotate_ = false;
    }

    if (dst_type_ == IndexMeta::DataType::DT_INT8) {
      meta_.set_converter("CosineInt8Converter", 0, params);
      meta_.set_reformer("CosineInt8Reformer", 0, reformer_params);

      ailego::Params metric_params;
      metric_params.set(QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_NAME,
                        index_meta.metric_name());
      metric_params.set(QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_PARAMS,
                        index_meta.metric_params());
      meta_.set_metric("QuantizedInteger", 0, metric_params);
    } else if (dst_type_ == IndexMeta::DataType::DT_INT4) {
      if (index_meta.dimension() % 2) {
        LOG_ERROR("Unsupported dimension %u for INT4 type",
                  index_meta.dimension());
        return IndexError_Unsupported;
      }

      meta_.set_converter("CosineInt4Converter", 0, params);
      meta_.set_reformer("CosineInt4Reformer", 0, reformer_params);

      ailego::Params metric_params;
      metric_params.set(QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_NAME,
                        index_meta.metric_name());
      metric_params.set(QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_PARAMS,
                        index_meta.metric_params());
      meta_.set_metric("QuantizedInteger", 0, metric_params);
    } else if (dst_type_ == IndexMeta::DataType::DT_FP16) {
      if (raw_fp16_storage_) {
        meta_.set_reformer("CosineRawFp16Reformer", 0, reformer_params);
        meta_.set_converter("CosineRawFp16Converter", 0, params);
      } else if (original_type_ == IndexMeta::DataType::DT_FP16) {
        meta_.set_reformer("CosineHalfFloatReformer", 0, reformer_params);
        meta_.set_converter("CosineHalfFloatConverter", 0, params);
      } else {
        meta_.set_reformer("CosineFp16Reformer", 0, reformer_params);
        meta_.set_converter("CosineFp16Converter", 0, params);
      }
    } else {
      dst_type_ = type;

      meta_.set_reformer("CosineFp32Reformer", 0, reformer_params);
      meta_.set_converter("CosineFp32Converter", 0, params);
    }

    meta_.set_meta(dst_type_, meta_.dimension() + ExtraDimension(dst_type_));

    return 0;
  }

  //! Cleanup Converter
  int cleanup() override {
    *stats_.mutable_transformed_count() = 0;
    return 0;
  }

  //! Train the data
  int train(IndexHolder::Pointer /*holder*/) override {
    return 0;
  }

  //! Transform the data
  int transform(IndexHolder::Pointer holder) override {
    if (holder->data_type() != original_type_ ||
        holder->dimension() != meta_.dimension() - ExtraDimension(dst_type_)) {
      return IndexError_Mismatch;
    }

    *stats_.mutable_transformed_count() += holder->count();

    holder_ = std::make_shared<CosineConverterHolder>(
        holder, holder->data_type(), dst_type_, rotator_, raw_fp16_storage_,
        fp16_convert_func_);
    return 0;
  }

  //! Dump index into storage
  int dump(const IndexDumper::Pointer &dumper) override {
    if (rotator_) {
      return rotator_->dump(dumper);
    }
    return 0;
  }

  //! Dump converter state to storage
  int dump_to_storage(const IndexStorage::Pointer &storage) override {
    if (rotator_) {
      return rotator_->dump(storage);
    }
    return 0;
  }

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  //! Retrieve a holder as result
  IndexHolder::Pointer result() const override {
    return holder_;
  }

  //! Retrieve Index Meta
  const IndexMeta &meta() const override {
    return meta_;
  }

  static size_t ExtraDimension(IndexMeta::DataType type) {
    // The extra quantized params storage size to save for each vector
    if (type == IndexMeta::DataType::DT_INT4)
      return 40;  // 5 * sizeof(float) / sizeof(FT_INT4)
    else if (type == IndexMeta::DataType::DT_INT8)
      return 24;  // (5 * sizeof(float) + sizeof(int)) / sizeof(FT_INT8)
    else if (type == IndexMeta::DataType::DT_FP16)
      return 2;  // sizeof(float) / sizeof(FT_FP16)
    else if (type == IndexMeta::DataType::DT_FP32) {
      return 1;  // sizeof(float) / sizeof(FT_FP32)
    } else {
      return 0;
    }
  }

  //! Members
  IndexMeta meta_{};
  Stats stats_{};
  IndexHolder::Pointer holder_{};
  IndexMeta::DataType original_type_{IndexMeta::DataType::DT_UNDEFINED};
  IndexMeta::DataType dst_type_{IndexMeta::DataType::DT_UNDEFINED};
  bool enable_rotate_{false};
  std::shared_ptr<Rotator> rotator_{};
  bool raw_fp16_storage_{false};
  turbo::ConvertFunc fp16_convert_func_{nullptr};
};

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineNormalizeConverter,
                                       CosineConverter,
                                       IndexMeta::DataType::DT_FP32);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineFp32Converter, CosineConverter,
                                       IndexMeta::DataType::DT_FP32);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineFp16Converter, CosineConverter,
                                       IndexMeta::DataType::DT_FP16);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineRawFp16Converter, CosineConverter,
                                       IndexMeta::DataType::DT_FP32,
                                       IndexMeta::DataType::DT_FP16, true);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineInt8Converter, CosineConverter,
                                       IndexMeta::DataType::DT_INT8);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineInt4Converter, CosineConverter,
                                       IndexMeta::DataType::DT_INT4);

INDEX_FACTORY_REGISTER_CONVERTER_ALIAS(CosineHalfFloatConverter,
                                       CosineConverter,
                                       IndexMeta::DataType::DT_FP16,
                                       IndexMeta::DataType::DT_FP16);

}  // namespace core
}  // namespace zvec
