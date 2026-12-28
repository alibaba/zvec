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
#include "ivf_centroid_index.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <ailego/pattern/defer.h>
#include <core/quantizer/quantizer_params.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/turbo/batch_topk.h>
#include "algorithm/flat/flat_utility.h"
#include "metric/metric_params.h"
#include "quantizer/distance_quantizer.h"
#include "utility/utility_params.h"

namespace zvec {
namespace core {

constexpr size_t kTopOneBytes = sizeof(turbo::BatchTopK) +
                                sizeof(IndexDocumentHeap) +
                                sizeof(IndexDocument);

/*! Fake Trainer to supply centroids in bundle
 */
class FakeClusterTrainer : public IndexTrainer {
 public:
  //! Constructor
  FakeClusterTrainer(const IndexMeta &imeta, const IndexBundle::Pointer &bundle)
      : meta_(imeta), bundle_(bundle) {}

  //! Destructor
  ~FakeClusterTrainer() override = default;

 protected:
  //! Initialize Trainer
  int init(const IndexMeta &, const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Trainer
  int cleanup() override {
    return 0;
  }

  //! Train the data
  int train(IndexHolder::Pointer) override {
    return 0;
  }

  //! Train the data
  int train(IndexThreads::Pointer, IndexHolder::Pointer) override {
    return 0;
  }

  //! Load index from file path or dir
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Dump index into file path or dir
  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }

  //! Retrieve Index Meta
  const IndexMeta &meta() const override {
    return meta_;
  }

  //! Retrieve statistics
  const IndexTrainer::Stats &stats() const override {
    return stats_;
  }

  //! Retrieve the output indexes
  IndexBundle::Pointer indexes() const override {
    return bundle_;
  }

 private:
  //! Members
  IndexMeta meta_{};
  Stats stats_{};
  IndexBundle::Pointer bundle_{};
};

/*! Int8QuantizerReformer for InnerProduct Measure
 */
class Int8QuantizerReformer4IP : public IndexReformer {
 public:
  //! Initialize Reformer
  int init(const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Reformer
  int cleanup() override {
    return 0;
  }

  //! Load index from container
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Unload index
  int unload() override {
    return 0;
  }

  //! Transform query
  int transform(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                std::string * /*out*/,
                IndexQueryMeta * /*ometa*/) const override {
#if 0
        size_t dim = qmeta.dimension();
        out->resize(IndexMeta::ElementSizeof(
            IndexMeta::DataType::DT_INT8, dim));
        ometa->set_meta(IndexMeta::DataType::DT_INT8, dim);
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&(*out)[0]);
        float abs_max = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            auto abs = std::abs(ivec[i]);
            if (abs > abs_max) {
                abs_max = abs;
            }
        }
        if (abs_max > 0.0f) {
            float scale = 127 / abs_max;
            for (size_t i = 0; i < dim; ++i) {
                ovec[i] = static_cast<int8_t>(std::round(ivec[i] * scale));
            }
        } else {
            std::fill(ovec, ovec + dim, static_cast<int8_t>(1));
        }
        return 0;
#else
    return IndexError_NotImplemented;
#endif
  }

  //! Transform queries
  int transform(const void *query, const IndexQueryMeta &qmeta, uint32_t count,
                std::string *oquery, IndexQueryMeta *ometa) const override {
    size_t dim = qmeta.dimension();
    oquery->resize(count *
                   IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8, dim));
    ometa->set_meta(IndexMeta::DataType::DT_INT8, dim);
    const float *ivec = reinterpret_cast<const float *>(query);
    int8_t *ovec = reinterpret_cast<int8_t *>(&(*oquery)[0]);
    for (size_t q = 0; q < count; ++q) {
      float abs_max = 0.0f;
      const float *in = &ivec[q * dim];
      int8_t *out = &ovec[q * dim];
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
      } else {
        std::fill(out, out + dim, static_cast<int8_t>(1));
      }
    }
    return 0;
  }

  //! Normalize results
  int normalize(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                IndexDocumentList & /*result*/) const override {
    return 0;
  }
};

/*! Int4QuantizerReformer for InnerProduct Metric
 */
class Int4QuantizerReformer4IP : public IndexReformer {
 public:
  //! Initialize Reformer
  int init(const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Reformer
  int cleanup() override {
    return 0;
  }

  //! Load index from container
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Unload index
  int unload() override {
    return 0;
  }

  //! Transform query
  int transform(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                std::string * /*out*/,
                IndexQueryMeta * /*ometa*/) const override {
    return IndexError_NotImplemented;
  }

  //! Transform queries
  int transform(const void *query, const IndexQueryMeta &qmeta, uint32_t count,
                std::string *oquery, IndexQueryMeta *ometa) const override {
    if (qmeta.dimension() & 0x1) {
      LOG_ERROR("Unsuuport dim=%u for transform", qmeta.dimension());
      return IndexError_Unsupported;
    }

    size_t dim = qmeta.dimension();
    oquery->resize(count *
                   IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4, dim));
    ometa->set_meta(IndexMeta::DataType::DT_INT4, dim);
    const float *ivec = reinterpret_cast<const float *>(query);
    uint8_t *ovec = reinterpret_cast<uint8_t *>(&(*oquery)[0]);
    for (size_t q = 0; q < count; ++q) {
      float abs_max = 0.0f;
      float max = -std::numeric_limits<float>::max();
      const float *in = &ivec[q * dim];
      uint8_t *out = &ovec[q * dim / 2];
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
          out[i / 2] = (static_cast<uint8_t>(v1) << 4) |
                       (static_cast<uint8_t>(v2) & 0xF);
        }
      } else {
        std::fill(out, out + dim / 2, static_cast<uint8_t>(9));
      }
    }
    return 0;
  }

  //! Normalize results
  int normalize(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                IndexDocumentList & /*result*/) const override {
    return 0;
  }
};

int IVFCentroidIndex::init(const IndexMeta &meta,
                           const ailego::Params &params) {
  meta_ = meta;

  params.get(PARAM_IVF_BUILDER_OPTIMIZER_CLASS, &builder_class_);
  params.get(PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, &builder_params_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER, &searcher_class_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, &searcher_params_);

  return 0;
}

IndexSearcher::Context::Pointer IVFCentroidIndex::create_buffered_context()
    const {
  if (auto *flat = dynamic_cast<const FlatSearcherBase *>(searcher_.get())) {
    return flat->create_buffered_centroid_context();
  }
  return create_context();
}

int IVFCentroidIndex::search(const void *query, const IndexQueryMeta &qmeta,
                             size_t count, IndexSearcher::Context::Pointer &ctx,
                             bool budget) try {
  int ret = 0;

  if (reformer_) {
    ailego::BudgetedStringWorkspace workspace;
    const size_t stride =
        std::max<size_t>(qmeta.element_size(), meta_.element_size());
    if (stride && count > SIZE_MAX / stride) return IndexError_Overflow;
    if (budget) workspace.reserve(count * stride);
    auto &buffer = workspace.value;
    IndexQueryMeta ometa;
    ret = reformer_->transform(query, qmeta, count, &buffer, &ometa);
    if (ret == IndexError_Unsupported || ret == IndexError_NotImplemented) {
      // Cosine reformers normalize one query at a time. Preserve the batch
      // query layout when a centroid transform has no batch implementation.
      buffer.clear();
      const auto *input = static_cast<const char *>(query);
      ailego::BudgetedStringWorkspace row;
      if (budget) row.reserve(stride);
      auto &transformed = row.value;
      for (size_t i = 0; i < count; ++i) {
        transformed.clear();
        ret = reformer_->transform(input + i * qmeta.element_size(), qmeta,
                                   &transformed, &ometa);
        if (ret != 0) break;
        buffer.append(transformed);
      }
    }
    if (ret != 0) {
      LOG_ERROR("Failed to transform querys by reformer");
      return ret;
    }
    ret = searcher_->search_impl(buffer.data(), ometa, count, ctx);
  } else {
    ret = searcher_->search_impl(query, qmeta, count, ctx);
  }

  ivf_check_with_msg(ret, "Failed to search in centroid index for %s",
                     IndexError::What(ret));

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFCentroidIndex::search_nearest_centroid(
    const void *query, size_t len, IndexSearcher::Context::Pointer &context,
    uint32_t *centroid) {
  if (len != meta_.element_size()) return IndexError_InvalidArgument;
  if (!context) {
    context = searcher_->create_context();
    if (!context) return IndexError_NoMemory;
  }
  context->set_topk(1);
  IndexQueryMeta qmeta(meta_.data_type(), meta_.dimension());
  int ret = searcher_->search_impl(query, qmeta, context);
  if (ret != 0) return ret;
  const auto &result = context->result();
  if (result.empty()) return IndexError_Runtime;
  *centroid = static_cast<uint32_t>(result.front().key());
  return 0;
}

int IVFCentroidIndex::search_nearest_centroids(const void *queries, size_t len,
                                               uint32_t count,
                                               uint32_t *centroids) try {
  if (!count || len != meta_.element_size()) return IndexError_InvalidArgument;
  if (builder_class_ != kDefaultBuilder || !quantizer_class_.empty() ||
      searcher_class_ != meta_.searcher_name() ||
      meta_.major_order() == IndexMeta::MO_COLUMN) {
    return IndexError_Unsupported;
  }

  // Bound the extra per-query Flat top-1 heaps and optional preprocessing
  // buffer. Release both context and charge before retrying scalar assignment.
  ailego::MemoryReservation workspace;
  if (len > SIZE_MAX - kTopOneBytes || count > SIZE_MAX / (kTopOneBytes + len))
    return IndexError_Overflow;
  IndexSearcher::Context::Pointer context;
  int ret = IndexError_NoMemory;
  // Batching is optional. Never wait for reclamation to admit its scratch.
  workspace.add_for_allocation<false>(count * (kTopOneBytes + len), [&] {
    context = searcher_->create_context();
    if (!context) return;
    context->set_topk(1);
    IndexQueryMeta qmeta(meta_.data_type(), meta_.dimension());
    ret = searcher_->search_impl(queries, qmeta, count, context);
  });
  if (ret != 0) return ret;
  for (uint32_t i = 0; i < count; ++i) {
    const auto &result = context->result(i);
    if (result.empty()) return IndexError_Runtime;
    if (result.front().key() >= centroids_count_)
      return IndexError_InvalidFormat;
    centroids[i] = static_cast<uint32_t>(result.front().key());
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

uint32_t IVFCentroidIndex::transform_and_search_nearest_centroid(
    const void *record, const IndexQueryMeta &rmeta,
    IndexSearcher::Context::Pointer &ctx) const {
  int ret = 0;
  if (reformer_) {
    std::string buffer;
    IndexQueryMeta ometa;
    ret = reformer_->convert(record, rmeta, &buffer, &ometa);
    if (ret != 0) {
      LOG_ERROR("Failed to transform querys by reformer");
      return kInvalidID;
    }
    ret = searcher_->search_impl(buffer.data(), ometa, ctx);
  } else {
    ret = searcher_->search_impl(record, rmeta, ctx);
  }
  if (ret != 0 || ctx->result().empty()) {
    LOG_ERROR("Failed to search in centroid index for %s",
              IndexError::What(ret));
    return kInvalidID;
  }

  return static_cast<uint32_t>(ctx->result()[0].key());
}

int IVFCentroidIndex::quantize_holder(IndexHolder::Pointer &holder) {
  auto input = holder;
  if (meta_.reformer_name() == kMipsReformerName &&
      meta_.metric_name() == kL2MetricName &&
      (quantizer_class_ == kInt8QuantizerName ||
       quantizer_class_ == kInt4QuantizerName)) {
    //! Reverse for Mips if do convert by integer quantizer
    auto reverse = IndexFactory::CreateConverter(kMipsRevConverterName);
    if (!reverse) {
      LOG_ERROR("Failed to create converter %s", kMipsRevConverterName);
      return IndexError_NoExist;
    }
    ailego::Params params;
    auto p = meta_.reformer_params();
    params.set(MIPS_REVERSE_CONVERTER_M_VALUE,
               p.get_as_uint32(MIPS_REFORMER_M_VALUE));
    params.set(MIPS_REVERSE_CONVERTER_U_VALUE,
               p.get_as_float(MIPS_REFORMER_U_VALUE));
    params.set(MIPS_REVERSE_CONVERTER_L2_NORM,
               p.get_as_uint32(MIPS_REFORMER_L2_NORM));
    params.set(MIPS_REVERSE_CONVERTER_FORCED_SINGLE_FLOAT,
               p.get_as_float(MIPS_REFORMER_FORCED_HALF_FLOAT));
    int ret = reverse->init(meta_, params);
    if (ret != 0) {
      LOG_ERROR("Fail to init converter %s", kMipsRevConverterName);
      return ret;
    }
    ret = IndexConverter::TrainAndTransform(reverse, holder);
    if (ret != 0) {
      LOG_ERROR("Fail to transform converter %s", kMipsRevConverterName);
      return ret;
    }
    input = reverse->result();
    meta_ = reverse->meta();
    meta_.set_metric(kIPMetricName, 0, ailego::Params());
    meta_.set_reformer("", 0, ailego::Params());
  }

  auto converter = IndexFactory::CreateConverter(quantizer_class_);
  if (!converter) {
    LOG_ERROR("Failed to create converter %s", quantizer_class_.c_str());
    return IndexError_NoExist;
  }
  int ret = converter->init(meta_, quantizer_params_);
  if (ret != 0) {
    LOG_ERROR("Fail to init converter %s", quantizer_class_.c_str());
    return ret;
  }

  ret = IndexConverter::TrainAndTransform(converter, input);
  if (ret != 0) {
    LOG_ERROR("Fail to tranform converter %s", quantizer_class_.c_str());
    return ret;
  }

  meta_ = converter->meta();
  holder = converter->result();
  return holder ? 0 : IndexError_Runtime;
}

namespace {

// Budgeted in-memory dumper for centroid indexes. Reserves backing capacity
// before every allocation or growth (accounting for overlap with the old
// buffer) and transfers the retained capacity reservation to the index.
class BudgetedMemoryDumper : public IndexDumper {
 public:
  explicit BudgetedMemoryDumper(size_t limit) : limit_(limit) {}
  ~BudgetedMemoryDumper() override = default;

  int init(const ailego::Params &) override {
    return 0;
  }

  int cleanup() override {
    stab_.clear();
    packer_.reset();
    buffer_.clear();
    buffer_.shrink_to_fit();
    memory_ = {};
    path_.clear();
    error_ = 0;
    return 0;
  }

  int reserve(size_t bytes) {
    if (error_ != 0) return error_;
    try {
      ailego::ReserveVectorCapacity(buffer_, memory_, bytes);
    } catch (const std::bad_alloc &) {
      error_ = IndexError_NoMemory;
      return IndexError_NoMemory;
    }
    return 0;
  }

  int create(const std::string &path) override {
    stab_.clear();
    packer_.reset();
    buffer_.clear();
    path_ = path;
    error_ = 0;
    auto write_data = [this](const void *buf, size_t size) {
      return this->append_bytes(buf, size);
    };
    if (!packer_.setup(write_data)) {
      return error_ ? error_ : IndexError_WriteData;
    }
    return 0;
  }

  int close() override {
    auto write_data = [this](const void *buf, size_t size) {
      return this->append_bytes(buf, size);
    };
    if (!packer_.finish(write_data, stab_)) {
      return error_ ? error_ : IndexError_PackIndex;
    }
    auto rope = IndexMemory::Instance()->create(path_);
    if (!rope) {
      return IndexError_CreateFile;
    }
    rope->append(std::move(buffer_));
    stab_.clear();
    packer_.reset();
    return 0;
  }

  int append(const std::string &id, size_t data_size, size_t padding_size,
             uint32_t crc) override {
    try {
      stab_.emplace_back(id, data_size, padding_size, crc);
      return 0;
    } catch (const std::bad_alloc &) {
      error_ = IndexError_NoMemory;
      return IndexError_NoMemory;
    }
  }

  size_t write(const void *data, size_t len) override {
    return packer_.pack(
        [this](const void *buf, size_t size) {
          return this->append_bytes(buf, size);
        },
        data, len);
  }

  uint32_t magic() const override {
    return packer_.magic();
  }

  int error() const {
    return error_;
  }

  ailego::MemoryReservation release_memory() noexcept {
    return std::move(memory_);
  }

 private:
  size_t append_bytes(const void *buf, size_t len) {
    if (error_ != 0) return 0;
    if (len == 0) return 0;
    if (len > std::numeric_limits<size_t>::max() - buffer_.size()) {
      error_ = IndexError_Overflow;
      return 0;
    }
    const size_t needed = buffer_.size() + len;
    if (needed > limit_) {
      error_ = IndexError_NoMemory;
      return 0;
    }
    if (needed > buffer_.capacity()) {
      size_t next = buffer_.capacity();
      next = next <= std::numeric_limits<size_t>::max() / 2
                 ? next * 2
                 : std::numeric_limits<size_t>::max();
      next = std::min(limit_, std::max(next, needed));
      try {
        ailego::ReserveVectorCapacity(buffer_, memory_, next);
      } catch (const std::bad_alloc &) {
        error_ = IndexError_NoMemory;
        return 0;
      }
    }
    const auto *src = static_cast<const uint8_t *>(buf);
    buffer_.insert(buffer_.end(), src, src + len);
    return len;
  }

  const size_t limit_;
  // Declare memory_ before buffer_ so memory_ is released only after buffer_
  // is destroyed if close() never transfers ownership to IndexMemory.
  ailego::MemoryReservation memory_{};
  std::vector<uint8_t> buffer_{};
  std::vector<IndexPacker::SegmentMeta> stab_{};
  IndexPacker packer_{};
  std::string path_{};
  int error_{0};
};

}  // namespace

int IVFCentroidIndex::build_index(
    const IndexCluster::CentroidList &centroid_list, bool budgeted,
    const std::string &prefix) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder(builder_class_);
  if (!builder) {
    LOG_ERROR("Failed to create builder %s", builder_class_.c_str());
    return IndexError_NoExist;
  }

  IndexHolder::Pointer holder =
      std::make_shared<CentroidsIndexHolder>(meta_, centroid_list, budgeted);
  if (!holder) {
    return IndexError_NoMemory;
  }
  if (holder->count() == 0) {
    LOG_ERROR("No centroids to build");
    return IndexError_InvalidArgument;
  }
  centroids_count_ = holder->count();

  //! Set default params if not given
  auto count = std::to_string(
      static_cast<size_t>(std::ceil(std::sqrt(centroids_count_ / 10.0))));
  // if (IsHcBuilder(builder_class_) &&
  //     !builder_params_.has(hc::PARAM_HC_BUILDER_CENTROID_COUNT)) {
  //   builder_params_.set(hc::PARAM_HC_BUILDER_CENTROID_COUNT, count);
  // } else if (builder_class_ == "GcBuilder" &&
  //            !builder_params_.has(hc::PARAM_GC_BUILDER_CENTROID_COUNT)) {
  //   builder_params_.set(hc::PARAM_GC_BUILDER_CENTROID_COUNT, count);
  // }
  if (!quantizer_class_.empty()) {
    if (int ret = quantize_holder(holder)) return ret;
  }

  const auto name = builder_class_.c_str();
  int ret = builder->init(meta_, builder_params_);
  ivf_check_with_msg(ret, "%s init failed, ret=%d", name, ret);

  // if (IsHcBuilder(builder_class_) && quantizer_class_.empty()) {
  //   auto trainer = this->prepare_trainer(centroid_list);
  //   ret = trainer ? builder->train(trainer) : builder->train(holder);
  // } else {
  //   ret = builder->train(holder);
  // }

  ret = builder->train(holder);
  ivf_check_with_msg(ret, "%s train failed, ret=%d", name, ret);

  ret = builder->build(holder);
  ivf_check_with_msg(ret, "%s build failed, ret=%d", name, ret);

  const bool can_page =
      budgeted && !prefix.empty() && ailego::StagedPath::supported();
  auto dump = [&](const IndexDumper::Pointer &dumper) -> int {
    if (!dumper) return IndexError_NoExist;
    int status = dumper->create(path_);
    if (status == 0) status = builder->dump(dumper);
    return status == 0 ? dumper->close() : status;
  };

  if (!budgeted) {
    path_ = IVFUtility::GenerateRandomPath(kTempralPathPrefix);
    return dump(IndexFactory::CreateDumper("MemoryDumper"));
  }

  if (!can_page ||
      (builder_class_ == kDefaultBuilder && quantizer_class_.empty())) {
    // Pre-size for Flat centroid layout plus metadata/version framing so the
    // common dump uses a single exact allocation. Any larger output still
    // admits growth and overlap before reallocating.
    const size_t rows = holder->count();
    const size_t width = holder->element_size();
    constexpr size_t kPerRowMeta = sizeof(uint64_t) + sizeof(uint32_t);
    if (width > std::numeric_limits<size_t>::max() - kPerRowMeta) {
      return IndexError_Overflow;
    }
    const size_t per_row = width + kPerRowMeta;
    if (rows > std::numeric_limits<size_t>::max() / per_row) {
      return IndexError_Overflow;
    }
    const size_t payload = rows * per_row;
    std::string meta_bytes;
    meta_.serialize(&meta_bytes);
    const size_t framing =
        ((std::strlen(IndexVersion::Details()) + 31u) & ~31u) +
        ((meta_bytes.size() + 31u) & ~31u) + 1024u;
    const size_t estimate =
        payload <= std::numeric_limits<size_t>::max() - framing
            ? payload + framing
            : payload;
    // Label assignment repeatedly scans the entire Flat index. Keep small
    // packages contiguous, leaving headroom for the remaining build stages.
    size_t limit = std::numeric_limits<size_t>::max();
    if (can_page) {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      limit = std::min<size_t>(
          {4UL << 20, pool.capacity() / 64, pool.prefetch_available() / 2});
    }
    if (estimate <= limit) {
      auto memory = std::make_shared<BudgetedMemoryDumper>(limit);
      ret = memory->reserve(estimate);
      if (ret == 0) {
        path_ = IVFUtility::GenerateRandomPath(kTempralPathPrefix);
        ret = dump(memory);
        if (memory->error() != 0) ret = memory->error();
      }
      if (ret == 0) {
        index_memory_ = memory->release_memory();
        return 0;
      }
      // Only retry capacity failures of an unpublished Flat package.
      if (!can_page || ret != IndexError_NoMemory) return ret;
    }
  }

  dump_path_ = std::make_unique<ailego::StagedPath>();
  if (!dump_path_->prepare(prefix)) return IndexError_OpenFile;
  path_ = dump_path_->path();
  return dump(IndexFactory::CreateDumper("FileDumper"));
}

int IVFCentroidIndex::build(const IndexCluster::CentroidList &centroid_list,
                            bool budgeted, const std::string &prefix) try {
  auto discard = [&] {
    searcher_.reset();
    reformer_.reset();
    data_ = nullptr;
    size_ = 0;
    if (dump_path_) {
      dump_file_.close();
      dump_path_.reset();
    } else if (!path_.empty()) {
      if (auto *instance = IndexMemory::Instance();
          instance && instance->has(path_))
        instance->remove(path_);
    }
    path_.clear();
    index_memory_ = {};
  };
  discard();
  const IndexMeta saved_meta = meta_;
  const size_t saved_centroids_count = centroids_count_;
  const bool saved_index_building = index_building_;
  bool published = false;
  AILEGO_DEFER([&] {
    if (!published) {
      meta_ = saved_meta;
      centroids_count_ = saved_centroids_count;
      index_building_ = saved_index_building;
      discard();
    }
  });

  index_building_ = true;
  int ret = this->build_index(centroid_list, budgeted, prefix);
  ivf_check_error_code(ret);

  const bool paged = !!dump_path_;
  if (paged) {
    if (!dump_file_.open(path_, true, false)) return IndexError_OpenFile;
    size_ = dump_file_.size();
  } else {
    auto rope = IndexMemory::Instance()->open(path_);
    if (!rope || rope->count() != 1) return IndexError_ReadData;
    (*rope)[0].read(0, &data_, 0);
    size_ = (*rope)[0].size();
  }

  auto container = IndexFactory::CreateStorage(paged ? "BufferReadStorage"
                                                     : "MemoryReadStorage");
  if (!container) return IndexError_NoExist;
  ailego::Params storage_params;
  if (paged)
    storage_params.set(BUFFER_READ_STORAGE_WARMUP_MODE,
                       BUFFER_READ_STORAGE_WARMUP_NONE);
  ret = container->init(storage_params);
  if (ret != 0) return ret;
  ret = container->open(path_, false);
  if (ret != 0) return ret;

  ailego::Params searcher_params;
  if (!searcher_class_.empty()) {
    searcher_params.set(PARAM_IVF_SEARCHER_OPTIMIZER, searcher_class_);
  }
  if (!searcher_params_.empty()) {
    searcher_params.set(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, searcher_params_);
  }
  ret = this->load(container, searcher_params);
  ivf_check_with_msg(ret, "IVFCentroidIndex load failed with %s",
                     IndexError::What(ret));

  published = true;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFCentroidIndex::read_dump(size_t offset, void *out, size_t bytes) {
  if (offset > size_ || bytes > size_ - offset) return IndexError_OutOfRange;
  if (!dump_path_) return IndexError_NoReady;
  return dump_file_.read(offset, out, bytes) == bytes ? 0 : IndexError_ReadData;
}

uint32_t IVFCentroidIndex::label_scan_bytes() const {
  if (!dump_path_ || searcher_class_ != meta_.searcher_name()) return 0;
  // Flat rounds reads up to full kernel batches. Choose a multiple here so
  // concurrent scans can budget the actual read size, even for wide rows.
  const uint64_t batch =
      uint64_t{meta_.element_size()} *
      meta_.searcher_params().get_as_uint32(PARAM_FLAT_BATCH_SIZE);
  if (!batch || batch > UINT32_MAX) return 0;
  constexpr uint32_t kTargetBytes = 256u << 10;
  return static_cast<uint32_t>(std::max(batch, kTargetBytes / batch * batch));
}

size_t IVFCentroidIndex::label_task_bytes(size_t count) const {
  const size_t scan = label_scan_bytes();
  if (!scan) return 0;
  // A cold, unaligned read can hold both the Flat window and an aligned
  // page range while the batch's top-1 workspace is live.
  const size_t page = ailego::kVectorPageSize;
  if (scan > SIZE_MAX - page) return SIZE_MAX;
  const auto window = ailego::MemoryLimitPool::workspace_buffer_charge(scan);
  const auto scratch =
      ailego::MemoryLimitPool::workspace_buffer_charge(scan + page);
  const size_t row = meta_.element_size() + kTopOneBytes;
  if (window > SIZE_MAX - scratch ||
      count > (SIZE_MAX - window - scratch) / row)
    return SIZE_MAX;
  return window + scratch + count * row;
}

int IVFCentroidIndex::load(const IndexStorage::Pointer &container,
                           const ailego::Params params) {
  if (!container) {
    LOG_ERROR("Invalid container");
    return IndexError_InvalidArgument;
  }

  int ret = IndexHelper::DeserializeFromStorage(container.get(), &meta_);
  if (ret != 0) {
    LOG_ERROR("Failed to deserialize meta from container");
    return ret;
  }

  auto reformer_name = meta_.reformer_name();
  if (!reformer_name.empty()) {
    LOG_DEBUG("Load CentroidIndex with reformer %s, metric %s",
              reformer_name.c_str(), meta_.metric_name().c_str());
    if ((reformer_name == kInt8ReformerName ||
         reformer_name == kInt4ReformerName) &&
        meta_.metric_name() == kIPMetricName) {
      if (reformer_name == kInt8ReformerName) {
        reformer_ = std::make_shared<Int8QuantizerReformer4IP>();
      } else {
        reformer_ = std::make_shared<Int4QuantizerReformer4IP>();
      }
      if (!reformer_) {
        return IndexError_NoMemory;
      }
    } else {
      reformer_ = IndexFactory::CreateReformer(reformer_name);
      if (!reformer_) {
        LOG_ERROR("Failed to create reformer %s", reformer_name.c_str());
        return IndexError_NoExist;
      }
    }
    ret = reformer_->init(meta_.reformer_params());
    ivf_check_with_msg(ret, "Failed to initialize reformer %s",
                       reformer_name.c_str());
  }

  searcher_class_ = meta_.searcher_name();
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER, &searcher_class_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, &searcher_params_);
  searcher_ = IndexFactory::CreateSearcher(searcher_class_);
  if (!searcher_) {
    LOG_ERROR("Failed to create searcher %s", searcher_class_.c_str());
    return IndexError_Runtime;
  }

  auto searcher_params = meta_.searcher_params();
  searcher_params.merge(searcher_params_);
  // Centroid search only ranks nearest rows and does not use primary-key
  // lookup or group_by.
  searcher_params.set(PARAM_FLAT_INTERNAL_NO_ID_MAP, true);
  if (const auto scan = label_scan_bytes()) {
    uint32_t bytes = scan;
    searcher_params.get(PARAM_FLAT_READ_BLOCK_SIZE, &bytes);
    searcher_params.set(PARAM_FLAT_READ_BLOCK_SIZE, std::min(bytes, scan));
  }
  // Legacy centroid builders can preserve the input quantizer descriptor
  // without quantizing the stored records. Keep their metric path: injecting
  // a distance quantizer would make Flat require Turbo query metadata.
  auto distance_quantizer =
      meta_.quantizer_name().empty() ? CreateDistanceQuantizer(meta_) : nullptr;
  if (distance_quantizer) {
    ret = searcher_->init(searcher_params, distance_quantizer);
    if (ret == IndexError_NotImplemented)
      ret = searcher_->init(searcher_params);
  } else {
    ret = searcher_->init(searcher_params);
  }
  ivf_check_with_msg(ret, "Failed to initialize searcher %s",
                     searcher_class_.c_str());

  IndexMetric::Pointer metric;
  if (index_building_) {
    // Build assignment uses the index metric rather than its query metric.
    metric = IndexFactory::CreateMetric(meta_.metric_name());
    ivf_assert_with_msg(metric, IndexError_NoExist,
                        "Failed to create metric %s",
                        meta_.metric_name().c_str());
    ret = metric->init(meta_, meta_.metric_params());
    ivf_check_with_msg(ret, "Failed to initialize metric");
  }
  ret = searcher_->load(container, metric);
  ivf_check_with_msg(ret, "Failed to load searcher %s",
                     searcher_class_.c_str());

  return 0;
}

IndexTrainer::Pointer IVFCentroidIndex::prepare_trainer(
    const IndexCluster::CentroidList &centroid_list) {
  IndexCluster::CentroidList level1_centroids;
  bool two_level = false;
  for (auto &it : centroid_list) {
    auto centroid = it;
    if (!centroid.subitems().empty()) {
      two_level = true;
    }
    centroid.mutable_subitems()->clear();
    centroid.mutable_similars()->clear();
    level1_centroids.emplace_back(centroid);
  }
  if (!two_level) {
    return IndexTrainer::Pointer();
  }

  IndexBundle::Pointer bundle;
  IndexCluster::Serialize(meta_, level1_centroids, &bundle);
  return std::make_shared<FakeClusterTrainer>(meta_, bundle);
}

}  // namespace core
}  // namespace zvec
