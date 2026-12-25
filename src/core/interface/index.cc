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

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <thread>
#include <ailego/pattern/defer.h>
#include <magic_enum/magic_enum.hpp>
#include <turbo/quantizer/quantizer.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/interface/index.h>
#include "algorithm/hnsw/hnsw_entity.h"
#include "algorithm/hnsw/hnsw_params.h"
#include "indexes/buffered_input.h"
#include "indexes/holder_builder.h"
#include "indexes/staged_index_publish.h"
#include "mixed_reducer/merged_provider_index_holder.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "mixed_reducer/mixed_streamer_reducer.h"
#include "utility/document_slot_mapping.h"
#include "utility/utility_params.h"

namespace zvec::core_interface {

namespace {

constexpr char kEmptyBuilderMeta[] = "EmptyBuilderMeta.v1";

// A builder with no vectors has no graph, centroids or quantizer to load.
// Merge still needs an ordinary streamer source with one position per row.
class EmptyBuilder final : public core::IndexStreamer,
                           public core::IndexProvider,
                           public std::enable_shared_from_this<EmptyBuilder> {
 public:
  EmptyBuilder(core::IndexMeta meta, uint32_t slots) : meta_(std::move(meta)) {
    set_name("EmptyBuilder");
    set_slot_count(slots);
  }
  Provider::Pointer create_provider() const override {
    return std::const_pointer_cast<EmptyBuilder>(shared_from_this());
  }
  size_t count() const override {
    return 0;
  }
  size_t dimension() const override {
    return meta_.dimension();
  }
  size_t element_size() const override {
    return meta_.element_size();
  }
  core::IndexMeta::DataType data_type() const override {
    return meta_.data_type();
  }
  const core::IndexMeta &meta() const override {
    return meta_;
  }
  const std::string &owner_class() const override {
    return name();
  }
  const void *get_vector(uint64_t) const override {
    return nullptr;
  }
  int get_vector(uint64_t, core::IndexStorage::MemoryBlock &) const override {
    return core::IndexError_NoExist;
  }
  core::IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<Slots>(0);
  }
  core::IndexHolder::Iterator::Pointer create_slot_iterator() override {
    return std::make_unique<Slots>(slot_count());
  }
  const Stats &stats() const override {
    return stats_;
  }
  int open(core::IndexStorage::Pointer) override {
    return core::IndexError_Unsupported;
  }
  int close() override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int flush(uint64_t) override {
    return 0;
  }

 private:
  class Slots final : public core::IndexHolder::Iterator {
   public:
    explicit Slots(size_t count) : remaining_(count) {}
    const void *data() const override {
      return nullptr;
    }
    bool is_valid() const override {
      return remaining_ != 0;
    }
    uint64_t key() const override {
      return UINT64_MAX;
    }
    void next() override {
      if (remaining_) --remaining_;
    }

   private:
    size_t remaining_;
  };
  core::IndexMeta meta_;
  Stats stats_;
};

bool has_group_by_search(const BaseIndexQueryParam::Pointer &search_param) {
  return search_param->group_by_param && search_param->group_by_param->group_by;
}

int CreateReformerFromConverterMeta(
    const core::IndexConverter::Pointer &converter,
    core::IndexMeta *proxima_index_meta,
    core::IndexQueryMeta *streamer_vector_meta,
    core::IndexReformer::Pointer *reformer) {
  const auto &meta = converter->meta();
  if (meta.reformer_name().empty()) {
    LOG_ERROR("Trained converter did not provide a reformer");
    return core::IndexError_Runtime;
  }
  *proxima_index_meta = meta;
  streamer_vector_meta->set_meta(meta.data_type(), meta.dimension());
  streamer_vector_meta->set_meta_type(meta.meta_type());
  *reformer = core::IndexFactory::CreateReformer(meta.reformer_name());
  if (!*reformer || (*reformer)->init(meta.reformer_params()) != 0) {
    LOG_ERROR("Failed to create reformer '%s' from converter meta",
              meta.reformer_name().c_str());
    return core::IndexError_Runtime;
  }
  return core::IndexError_Success;
}

}  // namespace

// eliminate the pre-alloc of the context pool
thread_local static std::array<core::IndexContext::Pointer,
                               (magic_enum::enum_count<IndexType>() - 1) * 2>
    context_list;


bool Index::init_context() {
  context_index_ = (magic_enum::enum_integer(param_.index_type) - 1) * 2 +
                   static_cast<size_t>(is_sparse_);
  if (context_list[context_index_] == nullptr) {
    if ((context_list[context_index_] = streamer_->create_context()) ==
        nullptr) {
      LOG_ERROR("Failed to create context");
      return false;
    }
  }
  return true;
}

core::IndexContext::Pointer &Index::acquire_context() {
  init_context();
  return context_list[context_index_];
}

// An idle context belongs to its index and thread. Active contexts
// are owned by individual calls, including calls made from a query callback.
struct Index::QueryContextRegistry {
  std::mutex mutex;
  std::map<std::thread::id, core::IndexContext::Pointer> idle;
};

void Index::reset_query_contexts(bool enabled) {
  query_contexts_ =
      enabled ? std::make_shared<QueryContextRegistry>() : nullptr;
}

struct Index::ThreadQueryContexts {
  std::weak_ptr<QueryContextRegistry> latest;

  void release(const std::shared_ptr<QueryContextRegistry> &registry) {
    std::lock_guard<std::mutex> lock(registry->mutex);
    registry->idle.erase(std::this_thread::get_id());
  }

  ~ThreadQueryContexts() {
    if (auto owner = latest.lock()) release(owner);
  }
};

Index::ThreadQueryContexts &Index::thread_query_contexts() {
  thread_local ThreadQueryContexts cache;
  return cache;
}

Index::QueryContext::QueryContext(Index &index) : index_(index) {
  const auto &registry = index_.query_contexts_;
  if (!registry) {
    context_ = &index_.acquire_context();
    status_ = *context_ ? 0 : core::IndexError_Runtime;
    return;
  }
  auto &cache = Index::thread_query_contexts();
  if (auto previous = cache.latest.lock(); previous && previous != registry) {
    cache.release(previous);
  }
  cache.latest = registry;
  {
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto slot = registry->idle.find(std::this_thread::get_id());
    if (slot != registry->idle.end()) owned_ = std::move(slot->second);
  }
  try {
    status_ = owned_ ? 0 : index_.streamer_->create_context_with_status(owned_);
  } catch (const std::bad_alloc &) {
    status_ = core::IndexError_NoMemory;
  }
}

Index::QueryContext::~QueryContext() {
  const auto &registry = index_.query_contexts_;
  if (!reusable_ || !owned_ || !registry ||
      Index::thread_query_contexts().latest.lock() != registry)
    return;
  try {
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto &slot = registry->idle[std::this_thread::get_id()];
    if (!slot) slot = std::move(owned_);
  } catch (const std::bad_alloc &) {
    // Reuse is optional. The result has already succeeded.
  }
}

// A source without a decoder can still contribute NULL slots. Propagate
// key read errors so an unreadable index never looks empty.
int Index::read_empty_slot_count(const core::IndexProvider::Pointer &provider,
                                 uint32_t *slots, int nonempty_error) {
  if (!provider) return core::IndexError_ReadData;
  auto iter = provider->create_iterator();
  if (!iter) return core::IndexError_ReadData;
  const bool has_value = iter->is_valid();
  if (iter->status() != 0) return iter->status();
  if (has_value) return nonempty_error;
  const auto span = provider->slot_count();
  if (span > UINT32_MAX) return core::IndexError_Overflow;
  *slots = static_cast<uint32_t>(span);
  return 0;
}

int Index::open_empty_builder(const core::IndexStorage::Pointer &storage) {
  if (!storage->has(kEmptyBuilderMeta)) return core::IndexError_NoExist;
  IndexMeta meta;
  int ret = core::IndexHelper::DeserializeFromStorage(storage.get(),
                                                      kEmptyBuilderMeta, &meta);
  if (ret != 0)
    return ret == core::IndexError_NoExist ? core::IndexError_ReadData : ret;
  uint32_t slots = 0;
  int index_type = 0;
  if (!meta.attributes().get("slots", &slots) || slots == 0 ||
      !meta.attributes().get("index_type", &index_type))
    return core::IndexError_InvalidFormat;
  if (index_type != static_cast<int>(param_.index_type) ||
      meta.data_type() != input_vector_meta_.data_type() ||
      meta.dimension() != input_vector_meta_.dimension() ||
      meta.metric_name() != get_metric_name(param_.metric_type, false))
    return core::IndexError_Mismatch;
  empty_builder_ = std::make_shared<EmptyBuilder>(std::move(meta), slots);
  return 0;
}

int Index::persist_empty_builder(uint32_t slots) {
  IndexMeta meta(input_vector_meta_.data_type(),
                 input_vector_meta_.dimension());
  meta.set_metric(get_metric_name(param_.metric_type, false), 0,
                  ailego::Params{});
  meta.mutable_attributes()->set("index_type",
                                 static_cast<int>(param_.index_type));
  meta.mutable_attributes()->set("slots", slots);
  if (pending_quantizer_training_) {
    // The mutable graph file stays open until a later merge supplies training
    // vectors. Store the input schema and the model settings alongside it.
    size_t limit = core::HnswEntity::kDefaultDocsHardLimit;
    proxima_index_params_.get(core::PARAM_HNSW_STREAMER_DOCS_HARD_LIMIT,
                              &limit);
    if (slots > limit) return core::IndexError_IndexFull;
    meta.set_quantizer(proxima_index_meta_.quantizer_name(), 0,
                       proxima_index_meta_.quantizer_params());
    int ret = core::IndexHelper::SerializeToStorage(meta, storage_.get(),
                                                    kEmptyBuilderMeta);
    if (ret != 0) return ret;
    core::IndexStreamer::Pointer marker =
        std::make_shared<EmptyBuilder>(std::move(meta), slots);
    std::atomic_store(&empty_builder_, std::move(marker));
    return 0;
  }
  int ret = PublishDumpedIndex(file_path_,
                               [&](const core::IndexDumper::Pointer &dumper) {
                                 return core::IndexHelper::SerializeToDumper(
                                     meta, dumper.get(), kEmptyBuilderMeta);
                               });
  if (ret != 0) return ret;
  ret = storage_->open(file_path_, false);
  if (ret != 0) return ret;
  ret = open_empty_builder(storage_);
  if (ret != 0) {
    storage_->close();
    return ret;
  }
  holder_.reset();
  builder_.reset();
  buffered_input_.reset();
  release_build_input();
  is_trained_ = true;
  return 0;
}

int Index::train() {
  if (current_empty_builder()) return 0;
  if (pending_quantizer_training_) return core::IndexError_NoReady;
  is_trained_ = true;
  return 0;
}

BaseIndexParam::Pointer Index::get_param() const {
  return std::make_shared<BaseIndexParam>(param_);
}

bool Index::is_trained() const {
  return pending_quantizer_training_ ? current_empty_builder() != nullptr
                                     : is_trained_;
}

uint32_t Index::get_doc_count() const {
  return get_slot_count();
}

uint32_t Index::get_slot_count() const {
  if (!is_open_) return 0;
  if (auto empty = current_empty_builder())
    return empty->create_provider()->slot_count();
  if (!is_trained_) {
    if (dumped_counts_) return dumped_counts_->slots;
    if (buffered_input_) return buffered_input_->slot_count();
  }
  if (pending_quantizer_training_) return 0;
  if (!streamer_) return 0;
  uint32_t slots = 0;
  if (is_sparse_) {
    auto provider = streamer_->create_sparse_provider();
    if (provider) slots = provider->slot_count();
  } else {
    auto provider = streamer_->create_provider();
    if (provider) slots = provider->slot_count();
  }
  return builder_ ? std::max<uint32_t>(slots, builder_->slot_count()) : slots;
}

uint32_t Index::get_vector_count() const {
  if (!is_open_ || pending_quantizer_training_ || empty_builder_) return 0;
  if (!is_trained_) {
    if (dumped_counts_) return dumped_counts_->vectors;
    if (buffered_input_) return buffered_input_->count();
  }
  return streamer_ ? streamer_->vector_count() : 0;
}

uint32_t BatchIndex::get_slot_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!is_open_) return 0;
  if (is_trained_ || dumped_counts_ || buffered_input_)
    return Index::get_slot_count();
  return doc_cache_.size();
}

uint32_t BatchIndex::get_vector_count() const {
  if (!is_open_) return 0;
  if (is_trained_ || dumped_counts_ || buffered_input_)
    return Index::get_vector_count();
  return doc_cache_count_.load(std::memory_order_acquire);
}

void BatchIndex::reset_doc_cache(bool budget) {
  DocCache(DocCache::allocator_type{budget}).swap(doc_cache_);
  doc_cache_count_.store(0, std::memory_order_release);
}

int BatchIndex::add(const VectorData &vector, uint32_t doc_id) try {
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (is_trained_ || build_stage_ != BuildStage::kCollecting) {
    LOG_ERROR("Cannot add to a trained index or a pending build");
    return core::IndexError_Runtime;
  }
  const auto *dense = std::get_if<DenseVector>(&vector.vector);
  if (!std::holds_alternative<NullVector>(vector.vector) &&
      (!dense || !dense->data))
    return core::IndexError_InvalidArgument;
  const void *data = dense ? dense->data : nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  if (buffered_input_) return buffered_input_->add(doc_id, data);
  return AddToDocCache(doc_cache_, doc_cache_count_, doc_id, data,
                       input_vector_meta_.element_size());
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int BatchIndex::fetch_build_input(uint32_t doc_id, VectorDataBuffer *out) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (build_stage_ == BuildStage::kDumped) return core::IndexError_NoReady;
  DenseVectorBuffer result;
  if (buffered_input_) {
    const int ret = buffered_input_->fetch(doc_id, &result.data);
    if (ret != 0) return ret;
  } else {
    if (doc_id >= doc_cache_.size()) return core::IndexError_OutOfRange;
    if (doc_cache_[doc_id].first == kInvalidKey)
      return core::IndexError_NoExist;
    const auto &cached = doc_cache_[doc_id].second;
    result.data.assign(cached.data(), cached.size());
  }
  out->vector_buffer = std::move(result);
  return 0;
}

int BatchIndex::generate_holder() {
  if (!buffered_input_) {
    return BuildMultiPassHolder(
        input_vector_meta_.data_type(), input_vector_meta_.dimension(),
        doc_cache_, converter_, &holder_, doc_cache_.get_allocator().enabled());
  }
  int ret = buffered_input_->prepare();
  if (ret != 0) return ret;
  core::IndexHolder::Pointer input = buffered_input_;
  if (converter_ && input->count() != 0) {
    ret = core::IndexConverter::TrainAndTransform(converter_, input);
    if (const int status = buffered_input_->status(); status != 0)
      return status;
    if (ret != 0) return ret;
    input = converter_->result();
    if (!input) return core::IndexError_Runtime;
    input->set_slot_count(buffered_input_->slot_count());
  }
  holder_ = std::move(input);
  return 0;
}

core::IndexStreamer::Pointer Index::index_searcher() {
  auto empty = current_empty_builder();
  return empty ? empty : streamer_;
}

core::IndexProvider::Pointer Index::create_index_provider() const {
  if (!is_open_) return nullptr;
  if (auto empty = current_empty_builder()) return empty->create_provider();
  if (!is_provider_ready()) return nullptr;
  return streamer_->create_provider();
}

int Index::parse_metric_name(const BaseIndexParam &param) {
  std::string metric_name;
  if (is_sparse_) {
    // only inner product is supported for sparse index
    switch (param.metric_type) {
      case MetricType::kInnerProduct:
        metric_name = "InnerProductSparse";
        break;
      case MetricType::kMIPSL2sq:
        metric_name = "MipsSquaredEuclideanSparse";
        break;
      default:
        LOG_ERROR("Unsupported metric type");
        return core::IndexError_Runtime;
    }
  } else {
    switch (param.metric_type) {
      case MetricType::kL2sq:
        metric_name = "SquaredEuclidean";
        break;
      case MetricType::kInnerProduct:
        metric_name = "InnerProduct";
        break;
      case MetricType::kCosine:
        metric_name = "Cosine";  // This is already the normalizedCosine
        break;
      case MetricType::kMIPSL2sq:
        metric_name = "MipsSquaredEuclidean";
        break;
      default:
        LOG_ERROR("Unsupported metric type");
        return core::IndexError_Runtime;
    }
  }
  // TODO: MIPS need to set some param
  // for streamer open()
  proxima_index_meta_.set_metric(metric_name, 0, ailego::Params());
  return 0;
}

int Index::create_and_init_metric(const BaseIndexParam & /*param*/) {
  auto &metric_name = proxima_index_meta_.metric_name();

  metric_ = core::IndexFactory::CreateMetric(metric_name);
  if (!metric_) {
    LOG_ERROR("Failed to create metric, name %s", metric_name.c_str());
    return core::IndexError_Runtime;
  }
  if (const auto ret = metric_->init(proxima_index_meta_,
                                     proxima_index_meta_.metric_params());
      ret != 0) {
    LOG_ERROR("Failed to create and init metric, name %s, code %d, desc: %s",
              metric_name.c_str(), ret, core::IndexError::What(ret));
    return core::IndexError_Runtime;
  }
  if (metric_->query_metric()) {
    metric_ = metric_->query_metric();
  }

  return core::IndexError_Success;
}

int Index::create_and_init_converter_reformer(
    const QuantizerParam &param, const BaseIndexParam &index_param) {
  ailego::Params converter_params;
  std::string converter_name;
  if (is_sparse_) {
    switch (param.type) {
      case QuantizerType::kNone:
        return core::IndexError_Success;
      case QuantizerType::kFP16:
        converter_name = "HalfFloatSparseConverter";
        break;
      default:
        LOG_ERROR("Unsupported quantizer type: ");
        return core::IndexError_Unsupported;
    }
  } else {
    if (index_param.metric_type == MetricType::kCosine) {
      switch (param.type) {
        case QuantizerType::kNone:
          if (index_param.data_type == DataType::DT_FP16) {
            converter_name = "CosineHalfFloatConverter";
          } else if (index_param.data_type == DataType::DT_FP32) {
            converter_name = "CosineNormalizeConverter";
          } else {
            LOG_ERROR("Unsupported data type: ");
            return core::IndexError_Unsupported;
          }
          break;
        case QuantizerType::kRabitq:
          if (index_param.data_type == DataType::DT_FP32) {
            converter_name = "CosineNormalizeConverter";
          } else {
            LOG_ERROR("Unsupported data type: ");
            return core::IndexError_Unsupported;
          }
          break;
        case QuantizerType::kFP16:
          converter_name = "CosineFp16Converter";
          break;
        case QuantizerType::kInt8:
          converter_name = "CosineInt8Converter";
          break;
        case QuantizerType::kInt4:
          converter_name = "CosineInt4Converter";
          break;
        default:
          LOG_ERROR("Unsupported quantizer type: ");
          return core::IndexError_Unsupported;
      }
    } else {
      switch (param.type) {
        case QuantizerType::kNone:
          return core::IndexError_Success;
        case QuantizerType::kFP16:
          converter_name = "HalfFloatConverter";
          break;
        case QuantizerType::kInt8:
          converter_name = "Int8StreamingConverter";
          break;
        case QuantizerType::kInt4:
          converter_name = "Int4StreamingConverter";
          break;
        case QuantizerType::kRabitq:
          // no converter here
          return 0;
        case QuantizerType::kUniformUint7:
          converter_name = "UniformUint7Converter";
          break;
        case QuantizerType::kUniformUint8:
          converter_name = "UniformUint8Converter";
          break;
        case QuantizerType::kUniformUint4:
          converter_name = "UniformUint4Converter";
          break;
        default:
          LOG_ERROR("Unsupported quantizer type: ");
          return core::IndexError_Unsupported;
      }
    }
  }

  // Pass enable_rotate to converter_params (effective for INT8 and INT4)
  if (param.enable_rotate) {
    if (param.type == QuantizerType::kInt8 ||
        param.type == QuantizerType::kInt4) {
      if (index_param.metric_type == MetricType::kCosine) {
        converter_params.set("cosine.converter.enable_rotate", true);
      } else {
        converter_params.set("integer_streaming.converter.enable_rotate", true);
      }
    } else {
      LOG_ERROR(
          "enable_rotate is only supported for INT8/INT4 quantizer, "
          "but got quantizer type: %d",
          static_cast<int>(param.type));
      return core::IndexError_Unsupported;
    }
  }

  return init_converter_reformer(converter_name, converter_params);
}

int Index::init_pq_quantizer(const QuantizerParam &param,
                             const BaseIndexParam &index_param,
                             std::shared_ptr<turbo::Quantizer> *quantizer) {
  const auto *pq = dynamic_cast<const PqQuantizerParam *>(&param);
  if (!pq || pq->num_chunk <= 0 || pq->num_chunk > index_param.dimension ||
      (pq->num_bits != 4 && pq->num_bits != 8) ||
      (pq->fast_scan &&
       (pq->num_bits != 4 || index_param.index_type != IndexType::kIVF)) ||
      (pq->num_bits == 4 && index_param.dimension % pq->num_chunk != 0) ||
      (pq->enable_rotate && (pq->opq_iter == 0 || pq->opq_pq_iter == 0))) {
    return core::IndexError_InvalidArgument;
  }
  const char *name = pq->fast_scan ? "PqFastQuantizer"
                                   : (pq->num_bits == 4 ? "PqInt4Quantizer"
                                                        : "PqInt8Quantizer");
  ailego::Params params;
  params.set("num_chunk", static_cast<uint32_t>(pq->num_chunk));
  params.set("rotate_type", std::string(pq->enable_rotate ? "opq" : "none"));
  params.set("opq_iter", pq->opq_iter);
  params.set("opq_pq_iter", pq->opq_pq_iter);
  proxima_index_meta_.set_quantizer(name, 0, params);
  *quantizer = core::IndexFactory::CreateQuantizer(name);
  if (!*quantizer) return core::IndexError_NoExist;
  if (index_param.index_type == IndexType::kIVF)
    return (*quantizer)->configure(proxima_index_meta_, params);
  return (*quantizer)->init(proxima_index_meta_, params);
}

int Index::init_converter_reformer(const std::string &converter_name,
                                   const ailego::Params &converter_params) {
  proxima_index_meta_.set_converter(converter_name, 0, converter_params);
  converter_ = core::IndexFactory::CreateConverter(converter_name);
  if (converter_ == nullptr ||
      converter_->init(proxima_index_meta_, converter_params) != 0) {
    LOG_ERROR("Failed to create and init converter");
    return core::IndexError_Runtime;
  }

  proxima_index_meta_ = converter_->meta();

  if (!proxima_index_meta_.reformer_name().empty()) {
    reformer_ =
        core::IndexFactory::CreateReformer(proxima_index_meta_.reformer_name());
    if (reformer_ == nullptr ||
        reformer_->init(proxima_index_meta_.reformer_params()) != 0) {
      LOG_ERROR("Failed to create and init reformer");
      return core::IndexError_Runtime;
    }
  }

  streamer_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                                 proxima_index_meta_.dimension());
  streamer_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());

  return core::IndexError_Success;
}

int Index::init(const BaseIndexParam &param) {
  param_ = param;  // will lose the original type info
  if (is_diskann() && !query_contexts_) {
    try {
      reset_query_contexts(true);
    } catch (const std::bad_alloc &) {
      return core::IndexError_NoMemory;
    }
  }

  is_sparse_ = param.is_sparse;
  is_huge_page_ = param.is_huge_page;

  proxima_index_meta_.set_meta(param.data_type, param.dimension);
  proxima_index_meta_.set_meta_type(is_sparse_ ? IndexMeta::MetaType::MT_SPARSE
                                               : IndexMeta::MetaType::MT_DENSE);

  input_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                              proxima_index_meta_.dimension());
  input_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());
  streamer_vector_meta_ = input_vector_meta_;


  // when quantizer=int8/int4, the converter.init() will change the metric to
  // QuantizedInteger with params
  if (parse_metric_name(param) != 0) {
    LOG_ERROR("Failed to parse metric name");
    return core::IndexError_Runtime;
  }

  // an absent quantizer param behaves the same as a kNone one
  const auto quantizer_param = param.quantizer_param
                                   ? param.quantizer_param
                                   : std::make_shared<QuantizerParam>();
  if (create_and_init_converter_reformer(*quantizer_param, param) != 0) {
    LOG_ERROR("Failed to create and init converter");
    return core::IndexError_Runtime;
  }

  // must after quantizer handled. e.g., cosine doesn't support int8 quantizer
  if (turbo_quantizer_ == nullptr) {
    if (create_and_init_metric(param) != 0) {
      LOG_ERROR("Failed to create and init metric");
      return core::IndexError_Runtime;
    }
  }

  if (create_and_init_streamer(param) != 0) {
    LOG_ERROR("Failed to create and init streamer");
    return core::IndexError_Runtime;
  }
  return 0;
}


int Index::prepare_reopen(const BaseIndexParam &configured) {
  if (is_open_) return core::IndexError_NoReady;
  if (!storage_) return 0;
  is_trained_ = false;
  return reset_build_pipeline(configured);
}

int Index::open(const std::string &file_path, StorageOptions storage_options) {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (storage_options.type != StorageOptions::StorageType::kMMAP &&
      storage_options.type != StorageOptions::StorageType::kBufferPool) {
    LOG_ERROR("Unsupported storage type");
    return core::IndexError_Unsupported;
  }
  std::shared_ptr<std::atomic<bool>> next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }
  return open_with_session(file_path, storage_options, std::move(next_session));
}

int Index::open_with_session(
    const std::string &file_path, StorageOptions storage_options,
    std::shared_ptr<std::atomic<bool>> next_session) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (storage_options.type != StorageOptions::StorageType::kMMAP &&
      storage_options.type != StorageOptions::StorageType::kBufferPool) {
    LOG_ERROR("Unsupported storage type");
    return core::IndexError_Unsupported;
  }
  // Subclasses that support reopening a live reader isolate a fresh candidate
  // streamer and clear is_open_ before calling open_with_session(). Reject any
  // direct reopen on an already-open streamer without touching the live reader
  // or its open session.
  if (is_open_) {
    LOG_ERROR("Index is already open; close before reopening, path: %s",
              file_path.c_str());
    return core::IndexError_Runtime;
  }
  // Callers must allocate the session token before mutating any index state.
  if (!next_session) {
    return core::IndexError_InvalidArgument;
  }
  ailego::Params storage_params;
  if (storage_options.create_new &&
      storage_options.type == StorageOptions::StorageType::kMMAP &&
      param_.index_type == IndexType::kFlat) {
    // Flat indexes only need a small initial directory. DB segments can keep
    // many Flat blocks open, and each padded directory counts against the
    // shared memory budget. The directory can still grow through splits.
    storage_params.set(core::MMAPFILE_STORAGE_SEGMENT_META_CAPACITY, 4096u);
  }

  storage_params.set(core::MMAPFILE_STORAGE_COPY_ON_WRITE,
                     storage_options.copy_on_write);
  // force_flush must be enabled with copy_on_write so that
  // IndexMapping::flush() actually persists data written via file_.write() to
  // disk; without it, data would be lost. See IndexMapping::flush() in
  // index_mapping.cc.
  storage_params.set(core::MMAPFILE_STORAGE_FORCE_FLUSH,
                     storage_options.copy_on_write);

  core::IndexStorage::Pointer next_storage;
  switch (storage_options.type) {
    case StorageOptions::StorageType::kMMAP: {
      const char *storage_name =
          storage_options.read_only ? "MMapFileReadStorage" : "MMapFileStorage";
      next_storage = core::IndexFactory::CreateStorage(storage_name);
      if (next_storage == nullptr) {
        LOG_ERROR("Failed to create %s", storage_name);
        return core::IndexError_Runtime;
      }
      int ret = next_storage->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init %s, path: %s, err: %s", storage_name,
                  file_path.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    case StorageOptions::StorageType::kBufferPool: {
      next_storage = core::IndexFactory::CreateStorage("BufferStorage");
      if (next_storage == nullptr) {
        LOG_ERROR("Failed to create BufferStorage");
        return core::IndexError_Runtime;
      }
      int ret = next_storage->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init BufferStorage, path: %s, err: %s",
                  file_path.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    default:
      LOG_ERROR("Unsupported storage type");
      return core::IndexError_Unsupported;
  }

  ailego::File::Identity created;
  const core::IndexStorage::OpenOptions open_options{
      storage_options.create_new, storage_options.read_only, &created};
  const bool mmap_reader =
      storage_options.read_only &&
      storage_options.type == StorageOptions::StorageType::kMMAP;
  int ret = mmap_reader ? next_storage->open(file_path, false)
                        : next_storage->open(file_path, open_options);
  if (ret != 0) {
    LOG_ERROR("Failed to open storage, path: %s, err: %s", file_path.c_str(),
              core::IndexError::What(ret));
    return ret;
  }
  // A create-if-missing open must restore an existing file's encoding.
  storage_options.create_new = created.valid;
  ailego::File::Identity next_file_identity;
  {
    ailego::File opened;
    next_file_identity = opened.open(file_path, true)
                             ? opened.identity()
                             : ailego::File::IdentifyPath(file_path);
  }

  // Keep the live reader and open session intact until the candidate streamer,
  // reformer, and query context all succeed. Copy allocating metadata before
  // moving storage_ out, and only commit_open_session() retires the old session
  // once the replacement reader is ready.
  core::IndexMeta saved_proxima_meta(proxima_index_meta_);
  auto saved_storage = std::move(storage_);
  auto saved_streamer = streamer_;
  auto saved_reformer = reformer_;
  auto saved_converter = converter_;
  auto saved_metric = metric_;
  auto saved_turbo_quantizer = turbo_quantizer_;
  auto saved_input_meta = input_vector_meta_;
  auto saved_streamer_meta = streamer_vector_meta_;
  const bool saved_pending_quantizer_training = pending_quantizer_training_;
  auto saved_empty_builder = std::move(empty_builder_);
  const bool saved_is_trained = is_trained_;
  const size_t saved_context_index = context_index_;
  bool committed = false;
  AILEGO_DEFER([&] {
    if (committed) return;
    if (streamer_ && streamer_ != saved_streamer) {
      streamer_->close();
    }
    if (next_storage) {
      next_storage->close();
    }
    storage_ = std::move(saved_storage);
    streamer_ = std::move(saved_streamer);
    reformer_ = std::move(saved_reformer);
    converter_ = std::move(saved_converter);
    metric_ = std::move(saved_metric);
    turbo_quantizer_ = std::move(saved_turbo_quantizer);
    proxima_index_meta_ = std::move(saved_proxima_meta);
    input_vector_meta_ = saved_input_meta;
    streamer_vector_meta_ = saved_streamer_meta;
    pending_quantizer_training_ = saved_pending_quantizer_training;
    empty_builder_ = std::move(saved_empty_builder);
    is_trained_ = saved_is_trained;
    context_index_ = saved_context_index;
  });

  storage_ = next_storage;
  is_trained_ = false;
  ret = prepare_streamer_open(storage_options);
  if (ret != 0) {
    return ret;
  }
  if (!pending_quantizer_training_) {
    if (streamer_ == nullptr) {
      LOG_ERROR("Failed to open streamer, path: %s", file_path.c_str());
      return core::IndexError_Runtime;
    }
    ret = streamer_->open(storage_, storage_options.read_only);
    if (ret != 0) {
      LOG_ERROR("Failed to open streamer, path: %s", file_path.c_str());
      return ret;
    }
  }

  bool untrained_streamer_is_empty = false;
  // If a converter exists but reformer was not created during init() because
  // its params are only available after training, create it now from the
  // persisted meta loaded by the streamer. When there is no converter
  // (QuantizerType::kNone), reformer_ is nullptr by design.
  if (converter_ != nullptr && reformer_ == nullptr) {
    const auto &meta = streamer_->meta();
    if (meta.reformer_name().empty()) {
      if (!storage_options.create_new) {
        if (!has_untrained_streamer_converter())
          return core::IndexError_Runtime;
        uint32_t slots;
        const int slot_status =
            read_empty_slot_count(streamer_->create_provider(), &slots);
        if (slot_status != 0) return slot_status;
        if (slots != 0) is_trained_ = true;
      }
      // Global quantizers learn their parameters from merge sources after
      // the empty target is opened.
      untrained_streamer_is_empty = true;
    } else {
      reformer_ = core::IndexFactory::CreateReformer(meta.reformer_name());
      if (!reformer_ || reformer_->init(meta.reformer_params()) != 0) {
        LOG_ERROR("Failed to create reformer '%s' from persisted meta",
                  meta.reformer_name().c_str());
        return core::IndexError_Runtime;
      }
    }
  }

  // converter/reformer/metric are created in IndexFactory::CreateIndex
  // TODO: init

  // Load reformer data from storage (e.g., rotation matrix for
  // IntegerStreaming)
  if (reformer_ != nullptr) {
    // When building a new index, dump converter state (e.g., rotator) to
    // storage so the reformer can load it.  This is needed for
    // enable_rotate with INT8 quantization.
    if (storage_options.create_new && converter_ != nullptr) {
      if (const int dump_ret = converter_->dump_to_storage(storage_);
          dump_ret != 0) {
        LOG_ERROR("Failed to dump converter to storage, path: %s",
                  file_path.c_str());
        if (dump_ret == core::IndexError_NoMemory) {
          return dump_ret;
        }
        return core::IndexError_Runtime;
      }
    }
    if (const int load_ret = reformer_->load(storage_); load_ret != 0) {
      LOG_ERROR("Failed to load reformer, path: %s", file_path.c_str());
      if (load_ret == core::IndexError_NoMemory) {
        return load_ret;
      }
      return core::IndexError_Runtime;
    }
  }

  // TODO: context pool
  if (!pending_quantizer_training_ && !init_context()) {
    LOG_ERROR("Failed to init context");
    return core::IndexError_Runtime;
  }

  committed = true;
  untrained_streamer_is_empty_ = untrained_streamer_is_empty;
  commit_open_session(std::move(next_session));
  open_file_identity_ = next_file_identity;
  is_open_ = true;
  is_read_only_ = storage_options.read_only;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::flush_if_reopening_same_file(const std::string &file_path) {
  if (!is_open_ || is_read_only_ ||
      (pending_quantizer_training_ && !current_empty_builder()) ||
      !open_file_identity_.valid) {
    return 0;
  }
  ailego::File opened;
  const ailego::File::Identity target_identity =
      opened.open(file_path, true) ? opened.identity()
                                   : ailego::File::IdentifyPath(file_path);
  if (!target_identity.valid || !(open_file_identity_ == target_identity)) {
    return 0;
  }
  return flush();
}

Index::~Index() = default;

int Index::allocate_open_session(
    std::shared_ptr<std::atomic<bool>> *out) noexcept {
  if (!out) return core::IndexError_InvalidArgument;
  try {
    *out = std::make_shared<std::atomic<bool>>(true);
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }
}

void Index::commit_open_session(
    std::shared_ptr<std::atomic<bool>> next_session) noexcept {
  end_open_session();
  dumped_counts_.reset();
  open_session_ = std::move(next_session);
}

void Index::end_open_session() noexcept {
  if (open_session_) {
    open_session_->store(false, std::memory_order_release);
    open_session_.reset();
  }
}

int Index::reset_build_pipeline(const BaseIndexParam &param) {
  builder_.reset();
  streamer_.reset();
  converter_.reset();
  reformer_.reset();
  metric_.reset();
  turbo_quantizer_.reset();
  pending_quantizer_training_ = false;
  proxima_index_meta_.clear();
  proxima_index_params_.clear();
  return init(param);
}

int Index::add_null(uint32_t id) {
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (builder_ && is_trained_) return core::IndexError_Unsupported;
  if (id == UINT32_MAX) return core::IndexError_InvalidArgument;
  if (pending_quantizer_training_) {
    std::lock_guard<std::mutex> lock(pending_slot_mutex_);
    if (id < get_slot_count()) return core::IndexError_InvalidArgument;
    return persist_empty_builder(id + 1);
  }
  return streamer_->reserve_slots(id + 1, /*require_growth=*/true);
}

int Index::close() {
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  const bool abandon_build =
      !is_trained_ && (buffered_input_ || requires_trained_reader());
  if (!is_read_only_ &&
      (!pending_quantizer_training_ || current_empty_builder()) &&
      !abandon_build) {
    if (const int ret = flush(); ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to cleanup streamer");
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
  }
  // Invalidate any deferred merge borrow before tearing down streamer/storage.
  end_open_session();
  if (streamer_) {
    if (const int ret = streamer_->cleanup(); ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to cleanup streamer");
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
  }
  // Contexts are cached per index type in thread-local storage. IVF contexts
  // own cloned storage segments, so leaving the current thread's context in
  // the cache after Close would keep the buffer pool (and its metadata/pages)
  // alive until another IVF search or thread exit.
  if (context_index_ < context_list.size()) {
    context_list[context_index_].reset();
    context_index_ = std::numeric_limits<size_t>::max();
  }
  if (query_contexts_) {
    std::lock_guard<std::mutex> lock(query_contexts_->mutex);
    query_contexts_->idle.clear();
  }
  if (storage_) {
    if (const int ret = storage_->close(); ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to close storage");
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
  }
  if (empty_builder_) {
    empty_builder_.reset();
    is_trained_ = false;
  }
  if (abandon_build) {
    builder_.reset();
    converter_.reset();
    holder_.reset();
    release_build_input();
    if (buffered_input_) buffered_input_->clear();
    buffered_input_.reset();
    restore_before_open_ = true;
  }
  // The dedicated streamer returns to its uninitialized state on cleanup.
  if (param_.index_type == IndexType::kIVFRabitq) restore_before_open_ = true;
  open_file_identity_ = {};
  dumped_counts_.reset();
  is_open_ = false;
  return 0;
}

int Index::flush() {
  if (pending_quantizer_training_ && !current_empty_builder())
    return core::IndexError_NoReady;
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  if (is_read_only_) {
    LOG_ERROR("Cannot flush read-only index");
    return core::IndexError_Runtime;
  }
  if (buffered_input_ && !is_trained_) return buffered_input_->flush();
  // A published IVF build may still be waiting for reader admission.
  auto reader = index_searcher();
  if (!reader) return core::IndexError_NoReady;
  if (const int ret = reader->flush(0); ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to flush streamer");
    return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
  }
  if (const int ret = storage_->flush(); ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to flush storage");
    return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
  }
  return 0;
}

bool Index::is_dirty() const {
  if (!storage_) {
    return false;
  }
  return (builder_ && !is_trained_ && get_slot_count() != 0) ||
         storage_->is_dirty();
}

int Index::fetch(const uint32_t doc_id, VectorDataBuffer *vector_data_buffer) {
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }
  if (has_only_empty_slots()) return core::IndexError_NoExist;
  if (pending_quantizer_training_ || has_untrained_streamer_converter())
    return core::IndexError_NoReady;
  if (is_sparse_) {
    return _sparse_fetch(doc_id, vector_data_buffer);
  }
  return _dense_fetch(doc_id, vector_data_buffer);
}

int Index::add(const VectorData &vector_data, const uint32_t doc_id) {
  if (param_.use_id_map) return core::IndexError_Unsupported;
  if (std::holds_alternative<NullVector>(vector_data.vector))
    return add_null(doc_id);
  if (pending_quantizer_training_) return core::IndexError_NoReady;
  if (has_untrained_streamer_converter()) return core::IndexError_NoReady;
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  if (is_read_only_) {
    LOG_ERROR("Cannot add to read-only index");
    return core::IndexError_Runtime;
  }

  auto &context = acquire_context();
  if (!context) {
    LOG_ERROR("Failed to acquire context");
    return core::IndexError_Runtime;
  }

  int ret = 0;
  if (is_sparse_) {
    ret = _sparse_add(vector_data, doc_id, context);
  } else {
    ret = _dense_add(vector_data, doc_id, context);
  }
  context->reset();
  return ret;
}

int Index::add_with_source(const VectorData & /*vector*/, uint32_t /*doc_id*/,
                           const core::VectorSource & /*src*/) {
  LOG_ERROR("AddWithSource is not supported by this index type");
  return core::IndexError_Unsupported;
}

int Index::search_with_source(
    const VectorData & /*query*/,
    const BaseIndexQueryParam::Pointer & /*search_param*/,
    const core::VectorSource & /*src*/, SearchResult * /*result*/) {
  LOG_ERROR("SearchWithSource is not supported by this index type");
  return core::IndexError_Unsupported;
}

int Index::search(const VectorData &vector_data,
                  const BaseIndexQueryParam::Pointer &search_param,
                  SearchResult *result) try {
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  const bool has_group_by = has_group_by_search(search_param);
  if (has_group_by && is_group_by_unsupported_index(param_.index_type)) {
    LOG_ERROR("group_by search is not supported for this index type");
    return core::IndexError_Unsupported;
  }

  if (search_param->refiner_param != nullptr && has_group_by) {
    LOG_ERROR("group_by search is not supported with refiner");
    return core::IndexError_Unsupported;
  }

  if (!is_trained()) {
    const int status = this->train();
    if (status != 0) {
      LOG_ERROR("Failed to train index");
      return normalize_read_status(status);
    }
  }

  auto validate_refiner = [&]() {
    const auto &reference = search_param->refiner_param->reference_index;
    if (!reference || (reference->param_.index_type != IndexType::kFlat &&
                       reference->param_.index_type != IndexType::kIVF)) {
      LOG_ERROR("Reference index must be Flat or IVF");
      return int(core::IndexError_Runtime);
    }
    return _get_coarse_search_topk(search_param);
  };
  if (has_only_empty_slots()) {
    if (!std::holds_alternative<DenseVector>(vector_data.vector))
      return core::IndexError_InvalidArgument;
    core::IndexContext::Pointer empty_context;
    const auto empty = current_empty_builder();
    auto &context = empty ? empty_context : acquire_context();
    if (!empty && !context) return core::IndexError_Runtime;
    int ret = _prepare_for_search(vector_data, search_param, context);
    if (context) context->reset();
    if (ret != 0) return ret;
    if (search_param->refiner_param) {
      int topk = validate_refiner();
      if (topk < 0) return topk;
      return search_param->refiner_param->reference_index
          ->_refine_dense_candidates(vector_data, search_param,
                                     std::vector<std::vector<uint64_t>>(1),
                                     result);
    }
    *result = {};
    return 0;
  }

  QueryContext acquired(*this);
  auto &context = acquired.get();
  if (acquired.status() != 0 || !context) return acquired.status();
  SearchResult pending;
  SearchResult *output = result;
  if (is_diskann()) result = &pending;

  int prepare_ret = _prepare_for_search(vector_data, search_param, context);
  if (prepare_ret != 0) {
    LOG_ERROR("Failed to prepare for search");
    context->reset();
    return prepare_ret;
  }

  if (is_sparse_) {
    int ret = _sparse_search(vector_data, search_param, result, context);
    if (context) {
      context->reset();
    }
    return ret;
  }

  // dense supports refiner, but sparse doesn't
  int ret = 0;
  if (search_param->refiner_param == nullptr) {
    ret = _dense_search(vector_data, search_param, result, context);
  } else {
    auto &reference_index = search_param->refiner_param->reference_index;
    const int coarse_topk = validate_refiner();
    if (coarse_topk < 0) {
      context->reset();
      return coarse_topk;
    }
    try {
      context->set_topk(coarse_topk);
      context->set_fetch_vector(false);  // no need to fetch vector
      std::string transformed_vector;
      const void *query = nullptr;
      core::IndexQueryMeta query_meta;
      ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
      if (ret != 0) {
        context->reset();
        return ret;
      }
      // Refine replaces the coarse scores; only candidate membership and order
      // cross this boundary, not document/vector materialization or
      // normalization.
      std::vector<std::vector<uint64_t>> keys(1);
      ret = _execute_dense_search(query, query_meta, search_param, context,
                                  &keys[0]);
      if (ret != 0) {
        LOG_ERROR("Failed to search");
        if (context) context->reset();
        return normalize_read_status(ret);
      }
      result = &pending;
      ret = reference_index->_refine_dense_candidates(vector_data, search_param,
                                                      keys, result);
    } catch (const std::bad_alloc &) {
      // A huge scale factor (topk * SF up to INT_MAX) passes validation but
      // the coarse result heap cannot be allocated; surface it as an error
      // instead of terminating the process.
      LOG_ERROR("Failed to allocate coarse result heap for %d candidates",
                coarse_topk);
      if (context) {
        context->reset();
      }
      return core::IndexError_NoMemory;
    }
  }
  if (context) {
    context->reset();
  }
  if (ret == 0 && result == &pending) *output = std::move(pending);
  acquired.keep_on_success(ret);
  return ret;
} catch (const std::bad_alloc &) {
  // Buffered IVF PQ can also exhaust the budget while collecting vectors.
  if (!query_contexts_) throw;
  return core::IndexError_NoMemory;
}


int Index::_dense_fetch(const uint32_t doc_id,
                        VectorDataBuffer *vector_data_buffer) {
  core::IndexStorage::MemoryBlock vector_block;
  const int ret = streamer_->get_vector_by_id(doc_id, vector_block);
  if (ret != 0) return ret;
  return _decode_dense_vector(vector_block.data(), vector_data_buffer);
}

int Index::_decode_dense_vector(const void *vector,
                                VectorDataBuffer *vector_data_buffer) {
  DenseVectorBuffer dense_vector_buffer;
  std::string &out_vector_buffer = dense_vector_buffer.data;
  // for int4, unit_size * dim != element_size
  out_vector_buffer.resize(input_vector_meta_.element_size());

  if (turbo_quantizer_ != nullptr) {
    // Decode the quantizer's stored layout back to the original vector format.
    if (turbo_quantizer_->dequantize(vector, streamer_vector_meta_,
                                     &out_vector_buffer) != 0) {
      LOG_ERROR("Failed to dequantize vector");
      return core::IndexError_Runtime;
    }
  } else if (reformer_ != nullptr) {
    if (reformer_->revert(vector, streamer_vector_meta_, &out_vector_buffer) !=
        0) {
      LOG_ERROR("Failed to convert vector");
      return core::IndexError_Runtime;
    }
  } else {
    out_vector_buffer = std::string(
        static_cast<const char *>(vector),
        input_vector_meta_.dimension() * input_vector_meta_.unit_size());
  }
  vector_data_buffer->vector_buffer = std::move(dense_vector_buffer);
  return 0;
}


int Index::_sparse_fetch(const uint32_t doc_id,
                         VectorDataBuffer *vector_data_buffer) {
  SparseVectorBuffer sparse_vector_buffer;

  const int ret = streamer_->get_sparse_vector_by_id(
      doc_id, &sparse_vector_buffer.count, &sparse_vector_buffer.indices,
      &sparse_vector_buffer.values);
  if (ret != 0) return ret;

  if (reformer_ != nullptr) {
    std::string reverted_sparse_values_buffer;
    if (reformer_->revert(
            sparse_vector_buffer.count, sparse_vector_buffer.get_indices(),
            sparse_vector_buffer.get_values(), streamer_vector_meta_,
            &reverted_sparse_values_buffer) != 0) {
      LOG_ERROR("Failed to convert vector");
      return core::IndexError_Runtime;
    }
    sparse_vector_buffer.values = std::move(reverted_sparse_values_buffer);
  }
  vector_data_buffer->vector_buffer = std::move(sparse_vector_buffer);
  return 0;
}

int Index::_dense_add(const VectorData &vector_data, const uint32_t doc_id,
                      core::IndexContext::Pointer &context) {
  if (!std::holds_alternative<DenseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector_data.vector);
  const auto add = [&](const void *data, const core::IndexQueryMeta &meta) {
    const int ret = streamer_->add_with_id_impl(doc_id, data, meta, context);
    if (ret == 0) return 0;
    LOG_ERROR("Failed to add vector");
    return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
  };
  if (turbo_quantizer_ != nullptr) {
    auto *new_vector = context->mutable_features();
    new_vector->resize(turbo_quantizer_->quantized_datapoint_vector_length());
    turbo_quantizer_->quantize_data(dense_vector.data, new_vector->data());
    return add(new_vector->data(), streamer_vector_meta_);
  }
  if (reformer_ != nullptr) {
    core::IndexQueryMeta new_meta;
    auto *new_vector = context->mutable_features();
    int ret;
    ret = reformer_->convert(dense_vector.data, input_vector_meta_, new_vector,
                             &new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
    return add(new_vector->data(), new_meta);
  }
  return add(dense_vector.data, input_vector_meta_);
}


int Index::_sparse_add(const VectorData &vector_data, const uint32_t doc_id,
                       core::IndexContext::Pointer &context) {
  if (!std::holds_alternative<SparseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const SparseVector &sparse_vector =
      std::get<SparseVector>(vector_data.vector);

  if (reformer_ != nullptr) {
    std::string converted_sparse_values_buffer;
    core::IndexQueryMeta new_meta;
    int ret;
    ret = reformer_->convert(sparse_vector.count, sparse_vector.get_indices(),
                             sparse_vector.get_values(), input_vector_meta_,
                             &converted_sparse_values_buffer, &new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return core::IndexError_Runtime;
    }
    ret = streamer_->add_with_id_impl(
        doc_id, sparse_vector.count, sparse_vector.get_indices(),
        converted_sparse_values_buffer.data(), new_meta, context);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return core::IndexError_Runtime;
    }
  } else {
    int ret = streamer_->add_with_id_impl(
        doc_id, sparse_vector.count, sparse_vector.get_indices(),
        sparse_vector.get_values(), input_vector_meta_, context);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return core::IndexError_Runtime;
    }
  }
  return 0;
}


int Index::_dense_search(const VectorData &vector_data,
                         const BaseIndexQueryParam::Pointer &search_param,
                         SearchResult *result,
                         core::IndexContext::Pointer &context) {
  std::string transformed_vector;
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  int ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
  if (ret != 0) return ret;
  ret = _execute_dense_search(query, query_meta, search_param, context);
  if (ret != 0) return ret;
  return _collect_dense_result(vector_data, query_meta, search_param, result,
                               context);
}

int Index::_prepare_dense_query(const VectorData &vector_data,
                                std::string *query_storage,
                                const void **prepared_query,
                                core::IndexQueryMeta *prepared_meta) {
  if (has_untrained_streamer_converter()) return core::IndexError_NoReady;
  if (!std::holds_alternative<DenseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector_data.vector);
  *prepared_query = dense_vector.data;
  // A streamer may replace an incompatible pooled context before searching.
  // Keep the transformed query in caller-owned storage so its data remains
  // valid after this helper returns and throughout the complete search call.
  // Check if need to transform feature
  *prepared_meta = input_vector_meta_;
  if (turbo_quantizer_ != nullptr) {
    if (turbo_quantizer_->quantize(dense_vector.data, input_vector_meta_,
                                   query_storage, prepared_meta) != 0) {
      LOG_ERROR("Failed to quantize query with turbo quantizer");
      return core::IndexError_Runtime;
    }
    *prepared_query = query_storage->data();
  } else if (reformer_ != nullptr) {
    if (reformer_->transform(dense_vector.data, input_vector_meta_,
                             query_storage, prepared_meta) != 0) {
      LOG_ERROR("Failed to transform vector");
      return core::IndexError_Runtime;
    }
    *prepared_query = query_storage->data();
  }
  return 0;
}

int Index::_execute_dense_search(
    const void *vector, const core::IndexQueryMeta &new_meta,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context,
    std::vector<uint64_t> *candidate_keys) {
  if (candidate_keys) candidate_keys->clear();
  if (search_param->bf_pks != nullptr) {
    const int ret = streamer_->search_bf_by_p_keys_impl(
        vector, std::vector<std::vector<uint64_t>>{*search_param->bf_pks},
        new_meta, 1, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search_bf_by_p_keys_impl vector");
      return normalize_read_status(ret);
    }
  } else if (search_param->is_linear) {
    const int ret = streamer_->search_bf_impl(vector, new_meta, 1, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search vector");
      return normalize_read_status(ret);
    }
  } else if (candidate_keys) {
    return streamer_->search_candidates_impl(vector, new_meta, *candidate_keys,
                                             context);
  } else {
    const int ret = streamer_->search_impl(vector, new_meta, 1, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search vector");
      return normalize_read_status(ret);
    }
  }

  if (candidate_keys) {
    const auto &documents = context->result();
    candidate_keys->reserve(documents.size());
    for (const auto &document : documents) {
      candidate_keys->push_back(document.key());
    }
  }
  return 0;
}

int Index::_refine_dense_candidates(
    const VectorData &vector_data,
    const BaseIndexQueryParam::Pointer &search_param,
    const std::vector<std::vector<uint64_t>> &keys, SearchResult *result) {
  if (param_.use_external_vector) return core::IndexError_Unsupported;
  if (!is_open_ || is_sparse_) {
    LOG_ERROR("Reference index must be open and dense");
    return core::IndexError_Runtime;
  }
  if (!is_trained()) {
    const int status = this->train();
    if (status != 0) {
      LOG_ERROR("Failed to train reference index");
      return normalize_read_status(status);
    }
  }
  if (has_only_empty_slots()) {
    *result = {};
    return 0;
  }

  QueryContext acquired(*this);
  auto &context = acquired.get();
  if (acquired.status() != 0 || !context) return acquired.status();
  context->set_topk(search_param->topk);
  context->set_fetch_vector(search_param->fetch_vector);
  if (search_param->filter && search_param->filter->is_valid()) {
    context->set_filter(*search_param->filter);
  } else {
    context->reset_filter();
  }
  // The radius belongs to the coarse score space, not the refine metric.
  context->reset_threshold();
  _set_group_by_on_context(search_param, context);

  // Transform the original query with the reference index's own reformer.
  std::string transformed_vector;
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  int ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
  if (ret != 0) {
    context->reset();
    return ret;
  }
  ret =
      streamer_->search_bf_by_p_keys_impl(query, keys, query_meta, 1, context);
  if (ret != 0) {
    if (context) {
      context->reset();
    }
    return ret;
  }
  ret = _collect_dense_result(vector_data, query_meta, search_param, result,
                              context);
  if (context) {
    context->reset();
  }
  acquired.keep_on_success(ret);
  return ret;
}

int Index::_collect_dense_result(
    const VectorData &vector_data, const core::IndexQueryMeta &new_meta,
    const BaseIndexQueryParam::Pointer &search_param, SearchResult *result,
    core::IndexContext::Pointer &context) {
  const auto &dense_vector = std::get<DenseVector>(vector_data.vector);
  const auto result_vector =
      [](const core::IndexDocument &doc) -> const void * {
    if (const void *vector = doc.vector()) return vector;
    // DiskANN owns fetched bytes in a string payload rather than a raw view.
    const auto &bytes = doc.vector_string();
    return bytes.empty() ? nullptr : bytes.data();
  };

  // Retrieve group_by results if applicable
  bool has_group_by =
      (search_param->group_by_param && search_param->group_by_param->group_by);
  if (has_group_by) {
    auto *group_result = context->mutable_group_result();
    if (group_result == nullptr) {
      LOG_ERROR("Failed to retrieve group_by result");
      return core::IndexError_Runtime;
    }
    result->group_doc_list_ = std::move(*group_result);
  } else {
    // Transfer the final documents instead of copying a const result(). The
    // context receives the caller's previous buffer for reuse on later calls.
    auto *documents = context->mutable_result(0);
    if (documents) {
      result->doc_list_.swap(*documents);
    } else {
      result->doc_list_ = context->result();
    }
  }

  if (metric_ != nullptr && metric_->support_normalize()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          metric_->normalize(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        metric_->normalize(doc.mutable_score());
      }
    }
  } else if (turbo_quantizer_ != nullptr &&
             turbo_quantizer_->support_score_normalization()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          turbo_quantizer_->normalize_score(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        turbo_quantizer_->normalize_score(doc.mutable_score());
      }
    }
  }
  if (turbo_quantizer_) {
    // External HNSW vectors are already in the caller's input layout. They
    // are not stored quantizer codes and therefore must not be dequantized.
    if (context->fetch_vector() && !param_.use_external_vector) {
      int revert_err = 0;
      auto revert_one = [&](const void *vec, std::vector<std::string> *out) {
        if (revert_err) return;
        if (!vec) {
          revert_err = core::IndexError_ReadData;
          return;
        }
        std::string reverted_vector;
        if (turbo_quantizer_->dequantize(vec, streamer_vector_meta_,
                                         &reverted_vector) != 0) {
          LOG_ERROR("Failed to dequantize vector");
          revert_err = core::IndexError_Runtime;
          return;
        }
        out->push_back(std::move(reverted_vector));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(result_vector(doc), &out);
        }
      };
      if (has_group_by) {
        result->group_reverted_vector_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_vectors;
          revert_docs(*group.mutable_docs(), group_vectors);
          result->group_reverted_vector_list_.push_back(
              std::move(group_vectors));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_vector_list_);
      }
      if (revert_err) return revert_err;
    }
    return 0;
  }
  if (reformer_) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        auto *docs = group.mutable_docs();
        if (reformer_->normalize(dense_vector.data, input_vector_meta_,
                                 *docs) != 0) {
          LOG_ERROR("Failed to normalize vector");
          return core::IndexError_Runtime;
        }
      }
    } else {
      if (reformer_->normalize(dense_vector.data, input_vector_meta_,
                               result->doc_list_) != 0) {
        LOG_ERROR("Failed to normalize vector");
        return core::IndexError_Runtime;
      }
    }
    if (context->fetch_vector() && reformer_->need_revert()) {
      int revert_err = 0;
      auto revert_one = [&](const void *vec, std::vector<std::string> *out) {
        if (revert_err) return;
        if (!vec) {
          revert_err = core::IndexError_ReadData;
          return;
        }
        std::string reverted_vector;
        reverted_vector.resize(input_vector_meta_.dimension() *
                               input_vector_meta_.unit_size());
        if (reformer_->revert(vec, new_meta, &reverted_vector) != 0) {
          LOG_ERROR("Failed to revert vector");
          revert_err = core::IndexError_Runtime;
          return;
        }
        out->push_back(std::move(reverted_vector));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(result_vector(doc), &out);
        }
      };
      if (has_group_by) {
        result->group_reverted_vector_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_vectors;
          revert_docs(*group.mutable_docs(), group_vectors);
          result->group_reverted_vector_list_.push_back(
              std::move(group_vectors));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_vector_list_);
      }
      if (revert_err) return revert_err;
    }
  }

  return 0;
}


int Index::_sparse_search(const VectorData &vector_data,
                          const BaseIndexQueryParam::Pointer &search_param,
                          SearchResult *result,
                          core::IndexContext::Pointer &context) {
  if (!std::holds_alternative<SparseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const SparseVector &sparse_vector =
      std::get<SparseVector>(vector_data.vector);
  auto indices = sparse_vector.get_indices();
  auto values = sparse_vector.get_values();

  std::string converted_sparse_values_buffer;
  core::IndexQueryMeta new_meta = input_vector_meta_;
  if (reformer_ != nullptr) {
    if (reformer_->transform(sparse_vector.count, indices, values,
                             input_vector_meta_,
                             &converted_sparse_values_buffer, &new_meta) != 0) {
      LOG_ERROR("Failed to transform vector");
      return core::IndexError_Runtime;
    }
    values = converted_sparse_values_buffer.data();
  }

  if (search_param->bf_pks != nullptr) {
    if (streamer_->search_bf_by_p_keys_impl(
            sparse_vector.count, indices, values,
            std::vector<std::vector<uint64_t>>{*search_param->bf_pks}, new_meta,
            context) != 0) {
      LOG_ERROR("Failed to search_bf_by_p_keys_impl vector");
      return core::IndexError_Runtime;
    }
  } else if (search_param->is_linear) {
    if (streamer_->search_bf_impl(sparse_vector.count, indices, values,
                                  new_meta, context) != 0) {
      LOG_ERROR("Failed to search vector");
      return core::IndexError_Runtime;
    }
  } else {
    if (streamer_->search_impl(sparse_vector.count, indices, values, new_meta,
                               context) != 0) {
      LOG_ERROR("Failed to search vector");
      return core::IndexError_Runtime;
    }
  }
  // Retrieve group_by results if applicable
  const bool has_group_by = has_group_by_search(search_param);
  if (has_group_by) {
    auto *group_result = context->mutable_group_result();
    if (group_result == nullptr) {
      LOG_ERROR("Failed to retrieve group_by result");
      return core::IndexError_Runtime;
    }
    result->group_doc_list_ = std::move(*group_result);
  } else {
    result->doc_list_ = std::move(context->result());
  }

  if (metric_ != nullptr && metric_->support_normalize()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          metric_->normalize(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        metric_->normalize(doc.mutable_score());
      }
    }
  } else if (turbo_quantizer_ != nullptr &&
             turbo_quantizer_->support_score_normalization()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          turbo_quantizer_->normalize_score(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        turbo_quantizer_->normalize_score(doc.mutable_score());
      }
    }
  }
  if (reformer_) {
    // TODO: no need to call reformer_->normalize() when sparse?
    if (context->fetch_vector() && reformer_->need_revert()) {
      int revert_err = 0;
      auto revert_one = [&](const core::IndexDocument &doc,
                            std::vector<std::string> *out) {
        if (revert_err) return;
        auto &result_doc = doc.sparse_doc();
        std::string reverted_sparse_values;
        reverted_sparse_values.resize(result_doc.sparse_count() *
                                      input_vector_meta_.unit_size());
        if (reformer_->revert(result_doc.sparse_count(),
                              reinterpret_cast<const uint32_t *>(
                                  result_doc.sparse_indices().data()),
                              reinterpret_cast<const void *>(
                                  result_doc.sparse_values().data()),
                              new_meta, &reverted_sparse_values) != 0) {
          LOG_ERROR("Failed to revert sparse vector");
          revert_err = core::IndexError_Runtime;
          return;
        }
        out->push_back(std::move(reverted_sparse_values));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(doc, &out);
        }
      };
      if (has_group_by) {
        result->group_reverted_sparse_values_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_sparse_values;
          revert_docs(*group.mutable_docs(), group_sparse_values);
          result->group_reverted_sparse_values_list_.push_back(
              std::move(group_sparse_values));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_sparse_values_list_);
      }
      if (revert_err) return revert_err;
    }
  }
  return 0;
}


int Index::validate_merge_sources(const std::vector<Pointer> &indexes) const {
  for (const auto &source : indexes) {
    if (!source) return core::IndexError_InvalidArgument;
    if (!source->is_provider_ready()) return core::IndexError_NoReady;

    const auto streamer = source->index_searcher();
    if (!streamer) return core::IndexError_NoReady;
    const auto &param = source->param_;
    // Batch indexes record their key mode in the persisted metadata.
    if ((!source->requires_trained_reader() && param.use_id_map) ||
        streamer->meta().attributes().get_as_bool(core::kExternalVectorKeys) ||
        (param.index_type == IndexType::kFlat && param.use_external_vector)) {
      return core::IndexError_Unsupported;
    }
    const auto &source_meta = source->input_vector_meta_;
    if (source->is_sparse_ != is_sparse_ ||
        source_meta.data_type() != input_vector_meta_.data_type() ||
        source_meta.dimension() != input_vector_meta_.dimension()) {
      return core::IndexError_Mismatch;
    }
  }
  return 0;
}

int Index::merge(const std::vector<Index::Pointer> &indexes,
                 const IndexFilter &filter, const MergeOptions &options) try {
  if (!is_open_ || is_read_only_) {
    LOG_ERROR("Cannot merge into an index that is closed or read-only");
    return core::IndexError_Runtime;
  }
  if (indexes.empty()) {
    return core::IndexError_Success;
  }
  if (!builder_ && param_.use_id_map) return core::IndexError_Unsupported;
  // External Flat providers contain IDs only; merge has no bound source.
  if (param_.index_type == IndexType::kFlat && param_.use_external_vector) {
    return core::IndexError_Unsupported;
  }
  const int source_status = validate_merge_sources(indexes);
  if (source_status != 0) return source_status;
  const auto cancelled = [&] {
    return options.stop_flag &&
           options.stop_flag->load(std::memory_order_relaxed);
  };
  if (cancelled()) return core::IndexError_Canceled;
  std::vector<core::IndexStreamer::Pointer> source_streamers;
  source_streamers.reserve(indexes.size());
  for (const auto &index : indexes) {
    auto source = index->index_searcher();
    // HNSW RaBitQ stores search codes. Only its NULL slots can be merged
    // without the original Flat source.
    const bool hnsw_rabitq = index->param_.index_type == IndexType::kHNSWRabitq;
    if (hnsw_rabitq || index->has_untrained_streamer_converter()) {
      uint32_t slots;
      const int ret =
          read_empty_slot_count(source->create_provider(), &slots,
                                hnsw_rabitq ? core::IndexError_Unsupported
                                            : core::IndexError_Mismatch);
      if (ret != 0) return ret;
      // An all-NULL source describes the original layout of its field.
      source = std::make_shared<EmptyBuilder>(
          IndexMeta(index->input_vector_meta_.data_type(),
                    index->input_vector_meta_.dimension()),
          slots);
    }
    source_streamers.push_back(std::move(source));
  }
  auto reducer = std::make_shared<core::MixedStreamerReducer>();

  if (options.write_concurrency == 0) {
    LOG_ERROR("Write concurrency must be greater than 0");
    return core::IndexError_InvalidArgument;
  }
  // must declare here to ensure its lifespan can cover reducer->reduce()
  std::unique_ptr<ailego::ThreadPool> local_thread_pool = nullptr;
  uint32_t effective_write_concurrency = options.write_concurrency;
  if (options.pool != nullptr) {
    reducer->set_thread_pool(options.pool);
    effective_write_concurrency =
        std::min<uint32_t>(effective_write_concurrency, options.pool->count());
  } else {
    local_thread_pool =
        std::make_unique<ailego::ThreadPool>(options.write_concurrency, false);
    reducer->set_thread_pool(local_thread_pool.get());
    effective_write_concurrency =
        static_cast<uint32_t>(local_thread_pool->count());
  }

  reducer->set_stop_flag(options.stop_flag);
  const bool allow_deferred_dump = allow_deferred_dump_reads();
  const bool is_buffer_pool_storage =
      storage_ && (storage_->name() == "BufferStorage" ||
                   storage_->name() == "BufferReadStorage");
  const bool memory_budget_enabled =
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  const bool budget_build_input =
      is_buffer_pool_storage && memory_budget_enabled;
  const bool prefer_ordinal_input = allow_deferred_dump && budget_build_input;
  const bool budget_materialized_input =
      !allow_deferred_dump && budget_build_input;
  ailego::Params reducer_params;
  reducer_params.set(
      core::PARAM_MIXED_STREAMER_REDUCER_ALLOW_DEFERRED_DUMP_READS,
      allow_deferred_dump);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_BUDGET_BUILD_INPUT,
                     budget_build_input);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_PREFER_ORDINAL_INPUT,
                     prefer_ordinal_input);
  reducer_params.set(
      core::PARAM_MIXED_STREAMER_REDUCER_BUDGET_MATERIALIZED_INPUT,
      budget_materialized_input);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_ENABLE_PK_REWRITE,
                     true);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS,
                     effective_write_concurrency);
  if (reducer->init(reducer_params) != 0) {
    LOG_ERROR("Failed to init reducer");
    return core::IndexError_Runtime;
  }
  // A new batch merge replaces collected vectors. A prefix made only of
  // reserved rows is also a valid starting span.
  const bool replaces_collected_vectors = builder_ && get_vector_count() != 0;
  const uint32_t output_base =
      replaces_collected_vectors ? 0 : get_slot_count();
  reducer->set_document_slots(output_base);
  if (pending_quantizer_training_ ||
      (converter_ != nullptr && reformer_ == nullptr)) {
    std::vector<core::MergedProviderIndexHolder::Source> sources;
    sources.reserve(indexes.size());
    for (size_t i = 0; i < indexes.size(); ++i) {
      const auto &index = indexes[i];
      const auto &source = source_streamers[i];
      auto provider = source->create_provider();
      if (!provider ||
          (!index->reformer_ && !index->turbo_quantizer_ &&
           (provider->data_type() != input_vector_meta_.data_type() ||
            provider->dimension() != input_vector_meta_.dimension() ||
            provider->element_size() != input_vector_meta_.element_size()))) {
        LOG_ERROR("Merge-source vector type mismatch");
        return core::IndexError_Mismatch;
      }
      // Preserve the stored layout, including packed dimensions and norm tails.
      const auto &meta = source->meta();
      core::IndexQueryMeta stored_meta{
          meta.meta_type(),
          provider->data_type(),
          meta.unit_size(),
          static_cast<uint32_t>(provider->dimension()),
          index->turbo_quantizer_
              ? static_cast<uint32_t>(index->turbo_quantizer_->type())
              : 0,
          meta.extra_meta_size()};
      const bool slots_only = index->has_only_empty_slots();
      auto &input = sources.emplace_back();
      input.owner = source;
      input.session_active = index->open_session_;
      input.provider_meta = std::move(stored_meta);
      if (!slots_only) {
        input.reformer = index->reformer_;
        input.quantizer = index->turbo_quantizer_;
        input.need_revert = input.reformer || input.quantizer;
      }
    }
    auto holder = std::make_shared<core::MergedProviderIndexHolder>(
        input_vector_meta_, std::move(sources), ailego::MemoryReservation{},
        prefer_ordinal_input, budget_build_input, output_base);
    int init_ret = holder->init(filter, options.stop_flag);
    AILEGO_DEFER([&] { holder->set_stop_flag(nullptr); });
    if (cancelled()) return core::IndexError_Canceled;
    if (init_ret != 0) return init_ret;
    reducer->set_merged_holder(holder);
    if (holder->count() == 0) {
      if (replaces_collected_vectors) return core::IndexError_Unsupported;
      if ((builder_ || pending_quantizer_training_) &&
          holder->slot_count() != 0)
        return persist_empty_builder(holder->slot_count());
      if (has_untrained_streamer_converter() && holder->slot_count() != 0) {
        int ret = streamer_->reserve_slots(holder->slot_count());
        if (ret == 0) is_trained_ = true;
        return ret;
      }
      LOG_ERROR("No vectors available to train quantization");
      return core::IndexError_InvalidArgument;
    }
    int ret = pending_quantizer_training_ ? turbo_quantizer_->train(holder)
                                          : converter_->train(holder);
    if (cancelled()) return core::IndexError_Canceled;
    if (holder->status() != 0) return holder->status();
    if (ret != 0) {
      LOG_ERROR("Failed to train quantization from merge sources");
      return ret;
    }
    if (pending_quantizer_training_) {
      // Training may change the code layout. Persist the codebook before any
      // graph nodes are inserted, using the normal streamer open path.
      proxima_index_meta_ = turbo_quantizer_->meta();
      streamer_vector_meta_.set_meta(
          proxima_index_meta_.data_type(), proxima_index_meta_.dimension(),
          static_cast<uint32_t>(turbo_quantizer_->type()),
          proxima_index_meta_.extra_meta_size());
      auto params = proxima_index_params_;
      if (empty_builder_)
        params.set(core::PARAM_HNSW_STREAMER_INITIAL_EMPTY_SLOTS,
                   get_slot_count());
      ret = streamer_->init(proxima_index_meta_, params, turbo_quantizer_);
      if (ret != 0) return ret;
      ret = streamer_->open(storage_);
      if (ret != 0) return ret;
      empty_builder_.reset();
      pending_quantizer_training_ = false;
    } else {
      ret = CreateReformerFromConverterMeta(converter_, &proxima_index_meta_,
                                            &streamer_vector_meta_, &reformer_);
      if (ret != 0) return ret;
      streamer_->merge_trained_meta(proxima_index_meta_);
    }
  }
  if (reducer->set_target_streamer_wiht_info(builder_, streamer_, converter_,
                                             reformer_, input_vector_meta_,
                                             turbo_quantizer_) != 0) {
    LOG_ERROR("Failed to set target streamer");
    return core::IndexError_Runtime;
  }

  for (size_t i = 0; i < indexes.size(); ++i) {
    const auto &index = indexes[i];
    const bool slots_only = index->has_only_empty_slots();
    if (const int ret = reducer->feed_streamer_with_reformer_session(
            source_streamers[i], slots_only ? nullptr : index->reformer_,
            slots_only ? nullptr : index->turbo_quantizer_,
            index->open_session_);
        ret != 0) {
      LOG_ERROR("Failed to feed streamer");
      return ret;
    }
  }
  if (builder_) {
    int ret = reducer->plan_builder_merge(filter);
    if (cancelled()) return core::IndexError_Canceled;
    if (ret != 0) return ret;
    const auto &holder = reducer->merged_holder();
    if (holder->count() == 0) {
      if (replaces_collected_vectors) return core::IndexError_Unsupported;
      if (holder->slot_count() != 0)
        return persist_empty_builder(holder->slot_count());
    }
  }
  int ret = reducer->reduce(filter);
  if (cancelled()) return core::IndexError_Canceled;
  if (ret != 0) return ret;
  is_trained_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::_get_coarse_search_topk(
    const BaseIndexQueryParam::Pointer &search_param) {
  float scale_factor = search_param->refiner_param->scale_factor_;
  if (!std::isfinite(scale_factor) || scale_factor < 0) {
    LOG_ERROR("Invalid refine scale factor or candidate count");
    return core::IndexError_InvalidArgument;
  }
  if (scale_factor == 0) {
    scale_factor = 1;
  } else if (scale_factor < 1.0f) {
    LOG_WARN("Refine scale factor %f is less than 1, using 1 instead",
             scale_factor);
    scale_factor = 1;
  }
  const float count = std::floor(search_param->topk * scale_factor);
  if (!std::isfinite(count) ||
      static_cast<double>(count) > (std::numeric_limits<int>::max)()) {
    LOG_ERROR("Invalid refine scale factor or candidate count");
    return core::IndexError_InvalidArgument;
  }
  return static_cast<int>(count);
}

// Set or clear group-by state on a pooled context before each search.
//
// Set group-by state before topk so contexts can derive the effective candidate
// count from the active group parameters. This order also ensures pooled
// contexts restore the ordinary topk after stale group-by state is cleared.
void Index::_set_group_by_on_context(
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  if (search_param->group_by_param && search_param->group_by_param->group_by) {
    context->set_group_by(search_param->group_by_param->group_by);
    context->set_group_params(search_param->group_by_param->group_count,
                              search_param->group_by_param->group_topk);
  } else {
    context->set_group_params(0, 0);
    context->reset_group_by();
  }
}

std::string Index::get_metric_name(MetricType metric_type, bool is_sparse) {
  if (is_sparse) {
    switch (metric_type) {
      case MetricType::kInnerProduct:
        return "InnerProductSparse";
      case MetricType::kMIPSL2sq:
        return "MipsSquaredEuclideanSparse";
      default:
        return "";
    }
  } else {
    switch (metric_type) {
      case MetricType::kL2sq:
        return "SquaredEuclidean";
      case MetricType::kInnerProduct:
        return "InnerProduct";
      case MetricType::kCosine:
        return "Cosine";
      case MetricType::kMIPSL2sq:
        return "MipsSquaredEuclidean";
      default:
        return "";
    }
  }
}

}  // namespace zvec::core_interface
