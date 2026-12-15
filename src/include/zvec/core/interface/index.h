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

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_context.h>
#include <zvec/core/framework/index_converter.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_filter.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_metric.h>
#include <zvec/core/framework/index_reducer.h>
#include <zvec/core/framework/index_reformer.h>
#include <zvec/core/framework/index_searcher.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/interface/index_param.h>
#include <zvec/core/interface/vector_source.h>
#include <zvec/export.h>
#include "zvec/core/framework/index_provider.h"

namespace zvec::turbo {
class Quantizer;
}  // namespace zvec::turbo

namespace zvec::core_interface {

class BufferedInput;

class ZVEC_CORE_API IndexFactory;

struct DenseVector {
  const void *data;
  // core::IndexQueryMeta meta;
  // DenseVector(void *data) : data(data) {
  //   meta.set_meta_type(core::IndexMeta::MetaType::MT_DENSE);
  // };
};

struct SparseVector {
  uint32_t count;
  const void *indices;
  const void *values;

  const uint32_t *get_indices() const {
    return reinterpret_cast<const uint32_t *>(indices);
  }

  template <typename T = void>
  const T *get_values() const {
    return reinterpret_cast<const T *>(values);
  }
};

// A missing vector still allocates its document ID. Zero-valued dense
// vectors and sparse vectors with zero nonzero elements remain real vectors.
struct NullVector {};

struct VectorData {
  std::variant<DenseVector, SparseVector, NullVector> vector;

  // DenseVector dense_vector;
  // SparseVector sparse_vector;
};

// Used to pass mutable vectors
struct DenseVectorBuffer {
  std::string data;  // use string to manage memory
};

struct SparseVectorBuffer {
  uint32_t count;
  std::string indices;
  std::string values;

  uint32_t *get_indices() {
    return reinterpret_cast<uint32_t *>(indices.data());
  }

  template <typename T = void>
  T *get_values() {
    return reinterpret_cast<T *>(values.data());
  }
};

struct VectorDataBuffer {
  std::variant<DenseVectorBuffer, SparseVectorBuffer> vector_buffer;
};


struct SearchResult {
  core::IndexDocumentList doc_list_;
  core::IndexGroupDocumentList group_doc_list_;
  // use string to manage memory
  std::vector<std::string> reverted_vector_list_{};
  std::vector<std::string> reverted_sparse_values_list_{};
  // Grouped reverted values, aligned with group_doc_list_.
  std::vector<std::vector<std::string>> group_reverted_vector_list_{};
  std::vector<std::vector<std::string>> group_reverted_sparse_values_list_{};
};

class ZVEC_CORE_API Index {
 public:
  typedef std::shared_ptr<Index> Pointer;
  virtual ~Index();

  // Open an index file. On index types that support reopening an active
  // instance (FlatIndex, HNSWIndex), the live reader and its open session stay
  // intact until the replacement opens cleanly, which requires descriptor
  // headroom for the candidate handle; callers at a hard FD limit can call
  // close() before open().
  virtual int open(const std::string &file_path,
                   StorageOptions storage_options);
  int close();
  int flush();
  // virtual int serialize(const std::string &file_path);
  // virtual int deserialize(const std::string &file_path);

  // // TODO: use holder
  // virtual int build() = 0;
  virtual int train();

  // The filter receives document IDs in concatenated source order. Key-mapped
  // streamers cannot be merged as document rows.
  // Merge source indexes into this index.
  // Source borrowing contract for deferred-dump indexes (IVF, DiskANN): every
  // source must stay unmodified in the same open session from merge() until
  // publication completes (including across train() retries after a failed
  // dump) or the target is closed. Explicitly closing a source or successfully
  // reopening it invalidates its session and rejects deferred reads; count or
  // layout changes fail with IndexError_Mismatch. A failed open() preserves
  // the existing readable session, and dropping the caller's Index::Pointer
  // without closing leaves the borrowed streamer resources alive until the
  // pending merge finishes or is abandoned.
  virtual int merge(const std::vector<Index::Pointer> &indexes,
                    const IndexFilter &filter,
                    const MergeOptions &options = {});
  // TODO: static reduce

  // Write a document row, including a NULL reservation. Writable streamers
  // require use_id_map=false for positional writes.
  virtual int add(const VectorData &vector, uint32_t doc_id);

  virtual int fetch(const uint32_t doc_id,
                    VectorDataBuffer *vector_data_buffer);
  virtual int search(const VectorData &query,
                     const BaseIndexQueryParam::Pointer &search_param,
                     SearchResult *result);

  // Advanced dense ANN API for latency-sensitive callers. Writes sorted keys
  // and optional public scores into caller-owned storage. The common ANN path
  // avoids SearchResult materialization; constrained modes reuse search().
  // Sparse and group-by searches are unsupported. Passing nullptr for
  // output_scores keeps the ID-only path. Output buffers must hold at least
  // search_param->topk elements.
  int search_internal_ids(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          int64_t *output_ids, float *output_scores);

  virtual int add_with_source(const VectorData &vector, uint32_t doc_id,
                              const core::VectorSource &src);
  virtual int search_with_source(
      const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
      const core::VectorSource &src, SearchResult *result);

  virtual BaseIndexParam::Pointer get_param() const;

  virtual bool is_trained() const;

  bool is_dirty() const;

  // Exclusive document ID upper bound, including empty slots. Neither count
  // is a live-document count; get_vector_count() counts actual stored values.
  uint32_t get_doc_count() const;
  virtual uint32_t get_slot_count() const;
  virtual uint32_t get_vector_count() const;

  core::IndexStreamer::Pointer index_searcher();

  core::IndexProvider::Pointer create_index_provider() const;

  static std::string get_metric_name(MetricType metric_type, bool is_sparse);

  static bool is_group_by_unsupported_index(IndexType index_type) {
    return index_type == IndexType::kIVF || index_type == IndexType::kDiskAnn ||
           index_type == IndexType::kVamana;
  }

 protected:
  int _sparse_fetch(const uint32_t doc_id,
                    VectorDataBuffer *vector_data_buffer);
  virtual int _dense_fetch(const uint32_t doc_id,
                           VectorDataBuffer *vector_data_buffer);
  int _decode_dense_vector(const void *vector,
                           VectorDataBuffer *vector_data_buffer);

  int _sparse_add(const VectorData &vector, const uint32_t doc_id,
                  core::IndexContext::Pointer &context);
  int _dense_add(const VectorData &vector, const uint32_t doc_id,
                 core::IndexContext::Pointer &context);
  int _sparse_search(const VectorData &query,
                     const BaseIndexQueryParam::Pointer &search_param,
                     SearchResult *result,
                     core::IndexContext::Pointer &context);
  virtual int _dense_search(const VectorData &query,
                            const BaseIndexQueryParam::Pointer &search_param,
                            SearchResult *result,
                            core::IndexContext::Pointer &context);
  int _prepare_dense_query(const VectorData &query, std::string *query_storage,
                           const void **prepared_query,
                           core::IndexQueryMeta *prepared_meta);
  int _execute_dense_search(const void *query,
                            const core::IndexQueryMeta &query_meta,
                            const BaseIndexQueryParam::Pointer &search_param,
                            core::IndexContext::Pointer &context,
                            std::vector<uint64_t> *candidate_keys = nullptr);
  template <typename Id>
  int _normalize_buffer_scores(const VectorData &query, const Id *ids,
                               float *scores, size_t count, bool process_rss);
  int _search_refine_internal_ids(
      const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
      int64_t *output_ids, float *output_scores);
  virtual int _collect_dense_result(
      const VectorData &query, const core::IndexQueryMeta &query_meta,
      const BaseIndexQueryParam::Pointer &search_param, SearchResult *result,
      core::IndexContext::Pointer &context);
  int _refine_dense_candidates(const VectorData &query,
                               const BaseIndexQueryParam::Pointer &search_param,
                               const std::vector<std::vector<uint64_t>> &keys,
                               SearchResult *result);
  virtual int _prepare_for_search(
      const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
      core::IndexContext::Pointer &context) = 0;
  virtual int _get_coarse_search_topk(
      const BaseIndexQueryParam::Pointer &search_param);

  //! Helper: set group_by on context from the query param (common for all
  //! index types). Call this before set_topk() when topk depends on group
  //! state.
  static void _set_group_by_on_context(
      const BaseIndexQueryParam::Pointer &search_param,
      core::IndexContext::Pointer &context);

 protected:
  friend class IndexFactory;
  Index() = default;
  int init(const BaseIndexParam &param);
  int prepare_reopen(const BaseIndexParam &configured);
  int validate_merge_sources(const std::vector<Pointer> &indexes) const;


 protected:
  int parse_metric_name(const BaseIndexParam &param);
  int create_and_init_metric(const BaseIndexParam &param);
  virtual int create_and_init_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param);
  int init_pq_quantizer(const QuantizerParam &param,
                        const BaseIndexParam &index_param,
                        std::shared_ptr<turbo::Quantizer> *quantizer);
  int init_converter_reformer(const std::string &converter_name,
                              const ailego::Params &converter_params = {});
  virtual int create_and_init_streamer(const BaseIndexParam &param) = 0;

  //! Adjust the pipeline after storage opens, before the streamer reads it.
  virtual int prepare_streamer_open(const StorageOptions & /*options*/) {
    return 0;
  }

 protected:
  bool has_untrained_streamer_converter() const {
    return !builder_ && converter_ && !reformer_;
  }
  core::IndexStreamer::Pointer current_empty_builder() const {
    return pending_quantizer_training_ ? std::atomic_load(&empty_builder_)
                                       : empty_builder_;
  }
  bool has_only_empty_slots() const {
    return current_empty_builder() ||
           (untrained_streamer_is_empty_ && has_untrained_streamer_converter());
  }
  static int read_empty_slot_count(const core::IndexProvider::Pointer &provider,
                                   uint32_t *slots);
  int add_null(uint32_t doc_id);
  int open_empty_builder(const core::IndexStorage::Pointer &storage);
  int persist_empty_builder(uint32_t slots);

  std::string file_path_;
  core::IndexStreamer::Pointer empty_builder_;
  std::mutex pending_slot_mutex_;

  bool init_context();
  core::IndexContext::Pointer &acquire_context();

  class QueryContext {
   public:
    explicit QueryContext(Index &index);
    ~QueryContext();
    QueryContext(const QueryContext &) = delete;
    QueryContext &operator=(const QueryContext &) = delete;

    core::IndexContext::Pointer &get() {
      return *context_;
    }
    int status() const {
      return status_;
    }
    void keep_on_success(int status) {
      reusable_ = status == 0;
    }

   private:
    Index &index_;
    core::IndexContext::Pointer diskann_;
    core::IndexContext::Pointer *context_{&diskann_};
    int status_{core::IndexError_Runtime};
    bool reusable_{false};
  };

 private:
  bool restore_before_open_{false};

  struct DiskAnnContextRegistry;
  struct ThreadDiskAnnContexts;
  static ThreadDiskAnnContexts &thread_diskann_contexts();
  std::shared_ptr<DiskAnnContextRegistry> diskann_contexts_;

 protected:
  int reset_build_pipeline(const BaseIndexParam &param);
  virtual void release_build_input() {}
  int open_with_session(const std::string &file_path,
                        StorageOptions storage_options,
                        std::shared_ptr<std::atomic<bool>> next_session);
  int flush_if_reopening_same_file(const std::string &file_path);
  static int allocate_open_session(
      std::shared_ptr<std::atomic<bool>> *out) noexcept;
  void commit_open_session(
      std::shared_ptr<std::atomic<bool>> next_session) noexcept;
  void end_open_session() noexcept;

  // Reinitialize after abandoning a build or cleaning up the
  // dedicated IVF RaBitQ streamer.
  template <typename Param>
  int restore_build_pipeline(const Param &param, bool *restored = nullptr) {
    if (restored) *restored = false;
    if (!restore_before_open_) return 0;
    const Param config(param);
    const int ret = reset_build_pipeline(config);
    if (ret == 0) {
      restore_before_open_ = false;
      if (restored) *restored = true;
    }
    return ret;
  }

  bool requires_trained_reader() const noexcept {
    return param_.index_type == IndexType::kIVF ||
           param_.index_type == IndexType::kDiskAnn ||
           param_.index_type == IndexType::kIVFRabitq;
  }

  virtual bool allow_deferred_dump_reads() const {
    return true;
  }

  bool is_provider_ready() const noexcept {
    if (!is_open_) return false;
    if (current_empty_builder()) return true;
    if (!streamer_ || pending_quantizer_training_) {
      return false;
    }
    if (!is_trained_ && (requires_trained_reader() || buffered_input_ ||
                         dumped_counts_.has_value())) {
      return false;
    }
    return true;
  }

  bool is_trained_{false};
  // Trained streaming quantizers open their empty target after merge training.
  bool pending_quantizer_training_{false};
  // Established at open. A missing decoder alone says nothing about live rows.
  bool untrained_streamer_is_empty_{false};
  bool uses_external_keys_{false};
  // Live vectors accepted into the in-memory build input.
  std::atomic<uint32_t> doc_cache_count_{0};
  struct DumpedCounts {
    uint32_t slots;
    uint32_t vectors;
  };
  // Retain the published counts until the output reader has reopened.
  std::optional<DumpedCounts> dumped_counts_{};

  using DocCacheEntry =
      std::pair<uint64_t,
                std::basic_string<char, std::char_traits<char>,
                                  ailego::ConditionalBudgetedAllocator<char>>>;
  using DocCache = ailego::ConditionalBudgetedVector<DocCacheEntry>;

  BaseIndexParam param_;
  ailego::Params proxima_index_params_{};
  core::IndexMeta proxima_index_meta_{};  // IndexQueryMeta + other index config
  core::IndexQueryMeta input_vector_meta_;     // input
  core::IndexQueryMeta streamer_vector_meta_;  // after reformer.convert()

  core::IndexBuilder::Pointer builder_{};
  core::IndexStreamer::Pointer streamer_{};
  core::IndexReformer::Pointer reformer_{};
  core::IndexConverter::Pointer converter_{};  // for build()
  core::IndexMetric::Pointer metric_{};        // legacy distance/score path
  // Quantizes records and queries and computes distances through turbo SIMD
  // kernels. When set, converter_/reformer_/metric_ stay null.
  std::shared_ptr<turbo::Quantizer> turbo_quantizer_{};

  size_t context_index_{std::numeric_limits<size_t>::max()};
  core::IndexStorage::Pointer storage_{};
  // Active for the lifetime of one open() session; invalidated on explicit
  // close() or a successful open() switch so deferred merge dumps reject stale
  // or closed sources without breaking failed reopen attempts or caller handle
  // release.
  std::shared_ptr<std::atomic<bool>> open_session_{};
  ailego::File::Identity open_file_identity_{};
  // Direct add() inputs are owned by the target pending a successful build.
  std::shared_ptr<BufferedInput> buffered_input_{};
  core::IndexHolder::Pointer holder_{};

  bool is_open_{false};
  bool is_sparse_{false};
  bool is_huge_page_{false};
  bool is_read_only_{false};
};


class ZVEC_CORE_API FlatIndex : public Index {
 public:
  FlatIndex() = default;

  // External Flat supports raw row-major FP32 L2/IP. Register IDs after
  // writing the source; vector bytes and subsequent updates stay in the source.
  // Re-registering an ID succeeds without adding an entry or increasing
  // added_count.
  // doc_id is the source ID with either use_id_map setting.
  int add_with_source(const VectorData &vector, uint32_t doc_id,
                      const core::VectorSource &src) override;
  // Full scans prefer the source iterator, intersecting its visible IDs with
  // registered IDs and the request filter. Without an iterator, registered IDs
  // are filtered and read through get_vectors(), as in candidate searches.
  // Bind the source, scan and filter to one stable snapshot.
  // With fetch_vector, returned pointers borrow source memory;
  // keep that memory valid while using the results, as with external HNSW.
  // External Flat does not support group-by or acting as either the coarse or
  // reference index for refinement.
  int search_with_source(const VectorData &query,
                         const BaseIndexQueryParam::Pointer &search_param,
                         const core::VectorSource &src,
                         SearchResult *result) override;
  // FlatIndex(const FlatIndexParam &param) : param_(param) {}
  // FlatIndex(FlatIndexParam &&param) : param(std::move(param)) {}

  //! Open the index. A persisted legacy layout (created before the turbo
  //! quantizers, i.e. no quantizer attachment in the stored meta) falls
  //! back to the converter/reformer pipeline for compatibility. Turbo indexes
  //! restore their persisted encoding options for queries and inserts.
  int open(const std::string &file_path,
           StorageOptions storage_options) override;

 protected:
  int create_and_init_streamer(const BaseIndexParam &param) override;

  int create_and_init_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;

 private:
  int prepare_streamer_open(const StorageOptions &options) override;

  //! Initialize the selected quantizer and synchronize encoding metadata.
  int create_and_init_turbo_quantizer(const std::string &name,
                                      const ailego::Params &params);

  //! Rebuild the legacy converter/reformer/metric/streamer pipeline,
  //! dropping the turbo quantizer.
  int fallback_to_legacy_pipeline();

  //! Create the legacy converter/reformer for combinations the turbo
  //! quantizers cannot express (including the flat storage_data_type
  //! converters).
  int create_and_init_legacy_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param);

  int bind_vector_source(const core::VectorSource &source,
                         core::IndexContext::Pointer &context);

  FlatIndexParam param_{};
};

class ZVEC_CORE_API IVFIndex : public Index {
 public:
  uint32_t get_slot_count() const override;
  uint32_t get_vector_count() const override;

  IVFIndex() = default;

 protected:
  void release_build_input() override {
    DocCache(doc_cache_.get_allocator()).swap(doc_cache_);
    doc_cache_count_.store(0, std::memory_order_release);
  }

  bool allow_deferred_dump_reads() const override;

  int create_and_init_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param) override;
  int create_and_init_streamer(const BaseIndexParam &param) override;

  int _collect_dense_result(const VectorData &query,
                            const core::IndexQueryMeta &query_meta,
                            const BaseIndexQueryParam::Pointer &search_param,
                            SearchResult *result,
                            core::IndexContext::Pointer &context) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;

  int add(const VectorData &vector, uint32_t doc_id) override;

  int train() override;

  int open(const std::string &file_path,
           StorageOptions storage_options) override;

  int _dense_fetch(const uint32_t doc_id,
                   VectorDataBuffer *vector_data_buffer) override;
  int merge(const std::vector<Index::Pointer> &indexes,
            const IndexFilter &filter, const MergeOptions &options) override;
  int generate_holder();

 private:
  int load_streamer(const core::IndexStorage::Pointer &storage);

  std::shared_ptr<zvec::turbo::Quantizer> ivf_quantizer_{};

  enum class BuildStage { kCollecting, kTrained, kBuilt, kDumped };

  int reset_builder();
  int dump_and_open();

  BuildStage build_stage_{BuildStage::kCollecting};
  IVFIndexParam param_{};
  mutable std::mutex mutex_{};
  DocCache doc_cache_{DocCache::allocator_type{false}};
};


class ZVEC_CORE_API HNSWIndex : public Index {
 public:
  HNSWIndex() = default;

  int open(const std::string &file_path,
           StorageOptions storage_options) override;
  int merge(const std::vector<Index::Pointer> &indexes,
            const IndexFilter &filter,
            const MergeOptions &options = {}) override;

  //! Retrieve the storage mode of the underlying HNSW streamer entity.
  //! Returns a string among {"mmap", "buffer_pool", "contiguous", "external"}.
  //! Intended for introspection and debug/testing usage. Returns empty
  //! string when the streamer has not been initialized or is of an
  //! unexpected type (e.g. the sparse branch).
  std::string storage_mode() const;

  int add_with_source(const VectorData &vector, uint32_t doc_id,
                      const core::VectorSource &src) override;
  int search_with_source(const VectorData &query,
                         const BaseIndexQueryParam::Pointer &search_param,
                         const core::VectorSource &src,
                         SearchResult *result) override;

 protected:
  int create_and_init_streamer(const BaseIndexParam &param) override;

  int create_and_init_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;
  int _get_coarse_search_topk(
      const BaseIndexQueryParam::Pointer &search_param) override;

 private:
  int prepare_streamer_open(const StorageOptions &options) override;

  HNSWIndexParam param_{};
  bool use_legacy_pipeline_{false};
  StorageOptions storage_options_{};
};

class ZVEC_CORE_API VamanaIndex : public Index {
 public:
  VamanaIndex() = default;
  int open(const std::string &file_path, StorageOptions options) override {
    int ret = prepare_reopen(param_);
    return ret == 0 ? Index::open(file_path, options) : ret;
  }

  int merge(const std::vector<Index::Pointer> &indexes,
            const IndexFilter &filter,
            const MergeOptions &options = {}) override;

 protected:
  int create_and_init_streamer(const BaseIndexParam &param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;
  int _get_coarse_search_topk(
      const BaseIndexQueryParam::Pointer &search_param) override;

 private:
  VamanaIndexParam param_{};
};

class ZVEC_CORE_API HNSWRabitqIndex : public Index {
 public:
  HNSWRabitqIndex() = default;
  int open(const std::string &file_path, StorageOptions options) override {
    int ret = prepare_reopen(param_);
    return ret == 0 ? Index::open(file_path, options) : ret;
  }

 protected:
  int create_and_init_streamer(const BaseIndexParam &param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;
  int _get_coarse_search_topk(
      const BaseIndexQueryParam::Pointer &search_param) override;

 private:
  HNSWRabitqIndexParam param_{};
};

class ZVEC_CORE_API IVFRabitqIndex : public Index {
 public:
  uint32_t get_slot_count() const override;
  uint32_t get_vector_count() const override;

  IVFRabitqIndex() = default;

 protected:
  void release_build_input() override {
    DocCache(doc_cache_.get_allocator()).swap(doc_cache_);
    doc_cache_count_.store(0, std::memory_order_release);
  }

  int create_and_init_streamer(const BaseIndexParam &param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;

  int add(const VectorData &vector, uint32_t doc_id) override;
  int train() override;
  int open(const std::string &file_path,
           StorageOptions storage_options) override;
  int _dense_fetch(const uint32_t doc_id,
                   VectorDataBuffer *vector_data_buffer) override;
  int merge(const std::vector<Index::Pointer> &indexes,
            const IndexFilter &filter, const MergeOptions &options) override;
  int generate_holder();

 private:
  enum class BuildStage { kCollecting, kTrained, kBuilt, kDumped };
  int reset_builder();
  [[maybe_unused]] BuildStage build_stage_{BuildStage::kCollecting};
  IVFRabitqIndexParam param_{};
  mutable std::mutex mutex_{};
  DocCache doc_cache_{DocCache::allocator_type{false}};
};

class ZVEC_CORE_API DiskAnnIndex : public Index {
 public:
  uint32_t get_slot_count() const override;
  uint32_t get_vector_count() const override;

  DiskAnnIndex() = default;

 protected:
  void release_build_input() override {
    DocCache(doc_cache_.get_allocator()).swap(doc_cache_);
    doc_cache_count_.store(0, std::memory_order_release);
  }

  bool allow_deferred_dump_reads() const override;

  int create_and_init_streamer(const BaseIndexParam &param) override;

  int _prepare_for_search(const VectorData &query,
                          const BaseIndexQueryParam::Pointer &search_param,
                          core::IndexContext::Pointer &context) override;

  int add(const VectorData &vector, uint32_t doc_id) override;

  int train() override;

  int open(const std::string &file_path,
           StorageOptions storage_options) override;

  int _dense_fetch(const uint32_t doc_id,
                   VectorDataBuffer *vector_data_buffer) override;
  int merge(const std::vector<Index::Pointer> &indexes,
            const IndexFilter &filter, const MergeOptions &options) override;
  int generate_holder();

 private:
  enum class BuildStage { kCollecting, kTrained, kBuilt, kDumped };
  int reset_builder();
  int dump_and_open();
  BuildStage build_stage_{BuildStage::kCollecting};
  DiskAnnIndexParam param_{};
  mutable std::mutex mutex_{};
  DocCache doc_cache_{DocCache::allocator_type{false}};
};

}  // namespace zvec::core_interface
