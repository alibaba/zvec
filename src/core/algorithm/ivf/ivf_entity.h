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

#include <string_view>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_framework.h>
#include "ivf_distance_calculator.h"
#include "ivf_index_format.h"
#include "ivf_params.h"

namespace zvec {
namespace core {

class ChunkReadSegment;
struct RangeScan;

/*! IVF Entity
 */
class IVFEntity {
 public:
  typedef std::shared_ptr<IVFEntity> Pointer;

  class IVFReformerWrapper;

  //! Constructor
  IVFEntity() = default;

  //! Destructor
  virtual ~IVFEntity() = default;

  //! Disable them
  IVFEntity(const IVFEntity &) = delete;
  IVFEntity &operator=(const IVFEntity &) = delete;

  //! load the index from container
  virtual int load(const IndexStorage::Pointer &container);

  //! Prepare the posting distance once per query, after centroid selection.
  int bind_query(const void *query, const IndexQueryMeta &qmeta);

  //! Drop the query LUT or packed encoding before the context goes idle.
  void reset_query() {
    query_distance_ = {};
    distance_memory_ = {};
    packed_query_ = {};
    query_encoding_ = {};
  }

  // The transformed batch must survive per-query resets during a fallback.
  void release_idle_workspace() {
    reformer_.reset_workspace(uses_buffer_pool());
    // ScatterBlock::reset() retains the spans and backend workspace.
    scatter_data_ = {};
    decltype(vector_)(vector_.get_allocator()).swap(vector_);
    decltype(scatter_vector_)(scatter_vector_.get_allocator())
        .swap(scatter_vector_);
    decltype(scatter_distances_)(scatter_distances_.get_allocator())
        .swap(scatter_distances_);
  }

  const turbo::DistanceImpl &query_distance() const {
    return query_distance_;
  }

  //! Match the bound posting kernel without changing its layout or arithmetic.
  turbo::ManyToManyDistanceFunc many_distance() const;

  bool column_many_supported() const {
    return !quantizer_ && calculator_ && calculator_->column_many_supported();
  }

  turbo::DistanceImpl column_query(const void *query,
                                   const IndexQueryMeta &qmeta) const {
    return calculator_->column_query(query, qmeta);
  }

  //! Scan one list for queries sharing the same next centroid. Column-major
  //! blocks retain their matrix kernel and do not require a Turbo row kernel.
  int search_many(size_t inverted_list_id,
                  const std::vector<const turbo::DistanceImpl *> &queries,
                  const turbo::ManyToManyDistanceFunc &distance,
                  const std::vector<IndexDocumentHeap *> &heaps,
                  const std::vector<IndexContext::Stats *> &stats,
                  uint32_t *scan_count) const;

  const turbo::Quantizer::Pointer &quantizer() const {
    return quantizer_;
  }

  //! Search selected lists in centroid order with bounded read-ahead.
  int search_lists(const IndexDocumentList &centroids, size_t max_scan_count,
                   const void *query, const IndexFilter &filter,
                   IndexDocumentHeap *heap, IndexContext::Stats *stats) const;

  //! search in inverted list with filter
  int search(size_t inverted_list_id, const void *query,
             const IndexFilter &filter, uint32_t *scan_count,
             IndexDocumentHeap *heap, IndexContext::Stats *context_stats) const;

  //! search in inverted list without filter
  int search(size_t inverted_list_id, const void *query, uint32_t *scan_count,
             IndexDocumentHeap *heap, IndexContext::Stats *context_stats) const;

  //! search all inverted list with filter
  int search(const void *query, const IndexFilter &filter,
             IndexDocumentHeap *heap, IndexContext::Stats *context_stats) const;

  //! search all inverted list without filter
  int search(const void *query, IndexDocumentHeap *heap,
             IndexContext::Stats *context_stats) const;

  //! Score only the requested IDs in this index's posting score space.
  int search_by_keys(const std::vector<uint64_t> &keys,
                     const IndexFilter &filter, IndexDocumentHeap *heap,
                     IndexContext::Stats *stats) const;

  //! Search only the specified primary keys, using posting-space distances.
  int search_by_p_keys(const void *query, const std::vector<uint64_t> &p_keys,
                       const IndexFilter &filter, IndexDocumentHeap *heap,
                       IndexContext::Stats *context_stats) const;

  //! Clone the entity
  virtual IVFEntity::Pointer clone() const;

  //! Clone the entity
  IVFEntity::Pointer clone(const IVFEntity::Pointer &entity) const;

  //! Retrieve the primary keys by local id in heap
  int retrieve_keys(IndexDocumentHeap *heap) const {
    for (auto &it : heap->mutable_container()) {
      IndexStorage::MemoryBlock data;
      const auto *key = get_keys(it.index(), 1, data);
      if (!key) return keys_->read_error();
      if (*key == kInvalidKey) {
        return IndexError_ReadData;
      }
      it.set_key(*key);
    }

    return 0;
  }

  //! Retrieve the total vectors in the index
  size_t vector_count() const {
    return header_.total_vector_count;
  }

  //! Retrieve the inverted list count
  size_t inverted_list_count() const {
    return header_.inverted_list_count;
  }

  //! Retrieve block size of the inverted vector
  size_t inverted_block_size() const {
    return header_.block_size;
  }

  //! Retrieve the vectors count in one block
  size_t block_vector_count() const {
    return header_.block_vector_count;
  }

  //! Retrieve IndexMeta of the inverted index
  const IndexMeta &meta() const {
    return meta_;
  }

  //! True when the backing storage uses the shared BufferPool.
  bool uses_buffer_pool() const noexcept {
    return budget_read_buffers_;
  }

  //! Retrieve a block of vectors
  const void *read_block(size_t inverted_list_id, size_t local_block_id,
                         size_t *vecs_count,
                         IndexStorage::MemoryBlock &data) const {
    if (chunk_reader_) data.reset();
    IndexStorage::MemoryBlock meta_block;
    auto iv_meta = this->inverted_list_meta(inverted_list_id, meta_block);
    if (!iv_meta || local_block_id >= iv_meta->block_count) {
      LOG_ERROR("Failed to read inverted list, listId=%zu blockIdx=%zu",
                inverted_list_id, local_block_id);
      return nullptr;
    }

    size_t block_vecs = header_.block_vector_count;
    *vecs_count = std::min(block_vecs,
                           iv_meta->vector_count - local_block_id * block_vecs);
    ailego_assert_with(*vecs_count <= header_.block_vector_count,
                       "invalid vecs");
    const size_t off = iv_meta->offset + local_block_id * header_.block_size;
    meta_block.reset();
    const size_t size = packed_quantizer_ ? header_.block_size
                                          : *vecs_count * meta_.element_size();
    if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block off=%zu size=%zu", off, size);
      return nullptr;
    }

    return data.data();
  }

  //! Retrieve the inverted list meta; the caller owns its read lifetime.
  const InvertedListMeta *inverted_list_meta(
      size_t inverted_list_id, IndexStorage::MemoryBlock &data) const {
    const size_t size = sizeof(InvertedListMeta);
    const size_t offset = inverted_list_id * size;
    if (inverted_meta_->read(offset, data, size) != size) {
      LOG_ERROR("Failed to read inverted meta, id=%zu, size=%zu",
                inverted_list_id, size);
      return nullptr;
    }

    return static_cast<const InvertedListMeta *>(data.data());
  }

  //! Retrieve consecutive keys; the caller owns their read lifetime.
  const uint64_t *get_keys(size_t id, size_t count,
                           IndexStorage::MemoryBlock &data) const {
    const size_t offset = id * sizeof(uint64_t);
    const size_t size = count * sizeof(uint64_t);
    if (keys_->read(offset, data, size) != size) {
      LOG_ERROR("Failed to read keys, id=%zu, size=%zu", id, size);
      return nullptr;
    }

    return static_cast<const uint64_t *>(data.data());
  }

  //! Retrieve the key by local id
  uint64_t get_key(size_t id, int *status = nullptr) const {
    IndexStorage::MemoryBlock data;
    const auto *key = get_keys(id, 1, data);
    if (!key && status) *status = keys_->read_error();
    return key ? *key : kInvalidKey;
  }

  //! Test whether the sorted-rank to local-id mapping is available.
  bool has_key_order_mapping() const {
    return mapping_ != nullptr;
  }

  //! Fetch a range from the key-order mapping (sorted rank -> local_id).
  //! Explicit copying avoids retaining storage-owned transient pointers.
  int read_key_order_mapping(size_t rank, uint32_t *out, size_t count) const {
    if (!mapping_ || !out || rank >= vector_count() ||
        count > vector_count() - rank)
      return IndexError_OutOfRange;
    const size_t bytes = count * sizeof(uint32_t);
    if (mapping_->fetch(rank * sizeof(uint32_t), out, bytes) != bytes)
      return mapping_->read_error();
    return 0;
  }

  // Packed postings can have a separate, full-precision feature segment.
  size_t result_row_size() const {
    return features_ && vector_count() ? features_->data_size() / vector_count()
                                       : meta_.element_size();
  }

  //! Retrieve vector by local id
  int get_vector(size_t id, IndexStorage::MemoryBlock &block) const;

  //! Retrieve vector by primary key
  int get_vector_by_key(uint64_t key, IndexStorage::MemoryBlock &block) const;

  uint32_t key_to_id(uint64_t key) const;

  //! Transform a query
  int transform(const void *query, const IndexQueryMeta &qmeta,
                const void **out, IndexQueryMeta *ometa) const {
    if (quantizer_) {
      *out = query;
      *ometa = qmeta;
      return 0;
    }
    return reformer_.transform(query, qmeta, out, ometa);
  }

  //! Transform queries
  int transform(const void *query, const IndexQueryMeta &qmeta, uint32_t count,
                const void **out, IndexQueryMeta *ometa) const {
    if (quantizer_) {
      *out = query;
      *ometa = qmeta;
      return 0;
    }
    return reformer_.transform(query, qmeta, count, out, ometa);
  }

  //! Normalize the score in query part
  void normalize(size_t qidx, IndexDocumentHeap *heap) const {
    if (quantizer_) {
      return;
    }
    return reformer_.normalize(qidx, heap);
  }

  //! Retrieve the value for each inverted list to multiply for normalizing
  int inverted_list_normalize_value(size_t id, float *value) const {
    if (quantizer_ || !integer_quantizer_params_) {
      *value = quantizer_ ? 1.0f : norm_value_;
      return 0;
    }
    InvertedIntegerQuantizerParams params;
    if (integer_quantizer_params_->fetch(id * sizeof(params), &params,
                                         sizeof(params)) != sizeof(params)) {
      return integer_quantizer_params_->read_error();
    }
    *value = convert_to_normalize_value(params.scale);
    return 0;
  }

  //! Check whether the feature segment exist
  bool has_orignal_feature() const {
    return !!features_;
  }

  //! Retrieve reformer
  const IVFReformerWrapper &reformer() const {
    return reformer_;
  }

  /*! Index Reformer Wrapper
   *  To transform query in inverted index searching, and normalize the score
   */
  class IVFReformerWrapper {
   public:
    //! Constructor
    IVFReformerWrapper() = default;

    //! Assignment
    IVFReformerWrapper &operator=(const IVFReformerWrapper &wrapper) {
      reformer_ = wrapper.reformer_;
      type_ = wrapper.type_;
      output_element_size_ = wrapper.output_element_size_;
      reciprocal_ = wrapper.reciprocal_;
      return *this;
    }

    void reset_workspace(bool budget) {
      workspace_ = {};
      scales_ = decltype(scales_)(
          ailego::ConditionalBudgetedAllocator<float>(budget));
    }

    //! Initialize
    int init(const IndexMeta &imeta);

    //! Load reformer state (e.g. rotation matrix) from storage
    int load(const IndexStorage::Pointer &storage);

    //! Update
    int update(const IndexMeta &meta);

    //! Transform a query
    int transform(const void *query, const IndexQueryMeta &qmeta,
                  const void **out, IndexQueryMeta *ometa);

    //! Transform queries
    int transform(const void *query, const IndexQueryMeta &qmeta,
                  uint32_t count, const void **out, IndexQueryMeta *ometa);

    //! Convert a record
    virtual int convert(const void *record, const IndexQueryMeta &rmeta,
                        const void **out, IndexQueryMeta *ometa);

    //! Convert records
    virtual int convert(const void *records, const IndexQueryMeta &rmeta,
                        uint32_t count, const void **out,
                        IndexQueryMeta *ometa);

    //! Transform queries
    int transform_gpu(const void *query, const IndexQueryMeta &qmeta,
                      uint32_t count, const void **out, IndexQueryMeta *ometa);

    //! Normalize the score in query part
    void normalize(size_t qidx, IndexDocumentHeap *heap) const;

    //! Normalize the score in query part
    void normalize(size_t qidx, const void *query, const IndexQueryMeta &qmeta,
                   IndexDocumentHeap *heap) const;

   private:
    //! Transform query from fp32 to int8
    void transform(size_t qidx, const float *in, size_t dim, int8_t *out);

    //! Transform query from fp32 to int4
    void transform(size_t qidx, const float *in, size_t dim, uint8_t *out);

   private:
    //! Constants
    enum Type {
      kReformerTpNone = 0,
      kReformerTpInnerProductInt8 = 1,
      kReformerTpInnerProductInt4 = 2,
      kReformerTpInt8 = 3,
      kReformerTpInt4 = 4,
      kReformerTpDefault = 7,
    };

    //! Members
    void reserve_buffer(const IndexQueryMeta &meta, size_t count) {
      if (!scales_.get_allocator().enabled() || type_ == kReformerTpNone)
        return;
      size_t stride =
          std::max<size_t>(meta.element_size(), output_element_size_);
      if (type_ == kReformerTpInnerProductInt8) stride = meta.dimension();
      if (type_ == kReformerTpInnerProductInt4)
        stride = (size_t{meta.dimension()} + 1) / 2;
      if (stride && count > SIZE_MAX / stride) throw std::bad_alloc();
      workspace_.reserve(count * stride);
    }
    size_t output_element_size_{0};
    Type type_{kReformerTpNone};
    IndexReformer::Pointer reformer_{};
    ailego::BudgetedStringWorkspace workspace_;
    float reciprocal_{0.0};  // for int8
    ailego::ConditionalBudgetedVector<float> scales_{
        ailego::ConditionalBudgetedAllocator<float>(false)};
  };

 private:
  //! Load the segment by seg_id in expect_size segment size
  IndexStorage::Segment::Pointer load_segment(const std::string &seg_id,
                                              size_t expect_size) const;

  //! Load the header segment
  int load_header(const IndexStorage::Pointer &container);

  int load_quantizer(const IndexStorage::Pointer &container);

  void init_read_buffers();
  int configure_posting_reads();
  template <bool Filtered>
  int scan_list(size_t inverted_list_id, const void *query,
                const IndexFilter *filter, uint32_t *scan_count,
                IndexDocumentHeap *heap,
                IndexContext::Stats *context_stats) const;

  int read_list(const InvertedListMeta &list, RangeScan &scan) const;
  size_t scan_batch_blocks(const RangeScan &scan) const;
  const uint64_t *read_scan_keys(size_t id, size_t count,
                                 IndexStorage::MemoryBlock &block,
                                 ailego::BudgetedVector<uint64_t> &copy) const;
  int read_batch(const InvertedListMeta &list, size_t block, size_t bytes,
                 const RangeScan &scan,
                 IndexStorage::Segment::ScatterBlock &batch) const;
  size_t posting_read_size(size_t offset, size_t blocks, size_t items) const;

  //! Unlike fetch, distance evaluation must not read retained original vectors.
  int read_posting_vector(size_t id, IndexStorage::MemoryBlock &block) const;

  //! Distinguish missing keys from storage read failures.
  int key_to_id(uint64_t key, uint32_t *id) const;

  int key_normalize_value(uint32_t id, float *value) const;

  void query_features_distance(const void *query, const void *features,
                               size_t count, float *out) const {
    if (packed_quantizer_) {
      packed_quantizer_->calc_distance_packed_block(features, count,
                                                    packed_query_.data(), out);
    } else if (quantizer_ || distance_quantizer_) {
      calculator_->query_features_distance(query_distance_, features, count,
                                           out);
    } else {
      calculator_->query_features_distance(query, features, count, out);
    }
  }

  //! Convert the int8 quantizer scale to normalize value
  float convert_to_normalize_value(float scale) const {
    auto v = scale == 0.0 ? 1.0 : (1.0 / scale);
    return !norm_value_sqrt_ ? v : std::sqrt(v);
  }

 protected:
  //! Constants
  static constexpr size_t kBatchBlocks = 10u;

  //! Members
  IndexMeta meta_{};
  mutable IVFReformerWrapper reformer_{};
  mutable IndexStorage::Segment::ScatterBlock scatter_data_{};
  IVFDistanceCalculator::Pointer calculator_{};
  turbo::Quantizer::Pointer quantizer_{};
  // Legacy rows are already encoded. This helper only supplies distance
  // kernels; it must not change query transformation or provider decoding.
  turbo::Quantizer::Pointer distance_quantizer_{};
  // Each context owns its entity clone and therefore its query buffer/LUT.
  ailego::BudgetedStringBuffer query_encoding_;
  ailego::MemoryReservation distance_memory_;
  turbo::DistanceImpl query_distance_{};
  turbo::PackedCodeQuantizer *packed_quantizer_{nullptr};
  // Non-owning view into query_encoding_; both belong to this context.
  std::string_view packed_query_{};
  IndexStorage::Pointer container_{};
  IndexStorage::Segment::Pointer inverted_{};
  std::shared_ptr<ChunkReadSegment> chunk_reader_;
  bool budget_read_buffers_{false};
  IndexStorage::Segment::Pointer inverted_meta_{};
  IndexStorage::Segment::Pointer keys_{};
  IndexStorage::Segment::Pointer offsets_{};
  IndexStorage::Segment::Pointer mapping_{};
  IndexStorage::Segment::Pointer features_{};
  IndexStorage::Segment::Pointer integer_quantizer_params_{};
  mutable ailego::ConditionalBudgetedString
      vector_{};  // Gathered column-major row
  //! Temporary buffer for one row-major vector split across storage pages.
  mutable ailego::ConditionalBudgetedVector<uint8_t> scatter_vector_{};
  mutable ailego::ConditionalBudgetedVector<float> scatter_distances_{};
  float norm_value_{0.0f};  // normalize the inverted vector to orignal score
  bool norm_value_sqrt_{false};  // does the norm value need to sqrt
  InvertedIndexHeader header_;
};

}  // namespace core
}  // namespace zvec
