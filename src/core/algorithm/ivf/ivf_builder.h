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

#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_meta.h>
#include "utility/ordinal_access_holder.h"
#include "utility/stable_vector_holder.h"
#include "ivf_centroid_index.h"

namespace zvec {
namespace core {

/*! IVF Builder
 */
class IVFBuilder : public IndexBuilder, public DeferredDumpBuilder {
 public:
  //! Constructor
  IVFBuilder();

  //! Destructor
  ~IVFBuilder() override;

  //! Disable them
  IVFBuilder(const IVFBuilder &) = delete;
  IVFBuilder &operator=(const IVFBuilder &) = delete;

 public:
  //! Initialize the builder
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Initialize with an initialized Turbo quantizer for row-major postings.
  //! Meta describes raw input vectors, retained for centroid training and
  //! assignment. Meta (or quantizer->meta()) must carry the matching factory
  //! name and initialization params in its quantizer descriptor for reload.
  int init(const IndexMeta &meta, const ailego::Params &params,
           const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) override;

  //! Cleanup the builder
  int cleanup() override;

  //! Train the data
  int train(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Train the data
  int train(const IndexTrainer::Pointer &trainer) override;

  //! Build the index
  int build(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Dump index into file system
  int dump(const IndexDumper::Pointer &dumper) override;

  void release_deferred_dump_cache() override {
    source_reader_.reset();
  }

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  IVFCentroidIndex::Pointer centroid_index() const {
    return centroid_index_;
  }

 public:
  /*! Random Access Index Holder
   */
  class RandomAccessIndexHolder : public IndexHolder {
   public:
    //! Index Holder Iterator Pointer
    typedef std::shared_ptr<RandomAccessIndexHolder> Pointer;

    /*! Random Access Index Holder Iterator
     */
    class Iterator : public IndexHolder::Iterator {
     public:
      //! Index Holder Iterator Pointer
      typedef std::unique_ptr<Iterator> Pointer;

      //! Constructor
      Iterator(RandomAccessIndexHolder *owner) : holder_(owner) {}

      //! Destructor
      ~Iterator() override = default;

      //! Retrieve pointer of data
      const void *data() const override {
        return holder_->element(id_);
      }

      //! Test if the iterator is valid
      bool is_valid() const override {
        return id_ < holder_->count();
      }

      //! Retrieve primary key
      uint64_t key() const override {
        return holder_->key(id_);
      }

      //! Next iterator
      void next() override {
        ++id_;
      }

     private:
      //! Members
      RandomAccessIndexHolder *holder_{nullptr};
      uint32_t id_{0};
    };

    //! Constructor
    RandomAccessIndexHolder(const IndexMeta &meta,
                            std::shared_ptr<const void> lifetime = {},
                            bool budget_borrowed = false)
        : features_(std::make_shared<CompactIndexFeatures>(meta)),
          borrowed_keys_(
              ailego::ConditionalBudgetedAllocator<uint64_t>(budget_borrowed)),
          vectors_(ailego::ConditionalBudgetedAllocator<const void *>(
              budget_borrowed)),
          lifetime_(std::move(lifetime)) {}

    //! Retrieve count of elements in holder (-1 indicates unknown)
    size_t count() const override {
      return lifetime_ ? borrowed_keys_.size() : keys_.size();
    }

    //! Retrieve dimension
    size_t dimension() const override {
      return features_->dimension();
    }

    //! Retrieve type information
    IndexMeta::DataType data_type() const override {
      return features_->data_type();
    }

    //! Retrieve element size in bytes
    size_t element_size() const override {
      return features_->element_size();
    }

    //! Retrieve if it can multi-pass
    bool multipass() const override {
      return true;
    }

    //! Create a new iterator
    IndexHolder::Iterator::Pointer create_iterator() override {
      return IndexHolder::Iterator::Pointer(
          new RandomAccessIndexHolder::Iterator(this));
    }

    int reserve(size_t elems) {
      try {
        if (lifetime_) {
          vectors_.reserve(elems);
          borrowed_keys_.reserve(elems);
        } else {
          features_->reserve(elems);
          keys_.reserve(elems);
        }
        return 0;
      } catch (const std::bad_alloc &) {
        if (lifetime_) {
          ailego::ConditionalBudgetedVector<const void *>(
              vectors_.get_allocator())
              .swap(vectors_);
          ailego::ConditionalBudgetedVector<uint64_t>(
              borrowed_keys_.get_allocator())
              .swap(borrowed_keys_);
        }
        return IndexError_NoMemory;
      }
    }

    //! Append an element into holder
    int emplace(uint64_t pkey, const void *vec) {
      try {
        if (lifetime_) {
          vectors_.emplace_back(vec);
          try {
            borrowed_keys_.emplace_back(pkey);
          } catch (...) {
            vectors_.pop_back();
            throw;
          }
        } else {
          features_->emplace(vec);
          keys_.emplace_back(pkey);
        }
        return 0;
      } catch (const std::bad_alloc &) {
        return IndexError_NoMemory;
      }
    }

    //! Retrieve feature via local id
    const void *element(size_t id) const {
      if (lifetime_) {
        ailego_assert_with(id < vectors_.size(), "Index Overflow");
        return vectors_[id];
      }
      return features_->element(id);
    }

    //! Retrieve key via local id
    uint64_t key(size_t id) const {
      if (lifetime_) {
        ailego_assert_with(id < borrowed_keys_.size(), "Index Overflow");
        return borrowed_keys_[id];
      }
      ailego_assert_with(id < keys_.size(), "Index Overflow");
      return keys_[id];
    }

   public:
    //! Disable them
    RandomAccessIndexHolder() = delete;

   private:
    //! Members
    CompactIndexFeatures::Pointer features_{};
    std::vector<uint64_t> keys_{};
    // Charge borrowed pointer/key tables to MemoryLimitPool only when the input
    // holder carries a BufferPool budget policy; plain MMAP builds allocate
    // unbudgeted heap storage matching baseline behavior.
    ailego::ConditionalBudgetedVector<uint64_t> borrowed_keys_{};
    ailego::ConditionalBudgetedVector<const void *> vectors_{};
    // Keep borrowed addresses valid through quantizer training and repeat
    // dumps.
    std::shared_ptr<const void> lifetime_{};
  };

 private:
  /*! Wrapper of feature
   */
  class Vector {
   public:
    typedef std::shared_ptr<Vector> Pointer;

    Vector(const void *vec, size_t len, uint32_t idx)
        : vec_(reinterpret_cast<const char *>(vec), len), id_{idx} {}

    const void *data() const {
      return vec_.data();
    }

    size_t size() const {
      return vec_.size();
    }

    uint32_t id() const {
      return id_;
    }

   private:
    std::string vec_{};
    uint32_t id_{0u};
  };

  using VectorList = std::vector<Vector>;

  //! Check MajorOrder in meta, and update the major order if needed
  int check_and_update_major_order(IndexMeta &meta);

  //! Parse params
  int parse_centroids_num(const ailego::Params &params);
  int parse_clustering_params(const ailego::Params &params);
  int parse_general_params(const ailego::Params &params);

  //! Prepare params for trainer
  int prepare_trainer_params(ailego::Params &params, bool budgeted);

  //! Build the index
  int build_label_index(IndexThreads *threads,
                        const IndexHolder::Pointer &holder);

  //! Dump the index to dumper
  int dump_index(const IndexDumper::Pointer &dumper);

  //! Read one original vector; the returned data is consumed before next read.
  int read_vector(size_t id, uint64_t *key, const void **data);
  int validate_borrowed_source(bool check_layout = true) const;

  //! Prepare the quantizer for inverted index
  int prepare_quantizer(IndexThreads *threads, bool budgeted);

  //! Quantize the centrods list
  int quantize_centroids();

  //! Create converter and init with params
  static IndexConverter::Pointer CreateAndInitConverter(
      const IndexMeta &meta, const std::string &name,
      const ailego::Params &params, int *error_code = nullptr) {
    if (error_code) *error_code = 0;
    if (!IndexFactory::HasConverter(name)) {
      LOG_ERROR("Failed to create converter %s: not registered", name.c_str());
      if (error_code) *error_code = IndexError_NoExist;
      return IndexConverter::Pointer();
    }
    IndexConverter::Pointer converter;
    try {
      converter = IndexFactory::CreateConverter(name);
    } catch (const std::bad_alloc &) {
      converter.reset();
    }
    if (!converter) {
      LOG_ERROR("Failed to allocate converter %s", name.c_str());
      if (error_code) *error_code = IndexError_NoMemory;
      return IndexConverter::Pointer();
    }
    int ret = 0;
    try {
      ret = converter->init(meta, params);
    } catch (const std::bad_alloc &) {
      ret = IndexError_NoMemory;
    }
    if (ret != 0) {
      LOG_ERROR("Failed to initialize converter %s for %s", name.c_str(),
                IndexError::What(ret));
      if (error_code) *error_code = ret;
      return IndexConverter::Pointer();
    }
    return converter;
  }

  //! Select the nearest centroid id for the vector
  void label(const std::shared_ptr<VectorList> &vecs) {
    for (size_t i = 0; i < vecs->size(); ++i) {
      auto &vec = (*vecs)[i];

      uint32_t centroid_idx =
          centroid_index_->search_nearest_centroid(vec.data(), vec.size());
      if (centroid_idx == IVFCentroidIndex::kInvalidID) {
        LOG_ERROR("Failed to search nearest centroid in CentroidIndex");
        if (!error_.exchange(true)) {
          err_code_ = IndexError_Runtime;
        }
        return;
      }
      ailego_assert_with(centroid_idx < labels_.size(), "Index Overflow");
      mutex_.lock();
      labels_[centroid_idx].emplace_back(vec.id());
      mutex_.unlock();
    }
  }


 private:
  //! Constants
  static constexpr size_t kLabelMemoryBudget = 4u * 1024u * 1024u;
  static constexpr size_t kBatchSize = 10u;
  static constexpr size_t kDefaultBlockCount = 32u;

  enum BuilderState { INIT = 0, INITED = 1, TRAINED = 2, BUILT = 3 };

  //! Members
  BuilderState state_{INIT};
  Stats stats_{};
  ailego::Params params_{};
  IndexMeta meta_{};

  std::vector<uint32_t> centroid_num_vec_{};
  std::string cluster_class_{};
  std::string converter_class_{};
  std::vector<ailego::Params> cluster_params_{};

  std::vector<std::vector<uint32_t>> labels_{};
  ailego::ConditionalBudgetedVector<float> residual_centers_;
  std::mutex mutex_{};
  IVFCentroidIndex::Pointer centroid_index_{};
  IVFCentroidIndex::Pointer searcher_centroid_index_{};
  RandomAccessIndexHolder::Pointer holder_{};
  // Keep the immutable source alive through dump, including repeated dumps.
  // The reader owns only a key map and at most one provider, never all vectors.
  IndexHolder::Pointer source_holder_{};
  // Keep borrowed stable-mmap sources alive and validate their open sessions
  // before deferred dump reads dereference borrowed pointers.
  IndexHolder::Pointer stable_source_holder_{};
  OrdinalAccessHolder::Reader::Pointer source_reader_{};
  IndexMeta converted_meta_{};
  IndexConverter::Pointer converter_{};
  IndexMeta quantized_meta_{};
  std::vector<IndexConverter::Pointer> quantizers_{};
  std::shared_ptr<zvec::turbo::Quantizer> turbo_quantizer_{};

  std::atomic_bool error_{false};
  int err_code_{0};

  uint32_t thread_count_{0};
  uint32_t sample_count_{0};
  float sample_ratio_{0.0};
  uint32_t block_vector_count_{kDefaultBlockCount};
  bool cluster_auto_tuning_{false};
  bool store_original_features_{false};
  bool quantize_by_centroid_{false};
};

}  // namespace core
}  // namespace zvec
