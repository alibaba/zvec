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

#include <optional>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_meta.h>
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "utility/stable_vector_holder.h"
#include "ivf_build_records.h"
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

  // The build-time decision survives retries, including a partially written
  // new target that now exists on disk.
  bool budgeted_overwrite() const {
    return budget_workspace_ && paged_build_override_ == false;
  }
  int dump(const IndexDumper::Pointer &dumper, const std::string *output_path);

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
  class RandomAccessIndexHolder : public IndexHolder,
                                  public BudgetedInputPolicy {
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

      const void *data() const override {
        return is_valid() ? data_ : nullptr;
      }

      bool is_valid() const override {
        if (status_ != 0 || id_ >= holder_->count()) return false;
        if (!data_) {
          status_ = holder_->read_element(id_, &buffer_, &data_);
        }
        return status_ == 0;
      }

      int status() const override {
        return status_;
      }

      uint64_t key() const override {
        uint64_t key = 0;
        if (status_ == 0) status_ = holder_->read_key(id_, &key);
        return key;
      }

      void next() override {
        ++id_;
        data_ = nullptr;
      }

     private:
      mutable ailego::BudgetedMappedBuffer buffer_;
      mutable const void *data_{nullptr};
      mutable int status_{0};
      RandomAccessIndexHolder *holder_{nullptr};
      uint32_t id_{0};
    };

    RandomAccessIndexHolder() = delete;

    //! Constructor
    RandomAccessIndexHolder(const IndexMeta &meta,
                            std::shared_ptr<const void> lifetime = {},
                            bool budget_borrowed = false,
                            bool budget_source_samples = false)
        : features_(std::make_shared<CompactIndexFeatures>(meta)),
          borrowed_keys_(
              ailego::ConditionalBudgetedAllocator<uint64_t>(budget_borrowed)),
          vectors_(ailego::ConditionalBudgetedAllocator<const void *>(
              budget_borrowed)),
          lifetime_(std::move(lifetime)),
          budget_source_samples_(budget_source_samples) {}

    bool budget_workspace() const override {
      return budget_source_samples_;
    }

    //! Retrieve count of elements in holder (-1 indicates unknown)
    size_t count() const override {
      if (storage_) return stored_;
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

    int prepare_snapshot(const std::string &prefix, size_t count,
                         size_t dump_workspace);

    // A trained converter can retain its last input even after build fails.
    // Drop the backing without invalidating the holder's metadata.
    void release_rows() {
      storage_.reset();
      stored_ = capacity_ = 0;
      decltype(borrowed_keys_)(borrowed_keys_.get_allocator())
          .swap(borrowed_keys_);
      decltype(vectors_)(vectors_.get_allocator()).swap(vectors_);
      lifetime_.reset();
      decltype(keys_)().swap(keys_);
      // Destroy the feature backing before refunding its reservation.
      auto reservation = std::move(copy_memory_);
      CompactIndexFeatures released(std::move(*features_));
    }

    bool has_buffered_storage() const {
      return storage_ != nullptr;
    }

    size_t read_workspace_bytes() const {
      if (!storage_) return 0;
      return ailego::MemoryLimitPool::workspace_buffer_charge(element_size());
    }

    int reserve(size_t elems, bool budget_copy = false) {
      try {
        if (lifetime_) {
          vectors_.reserve(elems);
          borrowed_keys_.reserve(elems);
        } else {
          // Overwrites cannot depend on temporary files after truncation.
          // Account for both resident columns before copying any input.
          if (element_size() > SIZE_MAX - sizeof(uint64_t) ||
              elems > SIZE_MAX / (element_size() + sizeof(uint64_t)))
            return IndexError_Overflow;
          if (budget_copy)
            copy_memory_.add_array(elems, element_size() + sizeof(uint64_t));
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
      if (!vec) return IndexError_InvalidArgument;
      if (storage_) {
        if (stored_ >= capacity_) return IndexError_OutOfRange;
        const size_t offset = stored_ * element_size();
        int ret = storage_->write(offset, vec, element_size());
        if (ret != 0) return ret;
        ret =
            storage_->write(capacity_ * element_size() + stored_ * sizeof(pkey),
                            &pkey, sizeof(pkey));
        if (ret == 0) ++stored_;
        return ret;
      }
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

    int seal() {
      return storage_ ? storage_->seal() : 0;
    }

    int read_element(size_t id, ailego::BudgetedMappedBuffer *buffer,
                     const void **data) const;
    int read_key(size_t id, uint64_t *key) const;

    // Direct access is only valid for resident and borrowed rows.
    const void *element(size_t id) const {
      if (lifetime_) {
        ailego_assert_with(id < vectors_.size(), "Index Overflow");
        return vectors_[id];
      }
      return features_->element(id);
    }

   private:
    uint64_t key(size_t id) const {
      if (lifetime_) {
        ailego_assert_with(id < borrowed_keys_.size(), "Index Overflow");
        return borrowed_keys_[id];
      }
      ailego_assert_with(id < keys_.size(), "Index Overflow");
      return keys_[id];
    }

    //! Members
    ailego::MemoryReservation copy_memory_;
    TemporaryBufferStorage::Pointer storage_;
    size_t stored_{0};
    size_t capacity_{0};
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
    // Preserve the original source sampling policy across materialization
    // independently of target borrowed-table budgeting.
    bool budget_source_samples_{false};
  };

 private:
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
  int dump_index(const IndexDumper::Pointer &dumper,
                 const std::string *output_path);

  size_t input_read_workspace_bytes() const;

  //! Read one original vector; the returned data is consumed before next read.
  int read_vector(size_t id, uint64_t *key, const void **data,
                  bool original_only);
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

  void record_error(int status) {
    int expected = 0;
    err_code_.compare_exchange_strong(expected, status);
  }

  void label(const char *vectors, size_t element_size, uint32_t first_id,
             size_t count);
  bool should_budget_attempt(const IndexHolder *holder) const;
  const std::string &build_path(bool budgeted) const;
  int train_centroids(const IndexTrainer::Pointer &trainer,
                      bool budget_attempt);
  void clear_build_data();
  size_t label_count(size_t centroid) const;
  int read_label(size_t centroid, size_t index, uint32_t *id) const;
  IndexHolder::Pointer label_holder(size_t centroid) const;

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
  IVFBuildRecords label_records_;
  ailego::BudgetedVector<size_t> label_offsets_;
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
  ailego::BudgetedMappedBuffer read_buffer_;
  IndexMeta converted_meta_{};
  IndexConverter::Pointer converter_{};
  IndexMeta quantized_meta_{};
  ailego::MemoryReservation quantizer_memory_;
  std::vector<IndexConverter::Pointer> quantizers_{};
  std::shared_ptr<zvec::turbo::Quantizer> turbo_quantizer_{};

  std::atomic<int> err_code_{0};

  uint32_t thread_count_{0};
  uint32_t sample_count_{0};
  float sample_ratio_{0.0};
  bool requested_budget_workspace_{false};
  std::optional<bool> paged_build_override_;
  std::string default_storage_path_;
  // Only successful build state survives until the last dump.
  bool budget_workspace_{false};
  std::string training_storage_path_;
  uint32_t block_vector_count_{kDefaultBlockCount};
  bool cluster_auto_tuning_{false};
  bool store_original_features_{false};
  bool quantize_by_centroid_{false};
};

}  // namespace core
}  // namespace zvec
