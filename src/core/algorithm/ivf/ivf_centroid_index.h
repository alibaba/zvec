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
#include <zvec/ailego/container/params.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_framework.h>
#include "utility/budgeted_input_policy.h"
#include "ivf_params.h"
#include "ivf_utility.h"

namespace zvec {
namespace core {

/*! IVF Centroid Index
 */
class IVFCentroidIndex {
 public:
  typedef std::shared_ptr<IVFCentroidIndex> Pointer;

  //! Constructor
  IVFCentroidIndex() = default;

  //! Destructor
  ~IVFCentroidIndex() {
    if (dump_path_ || path_.empty()) return;
    IndexMemory *instance = IndexMemory::Instance();
    if (instance) {
      if (instance->has(path_)) {
        instance->remove(path_);
      }
    }
  }

  //! Initialize
  int init(const IndexMeta &meta, const ailego::Params &params);

  //! Set Quantizer for the index
  void set_quantizer(const std::string &quantizer_name,
                     ailego::Params &quantizer_params) {
    quantizer_class_ = quantizer_name;
    quantizer_params_ = quantizer_params;
  }

  //! Retrieve data address of the index
  const void *data() const {
    return data_;
  }

  //! Retrieve size of the index
  size_t size() const {
    return size_;
  }

  //! Create searcher context for centroid index
  IndexSearcher::Context::Pointer create_context() const {
    return searcher_ ? searcher_->create_context() : nullptr;
  }

  IndexSearcher::Context::Pointer create_buffered_context() const;

  //! Similarity search
  int search(const void *query, const IndexQueryMeta &qmeta, size_t count,
             IndexSearcher::Context::Pointer &ctx, bool budget = false);

  //! Search the nearest point, must be called in local thread pool
  int search_nearest_centroid(const void *query, size_t len,
                              IndexSearcher::Context::Pointer &context,
                              uint32_t *centroid);

  //! Assign a contiguous batch of already transformed build vectors.
  int search_nearest_centroids(const void *queries, size_t len, uint32_t count,
                               uint32_t *centroids);

  //! Estimated peak workspace per paged Flat assignment task.
  size_t label_task_bytes(size_t count) const;

  //! Transform Data and Search the nearest point, called while adding record
  uint32_t transform_and_search_nearest_centroid(
      const void *record, const IndexQueryMeta &rmeta,
      IndexSearcher::Context::Pointer &ctx) const;

  //! Build Centroid Index From Centroid List
  int build(const IndexCluster::CentroidList &centroid_list,
            bool budgeted = false, const std::string &prefix = {});

  int read_dump(size_t offset, void *out, size_t bytes);

  //! Load Centroid Index From container
  int load(const IndexStorage::Pointer &container, const ailego::Params params);

  //! Retrieve centroid count of the index
  size_t centroids_count() const {
    return centroids_count_;
  }

  //! Retrieve meta
  const IndexMeta &meta() const {
    return meta_;
  }

  //! Retrieve reformer of the index
  const IndexReformer::Pointer reformer() const {
    return reformer_;
  }

  static constexpr uint32_t kInvalidID = std::numeric_limits<uint32_t>::max();

 private:
  /*! Centroids IndexHolder
   */
  class CentroidsIndexHolder : public IndexHolder, public BudgetedInputPolicy {
    using Rows = ailego::ConditionalBudgetedVector<const void *>;

   public:
    class Iterator : public IndexHolder::Iterator {
     public:
      //! Index Holder Iterator Pointer
      typedef std::unique_ptr<Iterator> Pointer;

      //! Constructor
      Iterator(Rows *features) : features_(features) {}

      //! Destructor
      ~Iterator() override = default;

      //! Retrieve pointer of data
      const void *data() const override {
        return (*features_)[id_];
      }

      //! Test if the iterator is valid
      bool is_valid() const override {
        return id_ < features_->size();
      }

      //! Retrieve primary key
      uint64_t key() const override {
        return id_;
      }

      //! Next iterator
      void next() override {
        ++id_;
      }

     private:
      //! Members
      Rows *features_{nullptr};
      uint32_t id_{0};
    };

    //! Constructor
    CentroidsIndexHolder(const IndexMeta &meta,
                         const IndexCluster::CentroidList &centroid_list,
                         bool budgeted)
        : budgeted_(budgeted),
          features_(
              ailego::ConditionalBudgetedAllocator<const void *>(budgeted)),
          dimension_(meta.dimension()),
          element_size_(meta.element_size()),
          data_type_(meta.data_type()) {
      using CentroidList = IndexCluster::CentroidList;

      std::function<void(const CentroidList &)> get_leaf_features =
          [&](const CentroidList &cents) {
            if (cents.empty()) {
              return;
            }
            for (const auto &it : cents) {
              if (it.subitems().empty()) {
                features_.emplace_back(it.feature());
              } else {
                get_leaf_features(it.subitems());
              }
            }
          };

      get_leaf_features(centroid_list);
    }

    bool budget_workspace() const override {
      return budgeted_;
    }

    //! Retrieve count of elements in holder (-1 indicates unknown)
    size_t count() const override {
      return features_.size();
    }

    //! Retrieve dimension
    size_t dimension() const override {
      return dimension_;
    }

    //! Retrieve type information
    IndexMeta::DataType data_type() const override {
      return data_type_;
    }

    //! Retrieve element size in bytes
    size_t element_size() const override {
      return element_size_;
    }

    //! Retrieve if it can multi-pass
    bool multipass() const override {
      return true;
    }

    //! Create a new iterator
    IndexHolder::Iterator::Pointer create_iterator() override {
      return IndexHolder::Iterator::Pointer(
          new CentroidsIndexHolder::Iterator(&features_));
    }

   private:
    //! Members
    const bool budgeted_;
    Rows features_{};
    size_t dimension_{0};
    size_t element_size_{0};
    IndexMeta::DataType data_type_{IndexMeta::DataType::DT_UNDEFINED};
  };

  uint32_t label_scan_bytes() const;

  int build_index(const IndexCluster::CentroidList &centroid_list,
                  bool budgeted, const std::string &prefix);

  //! Prepare trainer for clustering index
  IndexTrainer::Pointer prepare_trainer(
      const IndexCluster::CentroidList &centroid_list);

  //! Quantize the centroid vectors in holder
  int quantize_holder(IndexHolder::Pointer &holder);


 private:
  //! Constants
  constexpr static const char *kDefaultBuilder = "FlatBuilder";
  constexpr static const char *kTempralPathPrefix = "IVF";

  //! Members
  // The reader and file must close before the private path is removed.
  std::unique_ptr<ailego::StagedPath> dump_path_;
  ailego::File dump_file_;
  ailego::MemoryReservation index_memory_;
  IndexMeta meta_{};

  IndexSearcher::Pointer searcher_{};
  IndexReformer::Pointer reformer_{};
  std::string builder_class_{kDefaultBuilder};
  std::string searcher_class_{};
  std::string quantizer_class_{};

  std::string path_{};

  ailego::Params builder_params_{};
  ailego::Params searcher_params_{};
  ailego::Params quantizer_params_{};

  const void *data_{};
  size_t size_{};
  size_t centroids_count_{0};
  bool index_building_{false};
};

}  // namespace core
}  // namespace zvec
