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

#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_searcher.h>
#include <zvec/core/framework/index_streamer.h>
#include "utility/budgeted_input_policy.h"
#include "utility/stable_vector_holder.h"
#include "hnsw_entity.h"

namespace zvec {
namespace core {

class HnswIndexProvider : public StorageBackedIndexProvider,
                          public StableVectorHolder {
 public:
  HnswIndexProvider(const IndexMeta &meta, const HnswEntity::Pointer &entity,
                    const std::string &owner, bool budget_workspace,
                    std::shared_ptr<const void> lifetime = nullptr)
      : StorageBackedIndexProvider(budget_workspace),
        meta_(meta),
        entity_(entity),
        owner_class_(owner),
        lifetime_(std::move(lifetime)) {}

  HnswIndexProvider(const HnswIndexProvider &) = delete;
  HnswIndexProvider &operator=(const HnswIndexProvider &) = delete;

 public:  // holder interface
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return IndexError_InvalidArgument;
    if (!lifetime_) return IndexError_NotImplemented;
    *lifetime = lifetime_;
    return 0;
  }

  bool budget_workspace() const override {
    return StorageBackedIndexProvider::budget_workspace();
  }

  bool budget_borrowed_tables() const override {
    return this->budget_workspace();
  }

  //! Create a new iterator
  IndexProvider::Iterator::Pointer create_iterator() override {
    return HnswIndexProvider::Iterator::Pointer(new (std::nothrow)
                                                    Iterator(entity_));
  }

  //! Retrieve count of vectors
  size_t count() const override {
    return entity_->doc_cnt();
  }

  //! Retrieve dimension of vector
  size_t dimension() const override {
    return meta_.dimension();
  }

  //! Retrieve type of vector
  IndexMeta::DataType data_type() const override {
    return meta_.data_type();
  }

  //! Retrieve vector size in bytes
  size_t element_size() const override {
    return meta_.element_size();
  }

 public:  // provider's unique interface
  //! Retrieve a vector using a primary key
  const void *get_vector(uint64_t key) const override {
    return entity_->get_vector_by_key(key);
  }

  int get_vector(const uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return entity_->get_vector_by_key(key, block);
  }

  //! Retrieve the owner class
  const std::string &owner_class() const override {
    return owner_class_;
  }

 private:
  class Iterator : public IndexProvider::Iterator {
   public:
    Iterator(const HnswEntity::Pointer &entity)
        : entity_(entity), cur_id_(0U) {}

    //! Retrieve pointer of data
    //! NOTICE: the vec feature will be changed after iterating to next, so
    //! the caller need to keep a copy of it before iterator to next vector
    const void *data() const override {
      return entity_->get_vector(cur_id_, block_) == 0 ? block_.data()
                                                       : nullptr;
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      return cur_id_ < entity_->doc_cnt();
    }

    //! Retrieve primary key
    uint64_t key() const override {
      return entity_->get_key(cur_id_);
    }

    //! Next iterator
    void next() override {
      // cur_id_ += 1;
      cur_id_ = get_next_valid_id(cur_id_ + 1);
    }

    //! Reset the iterator
    void reset() {
      cur_id_ = get_next_valid_id(0);
    }

   private:
    node_id_t get_next_valid_id(node_id_t start_id) {
      for (node_id_t i = start_id; i < entity_->doc_cnt(); i++) {
        if (entity_->get_key(i) != kInvalidNodeId) {
          cur_id_ = i;
          return i;
        }
      }
      return kInvalidNodeId;
    }

   private:
    const HnswEntity::Pointer entity_;
    node_id_t cur_id_;
    mutable IndexStorage::MemoryBlock block_;
  };

 private:
  const IndexMeta &meta_;
  const HnswEntity::Pointer entity_;
  const std::string owner_class_;
  std::shared_ptr<const void> lifetime_;
};

}  // namespace core
}  // namespace zvec
