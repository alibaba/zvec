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
#include <rocksdb/utilities/checkpoint.h>
#include "inverted_column_indexer.h"


namespace zvec {

namespace fts {
class FtsFileOwner;
}

class InvertedIndexer {
 public:
  using Ptr = std::shared_ptr<InvertedIndexer>;


  explicit InvertedIndexer(const std::string &collection_name,
                           const std::string &working_dir,
                           const std::vector<FieldSchema> &fields)
      : collection_name_(collection_name),
        working_dir_(working_dir),
        fields_(fields) {};


  virtual ~InvertedIndexer() {
    try {
      rocksdb_context_.close();
    } catch (...) {
    }
    try {
      LOG_INFO("Closed %s", id().c_str());
    } catch (...) {
    }
  }


  static Ptr CreateAndOpen(const std::string &collection_name,
                           const std::string &working_dir,
                           const bool create_dir_if_missing,
                           const std::vector<FieldSchema> &fields,
                           bool read_only, Status *open_status = nullptr) {
    Ptr indexer =
        std::make_shared<InvertedIndexer>(collection_name, working_dir, fields);
    auto status = indexer->open(create_dir_if_missing, read_only);
    if (open_status) {
      *open_status = status;
    }
    if (status.ok()) {
      return indexer;
    } else {
      return nullptr;
    }
  }


  InvertedColumnIndexer::Ptr operator[](const std::string &field_name) {
    auto it = indexers_.find(field_name);
    if (it != indexers_.end()) {
      return it->second;
    }
    return nullptr;
  }


  bool read_only() const {
    return rocksdb_context_.read_only();
  }

  Status flush();

  Status create_snapshot(const std::string &snapshot_dir);

  Status seal(const std::vector<std::string> &field_names = {},
              std::atomic<bool> *stop_flag = nullptr);

  bool needs_rebuild() const {
    return full_seal_state_ == FullSealState::kFailed;
  }

  bool can_seal_in_place() const {
    if (rocksdb_context_.read_only() || needs_rebuild()) {
      return false;
    }
    if (full_seal_state_ == FullSealState::kInterrupted) {
      return true;
    }
    for (const auto &entry : indexers_) {
      if (entry.second && !entry.second->is_sealed()) {
        return true;
      }
    }
    return false;
  }

  bool has_sealed_column() const {
    for (const auto &entry : indexers_) {
      if (entry.second && entry.second->is_sealed()) {
        return true;
      }
    }
    return false;
  }

  // Readers can retain this context after its segment installs another
  // generation. Release the directory only after the native DB is closed.
  void pin_directory(std::shared_ptr<fts::FtsFileOwner> owner) {
    directory_owner_ = std::move(owner);
  }

  Status create_column_indexer(const FieldSchema &field);

  Status remove_column_indexer(const std::string &field_name);

  inline std::string collection() const {
    return collection_name_;
  }

  inline std::string working_dir() const {
    return working_dir_;
  }

  inline const std::string id() const {
    return "InvertedIndexer[collection:" + collection_name_ + "|path:'" +
           working_dir_ + "']";
  }


 private:
  using FILE = ailego::File;

  Status open(bool create_dir_if_missing, bool read_only);

  Status seal_impl(const std::vector<std::string> &field_names,
                   std::atomic<bool> *stop_flag);

  void append_column_families(const FieldSchema &field,
                              std::vector<std::string> &names) const;

  inline bool allow_range_optimization(const FieldSchema &field) const {
    bool not_allowed =
        field.is_array_type() || field.data_type() == DataType::BOOL;
    return !not_allowed;
  }

  inline bool allow_extended_wildcard(const FieldSchema &field) const {
    return field.data_type() == DataType::STRING;
  }


 private:
  std::shared_ptr<fts::FtsFileOwner> directory_owner_;
  const std::string collection_name_;
  const std::string working_dir_;
  std::vector<FieldSchema> fields_;

  std::unordered_map<std::string, InvertedColumnIndexer::Ptr> indexers_;
  RocksdbContext rocksdb_context_{};
  // Only accessed by serialized maintenance operations, never by readers.
  enum class FullSealState { kIdle, kInterrupted, kFailed };
  FullSealState full_seal_state_{FullSealState::kIdle};
};


}  // namespace zvec
