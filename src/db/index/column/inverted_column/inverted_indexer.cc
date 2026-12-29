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


#include "inverted_indexer.h"
#include <unordered_set>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/encoding/json.h>
#include "inverted_rocksdb_merger.h"


namespace zvec {


void InvertedIndexer::append_column_families(
    const FieldSchema &field, std::vector<std::string> &names) const {
  const auto params =
      std::dynamic_pointer_cast<InvertIndexParams>(field.index_params());
  names.emplace_back(field.name() + INVERT_SUFFIX_TERMS);
  if (field.is_array_type()) {
    names.emplace_back(field.name() + INVERT_SUFFIX_ARRAY_LEN);
  }
  if (allow_range_optimization(field) && params->enable_range_optimization()) {
    names.emplace_back(field.name() + INVERT_SUFFIX_RANGES);
  }
  if (allow_extended_wildcard(field) && params->enable_extended_wildcard()) {
    names.emplace_back(field.name() + INVERT_SUFFIX_REVERSED_TERMS);
  }
}


Status InvertedIndexer::open(bool create_dir_if_missing, bool read_only) {
  std::vector<std::string> cf_names{};  // Column families
  for (const auto &field : fields_) {
    if (field.index_type() != IndexType::INVERT) {
      LOG_ERROR("Field[%s] is not an inverted field", field.name().c_str());
      return Status::InvalidArgument();
    }
    append_column_families(field, cf_names);
  }
  cf_names.emplace_back(INVERT_CDF);

  Status s;
  if (FILE::IsExist(working_dir_)) {
    if (!FILE::IsDirectory(working_dir_)) {
      LOG_ERROR("InvertedIndexer path[%s] is not a directory",
                working_dir_.c_str());
      return Status::InvalidArgument();
    }
    s = rocksdb_context_.open(working_dir_, cf_names, read_only,
                              std::make_shared<InvertedRocksdbValueMerger>());
  } else {
    if (!create_dir_if_missing) {
      LOG_ERROR("InvertedIndexer path[%s] does not exist",
                working_dir_.c_str());
      return Status::NotFound();
    }
    s = rocksdb_context_.create(working_dir_, cf_names,
                                std::make_shared<InvertedRocksdbValueMerger>());
  }

  if (!s.ok()) {
    LOG_ERROR("Failed to open %s", id().c_str());
    return s;
  }

  for (const auto &field : fields_) {
    auto column_indexer = InvertedColumnIndexer::CreateAndOpen(
        collection_name_, field, rocksdb_context_, read_only);
    if (column_indexer == nullptr) {
      LOG_ERROR("Failed to create InvertedColumnIndexer[%s]",
                field.name().c_str());
      return Status::InternalError();
    }
    indexers_.emplace(field.name(), std::move(column_indexer));
  }

  LOG_INFO("Opened %s", id().c_str());
  return s;
}


Status InvertedIndexer::flush(bool budgeted) {
  for (auto &[_, indexer] : indexers_) {
    if (indexer->is_sealed()) {
      continue;
    }
    if (auto status = indexer->flush_special_values(budgeted); !status.ok()) {
      LOG_ERROR("Failed to flush %s", indexer->id().c_str());
      return status;
    }
  }

  auto s = rocksdb_context_.flush();
  if (s.ok()) {
    LOG_INFO("Flushed %s", id().c_str());
  } else {
    LOG_ERROR("Failed to flush %s", id().c_str());
  }
  return s;
}


Status InvertedIndexer::create_snapshot(const std::string &snapshot_dir) {
  Status s;
  if (!rocksdb_context_.read_only()) {
    if (s = flush(); !s.ok()) {
      LOG_ERROR("Failed to flush %s during creating a snapshot", id().c_str());
      return s;
    }
  }

  if (s = rocksdb_context_.create_checkpoint(snapshot_dir); s.ok()) {
    LOG_INFO("Created snapshot[%s] of %s", snapshot_dir.c_str(), id().c_str());
  } else {
    LOG_ERROR("Failed to create snapshot[%s] of %s", snapshot_dir.c_str(),
              id().c_str());
  }
  return s;
}


Status InvertedIndexer::seal(const std::vector<std::string> &field_names,
                             std::atomic<bool> *stop_flag, bool budgeted) {
  std::vector<InvertedColumnIndexer *> selected;
  std::vector<std::string> column_families;
  // An empty field list selects all fields for sealing.
  if (field_names.empty()) {
    for (const auto &field : fields_) {
      selected.push_back(indexers_.at(field.name()).get());
    }
  } else {
    std::unordered_set<std::string> names;
    for (const auto &name : field_names) {
      if (indexers_.find(name) == indexers_.end()) {
        LOG_ERROR("InvertedColumnIndexer[%s] does not exist in %s",
                  name.c_str(), id().c_str());
        return Status::InvalidArgument();
      }
      names.insert(name);
    }
    for (const auto &field : fields_) {
      if (names.count(field.name())) {
        selected.push_back(indexers_.at(field.name()).get());
        append_column_families(field, column_families);
      }
    }
  }

  // Reserve once before sealing the first column. A budget refusal must
  // leave all selected columns writable so the caller can retry.
  ailego::MemoryReservation workspace;
  if (budgeted) {
    if (stop_flag && stop_flag->load(std::memory_order_relaxed))
      return Status::Cancelled();
    uint64_t peak = 0;
    for (const auto *indexer : selected) {
      if (!indexer->is_sealed())
        peak = std::max(peak, indexer->seal_workspace_bytes());
    }
    try {
      if (peak > std::numeric_limits<size_t>::max()) throw std::bad_alloc();
      if (peak) workspace.add(static_cast<size_t>(peak));
    } catch (const std::bad_alloc &) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Insufficient inverted seal budget");
    }
  }

  for (auto *indexer : selected) {
    if (indexer->is_sealed()) {
      continue;
    }
    if (auto s = indexer->seal(stop_flag); !s.ok()) {
      LOG_ERROR("Failed to seal %s: %s", indexer->id().c_str(),
                s.message().c_str());
      return s;
    }
  }

  auto s = flush();
  if (!s.ok()) {
    LOG_ERROR("Failed to flush %s during sealing", id().c_str());
    return s;
  }

  s = rocksdb_context_.compact(column_families, stop_flag);
  if (s.ok()) {
    LOG_INFO("Sealed %s", id().c_str());
  } else {
    LOG_ERROR("Failed to compact %s during sealing", id().c_str());
  }
  return s;
}


Status InvertedIndexer::create_column_indexer(const FieldSchema &field) {
  if (field.index_type() != IndexType::INVERT) {
    return Status::InvalidArgument();
  }
  auto it = std::find_if(fields_.begin(), fields_.end(),
                         [&field](FieldSchema &cur_field) {
                           return cur_field.name() == field.name();
                         });
  if (it != fields_.end()) {
    LOG_ERROR("InvertedColumnIndexer[%s] already exists in %s",
              field.name().c_str(), id().c_str());
    return Status::InvalidArgument();
  }
  auto params =
      std::dynamic_pointer_cast<InvertIndexParams>(field.index_params());

  Status s;
  bool committed{false};
  bool cf_terms_created{false};
  bool cf_array_len_created{false};
  bool cf_ranges_created{false};
  bool cf_reversed_terms_created{false};
  AILEGO_DEFER([&]() {
    if (committed) {
      try {
        LOG_INFO("Created a new InvertedColumnIndexer[%s] in %s",
                 field.name().c_str(), id().c_str());
      } catch (...) {
      }
    } else {
      auto drop_if_created = [&](bool created, const std::string &suffix) {
        if (!created) return;
        try {
          rocksdb_context_.drop_cf(field.name() + suffix);
        } catch (...) {
        }
      };
      drop_if_created(cf_terms_created, INVERT_SUFFIX_TERMS);
      drop_if_created(cf_array_len_created, INVERT_SUFFIX_ARRAY_LEN);
      drop_if_created(cf_ranges_created, INVERT_SUFFIX_RANGES);
      drop_if_created(cf_reversed_terms_created, INVERT_SUFFIX_REVERSED_TERMS);
      try {
        LOG_ERROR("Failed to create InvertedColumnIndexer[%s] in %s",
                  field.name().c_str(), id().c_str());
      } catch (...) {
      }
    }
  });

  s = rocksdb_context_.create_cf(field.name() + INVERT_SUFFIX_TERMS);
  if (s.ok()) {
    cf_terms_created = true;
  } else {
    return s;
  }
  if (field.is_array_type()) {
    s = rocksdb_context_.create_cf(field.name() + INVERT_SUFFIX_ARRAY_LEN);
    if (s.ok()) {
      cf_array_len_created = true;
    } else {
      return s;
    }
  }
  if (allow_range_optimization(field) && params->enable_range_optimization()) {
    s = rocksdb_context_.create_cf(field.name() + INVERT_SUFFIX_RANGES);
    if (s.ok()) {
      cf_ranges_created = true;
    } else {
      return s;
    }
  }
  if (allow_extended_wildcard(field) && params->enable_extended_wildcard()) {
    s = rocksdb_context_.create_cf(field.name() + INVERT_SUFFIX_REVERSED_TERMS);
    if (s.ok()) {
      cf_reversed_terms_created = true;
    } else {
      return s;
    }
  }

  auto column_indexer = InvertedColumnIndexer::CreateAndOpen(
      collection_name_, field, rocksdb_context_);
  if (column_indexer) {
    fields_.emplace_back(field);
    indexers_.emplace(field.name(), std::move(column_indexer));
    committed = true;
    s = Status::OK();
  } else {
    s = Status::InternalError();
  }
  return s;
}


Status InvertedIndexer::remove_column_indexer(const std::string &field_name) {
  auto it = std::find_if(fields_.begin(), fields_.end(),
                         [&field_name](FieldSchema &cur_field) {
                           return cur_field.name() == field_name;
                         });
  auto column_indexer = (*this)[field_name];
  if (it == fields_.end() && !column_indexer) {
    LOG_ERROR("InvertedColumnIndexer[%s] doesn't exists in %s",
              field_name.c_str(), id().c_str());
    return Status::NotFound();
  }
  if (it == fields_.end() || !column_indexer) {
    LOG_ERROR("%s is in corrupted state", id().c_str());
    return Status::InternalError();
  }

  if (auto s = column_indexer->drop_storage(); !s.ok()) {
    LOG_ERROR("Failed to remove InvertedColumnIndexer[%s] in %s",
              field_name.c_str(), id().c_str());
    return s;
  }

  fields_.erase(it);
  indexers_.erase(field_name);
  LOG_INFO("Removed InvertedColumnIndexer[%s] in %s", field_name.c_str(),
           id().c_str());
  return Status::OK();
}


}  // namespace zvec
