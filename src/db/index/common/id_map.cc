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

#include "id_map.h"
#include <cstring>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"


namespace zvec {

namespace {

Status decode_doc_id(const rocksdb::Status &status, const rocksdb::Slice &value,
                     const std::string &key, uint64_t *doc_id) {
  if (status.IsNotFound()) {
    *doc_id = INVALID_DOC_ID;
    return Status::OK();
  }
  if (!status.ok()) {
    return Status::InternalError("Failed to read IDMap key [", key,
                                 "]: ", status.ToString());
  }
  if (value.size() != sizeof(*doc_id)) {
    return Status::InternalError("Invalid document ID size for IDMap key [",
                                 key, "]");
  }
  std::memcpy(doc_id, value.data(), sizeof(*doc_id));
  return Status::OK();
}

}  // namespace

Status IDMap::open(const std::string &working_dir, bool create_if_missing,
                   bool read_only) {
  if (opened_) {
    LOG_ERROR("IDMap is already opened");
    return Status::InternalError();
  }

  Status s;
  if (FILE::IsExist(working_dir)) {
    if (!FILE::IsDirectory(working_dir)) {
      LOG_ERROR("IDMap path[%s] is not a directory", working_dir.c_str());
      return Status::InvalidArgument();
    }
    s = rocksdb_context_.open(working_dir, read_only);
  } else {
    if (!create_if_missing) {
      LOG_ERROR("IDMap path[%s] does not exist", working_dir.c_str());
      return Status::NotFound();
    }
    s = rocksdb_context_.create(working_dir);
  }
  if (s.ok()) {
    LOG_INFO("Opened IDMap[%s]", working_dir.c_str());
    working_dir_ = working_dir;
    opened_ = true;
  } else {
    LOG_ERROR("Failed to open IDMap[%s]", working_dir.c_str());
  }
  return s;
}


IDMap::Ptr IDMap::CreateAndOpen(const std::string &collection_name,
                                const std::string &working_dir,
                                bool create_if_missing, bool read_only) {
  IDMap::Ptr id_map = std::make_shared<IDMap>(collection_name);
  if (id_map->open(working_dir, create_if_missing, read_only).ok()) {
    return id_map;
  } else {
    return nullptr;
  }
}


Status IDMap::close() {
  if (!opened_) {
    return Status::OK();
  }

  Status status = rocksdb_context_.close();
  if (status.ok()) {
    opened_ = false;
    LOG_INFO("Closed IDMap[%s]", working_dir_.c_str());
  } else {
    LOG_ERROR("Failed to close IDMap[%s]", working_dir_.c_str());
  }
  return status;
}


Status IDMap::flush() {
  if (!opened_) {
    return Status::FailedPrecondition("Cannot flush a closed ID map");
  }

  auto s = rocksdb_context_.flush();
  if (s.ok()) {
    LOG_INFO("Flushed IDMap[%s]", working_dir_.c_str());
  } else {
    LOG_ERROR("Failed to flush IDMap[%s]", working_dir_.c_str());
    return s;
  }
  // The data is durable already; a failed merge is retried on the next flush
  merge_small_files(kFlushCompactMinFiles, true);
  return Status::OK();
}


Status IDMap::compact() {
  if (!opened_) {
    return Status::InternalError();
  }
  return merge_small_files(2, false);
}


// Ascending keys make every flushed SST a trivial move that leveled compaction
// never merges with its neighbours. Walk each level from its largest key down
// and merge runs of adjacent small files. With size_ratio, a run takes in an
// older file only while it is no bigger than the newer ones combined, so a
// byte is rewritten O(log(small / flush size)) times. Full-size files are
// never touched.
Status IDMap::merge_small_files(size_t min_files, bool size_ratio) {
  std::lock_guard<std::mutex> lock(rocksdb_context_.mutex_);
  auto *db = rocksdb_context_.db_.get();
  rocksdb::ColumnFamilyMetaData meta;
  db->GetColumnFamilyMetaData(&meta);
  const uint64_t small = db->GetOptions().target_file_size_base / 4;

  // kForceOptimized: the files sit in the bottommost level, which the default
  // kIfHaveCompactionFilter skips.
  rocksdb::CompactRangeOptions opts;
  opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;

  for (const auto &level : meta.levels) {
    if (level.level == 0) {
      continue;  // L0 files overlap; RocksDB compacts them on its own
    }
    const auto &files = level.files;  // sorted by key for levels > 0
    for (size_t end = files.size(); end > 0;) {
      if (files[end - 1].size >= small) {
        --end;
        continue;
      }
      size_t begin = end - 1;
      uint64_t run_size = files[begin].size;
      while (begin > 0 && files[begin - 1].size < small &&
             (!size_ratio || files[begin - 1].size <= run_size)) {
        run_size += files[--begin].size;
      }
      if (end - begin >= min_files) {
        rocksdb::Slice first(files[begin].smallestkey);
        rocksdb::Slice last(files[end - 1].largestkey);
        auto s = db->CompactRange(opts, &first, &last);
        if (!s.ok()) {
          LOG_ERROR("Failed to compact IDMap[%s], code[%d], reason[%s]",
                    working_dir_.c_str(), s.code(), s.ToString().c_str());
          return Status::InternalError();
        }
        LOG_INFO("Compacted %zu SSTs (%zu bytes) at L%d of IDMap[%s]",
                 end - begin, (size_t)run_size, level.level,
                 working_dir_.c_str());
      }
      end = begin;
    }
  }
  return Status::OK();
}


Status IDMap::create_snapshot(const std::string &snapshot_dir) {
  if (!opened_) {
    return Status::FailedPrecondition("Cannot snapshot a closed ID map");
  }
  return rocksdb_context_.create_checkpoint(snapshot_dir);
}


Status IDMap::upsert(const std::string &key, uint64_t doc_id) {
  if (!opened_) {
    return Status::FailedPrecondition("Cannot write to a closed ID map");
  }

  rocksdb::Slice value((const char *)&doc_id, sizeof(uint64_t));
  auto s = rocksdb_context_.db_->Put(rocksdb_context_.write_opts_, key, value);
  if (s.ok()) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to put [%s, %zu] into IDMap[%s], code[%d], reason[%s]",
              key.c_str(), (size_t)doc_id, working_dir_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
}


Status IDMap::remove(const std::string &key) {
  if (!opened_) {
    return Status::FailedPrecondition("Cannot remove from a closed ID map");
  }
  auto status = rocksdb_context_.db_->Delete(rocksdb_context_.write_opts_, key);
  if (!status.ok()) {
    return Status::InternalError("Failed to delete IDMap key [", key,
                                 "]: ", status.ToString());
  }
  return Status::OK();
}


Status IDMap::get(const std::string &key, uint64_t *doc_id) const {
  if (!opened_) {
    return Status::FailedPrecondition("Cannot read a closed ID map");
  }
  auto *db = rocksdb_context_.db_.get();
  rocksdb::PinnableSlice value;
  auto status = db->Get(rocksdb_context_.read_opts_, db->DefaultColumnFamily(),
                        key, &value);
  return decode_doc_id(status, value, key, doc_id);
}


Status IDMap::multi_get(const std::vector<std::string> &keys,
                        std::vector<uint64_t> *doc_ids) const {
  if (!opened_) {
    doc_ids->clear();
    return Status::FailedPrecondition("Cannot read a closed ID map");
  }
  if (keys.empty()) {
    doc_ids->clear();
    return Status::OK();
  }
  if (keys.size() == 1) {
    doc_ids->resize(1);
    auto status = get(keys.front(), &doc_ids->front());
    if (!status.ok()) doc_ids->clear();
    return status;
  }

  std::vector<rocksdb::Slice> slice_keys(keys.begin(), keys.end());
  std::vector<rocksdb::PinnableSlice> pinnable_values;
  pinnable_values.resize(keys.size());
  std::vector<rocksdb::Status> statuses;
  statuses.resize(keys.size());

  auto db = rocksdb_context_.db_.get();

  db->MultiGet(rocksdb_context_.read_opts_, db->DefaultColumnFamily(),
               slice_keys.size(), slice_keys.data(), pinnable_values.data(),
               statuses.data(), false);

  doc_ids->resize(keys.size());
  for (size_t i = 0; i < keys.size(); i++) {
    auto status =
        decode_doc_id(statuses[i], pinnable_values[i], keys[i], &(*doc_ids)[i]);
    if (!status.ok()) {
      doc_ids->clear();
      return status;
    }
  }

  return Status::OK();
}


size_t IDMap::storage_size_in_bytes() {
  return opened_ ? rocksdb_context_.sst_file_size() : 0;
}


size_t IDMap::count() {
  return opened_ ? rocksdb_context_.count() : 0;
}


}  // namespace zvec
