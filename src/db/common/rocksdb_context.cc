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


#include "rocksdb_context.h"
#include <algorithm>
#include <cerrno>
#include <system_error>
#ifdef __ANDROID__
#include <unistd.h>
#endif
#include <rocksdb/comparator.h>
#include <rocksdb/file_system.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/memtablerep.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>
#include <rocksdb/table_properties.h>
#include <rocksdb/utilities/checkpoint.h>
#include <zvec/ailego/logger/logger.h>


namespace zvec {

namespace rocksdb_detail {
namespace {
class AndroidCheckpointFileSystem final : public rocksdb::FileSystemWrapper {
 public:
  explicit AndroidCheckpointFileSystem(Link link)
      : FileSystemWrapper(rocksdb::FileSystem::Default()), link_(link) {}

  const char *Name() const override {
    return "zvec.AndroidCheckpointFileSystem";
  }

  rocksdb::IOStatus LinkFile(const std::string &src, const std::string &dst,
                             const rocksdb::IOOptions &,
                             rocksdb::IODebugContext *) override {
    using rocksdb::IOStatus;
    const int error = link_(src.c_str(), dst.c_str());
    if (error == 0) return IOStatus::OK();
    // Android can deny links even in writable directories. Checkpoint
    // retries with a copy only on NotSupported and reports any copy failure.
    if (error == EACCES || error == EPERM || error == EXDEV ||
        error == ENOTSUP) {
      return IOStatus::NotSupported("Hard links unavailable");
    }
    const auto message = std::generic_category().message(error);
    const auto context = "link " + src + " to " + dst;
    if (error == ENOSPC) {
      auto status = IOStatus::NoSpace(context, message);
      status.SetRetryable(true);
      return status;
    }
    if (error == ENOENT) return IOStatus::PathNotFound(context, message);
#ifdef ESTALE
    if (error == ESTALE) return IOStatus::IOError(IOStatus::kStaleFile);
#endif
    return IOStatus::IOError(context, message);
  }

 private:
  Link link_;
};
}  // namespace

std::shared_ptr<rocksdb::Env> NewCheckpointEnv(Link link) {
  return rocksdb::NewCompositeEnv(
      std::make_shared<AndroidCheckpointFileSystem>(link));
}
}  // namespace rocksdb_detail

Status RocksdbContext::create(
    const std::string &db_path,
    std::shared_ptr<rocksdb::MergeOperator> merge_op) {
  return create(Args{db_path, {}, std::move(merge_op), {}});
}


Status RocksdbContext::create(Args args) {
  per_cf_merge_ops_ = std::move(args.per_cf_merge_ops);
  enable_hash_skiplist_ = args.enable_hash_skiplist;

  std::lock_guard<std::mutex> lock(mutex_);

  if (db_) {
    LOG_ERROR("RocksDB[%s] is already opened", db_path_.c_str());
    return Status::PermissionDenied();
  }

  if (auto s = validate_and_set_db_path(args.db_path, false); !s.ok()) {
    return s;
  }

  create_opts_.create_if_missing = true;
  prepare_options(std::move(args.merge_op));

  rocksdb::DB *db;
  rocksdb::Status s = rocksdb::DB::Open(create_opts_, args.db_path, &db);
  if (!s.ok()) {
    LOG_ERROR("Failed to create RocksDB[%s], code[%d], reason[%s]",
              args.db_path.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError();
  }
  db_.reset(db);

  // Create every column family with one CreateColumnFamilies() call, which
  // writes and syncs the OPTIONS file once instead of once per family.
  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (const auto &column_name : args.column_names) {
    if (column_name == rocksdb::kDefaultColumnFamilyName) {
      continue;
    }
    rocksdb::ColumnFamilyOptions cf_options(create_opts_);
    auto it = per_cf_merge_ops_.find(column_name);
    if (it != per_cf_merge_ops_.end() && it->second) {
      cf_options.merge_operator = it->second;
    }
    cf_descriptors.emplace_back(column_name, cf_options);
  }
  std::vector<rocksdb::ColumnFamilyHandle *> created;
  if (!cf_descriptors.empty()) {
    s = db->CreateColumnFamilies(cf_descriptors, &created);
    if (!s.ok()) {
      // RocksDB stops at the first family it cannot create and returns the
      // handles it created before it. If it created them all, writing the
      // OPTIONS file failed.
      if (created.size() < cf_descriptors.size()) {
        LOG_ERROR(
            "Failed to create cf[%s] in RocksDB[%s], code[%d], reason[%s]",
            cf_descriptors[created.size()].name.c_str(), args.db_path.c_str(),
            s.code(), s.ToString().c_str());
      } else {
        LOG_ERROR(
            "Failed to write OPTIONS of RocksDB[%s], code[%d], reason[%s]",
            args.db_path.c_str(), s.code(), s.ToString().c_str());
      }
      for (auto *handle : created) {
        db->DestroyColumnFamilyHandle(handle);
      }
      db->Close();
      db_.reset();
      return Status::InternalError();
    }
  }

  // Same handle order as creating one family at a time: column_names order,
  // with the default family where it is listed, else last.
  bool has_default = false;
  size_t next = 0;
  for (const auto &column_name : args.column_names) {
    if (column_name == rocksdb::kDefaultColumnFamilyName) {
      cf_handles_.push_back(db->DefaultColumnFamily());
      has_default = true;
    } else {
      cf_handles_.push_back(created[next++]);
    }
  }
  if (!has_default) {
    cf_handles_.push_back(db->DefaultColumnFamily());
  }

  read_only_ = false;
  write_opts_.disableWAL = true;
  LOG_DEBUG("Created RocksDB[%s] with Args", args.db_path.c_str());
  return Status::OK();
}


Status RocksdbContext::create(
    const std::string &db_path, const std::vector<std::string> &column_names,
    std::shared_ptr<rocksdb::MergeOperator> merge_op) {
  return create(Args{db_path, column_names, std::move(merge_op), {}});
}


Status RocksdbContext::open(const std::string &db_path, bool read_only,
                            std::shared_ptr<rocksdb::MergeOperator> merge_op) {
  return open(Args{db_path, {}, std::move(merge_op), {}}, read_only);
}


Status RocksdbContext::open(Args args, bool read_only) {
  per_cf_merge_ops_ = std::move(args.per_cf_merge_ops);
  enable_hash_skiplist_ = args.enable_hash_skiplist;

  std::lock_guard<std::mutex> lock(mutex_);

  if (db_) {
    LOG_ERROR("RocksDB[%s] is already opened", db_path_.c_str());
    return Status::PermissionDenied();
  }

  if (auto s = validate_and_set_db_path(args.db_path, true); !s.ok()) {
    return s;
  }

  create_opts_.create_if_missing = false;
  prepare_options(std::move(args.merge_op));

  rocksdb::Status s;
  std::vector<std::string> existing_cf_names{};
  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors{};
  s = rocksdb::DB::ListColumnFamilies(create_opts_, args.db_path,
                                      &existing_cf_names);
  if (!s.ok()) {
    LOG_ERROR("Failed to list cf in RocksDB[%s], code[%d], reason[%s]",
              args.db_path.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError("Failed to list RocksDB column families: ",
                                 s.ToString());
  }

  auto make_cf_options = [&](const std::string &cf_name) {
    rocksdb::ColumnFamilyOptions cf_options(create_opts_);
    auto it = per_cf_merge_ops_.find(cf_name);
    if (it != per_cf_merge_ops_.end() && it->second) {
      cf_options.merge_operator = it->second;
    }
    return cf_options;
  };

  if (args.column_names.empty()) {
    for (const auto &column_name : existing_cf_names) {
      cf_descriptors.emplace_back(column_name, make_cf_options(column_name));
    }
  } else {
    bool has_default = false;
    for (const auto &column_name : args.column_names) {
      if (std::find(existing_cf_names.begin(), existing_cf_names.end(),
                    column_name) == existing_cf_names.end()) {
        LOG_ERROR("Column family[%s] does not exist in RocksDB[%s]",
                  column_name.c_str(), args.db_path.c_str());
        return Status::InvalidArgument();
      }
      if (column_name == rocksdb::kDefaultColumnFamilyName) {
        has_default = true;
      }
    }
    if (read_only) {
      for (const auto &column_name : args.column_names) {
        cf_descriptors.emplace_back(column_name, make_cf_options(column_name));
      }
      if (!has_default) {
        cf_descriptors.emplace_back(
            rocksdb::kDefaultColumnFamilyName,
            make_cf_options(rocksdb::kDefaultColumnFamilyName));
      }
    } else {
      for (const auto &column_name : existing_cf_names) {
        cf_descriptors.emplace_back(column_name, make_cf_options(column_name));
      }
    }
  }

  rocksdb::DB *db;
  if (read_only) {
    s = rocksdb::DB::OpenForReadOnly(create_opts_, args.db_path, cf_descriptors,
                                     &cf_handles_, &db);
  } else {
    s = rocksdb::DB::Open(create_opts_, args.db_path, cf_descriptors,
                          &cf_handles_, &db);
  }
  if (!s.ok()) {
    LOG_ERROR("Failed to open RocksDB[%s], code[%d], reason[%s]",
              args.db_path.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError("Failed to open RocksDB: ", s.ToString());
  }

  db_.reset(db);
  read_only_ = read_only;
  write_opts_.disableWAL = true;
  LOG_DEBUG("Opened RocksDB[%s] with Args", args.db_path.c_str());
  return Status::OK();
}


Status RocksdbContext::open(const std::string &db_path,
                            const std::vector<std::string> &column_names,
                            bool read_only,
                            std::shared_ptr<rocksdb::MergeOperator> merge_op) {
  return open(Args{db_path, column_names, std::move(merge_op), {}}, read_only);
}


Status RocksdbContext::validate_and_set_db_path(const std::string &db_path,
                                                bool should_exist) {
  if (db_path.empty()) {
    LOG_ERROR("RocksDB path cannot be empty");
    return Status::InvalidArgument();
  }

  if (FILE::IsExist(db_path)) {
    if (!should_exist) {
      LOG_ERROR("RocksDB path[%s] already exists", db_path.c_str());
      return Status::InvalidArgument();
    }
    if (!FILE::IsDirectory(db_path)) {
      LOG_ERROR("RocksDB path[%s] is not a directory", db_path.c_str());
      return Status::InvalidArgument();
    }
  } else {
    if (should_exist) {
      LOG_ERROR("RocksDB path[%s] does not exist", db_path.c_str());
      return Status::NotFound();
    }
  }

  db_path_ = db_path;
  return Status::OK();
}


void RocksdbContext::prepare_options(
    std::shared_ptr<rocksdb::MergeOperator> merge_op) {
#ifdef __ANDROID__
  static const auto android_env =
      rocksdb_detail::NewCheckpointEnv([](const char *src, const char *dst) {
        return ::link(src, dst) == 0 ? 0 : errno;
      });
  if (!env_) env_ = android_env;
#endif
  if (env_) create_opts_.env = env_.get();

  // Increase parallelism with default thread count (typically 16)
  create_opts_.IncreaseParallelism();

  // Optimize for level-based compaction style with default setting
  create_opts_.OptimizeLevelStyleCompaction();

  // TODO: enable compression?

  // Setting this to 1 means that when a memtable is full, it will be flushed
  // to disk immediately rather than being merged with other memtables
  create_opts_.min_write_buffer_number_to_merge = 1;

  // Set the block size for the arena memory allocator to 64KB, which controls
  // how much memory is allocated at a time for internal operations
  create_opts_.arena_block_size = 1024 * 64;

  // Do not create LOG.old when reopen
  create_opts_.keep_log_file_num = 1;

  // Warnings and errors only
  create_opts_.info_log_level = rocksdb::WARN_LEVEL;

  rocksdb::BlockBasedTableOptions table_options;

  // Turn on bloom filters
  table_options.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10, false));

  // Merge operator
  if (merge_op) {
    create_opts_.merge_operator = merge_op;
    create_opts_.max_successive_merges = 100;
    create_opts_.write_buffer_size = 8 << 20;
  }

  // Create default cache
  table_options.block_cache = nullptr;

  auto table_factory = NewBlockBasedTableFactory(table_options);
  create_opts_.table_factory.reset(table_factory);

  // Enable statistics
  create_opts_.statistics = rocksdb::CreateDBStatistics();

  // Disable external write buffer manager, let RocksDB manage it
  create_opts_.write_buffer_manager = nullptr;

  // Reduce preallocation size for manifest file to 512KB to save disk space
  create_opts_.manifest_preallocation_size = 512 * 1024;

  // Disable direct reads (use buffered I/O instead)
  create_opts_.use_direct_reads = false;

  // Hash skip list memtable for prefix-based lookups
  if (enable_hash_skiplist_) {
    create_opts_.prefix_extractor.reset(rocksdb::NewCappedPrefixTransform(8));
    create_opts_.memtable_factory.reset(rocksdb::NewHashSkipListRepFactory(
        1000000,  // bucket_count
        4,        // skiplist_height
        4         // skiplist_branching_factor
        ));
    create_opts_.allow_concurrent_memtable_write = false;
    read_opts_.total_order_seek = true;
  }
}


Status RocksdbContext::close() {
  std::lock_guard<std::mutex> lock(mutex_);

  if (db_ == nullptr) {
    LOG_ERROR("RocksDB[%s] is not opened", db_path_.c_str());
    return Status::InternalError();
  }

  if (!read_only_) {
    if (auto s = flush_unlocked(); !s.ok()) {
      LOG_ERROR("Failed to close RocksDB[%s] due to flush failure",
                db_path_.c_str());
      return s;
    }
  }

  delete_cf_handles();

  if (auto s = db_->Close(); s.ok()) {
    LOG_DEBUG("Closed RocksDB[%s]", db_path_.c_str());
    db_.reset();
    return Status::OK();
  } else {
    LOG_ERROR("Failed to close RocksDB[%s], code[%d], reason[%s]",
              db_path_.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError();
  }
}


Status RocksdbContext::flush_unlocked() {
  if (read_only_) {
    LOG_ERROR("Cannot flush RocksDB[%s] in read-only mode", db_path_.c_str());
    return Status::PermissionDenied();
  }

  for (const auto &cf : cf_handles_) {
    if (auto s = db_->Flush(flush_opts_, cf); !s.ok()) {
      LOG_ERROR("Failed to flush cf[%s] of RocksDB[%s], code[%d], reason[%s]",
                cf->GetName().c_str(), db_path_.c_str(), s.code(),
                s.ToString().c_str());
      return Status::InternalError();
    }
  }

  if (auto s = db_->Flush(flush_opts_); s.ok()) {
    LOG_DEBUG("Flushed RocksDB[%s]", db_path_.c_str());
    return Status::OK();
  } else {
    LOG_ERROR("Failed to flush Rocksdb[%s], code[%d], reason[%s]",
              db_path_.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError();
  }
}


Status RocksdbContext::flush() {
  std::lock_guard<std::mutex> lock(mutex_);
  return flush_unlocked();
}


Status RocksdbContext::create_checkpoint(const std::string &checkpoint_dir) {
  std::lock_guard<std::mutex> lock(mutex_);

  rocksdb::Checkpoint *cp{nullptr};
  if (auto s = rocksdb::Checkpoint::Create(db_.get(), &cp); !s.ok()) {
    LOG_ERROR(
        "Failed to create a checkpoint object of Rocksdb[%s], code[%d], "
        "reason[%s]",
        db_path_.c_str(), s.code(), s.ToString().c_str());
    return Status::InternalError();
  }

  if (auto s = cp->CreateCheckpoint(checkpoint_dir); s.ok()) {
    LOG_DEBUG("Created a checkpoint of Rocksdb[%s] to [%s]", db_path_.c_str(),
              checkpoint_dir.c_str());
    delete cp;
    return Status::OK();
  } else {
    LOG_ERROR(
        "Failed to create a checkpoint of Rocksdb[%s], code[%d], reason[%s]",
        db_path_.c_str(), s.code(), s.ToString().c_str());
    delete cp;
    return Status::InternalError();
  }
}


rocksdb::ColumnFamilyHandle *RocksdbContext::get_cf(
    const std::string &cf_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto cf_handle : cf_handles_) {
    if (cf_handle->GetName() == cf_name) {
      return cf_handle;
    }
  }
  return nullptr;
}


Status RocksdbContext::create_cf(const std::string &cf_name) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (cf_name == rocksdb::kDefaultColumnFamilyName) {
    LOG_ERROR("Forbidden to create default cf in RocksDB[%s]",
              db_path_.c_str());
    return Status::InvalidArgument();
  }

  for (auto cf_handle : cf_handles_) {
    if (cf_handle->GetName() == cf_name) {
      LOG_ERROR("Column family[%s] already exists in RocksDB[%s]",
                cf_name.c_str(), db_path_.c_str());
      return Status::InvalidArgument();
    }
  }

  rocksdb::ColumnFamilyHandle *cf_handle{nullptr};
  rocksdb::ColumnFamilyOptions cf_options(create_opts_);
  auto it = per_cf_merge_ops_.find(cf_name);
  if (it != per_cf_merge_ops_.end() && it->second) {
    cf_options.merge_operator = it->second;
  }
  auto s = db_->CreateColumnFamily(cf_options, cf_name, &cf_handle);
  if (s.ok()) {
    cf_handles_.push_back(cf_handle);
    LOG_DEBUG("Created cf[%s] in RocksDB[%s]", cf_name.c_str(),
              db_path_.c_str());
    return Status::OK();
  } else {
    LOG_ERROR("Failed to create cf[%s] in RocksDB[%s], code[%d], reason[%s]",
              cf_name.c_str(), db_path_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
}


Status RocksdbContext::drop_cf(const std::string &cf_name) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (cf_name == rocksdb::kDefaultColumnFamilyName) {
    LOG_ERROR("Forbidden to drop default cf in RocksDB[%s]", db_path_.c_str());
    return Status::InvalidArgument();
  }

  auto it = std::find_if(cf_handles_.begin(), cf_handles_.end(),
                         [&cf_name](rocksdb::ColumnFamilyHandle *handle) {
                           return handle->GetName() == cf_name;
                         });
  if (it == cf_handles_.end()) {
    LOG_WARN("Failed to find column family[%s] in RocksDB[%s]", cf_name.c_str(),
             db_path_.c_str());
    return Status::OK();
  }

  auto s = db_->DropColumnFamily(*it);
  if (s.ok()) {
    delete *it;
    cf_handles_.erase(it);
    LOG_DEBUG("Dropped cf[%s] in RocksDB[%s]", cf_name.c_str(),
              db_path_.c_str());
    return Status::OK();
  } else {
    LOG_ERROR("Failed to drop cf[%s] in RocksDB[%s], code[%d], reason[%s]",
              cf_name.c_str(), db_path_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
}


Status RocksdbContext::reset_cf(const std::string &cf_name) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (cf_name == rocksdb::kDefaultColumnFamilyName) {
    LOG_ERROR("Forbidden to reset default cf in RocksDB[%s]", db_path_.c_str());
    return Status::InvalidArgument();
  }

  rocksdb::ColumnFamilyHandle *cf_handle{nullptr};
  size_t index = 0;
  for (size_t i = 0; i < cf_handles_.size(); ++i) {
    if (cf_handles_[i]->GetName() == cf_name) {
      cf_handle = cf_handles_[i];
      index = i;
      break;
    }
  }
  if (cf_handle == nullptr) {
    LOG_ERROR("Column family[%s] does not exist in RocksDB[%s]",
              cf_name.c_str(), db_path_.c_str());
    return Status::InvalidArgument();
  }

  auto options = db_->GetOptions(cf_handle);
  auto s = db_->DropColumnFamily(cf_handle);
  if (!s.ok()) {
    LOG_ERROR("Failed to drop cf[%s] in RocksDB[%s], code[%d], reason[%s]",
              cf_name.c_str(), db_path_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
  delete cf_handle;

  rocksdb::ColumnFamilyHandle *new_cf_handle{nullptr};
  s = db_->CreateColumnFamily(options, cf_name, &new_cf_handle);
  if (s.ok()) {
    cf_handles_[index] = new_cf_handle;
    LOG_DEBUG("Reset cf[%s] in RocksDB[%s]", cf_name.c_str(), db_path_.c_str());
    return Status::OK();
  } else {
    cf_handles_.erase(cf_handles_.begin() + index);
    LOG_ERROR("Failed to create cf[%s] in RocksDB[%s], code[%d], reason[%s]",
              cf_name.c_str(), db_path_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
}


namespace {

struct CompactionRange {
  std::string begin;
  std::string end;
};

rocksdb::Status collect_compaction_ranges(
    rocksdb::DB &db, rocksdb::ColumnFamilyHandle *cf,
    std::vector<CompactionRange> *ranges) {
  rocksdb::TablePropertiesCollection properties;
  auto s = db.GetPropertiesOfAllTables(cf, &properties);
  if (!s.ok()) {
    return s;
  }

  rocksdb::ColumnFamilyMetaData meta;
  db.GetColumnFamilyMetaData(cf, &meta);
  if (meta.file_count == 0) {
    return rocksdb::Status::OK();
  }

  const auto small_file_limit = db.GetOptions(cf).target_file_size_base / 4;
  const auto should_combine = [small_file_limit](const auto &left,
                                                 const auto &right) {
    // Require a comparable neighbor so appending a single tiny SST cannot
    // repeatedly rewrite a much larger accumulated file.
    const auto [smaller, larger] = std::minmax(left.size, right.size);
    return larger < small_file_limit && smaller >= larger / 4;
  };

  for (const auto &level : meta.levels) {
    const auto &files = level.files;
    bool extend_range = false;
    for (size_t i = 0; i < files.size(); ++i) {
      const auto &file = files[i];
      auto it = properties.find(file.directory + "/" + file.relative_filename);
      bool selected =
          it == properties.end() || it->second->num_merge_operands > 0;
      if (level.level > 0) {
        selected = selected || (i > 0 && should_combine(files[i - 1], file)) ||
                   (i + 1 < files.size() && should_combine(file, files[i + 1]));
      }
      if (selected) {
        if (extend_range) {
          ranges->back().end = file.largestkey;
        } else {
          ranges->push_back({file.smallestkey, file.largestkey});
        }
      }
      extend_range = selected && level.level > 0;
    }
  }
  return rocksdb::Status::OK();
}

}  // namespace


rocksdb::Status RocksdbContext::compact_cf(rocksdb::ColumnFamilyHandle *cf) {
  rocksdb::CompactRangeOptions options;
  auto s = db_->CompactRange(options, cf, nullptr, nullptr);
  if (!s.ok()) {
    return s;
  }

  std::vector<CompactionRange> ranges;
  s = collect_compaction_ranges(*db_, cf, &ranges);
  if (!s.ok() || ranges.empty()) {
    return s;
  }

  options.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  const auto *comparator = cf->GetComparator();
  std::sort(ranges.begin(), ranges.end(), [&](const auto &a, const auto &b) {
    return comparator->Compare(a.begin, b.begin) < 0;
  });
  for (size_t i = 0; i < ranges.size();) {
    auto &range = ranges[i++];
    while (i < ranges.size() &&
           comparator->Compare(ranges[i].begin, range.end) <= 0) {
      if (comparator->Compare(range.end, ranges[i].end) < 0) {
        range.end = ranges[i].end;
      }
      ++i;
    }
    rocksdb::Slice begin(range.begin), end(range.end);
    s = db_->CompactRange(options, cf, &begin, &end);
    if (!s.ok()) {
      return s;
    }
  }
  return rocksdb::Status::OK();
}


void RocksdbContext::delete_cf_handles() {
  for (auto cf : cf_handles_) {
    db_->DestroyColumnFamilyHandle(cf);
  }
  cf_handles_.clear();
}


Status RocksdbContext::compact(const std::vector<std::string> &column_names) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (read_only_) {
    LOG_ERROR("Cannot compact RocksDB[%s] in read-only mode", db_path_.c_str());
    return Status::PermissionDenied();
  }

  std::vector<rocksdb::ColumnFamilyHandle *> selected;
  if (column_names.empty()) {
    selected = cf_handles_;
  } else {
    for (const auto &name : column_names) {
      auto it =
          std::find_if(cf_handles_.begin(), cf_handles_.end(),
                       [&name](auto *cf) { return cf->GetName() == name; });
      if (it == cf_handles_.end()) {
        LOG_ERROR("Column family[%s] does not exist in RocksDB[%s]",
                  name.c_str(), db_path_.c_str());
        return Status::InvalidArgument();
      }
      if (std::find(selected.begin(), selected.end(), *it) == selected.end()) {
        selected.push_back(*it);
      }
    }
  }

  for (auto *cf : selected) {
    if (auto s = compact_cf(cf); !s.ok()) {
      LOG_ERROR("Failed to compact cf[%s] of RocksDB[%s], code[%d], reason[%s]",
                cf->GetName().c_str(), db_path_.c_str(), s.code(),
                s.ToString().c_str());
      return Status::InternalError();
    }
  }
  return Status::OK();
}


size_t RocksdbContext::sst_file_size() {
  uint64_t int_num = 0;
  if (db_->GetIntProperty("rocksdb.live-sst-files-size", &int_num)) {
    return int_num;
  } else {
    return 0;
  }
}


size_t RocksdbContext::count() {
  uint64_t int_num = 0;
  if (db_->GetIntProperty("rocksdb.estimate-num-keys", &int_num)) {
    return int_num;
  } else {
    return 0;
  }
}
}  // namespace zvec
