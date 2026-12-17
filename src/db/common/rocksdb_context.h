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


#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <rocksdb/db.h>
#include <rocksdb/write_batch.h>
#include <zvec/ailego/io/file.h>
#include <zvec/db/status.h>


namespace zvec {

namespace rocksdb_detail {
// Link returns zero on success and the platform error number on failure.
using Link = int (*)(const char *, const char *);
std::shared_ptr<rocksdb::Env> NewCheckpointEnv(Link link);
}  // namespace rocksdb_detail

// A very thin wrapper around RocksDB
struct RocksdbContext {
 public:
  struct Args {
    std::string db_path;
    std::vector<std::string> column_names;
    std::shared_ptr<rocksdb::MergeOperator> merge_op;
    std::unordered_map<std::string, std::shared_ptr<rocksdb::MergeOperator>>
        per_cf_merge_ops;
    bool enable_hash_skiplist = false;
  };
  // Options borrow the Env. Keep it alive through DB destruction.
  std::shared_ptr<rocksdb::Env> env_;
  std::unique_ptr<rocksdb::DB> db_{nullptr};
  std::string db_path_;
  bool read_only_;
  bool enable_hash_skiplist_{false};
  std::vector<rocksdb::ColumnFamilyHandle *> cf_handles_;
  rocksdb::Options create_opts_;
  rocksdb::WriteOptions write_opts_;
  rocksdb::ReadOptions read_opts_;
  rocksdb::FlushOptions flush_opts_;
  std::unordered_map<std::string, std::shared_ptr<rocksdb::MergeOperator>>
      per_cf_merge_ops_;
  std::mutex mutex_;


 public:
  // Create a Rocksdb instance
  Status create(const std::string &db_path,
                std::shared_ptr<rocksdb::MergeOperator> merge_op = nullptr);


  // Create a Rocksdb instance
  Status create(const std::string &db_path,
                const std::vector<std::string> &column_names,
                std::shared_ptr<rocksdb::MergeOperator> merge_op = nullptr);


  // Open an existing Rocksdb instance
  Status open(const std::string &db_path, bool read_only = false,
              std::shared_ptr<rocksdb::MergeOperator> merge_op = nullptr);


  // Open an existing Rocksdb instance
  Status open(const std::string &db_path,
              const std::vector<std::string> &column_names,
              bool read_only = false,
              std::shared_ptr<rocksdb::MergeOperator> merge_op = nullptr);


  // Close and flush data if needed
  Status close();


  // Flush data
  Status flush();


  // Create a checkpoint
  Status create_checkpoint(const std::string &checkpoint_dir);


  // Get a column family
  rocksdb::ColumnFamilyHandle *get_cf(const std::string &cf_name);


  // Create a column family (uses per_cf_merge_ops_ if set for cf_name)
  Status create_cf(const std::string &cf_name);


  // Drop a column family
  Status drop_cf(const std::string &cf_name);


  // Reset a column family
  Status reset_cf(const std::string &cf_name);


  // Compact the database to improve read performance.
  Status compact(const std::vector<std::string> &column_names = {});


  // Get the size of the SST files
  size_t sst_file_size();


  // Get the estimated number of keys in the database
  size_t count();


  bool read_only() const {
    return read_only_;
  }


  // Create a Rocksdb instance from Args
  Status create(Args args);

  // Open an existing Rocksdb instance from Args
  Status open(Args args, bool read_only);


 private:
  using FILE = ailego::File;


  Status validate_and_set_db_path(const std::string &db_path,
                                  bool should_exist);

  void prepare_options(std::shared_ptr<rocksdb::MergeOperator> merge_op);

  Status flush_unlocked();

  rocksdb::Status compact_cf(rocksdb::ColumnFamilyHandle *cf);

  void delete_cf_handles();
};


}  // namespace zvec
