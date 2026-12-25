// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <future>
#include <shared_mutex>
#include "fts_active_buffer.h"
#include "fts_indexer.h"
#include "fts_run.h"

namespace zvec::fts {

class FtsEncoderPool;

struct FtsWritingOptions {
  static FtsWritingOptions WithBudget(std::shared_ptr<FtsWriteBudget> budget) {
    FtsWritingOptions options;
    options.memory = std::move(budget);
    return options;
  }
  size_t active_bytes{64u << 20};
  size_t prepare_bytes{32u << 20};
  size_t soft_runs{8};
  size_t hard_runs{FtsWritingDescriptor::kMaxRuns};
  size_t document_spill_bytes{FtsWriteBudget::kMaxDocumentBytes};
  uint64_t temporary_bytes_per_job{UINT64_C(4) << 30};
  uint64_t max_uncheckpointed_bytes{UINT64_C(4) << 30};
  uint64_t max_retired_bytes{UINT64_C(4) << 30};
  std::shared_ptr<FtsWriteBudget> memory;
};

// A single externally serialized parent writer. Background encoders own
// immutable inputs and never acquire the caller's locks. Only the foreground
// publishes their results. A reader is used under the collection read lock.
class FtsWritingIndex {
 public:
  using Ptr = std::unique_ptr<FtsWritingIndex>;
  using Fields = std::vector<std::optional<std::string_view>>;
  static Result<Ptr> Open(std::string directory, uint32_t segment,
                          uint32_t block, bool mmap,
                          const CollectionSchema &schema,
                          FtsRetirementQueue::Pointer retirement,
                          std::shared_ptr<FtsReadBudget> read_budget,
                          FtsWritingOptions options = {},
                          const FtsWritingDescriptor *checkpoint = nullptr);
  ~FtsWritingIndex();

  Result<std::unique_ptr<PreparedFtsDocument>> prepare(const Fields &values);
  void cancel(std::unique_ptr<PreparedFtsDocument> doc);
  void apply(PreparedFtsDocument &doc);
  Result<FtsColumnIndexerPtr> reader(const std::string &field) const;
  Status flush();
  Status import_legacy(const FtsIndexer &legacy,
                       const FtsIndexer::CustomTarget &target,
                       const std::atomic<bool> *stop_flag = nullptr);
  // Consume a private single-field DDL builder into its final container.
  // After this call the active buffer is frozen and accepts no more rows.
  Result<format::FieldMetadata> finish_rebuilt_field(
      format::FieldMetadata identity, FtsContainerWriter *writer,
      uint32_t ordinal);
  Result<FtsIndexer::Ptr> seal(const FtsIndexer::CustomTarget &target,
                               const DurableFile::Hook &hook = {});
  Result<FtsWritingDescriptor> checkpoint(uint64_t epoch);
  void preserve_checkpoint();
  void publish_checkpoint();
  void retire_checkpoint();
  uint32_t rows() const;
  FtsWriteBudget::Usage memory_usage() const {
    return options_.memory->usage();
  }
  bool needs_checkpoint(uint64_t wal_bytes) const;
  size_t flush_count() const {
    return flush_count_;
  }
  size_t merge_count() const {
    return merge_count_;
  }
  // File footprints of accepted flushes (including direct one-row runs)
  // and merges in this session. Checkpoint inputs and legacy import are
  // excluded. Each merge input file counts once regardless of page reuse.
  struct IoStats {
    uint64_t flush_output_bytes{0};
    uint64_t merge_input_bytes{0}, merge_output_bytes{0};
    FtsSpoolStats flush_spools, merge_spools;
  };
  const IoStats &io_stats() const {
    return io_stats_;
  }
  uint64_t run_file_bytes() const;

 private:
  using Run = std::shared_ptr<FtsRun>;
  using Job = std::future<Result<Run>>;
  FtsWritingIndex() = default;
  Status freeze();
  Status publish_flush();
  Status schedule_merge();
  Status publish_merge();
  Status encode(uint32_t begin, FtsRun::OpenField open_field,
                FtsWriteBudget::Part part, Job *job, uint64_t temporary_bytes);
  Status start_flush();

  // Protects root replacement while readers capture the previously published
  // rows. Tokenization, run encoding, retirement and waits do not hold it.
  mutable std::shared_mutex roots_mtx_;
  std::string directory_;
  uint32_t segment_{0}, block_{0}, active_begin_{0};
  bool mmap_{false};
  FieldSchemaPtrList fields_;
  FtsWritingSchema::Ptr analysis_;
  FtsWritingOptions options_;
  FtsRetirementQueue::Pointer retirement_;
  std::shared_ptr<FtsReadBudget> read_budget_;
  format::Identity writer_id_{};
  format::Digest schema_id_{};
  std::shared_ptr<FtsActiveBuffer> active_, frozen_;
  std::vector<Run> runs_, committed_;
  size_t merge_first_{0}, merge_size_{0}, flush_count_{0}, merge_count_{0};
  IoStats io_stats_;
  // Workers capture only immutable inputs and run creation parameters.
  std::shared_ptr<FtsEncoderPool> encoder_pool_;
  Job flush_job_, merge_job_;
};

}  // namespace zvec::fts
