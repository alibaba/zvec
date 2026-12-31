// Copyright 2025-present the zvec project
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <limits>
#include <memory>
#include <zvec/core/framework/index_segment_storage.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec {
namespace core {

class SegmentStorageAccess {
  using Nested = IndexSegmentStorage::Segment;

 public:
  template <class Capability>
  static bool HasBacking(const IndexStorage::Segment *segment) {
    while (auto *nested = dynamic_cast<const Nested *>(segment))
      segment = nested->parent_.get();
    return dynamic_cast<const Capability *>(segment) != nullptr;
  }

  // Translate a range through every enclosing segment before using the leaf.
  template <class Capability>
  static Capability *ResolveRange(IndexStorage::Segment *segment,
                                  size_t &offset, size_t bytes) {
    while (auto *nested = dynamic_cast<Nested *>(segment)) {
      if (offset > nested->data_size_ || bytes > nested->data_size_ - offset ||
          offset > SIZE_MAX - nested->data_offset_)
        return nullptr;
      offset += nested->data_offset_;
      segment = nested->parent_.get();
    }
    return dynamic_cast<Capability *>(segment);
  }
};

// A registered byte range is either pinned whole or streamed through one
// workspace. In the latter case each read may consume up to window_bytes.
struct RangeScan {
  IndexStorage::MemoryBlock whole;
  std::shared_ptr<IndexStorage::Segment::ScatterBlock::Workspace> workspace;
  size_t window_bytes{0};
};

class ChunkReadSegment : public IndexStorage::Segment {
 public:
  struct ReadChunk {
    size_t offset;
    size_t size;
  };
  using ReadChunks = ailego::BudgetedVector<ReadChunk>;
  virtual int set_read_chunks(const ReadChunks &chunks) = 0;
  // Register optional, segment-relative scan windows without reading data.
  virtual void hint_scan_windows(size_t offset, size_t bytes,
                                 size_t window) = 0;
  // Keep room for concurrent caller scratch when selecting the read window.
  // unit_bytes is the smallest indivisible read, except for a short tail.
  virtual size_t workspace_charge(size_t bytes) const = 0;
  virtual int open_range(size_t offset, size_t length, size_t unit_bytes,
                         size_t preferred_bytes, RangeScan &scan,
                         size_t reserved_bytes = 0) = 0;
  virtual int read_stream(const RangeScan &scan, size_t offset, size_t bytes,
                          ScatterBlock &out) = 0;
};

// Read-only storage for immutable files. All payload capacity is charged to
// MemoryLimitPool before allocation. Atomic chunk pins protect readers while
// the process-wide BlockEvictionQueue controls cache residency.
class ChunkReadStorage : public IndexStorage {
 public:
  struct Stats {
    uint64_t cache_hits{0}, fills{0}, replacements{0};
    uint64_t io_calls{0}, io_bytes{0}, copied_bytes{0}, workspace_waits{0};
    uint64_t trims{0}, cache_bytes{0}, workspace_bytes{0}, metadata_bytes{0};
    uint64_t backing_reuses{0}, backing_reuse_scans{0};
  };

  ChunkReadStorage() = default;
  ~ChunkReadStorage() override;
  int init(const ailego::Params &) override;
  int cleanup() override;
  int open(const std::string &, bool) override;
  int close() override;
  int flush() override;
  int append(const std::string &, size_t) override;
  void refresh(uint64_t) override;
  uint64_t check_point() const override;
  Segment::Pointer get(const std::string &, int = 0) override;
  std::map<std::string, Segment::Pointer> get_all() const override;
  bool has(const std::string &) const override;
  uint32_t magic() const override;
  MemoryBlock::MemoryBlockType memory_block_type() const override;
  std::string file_path() const override;
  Stats stats() const;

 private:
  friend struct ChunkReadStorageTestPeer;
  void set_posting_epoch_for_test(uint64_t epoch);

  struct State;
  class ReadSegment;
  std::shared_ptr<State> state_;
  size_t cache_bytes_{std::numeric_limits<size_t>::max()};
  size_t max_read_bytes_{4UL << 20};
  size_t workspace_count_{8};
  size_t wait_ms_{100};
  int64_t header_offset_{0}, footer_offset_{0};
  bool checksum_{false}, direct_io_{true}, adaptive_{false};
};

inline bool IsChunkReadStorage(const IndexStorage::Pointer &storage) {
  return dynamic_cast<const ChunkReadStorage *>(storage.get()) != nullptr;
}

// A chunk lease uses reusable scratch even though its bytes are
// charged to the same pool as buffer-backed page leases.
inline bool IsBufferPoolStorage(const IndexStorage::Pointer &storage) {
  return storage && (storage->memory_block_type() ==
                         IndexStorage::MemoryBlock::MBT_BUFFERPOOL ||
                     IsChunkReadStorage(storage));
}

// Factory name: ChunkReadStorage. Existing BufferReadStorage parameters for
// container offsets and checksum validation also apply.
inline constexpr const char *CHUNK_READ_STORAGE_CACHE_BYTES =
    "proxima.chunk_read_storage.cache_bytes";
inline constexpr const char *CHUNK_READ_STORAGE_MAX_READ_BYTES =
    "proxima.chunk_read_storage.max_read_bytes";
inline constexpr const char *CHUNK_READ_STORAGE_WORKSPACE_COUNT =
    "proxima.chunk_read_storage.workspace_count";
inline constexpr const char *CHUNK_READ_STORAGE_WAIT_MS =
    "proxima.chunk_read_storage.wait_ms";
inline constexpr const char *CHUNK_READ_STORAGE_DIRECT_IO =
    "proxima.chunk_read_storage.direct_io";
// Scale the slot count and retained workspace size at open. Backing is
// always acquired on demand. Scan windows keep the configured read size.
inline constexpr const char *CHUNK_READ_STORAGE_ADAPTIVE =
    "proxima.chunk_read_storage.adaptive";
}  // namespace core
}  // namespace zvec
