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

#include <map>
#include <string_view>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/container/lazy_map.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_format.h>

namespace zvec {
namespace core {

/*! Index Mapping
 */
class IndexMapping {
 public:
  /*! Index Mapping Segment
   */
  class Segment {
   public:
    //! Constructor
    Segment() = default;

    //! Constructor
    Segment(IndexFormat::SegmentMeta *segmeta) : meta_(segmeta) {}

    //! Flush the segment
    bool flush() const {
      ailego_false_if_false(this->meta_ && this->data_);
      return ailego::File::MemoryFlush(
          this->data_, this->meta_->data_size + this->meta_->padding_size);
    }

    //! Retrieve mapping address of the segment
    void *data() const {
      return data_;
    }

    //! Retrieve pointer of SegmentMeta
    IndexFormat::SegmentMeta *meta() const {
      return meta_;
    }

    //! Retrieve dirty flag of the segment
    bool dirty() const {
      return dirty_;
    }

    //! Set the segment as dirty
    void set_dirty() const {
      dirty_ = true;
    }

   private:
    friend class IndexMapping;

    //! Set the mapping address of the segment
    void set_data(void *addr) {
      data_ = addr;
    }

    //! Clear the dirty flag
    void reset_dirty() const {
      dirty_ = false;
    }

   private:
    //! Members
    IndexFormat::SegmentMeta *meta_{nullptr};
    void *data_{nullptr};
    mutable bool dirty_{false};
    bool file_backed_{false};
    bool unpublished_{false};
  };

  struct SegmentInfo {
    Segment segment;
    uint64_t segment_header_start_offset;
    IndexFormat::MetaHeader *segment_header;
  };

  //! Constructor
  IndexMapping() = default;

  IndexMapping(IndexMapping &&rhs) noexcept {
    swap(rhs);
  }
  IndexMapping &operator=(IndexMapping &&rhs) noexcept {
    IndexMapping replacement(std::move(rhs));
    swap(replacement);
    return *this;
  }
  ~IndexMapping() {
    close();
  }

  //! Open a index file
  int open(const std::string &path, bool cow, bool full_mode);

  //! Create a index file
  int create(const std::string &path, size_t segs_size);

  //! Create a new index file without replacing an existing path.
  int create_exclusive(const std::string &path, size_t segs_size);

  //! Initialize only the empty file held by the temporary owner.
  int init_temporary(const std::string &path, size_t segs_size,
                     const ailego::File::Identity &owner, int dir_fd = -1);

  ailego::File::Identity file_identity() const {
    return file_.identity();
  }

  //! Close the index
  void close();

  //! Refresh meta information (checksum, update time, etc.)
  void refresh(uint64_t check_point);

  //! Append a segment into index
  int append(const std::string &id, size_t size);

  //! Map a segment by id
  Segment *map(const std::string &id, bool warmup, bool lock);

  //! Unmap a segment by id
  void unmap(const std::string &id);

  //! Unmap all segments
  void unmap_all();

  //! Flush the index mapping
  int flush();

  //! Test if the segment is exist
  bool has(const std::string &id) const {
    return (segments_.find(id) != segments_.end());
  }

  //! Snapshot segment names; callers synchronize against append/close.
  std::vector<std::string> segment_ids() const {
    std::vector<std::string> ids;
    ids.reserve(segments_.size());
    for (const auto &entry : segments_) ids.emplace_back(entry.first);
    return ids;
  }

  //! Retrieve count of segments
  size_t segment_count() const {
    return segments_.size();
  }

  //! Retrieve size of index mapping
  size_t index_size() const {
    return index_size_;
  }

  //! Retrieve magic number of index
  uint32_t magic() const {
    return (header_ ? header_->magic : 0);
  }

  //! Retrieve header information
  const IndexFormat::MetaHeader &header() const {
    return *header_;
  }

  //! Retrieve footer information
  const IndexFormat::MetaFooter &footer() const {
    return *footer_;
  }

  bool huge_page() const {
    return huge_page_;
  }

  //! Test if any data needs to be flushed to disk
  bool is_header_dirty() const {
    return header_dirty_;
  }

 protected:
  //! Initialize index file mapping
  int init_index_mapping(size_t len);

  bool ishugetlbfs(const std::string &path) const;

  int init_meta_section();
  int init_hugepage_meta_section();

 public:
  //! Disable them
  IndexMapping(const IndexMapping &) = delete;
  IndexMapping &operator=(const IndexMapping &) = delete;

 private:
  friend class HnswBuildDumper;

  int create_impl(const std::string &path, size_t seg_meta_capacity,
                  bool exclusive, int dir_fd = -1,
                  const ailego::File::Identity *owner = nullptr);
  void reset_mappings();
  static void unmap_segment(SegmentInfo &segment_info);
  int check_backing_file();
  bool read_footer(size_t offset, IndexFormat::MetaFooter *footer);
  int discard_unpublished_tail(bool *mapped_tail = nullptr);
  int append_impl(const std::string &id, size_t size,
                  bool holds_file_lock = false);
  int flush_locked(bool expanding = false, size_t pre_expansion_size = 0);
  void swap(IndexMapping &rhs) noexcept;
  struct MetaMapping {
    IndexFormat::MetaHeader *header;
    size_t length;
    size_t charge;
    ailego::ProcessRssBudget::MaterializationStamp projection{};
  };
  size_t write_directory_bytes(size_t offset, const void *data, size_t length);
  int write_private_directory(size_t offset, const MetaMapping &mapping,
                              bool expanding);
  using HeaderMap = std::map<
      uint64_t, MetaMapping, std::less<uint64_t>,
      ailego::BudgetedAllocator<std::pair<const uint64_t, MetaMapping>>>;
  // Names borrow NUL-terminated bytes in the owned metadata mappings.
  using SegmentMap =
      std::map<std::string_view, SegmentInfo, std::less<>,
               ailego::BudgetedAllocator<
                   std::pair<const std::string_view, SegmentInfo>>>;
  HeaderMap::node_type stage_header_mapping(size_t len, size_t charge);
  int init_index_mapping_admitted(
      size_t len, HeaderMap::node_type node,
      ailego::MemoryLimitPool::PendingAllocation &memory);
  static void release_meta_mapping(size_t offset, const MetaMapping &mapping);
  //! Members
  uint32_t segment_ids_offset_{0};
  IndexFormat::SegmentMeta *segment_start_{nullptr};
  IndexFormat::MetaHeader *header_{nullptr};
  ailego::LazyMap<HeaderMap> header_addr_map_{};
  IndexFormat::MetaFooter *footer_{nullptr};
  ailego::LazyMap<SegmentMap> segments_{};
  size_t index_size_{0u};
  size_t backing_file_size_{0u};
  size_t retry_footer_offset_{0};
  IndexFormat::MetaFooter retry_footer_{};
  size_t pending_truncate_size_{0u};
  ailego::File file_{};
  std::string path_;
  bool copy_on_write_{false};
  bool full_mode_{false};
  bool header_dirty_{false};
  bool huge_page_{false};
  size_t seg_meta_capacity_{0u};
  uint64_t current_header_start_offset_{0u};
};

}  // namespace core
}  // namespace zvec
