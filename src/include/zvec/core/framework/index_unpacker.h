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

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/container/lazy_map.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/type_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_format.h>

namespace zvec {
namespace core {

/*! Index Unpacker
 */
class IndexUnpacker {
 public:
  struct Limits {
    // A packed file has one current-format header, contiguous sections and
    // its directory immediately before the trailing footer. Mapped vector
    // indexes also support extensible directories and linked headers.
    static Limits Packed(size_t sections, size_t name_bytes,
                         size_t version_bytes) {
      Limits limits;
      limits.require_packed_layout = true;
      limits.max_segments = sections;
      limits.max_name_bytes = name_bytes;
      limits.max_version_bytes = version_bytes;
      // Each directory entry includes a fixed record and a terminated name.
      // The packer rounds the directory up to a 32-byte boundary.
      constexpr size_t fixed = sizeof(IndexFormat::SegmentMeta) + 1;
      if (name_bytes <= SIZE_MAX - fixed &&
          sections <= (SIZE_MAX - 31) / (fixed + name_bytes)) {
        limits.max_directory_bytes = sections * (fixed + name_bytes) + 31;
      }
      return limits;
    }

    bool require_packed_layout{false};
    // These two limits cover all directories in the container.
    size_t max_segments{SIZE_MAX};
    size_t max_directory_bytes{SIZE_MAX};
    size_t max_name_bytes{SIZE_MAX};
    size_t max_version_bytes{SIZE_MAX};
  };

  IndexUnpacker() = default;
  explicit IndexUnpacker(const Limits &limits) : limits_(limits) {}

  int error() const {
    return error_;
  }

  /*! Index Unpacker Segment Meta
   */
  class SegmentMeta {
   public:
    //! Constructor
    SegmentMeta(size_t offset, size_t dsz, size_t psz, uint32_t crc)
        : data_offset_(offset),
          data_size_(dsz),
          padding_size_(psz),
          data_crc_(crc) {}

    //! Retrieve offset of data
    size_t data_offset() const {
      return data_offset_;
    }

    //! Retrieve size of data
    size_t data_size() const {
      return data_size_;
    }

    //! Retrieve crc of data
    uint32_t data_crc() const {
      return data_crc_;
    }

    //! Retrieve size of padding
    size_t padding_size() const {
      return padding_size_;
    }

   private:
    size_t data_offset_{0};
    size_t data_size_{0};
    size_t padding_size_{0};
    uint32_t data_crc_{0};
  };

  struct SegmentNameLess {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const {
      return a < b;
    }
  };
  using SegmentMap = ailego::LazyMap<
      std::map<ailego::BudgetedString, SegmentMeta, SegmentNameLess,
               ailego::BudgetedAllocator<
                   std::pair<const ailego::BudgetedString, SegmentMeta>>>>;

  //! Resolve a configured file-relative offset within a container.
  static bool ResolveContainerOffset(size_t file_size,
                                     int64_t configured_offset,
                                     bool zero_from_end,
                                     size_t *resolved_offset) {
    const bool absolute =
        configured_offset > 0 || (configured_offset == 0 && !zero_from_end);
    if (absolute) {
      const uint64_t value = static_cast<uint64_t>(configured_offset);
      if (value > file_size) {
        return false;
      }
      *resolved_offset = static_cast<size_t>(value);
      return true;
    }

    const uint64_t distance =
        configured_offset == 0
            ? 0
            : static_cast<uint64_t>(-(configured_offset + 1)) + 1;
    if (distance > file_size) {
      return false;
    }
    *resolved_offset = file_size - static_cast<size_t>(distance);
    return true;
  }

  //! Reset the unpacker
  void reset() {
    segments_.clear();
    version_.clear();
    current_header_start_offset_ = 0;
    preceding_segments_ = 0;
    preceding_directory_bytes_ = 0;
    error_ = IndexError_UnpackIndex;
  }

  //! Retrieve segments of index package
  const SegmentMap &segments() const {
    return segments_;
  }

  //! Retrieve magic number of index
  uint32_t magic() const {
    return header_.magic;
  }

  //! Retrieve header of index package
  const IndexFormat::MetaHeader &header() const {
    return header_;
  }

  //! Retrieve footer of index package
  const IndexFormat::MetaFooter &footer() const {
    return footer_;
  }

  //! Retrieve version information
  const std::string &version() const {
    return version_;
  }

  //! Retrieve mutable segments of index package
  SegmentMap *mutable_segments() {
    return &segments_;
  }

  //! Unpack index data
  template <typename TFunc>
  bool unpack(TFunc read_data, size_t total, bool checksum) {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");

    reset();
    if (limits_.require_packed_layout &&
        total >
            static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
      return reject(IndexError_NoMemory);
    }
    ailego::LazyMap<
        std::set<size_t, std::less<size_t>, ailego::BudgetedAllocator<size_t>>>
        linked_headers;
    while (true) {
      if (total - current_header_start_offset_ <
              sizeof(header_) + sizeof(footer_) ||
          !this->unpack_header(read_data)) {
        LOG_ERROR("Failed to unpack index header");
        return false;
      }
      if (!this->unpack_footer(read_data, total)) {
        LOG_ERROR("Failed to unpack index footer");
        return false;
      }
      if (!this->unpack_segments(read_data, total)) {
        LOG_ERROR("Failed to unpack index segments' meta");
        return false;
      }
      if (checksum && !this->validate_checksum(read_data)) {
        LOG_ERROR("Failed to validate checksum of index content");
        return false;
      }
      if (footer_.next_meta_header_offset == 0) {
        break;
      }
      if (footer_.next_meta_header_offset > total ||
          !linked_headers
               .insert(static_cast<size_t>(footer_.next_meta_header_offset))
               .second) {
        return false;
      }
      preceding_segments_ += footer_.segment_count;
      preceding_directory_bytes_ += footer_.segments_meta_size;
      current_header_start_offset_ =
          static_cast<size_t>(footer_.next_meta_header_offset);
    }

    if (!this->unpack_version(read_data)) {
      LOG_ERROR("Failed to unpack index version");
      return false;
    }
    error_ = 0;
    return true;
  }

  //! Unpack index header
  template <typename TFunc>
  bool unpack_header(TFunc read_data) {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");
    const void *data = nullptr;
    if (read_data(current_header_start_offset_, &data, sizeof(header_)) !=
        sizeof(header_)) {
      return reject(IndexError_ReadData);
    }

    memcpy(&header_, data, sizeof(header_));
    if (header_.meta_header_size != sizeof(header_)) {
      return false;
    }
    if (ailego::Crc32c::Hash(&header_, sizeof(header_), header_.header_crc) !=
        header_.header_crc) {
      return false;
    }
    if (limits_.require_packed_layout &&
        (header_.version != IndexFormat::FORMAT_VERSION ||
         header_.revision != 0 ||
         header_.meta_footer_offset !=
             static_cast<uint32_t>(0 - sizeof(footer_)) ||
         header_.content_offset != sizeof(header_))) {
      return reject(IndexError_Unsupported);
    }
    return true;
  }

  //! Unpack index footer
  template <typename TFunc>
  bool unpack_footer(TFunc read_data, size_t total) {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");
    if (header_.meta_footer_size != sizeof(footer_)) {
      return false;
    }

    if (current_header_start_offset_ > total) {
      return false;
    }
    const size_t remaining = total - current_header_start_offset_;
    size_t footer_offset = 0;
    if (!ResolveContainerOffset(
            remaining, static_cast<int32_t>(header_.meta_footer_offset), false,
            &footer_offset) ||
        sizeof(footer_) > remaining - footer_offset) {
      return false;
    }

    const void *data = nullptr;
    if (read_data(current_header_start_offset_ + footer_offset, &data,
                  sizeof(footer_)) != sizeof(footer_)) {
      return reject(IndexError_ReadData);
    }

    memcpy(&footer_, data, sizeof(footer_));
    if (ailego::Crc32c::Hash(&footer_, sizeof(footer_), footer_.footer_crc) !=
        footer_.footer_crc) {
      return false;
    }
    if (limits_.require_packed_layout && footer_.next_meta_header_offset != 0) {
      return reject(IndexError_Unsupported);
    }
    if (footer_.segment_count > limits_.max_segments - preceding_segments_ ||
        footer_.segments_meta_size >
            limits_.max_directory_bytes - preceding_directory_bytes_) {
      return reject(IndexError_NoMemory);
    }
    const uint64_t extent = std::min<uint64_t>(remaining, footer_.total_size);
    if (footer_.segments_meta_size > footer_offset ||
        footer_.segment_count >
            footer_.segments_meta_size / sizeof(IndexFormat::SegmentMeta) ||
        header_.content_offset > extent ||
        footer_.content_size > extent - header_.content_offset ||
        footer_.content_padding_size >
            extent - header_.content_offset - footer_.content_size) {
      return false;
    }
    directory_offset_ = footer_offset - footer_.segments_meta_size;
    if (limits_.require_packed_layout &&
        (footer_.total_size != remaining ||
         directory_offset_ < header_.content_offset ||
         footer_.content_padding_size >= 32 ||
         directory_offset_ - header_.content_offset !=
             footer_.content_size + footer_.content_padding_size)) {
      return false;
    }
    return true;
  }

  //! Unpack segments' meta
  template <typename TFunc>
  bool unpack_segments(TFunc read_data, size_t total) {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");
    if (current_header_start_offset_ > total ||
        directory_offset_ > total - current_header_start_offset_ ||
        footer_.segments_meta_size >
            total - current_header_start_offset_ - directory_offset_) {
      return false;
    }

    const void *data = nullptr;
    if (read_data(current_header_start_offset_ + directory_offset_, &data,
                  footer_.segments_meta_size) != footer_.segments_meta_size) {
      return reject(IndexError_ReadData);
    }
    if (ailego::Crc32c::Hash(data, footer_.segments_meta_size, 0u) !=
        footer_.segments_meta_crc) {
      return false;
    }

    const auto *directory = static_cast<const char *>(data);
    const size_t records_size =
        size_t{footer_.segment_count} * sizeof(IndexFormat::SegmentMeta);
    uint64_t end = 0;
    for (size_t i = 0; i < footer_.segment_count; ++i) {
      IndexFormat::SegmentMeta seg;
      memcpy(&seg, directory + i * sizeof(seg), sizeof(seg));
      if (seg.segment_id_offset >= footer_.segments_meta_size ||
          seg.data_index > footer_.content_size ||
          seg.data_size > footer_.content_size - seg.data_index) {
        return false;
      }
      if (limits_.require_packed_layout &&
          (seg.segment_id_offset < records_size || seg.data_index != end ||
           seg.padding_size >
               footer_.content_size - seg.data_index - seg.data_size)) {
        return false;
      }
      const size_t data_offset = current_header_start_offset_ +
                                 header_.content_offset + seg.data_index;
      if (seg.padding_size > total - data_offset - seg.data_size) {
        return reject(IndexError_InvalidLength);
      }
      end = seg.data_index + seg.data_size + seg.padding_size;
      const char *name = directory + seg.segment_id_offset;
      size_t max_length = footer_.segments_meta_size - seg.segment_id_offset;
      if (limits_.max_name_bytes < max_length) {
        max_length = limits_.max_name_bytes + 1;
      }
      const size_t length = ::strnlen(name, max_length);
      if (length == max_length ||
          (limits_.require_packed_layout && length == 0)) {
        return false;
      }
      const auto added =
          segments_.emplace(ailego::BudgetedString(name, length),
                            SegmentMeta(data_offset, seg.data_size,
                                        seg.padding_size, seg.data_crc));
      if (limits_.require_packed_layout && !added.second) {
        return false;
      }
    }
    if (limits_.require_packed_layout && end != footer_.content_size) {
      return false;
    }
    return true;
  }

  //! Unpack index version
  template <typename TFunc>
  bool unpack_version(TFunc read_data) {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");

    auto it = segments_.find("IndexVersion");
    if (it == segments_.end()) {
      return false;
    }

    const SegmentMeta &segment = it->second;
    const void *data = nullptr;

    if (segment.data_size() > limits_.max_version_bytes) {
      return reject(IndexError_NoMemory);
    }
    if (read_data(segment.data_offset(), &data, segment.data_size()) !=
        segment.data_size()) {
      return reject(IndexError_ReadData);
    }
    if (segment.data_crc() != 0u &&
        ailego::Crc32c::Hash(data, segment.data_size(), 0u) !=
            segment.data_crc()) {
      return false;
    }
    if (segment.data_size()) {
      version_.assign(reinterpret_cast<const char *>(data),
                      segment.data_size());
    }
    return true;
  }

  //! Validate checksum of content
  template <typename TFunc>
  bool validate_checksum(TFunc read_data) const {
    static_assert(ailego::IsInvocableWithResult<size_t, TFunc, size_t,
                                                const void **, size_t>::value,
                  "Invocable function type");
    if (footer_.content_crc == 0) {
      return true;
    }
    const size_t block_size = 4096u;
    const void *data = nullptr;
    uint32_t checksum = 0u;
    size_t total = footer_.content_size;
    size_t offset = header_.content_offset;

    while (total >= block_size) {
      if (read_data(current_header_start_offset_ + offset, &data, block_size) !=
          block_size) {
        return false;
      }
      checksum = ailego::Crc32c::Hash(data, block_size, checksum);
      total -= block_size;
      offset += block_size;
    }
    if (read_data(current_header_start_offset_ + offset, &data, total) !=
        total) {
      return false;
    }
    checksum = ailego::Crc32c::Hash(data, total, checksum);
    return (checksum == footer_.content_crc);
  }

 private:
  bool reject(int code) {
    error_ = code == IndexError_ReadData && !limits_.require_packed_layout
                 ? IndexError_UnpackIndex
                 : code;
    return false;
  }
  Limits limits_{};
  int error_{IndexError_UnpackIndex};
  size_t directory_offset_{0};
  IndexFormat::MetaHeader header_{};
  IndexFormat::MetaFooter footer_{};
  std::string version_{};
  SegmentMap segments_{};
  size_t current_header_start_offset_{0u};
  size_t preceding_segments_{0};
  size_t preceding_directory_bytes_{0};
};

}  // namespace core
}  // namespace zvec
