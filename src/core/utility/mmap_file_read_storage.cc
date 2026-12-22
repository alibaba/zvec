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
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/io/mmap_file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_format.h>
#include <zvec/core/framework/index_unpacker.h>
#include "utility_params.h"

namespace zvec {
namespace core {

/*! MMap File Storage
 */
class MMapFileReadStorage : public IndexStorage {
 public:
  /*! MMap File Storage Segment
   */
  class Segment : public IndexStorage::Segment,
                  public std::enable_shared_from_this<Segment> {
   public:
    //! Index Storage Pointer
    typedef std::shared_ptr<Segment> Pointer;

    //! Constructor
    Segment(const std::shared_ptr<ailego::MMapFile> &file_ptr, size_t offset,
            const IndexUnpacker::SegmentMeta &segment)
        : data_ptr_(reinterpret_cast<uint8_t *>(file_ptr->region()) + offset +
                    segment.data_offset()),
          data_size_(segment.data_size()),
          data_offset_(offset + segment.data_offset()),
          padding_size_(segment.padding_size()),
          region_size_(segment.data_size() + segment.padding_size()),
          data_crc_(segment.data_crc()),
          file_ptr_(file_ptr) {}

    //! Destructor
    ~Segment() override = default;

    //! Retrieve size of data
    size_t data_size() const override {
      return data_size_;
    }

    //! Retrieve crc of data
    uint32_t data_crc() const override {
      return data_crc_;
    }

    //! Retrieve size of padding
    size_t padding_size() const override {
      return padding_size_;
    }

    size_t capacity() const override {
      return region_size_;
    }

    //! Retrieve offset of data
    size_t data_offset() const override {
      return data_offset_;
    }

    //! Fetch data from segment (with own buffer)
    size_t fetch(size_t offset, void *buf, size_t len) const override {
      if (ailego_unlikely(offset + len > region_size_)) {
        if (offset > region_size_) {
          offset = region_size_;
        }
        len = region_size_ - offset;
      }
      memcpy(buf, data_ptr_ + offset, len);
      return len;
    }

    void release_read_cache(size_t offset, size_t len) override {
#if defined(__linux__)
      if (offset > data_size_ || len > data_size_ - offset) return;
      static const size_t page = size_t(::sysconf(_SC_PAGESIZE));
      const auto base = reinterpret_cast<uintptr_t>(data_ptr_);
      const auto first = std::max((base + page - 1) / page * page,
                                  (base + offset) / page * page);
      const auto last = (base + offset + len) / page * page;
      if (last > first)
        ::madvise(reinterpret_cast<void *>(first), last - first, MADV_DONTNEED);
#else
      (void)offset;
      (void)len;
#endif
    }

    //! Read data from segment
    size_t read(size_t offset, MemoryBlock &data, size_t len) override {
      if (ailego_unlikely(offset + len > region_size_)) {
        if (offset > region_size_) {
          offset = region_size_;
        }
        len = region_size_ - offset;
      }
      data.reset((void *)(data_ptr_ + offset));
      return len;
    }

    //! Read data from segment
    bool read(SegmentData *iovec, size_t count) override {
      for (auto *end = iovec + count; iovec != end; ++iovec) {
        ailego_false_if_false(iovec->offset + iovec->length <= region_size_);
        iovec->data = data_ptr_ + iovec->offset;
      }
      return true;
    }

    size_t write(size_t, const void *, size_t) override {
      return IndexError_NotImplemented;
    }

    size_t resize(size_t) override {
      return IndexError_NotImplemented;
    }

    void update_data_crc(uint32_t) override {
      return;
    }

    //! Clone the segment
    IndexStorage::Segment::Pointer clone() override {
      return shared_from_this();
    }

    //! Stable base data pointer — valid for the lifetime of the mmap.
    const uint8_t *base_data() const override {
      return data_ptr_;
    }

   private:
    const uint8_t *data_ptr_{nullptr};
    size_t data_size_{0u};
    size_t data_offset_{0};
    size_t padding_size_{0u};
    size_t region_size_{0u};
    uint32_t data_crc_{0u};
    std::shared_ptr<ailego::MMapFile> file_ptr_{nullptr};
  };

  //! Destructor
  ~MMapFileReadStorage() override = default;

  //! Initialize container
  int init(const ailego::Params &params) override {
    IndexUnpacker::Limits limits;
    if (params.has(READ_STORAGE_UNPACK_LIMITS) &&
        !params.get(READ_STORAGE_UNPACK_LIMITS, &limits)) {
      return IndexError_InvalidArgument;
    }
    params.get(MMAPFILE_READ_STORAGE_MEMORY_LOCKED, &memory_locked_);
    params.get(MMAPFILE_READ_STORAGE_MEMORY_WARMUP, &memory_warmup_);
    params.get(MMAPFILE_READ_STORAGE_MEMORY_SHARED, &memory_shared_);
    params.get(MMAPFILE_READ_STORAGE_CHECKSUM_VALIDATION,
               &checksum_validation_);
    params.get(MMAPFILE_READ_STORAGE_HEADER_OFFSET, &header_offset_);
    params.get(MMAPFILE_READ_STORAGE_FOOTER_OFFSET, &footer_offset_);
    unpack_limits_ = limits;
    return 0;
  }

  int flush() override {
    return 0;
  }

  int append(const std::string &, size_t) override {
    return IndexError_NotImplemented;
  }

  void refresh(uint64_t) override {
    return;
  }

  uint64_t check_point() const override {
    return 0;
  }

  //! Cleanup container
  int cleanup() override {
    return this->close();
  }

  //! Load a index file into container
  int open(const std::string &path, bool) override try {
    ailego::File file;
    if (!file.open(path, true, false)) {
      LOG_ERROR("Failed to open file %s, %s", path.c_str(),
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_OpenFile;
    }
    if (unpack_limits_.require_packed_layout && file.size() == 0) {
      return IndexError_UnpackIndex;
    }
    auto candidate_file = std::make_shared<ailego::MMapFile>();
    if (!candidate_file->open(file, true, memory_shared_)) {
      LOG_ERROR("Failed to map file %s, %s", path.c_str(),
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_OpenFile;
    }

    size_t index_offset = 0;
    size_t end_offset = 0;
    if (!IndexUnpacker::ResolveContainerOffset(
            candidate_file->size(), header_offset_, false, &index_offset) ||
        !IndexUnpacker::ResolveContainerOffset(
            candidate_file->size(), footer_offset_, true, &end_offset) ||
        index_offset >= end_offset) {
      return IndexError_UnpackIndex;
    }
    const size_t size = end_offset - index_offset;
    ailego::BudgetedAlignedBuffer checksum_scratch;
    auto read_data = [this, &file, &candidate_file, &checksum_scratch,
                      index_offset,
                      size](size_t offset, const void **data, size_t len) {
      if (offset > size) {
        return size_t{0};
      }
      const size_t off = offset + index_offset;
      len = std::min(len, size - offset);
      if (checksum_validation_ && len) {
        // Validate through positioned reads so a full checksum does not
        // fault the entire file mapping into the process working set.
        if (len > checksum_scratch.size()) {
          checksum_scratch.resize(len, AILEGO_CACHE_LINE_SIZE);
        }
        *data = checksum_scratch.data();
        return file.read(off, checksum_scratch.data(), len);
      }
      *data = static_cast<const uint8_t *>(candidate_file->region()) + off;
      return len;
    };

    IndexUnpacker unpacker(unpack_limits_);
    if (!unpacker.unpack(read_data, size, checksum_validation_)) {
      LOG_ERROR("Failed to unpack file: %s", path.c_str());
      return unpacker.error();
    }
    if (memory_locked_ && !candidate_file->lock()) {
      LOG_WARN("Failed to lock pages with size %zu, %s", candidate_file->size(),
               ailego::FileHelper::GetLastErrorString().c_str());
    }
    if (memory_warmup_ && !checksum_validation_) {
      ailego::File::MemoryWarmup(
          static_cast<char *>(candidate_file->region()) + index_offset, size);
    }
    file_path_ = path;
    file_ptr_ = std::move(candidate_file);
    index_offset_ = index_offset;
    segments_ = std::move(*unpacker.mutable_segments());
    magic_ = unpacker.magic();
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int close() override {
    if (file_ptr_) {
      file_ptr_->close();
    }
    file_ptr_ = nullptr;
    segments_.clear();
    return 0;
  }

  //! Retrieve a segment by id
  IndexStorage::Segment::Pointer get(const std::string &id, int) override {
    if (!file_ptr_) {
      return IndexStorage::Segment::Pointer();
    }
    auto it = segments_.find(id);
    if (it == segments_.end()) {
      return IndexStorage::Segment::Pointer();
    }
    return std::make_shared<MMapFileReadStorage::Segment>(
        file_ptr_, index_offset_, it->second);
  }

  std::map<std::string, IndexStorage::Segment::Pointer> get_all()
      const override {
    std::map<std::string, IndexStorage::Segment::Pointer> result;
    if (file_ptr_) {
      for (const auto &it : segments_) {
        result.emplace(it.first, std::make_shared<MMapFileReadStorage::Segment>(
                                     file_ptr_, index_offset_, it.second));
      }
    }
    return result;
  }

  //! Test if it a segment exists
  bool has(const std::string &id) const override {
    return (segments_.find(id) != segments_.end());
  }

  //! Retrieve magic number of index
  uint32_t magic() const override {
    return magic_;
  }

  std::string file_path() const override {
    return file_path_;
  }

 private:
  bool memory_locked_{false};
  bool memory_warmup_{false};
  bool memory_shared_{false};
  IndexUnpacker::Limits unpack_limits_{};
  bool checksum_validation_{false};
  int64_t header_offset_{0};
  int64_t footer_offset_{0};
  size_t index_offset_{0};
  uint32_t magic_{0};
  std::string file_path_;
  IndexUnpacker::SegmentMap segments_{};
  std::shared_ptr<ailego::MMapFile> file_ptr_{nullptr};
};

INDEX_FACTORY_REGISTER_STORAGE(MMapFileReadStorage);

}  // namespace core
}  // namespace zvec
