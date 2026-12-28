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

#include <optional>
#include <core/quantizer/quantizer_params.h>
#include <zvec/core/framework/index_framework.h>
#include "metric/metric_params.h"
#include "turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h"
#include "turbo/quantizer/quantizer.h"
#include "ivf_build_records.h"
#include "ivf_index_format.h"
#include "ivf_params.h"
#include "ivf_utility.h"

namespace zvec {
namespace core {

/*! Quantized Clustering Dumper
 */
class IVFDumper {
 public:
  typedef std::shared_ptr<IVFDumper> Pointer;

  //! Vectors block
  class Block {
   public:
    explicit Block(bool budget)
        : data_(ailego::ConditionalBudgetedAllocator<uint8_t>(budget)),
          keys_(ailego::ConditionalBudgetedAllocator<uint64_t>(budget)) {}

    //! Initialize block
    void init(const IndexMeta &meta, uint32_t max_vec_count, size_t rows) {
      element_size_ = meta.element_size();
      // A tiny index can have very wide vectors. Keep the on-disk stride
      // independent of how many rows can actually reach this block.
      data_.resize(IVFUtility::AlignedSize(
          std::min<size_t>(max_vec_count, rows), element_size_));
      count_ = 0u;
      major_order_ = meta.major_order();
      align_size_ = IndexMeta::AlignSizeof(meta.data_type());
      units_ = element_size_ / align_size_;
      max_vec_count_ = max_vec_count;
      keys_.reserve(max_vec_count_);
    }

    //! Add a vector to the block in row major order
    //! If the block is full and the block order is column, make a
    //! transpose
    void emplace(uint64_t key, const void *vec, IndexMeta::MajorOrder order) {
      if (data_.size() < (count_ + 1ULL) * element_size_) {
        data_.resize(block_size());
      }
      // Turbo records can include tails or packed codes whose byte lengths
      // are not multiples of the legacy transposition unit.
      if (major_order_ == IndexMeta::MO_ROW && order == IndexMeta::MO_ROW) {
        ailego_assert_with(count_ < max_vec_count_, "emplace a full block");
        std::memcpy(data_.data() + element_size_ * count_, vec, element_size_);
        ++count_;
        keys_.emplace_back(key);
        return;
      }
      switch (align_size_) {
        case 2:
          do_emplace<uint16_t>(vec, order);
          break;
        case 4:
          do_emplace<uint32_t>(vec, order);
          break;
        case 8:
          do_emplace<uint64_t>(vec, order);
          break;
        default:
          ailego_check_with(false, "Unsupport Aligned Size");
      }
      keys_.emplace_back(key);
    }

    bool full() const {
      return count_ == max_vec_count_;
    }

    const void *data() const {
      return data_.data();
    }

    void clear() {
      count_ = 0u;
      keys_.clear();
    }

    bool empty() const {
      return count_ == 0u;
    }

    size_t size() const {
      return count_;
    }

    size_t capacity() const {
      return max_vec_count_;
    }

    size_t align_size() const {
      return align_size_;
    }

    size_t element_size() const {
      return element_size_;
    }

    //! Retrieve block data size
    size_t bytes() const {
      return element_size_ * count_;
    }

    //! Retrieve max block size in bytes
    size_t block_size() const {
      return IVFUtility::AlignedSize(max_vec_count_, element_size_);
    }

    IndexMeta::MajorOrder major_order() const {
      return major_order_;
    }

    const auto &keys() const {
      return keys_;
    }

    bool match_order(IndexMeta::MajorOrder column_major) const {
      return major_order_ == column_major;
    }

    void reserve_transpose() {
      transpose_buffer_.reserve(data_.size());
    }

   private:
    //! Transpose the block vectors
    void transpose() {
      decltype(data_) local(data_.get_allocator());
      auto &buf = transpose_buffer_.capacity() ? transpose_buffer_ : local;
      buf.resize(data_.size());
      IVFUtility::Transpose(align_size_, data_.data(), count_, units_,
                            buf.data());
      data_.swap(buf);
    }

    template <typename T>
    void do_emplace(const void *vec, IndexMeta::MajorOrder order) {
      ailego_assert_with(count_ < max_vec_count_, "emplace a full block");

      T *dst = reinterpret_cast<T *>(data_.data() + element_size_ * count_);
      const T *src = reinterpret_cast<const T *>(vec);
      size_t step = order == IndexMeta::MO_ROW ? 1 : max_vec_count_;
      for (auto i = 0u; i < units_; ++i) {
        *dst = *src;
        dst++;
        src += step;
      }

      count_++;
      if (full() && major_order_ == IndexMeta::MO_COLUMN) {
        transpose();
      }
    }

   private:
    //! Members
    ailego::ConditionalBudgetedVector<uint8_t> data_;
    decltype(data_) transpose_buffer_{data_.get_allocator()};
    ailego::ConditionalBudgetedVector<uint64_t> keys_;
    uint32_t count_{0u};
    uint32_t units_{0u};
    uint32_t align_size_{0u};
    uint32_t element_size_{0u};
    uint32_t max_vec_count_{0u};
    IndexMeta::MajorOrder major_order_{};
  };

  //! Constructor
  IVFDumper(const IndexMeta &meta, const IndexDumper::Pointer &dumper,
            size_t inverted_list_count, size_t block_vector_count,
            turbo::Quantizer::Pointer quantizer = nullptr, bool budget = false,
            size_t rows = SIZE_MAX)
      : block_(budget),
        meta_(meta),
        dumper_(dumper),
        quantizer_(std::move(quantizer)),
        block_vector_count_(block_vector_count),
        inverted_lists_meta_(
            inverted_list_count,
            ailego::ConditionalBudgetedAllocator<InvertedListMeta>(budget)) {
    if (budget) key_records_.emplace();
    block_.init(meta, block_vector_count_, rows);
    std::fill_n(header_.reserved_, sizeof(header_.reserved_), 0);
    header_.block_vector_count = block_vector_count_;
  }

  //! Constructor
  IVFDumper(const IndexMeta &meta, const IndexDumper::Pointer &dumper,
            size_t inverted_list_count)
      : IVFDumper(meta, dumper, inverted_list_count, kDefaultBlockCount) {}

  // Builders know the number of rows. Standalone dumpers can still append
  // blocks without declaring the final size.
  static size_t estimate_dump_workspace(size_t rows, size_t lists,
                                        size_t block_rows,
                                        const IndexMeta &meta,
                                        size_t input_read_bytes);
  int reserve_keys(size_t count, const std::string &prefix,
                   size_t input_read_bytes = 0);
  void prepare_overwrite(size_t rows, size_t quantizer_count);

  //! Dump a vector in row major order
  int dump_inverted_vector(uint32_t inverted_list_id, uint64_t key,
                           const void *vec);

  int dump_inverted_block(uint32_t inverted_list_id, const uint64_t *keys,
                          const void *vecs, uint32_t vector_count,
                          bool column_major);

  //! Finish dump the inverted vectors
  int dump_inverted_vector_finished();

  //! Dump the centroids index
  int dump_centroid_index(const void *data, size_t size);

  int dump_centroid_index(
      size_t size, const std::function<int(size_t, void *, size_t)> &read);

  //! Dump params for each inverted list quantizer
  int dump_quantizer_params(
      const std::vector<IndexConverter::Pointer> &quantizers);

  //! Persist Turbo training state separately from the posting metadata.
  int dump_turbo_quantizer(const turbo::Quantizer::Pointer &quantizer);

  //! Dump the original vector, which doesnot been quantized
  int dump_original_vector(const void *data, size_t size);

  //! Retrieve total dumped size
  size_t dumped_size() const {
    return dumped_size_;
  }

  //! Retrieve total dumped vector count
  size_t dumped_count() const {
    return header_.total_vector_count;
  }

  //! Dump the segment from container
  int dump_container_segment(const IndexStorage::Pointer &container,
                             const std::string &segmemt_id);

 private:
  int check_dump_inverted_list(uint32_t inverted_list_id);

  int append_keys(const uint64_t *keys, size_t count);
  int dump_key_column(bool mapping);

  //! Dump offsets segment
  int dump_offsets_segment();

  //! Dump a segment
  int dump_segment(const std::string &segment_id, const void *data,
                   size_t size) const;

  int finish_segment(const std::string &segment_id, size_t size,
                     uint32_t crc) const;

  //! Dump segment padding
  int dump_padding(size_t data_size, size_t *padding_size) const;

  //! Dump a vector block
  int dump_block();

 private:
  //! Constants
  static constexpr size_t kDefaultBlockCount = 32u;
  static constexpr size_t kKeyBatch = 1024;
  static constexpr size_t kOffsetBatch = 4096;

  static size_t estimate_key_workspace(size_t rows, size_t block_rows,
                                       const IndexMeta &meta,
                                       size_t input_read_bytes,
                                       bool code_allocated);

  struct KeyBatch {
    ailego::BudgetedVector<IVFBuildRecords::Record> records;
    ailego::BudgetedVector<uint64_t> keys;
    ailego::BudgetedVector<uint32_t> ids;
  };

  // Only an in-place overwrite needs all batches ready before the first write.
  struct OverwriteBuffers {
    KeyBatch batch;
    ailego::ConditionalBudgetedVector<InvertedVecLocation> offsets;
    ailego::ConditionalBudgetedVector<InvertedIntegerQuantizerParams> params;
    ailego::ConditionalBudgetedString packed;
  };
  std::optional<OverwriteBuffers> overwrite_;

  //! Members
  Block block_;             // vectors grouped in block
  const IndexMeta meta_{};  // IndexMeta of the inverted index
  const IndexDumper::Pointer dumper_{};
  turbo::Quantizer::Pointer quantizer_{};
  size_t block_vector_count_{kDefaultBlockCount};
  ailego::ConditionalBudgetedVector<InvertedListMeta> inverted_lists_meta_;
  std::optional<IVFBuildRecords> key_records_;
  size_t key_count_{0};
  std::vector<uint64_t> keys_{};
  uint32_t cur_list_id_{0};
  uint32_t dumped_feature_count_{0};
  size_t dumped_features_size_{0};
  mutable size_t dumped_size_{0};
  InvertedIndexHeader header_;
};

}  // namespace core
}  // namespace zvec
