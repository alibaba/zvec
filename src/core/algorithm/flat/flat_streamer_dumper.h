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

#include <numeric>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "flat_streamer.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

template <size_t BATCH_SIZE>
class FlatStreamerDumper {
 public:
  typedef std::unique_ptr<FlatStreamerDumper> Pointer;

  explicit FlatStreamerDumper(const FlatStreamer<BATCH_SIZE> *owner)
      : owner_(owner),
        slot_positions_(ailego::ConditionalBudgetedAllocator<uint32_t>{
            owner->entity().uses_buffer_pool()}) {}

  int dump(const IndexDumper::Pointer &dumper) try {
    ailego::ElapsedTime stamp;

    slot_positions_.clear();
    emitted_count_ = 0;
    std::vector<uint64_t> keys;
    if (owner_->meta().major_order() == IndexMeta::MO_COLUMN) {
      int error_code = this->write_column_index(dumper.get(), &keys);
      if (error_code != 0) {
        return error_code;
      }
    } else {
      int error_code = this->write_row_index(dumper.get(), &keys);
      if (error_code != 0) {
        return error_code;
      }
    }

    int error_code = this->write_keys(keys, dumper.get());
    if (error_code != 0) {
      return error_code;
    }

    error_code = this->write_mapping(keys, dumper.get());
    if (error_code != 0) {
      return error_code;
    }

    const size_t total_slots = owner_->entity().slot_count();
    if (keys.size() != total_slots) {
      if (slot_positions_.empty()) {
        slot_positions_.resize(keys.size());
        std::iota(slot_positions_.begin(), slot_positions_.end(), uint32_t{0});
      }
      slot_positions_.push_back(static_cast<uint32_t>(total_slots));
      error_code = WriteFlatArray(*dumper, FLAT_SEGMENT_SLOTS_SEG_ID,
                                  slot_positions_, &dump_size_);
      if (error_code != 0) return error_code;
    }
    error_code = IndexHelper::SerializeToDumper(owner_->meta(), dumper.get());
    if (error_code != 0) {
      return error_code;
    }
    LOG_DEBUG("dumped_count: %zu, costtime: %zu", keys.size(),
              (size_t)stamp.milli_seconds());
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  size_t dump_size() {
    return dump_size_;
  }

 private:
  int write_column_index(IndexDumper *dumper, std::vector<uint64_t> *keys) {
    switch (IndexMeta::AlignSizeof(owner_->meta().data_type())) {
      case 2:
        return this->write_column_index<uint16_t>(dumper, keys);
      case 4:
        return this->write_column_index<uint32_t>(dumper, keys);
      case 8:
        return this->write_column_index<uint64_t>(dumper, keys);
      default:
        ailego_check_with(0, "BAD CASE");
    }
    return IndexError_Runtime;
  }

  template <typename Emit>
  int for_each_live_row(FlatStreamerEntity::Iterator &iter, Emit &&emit) {
    uint32_t cached_segment_id = 0;
    uint32_t cached_block_index = 0;
    bool has_cached_deletion_map = false;
    DeletionMap cached_deletion_map{};
    for (; iter.is_valid(); iter.next()) {
      const uint64_t key = iter.key();
      if (iter.status() != 0) return iter.status();
      if (key == kInvalidKey) continue;
      const uint32_t seg_id = iter.segment_id();
      const uint32_t blk_idx = iter.block_index();
      const uint32_t slot = iter.slot();
      if (!has_cached_deletion_map || seg_id != cached_segment_id ||
          blk_idx != cached_block_index) {
        const int del_status = owner_->entity().get_block_deletion_map_value(
            seg_id, blk_idx, &cached_deletion_map);
        if (del_status != 0) return del_status;
        cached_segment_id = seg_id;
        cached_block_index = blk_idx;
        has_cached_deletion_map = true;
      }
      if (cached_deletion_map.test(slot)) continue;
      bool live = false;
      const int live_status = owner_->entity().is_authoritative_slot(
          seg_id, blk_idx, slot, key, &live);
      if (live_status != 0) return live_status;
      if (!live) continue;
      const void *data = iter.data();
      if (iter.status() != 0) return iter.status();
      if (!data) return IndexError_ReadData;
      const uint32_t position =
          owner_->entity().slot_position(seg_id, blk_idx, slot);
      if (position != emitted_count_ || !slot_positions_.empty()) {
        if (slot_positions_.empty()) {
          slot_positions_.resize(emitted_count_);
          std::iota(slot_positions_.begin(), slot_positions_.end(),
                    uint32_t{0});
        }
        slot_positions_.push_back(position);
      }
      ++emitted_count_;
      const int emit_status = emit(key, data);
      if (emit_status != 0) return emit_status;
    }
    return iter.status();
  }

  template <typename T>
  int write_column_index(IndexDumper *dumper, std::vector<uint64_t> *keys) {
    auto iter = owner_->entity().create_flat_iterator_or_throw();
    if (!iter) {
      LOG_ERROR("Failed to create iterator");
      return IndexError_Runtime;
    }
    if (iter->status() != 0) return iter->status();

    // Write features
    size_t element_size = owner_->meta().element_size();
    size_t block_size = element_size * BATCH_SIZE;
    const bool budget_workspace = owner_->entity().uses_buffer_pool();
    ailego::ConditionalBudgetedString block1{
        ailego::ConditionalBudgetedAllocator<char>{budget_workspace}};
    ailego::ConditionalBudgetedString block2{
        ailego::ConditionalBudgetedAllocator<char>{budget_workspace}};
    block1.reserve(block_size);
    block2.resize(block_size);

    const int iter_status =
        for_each_live_row(*iter, [&](uint64_t key, const void *data) -> int {
          block1.append(reinterpret_cast<const char *>(data), element_size);
          keys->emplace_back(key);

          if (block1.size() == block_size) {
            ailego::MatrixHelper::Transpose<T, BATCH_SIZE>(
                block1.data(), element_size / sizeof(T), (void *)block2.data());

            if (dumper->write(block2.data(), block_size) != block_size) {
              LOG_ERROR("Failed to write data into dumper %s",
                        dumper->name().c_str());
              return IndexError_WriteData;
            }
            block1.clear();
            dump_size_ += block_size;
          }
          return 0;
        });
    if (iter_status != 0) return iter_status;

    if (!block1.empty()) {
      if (dumper->write(block1.data(), block1.size()) != block1.size()) {
        LOG_ERROR("Failed to write data into dumper %s",
                  dumper->name().c_str());
        return IndexError_WriteData;
      }
      dump_size_ += block1.size();
    }

    // Write the padding if need
    size_t features_size = keys->size() * element_size;
    size_t features_padding_size =
        ailego_align(features_size, 32) - features_size;
    if (features_padding_size) {
      std::string padding(features_padding_size, '\0');

      if (dumper->write(padding.data(), padding.size()) != padding.size()) {
        LOG_ERROR("Failed to write data into dumper %s",
                  dumper->name().c_str());
        return IndexError_WriteData;
      }
      dump_size_ += padding.size();
    }
    return dumper->append(FLAT_SEGMENT_FEATURES_SEG_ID, features_size,
                          features_padding_size, 0);
  }

  int write_row_index(IndexDumper *dumper, std::vector<uint64_t> *keys) {
    auto iter = owner_->entity().create_flat_iterator_or_throw();
    if (!iter) {
      LOG_ERROR("Failed to create iterator");
      return IndexError_Runtime;
    }
    if (iter->status() != 0) return iter->status();

    // Write features
    size_t element_size = owner_->meta().element_size();
    const int iter_status =
        for_each_live_row(*iter, [&](uint64_t key, const void *data) -> int {
          if (dumper->write(data, element_size) != element_size) {
            LOG_ERROR("Failed to write data into dumper %s",
                      dumper->name().c_str());
            return IndexError_WriteData;
          }
          dump_size_ += element_size;
          keys->emplace_back(key);
          return 0;
        });
    if (iter_status != 0) return iter_status;

    // Write the padding if need
    size_t features_size = keys->size() * element_size;
    size_t features_padding_size =
        ailego_align(features_size, 32) - features_size;
    if (features_padding_size) {
      std::string padding(features_padding_size, '\0');

      if (dumper->write(padding.data(), padding.size()) != padding.size()) {
        LOG_ERROR("Failed to write data into dumper %s",
                  dumper->name().c_str());
        return IndexError_WriteData;
      }
      dump_size_ += padding.size();
    }
    return dumper->append(FLAT_SEGMENT_FEATURES_SEG_ID, features_size,
                          features_padding_size, 0);
  }

  int write_keys(const std::vector<uint64_t> &keys, IndexDumper *dumper) {
    size_t keys_size = keys.size() * sizeof(uint64_t);
    size_t keys_padding_size = ailego_align(keys_size, 32) - keys_size;
    if (dumper->write(keys.data(), keys_size) != keys_size) {
      LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
      return IndexError_WriteData;
    }
    dump_size_ += keys_size;

    // Write the padding if need
    if (keys_padding_size) {
      std::string padding(keys_padding_size, '\0');
      if (dumper->write(padding.data(), padding.size()) != padding.size()) {
        LOG_ERROR("Failed to write data into dumper %s",
                  dumper->name().c_str());
        return IndexError_WriteData;
      }
      dump_size_ += padding.size();
    }
    return dumper->append(FLAT_SEGMENT_KEYS_SEG_ID, keys_size,
                          keys_padding_size, 0);
  }

  int write_mapping(const std::vector<uint64_t> &keys, IndexDumper *dumper) {
    std::vector<uint32_t> mapping(keys.size());
    std::iota(mapping.begin(), mapping.end(), 0);
    std::sort(
        mapping.begin(), mapping.end(), [&keys](uint32_t lhs, uint32_t rhs) {
          return keys[lhs] != keys[rhs] ? (keys[lhs] < keys[rhs]) : (lhs < rhs);
        });

    size_t mapping_size = mapping.size() * sizeof(uint32_t);
    size_t mapping_padding_size = ailego_align(mapping_size, 32) - mapping_size;
    if (dumper->write(mapping.data(), mapping_size) != mapping_size) {
      LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
      return IndexError_WriteData;
    }
    dump_size_ += mapping_size;

    // Write the padding if need
    if (mapping_padding_size) {
      std::string padding(mapping_padding_size, '\0');
      if (dumper->write(padding.data(), padding.size()) != padding.size()) {
        LOG_ERROR("Failed to write data into dumper %s",
                  dumper->name().c_str());
        return IndexError_WriteData;
      }
      dump_size_ += padding.size();
    }
    return dumper->append(FLAT_SEGMENT_MAPPING_SEG_ID, mapping_size,
                          mapping_padding_size, 0);
  }

 private:
  const FlatStreamer<BATCH_SIZE> *owner_{nullptr};
  size_t dump_size_{0};
  size_t emitted_count_{0};
  ailego::ConditionalBudgetedVector<uint32_t> slot_positions_;
};

}  // namespace core
}  // namespace zvec
