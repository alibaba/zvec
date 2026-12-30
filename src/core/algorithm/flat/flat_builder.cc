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

#include "flat_builder.h"
#include <map>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_provider.h>
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "flat_index_format.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::init(const IndexMeta &meta,
                                  const ailego::Params &params) {
  return this->init_impl(meta, params, true);
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::init_impl(const IndexMeta &meta,
                                       const ailego::Params &params,
                                       bool verify_metric) {
  meta_ = meta;

  // Set the major order
  bool column_major_order = false;
  if (params.get(PARAM_FLAT_COLUMN_MAJOR_ORDER, &column_major_order)) {
    meta_.set_major_order(column_major_order ? IndexMeta::MO_COLUMN
                                             : IndexMeta::MO_ROW);
  }

  // Verify column major order
  if (meta_.major_order() != IndexMeta::MO_ROW) {
    IndexMeta::DataType dt = meta_.data_type();

    bool support_column_major = false;
    if ((dt != IndexMeta::DataType::DT_FP32 &&
         dt != IndexMeta::DataType::DT_FP16 &&
         dt != IndexMeta::DataType::DT_INT8 && dt != IndexMeta::DT_INT4 &&
         dt != IndexMeta::DT_BINARY32 && dt != IndexMeta::DT_BINARY64) ||
        (meta_.unit_size() != IndexMeta::UnitSizeof(dt))) {
      if (meta_.major_order() == IndexMeta::MO_COLUMN) {
        LOG_ERROR("Unsupported type %d with unit size %u.", dt,
                  meta_.unit_size());
        return IndexError_Unsupported;
      } else {
        support_column_major = false;
      }
    }
    if (meta_.element_size() % IndexMeta::AlignSizeof(dt) != 0) {
      if (meta_.major_order() == IndexMeta::MO_COLUMN) {
        LOG_ERROR("Unsupported type %d with dimension %u.", dt,
                  meta_.dimension());
        return IndexError_Unsupported;
      } else {
        support_column_major = false;
      }
    }

    if (meta_.major_order() == IndexMeta::MO_UNDEFINED &&
        support_column_major) {
      meta_.set_major_order(IndexMeta::MO_COLUMN);
    }
  }

  if (verify_metric && !VerifyMetric(meta_)) {
    LOG_ERROR("Invalid index measure %s.", meta_.metric_name().c_str());
    return IndexError_InvalidArgument;
  }

  std::string tag = std::to_string(BATCH_SIZE);
  ailego::Params searcher_params;
  searcher_params.set(PARAM_FLAT_BATCH_SIZE, BATCH_SIZE);
  meta_.set_searcher("FlatSearcher" + tag, 0, searcher_params);
  meta_.set_builder("FlatBuilder" + tag, 0, params);
  return 0;
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::init(
    const IndexMeta &meta, const ailego::Params &params,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (!quantizer) {
    return this->init(meta, params);
  }

  // The flat builder computes no distances while building; the quantizer
  // only requires the row major layout.
  bool column_major_order = false;
  params.get(PARAM_FLAT_COLUMN_MAJOR_ORDER, &column_major_order);
  if (column_major_order || meta.major_order() == IndexMeta::MO_COLUMN) {
    LOG_ERROR("Quantizer distance does not support column index.");
    return IndexError_Unsupported;
  }

  IndexMeta row_meta = meta;
  row_meta.set_major_order(IndexMeta::MO_ROW);
  return this->init_impl(row_meta, params, false);
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::build(IndexThreads::Pointer,
                                   IndexHolder::Pointer holder) {
  ailego::ElapsedTime stamp;
  if (!holder) return IndexError_InvalidArgument;
  if (!holder->is_matched(meta_)) {
    LOG_ERROR("The holder is unmatched with initialized meta.");
    return IndexError_Mismatch;
  }

  const size_t slots = holder->slot_count();
  if (slots > UINT32_MAX) return IndexError_Overflow;
  slot_count_ = slots;
  holder_ = std::move(holder);
  stats_.set_built_count(holder_->count());
  stats_.set_built_costtime(stamp.milli_seconds());
  return 0;
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::dump(const IndexDumper::Pointer &dumper) try {
  ailego::ElapsedTime stamp;
  if (!holder_ || !dumper) return IndexError_NoReady;
  const size_t count = holder_->count();
  const size_t element_size = holder_->element_size();
  const bool column_major = meta_.major_order() == IndexMeta::MO_COLUMN;
  const bool budgeted = ShouldBudgetWorkspace(holder_.get());
  using Positions = ailego::ConditionalBudgetedVector<uint32_t>;
  Keys keys{ailego::ConditionalBudgetedAllocator<uint64_t>{budgeted}};
  Positions positions{ailego::ConditionalBudgetedAllocator<uint32_t>{budgeted}};
  ailego::ConditionalBudgetedString rows{
      ailego::ConditionalBudgetedAllocator<char>{budgeted}};
  ailego::ConditionalBudgetedString columns{
      ailego::ConditionalBudgetedAllocator<char>{budgeted}};
  if (budgeted && count != SIZE_MAX) {
    if (count > UINT32_MAX || count > keys.max_size())
      return IndexError_Overflow;
    keys.reserve(count);
  }
  if (column_major) {
    if (element_size > SIZE_MAX / BATCH_SIZE) return IndexError_Overflow;
    columns.resize(BATCH_SIZE * element_size);
    rows.reserve(columns.size());
  }

  auto emit = [&](uint64_t key, const char *data) -> int {
    if (keys.size() == UINT32_MAX) return IndexError_Overflow;
    keys.push_back(key);
    if (!column_major) {
      return dumper->write(data, element_size) == element_size
                 ? 0
                 : IndexError_WriteData;
    }
    rows.append(data, element_size);
    if (rows.size() != columns.size()) return 0;
    const size_t width = IndexMeta::AlignSizeof(meta_.data_type());
    Transpose(width, rows.data(), BATCH_SIZE, element_size / width,
              columns.data());
    rows.clear();
    return dumper->write(columns.data(), columns.size()) == columns.size()
               ? 0
               : IndexError_WriteData;
  };

  // A provider supplies physical slots. Plain holders with a declared span
  // use document keys as positions and may arrive in arbitrary order.
  auto *provider = dynamic_cast<IndexProvider *>(holder_.get());
  const bool gaps = slot_count_ != 0 && slot_count_ != count;
  bool sort_rows = gaps && !provider;
  if (sort_rows && holder_->multipass()) {
    IndexHolder::Iterator::Pointer order;
    const int ret = CreateHolderIterator(holder_.get(), &order);
    if (ret != 0) return ret;
    uint64_t previous = 0;
    bool first = true;
    sort_rows = false;
    for (; order->is_valid(); order->next()) {
      const uint64_t key = order->key();
      if (order->status()) return order->status();
      if (!first && key <= previous) {
        sort_rows = true;
        break;
      }
      previous = key;
      first = false;
    }
    if (order->status()) return order->status();
  }
  IndexHolder::Iterator::Pointer iter;
  if (provider) {
    iter = provider->create_slot_iterator();
    if (!iter) return IndexError_Runtime;
  } else {
    const int ret = CreateHolderIterator(holder_.get(), &iter);
    if (ret != 0) return ret;
  }
  using Row = std::pair<const uint32_t, ailego::ConditionalBudgetedString>;
  using Rows =
      std::map<uint32_t, ailego::ConditionalBudgetedString, std::less<uint32_t>,
               ailego::ConditionalBudgetedAllocator<Row>>;
  Rows unordered_rows(std::less<uint32_t>{},
                      ailego::ConditionalBudgetedAllocator<Row>{budgeted});
  size_t ordinal = 0;
  for (; iter->is_valid(); iter->next(), ++ordinal) {
    const uint64_t key = iter->key();
    if (iter->status()) return iter->status();
    if (provider && key == kInvalidKey) continue;
    const auto *data = static_cast<const char *>(iter->data());
    if (iter->status()) return iter->status();
    if (!data) return IndexError_ReadData;
    if (gaps) {
      const uint64_t slot = provider ? ordinal : key;
      if (slot >= slot_count_) return IndexError_InvalidArgument;
      if (sort_rows) {
        auto inserted = unordered_rows.try_emplace(
            static_cast<uint32_t>(slot),
            ailego::ConditionalBudgetedAllocator<char>{budgeted});
        if (!inserted.second) return IndexError_Duplicate;
        inserted.first->second.assign(data, element_size);
        continue;
      }
      if (!positions.empty() && positions.back() >= slot)
        return IndexError_InvalidArgument;
      positions.push_back(static_cast<uint32_t>(slot));
    }
    const int ret = emit(key, data);
    if (ret) return ret;
  }
  if (iter->status()) return iter->status();
  if (provider && slot_count_ && ordinal != slot_count_)
    return IndexError_Mismatch;
  for (const auto &[slot, data] : unordered_rows) {
    positions.push_back(slot);
    const int ret = emit(slot, data.data());
    if (ret) return ret;
  }
  if (count != SIZE_MAX && keys.size() != count) return IndexError_Mismatch;
  if (!rows.empty() && dumper->write(rows.data(), rows.size()) != rows.size())
    return IndexError_WriteData;
  if (element_size && keys.size() > SIZE_MAX / element_size)
    return IndexError_Overflow;
  int ret = FinishFlatSegment(*dumper, FLAT_SEGMENT_FEATURES_SEG_ID,
                              keys.size() * element_size);
  if (ret) return ret;
  ret = write_keys(keys, dumper.get());
  if (ret) return ret;
  ret = write_mapping(keys, dumper.get());
  if (ret) return ret;
  if (slot_count_ > keys.size()) {
    positions.push_back(static_cast<uint32_t>(slot_count_));
    const size_t bytes = positions.size() * sizeof(uint32_t);
    if (dumper->write(positions.data(), bytes) != bytes)
      return IndexError_WriteData;
    ret = FinishFlatSegment(*dumper, FLAT_SEGMENT_SLOTS_SEG_ID, bytes);
    if (ret) return ret;
  }
  ret = IndexHelper::SerializeToDumper(meta_, dumper.get());
  if (ret) return ret;
  slot_count_ = std::max(slot_count_, keys.size());
  stats_.set_dumped_count(keys.size());
  stats_.set_dumped_costtime(stamp.milli_seconds());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::length_error &) {
  return IndexError_Overflow;
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::write_keys(const Keys &keys, IndexDumper *dumper) {
  size_t keys_size = keys.size() * sizeof(uint64_t);
  size_t keys_padding_size = ailego_align(keys_size, 32) - keys_size;
  if (dumper->write(keys.data(), keys_size) != keys_size) {
    LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
    return IndexError_WriteData;
  }

  // Write the padding if need
  if (keys_padding_size) {
    std::string padding(keys_padding_size, '\0');
    if (dumper->write(padding.data(), padding.size()) != padding.size()) {
      LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
      return IndexError_WriteData;
    }
  }
  return dumper->append(FLAT_SEGMENT_KEYS_SEG_ID, keys_size, keys_padding_size,
                        0);
}

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::write_mapping(const Keys &keys,
                                           IndexDumper *dumper) {
  ailego::ConditionalBudgetedVector<uint32_t> mapping(keys.size(),
                                                      keys.get_allocator());
  std::iota(mapping.begin(), mapping.end(), 0);
  std::sort(
      mapping.begin(), mapping.end(),
      [&keys](uint32_t lhs, uint32_t rhs) { return (keys[lhs] < keys[rhs]); });

  size_t mapping_size = mapping.size() * sizeof(uint32_t);
  size_t mapping_padding_size = ailego_align(mapping_size, 32) - mapping_size;
  if (dumper->write(mapping.data(), mapping_size) != mapping_size) {
    LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
    return IndexError_WriteData;
  }

  // Write the padding if need
  if (mapping_padding_size) {
    std::string padding(mapping_padding_size, '\0');
    if (dumper->write(padding.data(), padding.size()) != padding.size()) {
      LOG_ERROR("Failed to write data into dumper %s", dumper->name().c_str());
      return IndexError_WriteData;
    }
  }
  return dumper->append(FLAT_SEGMENT_MAPPING_SEG_ID, mapping_size,
                        mapping_padding_size, 0);
}

INDEX_FACTORY_REGISTER_BUILDER_ALIAS(LinearBuilder, FlatBuilder<32>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder, FlatBuilder<32>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder16, FlatBuilder<16>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder32, FlatBuilder<32>);

}  // namespace core
}  // namespace zvec
