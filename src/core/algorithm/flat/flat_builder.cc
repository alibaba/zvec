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
#include <zvec/core/framework/index_provider.h>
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

namespace {

// Providers can map external keys to physical slots. Plain holders with a
// declared span use their document keys as positions, in any iteration order.
template <typename Emit>
int VisitFlatRows(IndexHolder &holder, size_t slots, size_t count,
                  std::vector<uint32_t> *positions, Emit emit) {
  const bool gaps = slots != 0 && slots != count;
  auto *provider = dynamic_cast<IndexProvider *>(&holder);
  bool sort_rows = gaps && !provider;
  if (sort_rows && holder.multipass()) {
    auto order = holder.create_iterator();
    if (!order) return IndexError_Runtime;
    uint64_t previous = 0;
    bool first = true;
    sort_rows = false;
    for (; order->is_valid(); order->next()) {
      const auto key = order->key();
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

  auto iter =
      provider ? provider->create_slot_iterator() : holder.create_iterator();
  if (!iter) return IndexError_Runtime;
  std::map<uint32_t, std::string> unordered_rows;
  size_t ordinal = 0;
  for (; iter->is_valid(); iter->next(), ++ordinal) {
    const uint64_t key = iter->key();
    if (iter->status()) return iter->status();
    if (provider && key == UINT64_MAX) continue;
    const auto *data = static_cast<const char *>(iter->data());
    if (iter->status()) return iter->status();
    if (!data) return IndexError_ReadData;
    if (gaps) {
      const uint64_t slot = provider ? ordinal : key;
      if (slot >= slots) return IndexError_InvalidArgument;
      if (sort_rows) {
        if (!unordered_rows.try_emplace(slot, data, holder.element_size())
                 .second)
          return IndexError_Duplicate;
        continue;
      }
      if (!positions->empty() && positions->back() >= slot)
        return IndexError_InvalidArgument;
      positions->push_back(slot);
    }
    int ret = emit(key, data);
    if (ret) return ret;
  }
  if (iter->status()) return iter->status();
  if (provider && slots && ordinal != slots) return IndexError_Mismatch;
  for (const auto &[slot, data] : unordered_rows) {
    positions->push_back(slot);
    int ret = emit(slot, data.data());
    if (ret) return ret;
  }
  return 0;
}

}  // namespace

template <size_t BATCH_SIZE>
int FlatBuilder<BATCH_SIZE>::dump(const IndexDumper::Pointer &dumper) try {
  ailego::ElapsedTime stamp;
  if (!holder_) return IndexError_NoReady;
  const size_t count = holder_->count();
  const size_t element_size = holder_->element_size();
  const bool column_major = meta_.major_order() == IndexMeta::MO_COLUMN;
  std::string rows, columns;
  if (column_major) {
    columns.resize(BATCH_SIZE * element_size);
    rows.reserve(columns.size());
  }

  std::vector<uint64_t> keys;
  std::vector<uint32_t> positions;
  int ret = VisitFlatRows(
      *holder_, slot_count_, count, &positions,
      [&](uint64_t key, const char *data) -> int {
        keys.push_back(key);
        if (column_major) {
          rows.append(data, element_size);
          if (rows.size() != columns.size()) return 0;
          const size_t width = IndexMeta::AlignSizeof(meta_.data_type());
          Transpose(width, rows.data(), BATCH_SIZE, element_size / width,
                    columns.data());
          rows.clear();
          return dumper->write(columns.data(), columns.size()) == columns.size()
                     ? 0
                     : IndexError_WriteData;
        }
        return dumper->write(data, element_size) == element_size
                   ? 0
                   : IndexError_WriteData;
      });
  if (ret) return ret;
  if (count != size_t(-1) && keys.size() != count) return IndexError_Mismatch;
  if (keys.size() > UINT32_MAX) return IndexError_Overflow;
  if (!rows.empty() && dumper->write(rows.data(), rows.size()) != rows.size())
    return IndexError_WriteData;
  ret = FinishFlatSegment(*dumper, FLAT_SEGMENT_FEATURES_SEG_ID,
                          keys.size() * element_size);
  if (ret) return ret;
  ret = WriteFlatArray(*dumper, FLAT_SEGMENT_KEYS_SEG_ID, keys);
  if (ret) return ret;
  std::vector<uint32_t> mapping(keys.size());
  std::iota(mapping.begin(), mapping.end(), 0);
  std::sort(mapping.begin(), mapping.end(),
            [&](uint32_t lhs, uint32_t rhs) { return keys[lhs] < keys[rhs]; });
  ret = WriteFlatArray(*dumper, FLAT_SEGMENT_MAPPING_SEG_ID, mapping);
  if (ret) return ret;
  if (slot_count_ > keys.size()) {
    positions.push_back(slot_count_);
    ret = WriteFlatArray(*dumper, FLAT_SEGMENT_SLOTS_SEG_ID, positions);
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

INDEX_FACTORY_REGISTER_BUILDER_ALIAS(LinearBuilder, FlatBuilder<32>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder, FlatBuilder<32>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder16, FlatBuilder<16>);
INDEX_FACTORY_REGISTER_BUILDER_ALIAS(FlatBuilder32, FlatBuilder<32>);

}  // namespace core
}  // namespace zvec
