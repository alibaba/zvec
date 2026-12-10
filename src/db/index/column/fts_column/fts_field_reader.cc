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

#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "iterator/fts_score_bound.h"
#include "fts_field.h"
#include "fts_reader.h"

namespace zvec::fts {
namespace {

// Shared across fields and collections so optional, long-lived bounds cannot
// consume the page pool in a wide schema.
std::atomic<size_t> score_cache_bytes{0};
std::atomic<size_t> or_cache_bytes{0};

constexpr uint16_t kBf16Unknown = 0x0000u;
constexpr uint8_t kMaxTfUnknown = 0x00u;

bool SupportsFiniteBounds() {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || FLT_EVAL_METHOD != 0 || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
  return false;
#else
  return std::numeric_limits<float>::is_iec559 &&
         std::numeric_limits<float>::digits == 24 &&
         std::numeric_limits<double>::digits >= 53 &&
         std::fegetround() == FE_TONEAREST;
#endif
}

// At fixed TF the shortest valid document (length == TF) maximizes BM25.
// Use the scoring path's FP32 operations. A caller testing a heap threshold
// can stop as soon as one TF may beat it; pass infinity for the full bound.
float MaxShortestDocScore(const format::PostingBlock &block, float weight,
                          BM25Params params, float avg_dl, float stop_above) {
  float upper = 0;
  uint32_t previous_tf = 0;
  for (uint32_t i = 0; i < block.count; ++i) {
    const auto tf = block.tfs[i];
    if (tf != previous_tf) {
      const float score =
          BM25Scorer::score_payload(weight, tf, tf, params, avg_dl);
      if (!std::isfinite(score)) {
        return std::numeric_limits<float>::infinity();
      }
      upper = std::max(upper, score);
      if (upper > stop_above) {
        break;
      }
      previous_tf = tf;
    }
  }
  return upper;
}

Status Corrupt() {
  return Status::InternalError(
      "Malformed FTS field/posting reference or statistics");
}

float RescaleVerifiedBound(float bound, float source_weight, float weight) {
  if (source_weight == weight) {
    return bound;
  }
  // bound covers round(source_weight * norm). Its successor covers the
  // unrounded product. Rounding the quotient cannot undershoot the original
  // FP32 norm, and the query's final multiplication is monotone.
  const float norm =
      std::nextafter(bound, std::numeric_limits<float>::infinity()) /
      source_weight;
  return weight * norm;
}

}  // namespace

Result<FtsFieldReader::Pointer> FtsFieldReader::Open(
    FtsContainerReader::Pointer container, uint32_t field, BM25Params params) {
  if (!container || field >= container->metadata().fields.size() ||
      !std::isfinite(params.k1) || params.k1 < 0 || !std::isfinite(params.b) ||
      params.b < 0 || params.b > 1) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS field reader arguments"));
  }
  const auto prefix = "field." + std::to_string(field) + ".";
  Pointer reader(new FtsFieldReader(params));
  const std::pair<FtsSectionReader::Layout *, const char *> sections[] = {
      {&reader->postings_, "postings"},
      {&reader->skips_, "skips"},
      {&reader->positions_, "positions"},
      {&reader->position_index_, "position_index"},
      {&reader->lengths_, "doclen"}};
  for (const auto &[layout, name] : sections) {
    auto resolved = FtsSectionReader::Resolve(container, prefix + name);
    if (!resolved) {
      return tl::make_unexpected(resolved.error());
    }
    *layout = std::move(*resolved);
  }
  const uint64_t rows = container->metadata().row_count;
  FtsSectionReader lengths(reader->lengths_);
  auto header = lengths.read(0, format::DocLengthLayout::kHeaderBytes);
  if (!header) {
    return tl::make_unexpected(header.error());
  }
  auto layout = format::DocLengthLayout::Open(*header, rows, lengths.size());
  if (!layout) {
    return tl::make_unexpected(layout.error());
  }
  reader->length_layout_ = *layout;
  lengths.release_window();
  auto dictionary = FtsDictionaryReader::Open(container, field);
  if (!dictionary) {
    return tl::make_unexpected(dictionary.error());
  }
  reader->container_ = std::move(container);
  reader->dictionary_ = std::move(*dictionary);
  reader->field_ = field;
  reader->scorer_.update_stats(reader->metadata().scoring_document_count,
                               reader->metadata().total_tokens);
  return reader;
}

FtsFieldReader::~FtsFieldReader() {
  if (score_cache_) {
    const size_t bytes = score_cache_size_ * sizeof(ScoreSlot);
    score_cache_.reset();
    ailego::MemoryLimitPool::get_instance().release_metadata(bytes);
    score_cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  }
  if (or_cache_charged_bytes_ != 0) {
    const size_t bytes = or_cache_charged_bytes_;
    or_block_norms_.reset();
    or_block_max_tf_.reset();
    or_block_validated_.reset();
    or_term_norms_.reset();
    or_block_count_ = 0;
    or_term_slots_ = 0;
    or_cache_charged_bytes_ = 0;
    ailego::MemoryLimitPool::get_instance().release_metadata(bytes);
    or_cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  }
}

void FtsFieldReader::prepare_norm_lut() {
  std::call_once(norm_lut_once_, [this] {
    const float avg_dl = scorer_.stats().avg_doc_len();
    if (!(avg_dl > 0.0f) || !std::isfinite(avg_dl)) {
      return;
    }
    const BM25Params params = scorer_.params();
    std::array<uint32_t, kNormLutSize - 1> dls{};
    std::array<uint32_t, kNormLutSize - 1> tfs{};
    for (uint32_t dl = 1; dl < kNormLutSize; ++dl) {
      dls[dl - 1] = dl;
    }
    for (uint32_t t = 0; t < kNormLutMaxTf; ++t) {
      const uint32_t tf = t + 1u;
      float *row = norm_lut_.data() + static_cast<size_t>(t) * kNormLutSize;
      row[0] = 0.0f;
      for (uint32_t dl = 1; dl < kNormLutSize; ++dl) {
        tfs[dl - 1] = dl < tf ? dl : tf;
      }
      BM25Scorer::score_payload_batch(1.0f, tfs.data(), dls.data(), dls.size(),
                                      params, avg_dl, row + 1);
    }
    for (uint32_t dl = 0; dl < kNormLutSize; ++dl) {
      const size_t dst = static_cast<size_t>(dl) * 4;
      dl_bound_lut_[dst + 0] = norm_lut_[0 * kNormLutSize + dl];
      dl_bound_lut_[dst + 1] = norm_lut_[1 * kNormLutSize + dl];
      dl_bound_lut_[dst + 2] = norm_lut_[3 * kNormLutSize + dl];
      dl_bound_lut_[dst + 3] = norm_lut_[7 * kNormLutSize + dl];
    }
    norm_lut_valid_ = true;
  });
}

void FtsFieldReader::prepare_or_cache() {
  std::call_once(or_cache_once_, [this] {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t capacity = pool.capacity();
    const size_t limit = std::min<size_t>(1u << 20, capacity / 32);
    if (limit < 64) {
      return;
    }
    const uint64_t records = skips_.size() / format::kPostingSkipBytes;
    const size_t block_budget = (limit * 3) / 4;
    constexpr size_t kPerBlockBytes =
        sizeof(std::atomic<uint16_t>) + sizeof(std::atomic<uint8_t>);
    size_t block_slots = static_cast<size_t>(std::min<uint64_t>(
        records, (block_budget * 8) / (kPerBlockBytes * 8 + 1)));
    while (block_slots > 0 &&
           block_slots * kPerBlockBytes +
                   ((block_slots + 63u) >> 6) * sizeof(std::atomic<uint64_t>) >
               block_budget) {
      --block_slots;
    }
    const size_t validated_words = (block_slots + 63u) >> 6;
    const size_t block_bytes = block_slots * kPerBlockBytes +
                               validated_words * sizeof(std::atomic<uint64_t>);

    const size_t term_budget = limit - block_bytes;
    const size_t max_term_slots = term_budget / sizeof(std::atomic<uint64_t>);
    size_t term_slots = 0;
    const uint64_t term_count = metadata().term_count;
    if (term_count > 0 && max_term_slots > 0) {
      size_t want = 64;
      while (want < term_count && want < max_term_slots && want < 32768u) {
        want <<= 1;
      }
      while (want > max_term_slots) {
        want >>= 1;
      }
      term_slots = want;
    }
    const size_t term_bytes = term_slots * sizeof(std::atomic<uint64_t>);
    const size_t total_bytes = block_bytes + term_bytes;
    if (total_bytes == 0 || capacity / 16 < total_bytes) {
      return;
    }
    size_t used = or_cache_bytes.load(std::memory_order_relaxed);
    do {
      if (used > capacity / 16 - total_bytes) {
        return;
      }
    } while (!or_cache_bytes.compare_exchange_weak(used, used + total_bytes,
                                                   std::memory_order_relaxed));
    if (!pool.try_charge_metadata_without_reclaim(total_bytes)) {
      or_cache_bytes.fetch_sub(total_bytes, std::memory_order_relaxed);
      return;
    }
    std::unique_ptr<std::atomic<uint16_t>[]> blocks;
    std::unique_ptr<std::atomic<uint8_t>[]> max_tfs;
    std::unique_ptr<std::atomic<uint64_t>[]> validated;
    std::unique_ptr<std::atomic<uint64_t>[]> terms;
    if (block_slots > 0) {
      blocks.reset(new (std::nothrow) std::atomic<uint16_t>[block_slots]);
      max_tfs.reset(new (std::nothrow) std::atomic<uint8_t>[block_slots]);
      validated.reset(new (std::nothrow)
                          std::atomic<uint64_t>[validated_words]);
      if (!blocks || !max_tfs || !validated) {
        pool.release_metadata(total_bytes);
        or_cache_bytes.fetch_sub(total_bytes, std::memory_order_relaxed);
        return;
      }
      for (size_t i = 0; i < block_slots; ++i) {
        blocks[i].store(kBf16Unknown, std::memory_order_relaxed);
        max_tfs[i].store(kMaxTfUnknown, std::memory_order_relaxed);
      }
      for (size_t i = 0; i < validated_words; ++i) {
        validated[i].store(0, std::memory_order_relaxed);
      }
    }
    if (term_slots > 0) {
      terms.reset(new (std::nothrow) std::atomic<uint64_t>[term_slots]);
      if (!terms) {
        pool.release_metadata(total_bytes);
        or_cache_bytes.fetch_sub(total_bytes, std::memory_order_relaxed);
        return;
      }
      for (size_t i = 0; i < term_slots; ++i) {
        terms[i].store(0, std::memory_order_relaxed);
      }
    }
    or_block_norms_ = std::move(blocks);
    or_block_max_tf_ = std::move(max_tfs);
    or_block_validated_ = std::move(validated);
    or_block_count_ = block_slots;
    or_term_norms_ = std::move(terms);
    or_term_slots_ = term_slots;
    or_cache_charged_bytes_ = total_bytes;
  });
}

void FtsFieldReader::prepare_score_cache() {
  std::call_once(score_cache_once_, [this] {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t capacity = pool.capacity();
    const size_t limit = std::min<size_t>(64u << 10, capacity / 64);
    const uint64_t records = skips_.size() / format::kPostingSkipBytes;
    const size_t slots = std::min<uint64_t>(records, limit / sizeof(ScoreSlot));
    const size_t bytes = slots * sizeof(ScoreSlot);
    if (bytes == 0) {
      return;
    }
    size_t used = score_cache_bytes.load(std::memory_order_relaxed);
    do {
      if (used > capacity / 16 - bytes) {
        return;
      }
    } while (!score_cache_bytes.compare_exchange_weak(
        used, used + bytes, std::memory_order_relaxed));
    if (!pool.try_charge_metadata_without_reclaim(bytes)) {
      score_cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
      return;
    }
    score_cache_.reset(new (std::nothrow) ScoreSlot[slots]);
    if (!score_cache_) {
      pool.release_metadata(bytes);
      score_cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
      return;
    }
    score_cache_size_ = slots;
  });
}

const format::FieldMetadata &FtsFieldReader::metadata() const {
  return container_->metadata().fields[field_];
}

Result<FtsDictionaryEntry> FtsFieldReader::lookup(std::string_view term) {
  return dictionary_->seek(term);
}

Result<FtsDictionaryEntry> FtsFieldReader::term_at(uint64_t ordinal) {
  return dictionary_->at(ordinal);
}

Result<FtsDocumentLength> FtsFieldReader::document(uint32_t row) {
  FtsDocumentWindow reader(&lengths_, length_layout_);
  return reader.at(row);
}

Result<std::unique_ptr<FtsDocumentReader>> FtsFieldReader::documents() {
  return std::unique_ptr<FtsDocumentReader>(
      new FtsDocumentReader(lengths_, length_layout_));
}

Status FtsDocumentWindow::refill(uint32_t row) {
  if (row >= layout_.rows) {
    return Status::InvalidArgument("FTS row is outside segment");
  }
  if (values_.can_map_full() && layout_.width > 0 &&
      layout_.rows <= UINT32_MAX) {
    const uint64_t total_bytes = layout_.rows * layout_.width;
    if (format::ValidRange(format::DocLengthLayout::kHeaderBytes, total_bytes,
                           values_.size())) {
      count_ = 0;
      auto full = values_.pin_full_mapped();
      if (!full) {
        return full.error();
      }
      first_ = 0;
      count_ = static_cast<uint32_t>(layout_.rows);
      codes_ = full->substr(format::DocLengthLayout::kHeaderBytes,
                            static_cast<size_t>(total_bytes));
      full_mapped_ = true;
      return Status::OK();
    }
  }
  full_mapped_ = false;
  const auto offset =
      format::DocLengthLayout::kHeaderBytes + uint64_t{row} * layout_.width;
  // Borrow contiguous codes through the native page boundary. A posting
  // batch can inspect all matching codes here without refilling per row.
  const auto count = std::min<uint64_t>(
      layout_.rows - row,
      std::max<size_t>(1, values_.page_remaining(offset) / layout_.width));
  count_ = 0;
  auto bytes = values_.read(offset, count * layout_.width);
  if (!bytes) {
    return bytes.error();
  }
  first_ = row;
  count_ = static_cast<uint32_t>(count);
  codes_ = *bytes;
  return Status::OK();
}

Result<FtsDocumentLength> FtsDocumentWindow::at(uint32_t row) {
  if ((full_mapped_ && values_.counting_ranges()) || row < first_ ||
      row - first_ >= count_) {
    auto status = refill(row);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  const auto *p = reinterpret_cast<const uint8_t *>(codes_.data()) +
                  static_cast<size_t>(row - first_) * layout_.width;
  uint32_t code = p[0];
  if (layout_.width != 1) {
    code |= uint32_t{p[1]} << 8;
    if (layout_.width == 4) {
      code |= (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
      return read_aux(row, code);
    }
  }
  if (code == layout_.escape()) {
    return read_aux(row, code);
  }
  return FtsDocumentLength{code != 0, code == 0 ? 0 : code - 1};
}

Status FtsDocumentWindow::at_present_slow(uint32_t row, uint32_t tf,
                                          uint32_t *out_length) {
  auto length = at(row);
  if (!length) {
    return length.error();
  }
  if (!length->present || tf > length->length) {
    return Corrupt();
  }
  *out_length = length->length;
  return Status::OK();
}

Status FtsDocumentWindow::at_batch(const uint32_t *docs, const uint32_t *tfs,
                                   uint32_t count, uint32_t *out_lengths) {
  if (full_mapped_ && values_.counting_ranges()) {
    count_ = 0;
    full_mapped_ = false;
  }
  uint32_t i = 0;
  if (layout_.width == 1) {
    while (i < count) {
      const uint32_t row = docs[i];
      if (row < first_ || row - first_ >= count_) {
        auto status = refill(row);
        if (!status.ok()) {
          return status;
        }
      }
      const uint64_t end = uint64_t{first_} + count_;
      const auto *base = reinterpret_cast<const uint8_t *>(codes_.data());
      const uint32_t base_row = first_;
      while (i < count && docs[i] < end) {
        const uint32_t r = docs[i];
        const uint32_t code = base[r - base_row];
        if (code == 0) {
          return Corrupt();
        }
        uint32_t len;
        if (code == UINT8_MAX) {
          auto aux = read_aux(r, code);
          if (!aux) {
            return aux.error();
          }
          if (!aux->present) {
            return Corrupt();
          }
          len = aux->length;
        } else {
          len = code - 1;
        }
        if (tfs[i] > len) {
          return Corrupt();
        }
        out_lengths[i] = len;
        ++i;
      }
    }
    return Status::OK();
  }
  if (layout_.width == 2) {
    while (i < count) {
      const uint32_t row = docs[i];
      if (row < first_ || row - first_ >= count_) {
        auto status = refill(row);
        if (!status.ok()) {
          return status;
        }
      }
      const uint64_t end = uint64_t{first_} + count_;
      const char *base = codes_.data();
      const uint32_t base_row = first_;
      while (i < count && docs[i] < end) {
        const uint32_t r = docs[i];
        uint16_t code = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        std::memcpy(&code, base + static_cast<size_t>(r - base_row) * 2, 2);
#else
        const auto *p = reinterpret_cast<const uint8_t *>(base) +
                        static_cast<size_t>(r - base_row) * 2;
        code = static_cast<uint16_t>(p[0] | (uint32_t{p[1]} << 8));
#endif
        if (code == 0) {
          return Corrupt();
        }
        uint32_t len;
        if (code == UINT16_MAX) {
          auto aux = read_aux(r, code);
          if (!aux) {
            return aux.error();
          }
          if (!aux->present) {
            return Corrupt();
          }
          len = aux->length;
        } else {
          len = code - 1;
        }
        if (tfs[i] > len) {
          return Corrupt();
        }
        out_lengths[i] = len;
        ++i;
      }
    }
    return Status::OK();
  }
  for (; i < count; ++i) {
    auto length = at(docs[i]);
    if (!length) {
      return length.error();
    }
    if (!length->present || tfs[i] > length->length) {
      return Corrupt();
    }
    out_lengths[i] = length->length;
  }
  return Status::OK();
}

Status FtsDocumentWindow::at_batch_unit_tf(const uint32_t *docs, uint32_t count,
                                           uint32_t *out_lengths) {
  if (full_mapped_ && values_.counting_ranges()) {
    count_ = 0;
    full_mapped_ = false;
  }
  uint32_t i = 0;
  if (layout_.width == 1) {
    while (i < count) {
      const uint32_t row = docs[i];
      if (row < first_ || row - first_ >= count_) {
        auto status = refill(row);
        if (!status.ok()) {
          return status;
        }
      }
      const uint64_t end = uint64_t{first_} + count_;
      const auto *base = reinterpret_cast<const uint8_t *>(codes_.data());
      const uint32_t base_row = first_;
      while (i < count && docs[i] < end) {
        const uint32_t r = docs[i];
        const uint32_t code = base[r - base_row];
        if (code < 2) {
          return Corrupt();
        }
        if (code == UINT8_MAX) {
          auto aux = read_aux(r, code);
          if (!aux) {
            return aux.error();
          }
          if (!aux->present || aux->length < 1) {
            return Corrupt();
          }
          out_lengths[i] = aux->length;
        } else {
          out_lengths[i] = code - 1;
        }
        ++i;
      }
    }
    return Status::OK();
  }
  if (layout_.width == 2) {
    while (i < count) {
      const uint32_t row = docs[i];
      if (row < first_ || row - first_ >= count_) {
        auto status = refill(row);
        if (!status.ok()) {
          return status;
        }
      }
      const uint64_t end = uint64_t{first_} + count_;
      const char *base = codes_.data();
      const uint32_t base_row = first_;
      while (i < count && docs[i] < end) {
        const uint32_t r = docs[i];
        uint16_t code = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        std::memcpy(&code, base + static_cast<size_t>(r - base_row) * 2, 2);
#else
        const auto *p = reinterpret_cast<const uint8_t *>(base) +
                        static_cast<size_t>(r - base_row) * 2;
        code = static_cast<uint16_t>(p[0] | (uint32_t{p[1]} << 8));
#endif
        if (code < 2) {
          return Corrupt();
        }
        if (code == UINT16_MAX) {
          auto aux = read_aux(r, code);
          if (!aux) {
            return aux.error();
          }
          if (!aux->present || aux->length < 1) {
            return Corrupt();
          }
          out_lengths[i] = aux->length;
        } else {
          out_lengths[i] = code - 1;
        }
        ++i;
      }
    }
    return Status::OK();
  }
  for (; i < count; ++i) {
    auto length = at(docs[i]);
    if (!length) {
      return length.error();
    }
    if (!length->present || length->length < 1) {
      return Corrupt();
    }
    out_lengths[i] = length->length;
  }
  return Status::OK();
}

bool FtsDocumentWindow::try_min_length_dense(const uint32_t *docs,
                                             uint32_t count,
                                             uint32_t *out_min_length) {
  if (full_mapped_ && values_.counting_ranges()) {
    count_ = 0;
    full_mapped_ = false;
  }
  if (count == 0 || (layout_.width != 1 && layout_.width != 2)) {
    return false;
  }
  const uint32_t first_doc = docs[0];
  const uint32_t last_doc = docs[count - 1];
  if (last_doc >= layout_.rows) {
    return false;
  }
  if (first_doc < first_ || last_doc - first_ >= count_) {
    if (static_cast<uint64_t>(last_doc - first_doc) * layout_.width > 4096) {
      return false;
    }
    if (first_doc < first_ || first_doc - first_ >= count_) {
      if (!refill(first_doc).ok()) {
        return false;
      }
    }
    if (last_doc - first_ >= count_) {
      return false;
    }
  }
  uint32_t min_code = UINT32_MAX;
  const uint32_t base_row = first_;
  if (layout_.width == 1) {
    const auto *base = reinterpret_cast<const uint8_t *>(codes_.data());
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t code = base[docs[i] - base_row];
      if (code < min_code) {
        min_code = code;
      }
    }
    if (min_code < 2 || min_code == UINT8_MAX) {
      return false;
    }
    *out_min_length = min_code - 1;
    return true;
  }
  const char *base = codes_.data();
  for (uint32_t i = 0; i < count; ++i) {
    uint16_t code = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    std::memcpy(&code, base + static_cast<size_t>(docs[i] - base_row) * 2, 2);
#else
    const auto *p = reinterpret_cast<const uint8_t *>(base) +
                    static_cast<size_t>(docs[i] - base_row) * 2;
    code = static_cast<uint16_t>(p[0] | (uint32_t{p[1]} << 8));
#endif
    if (code < min_code) {
      min_code = code;
    }
  }
  if (min_code < 2 || min_code == UINT16_MAX) {
    return false;
  }
  *out_min_length = min_code - 1;
  return true;
}

Result<FtsDocumentLength> FtsDocumentWindow::read_aux(uint32_t row,
                                                      uint32_t code) {
  if (layout_.width == 4) {
    auto bytes = aux_.read(layout_.aux_offset() + row / 8, 1);
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    const auto bits = static_cast<uint8_t>((*bytes)[0]);
    const bool present = (bits & (1u << (row % 8))) != 0;
    if ((!present && code != 0) ||
        (layout_.rows % 8 != 0 && row / 8 == layout_.rows / 8 &&
         (bits >> (layout_.rows % 8)) != 0)) {
      return tl::make_unexpected(Corrupt());
    }
    return FtsDocumentLength{present, code};
  }

  uint32_t left = 0, right = layout_.overflows;
  while (left < right) {
    const uint32_t mid = left + (right - left) / 2;
    auto bytes = aux_.read(layout_.aux_offset() + uint64_t{mid} * 8, 8);
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    format::Decoder decoder(*bytes);
    const uint32_t id = decoder.u32();
    if (id == row) {
      const uint32_t length = decoder.u32();
      if (length < layout_.escape() - 1) {
        return tl::make_unexpected(Corrupt());
      }
      return FtsDocumentLength{true, length};
    }
    if (id < row) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  return tl::make_unexpected(Corrupt());
}

float FtsFieldReader::score(uint64_t df, uint32_t tf, uint32_t length,
                            float boost) const {
  return scorer_.score_with_idf(scorer_.idf(df), tf, length, boost);
}

bool FtsFieldReader::usable_bounds(float boost) const {
  return bounds_verified_.load(std::memory_order_acquire) && boost == 1.0f &&
         SupportsFiniteBounds();
}

float ConservativeFtsTermScore(const BM25Scorer &scorer, uint64_t df,
                               float boost) {
  const float infinity = std::numeric_limits<float>::infinity();
  if (!SupportsFiniteBounds() || !std::isfinite(boost) || boost < 0 ||
      !(scorer.params().k1 >= 0) ||
      !(scorer.params().b >= 0 && scorer.params().b <= 1)) {
    return infinity;
  }
  const auto stats = scorer.stats();
  const float idf = boost * scorer.idf(df);
  if (!std::isfinite(idf)) {
    return infinity;
  }
  if (stats.total_docs == 0 || idf <= 0) {
    return 0;
  }
  const float average = stats.avg_doc_len();
  if (!(average > 0) || !std::isfinite(average)) {
    return infinity;
  }
  // For k1 >= 0, 0 <= b <= 1 and a positive average, the rounded
  // denominator is >= float(tf). Thus normalization is bounded by k1+1,
  // with four round-to-nearest factors (1+u): k1+1, numerator, division,
  // and final score multiplication. u=2^-24 is the FP32 unit roundoff,
  // not an empirical epsilon. A subnormal normalization is below 1 and
  // cannot approach this bound; add one denormal quantum for score underflow.
  // Compute each bound operation upward in double, then upward to float.
  // This uses current scorer/statistics and never trusts persisted max scores.
  const double double_infinity = std::numeric_limits<double>::infinity();
  auto upward = [&](double value) {
    return std::nextafter(value, double_infinity);
  };
  double upper = upward(static_cast<double>(scorer.params().k1) + 1.0);
  const double factor = 1.0 + std::numeric_limits<float>::epsilon() / 2.0;
  for (int rounding = 0; rounding < 4; ++rounding) {
    upper = upward(upper * factor);
  }
  // uint32 TF rounds to at most 2^32. If its numerator could overflow,
  // infinity is required even when the real-valued saturation is finite.
  if (upper > std::numeric_limits<float>::max() / 4294967296.0) {
    return infinity;
  }
  upper = upward(upper * idf);
  upper = upward(upper + std::numeric_limits<float>::denorm_min());
  return upper > std::numeric_limits<float>::max()
             ? infinity
             : std::nextafter(static_cast<float>(upper), infinity);
}

float FtsFieldReader::max_score(const FtsDictionaryEntry &term,
                                float boost) const {
  if (term.owner_.get() != dictionary_.get() || !SupportsFiniteBounds()) {
    return std::numeric_limits<float>::infinity();
  }
  return usable_bounds(boost)
             ? term.metadata().max_score
             : ConservativeFtsTermScore(
                   scorer_, term.metadata().document_frequency, boost);
}

Result<std::unique_ptr<FtsPostingCursor>> FtsFieldReader::postings(
    const FtsDictionaryEntry &term) {
  if (term.owner_.get() != dictionary_.get()) {
    return tl::make_unexpected(Status::InvalidArgument(
        "FTS term belongs to another field/generation"));
  }
  const auto &meta = term.metadata();
  const uint64_t blocks = (meta.document_frequency + 127) / 128;
  if ((meta.posting_tag == format::PostingTag::kPacked &&
       (meta.skips.offset % format::kPostingSkipBytes != 0 ||
        (meta.skips.length != blocks * format::kPostingSkipBytes &&
         meta.skips.length != blocks * format::kWidePostingSkipBytes))) ||
      (meta.posting_tag == format::PostingTag::kVarint &&
       meta.postings.length > 1288)) {
    return tl::make_unexpected(Corrupt());
  }
  std::unique_ptr<FtsPostingCursor> cursor(
      new FtsPostingCursor(shared_from_this()));
  cursor->term_ = term;
  cursor->block_count_ = blocks;
  if (meta.posting_tag == format::PostingTag::kPacked) {
    cursor->skip_bytes_ = static_cast<size_t>(meta.skips.length / blocks);
  }
  return cursor;
}

FtsPostingCursor::FtsPostingCursor(std::shared_ptr<FtsFieldReader> field)
    : owner_(std::move(field)),
      postings_(owner_->postings_),
      skips_(owner_->skips_),
      lengths_(&owner_->lengths_, owner_->length_layout_),
      position_index_(owner_->position_index_),
      single_positions_(owner_->positions_) {}

Result<format::PostingSkipEnd> FtsPostingCursor::skip(uint64_t ordinal) {
  const auto &term = term_.metadata();
  if (term.posting_tag != format::PostingTag::kPacked ||
      ordinal >= block_count_) {
    return tl::make_unexpected(Corrupt());
  }
  // The current block already owns a validated skip record. Adjacent loads
  // reuse it for their previous-block continuity check.
  if (started_ && ordinal == block_ordinal_) {
    return format::PostingSkipEnd{
        skip_.last_doc, skip_.max_score,
        skip_.postings.offset - term.postings.offset + skip_.postings.length,
        skip_.positions.offset - term.positions.offset +
            skip_.positions.length};
  }
  auto bytes =
      skips_.read(term.skips.offset + ordinal * skip_bytes_, skip_bytes_);
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  auto decoded = format::DecodePostingSkip(
      *bytes, skip_bytes_ == format::kWidePostingSkipBytes);
  if (!decoded) {
    return tl::make_unexpected(decoded.error());
  }
  if (decoded->last_doc >= owner_->container_->metadata().row_count ||
      decoded->postings_end > term.postings.length ||
      decoded->positions_end > term.positions.length ||
      (ordinal + 1 == block_count_ &&
       (decoded->postings_end != term.postings.length ||
        decoded->positions_end != term.positions.length))) {
    return tl::make_unexpected(Corrupt());
  }
  return decoded;
}

Status FtsPostingCursor::decode(uint64_t ordinal, format::PostingBlock *block,
                                format::PostingSkip *record) {
  const auto &term = term_.metadata();
  format::PostingSkip current;
  if (term.posting_tag == format::PostingTag::kInline) {
    if (ordinal != 0) {
      return Corrupt();
    }
    block->count = 1;
    block->docs[0] = term.inline_doc;
    block->tfs[0] = term.inline_tf;
    current.last_doc = term.inline_doc;
    current.count = 1;
    current.max_score = term.max_score;
  } else {
    uint32_t previous_last = 0;
    if (term.posting_tag == format::PostingTag::kPacked) {
      auto found = skip(ordinal);
      if (!found) {
        return found.error();
      }
      format::PostingSkipEnd start;
      if (ordinal != 0) {
        auto previous = skip(ordinal - 1);
        if (!previous) {
          return previous.error();
        }
        start = *previous;
        if (start.last_doc >= found->last_doc) {
          return Corrupt();
        }
        previous_last = start.last_doc;
      }
      if (start.postings_end >= found->postings_end ||
          found->postings_end - start.postings_end >
              format::kMaxPackedPostingBytes ||
          start.positions_end >= found->positions_end) {
        return Corrupt();
      }
      current.last_doc = found->last_doc;
      current.max_score = found->max_score;
      current.count = static_cast<uint32_t>(
          std::min<uint64_t>(128, term.document_frequency - 128 * ordinal));
      current.postings = {term.postings.offset + start.postings_end,
                          found->postings_end - start.postings_end};
      current.positions = {term.positions.offset + start.positions_end,
                           found->positions_end - start.positions_end};
    } else {
      if (ordinal != 0) {
        return Corrupt();
      }
      current.count = static_cast<uint32_t>(term.document_frequency);
      current.max_score = term.max_score;
      current.postings = term.postings;
      current.positions = term.positions;
    }
    auto bytes = postings_.read(current.postings.offset,
                                static_cast<size_t>(current.postings.length));
    if (!bytes) {
      return bytes.error();
    }
    auto status = format::DecodePostingsInto(
        *bytes,
        term.posting_tag == format::PostingTag::kPacked
            ? format::PostingEncoding::kPacked
            : format::PostingEncoding::kVarint,
        block);
    if (!status.ok()) {
      return status;
    }
    if (block->count != current.count ||
        block->docs[block->count - 1] >=
            owner_->container_->metadata().row_count ||
        (ordinal != 0 && block->docs[0] <= previous_last) ||
        (term.posting_tag == format::PostingTag::kPacked &&
         block->docs[block->count - 1] != current.last_doc)) {
      return Corrupt();
    }
    current.last_doc = block->docs[block->count - 1];
  }
  *record = current;
  return Status::OK();
}

Status FtsPostingCursor::load(uint64_t ordinal) {
  auto status = decode(ordinal, &block_, &skip_);
  if (!status.ok()) {
    return status;
  }
  block_ordinal_ = ordinal;
  within_ = 0;
  started_ = true;
  // A shallow probe of this block may have used the looser term bound.
  bound_cache_.reset();
  return Status::OK();
}

Result<std::optional<FtsPosting>> FtsPostingCursor::next() {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (eof_) {
    return std::optional<FtsPosting>{};
  }
  if (!started_) {
    status_ = load(0);
  } else if (within_ + 1 < block_.count) {
    ++within_;
  } else if (block_ordinal_ + 1 < block_count_) {
    status_ = load(block_ordinal_ + 1);
  } else {
    eof_ = true;
    return std::optional<FtsPosting>{};
  }
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  return std::optional<FtsPosting>{{block_.docs[within_], block_.tfs[within_]}};
}

Result<std::optional<FtsPosting>> FtsPostingCursor::advance(uint32_t target) {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (eof_) {
    return std::optional<FtsPosting>{};
  }
  if (!started_ &&
      term_.metadata().posting_tag != format::PostingTag::kPacked) {
    status_ = load(0);
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
  }
  if (!started_ || skip_.last_doc < target) {
    uint64_t lo = started_ ? block_ordinal_ + 1 : 0;
    uint64_t hi = block_count_;
    if (started_) {
      // WAND frequently advances just beyond the current block. First locate
      // a nearby bracket; a full-list binary search touches distant skip pages
      // even for an adjacent block, evicting useful verified pages.
      uint64_t step = 1;
      while (lo < hi) {
        const uint64_t probe = lo + std::min(step, hi - lo) - 1;
        auto found = skip(probe);
        if (!found) {
          return tl::make_unexpected(status_ = found.error());
        }
        if (found->last_doc >= target) {
          hi = probe;
          break;
        }
        lo = probe + 1;
        step = std::min(step, (block_count_ + 1) / 2) * 2;
      }
    }
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      auto found = skip(mid);
      if (!found) {
        return tl::make_unexpected(status_ = found.error());
      }
      if (found->last_doc < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo == block_count_) {
      eof_ = true;
      return std::optional<FtsPosting>{};
    }
    status_ = load(lo);
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
  }
  const auto *begin = block_.docs.data();
  if (begin[within_] < target) {
    // WAND usually seeks to the current or an adjacent posting. Bracket the
    // target from the current position before searching a larger remainder.
    uint32_t lo = within_ + 1;
    uint32_t hi = block_.count - 1;  // The loaded block ends at/after target.
    uint32_t step = 1;
    while (lo < hi) {
      const uint32_t probe = lo + std::min(step - 1, hi - lo);
      if (begin[probe] >= target) {
        hi = probe;
        break;
      }
      lo = probe + 1;
      step *= 2;
    }
    within_ = static_cast<uint32_t>(
        std::lower_bound(begin + lo, begin + hi, target) - begin);
  }
  return std::optional<FtsPosting>{{block_.docs[within_], block_.tfs[within_]}};
}

Result<FtsPostingBatch> FtsPostingCursor::next_batch() {
  auto first = next();
  if (!first) {
    return tl::make_unexpected(first.error());
  }
  if (!first->has_value()) {
    return FtsPostingBatch{};
  }
  return current_batch();
}

Result<FtsPostingBatch> FtsPostingCursor::current_batch() {
  const uint32_t start = within_;
  const uint32_t count = block_.count - start;
  auto status =
      lengths_.at_batch(block_.docs.data() + start, block_.tfs.data() + start,
                        count, batch_lengths_.data());
  if (!status.ok()) {
    return tl::make_unexpected(status_ = status);
  }
  within_ = block_.count - 1;
  return FtsPostingBatch{count, block_.docs.data() + start,
                         block_.tfs.data() + start, batch_lengths_.data()};
}

Status FtsFieldReader::collect_topk(const FtsDictionaryEntry &term,
                                    const FtsTermTopK &out, uint32_t begin,
                                    uint32_t end) {
  auto opened = postings(term);
  if (!opened) {
    return opened.error();
  }
  auto &cursor = **opened;
  const uint64_t rows = std::min<uint64_t>(row_count(), end - begin);
  const bool can_fill_before_block =
      cursor.block_count_ > 1 || out.topk.threshold() > 0;
  const bool finite_bounds = can_fill_before_block && SupportsFiniteBounds() &&
                             std::isfinite(out.weight) && out.avg_dl > 0 &&
                             std::isfinite(out.avg_dl) && out.params.k1 >= 0 &&
                             std::isfinite(out.params.k1) &&
                             out.params.b >= 0 && out.params.b <= 1;
  // Parent IDF/boost can vary; normalization still depends on the same
  // parameters and average document length.
  const bool same_norm =
      finite_bounds && out.weight > 0 &&
      term.metadata().posting_tag == format::PostingTag::kPacked &&
      out.params.k1 == scorer_.params().k1 &&
      out.params.b == scorer_.params().b &&
      out.avg_dl == scorer_.stats().avg_doc_len();
  const float source_weight =
      same_norm && usable_bounds(1.0f)
          ? scorer_.idf(term.metadata().document_frequency)
          : 0.0f;
  const bool stored_bounds = source_weight > 0 && std::isfinite(source_weight);
  // Every record occupies at least 16 bytes. In these units successive
  // terms have disjoint key ranges, even when a previous term used 24 bytes.
  const uint64_t first_skip =
      term.metadata().skips.offset / format::kPostingSkipBytes;
  const bool learn = same_norm && !stored_bounds && first_skip < UINT32_MAX &&
                     cursor.block_count_ <= UINT32_MAX - first_skip;
  // The first slot gates new writes. A different term may have displaced
  // this tag while leaving useful bounds in the rest of the posting list.
  constexpr uint32_t seen_only = UINT32_MAX;  // A NaN, never a saved maximum.
  bool repeated = false;
  size_t cacheable_blocks = 0;
  size_t first_slot = 0;
  if (learn) {
    prepare_score_cache();
    if (score_cache_) {
      const uint64_t tag = (first_skip + 1) << 32;
      first_slot = first_skip % score_cache_size_;
      auto &first = score_cache_[first_slot].value;
      const uint64_t previous = first.load(std::memory_order_relaxed);
      repeated = (previous >> 32) == first_skip + 1;
      // An empty first slot means we have never learned this term. Otherwise
      // probe at most one cycle, so a long posting cannot evict its own prefix.
      if (previous != 0) {
        cacheable_blocks = score_cache_size_;
      }
      if (!repeated) {
        first.store(tag | seen_only, std::memory_order_relaxed);
      }
    }
  }
  std::array<float, FtsPostingBatch::kCapacity> scores;
  for (uint64_t ordinal = 0; ordinal < cursor.block_count_; ++ordinal) {
    const float threshold = out.topk.threshold();
    const uint32_t key = static_cast<uint32_t>(first_skip + ordinal + 1);
    std::atomic<uint64_t> *slot = nullptr;
    if (ordinal < cacheable_blocks) {
      const size_t index = first_slot + static_cast<size_t>(ordinal);
      const size_t wrapped =
          index < cacheable_blocks ? index : index - cacheable_blocks;
      slot = &score_cache_[wrapped].value;
    }
    const uint64_t cached = slot ? slot->load(std::memory_order_relaxed) : 0;
    const bool learned = slot && static_cast<uint32_t>(cached >> 32) == key &&
                         static_cast<uint32_t>(cached) != seen_only;
    float norm = 0;
    if (learned) {
      const auto bits = static_cast<uint32_t>(cached);
      std::memcpy(&norm, &bits, sizeof(norm));
    }
    if (threshold > 0 &&
        (stored_bounds || (learned && out.weight * norm <= threshold))) {
      auto record = cursor.skip(ordinal);
      if (!record) {
        return record.error();
      }
      if (record->last_doc >= rows) {
        return Status::InternalError("FTS posting outside its row domain");
      }
      if (learned || RescaleVerifiedBound(record->max_score, source_weight,
                                          out.weight) <= threshold) {
        continue;
      }
    }
    auto status = cursor.load(ordinal);
    if (!status.ok()) {
      return status;
    }
    const auto &block = cursor.block_;
    if (block.docs[block.count - 1] >= rows) {
      return Status::InternalError("FTS posting outside its row domain");
    }
    if (finite_bounds && !stored_bounds && !learned && threshold > 0 &&
        MaxShortestDocScore(block, out.weight, out.params, out.avg_dl,
                            threshold) <= threshold) {
      // Later equal scores cannot enter the heap. Skip their length reads.
      continue;
    }
    auto batch = cursor.current_batch();
    if (!batch) {
      return batch.error();
    }
    const bool fill_cache = repeated && slot && !learned;
    if (fill_cache) {
      const float maximum = BM25Scorer::score_payload_batch_with_max(
          out.weight, batch->tfs, batch->lengths, batch->count, out.params,
          out.avg_dl, scores.data());
      uint32_t bits;
      std::memcpy(&bits, &maximum, sizeof(bits));
      slot->store((uint64_t{key} << 32) | bits, std::memory_order_relaxed);
    } else {
      BM25Scorer::score_payload_batch(out.weight, batch->tfs, batch->lengths,
                                      batch->count, out.params, out.avg_dl,
                                      scores.data());
    }
    for (uint32_t i = 0; i < batch->count; ++i) {
      out.topk.add(begin + batch->docs[i], scores[i]);
    }
  }
  return Status::OK();
}

Result<uint32_t> FtsPostingCursor::doc_length() {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (!started_ || eof_) {
    return tl::make_unexpected(
        Status::FailedPrecondition("FTS posting cursor has no document"));
  }
  uint32_t length = 0;
  auto status =
      lengths_.at_present(block_.docs[within_], block_.tfs[within_], &length);
  if (!status.ok()) {
    return tl::make_unexpected(status_ = status);
  }
  return length;
}

Result<uint64_t> FtsPostingCursor::position_checkpoint(uint32_t doc) {
  const auto &term = term_.metadata();
  const uint32_t width = format::PositionCheckpointWidth(term);
  const uint64_t ordinal = format::PositionCheckpointCount(
      block_ordinal_ * format::kBlockDocs + doc, term);
  auto bytes =
      position_index_.read(*term.position_checkpoints + ordinal * width, width);
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  format::Decoder decoder(*bytes);
  const uint64_t relative = width == 4 ? decoder.u32() : decoder.u64();
  if (relative < doc || !format::ValidRange(relative, block_.count - doc,
                                            skip_.positions.length)) {
    return tl::make_unexpected(Corrupt());
  }
  return skip_.positions.offset + relative;
}

Result<uint64_t> FtsPostingCursor::position_size(uint64_t offset,
                                                 uint64_t remaining,
                                                 uint32_t tf) {
  if (tf > format::kBlockDocs) {
    if (remaining < kLongPositionHeaderBytes) {
      return tl::make_unexpected(Corrupt());
    }
    auto bytes = single_positions_.read(offset, kLongPositionHeaderBytes);
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    format::Decoder header(*bytes);
    if (header.u32() != 2 || header.u32() != tf) {
      return tl::make_unexpected(Corrupt());
    }
    header.take(16);
    const uint64_t payload = header.u64();
    if (payload < tf || payload > 5ull * tf ||
        payload > remaining - kLongPositionHeaderBytes) {
      return tl::make_unexpected(Corrupt());
    }
    return kLongPositionHeaderBytes + payload;
  }
  if (remaining < tf) {
    return tl::make_unexpected(Corrupt());
  }
  auto bytes = single_positions_.read(
      offset, static_cast<size_t>(std::min<uint64_t>(5u * tf, remaining)));
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  // A one-byte delta is always canonical. If all TF deltas fit in one
  // byte, their sum is at most 128 * 127 and cannot overflow uint32_t.
  if (tf == 1) {
    const auto first = static_cast<uint8_t>(bytes->front());
    if (first < 128) {
      single_position_ = first;
      return 1;
    }
  } else {
    uint64_t high = 0;
    uint32_t i = 0;
    for (; i + sizeof(uint64_t) <= tf; i += sizeof(uint64_t)) {
      uint64_t word;
      std::memcpy(&word, bytes->data() + i, sizeof(word));
      high |= word;
    }
    for (; i < tf; ++i) {
      high |= static_cast<uint8_t>((*bytes)[i]);
    }
    if (!(high & UINT64_C(0x8080808080808080))) {
      return tf;
    }
  }
  format::Decoder decoder(*bytes);
  uint32_t position = 0;
  for (uint32_t i = 0; i < tf; ++i) {
    const uint64_t delta = decoder.varint();
    if (!decoder.ok() || delta > UINT32_MAX - position) {
      return tl::make_unexpected(Corrupt());
    }
    position += static_cast<uint32_t>(delta);
  }
  if (tf == 1) {
    single_position_ = position;
  }
  return bytes->size() - decoder.remaining();
}

Result<format::ByteRange> FtsPostingCursor::position_range(bool sequential) {
  const auto &term = term_.metadata();
  if (term.posting_tag == format::PostingTag::kInline) {
    if (term.inline_tf == 1 && position_block_ == UINT64_MAX) {
      auto length =
          position_size(term.positions.offset, term.positions.length, 1);
      if (!length) {
        return tl::make_unexpected(length.error());
      }
      if (*length != term.positions.length) {
        return tl::make_unexpected(Corrupt());
      }
      position_block_ = block_ordinal_;
    }
    return term.positions;
  }
  uint32_t doc = 0;
  uint64_t offset = skip_.positions.offset;
  if (position_block_ == block_ordinal_ && position_doc_ <= within_) {
    if (position_doc_ == within_) {
      return position_range_;
    }
    doc = position_doc_ + 1;
    offset = position_range_.offset + position_range_.length;
  }
  const uint32_t mask = format::PositionCheckpointInterval(term) - 1;
  const uint32_t checkpoint = within_ & ~mask;
  if (!sequential && term.position_checkpoints && doc < checkpoint) {
    auto start = position_checkpoint(checkpoint);
    if (!start) {
      return tl::make_unexpected(start.error());
    }
    offset = *start;
    doc = checkpoint;
  }
  const uint64_t end = skip_.positions.offset + skip_.positions.length;
  for (; doc <= within_; ++doc) {
    if (sequential && term.position_checkpoints && doc && (doc & mask) == 0) {
      auto expected = position_checkpoint(doc);
      if (!expected) {
        return tl::make_unexpected(expected.error());
      }
      if (*expected != offset) {
        return tl::make_unexpected(Corrupt());
      }
    }
    auto length = position_size(offset, end - offset, block_.tfs[doc]);
    if (!length) {
      return tl::make_unexpected(length.error());
    }
    if (doc == within_) {
      position_range_ = {offset, *length};
    }
    offset += *length;
  }
  if ((within_ + 1 == block_.count) != (offset == end)) {
    return tl::make_unexpected(Corrupt());
  }
  position_doc_ = within_;
  position_block_ = block_ordinal_;
  return position_range_;
}

Result<std::unique_ptr<FtsPositionCursor>> FtsPostingCursor::positions(
    bool sequential) {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (!started_ || eof_) {
    return tl::make_unexpected(
        Status::FailedPrecondition("FTS posting cursor has no document"));
  }
  if (term_.metadata().position_tag == format::PositionTag::kInline) {
    return FtsPositionCursor::Inline(owner_->container_,
                                     term_.metadata().inline_position);
  }
  auto range = position_range(sequential);
  if (!range) {
    return tl::make_unexpected(status_ = range.error());
  }
  if (block_.tfs[within_] == 1) {
    // The posting cursor already decoded this value when locating the next
    // document boundary. Return a value independent of its section window.
    return FtsPositionCursor::Inline(owner_->container_, single_position_);
  }
  auto cursor = FtsPositionCursor::Open(
      owner_->positions_, owner_->position_index_, *range, block_.tfs[within_]);
  if (!cursor) {
    return tl::make_unexpected(status_ = cursor.error());
  }
  return cursor;
}

void FtsPostingCursor::release_position_windows() {
  position_index_.release_window();
  single_positions_.release_window();
}

uint32_t FtsPostingCursor::block_last_doc() const {
  return started_ && !eof_ ? skip_.last_doc : UINT32_MAX;
}

float FtsPostingCursor::conservative_bound(float boost) const {
  // Sequential batch scans never probe block bounds. Compute the term ceiling
  // only when requested and reuse it for later blocks of the same cursor.
  if (boost != conservative_boost_) {
    conservative_max_score_ = ConservativeFtsTermScore(
        owner_->scorer_, term_.metadata().document_frequency, boost);
    conservative_boost_ = boost;
  }
  return conservative_max_score_;
}

float FtsPostingCursor::runtime_bound(const format::PostingBlock &block,
                                      float boost) const {
  const float maximum = conservative_bound(boost);
  if (!std::isfinite(maximum) || !SupportsFiniteBounds()) {
    return std::numeric_limits<float>::infinity();
  }
  if (maximum == 0) {
    return 0;
  }
  const auto &scorer = owner_->scorer_;
  const auto stats = scorer.stats();
  return MaxShortestDocScore(
      block, boost * stats.idf(term_.metadata().document_frequency),
      scorer.params(), stats.avg_doc_len(),
      std::numeric_limits<float>::infinity());
}

float FtsPostingCursor::block_max_score(float boost) const {
  if (!started_ || eof_) {
    return std::numeric_limits<float>::infinity();
  }
  return owner_->usable_bounds(boost) ? skip_.max_score
                                      : runtime_bound(block_, boost);
}

Result<FtsPostingBound> FtsPostingCursor::bound(uint32_t target, float boost) {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (!SupportsFiniteBounds() || !std::isfinite(boost) || boost < 0) {
    return FtsPostingBound{std::numeric_limits<float>::infinity(), UINT32_MAX};
  }
  if (bound_cache_ && boost == bound_boost_ && target >= bound_start_ &&
      target <= bound_cache_->last_doc) {
    return *bound_cache_;
  }
  const auto &term = term_.metadata();
  uint64_t ordinal = 0;
  uint32_t first = 0;
  FtsPostingBound result{term.max_score, UINT32_MAX};
  if (started_ && target >= block_.docs[0] && target <= skip_.last_doc) {
    ordinal = block_ordinal_;
    first = block_.docs[0];
    result = {skip_.max_score, skip_.last_doc};
  } else if (term.posting_tag == format::PostingTag::kPacked) {
    // Find the candidate block without disturbing document or position state.
    uint64_t hi = block_count_;
    while (ordinal < hi) {
      const uint64_t mid = ordinal + (hi - ordinal) / 2;
      auto found = skip(mid);
      if (!found) {
        return tl::make_unexpected(status_ = found.error());
      }
      if (found->last_doc < target) {
        ordinal = mid + 1;
        first = found->last_doc + 1;
      } else {
        result = {found->max_score, found->last_doc};
        hi = mid;
      }
    }
  } else if (term.posting_tag == format::PostingTag::kInline) {
    result.last_doc = term.inline_doc;
  }
  if (ordinal < block_count_ && target <= result.last_doc &&
      !owner_->usable_bounds(boost)) {
    if (started_ && block_ordinal_ == ordinal) {
      result = {runtime_bound(block_, boost), skip_.last_doc};
    } else {
      // A matching scorer identity cannot prove the stored bound is high
      // enough. Use the scorer's term ceiling until traversal decodes this
      // block; a shallow BMW probe then reads only skip records.
      result.score = conservative_bound(boost);
    }
  }
  if (ordinal == block_count_ || target > result.last_doc) {
    result = {0, UINT32_MAX};
    first = target;
  }
  bound_start_ = first;
  bound_boost_ = boost;
  bound_cache_ = result;
  return result;
}

Status FtsFieldReader::verify(
    const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
  bounds_verified_.store(false, std::memory_order_release);
  auto totals = FtsSpool::Create(workspace);
  if (!totals) {
    return totals.error();
  }
  auto status = dictionary_->verify();
  if (!status.ok()) {
    return status;
  }
  const auto &meta = metadata();
  bool bounds = meta.scoring_identity == FtsScoringIdentity(scorer_.params()) &&
                meta.bound_statistics_identity ==
                    FtsBoundStatisticsIdentity(scorer_.params(),
                                               meta.scoring_document_count,
                                               meta.total_tokens) &&
                SupportsFiniteBounds();
  const uint64_t rows = container_->metadata().row_count;
  const std::string zeros(8192, '\0');
  for (uint64_t row = 0; row < rows;) {
    const uint64_t count = std::min<uint64_t>(1024, rows - row);
    status = (*totals)->append(
        std::string_view(zeros).substr(0, static_cast<size_t>(count * 8)));
    if (!status.ok()) {
      return status;
    }
    row += count;
  }
  for (uint64_t ordinal = 0; ordinal < meta.term_count; ++ordinal) {
    auto term = dictionary_->at(ordinal);
    if (!term) {
      return term.error();
    }
    auto cursor = postings(*term);
    if (!cursor) {
      return cursor.error();
    }
    const auto &term_meta = term->metadata();
    const float idf = scorer_.idf(term_meta.document_frequency);
    uint64_t df = 0, tf = 0, position_end = term_meta.positions.offset;
    while (true) {
      auto posting = (*cursor)->next();
      if (!posting) {
        return posting.error();
      }
      if (!posting->has_value()) {
        break;
      }
      const auto doc = **posting;
      auto length = (*cursor)->doc_length();
      if (!length) {
        return length.error();
      }
      auto total = (*totals)->read(static_cast<uint64_t>(doc.doc) * 8, 8);
      if (!total) {
        return total.error();
      }
      format::Decoder decoder(*total);
      const uint64_t accumulated = decoder.u64();
      if (!format::ValidRange(accumulated, doc.tf, *length)) {
        return Corrupt();
      }
      std::string updated;
      format::AppendU64(accumulated + doc.tf, &updated);
      status =
          (*totals)->overwrite(static_cast<uint64_t>(doc.doc) * 8, updated);
      if (!status.ok()) {
        return status;
      }
      if (term_meta.position_tag == format::PositionTag::kExternal) {
        auto range = (*cursor)->position_range(/*sequential=*/true);
        if (!range) {
          return range.error();
        }
        if (range->offset != position_end) {
          return Corrupt();
        }
        position_end += range->length;
      }
      auto positions = (*cursor)->positions(/*sequential=*/true);
      if (!positions) {
        return positions.error();
      }
      uint64_t count = 0;
      while (true) {
        auto position = (*positions)->next();
        if (!position) {
          return position.error();
        }
        if (!position->has_value()) {
          break;
        }
        ++count;
      }
      if (count != doc.tf) {
        return Corrupt();
      }
      const float value = scorer_.score_with_idf(idf, doc.tf, *length);
      if (!std::isfinite(value) || value < 0) {
        bounds = false;
      } else if (value > term_meta.max_score ||
                 value > (*cursor)->skip_.max_score) {
        bounds = false;
      }
      ++df;
      tf += doc.tf;
    }
    if (df != term_meta.document_frequency || tf != term_meta.total_frequency ||
        position_end !=
            term_meta.positions.offset + term_meta.positions.length) {
      return Corrupt();
    }
  }
  FtsDocumentWindow lengths(&lengths_, length_layout_);
  uint64_t present = 0, tokens = 0, overflows = 0;
  for (uint64_t row = 0; row < rows; ++row) {
    auto length = lengths.at(static_cast<uint32_t>(row));
    if (!length) {
      return length.error();
    }
    auto total = (*totals)->read(row * 8, 8);
    if (!total) {
      return total.error();
    }
    format::Decoder decoder(*total);
    if (decoder.u64() != length->length) {
      return Corrupt();
    }
    present += length->present ? 1 : 0;
    tokens += length->length;
    overflows += length_layout_.width != 4 &&
                 length->length >= length_layout_.escape() - 1;
  }
  // Every escape found a unique matching sidecar key. Equal cardinality also
  // excludes unused, duplicate or out-of-order overflow records.
  if (overflows != length_layout_.overflows || present != meta.present_count ||
      tokens != meta.total_tokens ||
      (meta.scoring_document_count == 0 && tokens != 0)) {
    return Corrupt();
  }
  bounds_verified_.store(bounds, std::memory_order_release);
  return Status::OK();
}

}  // namespace zvec::fts
