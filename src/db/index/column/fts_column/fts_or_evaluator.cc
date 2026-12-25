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
#include <array>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/internal/platform.h>
#include "fts_field.h"
#include "fts_reader.h"

#if defined(__GNUC__) || defined(__clang__)
#define ZVEC_FTS_ALWAYS_INLINE __attribute__((always_inline)) inline
#define ZVEC_FTS_NOINLINE __attribute__((noinline))
#define ZVEC_FTS_COLD __attribute__((noinline, cold))
#define ZVEC_FTS_RESTRICT __restrict__
#define ZVEC_FTS_HIDDEN __attribute__((visibility("hidden")))
#elif defined(_MSC_VER)
#define ZVEC_FTS_ALWAYS_INLINE __forceinline
#define ZVEC_FTS_NOINLINE __declspec(noinline)
#define ZVEC_FTS_COLD __declspec(noinline)
#define ZVEC_FTS_RESTRICT __restrict
#define ZVEC_FTS_HIDDEN
#else
#define ZVEC_FTS_ALWAYS_INLINE inline
#define ZVEC_FTS_NOINLINE
#define ZVEC_FTS_COLD
#define ZVEC_FTS_RESTRICT
#define ZVEC_FTS_HIDDEN
#endif

namespace zvec::fts {
namespace {

// L1-friendly window geometry (16 KiB ess_scores, 8 KiB rel_to_surv).
constexpr uint32_t kOrWindowSize = 4096;
constexpr uint32_t kOrWindowWords = kOrWindowSize / 64;
constexpr uint32_t kOrInitWindowSize = 512;
constexpr uint32_t kOrBatchNeThreshold = 4;
constexpr uint32_t kOrNormLutSize = 512;
constexpr uint32_t kOrNormLutMaxTf = 8;
constexpr uint16_t kNoSurv = UINT16_MAX;

alignas(64) constexpr std::array<uint32_t, format::kBlockDocs> kUnitTfs = [] {
  std::array<uint32_t, format::kBlockDocs> arr{};
  for (size_t i = 0; i < arr.size(); ++i) {
    arr[i] = 1u;
  }
  return arr;
}();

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

Status Corrupt() {
  return Status::InternalError(
      "Malformed FTS field/posting reference or statistics");
}

float RescaleVerifiedBound(float bound, float source_weight, float weight) {
  if (source_weight == weight) {
    return bound;
  }
  const float norm =
      std::nextafter(bound, std::numeric_limits<float>::infinity()) /
      source_weight;
  return weight * norm;
}

float ConservativeTermUpper(BM25Params params, SegmentStatsSnapshot stats,
                            uint64_t df, float boost) {
  const float infinity = std::numeric_limits<float>::infinity();
  if (!SupportsFiniteBounds() || !std::isfinite(boost) || boost < 0 ||
      !(params.k1 >= 0) || !std::isfinite(params.k1) ||
      !(params.b >= 0 && params.b <= 1)) {
    return infinity;
  }
  if (stats.total_docs == 0 || boost == 0) {
    return 0.0f;
  }
  const float idf_raw = stats.idf(df);
  if (idf_raw <= 0.0f) {
    return 0.0f;
  }
  const float weight = boost * idf_raw;
  if (!std::isfinite(weight)) {
    return infinity;
  }
  if (weight <= 0.0f) {
    return 0.0f;
  }
  const float average = stats.avg_doc_len();
  if (!(average > 0.0f) || !std::isfinite(average)) {
    return infinity;
  }
  const double double_infinity = std::numeric_limits<double>::infinity();
  auto upward = [&](double value) {
    return std::nextafter(value, double_infinity);
  };
  double upper = upward(static_cast<double>(params.k1) + 1.0);
  const double factor = 1.0 + std::numeric_limits<float>::epsilon() / 2.0;
  for (int rounding = 0; rounding < 4; ++rounding) {
    upper = upward(upper * factor);
  }
  if (upper > std::numeric_limits<float>::max() / 4294967296.0) {
    return infinity;
  }
  upper = upward(upper * weight);
  upper = upward(upper + std::numeric_limits<float>::denorm_min());
  return upper > std::numeric_limits<float>::max()
             ? infinity
             : std::nextafter(static_cast<float>(upper), infinity);
}

inline bool DecodeSkipInline(std::string_view bytes,
                             format::PostingSkipEnd *out) {
  if (bytes.size() != format::kPostingSkipBytes) {
    return false;
  }
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  uint32_t post_end = 0;
  std::memcpy(&out->last_doc, bytes.data(), 4);
  std::memcpy(&out->max_score, bytes.data() + 4, 4);
  std::memcpy(&post_end, bytes.data() + 8, 4);
  std::memcpy(&out->positions_end, bytes.data() + 12, 8);
  out->postings_end = post_end;
#else
  format::Decoder d(bytes);
  out->last_doc = d.u32();
  const uint32_t score_bits = d.u32();
  std::memcpy(&out->max_score, &score_bits, 4);
  out->postings_end = d.u32();
  out->positions_end = d.u64();
#endif
  return format::ValidPostingSkip(*out);
}

ZVEC_FTS_ALWAYS_INLINE float PrevPosFloat(float x) {
  if (!(x > 0.0f) || !std::isfinite(x)) {
    return -1.0f;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  bits -= 1u;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

ZVEC_FTS_ALWAYS_INLINE uint32_t ReadU16LE(const char *bytes, size_t idx) {
  uint16_t v = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  std::memcpy(&v, bytes + idx * 2, 2);
#else
  const auto *p = reinterpret_cast<const uint8_t *>(bytes) + idx * 2;
  v = static_cast<uint16_t>(p[0] | (uint32_t{p[1]} << 8));
#endif
  return v;
}

ZVEC_FTS_ALWAYS_INLINE uint32_t ReadU32LE(const uint8_t *bytes) {
  uint32_t v = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  std::memcpy(&v, bytes, 4);
#else
  v = uint32_t{bytes[0]} | (uint32_t{bytes[1]} << 8) |
      (uint32_t{bytes[2]} << 16) | (uint32_t{bytes[3]} << 24);
#endif
  return v;
}

// Inline branchless binary search for small sorted posting blocks (<= 128).
ZVEC_FTS_ALWAYS_INLINE uint32_t FindFirstGeInline(const uint32_t *docs,
                                                  uint32_t count,
                                                  uint32_t target,
                                                  uint32_t start) {
  if (start >= count || docs[start] >= target) {
    return start;
  }
  const uint32_t near_end = start + 8u < count ? start + 8u : count;
  for (uint32_t i = start + 1u; i < near_end; ++i) {
    if (docs[i] >= target) {
      return i;
    }
  }
  uint32_t lo = near_end;
  uint32_t len = count - lo;
  while (len > 1u) {
    const uint32_t half = len >> 1;
    lo += (docs[lo + half] < target) ? half : 0u;
    len -= half;
  }
  return lo + (lo < count && docs[lo] < target ? 1u : 0u);
}

struct WinClause {
  uint32_t idx;
  float upper;
};

struct Survivor {
  float acc;
  uint16_t rel;
  uint16_t dl16;  // 0 indicates dl >= UINT16_MAX (fetched on demand)
};

}  // namespace

// ============================================================================
// FtsFieldReader::OrRunner: windowed Block-Max MaxScore OR evaluator.
// ============================================================================
class ZVEC_FTS_HIDDEN FtsFieldReader::OrRunner {
 private:
  struct OrClause {
    const FtsDictionaryEntry *entry{nullptr};
    const format::TermMetadata *meta{nullptr};
    uint64_t block_count{0};
    uint32_t orig_idx{0};
    float weight{0.0f};
    float source_weight{0.0f};
    float term_upper{std::numeric_limits<float>::infinity()};

    FtsSectionWindow postings;
    FtsSectionWindow skips;

    format::PostingBlock block;
    uint64_t loaded_block{UINT64_MAX};
    uint32_t loaded_last_doc{0};
    float loaded_block_upper{std::numeric_limits<float>::infinity()};
    format::PostingSkipEnd loaded_skip_end{};
    uint8_t loaded_tf_width{32};
    bool loaded_tfs_decoded{false};
    uint64_t loaded_tf_sec_off{0};
    size_t loaded_tf_len{0};

    uint32_t pos{0};
    uint32_t cur_doc{UINT32_MAX};
    bool eof{false};
    bool needs_seek{true};

    bool probe_valid{false};
    bool probe_eof{false};
    uint64_t probe_ordinal{0};
    uint32_t probe_min_doc{0};
    uint32_t probe_last_doc{0};
    format::PostingSkipEnd probe_skip{};

    OrClause(const FtsSectionReader::Layout &postings_layout,
             const FtsSectionReader::Layout &skips_layout)
        : postings(postings_layout), skips(skips_layout) {}
  };

 public:
  OrRunner(FtsFieldReader *reader, SegmentStatsSnapshot stats,
           BM25Params params, bool persisted_bounds, const float *norm_lut_flat,
           bool norm_lut_valid)
      : reader_(reader),
        rows_(reader->row_count()),
        stats_(stats),
        params_(params),
        avg_dl_(stats.avg_doc_len()),
        field_scorer_(reader->scorer_),
        finite_bounds_(SupportsFiniteBounds() && stats.total_docs > 0 &&
                       avg_dl_ > 0.0f && std::isfinite(avg_dl_) &&
                       params.k1 >= 0.0f && std::isfinite(params.k1) &&
                       params.b >= 0.0f && params.b <= 1.0f),
        persisted_bounds_(finite_bounds_ && persisted_bounds),
        use_lut_(finite_bounds_ && norm_lut_valid && norm_lut_flat != nullptr),
        postings_layout_(reader->postings_),
        skips_layout_(reader->skips_),
        lengths_(&reader->lengths_, reader->length_layout_),
        skips_pin_(reader->skips_),
        postings_pin_(reader->postings_),
        norm_lut_flat_(norm_lut_flat) {}

  ~OrRunner() {
    if (contributions_) {
      contributions_.reset();
      ailego::MemoryLimitPool::get_instance().release_external(
          clause_count_ * kOrWindowSize * sizeof(float));
    }
  }

  Status run(
      const std::vector<std::pair<const FtsDictionaryEntry *, float>> &terms,
      const FtsDictionaryReader *dict, FtsTopK &topk) {
    active_.reserve(terms.size());
    uint64_t total_df = 0;
    bool any_non_inline = false;
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto &[entry_ptr, boost] = terms[i];
      if (!entry_ptr || entry_ptr->owner_.get() != dict ||
          !std::isfinite(boost) || boost < 0.0f) {
        return Status::InvalidArgument("Invalid batched FTS term");
      }
      const auto &entry = *entry_ptr;
      const auto &meta = entry.metadata();
      const uint64_t blocks = (meta.document_frequency + 127) / 128;
      if ((meta.posting_tag == format::PostingTag::kInline &&
           (meta.inline_doc >= rows_ || meta.inline_tf == 0)) ||
          (meta.posting_tag == format::PostingTag::kPacked &&
           (meta.skips.offset % format::kPostingSkipBytes != 0 ||
            meta.skips.length != blocks * format::kPostingSkipBytes)) ||
          (meta.posting_tag == format::PostingTag::kVarint &&
           meta.postings.length > 1288)) {
        return Corrupt();
      }
      if (meta.document_frequency == 0 || stats_.total_docs == 0 ||
          boost == 0.0f) {
        continue;
      }
      const float idf_val = stats_.idf(meta.document_frequency);
      if (!(idf_val > 0.0f)) {
        continue;
      }
      const float weight = boost * idf_val;
      if (!(weight > 0.0f)) {
        continue;
      }
      total_df +=
          std::min<uint64_t>(meta.document_frequency, UINT64_MAX - total_df);
      active_.emplace_back(postings_layout_, skips_layout_);
      OrClause &c = active_.back();
      c.entry = entry_ptr;
      c.meta = &meta;
      c.block_count = blocks;
      c.orig_idx = static_cast<uint32_t>(active_.size() - 1);
      c.weight = weight;
      if (meta.posting_tag == format::PostingTag::kPacked ||
          meta.posting_tag == format::PostingTag::kVarint) {
        any_non_inline = true;
      }
      c.term_upper = ConservativeTermUpper(params_, stats_,
                                           meta.document_frequency, boost);
      if (persisted_bounds_) {
        const float sw = field_scorer_.idf(meta.document_frequency);
        if (sw > 0.0f && std::isfinite(sw)) {
          c.source_weight = sw;
          const float persisted =
              RescaleVerifiedBound(meta.max_score, sw, weight);
          if (std::isfinite(persisted)) {
            c.term_upper = std::min(c.term_upper, persisted);
          }
        }
      }
      if (meta.posting_tag == format::PostingTag::kInline) {
        c.block.count = 1;
        c.block.docs[0] = meta.inline_doc;
        c.block.tfs[0] = meta.inline_tf;
        c.loaded_block = 0;
        c.loaded_last_doc = meta.inline_doc;
        c.loaded_block_upper = c.term_upper;
        c.loaded_tf_width = 32;
        c.loaded_tfs_decoded = true;
        c.loaded_skip_end = {meta.inline_doc, meta.max_score, 0, 0};
        c.pos = 0;
        c.cur_doc = meta.inline_doc;
        c.needs_seek = false;
      }
    }

    clause_count_ = active_.size();
    if (clause_count_ == 0) {
      return Status::OK();
    }
    if (clause_count_ == 1) {
      if (active_[0].meta->posting_tag == format::PostingTag::kInline) {
        return run_sparse_clauses(topk);
      }
      FtsTermTopK single{topk, nullptr, active_[0].weight, params_, avg_dl_};
      const uint32_t end_row =
          static_cast<uint32_t>(std::min<uint64_t>(rows_, UINT32_MAX));
      return reader_->collect_topk(*active_[0].entry, single, 0u, end_row);
    }
    threshold_ = topk.threshold();
    thr_d_ = static_cast<double>(threshold_);
    safety_mul_ = finite_bounds_
                      ? 1.0 + static_cast<double>(clause_count_ + 2) *
                                  static_cast<double>(
                                      std::numeric_limits<float>::epsilon())
                      : std::numeric_limits<double>::infinity();
    float_safety_mul_ =
        finite_bounds_
            ? 1.0 +
                  static_cast<double>(4 * clause_count_ + 16) *
                      static_cast<double>(std::numeric_limits<float>::epsilon())
            : std::numeric_limits<double>::infinity();

    if (total_df <= 256) {
      if (any_non_inline) {
        pin_flat_sections();
      }
      return run_sparse_clauses(topk);
    }
    pin_flat_sections();
    return run_multi_clause(topk);
  }

 private:
  void pin_flat_sections() {
    flat_u8_ = lengths_.try_flat_u8();
    flat_u16_bytes_ =
        flat_u8_ == nullptr ? lengths_.try_flat_u16_bytes() : nullptr;
    if (skips_pin_.can_map_full()) {
      if (auto sv = skips_pin_.pin_full_mapped()) {
        flat_skips_ = reinterpret_cast<const uint8_t *>(sv->data());
        flat_skips_size_ = sv->size();
      }
    }
    if (postings_pin_.can_map_full()) {
      if (auto pv = postings_pin_.pin_full_mapped()) {
        flat_postings_ = reinterpret_cast<const uint8_t *>(pv->data());
        flat_postings_size_ = pv->size();
      }
    }
  }

  Status init_window_buffers() {
    if (!ws_) {
      ws_.reset(new (std::nothrow) WindowWorkspace);
      if (!ws_) {
        return Status{StatusCode::RESOURCE_EXHAUSTED,
                      "FTS OR workspace allocation failed"};
      }
    }
    const size_t init_len =
        static_cast<size_t>(std::min<uint64_t>(rows_, kOrWindowSize));
    const size_t init_words = (init_len + 63u) >> 6;
    std::memset(ws_->ess_scores.data(), 0, init_len * sizeof(float));
    std::memset(ws_->touched_bits.data(), 0, init_words * sizeof(uint64_t));
    std::memset(ws_->surv_bits.data(), 0, init_words * sizeof(uint64_t));
    std::fill_n(ws_->rel_to_surv.data(), init_len, kNoSurv);
    return Status::OK();
  }

  ZVEC_FTS_ALWAYS_INLINE float score_one_fast(float weight, uint32_t tf,
                                              uint32_t dl) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float sc =
        (use_lut_ && dl < kOrNormLutSize && tf - 1u < kOrNormLutMaxTf)
            ? weight * norm_lut_flat_[(tf - 1u) * kOrNormLutSize + dl]
            : BM25Scorer::score_payload(weight, tf, dl, params_, avg_dl_);
#if !defined(__clang__) && defined(__GNUC__)
#if defined(__x86_64__) || defined(__i386__)
    asm("" : "+x"(sc));
#elif defined(__aarch64__)
    asm("" : "+w"(sc));
#endif
#endif
    return sc;
  }

  ZVEC_FTS_ALWAYS_INLINE float compute_cutoff_lo(size_t rev) const {
    if (!finite_bounds_ || !(thr_d_ > 0.0)) {
      return -1.0f;
    }
    const double rem = rev > 0 ? win_prefix_[rev - 1] : 0.0;
    const double raw = thr_d_ / float_safety_mul_ - rem;
    return raw > 0.0 ? PrevPosFloat(static_cast<float>(raw)) : -1.0f;
  }

  ZVEC_FTS_COLD Status read_overflow_dl_cold(uint32_t doc, uint32_t tf,
                                             uint32_t *out_dl) {
    return lengths_.at_present(doc, tf, out_dl);
  }

  // --------------------------------------------------------------------------
  // Hot scoring, extraction, intersection, and compaction kernels.
  // --------------------------------------------------------------------------

  bool enable_replay() {
    if (!attempted_replay_) {
      attempted_replay_ = true;
      using Allocation = ailego::MemoryLimitPool::PendingAllocation;
      Allocation charge(ailego::MemoryLimitPool::get_instance(),
                        Allocation::Kind::kExternal);
      const size_t count = clause_count_ * kOrWindowSize;
      if (charge.reserve(count * sizeof(float))) {
        contributions_.reset(new (std::nothrow) float[count]);
        if (contributions_) {
          charge.commit();
        }
      }
    }
    return contributions_ != nullptr;
  }

  ZVEC_FTS_ALWAYS_INLINE void remember(uint32_t rel, const OrClause &clause,
                                       float score) {
    if (replay_) {
      ws_->matches[rel] |= uint32_t{1} << clause.orig_idx;
      contributions_[clause.orig_idx * kOrWindowSize + rel] = score;
    }
  }

  float ordered_score(const Survivor &hit) const {
    if (!replay_) {
      return hit.acc;
    }
    uint32_t mask = ws_->matches[hit.rel];
    float score = 0.0f;
    while (mask) {
      const auto index = static_cast<uint32_t>(ailego_ctz64(mask));
      score += contributions_[index * kOrWindowSize + hit.rel];
      mask &= mask - 1;
    }
    return score;
  }

  template <bool IsU8, bool UnitTf, bool RelativeDl>
  ZVEC_FTS_NOINLINE Status scatter_flat(const uint32_t *ZVEC_FTS_RESTRICT docs,
                                        const uint32_t *ZVEC_FTS_RESTRICT tfs,
                                        uint32_t cnt, uint32_t base,
                                        const OrClause &clause) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
    float *ZVEC_FTS_RESTRICT ess_scores = ws_->ess_scores.data();
    uint64_t *ZVEC_FTS_RESTRICT touched = ws_->touched_bits.data();
    const uint8_t *ZVEC_FTS_RESTRICT u8_base =
        RelativeDl ? ws_->win_dl_bytes.data() : flat_u8_;
    const char *ZVEC_FTS_RESTRICT u16_base =
        RelativeDl ? reinterpret_cast<const char *>(ws_->win_dl_bytes.data())
                   : flat_u16_bytes_;
    constexpr uint32_t kOverflow = IsU8 ? UINT8_MAX : UINT16_MAX;

    for (uint32_t k = 0; k < cnt; ++k) {
      const uint32_t doc = docs[k];
      const uint32_t rel = doc - base;
      const uint32_t tf = UnitTf ? 1u : tfs[k];
      const uint32_t dl_idx = RelativeDl ? rel : doc;
      const uint32_t code = IsU8 ? static_cast<uint32_t>(u8_base[dl_idx])
                                 : ReadU16LE(u16_base, dl_idx);
      if (code == 0) {
        return Corrupt();
      }
      uint32_t dl = 0;
      if (code == kOverflow) {
        auto st = read_overflow_dl_cold(doc, tf, &dl);
        if (!st.ok()) {
          return st;
        }
      } else {
        dl = code - 1u;
        if (tf > dl) {
          return Corrupt();
        }
      }
      const float norm =
          UnitTf ? (dl < kOrNormLutSize
                        ? lut[dl]
                        : BM25Scorer::score_tf_norm(1u, dl, params_, avg_dl_))
                 : ((dl < kOrNormLutSize && tf - 1u < kOrNormLutMaxTf)
                        ? lut[(tf - 1u) * kOrNormLutSize + dl]
                        : BM25Scorer::score_tf_norm(tf, dl, params_, avg_dl_));
      float sc = clause.weight * norm;
#if !defined(__clang__) && defined(__GNUC__)
#if defined(__x86_64__) || defined(__i386__)
      asm("" : "+x"(sc));
#elif defined(__aarch64__)
      asm("" : "+w"(sc));
#endif
#endif
      remember(rel, clause, sc);
      ess_scores[rel] += sc;
      touched[rel >> 6] |= uint64_t{1} << (rel & 63);
    }
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE Status score_slice_arrays(
      float weight, const uint32_t *ZVEC_FTS_RESTRICT docs,
      const uint32_t *ZVEC_FTS_RESTRICT tfs, bool unit_tf, uint32_t cnt,
      uint32_t *ZVEC_FTS_RESTRICT out_dl, float *ZVEC_FTS_RESTRICT out_scores) {
    if (use_lut_ && (flat_u8_ != nullptr || flat_u16_bytes_ != nullptr)) {
      const bool is_u8 = flat_u8_ != nullptr;
      const uint32_t overflow_code = is_u8 ? UINT8_MAX : UINT16_MAX;
      const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t doc = docs[k];
        const uint32_t tf = unit_tf ? 1u : tfs[k];
        const uint32_t code = is_u8 ? static_cast<uint32_t>(flat_u8_[doc])
                                    : ReadU16LE(flat_u16_bytes_, doc);
        if (code == 0) {
          return Corrupt();
        }
        uint32_t dl = 0;
        if (code == overflow_code) {
          auto st = read_overflow_dl_cold(doc, tf, &dl);
          if (!st.ok()) {
            return st;
          }
        } else {
          dl = code - 1u;
          if (tf > dl) {
            return Corrupt();
          }
        }
        const float norm =
            (dl < kOrNormLutSize && tf - 1u < kOrNormLutMaxTf)
                ? lut[(tf - 1u) * kOrNormLutSize + dl]
                : BM25Scorer::score_tf_norm(tf, dl, params_, avg_dl_);
        out_dl[k] = dl;
        out_scores[k] = weight * norm;
      }
      return Status::OK();
    }
    auto status = unit_tf ? lengths_.at_batch_unit_tf(docs, cnt, out_dl)
                          : lengths_.at_batch(docs, tfs, cnt, out_dl);
    if (!status.ok()) {
      return status;
    }
    if (use_lut_) {
      const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
      if (unit_tf) {
        for (uint32_t k = 0; k < cnt; ++k) {
          const uint32_t dl = out_dl[k];
          const float norm =
              dl < kOrNormLutSize
                  ? lut[dl]
                  : BM25Scorer::score_tf_norm(1u, dl, params_, avg_dl_);
          out_scores[k] = weight * norm;
        }
      } else {
        for (uint32_t k = 0; k < cnt; ++k) {
          const uint32_t dl = out_dl[k];
          const uint32_t tf = tfs[k];
          const float norm =
              (dl < kOrNormLutSize && tf - 1u < kOrNormLutMaxTf)
                  ? lut[(tf - 1u) * kOrNormLutSize + dl]
                  : BM25Scorer::score_tf_norm(tf, dl, params_, avg_dl_);
          out_scores[k] = weight * norm;
        }
      }
      return Status::OK();
    }
    const uint32_t *tf_ptr = unit_tf ? kUnitTfs.data() : tfs;
    BM25Scorer::score_payload_batch(weight, tf_ptr, out_dl, cnt, params_,
                                    avg_dl_, out_scores);
    return Status::OK();
  }

  ZVEC_FTS_ALWAYS_INLINE Status fetch_survivor_dl16(uint32_t base, uint32_t r,
                                                    uint16_t *out_dl16) {
    if (flat_u8_ != nullptr) {
      const uint8_t code = flat_u8_[base + r];
      *out_dl16 = code != UINT8_MAX ? static_cast<uint16_t>(code - 1u) : 0u;
      return Status::OK();
    }
    if (flat_u16_bytes_ != nullptr) {
      const uint32_t code =
          ReadU16LE(flat_u16_bytes_, static_cast<size_t>(base + r));
      *out_dl16 = code != UINT16_MAX ? static_cast<uint16_t>(code - 1u) : 0u;
      return Status::OK();
    }
    if (win_dl_loaded_) {
      if (lengths_.width() == 1) {
        const uint8_t code = ws_->win_dl_bytes[r];
        *out_dl16 = code != UINT8_MAX ? static_cast<uint16_t>(code - 1u) : 0u;
      } else {
        const uint32_t code = ReadU16LE(
            reinterpret_cast<const char *>(ws_->win_dl_bytes.data()), r);
        *out_dl16 = code != UINT16_MAX ? static_cast<uint16_t>(code - 1u) : 0u;
      }
      return Status::OK();
    }
    *out_dl16 = ws_->win_dl[r];
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE Status extract_survivors(uint32_t base, uint32_t win_len,
                                             uint32_t words, bool sparse,
                                             float cutoff_lo,
                                             const IndexFilter *filter,
                                             uint32_t *out_surv_count) {
    float *ZVEC_FTS_RESTRICT ess_scores = ws_->ess_scores.data();
    uint64_t *ZVEC_FTS_RESTRICT touched = ws_->touched_bits.data();
    uint64_t *ZVEC_FTS_RESTRICT surv_bits = ws_->surv_bits.data();
    uint16_t *ZVEC_FTS_RESTRICT rel_to_surv = ws_->rel_to_surv.data();
    Survivor *ZVEC_FTS_RESTRICT surv = ws_->survivors.data();

    uint32_t surv_count = 0;
    if (sparse) {
      for (uint32_t w = 0; w < words; ++w) {
        uint64_t bits = touched[w];
        if (bits == 0) {
          surv_bits[w] = 0;
          continue;
        }
        touched[w] = 0;
        const uint32_t wbase = w << 6;
        uint64_t sbits = 0;
        while (bits != 0) {
          const uint32_t bit_idx = static_cast<uint32_t>(ailego_ctz64(bits));
          const uint32_t r = wbase + bit_idx;
          bits &= bits - 1;
          const float es = ess_scores[r];
          ess_scores[r] = 0.0f;
          if (!(es > cutoff_lo)) {
            continue;
          }
          if (filter != nullptr && filter->is_filtered(base + r)) {
            continue;
          }
          uint16_t dl16 = 0;
          auto st = fetch_survivor_dl16(base, r, &dl16);
          if (!st.ok()) {
            return st;
          }
          const uint16_t s = static_cast<uint16_t>(surv_count++);
          surv[s] = {es, static_cast<uint16_t>(r), dl16};
          rel_to_surv[r] = s;
          sbits |= uint64_t{1} << bit_idx;
        }
        surv_bits[w] = sbits;
      }
    } else {
      std::memset(surv_bits, 0, words * sizeof(uint64_t));
      for (uint32_t r = 0; r < win_len; ++r) {
        const float es = ess_scores[r];
        if (es == 0.0f) {
          continue;
        }
        ess_scores[r] = 0.0f;
        if (!(es > cutoff_lo)) {
          continue;
        }
        if (filter != nullptr && filter->is_filtered(base + r)) {
          continue;
        }
        uint16_t dl16 = 0;
        auto st = fetch_survivor_dl16(base, r, &dl16);
        if (!st.ok()) {
          return st;
        }
        const uint16_t s = static_cast<uint16_t>(surv_count++);
        surv[s] = {es, static_cast<uint16_t>(r), dl16};
        rel_to_surv[r] = s;
        surv_bits[r >> 6] |= uint64_t{1} << (r & 63);
      }
      std::memset(touched, 0, words * sizeof(uint64_t));
    }
    *out_surv_count = surv_count;
    return Status::OK();
  }

  // Portable 4-way unrolled intersection directly against ws_->rel_to_surv.
  ZVEC_FTS_NOINLINE uint32_t
  intersect_rel_to_surv(const uint32_t *ZVEC_FTS_RESTRICT docs, uint32_t start,
                        uint32_t stop, uint32_t base) {
    const uint16_t *ZVEC_FTS_RESTRICT r2s = ws_->rel_to_surv.data();
    uint32_t *ZVEC_FTS_RESTRICT hit_pos = ws_->hit_pos.data();
    uint16_t *ZVEC_FTS_RESTRICT hit_surv = ws_->hit_surv.data();
    uint32_t nhits = 0;
    const uint32_t *p = docs + start;
    const uint32_t *p_end = docs + stop;
    for (; p + 4 <= p_end; p += 4) {
      const uint16_t s0 = r2s[p[0] - base];
      const uint16_t s1 = r2s[p[1] - base];
      const uint16_t s2 = r2s[p[2] - base];
      const uint16_t s3 = r2s[p[3] - base];
      if ((s0 & s1 & s2 & s3) != kNoSurv) {
        const uint32_t pos = static_cast<uint32_t>(p - docs);
        if (s0 != kNoSurv) {
          hit_pos[nhits] = pos;
          hit_surv[nhits] = s0;
          ++nhits;
        }
        if (s1 != kNoSurv) {
          hit_pos[nhits] = pos + 1;
          hit_surv[nhits] = s1;
          ++nhits;
        }
        if (s2 != kNoSurv) {
          hit_pos[nhits] = pos + 2;
          hit_surv[nhits] = s2;
          ++nhits;
        }
        if (s3 != kNoSurv) {
          hit_pos[nhits] = pos + 3;
          hit_surv[nhits] = s3;
          ++nhits;
        }
      }
    }
    for (; p < p_end; ++p) {
      const uint16_t s = r2s[*p - base];
      if (s != kNoSurv) {
        hit_pos[nhits] = static_cast<uint32_t>(p - docs);
        hit_surv[nhits] = s;
        ++nhits;
      }
    }
    return nhits;
  }

  ZVEC_FTS_NOINLINE uint32_t compact_survivors(uint32_t alive, float blind) {
    Survivor *ZVEC_FTS_RESTRICT surv = ws_->survivors.data();
    uint64_t *ZVEC_FTS_RESTRICT surv_bits = ws_->surv_bits.data();
    uint16_t *ZVEC_FTS_RESTRICT rel_to_surv = ws_->rel_to_surv.data();

    uint32_t new_alive = 0;
    for (uint32_t i = 0; i < alive; ++i) {
      const Survivor h = surv[i];
      if (h.acc <= blind) {
        surv_bits[h.rel >> 6] &= ~(uint64_t{1} << (h.rel & 63));
        rel_to_surv[h.rel] = kNoSurv;
        continue;
      }
      if (new_alive != i) {
        surv[new_alive] = h;
        rel_to_surv[h.rel] = static_cast<uint16_t>(new_alive);
      }
      ++new_alive;
    }
    return new_alive;
  }

  ZVEC_FTS_NOINLINE Status score_ne_hits(uint32_t nhits, uint32_t base,
                                         const OrClause &c) {
    const uint32_t *ZVEC_FTS_RESTRICT hit_pos = ws_->hit_pos.data();
    const uint16_t *ZVEC_FTS_RESTRICT hit_surv = ws_->hit_surv.data();
    const uint32_t *ZVEC_FTS_RESTRICT tfs = c.block.tfs.data();
    Survivor *ZVEC_FTS_RESTRICT surv = ws_->survivors.data();
    const bool unit_tf = c.loaded_tf_width == 0;
    const float cw = c.weight;

    for (uint32_t h = 0; h < nhits; ++h) {
      const uint16_t s = hit_surv[h];
      const uint32_t tf = unit_tf ? 1u : tfs[hit_pos[h]];
      uint32_t dl = surv[s].dl16;
      if (dl == 0) {
        auto st = read_overflow_dl_cold(base + surv[s].rel, tf, &dl);
        if (!st.ok()) {
          return st;
        }
      } else if (tf > dl) {
        return Corrupt();
      }
      const float sc = score_one_fast(cw, tf, dl);
      remember(surv[s].rel, c, sc);
      surv[s].acc += sc;
    }
    return Status::OK();
  }

  // --------------------------------------------------------------------------
  // Posting/skip access, bounds, and seeking.
  // --------------------------------------------------------------------------

  ZVEC_FTS_ALWAYS_INLINE float block_upper(const OrClause &c,
                                           float persisted_max) const {
    if (persisted_bounds_ && c.source_weight > 0.0f) {
      const float bound =
          RescaleVerifiedBound(persisted_max, c.source_weight, c.weight);
      if (std::isfinite(bound)) {
        return std::min(c.term_upper, bound);
      }
    }
    return c.term_upper;
  }

  ZVEC_FTS_ALWAYS_INLINE Status read_skip_at(OrClause &c, uint64_t ordinal,
                                             format::PostingSkipEnd *out) {
    const auto &meta = *c.meta;
    if (c.loaded_block == ordinal) {
      *out = c.loaded_skip_end;
      return Status::OK();
    }
    if (c.probe_valid && c.probe_ordinal == ordinal) {
      *out = c.probe_skip;
      return Status::OK();
    }
    if (flat_skips_ != nullptr &&
        meta.posting_tag == format::PostingTag::kPacked &&
        ordinal < c.block_count) {
      const uint64_t off =
          meta.skips.offset + ordinal * format::kPostingSkipBytes;
      if (format::ValidRange(off, format::kPostingSkipBytes,
                             flat_skips_size_)) {
        format::PostingSkipEnd decoded{};
        if (!DecodeSkipInline(std::string_view(reinterpret_cast<const char *>(
                                                   flat_skips_ + off),
                                               format::kPostingSkipBytes),
                              &decoded)) {
          return Corrupt();
        }
        if (decoded.last_doc < rows_ &&
            decoded.postings_end <= meta.postings.length &&
            decoded.positions_end <= meta.positions.length &&
            (ordinal + 1 != c.block_count ||
             (decoded.postings_end == meta.postings.length &&
              decoded.positions_end == meta.positions.length))) {
          *out = decoded;
          return Status::OK();
        }
        return Corrupt();
      }
    }
    return read_skip_slow(c, ordinal, out);
  }

  ZVEC_FTS_NOINLINE Status read_skip_slow(OrClause &c, uint64_t ordinal,
                                          format::PostingSkipEnd *out) {
    const auto &meta = *c.meta;
    if (meta.posting_tag != format::PostingTag::kPacked ||
        ordinal >= c.block_count) {
      return Corrupt();
    }
    const uint64_t off =
        meta.skips.offset + ordinal * format::kPostingSkipBytes;
    auto bytes = c.skips.read(off, format::kPostingSkipBytes);
    if (!bytes) {
      return bytes.error();
    }
    format::PostingSkipEnd decoded{};
    if (!DecodeSkipInline(*bytes, &decoded)) {
      return Corrupt();
    }
    if (decoded.last_doc >= rows_ ||
        decoded.postings_end > meta.postings.length ||
        decoded.positions_end > meta.positions.length ||
        (ordinal + 1 == c.block_count &&
         (decoded.postings_end != meta.postings.length ||
          decoded.positions_end != meta.positions.length))) {
      return Corrupt();
    }
    *out = decoded;
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE Status ensure_tfs(OrClause &c) {
    if (c.loaded_tfs_decoded || c.loaded_tf_width == 0) {
      return Status::OK();
    }
    std::string_view tf_view;
    if (flat_postings_ != nullptr &&
        format::ValidRange(c.loaded_tf_sec_off, c.loaded_tf_len,
                           flat_postings_size_)) {
      tf_view = std::string_view(
          reinterpret_cast<const char *>(flat_postings_ + c.loaded_tf_sec_off),
          c.loaded_tf_len);
    } else {
      auto bytes = c.postings.read(c.loaded_tf_sec_off, c.loaded_tf_len);
      if (!bytes) {
        return bytes.error();
      }
      tf_view = *bytes;
    }
    auto status = format::DecodePostingTfsInto(
        tf_view, c.block.count, c.loaded_tf_width, c.block.tfs.data());
    if (!status.ok()) {
      return status;
    }
    c.loaded_tfs_decoded = true;
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE Status load_block(OrClause &c, uint64_t ordinal,
                                      bool need_tfs) {
    if (c.loaded_block == ordinal) {
      return need_tfs ? ensure_tfs(c) : Status::OK();
    }
    const auto &meta = *c.meta;
    if (meta.posting_tag == format::PostingTag::kInline) {
      if (ordinal != 0 || meta.inline_doc >= rows_ || meta.inline_tf == 0) {
        return Corrupt();
      }
      c.block.count = 1;
      c.block.docs[0] = meta.inline_doc;
      c.block.tfs[0] = meta.inline_tf;
      c.loaded_block = 0;
      c.loaded_last_doc = meta.inline_doc;
      c.loaded_block_upper = c.term_upper;
      c.loaded_tf_width = 32;
      c.loaded_tfs_decoded = true;
      c.loaded_skip_end = {meta.inline_doc, meta.max_score, 0, 0};
      c.pos = 0;
      return Status::OK();
    }
    if (meta.posting_tag == format::PostingTag::kVarint) {
      if (ordinal != 0) {
        return Corrupt();
      }
      std::string_view post_view;
      if (flat_postings_ != nullptr &&
          format::ValidRange(meta.postings.offset, meta.postings.length,
                             flat_postings_size_)) {
        post_view = std::string_view(reinterpret_cast<const char *>(
                                         flat_postings_ + meta.postings.offset),
                                     static_cast<size_t>(meta.postings.length));
      } else {
        auto bytes = c.postings.read(meta.postings.offset,
                                     static_cast<size_t>(meta.postings.length));
        if (!bytes) {
          return bytes.error();
        }
        post_view = *bytes;
      }
      uint8_t tf_width = 32;
      auto status = format::DecodePostingsInto(
          post_view, format::PostingEncoding::kVarint, &c.block, &tf_width);
      if (!status.ok()) {
        return status;
      }
      if (c.block.count != meta.document_frequency ||
          c.block.docs[c.block.count - 1] >= rows_) {
        return Corrupt();
      }
      c.loaded_block = 0;
      c.loaded_last_doc = c.block.docs[c.block.count - 1];
      c.loaded_block_upper = c.term_upper;
      c.loaded_tf_width = tf_width;
      c.loaded_tfs_decoded = true;
      c.loaded_skip_end = {c.loaded_last_doc, meta.max_score,
                           meta.postings.length, meta.positions.length};
      c.pos = 0;
      return Status::OK();
    }

    format::PostingSkipEnd found{};
    auto status = read_skip_at(c, ordinal, &found);
    if (!status.ok()) {
      return status;
    }
    format::PostingSkipEnd start{};
    uint32_t previous_last = 0;
    if (ordinal != 0) {
      status = read_skip_at(c, ordinal - 1, &start);
      if (!status.ok()) {
        return status;
      }
      if (start.last_doc >= found.last_doc) {
        return Corrupt();
      }
      previous_last = start.last_doc;
    }
    if (start.postings_end >= found.postings_end ||
        found.postings_end - start.postings_end >
            format::kMaxPackedPostingBytes ||
        start.positions_end >= found.positions_end) {
      return Corrupt();
    }
    const uint64_t post_off = meta.postings.offset + start.postings_end;
    const size_t post_len =
        static_cast<size_t>(found.postings_end - start.postings_end);
    std::string_view post_view;
    if (flat_postings_ != nullptr &&
        format::ValidRange(post_off, post_len, flat_postings_size_)) {
      post_view = std::string_view(
          reinterpret_cast<const char *>(flat_postings_ + post_off), post_len);
    } else {
      auto bytes = c.postings.read(post_off, post_len);
      if (!bytes) {
        return bytes.error();
      }
      post_view = *bytes;
    }
    uint8_t tf_width = 32;
    size_t tf_rel_off = 0, tf_len = 0;
    bool tfs_decoded = false;
    status = format::DecodePostingDocsInto(
        post_view, format::PostingEncoding::kPacked, &c.block, &tf_width,
        &tf_rel_off, &tf_len, &tfs_decoded);
    if (!status.ok()) {
      return status;
    }
    const uint32_t expected_count = static_cast<uint32_t>(
        std::min<uint64_t>(128, meta.document_frequency - 128 * ordinal));
    if (c.block.count != expected_count ||
        c.block.docs[c.block.count - 1] >= rows_ ||
        (ordinal != 0 && c.block.docs[0] <= previous_last) ||
        c.block.docs[c.block.count - 1] != found.last_doc) {
      return Corrupt();
    }
    if (need_tfs && !tfs_decoded && tf_width > 0) {
      status = format::DecodePostingTfsInto(
          post_view.substr(tf_rel_off, tf_len), c.block.count, tf_width,
          c.block.tfs.data());
      if (!status.ok()) {
        return status;
      }
      tfs_decoded = true;
    }
    c.loaded_block = ordinal;
    c.loaded_last_doc = found.last_doc;
    c.loaded_skip_end = found;
    c.loaded_tf_width = tf_width;
    c.loaded_tf_sec_off = post_off + tf_rel_off;
    c.loaded_tf_len = tf_len;
    c.loaded_tfs_decoded = tfs_decoded;
    c.pos = 0;
    c.probe_valid = true;
    c.probe_eof = false;
    c.probe_ordinal = ordinal;
    c.probe_min_doc = ordinal == 0 ? 0 : previous_last + 1;
    c.probe_last_doc = found.last_doc;
    c.probe_skip = found;
    c.loaded_block_upper = block_upper(c, found.max_score);
    return Status::OK();
  }

  // Peek the first doc of an unloaded packed block (4 bytes) using mmap or an
  // already-pinned BufferPool page so Batch NE can skip disjoint blocks.
  bool try_peek_first_doc(OrClause &c, uint64_t ord, uint32_t last_doc,
                          uint32_t *out_first) {
    if (c.meta->posting_tag != format::PostingTag::kPacked ||
        ord == c.loaded_block) {
      return false;
    }
    uint64_t start_off = 0;
    if (ord != 0) {
      format::PostingSkipEnd prev{};
      if (!read_skip_at(c, ord - 1, &prev).ok() || prev.last_doc >= last_doc) {
        return false;
      }
      start_off = prev.postings_end;
    }
    const uint64_t post_off = c.meta->postings.offset + start_off;
    uint32_t first = 0;
    if (flat_postings_ != nullptr) {
      if (!format::ValidRange(post_off, 4, flat_postings_size_)) {
        return false;
      }
      first = ReadU32LE(flat_postings_ + post_off);
    } else {
      auto cached = c.postings.try_cached_view(post_off, 4);
      if (!cached) {
        return false;
      }
      first = ReadU32LE(reinterpret_cast<const uint8_t *>(cached->data()));
    }
    if (first > last_doc) {
      return false;
    }
    *out_first = first;
    return true;
  }

  Status seek_skip_ge(OrClause &c, uint32_t target, uint64_t *out_ord,
                      uint32_t *out_last, float *out_pmax) {
    const auto &meta = *c.meta;
    if (meta.posting_tag == format::PostingTag::kInline) {
      if (target > meta.inline_doc) {
        *out_ord = c.block_count;
        *out_last = UINT32_MAX;
        *out_pmax = 0.0f;
      } else {
        *out_ord = 0;
        *out_last = meta.inline_doc;
        *out_pmax = meta.max_score;
      }
      return Status::OK();
    }
    if (meta.posting_tag == format::PostingTag::kVarint) {
      if (c.loaded_block == UINT64_MAX) {
        auto status = load_block(c, 0, false);
        if (!status.ok()) {
          return status;
        }
      }
      if (target > c.loaded_last_doc) {
        *out_ord = c.block_count;
        *out_last = UINT32_MAX;
        *out_pmax = 0.0f;
      } else {
        *out_ord = 0;
        *out_last = c.loaded_last_doc;
        *out_pmax = meta.max_score;
      }
      return Status::OK();
    }
    if (c.probe_valid && target >= c.probe_min_doc &&
        target <= c.probe_last_doc) {
      *out_ord = c.probe_ordinal;
      *out_last = c.probe_last_doc;
      *out_pmax = c.probe_skip.max_score;
      return Status::OK();
    }
    if (c.probe_eof && target >= c.probe_min_doc) {
      *out_ord = c.block_count;
      *out_last = UINT32_MAX;
      *out_pmax = 0.0f;
      return Status::OK();
    }
    uint64_t lo = 0;
    uint64_t hi = c.block_count;
    uint32_t min_doc = 0;
    if (c.probe_valid && target > c.probe_last_doc) {
      lo = c.probe_ordinal + 1;
      min_doc = c.probe_last_doc + 1;
    }
    if (c.loaded_block != UINT64_MAX && target > c.loaded_last_doc &&
        c.loaded_block + 1 > lo) {
      lo = c.loaded_block + 1;
      min_doc = c.loaded_last_doc + 1;
    }
    format::PostingSkipEnd hi_skip{};
    uint64_t step = 1;
    while (lo < hi) {
      const uint64_t probe = lo + std::min(step, hi - lo) - 1;
      format::PostingSkipEnd found{};
      auto status = read_skip_at(c, probe, &found);
      if (!status.ok()) {
        return status;
      }
      if (found.last_doc >= target) {
        hi = probe;
        hi_skip = found;
        break;
      }
      lo = probe + 1;
      min_doc = found.last_doc + 1;
      step = std::min(step, (c.block_count + 1) / 2) * 2;
    }
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      format::PostingSkipEnd found{};
      auto status = read_skip_at(c, mid, &found);
      if (!status.ok()) {
        return status;
      }
      if (found.last_doc < target) {
        lo = mid + 1;
        min_doc = found.last_doc + 1;
      } else {
        hi = mid;
        hi_skip = found;
      }
    }
    if (lo == c.block_count) {
      c.probe_valid = false;
      c.probe_eof = true;
      c.probe_min_doc = min_doc;
      *out_ord = c.block_count;
      *out_last = UINT32_MAX;
      *out_pmax = 0.0f;
      return Status::OK();
    }
    c.probe_valid = true;
    c.probe_eof = false;
    c.probe_ordinal = lo;
    c.probe_min_doc = min_doc;
    c.probe_last_doc = hi_skip.last_doc;
    c.probe_skip = hi_skip;
    *out_ord = lo;
    *out_last = hi_skip.last_doc;
    *out_pmax = hi_skip.max_score;
    return Status::OK();
  }

  Result<float> window_upper(OrClause &c, uint64_t ord0, uint32_t last0,
                             float pmax0, uint32_t end) {
    if (!persisted_bounds_ || c.source_weight <= 0.0f ||
        c.meta->posting_tag != format::PostingTag::kPacked) {
      return c.term_upper;
    }
    float max_b = block_upper(c, pmax0);
    if (!std::isfinite(max_b)) {
      return c.term_upper;
    }
    uint64_t ord = ord0;
    uint32_t last = last0;
    while (last + 1 < end && ord + 1 < c.block_count) {
      ++ord;
      format::PostingSkipEnd rec{};
      auto status = read_skip_at(c, ord, &rec);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
      const float b = block_upper(c, rec.max_score);
      if (!std::isfinite(b)) {
        return c.term_upper;
      }
      if (b > max_b) {
        max_b = b;
      }
      last = rec.last_doc;
    }
    return std::min(c.term_upper, max_b);
  }

  Status ensure_positioned(OrClause &c, uint32_t target) {
    if (c.eof) {
      return Status::OK();
    }
    if (!c.needs_seek && c.loaded_block != UINT64_MAX &&
        c.loaded_block < c.block_count) {
      if (c.cur_doc >= target) {
        return Status::OK();
      }
      if (c.loaded_last_doc >= target) {
        const uint32_t *docs = c.block.docs.data();
        c.pos = FindFirstGeInline(docs, c.block.count, target, c.pos);
        c.cur_doc = docs[c.pos];
        return Status::OK();
      }
    }
    uint64_t ord = 0;
    uint32_t last = 0;
    float pmax = 0.0f;
    auto status = seek_skip_ge(c, target, &ord, &last, &pmax);
    if (!status.ok()) {
      return status;
    }
    if (ord == c.block_count) {
      c.eof = true;
      c.cur_doc = UINT32_MAX;
      c.needs_seek = false;
      return Status::OK();
    }
    status = load_block(c, ord, false);
    if (!status.ok()) {
      return status;
    }
    const uint32_t *docs = c.block.docs.data();
    c.pos = docs[0] >= target
                ? 0u
                : FindFirstGeInline(docs, c.block.count, target, 0);
    c.cur_doc = docs[c.pos];
    c.needs_seek = false;
    return Status::OK();
  }

  Status advance_clause_block(OrClause &c, uint32_t end, bool stop_early) {
    if (c.loaded_last_doc >= end) {
      const uint32_t *docs = c.block.docs.data();
      c.pos = FindFirstGeInline(docs, c.block.count, end, c.pos);
      c.cur_doc = docs[c.pos];
      return Status::OK();
    }
    if (c.loaded_block + 1 < c.block_count) {
      if (stop_early || c.loaded_last_doc + 1 >= end) {
        c.needs_seek = true;
        return Status::OK();
      }
      auto status = load_block(c, c.loaded_block + 1, false);
      if (!status.ok()) {
        return status;
      }
      c.cur_doc = c.block.docs[0];
      return Status::OK();
    }
    c.eof = true;
    c.cur_doc = UINT32_MAX;
    return Status::OK();
  }

  // Fast direct merge for sparse / low-DF queries (<= 256 total postings).
  Status run_sparse_clauses(FtsTopK &topk) {
    for (size_t i = 0; i < clause_count_; ++i) {
      OrClause &c = active_[i];
      if (c.loaded_block == UINT64_MAX) {
        auto status = load_block(c, 0, /*need_tfs=*/true);
        if (!status.ok()) {
          return status;
        }
        c.pos = 0;
        c.cur_doc = c.block.docs[0];
        c.needs_seek = false;
      }
    }
    while (true) {
      uint32_t min_doc = UINT32_MAX;
      for (size_t i = 0; i < clause_count_; ++i) {
        if (!active_[i].eof && active_[i].cur_doc < min_doc) {
          min_doc = active_[i].cur_doc;
        }
      }
      if (min_doc == UINT32_MAX) {
        break;
      }
      uint32_t max_tf = 1;
      for (size_t i = 0; i < clause_count_; ++i) {
        const OrClause &c = active_[i];
        if (!c.eof && c.cur_doc == min_doc) {
          const uint32_t tf = c.loaded_tf_width == 0 ? 1u : c.block.tfs[c.pos];
          if (tf > max_tf) {
            max_tf = tf;
          }
        }
      }
      uint32_t dl = 0;
      auto st = lengths_.at_present(min_doc, max_tf, &dl);
      if (!st.ok()) {
        return st;
      }
      float sum = 0.0f;
      for (size_t i = 0; i < clause_count_; ++i) {
        OrClause &c = active_[i];
        if (!c.eof && c.cur_doc == min_doc) {
          const uint32_t tf = c.loaded_tf_width == 0 ? 1u : c.block.tfs[c.pos];
          sum += score_one_fast(c.weight, tf, dl);
          ++c.pos;
          if (c.pos < c.block.count) {
            c.cur_doc = c.block.docs[c.pos];
          } else if (c.loaded_block + 1 < c.block_count) {
            auto status = load_block(c, c.loaded_block + 1, /*need_tfs=*/true);
            if (!status.ok()) {
              return status;
            }
            c.cur_doc = c.block.docs[0];
          } else {
            c.eof = true;
            c.cur_doc = UINT32_MAX;
          }
        }
      }
      topk.add(min_doc, sum);
    }
    return Status::OK();
  }

  ZVEC_FTS_ALWAYS_INLINE bool has_surv_in_range(uint32_t lo_rel,
                                                uint32_t hi_rel) const {
    const uint32_t w0 = lo_rel >> 6;
    const uint32_t w1 = hi_rel >> 6;
    const uint64_t mask0 = ~uint64_t{0} << (lo_rel & 63);
    const uint64_t mask1 = ~uint64_t{0} >> (63 - (hi_rel & 63));
    if (w0 == w1) {
      return (ws_->surv_bits[w0] & mask0 & mask1) != 0;
    }
    if ((ws_->surv_bits[w0] & mask0) != 0) {
      return true;
    }
    for (uint32_t w = w0 + 1; w < w1; ++w) {
      if (ws_->surv_bits[w] != 0) {
        return true;
      }
    }
    return (ws_->surv_bits[w1] & mask1) != 0;
  }

  Status probe_ne_into_survivor(uint16_t s, uint32_t doc, size_t start_rev,
                                bool *rejected) {
    *rejected = false;
    uint32_t dl = ws_->survivors[s].dl16;
    if (dl == 0) {
      auto st = lengths_.at_present(doc, 1u, &dl);
      if (!st.ok()) {
        return st;
      }
    }
    double acc_double = static_cast<double>(ws_->survivors[s].acc);
    for (size_t rev = start_rev; rev-- > 0;) {
      OrClause &c = active_[win_clauses_[rev].idx];
      const double rem_lower = rev > 0 ? win_prefix_[rev - 1] : 0.0;
      bool block_ready = false;
      if (c.loaded_block != UINT64_MAX && c.loaded_block < c.block_count &&
          c.probe_valid && doc >= c.probe_min_doc && doc <= c.loaded_last_doc) {
        if (finite_bounds_ &&
            (acc_double + static_cast<double>(c.loaded_block_upper) +
             rem_lower) *
                    safety_mul_ <=
                thr_d_) {
          *rejected = true;
          return Status::OK();
        }
        block_ready = true;
      }
      if (!block_ready) {
        uint64_t c_ord = 0;
        uint32_t c_last = 0;
        float c_pmax = 0.0f;
        auto status = seek_skip_ge(c, doc, &c_ord, &c_last, &c_pmax);
        if (!status.ok()) {
          return status;
        }
        if (c_ord == c.block_count) {
          c.eof = true;
          c.cur_doc = UINT32_MAX;
          c.needs_seek = false;
          if (finite_bounds_ && thr_d_ > 0.0 &&
              (acc_double + rem_lower) * safety_mul_ <= thr_d_) {
            *rejected = true;
            return Status::OK();
          }
          continue;
        }
        if (finite_bounds_) {
          const float cb = block_upper(c, c_pmax);
          if ((acc_double + static_cast<double>(cb) + rem_lower) *
                  safety_mul_ <=
              thr_d_) {
            *rejected = true;
            return Status::OK();
          }
        }
        status = load_block(c, c_ord, false);
        if (!status.ok()) {
          return status;
        }
      }
      c.needs_seek = false;
      if (doc >= c.block.docs[0]) {
        const uint32_t start_search =
            (c.pos < c.block.count && c.block.docs[c.pos] <= doc) ? c.pos : 0u;
        const uint32_t idx = FindFirstGeInline(
            c.block.docs.data(), c.block.count, doc, start_search);
        c.pos = idx;
        c.cur_doc = idx < c.block.count ? c.block.docs[idx] : UINT32_MAX;
        if (idx < c.block.count && c.block.docs[idx] == doc) {
          uint32_t tf = 1;
          if (c.loaded_tf_width != 0) {
            auto status = ensure_tfs(c);
            if (!status.ok()) {
              return status;
            }
            tf = c.block.tfs[idx];
          }
          if (tf > dl) {
            return Corrupt();
          }
          const float sc = score_one_fast(c.weight, tf, dl);
          remember(ws_->survivors[s].rel, c, sc);
          acc_double += static_cast<double>(sc);
        }
      } else {
        c.pos = 0;
        c.cur_doc = c.block.docs[0];
      }
      if (finite_bounds_ && thr_d_ > 0.0 &&
          (acc_double + rem_lower) * safety_mul_ <= thr_d_) {
        *rejected = true;
        return Status::OK();
      }
    }
    ws_->survivors[s].acc = static_cast<float>(acc_double);
    return Status::OK();
  }

  // --------------------------------------------------------------------------
  // Multi-clause windowed MaxScore stages.
  // --------------------------------------------------------------------------

  Status prepare_window(uint32_t base, uint32_t end, size_t *out_wc,
                        size_t *out_ess_begin) {
    size_t win_count = 0;
    double total_win_upper = 0.0;
    for (uint32_t i = 0; i < clause_count_; ++i) {
      OrClause &c = active_[i];
      if (c.eof) {
        continue;
      }
      if (!c.needs_seek && c.loaded_block != UINT64_MAX &&
          c.loaded_block < c.block_count) {
        if (c.cur_doc >= end) {
          continue;
        }
        if (c.cur_doc < base) {
          if (c.loaded_last_doc >= base) {
            const uint32_t *docs = c.block.docs.data();
            c.pos = FindFirstGeInline(docs, c.block.count, base, c.pos);
            c.cur_doc = docs[c.pos];
            if (c.cur_doc >= end) {
              continue;
            }
          } else {
            c.needs_seek = true;
          }
        }
      }
      uint64_t ord0 = 0;
      uint32_t last0 = 0;
      float pmax0 = 0.0f;
      if (c.needs_seek) {
        auto status = seek_skip_ge(c, base, &ord0, &last0, &pmax0);
        if (!status.ok()) {
          return status;
        }
        if (ord0 == c.block_count) {
          c.eof = true;
          c.cur_doc = UINT32_MAX;
          c.needs_seek = false;
          continue;
        }
        if (c.meta->posting_tag == format::PostingTag::kInline) {
          c.cur_doc = c.meta->inline_doc;
          c.needs_seek = false;
          if (c.cur_doc >= end) {
            continue;
          }
        } else if (c.meta->posting_tag == format::PostingTag::kVarint) {
          const uint32_t *docs = c.block.docs.data();
          c.pos = docs[0] >= base
                      ? 0u
                      : FindFirstGeInline(docs, c.block.count, base, 0);
          c.cur_doc = docs[c.pos];
          c.needs_seek = false;
          if (c.cur_doc >= end) {
            continue;
          }
        }
      } else {
        ord0 = c.loaded_block;
        last0 = c.loaded_last_doc;
        pmax0 = c.loaded_skip_end.max_score;
      }
      auto wu = window_upper(c, ord0, last0, pmax0, end);
      if (!wu) {
        return wu.error();
      }
      win_clauses_[win_count++] = {i, *wu};
      total_win_upper += static_cast<double>(*wu);
    }

    if (win_count == 0 || (finite_bounds_ && thr_d_ > 0.0 &&
                           total_win_upper * safety_mul_ <= thr_d_)) {
      *out_wc = 0;
      *out_ess_begin = 0;
      return Status::OK();
    }

    replay_ = false;
    if (clause_count_ > 32 || !finite_bounds_ || thr_d_ <= 0) {
      win_prefix_[win_count - 1] = total_win_upper;
      *out_wc = win_count;
      *out_ess_begin = 0;
      return Status::OK();
    }

    for (size_t i = 1; i < win_count; ++i) {
      const WinClause key = win_clauses_[i];
      const uint64_t kdf = active_[key.idx].meta->document_frequency;
      size_t j = i;
      while (
          j > 0 &&
          (win_clauses_[j - 1].upper > key.upper ||
           (win_clauses_[j - 1].upper == key.upper &&
            active_[win_clauses_[j - 1].idx].meta->document_frequency < kdf))) {
        win_clauses_[j] = win_clauses_[j - 1];
        --j;
      }
      win_clauses_[j] = key;
    }

    double psum = 0.0;
    for (size_t i = 0; i < win_count; ++i) {
      psum += static_cast<double>(win_clauses_[i].upper);
      win_prefix_[i] = psum;
    }

    size_t w_ess_begin = 0;
    while (w_ess_begin < win_count &&
           win_prefix_[w_ess_begin] * safety_mul_ <= thr_d_) {
      ++w_ess_begin;
    }
    // MaxScore may visit terms out of order. Use provisional scores for
    // conservative pruning only. Replay surviving contributions in query
    // order before admitting a hit. Two contributions commute exactly.
    replay_ = w_ess_begin != 0 && win_count > 2;
    if (replay_) {
      if (!enable_replay()) {
        // Fall back to ordered batch scoring under memory pressure.
        w_ess_begin = 0;
        replay_ = false;
      } else {
        std::fill_n(ws_->matches.data(), end - base, 0u);
      }
    }
    *out_wc = win_count;
    *out_ess_begin = w_ess_begin;
    return Status::OK();
  }

  Status eval_single_essential(uint32_t base, uint32_t end, uint32_t words,
                               size_t win_count, size_t w_ess_begin,
                               float cutoff_lo, FtsTopK &topk,
                               uint32_t *out_surv_count) {
    const double win_non_ess_sum =
        w_ess_begin > 0 ? win_prefix_[w_ess_begin - 1] : 0.0;
    OrClause &ess = active_[win_clauses_[win_count - 1].idx];
    auto status = ensure_positioned(ess, base);
    if (!status.ok()) {
      return status;
    }
    if (w_ess_begin > 0) {
      std::memset(ws_->surv_bits.data(), 0, words * sizeof(uint64_t));
    }
    uint32_t surv_count = 0;
    while (!ess.eof && ess.cur_doc < end) {
      if (ess.pos == 0 && finite_bounds_ && thr_d_ > 0.0 &&
          (static_cast<double>(ess.loaded_block_upper) + win_non_ess_sum) *
                  safety_mul_ <=
              thr_d_) {
        status = advance_clause_block(ess, end, false);
        if (!status.ok()) {
          return status;
        }
        if (ess.needs_seek) {
          break;
        }
        continue;
      }
      const uint32_t start = ess.pos;
      const uint32_t *all_docs = ess.block.docs.data();
      uint32_t stop = ess.block.count;
      if (ess.loaded_last_doc >= end) {
        stop = FindFirstGeInline(all_docs, ess.block.count, end, start);
      }
      const uint32_t cnt = stop - start;
      const uint32_t *docs = all_docs + start;
      const bool unit_tf = ess.loaded_tf_width == 0;
      if (!unit_tf) {
        status = ensure_tfs(ess);
        if (!status.ok()) {
          return status;
        }
      }
      status = score_slice_arrays(ess.weight, docs,
                                  ess.block.tfs.data() + start, unit_tf, cnt,
                                  batch_lengths_.data(), batch_scores_.data());
      if (!status.ok()) {
        return status;
      }

      bool win_done = false;
      if (w_ess_begin == 0) {
        for (uint32_t k = 0; k < cnt; ++k) {
          const float es = batch_scores_[k];
          if (es > threshold_ && topk.add(docs[k], es)) {
            threshold_ = topk.threshold();
            thr_d_ = static_cast<double>(threshold_);
            if (finite_bounds_ &&
                win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
              win_done = true;
              break;
            }
          }
        }
      } else {
        const IndexFilter *filter = prefilter_;
        for (uint32_t k = 0; k < cnt; ++k) {
          const float es = batch_scores_[k];
          if (!(es > cutoff_lo)) {
            continue;
          }
          if (filter != nullptr && filter->is_filtered(docs[k])) {
            continue;
          }
          const uint32_t dl = batch_lengths_[k];
          const uint32_t r = docs[k] - base;
          const uint16_t s = static_cast<uint16_t>(surv_count++);
          remember(r, ess, es);
          ws_->survivors[s] = {
              es, static_cast<uint16_t>(r),
              dl < UINT16_MAX ? static_cast<uint16_t>(dl) : uint16_t{0}};
          ws_->rel_to_surv[r] = s;
          ws_->surv_bits[r >> 6] |= uint64_t{1} << (r & 63);
        }
      }
      if (stop < ess.block.count) {
        ess.pos = stop;
        ess.cur_doc = all_docs[stop];
        break;
      }
      status = advance_clause_block(ess, end, win_done);
      if (!status.ok()) {
        return status;
      }
      if (ess.needs_seek) {
        break;
      }
    }
    *out_surv_count = surv_count;
    return Status::OK();
  }

  Status eval_multi_essential(uint32_t base, uint32_t end, uint32_t win_len,
                              uint32_t words, size_t win_count,
                              size_t w_ess_begin, float cutoff_lo,
                              FtsTopK &topk, uint32_t *out_surv_count) {
    const double win_non_ess_sum =
        w_ess_begin > 0 ? win_prefix_[w_ess_begin - 1] : 0.0;
    const size_t ess_count = win_count - w_ess_begin;
    ess_order_.resize(ess_count);
    for (size_t e = 0; e < ess_count; ++e) {
      ess_order_[e] = win_clauses_[w_ess_begin + e];
    }
    // Evaluate essential clauses in deterministic query order so results match
    // across mmap/BufferPool and match BatchDisjunction when all are essential.
    for (size_t i = 1; i < ess_count; ++i) {
      const WinClause key = ess_order_[i];
      size_t j = i;
      while (j > 0 && active_[ess_order_[j - 1].idx].orig_idx >
                          active_[key.idx].orig_idx) {
        ess_order_[j] = ess_order_[j - 1];
        --j;
      }
      ess_order_[j] = key;
    }

    // Precompute O(k) non-negative prefix/suffix sums only when block pruning
    // can fire (thr_d_ > 0), avoiding both FP64 cancellation and O(k^2) work.
    const bool prune_blocks = finite_bounds_ && thr_d_ > 0.0;
    if (prune_blocks) {
      ess_prefix_.resize(ess_count + 1);
      ess_suffix_.resize(ess_count + 1);
      ess_prefix_[0] = 0.0;
      for (size_t e = 0; e < ess_count; ++e) {
        ess_prefix_[e + 1] =
            ess_prefix_[e] + static_cast<double>(ess_order_[e].upper);
      }
      ess_suffix_[ess_count] = 0.0;
      for (size_t e = ess_count; e-- > 0;) {
        ess_suffix_[e] =
            ess_suffix_[e + 1] + static_cast<double>(ess_order_[e].upper);
      }
    }

    uint32_t ess_postings = 0;
    for (size_t e = 0; e < ess_count; ++e) {
      OrClause &c = active_[ess_order_[e].idx];
      const double other_win_sum =
          prune_blocks ? (win_non_ess_sum + ess_prefix_[e] + ess_suffix_[e + 1])
                       : 0.0;
      auto status = ensure_positioned(c, base);
      if (!status.ok()) {
        return status;
      }
      while (!c.eof && c.cur_doc < end) {
        if (c.pos == 0 && prune_blocks &&
            (static_cast<double>(c.loaded_block_upper) + other_win_sum) *
                    safety_mul_ <=
                thr_d_) {
          status = advance_clause_block(c, end, false);
          if (!status.ok()) {
            return status;
          }
          if (c.needs_seek) {
            break;
          }
          continue;
        }
        const uint32_t start = c.pos;
        const uint32_t *all_docs = c.block.docs.data();
        uint32_t stop = c.block.count;
        if (c.loaded_last_doc >= end) {
          stop = FindFirstGeInline(all_docs, c.block.count, end, start);
        }
        const uint32_t cnt = stop - start;
        const uint32_t *docs = all_docs + start;
        const bool unit_tf = c.loaded_tf_width == 0;
        if (!unit_tf) {
          status = ensure_tfs(c);
          if (!status.ok()) {
            return status;
          }
        }
        const uint32_t *tfs_slice = c.block.tfs.data() + start;
        if (use_lut_ && flat_u8_ != nullptr) {
          status = unit_tf ? scatter_flat<true, true, false>(docs, tfs_slice,
                                                             cnt, base, c)
                           : scatter_flat<true, false, false>(docs, tfs_slice,
                                                              cnt, base, c);
          if (!status.ok()) {
            return status;
          }
        } else if (use_lut_ && flat_u16_bytes_ != nullptr) {
          status = unit_tf ? scatter_flat<false, true, false>(docs, tfs_slice,
                                                              cnt, base, c)
                           : scatter_flat<false, false, false>(docs, tfs_slice,
                                                               cnt, base, c);
          if (!status.ok()) {
            return status;
          }
        } else if (use_lut_ &&
                   (lengths_.width() == 1 || lengths_.width() == 2)) {
          if (!win_dl_loaded_) {
            status = lengths_.copy_raw_window(base, win_len,
                                              ws_->win_dl_bytes.data());
            if (!status.ok()) {
              return status;
            }
            win_dl_loaded_ = true;
          }
          if (lengths_.width() == 1) {
            status = unit_tf ? scatter_flat<true, true, true>(docs, tfs_slice,
                                                              cnt, base, c)
                             : scatter_flat<true, false, true>(docs, tfs_slice,
                                                               cnt, base, c);
          } else {
            status = unit_tf ? scatter_flat<false, true, true>(docs, tfs_slice,
                                                               cnt, base, c)
                             : scatter_flat<false, false, true>(docs, tfs_slice,
                                                                cnt, base, c);
          }
          if (!status.ok()) {
            return status;
          }
        } else {
          status =
              score_slice_arrays(c.weight, docs, tfs_slice, unit_tf, cnt,
                                 batch_lengths_.data(), batch_scores_.data());
          if (!status.ok()) {
            return status;
          }
          for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t rel = docs[k] - base;
            remember(rel, c, batch_scores_[k]);
            ws_->ess_scores[rel] += batch_scores_[k];
            if (w_ess_begin > 0) {
              const uint32_t dl = batch_lengths_[k];
              ws_->win_dl[rel] =
                  dl < UINT16_MAX ? static_cast<uint16_t>(dl) : 0u;
            }
            ws_->touched_bits[rel >> 6] |= uint64_t{1} << (rel & 63);
          }
        }
        ess_postings += cnt;
        if (stop < c.block.count) {
          c.pos = stop;
          c.cur_doc = all_docs[stop];
          break;
        }
        status = advance_clause_block(c, end, false);
        if (!status.ok()) {
          return status;
        }
        if (c.needs_seek) {
          break;
        }
      }
    }

    if (ess_postings == 0) {
      *out_surv_count = 0;
      return Status::OK();
    }
    if (w_ess_begin == 0) {
      drain_ess_only_window(base, win_len, words, ess_postings, win_count,
                            topk);
      *out_surv_count = 0;
      return Status::OK();
    }
    return extract_survivors(base, win_len, words, ess_postings < win_len / 2,
                             cutoff_lo, prefilter_, out_surv_count);
  }

  Status eval_non_essential_and_finalize(uint32_t base, uint32_t words,
                                         size_t win_count, size_t w_ess_begin,
                                         uint32_t surv_count, FtsTopK &topk) {
    uint32_t alive = surv_count;
    size_t rev = w_ess_begin;

    // Batch NE intersection while alive > kOrBatchNeThreshold.
    while (rev > 0 && alive > kOrBatchNeThreshold) {
      --rev;
      OrClause &c = active_[win_clauses_[rev].idx];
      const uint32_t win_lo_doc = base + ws_->survivors[0].rel;
      const uint32_t win_hi_doc = base + ws_->survivors[alive - 1].rel;

      bool skip_clause = c.eof;
      if (!skip_clause && !c.needs_seek && c.loaded_block != UINT64_MAX &&
          c.loaded_block < c.block_count && c.cur_doc > win_hi_doc) {
        skip_clause = true;
      }

      if (!skip_clause) {
        uint64_t ord = 0;
        uint32_t last = 0;
        float pmax = 0.0f;
        bool have_block = false;
        if (!c.needs_seek && c.loaded_block != UINT64_MAX &&
            c.loaded_block < c.block_count && c.loaded_last_doc >= win_lo_doc) {
          ord = c.loaded_block;
          last = c.loaded_last_doc;
          pmax = c.loaded_skip_end.max_score;
          have_block = true;
        } else {
          auto status = seek_skip_ge(c, win_lo_doc, &ord, &last, &pmax);
          if (!status.ok()) {
            return status;
          }
          if (ord == c.block_count) {
            c.eof = true;
            c.cur_doc = UINT32_MAX;
            c.needs_seek = false;
          } else {
            have_block = true;
          }
        }

        if (have_block) {
          uint32_t blk_lo_doc = win_lo_doc;
          bool positioned_past = false;
          while (ord < c.block_count) {
            const uint32_t blk_hi_doc = std::min(last, win_hi_doc);
            uint32_t blk_lo_rel = blk_lo_doc - base;
            const uint32_t blk_hi_rel = blk_hi_doc - base;
            bool skip_blk = !has_surv_in_range(blk_lo_rel, blk_hi_rel);
            if (!skip_blk) {
              uint32_t peek_first = 0;
              if (try_peek_first_doc(c, ord, last, &peek_first)) {
                if (peek_first > win_hi_doc) {
                  break;
                }
                if (peek_first > blk_lo_doc) {
                  blk_lo_rel = peek_first - base;
                  if (!has_surv_in_range(blk_lo_rel, blk_hi_rel)) {
                    skip_blk = true;
                  }
                }
              }
            }
            if (!skip_blk) {
              auto status = load_block(c, ord, false);
              if (!status.ok()) {
                return status;
              }
              c.needs_seek = false;
              const uint32_t *docs = c.block.docs.data();
              const uint32_t cnt = c.block.count;
              if (docs[0] > win_hi_doc) {
                c.pos = 0;
                c.cur_doc = docs[0];
                positioned_past = true;
                break;
              }
              const uint32_t start_i =
                  docs[0] >= win_lo_doc
                      ? 0u
                      : FindFirstGeInline(
                            docs, cnt, win_lo_doc,
                            (c.pos < cnt && docs[c.pos] <= win_lo_doc) ? c.pos
                                                                       : 0u);
              const uint32_t stop_i =
                  c.loaded_last_doc <= win_hi_doc
                      ? cnt
                      : FindFirstGeInline(docs, cnt, win_hi_doc + 1, start_i);
              const uint32_t nhits =
                  intersect_rel_to_surv(docs, start_i, stop_i, base);
              if (nhits > 0) {
                if (c.loaded_tf_width != 0) {
                  status = ensure_tfs(c);
                  if (!status.ok()) {
                    return status;
                  }
                }
                status = score_ne_hits(nhits, base, c);
                if (!status.ok()) {
                  return status;
                }
              }
              if (stop_i < cnt) {
                c.pos = stop_i;
                c.cur_doc = docs[stop_i];
                positioned_past = true;
                break;
              }
            }
            if (last >= win_hi_doc) {
              break;
            }
            if (ord + 1 >= c.block_count) {
              c.eof = true;
              c.cur_doc = UINT32_MAX;
              c.needs_seek = false;
              positioned_past = true;
              break;
            }
            const uint32_t prev_last = last;
            ++ord;
            format::PostingSkipEnd rec{};
            auto status = read_skip_at(c, ord, &rec);
            if (!status.ok()) {
              return status;
            }
            if (rec.last_doc <= prev_last) {
              return Corrupt();
            }
            blk_lo_doc = prev_last + 1;
            last = rec.last_doc;
            pmax = rec.max_score;
          }
          if (!positioned_past && !c.eof) {
            c.needs_seek = true;
          }
        }
      }

      alive = compact_survivors(alive, compute_cutoff_lo(rev));
    }

    // Clear remaining surv_bits and rel_to_surv entries for this window.
    for (uint32_t i = 0; i < alive; ++i) {
      ws_->rel_to_surv[ws_->survivors[i].rel] = kNoSurv;
    }
    std::memset(ws_->surv_bits.data(), 0, words * sizeof(uint64_t));

    // Finish remaining non-essential clauses via point-probe when 1..4 alive.
    if (alive > 0 && rev > 0) {
      uint32_t new_alive = 0;
      for (uint32_t i = 0; i < alive; ++i) {
        bool rejected = false;
        auto status = probe_ne_into_survivor(static_cast<uint16_t>(i),
                                             base + ws_->survivors[i].rel, rev,
                                             &rejected);
        if (!status.ok()) {
          return status;
        }
        if (!rejected) {
          if (new_alive != i) {
            ws_->survivors[new_alive] = ws_->survivors[i];
          }
          ++new_alive;
        }
      }
      alive = new_alive;
    }

    for (uint32_t i = 0; i < alive; ++i) {
      const Survivor &sh = ws_->survivors[i];
      const float score = ordered_score(sh);
      if (score > threshold_ && topk.add(base + sh.rel, score)) {
        threshold_ = topk.threshold();
        thr_d_ = static_cast<double>(threshold_);
        if (finite_bounds_ &&
            win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
          break;
        }
      }
    }
    return Status::OK();
  }

  // Sample filter selectivity once per query. Pre-filtering window survivors
  // before non-essential evaluation saves work only for selective filters
  // (>= 50% rejected); sparse delete masks are cheaper to check lazily inside
  // FtsTopK::add() after score pruning.
  const IndexFilter *select_prefilter(const IndexFilter *filter) const {
    if (filter == nullptr || rows_ == 0) {
      return nullptr;
    }
    constexpr uint32_t kSamples = 32;
    const uint32_t count =
        rows_ < kSamples ? static_cast<uint32_t>(rows_) : kSamples;
    uint32_t excluded = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const uint64_t doc =
          rows_ < kSamples ? i
                           : (static_cast<uint64_t>(i) * 2654435761ull) % rows_;
      if (filter->is_filtered(doc)) {
        ++excluded;
      }
    }
    return excluded * 2 >= count ? filter : nullptr;
  }

  Status run_multi_clause(FtsTopK &topk) {
    auto ws_status = init_window_buffers();
    if (!ws_status.ok()) {
      return ws_status;
    }
    prefilter_ = select_prefilter(topk.filter());
    win_clauses_.resize(clause_count_);
    win_prefix_.resize(clause_count_);

    std::vector<uint32_t> global_order(clause_count_);
    for (size_t i = 0; i < clause_count_; ++i) {
      global_order[i] = static_cast<uint32_t>(i);
    }
    std::sort(global_order.begin(), global_order.end(),
              [&](uint32_t a, uint32_t b) {
                if (active_[a].term_upper != active_[b].term_upper) {
                  return active_[a].term_upper < active_[b].term_upper;
                }
                return active_[a].meta->document_frequency >
                       active_[b].meta->document_frequency;
              });
    std::vector<double> global_prefix(clause_count_);
    {
      double gsum = 0.0;
      for (size_t i = 0; i < clause_count_; ++i) {
        gsum += static_cast<double>(active_[global_order[i]].term_upper);
        global_prefix[i] = gsum;
      }
    }
    size_t global_ess_begin = 0;
    double last_global_thr = -1.0;

    uint32_t cur_win = kOrInitWindowSize;
    uint32_t base = 0;
    while (base < rows_) {
      if (finite_bounds_ && thr_d_ != last_global_thr) {
        last_global_thr = thr_d_;
        while (global_ess_begin < clause_count_ &&
               global_prefix[global_ess_begin] * safety_mul_ <= thr_d_) {
          ++global_ess_begin;
        }
        if (global_ess_begin == clause_count_) {
          break;
        }
      }

      if (threshold_ > 0.0f && cur_win < kOrWindowSize) {
        cur_win = std::min(cur_win * 2u, kOrWindowSize);
      }

      bool any_g_needs_seek = false;
      uint32_t min_g_doc = UINT32_MAX;
      for (size_t gi = global_ess_begin; gi < clause_count_; ++gi) {
        const OrClause &c = active_[global_order[gi]];
        if (c.eof) {
          continue;
        }
        if (c.needs_seek) {
          any_g_needs_seek = true;
          break;
        }
        if (c.cur_doc < min_g_doc) {
          min_g_doc = c.cur_doc;
        }
      }
      if (!any_g_needs_seek) {
        if (min_g_doc == UINT32_MAX) {
          break;
        }
        if (min_g_doc > base && min_g_doc - base >= cur_win) {
          base = min_g_doc;
        }
      }

      const uint32_t end = (rows_ - base > cur_win)
                               ? (base + cur_win)
                               : static_cast<uint32_t>(rows_);
      const uint32_t win_len = end - base;
      const uint32_t words = (win_len + 63u) >> 6;

      size_t win_count = 0;
      size_t w_ess_begin = 0;
      auto status = prepare_window(base, end, &win_count, &w_ess_begin);
      if (!status.ok()) {
        return status;
      }
      if (win_count == 0 || w_ess_begin == win_count) {
        base = end;
        continue;
      }

      const float cutoff_lo = compute_cutoff_lo(w_ess_begin);
      win_dl_loaded_ = false;
      uint32_t surv_count = 0;
      if (win_count - w_ess_begin == 1) {
        status = eval_single_essential(base, end, words, win_count, w_ess_begin,
                                       cutoff_lo, topk, &surv_count);
      } else {
        status =
            eval_multi_essential(base, end, win_len, words, win_count,
                                 w_ess_begin, cutoff_lo, topk, &surv_count);
      }
      if (!status.ok()) {
        return status;
      }
      if (w_ess_begin == 0 || surv_count == 0) {
        base = end;
        continue;
      }

      status = eval_non_essential_and_finalize(base, words, win_count,
                                               w_ess_begin, surv_count, topk);
      if (!status.ok()) {
        return status;
      }
      base = end;
    }
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE void drain_ess_only_window(uint32_t base, uint32_t win_len,
                                               uint32_t words,
                                               uint32_t ess_postings,
                                               size_t win_count,
                                               FtsTopK &topk) {
    bool win_done = false;
    if (ess_postings < win_len / 2) {
      for (uint32_t w = 0; w < words; ++w) {
        uint64_t bits = ws_->touched_bits[w];
        if (bits == 0) {
          continue;
        }
        ws_->touched_bits[w] = 0;
        const uint32_t wbase = w << 6;
        while (bits != 0) {
          const uint32_t r = wbase + static_cast<uint32_t>(ailego_ctz64(bits));
          bits &= bits - 1;
          const float es = ws_->ess_scores[r];
          ws_->ess_scores[r] = 0.0f;
          if (!win_done && es > threshold_ && topk.add(base + r, es)) {
            threshold_ = topk.threshold();
            thr_d_ = static_cast<double>(threshold_);
            if (finite_bounds_ &&
                win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
              win_done = true;
            }
          }
        }
      }
      return;
    }
    for (uint32_t rel = 0; rel < win_len; ++rel) {
      const float es = ws_->ess_scores[rel];
      ws_->ess_scores[rel] = 0.0f;
      if (!win_done && es > threshold_ && topk.add(base + rel, es)) {
        threshold_ = topk.threshold();
        thr_d_ = static_cast<double>(threshold_);
        if (finite_bounds_ &&
            win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
          win_done = true;
        }
      }
    }
    std::memset(ws_->touched_bits.data(), 0, words * sizeof(uint64_t));
  }

  FtsFieldReader *reader_;
  uint64_t rows_;
  SegmentStatsSnapshot stats_;
  BM25Params params_;
  float avg_dl_;
  const BM25Scorer &field_scorer_;
  bool finite_bounds_;
  bool persisted_bounds_;
  bool use_lut_;
  const FtsSectionReader::Layout &postings_layout_;
  const FtsSectionReader::Layout &skips_layout_;
  FtsDocumentWindow lengths_;
  FtsSectionWindow skips_pin_;
  FtsSectionWindow postings_pin_;
  const uint8_t *flat_u8_{nullptr};
  const char *flat_u16_bytes_{nullptr};
  const uint8_t *flat_skips_{nullptr};
  uint64_t flat_skips_size_{0};
  const uint8_t *flat_postings_{nullptr};
  uint64_t flat_postings_size_{0};
  const float *norm_lut_flat_;

  std::vector<OrClause> active_;
  size_t clause_count_{0};
  float threshold_{0.0f};
  double thr_d_{0.0};
  double safety_mul_{0.0};
  double float_safety_mul_{0.0};

  std::vector<WinClause> win_clauses_;
  std::vector<WinClause> ess_order_;
  std::vector<double> win_prefix_;
  std::vector<double> ess_prefix_;
  std::vector<double> ess_suffix_;

  // At most 32 terms x 4,096 rows, allocated only for reordered windows.
  std::unique_ptr<float[]> contributions_;
  bool attempted_replay_{false};
  bool replay_{false};

  struct WindowWorkspace {
    alignas(64) std::array<uint32_t, kOrWindowSize> matches;
    alignas(64) std::array<float, kOrWindowSize> ess_scores;
    alignas(64) std::array<uint16_t, kOrWindowSize> win_dl;
    alignas(64) std::array<uint64_t, kOrWindowWords> touched_bits;
    alignas(64) std::array<uint64_t, kOrWindowWords> surv_bits;
    alignas(64) std::array<uint16_t, kOrWindowSize> rel_to_surv;
    alignas(64) std::array<Survivor, kOrWindowSize> survivors;
    std::array<uint32_t, format::kBlockDocs + 1> hit_pos;
    std::array<uint16_t, format::kBlockDocs + 1> hit_surv;
    // BufferPool-only per-window doclen copy; kept at the tail so mmap hot
    // arrays retain their cache alignment and offsets.
    alignas(64) std::array<uint8_t, kOrWindowSize * 2> win_dl_bytes;
  };

  std::unique_ptr<WindowWorkspace> ws_;
  const IndexFilter *prefilter_{nullptr};
  bool win_dl_loaded_{false};
  std::array<uint32_t, format::kBlockDocs> batch_lengths_;
  std::array<float, format::kBlockDocs> batch_scores_;
};

Status FtsFieldReader::collect_or_topk(
    const std::vector<std::pair<const FtsDictionaryEntry *, float>> &terms,
    SegmentStatsSnapshot stats, BM25Params params, FtsTopK &topk) {
  if (terms.size() > kMaxQueryTerms) {
    return Status{StatusCode::RESOURCE_EXHAUSTED,
                  "FTS batch query term budget exceeded"};
  }
  if (terms.empty()) {
    return Status::OK();
  }
  const float avg_dl = stats.avg_doc_len();
  const bool finite_bounds = SupportsFiniteBounds() && stats.total_docs > 0 &&
                             avg_dl > 0.0f && std::isfinite(avg_dl) &&
                             params.k1 >= 0.0f && std::isfinite(params.k1) &&
                             params.b >= 0.0f && params.b <= 1.0f;
  const bool same_norm = finite_bounds && params.k1 == scorer_.params().k1 &&
                         params.b == scorer_.params().b &&
                         avg_dl == scorer_.stats().avg_doc_len();
  const bool persisted_bounds = same_norm && usable_bounds(1.0f);
  const float *norm_lut_ptr = nullptr;
  bool norm_lut_valid = false;
  if (same_norm) {
    prepare_norm_lut();
    if (norm_lut_valid_) {
      norm_lut_ptr = norm_lut_.data();
      norm_lut_valid = true;
    }
  }
  static_assert(kNormLutSize == kOrNormLutSize);
  static_assert(kNormLutMaxTf == kOrNormLutMaxTf);
  OrRunner runner(this, stats, params, persisted_bounds, norm_lut_ptr,
                  norm_lut_valid);
  return runner.run(terms, dictionary_.get(), topk);
}

}  // namespace zvec::fts
