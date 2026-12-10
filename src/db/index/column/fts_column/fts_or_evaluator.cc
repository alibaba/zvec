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
#include <atomic>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#include <zvec/ailego/internal/platform.h>
#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#elif defined(AILEGO_ARM64_NEON)
#include <arm_neon.h>
#endif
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

// Keep exact IEEE-754 non-FMA rounding for `weight * norm` and `acc + prod`
// even when compiled with -march=haswell / -mfma / -ffp-contract=fast.
ZVEC_FTS_ALWAYS_INLINE float MulFloatExact(float a, float b) {
#if defined(__clang__)
#pragma clang fp contract(off)
  return a * b;
#elif defined(__GNUC__)
  float prod = a * b;
#if defined(__x86_64__) || defined(__i386__)
  asm("" : "+x"(prod));
#elif defined(__aarch64__)
  asm("" : "+w"(prod));
#else
  volatile float v = prod;
  prod = v;
#endif
  return prod;
#else
  return a * b;
#endif
}

ZVEC_FTS_ALWAYS_INLINE float AddFloatExact(float a, float b) {
#if defined(__clang__)
#pragma clang fp contract(off)
  return a + b;
#else
  return a + b;
#endif
}

ZVEC_FTS_ALWAYS_INLINE float AddWeightedNorm(float acc, float weight,
                                             float norm) {
#if defined(__clang__)
#pragma clang fp contract(off)
  const float prod = weight * norm;
  return acc + prod;
#else
  const float prod = MulFloatExact(weight, norm);
  return acc + prod;
#endif
}

constexpr uint16_t kBf16Unknown = 0x0000u;
constexpr uint16_t kBf16Zero = 0x8000u;
constexpr uint16_t kBf16Inf = 0xFFFFu;

// Compact 1-byte per-block max_tf upper bound:
//   bits 0..6: 0 = unknown, 1..126 = proven upper bound on block max_tf,
//              127 = unbounded (>= 127).
//   bit 7 (0x80): 1 = exact max_tf observed from decoded TFs or tf_width == 0.
constexpr uint8_t kMaxTfUnknown = 0x00u;
constexpr uint8_t kMaxTfUnbounded = 0x7Fu;
constexpr uint8_t kMaxTfExactBit = 0x80u;
constexpr uint8_t kMaxTfMask = 0x7Fu;

// General L1-friendly window geometry (16 KiB ess_scores, 8 KiB rel_to_surv).
constexpr uint32_t kOrWindowSize = 4096;
constexpr uint32_t kOrWindowWords = kOrWindowSize / 64;
constexpr uint32_t kOrInitWindowSize = 512;
constexpr uint32_t kOrBatchNeThreshold = 4;
constexpr uint32_t kOrInlineNeHits = 4096;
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

inline uint16_t EncodeUpperBf16(float value) {
  if (!std::isfinite(value) || value < 0.0f) {
    return kBf16Inf;
  }
  if (value == 0.0f) {
    return kBf16Zero;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t hi = (bits >> 16) + ((bits & 0xFFFFu) != 0 ? 1u : 0u);
  return hi >= 0x7F80u ? kBf16Inf : static_cast<uint16_t>(hi);
}

inline float DecodeUpperBf16(uint16_t code) {
  if (code == kBf16Zero) {
    return 0.0f;
  }
  if (code == kBf16Unknown || code == kBf16Inf) {
    return std::numeric_limits<float>::infinity();
  }
  const uint32_t bits = static_cast<uint32_t>(code) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

inline bool IsTighterBf16(uint16_t candidate, uint16_t current) {
  if (current == kBf16Unknown) {
    return candidate != kBf16Unknown;
  }
  if (candidate == kBf16Unknown || candidate == kBf16Inf ||
      current == kBf16Inf || current == kBf16Zero) {
    return false;
  }
  if (candidate == kBf16Zero) {
    return true;
  }
  return candidate < current;
}

inline void TightenBf16Slot(std::atomic<uint16_t> &slot, uint16_t code) {
  uint16_t current = slot.load(std::memory_order_relaxed);
  while (IsTighterBf16(code, current)) {
    if (slot.compare_exchange_weak(current, code, std::memory_order_relaxed)) {
      break;
    }
  }
}

inline uint8_t EncodeMaxTf(uint32_t tf, bool exact) {
  const uint8_t val = tf == 0
                          ? kMaxTfUnknown
                          : (tf >= kMaxTfUnbounded ? kMaxTfUnbounded
                                                   : static_cast<uint8_t>(tf));
  return exact ? static_cast<uint8_t>(val | kMaxTfExactBit) : val;
}

inline void TightenMaxTfSlot(std::atomic<uint8_t> &slot, uint8_t candidate) {
  const uint8_t c_val = candidate & kMaxTfMask;
  const bool c_exact = (candidate & kMaxTfExactBit) != 0;
  if (c_val == 0) {
    return;
  }
  uint8_t cur = slot.load(std::memory_order_relaxed);
  while (true) {
    const uint8_t cur_val = cur & kMaxTfMask;
    const bool cur_exact = (cur & kMaxTfExactBit) != 0;
    const uint8_t next_val = cur_val == 0 ? c_val : std::min(cur_val, c_val);
    const uint8_t next = static_cast<uint8_t>(
        next_val | ((cur_exact || c_exact) ? kMaxTfExactBit : 0u));
    if (next == cur) {
      break;
    }
    if (slot.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
      break;
    }
  }
}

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

inline uint16_t SafeTfDlBoundCode(uint32_t max_tf, uint32_t min_dl,
                                  BM25Params params, float avg_dl) {
  const uint32_t dl = std::max(max_tf, min_dl);
  float norm = BM25Scorer::score_tf_norm(max_tf, dl, params, avg_dl);
  if (!std::isfinite(norm) || norm < 0.0f) {
    return kBf16Inf;
  }
  const float inf = std::numeric_limits<float>::infinity();
  for (int i = 0; i < 4; ++i) {
    norm = std::nextafter(norm, inf);
  }
  return EncodeUpperBf16(norm);
}

inline uint16_t SafeTfBoundCode(uint32_t max_tf, BM25Params params,
                                float avg_dl) {
  return SafeTfDlBoundCode(max_tf, max_tf, params, avg_dl);
}

inline bool DecodeSkipInline(std::string_view bytes, bool wide,
                             format::PostingSkipEnd *out) {
  const size_t expected =
      wide ? format::kWidePostingSkipBytes : format::kPostingSkipBytes;
  if (bytes.size() != expected) {
    return false;
  }
  if (!wide) {
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint32_t post_end = 0, pos_end = 0;
    std::memcpy(&out->last_doc, bytes.data(), 4);
    std::memcpy(&out->max_score, bytes.data() + 4, 4);
    std::memcpy(&post_end, bytes.data() + 8, 4);
    std::memcpy(&pos_end, bytes.data() + 12, 4);
    out->postings_end = post_end;
    out->positions_end = pos_end;
#else
    format::Decoder d(bytes);
    out->last_doc = d.u32();
    const uint32_t score_bits = d.u32();
    std::memcpy(&out->max_score, &score_bits, 4);
    out->postings_end = d.u32();
    out->positions_end = d.u32();
#endif
    return format::ValidPostingSkip(*out);
  }
  format::Decoder d(bytes);
  out->last_doc = d.u32();
  const uint32_t score_bits = d.u32();
  std::memcpy(&out->max_score, &score_bits, 4);
  out->postings_end = d.u64();
  out->positions_end = d.u64();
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

ZVEC_FTS_ALWAYS_INLINE float NextPosFloat(float x) {
  if (!(x >= 0.0f) || !std::isfinite(x)) {
    return std::numeric_limits<float>::infinity();
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  bits += 1u;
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

// FP32 length-aware upper bound evaluator backed by the contiguous 16-byte
// dl_bound_lut_[dl] = {norm(1, dl), norm(2, dl), norm(4, dl), norm(8, dl)}.
struct FloatDlPruner {
  bool active{false};
  bool tf1_only{false};
  float blind_cut_f{-1.0f};
  float thr_dl_f{0.0f};
  float rem_o_f{0.0f};
  float w1_f{0.0f};
  float w2_f{0.0f};
  float w4_f{0.0f};
  float w8_f{0.0f};
  const float *dl_bound_lut{nullptr};

  static inline FloatDlPruner Make(bool finite_bounds, bool use_lut,
                                   double thr_d, double float_safety_mul,
                                   double dl_safety_mul, double rem_u,
                                   double rem_o, double w1, double w2,
                                   double w4, double w8,
                                   const float *dl_bound_lut) {
    FloatDlPruner p;
    p.dl_bound_lut = dl_bound_lut;
    if (!finite_bounds || !(thr_d > 0.0)) {
      return p;
    }
    const double raw_blind = thr_d / float_safety_mul - rem_u;
    if (raw_blind > 0.0) {
      p.blind_cut_f = PrevPosFloat(static_cast<float>(raw_blind));
    }
    if (!use_lut || (w1 == 0.0 && w2 == 0.0 && w4 == 0.0 && w8 == 0.0)) {
      return p;
    }
    const double safe_thr = thr_d / (dl_safety_mul * 1.00001);
    if (!(safe_thr > 0.0)) {
      return p;
    }
    p.active = true;
    p.tf1_only = (w2 == 0.0 && w4 == 0.0 && w8 == 0.0);
    p.thr_dl_f = PrevPosFloat(static_cast<float>(safe_thr));
    p.rem_o_f = rem_o == 0.0 ? 0.0f : NextPosFloat(static_cast<float>(rem_o));
    p.w1_f = w1 == 0.0 ? 0.0f : NextPosFloat(static_cast<float>(w1));
    p.w2_f = w2 == 0.0 ? 0.0f : NextPosFloat(static_cast<float>(w2));
    p.w4_f = w4 == 0.0 ? 0.0f : NextPosFloat(static_cast<float>(w4));
    p.w8_f = w8 == 0.0 ? 0.0f : NextPosFloat(static_cast<float>(w8));
    return p;
  }

  ZVEC_FTS_ALWAYS_INLINE float eval_bound(uint32_t dl) const {
    const float *row = dl_bound_lut + static_cast<size_t>(dl) * 4;
    if (tf1_only) {
      return rem_o_f + w1_f * row[0];
    }
    return rem_o_f + w1_f * row[0] + w2_f * row[1] + w4_f * row[2] +
           w8_f * row[3];
  }
};

struct NeHit {
  int32_t next;
  uint32_t orig_idx;
  float score;
};

struct WinClause {
  uint32_t idx;
  float upper;
  uint8_t max_tf;
};

// Packed hot/cold survivor state for compact L1 access and in-place compaction.
struct SurvHot {
  float acc;
  uint16_t rel;
  uint16_t dl16;  // 0 indicates dl >= UINT16_MAX (fetched on demand)
};

struct SurvCold {
  float ess;
  int32_t hit_head;
  uint16_t min_ne;
  uint8_t ess_m;
  uint8_t pad;
};

}  // namespace

// ============================================================================
// FtsFieldReader::OrRunner: hidden-visibility windowed MaxScore OR evaluator.
// ============================================================================
class ZVEC_FTS_HIDDEN FtsFieldReader::OrRunner {
 private:
  struct OrClause {
    const format::TermMetadata *meta{nullptr};
    uint64_t term_ordinal{0};
    uint64_t block_count{0};
    uint64_t first_skip{0};
    size_t skip_bytes{format::kPostingSkipBytes};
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
    uint64_t validated_prefix{0};
    bool needs_seek{true};
    bool rewound{false};
    uint32_t block_scored_count{0};
    float block_max_norm{0.0f};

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
  OrRunner(uint64_t rows, SegmentStatsSnapshot stats, BM25Params params,
           const BM25Scorer &field_scorer, bool bounds_verified,
           const FtsSectionReader::Layout &postings_layout,
           const FtsSectionReader::Layout &skips_layout,
           const FtsSectionReader::Layout &lengths_layout,
           const format::DocLengthLayout &length_layout,
           std::atomic<uint16_t> *or_block_norms,
           std::atomic<uint8_t> *or_block_max_tf,
           std::atomic<uint64_t> *or_block_validated, size_t or_block_count,
           std::atomic<uint64_t> *or_term_norms, size_t or_term_slots,
           const float *norm_lut_flat, const float *dl_bound_lut_flat,
           bool norm_lut_valid)
      : rows_(rows),
        stats_(stats),
        params_(params),
        avg_dl_(stats.avg_doc_len()),
        field_scorer_(field_scorer),
        finite_bounds_(SupportsFiniteBounds() && stats.total_docs > 0 &&
                       avg_dl_ > 0.0f && std::isfinite(avg_dl_) &&
                       params.k1 >= 0.0f && std::isfinite(params.k1) &&
                       params.b >= 0.0f && params.b <= 1.0f),
        same_norm_(finite_bounds_ && params.k1 == field_scorer.params().k1 &&
                   params.b == field_scorer.params().b &&
                   avg_dl_ == field_scorer.stats().avg_doc_len()),
        verified_persisted_(same_norm_ && bounds_verified),
        can_use_or_blocks_(same_norm_ && !verified_persisted_ &&
                           or_block_norms != nullptr),
        can_use_or_max_tf_(can_use_or_blocks_ && or_block_max_tf != nullptr),
        can_use_or_validated_(can_use_or_blocks_ &&
                              or_block_validated != nullptr),
        can_use_or_terms_(same_norm_ && !verified_persisted_ &&
                          or_term_norms != nullptr),
        unit_tf_bound_code_(can_use_or_blocks_
                                ? SafeTfBoundCode(1, params, avg_dl_)
                                : kBf16Inf),
        use_lut_(same_norm_ && norm_lut_valid),
        postings_layout_(postings_layout),
        skips_layout_(skips_layout),
        lengths_(&lengths_layout, length_layout),
        skips_pin_(skips_layout),
        postings_pin_(postings_layout),
        or_block_norms_(or_block_norms),
        or_block_max_tf_(or_block_max_tf),
        or_block_validated_(or_block_validated),
        or_block_count_(or_block_count),
        or_term_norms_(or_term_norms),
        or_term_slots_(or_term_slots),
        norm_lut_flat_(norm_lut_flat),
        dl_bound_lut_flat_(dl_bound_lut_flat),
        k1p1_d_(static_cast<double>(params.k1) + 1.0),
        base_dl_d_(static_cast<double>(params.k1) *
                   (1.0 - static_cast<double>(params.b))),
        slope_dl_d_(finite_bounds_ ? (static_cast<double>(params.k1) *
                                      static_cast<double>(params.b) /
                                      static_cast<double>(avg_dl_))
                                   : 0.0) {}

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
            (meta.skips.length != blocks * format::kPostingSkipBytes &&
             meta.skips.length != blocks * format::kWidePostingSkipBytes))) ||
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
      c.meta = &meta;
      c.term_ordinal = entry.ordinal();
      c.block_count = blocks;
      c.orig_idx = static_cast<uint32_t>(active_.size() - 1);
      c.weight = weight;
      if (meta.posting_tag == format::PostingTag::kPacked) {
        c.first_skip = meta.skips.offset / format::kPostingSkipBytes;
        c.skip_bytes = static_cast<size_t>(meta.skips.length / blocks);
        any_non_inline = true;
      } else if (meta.posting_tag == format::PostingTag::kVarint) {
        any_non_inline = true;
      }
      c.term_upper = ConservativeTermUpper(params_, stats_,
                                           meta.document_frequency, boost);
      if (verified_persisted_) {
        const float sw = field_scorer_.idf(meta.document_frequency);
        if (sw > 0.0f && std::isfinite(sw)) {
          c.source_weight = sw;
          const float verified =
              RescaleVerifiedBound(meta.max_score, sw, weight);
          if (std::isfinite(verified)) {
            c.term_upper = std::min(c.term_upper, verified);
          }
        }
      } else if (can_use_or_terms_ && std::isfinite(weight)) {
        const size_t slot =
            static_cast<size_t>(c.term_ordinal) & (or_term_slots_ - 1);
        const uint64_t cached =
            or_term_norms_[slot].load(std::memory_order_relaxed);
        uint16_t code = kBf16Unknown;
        if ((cached >> 16) == c.term_ordinal + 1) {
          code = static_cast<uint16_t>(cached & 0xFFFFu);
        } else if (meta.posting_tag == format::PostingTag::kInline) {
          code = SafeTfBoundCode(meta.inline_tf, params_, avg_dl_);
        } else if (meta.posting_tag == format::PostingTag::kPacked) {
          code = publish_term_norm_from_blocks(c);
        }
        if (code != kBf16Unknown && code != kBf16Inf) {
          const float bound = weight * DecodeUpperBf16(code);
          if (std::isfinite(bound)) {
            c.term_upper = std::min(c.term_upper, bound);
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
    dl_safety_mul_ = finite_bounds_
                         ? 1.0 + static_cast<double>(8 * clause_count_ + 32) *
                                     static_cast<double>(
                                         std::numeric_limits<float>::epsilon())
                         : std::numeric_limits<double>::infinity();

    if (clause_count_ == 1) {
      if (active_[0].meta->posting_tag == format::PostingTag::kInline) {
        return run_sparse_clauses(topk);
      }
      pin_flat_sections();
      return run_single_clause(topk);
    }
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
    std::memset(ws_->ess_mask.data(), 0, init_len * sizeof(uint8_t));
    std::memset(ws_->touched_bits.data(), 0, init_words * sizeof(uint64_t));
    std::memset(ws_->surv_bits.data(), 0, init_words * sizeof(uint64_t));
    std::fill_n(ws_->rel_to_surv.data(), init_len, kNoSurv);
    return Status::OK();
  }
  ZVEC_FTS_ALWAYS_INLINE float score_one_fast(float weight, uint32_t tf,
                                              uint32_t dl) const {
    if (use_lut_ && dl < kOrNormLutSize && tf - 1u < kOrNormLutMaxTf) {
      return MulFloatExact(weight,
                           norm_lut_flat_[(tf - 1u) * kOrNormLutSize + dl]);
    }
    return BM25Scorer::score_payload(weight, tf, dl, params_, avg_dl_);
  }

  ZVEC_FTS_ALWAYS_INLINE void update_max_norm(float norm,
                                              float *max_norm) const {
    if (finite_bounds_) {
      if (norm > *max_norm) {
        *max_norm = norm;
      }
    } else if (norm > *max_norm || !std::isfinite(norm)) {
      *max_norm =
          std::isfinite(norm) ? norm : std::numeric_limits<float>::infinity();
    }
  }

  ZVEC_FTS_ALWAYS_INLINE bool dl_pruned(double acc_d, size_t rev,
                                        uint32_t dl) const {
    if (!finite_bounds_ || !(thr_d_ > 0.0)) {
      return false;
    }
    const double rem_u = rev > 0 ? win_prefix_[rev - 1] : 0.0;
    if ((acc_d + rem_u) * safety_mul_ <= thr_d_) {
      return true;
    }
    if (rev == 0) {
      return false;
    }
    const double w1 = rem_tf1_w_[rev];
    const double w2 = rem_tf2_w_[rev];
    const double w4 = rem_tf4_w_[rev];
    const double w8 = rem_tf8_w_[rev];
    if (w1 == 0.0 && w2 == 0.0 && w4 == 0.0 && w8 == 0.0) {
      return false;
    }
    double bound = rem_other_u_[rev];
    if (use_lut_ && dl < kOrNormLutSize) {
      const float *row = dl_bound_lut_flat_ + static_cast<size_t>(dl) * 4;
      if (w1 > 0.0) {
        bound += w1 * static_cast<double>(row[0]);
      }
      if (w2 > 0.0) {
        bound += w2 * static_cast<double>(row[1]);
      }
      if (w4 > 0.0) {
        bound += w4 * static_cast<double>(row[2]);
      }
      if (w8 > 0.0) {
        bound += w8 * static_cast<double>(row[3]);
      }
    } else {
      const double dl_factor =
          base_dl_d_ + slope_dl_d_ * static_cast<double>(dl);
      if (w1 > 0.0) {
        bound += w1 * (k1p1_d_ / (1.0 + dl_factor));
      }
      if (w2 > 0.0) {
        const double t2 = dl < 2u ? 1.0 : 2.0;
        bound += w2 * ((t2 * k1p1_d_) / (t2 + dl_factor));
      }
      if (w4 > 0.0) {
        const double t4 = dl < 4u ? static_cast<double>(dl) : 4.0;
        bound += w4 * ((t4 * k1p1_d_) / (t4 + dl_factor));
      }
      if (w8 > 0.0) {
        const double t8 = dl < 8u ? static_cast<double>(dl) : 8.0;
        bound += w8 * ((t8 * k1p1_d_) / (t8 + dl_factor));
      }
    }
    return bound < rem_u && (acc_d + bound) * dl_safety_mul_ <= thr_d_;
  }

  FloatDlPruner make_float_pruner(size_t rev) const {
    const double rem_u = rev > 0 ? win_prefix_[rev - 1] : 0.0;
    return FloatDlPruner::Make(
        finite_bounds_, use_lut_, thr_d_, float_safety_mul_, dl_safety_mul_,
        rem_u, rem_other_u_[rev], rem_tf1_w_[rev], rem_tf2_w_[rev],
        rem_tf4_w_[rev], rem_tf8_w_[rev], dl_bound_lut_flat_);
  }

  // --------------------------------------------------------------------------
  // Focused noinline hot kernels (member methods -> small register arg lists).
  // --------------------------------------------------------------------------

  template <bool IsU8, bool UnitTf, bool TrackMask>
  ZVEC_FTS_NOINLINE Status scatter_flat(const uint32_t *ZVEC_FTS_RESTRICT docs,
                                        const uint32_t *ZVEC_FTS_RESTRICT tfs,
                                        uint32_t cnt, uint32_t base, float w,
                                        uint8_t e_bit, float *out_max_norm) {
    const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
    float *ZVEC_FTS_RESTRICT ess_scores = ws_->ess_scores.data();
    uint8_t *ZVEC_FTS_RESTRICT ess_mask = ws_->ess_mask.data();
    uint64_t *ZVEC_FTS_RESTRICT touched = ws_->touched_bits.data();
    float max_norm = 0.0f;

    for (uint32_t k = 0; k < cnt; ++k) {
      const uint32_t doc = docs[k];
      const uint32_t tf = UnitTf ? 1u : tfs[k];
      const uint32_t code = IsU8 ? static_cast<uint32_t>(flat_u8_[doc])
                                 : ReadU16LE(flat_u16_bytes_, doc);
      constexpr uint32_t kOverflow = IsU8 ? UINT8_MAX : UINT16_MAX;
      uint32_t dl = 0;
      if (code == 0) {
        return Corrupt();
      }
      if (code == kOverflow) {
        uint32_t overflow_dl = 0;
        auto st = lengths_.at_present(doc, tf, &overflow_dl);
        if (!st.ok()) {
          return st;
        }
        dl = overflow_dl;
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
      update_max_norm(norm, &max_norm);
      const uint32_t rel = doc - base;
      ess_scores[rel] = AddWeightedNorm(ess_scores[rel], w, norm);
      if constexpr (TrackMask) {
        ess_mask[rel] |= e_bit;
      }
      touched[rel >> 6] |= uint64_t{1} << (rel & 63);
    }
    *out_max_norm = max_norm;
    return Status::OK();
  }

  ZVEC_FTS_NOINLINE Status
  score_slice_arrays(float weight, const uint32_t *ZVEC_FTS_RESTRICT docs,
                     const uint32_t *ZVEC_FTS_RESTRICT tfs, bool unit_tf,
                     uint32_t cnt, uint32_t *ZVEC_FTS_RESTRICT out_dl,
                     float *ZVEC_FTS_RESTRICT out_scores, float *out_max_norm) {
    if (use_lut_ && (flat_u8_ != nullptr || flat_u16_bytes_ != nullptr)) {
      const bool is_u8 = flat_u8_ != nullptr;
      const uint32_t overflow_code = is_u8 ? UINT8_MAX : UINT16_MAX;
      const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
      float max_norm = 0.0f;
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
          uint32_t overflow_dl = 0;
          auto st = lengths_.at_present(doc, tf, &overflow_dl);
          if (!st.ok()) {
            return st;
          }
          dl = overflow_dl;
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
        update_max_norm(norm, &max_norm);
        out_dl[k] = dl;
        out_scores[k] = weight * norm;
      }
      *out_max_norm = max_norm;
      return Status::OK();
    }
    auto status = unit_tf ? lengths_.at_batch_unit_tf(docs, cnt, out_dl)
                          : lengths_.at_batch(docs, tfs, cnt, out_dl);
    if (!status.ok()) {
      return status;
    }
    if (use_lut_) {
      const float *ZVEC_FTS_RESTRICT lut = norm_lut_flat_;
      float max_norm = 0.0f;
      if (unit_tf) {
        for (uint32_t k = 0; k < cnt; ++k) {
          const uint32_t dl = out_dl[k];
          const float norm =
              dl < kOrNormLutSize
                  ? lut[dl]
                  : BM25Scorer::score_tf_norm(1u, dl, params_, avg_dl_);
          update_max_norm(norm, &max_norm);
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
          update_max_norm(norm, &max_norm);
          out_scores[k] = weight * norm;
        }
      }
      *out_max_norm = max_norm;
      return Status::OK();
    }
    const uint32_t *tf_ptr = unit_tf ? kUnitTfs.data() : tfs;
    *out_max_norm = BM25Scorer::score_payload_batch_with_max(
        weight, tf_ptr, out_dl, cnt, params_, avg_dl_, out_scores);
    return Status::OK();
  }

  ZVEC_FTS_COLD Status read_overflow_dl_cold(uint32_t doc, uint32_t tf,
                                             uint32_t *out_dl) {
    return lengths_.at_present(doc, tf, out_dl);
  }

  ZVEC_FTS_COLD bool dl_pruned_cold(double acc_d, size_t rev,
                                    uint32_t dl) const {
    return dl_pruned(acc_d, rev, dl);
  }

  template <bool TrackMask>
  ZVEC_FTS_NOINLINE Status extract_survivors_sparse(
      uint32_t base, uint32_t words, float cutoff_lo, const FloatDlPruner &fp,
      size_t w_ess_begin, uint32_t *out_surv_count) {
    const bool fp_active = fp.active;
    const bool tf1_only = fp.tf1_only;
    const float thr_dl = fp.thr_dl_f;
    const float rem_o = fp.rem_o_f;
    const float w1 = fp.w1_f;
    const float w2 = fp.w2_f;
    const float w4 = fp.w4_f;
    const float w8 = fp.w8_f;
    const float *ZVEC_FTS_RESTRICT dl_lut = fp.dl_bound_lut;
    const uint8_t *ZVEC_FTS_RESTRICT flat_u8 = flat_u8_;
    const char *ZVEC_FTS_RESTRICT flat_u16 = flat_u16_bytes_;
    const uint16_t *ZVEC_FTS_RESTRICT win_dl = ws_->win_dl.data();
    float *ZVEC_FTS_RESTRICT ess_scores = ws_->ess_scores.data();
    uint8_t *ZVEC_FTS_RESTRICT ess_mask = ws_->ess_mask.data();
    uint64_t *ZVEC_FTS_RESTRICT touched = ws_->touched_bits.data();
    uint64_t *ZVEC_FTS_RESTRICT surv_bits = ws_->surv_bits.data();
    uint16_t *ZVEC_FTS_RESTRICT rel_to_surv = ws_->rel_to_surv.data();
    SurvHot *ZVEC_FTS_RESTRICT hot = ws_->surv_hot.data();
    SurvCold *ZVEC_FTS_RESTRICT cold = ws_->surv_cold.data();

    uint32_t surv_count = 0;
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
        uint8_t em = 0;
        if constexpr (TrackMask) {
          em = ess_mask[r];
          ess_mask[r] = 0;
        }
        if (!(es > cutoff_lo)) {
          continue;
        }
        uint32_t dl = 0;
        if (flat_u8 != nullptr) {
          const uint8_t code = flat_u8[base + r];
          if (code != UINT8_MAX) {
            dl = static_cast<uint32_t>(code - 1u);
          } else {
            uint32_t overflow_dl = 0;
            auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
            if (!st.ok()) {
              return st;
            }
            dl = overflow_dl;
          }
        } else if (flat_u16 != nullptr) {
          const uint32_t code =
              ReadU16LE(flat_u16, static_cast<size_t>(base + r));
          if (code != UINT16_MAX) {
            dl = code - 1u;
          } else {
            uint32_t overflow_dl = 0;
            auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
            if (!st.ok()) {
              return st;
            }
            dl = overflow_dl;
          }
        } else {
          dl = win_dl[r];
          if (dl == 0) {
            uint32_t overflow_dl = 0;
            auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
            if (!st.ok()) {
              return st;
            }
            dl = overflow_dl;
          }
        }
        if (fp_active && dl < kOrNormLutSize) {
          const float *row = dl_lut + static_cast<size_t>(dl) * 4;
          const float b = tf1_only ? (rem_o + w1 * row[0])
                                   : (rem_o + w1 * row[0] + w2 * row[1] +
                                      w4 * row[2] + w8 * row[3]);
          if (es + b <= thr_dl) {
            continue;
          }
        } else if (dl >= kOrNormLutSize &&
                   dl_pruned_cold(static_cast<double>(es), w_ess_begin, dl)) {
          continue;
        }
        const uint16_t s = static_cast<uint16_t>(surv_count++);
        hot[s] = {es, static_cast<uint16_t>(r),
                  dl < UINT16_MAX ? static_cast<uint16_t>(dl) : uint16_t{0}};
        cold[s] = {es, -1, UINT16_MAX, em, 0};
        rel_to_surv[r] = s;
        sbits |= uint64_t{1} << bit_idx;
      }
      surv_bits[w] = sbits;
    }
    *out_surv_count = surv_count;
    return Status::OK();
  }

  template <bool TrackMask>
  ZVEC_FTS_NOINLINE Status extract_survivors_dense(
      uint32_t base, uint32_t win_len, uint32_t words, float cutoff_lo,
      const FloatDlPruner &fp, size_t w_ess_begin, uint32_t *out_surv_count) {
    const bool fp_active = fp.active;
    const bool tf1_only = fp.tf1_only;
    const float thr_dl = fp.thr_dl_f;
    const float rem_o = fp.rem_o_f;
    const float w1 = fp.w1_f;
    const float w2 = fp.w2_f;
    const float w4 = fp.w4_f;
    const float w8 = fp.w8_f;
    const float *ZVEC_FTS_RESTRICT dl_lut = fp.dl_bound_lut;
    const uint8_t *ZVEC_FTS_RESTRICT flat_u8 = flat_u8_;
    const char *ZVEC_FTS_RESTRICT flat_u16 = flat_u16_bytes_;
    const uint16_t *ZVEC_FTS_RESTRICT win_dl = ws_->win_dl.data();
    float *ZVEC_FTS_RESTRICT ess_scores = ws_->ess_scores.data();
    uint8_t *ZVEC_FTS_RESTRICT ess_mask = ws_->ess_mask.data();
    uint64_t *ZVEC_FTS_RESTRICT surv_bits = ws_->surv_bits.data();
    uint16_t *ZVEC_FTS_RESTRICT rel_to_surv = ws_->rel_to_surv.data();
    SurvHot *ZVEC_FTS_RESTRICT hot = ws_->surv_hot.data();
    SurvCold *ZVEC_FTS_RESTRICT cold = ws_->surv_cold.data();

    std::memset(surv_bits, 0, words * sizeof(uint64_t));
    uint32_t surv_count = 0;
    for (uint32_t r = 0; r < win_len; ++r) {
      const float es = ess_scores[r];
      if (es == 0.0f) {
        continue;
      }
      ess_scores[r] = 0.0f;
      uint8_t em = 0;
      if constexpr (TrackMask) {
        em = ess_mask[r];
        ess_mask[r] = 0;
      }
      if (!(es > cutoff_lo)) {
        continue;
      }
      uint32_t dl = 0;
      if (flat_u8 != nullptr) {
        const uint8_t code = flat_u8[base + r];
        if (code != UINT8_MAX) {
          dl = static_cast<uint32_t>(code - 1u);
        } else {
          uint32_t overflow_dl = 0;
          auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
          if (!st.ok()) {
            return st;
          }
          dl = overflow_dl;
        }
      } else if (flat_u16 != nullptr) {
        const uint32_t code =
            ReadU16LE(flat_u16, static_cast<size_t>(base + r));
        if (code != UINT16_MAX) {
          dl = code - 1u;
        } else {
          uint32_t overflow_dl = 0;
          auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
          if (!st.ok()) {
            return st;
          }
          dl = overflow_dl;
        }
      } else {
        dl = win_dl[r];
        if (dl == 0) {
          uint32_t overflow_dl = 0;
          auto st = read_overflow_dl_cold(base + r, 1u, &overflow_dl);
          if (!st.ok()) {
            return st;
          }
          dl = overflow_dl;
        }
      }
      if (fp_active && dl < kOrNormLutSize) {
        const float *row = dl_lut + static_cast<size_t>(dl) * 4;
        const float b = tf1_only ? (rem_o + w1 * row[0])
                                 : (rem_o + w1 * row[0] + w2 * row[1] +
                                    w4 * row[2] + w8 * row[3]);
        if (es + b <= thr_dl) {
          continue;
        }
      } else if (dl >= kOrNormLutSize &&
                 dl_pruned_cold(static_cast<double>(es), w_ess_begin, dl)) {
        continue;
      }
      const uint16_t s = static_cast<uint16_t>(surv_count++);
      hot[s] = {es, static_cast<uint16_t>(r),
                dl < UINT16_MAX ? static_cast<uint16_t>(dl) : uint16_t{0}};
      cold[s] = {es, -1, UINT16_MAX, em, 0};
      rel_to_surv[r] = s;
      surv_bits[r >> 6] |= uint64_t{1} << (r & 63);
    }
    std::memset(ws_->touched_bits.data(), 0, words * sizeof(uint64_t));
    *out_surv_count = surv_count;
    return Status::OK();
  }

  // Portable 4-way unrolled intersection directly against ws_->rel_to_surv
  // (zero shifts / zero x86 %cl serialization; directly outputs survivor slot
  // index).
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

  template <bool ActiveDl>
  ZVEC_FTS_NOINLINE uint32_t compact_survivors(uint32_t alive, uint32_t base,
                                               const FloatDlPruner &fp,
                                               size_t rev) {
    const bool tf1_only = fp.tf1_only;
    const float blind = fp.blind_cut_f;
    const float thr_dl = fp.thr_dl_f;
    const float rem_o = fp.rem_o_f;
    const float w1 = fp.w1_f;
    const float w2 = fp.w2_f;
    const float w4 = fp.w4_f;
    const float w8 = fp.w8_f;
    const float *ZVEC_FTS_RESTRICT dl_lut = fp.dl_bound_lut;
    SurvHot *ZVEC_FTS_RESTRICT hot = ws_->surv_hot.data();
    SurvCold *ZVEC_FTS_RESTRICT cold = ws_->surv_cold.data();
    uint64_t *ZVEC_FTS_RESTRICT surv_bits = ws_->surv_bits.data();
    uint16_t *ZVEC_FTS_RESTRICT rel_to_surv = ws_->rel_to_surv.data();

    uint32_t new_alive = 0;
    for (uint32_t i = 0; i < alive; ++i) {
      const SurvHot h = hot[i];
      const float acc = h.acc;
      bool pruned = (acc <= blind);
      if (!pruned) {
        if constexpr (ActiveDl) {
          const uint32_t dl16 = h.dl16;
          if (dl16 != 0 && dl16 < kOrNormLutSize) {
            const float *row = dl_lut + static_cast<size_t>(dl16) * 4;
            const float b = tf1_only ? (rem_o + w1 * row[0])
                                     : (rem_o + w1 * row[0] + w2 * row[1] +
                                        w4 * row[2] + w8 * row[3]);
            pruned = (acc + b <= thr_dl);
          } else {
            uint32_t dl = dl16;
            if (dl == 0) {
              uint32_t overflow_dl = 0;
              (void)read_overflow_dl_cold(base + h.rel, 1u, &overflow_dl);
              dl = overflow_dl;
            }
            pruned =
                dl != 0 && dl_pruned_cold(static_cast<double>(acc), rev, dl);
          }
        }
      }
      if (pruned) {
        surv_bits[h.rel >> 6] &= ~(uint64_t{1} << (h.rel & 63));
        rel_to_surv[h.rel] = kNoSurv;
        continue;
      }
      if (new_alive != i) {
        hot[new_alive] = h;
        cold[new_alive] = cold[i];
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
    SurvHot *ZVEC_FTS_RESTRICT hot = ws_->surv_hot.data();
    SurvCold *ZVEC_FTS_RESTRICT cold = ws_->surv_cold.data();
    NeHit *ZVEC_FTS_RESTRICT ne_inline = ws_->ne_hits_inline.data();
    const bool unit_tf = c.loaded_tf_width == 0;
    const float cw = c.weight;
    const uint32_t orig_idx = c.orig_idx;
    const uint16_t orig16 = static_cast<uint16_t>(orig_idx);
    uint32_t hcount = ne_hit_count_;

    for (uint32_t h = 0; h < nhits; ++h) {
      const uint16_t s = hit_surv[h];
      const uint32_t tf = unit_tf ? 1u : tfs[hit_pos[h]];
      uint32_t dl = hot[s].dl16;
      if (dl == 0) {
        uint32_t overflow_dl = 0;
        auto st = read_overflow_dl_cold(base + hot[s].rel, tf, &overflow_dl);
        if (!st.ok()) {
          ne_hit_count_ = hcount;
          return st;
        }
        dl = overflow_dl;
      } else if (tf > dl) {
        ne_hit_count_ = hcount;
        return Corrupt();
      }
      const float sc = score_one_fast(cw, tf, dl);
      const int32_t hidx = static_cast<int32_t>(hcount++);
      const NeHit nh{cold[s].hit_head, orig_idx, sc};
      if (static_cast<uint32_t>(hidx) < kOrInlineNeHits) {
        ne_inline[hidx] = nh;
      } else {
        ne_hits_overflow_.push_back(nh);
      }
      cold[s].hit_head = hidx;
      if (orig16 < cold[s].min_ne) {
        cold[s].min_ne = orig16;
      }
      hot[s].acc = AddFloatExact(hot[s].acc, sc);
    }
    ne_hit_count_ = hcount;
    return Status::OK();
  }

  // --------------------------------------------------------------------------
  // Posting/skip access, runtime bound learning, and seeking.
  // --------------------------------------------------------------------------

  uint16_t publish_term_norm_from_blocks(const OrClause &c) const {
    if (!can_use_or_blocks_ || !can_use_or_terms_ ||
        c.meta->posting_tag != format::PostingTag::kPacked ||
        c.block_count == 0 || c.block_count > 8192 ||
        c.first_skip > or_block_count_ ||
        c.block_count > or_block_count_ - c.first_skip) {
      return kBf16Unknown;
    }
    if (or_block_norms_[c.first_skip].load(std::memory_order_relaxed) ==
        kBf16Unknown) {
      return kBf16Unknown;
    }
    uint16_t max_code = kBf16Zero;
    for (uint64_t j = 0; j < c.block_count; ++j) {
      const uint16_t code =
          or_block_norms_[c.first_skip + j].load(std::memory_order_relaxed);
      if (code == kBf16Unknown || code == kBf16Inf) {
        return kBf16Unknown;
      }
      if (code != kBf16Zero && (max_code == kBf16Zero || code > max_code)) {
        max_code = code;
      }
    }
    const size_t slot =
        static_cast<size_t>(c.term_ordinal) & (or_term_slots_ - 1);
    const uint64_t entry = ((c.term_ordinal + 1) << 16) | max_code;
    or_term_norms_[slot].store(entry, std::memory_order_relaxed);
    return max_code;
  }

  ZVEC_FTS_ALWAYS_INLINE float block_upper(const OrClause &c, uint64_t ordinal,
                                           float persisted_max) const {
    if (verified_persisted_ && c.source_weight > 0.0f) {
      const float verified =
          RescaleVerifiedBound(persisted_max, c.source_weight, c.weight);
      if (std::isfinite(verified)) {
        return std::min(c.term_upper, verified);
      }
    }
    if (can_use_or_blocks_ &&
        c.meta->posting_tag == format::PostingTag::kPacked &&
        c.first_skip + ordinal < or_block_count_) {
      const uint16_t code = or_block_norms_[c.first_skip + ordinal].load(
          std::memory_order_relaxed);
      if (code != kBf16Unknown && code != kBf16Inf) {
        const float bound = c.weight * DecodeUpperBf16(code);
        if (std::isfinite(bound)) {
          return std::min(c.term_upper, bound);
        }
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
      const uint64_t off = meta.skips.offset + ordinal * c.skip_bytes;
      if (format::ValidRange(off, c.skip_bytes, flat_skips_size_)) {
        format::PostingSkipEnd decoded{};
        if (!DecodeSkipInline(
                std::string_view(
                    reinterpret_cast<const char *>(flat_skips_ + off),
                    c.skip_bytes),
                c.skip_bytes == format::kWidePostingSkipBytes, &decoded)) {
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
    const uint64_t off = meta.skips.offset + ordinal * c.skip_bytes;
    auto bytes = c.skips.read(off, c.skip_bytes);
    if (!bytes) {
      return bytes.error();
    }
    format::PostingSkipEnd decoded{};
    if (!DecodeSkipInline(*bytes, c.skip_bytes == format::kWidePostingSkipBytes,
                          &decoded)) {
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

  void learn_block_bound_from_tfs(OrClause &c, size_t slot_idx) {
    const bool need_exact_tf =
        !can_use_or_max_tf_ ||
        (or_block_max_tf_[slot_idx].load(std::memory_order_relaxed) &
         kMaxTfExactBit) == 0;
    if (!need_exact_tf) {
      return;
    }
    uint32_t max_tf = 1;
    for (uint32_t i = 0; i < c.block.count; ++i) {
      if (c.block.tfs[i] > max_tf) {
        max_tf = c.block.tfs[i];
      }
    }
    if (can_use_or_max_tf_) {
      TightenMaxTfSlot(or_block_max_tf_[slot_idx], EncodeMaxTf(max_tf, true));
    }
    uint32_t min_dl = max_tf;
    uint32_t dense_min = 0;
    if (lengths_.try_min_length_dense(c.block.docs.data(), c.block.count,
                                      &dense_min) &&
        dense_min > min_dl) {
      min_dl = dense_min;
    }
    TightenBf16Slot(or_block_norms_[slot_idx],
                    SafeTfDlBoundCode(max_tf, min_dl, params_, avg_dl_));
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
    if (can_use_or_blocks_ &&
        c.meta->posting_tag == format::PostingTag::kPacked &&
        c.first_skip + c.loaded_block < or_block_count_) {
      learn_block_bound_from_tfs(
          c, static_cast<size_t>(c.first_skip + c.loaded_block));
      c.loaded_block_upper =
          block_upper(c, c.loaded_block, c.loaded_skip_end.max_score);
    }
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
      c.block_scored_count = 0;
      c.block_max_norm = 0.0f;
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
      c.block_scored_count = 0;
      c.block_max_norm = 0.0f;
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
    c.block_scored_count = 0;
    c.block_max_norm = 0.0f;
    c.probe_valid = true;
    c.probe_eof = false;
    c.probe_ordinal = ordinal;
    c.probe_min_doc = ordinal == 0 ? 0 : previous_last + 1;
    c.probe_last_doc = found.last_doc;
    c.probe_skip = found;

    if (can_use_or_blocks_ && c.first_skip + ordinal < or_block_count_) {
      const size_t slot_idx = static_cast<size_t>(c.first_skip + ordinal);
      auto &slot = or_block_norms_[slot_idx];
      if (tf_width == 0) {
        if (can_use_or_max_tf_ &&
            (or_block_max_tf_[slot_idx].load(std::memory_order_relaxed) &
             kMaxTfExactBit) == 0) {
          TightenMaxTfSlot(or_block_max_tf_[slot_idx], EncodeMaxTf(1, true));
        }
        if (slot.load(std::memory_order_relaxed) == kBf16Unknown) {
          uint32_t min_dl = 0;
          if (lengths_.try_min_length_dense(c.block.docs.data(), c.block.count,
                                            &min_dl)) {
            TightenBf16Slot(slot, EncodeUpperBf16(BM25Scorer::score_tf_norm(
                                      1, min_dl, params_, avg_dl_)));
          } else {
            TightenBf16Slot(slot, unit_tf_bound_code_);
          }
        }
      } else if (tfs_decoded) {
        learn_block_bound_from_tfs(c, slot_idx);
      } else if (tf_width <= 20) {
        const uint32_t tf_cap = uint32_t{1} << tf_width;
        if (can_use_or_max_tf_ &&
            or_block_max_tf_[slot_idx].load(std::memory_order_relaxed) ==
                kMaxTfUnknown) {
          TightenMaxTfSlot(or_block_max_tf_[slot_idx],
                           EncodeMaxTf(tf_cap, false));
        }
        if (slot.load(std::memory_order_relaxed) == kBf16Unknown) {
          uint32_t min_dl = tf_cap;
          uint32_t dense_min = 0;
          if (lengths_.try_min_length_dense(c.block.docs.data(), c.block.count,
                                            &dense_min) &&
              dense_min > min_dl) {
            min_dl = dense_min;
          }
          TightenBf16Slot(slot,
                          SafeTfDlBoundCode(tf_cap, min_dl, params_, avg_dl_));
        }
      }
    }
    c.loaded_block_upper = block_upper(c, ordinal, found.max_score);
    return Status::OK();
  }

  // Peek the first doc of an unloaded packed block in mmap mode (4 bytes) so
  // Batch NE can skip blocks with no survivors in [first_doc, last_doc].
  bool try_peek_first_doc(OrClause &c, uint64_t ord, uint32_t last_doc,
                          uint32_t *out_first) {
    if (flat_postings_ == nullptr ||
        c.meta->posting_tag != format::PostingTag::kPacked ||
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
    if (!format::ValidRange(post_off, 4, flat_postings_size_)) {
      return false;
    }
    const uint32_t first = ReadU32LE(flat_postings_ + post_off);
    if (first > last_doc) {
      return false;  // Let load_block handle corrupt blocks.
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

  ZVEC_FTS_ALWAYS_INLINE bool is_block_validated_cached(uint64_t slot) const {
    return (or_block_validated_[slot >> 6].load(std::memory_order_relaxed) &
            (uint64_t{1} << (slot & 63u))) != 0;
  }

  ZVEC_FTS_ALWAYS_INLINE void mark_block_validated_cached(uint64_t slot) const {
    or_block_validated_[slot >> 6].fetch_or(uint64_t{1} << (slot & 63u),
                                            std::memory_order_relaxed);
  }

  ZVEC_FTS_ALWAYS_INLINE void mark_block_validated(OrClause &c,
                                                   uint64_t ord) const {
    if (ord == c.validated_prefix) {
      ++c.validated_prefix;
    }
    if (can_use_or_validated_ &&
        c.meta->posting_tag == format::PostingTag::kPacked &&
        c.first_skip + ord < or_block_count_) {
      mark_block_validated_cached(c.first_skip + ord);
    }
  }

  ZVEC_FTS_ALWAYS_INLINE void record_block_scored(OrClause &c, uint32_t start,
                                                  uint32_t cnt,
                                                  float batch_max_norm) {
    if (start == 0) {
      c.block_scored_count = cnt;
      c.block_max_norm = batch_max_norm;
    } else if (start == c.block_scored_count) {
      c.block_scored_count += cnt;
      if (batch_max_norm > c.block_max_norm) {
        c.block_max_norm = batch_max_norm;
      }
    } else {
      c.block_scored_count = 0;
      return;
    }
    if (c.block_scored_count == c.block.count) {
      mark_block_validated(c, c.loaded_block);
      if (can_use_or_blocks_ &&
          c.meta->posting_tag == format::PostingTag::kPacked &&
          c.first_skip + c.loaded_block < or_block_count_) {
        TightenBf16Slot(or_block_norms_[c.first_skip + c.loaded_block],
                        EncodeUpperBf16(c.block_max_norm));
      } else if (can_use_or_terms_ &&
                 (c.meta->posting_tag == format::PostingTag::kVarint ||
                  c.meta->posting_tag == format::PostingTag::kInline)) {
        const uint16_t code = EncodeUpperBf16(c.block_max_norm);
        if (code != kBf16Inf) {
          const size_t slot =
              static_cast<size_t>(c.term_ordinal) & (or_term_slots_ - 1);
          or_term_norms_[slot].store(((c.term_ordinal + 1) << 16) | code,
                                     std::memory_order_relaxed);
        }
      }
    }
  }

  ZVEC_FTS_ALWAYS_INLINE float strict_block_upper(const OrClause &c,
                                                  uint64_t ord, float pmax,
                                                  uint8_t *blk_tf) const {
    if (can_use_or_max_tf_ && c.first_skip + ord < or_block_count_) {
      const uint8_t raw =
          or_block_max_tf_[c.first_skip + ord].load(std::memory_order_relaxed) &
          kMaxTfMask;
      *blk_tf = raw == kMaxTfUnknown ? kMaxTfUnbounded : raw;
    } else {
      *blk_tf = kMaxTfUnbounded;
    }
    if (verified_persisted_ && c.source_weight > 0.0f) {
      const float v = RescaleVerifiedBound(pmax, c.source_weight, c.weight);
      return std::isfinite(v) ? v : -1.0f;
    }
    if (can_use_or_blocks_ && c.first_skip + ord < or_block_count_) {
      const uint16_t code =
          or_block_norms_[c.first_skip + ord].load(std::memory_order_relaxed);
      if (code != kBf16Unknown && code != kBf16Inf) {
        const float b = c.weight * DecodeUpperBf16(code);
        return std::isfinite(b) ? b : -1.0f;
      }
    }
    return -1.0f;
  }

  Result<float> window_upper_and_tf(OrClause &c, uint64_t ord0, uint32_t last0,
                                    float pmax0, uint32_t end,
                                    uint8_t *out_max_tf) {
    *out_max_tf = kMaxTfUnbounded;
    if (c.meta->posting_tag == format::PostingTag::kInline) {
      if (c.meta->inline_tf > 0 && c.meta->inline_tf < kMaxTfUnbounded) {
        *out_max_tf = static_cast<uint8_t>(c.meta->inline_tf);
      }
      return c.term_upper;
    }
    if (!finite_bounds_ || c.meta->posting_tag != format::PostingTag::kPacked ||
        (!verified_persisted_ && !can_use_or_blocks_)) {
      return c.term_upper;
    }
    uint8_t w_tf = 1;
    uint8_t b_tf = kMaxTfUnbounded;
    float max_b = strict_block_upper(c, ord0, pmax0, &b_tf);
    if (max_b < 0.0f) {
      return c.term_upper;
    }
    if (b_tf > w_tf) {
      w_tf = b_tf;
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
      const float b = strict_block_upper(c, ord, rec.max_score, &b_tf);
      if (b < 0.0f) {
        return c.term_upper;
      }
      if (b > max_b) {
        max_b = b;
      }
      if (b_tf > w_tf) {
        w_tf = b_tf;
      }
      last = rec.last_doc;
    }
    *out_max_tf = w_tf;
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
    // A straddling block skipped (or stopped early) in [base, end) still holds
    // documents >= end that must remain visible to subsequent windows.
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
    if (c.meta->posting_tag == format::PostingTag::kPacked) {
      (void)publish_term_norm_from_blocks(c);
    }
    return Status::OK();
  }

  Status validate_block_lengths(const uint32_t *docs, const uint32_t *tfs,
                                bool unit_tf, uint32_t cnt) {
    if (cnt == 0) {
      return Status::OK();
    }
    if (flat_u8_ != nullptr || flat_u16_bytes_ != nullptr) {
      const bool is_u8 = flat_u8_ != nullptr;
      const uint32_t overflow_code = is_u8 ? UINT8_MAX : UINT16_MAX;
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t doc = docs[k];
        const uint32_t tf = unit_tf ? 1u : tfs[k];
        const uint32_t code = is_u8 ? static_cast<uint32_t>(flat_u8_[doc])
                                    : ReadU16LE(flat_u16_bytes_, doc);
        if (code == 0) {
          return Corrupt();
        }
        if (code == overflow_code) {
          uint32_t dl = 0;
          auto st = lengths_.at_present(doc, tf, &dl);
          if (!st.ok()) {
            return st;
          }
        } else if (tf > code - 1u) {
          return Corrupt();
        }
      }
      return Status::OK();
    }
    return unit_tf ? lengths_.at_batch_unit_tf(docs, cnt, batch_lengths_.data())
                   : lengths_.at_batch(docs, tfs, cnt, batch_lengths_.data());
  }

  ZVEC_FTS_NOINLINE Status validate_unvalidated_blocks() {
    for (size_t i = 0; i < clause_count_; ++i) {
      OrClause &c = active_[i];
      if (c.meta->posting_tag == format::PostingTag::kInline) {
        if (c.validated_prefix == 0) {
          uint32_t dl = 0;
          auto st =
              lengths_.at_present(c.meta->inline_doc, c.meta->inline_tf, &dl);
          if (!st.ok()) {
            return st;
          }
          c.validated_prefix = 1;
        }
        continue;
      }
      if (c.validated_prefix >= c.block_count) {
        continue;
      }
      const bool is_packed = c.meta->posting_tag == format::PostingTag::kPacked;
      const bool use_bitmap = is_packed && can_use_or_validated_;
      for (uint64_t ord = c.validated_prefix; ord < c.block_count; ++ord) {
        if (use_bitmap && c.first_skip + ord < or_block_count_) {
          const uint64_t slot = c.first_skip + ord;
          if ((slot & 63u) == 0 && ord + 64 <= c.block_count &&
              slot + 64 <= or_block_count_ &&
              or_block_validated_[slot >> 6].load(std::memory_order_relaxed) ==
                  ~uint64_t{0}) {
            ord += 63;
            continue;
          }
          if (is_block_validated_cached(slot)) {
            continue;
          }
        }
        if (c.loaded_block == ord) {
          if (c.block_scored_count < c.block.count) {
            if (c.loaded_tf_width != 0) {
              auto st = ensure_tfs(c);
              if (!st.ok()) {
                return st;
              }
            }
            auto st =
                validate_block_lengths(c.block.docs.data(), c.block.tfs.data(),
                                       c.loaded_tf_width == 0, c.block.count);
            if (!st.ok()) {
              return st;
            }
          }
        } else {
          auto st = load_block(c, ord, /*need_tfs=*/true);
          if (!st.ok()) {
            return st;
          }
          st = validate_block_lengths(c.block.docs.data(), c.block.tfs.data(),
                                      c.loaded_tf_width == 0, c.block.count);
          if (!st.ok()) {
            return st;
          }
        }
        if (use_bitmap && c.first_skip + ord < or_block_count_) {
          mark_block_validated_cached(c.first_skip + ord);
        }
      }
      c.validated_prefix = c.block_count;
    }
    return Status::OK();
  }

  // Fast direct merge for sparse / low-DF queries (<= 256 total postings):
  // avoids initializing window buffers and scanning empty windows across large
  // row domains, while preserving exact orig_idx FP32 addition order.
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
          sum = AddFloatExact(sum, score_one_fast(c.weight, tf, dl));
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

  // --------------------------------------------------------------------------
  // Single-clause evaluation.
  // --------------------------------------------------------------------------

  Status run_single_clause(FtsTopK &topk) {
    OrClause &ess = active_[0];
    if (finite_bounds_ && thr_d_ > 0.0 &&
        static_cast<double>(ess.term_upper) <= thr_d_) {
      if (!verified_persisted_) {
        return validate_unvalidated_blocks();
      }
      return Status::OK();
    }
    for (uint64_t ord = 0; ord < ess.block_count; ++ord) {
      if (finite_bounds_ && threshold_ > 0.0f &&
          ess.meta->posting_tag == format::PostingTag::kPacked) {
        if (can_use_or_blocks_ && ess.first_skip + ord < or_block_count_) {
          const uint16_t code = or_block_norms_[ess.first_skip + ord].load(
              std::memory_order_relaxed);
          if (code != kBf16Unknown && code != kBf16Inf &&
              ess.weight * DecodeUpperBf16(code) <= threshold_) {
            continue;
          }
        } else if (verified_persisted_ && ess.source_weight > 0.0f) {
          format::PostingSkipEnd rec{};
          auto status = read_skip_at(ess, ord, &rec);
          if (!status.ok()) {
            return status;
          }
          if (RescaleVerifiedBound(rec.max_score, ess.source_weight,
                                   ess.weight) <= threshold_) {
            continue;
          }
        }
      }
      auto status = load_block(ess, ord, /*need_tfs=*/true);
      if (!status.ok()) {
        return status;
      }
      const uint32_t count = ess.block.count;
      const uint32_t *docs = ess.block.docs.data();
      float batch_max_norm = 0.0f;
      status = score_slice_arrays(
          ess.weight, docs, ess.block.tfs.data(), ess.loaded_tf_width == 0,
          count, batch_lengths_.data(), batch_scores_.data(), &batch_max_norm);
      if (!status.ok()) {
        return status;
      }
      ess.block_scored_count = count;
      mark_block_validated(ess, ord);
      if (can_use_or_blocks_ &&
          ess.meta->posting_tag == format::PostingTag::kPacked &&
          ess.first_skip + ord < or_block_count_) {
        TightenBf16Slot(or_block_norms_[ess.first_skip + ord],
                        EncodeUpperBf16(batch_max_norm));
      } else if (can_use_or_terms_ &&
                 (ess.meta->posting_tag == format::PostingTag::kVarint ||
                  ess.meta->posting_tag == format::PostingTag::kInline)) {
        const uint16_t code = EncodeUpperBf16(batch_max_norm);
        if (code != kBf16Inf) {
          const size_t slot =
              static_cast<size_t>(ess.term_ordinal) & (or_term_slots_ - 1);
          or_term_norms_[slot].store(((ess.term_ordinal + 1) << 16) | code,
                                     std::memory_order_relaxed);
        }
      }
      for (uint32_t k = 0; k < count; ++k) {
        if (batch_scores_[k] > threshold_ &&
            topk.add(docs[k], batch_scores_[k])) {
          threshold_ = topk.threshold();
          if (finite_bounds_ && ess.term_upper <= threshold_) {
            if (!verified_persisted_) {
              return validate_unvalidated_blocks();
            }
            return Status::OK();
          }
        }
      }
    }
    if (!verified_persisted_) {
      auto st = validate_unvalidated_blocks();
      if (!st.ok()) {
        return st;
      }
    }
    if (ess.meta->posting_tag == format::PostingTag::kPacked) {
      (void)publish_term_norm_from_blocks(ess);
    }
    return Status::OK();
  }

  // --------------------------------------------------------------------------
  // Survivor helpers, exact recheck, and point-probe fallback.
  // --------------------------------------------------------------------------

  ZVEC_FTS_ALWAYS_INLINE void push_ne_hit(uint16_t s, uint32_t orig_idx,
                                          float sc) {
    const int32_t hidx = static_cast<int32_t>(ne_hit_count_++);
    const NeHit h{ws_->surv_cold[s].hit_head, orig_idx, sc};
    if (static_cast<uint32_t>(hidx) < kOrInlineNeHits) {
      ws_->ne_hits_inline[hidx] = h;
    } else {
      ne_hits_overflow_.push_back(h);
    }
    ws_->surv_cold[s].hit_head = hidx;
    if (orig_idx < ws_->surv_cold[s].min_ne) {
      ws_->surv_cold[s].min_ne = static_cast<uint16_t>(orig_idx);
    }
  }

  ZVEC_FTS_ALWAYS_INLINE const NeHit &get_ne_hit(int32_t hidx) const {
    return static_cast<uint32_t>(hidx) < kOrInlineNeHits
               ? ws_->ne_hits_inline[hidx]
               : ne_hits_overflow_[static_cast<uint32_t>(hidx) -
                                   kOrInlineNeHits];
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

  ZVEC_FTS_ALWAYS_INLINE float sum_exact_score(uint64_t mask) const {
    float exact = 0.0f;
    if (use_bitmask_) {
      while (mask != 0) {
        const unsigned idx = static_cast<unsigned>(ailego_ctz64(mask));
        exact += matched_scores_[idx];
        mask &= mask - 1;
      }
    } else {
      for (size_t i = 0; i < clause_count_; ++i) {
        if (matched_gen_[i] == gen_epoch_) {
          exact += matched_scores_[i];
        }
      }
    }
    return exact;
  }

  ZVEC_FTS_NOINLINE Status recheck_ess_clause(OrClause &c, uint64_t start_ord,
                                              uint32_t doc, uint32_t dl,
                                              bool *hit, float *out_score) {
    *hit = false;
    if (start_ord >= c.block_count) {
      return Status::OK();
    }
    if (c.loaded_block != UINT64_MAX && c.loaded_block < c.block_count &&
        doc >= c.block.docs[0] && doc <= c.loaded_last_doc) {
      const uint32_t idx =
          FindFirstGeInline(c.block.docs.data(), c.block.count, doc, 0);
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
        *out_score = score_one_fast(c.weight, tf, dl);
        *hit = true;
      }
      return Status::OK();
    }
    if (c.meta->posting_tag != format::PostingTag::kPacked) {
      return Status::OK();
    }
    c.rewound = true;
    c.probe_valid = false;
    c.probe_eof = false;
    uint64_t lo = start_ord;
    if (c.loaded_block != UINT64_MAX && c.loaded_block >= start_ord &&
        c.loaded_block < c.block_count && doc > c.loaded_last_doc) {
      lo = c.loaded_block + 1;
    }
    uint64_t hi = c.block_count;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      format::PostingSkipEnd rec{};
      auto status = read_skip_at(c, mid, &rec);
      if (!status.ok()) {
        return status;
      }
      if (rec.last_doc < doc) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo >= c.block_count) {
      return Status::OK();
    }
    auto status = load_block(c, lo, false);
    if (!status.ok()) {
      return status;
    }
    if (doc >= c.block.docs[0]) {
      const uint32_t idx =
          FindFirstGeInline(c.block.docs.data(), c.block.count, doc, 0);
      if (idx < c.block.count && c.block.docs[idx] == doc) {
        uint32_t tf = 1;
        if (c.loaded_tf_width != 0) {
          status = ensure_tfs(c);
          if (!status.ok()) {
            return status;
          }
          tf = c.block.tfs[idx];
        }
        if (tf > dl) {
          return Corrupt();
        }
        *out_score = score_one_fast(c.weight, tf, dl);
        *hit = true;
      }
    }
    return Status::OK();
  }

  Status probe_ne_into_survivor(uint16_t s, uint32_t doc, size_t start_rev,
                                bool *rejected) {
    *rejected = false;
    uint32_t dl = ws_->surv_hot[s].dl16;
    if (dl == 0) {
      auto st = lengths_.at_present(doc, 1u, &dl);
      if (!st.ok()) {
        return st;
      }
    }
    double acc_double = static_cast<double>(ws_->surv_hot[s].acc);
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
          if (dl_pruned(acc_double, rev, dl)) {
            *rejected = true;
            return Status::OK();
          }
          continue;
        }
        if (finite_bounds_) {
          const float cb = block_upper(c, c_ord, c_pmax);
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
          push_ne_hit(s, c.orig_idx, sc);
          acc_double += static_cast<double>(sc);
        }
      } else {
        c.pos = 0;
        c.cur_doc = c.block.docs[0];
      }
      if (dl_pruned(acc_double, rev, dl)) {
        *rejected = true;
        return Status::OK();
      }
    }
    ws_->surv_hot[s].acc = static_cast<float>(acc_double);
    return Status::OK();
  }

  // --------------------------------------------------------------------------
  // Multi-clause windowed MaxScore stages (cleanly factored).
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
      uint8_t w_tf = kMaxTfUnbounded;
      auto wu = window_upper_and_tf(c, ord0, last0, pmax0, end, &w_tf);
      if (!wu) {
        return wu.error();
      }
      win_clauses_[win_count++] = {i, *wu, w_tf};
      total_win_upper += static_cast<double>(*wu);
    }

    if (win_count == 0 || (finite_bounds_ && thr_d_ > 0.0 &&
                           total_win_upper * safety_mul_ <= thr_d_)) {
      *out_wc = 0;
      *out_ess_begin = 0;
      return Status::OK();
    }

    // Insertion-sort present window clauses by ascending window upper bound.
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
    rem_tf1_w_[0] = 0.0;
    rem_tf2_w_[0] = 0.0;
    rem_tf4_w_[0] = 0.0;
    rem_tf8_w_[0] = 0.0;
    rem_other_u_[0] = 0.0;
    for (size_t i = 0; i < win_count; ++i) {
      psum += static_cast<double>(win_clauses_[i].upper);
      win_prefix_[i] = psum;
      rem_tf1_w_[i + 1] = rem_tf1_w_[i];
      rem_tf2_w_[i + 1] = rem_tf2_w_[i];
      rem_tf4_w_[i + 1] = rem_tf4_w_[i];
      rem_tf8_w_[i + 1] = rem_tf8_w_[i];
      rem_other_u_[i + 1] = rem_other_u_[i];
      const uint8_t mtf = win_clauses_[i].max_tf;
      const float w = active_[win_clauses_[i].idx].weight;
      if (mtf == 1 && std::isfinite(w)) {
        rem_tf1_w_[i + 1] += static_cast<double>(w);
      } else if (mtf == 2 && std::isfinite(w)) {
        rem_tf2_w_[i + 1] += static_cast<double>(w);
      } else if ((mtf == 3 || mtf == 4) && std::isfinite(w)) {
        rem_tf4_w_[i + 1] += static_cast<double>(w);
      } else if (mtf >= 5 && mtf <= 8 && std::isfinite(w)) {
        rem_tf8_w_[i + 1] += static_cast<double>(w);
      } else {
        rem_other_u_[i + 1] += static_cast<double>(win_clauses_[i].upper);
      }
    }

    size_t w_ess_begin = 0;
    if (finite_bounds_ && thr_d_ > 0.0) {
      while (w_ess_begin < win_count &&
             win_prefix_[w_ess_begin] * safety_mul_ <= thr_d_) {
        ++w_ess_begin;
      }
    }
    *out_wc = win_count;
    *out_ess_begin = w_ess_begin;
    return Status::OK();
  }

  Status eval_single_essential(uint32_t base, uint32_t end, uint32_t words,
                               size_t win_count, size_t w_ess_begin,
                               const FloatDlPruner &init_fp, float cutoff_lo,
                               FtsTopK &topk, uint32_t *out_surv_count,
                               uint32_t *out_max_ess_orig,
                               bool *out_track_ess_mask) {
    const double win_non_ess_sum =
        w_ess_begin > 0 ? win_prefix_[w_ess_begin - 1] : 0.0;
    const uint32_t e_idx = win_clauses_[win_count - 1].idx;
    ess_idx_[0] = e_idx;
    OrClause &ess = active_[e_idx];
    *out_max_ess_orig = ess.orig_idx;
    *out_track_ess_mask = (w_ess_begin > 0);
    auto status = ensure_positioned(ess, base);
    if (!status.ok()) {
      return status;
    }
    ess_start_ord_[0] = ess.eof ? ess.block_count : ess.loaded_block;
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
      if (ess.loaded_tf_width != 0) {
        status = ensure_tfs(ess);
        if (!status.ok()) {
          return status;
        }
      }
      const uint32_t start = ess.pos;
      const uint32_t *all_docs = ess.block.docs.data();
      uint32_t stop = ess.block.count;
      if (ess.loaded_last_doc >= end) {
        stop = FindFirstGeInline(all_docs, ess.block.count, end, start);
      }
      const uint32_t cnt = stop - start;
      const uint32_t *docs = all_docs + start;
      float batch_max_norm = 0.0f;
      status = score_slice_arrays(
          ess.weight, docs, ess.block.tfs.data() + start,
          ess.loaded_tf_width == 0, cnt, batch_lengths_.data(),
          batch_scores_.data(), &batch_max_norm);
      if (!status.ok()) {
        return status;
      }
      record_block_scored(ess, start, cnt, batch_max_norm);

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
        for (uint32_t k = 0; k < cnt; ++k) {
          const float es = batch_scores_[k];
          if (!(es > cutoff_lo)) {
            continue;
          }
          const uint32_t dl = batch_lengths_[k];
          if (init_fp.active && dl < kOrNormLutSize) {
            if (es + init_fp.eval_bound(dl) <= init_fp.thr_dl_f) {
              continue;
            }
          } else if (dl >= kOrNormLutSize &&
                     dl_pruned(static_cast<double>(es), w_ess_begin, dl)) {
            continue;
          }
          const uint32_t r = docs[k] - base;
          const uint16_t s = static_cast<uint16_t>(surv_count++);
          ws_->surv_hot[s] = {
              es, static_cast<uint16_t>(r),
              dl < UINT16_MAX ? static_cast<uint16_t>(dl) : uint16_t{0}};
          ws_->surv_cold[s] = {es, -1, UINT16_MAX, 1u, 0};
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
                              size_t w_ess_begin, const FloatDlPruner &init_fp,
                              float cutoff_lo, FtsTopK &topk,
                              uint32_t *out_surv_count,
                              uint32_t *out_max_ess_orig,
                              bool *out_track_ess_mask) {
    const double win_non_ess_sum =
        w_ess_begin > 0 ? win_prefix_[w_ess_begin - 1] : 0.0;
    const size_t ess_count = win_count - w_ess_begin;
    double total_ess_win_upper = 0.0;
    for (size_t e = 0; e < ess_count; ++e) {
      ess_idx_[e] = win_clauses_[w_ess_begin + e].idx;
      total_ess_win_upper +=
          static_cast<double>(win_clauses_[w_ess_begin + e].upper);
    }
    // Sort essential clauses by orig_idx ascending -> 0-ULP FP32 sum order!
    for (size_t i = 1; i < ess_count; ++i) {
      const uint32_t key = ess_idx_[i];
      size_t j = i;
      while (j > 0 && ess_idx_[j - 1] > key) {
        ess_idx_[j] = ess_idx_[j - 1];
        --j;
      }
      ess_idx_[j] = key;
    }
    *out_max_ess_orig = active_[ess_idx_[ess_count - 1]].orig_idx;
    const bool track_ess_mask = w_ess_begin > 0 && ess_count <= 8;
    *out_track_ess_mask = track_ess_mask;

    uint32_t ess_postings = 0;
    for (size_t e = 0; e < ess_count; ++e) {
      OrClause &c = active_[ess_idx_[e]];
      double c_win_u = static_cast<double>(c.term_upper);
      for (size_t wi = w_ess_begin; wi < win_count; ++wi) {
        if (win_clauses_[wi].idx == ess_idx_[e]) {
          c_win_u = static_cast<double>(win_clauses_[wi].upper);
          break;
        }
      }
      const double other_win_sum =
          (total_ess_win_upper - c_win_u) + win_non_ess_sum;
      auto status = ensure_positioned(c, base);
      if (!status.ok()) {
        return status;
      }
      ess_start_ord_[e] = c.eof ? c.block_count : c.loaded_block;
      const uint8_t e_bit =
          track_ess_mask ? static_cast<uint8_t>(1u << e) : uint8_t{0};
      while (!c.eof && c.cur_doc < end) {
        if (c.pos == 0 && finite_bounds_ && thr_d_ > 0.0 &&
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
        if (c.loaded_tf_width != 0) {
          status = ensure_tfs(c);
          if (!status.ok()) {
            return status;
          }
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
        const uint32_t *tfs_slice = c.block.tfs.data() + start;
        const float w = c.weight;
        float batch_max_norm = 0.0f;
        if (use_lut_ && flat_u8_ != nullptr) {
          if (unit_tf) {
            status =
                track_ess_mask
                    ? scatter_flat<true, true, true>(docs, tfs_slice, cnt, base,
                                                     w, e_bit, &batch_max_norm)
                    : scatter_flat<true, true, false>(docs, tfs_slice, cnt,
                                                      base, w, e_bit,
                                                      &batch_max_norm);
          } else {
            status =
                track_ess_mask
                    ? scatter_flat<true, false, true>(
                          docs, tfs_slice, cnt, base, w, e_bit, &batch_max_norm)
                    : scatter_flat<true, false, false>(docs, tfs_slice, cnt,
                                                       base, w, e_bit,
                                                       &batch_max_norm);
          }
          if (!status.ok()) {
            return status;
          }
        } else if (use_lut_ && flat_u16_bytes_ != nullptr) {
          if (unit_tf) {
            status =
                track_ess_mask
                    ? scatter_flat<false, true, true>(
                          docs, tfs_slice, cnt, base, w, e_bit, &batch_max_norm)
                    : scatter_flat<false, true, false>(docs, tfs_slice, cnt,
                                                       base, w, e_bit,
                                                       &batch_max_norm);
          } else {
            status =
                track_ess_mask
                    ? scatter_flat<false, false, true>(
                          docs, tfs_slice, cnt, base, w, e_bit, &batch_max_norm)
                    : scatter_flat<false, false, false>(docs, tfs_slice, cnt,
                                                        base, w, e_bit,
                                                        &batch_max_norm);
          }
          if (!status.ok()) {
            return status;
          }
        } else {
          status = score_slice_arrays(w, docs, tfs_slice, unit_tf, cnt,
                                      batch_lengths_.data(),
                                      batch_scores_.data(), &batch_max_norm);
          if (!status.ok()) {
            return status;
          }
          for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t rel = docs[k] - base;
            ws_->ess_scores[rel] += batch_scores_[k];
            if (w_ess_begin > 0) {
              const uint32_t dl = batch_lengths_[k];
              ws_->win_dl[rel] =
                  dl < UINT16_MAX ? static_cast<uint16_t>(dl) : 0u;
              if (track_ess_mask) {
                ws_->ess_mask[rel] |= e_bit;
              }
            }
            ws_->touched_bits[rel >> 6] |= uint64_t{1} << (rel & 63);
          }
        }
        record_block_scored(c, start, cnt, batch_max_norm);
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

    const bool sparse = ess_postings < win_len / 2;
    if (sparse) {
      return track_ess_mask
                 ? extract_survivors_sparse<true>(base, words, cutoff_lo,
                                                  init_fp, w_ess_begin,
                                                  out_surv_count)
                 : extract_survivors_sparse<false>(base, words, cutoff_lo,
                                                   init_fp, w_ess_begin,
                                                   out_surv_count);
    }
    return track_ess_mask
               ? extract_survivors_dense<true>(base, win_len, words, cutoff_lo,
                                               init_fp, w_ess_begin,
                                               out_surv_count)
               : extract_survivors_dense<false>(base, win_len, words, cutoff_lo,
                                                init_fp, w_ess_begin,
                                                out_surv_count);
  }

  Status eval_non_essential_and_finalize(uint32_t base, uint32_t words,
                                         size_t win_count, size_t w_ess_begin,
                                         uint32_t surv_count,
                                         uint32_t max_ess_orig,
                                         bool track_ess_mask, FtsTopK &topk) {
    ne_hit_count_ = 0;
    if (!ne_hits_overflow_.empty()) {
      ne_hits_overflow_.clear();
    }
    uint32_t alive = surv_count;
    size_t rev = w_ess_begin;

    // Batch NE intersection while alive > kOrBatchNeThreshold.
    while (rev > 0 && alive > kOrBatchNeThreshold) {
      --rev;
      OrClause &c = active_[win_clauses_[rev].idx];
      const uint32_t win_lo_doc = base + ws_->surv_hot[0].rel;
      const uint32_t win_hi_doc = base + ws_->surv_hot[alive - 1].rel;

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

      const FloatDlPruner comp_fp = make_float_pruner(rev);
      alive = comp_fp.active
                  ? compact_survivors<true>(alive, base, comp_fp, rev)
                  : compact_survivors<false>(alive, base, comp_fp, rev);
    }

    // Clear remaining surv_bits and rel_to_surv entries for this window.
    for (uint32_t i = 0; i < alive; ++i) {
      ws_->rel_to_surv[ws_->surv_hot[i].rel] = kNoSurv;
    }
    std::memset(ws_->surv_bits.data(), 0, words * sizeof(uint64_t));

    // Finish remaining non-essential clauses via point-probe when 1..4 alive.
    if (alive > 0 && rev > 0) {
      uint32_t new_alive = 0;
      for (uint32_t i = 0; i < alive; ++i) {
        bool rejected = false;
        auto status =
            probe_ne_into_survivor(static_cast<uint16_t>(i),
                                   base + ws_->surv_hot[i].rel, rev, &rejected);
        if (!status.ok()) {
          return status;
        }
        if (!rejected) {
          if (new_alive != i) {
            ws_->surv_hot[new_alive] = ws_->surv_hot[i];
            ws_->surv_cold[new_alive] = ws_->surv_cold[i];
          }
          ++new_alive;
        }
      }
      alive = new_alive;
    }

    // Final exact 0-ULP summation and ascending-docID Top-K insertion.
    const size_t ess_count = win_count - w_ess_begin;
    for (uint32_t i = 0; i < alive; ++i) {
      const SurvHot &sh = ws_->surv_hot[i];
      const SurvCold &sc_info = ws_->surv_cold[i];
      if (finite_bounds_ && thr_d_ > 0.0 &&
          static_cast<double>(sh.acc) * float_safety_mul_ <= thr_d_) {
        continue;
      }
      const uint32_t doc = base + sh.rel;
      float exact = sc_info.ess;
      if (sc_info.hit_head != -1) {
        uint64_t mask = 0;
        if (!use_bitmask_) {
          ++gen_epoch_;
        }
        for (int32_t h = sc_info.hit_head; h != -1;) {
          const NeHit &nh = get_ne_hit(h);
          const uint32_t oi = nh.orig_idx;
          matched_scores_[oi] = nh.score;
          if (use_bitmask_) {
            mask |= uint64_t{1} << oi;
          } else {
            matched_gen_[oi] = gen_epoch_;
          }
          h = nh.next;
        }
        if (sc_info.min_ne > max_ess_orig) {
          if (use_bitmask_) {
            uint64_t m = mask;
            while (m != 0) {
              const unsigned idx = static_cast<unsigned>(ailego_ctz64(m));
              exact += matched_scores_[idx];
              m &= m - 1;
            }
          } else {
            for (size_t k = 0; k < clause_count_; ++k) {
              if (matched_gen_[k] == gen_epoch_) {
                exact += matched_scores_[k];
              }
            }
          }
        } else if (track_ess_mask &&
                   (sc_info.ess_m & (sc_info.ess_m - 1)) == 0) {
          const unsigned e0 =
              static_cast<unsigned>(ailego_ctz64(uint64_t{sc_info.ess_m}));
          const uint32_t oi = active_[ess_idx_[e0]].orig_idx;
          matched_scores_[oi] = sc_info.ess;
          if (use_bitmask_) {
            mask |= uint64_t{1} << oi;
          } else {
            matched_gen_[oi] = gen_epoch_;
          }
          exact = sum_exact_score(mask);
        } else {
          uint32_t dl = sh.dl16;
          if (dl == 0) {
            auto st = lengths_.at_present(doc, 1u, &dl);
            if (!st.ok()) {
              return st;
            }
          }
          auto recheck_one = [&](size_t e) -> Status {
            OrClause &ec = active_[ess_idx_[e]];
            bool hit = false;
            float sc = 0.0f;
            auto status =
                recheck_ess_clause(ec, ess_start_ord_[e], doc, dl, &hit, &sc);
            if (!status.ok()) {
              return status;
            }
            if (hit) {
              matched_scores_[ec.orig_idx] = sc;
              if (use_bitmask_) {
                mask |= uint64_t{1} << ec.orig_idx;
              } else {
                matched_gen_[ec.orig_idx] = gen_epoch_;
              }
            }
            return Status::OK();
          };
          if (track_ess_mask) {
            uint64_t em = sc_info.ess_m;
            while (em != 0) {
              const unsigned e = static_cast<unsigned>(ailego_ctz64(em));
              em &= em - 1;
              auto status = recheck_one(e);
              if (!status.ok()) {
                return status;
              }
            }
          } else {
            for (size_t e = 0; e < ess_count; ++e) {
              auto status = recheck_one(e);
              if (!status.ok()) {
                return status;
              }
            }
          }
          exact = sum_exact_score(mask);
        }
      }
      if (exact > threshold_ && topk.add(doc, exact)) {
        threshold_ = topk.threshold();
        thr_d_ = static_cast<double>(threshold_);
        if (finite_bounds_ &&
            win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
          break;
        }
      }
    }

    for (size_t e = 0; e < ess_count; ++e) {
      OrClause &ec = active_[ess_idx_[e]];
      if (ec.rewound) {
        ec.rewound = false;
        ec.needs_seek = true;
        ec.probe_valid = false;
        ec.probe_eof = false;
      }
    }
    return Status::OK();
  }

  Status run_multi_clause(FtsTopK &topk) {
    auto ws_status = init_window_buffers();
    if (!ws_status.ok()) {
      return ws_status;
    }
    win_clauses_.resize(clause_count_);
    win_prefix_.resize(clause_count_);
    rem_tf1_w_.assign(clause_count_ + 1, 0.0);
    rem_tf2_w_.assign(clause_count_ + 1, 0.0);
    rem_tf4_w_.assign(clause_count_ + 1, 0.0);
    rem_tf8_w_.assign(clause_count_ + 1, 0.0);
    rem_other_u_.assign(clause_count_ + 1, 0.0);
    ess_idx_.resize(clause_count_);
    ess_start_ord_.resize(clause_count_);
    matched_scores_.assign(clause_count_, 0.0f);
    use_bitmask_ = clause_count_ <= 64;
    if (!use_bitmask_) {
      matched_gen_.assign(clause_count_, 0);
    }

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

    // Adaptive window ramp-up: start small while threshold is warming up so
    // stopwords are not scattered across 4,096 unpruned rows, then expand to
    // kOrWindowSize for low per-window header overhead.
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
          if (!verified_persisted_) {
            return validate_unvalidated_blocks();
          }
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
          if (!verified_persisted_) {
            return validate_unvalidated_blocks();
          }
          break;
        }
        if (min_g_doc >= base + cur_win) {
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

      const double win_non_ess_sum =
          w_ess_begin > 0 ? win_prefix_[w_ess_begin - 1] : 0.0;
      const FloatDlPruner init_fp =
          w_ess_begin > 0 ? make_float_pruner(w_ess_begin) : FloatDlPruner{};
      float cutoff_lo = 0.0f;
      if (finite_bounds_ && thr_d_ > 0.0) {
        const double raw_lo = thr_d_ / float_safety_mul_ - win_non_ess_sum;
        if (raw_lo > 0.0) {
          cutoff_lo = PrevPosFloat(static_cast<float>(raw_lo));
        }
      }

      uint32_t surv_count = 0;
      uint32_t max_ess_orig = 0;
      bool track_ess_mask = false;
      if (win_count - w_ess_begin == 1) {
        status = eval_single_essential(base, end, words, win_count, w_ess_begin,
                                       init_fp, cutoff_lo, topk, &surv_count,
                                       &max_ess_orig, &track_ess_mask);
      } else {
        status = eval_multi_essential(
            base, end, win_len, words, win_count, w_ess_begin, init_fp,
            cutoff_lo, topk, &surv_count, &max_ess_orig, &track_ess_mask);
      }
      if (!status.ok()) {
        return status;
      }
      if (w_ess_begin == 0 || surv_count == 0) {
        base = end;
        continue;
      }

      status = eval_non_essential_and_finalize(
          base, words, win_count, w_ess_begin, surv_count, max_ess_orig,
          track_ess_mask, topk);
      if (!status.ok()) {
        return status;
      }
      base = end;
    }
    if (!verified_persisted_) {
      return validate_unvalidated_blocks();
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
    uint32_t rel = 0;
    const uint32_t simd_len = win_len & ~3u;
#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    __m128 v_cut = _mm_set1_ps(threshold_);
    const __m128 v_zero = _mm_setzero_ps();
    for (; rel < simd_len; rel += 4) {
      const __m128 v = _mm_load_ps(&ws_->ess_scores[rel]);
      _mm_store_ps(&ws_->ess_scores[rel], v_zero);
      if (!win_done) {
        int m = _mm_movemask_ps(_mm_cmpgt_ps(v, v_cut));
        if (m != 0) {
          alignas(16) float tmp[4];
          _mm_store_ps(tmp, v);
          for (int lane = 0; lane < 4; ++lane) {
            if ((m & (1 << lane)) != 0) {
              const float es = tmp[lane];
              if (es > threshold_ && topk.add(base + rel + lane, es)) {
                threshold_ = topk.threshold();
                thr_d_ = static_cast<double>(threshold_);
                v_cut = _mm_set1_ps(threshold_);
                if (finite_bounds_ &&
                    win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
                  win_done = true;
                  break;
                }
              }
            }
          }
        }
      }
    }
#elif defined(AILEGO_ARM64_NEON)
    float32x4_t v_cut = vdupq_n_f32(threshold_);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    for (; rel < simd_len; rel += 4) {
      const float32x4_t v = vld1q_f32(&ws_->ess_scores[rel]);
      vst1q_f32(&ws_->ess_scores[rel], v_zero);
      if (!win_done && vmaxvq_u32(vcgtq_f32(v, v_cut)) != 0) {
        alignas(16) float tmp[4];
        vst1q_f32(tmp, v);
        for (int lane = 0; lane < 4; ++lane) {
          const float es = tmp[lane];
          if (es > threshold_ && topk.add(base + rel + lane, es)) {
            threshold_ = topk.threshold();
            thr_d_ = static_cast<double>(threshold_);
            v_cut = vdupq_n_f32(threshold_);
            if (finite_bounds_ &&
                win_prefix_[win_count - 1] * safety_mul_ <= thr_d_) {
              win_done = true;
              break;
            }
          }
        }
      }
    }
#endif
    for (; rel < win_len; ++rel) {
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

  uint64_t rows_;
  SegmentStatsSnapshot stats_;
  BM25Params params_;
  float avg_dl_;
  const BM25Scorer &field_scorer_;
  bool finite_bounds_;
  bool same_norm_;
  bool verified_persisted_;
  bool can_use_or_blocks_;
  bool can_use_or_max_tf_;
  bool can_use_or_validated_;
  bool can_use_or_terms_;
  uint16_t unit_tf_bound_code_;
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
  std::atomic<uint16_t> *or_block_norms_;
  std::atomic<uint8_t> *or_block_max_tf_;
  std::atomic<uint64_t> *or_block_validated_;
  size_t or_block_count_;
  std::atomic<uint64_t> *or_term_norms_;
  size_t or_term_slots_;
  const float *norm_lut_flat_;
  const float *dl_bound_lut_flat_;
  double k1p1_d_;
  double base_dl_d_;
  double slope_dl_d_;

  std::vector<OrClause> active_;
  size_t clause_count_{0};
  float threshold_{0.0f};
  double thr_d_{0.0};
  double safety_mul_{0.0};
  double float_safety_mul_{0.0};
  double dl_safety_mul_{0.0};

  std::vector<WinClause> win_clauses_;
  std::vector<double> win_prefix_;
  std::vector<double> rem_tf1_w_;
  std::vector<double> rem_tf2_w_;
  std::vector<double> rem_tf4_w_;
  std::vector<double> rem_tf8_w_;
  std::vector<double> rem_other_u_;
  std::vector<uint32_t> ess_idx_;
  std::vector<uint64_t> ess_start_ord_;
  std::vector<float> matched_scores_;
  std::vector<uint32_t> matched_gen_;
  uint32_t gen_epoch_{0};
  bool use_bitmask_{true};

  struct WindowWorkspace {
    std::array<NeHit, kOrInlineNeHits> ne_hits_inline;
    alignas(64) std::array<float, kOrWindowSize> ess_scores;
    alignas(64) std::array<uint16_t, kOrWindowSize> win_dl;
    alignas(64) std::array<uint8_t, kOrWindowSize> ess_mask;
    alignas(64) std::array<uint64_t, kOrWindowWords> touched_bits;
    alignas(64) std::array<uint64_t, kOrWindowWords> surv_bits;
    alignas(64) std::array<uint16_t, kOrWindowSize> rel_to_surv;
    alignas(64) std::array<SurvHot, kOrWindowSize> surv_hot;
    alignas(64) std::array<SurvCold, kOrWindowSize> surv_cold;
    std::array<uint32_t, format::kBlockDocs + 1> hit_pos;
    std::array<uint16_t, format::kBlockDocs + 1> hit_surv;
  };

  uint32_t ne_hit_count_{0};
  std::vector<NeHit> ne_hits_overflow_;
  std::unique_ptr<WindowWorkspace> ws_;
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
  const bool verified_persisted =
      same_norm && bounds_verified_.load(std::memory_order_acquire);
  std::atomic<uint16_t> *block_norms = nullptr;
  std::atomic<uint8_t> *block_max_tf = nullptr;
  std::atomic<uint64_t> *block_validated = nullptr;
  size_t block_count = 0;
  std::atomic<uint64_t> *term_norms = nullptr;
  size_t term_slots = 0;
  if (same_norm && !verified_persisted) {
    prepare_or_cache();
    block_norms = or_block_norms_.get();
    block_max_tf = or_block_max_tf_.get();
    block_validated = or_block_validated_.get();
    block_count = or_block_count_;
    term_norms = or_term_norms_.get();
    term_slots = or_term_slots_;
  }
  const float *norm_lut_ptr = nullptr;
  const float *dl_bound_lut_ptr = nullptr;
  bool norm_lut_valid = false;
  if (same_norm) {
    prepare_norm_lut();
    if (norm_lut_valid_) {
      norm_lut_ptr = norm_lut_.data();
      dl_bound_lut_ptr = dl_bound_lut_.data();
      norm_lut_valid = true;
    }
  }
  static_assert(kNormLutSize == kOrNormLutSize);
  static_assert(kNormLutMaxTf == kOrNormLutMaxTf);
  OrRunner runner(row_count(), stats, params, scorer_, verified_persisted,
                  postings_, skips_, lengths_, length_layout_, block_norms,
                  block_max_tf, block_validated, block_count, term_norms,
                  term_slots, norm_lut_ptr, dl_bound_lut_ptr, norm_lut_valid);
  return runner.run(terms, dictionary_.get(), topk);
}

}  // namespace zvec::fts
