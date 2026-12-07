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
#include "fts_field.h"
#include "fts_reader.h"

namespace zvec::fts {
namespace {

constexpr uint64_t kFullLengthBlockBytes = 4 + 16 + 128 * 4;
// Shared across fields and collections so optional, long-lived bounds cannot
// consume the page pool in a wide schema.
std::atomic<size_t> score_cache_bytes{0};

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

bool Contains(format::ByteRange outer, format::ByteRange inner) {
  return inner.offset >= outer.offset &&
         format::ValidRange(inner.offset - outer.offset, inner.length,
                            outer.length);
}

Status LoadLengthBlock(FtsSectionWindow *reader, uint64_t ordinal,
                       uint64_t rows, format::DocLengthBlockView *block,
                       uint64_t *loaded) {
  // A refill can drop the previous borrowed bytes even when it fails.
  *loaded = UINT64_MAX;
  const auto count =
      static_cast<uint32_t>(std::min<uint64_t>(128, rows - ordinal * 128));
  auto bytes = reader->read(ordinal * kFullLengthBlockBytes,
                            4 + (count + 7) / 8 + count * 4);
  if (!bytes) {
    return bytes.error();
  }
  auto decoded = format::DocLengthBlockView::Open(*bytes);
  if (!decoded) {
    return decoded.error();
  }
  if (decoded->count() != count) {
    return Corrupt();
  }
  *block = *decoded;
  *loaded = ordinal;
  return Status::OK();
}

Result<FtsDocumentLength> ReadLength(FtsSectionWindow *reader, uint32_t row,
                                     uint64_t rows,
                                     format::DocLengthBlockView *block,
                                     uint64_t *loaded) {
  if (row >= rows) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS row is outside segment"));
  }
  const uint64_t ordinal = row / 128;
  if (*loaded != ordinal) {
    auto status = LoadLengthBlock(reader, ordinal, rows, block, loaded);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  auto entry = block->at(row % 128);
  if (!entry) {
    return tl::make_unexpected(entry.error());
  }
  return FtsDocumentLength{entry->present, entry->length};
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
  const uint64_t tail = rows % 128;
  const uint64_t expected = rows / 128 * kFullLengthBlockBytes +
                            (tail == 0 ? 0 : 4 + (tail + 7) / 8 + tail * 4);
  if (reader->lengths_.size() != expected) {
    return tl::make_unexpected(Corrupt());
  }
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
  FtsSectionReader lengths(lengths_);
  format::DocLengthBlockView block;
  uint64_t loaded = UINT64_MAX;
  return ReadLength(&lengths, row, row_count(), &block, &loaded);
}

Result<std::unique_ptr<FtsDocumentReader>> FtsFieldReader::documents() {
  std::unique_ptr<FtsDocumentReader> reader(new FtsDocumentReader(lengths_));
  reader->rows_ = row_count();
  return reader;
}

Result<FtsDocumentLength> FtsDocumentReader::at(uint32_t row) {
  return ReadLength(&lengths_, row, rows_, &block_, &loaded_);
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
       meta.skips.length != blocks * format::kPostingSkipBytes) ||
      (meta.posting_tag == format::PostingTag::kVarint &&
       (meta.postings.length > 1288 ||
        meta.position_index.length > format::kMaxPositionIndexBytes))) {
    return tl::make_unexpected(Corrupt());
  }
  std::unique_ptr<FtsPostingCursor> cursor(
      new FtsPostingCursor(shared_from_this()));
  cursor->term_ = term;
  cursor->block_count_ = blocks;
  return cursor;
}

FtsPostingCursor::FtsPostingCursor(std::shared_ptr<FtsFieldReader> field)
    : owner_(std::move(field)),
      postings_(owner_->postings_),
      skips_(owner_->skips_),
      lengths_(owner_->lengths_),
      position_index_(owner_->position_index_),
      single_positions_(owner_->positions_) {}

Result<format::PostingSkip> FtsPostingCursor::skip(uint64_t ordinal) {
  const auto &term = term_.metadata();
  if (term.posting_tag != format::PostingTag::kPacked ||
      ordinal >= block_count_) {
    return tl::make_unexpected(Corrupt());
  }
  // The current block already owns a validated skip record. Adjacent loads
  // reuse it for their previous-block continuity check.
  if (started_ && ordinal == block_ordinal_) {
    return skip_;
  }
  auto bytes =
      skips_.read(term.skips.offset + ordinal * format::kPostingSkipBytes,
                  format::kPostingSkipBytes);
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  auto decoded = format::DecodePostingSkip(*bytes);
  if (!decoded) {
    return tl::make_unexpected(decoded.error());
  }
  if (decoded->last_doc >= owner_->container_->metadata().row_count ||
      decoded->count !=
          std::min<uint64_t>(128, term.document_frequency - ordinal * 128) ||
      decoded->postings.length > 1032 ||
      decoded->position_index.length > format::kMaxPositionIndexBytes ||
      !Contains(term.postings, decoded->postings) ||
      !Contains(term.position_index, decoded->position_index) ||
      (ordinal == 0 && decoded->postings.offset != term.postings.offset) ||
      (ordinal + 1 == block_count_ &&
       decoded->postings.offset + decoded->postings.length !=
           term.postings.offset + term.postings.length)) {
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
      current = *found;
      if (ordinal != 0) {
        auto previous = skip(ordinal - 1);
        if (!previous) {
          return previous.error();
        }
        if (previous->last_doc >= current.last_doc ||
            previous->postings.offset + previous->postings.length !=
                current.postings.offset ||
            previous->position_index.offset + previous->position_index.length !=
                current.position_index.offset) {
          return Corrupt();
        }
        previous_last = previous->last_doc;
      }
    } else {
      if (ordinal != 0) {
        return Corrupt();
      }
      current.count = static_cast<uint32_t>(term.document_frequency);
      current.max_score = term.max_score;
      current.postings = term.postings;
      current.position_index = term.position_index;
    }
    auto bytes = postings_.read(current.postings.offset,
                                static_cast<size_t>(current.postings.length));
    if (!bytes) {
      return bytes.error();
    }
    auto decoded = format::DecodePostings(
        *bytes, term.posting_tag == format::PostingTag::kPacked
                    ? format::PostingEncoding::kPacked
                    : format::PostingEncoding::kVarint);
    if (!decoded) {
      return decoded.error();
    }
    if (decoded->count != current.count ||
        decoded->docs[decoded->count - 1] >=
            owner_->container_->metadata().row_count ||
        (ordinal != 0 && decoded->docs[0] <= previous_last) ||
        (term.posting_tag == format::PostingTag::kPacked &&
         decoded->docs[decoded->count - 1] != current.last_doc)) {
      return Corrupt();
    }
    *block = *decoded;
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
  const uint64_t rows = owner_->container_->metadata().row_count;
  uint32_t i = start;
  while (i < block_.count) {
    if (block_.docs[i] >= rows) {
      return tl::make_unexpected(
          status_ = Status::InvalidArgument("FTS row is outside segment"));
    }
    const uint64_t ordinal = block_.docs[i] / 128;
    // Sorted posting IDs let us consume this validated length view before
    // loading another block, which may replace the reader's borrowed bytes.
    if (length_block_ordinal_ != ordinal) {
      status_ = LoadLengthBlock(&lengths_, ordinal, rows, &length_block_,
                                &length_block_ordinal_);
      if (!status_.ok()) {
        return tl::make_unexpected(status_);
      }
    }
    do {
      auto length = length_block_.at(block_.docs[i] % 128);
      if (!length) {
        return tl::make_unexpected(status_ = length.error());
      }
      if (!length->present || block_.tfs[i] > length->length) {
        return tl::make_unexpected(status_ = Corrupt());
      }
      batch_lengths_[i - start] = length->length;
      ++i;
    } while (i < block_.count && block_.docs[i] / 128 == ordinal);
  }
  within_ = block_.count - 1;
  return FtsPostingBatch{block_.count - start, block_.docs.data() + start,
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
  const uint64_t first_skip =
      term.metadata().skips.offset / format::kPostingSkipBytes;
  const bool learn =
      same_norm && !stored_bounds &&
      term.metadata().skips.offset % format::kPostingSkipBytes == 0 &&
      first_skip < UINT32_MAX && cursor.block_count_ <= UINT32_MAX - first_skip;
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
    BM25Scorer::score_payload_batch(fill_cache ? 1.0f : out.weight, batch->tfs,
                                    batch->lengths, batch->count, out.params,
                                    out.avg_dl, scores.data());
    if (fill_cache) {
      float maximum = 0;
      for (uint32_t i = 0; i < batch->count; ++i) {
        maximum = std::isfinite(scores[i])
                      ? std::max(maximum, scores[i])
                      : std::numeric_limits<float>::infinity();
        scores[i] *= out.weight;
      }
      uint32_t bits;
      std::memcpy(&bits, &maximum, sizeof(bits));
      slot->store((uint64_t{key} << 32) | bits, std::memory_order_relaxed);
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
  auto length = ReadLength(&lengths_, block_.docs[within_],
                           owner_->container_->metadata().row_count,
                           &length_block_, &length_block_ordinal_);
  if (!length) {
    return tl::make_unexpected(status_ = length.error());
  }
  if (!length->present || block_.tfs[within_] > length->length) {
    return tl::make_unexpected(status_ = Corrupt());
  }
  return length->length;
}

Result<format::ByteRange> FtsPostingCursor::position_range(bool sequential) {
  const auto &term = term_.metadata();
  if (term.posting_tag == format::PostingTag::kInline) {
    return term.positions;
  }
  if (sequential) {
    if (position_offsets_block_ != block_ordinal_) {
      auto bytes = position_index_.read(
          skip_.position_index.offset,
          static_cast<size_t>(skip_.position_index.length));
      if (!bytes) {
        return tl::make_unexpected(bytes.error());
      }
      auto block = format::DecodePositionIndex(*bytes);
      if (!block) {
        return tl::make_unexpected(block.error());
      }
      if (block->count != block_.count ||
          !Contains(term.positions, block->positions)) {
        return tl::make_unexpected(Corrupt());
      }
      if (!position_offsets_) {
        position_offsets_ =
            std::make_unique<std::array<uint64_t, format::kBlockDocs + 1>>();
      }
      auto &offsets = *position_offsets_;
      offsets[0] = block->positions.offset;
      for (uint32_t i = 0; i < block->count; ++i) {
        offsets[i + 1] = offsets[i] + block->lengths[i];
      }
      position_offsets_block_ = block_ordinal_;
    }
    const auto &offsets = *position_offsets_;
    return format::ByteRange{offsets[within_],
                             offsets[within_ + 1] - offsets[within_]};
  }
  auto bytes =
      position_index_.read(skip_.position_index.offset,
                           static_cast<size_t>(skip_.position_index.length));
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  auto range = format::LocatePositionBytes(*bytes, within_, block_.count);
  if (!range) {
    return tl::make_unexpected(range.error());
  }
  if (!Contains(term.positions, *range)) {
    return tl::make_unexpected(Corrupt());
  }
  return range;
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
    // Merge visits consecutive documents in the same position section. Keep
    // one read window on the posting cursor and return an independent value.
    if (range->length == 0 || range->length > 5) {
      return tl::make_unexpected(status_ = Corrupt());
    }
    auto bytes = single_positions_.read(range->offset,
                                        static_cast<size_t>(range->length));
    if (!bytes) {
      return tl::make_unexpected(status_ = bytes.error());
    }
    auto positions = format::DecodePositions(*bytes, 1);
    if (!positions) {
      return tl::make_unexpected(status_ = positions.error());
    }
    return FtsPositionCursor::Inline(owner_->container_, positions->values[0]);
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
  FtsSectionReader lengths(lengths_);
  format::DocLengthBlockView block;
  uint64_t loaded = UINT64_MAX, present = 0, tokens = 0;
  for (uint64_t row = 0; row < rows; ++row) {
    auto length =
        ReadLength(&lengths, static_cast<uint32_t>(row), rows, &block, &loaded);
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
  }
  if (present != meta.present_count || tokens != meta.total_tokens ||
      (meta.scoring_document_count == 0 && tokens != 0)) {
    return Corrupt();
  }
  bounds_verified_.store(bounds, std::memory_order_release);
  return Status::OK();
}

}  // namespace zvec::fts
