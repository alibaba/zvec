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

#include "fts_legacy_reader.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <roaring/roaring.h>
#include "iterator/fts_score_bound.h"
#include "posting/bitpacked_posting_list.h"
#include "fts_utils.h"

namespace zvec::fts {
namespace {

Status Corrupt() {
  return Status::InternalError("Malformed or missing legacy FTS payload");
}

Status ReadError(const rocksdb::Status &status) {
  if (status.IsCorruption() || status.IsNotFound()) {
    return Corrupt();
  }
  return {StatusCode::UNAVAILABLE,
          "Legacy FTS read failed: " + status.ToString()};
}

Status Exhausted() {
  return {StatusCode::RESOURCE_EXHAUSTED, "Legacy FTS read workspace exceeded"};
}

// One owned key serves every cursor of a decoded term, including positions.
constexpr size_t kDocKeySuffix = 1 + sizeof(uint32_t);

bool ChargeTerm(size_t key_size, size_t value_size, size_t *remaining) {
  if (*remaining < kDocKeySuffix || key_size > *remaining - kDocKeySuffix ||
      value_size > *remaining - kDocKeySuffix - key_size) {
    return false;
  }
  *remaining -= kDocKeySuffix + key_size + value_size;
  return true;
}

Status ValidatePacked(std::string_view bytes) {
  using Packed = BitPackedPostingList;
  if (bytes.size() < sizeof(Packed::Header)) {
    return Corrupt();
  }
  Packed::Header header;
  std::memcpy(&header, bytes.data(), sizeof(header));
  if (header.version != Packed::VERSION) {
    return Status::NotSupported("Unknown legacy FTS posting version");
  }
  const uint64_t blocks = (uint64_t{header.num_docs} + 127) / 128;
  if (header.num_blocks != blocks ||
      blocks > (bytes.size() - sizeof(header)) / sizeof(Packed::BlockMeta)) {
    return Corrupt();
  }
  size_t end = sizeof(header) + blocks * sizeof(Packed::BlockMeta);
  uint32_t previous = 0;
  for (uint32_t i = 0; i < header.num_blocks; ++i) {
    Packed::BlockMeta meta;
    std::memcpy(&meta, bytes.data() + sizeof(header) + i * sizeof(meta),
                sizeof(meta));
    end = (end + 15) & ~size_t{15};
    if (meta.block_offset != end || end > bytes.size() ||
        sizeof(Packed::BlockHeader) > bytes.size() - end ||
        meta.max_doc_id == UINT32_MAX || !std::isfinite(meta.block_max_score) ||
        meta.block_max_score < 0) {
      return Corrupt();
    }
    Packed::BlockHeader block;
    std::memcpy(&block, bytes.data() + end, sizeof(block));
    const uint32_t count = std::min(128u, header.num_docs - i * 128);
    if (block.num_docs != count || block.bitwidth_id > 32 ||
        block.bitwidth_tf > 32 || block.bitwidth_dl > 32 ||
        block.min_doc_id > meta.max_doc_id ||
        (i != 0 && block.min_doc_id <= previous) ||
        block.block_max_score != meta.block_max_score) {
      return Corrupt();
    }
    end += sizeof(block);
    const size_t payload = Packed::packed_byte_size(block.bitwidth_id, count) +
                           Packed::packed_byte_size(block.bitwidth_tf, count) +
                           Packed::packed_byte_size(block.bitwidth_dl, count);
    if (payload > bytes.size() - end) {
      return Corrupt();
    }
    end += payload;
    previous = meta.max_doc_id;
  }
  return ((end + 15) & ~size_t{15}) == bytes.size() ? Status::OK() : Corrupt();
}

// Legacy BitPacked posting lists store bounds precomputed with fixed default
// BM25 parameters (k1=1.2, b=0.75) under FE_TONEAREST without recording
// scoring metadata on disk. Only reuse persisted bounds when the reader uses
// the same fixed default BM25 parameters.
inline bool HasDefaultLegacyBm25Params(const BM25Params &params) {
  constexpr BM25Params kDefault{};
  return params.k1 == kDefault.k1 && params.b == kDefault.b;
}

// Compute a sound FP64 multiplier converting an unboosted legacy bound
// (max fl32(idf * tf_norm)) into an upper bound for
// fl32(fl32(boost * idf) * tf_norm).
// Using actual FP32 weight = boost * idf eliminates
// multiplication-reassociation error directly; the (1 + FLT_EPSILON) factor
// absorbs both the FP32 rounding of the stored bound (<= 1 + u32) and the three
// FP64 operations (<= 1/(1-u64)^3).
double ComputeLegacyBoundScale(float idf, float boost) {
  const double inf = std::numeric_limits<double>::infinity();
  if (!SupportsFiniteScoreBounds() || !std::isfinite(boost) || boost < 0.0f ||
      !std::isfinite(idf)) {
    return inf;
  }
  if (boost == 0.0f || idf <= 0.0f) {
    return 0.0;
  }
  const float weight = boost * idf;
  if (!std::isfinite(weight)) {
    return inf;
  }
  if (weight <= 0.0f) {
    return 0.0;
  }
  return (static_cast<double>(weight) / static_cast<double>(idf)) *
         (1.0 + static_cast<double>(std::numeric_limits<float>::epsilon()));
}

inline float ApplyLegacyBoundScale(float bound, double scale) {
  const float inf = std::numeric_limits<float>::infinity();
  if (!std::isfinite(bound) || bound < 0.0f || !std::isfinite(scale)) {
    return inf;
  }
  if (scale == 0.0) {
    return 0.0f;
  }
  double b = static_cast<double>(bound);
  if (b < static_cast<double>(std::numeric_limits<float>::min())) {
    b += static_cast<double>(std::numeric_limits<float>::denorm_min());
  }
  const double scaled = b * scale;
  return scaled > static_cast<double>(std::numeric_limits<float>::max())
             ? inf
             : static_cast<float>(scaled);
}

}  // namespace

struct LegacyFtsReader::SideLease {
  explicit SideLease(std::shared_ptr<const LegacyFtsReader> reader)
      : owner(std::move(reader)) {
    ++owner->side_users_;
    active = !owner->side_dropped_.load();
    if (!active) {
      --owner->side_users_;
    }
  }
  ~SideLease() {
    if (active) {
      --owner->side_users_;
    }
  }
  std::shared_ptr<const LegacyFtsReader> owner;
  bool active{false};
};

class LegacyFtsReader::Term final : public FtsReadTerm,
                                    public std::enable_shared_from_this<Term> {
 public:
  uint64_t df() const override {
    return df_;
  }
  float max_score(float boost) const override {
    if (!SupportsFiniteScoreBounds() ||
        (!bitmap_ && !HasDefaultLegacyBm25Params(owner_->scorer_->params()))) {
      return std::numeric_limits<float>::infinity();
    }
    if (boost == 1.0f) {
      return maximum_;
    }
    const float idf = owner_->scorer_->idf(df_);
    return ApplyLegacyBoundScale(maximum_, ComputeLegacyBoundScale(idf, boost));
  }
  Result<FtsReadPosting::Ptr> postings() const override;
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    auto result = owner_->positions(
        {{std::const_pointer_cast<Term>(shared_from_this()), nullptr}}, doc);
    if (!result) {
      return tl::make_unexpected(result.error());
    }
    return std::move((*result)[0]);
  }
  std::shared_ptr<const LegacyFtsReader> owner_;
  std::shared_ptr<SideLease> side_;
  std::string_view name() const {
    return {key_.data(), key_.size() - kDocKeySuffix};
  }
  // The prefix and storage never move after decode. Hold key_mutex_ while
  // updating the suffix and until RocksDB has consumed the borrowed slice.
  rocksdb::Slice doc_key(uint32_t doc) const {
    store_uint32_big_endian(doc, key_.data() + key_.size() - sizeof(doc));
    return key_;
  }
  mutable std::mutex key_mutex_;
  mutable std::string key_;
  std::shared_ptr<rocksdb::PinnableSlice> value_;
  std::shared_ptr<roaring_bitmap_t> bitmap_;
  uint64_t df_{0};
  float maximum_{std::numeric_limits<float>::infinity()};
};

class LegacyFtsReader::Posting final : public FtsReadPosting {
 public:
  explicit Posting(std::shared_ptr<const Term> term) : term_(std::move(term)) {
    if (term_->bitmap_) {
      roaring_init_iterator(term_->bitmap_.get(), &roaring_);
    } else if (packed_.open(term_->value_->data(), term_->value_->size()) !=
               0) {
      status_ = Corrupt();
    }
  }
  Result<uint32_t> next() override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (!term_->bitmap_) {
      return doc_ = packed_.next_doc();
    }
    // Stream the bitmap itself, without materializing an N*4 DocID array.
    if (started_) {
      roaring_advance_uint32_iterator(&roaring_);
    }
    started_ = true;
    return doc_ = roaring_.has_value ? roaring_.current_value : UINT32_MAX;
  }
  Result<uint32_t> advance(uint32_t target) override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (!term_->bitmap_) {
      return doc_ = packed_.advance(target);
    }
    started_ = true;
    const bool found =
        roaring_move_uint32_iterator_equalorlarger(&roaring_, target);
    return doc_ = found ? roaring_.current_value : UINT32_MAX;
  }
  Result<FtsReadPayload> payload() override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (doc_ == UINT32_MAX) {
      return tl::make_unexpected(Corrupt());
    }
    // BitPacked's TF and exact length are inline; no side-CF I/O is needed.
    if (!term_->bitmap_) {
      return FtsReadPayload{packed_.term_freq(), packed_.doc_len()};
    }
    if (payload_doc_ == doc_) {
      return payload_;
    }
    const auto &source = term_->owner_->source_;
    auto *tf_cf = term_->side_->active ? source.frequencies : nullptr;
    auto *length_cf = term_->side_->active ? source.lengths : nullptr;
    Result<uint32_t> tf = 1u;
    if (tf_cf) {
      std::lock_guard lock(term_->key_mutex_);
      tf = read_u32(tf_cf, term_->doc_key(doc_));
    }
    if (!tf) {
      return tl::make_unexpected(status_ = tf.error());
    }
    auto length = read_u32(
        length_cf, {reinterpret_cast<const char *>(&doc_), sizeof(doc_)});
    if (!length) {
      return tl::make_unexpected(status_ = length.error());
    }
    if (*tf == 0 || (tf_cf && length_cf && *tf > *length)) {
      return tl::make_unexpected(status_ = Corrupt());
    }
    payload_doc_ = doc_;
    return payload_ = {*tf, *length};
  }
  Result<Bound> bound(uint32_t target, float boost) override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (!term_->bitmap_) {
      if (!HasDefaultLegacyBm25Params(term_->owner_->scorer_->params())) {
        return Bound{std::numeric_limits<float>::infinity(), UINT32_MAX};
      }
      if (boost == 1.0f) {
        if (!bound_checked_) {
          finite_bounds_ = SupportsFiniteScoreBounds();
          bound_checked_ = true;
        }
        if (!finite_bounds_) {
          return Bound{std::numeric_limits<float>::infinity(), UINT32_MAX};
        }
        auto info = packed_.block_max_info_for(target);
        return Bound{info.block_max_score, info.block_last_doc};
      }
      if (!scale_cached_ || cached_boost_ != boost) {
        cached_boost_ = boost;
        cached_scale_ = ComputeLegacyBoundScale(
            term_->owner_->scorer_->idf(term_->df_), boost);
        scale_cached_ = true;
      }
      if (!std::isfinite(cached_scale_)) {
        return Bound{std::numeric_limits<float>::infinity(), UINT32_MAX};
      }
      if (cached_scale_ == 0.0) {
        return Bound{0.0f, UINT32_MAX};
      }
      auto info = packed_.block_max_info_for(target);
      if (info.block_last_doc == UINT32_MAX) {
        return Bound{0.0f, UINT32_MAX};
      }
      return Bound{ApplyLegacyBoundScale(info.block_max_score, cached_scale_),
                   info.block_last_doc};
    }
    return Bound{term_->max_score(boost), UINT32_MAX};
  }

 private:
  Result<uint32_t> read_u32(rocksdb::ColumnFamilyHandle *cf,
                            const rocksdb::Slice &key) {
    // Preserve the existing explicit null-CF reader/transient contract.
    // An actual I/O failure is not a default value.
    if (!cf) {
      return 1u;
    }
    const auto &source = term_->owner_->source_;
    std::string value;
    auto status =
        source.context->db_->Get(source.context->read_opts_, cf, key, &value);
    if (!status.ok()) {
      return tl::make_unexpected(ReadError(status));
    }
    if (value.size() != sizeof(uint32_t)) {
      return tl::make_unexpected(Corrupt());
    }
    uint32_t result;
    std::memcpy(&result, value.data(), sizeof(result));
    return result;
  }
  std::shared_ptr<const Term> term_;
  BitPackedPostingIterator packed_;
  roaring_uint32_iterator_t roaring_{};
  bool started_{false};
  uint32_t doc_{UINT32_MAX}, payload_doc_{UINT32_MAX};
  FtsReadPayload payload_{0, 0};
  bool bound_checked_{false};
  bool finite_bounds_{false};
  bool scale_cached_{false};
  float cached_boost_{0.0f};
  double cached_scale_{std::numeric_limits<double>::infinity()};
  Status status_;
};

class LegacyFtsReader::PackedDocIterator final : public DocIterator {
 public:
  PackedDocIterator(std::shared_ptr<const Term> term, BM25ScorerPtr scorer,
                    float boost)
      : term_(std::move(term)),
        scorer_(std::move(scorer)),
        idf_weight_(scorer_->idf(term_->df_)),
        weight_(idf_weight_ > 0.0f ? boost * idf_weight_ : 0.0f),
        finite_bounds_(SupportsFiniteScoreBounds() &&
                       HasDefaultLegacyBm25Params(scorer_->params())),
        direct_bounds_(finite_bounds_ && boost == 1.0f),
        bound_scale_(!finite_bounds_ ? std::numeric_limits<double>::infinity()
                     : direct_bounds_
                         ? 1.0
                         : ComputeLegacyBoundScale(idf_weight_, boost)) {
    cached_max_score_ =
        !finite_bounds_  ? std::numeric_limits<float>::infinity()
        : direct_bounds_ ? term_->maximum_
                         : ApplyLegacyBoundScale(term_->maximum_, bound_scale_);
  }

  bool open() {
    return packed_.open(term_->value_->data(), term_->value_->size()) == 0;
  }

  uint32_t next_doc() override {
    return cached_doc_id_ = packed_.next_doc();
  }

  uint32_t advance(uint32_t target) override {
    return cached_doc_id_ = packed_.advance(target);
  }

  float score() override {
    if (cached_doc_id_ == NO_MORE_DOCS || idf_weight_ <= 0.0f) {
      return 0.0f;
    }
    const auto snap = scorer_->stats();
    if (snap.total_docs == 0) {
      return 0.0f;
    }
    return BM25Scorer::score_payload(weight_, packed_.term_freq(),
                                     packed_.doc_len(), scorer_->params(),
                                     snap.avg_doc_len());
  }

  uint64_t cost() const override {
    return term_->df_;
  }

  float max_score() const override {
    return cached_max_score_;
  }

  BlockMaxInfo block_max_info_for(uint32_t target) const override {
    if (direct_bounds_) {
      auto info = packed_.block_max_info_for(target);
      return {info.block_max_score, info.block_last_doc};
    }
    if (!std::isfinite(bound_scale_)) {
      return {std::numeric_limits<float>::infinity(), NO_MORE_DOCS};
    }
    if (bound_scale_ == 0.0) {
      return {0.0f, NO_MORE_DOCS};
    }
    auto info = packed_.block_max_info_for(target);
    if (info.block_last_doc == NO_MORE_DOCS) {
      return {0.0f, NO_MORE_DOCS};
    }
    return {ApplyLegacyBoundScale(info.block_max_score, bound_scale_),
            info.block_last_doc};
  }

 private:
  std::shared_ptr<const Term> term_;
  BitPackedPostingIterator packed_;
  BM25ScorerPtr scorer_;
  float idf_weight_;
  float weight_;
  bool finite_bounds_;
  bool direct_bounds_;
  double bound_scale_;
};

Result<FtsReadPosting::Ptr> LegacyFtsReader::Term::postings() const {
  return std::make_unique<Posting>(shared_from_this());
}

class LegacyFtsReader::Position final : public FtsReadPosition {
 public:
  Position(std::shared_ptr<const LegacyFtsReader> owner,
           std::shared_ptr<rocksdb::PinnableSlice> value)
      : owner_(std::move(owner)),
        value_(std::move(value)),
        decoder_(std::string_view(value_->data(), value_->size())) {}
  Result<std::optional<uint32_t>> next() override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (decoder_.done()) {
      current_.reset();
      return current_;
    }
    const uint64_t delta = decoder_.varint();
    if (!decoder_.ok() || delta > UINT32_MAX - previous_) {
      return tl::make_unexpected(status_ = Corrupt());
    }
    previous_ += static_cast<uint32_t>(delta);
    return current_ = previous_;
  }
  Result<std::optional<uint32_t>> seek_ge(uint32_t target) override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    if (current_ && *current_ >= target) {
      return current_;
    }
    while (true) {
      auto result = next();
      if (!result || !result->has_value() || **result >= target) {
        return result;
      }
    }
  }

 private:
  std::shared_ptr<const LegacyFtsReader> owner_;
  std::shared_ptr<rocksdb::PinnableSlice> value_;
  format::Decoder decoder_;
  uint32_t previous_{0};
  std::optional<uint32_t> current_;
  Status status_;
};

LegacyFtsReader::LegacyFtsReader(LegacyFtsSource source, BM25ScorerPtr scorer)
    : source_(std::move(source)), scorer_(std::move(scorer)) {
  // A reopened index has no persisted minimum. A later long document must
  // never hide a shorter document written before this reader was opened.
  if (scorer_->stats().total_docs != 0) {
    min_length_.store(1, std::memory_order_relaxed);
  }
}

Result<LegacyFtsReader::Ptr> LegacyFtsReader::Create(LegacyFtsSource source,
                                                     BM25ScorerPtr scorer) {
  if (!source.context || !source.context->db_ || !source.postings ||
      !source.positions || !scorer ||
      (source.owner && source.owner.get() != source.context)) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid legacy FTS source"));
  }
  return Ptr(new LegacyFtsReader(std::move(source), std::move(scorer)));
}

BM25ScorerPtr LegacyFtsReader::scorer() const {
  return scorer_;
}

DocIteratorPtr LegacyFtsReader::try_create_packed_iterator(
    const FtsReadTerm::Ptr &term, BM25ScorerPtr scorer, float boost) const {
  if (!term || !scorer) {
    return nullptr;
  }
  auto legacy = std::dynamic_pointer_cast<const Term>(term);
  if (!legacy || legacy->owner_.get() != this || legacy->bitmap_ ||
      !legacy->value_) {
    return nullptr;
  }
  auto iter = std::make_unique<PackedDocIterator>(std::move(legacy),
                                                  std::move(scorer), boost);
  if (!iter->open()) {
    return nullptr;
  }
  return iter;
}

Result<FtsReadTerm::Ptr> LegacyFtsReader::decode(
    std::string_view key, std::shared_ptr<rocksdb::PinnableSlice> value) const {
  if (value->empty()) {
    return tl::make_unexpected(Corrupt());
  }
  size_t remaining = kFtsLegacyValueBudget;
  if (!ChargeTerm(key.size(), value->size(), &remaining)) {
    return tl::make_unexpected(Exhausted());
  }
  auto term = std::make_shared<Term>();
  term->owner_ = shared_from_this();
  term->key_ = make_doc_term_key(key, 0);
  if (BitPackedPostingList::is_bitpacked_format(value->data(), value->size())) {
    // The historical iterator trusts block offsets and bit widths. Validate
    // those bounds before exposing any cursor to its unchecked SIMD decoder.
    auto status =
        ValidatePacked(std::string_view(value->data(), value->size()));
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    BitPackedPostingIterator iterator;
    if (iterator.open(value->data(), value->size()) != 0) {
      return tl::make_unexpected(Corrupt());
    }
    term->df_ = iterator.cost();
    term->maximum_ = iterator.max_score();
    term->value_ = std::move(value);
  } else {
    auto *bitmap =
        roaring_bitmap_portable_deserialize_safe(value->data(), value->size());
    if (!bitmap) {
      return tl::make_unexpected(Corrupt());
    }
    term->bitmap_ =
        std::shared_ptr<roaring_bitmap_t>(bitmap, roaring_bitmap_free);
    term->df_ = roaring_bitmap_get_cardinality(bitmap);
    if (term->df_ != 0 && roaring_bitmap_maximum(bitmap) == UINT32_MAX) {
      return tl::make_unexpected(Corrupt());
    }
    term->side_ = std::make_shared<SideLease>(shared_from_this());
    auto *max_cf = term->side_->active ? source_.max_tf : nullptr;
    if (max_cf && source_.lengths && source_.frequencies) {
      std::string max_value;
      auto status = source_.context->db_->Get(
          source_.context->read_opts_, max_cf,
          rocksdb::Slice(key.data(), key.size()), &max_value);
      if (!status.ok() && !status.IsNotFound()) {
        return tl::make_unexpected(ReadError(status));
      }
      if (status.ok()) {
        if (max_value.size() != sizeof(uint32_t)) {
          return tl::make_unexpected(Corrupt());
        }
        uint32_t maximum;
        std::memcpy(&maximum, max_value.data(), sizeof(maximum));
        const uint32_t length = min_length_.load(std::memory_order_relaxed);
        term->maximum_ = scorer_->score(term->df_, maximum,
                                        length == UINT32_MAX ? 1 : length);
      }
    }
  }
  return term->df_ == 0 ? FtsReadTerm::Ptr{} : std::move(term);
}

Result<FtsReadTerm::Ptr> LegacyFtsReader::lookup(std::string_view term) const {
  auto value = std::make_shared<rocksdb::PinnableSlice>();
  auto status = source_.context->db_->Get(
      source_.context->read_opts_, source_.postings,
      rocksdb::Slice(term.data(), term.size()), value.get());
  if (status.IsNotFound()) {
    return FtsReadTerm::Ptr{};
  }
  if (!status.ok()) {
    return tl::make_unexpected(ReadError(status));
  }
  return decode(term, std::move(value));
}

Result<std::vector<FtsReadTerm::Ptr>> LegacyFtsReader::lookup_many(
    const std::vector<std::string_view> &terms) const {
  std::vector<rocksdb::Slice> keys;
  std::unordered_map<std::string_view, size_t> seen;
  std::vector<size_t> slots;
  slots.reserve(terms.size());
  for (auto term : terms) {
    auto [slot, inserted] = seen.emplace(term, keys.size());
    if (inserted) {
      keys.emplace_back(term.data(), term.size());
    }
    slots.push_back(slot->second);
  }
  std::vector<rocksdb::ColumnFamilyHandle *> cfs(keys.size(), source_.postings);
  std::vector<rocksdb::PinnableSlice> values(keys.size());
  std::vector<rocksdb::Status> statuses(keys.size());
  if (!keys.empty()) {
    source_.context->db_->MultiGet(source_.context->read_opts_, keys.size(),
                                   cfs.data(), keys.data(), values.data(),
                                   statuses.data());
  }
  std::vector<FtsReadTerm::Ptr> unique;
  unique.reserve(keys.size());
  size_t remaining = kFtsLegacyValueBudget;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (statuses[i].IsNotFound()) {
      unique.push_back(nullptr);
      continue;
    }
    if (!statuses[i].ok()) {
      return tl::make_unexpected(ReadError(statuses[i]));
    }
    if (!ChargeTerm(keys[i].size(), values[i].size(), &remaining)) {
      return tl::make_unexpected(Exhausted());
    }
    auto term =
        decode(std::string_view(keys[i].data(), keys[i].size()),
               std::make_shared<rocksdb::PinnableSlice>(std::move(values[i])));
    if (!term) {
      return tl::make_unexpected(term.error());
    }
    unique.push_back(std::move(*term));
  }
  std::vector<FtsReadTerm::Ptr> result;
  result.reserve(slots.size());
  for (size_t slot : slots) {
    result.push_back(unique[slot]);
  }
  return result;
}

Result<std::vector<FtsReadPosition::Ptr>> LegacyFtsReader::positions(
    const std::vector<FtsPhraseTerm> &terms, uint32_t doc) const {
  // Deduplicate storage reads, but preserve an independent logical cursor for
  // each repeated phrase term. Values stay pinned; decoded vectors are not
  // built.
  // Key order also gives overlapping batches a consistent locking order.
  std::map<std::string_view, size_t> seen;
  std::vector<const Term *> unique;
  std::vector<size_t> slots;
  for (const auto &handle : terms) {
    const auto *term = dynamic_cast<const Term *>(handle.term.get());
    if (!term || term->owner_.get() != this) {
      return tl::make_unexpected(
          Status::InvalidArgument("Foreign FTS term handle"));
    }
    auto [found, inserted] = seen.emplace(term->name(), unique.size());
    if (inserted) {
      unique.push_back(term);
    }
    slots.push_back(found->second);
  }
  std::vector<rocksdb::PinnableSlice> values(unique.size());
  std::vector<rocksdb::Status> statuses(unique.size());
  if (!unique.empty()) {
    auto &ctx = *source_.context;
    if (unique.size() == 1) {
      const auto &term = *unique.front();
      std::lock_guard lock(term.key_mutex_);
      statuses[0] = ctx.db_->Get(ctx.read_opts_, source_.positions,
                                 term.doc_key(doc), &values[0]);
    } else {
      std::vector<std::unique_lock<std::mutex>> locks;
      std::vector<rocksdb::Slice> slices(unique.size());
      std::vector<rocksdb::ColumnFamilyHandle *> cfs(unique.size(),
                                                     source_.positions);
      locks.reserve(unique.size());
      for (const auto &entry : seen) {
        const auto slot = entry.second;
        locks.emplace_back(unique[slot]->key_mutex_);
        slices[slot] = unique[slot]->doc_key(doc);
      }
      ctx.db_->MultiGet(ctx.read_opts_, unique.size(), cfs.data(),
                        slices.data(), values.data(), statuses.data());
    }
  }
  std::vector<std::shared_ptr<rocksdb::PinnableSlice>> pinned;
  size_t remaining = kFtsLegacyValueBudget;
  for (size_t i = 0; i < unique.size(); ++i) {
    if (!statuses[i].ok()) {
      return tl::make_unexpected(ReadError(statuses[i]));
    }
    if (values[i].empty()) {
      return tl::make_unexpected(Corrupt());
    }
    if (!ChargeTerm(unique[i]->name().size(), values[i].size(), &remaining)) {
      return tl::make_unexpected(Exhausted());
    }
    pinned.push_back(
        std::make_shared<rocksdb::PinnableSlice>(std::move(values[i])));
  }
  std::vector<FtsReadPosition::Ptr> result;
  result.reserve(terms.size());
  for (size_t slot : slots) {
    result.push_back(
        std::make_unique<Position>(shared_from_this(), pinned[slot]));
  }
  return result;
}

void LegacyFtsReader::observe_length(uint32_t length) {
  if (length != 0) {
    uint32_t current = min_length_.load(std::memory_order_relaxed);
    while (length < current &&
           !min_length_.compare_exchange_weak(current, length,
                                              std::memory_order_relaxed)) {
    }
  }
}

void LegacyFtsReader::reset_side_cfs() {
  side_dropped_.store(true);
  while (side_users_.load() != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

}  // namespace zvec::fts
