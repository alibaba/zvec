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

#include <limits>
#include <mutex>
#include <vector>
#include "bm25_scorer.h"
#include "fts_dictionary.h"
#include "fts_positions.h"

namespace zvec::fts {

struct FtsDocumentLength {
  bool present{false};
  uint32_t length{0};
};

// Borrowed lookup workspace for cursors and field scans that already pin the
// owning FtsFieldReader. Avoids copying shared_ptr<FtsContainerReader> per
// cursor and provides fast page-batched and inline lookups.
class FtsDocumentWindow {
 public:
  Result<FtsDocumentLength> at(uint32_t row);
  Status at_batch(const uint32_t *docs, const uint32_t *tfs, uint32_t count,
                  uint32_t *out_lengths);
  Status at_batch_unit_tf(const uint32_t *docs, uint32_t count,
                          uint32_t *out_lengths);
  // Best-effort exact minimum length across a dense block (single-page span)
  // for tightening runtime-verified tf==1 block bounds without extra page pins.
  bool try_min_length_dense(const uint32_t *docs, uint32_t count,
                            uint32_t *out_min_length);

  inline Status at_present(uint32_t row, uint32_t tf, uint32_t *out_length) {
    if (!(full_mapped_ && values_.counting_ranges()) && row >= first_ &&
        row - first_ < count_) {
      if (layout_.width == 1) {
        const uint32_t code =
            static_cast<uint8_t>(codes_[static_cast<size_t>(row - first_)]);
        if (code != 0 && code != UINT8_MAX) {
          const uint32_t len = code - 1;
          if (tf <= len) {
            *out_length = len;
            return Status::OK();
          }
        }
      } else if (layout_.width == 2) {
        uint16_t code = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        std::memcpy(&code,
                    codes_.data() + static_cast<size_t>(row - first_) * 2, 2);
#else
        const auto *p = reinterpret_cast<const uint8_t *>(codes_.data()) +
                        static_cast<size_t>(row - first_) * 2;
        code = static_cast<uint16_t>(p[0] | (uint32_t{p[1]} << 8));
#endif
        if (code != 0 && code != UINT16_MAX) {
          const uint32_t len = code - 1;
          if (tf <= len) {
            *out_length = len;
            return Status::OK();
          }
        }
      }
    }
    return at_present_slow(row, tf, out_length);
  }

 private:
  friend class FtsFieldReader;
  friend class FtsPostingCursor;
  friend class FtsDocumentReader;
  // Best-effort full-section mmap pin (still reserves budget once). Returns
  // nullptr in BufferPool mode, scan_view, or when read stats are enabled.
  inline const uint8_t *try_flat_u8() {
    if (layout_.width != 1 || layout_.rows == 0 || layout_.rows > UINT32_MAX ||
        values_.counting_ranges()) {
      return nullptr;
    }
    if (full_mapped_ && first_ == 0 && count_ == layout_.rows) {
      return reinterpret_cast<const uint8_t *>(codes_.data());
    }
    if (values_.can_map_full() && refill(0).ok() && full_mapped_ &&
        first_ == 0 && count_ == layout_.rows) {
      return reinterpret_cast<const uint8_t *>(codes_.data());
    }
    return nullptr;
  }
  inline const char *try_flat_u16_bytes() {
    if (layout_.width != 2 || layout_.rows == 0 || layout_.rows > UINT32_MAX ||
        values_.counting_ranges()) {
      return nullptr;
    }
    if (full_mapped_ && first_ == 0 && count_ == layout_.rows) {
      return codes_.data();
    }
    if (values_.can_map_full() && refill(0).ok() && full_mapped_ &&
        first_ == 0 && count_ == layout_.rows) {
      return codes_.data();
    }
    return nullptr;
  }

  FtsDocumentWindow(const FtsSectionReader::Layout *lengths,
                    format::DocLengthLayout layout)
      : values_(*lengths), aux_(*lengths), layout_(layout) {}
  Status refill(uint32_t row);
  Status at_present_slow(uint32_t row, uint32_t tf, uint32_t *out_length);
  Result<FtsDocumentLength> read_aux(uint32_t row, uint32_t code);
  FtsSectionWindow values_;
  FtsSectionWindow aux_;
  format::DocLengthLayout layout_;
  std::string_view codes_;
  uint32_t first_{0}, count_{0};
  bool full_mapped_{false};
};

// Independent owning lookup workspace for a source scan or merge.
class FtsDocumentReader {
 public:
  Result<FtsDocumentLength> at(uint32_t row) {
    return window_.at(row);
  }

 private:
  friend class FtsFieldReader;
  FtsDocumentReader(const FtsSectionReader::Layout &lengths,
                    format::DocLengthLayout layout)
      : section_(lengths), window_(&section_, layout) {}
  FtsSectionReader::Layout section_;
  FtsDocumentWindow window_;
};

// Private build-table state, serialized as two uint32 words. Only (0, MAX)
// means missing; (MAX, MAX) is a complete, present document of maximum length.
struct FtsBuildDocumentState {
  uint32_t length;
  uint32_t accumulated;

  bool present() const {
    return length != 0 || accumulated != UINT32_MAX;
  }
  bool complete() const {
    return !present() || accumulated == length;
  }
  bool add_tf(uint32_t tf) {
    if (tf == 0 || !format::ValidRange(accumulated, tf, length)) {
      return false;
    }
    accumulated += tf;  // Checked against the full uint32 length above.
    return true;
  }
};

struct FtsPosting {
  uint32_t doc{0};
  uint32_t tf{0};
};

// Borrowed logical postings, independent of their on-disk representation.
// Pointers remain valid until the owning cursor is advanced or destroyed.
// A zero count is EOF; each nonempty batch contains at most kCapacity rows.
struct FtsPostingBatch {
  static constexpr uint32_t kCapacity = 128;
  uint32_t count{0};
  const uint32_t *docs{nullptr};
  const uint32_t *tfs{nullptr};
  const uint32_t *lengths{nullptr};
};

struct FtsPostingBound {
  float score;
  uint32_t last_doc;
};

float ConservativeFtsTermScore(const BM25Scorer &scorer, uint64_t df,
                               float boost);

format::Digest FtsScoringIdentity(BM25Params params);
format::Digest FtsBoundStatisticsIdentity(BM25Params params, uint64_t documents,
                                          uint64_t tokens);

// Candidate-only logical field writer. Documents arrive in ascending row order
// (gaps become absent); terms and their postings are strictly sorted. Per-row
// lengths/TF totals and deferred posting blocks live in bounded disk workspace.
// A string input retains one key with a 1 MiB limit; immutable term sources
// are consumed in fixed-size chunks and pin their owner until end_term().
class FtsFieldWriter {
 public:
  static Result<std::unique_ptr<FtsFieldWriter>> Create(
      uint64_t row_count, format::FieldMetadata metadata, BM25Params params,
      const std::shared_ptr<FtsSpoolWorkspace> &workspace);
  Status add_document(uint32_t row, bool present, uint32_t length);
  Status finish_documents();
  Status begin_term(std::string_view term);
  // The callback pins immutable term bytes until end_term(). New-format
  // merges can copy arbitrarily long terms with bounded requests/workspace.
  Status begin_term(uint64_t length, FtsTermSource source);
  Status add_posting(uint32_t doc, uint32_t tf,
                     const FtsPositionSource &positions,
                     std::optional<uint32_t> expected_length = std::nullopt);
  Status add_posting(uint32_t doc, const uint32_t *positions, uint32_t tf,
                     std::optional<uint32_t> expected_length = std::nullopt);
  Status end_term();
  Result<format::FieldMetadata> finish(FtsContainerWriter *container,
                                       uint32_t field_ordinal);

 private:
  struct RawPosting {
    uint32_t doc{0}, tf{0}, length{0};
    uint32_t reserved{0};
    format::ByteRange positions;
  };
  struct DocumentBlock {
    std::string bytes;
    uint64_t start{UINT64_MAX};
    bool dirty{false};
  };
  static constexpr uint64_t kDocumentRowBytes = 8;
  static constexpr uint64_t kDocumentBlockBytes = 4096;
  static constexpr uint64_t kDocumentCacheBlocks = 1024;
  FtsFieldWriter(uint64_t rows, format::FieldMetadata metadata,
                 BM25Params params);
  Status append_row(bool present, uint32_t length);
  Result<DocumentBlock *> load_document_block(uint32_t doc);
  Status flush_document_block(DocumentBlock &block);
  Status store_raw(const RawPosting &posting);
  FtsSpool *raw_block_spool(uint64_t *offset) const;
  Status add_posting_impl(uint32_t doc, uint32_t tf,
                          const FtsPositionSource &source,
                          const uint32_t *positions,
                          std::optional<uint32_t> expected_length);
  Status flush_first();
  uint64_t rows_;
  format::FieldMetadata metadata_;
  BM25Scorer scorer_;
  std::unique_ptr<FtsSpool> documents_, raw_, postings_, skips_, lengths_;
  std::unique_ptr<FtsSpool> raw_prefix_;
  size_t raw_prefix_bytes_{0};
  std::unique_ptr<FtsDictionaryWriter> dictionary_;
  std::unique_ptr<FtsPositionsWriter> positions_;
  // Up to 4 MiB of lazy writable pages, plus bounded slot metadata. The 8-byte
  // rows retain the document coverage of the former 16-byte / 8 MiB table.
  // Direct mapping keeps lookup constant-time and writeback at 4 KiB
  // granularity.
  std::vector<DocumentBlock> document_blocks_;
  uint64_t next_row_{0}, present_{0}, tokens_{0};
  uint32_t overflow8_{0}, overflow16_{0};
  bool documents_finished_{false}, in_term_{false}, finished_{false};
  std::string term_;
  uint64_t term_size_{0};
  FtsTermSource term_source_;
  uint64_t df_{0}, tf_{0}, raw_bytes_{0};
  uint32_t last_doc_{0}, first_position_{0};
  RawPosting first_;
  // Private native scratch, never persisted as part of an index. Keep the
  // final block in memory so short terms need no raw spool write/read/seek.
  std::array<RawPosting, format::kBlockDocs> raw_block_{};
  size_t raw_count_{0};
  bool first_deferred_{false};
  Status status_;
};

class FtsFieldReader;
class FtsTopK;
struct FtsTermTopK;

class FtsPostingCursor {
 public:
  Result<std::optional<FtsPosting>> next();
  Result<std::optional<FtsPosting>> advance(uint32_t target);
  Result<FtsPostingBatch> next_batch();
  Result<uint32_t> doc_length();
  Result<std::unique_ptr<FtsPositionCursor>> positions(bool sequential = false);
  void release_position_windows();
  uint32_t block_last_doc() const;
  float block_max_score(float boost = 1.0f) const;
  // Looks up a target block without changing document/position cursor state.
  Result<FtsPostingBound> bound(uint32_t target, float boost = 1.0f);

 private:
  friend class FtsFieldReader;
  explicit FtsPostingCursor(std::shared_ptr<FtsFieldReader> field);
  Result<format::PostingSkipEnd> skip(uint64_t ordinal);
  Result<format::ByteRange> position_range(bool sequential);
  Result<uint64_t> position_checkpoint(uint32_t doc);
  Result<uint64_t> position_size(uint64_t offset, uint64_t remaining,
                                 uint32_t tf);
  Status decode(uint64_t ordinal, format::PostingBlock *block,
                format::PostingSkip *skip);
  Status load(uint64_t ordinal);
  Result<FtsPostingBatch> current_batch();
  float conservative_bound(float boost) const;
  float runtime_bound(const format::PostingBlock &block, float boost) const;
  std::shared_ptr<FtsFieldReader> owner_;
  FtsDictionaryEntry term_;
  FtsSectionWindow postings_, skips_;
  FtsDocumentWindow lengths_;
  FtsSectionWindow position_index_, single_positions_;
  format::PostingBlock block_;
  std::array<uint32_t, FtsPostingBatch::kCapacity> batch_lengths_{};
  format::PostingSkip skip_;
  // Consecutive phrase matches and merges continue from the last decoded
  // boundary. A random seek starts at its nearest sparse checkpoint.
  format::ByteRange position_range_;
  uint64_t position_block_{UINT64_MAX};
  uint32_t position_doc_{0};
  uint32_t single_position_{0};
  uint64_t block_count_{0}, block_ordinal_{0};
  size_t skip_bytes_{format::kPostingSkipBytes};
  uint32_t within_{0};
  bool started_{false}, eof_{false};
  std::optional<FtsPostingBound> bound_cache_;
  uint32_t bound_start_{0};
  float bound_boost_{1.0f};
  mutable float conservative_boost_{-1.0f};
  mutable float conservative_max_score_{std::numeric_limits<float>::infinity()};
  Status status_;
};

class FtsFieldReader : public std::enable_shared_from_this<FtsFieldReader> {
 public:
  using Pointer = std::shared_ptr<FtsFieldReader>;
  ~FtsFieldReader();
  static Result<Pointer> Open(FtsContainerReader::Pointer container,
                              uint32_t field_ordinal, BM25Params params = {});
  Result<FtsDictionaryEntry> lookup(std::string_view term);
  Result<FtsDictionaryEntry> term_at(uint64_t ordinal);
  Result<std::optional<FtsDictionaryEntry>> next_term(
      FtsDictionaryReader::Scan *scan) {
    return dictionary_->next(scan);
  }
  Result<std::unique_ptr<FtsPostingCursor>> postings(
      const FtsDictionaryEntry &term);
  // Unfiltered scan. The caller supplies the scoring statistics and row domain.
  Status collect_topk(const FtsDictionaryEntry &term, const FtsTermTopK &out,
                      uint32_t begin, uint32_t end);
  // Windowed MaxScore Top-K evaluator for unfiltered flat TERM OR queries.
  Status collect_or_topk(
      const std::vector<std::pair<const FtsDictionaryEntry *, float>> &terms,
      SegmentStatsSnapshot stats, BM25Params params, FtsTopK &topk);
  Result<FtsDocumentLength> document(uint32_t row);
  Result<std::unique_ptr<FtsDocumentReader>> documents();
  const format::FieldMetadata &metadata() const;
  uint64_t row_count() const {
    return container_->metadata().row_count;
  }
  BM25Params scoring_params() const {
    return scorer_.params();
  }
  float score(uint64_t df, uint32_t tf, uint32_t length,
              float boost = 1.0f) const;
  float max_score(const FtsDictionaryEntry &term, float boost = 1.0f) const;
  // Recomputes counts and per-row TF totals, validates every position and score
  // bound using the current scorer. Only a successful pass enables persisted
  // bounds. Reopened readers use the current scorer's conservative term bound
  // for shallow probes and the actual TFs for blocks already decoded.
  // The caller supplies writable scratch for per-row totals. It can be on
  // a different filesystem from a read-only index.
  Status verify(const std::shared_ptr<FtsSpoolWorkspace> &workspace);

 private:
  friend class FtsPostingCursor;
  class OrRunner;
  explicit FtsFieldReader(BM25Params params) : scorer_(params) {}
  bool usable_bounds(float boost) const;
  void prepare_score_cache();
  void prepare_or_cache();
  void prepare_norm_lut();
  FtsContainerReader::Pointer container_;
  FtsDictionaryReader::Pointer dictionary_;
  uint32_t field_{0};
  FtsSectionReader::Layout postings_, skips_, lengths_, position_index_,
      positions_;
  format::DocLengthLayout length_layout_;
  BM25Scorer scorer_;
  std::atomic<bool> bounds_verified_{false};
  // Optional direct-mapped cache of maxima learned by scoring this immutable
  // field. One atomic publishes both the per-block key and FP32 norm.
  struct ScoreSlot {
    std::atomic<uint64_t> value{0};
  };
  std::once_flag score_cache_once_;
  std::unique_ptr<ScoreSlot[]> score_cache_;
  size_t score_cache_size_{0};
  // Optional runtime-verified bf16 upper-bound cache for multi-term OR
  // Block-Max MaxScore pruning. Charged to MemoryLimitPool and released on
  // reader destruction.
  std::once_flag or_cache_once_;
  std::unique_ptr<std::atomic<uint16_t>[]> or_block_norms_;
  std::unique_ptr<std::atomic<uint8_t>[]> or_block_max_tf_;
  std::unique_ptr<std::atomic<uint64_t>[]> or_block_validated_;
  size_t or_block_count_{0};
  std::unique_ptr<std::atomic<uint64_t>[]> or_term_norms_;
  size_t or_term_slots_{0};
  size_t or_cache_charged_bytes_{0};
  // Lazily precomputed 1D BM25 TF-length normalization lookup tables for tf in
  // [1, 8] and dl in [1, 511] matching scorer_.params() and
  // scorer_.stats().avg_doc_len() bit-for-bit under FE_TONEAREST. Entry
  // norm_lut_[t * kNormLutSize + dl] holds norm(min(dl, t + 1), dl), and
  // dl_bound_lut_[dl * 4 .. dl * 4 + 3] holds {norm(1, dl), norm(2, dl),
  // norm(4, dl), norm(8, dl)} contiguously for fast length-based pruning.
  static constexpr uint32_t kNormLutSize = 512;
  static constexpr uint32_t kNormLutMaxTf = 8;
  std::once_flag norm_lut_once_;
  bool norm_lut_valid_{false};
  std::array<float, kNormLutMaxTf * kNormLutSize> norm_lut_{};
  alignas(16) std::array<float, kNormLutSize * 4> dl_bound_lut_{};
};

}  // namespace zvec::fts
