// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "fts_active_buffer.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <stdexcept>
#include <zvec/ailego/internal/platform.h>
#include "db/common/typedef.h"
#include "db/index/common/manifest_codec.h"
#include "tokenizer/tokenizer_factory.h"
#include "fts_pipeline.h"
#include "fts_schema_metadata.h"

namespace zvec::fts {
namespace {

Status Full() {
  return {StatusCode::RESOURCE_EXHAUSTED,
          "FTS active or document budget exhausted"};
}

// One non-growing allocation. Every provisional object is trivially
// destructible: rolling back a failed document only rewinds the frontier.
class Arena {
 public:
  explicit Arena(size_t size) : size_(size) {}
  bool allocate() {
    data_.reset(new (std::nothrow) char[size_]);
    return static_cast<bool>(data_);
  }
  void release() {
    data_.reset();
    used = sort_bytes = 0;
  }
  template <typename T>
  T *array(size_t count = 1) {
    static_assert(std::is_trivially_destructible_v<T>);
    const size_t padding = (0 - used) & (alignof(T) - 1);
    const size_t sort_padding = sort_bytes ? alignof(void *) - 1 : 0;
    const size_t available = size_ - used - sort_bytes - sort_padding;
    constexpr size_t stride = sizeof(T[1]);
    if (padding > available || count > (available - padding) / stride) {
      return nullptr;
    }
    T *out = reinterpret_cast<T *>(data_.get() + used + padding);
    std::uninitialized_value_construct_n(out, count);
    used += padding + count * stride;
    return out;
  }
  // Reserve the pointer to be sorted at freeze, including final alignment.
  bool reserve_key() {
    if (size_ - used - sort_bytes < sizeof(void *) * 2) {
      return false;
    }
    sort_bytes += sizeof(void *);
    return true;
  }
  size_t used{0}, sort_bytes{0};

 private:
  std::unique_ptr<char[]> data_;
  size_t size_;
};

// Most row/term pairs have at most two occurrences. Keep both positions in
// the posting itself, and append longer lists as unsigned position deltas.
struct PositionChunk {
  PositionChunk *next{nullptr};
  uint8_t used{0};
  std::array<uint8_t, 23> bytes{};
};

struct PositionList {
  uint32_t first{0}, auxiliary{0};
  PositionChunk head;
};

struct Posting {
  Posting *next{nullptr};
  uint32_t row{0}, tf{0};
  union {
    uint32_t inlined[2]{};
    PositionList *list;
  };
};

struct Entry {
  Entry *collision{nullptr};
  std::string_view key;
  size_t hash{0};
  uint32_t field{0}, df{0};
  Posting *head{nullptr}, *tail{nullptr};
};

struct RowLocation {
  static constexpr uint32_t kPageRows = 64;
  uint32_t block, within;
  uint32_t page() const {
    return within / kPageRows;
  }
  uint32_t offset() const {
    return within % kPageRows;
  }
  explicit RowLocation(uint32_t row) {
    // Directory slot n covers 2^n rows starting at 2^n - 1.
    uint32_t value = row + 1;
    block = 31u - static_cast<uint32_t>(ailego_clz32(value));
    within = value - (uint32_t{1} << block);
  }
};

struct Field {
  format::FieldMetadata metadata;
  FtsSourceStatistics stats;
  std::array<FtsDocumentLength **, 32> documents{};
  Entry **ordered{nullptr};
  uint32_t terms{0};

  FtsDocumentLength document(uint32_t row) const {
    RowLocation loc(row);
    return documents[loc.block][loc.page()][loc.offset()];
  }
};

struct Data {
  Data(size_t bytes, size_t fixed, size_t prepare,
       std::shared_ptr<FtsWriteBudget> shared, FtsWritingSchema::Ptr config)
      : budget(std::move(shared)),
        schema(std::move(config)),
        arena(bytes - fixed),
        active_limit(bytes),
        prepare_limit(prepare) {}
  Status start_arena() {
    if (table) {
      return Status::OK();
    }
    auto lease = budget->reserve(FtsWriteBudget::Part::Active, active_limit);
    if (!lease) {
      return lease.error();
    }
    if (!arena.allocate()) {
      return Full();
    }
    try {
      fields.resize(schema->fields().size());
      for (size_t i = 0; i < fields.size(); ++i) {
        fields[i].metadata.name = schema->fields()[i].name;
        fields[i].metadata.analysis_identity =
            schema->fields()[i].analyzer->identity;
      }
    } catch (const std::bad_alloc &) {
      release_empty_arena();
      return Full();
    }
    table = arena.array<Entry *>(buckets);
    if (!table) {
      release_empty_arena();
      return Full();
    }
    arena_lease = std::move(*lease);
    return Status::OK();
  }
  void release_empty_arena() {
    table = nullptr;
    std::vector<Field>().swap(fields);
    arena.release();
    arena_lease = {};
  }
  static size_t hash_key(uint32_t field, std::string_view key) {
    return std::hash<std::string_view>{}(key) ^ (field * size_t{2654435761u});
  }
  Entry *find(uint32_t field, std::string_view key, size_t hash) const {
    if (!table) {
      return nullptr;
    }
    for (auto *it = table[hash & (buckets - 1)]; it; it = it->collision) {
      if (it->hash == hash && it->field == field && it->key == key) {
        return it;
      }
    }
    return nullptr;
  }
  std::shared_ptr<FtsWriteBudget> budget;
  std::shared_ptr<FtsReadBudget> read_budget;
  FtsWritingSchema::Ptr schema;
  FtsWriteBudget::Lease arena_lease;
  Arena arena;
  size_t active_limit, prepare_limit, buckets{0};
  Entry **table{nullptr};
  std::vector<Field> fields;
  uint32_t rows{0};
  bool preparing{false}, frozen{false};
};

class PositionCursor final : public FtsReadPosition {
 public:
  PositionCursor(std::shared_ptr<Data> data, Posting *posting)
      : data_(std::move(data)),
        posting_(posting),
        chunk_(posting->tf > 2 ? &posting->list->head : nullptr) {}
  Result<std::optional<uint32_t>> next() override {
    if (count_ == posting_->tf) {
      current_.reset();
    } else if (posting_->tf <= 2) {
      current_ = posting_->inlined[count_++];
    } else if (count_++ >= posting_->tf - posting_->list->auxiliary) {
      current_ = UINT32_MAX;
    } else if (count_ == 1) {
      current_ = posting_->list->first;
    } else {
      uint32_t delta = 0;
      for (unsigned shift = 0;; shift += 7) {
        if (offset_ == chunk_->used) {
          chunk_ = chunk_->next;
          offset_ = 0;
        }
        const auto byte = chunk_->bytes[offset_++];
        delta |= uint32_t{byte & 0x7fu} << shift;
        if (!(byte & 0x80u)) {
          break;
        }
      }
      *current_ += delta;
    }
    return current_;
  }
  Result<std::optional<uint32_t>> seek_ge(uint32_t target) override {
    while ((!current_ || *current_ < target) && count_ < posting_->tf) {
      auto moved = next();
      if (!moved) {
        return moved;
      }
    }
    if (current_ && *current_ < target) {
      current_.reset();
    }
    return current_;
  }

 private:
  std::shared_ptr<Data> data_;
  Posting *posting_;
  PositionChunk *chunk_;
  uint8_t offset_{0};
  uint32_t count_{0};
  std::optional<uint32_t> current_;
};

class PostingCursor final : public FtsReadPosting {
 public:
  PostingCursor(std::shared_ptr<Data> data, Entry *term)
      : data_(std::move(data)), field_(term->field), following_(term->head) {}
  Result<uint32_t> next() override {
    current_ = following_;
    if (current_) {
      following_ = current_->next;
    }
    return current_ ? current_->row : UINT32_MAX;
  }
  Result<uint32_t> advance(uint32_t target) override {
    while ((!current_ || current_->row < target) && following_) {
      auto moved = next();
      if (!moved) {
        return moved;
      }
    }
    if (current_ && current_->row < target) {
      current_ = nullptr;
    }
    return current_ ? current_->row : UINT32_MAX;
  }
  Result<FtsReadPayload> payload() override {
    if (!current_) {
      return tl::make_unexpected(
          Status::InvalidArgument("No current FTS posting"));
    }
    return FtsReadPayload{current_->tf,
                          data_->fields[field_].document(current_->row).length};
  }
  Result<FtsPostingBatch> next_batch() override {
    if (!following_) {
      current_ = nullptr;
      return FtsPostingBatch{};
    }
    if (!batch_) {
      auto lease = data_->read_budget->reserve(sizeof(Batch));
      if (!lease) {
        return tl::make_unexpected(lease.error());
      }
      batch_lease_ = std::move(*lease);
      batch_ = std::make_unique<Batch>();
    }
    const auto &field = data_->fields[field_];
    uint32_t count = 0;
    do {
      current_ = following_;
      following_ = current_->next;
      batch_->docs[count] = current_->row;
      batch_->tfs[count] = current_->tf;
      batch_->lengths[count] = field.document(current_->row).length;
      ++count;
    } while (following_ && count < FtsPostingBatch::kCapacity);
    return FtsPostingBatch{count, batch_->docs.data(), batch_->tfs.data(),
                           batch_->lengths.data()};
  }
  Result<FtsReadPosition::Ptr> current_positions(const FtsReadTerm &,
                                                 uint32_t row, bool) override {
    if (!current_ || current_->row != row) {
      return tl::make_unexpected(
          Status::InvalidArgument("No current FTS position list"));
    }
    return std::make_unique<PositionCursor>(data_, current_);
  }
  Result<Bound> bound(uint32_t, float) override {
    return Bound{std::numeric_limits<float>::infinity(), UINT32_MAX};
  }

 private:
  struct Batch {
    std::array<uint32_t, FtsPostingBatch::kCapacity> docs, tfs, lengths;
  };
  std::shared_ptr<void> batch_lease_;
  std::unique_ptr<Batch> batch_;
  std::shared_ptr<Data> data_;
  uint32_t field_;
  Posting *current_{nullptr}, *following_;
};

class ActiveTerm final : public FtsReadTerm {
 public:
  ActiveTerm(std::shared_ptr<Data> data, Entry *entry)
      : data_(std::move(data)), entry_(entry), hint_(entry->head) {}
  uint64_t df() const override {
    return entry_->df;
  }
  Status collect_topk(const FtsTermTopK &out, uint32_t begin,
                      uint32_t end) const override {
    const auto &field = data_->fields[entry_->field];
    for (auto *p = entry_->head; p; p = p->next) {
      if (p->row >= end - begin) {
        return Status::InternalError("Active posting outside its row domain");
      }
      const uint32_t doc = begin + p->row;
      if (!out.filter || !out.filter->is_filtered(doc)) {
        out.add(doc, p->tf, field.document(p->row).length);
      }
    }
    return Status::OK();
  }
  float max_score(float) const override {
    return std::numeric_limits<float>::infinity();
  }
  Result<FtsReadPosting::Ptr> postings() const override {
    return std::make_unique<PostingCursor>(data_, entry_);
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    // Phrase and merge callers normally visit documents monotonically.
    // Cursor instances remain independent even for repeated phrase terms.
    Posting *posting = hint_.load(std::memory_order_relaxed);
    if (posting->row > doc) {
      posting = entry_->head;
    }
    while (posting && posting->row < doc) {
      posting = posting->next;
    }
    if (!posting || posting->row != doc) {
      return tl::make_unexpected(
          Status::InvalidArgument("No FTS positions for row"));
    }
    hint_.store(posting, std::memory_order_relaxed);
    return std::make_unique<PositionCursor>(data_, posting);
  }

 private:
  std::shared_ptr<Data> data_;
  Entry *entry_;
  mutable std::atomic<Posting *> hint_;
};

class ActiveReader final : public FtsSegmentReader {
 public:
  ActiveReader(std::shared_ptr<Data> data, uint32_t field)
      : data_(std::move(data)),
        field_(field),
        empty_(data_->rows == 0),
        scorer_(std::make_shared<BM25Scorer>()) {
    if (!empty_) {
      const auto &stats = data_->fields[field_].stats;
      scorer_->update_stats(stats.scoring_documents, stats.total_tokens);
    }
  }
  BM25ScorerPtr scorer() const override {
    return scorer_;
  }
  bool supports_batches(bool) const override {
    return true;
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view key) const override {
    // The first reservation may initialize or roll back an empty hash table
    // concurrently with readers of the previously published empty root.
    if (empty_) {
      return FtsReadTerm::Ptr{};
    }
    auto *entry = data_->find(field_, key, Data::hash_key(field_, key));
    if (!entry) {
      return FtsReadTerm::Ptr{};
    }
    return std::make_shared<ActiveTerm>(data_, entry);
  }

 private:
  std::shared_ptr<Data> data_;
  uint32_t field_;
  bool empty_;
  BM25ScorerPtr scorer_;
};

class ActiveTerms final : public FtsSourceTerms {
 public:
  ActiveTerms(std::shared_ptr<Data> data, const Field &field)
      : data_(std::move(data)), ordered_(field.ordered), count_(field.terms) {}
  Result<std::optional<FtsSourceTerm>> next() override {
    if (index_ == count_) {
      return std::optional<FtsSourceTerm>{};
    }
    auto *entry = ordered_[index_++];
    FtsSourceTerm term;
    term.key.assign(entry->key);
    term.reader = std::make_shared<ActiveTerm>(data_, entry);
    return std::optional<FtsSourceTerm>{std::move(term)};
  }

 private:
  std::shared_ptr<Data> data_;
  Entry *const *ordered_;
  uint32_t count_, index_{0};
};

class ActiveSource final : public FtsFrozenFieldSource {
 public:
  ActiveSource(std::shared_ptr<Data> data, uint32_t field)
      : data_(std::move(data)),
        field_(data_->fields.empty() ? empty_ : data_->fields[field]) {
    if (data_->fields.empty()) {
      empty_.metadata.name = data_->schema->fields()[field].name;
      empty_.metadata.analysis_identity =
          data_->schema->fields()[field].analyzer->identity;
    }
  }
  const FtsSourceStatistics &statistics() const override {
    return field_.stats;
  }
  const format::FieldMetadata &metadata() const override {
    return field_.metadata;
  }
  uint64_t term_workspace_limit() const override {
    return 16 * 1024;
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    if (row >= data_->rows) {
      return tl::make_unexpected(
          Status::InvalidArgument("FTS row outside buffer"));
    }
    return field_.document(row);
  }
  Result<FtsSourceTerms::Ptr> terms() const override {
    return std::make_unique<ActiveTerms>(data_, field_);
  }
  Result<format::FieldMetadata> write_field(format::FieldMetadata metadata,
                                            FtsContainerWriter *container,
                                            uint32_t ordinal) const override {
    metadata.total_tokens = field_.stats.total_tokens;
    metadata.scoring_document_count = field_.stats.scoring_documents;
    metadata.present_count = field_.stats.present;
    auto writer = FtsFieldWriter::Create(data_->rows, std::move(metadata), {},
                                         container->workspace());
    if (!writer) {
      return tl::make_unexpected(writer.error());
    }
    for (uint32_t row = 0; row < data_->rows; ++row) {
      const auto doc = field_.document(row);
      auto status = (*writer)->add_document(row, doc.present, doc.length);
      CHECK_RETURN_STATUS_EXPECTED(status);
    }
    auto status = (*writer)->finish_documents();
    CHECK_RETURN_STATUS_EXPECTED(status);
    for (uint32_t i = 0; i < field_.terms; ++i) {
      const auto *entry = field_.ordered[i];
      status = (*writer)->begin_term(entry->key);
      CHECK_RETURN_STATUS_EXPECTED(status);
      uint32_t df = 0;
      for (auto *posting = entry->head; posting; posting = posting->next) {
        if (posting->tf <= 2) {
          status = (*writer)->add_posting(posting->row, posting->inlined,
                                          posting->tf);
        } else {
          PositionCursor positions(data_, posting);
          status = (*writer)->add_posting(posting->row, posting->tf,
                                          [&] { return positions.next(); });
        }
        CHECK_RETURN_STATUS_EXPECTED(status);
        ++df;
      }
      if (df != entry->df) {
        return tl::make_unexpected(
            Status::InternalError("FTS active posting count mismatch"));
      }
      status = (*writer)->end_term();
      CHECK_RETURN_STATUS_EXPECTED(status);
    }
    return (*writer)->finish(container, ordinal);
  }

 private:
  std::shared_ptr<Data> data_;
  Field empty_;
  const Field &field_;
};

struct PendingPosting {
  Entry *entry;
  Posting *posting;
  PositionChunk *tail;
  uint32_t last_primary;
  uint32_t collision;  // One-based pending posting index.
};

Status AppendDelta(Arena &arena, PositionChunk *&tail, uint32_t delta) {
  do {
    if (tail->used == tail->bytes.size()) {
      auto *next = arena.array<PositionChunk>();
      if (!next) {
        return Full();
      }
      tail->next = next;
      tail = next;
    }
    const auto byte = static_cast<uint8_t>(delta & 0x7f);
    delta >>= 7;
    tail->bytes[tail->used++] = delta ? byte | 0x80 : byte;
  } while (delta);
  return Status::OK();
}

Status AppendPosition(Arena &arena, PendingPosting &pending, uint32_t pos) {
  auto &p = *pending.posting;
  if (pos != UINT32_MAX && pos < pending.last_primary) {
    return Status::InvalidArgument("FTS term positions must be nondecreasing");
  }
  if (p.tf < 2) {
    p.inlined[p.tf] = pos;
    if (p.tf == 1 && p.inlined[0] == UINT32_MAX) {
      std::swap(p.inlined[0], p.inlined[1]);
    }
  } else {
    if (p.tf == 2) {
      auto *list = arena.array<PositionList>();
      if (!list) {
        return Full();
      }
      list->first = p.inlined[0];
      list->auxiliary =
          (p.inlined[0] == UINT32_MAX) + (p.inlined[1] == UINT32_MAX);
      pending.tail = &list->head;
      if (list->auxiliary == 0) {
        auto status =
            AppendDelta(arena, pending.tail, p.inlined[1] - list->first);
        CHECK_RETURN_STATUS(status);
      }
      p.list = list;
    }
    if (pos == UINT32_MAX) {
      ++p.list->auxiliary;
    } else if (p.tf == p.list->auxiliary) {
      p.list->first = pos;
    } else {
      auto status =
          AppendDelta(arena, pending.tail, pos - pending.last_primary);
      CHECK_RETURN_STATUS(status);
    }
  }
  if (pos != UINT32_MAX) {
    pending.last_primary = pos;
  }
  ++p.tf;
  return Status::OK();
}

struct PendingField {
  FtsDocumentLength document;
  FtsDocumentLength **new_directory{nullptr};
  FtsDocumentLength *new_page{nullptr};
};

}  // namespace

struct PreparedFtsDocument::Impl {
  Impl(std::shared_ptr<Data> owner, FtsWriteBudget::Lease lease)
      : data(std::move(owner)),
        prepare_lease(std::move(lease)),
        mark(data->arena.used),
        sort_mark(data->arena.sort_bytes) {}
  ~Impl() {
    if (data) {
      observe_vectors();
      data->arena.used = mark;
      data->arena.sort_bytes = sort_mark;
      data->preparing = false;
      if (!data->rows) {
        data->release_empty_arena();
      }
    }
  }
  Status add(uint32_t field, std::string_view key, uint32_t position);
  void observe_vectors() const {
    data->budget->observe_prepare(
        fields.capacity() * sizeof(PendingField) +
            postings.capacity() * sizeof(PendingPosting) +
            buckets.capacity() * sizeof(uint32_t),
        data->arena.used);
  }

  std::shared_ptr<Data> data;
  FtsWriteBudget::Lease prepare_lease;
  size_t mark, sort_mark;
  bool exceeds_prepare_limit{false};
  std::vector<PendingField> fields;
  std::vector<PendingPosting> postings;
  std::vector<uint32_t> buckets;
};

Status PreparedFtsDocument::Impl::add(uint32_t field, std::string_view key,
                                      uint32_t position) {
  if (key.size() > kMaxTokenBytes) {
    return Status::InvalidArgument(
        "FTS token exceeds maximum supported length");
  }
  auto &arena = data->arena;
  const auto hash = Data::hash_key(field, key);
  uint32_t id = buckets.empty() ? 0 : buckets[hash & (buckets.size() - 1)];
  while (id) {
    const auto &p = postings[id - 1];
    if (p.entry->hash == hash && p.entry->field == field &&
        p.entry->key == key) {
      break;
    }
    id = p.collision;
  }
  if (!id) {
    if (postings.size() >= buckets.size()) {
      // Budget for simultaneous old/new vectors, allocator rounding and per-
      // field state.
      size_t capacity = buckets.empty() ? 8 : buckets.size() * 2;
      if (capacity > UINT32_MAX ||
          capacity >
              (data->prepare_limit - fields.capacity() * sizeof(PendingField)) /
                  (3 * (sizeof(PendingPosting) + sizeof(uint32_t)))) {
        exceeds_prepare_limit = true;
        return Full();
      }
      postings.reserve(capacity);
      buckets.assign(capacity, 0);
      for (size_t i = 0; i < postings.size(); ++i) {
        auto &p = postings[i];
        size_t slot = p.entry->hash & (capacity - 1);
        p.collision = buckets[slot];
        buckets[slot] = static_cast<uint32_t>(i + 1);
      }
    }
    auto &head = buckets[hash & (buckets.size() - 1)];
    auto *entry = data->find(field, key, hash);
    if (!entry) {
      entry = arena.array<Entry>();
      auto *bytes = arena.array<char>(key.size());
      if (!entry || !bytes || !arena.reserve_key()) {
        return Full();
      }
      if (!key.empty()) {
        std::memcpy(bytes, key.data(), key.size());
      }
      entry->key = {bytes, key.size()};
      entry->field = field;
      entry->hash = hash;
    }
    auto *posting = arena.array<Posting>();
    if (!posting) {
      return Full();
    }
    posting->row = data->rows;
    postings.push_back({entry, posting, nullptr, 0, head});
    id = head = static_cast<uint32_t>(postings.size());
  }
  auto &p = postings[id - 1];
  auto &length = fields[field].document.length;
  if (length == UINT32_MAX) {
    return Status::InvalidArgument("FTS field length exceeds uint32");
  }
  auto status = AppendPosition(arena, p, position);
  CHECK_RETURN_STATUS(status);
  ++length;
  return Status::OK();
}

struct FtsActiveBuffer::Impl {
  std::shared_ptr<Data> data;
};

PreparedFtsDocument::PreparedFtsDocument(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
PreparedFtsDocument::~PreparedFtsDocument() = default;
FtsActiveBuffer::FtsActiveBuffer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
FtsActiveBuffer::~FtsActiveBuffer() = default;

Status FtsWritingAnalyzer::CheckInputSize(size_t bytes, size_t limit) {
  if (bytes > std::min(limit, FtsWriteBudget::kMaxDocumentBytes)) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "FTS field exceeds the analyzer input byte limit"};
  }
  return Status::OK();
}

Result<std::vector<Token>> FtsWritingAnalyzer::analyze(std::string_view text,
                                                       size_t limit) const {
  auto status = CheckInputSize(text.size(), limit);
  CHECK_RETURN_STATUS_EXPECTED(status);
  try {
    const auto &ready = pipeline.get();
    if (!ready) {
      return tl::make_unexpected(ready.error());
    }
    return (*ready)->process(std::string(text));
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "Cannot allocate FTS analysis buffer"});
  } catch (const std::length_error &) {
    return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS analysis buffer exceeds capacity"});
  }
}

Result<FtsWritingSchema::Ptr> FtsWritingSchema::Open(
    const FieldSchemaPtrList &fields,
    const std::shared_ptr<FtsWriteBudget> &budget) {
  if (!budget) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing FTS write budget"));
  }
  auto status = format::ValidateSchemaMetadata(fields, true);
  CHECK_RETURN_STATUS_EXPECTED(status);
  std::lock_guard lock(budget->schema_mutex_);
  auto prune = [](auto &entries) {
    entries.erase(
        std::remove_if(entries.begin(), entries.end(),
                       [](const auto &entry) { return entry.expired(); }),
        entries.end());
  };
  prune(budget->schemas_);
  prune(budget->analyzers_);
  for (const auto &entry : budget->schemas_) {
    auto existing = entry.lock();
    if (existing && existing->fields_.size() == fields.size() &&
        std::equal(existing->fields_.begin(), existing->fields_.end(),
                   fields.begin(),
                   [](const Field &a, const FieldSchema::Ptr &b) {
                     return a.name == b->name() &&
                            *a.analyzer->params == *b->index_params();
                   })) {
      return existing;
    }
  }
  size_t field_bytes = 1024 + fields.size() * (sizeof(Field) + 64);
  for (const auto &field : fields) {
    field_bytes += 2 * field->name().size();
  }
  auto schema_lease =
      budget->reserve(FtsWriteBudget::Part::Metadata, field_bytes);
  if (!schema_lease) {
    return tl::make_unexpected(schema_lease.error());
  }
  auto schema = std::make_shared<FtsWritingSchema>();
  schema->lease_ = std::move(*schema_lease);
  schema->fields_.reserve(fields.size());
  for (const auto &field : fields) {
    auto params =
        std::static_pointer_cast<zvec::FtsIndexParams>(field->index_params());
    std::shared_ptr<const FtsWritingAnalyzer> analyzer;
    for (const auto &entry : budget->analyzers_) {
      auto existing = entry.lock();
      if (existing && *existing->params == *params) {
        analyzer = std::move(existing);
        break;
      }
    }
    if (!analyzer) {
      auto bytes = detail::FtsAnalysisMetadataBytes(
          *params, budget->limit(FtsWriteBudget::Part::Metadata));
      if (!bytes) {
        return tl::make_unexpected(bytes.error());
      }
      auto lease = budget->reserve(FtsWriteBudget::Part::Metadata, *bytes);
      if (!lease) {
        return tl::make_unexpected(lease.error());
      }
      auto owner =
          std::static_pointer_cast<zvec::FtsIndexParams>(params->clone());
      auto pipeline = detail::PrepareFtsPipeline(*owner);
      if (!pipeline) {
        return tl::make_unexpected(pipeline.error());
      }
      std::string identity;
      ManifestCodec::EncodeIndexParams(owner.get(), &identity);
      analyzer = std::make_shared<FtsWritingAnalyzer>(
          FtsWritingAnalyzer{std::move(*lease), std::move(owner),
                             std::move(identity), std::move(*pipeline)});
      budget->analyzers_.push_back(analyzer);
    }
    schema->identity_bytes_ += analyzer->identity.size() + field->name().size();
    schema->fields_.push_back({field->name(), std::move(analyzer)});
  }
  budget->schemas_.push_back(schema);
  return schema;
}

Result<std::shared_ptr<FtsActiveBuffer>> FtsActiveBuffer::Create(
    const FieldSchemaPtrList &fields, size_t active_bytes, size_t prepare_bytes,
    std::shared_ptr<FtsWriteBudget> budget,
    std::shared_ptr<FtsReadBudget> read_budget) {
  if (!budget) {
    budget = std::make_shared<FtsWriteBudget>(active_bytes, prepare_bytes);
  }
  auto schema = FtsWritingSchema::Open(fields, budget);
  if (!schema) {
    return tl::make_unexpected(schema.error());
  }
  return Create(*schema, active_bytes, prepare_bytes, budget, read_budget);
}

Result<std::shared_ptr<FtsActiveBuffer>> FtsActiveBuffer::Create(
    FtsWritingSchema::Ptr schema, size_t active_bytes, size_t prepare_bytes,
    const std::shared_ptr<FtsWriteBudget> &budget,
    const std::shared_ptr<FtsReadBudget> &read_budget) {
  const auto count = schema->fields().size();
  if (!count || prepare_bytes < count * sizeof(PendingField) + 1024) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS active configuration"));
  }
  const size_t overhead =
      1024 + count * (sizeof(Field) + 64) + 2 * schema->identity_bytes();
  if (overhead >= active_bytes || active_bytes - overhead <= 1024) {
    return tl::make_unexpected(Full());
  }
  if (active_bytes > budget->limit(FtsWriteBudget::Part::Active) ||
      prepare_bytes > budget->limit(FtsWriteBudget::Part::Prepare)) {
    return tl::make_unexpected(Status::InvalidArgument(
        "FTS writer limits exceed the shared collection budget"));
  }
  auto data = std::make_shared<Data>(active_bytes, overhead, prepare_bytes,
                                     budget, std::move(schema));
  data->read_budget = read_budget ? std::move(read_budget)
                                  : std::make_shared<FtsReadBudget>(64u << 20);
  const auto target_buckets = static_cast<uint32_t>(std::max<size_t>(
      8, std::min<size_t>(1 << 20, (active_bytes - overhead) / 256)));
  data->buckets = size_t{1} << (31 - ailego_clz32(target_buckets));
  auto impl = std::make_unique<Impl>();
  impl->data = std::move(data);
  return std::shared_ptr<FtsActiveBuffer>(new FtsActiveBuffer(std::move(impl)));
}

uint32_t FtsActiveBuffer::rows() const {
  return impl_->data->rows;
}

bool FtsActiveBuffer::preparing() const {
  return impl_->data->preparing;
}

bool FtsActiveBuffer::discard(PreparedFtsDocument &document) noexcept {
  if (!document.impl_ || document.impl_->data != impl_->data) {
    return false;
  }
  document.impl_.reset();
  return true;
}

Result<std::unique_ptr<PreparedFtsDocument>>
FtsActiveBuffer::reserve_spill_prepare(size_t reservation_bytes) {
  auto &data = *impl_->data;
  if (data.preparing || data.frozen || data.rows == UINT32_MAX) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS prepare state"));
  }
  const size_t limit = std::max(data.prepare_limit, reservation_bytes);
  auto admission = data.budget->reserve(FtsWriteBudget::Part::Prepare, limit);
  if (!admission) {
    return tl::make_unexpected(admission.error());
  }
  try {
    auto doc = std::make_unique<PreparedFtsDocument::Impl>(
        std::shared_ptr<Data>(shared_from_this(), impl_->data.get()),
        std::move(*admission));
    data.preparing = true;
    return std::unique_ptr<PreparedFtsDocument>(
        new PreparedFtsDocument(std::move(doc)));
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS spill prepare OOM"});
  }
}

Result<std::unique_ptr<PreparedFtsDocument>> FtsActiveBuffer::prepare(
    const std::vector<std::optional<std::string_view>> &fields,
    size_t reservation_bytes, Retry *retry) {
  if (retry) {
    *retry = Retry::kNone;
  }
  auto &data = *impl_->data;
  if (data.preparing || data.frozen || data.rows == UINT32_MAX ||
      fields.size() != data.schema->fields().size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS prepare state or fields"));
  }
  const size_t limit = std::max(data.prepare_limit, reservation_bytes);
  auto admission = data.budget->reserve(FtsWriteBudget::Part::Prepare, limit);
  if (!admission) {
    return tl::make_unexpected(admission.error());
  }
  try {
    auto status = data.start_arena();
    CHECK_RETURN_STATUS_EXPECTED(status);
    auto doc = std::make_unique<PreparedFtsDocument::Impl>(
        std::shared_ptr<Data>(shared_from_this(), impl_->data.get()),
        std::move(*admission));
    data.preparing = true;
    doc->fields.resize(fields.size());
    const RowLocation loc(data.rows);
    for (uint32_t i = 0; i < fields.size(); ++i) {
      auto &pending = doc->fields[i];
      const auto rows_in_block = uint32_t{1} << loc.block;
      if (loc.within == 0) {
        const auto pages = std::max(1u, rows_in_block / RowLocation::kPageRows);
        pending.new_directory = data.arena.array<FtsDocumentLength *>(pages);
        if (!pending.new_directory) {
          if (retry) {
            *retry = Retry::kRotate;
          }
          return tl::make_unexpected(Full());
        }
      }
      if (loc.offset() == 0) {
        pending.new_page = data.arena.array<FtsDocumentLength>(
            std::min(rows_in_block, RowLocation::kPageRows));
        if (!pending.new_page) {
          if (retry) {
            *retry = Retry::kRotate;
          }
          return tl::make_unexpected(Full());
        }
      }
      if (fields[i]) {
        pending.document.present = true;
        auto tokens =
            data.schema->fields()[i].analyzer->analyze(*fields[i], limit);
        if (!tokens) {
          return tl::make_unexpected(tokens.error());
        }
        for (const auto &token : *tokens) {
          status = doc->add(i, token.text, token.position);
          if (!status.ok()) {
            if (retry && status.code() == StatusCode::RESOURCE_EXHAUSTED) {
              *retry =
                  doc->exceeds_prepare_limit ? Retry::kDirect : Retry::kRotate;
            }
            return tl::make_unexpected(status);
          }
        }
      }
    }
    return std::unique_ptr<PreparedFtsDocument>(
        new PreparedFtsDocument(std::move(doc)));
  } catch (const std::bad_alloc &) {
    if (!data.rows && !data.preparing) {
      data.release_empty_arena();
    }
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS active prepare OOM"});
  }
}

void FtsActiveBuffer::apply(PreparedFtsDocument &document) noexcept {
  if (!document.impl_) {
    return;
  }
  auto &doc = *document.impl_;
  if (doc.data != impl_->data) {
    return;
  }
  auto &data = *doc.data;
  RowLocation loc(data.rows);
  for (size_t i = 0; i < doc.fields.size(); ++i) {
    auto &field = data.fields[i];
    auto &pending = doc.fields[i];
    if (pending.new_directory) {
      field.documents[loc.block] = pending.new_directory;
    }
    if (pending.new_page) {
      field.documents[loc.block][loc.page()] = pending.new_page;
    }
    field.documents[loc.block][loc.page()][loc.offset()] = pending.document;
    ++field.stats.rows;
    field.stats.present += pending.document.present;
    field.stats.scoring_documents += pending.document.present;
    field.stats.total_tokens += pending.document.length;
  }
  for (const auto &pending : doc.postings) {
    Entry *entry = pending.entry;
    if (entry->df == 0) {
      auto &bucket = data.table[entry->hash & (data.buckets - 1)];
      entry->collision = bucket;
      bucket = entry;
      ++data.fields[entry->field].terms;
    }
    if (entry->tail) {
      entry->tail->next = pending.posting;
    } else {
      entry->head = pending.posting;
    }
    entry->tail = pending.posting;
    ++entry->df;
  }
  ++data.rows;
  data.preparing = false;
  doc.observe_vectors();
  doc.data.reset();
  document.impl_.reset();
}

Result<FtsSegmentReader::Ptr> FtsActiveBuffer::reader(uint32_t field) {
  if (field >= impl_->data->schema->fields().size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS field ordinal"));
  }
  return std::make_shared<ActiveReader>(
      std::shared_ptr<Data>(shared_from_this(), impl_->data.get()), field);
}

Result<FtsFieldSource::Ptr> FtsActiveBuffer::source(uint32_t ordinal) {
  auto &data = *impl_->data;
  if (ordinal >= data.schema->fields().size() || data.preparing) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS source state or field"));
  }
  if (!data.frozen) {
    auto status = data.arena_lease.freeze();
    CHECK_RETURN_STATUS_EXPECTED(status);
    // Each distinct key prepaid one pointer. Allocate a single aligned array
    // for all fields, then sort each field's slice in place.
    size_t count = data.arena.sort_bytes / sizeof(Entry *);
    data.arena.sort_bytes = 0;
    auto **sorted = count ? data.arena.array<Entry *>(count) : nullptr;
    if (count && !sorted) {
      data.arena.sort_bytes = count * sizeof(Entry *);
      return tl::make_unexpected(Full());
    }
    for (auto &field : data.fields) {
      field.ordered = sorted;
      if (field.terms) {
        sorted += field.terms;
      }
      field.metadata.term_count = field.terms;
      field.metadata.present_count = field.stats.present;
      field.metadata.scoring_document_count = field.stats.scoring_documents;
      field.metadata.total_tokens = field.stats.total_tokens;
      field.terms = 0;
    }
    for (size_t i = 0; count && i < data.buckets; ++i) {
      for (auto *entry = data.table[i]; entry; entry = entry->collision) {
        auto &field = data.fields[entry->field];
        field.ordered[field.terms++] = entry;
      }
    }
    for (auto &field : data.fields) {
      if (!field.terms) {
        continue;
      }
      std::sort(field.ordered, field.ordered + field.terms,
                [](const Entry *a, const Entry *b) { return a->key < b->key; });
    }
    data.frozen = true;
    data.budget->observe_frozen(data.arena.used);
  }
  return std::make_shared<ActiveSource>(
      std::shared_ptr<Data>(shared_from_this(), impl_->data.get()), ordinal);
}

}  // namespace zvec::fts
