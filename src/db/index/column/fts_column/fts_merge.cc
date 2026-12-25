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

#include "fts_merge.h"
#include <algorithm>

namespace zvec::fts {
namespace {

Status Corrupt() {
  return Status::InternalError("Inconsistent FTS merge source");
}

bool IsCancelled(const std::atomic<bool> *stop_flag) {
  return stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed);
}

struct Input {
  FtsFieldSource::Ptr source;
  uint64_t offset;
  FtsSourceTerms::Ptr terms;
  std::optional<FtsSourceTerm> head;
};
static_assert(sizeof(Input) <= FtsMergeBudget::kInputBytes);

Status Advance(Input *input) {
  // Release the previous value before reading the next one. Legacy adapters
  // may retain complete values, so overlapping old/new heads is not free.
  input->head.reset();
  auto next = input->terms->next();
  if (!next) {
    return next.error();
  }
  input->head = std::move(*next);
  if (input->head && !input->head->reader) {
    return Corrupt();
  }
  return Status::OK();
}

Status CopyPostings(Input &input, const roaring::Roaring &deletions,
                    FtsFieldWriter *writer, bool *started,
                    const FtsSourceTerm &term,
                    const std::atomic<bool> *stop_flag) {
  auto postings = input.head->reader->postings();
  if (!postings) {
    return postings.error();
  }
  uint64_t count = 0;
  uint32_t previous = 0;
  for (;;) {
    if ((count & 4095u) == 0 && IsCancelled(stop_flag)) {
      return Status::Cancelled();
    }
    auto doc = (*postings)->next();
    if (!doc) {
      return doc.error();
    }
    if (*doc == UINT32_MAX) {
      break;
    }
    if (*doc >= input.source->statistics().rows ||
        (count != 0 && *doc <= previous)) {
      return Corrupt();
    }
    previous = *doc;
    ++count;
    const uint32_t scan_row = static_cast<uint32_t>(input.offset + *doc);
    if (deletions.contains(scan_row)) {
      continue;
    }
    auto payload = (*postings)->merge_payload();
    if (!payload) {
      return payload.error();
    }
    if (!*started) {
      auto status = writer->begin_term(term.key);
      if (!status.ok()) {
        return status;
      }
      *started = true;
    }
    const auto target =
        static_cast<uint32_t>(scan_row - deletions.rank(scan_row));
    if (payload->tf <= 128) {
      auto raw = (*postings)->current_raw_positions(*input.head->reader, *doc,
                                                    /*retain_windows=*/true);
      if (!raw) {
        return raw.error();
      }
      if (raw->supported) {
        auto status = writer->add_posting_encoded(
            target, payload->tf, raw->encoded, raw->single_position,
            payload->expected_length);
        if (!status.ok()) {
          return status;
        }
        continue;
      }
    }
    auto positions = (*postings)->current_positions(*input.head->reader, *doc,
                                                    /*retain_windows=*/true);
    if (!positions) {
      return positions.error();
    }
    auto status = writer->add_posting(
        target, payload->tf, [&]() { return (*positions)->next(); },
        payload->expected_length);
    if (!status.ok()) {
      return status;
    }
  }
  return count == input.head->reader->df() ? Status::OK() : Corrupt();
}

}  // namespace

bool FtsCompactionBudget::add(Estimate &input) {
  bool fits = budget_.add(input.bytes);
  if (!fits && input.measure) {
    input.bytes = std::min(input.bytes, input.measure());
    input.measure = {};
    fits = budget_.add(input.bytes);
  }
  while (!fits && !pending_.empty()) {
    auto &previous = pending_.back();
    // Only refund bytes already charged. Failed probes leave the existing
    // bound in place and cannot enlarge the reducer's workspace.
    budget_.remaining_ +=
        previous.bytes - std::min(previous.bytes, previous.measure());
    pending_.pop_back();
    fits = budget_.add(input.bytes);
  }
  if (fits && input.measure) {
    // A later field can still split this group. Keep the unmeasured probe
    // on the input so the next group can refine its bound if necessary.
    pending_.push_back(input);
  }
  return fits;
}

Result<format::FieldMetadata> MergeFtsField(
    const std::vector<FtsFieldSource::Ptr> &inputs,
    const roaring::Roaring &deletions, FtsMergePolicy policy,
    format::FieldMetadata metadata, FtsContainerWriter *container,
    uint32_t field_ordinal, BM25Params params,
    const std::atomic<bool> *stop_flag) {
  if (IsCancelled(stop_flag)) {
    return tl::make_unexpected(Status::Cancelled());
  }
  if (!container || inputs.empty() ||
      (policy == FtsMergePolicy::kCoalesceRuns && !deletions.isEmpty()) ||
      (policy == FtsMergePolicy::kRewrite &&
       (inputs.size() != 1 || !deletions.isEmpty()))) {
    return tl::make_unexpected(Status::InvalidArgument("Invalid FTS merge"));
  }
  // In addition to these heads, one legacy position value (at most 64 MiB)
  // may be retained while copying a posting. Custom positions remain paged.
  FtsMergeBudget budget;
  uint64_t rows = 0;
  uint64_t scoring_documents = 0;
  for (const auto &source : inputs) {
    if (!source ||
        source->statistics().scoring_documents > source->statistics().rows ||
        !format::ValidRange(rows, source->statistics().rows, UINT32_MAX)) {
      return tl::make_unexpected(Status::InvalidArgument("Invalid FTS rows"));
    }
    // Include each cursor even for an empty source, and check the complete
    // reservation before allocating the cursor array or opening any heads.
    if (!budget.add(source->term_workspace_limit())) {
      return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                        "FTS merge workspace exceeded"});
    }
    rows += source->statistics().rows;
    scoring_documents += source->statistics().scoring_documents;
  }
  std::vector<Input> cursors;
  cursors.reserve(inputs.size());
  uint64_t offset = 0;
  for (const auto &source : inputs) {
    cursors.push_back({source, offset, {}, {}});
    offset += source->statistics().rows;
  }
  if (!deletions.isEmpty() && deletions.maximum() >= rows) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS deletion outside forward row domain"));
  }
  const uint64_t target_rows = rows - deletions.cardinality();
  metadata.scoring_document_count =
      policy == FtsMergePolicy::kCompact ? target_rows : scoring_documents;
  metadata.total_tokens = metadata.present_count = 0;
  // Validate each source's exact statistics and establish target counts before
  // constructing the writer/scorer. No per-row remap or length vector exists.
  for (const auto &input : cursors) {
    uint64_t tokens = 0, present = 0;
    for (uint64_t row = 0; row < input.source->statistics().rows; ++row) {
      if ((row & 4095u) == 0 && IsCancelled(stop_flag)) {
        return tl::make_unexpected(Status::Cancelled());
      }
      auto doc = input.source->document(static_cast<uint32_t>(row));
      if (!doc) {
        return tl::make_unexpected(doc.error());
      }
      if (!doc->present && doc->length != 0) {
        return tl::make_unexpected(Corrupt());
      }
      tokens += doc->length;
      present += doc->present ? 1 : 0;
      if (!deletions.contains(static_cast<uint32_t>(input.offset + row))) {
        metadata.total_tokens += doc->length;
        metadata.present_count += doc->present ? 1 : 0;
      }
    }
    if (tokens != input.source->statistics().total_tokens ||
        present != input.source->statistics().present) {
      return tl::make_unexpected(Corrupt());
    }
  }
  auto writer = FtsFieldWriter::Create(target_rows, std::move(metadata), params,
                                       container->workspace());
  if (!writer) {
    return tl::make_unexpected(writer.error());
  }
  uint32_t output_row = 0;
  for (auto &input : cursors) {
    for (uint64_t row = 0; row < input.source->statistics().rows; ++row) {
      if ((row & 4095u) == 0 && IsCancelled(stop_flag)) {
        return tl::make_unexpected(Status::Cancelled());
      }
      if (deletions.contains(static_cast<uint32_t>(input.offset + row))) {
        continue;
      }
      auto doc = input.source->document(static_cast<uint32_t>(row));
      if (!doc) {
        return tl::make_unexpected(doc.error());
      }
      auto status =
          (*writer)->add_document(output_row++, doc->present, doc->length);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
    }
    auto terms = input.source->terms();
    if (!terms) {
      return tl::make_unexpected(terms.error());
    }
    input.terms = std::move(*terms);
    auto status = Advance(&input);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  auto status = (*writer)->finish_documents();
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  uint64_t merged_terms = 0;
  for (;;) {
    if ((merged_terms++ & 255u) == 0 && IsCancelled(stop_flag)) {
      return tl::make_unexpected(Status::Cancelled());
    }
    size_t minimum = cursors.size();
    for (size_t i = 0; i < cursors.size(); ++i) {
      if (!cursors[i].head) {
        continue;
      }
      if (minimum == cursors.size()) {
        minimum = i;
        continue;
      }
      if (format::CompareTerms(cursors[i].head->key,
                               cursors[minimum].head->key) < 0) {
        minimum = i;
      }
    }
    if (minimum == cursors.size()) {
      break;
    }
    std::vector<size_t> matching;
    bool started = false;
    for (size_t i = 0; i < cursors.size(); ++i) {
      if (!cursors[i].head) {
        continue;
      }
      if (format::CompareTerms(cursors[i].head->key,
                               cursors[minimum].head->key) == 0) {
        matching.push_back(i);
        status = CopyPostings(cursors[i], deletions, writer->get(), &started,
                              *cursors[minimum].head, stop_flag);
        if (!status.ok()) {
          return tl::make_unexpected(status);
        }
      }
    }
    // A term with all postings deleted must not leave a DF=0 dictionary entry.
    if (started) {
      status = (*writer)->end_term();
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
    }
    for (size_t i : matching) {
      status = Advance(&cursors[i]);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
    }
  }
  return (*writer)->finish(container, field_ordinal);
}

}  // namespace zvec::fts
