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

#include <functional>
#include "fts_stream.h"

namespace zvec::fts {

constexpr size_t kLongPositionHeaderBytes = 32;

using FtsPositionSource = std::function<Result<std::optional<uint32_t>>()>;

// TF<=128 uses one counted position block. Longer documents use fixed
// 128-position subblocks and a 32-byte document header referencing a paged,
// fixed-record directory in position_index. Sparse posting checkpoints share
// that section. TF selects the representation; it is never a sentinel value.
class FtsPositionsWriter {
 public:
  static Result<std::unique_ptr<FtsPositionsWriter>> Create(
      const std::shared_ptr<FtsSpoolWorkspace> &workspace);
  Result<format::ByteRange> append_document(uint32_t tf,
                                            const FtsPositionSource &source);
  Result<format::ByteRange> append_document(uint32_t tf,
                                            const uint32_t *positions);
  // Append pre-validated canonical varint-encoded positions for tf <= 128.
  Result<format::ByteRange> append_encoded_short(uint32_t tf,
                                                 std::string_view encoded);
  uint64_t data_size() const {
    return data_->size();
  }
  uint64_t index_size() const {
    return index_->size();
  }
  Status append_checkpoints(std::string_view bytes) {
    return index_->append(bytes);
  }
  Status finish(FtsContainerWriter *container, uint32_t field_ordinal);

 private:
  FtsPositionsWriter() = default;
  Result<format::ByteRange> append_document_impl(
      uint32_t tf, const FtsPositionSource &source, const uint32_t *positions);
  std::unique_ptr<FtsSpool> data_, index_;
  bool finished_{false};
  Status status_;
};

// One current decoded subblock and two charged page caches, independent of TF.
// Optional-empty is EOF; UINT32_MAX is a valid position. Failures are sticky,
// and every returned value retains a live file owner through this cursor.
class FtsPositionCursor {
 public:
  static Result<std::unique_ptr<FtsPositionCursor>> Open(
      FtsContainerReader::Pointer container, uint32_t field_ordinal,
      format::ByteRange document, uint32_t tf);
  static std::unique_ptr<FtsPositionCursor> Inline(
      FtsContainerReader::Pointer owner, uint32_t position);
  Result<std::optional<uint32_t>> next();
  Result<std::optional<uint32_t>> seek_ge(uint32_t target);

 private:
  friend class FtsPostingCursor;
  static Result<std::unique_ptr<FtsPositionCursor>> Open(
      const FtsSectionReader::Layout &data,
      const FtsSectionReader::Layout &index, format::ByteRange document,
      uint32_t tf);
  struct Record {
    uint32_t first{0};
    uint32_t last{0};
    uint32_t count{0};
    format::ByteRange bytes;
  };
  FtsPositionCursor() = default;
  Result<Record> record(uint64_t ordinal);
  Status load(uint64_t ordinal);
  std::optional<FtsSectionReader> data_, index_;
  format::ByteRange document_, directory_;
  uint32_t tf_{0};
  uint64_t block_count_{0};
  uint64_t block_ordinal_{0};
  format::PositionBlock block_;
  uint32_t within_{0};
  bool started_{false};
  bool eof_{false};
  Status status_;
  FtsContainerReader::Pointer inline_owner_;
  std::optional<uint32_t> inline_position_;
};

}  // namespace zvec::fts
