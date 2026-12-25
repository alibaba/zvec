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

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include "fts_stream.h"

namespace zvec::fts {

class FtsSpool;

// Streams sorted terms (<= kMaxTokenBytes) and metadata into two temporary
// sections, then copies them into the container.
class FtsDictionaryWriter {
 public:
  static Result<std::unique_ptr<FtsDictionaryWriter>> Create(
      const std::shared_ptr<FtsSpoolWorkspace> &workspace);
  ~FtsDictionaryWriter();
  FtsDictionaryWriter(const FtsDictionaryWriter &) = delete;
  FtsDictionaryWriter &operator=(const FtsDictionaryWriter &) = delete;
  Status add(std::string_view term, const format::TermMetadata &metadata);
  Result<uint64_t> finish(FtsContainerWriter *container,
                          uint32_t field_ordinal);

 private:
  FtsDictionaryWriter();
  void append_metadata(std::string_view encoded);
  Status flush_block();
  Status write_block(const format::DictionaryBlock &block);
  std::unique_ptr<FtsSpool> terms_, index_;
  std::string metadata_ends_, metadata_values_;
  format::DictionaryBlock pending_;
  size_t pending_bytes_{format::kDictionaryHeaderBytes};
  std::string previous_;
  uint64_t blocks_{0};
  uint64_t count_{0};
  bool finished_{false};
  Status status_;
};

class FtsDictionaryReader;

// Carries ordinal identity, inline term bytes, metadata, and file ownership.
class FtsDictionaryEntry {
 public:
  uint64_t ordinal() const {
    return ordinal_;
  }
  std::string_view term() const {
    return term_;
  }
  const format::TermMetadata &metadata() const {
    return metadata_;
  }

 private:
  friend class FtsDictionaryReader;
  friend class FtsFieldReader;
  std::shared_ptr<FtsDictionaryReader> owner_;
  uint64_t ordinal_{0};
  std::string term_;
  format::TermMetadata metadata_;
};

// Immutable paged dictionary backed by a flat array of 32-byte block records.
// Each record persists the 8-byte big-endian fence prefix of its first term so
// binary search resolves most steps without reading leaf term blocks.
class FtsDictionaryReader
    : public std::enable_shared_from_this<FtsDictionaryReader> {
  struct IndexPage {
    std::optional<FtsSectionWindow> window;
    void release() {
      if (window) {
        window->release_window();
      }
    }
  };

 public:
  using Pointer = std::shared_ptr<FtsDictionaryReader>;
  ~FtsDictionaryReader() = default;
  static Result<Pointer> Open(FtsContainerReader::Pointer container,
                              uint32_t field_ordinal);
  Result<FtsDictionaryEntry> at(uint64_t ordinal);
  class Scan {
   private:
    friend class FtsDictionaryReader;
    uint64_t leaf_{0}, ordinal_{0};
    uint32_t remaining_{0};
    format::DictionaryBlock block_;
    IndexPage directory_;
    FtsReadRange term_meta_;
  };
  Result<std::optional<FtsDictionaryEntry>> next(Scan *scan);
  Result<FtsDictionaryEntry> seek(std::string_view term);
  Result<FtsDictionaryEntry> seek_ge(std::string_view term);
  Status verify();

 private:
  friend class FtsDictionaryEntry;
  struct Record;
  FtsDictionaryReader() = default;
  Result<Record> record(uint64_t block, IndexPage *page);
  Result<int> compare_fence(uint64_t block, IndexPage *page,
                            std::string_view term, uint64_t prefix);
  Result<format::DictionaryBlock> block(const Record &record);
  Result<FtsReadRange> metadata_block(const Record &record);
  Result<std::optional<FtsDictionaryEntry>> select(
      const Record &record, format::DictionaryTarget target,
      bool with_metadata);
  Result<FtsDictionaryEntry> entry(const format::DictionaryBlock &block,
                                   size_t index, std::string_view metadata);
  Result<format::TermMetadata> decode_metadata(size_t index, size_t count,
                                               std::string_view bytes) const;
  Status validate_metadata(const format::TermMetadata &metadata) const;

  FtsContainerReader::Pointer container_;
  const format::SectionMetadata *terms_{nullptr}, *index_{nullptr};
  FtsSectionWindow::Layout index_layout_;
  std::array<uint64_t, 4> posting_section_lengths_{};
  uint32_t field_{0};
  uint64_t blocks_{0};
  uint64_t count_{0};
};

}  // namespace zvec::fts
