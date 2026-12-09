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
#include <cstring>
#include "posting/bitpacked_simd_dispatch.h"
#include "fts_format.h"

namespace zvec::fts::format {
namespace {

Status Corrupt() {
  return Status::InternalError("Malformed FTS block");
}

uint8_t Width(uint32_t value) {
  uint8_t bits = 0;
  while (value != 0) {
    ++bits;
    value >>= 1;
  }
  return bits;
}

bool LittleEndian() {
  const uint32_t one = 1;
  return *reinterpret_cast<const uint8_t *>(&one) == 1;
}

// Full blocks retain the existing four-lane SIMD layout. Tail blocks use
// counted horizontal packing. Both paths encode bytes in little-endian order;
// the portable path also defines the layout on a big-endian host.
size_t PackedBit(uint32_t index, uint8_t width, uint8_t bit, bool lanes) {
  if (!lanes) {
    return static_cast<size_t>(index) * width + bit;
  }
  const size_t lane_bit = (index / 4) * width + bit;
  return ((lane_bit / 32) * 4 + index % 4) * 32 + lane_bit % 32;
}

void Pack(const uint32_t *values, uint32_t count, uint8_t width,
          std::string *out) {
  const size_t start = out->size();
  const size_t size = (count * width + 7) / 8;
  out->resize(start + size, '\0');
  if (count == kBlockDocs && width != 0 && LittleEndian()) {
    simd::get_dispatch().pack_uint32_128(
        values, width, reinterpret_cast<uint8_t *>(out->data() + start));
    return;
  }
  for (uint32_t i = 0; i < count; ++i) {
    for (uint8_t j = 0; j < width; ++j) {
      const size_t bit = PackedBit(i, width, j, count == kBlockDocs);
      (*out)[start + bit / 8] |=
          static_cast<char>(((values[i] >> j) & 1u) << (bit % 8));
    }
  }
}

bool Unpack(Decoder *decoder, uint32_t count, uint8_t width, uint32_t *values) {
  const size_t bits = count * width;
  const auto bytes = decoder->take((bits + 7) / 8);
  if (!decoder->ok()) {
    return false;
  }
  if (bits % 8 != 0 &&
      (static_cast<uint8_t>(bytes.back()) >> (bits % 8)) != 0) {
    return false;
  }
  if (count == kBlockDocs && width != 0 && LittleEndian()) {
    simd::get_dispatch().unpack_uint32_128(
        reinterpret_cast<const uint8_t *>(bytes.data()), width, values);
    return true;
  }
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t value = 0;
    for (uint8_t j = 0; j < width; ++j) {
      const size_t bit = PackedBit(i, width, j, count == kBlockDocs);
      value |=
          uint32_t{(static_cast<uint8_t>(bytes[bit / 8]) >> (bit % 8)) & 1u}
          << j;
    }
    values[i] = value;
  }
  return true;
}

bool ValidCount(uint32_t count) {
  return count != 0 && count <= kBlockDocs;
}

}  // namespace

Result<std::string> EncodePostings(const PostingBlock &block,
                                   PostingEncoding encoding) {
  if (!ValidCount(block.count)) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS posting count"));
  }
  alignas(64) std::array<uint32_t, kBlockDocs> gaps{}, frequencies{};
  uint32_t max_gap = 0, max_frequency = 0;
  for (uint32_t i = 0; i < block.count; ++i) {
    if (block.docs[i] == UINT32_MAX || block.tfs[i] == 0 ||
        (i != 0 && block.docs[i] <= block.docs[i - 1])) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid FTS posting"));
    }
    gaps[i] = i == 0 ? 0 : block.docs[i] - block.docs[i - 1] - 1;
    frequencies[i] = block.tfs[i] - 1;
    max_gap = std::max(max_gap, gaps[i]);
    max_frequency = std::max(max_frequency, frequencies[i]);
  }
  std::string out;
  if (encoding == PostingEncoding::kPacked) {
    AppendU32(block.docs[0], &out);
    const uint8_t doc_width = Width(max_gap), tf_width = Width(max_frequency);
    out.push_back(static_cast<char>(doc_width));
    out.push_back(static_cast<char>(tf_width));
    out.push_back(static_cast<char>(block.count));
    out.push_back(block.count == kBlockDocs ? 1 : 0);
    Pack(gaps.data(), block.count, doc_width, &out);
    Pack(frequencies.data(), block.count, tf_width, &out);
  } else if (encoding == PostingEncoding::kVarint) {
    out.push_back(static_cast<char>(block.count));
    out.push_back(max_frequency == 0 ? 1 : 0);
    AppendU32(block.docs[0], &out);
    for (uint32_t i = 1; i < block.count; ++i) {
      AppendVarint(gaps[i], &out);
    }
    if (max_frequency != 0) {
      for (uint32_t i = 0; i < block.count; ++i) {
        AppendVarint(frequencies[i], &out);
      }
    }
  } else {
    return tl::make_unexpected(
        Status::NotSupported("Unknown FTS posting encoding"));
  }
  return out;
}

Status DecodePostingsInto(std::string_view bytes, PostingEncoding encoding,
                          PostingBlock *out, uint8_t *tf_width_out) {
  Decoder decoder(bytes);
  if (encoding == PostingEncoding::kPacked) {
    const uint32_t first = decoder.u32();
    const auto header = decoder.take(4);
    if (!decoder.ok()) {
      return Corrupt();
    }
    const uint8_t doc_width = static_cast<uint8_t>(header[0]);
    const uint8_t tf_width = static_cast<uint8_t>(header[1]);
    const uint32_t count = static_cast<uint8_t>(header[2]);
    if (static_cast<uint8_t>(header[3]) > 1) {
      return Status::NotSupported("Unknown FTS posting flags");
    }
    if (!ValidCount(count) || (header[3] == 1) != (count == kBlockDocs) ||
        doc_width > 32 || tf_width > 32) {
      return Corrupt();
    }
    out->count = count;
    uint32_t *docs = out->docs.data();
    uint32_t *tfs = out->tfs.data();
    if (doc_width == 0) {
      if (uint64_t{first} + (count - 1) >= UINT32_MAX) {
        return Corrupt();
      }
      for (uint32_t i = 0; i < count; ++i) {
        docs[i] = first + i;
      }
    } else {
      if (!Unpack(&decoder, count, doc_width, docs) || docs[0] != 0) {
        return Corrupt();
      }
      if (count == kBlockDocs && doc_width <= 24 &&
          uint64_t{first} + (uint64_t{127} << doc_width) < UINT32_MAX) {
        simd::get_dispatch().prefix_sum_gap1_128(docs, first, docs);
      } else {
        uint64_t doc = first;
        if (doc >= UINT32_MAX) {
          return Corrupt();
        }
        docs[0] = first;
        for (uint32_t i = 1; i < count; ++i) {
          doc += static_cast<uint64_t>(docs[i]) + 1;
          if (doc >= UINT32_MAX) {
            return Corrupt();
          }
          docs[i] = static_cast<uint32_t>(doc);
        }
      }
    }
    if (tf_width == 0) {
      std::fill_n(tfs, count, 1u);
    } else {
      if (!Unpack(&decoder, count, tf_width, tfs)) {
        return Corrupt();
      }
      if (tf_width < 32) {
        for (uint32_t i = 0; i < count; ++i) {
          tfs[i] += 1;
        }
      } else {
        for (uint32_t i = 0; i < count; ++i) {
          if (tfs[i] == UINT32_MAX) {
            return Corrupt();
          }
          tfs[i] += 1;
        }
      }
    }
    if (!decoder.done()) {
      return Corrupt();
    }
    if (tf_width_out) {
      *tf_width_out = tf_width;
    }
    return Status::OK();
  }
  if (encoding == PostingEncoding::kVarint) {
    const auto header = decoder.take(2);
    if (!decoder.ok()) {
      return Corrupt();
    }
    const uint32_t count = static_cast<uint8_t>(header[0]);
    const uint8_t flags = static_cast<uint8_t>(header[1]);
    if (flags > 1) {
      return Status::NotSupported("Unknown FTS posting flags");
    }
    if (!ValidCount(count)) {
      return Corrupt();
    }
    out->count = count;
    uint32_t *docs = out->docs.data();
    uint32_t *tfs = out->tfs.data();
    uint64_t doc = decoder.u32();
    if (!decoder.ok() || doc >= UINT32_MAX) {
      return Corrupt();
    }
    docs[0] = static_cast<uint32_t>(doc);
    for (uint32_t i = 1; i < count; ++i) {
      const uint64_t gap = decoder.varint();
      if (!decoder.ok() || gap > UINT32_MAX) {
        return Corrupt();
      }
      doc += gap + 1;
      if (doc >= UINT32_MAX) {
        return Corrupt();
      }
      docs[i] = static_cast<uint32_t>(doc);
    }
    if (flags == 0) {
      for (uint32_t i = 0; i < count; ++i) {
        const uint64_t frequency = decoder.varint();
        if (!decoder.ok() || frequency >= UINT32_MAX) {
          return Corrupt();
        }
        tfs[i] = static_cast<uint32_t>(frequency) + 1;
      }
    } else {
      std::fill_n(tfs, count, 1u);
    }
    if (!decoder.done()) {
      return Corrupt();
    }
    if (tf_width_out) {
      *tf_width_out = flags == 1 ? 0 : 32;
    }
    return Status::OK();
  }
  return Status::NotSupported("Unknown FTS posting encoding");
}

Status DecodePostingTfsInto(std::string_view tf_bytes, uint32_t count,
                            uint8_t tf_width, uint32_t *tfs) {
  if (tf_width == 0) {
    std::fill_n(tfs, count, 1u);
    return Status::OK();
  }
  Decoder decoder(tf_bytes);
  if (!Unpack(&decoder, count, tf_width, tfs) || !decoder.done()) {
    return Corrupt();
  }
  if (tf_width < 32) {
    for (uint32_t i = 0; i < count; ++i) {
      tfs[i] += 1;
    }
  } else {
    for (uint32_t i = 0; i < count; ++i) {
      if (tfs[i] == UINT32_MAX) {
        return Corrupt();
      }
      tfs[i] += 1;
    }
  }
  return Status::OK();
}

Status DecodePostingDocsInto(std::string_view bytes, PostingEncoding encoding,
                             PostingBlock *out, uint8_t *tf_width_out,
                             size_t *tf_byte_offset_out,
                             size_t *tf_byte_len_out, bool *tfs_decoded_out) {
  if (encoding == PostingEncoding::kPacked) {
    Decoder decoder(bytes);
    const uint32_t first = decoder.u32();
    const auto header = decoder.take(4);
    if (!decoder.ok()) {
      return Corrupt();
    }
    const uint8_t doc_width = static_cast<uint8_t>(header[0]);
    const uint8_t tf_width = static_cast<uint8_t>(header[1]);
    const uint32_t count = static_cast<uint8_t>(header[2]);
    if (static_cast<uint8_t>(header[3]) > 1) {
      return Status::NotSupported("Unknown FTS posting flags");
    }
    if (!ValidCount(count) || (header[3] == 1) != (count == kBlockDocs) ||
        doc_width > 32 || tf_width > 32) {
      return Corrupt();
    }
    out->count = count;
    uint32_t *docs = out->docs.data();
    if (doc_width == 0) {
      if (uint64_t{first} + (count - 1) >= UINT32_MAX) {
        return Corrupt();
      }
      for (uint32_t i = 0; i < count; ++i) {
        docs[i] = first + i;
      }
    } else {
      if (!Unpack(&decoder, count, doc_width, docs) || docs[0] != 0) {
        return Corrupt();
      }
      if (count == kBlockDocs && doc_width <= 24 &&
          uint64_t{first} + (uint64_t{127} << doc_width) < UINT32_MAX) {
        simd::get_dispatch().prefix_sum_gap1_128(docs, first, docs);
      } else {
        uint64_t doc = first;
        if (doc >= UINT32_MAX) {
          return Corrupt();
        }
        docs[0] = first;
        for (uint32_t i = 1; i < count; ++i) {
          doc += static_cast<uint64_t>(docs[i]) + 1;
          if (doc >= UINT32_MAX) {
            return Corrupt();
          }
          docs[i] = static_cast<uint32_t>(doc);
        }
      }
    }
    const size_t tf_bits = static_cast<size_t>(count) * tf_width;
    const size_t tf_len = (tf_bits + 7) / 8;
    const size_t tf_offset = bytes.size() - decoder.remaining();
    const auto tf_slice = decoder.take(tf_len);
    if (!decoder.done()) {
      return Corrupt();
    }
    if (tf_bits % 8 != 0 &&
        (static_cast<uint8_t>(tf_slice.back()) >> (tf_bits % 8)) != 0) {
      return Corrupt();
    }
    *tf_width_out = tf_width;
    *tf_byte_offset_out = tf_offset;
    *tf_byte_len_out = tf_len;
    *tfs_decoded_out = false;
    return Status::OK();
  }
  uint8_t tf_width = 32;
  auto status = DecodePostingsInto(bytes, encoding, out, &tf_width);
  if (!status.ok()) {
    return status;
  }
  *tf_width_out = tf_width;
  *tf_byte_offset_out = 0;
  *tf_byte_len_out = 0;
  *tfs_decoded_out = true;
  return Status::OK();
}

Result<PostingBlock> DecodePostings(std::string_view bytes,
                                    PostingEncoding encoding) {
  PostingBlock block;
  auto status = DecodePostingsInto(bytes, encoding, &block);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return block;
}

Result<std::string> EncodePositions(const PositionBlock &block) {
  if (!ValidCount(block.count)) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS position count"));
  }
  std::string out;
  uint32_t previous = 0;
  for (uint32_t i = 0; i < block.count; ++i) {
    if (block.values[i] < previous) {
      return tl::make_unexpected(
          Status::InvalidArgument("Unsorted FTS positions"));
    }
    AppendVarint(block.values[i] - previous, &out);
    previous = block.values[i];
  }
  return out;
}

Result<PositionBlock> DecodePositions(std::string_view bytes, uint32_t count) {
  Decoder decoder(bytes);
  PositionBlock block;
  block.count = count;
  if (!ValidCount(block.count)) {
    return tl::make_unexpected(Corrupt());
  }
  uint32_t previous = 0;
  for (uint32_t i = 0; i < block.count; ++i) {
    const uint64_t gap = decoder.varint();
    if (gap > UINT32_MAX - previous) {
      return tl::make_unexpected(Corrupt());
    }
    previous += static_cast<uint32_t>(gap);
    block.values[i] = previous;
  }
  if (!decoder.done()) {
    return tl::make_unexpected(Corrupt());
  }
  return block;
}

DocLengthLayout DocLengthLayout::Choose(uint64_t rows, uint32_t overflow8,
                                        uint32_t overflow16) {
  DocLengthLayout best{1, overflow8, rows};
  for (const DocLengthLayout candidate :
       {DocLengthLayout{2, overflow16, rows}, DocLengthLayout{4, 0, rows}}) {
    if (candidate.size() < best.size()) {
      best = candidate;
    }
  }
  return best;
}

Result<DocLengthLayout> DocLengthLayout::Open(std::string_view header,
                                              uint64_t rows, uint64_t extent) {
  Decoder decoder(header);
  DocLengthLayout layout{decoder.u32(), decoder.u32(), rows};
  if (!decoder.done() || rows > UINT32_MAX ||
      (layout.width != 1 && layout.width != 2 && layout.width != 4) ||
      layout.overflows > rows || (layout.width == 4 && layout.overflows != 0) ||
      layout.size() != extent) {
    return tl::make_unexpected(Corrupt());
  }
  return layout;
}

void DocLengthLayout::append(uint32_t row, bool present, uint32_t length,
                             std::string *values, std::string *aux) const {
  if (width == 4) {
    AppendU32(length, values);
    if (row % 8 == 0) {
      aux->push_back(0);
    }
    if (present) {
      aux->back() |= static_cast<char>(1u << (row % 8));
    }
    return;
  }
  uint32_t code = 0;
  if (present) {
    if (length >= escape() - 1) {
      code = escape();
      AppendU32(row, aux);
      AppendU32(length, aux);
    } else {
      code = length + 1;
    }
  }
  values->push_back(static_cast<char>(code));
  if (width == 2) {
    values->push_back(static_cast<char>(code >> 8));
  }
}

}  // namespace zvec::fts::format
