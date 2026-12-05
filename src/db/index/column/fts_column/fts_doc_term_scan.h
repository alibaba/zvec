// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstring>
#include <rocksdb/iterator.h>
#include <zvec/db/status.h>
#include "fts_utils.h"

namespace zvec::fts {

// Keys sort by raw bytes, so a longer binary term can lie between two
// document IDs of the requested term. Report that boundary to readers of
// partially converted historical postings.
template <typename Visit>
Status VisitDocTermValues(rocksdb::Iterator *it, const rocksdb::Slice &term,
                          Visit visit) {
  auto exact = [&](const rocksdb::Slice &key) {
    return key.size() == term.size() + 1 + sizeof(uint32_t) &&
           key.starts_with(term) && key[term.size()] == '\0';
  };
  // For ordinary adjacent dictionary terms the previous scan has already
  // reached the first posting. Binary terms may require a backwards seek.
  if (!it->Valid() || !exact(it->key()) ||
      std::memchr(term.data(), 0, term.size()) != nullptr) {
    it->Seek(term);
  }
  bool seen = false, interleaved = false;
  for (; it->Valid(); it->Next()) {
    const auto key = it->key();
    if (!key.starts_with(term) ||
        (key.size() > term.size() && key[term.size()] != '\0')) {
      break;
    }
    if (key.size() != term.size() + 1 + sizeof(uint32_t)) {
      interleaved |= seen;
      continue;
    }
    const auto doc = decode_uint32_big_endian(key.data() + term.size() + 1);
    auto status = visit(doc, it->value(), interleaved);
    if (!status.ok()) {
      return status;
    }
    seen = true;
  }
  const auto status = it->status();
  if (!status.ok()) {
    return {status.IsCorruption() ? StatusCode::INTERNAL_ERROR
                                  : StatusCode::UNAVAILABLE,
            "Failed reading FTS document-term keys: " + status.ToString()};
  }
  return Status::OK();
}

}  // namespace zvec::fts
