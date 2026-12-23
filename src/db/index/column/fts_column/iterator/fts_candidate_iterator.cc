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

#include "fts_candidate_iterator.h"
#include <algorithm>
#include <utility>

namespace zvec::fts {

CandidateDocIterator::CandidateDocIterator(
    const std::vector<uint64_t> &sorted_local_ids)
    : ids_(sorted_local_ids) {}

CandidateDocIterator::CandidateDocIterator(
    std::vector<uint64_t> &&sorted_local_ids)
    : owned_ids_(std::move(sorted_local_ids)), ids_(owned_ids_) {}

uint32_t CandidateDocIterator::next_doc() {
  if (pos_ >= ids_.size()) {
    cached_doc_id_ = NO_MORE_DOCS;
    return NO_MORE_DOCS;
  }
  cached_doc_id_ = static_cast<uint32_t>(ids_[pos_++]);
  return cached_doc_id_;
}

uint32_t CandidateDocIterator::advance(uint32_t target) {
  // If already positioned at or past target (or exhausted), stay put so
  // repeated advance(cur_doc) calls from ConjunctionIterator do not skip cur.
  if (pos_ > 0 && cached_doc_id_ >= target) {
    return cached_doc_id_;
  }
  // Start from pos_: everything before it is already consumed.
  auto begin = ids_.begin() + pos_;
  auto it = std::lower_bound(begin, ids_.end(), target);
  if (it == ids_.end()) {
    pos_ = ids_.size();
    cached_doc_id_ = NO_MORE_DOCS;
    return NO_MORE_DOCS;
  }
  pos_ = static_cast<size_t>(it - ids_.begin()) + 1;
  cached_doc_id_ = static_cast<uint32_t>(*it);
  return cached_doc_id_;
}

}  // namespace zvec::fts
