// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstring>
#include <gtest/gtest.h>
#include <zvec/core/interface/index.h>

namespace zvec::core_interface {

inline void CheckBatchSearchParity(Index &index, const VectorData &query,
                                   const BaseIndexQueryParam::Pointer &param) {
  const auto exclude = [](uint64_t key) { return key % 5 < 2; };
  auto check_docs = [&](const auto &scalar, const auto &batch) {
    ASSERT_FALSE(scalar.empty());
    ASSERT_EQ(scalar.size(), batch.size());
    for (size_t i = 0; i < scalar.size(); ++i) {
      EXPECT_FALSE(exclude(batch[i].key()));
      EXPECT_EQ(scalar[i].key(), batch[i].key());
      const float a = scalar[i].score(), b = batch[i].score();
      EXPECT_EQ(std::memcmp(&a, &b, sizeof(float)), 0);
    }
  };
  for (bool grouped : {false, true}) {
    SCOPED_TRACE(grouped);
    if (grouped) {
      // Request more groups than exist to exercise neighbor expansion.
      auto group = std::make_shared<GroupByParam>();
      group->group_count = 5;
      group->group_topk = 3;
      group->group_by = [](uint64_t key) { return std::to_string(key % 3); };
      param->group_by_param = group;
    }
    param->filter = std::make_shared<IndexFilter>();
    param->filter->set(exclude);
    SearchResult scalar, batch;
    ASSERT_EQ(0, index.search(query, param, &scalar));
    size_t batches = 0;
    param->filter->set_batch(
        [&](const uint64_t *keys, size_t count, uint8_t *out) {
          EXPECT_LE(count, 64u);
          batches += count > 1;
          for (size_t i = 0; i < count; ++i) {
            out[i] = exclude(keys[i]);
          }
        });
    ASSERT_EQ(0, index.search(query, param, &batch));
    EXPECT_GT(batches, 0u);
    if (grouped) {
      ASSERT_EQ(scalar.group_doc_list_.size(), 3u);
      ASSERT_EQ(scalar.group_doc_list_.size(), batch.group_doc_list_.size());
      for (size_t i = 0; i < scalar.group_doc_list_.size(); ++i) {
        EXPECT_EQ(scalar.group_doc_list_[i].group_id(),
                  batch.group_doc_list_[i].group_id());
        check_docs(scalar.group_doc_list_[i].docs(),
                   batch.group_doc_list_[i].docs());
      }
    } else {
      check_docs(scalar.doc_list_, batch.doc_list_);
    }
  }
}

}  // namespace zvec::core_interface
