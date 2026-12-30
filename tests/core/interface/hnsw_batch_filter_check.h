// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstring>
#include <string>
#include <unordered_set>
#include <gtest/gtest.h>
#include <zvec/core/interface/index.h>

namespace zvec::core_interface {

inline void CheckBatchSearchParity(Index &index, const VectorData &query,
                                   const BaseIndexQueryParam::Pointer &param,
                                   size_t *max_batch_seen = nullptr) {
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
  auto check_groups = [&](const SearchResult &scalar, const SearchResult &batch,
                          size_t expected_groups) {
    ASSERT_EQ(scalar.group_doc_list_.size(), expected_groups);
    ASSERT_EQ(scalar.group_doc_list_.size(), batch.group_doc_list_.size());
    for (size_t i = 0; i < scalar.group_doc_list_.size(); ++i) {
      EXPECT_EQ(scalar.group_doc_list_[i].group_id(),
                batch.group_doc_list_[i].group_id());
      check_docs(scalar.group_doc_list_[i].docs(),
                 batch.group_doc_list_[i].docs());
    }
  };

  // Probe the exact stage-1 candidate keys so the early-exit group test puts
  // all stage-1 results into one group and forces stage-2 expansion to reach
  // the target group count mid-loop.
  std::unordered_set<uint64_t> stage1_keys;
  {
    auto probe_group = std::make_shared<GroupByParam>();
    probe_group->group_count = 1;
    probe_group->group_topk = 1;
    probe_group->group_by = [&](uint64_t key) {
      stage1_keys.insert(key);
      return std::string("probe");
    };
    param->group_by_param = probe_group;
    param->filter = std::make_shared<IndexFilter>();
    param->filter->set(exclude);
    SearchResult probe;
    ASSERT_EQ(0, index.search(query, param, &probe));
    ASSERT_FALSE(stage1_keys.empty());
  }

  enum class Mode { kPlain, kGroupExhausted, kGroupEarlyExit };
  for (Mode mode :
       {Mode::kPlain, Mode::kGroupExhausted, Mode::kGroupEarlyExit}) {
    SCOPED_TRACE(static_cast<int>(mode));
    bool in_group_phase = false;
    size_t expected_groups = 0;
    if (mode == Mode::kPlain) {
      param->group_by_param.reset();
    } else if (mode == Mode::kGroupExhausted) {
      // Request more groups than exist to exercise expansion to exhaustion.
      auto group = std::make_shared<GroupByParam>();
      group->group_count = 5;
      group->group_topk = 3;
      group->group_by = [&](uint64_t key) {
        in_group_phase = true;
        return std::to_string(key % 3);
      };
      param->group_by_param = group;
      expected_groups = 3;
    } else {
      // Collapse all stage-1 candidates into one group so stage-2 expansion
      // discovers additional groups and exits early once group_count is met.
      auto group = std::make_shared<GroupByParam>();
      group->group_count = 4;
      group->group_topk = 2;
      group->group_by = [&](uint64_t key) {
        in_group_phase = true;
        if (stage1_keys.count(key) > 0) {
          return std::string("s0");
        }
        return "g" + std::to_string(key % 6);
      };
      param->group_by_param = group;
      expected_groups = 4;
    }
    param->filter = std::make_shared<IndexFilter>();
    param->filter->set(exclude);
    SearchResult scalar, batch;
    ASSERT_EQ(0, index.search(query, param, &scalar));
    in_group_phase = false;
    size_t stage1_batches = 0;
    size_t stage2_batches = 0;
    param->filter->set_batch(
        [&](const uint64_t *keys, size_t count, uint8_t *out) {
          EXPECT_LE(count, 64u);
          if (max_batch_seen != nullptr && count > *max_batch_seen) {
            *max_batch_seen = count;
          }
          if (count > 1) {
            if (in_group_phase) {
              ++stage2_batches;
            } else {
              ++stage1_batches;
            }
          }
          for (size_t i = 0; i < count; ++i) {
            out[i] = exclude(keys[i]);
          }
        });
    ASSERT_EQ(0, index.search(query, param, &batch));
    EXPECT_GT(stage1_batches, 0u);
    if (mode == Mode::kPlain) {
      EXPECT_EQ(stage2_batches, 0u);
      check_docs(scalar.doc_list_, batch.doc_list_);
    } else {
      EXPECT_GT(stage2_batches, 0u);
      check_groups(scalar, batch, expected_groups);
    }
  }
  param->group_by_param.reset();
}

}  // namespace zvec::core_interface
