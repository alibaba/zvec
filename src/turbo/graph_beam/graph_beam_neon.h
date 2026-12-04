// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "graph_beam.h"

#if defined(AILEGO_ARM64_GNU_LIKE)
#define ZVEC_GRAPH_BEAM_NEON 1

namespace zvec::turbo {

class FlatBeamNeon : public GraphBeamOperations<FlatBeamNeon>,
                     public FlatBeamStorage<4> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<FlatBeamNeon>;
  void insert_qualified(uint32_t id, float score);
};

class BlockBeamNeon : public GraphBeamOperations<BlockBeamNeon>,
                      public BlockBeamStorage<4> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<BlockBeamNeon>;
  unsigned find_block(float score) const;
  void insert_in_leaf(uint32_t id, float score);
  void insert_qualified(uint32_t id, float score);
};

}  // namespace zvec::turbo
#endif  // AILEGO_ARM64_GNU_LIKE
