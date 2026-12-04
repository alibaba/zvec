// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "graph_beam.h"

#if defined(ZVEC_TURBO_HAVE_AVX2)

namespace zvec::turbo {

class FlatBeamAvx2 : public GraphBeamOperations<FlatBeamAvx2>,
                     public FlatBeamStorage<8> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<FlatBeamAvx2>;
  void insert_qualified(uint32_t id, float score);
  template <unsigned Groups>
  void push_registers(const float *scores, const uint32_t *ids, int32_t count);
  void push_window(const float *scores, const uint32_t *ids, int32_t count);
};

class BlockBeamAvx2 : public GraphBeamOperations<BlockBeamAvx2>,
                      public BlockBeamStorage<8> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<BlockBeamAvx2>;
  void insert_qualified(uint32_t id, float score);
  unsigned find_block(float score) const;
  unsigned insert_slot(float score);
  void insert_at(unsigned index, uint32_t id, float score);
};

}  // namespace zvec::turbo
#endif  // ZVEC_TURBO_HAVE_AVX2
