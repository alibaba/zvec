// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "graph_beam.h"

#if defined(ZVEC_TURBO_HAVE_AVX512)
namespace zvec::turbo {

class FlatBeam : public GraphBeamOperations<FlatBeam>,
                 public FlatBeamStorage<16> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<FlatBeam>;
  void insert_qualified(uint32_t id, float score);

  template <unsigned Groups>
  void push_registers(const float *scores, const uint32_t *ids, int32_t count);
  void push_window(const float *scores, const uint32_t *ids, int32_t count);
};

class BlockBeam : public GraphBeamOperations<BlockBeam>,
                  public BlockBeamStorage<16> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class GraphBeamOperations<BlockBeam>;
  void insert_qualified(uint32_t id, float score);
  unsigned insert_slot(float score);
  void insert_at(unsigned index, uint32_t id, float score);
  unsigned find_block(float score) const;
};

}  // namespace zvec::turbo
#endif  // ZVEC_TURBO_HAVE_AVX512
