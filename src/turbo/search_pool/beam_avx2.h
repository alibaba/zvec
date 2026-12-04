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

#include "beam.h"

namespace zvec::turbo {

class FlatBeamAvx2 : public BeamOperations<FlatBeamAvx2>,
                     public FlatBeamStorage<8> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class BeamOperations<FlatBeamAvx2>;
  void insert_qualified(uint32_t id, float score);
  template <unsigned Groups, bool Full>
  void push_registers(const float *scores, const uint32_t *ids, int32_t count);
  void push_window(const float *scores, const uint32_t *ids, int32_t count);
  template <bool Full>
  void push_groups(const float *scores, const uint32_t *ids, int32_t count);
};

class BlockBeamAvx2 : public BeamOperations<BlockBeamAvx2>,
                      public BlockBeamStorage<8> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class BeamOperations<BlockBeamAvx2>;
  void insert_qualified(uint32_t id, float score);
  template <bool Full>
  int32_t push_packets(const float *scores, const uint32_t *ids, int32_t count,
                       int32_t first);
  unsigned find_block(float score) const;
  unsigned insert_slot(float score);
  void insert_at(unsigned index, uint32_t id, float score);
};

}  // namespace zvec::turbo
