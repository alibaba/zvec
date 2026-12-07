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

#if defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
namespace zvec::turbo {

class FlatBeamNeon : public BeamOperations<FlatBeamNeon>,
                     public FlatBeamStorage<4> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class BeamOperations<FlatBeamNeon>;
  void insert_qualified(uint32_t id, float score);
};

class BlockBeamNeon : public BeamOperations<BlockBeamNeon>,
                      public BlockBeamStorage<4> {
 public:
  void push_filtered_block(const float *scores, const uint32_t *ids,
                           int32_t count);

 private:
  friend class BeamOperations<BlockBeamNeon>;
  template <bool Full>
  int32_t push_packets(const float *scores, const uint32_t *ids, int32_t count,
                       int32_t first);
  unsigned find_block(float score) const;
  void insert_in_leaf(uint32_t id, float score);
  void insert_qualified(uint32_t id, float score);
};

}  // namespace zvec::turbo

#endif  // macOS NEON
