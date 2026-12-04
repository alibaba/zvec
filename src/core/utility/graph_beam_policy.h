// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace zvec::core {

enum class GraphBeamBackend {
  LinearPool,
  BlockHeap,
  Flat,
  Block,
  FlatAvx2,
  BlockAvx2,
  FlatNeon,
  BlockNeon
};

// Select once per query, before expanding any neighbors.
GraphBeamBackend select_graph_beam(size_t capacity);

}  // namespace zvec::core
