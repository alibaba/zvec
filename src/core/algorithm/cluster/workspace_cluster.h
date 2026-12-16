// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <utility>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_cluster.h>

namespace zvec::core {

// A standalone call publishes its output on return. A parent cluster keeps
// each child's reservation until it publishes or discards the entire tree.
class WorkspaceCluster : public IndexCluster {
 public:
  int cluster(IndexThreads::Pointer threads, CentroidList &cents) final {
    ailego::MemoryReservation memory;
    return cluster_with_workspace(std::move(threads), cents, memory);
  }

  virtual int cluster_with_workspace(IndexThreads::Pointer threads,
                                     CentroidList &cents,
                                     ailego::MemoryReservation &memory) = 0;
};

}  // namespace zvec::core
