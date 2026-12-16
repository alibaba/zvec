// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <utility>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_cluster.h>
#include "cluster_params.h"

namespace zvec::core {

// Strip build-local workspace parameters from a single cluster parameter block
// and any nested StratifiedCluster stages while keeping ordinary options.
inline void StripClusterWorkspace(ailego::Params &parent,
                                  const std::string &key) {
  auto *value = parent.mutable_hypercube()->get(key);
  if (!value || !value->compatible<ailego::Params>()) return;
  auto &params = value->cast<ailego::Params>();
  params.erase(CLUSTER_TRAINING_STORAGE_PATH);
  params.erase(CLUSTER_BUDGET_WORKSPACE);
  StripClusterWorkspace(params, STRATIFIED_CLUSTER_FIRST_PARAMS);
  StripClusterWorkspace(params, STRATIFIED_CLUSTER_SECOND_PARAMS);
}

inline void StripTrainerWorkspace(ailego::Params &params) {
  constexpr size_t kMaxClusterLevels = 2;
  for (size_t i = 1; i <= kMaxClusterLevels; ++i) {
    StripClusterWorkspace(
        params, STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i));
  }
}

inline void StripTrainerMetaWorkspace(IndexMeta &meta) {
  if (meta.trainer_params().empty()) return;
  auto params = meta.trainer_params();
  StripTrainerWorkspace(params);
  std::string name = meta.trainer_name();
  meta.set_trainer(std::move(name), meta.trainer_revision(), std::move(params));
}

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
