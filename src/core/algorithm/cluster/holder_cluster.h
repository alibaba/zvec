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

#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_holder.h>

namespace zvec {
namespace core {

// Optional, internal capability for clustering a holder without materializing
// intermediate IndexFeatures. The holder is consumed only for this call; it is
// not mounted for later cluster/classify/label calls. NotImplemented must be
// returned before creating an iterator or changing centroids so callers can
// safely fall back to the ordinary IndexFeatures path.
class HolderCluster {
 public:
  virtual ~HolderCluster() = default;

  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     IndexCluster::CentroidList &cents) {
    ailego::MemoryReservation memory;
    return cluster_holder(std::move(threads), std::move(holder), cents, memory);
  }

  // The trainer keeps the reservation for as long as it owns the result.
  virtual int cluster_holder(IndexThreads::Pointer threads,
                             IndexHolder::Pointer holder,
                             IndexCluster::CentroidList &cents,
                             ailego::MemoryReservation &memory) = 0;
};

}  // namespace core
}  // namespace zvec
