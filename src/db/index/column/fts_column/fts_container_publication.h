// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "db/common/durable_file.h"
#include "fts_file_lifetime.h"
#include "fts_stream.h"

namespace zvec::fts {

struct PublishedFtsContainer {
  FtsFileOwner::Pointer owner;
  FtsContainerReader::Pointer reader;
  FtsSpoolStats stats;
};

// The immutable name becomes visible before its descriptor is committed.
// The caller preserves the owner only when the manifest adopts the file.
Result<PublishedFtsContainer> PublishFtsContainer(
    const std::string &path, bool mmap,
    const FtsRetirementQueue::Pointer &retirement,
    const std::shared_ptr<FtsReadBudget> &read_budget, uint64_t temporary_bytes,
    uint32_t max_spools,
    const std::function<Status(FtsContainerWriter *)> &encode,
    const DurableFile::Hook &hook = {}, size_t memory_bytes = 16u << 20);

}  // namespace zvec::fts
