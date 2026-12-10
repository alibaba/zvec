// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/db/schema.h>
#include "fts_source.h"
#include "fts_writing_schema.h"

namespace zvec::fts {

// The returned sources share a private one-row spool. Consume the fields
// serially during candidate encoding, before appending the database WAL.
Result<std::vector<std::vector<FtsFieldSource::Ptr>>> PrepareSpilledFtsDocument(
    const FtsWritingSchema &schema,
    const std::vector<std::optional<std::string_view>> &text,
    const std::string &segment_path, size_t prepare_bytes, uint64_t disk_bytes);

}  // namespace zvec::fts
