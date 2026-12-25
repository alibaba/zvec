// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/db/schema.h>
#include "fts_source.h"
#include "fts_writing_schema.h"

namespace zvec::fts {

// The caller holds a Prepare lease for these one-row sources through
// candidate encoding, before appending the database WAL.
Result<std::vector<std::vector<FtsFieldSource::Ptr>>> PrepareSpilledFtsDocument(
    const FtsWritingSchema &schema,
    const std::vector<std::optional<std::string_view>> &text,
    size_t budget_bytes);

}  // namespace zvec::fts
