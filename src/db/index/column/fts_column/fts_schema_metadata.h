// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <zvec/db/schema.h>

namespace zvec::fts::format {

// Checks the complete on-disk metadata, including the section directory,
// before accepting a schema or creating a custom container.
Status ValidateSchemaMetadata(const FieldSchemaPtrList &fields,
                              bool writing_run);

}  // namespace zvec::fts::format
