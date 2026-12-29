// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/db/reranker.h>

namespace zvec::reranker {

// Only the collection knows whether the query uses BufferPool storage.
Result<DocPtrList> rerank_impl(const RerankParams &params,
                               const std::vector<DocPtrList> &results,
                               const std::vector<FieldSchema::Ptr> &fields,
                               int topn, bool budgeted);

}  // namespace zvec::reranker
