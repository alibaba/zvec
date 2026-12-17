// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <zvec/db/status.h>

namespace zvec {

// Keep the error path usable even if allocating a diagnostic would fail.
inline Status ResourceExhausted() noexcept {
  return {StatusCode::RESOURCE_EXHAUSTED, std::string{}};
}

}  // namespace zvec
