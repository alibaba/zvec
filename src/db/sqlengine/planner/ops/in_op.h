// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arrow/status.h>

namespace zvec::sqlengine {

inline constexpr char kBufferedIn[] = "zvec_is_in";

arrow::Status RegisterBufferedIn();

}  // namespace zvec::sqlengine
