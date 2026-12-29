// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(_WIN32)
#include <sys/stat.h>

namespace zvec::ailego::internal {

// Only intercept the initial metadata queries for newly created scratch
// entries. Other file users and other threads keep their normal I/O.
using TemporaryFstat = int (*)(int, struct stat *);
inline thread_local TemporaryFstat temporary_fstat_for_test = nullptr;

}  // namespace zvec::ailego::internal
#endif
