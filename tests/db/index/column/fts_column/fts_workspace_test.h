// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>
#include "db/index/column/fts_column/fts_stream.h"

namespace zvec::fts {

// Each suite runs under its own test directory. Give each test an isolated
// spool workspace, including when the index itself is read-only.
class FtsWorkspaceTest : public testing::Test {
 protected:
  void SetUp() override {
    auto workspace = FtsSpoolWorkspace::Create(".", 2ull << 30, 256);
    ASSERT_TRUE(workspace) << workspace.error().message();
    workspace_ = std::move(*workspace);
  }

  std::shared_ptr<FtsSpoolWorkspace> workspace_;
};

}  // namespace zvec::fts
