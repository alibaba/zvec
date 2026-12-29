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

#include <string>
#include <vector>
#include "bench_common.h"

namespace zvec::benchmarks::sqlengine {

struct CaseDescriptor {
  std::string name;
  std::string suite;
  std::string dataset;
  OpKind op{OpKind::kQuery};
  int default_iters_default{15};
  int default_iters_large{7};
  bool supports_concurrent{false};
};

// Returns descriptors for all registered benchmark cases matching the
// comma-separated suite and case filters.
std::vector<CaseDescriptor> SelectCases(const std::string &suite_filter,
                                        const std::string &case_filter);

// Executes all selected cases against persisted datasets under cfg.data_dir
// (generating and caching only datasets needed by selected cases). Populates
// `out_results` and `out_datasets_json`. Returns true if every executed case
// succeeded.
bool RunSelectedWorkloads(const RunConfig &cfg, const std::string &suite_filter,
                          const std::string &case_filter,
                          std::vector<CaseMetrics> *out_results,
                          std::string *out_datasets_json);

}  // namespace zvec::benchmarks::sqlengine
