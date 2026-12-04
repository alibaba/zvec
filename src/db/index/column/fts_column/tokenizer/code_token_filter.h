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

#include "token_filter.h"

namespace zvec::fts {

class CodeTokenFilter : public TokenFilter {
 public:
  // Emits complete identifiers without underscore/connector delimiters, plus
  // camelCase, acronym and snake_case subwords. Preserves upstream token
  // boundaries. Apply before lowercase to recognize case boundaries:
  // standard + [code, lowercase] maps getHTTP_response to gethttpresponse,
  // get, http and response. Primary terms have consecutive positions;
  // auxiliary subwords use UINT32_MAX and do not advance the primary sequence.
  // Fields using this filter reject phrase expressions in query_string with
  // InvalidArgument until phrase support is implemented. Ordinary terms and
  // match_string remain supported.
  // Possessive suffixes after letters, numbers or connectors are removed only
  // when the upstream tokenizer preserves the apostrophe; discarded punctuation
  // cannot be inferred from gaps between tokens.
  std::vector<Token> filter(std::vector<Token> tokens) const override;
  using Producer = std::function<Status(const TokenSink &)>;
  Status validate_streaming() const override {
    return Status::OK();
  }
  Status analyze_to(const Producer &produce, const TokenSink &sink,
                    size_t workspace) const;

  const char *name() const override {
    return "code";
  }
};

}  // namespace zvec::fts
