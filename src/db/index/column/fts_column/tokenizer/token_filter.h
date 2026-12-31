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

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <zvec/ailego/encoding/json/mod_json_plus.h>
#include "tokenizer.h"

namespace zvec::fts {

/*! Token Filter abstract interface
 *  Post-process tokenization results, such as case conversion, stopword
 * filtering, etc.
 */
class TokenFilter {
 public:
  virtual ~TokenFilter() = default;

  /*! Initialise the filter from a JSON configuration object.
   *  Must be called once before filter().
   *  \param config  JSON object containing filter-specific parameters.
   *  \return        true on success, false on failure.
   */
  virtual bool init(const ailego::JsonObject & /*config*/) {
    return true;
  }

  /*! Filter/transform a list of tokens.
   *  \param tokens  input token list (may be modified in place)
   *  \return        processed token list
   */
  virtual std::vector<Token> filter(std::vector<Token> tokens) const = 0;

  // Filters deriving new offsets after normalization may need the source.
  virtual std::vector<Token> filter_with_source(
      std::vector<Token> tokens, std::string_view /*source*/) const {
    return filter(std::move(tokens));
  }

  /*! Return filter name
   */
  virtual const char *name() const = 0;
};

using TokenFilterPtr = std::shared_ptr<TokenFilter>;

/*! Lowercase Token Filter
 *  Convert all token text to lowercase (supports full Unicode via utf8proc)
 */
class LowercaseTokenFilter : public TokenFilter {
 public:
  std::vector<Token> filter(std::vector<Token> tokens) const override;

  const char *name() const override {
    return "lowercase";
  }
};

}  // namespace zvec::fts
