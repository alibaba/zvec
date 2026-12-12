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
#include "token_filter.h"

namespace zvec::fts {

/*! Snowball stemmer token filter.
 *  Configure the language with extra_params key "stemmer_lang". When omitted,
 *  the language is "english". The code_stem variant keeps all original
 *  terms and adds English stems as auxiliary terms after code and lowercase.
 */
class StemmerTokenFilter : public TokenFilter {
 public:
  explicit StemmerTokenFilter(bool code_stem = false) : code_stem_(code_stem) {}
  ~StemmerTokenFilter() override = default;

  StemmerTokenFilter(const StemmerTokenFilter &) = delete;
  StemmerTokenFilter &operator=(const StemmerTokenFilter &) = delete;

  bool init(const ailego::JsonObject &config) override;
  std::vector<Token> filter(std::vector<Token> tokens) const override;

  const char *name() const override {
    return code_stem_ ? "code_stem" : "stemmer";
  }

 private:
  const bool code_stem_;
  std::string language_{"english"};
};

}  // namespace zvec::fts
