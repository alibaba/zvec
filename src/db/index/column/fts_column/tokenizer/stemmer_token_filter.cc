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

#include "stemmer_token_filter.h"
#include <algorithm>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <zvec/ailego/logger/logger.h>

extern "C" {
#include <libstemmer.h>
}

namespace zvec::fts {

struct ThreadLocalStemmerCache {
  std::unordered_map<std::string, struct sb_stemmer *> stemmers;

  ~ThreadLocalStemmerCache() {
    for (auto &[_, s] : stemmers) {
      sb_stemmer_delete(s);
    }
  }

  struct sb_stemmer *get(const std::string &lang) {
    auto it = stemmers.find(lang);
    if (it != stemmers.end()) {
      return it->second;
    }
    auto *s = sb_stemmer_new(lang.c_str(), nullptr);
    if (s) {
      stemmers[lang] = s;
    }
    return s;
  }
};

bool StemmerTokenFilter::init(const ailego::JsonObject &config) {
  std::string lang;
  if (!code_stem_ && config.get("stemmer_lang", &lang) && !lang.empty()) {
    language_ = lang;
  }
  auto *test_stemmer = sb_stemmer_new(language_.c_str(), nullptr);
  if (!test_stemmer) {
    LOG_ERROR("[StemmerTokenFilter] failed to create stemmer for language: %s",
              language_.c_str());
    return false;
  }
  sb_stemmer_delete(test_stemmer);
  return true;
}

std::vector<Token> StemmerTokenFilter::filter(std::vector<Token> tokens) const {
  static thread_local ThreadLocalStemmerCache tls_cache;
  auto *stemmer = tls_cache.get(language_);
  if (!stemmer) {
    return tokens;
  }
  std::vector<Token> expanded;
  if (code_stem_) {
    expanded.reserve(tokens.size());
  }
  constexpr uint32_t auxiliary = std::numeric_limits<uint32_t>::max();
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (code_stem_) {
      expanded.push_back(std::move(tokens[i]));
      // A primary term immediately followed by subwords is the complete
      // identifier. Stem the subwords only, keeping the exact name intact.
      const auto &original = expanded.back();
      if (original.position != auxiliary && i + 1 < tokens.size() &&
          tokens[i + 1].position == auxiliary) {
        continue;
      }
      const auto &word = original.text;
      if (word.size() < 3 ||
          !std::all_of(word.begin(), word.end(),
                       [](char c) { return c >= 'a' && c <= 'z'; })) {
        continue;
      }
    }
    auto &token = code_stem_ ? expanded.back() : tokens[i];
    if (token.text.size() > std::numeric_limits<int>::max()) {
      continue;
    }
    const auto *result = sb_stemmer_stem(
        stemmer, reinterpret_cast<const unsigned char *>(token.text.data()),
        static_cast<int>(token.text.size()));
    if (!result) {
      continue;
    }
    std::string_view stem(reinterpret_cast<const char *>(result),
                          static_cast<size_t>(sb_stemmer_length(stemmer)));
    if (!code_stem_) {
      token.text.assign(stem);
    } else if (stem.size() >= 3 && stem != token.text) {
      expanded.push_back({std::string(stem), token.offset, auxiliary});
    }
  }
  if (code_stem_) {
    return expanded;
  }
  return tokens;
}

}  // namespace zvec::fts
