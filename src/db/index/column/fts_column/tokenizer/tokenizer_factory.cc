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

#include "tokenizer_factory.h"
#include <algorithm>
#include <zvec/ailego/encoding/json/mod_json_plus.h>
#include <zvec/ailego/logger/logger.h>
#include "ascii_folding_token_filter.h"
#include "code_token_filter.h"
#include "jieba_tokenizer.h"
#include "ngram_tokenizer.h"
#include "standard_tokenizer.h"
#include "stemmer_token_filter.h"
#include "whitespace_tokenizer.h"

namespace zvec::fts {

Result<TokenizerPipelinePtr> TokenizerFactory::create(
    const FtsIndexParams &params) {
  auto prepared = prepare(params);
  if (!prepared) {
    return tl::make_unexpected(prepared.error());
  }
  return prepared->get();
}

Result<PreparedTokenizerPipeline> TokenizerFactory::prepare(
    const FtsIndexParams &params) {
  // Parse extra_params JSON string into a JsonObject.
  // Empty string is treated as an empty object; malformed JSON fails.
  ailego::JsonObject extra_json;
  if (!params.extra_params.empty()) {
    ailego::JsonValue parsed;
    if (!parsed.parse(params.extra_params.c_str())) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: failed to parse extra_params JSON: ",
          params.extra_params));
    }
    if (!parsed.is_object()) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: extra_params is not a JSON object: ",
          params.extra_params));
    }
    extra_json = parsed.as_object();
  }

  TokenizerPtr tokenizer;
  std::shared_ptr<JiebaTokenizer> jieba;
  Status status;
  if (params.tokenizer_name == "jieba") {
    jieba = std::make_shared<JiebaTokenizer>();
    status = jieba->configure(extra_json);
    tokenizer = jieba;
  } else {
    status = create_tokenizer(params.tokenizer_name, extra_json, &tokenizer);
  }
  if (!status.ok()) {
    return tl::make_unexpected(std::move(status));
  }

  std::vector<TokenFilterPtr> filters;
  std::vector<TokenFilterPtr> expansions;
  // Expansions operate on groups of primary and auxiliary terms. A second
  // split or a prior stemmer would invalidate the original part boundaries.
  const auto &names = params.filters;
  static const std::vector<std::string> stages{"code_compound", "code_ngrams",
                                               "code_stem"};
  const auto is_expansion = [&](const auto &name) {
    return std::find(stages.begin(), stages.end(), name) != stages.end();
  };
  if (std::any_of(names.begin(), names.end(), is_expansion)) {
    if (names.size() < 3 || names[0] != "code" || names[1] != "lowercase" ||
        !std::is_sorted(names.begin() + 2, names.end()) ||
        !std::includes(stages.begin(), stages.end(), names.begin() + 2,
                       names.end())) {
      return tl::make_unexpected(Status::InvalidArgument(
          "Use code, lowercase, then optional code_compound, code_ngrams, "
          "code_stem in that order"));
    }
  }
  for (const auto &filter_name : params.filters) {
    TokenFilterPtr filter = create_filter(filter_name);
    if (!filter) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: unknown filter name: ", filter_name));
    }
    if (!filter->init(extra_json)) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: failed to init filter: ", filter_name));
    }
    auto &group = is_expansion(filter_name) ? expansions : filters;
    group.push_back(std::move(filter));
  }

  auto pipeline = std::make_shared<TokenizerPipeline>(
      std::move(tokenizer), std::move(filters), std::move(expansions));
  if (jieba && !jieba->is_valid()) {
    return std::async(std::launch::deferred,
                      [jieba, pipeline]() -> Result<TokenizerPipelinePtr> {
                        auto load_status = jieba->load_resources({}, {});
                        if (!load_status.ok()) {
                          return tl::make_unexpected(std::move(load_status));
                        }
                        return pipeline;
                      })
        .share();
  }
  std::promise<Result<TokenizerPipelinePtr>> ready;
  ready.set_value(std::move(pipeline));
  return ready.get_future().share();
}

std::vector<Token> TokenizerPipeline::process(const std::string &text,
                                              bool expand_code) const {
  std::vector<Token> tokens = tokenizer_->tokenize(text);
  for (const auto &filter : filters_) {
    tokens = filter->filter(std::move(tokens));
  }
  if (expand_code) {
    for (const auto &filter : expansions_) {
      tokens = filter->filter_with_source(std::move(tokens), text);
    }
  }
  return tokens;
}

Status TokenizerFactory::create_tokenizer(const std::string &tokenizer_name,
                                          const ailego::JsonObject &extra_json,
                                          TokenizerPtr *tokenizer) {
  if (tokenizer_name.empty() || tokenizer_name == "standard") {
    *tokenizer = std::make_shared<StandardTokenizer>();
  } else if (tokenizer_name == "ngram") {
    *tokenizer = std::make_shared<NGramTokenizer>();
  } else if (tokenizer_name == "whitespace") {
    *tokenizer = std::make_shared<WhitespaceTokenizer>();
  } else {
    return Status::InvalidArgument("TokenizerFactory: unknown tokenizer name: ",
                                   tokenizer_name);
  }

  auto status = (*tokenizer)->init(extra_json);
  if (!status.ok()) {
    tokenizer->reset();
    return status;
  }
  return Status::OK();
}

TokenFilterPtr TokenizerFactory::create_filter(const std::string &filter_name) {
  if (filter_name == "code") {
    return std::make_shared<CodeTokenFilter>();
  } else if (filter_name == "code_compound") {
    return std::make_shared<CodeCompoundFilter>();
  } else if (filter_name == "code_ngrams") {
    return std::make_shared<CodeNgramsFilter>();
  } else if (filter_name == "code_stem") {
    return std::make_shared<StemmerTokenFilter>(true);
  } else if (filter_name == "lowercase") {
    return std::make_shared<LowercaseTokenFilter>();
  } else if (filter_name == "ascii_folding") {
    return std::make_shared<AsciiFoldingTokenFilter>();
  } else if (filter_name == "stemmer") {
    // The stemmer filter uses Snowball and defaults to "english" unless
    // extra_params overrides stemmer_lang.
    return std::make_shared<StemmerTokenFilter>();
  }
  LOG_ERROR("[TokenizerFactory] unknown filter name: %s", filter_name.c_str());
  return nullptr;
}

}  // namespace zvec::fts
