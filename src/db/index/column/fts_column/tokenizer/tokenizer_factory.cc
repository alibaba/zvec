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
#include "tokenizer_pipeline_manager.h"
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

static Result<ailego::JsonObject> parse_config(const FtsIndexParams &params) {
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

  return extra_json;
}

Result<std::shared_ptr<void>> TokenizerFactory::reserve_model(
    const FtsIndexParams &params) {
  if (params.tokenizer_name != "jieba") {
    return std::shared_ptr<void>{};
  }
  auto config = parse_config(params);
  if (!config) {
    return tl::make_unexpected(config.error());
  }
  return JiebaTokenizer::reserve_model(
      TokenizerPipelineManager::make_key(params), *config);
}

Result<PreparedTokenizerPipeline> TokenizerFactory::prepare(
    const FtsIndexParams &params) {
  auto config = parse_config(params);
  if (!config) {
    return tl::make_unexpected(config.error());
  }
  TokenizerPtr tokenizer;
  std::shared_ptr<JiebaTokenizer> jieba;
  Status status;
  if (params.tokenizer_name == "jieba") {
    jieba = std::make_shared<JiebaTokenizer>();
    status = jieba->configure(*config);
    tokenizer = jieba;
  } else {
    status = create_tokenizer(params.tokenizer_name, *config, &tokenizer);
  }
  if (!status.ok()) {
    return tl::make_unexpected(std::move(status));
  }

  auto filters = create_filters(params, *config);
  if (!filters) {
    return tl::make_unexpected(filters.error());
  }
  auto pipeline = std::make_shared<TokenizerPipeline>(std::move(tokenizer),
                                                      std::move(*filters));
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

Status TokenizerFactory::validate(const FtsIndexParams &params) {
  if (params.tokenizer_name != "jieba") {
    auto pipeline = create(params);
    return pipeline ? Status::OK() : pipeline.error();
  }
  // Validate paths and filters without populating cppjieba's process cache.
  // A writing pipeline reserves its model bytes before the first load.
  auto config = parse_config(params);
  if (!config) {
    return config.error();
  }
  auto status = JiebaTokenizer::validate_config(*config);
  if (!status.ok()) {
    return status;
  }
  auto filters = create_filters(params, *config);
  return filters ? Status::OK() : filters.error();
}

Result<std::vector<TokenFilterPtr>> TokenizerFactory::create_filters(
    const FtsIndexParams &params, const ailego::JsonObject &config) {
  std::vector<TokenFilterPtr> filters;
  for (const auto &filter_name : params.filters) {
    TokenFilterPtr filter = create_filter(filter_name);
    if (!filter) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: unknown filter name: ", filter_name));
    }
    if (!filter->init(config)) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: failed to init filter: ", filter_name));
    }
    filters.push_back(std::move(filter));
  }

  return filters;
}

std::vector<Token> TokenizerPipeline::process(const std::string &text) const {
  std::vector<Token> tokens = tokenizer_->tokenize(text);
  for (const auto &filter : filters_) {
    tokens = filter->filter(std::move(tokens));
  }
  return tokens;
}

static size_t filter_workspace(size_t workspace, size_t minimum) {
  return workspace < minimum ? 0 : std::min(workspace / 2, workspace - minimum);
}

Result<size_t> TokenizerPipeline::stream_stage_workspace(
    size_t workspace_bytes) const {
  if (!tokenizer_->supports_streaming()) {
    return tl::make_unexpected(
        Status::NotSupported("Unbounded FTS tokenizer: ", tokenizer_->name()));
  }
  size_t stemmers = 0;
  bool expands = false;
  for (const auto &filter : filters_) {
    auto status = filter->validate_streaming();
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    stemmers +=
        dynamic_cast<const StemmerTokenFilter *>(filter.get()) != nullptr;
    expands |= dynamic_cast<const CodeTokenFilter *>(filter.get()) != nullptr;
  }
  const size_t filter_bytes =
      filters_.empty()
          ? 0
          : filter_workspace(workspace_bytes, tokenizer_->minimum_workspace());
  if ((!filters_.empty() && filter_bytes < 8192) ||
      tokenizer_->minimum_workspace() > workspace_bytes - filter_bytes) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED,
               std::string("Insufficient FTS analyzer workspace for ") +
                   tokenizer_->name()});
  }
  if (filters_.empty()) {
    return 0;
  }
  if (expands) {
    const size_t per_stage = filter_bytes / filters_.size();
    if (filters_.size() > 64 || per_stage < 16384) {
      return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                        "Code filter chain exceeds workspace"});
    }
    return per_stage;
  }
  // Persistent stemmer environments live together until the document ends.
  // Other stages reuse the temporary token workspace between calls.
  if (filters_.size() > filter_bytes / 512) {
    return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS filter chain exceeds workspace"});
  }
  const size_t temporary =
      (filter_bytes - 256 * filters_.size()) / (stemmers + 1);
  if (temporary < 4096 + 64) {
    return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS filter workspace too small"});
  }
  return temporary;
}

Status TokenizerPipeline::validate_streaming(size_t workspace_bytes) const {
  auto workspace = stream_stage_workspace(workspace_bytes);
  return workspace ? Status::OK() : workspace.error();
}

Status TokenizerPipeline::analyze_to(std::string_view text,
                                     const TokenSink &sink,
                                     size_t workspace_bytes) const {
  if (!sink || text.size() > UINT32_MAX) {
    return Status::InvalidArgument(
        "FTS token offset exceeds uint32 or missing sink");
  }
  auto stage_workspace = stream_stage_workspace(workspace_bytes);
  if (!stage_workspace) {
    return stage_workspace.error();
  }
  if (filters_.empty()) {
    return tokenizer_->analyze_to(text, sink, workspace_bytes);
  }
  // Unicode compatibility decomposition expands one code point to at most
  // 18 code points. Include output capacity growth, the live input token,
  // and fixed utf8proc scratch for decoding a single code point.
  const size_t filter_bytes =
      filter_workspace(workspace_bytes, tokenizer_->minimum_workspace());
  if (std::any_of(filters_.begin(), filters_.end(), [](const auto &filter) {
        return dynamic_cast<const CodeTokenFilter *>(filter.get()) != nullptr;
      })) {
    const size_t stage_bytes = *stage_workspace;
    CodeTokenFilter::Producer produce = [&](const TokenSink &next) {
      return tokenizer_->analyze_to(text, next, workspace_bytes - filter_bytes);
    };
    for (const auto &filter : filters_) {
      if (const auto *code =
              dynamic_cast<const CodeTokenFilter *>(filter.get())) {
        produce = [source = std::move(produce), code,
                   stage_bytes](const TokenSink &next) {
          return code->analyze_to(source, next, stage_bytes);
        };
      } else {
        auto opened = filter->open_stream(stage_bytes / 2);
        if (!opened) {
          return opened.error();
        }
        produce = [source = std::move(produce), stream = std::move(*opened),
                   stage_bytes](const TokenSink &next) {
          std::vector<Token> one;
          return source(
              [&](std::string_view word, uint32_t offset, uint32_t pos) {
                if (word.size() > (stage_bytes / 2 - 4096) / 64) {
                  return Status{StatusCode::RESOURCE_EXHAUSTED,
                                "FTS filter token exceeds workspace"};
                }
                one.push_back({std::string(word), offset, pos});
                auto status = stream(&one);
                if (status.ok() && !one.empty()) {
                  status = next(one.front().text, one.front().offset,
                                one.front().position);
                }
                one.clear();
                return status;
              });
        };
      }
    }
    return produce(sink);
  }
  if (filters_.size() == 1) {
    if (const auto *lower =
            dynamic_cast<const LowercaseTokenFilter *>(filters_[0].get())) {
      // Unchanged lowercase tokens borrow the input. Preserve the larger
      // tokenizer reservation for DAG-based Jieba analysis.
      const auto lowercase_bytes =
          dynamic_cast<const JiebaTokenizer *>(tokenizer_.get())
              ? std::min<size_t>(filter_bytes, 1u << 20)
              : workspace_bytes - tokenizer_->minimum_workspace();
      std::string scratch;
      return tokenizer_->analyze_to(
          text,
          [&](std::string_view word, uint32_t offset, uint32_t position) {
            return lower->analyze_one(word, offset, position, lowercase_bytes,
                                      &scratch, sink);
          },
          workspace_bytes - lowercase_bytes);
    }
  }
  const size_t temporary = *stage_workspace;
  std::vector<TokenFilter::Stream> streams;
  streams.reserve(filters_.size());
  for (const auto &filter : filters_) {
    auto stream = filter->open_stream(temporary);
    if (!stream) {
      return stream.error();
    }
    streams.emplace_back(std::move(*stream));
  }
  std::vector<Token> one;
  one.reserve(1);
  return tokenizer_->analyze_to(
      text,
      [&](std::string_view word, uint32_t offset, uint32_t position) {
        if (word.size() > (temporary - 4096) / 64) {
          return Status{StatusCode::RESOURCE_EXHAUSTED,
                        "FTS filter token exceeds workspace"};
        }
        one.push_back({std::string(word), offset, position});
        for (auto &stream : streams) {
          if (one.front().text.size() > (temporary - 4096) / 64) {
            return Status{StatusCode::RESOURCE_EXHAUSTED,
                          "FTS filter token exceeds workspace"};
          }
          auto filtered = stream(&one);
          if (!filtered.ok()) {
            return filtered;
          }
          if (one.empty()) {
            return Status::OK();
          }
        }
        auto result = sink(one.front().text, offset, position);
        one.clear();
        return result;
      },
      workspace_bytes - filter_bytes);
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
