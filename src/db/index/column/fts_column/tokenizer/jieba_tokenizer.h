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
#include <cppjieba/QuerySegment.hpp>
#include "tokenizer.h"

namespace zvec::fts {

/*! Jieba tokenizer
 *
 *  Wraps cppjieba's low-level segmenters to provide Chinese (and mixed
 *  Chinese/English) word segmentation. Uses CutForSearch (QuerySegment) by
 *  default, which produces the finer granularity used for indexing/search.
 *
 *  After init(), the active segmenter is thread-safe for concurrent Cut
 *  calls, so tokenize() can be invoked from multiple threads.
 */
class JiebaTokenizer : public Tokenizer {
 public:
  JiebaTokenizer() = default;
  ~JiebaTokenizer() override;

  // Non-copyable
  JiebaTokenizer(const JiebaTokenizer &) = delete;
  JiebaTokenizer &operator=(const JiebaTokenizer &) = delete;

  // JSON config keys:
  //   "jieba_dict_dir" - optional external dictionary directory override
  //   "user_dict_path" - optional user.dict.utf8
  //   "cut_mode"       - "search" (default) | "mix" | "full" | "hmm"
  //
  // jieba_dict_dir resolution: per-field > ZVEC_JIEBA_DICT_DIR >
  // embedded defaults when no external directory is configured.
  // Stop-word filtering belongs to a TokenFilter, not here.
  Status init(const ailego::JsonObject &config) override;
  static Status validate_config(const ailego::JsonObject &config);
  static Result<std::shared_ptr<void>> reserve_model(
      const std::string &key, const ailego::JsonObject &config);

  std::vector<Token> tokenize(const std::string &text) const override;
  bool supports_streaming() const override {
    return true;
  }
  size_t minimum_workspace() const override {
    return 8192;
  }
  Status analyze_to(std::string_view text, const TokenSink &sink,
                    size_t workspace_bytes) const override;

  const char *name() const override {
    return "jieba";
  }

  bool is_valid() const {
    return initialized_;
  }

  // Move-only (unique_ptr members)
  JiebaTokenizer(JiebaTokenizer &&) = default;
  JiebaTokenizer &operator=(JiebaTokenizer &&) = default;

 private:
  friend class TokenizerFactory;
  enum class CutMode { kSearch, kMix, kFull, kHmm };

  // Bind external files at configuration time. With only embedded resources,
  // leave the segmenter uninitialized until the pipeline is first used.
  Status configure(const ailego::JsonObject &config, bool load = true);
  Status load_resources(const std::string &dict_dir,
                        const std::string &user_dict_path, bool load = true);

  // Release segmenters first (they hold raw pointers into dict_trie_ /
  // hmm_model_), then release the underlying dict/model.
  void reset();

  // Declared before segmenters: reverse-order destruction keeps the raw
  // pointers held by segmenters valid until the segmenters die.
  std::shared_ptr<const cppjieba::DictTrie> dict_trie_;
  std::shared_ptr<const cppjieba::HMMModel> hmm_model_;
  std::unique_ptr<cppjieba::QuerySegment> query_seg_;
  std::unique_ptr<cppjieba::MixSegment> mix_seg_;
  std::unique_ptr<cppjieba::FullSegment> full_seg_;
  std::unique_ptr<cppjieba::HMMSegment> hmm_seg_;

  CutMode cut_mode_{CutMode::kSearch};
  size_t longest_word_{cppjieba::MAX_WORD_LENGTH};
  bool initialized_{false};
};

}  // namespace zvec::fts
