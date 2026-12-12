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

#include <limits>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/column/fts_column/tokenizer/stemmer_token_filter.h"
#include "db/index/column/fts_column/tokenizer/tokenizer_factory.h"

using namespace zvec::fts;

// ============================================================
// Helpers
// ============================================================

static FtsIndexParams make_stemmer_params(
    const std::string &lang = "",
    const std::vector<std::string> &filters = {"lowercase", "stemmer"}) {
  FtsIndexParams params;
  params.tokenizer_name = "standard";
  params.filters = filters;
  if (!lang.empty()) {
    params.extra_params = R"({"stemmer_lang":")" + lang + R"("})";
  }
  return params;
}

// ============================================================
// Pipeline creation
// ============================================================

TEST(StemmerTokenFilterTest, CreatePipelineDefaultEnglish) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);
}

TEST(StemmerTokenFilterTest, CreatePipelineExplicitLanguage) {
  auto pipeline =
      TokenizerFactory::create(make_stemmer_params("german")).value();
  ASSERT_NE(pipeline, nullptr);
}

TEST(StemmerTokenFilterTest, CreatePipelineInvalidLanguageFails) {
  auto pipeline =
      TokenizerFactory::create(make_stemmer_params("nonexistent_lang"));
  EXPECT_FALSE(pipeline.has_value());
}

// ============================================================
// English stemming
// ============================================================

TEST(StemmerTokenFilterTest, EnglishStemming) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("running cats easily connection");
  ASSERT_EQ(tokens.size(), 4u);
  EXPECT_EQ(tokens[0].text, "run");
  EXPECT_EQ(tokens[1].text, "cat");
  EXPECT_EQ(tokens[2].text, "easili");
  EXPECT_EQ(tokens[3].text, "connect");
}

TEST(StemmerTokenFilterTest, AlreadyStemmedWordsUnchanged) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("run cat");
  ASSERT_EQ(tokens.size(), 2u);
  EXPECT_EQ(tokens[0].text, "run");
  EXPECT_EQ(tokens[1].text, "cat");
}

TEST(StemmerTokenFilterTest, EmptyInput) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("");
  EXPECT_TRUE(tokens.empty());
}

TEST(StemmerTokenFilterTest, PreservesOffsetAndPosition) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("running dogs");
  ASSERT_EQ(tokens.size(), 2u);
  EXPECT_EQ(tokens[0].position, 0u);
  EXPECT_EQ(tokens[1].position, 1u);
  EXPECT_EQ(tokens[0].offset, 0u);
  EXPECT_EQ(tokens[1].offset, 8u);
}

// ============================================================
// Lowercase + stemmer chain
// ============================================================

TEST(StemmerTokenFilterTest, LowercaseThenStem) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params()).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("Running Cats EASILY");
  ASSERT_EQ(tokens.size(), 3u);
  EXPECT_EQ(tokens[0].text, "run");
  EXPECT_EQ(tokens[1].text, "cat");
  EXPECT_EQ(tokens[2].text, "easili");
}

// ============================================================
// Stemmer-only (no lowercase)
// ============================================================

TEST(StemmerTokenFilterTest, StemmerOnlyNoLowercase) {
  auto pipeline =
      TokenizerFactory::create(make_stemmer_params("", {"stemmer"})).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("running");
  ASSERT_EQ(tokens.size(), 1u);
  EXPECT_EQ(tokens[0].text, "run");
}

// ============================================================
// Non-English language
// ============================================================

TEST(StemmerTokenFilterTest, GermanStemming) {
  auto pipeline =
      TokenizerFactory::create(make_stemmer_params("german")).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("laufen");
  ASSERT_EQ(tokens.size(), 1u);
  EXPECT_EQ(tokens[0].text, "lauf");
}

// ============================================================
// ISO code as language
// ============================================================

TEST(StemmerTokenFilterTest, LanguageByISOCode) {
  auto pipeline = TokenizerFactory::create(make_stemmer_params("en")).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("running");
  ASSERT_EQ(tokens.size(), 1u);
  EXPECT_EQ(tokens[0].text, "run");
}

TEST(StemmerTokenFilterTest, PorterAlgorithm) {
  auto pipeline =
      TokenizerFactory::create(make_stemmer_params("porter")).value();
  ASSERT_NE(pipeline, nullptr);

  auto tokens = pipeline->process("running");
  ASSERT_EQ(tokens.size(), 1u);
  EXPECT_EQ(tokens[0].text, "run");
}

TEST(StemmerTokenFilterTest, CodeStemKeepsIdentifiersAndOriginalPositions) {
  auto pipeline = TokenizerFactory::create(
      make_stemmer_params("", {"code", "lowercase", "code_stem"}));
  ASSERT_TRUE(pipeline.has_value());
  auto tokens = pipeline.value()->process("getRunningCats dogs");
  constexpr uint32_t aux = std::numeric_limits<uint32_t>::max();
  const std::vector<Token> expected{{"getrunningcats", 0, 0},
                                    {"get", 0, aux},
                                    {"running", 3, aux},
                                    {"run", 3, aux},
                                    {"cats", 10, aux},
                                    {"cat", 10, aux},
                                    {"dogs", 15, 1},
                                    {"dog", 15, aux}};
  ASSERT_EQ(tokens.size(), expected.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(tokens[i].text, expected[i].text);
    EXPECT_EQ(tokens[i].offset, expected[i].offset);
    EXPECT_EQ(tokens[i].position, expected[i].position);
  }
}

TEST(StemmerTokenFilterTest, CodeStemSkipsNoiseAndUnchangedTerms) {
  StemmerTokenFilter filter(true);
  EXPECT_STREQ(filter.name(), "code_stem");
  EXPECT_STREQ(StemmerTokenFilter().name(), "stemmer");
  ASSERT_TRUE(filter.init({}));
  EXPECT_TRUE(filter.filter({}).empty());
  const std::vector<Token> input{{"id", 0, 0},      {"runs2", 3, 1},
                                 {"café", 9, 2},   {"run", 15, 3},
                                 {"going", 19, 4}, {"v2cats", 25, 5}};
  auto tokens = filter.filter(input);
  ASSERT_EQ(tokens.size(), input.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    EXPECT_EQ(tokens[i].text, input[i].text);
    EXPECT_EQ(tokens[i].offset, input[i].offset);
    EXPECT_EQ(tokens[i].position, input[i].position);
  }
}
