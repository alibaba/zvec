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

#include "db/index/column/fts_column/tokenizer/code_token_filter.h"
#include <algorithm>
#include <limits>
#include <gtest/gtest.h>
#include "db/index/column/fts_column/tokenizer/tokenizer_factory.h"

namespace zvec::fts {
namespace {

constexpr uint32_t kAuxiliaryPosition = std::numeric_limits<uint32_t>::max();

void check_tokens(const std::vector<Token> &actual,
                  const std::vector<Token> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(actual[i].text, expected[i].text);
    EXPECT_EQ(actual[i].offset, expected[i].offset);
    EXPECT_EQ(actual[i].position, expected[i].position);
  }
}

TEST(CodeTokenFilterTest, SplitsUnicodeWordsAndPreservesByteOffsets) {
  FtsIndexParams params;
  params.tokenizer_name = "whitespace";
  params.filters = {"code"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  auto tokens = pipeline.value()->process(
      "中文.caféValue..HTTPServer_2fa. .___ __getURLValue__ getValue()");
  check_tokens(tokens, {{"中文", 0, 0},
                        {"caféValue", 7, 1},
                        {"café", 7, kAuxiliaryPosition},
                        {"Value", 12, kAuxiliaryPosition},
                        {"HTTPServer2fa", 19, 2},
                        {"HTTP", 19, kAuxiliaryPosition},
                        {"Server", 23, kAuxiliaryPosition},
                        {"2fa", 30, kAuxiliaryPosition},
                        {"getURLValue", 40, 3},
                        {"get", 42, kAuxiliaryPosition},
                        {"URL", 45, kAuxiliaryPosition},
                        {"Value", 48, kAuxiliaryPosition},
                        {"getValue", 56, 4},
                        {"get", 56, kAuxiliaryPosition},
                        {"Value", 59, kAuxiliaryPosition}});
  EXPECT_TRUE(pipeline.value()->process("... __ ._.").empty());
}

TEST(CodeTokenFilterTest, ConsecutiveSubwordsStayInsideOneIdentifier) {
  FtsIndexParams params;
  params.filters = {"code", "lowercase", "code_ngrams"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  constexpr auto a = kAuxiliaryPosition;
  check_tokens(pipeline.value()->process("setActiveCellRow next"),
               {{"setactivecellrow", 0, 0}, {"set", 0, a}, {"active", 3, a},
                {"cell", 9, a}, {"row", 13, a}, {"setactive", 0, a},
                {"setactivecell", 0, a}, {"activecell", 3, a},
                {"activecellrow", 3, a}, {"cellrow", 9, a}, {"next", 17, 1}});
  check_tokens(pipeline.value()->process("cache_key"),
               {{"cachekey", 0, 0}, {"cache", 0, a}, {"key", 6, a}});
}

TEST(CodeTokenFilterTest, CompoundRequiresOneVocabularySplit) {
  FtsIndexParams params;
  params.filters = {"code", "lowercase", "code_compound"};
  EXPECT_FALSE(TokenizerFactory::create(params).has_value());
  params.extra_params =
      R"({"code_compound_words":"deep copy abc defg abcd efg"})";
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  check_tokens(pipeline.value()->process("deepcopy abcdefg deepfake"),
               {{"deepcopy", 0, 0}, {"deep", 0, kAuxiliaryPosition},
                {"copy", 4, kAuxiliaryPosition}, {"abcdefg", 9, 1},
                {"deepfake", 17, 2}});
  params.filters = {"code", "lowercase", "code_stem", "code_ngrams"};
  EXPECT_FALSE(TokenizerFactory::create(params).has_value());
  params.filters = {"code_stem"};
  EXPECT_FALSE(TokenizerFactory::create(params).has_value());
}

TEST(CodeTokenFilterTest, CompoundKeepsOriginalByteOffsets) {
  FtsIndexParams params;
  params.tokenizer_name = "whitespace";
  params.filters = {"code", "lowercase", "code_compound"};
  params.extra_params = R"({"code_compound_words":"key word"})";
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  constexpr auto aux = kAuxiliaryPosition;
  // U+212A (Kelvin sign) takes three bytes and lowercases to a single 'k'.
  check_tokens(pipeline.value()->process("x __Keyword__"),
               {{"x", 0, 0}, {"keyword", 4, 1}, {"key", 4, aux},
                {"word", 9, aux}});
  check_tokens(pipeline.value()->process("x __Keyword__"),
               {{"x", 0, 0}, {"keyword", 4, 1}, {"key", 4, aux},
                {"word", 7, aux}});
}

TEST(CodeTokenFilterTest, SplitsBeforeLowercasing) {
  FtsIndexParams params;
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  auto tokens = pipeline.value()->process(
      "get_rpc_request_time abc.xyz.efg getGet base64Encode SHA256 3.14");
  check_tokens(tokens, {{"getrpcrequesttime", 0, 0},
                        {"get", 0, kAuxiliaryPosition},
                        {"rpc", 4, kAuxiliaryPosition},
                        {"request", 8, kAuxiliaryPosition},
                        {"time", 16, kAuxiliaryPosition},
                        {"abc", 21, 1},
                        {"xyz", 25, 2},
                        {"efg", 29, 3},
                        {"getget", 33, 4},
                        {"get", 33, kAuxiliaryPosition},
                        {"get", 36, kAuxiliaryPosition},
                        {"base64encode", 40, 5},
                        {"base64", 40, kAuxiliaryPosition},
                        {"encode", 46, kAuxiliaryPosition},
                        {"sha256", 53, 6},
                        {"3", 60, 7},
                        {"14", 62, 8}});
}

TEST(CodeTokenFilterTest, ExpandsIdentifiersFromJieba) {
  FtsIndexParams params;
  params.tokenizer_name = "jieba";
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  check_tokens(pipeline.value()->process("获取getValue"),
               {{"获取", 0, 0},
                {"getvalue", 6, 1},
                {"get", 6, kAuxiliaryPosition},
                {"value", 9, kAuxiliaryPosition}});
}

std::vector<std::string> terms(const std::vector<Token> &tokens) {
  std::vector<std::string> result;
  for (const auto &token : tokens) result.push_back(token.text);
  return result;
}

TEST(CodeTokenFilterTest, NgramsRespectUpstreamIdentifierBoundaries) {
  for (const auto &tokenizer : {"standard", "jieba"}) {
    SCOPED_TRACE(tokenizer);
    FtsIndexParams params;
    params.tokenizer_name = tokenizer;
    params.filters = {"code", "lowercase", "code_ngrams"};
    auto pipeline = TokenizerFactory::create(params);
    ASSERT_TRUE(pipeline.has_value());
    const auto words = terms(pipeline.value()->process("getRPCRequest_time"));
    EXPECT_NE(std::find(words.begin(), words.end(), "rpcrequest"), words.end());
    // Jieba already split at the underscore. Only Standard can join across it.
    EXPECT_EQ(std::find(words.begin(), words.end(), "requesttime") != words.end(),
              params.tokenizer_name == "standard");
  }
}

TEST(CodeTokenFilterTest, AsciiPathMatchesUnicodeFallback) {
  CodeTokenFilter filter;
  std::vector<std::string> inputs{
      "getHTTP_response XMLParser base64Encode SHA256",
      "__deepcopy__ ___ foo_bar__ HTTP2Server getGet",
      "Win32's packed_data_'s model'S SHA256'sMore",
      "std::vector a/b\\c foo.bar x-y 3.14",
      "aB1C2D ABCd A1b2C _a__B_",
      "",
      " 's "};
  std::string ascii_bytes;
  for (int ch = 0; ch < 128; ++ch) ascii_bytes.push_back(ch);
  inputs.push_back(ascii_bytes);
  for (const auto &input : inputs) {
    SCOPED_TRACE(input);
    auto expected = filter.filter({{input, 17, 0}});
    // A Unicode delimiter selects the decoded path without adding a term.
    for (auto &token : expected) token.offset += 3;
    check_tokens(filter.filter({{"。" + input, 17, 0}}), expected);
  }
}

TEST(CodeTokenFilterTest, DelimitersAndPossessives) {
  FtsIndexParams params;
  params.tokenizer_name = "whitespace";
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  EXPECT_EQ(terms(pipeline.value()->process(
                "fooBar:bazQux std::vector a/b\\c d-e f,g;h foo·bar "
                "a：b，c；d model's Django’s User‘S model＇s")),
            (std::vector<std::string>{
                "foobar", "foo",   "bar",    "bazqux", "baz",  "qux", "std",
                "vector", "a",     "b",      "c",      "d",    "e",   "f",
                "g",      "h",     "foo",    "bar",    "a",    "b",   "c",
                "d",      "model", "django", "user",   "model"}));
  EXPECT_EQ(terms(pipeline.value()->process(
                "sha256 utf8 base64 HTTP2 base64Encode 1,234 12;34 3.14")),
            (std::vector<std::string>{"sha256", "utf8", "base64", "http2",
                                      "base64encode", "base64", "encode", "1",
                                      "234", "12", "34", "3", "14"}));
}

TEST(CodeTokenFilterTest, UnicodeAndInvalidInput) {
  FtsIndexParams params;
  params.tokenizer_name = "whitespace";
  params.filters = {"code"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  EXPECT_EQ(terms(pipeline.value()->process(
                "获取时间 caféValue cafe\u0301Value foo\u200Dbar foo＿bar")),
            (std::vector<std::string>{"获取时间", "caféValue", "café", "Value",
                                      "cafe\u0301Value", "cafe\u0301", "Value",
                                      "foo\u200Dbar", "foobar", "foo", "bar"}));
  EXPECT_TRUE(
      pipeline.value()->process("___ ＿ : ; + () \u200D \u0301").empty());
  const std::string invalid = std::string("foo") + char(0xFF) + "bar";
  check_tokens(pipeline.value()->process(invalid),
               {{"foo", 0, 0}, {"bar", 4, 1}});
}

TEST(CodeTokenFilterTest, PossessivesAcrossUpstreamTokens) {
  for (const auto &tokenizer : {"standard", "jieba", "whitespace"}) {
    SCOPED_TRACE(tokenizer);
    FtsIndexParams params;
    params.tokenizer_name = tokenizer;
    params.filters = {"code", "lowercase"};
    auto pipeline = TokenizerFactory::create(params);
    ASSERT_TRUE(pipeline.has_value());
    EXPECT_EQ(terms(pipeline.value()->process("model's Django’s")),
              (std::vector<std::string>{"model", "django"}));
    EXPECT_EQ(terms(pipeline.value()->process("model ' s")),
              (std::vector<std::string>{"model", "s"}));
  }
}

TEST(CodeTokenFilterTest, PossessivesAfterDigitsAndConnectors) {
  FtsIndexParams params;
  params.tokenizer_name = "whitespace";
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  EXPECT_EQ(terms(pipeline.value()->process(
                "Win32's SHA256’s packed_data_'s SHA256‘S SHA256＇s")),
            (std::vector<std::string>{"win32", "sha256", "packeddata", "packed",
                                      "data", "sha256", "sha256"}));
  EXPECT_EQ(
      terms(pipeline.value()->process("Win32 ' s SHA256'sMore")),
      (std::vector<std::string>{"win32", "s", "sha256", "smore", "s", "more"}));
  check_tokens(pipeline.value()->process("SHA256’s next"),
               {{"sha256", 0, 0}, {"next", 11, 1}});
}

TEST(CodeTokenFilterTest, NumericAndConnectorPossessivesAcrossTokens) {
  CodeTokenFilter filter;
  for (const auto &body : {std::string("Win32"), std::string("SHA256"),
                           std::string("packed_data_")}) {
    SCOPED_TRACE(body);
    const auto expected =
        body == "packed_data_"
            ? std::vector<std::string>{"packeddata", "packed", "data"}
            : std::vector<std::string>{body};
    const auto offset = static_cast<uint32_t>(body.size());
    for (const auto &quote : {std::string("'"), std::string("’"),
                              std::string("‘"), std::string("＇")}) {
      SCOPED_TRACE(quote);
      EXPECT_EQ(terms(filter.filter({{body, 0, 0}, {quote + "s", offset, 1}})),
                expected);
      EXPECT_EQ(terms(filter.filter(
                    {{body, 0, 0},
                     {quote, offset, 1},
                     {"S", offset + static_cast<uint32_t>(quote.size()), 2}})),
                expected);
    }
  }
  // A gap or a continuing identifier must not be mistaken for a suffix.
  EXPECT_EQ(terms(filter.filter({{"SHA256", 0, 0}, {"'s", 7, 1}})),
            (std::vector<std::string>{"SHA256", "s"}));
  EXPECT_EQ(
      terms(filter.filter({{"SHA256", 0, 0}, {"'s", 6, 1}, {"More", 8, 2}})),
      (std::vector<std::string>{"SHA256", "s", "More"}));
}

TEST(CodeTokenFilterTest, DoesNotInferDiscardedPossessivePunctuation) {
  CodeTokenFilter filter;
  EXPECT_EQ(terms(filter.filter({{"SHA256", 0, 0}, {"s", 9, 1}})),
            (std::vector<std::string>{"SHA256", "s"}));
  FtsIndexParams params;
  params.tokenizer_name = "standard";
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  EXPECT_EQ(terms(pipeline.value()->process("SHA256’s")),
            (std::vector<std::string>{"sha256", "s"}));
}

TEST(CodeTokenFilterTest, StandardBoundaryByteOffsets) {
  FtsIndexParams params;
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  check_tokens(
      pipeline.value()->process("fooBar:bazQux model's 中文：caféValue"),
      {{"foobar", 0, 0},
       {"foo", 0, kAuxiliaryPosition},
       {"bar", 3, kAuxiliaryPosition},
       {"bazqux", 7, 1},
       {"baz", 7, kAuxiliaryPosition},
       {"qux", 10, kAuxiliaryPosition},
       {"model", 14, 2},
       {"中", 22, 3},
       {"文", 25, 4},
       {"cafévalue", 31, 5},
       {"café", 31, kAuxiliaryPosition},
       {"value", 36, kAuxiliaryPosition}});
}

TEST(CodeTokenFilterTest, CompactsOriginalIdentifiersByDefault) {
  CodeTokenFilter direct;
  check_tokens(direct.filter({{"getHTTP_response", 0, 0}}),
               {{"getHTTPresponse", 0, 0},
                {"get", 0, kAuxiliaryPosition},
                {"HTTP", 3, kAuxiliaryPosition},
                {"response", 8, kAuxiliaryPosition}});
  FtsIndexParams params;
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  check_tokens(pipeline.value()->process("getHTTP_response"),
               {{"gethttpresponse", 0, 0},
                {"get", 0, kAuxiliaryPosition},
                {"http", 3, kAuxiliaryPosition},
                {"response", 8, kAuxiliaryPosition}});
  EXPECT_EQ(terms(pipeline.value()->process("foo__bar foo＿bar")),
            (std::vector<std::string>{"foobar", "foo", "bar", "foobar", "foo",
                                      "bar"}));
}

TEST(CodeTokenFilterTest, AvoidsDuplicateSinglePartOriginals) {
  FtsIndexParams params;
  params.filters = {"code", "lowercase"};
  auto pipeline = TokenizerFactory::create(params);
  ASSERT_TRUE(pipeline.has_value());
  check_tokens(pipeline.value()->process("__deepcopy__"), {{"deepcopy", 2}});
  EXPECT_EQ(
      terms(pipeline.value()->process("_plain_ ___ SHA256 __foo_bar__")),
      (std::vector<std::string>{"plain", "sha256", "foobar", "foo", "bar"}));
}

TEST(CodeTokenFilterTest, AuxiliarySubwordsDoNotAdvancePrimaryPositions) {
  for (const auto &tokenizer : {"standard", "jieba", "whitespace"}) {
    SCOPED_TRACE(tokenizer);
    FtsIndexParams params;
    params.tokenizer_name = tokenizer;
    params.filters = {"code", "lowercase"};
    auto pipeline = TokenizerFactory::create(params);
    ASSERT_TRUE(pipeline.has_value());
    const auto tokens =
        pipeline.value()->process("call getRPCRequest_time abc");
    if (std::string(tokenizer) == "jieba") {
      // Jieba already splits at this underscore; the filter preserves upstream
      // boundaries instead of rejoining separate input tokens.
      check_tokens(tokens, {{"call", 0, 0},
                            {"getrpcrequest", 5, 1},
                            {"get", 5, kAuxiliaryPosition},
                            {"rpc", 8, kAuxiliaryPosition},
                            {"request", 11, kAuxiliaryPosition},
                            {"time", 19, 2},
                            {"abc", 24, 3}});
    } else {
      check_tokens(tokens, {{"call", 0, 0},
                            {"getrpcrequesttime", 5, 1},
                            {"get", 5, kAuxiliaryPosition},
                            {"rpc", 8, kAuxiliaryPosition},
                            {"request", 11, kAuxiliaryPosition},
                            {"time", 19, kAuxiliaryPosition},
                            {"abc", 24, 2}});
    }
    // A later standalone occurrence remains a primary term; repeated auxiliary
    // occurrences are retained so term-frequency accounting is unchanged.
    check_tokens(pipeline.value()->process("getGet get"),
                 {{"getget", 0, 0},
                  {"get", 0, kAuxiliaryPosition},
                  {"get", 3, kAuxiliaryPosition},
                  {"get", 7, 1}});
  }
}

}  // namespace
}  // namespace zvec::fts
