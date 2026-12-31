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

#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include "db/common/file_helper.h"
#include "zvec/db/collection.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/options.h"
#include "zvec/db/schema.h"
#include "zvec/db/status.h"
#include "zvec/db/type.h"

using namespace zvec;

static const std::string kTestPath = "./test_fts_query";

class FtsQueryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    FileHelper::RemoveDirectory(kTestPath);
  }
  void TearDown() override {
    FileHelper::RemoveDirectory(kTestPath);
  }

  // Create a schema with one STRING field (for forward) and one FTS field.
  static CollectionSchema::Ptr CreateFtsSchema() {
    auto schema = std::make_shared<CollectionSchema>("fts_demo");
    // A simple scalar field for forward store
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    // FTS indexed field
    schema->add_field(
        std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                      std::make_shared<FtsIndexParams>()));
    // A vector field is required for Collection to work (segment open expects
    // at least one vector field in the normal schema path).
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return schema;
  }

  static CollectionSchema::Ptr CreateNGramFtsSchema() {
    auto schema = std::make_shared<CollectionSchema>("ngram_fts_demo");
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    auto fts_params = std::make_shared<FtsIndexParams>(
        "ngram", std::vector<std::string>{},
        R"({"ngram_min":2,"ngram_max":2,"token_chars":["letter"]})");
    schema->add_field(std::make_shared<FieldSchema>(
        "content", DataType::STRING, false, std::move(fts_params)));
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return schema;
  }

  static Doc MakeDoc(uint64_t id, const std::string &title,
                     const std::string &content) {
    Doc doc;
    doc.set_pk("pk_" + std::to_string(id));
    doc.set<std::string>("title", title);
    doc.set<std::string>("content", content);
    // dummy vector
    doc.set<std::vector<float>>("vec", std::vector<float>(4, float(id + 0.1)));
    return doc;
  }
};

TEST_F(FtsQueryTest, BasicFtsQuery) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();

  // Insert documents
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world from zvec"));
  docs.push_back(MakeDoc(1, "guide", "hello foo bar"));
  docs.push_back(MakeDoc(2, "faq", "baz qux nothing here"));
  docs.push_back(MakeDoc(3, "tips", "hello hello hello world"));

  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value()) << insert_res.error().message();

  // FTS query: search for "hello"
  SearchQuery vq;
  vq.target_.field_name_ = "content";
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "hello";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_TRUE(query_res.has_value()) << query_res.error().message();

  auto &results = query_res.value();
  // Documents 0, 1, 3 contain "hello"; document 2 does not.
  ASSERT_GE(results.size(), 2u);
  ASSERT_LE(results.size(), 3u);
}

TEST_F(FtsQueryTest, ReadOnlyReopenPreservesPhraseMatches) {
  auto schema = CreateFtsSchema();
  schema->get_field("title")->set_index_params(FtsIndexParams{});
  CollectionOptions options;
  auto created = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = std::move(created.value());
  std::vector<Doc> docs{MakeDoc(0, "hello world", "world hello"),
                        MakeDoc(1, "world hello", "hello world"),
                        MakeDoc(2, "hello world", "hello world")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), docs.size());
  for (const auto &status : inserted.value()) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(col->flush().ok());
  auto deleted = col->delete_({"pk_2"});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_EQ(deleted->size(), 1u);
  ASSERT_TRUE(deleted->front().ok());
  ASSERT_TRUE(col->close().ok());

  options.read_only_ = true;
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto check_phrase = [&](const std::string &field, const std::string &pk) {
    SearchQuery query;
    query.target_.field_name_ = field;
    query.topk_ = 10;
    FtsClause clause;
    clause.query_string_ = R"("hello world")";
    query.target_.clause_ = clause;
    auto hits = reopened.value()->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits->size(), 1u);
    EXPECT_EQ(hits->front()->pk(), pk);
  };
  check_phrase("title", "pk_0");
  check_phrase("content", "pk_1");
}

TEST_F(FtsQueryTest, NGramTokenizerEndToEnd) {
  auto schema = CreateNGramFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();

  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "chinese",
                         "\xE4\xB8\xAD\xE6\x96\x87\xE5\x88\x86\xE8\xAF\x8D"));
  docs.push_back(MakeDoc(1, "english", "english tokenizer"));
  auto insert_result = col->insert(docs);
  ASSERT_TRUE(insert_result.has_value()) << insert_result.error().message();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "\xE4\xB8\xAD\xE6\x96\x87";
  query.target_.clause_ = fts;

  auto query_result = col->query(query);
  ASSERT_TRUE(query_result.has_value()) << query_result.error().message();
  ASSERT_EQ(query_result.value().size(), 1u);
}

TEST_F(FtsQueryTest, JiebaMatchStringIgnoresWhitespace) {
  auto schema = CreateFtsSchema();
  schema->get_field("content")->set_index_params(FtsIndexParams("jieba"));
  auto result = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();
  std::vector<Doc> docs{MakeDoc(0, "intro", "hello world")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->front().ok()) << inserted->front();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  FtsClause fts;
  fts.match_string_ = "xyzzy plugh";
  query.target_.clause_ = fts;
  auto hits = col->query(query);
  ASSERT_TRUE(hits.has_value()) << hits.error().message();
  EXPECT_TRUE(hits.value().empty());

  fts.match_string_ = "hello plugh";
  query.target_.clause_ = fts;
  hits = col->query(query);
  ASSERT_TRUE(hits.has_value()) << hits.error().message();
  ASSERT_EQ(hits.value().size(), 1u);
  EXPECT_EQ(hits.value()[0]->pk(), "pk_0");
}

TEST_F(FtsQueryTest, CodeFilterBoundariesMatchString) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = opened.value();
  std::vector<Doc> docs{MakeDoc(0, "", "fooBar:bazQux model's"),
                        MakeDoc(1, "", "unrelated text")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  auto check = [&](const std::string &text, bool should_match) {
    SCOPED_TRACE(text);
    FtsClause clause;
    clause.match_string_ = text;
    query.target_.clause_ = clause;
    auto hits = col->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits.value().size(), should_match ? 1u : 0u);
    if (should_match) {
      EXPECT_EQ(hits.value().front()->pk(), "pk_0");
    }
  };
  check("foo", true);
  check("baz", true);
  check("model", true);
  check("model's", true);
  check("model’s", true);
  check("s", false);
  check("foobar", true);
}


TEST_F(FtsQueryTest, CodeFilterCompactedOriginalsMatchString) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());
  std::vector<Doc> docs{MakeDoc(0, "", "call getHTTP_response"),
                        MakeDoc(1, "", "call getHttpResponse"),
                        MakeDoc(2, "", "call get HTTP response"),
                        MakeDoc(3, "", "__deepcopy__")};
  ASSERT_TRUE(col->insert(docs).has_value());
  auto check = [&](const std::string &text,
                   const std::set<std::string> &expected) {
    SCOPED_TRACE(text);
    for (bool structured : {false, true}) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      if (structured) {
        clause.query_string_ = text;
      } else {
        clause.match_string_ = text;
      }
      query.target_.clause_ = clause;
      auto qp = std::make_shared<FtsQueryParams>();
      qp->set_default_operator("and");
      query.target_.query_params_ = qp;
      auto hits = col->query(query);
      ASSERT_TRUE(hits.has_value()) << hits.error().message();
      std::set<std::string> actual;
      for (const auto &doc : hits.value()) actual.insert(doc->pk());
      EXPECT_EQ(actual, expected);
    }
  };
  check("gethttpresponse", {"pk_0", "pk_1"});
  check("getHTTP_response", {"pk_0", "pk_1"});
  check("getHttpResponse", {"pk_0", "pk_1"});
  check("get http response", {"pk_0", "pk_1", "pk_2"});
  check("deepcopy", {"pk_3"});
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  check("gethttpresponse", {"pk_0", "pk_1"});
}

TEST_F(FtsQueryTest, CodeExpansionsDoNotAddRequiredTerms) {
  auto schema = CreateFtsSchema();
  schema->get_field("content")->set_index_params(FtsIndexParams(
      "standard",
      {"code", "lowercase", "code_compound", "code_ngrams", "code_stem"},
      R"({"code_compound_words":"user name"})"));
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());
  std::vector<Doc> docs{MakeDoc(0, "", "getUsername flag"),
                        MakeDoc(1, "", "getUsers"),
                        MakeDoc(2, "", "name"),
                        MakeDoc(3, "", "getusername"),
                        MakeDoc(4, "", "username"),
                        MakeDoc(5, "", "foobarbaz foo bar baz")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  for (const auto &status : *inserted) ASSERT_TRUE(status.ok()) << status;

  auto check = [&](const std::string &text,
                   const std::set<std::string> &expected, bool use_and = true) {
    SCOPED_TRACE(text);
    for (bool structured : {false, true}) {
      SCOPED_TRACE(structured);
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      if (structured) {
        clause.query_string_ = text;
      } else {
        clause.match_string_ = text;
      }
      query.target_.clause_ = clause;
      if (use_and) {
        auto qp = std::make_shared<FtsQueryParams>();
        qp->set_default_operator("and");
        query.target_.query_params_ = qp;
      }
      auto hits = col->query(query);
      ASSERT_TRUE(hits.has_value()) << hits.error().message();
      std::set<std::string> actual;
      for (const auto &doc : hits.value()) actual.insert(doc->pk());
      EXPECT_EQ(actual, expected);
    }
  };
  auto check_all = [&]() {
    // A split identifier can lack the query's compound parts or whole stem.
    check("username", {"pk_0", "pk_4"});
    check("getusers", {"pk_1"});
    check("FooBarBaz", {"pk_5"});  // No foobar or barbaz in this document.
    // AND still requires separate input words and original code subwords.
    check("username flag", {"pk_0"});
    check("getUsername", {"pk_0"});
    // Default OR still expands username to user and name. Users stems to user.
    check("username", {"pk_0", "pk_1", "pk_2", "pk_4"}, false);
  };
  check_all();
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  check_all();
}

TEST_F(FtsQueryTest, CodeFilterPossessivesMatchWithAndOperator) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  // Keep apostrophes so this test exercises the filter's suffix handling.
  params->set_tokenizer_name("whitespace");
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());
  std::vector<Doc> docs{MakeDoc(0, "", "SHA256"), MakeDoc(1, "", "Win32"),
                        MakeDoc(2, "", "packed_data_")};
  ASSERT_TRUE(col->insert(docs).has_value());
  auto check = [&]() {
    for (const auto &test :
         {std::pair<std::string, std::string>{"SHA256’s", "pk_0"},
          {"Win32's", "pk_1"},
          {"packed_data_'s", "pk_2"}}) {
      SCOPED_TRACE(test.first);
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      clause.match_string_ = test.first;
      query.target_.clause_ = clause;
      auto qp = std::make_shared<FtsQueryParams>();
      qp->set_default_operator("and");
      query.target_.query_params_ = qp;
      auto hits = col->query(query);
      ASSERT_TRUE(hits.has_value()) << hits.error().message();
      ASSERT_EQ(hits.value().size(), 1u);
      EXPECT_EQ(hits.value().front()->pk(), test.second);
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_F(FtsQueryTest, CodeFilterRejectsPhraseQueries) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());

  auto check = [&]() {
    // The first query previously matched start@0 after bar@UINT32_MAX wrapped.
    // Reject phrase syntax even when the phrase is a single word, empty after
    // analysis, negated, or removable by a later AST rewrite.
    for (const auto &text :
         {R"("bar start")", R"("start foobar")", R"("bar")", R"("fooBar")",
          R"("")", R"("!!!")", R"(start OR "bar start")",
          R"(start AND "bar start")", R"(start NOT "bar start")",
          R"(-"bar start")", R"(+"bar start")",
          R"(start AND (foobar OR (bar AND "bar start")))",
          R"(start AND -start AND "bar start")"}) {
      SCOPED_TRACE(text);
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      clause.query_string_ = text;
      query.target_.clause_ = clause;
      auto expect_error = [](const auto &result) {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(result.error().message(),
                  "Phrase queries are not supported on field 'content' with "
                  "the 'code' token filter.");
      };
      ASSERT_NO_FATAL_FAILURE(expect_error(col->query(query)));

      GroupByVectorQuery grouped;
      grouped.target_ = query.target_;
      grouped.group_by_field_name_ = "title";
      ASSERT_NO_FATAL_FAILURE(expect_error(col->group_by_query(grouped)));

      SubQuery ordinary;
      ordinary.target_.field_name_ = "content";
      FtsClause ordinary_clause;
      ordinary_clause.match_string_ = "start";
      ordinary.target_.clause_ = ordinary_clause;
      SubQuery phrase;
      phrase.target_ = query.target_;
      MultiQuery multi;
      multi.queries = {ordinary, phrase};
      ASSERT_NO_FATAL_FAILURE(expect_error(col->query(multi)));
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  std::vector<Doc> docs{MakeDoc(0, "", "start fooBar")};
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_F(FtsQueryTest, CodeFilterPhraseRestrictionIsFieldAndQuerySpecific) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  schema->add_field(std::make_shared<FieldSchema>(
      "plain", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());

  auto check = [&](const std::string &field, const std::string &text,
                   bool structured, size_t expected_count) {
    SCOPED_TRACE(field + ": " + text);
    SearchQuery query;
    query.target_.field_name_ = field;
    query.topk_ = 10;
    FtsClause clause;
    if (structured) {
      clause.query_string_ = text;
    } else {
      clause.match_string_ = text;
    }
    query.target_.clause_ = clause;
    auto hits = col->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits.value().size(), expected_count);
    if (expected_count != 0) {
      EXPECT_EQ(hits.value().front()->pk(), "pk_0");
    }
  };
  ASSERT_NO_FATAL_FAILURE(check("content", "bar AND start", true, 0));
  ASSERT_NO_FATAL_FAILURE(check("content", R"("bar start")", false, 0));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("bar start")", true, 0));
  auto doc = MakeDoc(0, "", "start fooBar");
  doc.set<std::string>("plain", "bar start");
  std::vector<Doc> docs{std::move(doc)};
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_NO_FATAL_FAILURE(check("content", "bar AND start", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", "foobar", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", R"(bar\" AND start)", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", R"("bar start")", false, 1));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("bar start")", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("start bar")", true, 0));
}

TEST_F(FtsQueryTest, NGramConfigErrorIsReturnedByCreateCollection) {
  auto schema = CreateNGramFtsSchema();
  auto field = schema->get_field("content");
  auto params =
      std::dynamic_pointer_cast<FtsIndexParams>(field->index_params());
  ASSERT_NE(params, nullptr);
  params->set_extra_params(R"({"ngram_min":1,"ngram_max":3})");

  CollectionOptions options;
  options.read_only_ = false;
  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);

  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().message().find("ngram_max - ngram_min must be <= 1"),
            std::string::npos);
}

TEST_F(FtsQueryTest, FtsQueryEmptyField) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  SearchQuery vq;
  vq.target_.field_name_ = "";  // empty
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "hello";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_FALSE(query_res.has_value());
}

TEST_F(FtsQueryTest, FtsQueryNoMatch) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());

  SearchQuery vq;
  vq.target_.field_name_ = "content";
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "nonexistent_term_xyz";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_TRUE(query_res.has_value());
  ASSERT_EQ(query_res.value().size(), 0u);
}

// Verify that FTS fields do NOT support add/alter/drop column operations.
// The schema change validation only allows basic numeric types [INT32..DOUBLE].
TEST_F(FtsQueryTest, FtsFieldUnsupportedAddColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to add a new FTS column — should fail
  auto fts_field = std::make_shared<FieldSchema>(
      "new_fts", DataType::STRING, true, std::make_shared<FtsIndexParams>());
  auto status = col->add_column(fts_field, "", AddColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(FtsQueryTest, FtsFieldUnsupportedDropColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to drop an existing FTS column — should fail
  auto status = col->drop_column("content");
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(FtsQueryTest, FtsFieldUnsupportedAlterColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to alter (rename) the FTS column — should fail
  auto status = col->alter_column("content", "content_renamed", nullptr,
                                  AlterColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);

  // Attempt to alter the FTS column with a new schema — should also fail
  auto new_fts_field = std::make_shared<FieldSchema>(
      "content", DataType::STRING, true, std::make_shared<FtsIndexParams>());
  status =
      col->alter_column("content", "", new_fts_field, AlterColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}
