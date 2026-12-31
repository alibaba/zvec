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

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/db/doc.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_ast_rewriter.h"
#include "db/index/column/fts_column/fts_field.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/fts_column/fts_writing_reader.h"
#include "db/index/column/fts_column/iterator/fts_batch_disjunction_iterator.h"
#include "db/index/column/fts_column/iterator/fts_term_iterator.h"
#include "db/index/column/fts_column/parser/fts_query_parser.h"
#include "fts_workspace_test.h"

namespace zvec::fts {
namespace {

class FtsReaderTest : public FtsWorkspaceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(FtsWorkspaceTest::SetUp());
    ASSERT_EQ(0,
              ailego::MemoryLimitPool::get_instance().init(32 * 1024 * 1024));
    FileHelper::RemoveDirectory(legacy_path_);
    auto params = std::make_shared<zvec::FtsIndexParams>("whitespace");
    auto field =
        std::make_shared<FieldSchema>("text", DataType::STRING, false, params);
    legacy_ = FtsIndexer::CreateAndOpen(legacy_path_, {field}, true);
    ASSERT_TRUE(legacy_);
    FtsIndexParams pipeline_params;
    pipeline_params.tokenizer_name = "whitespace";
    auto pipeline = TokenizerFactory::create(pipeline_params);
    ASSERT_TRUE(pipeline);
    pipeline_ = *pipeline;
  }
  void TearDown() override {
    legacy_.reset();
    FileHelper::RemoveDirectory(legacy_path_);
    std::remove(custom_path_.c_str());
  }

  void build(uint32_t rows = 300, uint32_t rare_every = 0) {
    // Independent text input for both formats. The test's small in-memory
    // oracle is not a production conversion path.
    std::map<std::string, std::map<uint32_t, std::vector<uint32_t>>> terms;
    std::vector<std::optional<uint32_t>> lengths(rows);
    uint64_t tokens = 0, present = 0;
    for (uint32_t row = 0; row < lengths.size(); ++row) {
      if (row % 17 == 1) {
        continue;  // Missing field differs from present zero-token text.
      }
      std::string text;
      if (row != 0) {
        const char *patterns[] = {"alpha beta alpha", "beta gamma",
                                  "alpha alpha beta", "gamma alpha",
                                  "alpha beta gamma"};
        text = patterns[row % 5];
        for (uint32_t i = 0; i < row % 7; ++i) {
          text += " delta";
        }
        if (row + 1 == rows || (rare_every && row % rare_every == 0)) {
          text += " unique";
        }
      }
      ASSERT_TRUE(legacy_->insert("text", row, text).ok());
      std::istringstream input(text);
      std::string word;
      uint32_t position = 0;
      while (input >> word) {
        terms[word][row].push_back(position++);
      }
      lengths[row] = position;
      tokens += position;
      ++present;
    }
    ASSERT_TRUE(legacy_->flush().ok());
    format::FieldMetadata field;
    field.name = "text";
    field.id[0] = 1;
    field.incarnation[0] = 2;
    field.present_count = field.scoring_document_count = present;
    field.total_tokens = tokens;
    auto writer = FtsFieldWriter::Create(lengths.size(), field, {}, workspace_);
    ASSERT_TRUE(writer);
    for (uint32_t row = 0; row < lengths.size(); ++row) {
      ASSERT_TRUE((*writer)
                      ->add_document(row, lengths[row].has_value(),
                                     lengths[row].value_or(0))
                      .ok());
    }
    ASSERT_TRUE((*writer)->finish_documents().ok());
    for (const auto &[term, documents] : terms) {
      ASSERT_TRUE((*writer)->begin_term(term).ok());
      for (const auto &[doc, positions] : documents) {
        const auto &positions_view = positions;
        size_t offset = 0;
        ASSERT_TRUE((*writer)
                        ->add_posting(doc, positions.size(),
                                      [&]() -> Result<std::optional<uint32_t>> {
                                        if (offset == positions_view.size()) {
                                          return std::optional<uint32_t>{};
                                        }
                                        return std::optional<uint32_t>{
                                            positions_view[offset++]};
                                      })
                        .ok());
      }
      ASSERT_TRUE((*writer)->end_term().ok());
    }
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(custom_path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    auto completed = (*writer)->finish(container->get(), 0);
    ASSERT_TRUE(completed);
    format::Metadata metadata;
    metadata.base_id[0] = 3;
    metadata.base_generation = 1;
    metadata.row_count = lengths.size();
    metadata.fields.push_back(*completed);
    ASSERT_TRUE((*container)->finish(metadata).ok());
  }

  std::string legacy_path_{"fts_reader_legacy"};
  std::string custom_path_{"fts_reader_custom.zfts"};
  FtsIndexer::Ptr legacy_;
  TokenizerPipelinePtr pipeline_;
};

TEST_F(FtsReaderTest, ReopenedMinimumLengthStillCoversOlderRows) {
  ASSERT_TRUE(legacy_->insert("text", 0, "needle").ok());
  auto column = legacy_->get("text");
  auto *ctx = column->ctx();
  auto scorer = std::make_shared<BM25Scorer>();
  scorer->update_stats(1, 1);
  auto reader = LegacyFtsReader::Create(
      {ctx, nullptr, column->postings_cf(), column->positions_cf(),
       ctx->get_cf(std::string("text") + kFtsTfSuffix),
       ctx->get_cf(std::string("text") + kFtsMaxTfSuffix),
       ctx->get_cf(std::string("text") + kFtsDocLenSuffix)},
      scorer);
  ASSERT_TRUE(reader);
  (*reader)->observe_length(100);
  scorer->update_stats(2, 101);
  auto term = (*reader)->lookup("needle");
  ASSERT_TRUE(term && *term);
  EXPECT_GE((*term)->max_score(1), scorer->score(1, 1, 1));
}

TEST_F(FtsReaderTest, OnlyPackedPostingsRetainTheRocksDbValue) {
  ASSERT_TRUE(legacy_->insert("text", 0, "word other word").ok());
  ASSERT_TRUE(legacy_->insert("text", 2, "word").ok());
  ASSERT_TRUE(legacy_->flush().ok());
  auto column = legacy_->get("text");
  auto *ctx = column->ctx();
  auto reader = LegacyFtsReader::Create(
      {ctx, nullptr, column->postings_cf(), column->positions_cf()},
      std::make_shared<BM25Scorer>());
  ASSERT_TRUE(reader);
  for (bool packed : {false, true}) {
    SCOPED_TRACE(packed);
    if (packed) {
      ASSERT_TRUE(legacy_->seal("text").ok());
    }
    auto value = std::make_shared<rocksdb::PinnableSlice>();
    ASSERT_TRUE(
        ctx->db_
            ->Get(ctx->read_opts_, column->postings_cf(), "word", value.get())
            .ok());
    std::weak_ptr<rocksdb::PinnableSlice> pin = value;
    auto term = (*reader)->decode("word", std::move(value));
    ASSERT_TRUE(term && *term);
    EXPECT_EQ(!packed, pin.expired());
    auto posting = (*term)->postings();
    ASSERT_TRUE(posting);
    term->reset();
    EXPECT_EQ(0u, (*posting)->next().value());
    EXPECT_EQ(2u, (*posting)->next().value());
    posting->reset();
    EXPECT_TRUE(pin.expired());
  }
}

TEST_F(FtsReaderTest, RepeatedPhraseTermsShareStorageAndAdvanceIndependently) {
  auto column = legacy_->get("text");
  // A valid 128 KiB posting fits on its own, but charging it per occurrence
  // would exceed the 64 MiB read budget for this legal phrase.
  roaring::Roaring bitmap;
  for (uint32_t id = 0; id < (1u << 20); id += 2) {
    bitmap.add(id);
  }
  std::string encoded(bitmap.getSizeInBytes(), '\0');
  bitmap.write(encoded.data());
  ASSERT_GT(encoded.size() * 512, 64u * 1024 * 1024);
  ASSERT_TRUE(
      column->ctx()
          ->db_
          ->Put(rocksdb::WriteOptions{}, column->postings_cf(), "word", encoded)
          .ok());
  auto reader = LegacyFtsReader::Create(
      {column->ctx(), nullptr, column->postings_cf(), column->positions_cf()},
      std::make_shared<BM25Scorer>());
  ASSERT_TRUE(reader);
  std::vector<std::string_view> phrase(513, "word");
  phrase[1] = "missing";
  auto terms = (*reader)->lookup_many(phrase);
  ASSERT_TRUE(terms);
  ASSERT_EQ(phrase.size(), terms->size());
  ASSERT_NE(nullptr, (*terms)[0]);
  EXPECT_EQ(nullptr, (*terms)[1]);
  ASSERT_EQ((*terms)[0], (*terms)[2]);
  auto first = (*terms)[0]->postings();
  auto last = (*terms)[2]->postings();
  ASSERT_TRUE(first && last);
  EXPECT_EQ(0u, (*first)->next().value());
  EXPECT_EQ(2u, (*first)->next().value());
  EXPECT_EQ(0u, (*last)->next().value());
}

TEST_F(FtsReaderTest, WideLegacyRowBoundsCachedTokensBeforeWal) {
  auto params = std::make_shared<zvec::FtsIndexParams>("whitespace");
  FieldSchema second("other", DataType::STRING, true, params);
  ASSERT_TRUE(legacy_->create_field_indexer(second).ok());
  std::string large;
  for (size_t i = 0; i < 40000; ++i) {
    large += "word ";
  }
  Doc doc;
  doc.set_operator(Operator::INSERT);
  doc.set("text", large);
  doc.set("other", std::string("small"));
  FtsIndexer::PreparedWrite pending;
  ASSERT_TRUE(legacy_->prepare_write(doc, &pending).ok());
  ASSERT_EQ(2u, pending.size());
  for (const auto &[column, tokens] : pending) {
    EXPECT_EQ(column->field_schema()->name() == "other", tokens.has_value());
  }
  doc.set("text", large + std::string(kMaxTokenBytes + 1, 'x'));
  pending.clear();
  EXPECT_FALSE(legacy_->prepare_write(doc, &pending).ok());
}

TEST_F(FtsReaderTest, LongLegacyKeysRetainTheirPrefixAcrossPositionReads) {
  const std::string long_key((1u << 20) + 1, 'q');
  // Current writes and backfills reject these keys. Seed the historical
  // layout directly through the same raw column path used by WAL replay.
  ASSERT_FALSE(legacy_->insert("text", 0, long_key).ok());
  auto column = legacy_->get("text");
  ASSERT_TRUE(column->insert(0, long_key + " word " + long_key));
  ASSERT_TRUE(column->insert(1, "word " + long_key));
  ASSERT_TRUE(legacy_->flush().ok());
  FtsQueryParams params;
  params.topk = 2;
  auto hits = column->search(TermNode(long_key), params);
  ASSERT_TRUE(hits && hits->size() == 2);
  auto *ctx = column->ctx();
  auto reader = LegacyFtsReader::Create(
      {ctx, nullptr, column->postings_cf(), column->positions_cf(),
       ctx->get_cf(std::string("text") + kFtsTfSuffix), nullptr,
       ctx->get_cf(std::string("text") + kFtsDocLenSuffix)},
      std::make_shared<BM25Scorer>());
  ASSERT_TRUE(reader);
  auto terms = (*reader)->lookup_many({long_key, "word", long_key});
  ASSERT_TRUE(terms);
  ASSERT_EQ((*terms)[0], (*terms)[2]);
  auto read_row = [&](uint32_t row) {
    auto posting = (*terms)[0]->postings();
    if (!posting) {
      return false;
    }
    auto found = (*posting)->advance(row);
    if (!found || *found != row) {
      return false;
    }
    std::vector<FtsPhraseTerm> phrase{{(*terms)[row], nullptr},
                                      {(*terms)[1 - row], nullptr},
                                      {(*terms)[0], nullptr}};
    for (int i = 0; i < 12; ++i) {
      auto payload = (*posting)->payload();
      auto positions = (*reader)->positions(phrase, row);
      if (!payload || payload->tf != 2 - row || payload->length != 3 - row ||
          !positions) {
        return false;
      }
      for (size_t j = 0; j < phrase.size(); ++j) {
        bool is_long = phrase[j].term == (*terms)[0];
        auto first = (*positions)[j]->next();
        if (!first || *first != (is_long ? row : 1 - row)) {
          return false;
        }
        auto next = (*positions)[j]->next();
        if (!next || *next != (is_long && row == 0 ? std::optional<uint32_t>{2}
                                                   : std::nullopt)) {
          return false;
        }
      }
    }
    return true;
  };
  // Two overlapping phrases use the same term handles in opposite orders.
  auto first = std::async(std::launch::async, read_row, 0u);
  EXPECT_TRUE(read_row(1));
  EXPECT_TRUE(first.get());

  auto posting = std::make_shared<rocksdb::PinnableSlice>();
  ASSERT_TRUE(
      ctx->db_
          ->Get(ctx->read_opts_, column->postings_cf(), "word", posting.get())
          .ok());
  // The value fits on its own; its retained composite key crosses the cap.
  std::string oversized(kFtsLegacyValueBudget - posting->size(), 'x');
  auto rejected = (*reader)->decode(oversized, std::move(posting));
  ASSERT_FALSE(rejected);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, rejected.error().code());
}

TEST_F(FtsReaderTest, WritingPhraseReusesPositionedPostings) {
  build(64);
  FtsQueryParser parser;
  auto phrase = parser.parse("\"alpha beta\"", pipeline_);
  ASSERT_TRUE(phrase);
  for (bool mmap : {true, false}) {
    uint64_t direct_reads = 0;
    std::vector<FtsResult> expected;
    for (bool joined : {false, true}) {
      auto file = FtsContainerReader::Open(custom_path_, mmap, 16u << 20);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      auto reader = OpenCustomFtsReader(*field);
      ASSERT_TRUE(reader);
      if (joined) {
        reader = OpenWritingFtsReader({*reader}, {64});
        ASSERT_TRUE(reader);
      }
      FtsColumnIndexer column;
      ASSERT_TRUE(column.open_reader("text", *reader));
      FtsQueryParams params;
      params.topk = 64;
      const auto before = (*file)->start_read_stats().range_reads;
      auto hits = column.search(*phrase, params);
      ASSERT_TRUE(hits && !hits->empty());
      const auto reads = (*file)->read_stats().range_reads - before;
      if (!joined) {
        expected = *hits;
        direct_reads = reads;
        continue;
      }
      ASSERT_EQ(expected.size(), hits->size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].doc_id, (*hits)[i].doc_id);
        EXPECT_EQ(expected[i].score, (*hits)[i].score);
      }
      EXPECT_LE(reads, direct_reads);
    }
  }
}

TEST_F(FtsReaderTest, DifferentialQueriesPreserveResultsScoresAndTies) {
  build();
  const std::vector<std::string> queries{"alpha",
                                         "unique",
                                         "absent",
                                         "alpha OR beta",
                                         "alpha OR beta OR gamma OR delta",
                                         "alpha AND beta",
                                         "alpha beta gamma",
                                         "alpha alpha alpha",
                                         "\"alpha beta\"",
                                         "\"alpha alpha\"",
                                         "\"alpha beta alpha\"",
                                         "\"beta alpha\" OR gamma",
                                         "+alpha beta",
                                         "alpha -gamma",
                                         "alpha -\"beta gamma\"",
                                         "(alpha OR beta) AND delta",
                                         "alpha AND (beta OR gamma)",
                                         "+alpha \"beta gamma\""};
  struct Case {
    FtsAstNodePtr ast;
    FtsQueryParams params;
    std::vector<FtsResult> reference;
  };
  std::vector<Case> cases;
  auto legacy = legacy_->get("text");
  for (const auto &query : queries) {
    for (uint32_t topk : {1u, 7u, 500u}) {
      for (int selection = 0; selection < 4; ++selection) {
        FtsQueryParser parser;
        auto ast = parser.parse(query, pipeline_);
        ASSERT_TRUE(ast) << query;
        simplify(ast);
        FtsQueryParams params;
        params.topk = topk;
        if (selection > 0) {
          params.filter = EasyIndexFilter::Create(
              [](uint64_t row) { return row % 3 == 0; });
        }
        params.bitmap_filter = selection == 3;
        if (selection == 2) {
          params.candidate_ids.emplace();
          for (uint64_t row = 0; row < 300; row += 5) {
            params.candidate_ids->push_back(row);
          }
        }
        // More than all 300 rows: the heap never fills, so this reference
        // cannot prune regardless of the term/block bound implementation.
        auto reference_params = params;
        reference_params.topk = 500;
        auto result = legacy->search(*ast, reference_params);
        ASSERT_TRUE(result) << query << " " << result.error();
        // Heap size affects equal-score extraction order. Replay all scored
        // rows in DocID order through the existing score-only TopK contract,
        // instead of truncating the differently-sized reference heap.
        std::sort(
            result->begin(), result->end(),
            [](const auto &a, const auto &b) { return a.doc_id < b.doc_id; });
        std::priority_queue<FtsResult, std::vector<FtsResult>,
                            std::greater<FtsResult>>
            heap;
        for (const auto &scored : *result) {
          if (heap.size() < topk) {
            heap.push(scored);
          } else if (scored.score > heap.top().score) {
            heap.pop();
            heap.push(scored);
          }
        }
        result->resize(heap.size());
        for (auto it = result->rbegin(); it != result->rend(); ++it) {
          *it = heap.top();
          heap.pop();
        }
        cases.push_back({std::move(ast), params, std::move(*result)});
      }
    }
  }
  auto compare = [&](FtsColumnIndexer &reader) {
    for (const auto &test : cases) {
      SCOPED_TRACE(test.ast->text() +
                   " topk=" + std::to_string(test.params.topk));
      auto actual = reader.search(*test.ast, test.params);
      ASSERT_TRUE(actual) << actual.error();
      ASSERT_EQ(test.reference.size(), actual->size());
      for (size_t i = 0; i < actual->size(); ++i) {
        EXPECT_EQ(test.reference[i].doc_id, (*actual)[i].doc_id);
        EXPECT_EQ(test.reference[i].score, (*actual)[i].score);
      }
    }
  };
  ASSERT_TRUE(legacy_->seal_all().ok());
  compare(*legacy);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(custom_path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    compare(reader);  // Reopened: conservative runtime bounds, no full scan.
    ASSERT_TRUE((*field)->verify(workspace_).ok());
    compare(reader);  // Validated finite bounds: same documents and scores.
  }
}

TEST_F(FtsReaderTest,
       FlatDisjunctionPreservesScoresAndTiesAcrossLargeRowRanges) {
  constexpr uint32_t rows = 8449;
  build(rows);
  ASSERT_TRUE(legacy_->seal_all().ok());
  for (const std::vector<float> &boosts :
       {std::vector<float>{1, 1, 1, 1, 1},
        std::vector<float>{1.0e8f, 1, 3, 1, 0},
        std::vector<float>{0, 0, 0, 0, 0}}) {
    OrNode query;
    const char *names[] = {"alpha", "gamma", "alpha", "absent", "beta"};
    for (size_t i = 0; i < boosts.size(); ++i) {
      auto term = std::make_unique<TermNode>(names[i]);
      term->boost = boosts[i];
      query.children.push_back(std::move(term));
    }
    FtsQueryParams all;
    all.topk = rows + 1;  // Independent legacy OR without competitive pruning.
    auto reference = legacy_->get("text")->search(query, all);
    ASSERT_TRUE(reference);
    std::sort(reference->begin(), reference->end(),
              [](const auto &a, const auto &b) { return a.doc_id < b.doc_id; });
    for (uint32_t topk : {1u, 17u, 200u}) {
      std::priority_queue<FtsResult, std::vector<FtsResult>,
                          std::greater<FtsResult>>
          heap;
      for (const auto &row : *reference) {
        if (heap.size() < topk) {
          heap.push(row);
        } else if (row.score > heap.top().score) {
          heap.pop();
          heap.push(row);
        }
      }
      std::vector<FtsResult> expected(heap.size());
      for (auto it = expected.rbegin(); it != expected.rend(); ++it) {
        *it = heap.top();
        heap.pop();
      }
      for (bool mmap : {false, true}) {
        auto file = FtsContainerReader::Open(custom_path_, mmap);
        ASSERT_TRUE(file);
        auto field = FtsFieldReader::Open(*file, 0);
        ASSERT_TRUE(field);
        FtsColumnIndexer reader;
        ASSERT_TRUE(reader.open_reader(*field));
        FtsQueryParams params;
        params.topk = topk;
        auto actual = reader.search(query, params);
        ASSERT_TRUE(actual) << actual.error();
        ASSERT_EQ(expected.size(), actual->size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id);
          EXPECT_EQ(expected[i].score, (*actual)[i].score);
        }
      }
    }
  }
}

TEST_F(FtsReaderTest, BitmapTopKPreservesFilteredScoresAcrossWindows) {
  build(8449, 13);
  OrNode query;
  for (const auto *name : {"alpha", "unique", "beta", "delta", "gamma"}) {
    query.children.push_back(std::make_unique<TermNode>(name));
  }
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(custom_path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    for (uint64_t divisor : {1u, 5u, 13u}) {
      FtsQueryParams params;
      params.topk = 100;
      params.filter = EasyIndexFilter::Create(
          [divisor](uint64_t row) { return row % divisor == 0; });
      auto expected = reader.search(query, params);
      ASSERT_TRUE(expected);
      params.bitmap_filter = true;
      auto actual = reader.search(query, params);
      ASSERT_TRUE(actual);
      ASSERT_EQ(expected->size(), actual->size());
      for (size_t i = 0; i < expected->size(); ++i) {
        ASSERT_EQ((*expected)[i].doc_id, (*actual)[i].doc_id);
        ASSERT_EQ((*expected)[i].score, (*actual)[i].score);
      }
    }
  }
}

TEST_F(FtsReaderTest, CompetitiveBatchSkipsRangesBeforeTheRarePosting) {
  // Even one-byte document lengths must span several native pages so the
  // final rare posting can skip a measurable prefix on either backend.
  const uint32_t min_rows = 4 * ailego::kVectorPageSize;
  // End on a present row in the fixture's 17-row missing-value pattern.
  const uint32_t rows = min_rows - min_rows % 17 + 1;
  build(rows);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(custom_path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto sealed = OpenCustomFtsReader(*field);
    ASSERT_TRUE(sealed);
    auto writing = OpenWritingFtsReader({*sealed, *sealed}, {rows, rows});
    ASSERT_TRUE(writing);
    for (const auto &reader : {*sealed, *writing}) {
      auto common = reader->lookup("alpha");
      auto rare = reader->lookup("unique");
      ASSERT_TRUE(common && *common && rare && *rare);
      const auto threshold = (*common)->max_score(1);
      auto make = [&] {
        return CreateBatchDisjunction({{*common, 1}, {*rare, 1}},
                                      reader->scorer());
      };
      auto full = make();
      ASSERT_TRUE(full);
      std::vector<std::pair<uint32_t, float>> expected, actual;
      auto before = (*file)->start_read_stats().range_reads;
      for (auto doc = (*full)->next_doc(); doc != UINT32_MAX;
           doc = (*full)->next_doc()) {
        if ((*full)->score() > threshold) {
          expected.emplace_back(doc, (*full)->score());
        }
      }
      ASSERT_TRUE((*full)->status().ok());
      const auto full_reads = (*file)->read_stats().range_reads - before;
      ASSERT_EQ(reader == *sealed ? 1u : 2u, expected.size());
      auto pruned = make();
      ASSERT_TRUE(pruned);
      (*pruned)->set_min_competitive_score(threshold);
      before = (*file)->read_stats().range_reads;
      for (auto doc = (*pruned)->next_doc(); doc != UINT32_MAX;
           doc = (*pruned)->next_doc()) {
        actual.emplace_back(doc, (*pruned)->score());
      }
      ASSERT_TRUE((*pruned)->status().ok());
      EXPECT_EQ(expected, actual);
      EXPECT_LT((*file)->read_stats().range_reads - before, full_reads);
    }
  }
}

TEST_F(FtsReaderTest, EssentialTermSeeksInsideEveryPopulatedWindow) {
  build(16000, 997);
  auto file = FtsContainerReader::Open(custom_path_, false);
  ASSERT_TRUE(file);
  auto field = FtsFieldReader::Open(*file, 0);
  ASSERT_TRUE(field);
  auto reader = OpenCustomFtsReader(*field);
  ASSERT_TRUE(reader);
  auto alpha = (*reader)->lookup("alpha");
  auto rare = (*reader)->lookup("unique");
  auto gamma = (*reader)->lookup("gamma");
  ASSERT_TRUE(alpha && *alpha && rare && *rare && gamma && *gamma);
  auto make = [&] {
    return CreateBatchDisjunction({{*alpha, 0.25f}, {*rare, 2.0f}, {*gamma, 1}},
                                  (*reader)->scorer());
  };
  const float threshold = (*alpha)->max_score(0.25f) + (*gamma)->max_score(1);
  auto full = make();
  ASSERT_TRUE(full);
  std::vector<std::pair<uint32_t, float>> expected, actual;
  auto before = (*file)->start_read_stats().range_reads;
  for (auto doc = (*full)->next_doc(); doc != UINT32_MAX;
       doc = (*full)->next_doc()) {
    if ((*full)->score() > threshold) {
      expected.emplace_back(doc, (*full)->score());
    }
  }
  ASSERT_TRUE((*full)->status().ok());
  ASSERT_GT(expected.size(), 10u);
  const auto full_reads = (*file)->read_stats().range_reads - before;
  auto pruned = make();
  ASSERT_TRUE(pruned);
  (*pruned)->set_min_competitive_score(threshold);
  before = (*file)->read_stats().range_reads;
  for (auto doc = (*pruned)->next_doc(); doc != UINT32_MAX;
       doc = (*pruned)->next_doc()) {
    actual.emplace_back(doc, (*pruned)->score());
  }
  EXPECT_TRUE((*pruned)->status().ok());
  EXPECT_EQ(actual, expected);
  // The rare term touches every populated window. With compact lengths it
  // can touch every native page even when most postings are skipped.
  EXPECT_LE((*file)->read_stats().range_reads - before, full_reads);
}

// A fixed-length posting list that exposes seeks and can fail on the read
// following its last batch, including when all remaining scores are pruned.
class BatchTestTerm final : public FtsReadTerm {
 public:
  explicit BatchTestTerm(std::vector<uint32_t> docs) : docs_(std::move(docs)) {}

  uint64_t df() const override {
    return docs_.size();
  }
  float max_score(float boost) const override {
    return 100 * boost;
  }
  Result<FtsReadPosting::Ptr> postings() const override {
    return std::make_unique<Posting>(*this);
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t) const override {
    return tl::make_unexpected(Status::NotSupported("No test positions"));
  }

  mutable size_t seeks{0}, batched_docs{0};
  bool fail_at_end{false};

 private:
  class Posting final : public FtsReadPosting {
   public:
    explicit Posting(const BatchTestTerm &term) : term_(term) {
      ones_.fill(1);
    }
    Result<uint32_t> next() override {
      return next_ == term_.df() ? UINT32_MAX : term_.docs_[next_++];
    }
    Result<uint32_t> advance(uint32_t target) override {
      ++term_.seeks;
      auto it = std::lower_bound(term_.docs_.begin() + next_, term_.docs_.end(),
                                 target);
      next_ = it - term_.docs_.begin();
      return next();
    }
    Result<FtsReadPayload> payload() override {
      return FtsReadPayload{1, 1};
    }
    Result<FtsPostingBatch> next_batch() override {
      if (next_ == term_.df()) {
        if (term_.fail_at_end) {
          return tl::make_unexpected(Status::InternalError("Test tail error"));
        }
        return FtsPostingBatch{};
      }
      const auto count = static_cast<uint32_t>(
          std::min<size_t>(ones_.size(), term_.docs_.size() - next_));
      const auto *docs = term_.docs_.data() + next_;
      next_ += count;
      term_.batched_docs += count;
      return FtsPostingBatch{count, docs, ones_.data(), ones_.data()};
    }
    Result<Bound> bound(uint32_t, float) override {
      return tl::make_unexpected(Status::NotSupported("No test bounds"));
    }

   private:
    const BatchTestTerm &term_;
    size_t next_{0};
    std::array<uint32_t, FtsPostingBatch::kCapacity> ones_;
  };
  std::vector<uint32_t> docs_;
};

TEST_F(FtsReaderTest, CompetitiveDriversIncludeBothRareTermsAndValidateTail) {
  std::vector<uint32_t> docs;
  for (uint32_t i = 0; i < 10000; ++i) {
    docs.push_back(i);
  }
  auto scorer = std::make_shared<BM25Scorer>();
  scorer->update_stats(docs.size(), docs.size());
  auto term = [](std::vector<uint32_t> rows) {
    return std::make_shared<BatchTestTerm>(std::move(rows));
  };
  auto dense = term(std::move(docs));
  auto left = term({303, 4030, 6002});
  auto right = term({505, 4030, 6890, 9000});
  auto zero = term({901});
  auto make = [&] {
    return CreateBatchDisjunction(
        {{zero, 0}, {left, 1}, {dense, 0.01f}, {right, 2}}, scorer);
  };
  const float threshold = dense->max_score(0.01f);
  auto full = make();
  ASSERT_TRUE(full);
  std::vector<std::pair<uint32_t, float>> expected;
  for (auto doc = (*full)->next_doc(); doc != UINT32_MAX;
       doc = (*full)->next_doc()) {
    if ((*full)->score() > threshold) {
      expected.emplace_back(doc, (*full)->score());
    }
  }
  ASSERT_TRUE((*full)->status().ok());
  ASSERT_EQ(6u, expected.size());
  const size_t full_docs = dense->batched_docs;
  for (bool fail : {false, true}) {
    dense->fail_at_end = fail;
    dense->seeks = 0;
    dense->batched_docs = 0;
    auto pruned = make();
    ASSERT_TRUE(pruned);
    (*pruned)->set_min_competitive_score(threshold);
    for (const auto &[doc, score] : expected) {
      ASSERT_EQ(doc, (*pruned)->next_doc());
      EXPECT_EQ(score, (*pruned)->score());
    }
    EXPECT_GT(dense->seeks, 1u);
    EXPECT_EQ(UINT32_MAX, (*pruned)->next_doc());
    EXPECT_LT(dense->batched_docs, full_docs);
    EXPECT_EQ(!fail, (*pruned)->status().ok());
    if (fail) {
      EXPECT_EQ("Test tail error", (*pruned)->status().message());
    }
  }
  dense->fail_at_end = false;
  auto conjunction_child = make();
  ASSERT_TRUE(conjunction_child);
  (*conjunction_child)->set_min_competitive_score(threshold);
  ASSERT_EQ(expected.front().first, (*conjunction_child)->next_doc());
  // An enclosing conjunction can explicitly seek a noncompetitive OR row.
  EXPECT_EQ(450u, (*conjunction_child)->advance(450));
  EXPECT_LE((*conjunction_child)->score(), threshold);
  EXPECT_EQ(expected[1].first, (*conjunction_child)->next_doc());
  EXPECT_EQ(expected[1].second, (*conjunction_child)->score());
}

TEST_F(FtsReaderTest, BatchAdvancePreservesTheLandingPostingAndItsScore) {
  build(10000);
  for (bool mmap : {true, false}) {
    auto file = FtsContainerReader::Open(custom_path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("alpha");
    ASSERT_TRUE(term && *term);
    auto make = [&] {
      return CreateBatchDisjunction({{*term, 1}, {*term, 1}},
                                    (*reader)->scorer());
    };
    auto oracle = make();
    auto jumping = make();
    ASSERT_TRUE(oracle && jumping);
    uint32_t expected = (*oracle)->next_doc();
    for (uint32_t target : {0u, 3u, 127u, 4095u, 8449u, 9000u, UINT32_MAX}) {
      while (expected < target) {
        expected = (*oracle)->next_doc();
      }
      EXPECT_EQ(expected, (*jumping)->advance(target));
      EXPECT_EQ((*oracle)->score(), (*jumping)->score());
      if (expected != UINT32_MAX) {
        EXPECT_LE((*jumping)->score(), (*jumping)->max_score());
      }
    }
    EXPECT_TRUE((*jumping)->status().ok());
  }
}

TEST_F(FtsReaderTest, NegatedPhraseChecksPositionsBeforeExcluding) {
  ASSERT_TRUE(legacy_->insert("text", 0, "alpha beta gamma").ok());
  ASSERT_TRUE(legacy_->insert("text", 1, "alpha beta x gamma").ok());
  ASSERT_TRUE(legacy_->insert("text", 2, "alpha gamma beta").ok());
  ASSERT_TRUE(legacy_->flush().ok());
  FtsQueryParser parser;
  auto ast = parser.parse("alpha -\"beta gamma\"", pipeline_);
  ASSERT_TRUE(ast);
  simplify(ast);
  FtsQueryParams params;
  params.topk = 10;
  for (bool sealed : {false, true}) {
    if (sealed) {
      ASSERT_TRUE(legacy_->seal_all().ok());
    }
    auto result = legacy_->get("text")->search(*ast, params);
    ASSERT_TRUE(result);
    ASSERT_EQ(2u, result->size());
    EXPECT_EQ(2u, (*result)[0].doc_id);
    EXPECT_EQ(1u, (*result)[1].doc_id);
  }
}

TEST_F(FtsReaderTest, LegacyBoostedBoundsAreFiniteSoundAndBitExact) {
  // Build a multi-block legacy BitPacked index (512 docs across 4 blocks)
  // with varying lengths and term frequencies, including repeated query words.
  constexpr uint32_t kDocs = 512;
  for (uint32_t doc = 0; doc < kDocs; ++doc) {
    std::string text = "common";
    if (doc % 3 == 0) {
      text += " alpha";
    }
    if (doc % 5 == 0) {
      text += " beta beta";
    }
    if (doc % 17 == 0) {
      text += " gamma";
    }
    if (doc == 450) {
      text += " alpha alpha alpha beta beta beta gamma gamma";
    }
    const uint32_t pad = (doc % 19) + 1;
    for (uint32_t p = 0; p < pad; ++p) {
      text += " pad";
    }
    ASSERT_TRUE(legacy_->insert("text", doc, text).ok());
  }
  ASSERT_TRUE(legacy_->seal_all().ok());

  auto column = legacy_->get("text");
  auto *ctx = column->ctx();
  auto scorer = std::make_shared<BM25Scorer>();
  ASSERT_EQ(
      0, scorer->load_segment_stats("text", ctx, ctx->get_cf(kFtsStatCfName)));
  auto reader = LegacyFtsReader::Create(
      {ctx, nullptr, column->postings_cf(), column->positions_cf()}, scorer);
  ASSERT_TRUE(reader);

  for (std::string_view token : {"common", "alpha", "beta", "gamma"}) {
    auto term = (*reader)->lookup(token);
    ASSERT_TRUE(term && *term);
    for (float boost : {0.0f, 0.3f, 1.0f, 1.7f, 2.0f, 3.0f, 13.7f}) {
      const float term_max = (*term)->max_score(boost);
      ASSERT_TRUE(std::isfinite(term_max)) << token << " boost=" << boost;
      if (boost == 0.0f) {
        EXPECT_EQ(0.0f, term_max);
      } else {
        EXPECT_GT(term_max, 0.0f);
      }

      auto packed_iter =
          (*reader)->try_create_packed_iterator(*term, scorer, boost);
      ASSERT_NE(nullptr, packed_iter);
      EXPECT_EQ(term_max, packed_iter->max_score());

      auto posting = (*term)->postings();
      ASSERT_TRUE(posting);
      TermDocIterator ref_iter(*term, std::move(*posting), scorer, boost);
      EXPECT_EQ(term_max, ref_iter.max_score());

      while (true) {
        const uint32_t d1 = packed_iter->next_doc();
        const uint32_t d2 = ref_iter.next_doc();
        ASSERT_EQ(d1, d2);
        if (d1 == DocIterator::NO_MORE_DOCS) {
          break;
        }
        const float s1 = packed_iter->score();
        const float s2 = ref_iter.score();
        uint32_t bits1 = 0, bits2 = 0;
        std::memcpy(&bits1, &s1, sizeof(bits1));
        std::memcpy(&bits2, &s2, sizeof(bits2));
        EXPECT_EQ(bits1, bits2) << token << " doc=" << d1 << " boost=" << boost;
        EXPECT_LE(s1, term_max) << token << " doc=" << d1 << " boost=" << boost;
        const auto b1 = packed_iter->block_max_info_for(d1);
        const auto b2 = ref_iter.block_max_info_for(d1);
        EXPECT_EQ(b1.block_last_doc, b2.block_last_doc);
        EXPECT_EQ(b1.block_max_score, b2.block_max_score);
        EXPECT_LE(s1, b1.block_max_score)
            << token << " doc=" << d1 << " boost=" << boost;
      }
    }

    // Invalid boosts always degrade safely to +inf; FLT_MAX degrades to +inf
    // whenever boost * idf overflows FP32.
    for (float bad : {-1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
      EXPECT_TRUE(std::isinf((*term)->max_score(bad)));
      auto packed_iter =
          (*reader)->try_create_packed_iterator(*term, scorer, bad);
      ASSERT_NE(nullptr, packed_iter);
      EXPECT_TRUE(std::isinf(packed_iter->max_score()));
    }
    const float huge = std::numeric_limits<float>::max();
    if (!std::isfinite(huge * scorer->idf((*term)->df()))) {
      EXPECT_TRUE(std::isinf((*term)->max_score(huge)));
      auto packed_iter =
          (*reader)->try_create_packed_iterator(*term, scorer, huge);
      ASSERT_NE(nullptr, packed_iter);
      EXPECT_TRUE(std::isinf(packed_iter->max_score()));
    }

    // Non-default rounding mode degrades safely to +inf.
    const int saved = std::fegetround();
    struct Restore {
      int mode;
      ~Restore() {
        std::fesetround(mode);
      }
    } guard{saved};
    ASSERT_EQ(0, std::fesetround(FE_UPWARD));
    EXPECT_TRUE(std::isinf((*term)->max_score(1.0f)));
    EXPECT_TRUE(std::isinf((*term)->max_score(2.0f)));
    auto packed_up = (*reader)->try_create_packed_iterator(*term, scorer, 2.0f);
    ASSERT_NE(nullptr, packed_up);
    EXPECT_TRUE(std::isinf(packed_up->max_score()));
    EXPECT_TRUE(std::isinf(packed_up->block_max_info_for(0).block_max_score));
  }

  // Repeated-term OR/AND queries (boost > 1 after rewrite): replay the full
  // unpruned hits in ascending doc_id order through an identical FtsTopK(topk)
  // heap and compare both DocID and FP32 score bits at every rank.
  FtsQueryParser parser;
  for (std::string_view q :
       {"alpha beta alpha gamma beta", "common alpha common beta",
        "+alpha beta beta gamma"}) {
    auto ast = parser.parse(std::string(q), pipeline_);
    ASSERT_TRUE(ast);
    simplify(ast);

    FtsQueryParams full_params;
    full_params.topk = kDocs;
    auto full = column->search(*ast, full_params);
    ASSERT_TRUE(full);
    ASSERT_GT(full->size(), 20u);
    auto full_by_doc = *full;
    std::sort(full_by_doc.begin(), full_by_doc.end(),
              [](const FtsResult &a, const FtsResult &b) {
                return a.doc_id < b.doc_id;
              });

    for (uint32_t topk : {1u, 10u, 20u}) {
      FtsTopK expected_heap(topk);
      for (const auto &r : full_by_doc) {
        expected_heap.add(r.doc_id, r.score);
      }
      const auto expected = expected_heap.drain();

      FtsQueryParams params;
      params.topk = topk;
      auto res = column->search(*ast, params);
      ASSERT_TRUE(res);
      ASSERT_EQ(expected.size(), res->size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].doc_id, (*res)[i].doc_id)
            << q << " topk=" << topk << " rank=" << i;
        uint32_t b_expected = 0, b_res = 0;
        std::memcpy(&b_expected, &expected[i].score, sizeof(b_expected));
        std::memcpy(&b_res, &(*res)[i].score, sizeof(b_res));
        EXPECT_EQ(b_expected, b_res) << q << " topk=" << topk << " rank=" << i;
      }
    }
  }
}

TEST_F(FtsReaderTest, LegacyNonDefaultBm25ParamsDisablePersistedBounds) {
  ASSERT_TRUE(legacy_->insert("text", 0, "a b a b a b a b").ok());
  ASSERT_TRUE(legacy_->insert("text", 1, "a b a b a b a b a b").ok());
  ASSERT_TRUE(legacy_->seal_all().ok());

  auto column = legacy_->get("text");
  auto *ctx = column->ctx();
  FtsColumnIndexer custom;
  ASSERT_TRUE(custom.open_reader(
      "text", ctx, column->postings_cf(), column->positions_cf(), nullptr,
      nullptr, nullptr, ctx->get_cf(kFtsStatCfName), BM25Params{2.0f, 0.75f}));

  auto custom_scorer = std::make_shared<BM25Scorer>(BM25Params{2.0f, 0.75f});
  ASSERT_EQ(0, custom_scorer->load_segment_stats("text", ctx,
                                                 ctx->get_cf(kFtsStatCfName)));
  auto custom_reader = LegacyFtsReader::Create(
      {ctx, nullptr, column->postings_cf(), column->positions_cf()},
      custom_scorer);
  ASSERT_TRUE(custom_reader);
  auto term = (*custom_reader)->lookup("a");
  ASSERT_TRUE(term && *term);
  EXPECT_TRUE(std::isinf((*term)->max_score(1.0f)));
  EXPECT_TRUE(std::isinf((*term)->max_score(2.0f)));
  auto packed =
      (*custom_reader)->try_create_packed_iterator(*term, custom_scorer, 2.0f);
  ASSERT_NE(nullptr, packed);
  EXPECT_TRUE(std::isinf(packed->max_score()));
  EXPECT_TRUE(std::isinf(packed->block_max_info_for(0).block_max_score));

  FtsQueryParser parser;
  for (const char *query : {"a b", "a a b b"}) {
    auto ast = parser.parse(query, pipeline_);
    ASSERT_TRUE(ast);
    simplify(ast);

    FtsQueryParams params;
    params.topk = 2;
    auto all = custom.search(*ast, params);
    ASSERT_TRUE(all);
    ASSERT_EQ(2u, all->size());
    ASSERT_EQ(1u, (*all)[0].doc_id);
    ASSERT_GT((*all)[0].score, (*all)[1].score);

    params.topk = 1;
    auto first = custom.search(*ast, params);
    ASSERT_TRUE(first);
    ASSERT_EQ(1u, first->size());
    EXPECT_EQ((*all)[0].doc_id, (*first)[0].doc_id) << query;
    uint32_t b_all = 0, b_first = 0;
    std::memcpy(&b_all, &(*all)[0].score, sizeof(b_all));
    std::memcpy(&b_first, &(*first)[0].score, sizeof(b_first));
    EXPECT_EQ(b_all, b_first) << query;
  }
}

}  // namespace
}  // namespace zvec::fts
