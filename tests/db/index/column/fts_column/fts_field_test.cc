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

#include "db/index/column/fts_column/fts_field.h"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>
#if !defined(_WIN32)
#include <pthread.h>
#endif
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_merge.h"
#include "db/index/column/fts_column/fts_run.h"
#include "db/index/column/fts_column/fts_source.h"
#include "db/index/column/fts_column/fts_temp_directory.h"
#include "db/index/column/fts_column/fts_writing_reader.h"
#include "db/index/column/fts_column/iterator/fts_batch_disjunction_iterator.h"
#include "fts_workspace_test.h"

namespace zvec::fts {
namespace {

struct TermInput {
  std::string text;
  uint32_t df;
  uint32_t tf;
};

class FtsFieldTest : public FtsWorkspaceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(FtsWorkspaceTest::SetUp());
    ASSERT_EQ(0,
              ailego::MemoryLimitPool::get_instance().init(16 * 1024 * 1024));
    path_ = "fts_field_test_" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) +
            ".zfts";
  }
  void TearDown() override {
    std::remove(path_.c_str());
  }
  void build(const std::vector<TermInput> &terms, uint32_t fields = 1,
             uint32_t rows = 260) {
    lengths_.assign(rows, 0);
    uint64_t tokens = 0;
    uint64_t present = 1;  // The final row exists but has no tokens.
    for (const auto &term : terms) {
      for (uint32_t i = 0; i < term.df; ++i) {
        lengths_[i * 2] += term.tf;
        tokens += term.tf;
      }
    }
    for (auto length : lengths_) {
      present += length != 0 ? 1 : 0;
    }
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    format::Metadata metadata;
    metadata.base_id[0] = 1;
    metadata.base_generation = 9;
    metadata.row_count = lengths_.size();
    for (uint32_t field = 0; field < fields; ++field) {
      format::FieldMetadata info;
      info.id[0] = static_cast<uint8_t>(field + 2);
      info.incarnation[0] = static_cast<uint8_t>(field + 100);
      info.name = "text_" + std::to_string(field);
      info.present_count = present;
      info.scoring_document_count = lengths_.size();  // Reducer-compatible N.
      info.total_tokens = tokens;
      auto writer =
          FtsFieldWriter::Create(lengths_.size(), info, {}, workspace_);
      ASSERT_TRUE(writer);
      for (uint32_t row = 0; row < lengths_.size(); ++row) {
        if (lengths_[row] != 0 || row + 1 == lengths_.size()) {
          ASSERT_TRUE((*writer)->add_document(row, true, lengths_[row]).ok());
        }
      }
      ASSERT_TRUE((*writer)->finish_documents().ok());
      for (const auto &term : terms) {
        ASSERT_TRUE((*writer)->begin_term(term.text).ok());
        for (uint32_t i = 0; i < term.df; ++i) {
          uint32_t emitted = 0;
          ASSERT_TRUE(
              (*writer)
                  ->add_posting(i * 2, term.tf,
                                [&]() -> Result<std::optional<uint32_t>> {
                                  if (emitted == term.tf) {
                                    return std::optional<uint32_t>{};
                                  }
                                  return std::optional<uint32_t>{emitted++ / 2};
                                })
                  .ok());
        }
        ASSERT_TRUE((*writer)->end_term().ok());
      }
      auto completed = (*writer)->finish(container->get(), field);
      ASSERT_TRUE(completed);
      metadata.fields.push_back(*completed);
    }
    ASSERT_TRUE((*container)->finish(metadata).ok());
  }

  void rewrite(const std::string &section_name,
               const std::function<void(std::string *)> &mutate) {
    format::Metadata metadata;
    std::vector<std::pair<std::string, std::string>> sections;
    {
      auto source = FtsContainerReader::Open(path_, false);
      ASSERT_TRUE(source);
      metadata = (*source)->metadata();
      for (const auto &section : metadata.sections) {
        ASSERT_LT(section.length, 65536u);
        auto range = (*source)->read(section.name, 0, section.length);
        ASSERT_TRUE(range);
        sections.emplace_back(section.name, range->view());
        if (section.name == section_name) {
          mutate(&sections.back().second);
        }
      }
    }
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    for (const auto &section : sections) {
      ASSERT_TRUE((*container)->begin_section(section.first).ok());
      ASSERT_TRUE((*container)->append(section.second).ok());
      ASSERT_TRUE((*container)->end_section().ok());
    }
    metadata.sections.clear();
    ASSERT_TRUE((*container)->finish(metadata).ok());
  }

  std::string path_;
  std::vector<uint32_t> lengths_;
};

TEST_F(FtsFieldTest, VerifiesReadOnlyIndexWithCallerOwnedScratch) {
  build({{"term", 40, 2}}, 1, 2048);
  auto source = FtsTempDirectory::Create(".");
  ASSERT_TRUE(source);
  const auto directory = std::filesystem::u8path((*source)->path());
  const auto index = directory / "field.zfts";
  std::filesystem::rename(std::filesystem::u8path(path_), index);
  // Make scratch creation under the index impossible on every platform.
  std::ofstream(directory / ".fts-tmp").put('x');
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(index.u8string(), mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto scratch = FtsSpoolWorkspace::Create(".", 8 * 2048 - 1, 1);
    ASSERT_TRUE(scratch);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED,
              (*field)->verify(*scratch).code());
    EXPECT_TRUE(std::filesystem::is_empty(
        std::filesystem::u8path((*scratch)->directory())));
    scratch = FtsSpoolWorkspace::Create(".", 8 * 2048, 1, 0);
    ASSERT_TRUE(scratch);
    ASSERT_TRUE((*field)->verify(*scratch).ok());
    EXPECT_GT((*scratch)->stats().written_bytes, 0u);
    EXPECT_TRUE(std::filesystem::is_empty(
        std::filesystem::u8path((*scratch)->directory())));
  }
}

TEST_F(FtsFieldTest, ASpilledPostingListKeepsShorterListsInMemory) {
  constexpr uint32_t rows = 8192, shared_rows = 512;
  auto workspace = FtsSpoolWorkspace::Create(".", 4u << 20, 32, 256u << 10);
  ASSERT_TRUE(workspace);
  format::FieldMetadata info;
  info.present_count = info.scoring_document_count = rows;
  info.total_tokens = rows + 4 * shared_rows;
  auto writer = FtsFieldWriter::Create(rows, info, {}, *workspace);
  ASSERT_TRUE(writer);
  for (uint32_t row = 0; row < rows; ++row) {
    ASSERT_TRUE(
        (*writer)->add_document(row, true, row < shared_rows ? 5 : 1).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  auto write_term = [&](std::string_view term, uint32_t count) {
    ASSERT_TRUE((*writer)->begin_term(term).ok());
    const uint32_t position = 0;
    for (uint32_t row = 0; row < count; ++row) {
      ASSERT_TRUE((*writer)->add_posting(row, &position, 1).ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  };
  ASSERT_NO_FATAL_FAILURE(write_term("a", rows));
  const auto reads = (*workspace)->stats().read_bytes;
  ASSERT_GT(reads, 0u);
  for (const auto *term : {"b", "c", "d", "e"}) {
    ASSERT_NO_FATAL_FAILURE(write_term(term, shared_rows));
  }
  EXPECT_EQ((*workspace)->stats().read_bytes, reads);
}

TEST_F(FtsFieldTest, DictionaryReusesFencesAndResolvesEqualPrefixes) {
  std::vector<TermInput> terms;
  for (int i = 0; i < 1024; ++i) {
    // Eight equal leading bytes across multiple adjacent dictionary blocks.
    terms.push_back({"abcdefgh" + std::to_string(10000 + i), 1, 1});
  }
  for (int i = 0; i < 1024; ++i) {
    terms.push_back({std::to_string(20000 + i), 1, 1});
  }
  terms.push_back({std::string("a\0", 2), 1, 1});
  terms.push_back({"中文", 1, 1});
  std::sort(terms.begin(), terms.end(),
            [](const auto &a, const auto &b) { return a.text < b.text; });
  build(terms);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto before = (*file)->start_read_stats().range_reads;
    ASSERT_TRUE((*field)->lookup("20257"));
    const auto first_reads = (*file)->read_stats().range_reads - before;
    // Persisted fence prefixes resolve binary search on the very first lookup
    // without reading intermediate leaf blocks.
    EXPECT_LE(first_reads, 3u);
    auto first = (*file)->read_stats().range_reads;
    ASSERT_TRUE((*field)->lookup("20257"));
    EXPECT_EQ((*file)->read_stats().range_reads - first, first_reads);
    for (size_t i = 0; i < terms.size(); ++i) {
      auto found = (*field)->lookup(terms[i].text);
      ASSERT_TRUE(found);
      EXPECT_EQ(i, found->ordinal());
    }
    EXPECT_FALSE((*field)->lookup("abcdefgh10999a"));
    field->reset();

    // Persisted fence prefixes need no per-field heap metadata reservation.
    const auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto before_field = pool.metadata_used();
    field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    EXPECT_EQ(pool.metadata_used(), before_field);
    field->reset();
    EXPECT_EQ(pool.metadata_used(), before_field);
  }
}

TEST_F(FtsFieldTest, WritingRunsJoinDocIdsPositionsAndStatistics) {
  build({{"hot", 129, 3}, {"rare", 1, 1}});
  const uint32_t rows = lengths_.size();
  auto retirement = FtsRetirementQueue::Create();
  auto budget = std::make_shared<FtsReadBudget>(4 * 1024 * 1024);
  for (bool mmap : {false, true}) {
    AILEGO_DEFER([&] { retirement->retry(); });
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto input = OpenCustomFtsFieldSource(*field);
    ASSERT_TRUE(input);
    auto exhausted = FtsRun::Write(".", mmap, 12, 3, 0, {{*input}}, retirement,
                                   budget, {}, 1);
    ASSERT_FALSE(exhausted);
    EXPECT_EQ(exhausted.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(retirement->pending(), 0u);
    auto first =
        FtsRun::Write(".", mmap, 12, 3, 0, {{*input}}, retirement, budget);
    ASSERT_TRUE(first) << first.error().message();
    auto second =
        FtsRun::Write(".", mmap, 12, 3, rows, {{*input}}, retirement, budget);
    ASSERT_TRUE(second) << second.error().message();
    auto a = (*first)->reader(0);
    auto b = (*second)->reader(0);
    ASSERT_TRUE(a && b);
    const auto range = (*first)->prefix_range(0);
    EXPECT_EQ(range.first, 'h');
    EXPECT_EQ(range.second, 'r');
    auto aggregate = OpenWritingFtsReader({*a, *b}, {rows, rows}, {},
                                          {range, (*second)->prefix_range(0)});
    ASSERT_TRUE(aggregate);
    EXPECT_TRUE((*aggregate)->supports_batches());
    auto hot = (*aggregate)->lookup("hot");
    ASSERT_TRUE(hot && *hot);
    EXPECT_EQ((*hot)->df(), 258u);
    const auto scorer = (*aggregate)->scorer();
    for (float boost : {0.5f, 1.0f, 2.0f}) {
      const auto upper = (*hot)->max_score(boost);
      EXPECT_TRUE(std::isfinite(upper));
      EXPECT_GE(upper,
                scorer->score_with_idf(scorer->idf((*hot)->df()), 3, 3, boost));
    }
    auto absent = (*aggregate)->lookup("absent");
    ASSERT_TRUE(absent && !*absent);

    auto cursor = (*hot)->postings();
    ASSERT_TRUE(cursor);
    EXPECT_EQ(*(*cursor)->advance(rows - 2), rows);
    EXPECT_EQ(*(*cursor)->advance(rows), rows);
    auto batch = (*cursor)->next_batch();
    ASSERT_TRUE(batch && batch->count > 0);
    EXPECT_EQ(batch->docs[0], rows + 2);
    EXPECT_EQ(batch->lengths[0], 3u);
    EXPECT_EQ(batch->tfs[0], 3u);
    auto payload = (*cursor)->payload();
    ASSERT_TRUE(payload);
    EXPECT_EQ(payload->length, 3u);
    EXPECT_EQ(payload->tf, 3u);
    EXPECT_EQ(*(*cursor)->advance(UINT32_MAX), UINT32_MAX);
    EXPECT_EQ(*(*cursor)->next(), UINT32_MAX);
    auto bound = (*cursor)->bound(rows, 1);
    ASSERT_TRUE(bound);
    EXPECT_EQ((*hot)->max_score(1), bound->score);
    EXPECT_EQ(2 * rows - 1, bound->last_doc);
    auto positions = (*hot)->positions(rows);
    ASSERT_TRUE(positions);
    EXPECT_EQ((*positions)->next().value(), std::optional<uint32_t>(0));
    EXPECT_EQ((*positions)->next().value(), std::optional<uint32_t>(0));
    EXPECT_EQ((*positions)->next().value(), std::optional<uint32_t>(1));
    EXPECT_FALSE((*positions)->next().value());

    auto left = (*first)->source(0);
    auto right = (*second)->source(0);
    ASSERT_TRUE(left && right);
    EXPECT_FALSE(FtsRun::Write(".", mmap, 12, 3, 0, {{*right, *left}},
                               retirement, budget));
    auto merged = FtsRun::Write(".", mmap, 12, 3, 0, {{*left, *right}},
                                retirement, budget);
    ASSERT_TRUE(merged) << merged.error().message();
    auto reopened = FtsRun::Open(".", mmap, 12, 3, (*merged)->descriptor(),
                                 retirement, budget);
    ASSERT_TRUE(reopened);
    auto wrong = (*merged)->descriptor();
    wrong.metadata_digest[0] ^= 1;
    EXPECT_FALSE(FtsRun::Open(".", mmap, 12, 3, wrong, retirement, budget));
    wrong = (*merged)->descriptor();
    ++wrong.file_size;
    EXPECT_FALSE(FtsRun::Open(".", mmap, 12, 3, wrong, retirement, budget));
    auto compact = (*reopened)->reader(0);
    ASSERT_TRUE(compact);
    auto term = (*compact)->lookup("hot");
    ASSERT_TRUE(term && *term);
    EXPECT_EQ((*term)->df(), (*hot)->df());
    auto parent_scorer = (*aggregate)->scorer();
    EXPECT_EQ(parent_scorer->stats().total_docs, rows * 2);
    EXPECT_EQ(parent_scorer->stats().total_tokens, (129 * 3 + 1) * 2);
    EXPECT_EQ((*compact)->scorer()->score((*term)->df(), 3, 4),
              parent_scorer->score((*hot)->df(), 3, 4));
    auto merged_source = (*merged)->source(0);
    ASSERT_TRUE(merged_source);
    EXPECT_FALSE((*merged_source)->document(rows - 2)->present);
    EXPECT_TRUE((*merged_source)->document(rows - 1)->present);
    EXPECT_EQ((*merged_source)->document(rows - 1)->length, 0u);
  }
}

TEST_F(FtsFieldTest, MaxLengthTermRoundTripsAndRejectsOversizedTerms) {
  std::string max_term(kMaxTokenBytes, 'q');
  max_term.back() = 'z';
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::FieldMetadata info;
  info.id[0] = 1;
  info.incarnation[0] = 2;
  info.name = "text";
  info.present_count = info.scoring_document_count = info.total_tokens = 1;
  auto writer = FtsFieldWriter::Create(1, info, {}, workspace_);
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->add_document(0, true, 1).ok());
  ASSERT_TRUE((*writer)->finish_documents().ok());
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT,
            (*writer)->begin_term(std::string(kMaxTokenBytes + 1, 'q')).code());
  ASSERT_TRUE((*writer)->begin_term(max_term).ok());
  const uint32_t pos = 3;
  ASSERT_TRUE((*writer)->add_posting(0, &pos, 1).ok());
  ASSERT_TRUE((*writer)->end_term().ok());
  auto field = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(field);
  format::Metadata metadata;
  metadata.base_id[0] = 3;
  metadata.base_generation = 1;
  metadata.row_count = 1;
  metadata.fields.push_back(*field);
  ASSERT_TRUE((*container)->finish(metadata).ok());
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    auto source = OpenCustomFtsFieldSource(*reader);
    ASSERT_TRUE(source.has_value()) << source.error().message();
    const auto merged_path = path_ + (mmap ? ".merge-mmap" : ".merge-buffer");
    {
      auto merged_dumper = core::IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, merged_dumper->create(merged_path));
      auto merged_container =
          FtsContainerWriter::Create(merged_dumper, 4096, workspace_);
      ASSERT_TRUE(merged_container.has_value());
      roaring::Roaring deleted;
      deleted.add(0);
      auto merged =
          MergeFtsField({*source, *source}, deleted, FtsMergePolicy::kCompact,
                        info, merged_container->get(), 0);
      ASSERT_TRUE(merged.has_value()) << merged.error().message();
      auto merged_metadata = metadata;
      merged_metadata.fields = {*merged};
      ASSERT_TRUE((*merged_container)->finish(merged_metadata).ok());
      auto merged_file = FtsContainerReader::Open(merged_path, mmap);
      ASSERT_TRUE(merged_file.has_value());
      auto merged_reader = FtsFieldReader::Open(*merged_file, 0);
      ASSERT_TRUE(merged_reader.has_value());
      ASSERT_TRUE((*merged_reader)->verify(workspace_).ok());
      auto merged_term = (*merged_reader)->term_at(0);
      ASSERT_TRUE(merged_term.has_value());
      EXPECT_EQ(max_term, merged_term->term());
      EXPECT_EQ(1, (*merged_reader)->metadata().scoring_document_count);
    }
    EXPECT_EQ(0, std::remove(merged_path.c_str()));
    auto entry = (*reader)->term_at(0);
    ASSERT_TRUE(entry);
    EXPECT_EQ(max_term, entry->term());
  }
}

TEST_F(FtsFieldTest,
       ReopenedReaderBoundsMatchPersistedAndFallbackOnCustomBm25) {
  build({{"common", 128, 1}, {"rare", 1, 2}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    for (float k1 : {0.0f, 1.2f, 32.0f, 1.0e12f}) {
      for (float b : {0.0f, 0.75f, 1.0f}) {
        auto reader = FtsFieldReader::Open(*file, 0, {k1, b});
        ASSERT_TRUE(reader);
        const bool default_params = (k1 == 1.2f && b == 0.75f);
        for (const char *name : {"common", "rare"}) {
          auto term = (*reader)->lookup(name);
          ASSERT_TRUE(term);
          const float bound = (*reader)->max_score(*term);
          ASSERT_TRUE(std::isfinite(bound));
          EXPECT_TRUE(std::isfinite((*reader)->max_score(*term, 3)));
          if (default_params) {
            EXPECT_FLOAT_EQ(term->metadata().max_score, bound);
          } else {
            uint32_t random = 0x12345678;
            for (size_t i = 0; i < 2048; ++i) {
              random = random * 1664525u + 1013904223u;
              for (uint32_t tf :
                   {1u, 2u, 3u, std::max(1u, random), UINT32_MAX}) {
                for (uint32_t length : {tf, UINT32_MAX}) {
                  EXPECT_GE(bound, (*reader)->score(
                                       term->metadata().document_frequency, tf,
                                       length));
                }
              }
            }
          }
          auto posting = (*reader)->postings(*term);
          ASSERT_TRUE(posting);
          auto block = (*posting)->bound(0);
          ASSERT_TRUE(block);
          EXPECT_GE(bound, block->score);
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, RuntimeBoundsRejectUnsupportedArithmetic) {
  build({{"a", 1, 1}});
  auto file = FtsContainerReader::Open(path_, true);
  ASSERT_TRUE(file);
  auto reader = FtsFieldReader::Open(*file, 0);
  ASSERT_TRUE(reader);
  auto term = (*reader)->lookup("a");
  ASSERT_TRUE(term);
  const int rounding = std::fegetround();
  ASSERT_EQ(0, std::fesetround(FE_DOWNWARD));
  const float bound = (*reader)->max_score(*term);
  EXPECT_EQ(0, std::fesetround(rounding));
  EXPECT_TRUE(std::isinf(bound));

  auto overflow = FtsFieldReader::Open(
      *file, 0, {std::numeric_limits<float>::max(), 0.75f});
  ASSERT_TRUE(overflow);
  auto other = (*overflow)->lookup("a");
  ASSERT_TRUE(other);
  EXPECT_TRUE(std::isinf((*overflow)->max_score(*other)));
}

TEST_F(FtsFieldTest, PostingThresholdsMultifieldAndScoreBounds) {
  const std::vector<TermInput> input{{"a", 1, 1},   {"b", 1, 129},
                                     {"c", 2, 1},   {"d", 127, 1},
                                     {"e", 128, 2}, {"f", 129, 1}};
  build(input, 2);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto a = (*reader)->lookup("a");
    ASSERT_TRUE(a);
    EXPECT_TRUE(std::isfinite((*reader)->max_score(*a)));
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    EXPECT_EQ((*reader)->metadata().scoring_document_count, 260u);
    EXPECT_EQ((*reader)->metadata().present_count, 130u);
    BM25Scorer oracle;
    oracle.update_stats(260, (*reader)->metadata().total_tokens);
    for (const auto &term : input) {
      auto found = (*reader)->lookup(term.text);
      ASSERT_TRUE(found);
      EXPECT_EQ(found->metadata().document_frequency, term.df);
      EXPECT_EQ(found->metadata().total_frequency,
                static_cast<uint64_t>(term.df) * term.tf);
      auto cursor = (*reader)->postings(*found);
      ASSERT_TRUE(cursor);
      float maximum = 0;
      for (uint32_t i = 0; i < term.df; ++i) {
        auto posting = (*cursor)->next();
        ASSERT_TRUE(posting);
        ASSERT_TRUE(posting->has_value());
        EXPECT_EQ((**posting).doc, i * 2);
        EXPECT_EQ((**posting).tf, term.tf);
        auto length = (*cursor)->doc_length();
        ASSERT_TRUE(length);
        EXPECT_EQ(*length, lengths_[i * 2]);
        const float expected = oracle.score(term.df, term.tf, lengths_[i * 2]);
        EXPECT_FLOAT_EQ((*reader)->score(term.df, term.tf, *length), expected);
        EXPECT_GE((*cursor)->block_max_score(), expected);
        EXPECT_GE((*cursor)->block_max_score(3),
                  (*reader)->score(term.df, term.tf, *length, 3));
        maximum = std::max(maximum, expected);
      }
      EXPECT_FLOAT_EQ((*reader)->max_score(*found), maximum);
      EXPECT_TRUE(std::isfinite((*reader)->max_score(*found, 3)));
      auto end = (*cursor)->advance(UINT32_MAX);
      ASSERT_TRUE(end);
      EXPECT_FALSE(end->has_value());
    }
    auto other = FtsFieldReader::Open(*file, 1);
    ASSERT_TRUE(other);
    ASSERT_TRUE((*other)->verify(workspace_).ok());
    EXPECT_EQ((*other)->postings(*a).error().code(),
              StatusCode::INVALID_ARGUMENT);
    auto different = FtsFieldReader::Open(*file, 0, BM25Params{2.0f, 0.5f});
    ASSERT_TRUE(different);
    ASSERT_TRUE((*different)->verify(workspace_).ok());
    auto different_term = (*different)->lookup("a");
    ASSERT_TRUE(different_term);
    EXPECT_GE((*different)->max_score(*different_term),
              (*different)->score(1, 1, lengths_[0]));
  }
}

TEST_F(FtsFieldTest, CustomTermQueryPreservesScoresAndPinsGeneration) {
  build({{"a", 129, 2}, {"b", 1, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    ASSERT_TRUE((*field)->verify(workspace_).ok());
    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    field->reset();
    file->reset();
    FtsQueryParams params;
    params.topk = 200;
    auto results = query.search(TermNode("a"), params);
    ASSERT_TRUE(results);
    ASSERT_EQ(results->size(), 129u);
    BM25Scorer oracle;
    oracle.update_stats(260, 259);
    std::set<uint64_t> ids;
    for (const auto &result : *results) {
      EXPECT_EQ(result.doc_id % 2, 0u);
      EXPECT_LE(result.doc_id, 256u);
      EXPECT_FLOAT_EQ(result.score,
                      oracle.score(129, 2, result.doc_id == 0 ? 3 : 2));
      ids.insert(result.doc_id);
    }
    EXPECT_EQ(ids.size(), 129u);
    auto absent = query.search(TermNode("absent"), params);
    ASSERT_TRUE(absent);
    EXPECT_TRUE(absent->empty());
  }
}

TEST_F(FtsFieldTest, SealedTermBatchMatchesScalarScoresAndTiesAtHighTf) {
  build({{"high", 259, 513}, {"prefix", 127, 19}}, 1, 520);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0, BM25Params{1.27f, 0.79f});
    ASSERT_TRUE(field);
    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    TermNode term("high");
    term.boost = 1.37f;
    FtsQueryParams params;
    params.topk = 100;
    auto batch = query.search(term, params);
    ASSERT_TRUE(batch);
    ASSERT_EQ(params.topk, batch->size());
    // An all-pass filter selects the scalar path while preserving every hit.
    params.filter = EasyIndexFilter::Create([](uint64_t) { return false; });
    auto scalar = query.search(term, params);
    ASSERT_TRUE(scalar);
    ASSERT_EQ(batch->size(), scalar->size());
    for (size_t i = 0; i < batch->size(); ++i) {
      EXPECT_EQ((*scalar)[i].doc_id, (*batch)[i].doc_id);
      EXPECT_EQ(0, std::memcmp(&(*scalar)[i].score, &(*batch)[i].score,
                               sizeof(float)));
    }
  }
}

TEST_F(FtsFieldTest, PostingBatchesPreserveRowsPayloadsAndCursorOwnership) {
  build({{"a", 513, 2}, {"b", 129, 3}, {"c", 1, 1}, {"d", 31, 1}}, 1, 1028);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term && *term);
    auto first = (*term)->postings();
    auto second = (*term)->postings();
    ASSERT_TRUE(first && second);
    EXPECT_EQ(0u, (*first)->next().value());
    auto batch = (*first)->next_batch();
    ASSERT_TRUE(batch) << batch.error();
    ASSERT_GT(batch->count, 0u);
    ASSERT_LE(batch->count, FtsPostingBatch::kCapacity);
    EXPECT_EQ(2u, batch->docs[0]);
    ASSERT_TRUE((*second)->advance(1000));
    ASSERT_TRUE((*second)->next_batch());
    // The second cursor must not invalidate the first cursor's borrowed view.
    for (uint32_t i = 0; i < batch->count; ++i) {
      EXPECT_EQ((i + 1) * 2, batch->docs[i]);
      EXPECT_EQ(2u, batch->tfs[i]);
      EXPECT_EQ(lengths_[batch->docs[i]], batch->lengths[i]);
    }
    EXPECT_EQ(258u, (*first)->advance(257).value());
    reader->reset();
    field->reset();
    file->reset();
    term->reset();
    second->reset();
    uint32_t expected = 260;
    while (true) {
      batch = (*first)->next_batch();
      ASSERT_TRUE(batch) << batch.error();
      ASSERT_LE(batch->count, FtsPostingBatch::kCapacity);
      if (batch->count == 0) {
        break;
      }
      for (uint32_t i = 0; i < batch->count; ++i) {
        EXPECT_EQ(expected, batch->docs[i]);
        EXPECT_EQ(2u, batch->tfs[i]);
        EXPECT_EQ(lengths_[expected], batch->lengths[i]);
        expected += 2;
      }
      auto payload = (*first)->payload();
      ASSERT_TRUE(payload);
      EXPECT_EQ(2u, payload->tf);
      EXPECT_EQ(lengths_[expected - 2], payload->length);
    }
    EXPECT_EQ(1026u, expected);
    EXPECT_EQ(UINT32_MAX, (*first)->next().value());
    EXPECT_EQ(0u, (*first)->next_batch()->count);
  }
}

TEST_F(FtsFieldTest, PostingBatchesCoverInlineShortAndTailPostings) {
  build({{"a", 1, 1}, {"b", 31, 2}, {"c", 128, 1}, {"d", 129, 3}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    for (const auto &input : std::vector<TermInput>{
             {"a", 1, 1}, {"b", 31, 2}, {"c", 128, 1}, {"d", 129, 3}}) {
      auto term = (*reader)->lookup(input.text);
      ASSERT_TRUE(term && *term);
      auto posting = (*term)->postings();
      ASSERT_TRUE(posting);
      uint32_t count = 0;
      while (true) {
        auto batch = (*posting)->next_batch();
        ASSERT_TRUE(batch);
        ASSERT_LE(batch->count, FtsPostingBatch::kCapacity);
        if (batch->count == 0) {
          break;
        }
        for (uint32_t i = 0; i < batch->count; ++i) {
          EXPECT_EQ(count * 2, batch->docs[i]);
          EXPECT_EQ(input.tf, batch->tfs[i]);
          EXPECT_EQ(lengths_[count * 2], batch->lengths[i]);
          ++count;
        }
      }
      EXPECT_EQ(input.df, count);
    }
  }
}

TEST_F(FtsFieldTest, BatchedAdvanceIncludesZeroScoresDespiteThreshold) {
  build({{"a", 129, 1}, {"b", 1, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto a = (*reader)->lookup("a");
    auto b = (*reader)->lookup("b");
    ASSERT_TRUE(a && *a && b && *b);
    auto iterator =
        CreateBatchDisjunction({{*a, 0}, {*b, 0}}, (*reader)->scorer());
    ASSERT_TRUE(iterator && *iterator);
    EXPECT_EQ(0u, (*iterator)->next_doc());
    EXPECT_EQ(0.0f, (*iterator)->score());
    (*iterator)->set_min_competitive_score(
        std::numeric_limits<float>::infinity());
    // Competitive next() may skip zero scores, but advance() is positioning
    // and must retain every logical match, including equal/current targets.
    EXPECT_EQ(2u, (*iterator)->advance(1));
    EXPECT_EQ(2u, (*iterator)->advance(2));
    EXPECT_EQ(256u, (*iterator)->advance(255));
    EXPECT_EQ(0.0f, (*iterator)->score());
    EXPECT_EQ(DocIterator::NO_MORE_DOCS, (*iterator)->advance(UINT32_MAX));
    EXPECT_TRUE((*iterator)->status().ok());
  }
}

TEST_F(FtsFieldTest, BatchQueriesPropagateLateLengthErrors) {
  build({{"a", 4097, 1}, {"b", 1, 1}}, 1, 8196);
  rewrite("field.0.doclen", [](std::string *bytes) {
    // The last matching row is in a later scoring window. Preserve the
    // container checksum and extent but make its exact length < TF.
    const size_t offset = format::DocLengthLayout::kHeaderBytes + 8192;
    ASSERT_LT(offset, bytes->size());
    (*bytes)[offset] = 1;
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term && *term);
    auto posting = (*term)->postings();
    ASSERT_TRUE(posting);
    size_t count = 0;
    while (true) {
      auto batch = (*posting)->next_batch();
      if (!batch) {
        EXPECT_EQ(StatusCode::INTERNAL_ERROR, batch.error().code());
        break;
      }
      ASSERT_NE(0u, batch->count);  // Corruption cannot masquerade as EOF.
      count += batch->count;
    }
    EXPECT_EQ(4096u, count);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR,
              (*posting)->next_batch().error().code());
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*posting)->next().error().code());
    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    ast.children.push_back(std::make_unique<TermNode>("a"));
    ast.children.push_back(std::make_unique<TermNode>("b"));
    FtsQueryParams params;
    params.topk = 4097;
    auto result = query.search(ast, params);
    ASSERT_FALSE(result);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, result.error().code());
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*field)->verify(workspace_).code());
  }
}

TEST_F(FtsFieldTest, PostingBatchesRejectMissingRowsAndDanglingEscapes) {
  for (char invalid : {char{0}, static_cast<char>(0xff)}) {
    build({{"a", 129, 1}});
    rewrite("field.0.doclen", [&](std::string *bytes) {
      // Row 128 is referenced by a posting. Both a missing row and an
      // escape without a matching overflow entry invalidate that posting.
      (*bytes)[format::DocLengthLayout::kHeaderBytes + 128] = invalid;
    });
    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      auto term = (*field)->lookup("a");
      ASSERT_TRUE(term);
      auto cursor = (*field)->postings(*term);
      ASSERT_TRUE(cursor);
      EXPECT_EQ(StatusCode::INTERNAL_ERROR,
                (*cursor)->next_batch().error().code());
      EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*cursor)->next().error().code());
      EXPECT_EQ(StatusCode::INTERNAL_ERROR,
                (*cursor)->next_batch().error().code());
    }
  }
}

TEST_F(FtsFieldTest, FlatLengthsReadFullUint32RangeAndValidateSidecar) {
  const std::array<uint32_t, 7> lengths = {0,     0,     253,       254,
                                           65533, 65534, UINT32_MAX};
  for (const uint32_t width : {1u, 2u, 4u}) {
    build({}, 1, lengths.size());
    const format::DocLengthLayout layout{width,
                                         width == 1   ? 4u
                                         : width == 2 ? 2u
                                                      : 0u,
                                         lengths.size()};
    rewrite("field.0.doclen", [&](std::string *bytes) {
      bytes->clear();
      format::AppendU32(width, bytes);
      format::AppendU32(layout.overflows, bytes);
      std::string aux;
      for (uint32_t row = 0; row < lengths.size(); ++row) {
        layout.append(row, row != 0, lengths[row], bytes, &aux);
      }
      bytes->append(aux);
    });
    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      auto docs = (*field)->documents();
      ASSERT_TRUE(docs);
      for (uint32_t row = 0; row < lengths.size(); ++row) {
        auto entry = (*docs)->at(row);
        ASSERT_TRUE(entry);
        EXPECT_EQ(row != 0, entry->present);
        EXPECT_EQ(lengths[row], entry->length);
      }
      EXPECT_FALSE((*docs)->at(lengths.size()));
    }
    rewrite("field.0.doclen", [&](std::string *bytes) {
      if (width == 4) {
        // Unused presence bits must be zero.
        bytes->back() |= static_cast<char>(0x80);
      } else {
        // The row key still matches, but this value fits without an escape.
        std::fill(bytes->end() - 4, bytes->end(), 0);
      }
    });
    auto file = FtsContainerReader::Open(path_, true);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    EXPECT_FALSE((*field)->document(lengths.size() - 1));
  }
}

TEST_F(FtsFieldTest, FullVerificationRejectsUnusedLengthOverflowRecords) {
  build({{"a", 1, 1}});
  rewrite("field.0.doclen", [](std::string *bytes) {
    (*bytes)[4] = 1;  // Counts a sidecar entry for a row without an escape.
    format::AppendU32(0, bytes);
    format::AppendU32(UINT32_MAX, bytes);
  });
  auto file = FtsContainerReader::Open(path_, true);
  ASSERT_TRUE(file);
  auto field = FtsFieldReader::Open(*file, 0);
  ASSERT_TRUE(field);
  auto row = (*field)->document(0);
  ASSERT_TRUE(row);
  EXPECT_EQ(1u, row->length);
  EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*field)->verify(workspace_).code());
}

TEST_F(FtsFieldTest, DocLengthViewsSurviveIndependentCursorPageChanges) {
  build({{"a", 2048, 2}, {"b", 65, 3}}, 1, 4097);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    auto first = (*field)->postings(*term);
    auto second = (*field)->postings(*term);
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    auto missing = (*field)->document(4095);
    auto empty = (*field)->document(4096);
    ASSERT_TRUE(missing);
    ASSERT_TRUE(empty);
    EXPECT_FALSE(missing->present);
    EXPECT_TRUE(empty->present);
    EXPECT_EQ(0u, missing->length);
    EXPECT_EQ(0u, empty->length);
    // Each cursor must keep its own length page alive after parent release.
    field->reset();
    file->reset();
    ASSERT_TRUE((*first)->advance(0));
    ASSERT_EQ(5u, (*first)->doc_length().value());
    ASSERT_TRUE((*second)->advance(4094));
    EXPECT_EQ(2u, (*second)->doc_length().value());
    EXPECT_EQ(5u, (*first)->doc_length().value());
    second->reset();
    for (uint32_t row : {128u, 130u, 1024u, 4094u}) {
      auto posting = (*first)->advance(row);
      ASSERT_TRUE(posting && posting->has_value());
      EXPECT_EQ(row, (**posting).doc);
      auto length = (*first)->doc_length();
      ASSERT_TRUE(length);
      EXPECT_EQ(row == 128 ? 5u : 2u, *length);
      EXPECT_EQ(*length, (*first)->doc_length().value());
    }
  }
}

TEST_F(FtsFieldTest, NearbyAdvanceDoesNotReadDistantSkipPages) {
  build({{"a", 32768, 1}}, 1, 65536);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    ASSERT_TRUE((*cursor)->next());
    const auto before = (*file)->start_read_stats();
    // The adjacent posting/skip blocks are in the already pinned pages.
    // Searching the midpoint of the entire remaining list needlessly reads
    // distant pages even though the target is in the very next block.
    auto adjacent = (*cursor)->advance(256);
    ASSERT_TRUE(adjacent);
    ASSERT_TRUE(adjacent->has_value());
    EXPECT_EQ(256u, (**adjacent).doc);
    EXPECT_EQ(before.range_reads, (*file)->read_stats().range_reads);
    auto distant = (*cursor)->advance(60001);
    ASSERT_TRUE(distant);
    ASSERT_TRUE(distant->has_value());
    EXPECT_EQ(60002u, (**distant).doc);
    auto end = (*cursor)->advance(65535);
    ASSERT_TRUE(end);
    EXPECT_FALSE(end->has_value());
  }
}

TEST_F(FtsFieldTest, TargetBlockBoundsDoNotAdvancePostingCursor) {
  build({{"a", 129, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    // Production readers request bounds without a full-field verify().
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    ASSERT_TRUE(*term);
    auto posting = (*term)->postings();
    ASSERT_TRUE(posting);
    auto first = (*posting)->bound(0, 1);
    ASSERT_TRUE(first);
    EXPECT_EQ(254u, first->last_doc);
    EXPECT_GE(first->score, (*field)->score(129, 1, 1));
    ASSERT_EQ(0u, (*posting)->next().value());
    auto tail = (*posting)->bound(255, 1);
    ASSERT_TRUE(tail);
    EXPECT_EQ(256u, tail->last_doc);
    EXPECT_GE(tail->score, (*field)->score(129, 1, 1));
    EXPECT_EQ(2u, (*posting)->next().value());
    auto past_end = (*posting)->bound(UINT32_MAX, 1);
    ASSERT_TRUE(past_end);
    EXPECT_EQ(0, past_end->score);
    EXPECT_EQ(UINT32_MAX, past_end->last_doc);
    auto boosted = (*posting)->bound(0, 3);
    ASSERT_TRUE(boosted);
    EXPECT_TRUE(std::isfinite(boosted->score));
    EXPECT_GE(boosted->score, (*field)->score(129, 1, 1, 3));
    EXPECT_EQ(254u, boosted->last_doc);
    EXPECT_EQ(4u, (*posting)->next().value());
  }
}

TEST_F(FtsFieldTest, SingleTermPrunesTiesWithTheQueriesOwnStatistics) {
  build({{"a", 129, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term && *term);
    const auto scorer = (*reader)->scorer();
    const auto weight = scorer->idf((*term)->df());
    const auto params = scorer->params();
    const float average = scorer->stats().avg_doc_len();
    const float score =
        BM25Scorer::score_payload(weight, 1, 1, params, average);

    for (bool verified : {false, true}) {
      if (verified) {
        ASSERT_TRUE((*field)->verify(workspace_).ok());
      }
      FtsTopK ties(1);
      ties.add(0, score);
      const auto before = (*file)->start_read_stats().range_reads;
      ASSERT_TRUE(
          (*term)
              ->collect_topk({ties, nullptr, weight, params, average}, 1, 261)
              .ok());
      const auto reads = (*file)->read_stats().range_reads - before;
      auto result = ties.drain();
      ASSERT_EQ(1u, result.size());
      EXPECT_EQ(0u, result.front().doc_id);
      EXPECT_EQ(score, result.front().score);
      // Persisted term max_score prunes exact ties without reading postings.
      EXPECT_EQ(0u, reads);

      // A larger parent IDF needs a rescaled bound; a different average
      // document length requires scoring with the parent's normalization.
      for (auto query : {std::make_pair(weight * 2, average),
                         std::make_pair(weight, average * 2)}) {
        FtsTopK top(1);
        top.add(0, score);
        ASSERT_TRUE(
            (*term)
                ->collect_topk(
                    {top, nullptr, query.first, params, query.second}, 1, 261)
                .ok());
        result = top.drain();
        ASSERT_EQ(1u, result.size());
        EXPECT_EQ(1u, result.front().doc_id);
        EXPECT_EQ(
            BM25Scorer::score_payload(query.first, 1, 1, params, query.second),
            result.front().score);
      }
    }

    FtsColumnIndexer index;
    ASSERT_TRUE(index.open_reader("a", *reader));
    TermNode query("a");
    const auto before = (*file)->start_read_stats().range_reads;
    query.boost = 0;
    auto hits = index.search(query, {});
    ASSERT_TRUE(hits && hits->empty());
    query.boost = 1;
    scorer->update_stats(0, 0);
    hits = index.search(query, {});
    ASSERT_TRUE(hits && hits->empty());
    EXPECT_EQ(before, (*file)->read_stats().range_reads);

    const auto lookup_start = (*file)->read_stats().range_reads;
    ASSERT_TRUE((*reader)->lookup("a"));
    const auto lookup_reads = (*file)->read_stats().range_reads - lookup_start;
    // A DF above the recorded N produces a negative IDF. Only the dictionary
    // lookup is needed to discover that this term cannot contribute.
    scorer->update_stats(1, 1);
    const auto invalid_start = (*file)->read_stats().range_reads;
    hits = index.search(query, {});
    ASSERT_TRUE(hits && hits->empty());
    EXPECT_EQ(lookup_reads, (*file)->read_stats().range_reads - invalid_start);
  }
}

TEST_F(FtsFieldTest, SingleTermUsesPersistedBoundsOnFirstQueryAndRescales) {
  build({{"a", 1024, 1}, {"z", 1024, 3}}, 1, 2050);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    const float average = 4096.0f / 2050;
    const BM25Params params;
    auto search = [&](float weight, float avg, float threshold) {
      FtsTopK top(1);
      top.add(0, threshold);
      auto status = (*field)->collect_topk(
          *term, {top, nullptr, weight, params, avg}, 1, 2051);
      EXPECT_TRUE(status.ok());
      return top.drain().front();
    };
    const float source_weight =
        (*field)->score(1024, 1, 4) /
        BM25Scorer::score_tf_norm(1, 4, params, average);
    const float exact = (*field)->score(1024, 1, 4);
    const auto before = (*file)->start_read_stats().range_reads;
    EXPECT_EQ(search(source_weight, average, exact).doc_id, 0u);
    const float weight = 3.25f;
    const float boosted =
        BM25Scorer::score_payload(weight, 1, 4, params, average);
    EXPECT_EQ(search(weight, average, boosted * 1.001f).doc_id, 0u);
    EXPECT_EQ(0u, (*file)->read_stats().range_reads - before);
    auto competitive = search(weight, average, std::nextafter(boosted, 0.0f));
    EXPECT_EQ(1u, competitive.doc_id);
    EXPECT_EQ(boosted, competitive.score);
    auto parent = search(weight, average * 2, boosted);
    EXPECT_EQ(1u, parent.doc_id);
    EXPECT_EQ(BM25Scorer::score_payload(weight, 1, 4, params, average * 2),
              parent.score);
  }
}

TEST_F(FtsFieldTest, ShallowBoundsLeaveUnvisitedPackedPostingsUnread) {
  build({{"a", 128, 2}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*field)->postings(*term);
    ASSERT_TRUE(cursor);
    // A probe past the end fetches just the single skip record.
    auto end = (*cursor)->bound(UINT32_MAX);
    ASSERT_TRUE(end);
    ASSERT_EQ(0, end->score);
    const auto skip_reads = (*file)->start_read_stats().range_reads;
    for (uint32_t target : {1u, 20u, 100u, 200u}) {
      for (float boost : {1.0f, 3.0f}) {
        auto bound = (*cursor)->bound(target, boost);
        ASSERT_TRUE(bound);
        EXPECT_EQ(254u, bound->last_doc);
        EXPECT_GE(bound->score, (*field)->score(128, 2, 2, boost));
      }
    }
    EXPECT_EQ(skip_reads, (*file)->read_stats().range_reads);
    auto posting = (*cursor)->advance(100);
    ASSERT_TRUE(posting && *posting);
    EXPECT_EQ(100u, (**posting).doc);
    const auto loaded_reads = (*file)->read_stats().range_reads;
    EXPECT_GT(loaded_reads, skip_reads);
    auto loaded = (*cursor)->bound(100);
    ASSERT_TRUE(loaded);
    EXPECT_EQ((*field)->score(128, 2, 2), loaded->score);
    EXPECT_EQ(loaded_reads, (*file)->read_stats().range_reads);
  }
}

TEST_F(FtsFieldTest, MillionPositionsUseBoundedCursorAndPreserveGeneration) {
  build({{"long", 1, 1000003}});
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(0));
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 512 * 1024);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    auto term = (*reader)->lookup("long");
    ASSERT_TRUE(term);
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    auto first = (*cursor)->next();
    ASSERT_TRUE(first);
    auto positions = (*cursor)->positions();
    ASSERT_TRUE(positions);
    cursor->reset();
    reader->reset();
    file->reset();
    auto zero = (*positions)->next();
    ASSERT_TRUE(zero);
    ASSERT_TRUE(zero->has_value());
    EXPECT_EQ(**zero, 0u);
    auto duplicate = (*positions)->next();
    ASSERT_TRUE(duplicate);
    ASSERT_TRUE(duplicate->has_value());
    EXPECT_EQ(**duplicate, 0u);
    auto tail = (*positions)->seek_ge(500000);
    ASSERT_TRUE(tail);
    ASSERT_TRUE(tail->has_value());
    EXPECT_EQ(**tail, 500000u);
    auto end = (*positions)->seek_ge(UINT32_MAX);
    ASSERT_TRUE(end);
    EXPECT_FALSE(end->has_value());
  }
}

TEST_F(FtsFieldTest, SequentialPositionsFollowPostingAcrossBlocksAndGaps) {
  build({{"a", 129, 1}});
  rewrite("field.0.positions", [](std::string *bytes) {
    // Each unit-TF document has a one-byte position.
    ASSERT_EQ(129u, bytes->size());
    for (size_t i = 0; i < 129; ++i) {
      (*bytes)[i] = static_cast<char>(i % 127);
    }
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open((*file)->scan_view(), 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*field)->postings(*term);
    ASSERT_TRUE(cursor);
    for (uint32_t i : {0u, 1u, 31u, 32u, 126u, 127u, 128u}) {
      auto doc = (*cursor)->advance(2 * i);
      ASSERT_TRUE(doc && *doc);
      ASSERT_EQ(2 * i, (**doc).doc);
      auto positions = (*cursor)->positions(/*sequential=*/true);
      ASSERT_TRUE(positions);
      auto first = (*positions)->next();
      ASSERT_TRUE(first && *first);
      EXPECT_EQ(i % 127, **first);
    }
  }
}

TEST_F(FtsFieldTest, LongDocumentsCanBeSkippedToAnIsolatedPhraseCandidate) {
  build({{"long", 130, 513}}, 1, 261);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("long");
    ASSERT_TRUE(term);
    // Five long-document seek records per row precede the sparse checkpoints.
    ASSERT_EQ(term->metadata().position_checkpoints,
              std::optional<uint64_t>(130 * 5 * 32));
    auto section = (*file)->find_section("field.0.position_index");
    ASSERT_TRUE(section);
    EXPECT_EQ(130u * 5 * 32 + 3 * 4, section->length);
    auto cursor = (*field)->postings(*term);
    ASSERT_TRUE(cursor);
    for (uint32_t i : {31u, 32u, 63u, 95u, 96u, 126u, 129u}) {
      auto doc = (*cursor)->advance(i * 2);
      ASSERT_TRUE(doc && *doc);
      auto positions = (*cursor)->positions();
      ASSERT_TRUE(positions);
      auto last = (*positions)->seek_ge(256);
      ASSERT_TRUE(last && *last);
      EXPECT_EQ(256u, **last);
    }
    EXPECT_TRUE((*field)->verify(workspace_).ok());
  }
}

TEST_F(FtsFieldTest, SeekingPastLongDocumentRejectsInvalidPayloadSize) {
  build({{"a", 2, 129}});
  rewrite("field.0.positions", [](std::string *bytes) {
    // The next document must not be located using an impossible length.
    ASSERT_GE(bytes->size(), kLongPositionHeaderBytes);
    bytes->replace(24, 8, 8, '\0');
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*field)->postings(*term);
    ASSERT_TRUE(cursor);
    auto doc = (*cursor)->advance(2);
    ASSERT_TRUE(doc && *doc);
    auto positions = (*cursor)->positions();
    ASSERT_FALSE(positions);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, positions.error().code());
  }
}

TEST_F(FtsFieldTest, InvalidRelativePositionCheckpointFailsFullVerification) {
  build({{"a", 129, 2}});
  rewrite("field.0.position_index", [](std::string *bytes) {
    ASSERT_EQ(12u, bytes->size());
    // A bounded but incorrect checkpoint still cannot pass the full scan.
    (*bytes)[0] += 1;
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto term = (*field)->lookup("a");
    ASSERT_TRUE(term);
    ASSERT_TRUE(term->metadata().position_checkpoints);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*field)->verify(workspace_).code());
  }
}

TEST_F(FtsFieldTest, ShortPositionScanRejectsNoncanonicalAndOverflowingDeltas) {
  for (uint32_t tf : {1u, 2u}) {
    build({{"a", 8, tf}});
    rewrite("field.0.positions", [tf](std::string *bytes) {
      if (tf == 1) {
        // A zero encoded in two bytes is not canonical.
        bytes->replace(0, 2, "\x80\x00", 2);
      } else {
        // Both deltas fit in uint32_t individually, but their sum does not.
        bytes->replace(0, 6, "\xff\xff\xff\xff\x0f\x01", 6);
      }
    });
    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto reader = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(reader);
      auto term = (*reader)->lookup("a");
      ASSERT_TRUE(term);
      auto cursor = (*reader)->postings(*term);
      ASSERT_TRUE(cursor);
      ASSERT_TRUE((*cursor)->next());
      auto positions = (*cursor)->positions();
      ASSERT_FALSE(positions);
      EXPECT_EQ(StatusCode::INTERNAL_ERROR, positions.error().code());
    }
  }
}

TEST_F(FtsFieldTest, CorruptPositionBytesAreAnErrorNotEof) {
  build({{"a", 2, 1}});
  rewrite("field.0.positions", [](std::string *bytes) {
    ASSERT_EQ(bytes->size(), 2u);
    // Neither of the two unit-TF postings has a terminating varint.
    bytes->assign(bytes->size(), static_cast<char>(0xff));
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    EXPECT_TRUE((*file)->verify_all().ok());
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    ASSERT_TRUE((*cursor)->next());
    EXPECT_EQ((*cursor)->positions().error().code(),
              StatusCode::INTERNAL_ERROR);
    EXPECT_EQ((*cursor)->next().error().code(), StatusCode::INTERNAL_ERROR);
    EXPECT_EQ((*reader)->verify(workspace_).code(), StatusCode::INTERNAL_ERROR);
    FtsColumnIndexer query_reader;
    ASSERT_TRUE(query_reader.open_reader(*reader));
    PhraseNode phrase;
    phrase.terms = {"a", "a"};
    FtsQueryParams params;
    params.topk = 10;
    auto result = query_reader.search(phrase, params);
    ASSERT_FALSE(result);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, result.error().code());
  }
}

TEST_F(FtsFieldTest, RepeatedMillionFrequencyPhraseUsesBoundedCursors) {
  build({{"long", 1, 1000003}});
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(0));
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 1024 * 1024);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    PhraseNode phrase;
    phrase.terms = {"long", "long", "long"};
    FtsQueryParams params;
    params.topk = 10;
    auto result = reader.search(phrase, params);
    ASSERT_TRUE(result) << result.error();
    ASSERT_EQ(1u, result->size());
    EXPECT_EQ(0u, (*result)[0].doc_id);
  }
}

TEST_F(FtsFieldTest, QueryLimitsReturnResourceErrors) {
  build({{"a", 2, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    FtsQueryParams params;
    params.topk = 10;
    PhraseNode phrase;
    phrase.terms.assign(1025, "a");
    auto terms = reader.search(phrase, params);
    ASSERT_FALSE(terms);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, terms.error().code());
    // The two terms share one budget even on the flat batch OR path.
    OrNode either;
    either.children.push_back(
        std::make_unique<TermNode>(std::string(1024 * 1024, 'x')));
    either.children.push_back(std::make_unique<TermNode>("a"));
    auto bytes = reader.search(either, params);
    ASSERT_FALSE(bytes);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, bytes.error().code());
    std::swap(either.children.front(), either.children.back());
    bytes = reader.search(either, params);
    ASSERT_FALSE(bytes);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, bytes.error().code());
    FtsAstNodePtr tree = std::make_unique<TermNode>("a");
    for (size_t depth = 0; depth < 130; ++depth) {
      auto parent = std::make_unique<AndNode>();
      parent->children.push_back(std::move(tree));
      tree = std::move(parent);
    }
    auto depth = reader.search(*tree, params);
    ASSERT_FALSE(depth);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, depth.error().code());
  }
}

TEST_F(FtsFieldTest, PrefetchErrorsSurviveEmptyConjunctionAndCandidates) {
  build({{"a", 2, 1}, {"b", 1, 1}});
  rewrite("field.0.postings", [](std::string *bytes) {
    ASSERT_FALSE(bytes->empty());
    (*bytes)[0] = 0;  // Invalid count in the first varint block.
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    for (bool missing : {false, true}) {
      for (bool empty_candidates : {false, true}) {
        auto either = std::make_unique<OrNode>();
        either->children.push_back(std::make_unique<TermNode>("a"));
        either->children.push_back(std::make_unique<TermNode>("b"));
        AndNode query;
        query.children.push_back(std::move(either));
        if (missing) {
          query.children.push_back(std::make_unique<TermNode>("missing"));
        }
        FtsQueryParams params;
        params.topk = 10;
        if (empty_candidates) {
          params.candidate_ids.emplace();
        }
        auto result = reader.search(query, params);
        ASSERT_FALSE(result);
        EXPECT_EQ(StatusCode::INTERNAL_ERROR, result.error().code());
      }
    }
  }
}

TEST_F(FtsFieldTest, LatePostingFailureDoesNotReturnPartialTopK) {
  build({{"a", 129, 1}});
  rewrite("field.0.postings", [](std::string *bytes) {
    ASSERT_GE(bytes->size(), 8u);
    // Final block contains one TF=1 posting, hence only its eight-byte header.
    (*bytes)[bytes->size() - 2] = 0;
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer reader;
    ASSERT_TRUE(reader.open_reader(*field));
    FtsQueryParams params;
    params.topk = 129;
    auto result = reader.search(TermNode("a"), params);
    ASSERT_FALSE(result);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, result.error().code());
  }
}

TEST_F(FtsFieldTest, InsufficientRangeBudgetReturnsResourceError) {
  build({{"a", 2, 129}});
  for (bool mmap : {false, true}) {
    const size_t one =
        sizeof(FtsReadRange) + (mmap ? 0 : ailego::kVectorPageSize);
    auto file = FtsContainerReader::Open(path_, mmap, one);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    // A small leaf lookup releases the index page before pinning the leaf.
    ASSERT_TRUE((*reader)->lookup("a"));
    auto pinned = (*file)->read("field.0.term_index", 0, 1);
    ASSERT_TRUE(pinned);
    auto blocked = (*reader)->lookup("a");
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    *pinned = FtsReadRange{};
    // Scoring still needs a posting window and a document length window.
    FtsColumnIndexer query_reader;
    ASSERT_TRUE(query_reader.open_reader(*reader));
    FtsQueryParams params;
    params.topk = 10;
    auto result = query_reader.search(TermNode("a"), params);
    ASSERT_FALSE(result);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, result.error().code());
  }
}

TEST_F(FtsFieldTest, ConcurrentReadersUseIndependentCursors) {
  build({{"a", 129, 2}, {"b", 127, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 8 * 1024 * 1024);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    std::atomic<bool> success{true};
    std::vector<std::thread> workers;
    for (uint32_t worker = 0; worker < 8; ++worker) {
      workers.emplace_back([&, worker] {
        for (uint32_t i = 0; i < 50; ++i) {
          auto term = (*reader)->lookup("a");
          if (!term) {
            success = false;
            return;
          }
          auto cursor = (*reader)->postings(*term);
          if (!cursor) {
            success = false;
            return;
          }
          const uint32_t target = (i + worker) * 2 + 1;
          auto posting = (*cursor)->advance(target);
          if (!posting || !posting->has_value() ||
              (**posting).doc != target + 1) {
            success = false;
            return;
          }
          auto positions = (*cursor)->positions();
          if (!positions) {
            success = false;
            return;
          }
          auto value = (*positions)->next();
          if (!value || !value->has_value() || **value != 0) {
            success = false;
            return;
          }
        }
      });
    }
    for (auto &worker : workers) {
      worker.join();
    }
    EXPECT_TRUE(success.load());
  }
}

TEST_F(FtsFieldTest, EmptyFieldRetainsMissingAndPresentZeroRows) {
  build({});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    EXPECT_EQ((*reader)->metadata().term_count, 0u);
    EXPECT_EQ((*reader)->metadata().present_count, 1u);
    EXPECT_EQ((*reader)->metadata().scoring_document_count, 260u);
    auto missing = (*reader)->document(0);
    auto empty = (*reader)->document(259);
    ASSERT_TRUE(missing);
    ASSERT_TRUE(empty);
    EXPECT_FALSE(missing->present);
    EXPECT_TRUE(empty->present);
    EXPECT_EQ(empty->length, 0u);
    EXPECT_EQ((*reader)->lookup("absent").error().code(),
              StatusCode::NOT_FOUND);
  }
}

TEST_F(FtsFieldTest, RejectsNonFixedWidthSkipArray) {
  build({{"a", 257, 1}, {"b", 257, 2}}, 1, 516);
  std::pair<std::string, std::string> metadata;
  {
    auto file = FtsContainerReader::Open(path_, false);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    auto value = term->metadata();
    auto before = format::EncodeTermMetadata(value);
    ASSERT_TRUE(before);
    value.skips.length = 3 * 24;
    auto after = format::EncodeTermMetadata(value);
    ASSERT_TRUE(after);
    ASSERT_EQ(before->size(), after->size());
    metadata = {*before, *after};
  }
  rewrite("field.0.skips", [](std::string *bytes) { bytes->append(24, '\0'); });
  rewrite("field.0.terms", [&](std::string *bytes) {
    const auto offset = bytes->find(metadata.first);
    ASSERT_NE(std::string::npos, offset);
    bytes->replace(offset, metadata.first.size(), metadata.second);
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*reader)->postings(*term);
    ASSERT_FALSE(cursor);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, cursor.error().code());
  }
}

TEST_F(FtsFieldTest, PackedSkipRequiresIncreasingAndCompleteTermRanges) {
  for (size_t offset : {8u, 12u}) {
    for (bool incomplete_tail : {false, true}) {
      build({{"a", 129, 1}});
      rewrite("field.0.skips", [&](std::string *bytes) {
        ASSERT_EQ(2 * format::kPostingSkipBytes, bytes->size());
        const size_t last = format::kPostingSkipBytes + offset;
        const size_t width = offset == 12u ? 8u : 4u;
        if (incomplete_tail) {
          // A nonzero, in-range final end must still match the term extent.
          bytes->replace(last, width, *bytes, offset, width);
        } else {
          // The second block cannot begin at its own end.
          bytes->replace(offset, width, *bytes, last, width);
        }
      });
      for (bool mmap : {false, true}) {
        auto file = FtsContainerReader::Open(path_, mmap);
        ASSERT_TRUE(file);
        auto reader = FtsFieldReader::Open(*file, 0);
        ASSERT_TRUE(reader);
        auto term = (*reader)->lookup("a");
        ASSERT_TRUE(term);
        auto cursor = (*reader)->postings(*term);
        ASSERT_TRUE(cursor);
        auto second = (*cursor)->advance(256);
        ASSERT_FALSE(second);
        EXPECT_EQ(StatusCode::INTERNAL_ERROR, second.error().code());
      }
    }
  }
}

TEST_F(FtsFieldTest, VerifyDisablesUnderestimatedPersistedBounds) {
  build({{"a", 128, 1}});
  rewrite("field.0.skips", [](std::string *bytes) {
    ASSERT_EQ(bytes->size(), format::kPostingSkipBytes);
    bytes->replace(4, 4, 4, '\0');
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    const float fallback = (*reader)->max_score(*term);
    EXPECT_TRUE(std::isfinite(fallback));
    EXPECT_GE(fallback, (*reader)->score(128, 1, 1));
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    auto shallow = (*cursor)->bound(0);
    ASSERT_TRUE(shallow);
    EXPECT_GE(shallow->score, (*reader)->score(128, 1, 1));
    ASSERT_TRUE((*cursor)->next());
    EXPECT_GE((*cursor)->block_max_score(), (*reader)->score(128, 1, 1));
    EXPECT_GE(fallback, (*cursor)->block_max_score());
  }
}

TEST_F(FtsFieldTest, OrTopKUsesPersistedBoundsAndMatchesBatch) {
  build({{"a", 600, 1}, {"b", 300, 2}, {"c", 282, 1}}, 1, 1300);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto ta = (*reader)->lookup("a");
    auto tb = (*reader)->lookup("b");
    auto tc = (*reader)->lookup("c");
    ASSERT_TRUE(ta && *ta && tb && *tb && tc && *tc);

    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    ast.children.push_back(std::make_unique<TermNode>("a"));
    ast.children.push_back(std::make_unique<TermNode>("b"));
    ast.children.push_back(std::make_unique<TermNode>("c"));

    for (uint32_t topk_limit : {1u, 10u, 50u}) {
      auto iter = CreateBatchDisjunction(
          {{*ta, 1.0f}, {*tb, 1.0f}, {*tc, 1.0f}}, (*reader)->scorer());
      ASSERT_TRUE(iter && *iter);
      FtsTopK expected_topk(topk_limit);
      while (true) {
        const uint32_t doc = (*iter)->next_doc();
        if (doc == DocIterator::NO_MORE_DOCS) {
          break;
        }
        expected_topk.add(doc, (*iter)->score());
      }
      ASSERT_TRUE((*iter)->status().ok());
      const auto expected = expected_topk.drain();

      for (int pass = 0; pass < 2; ++pass) {
        FtsQueryParams params;
        params.topk = topk_limit;
        const auto &pool = ailego::MemoryLimitPool::get_instance();
        const auto before = pool.external_used();
        auto actual = query.search(ast, params);
        ASSERT_TRUE(actual);
        EXPECT_EQ(before, pool.external_used());
        ASSERT_EQ(expected.size(), actual->size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id);
          EXPECT_EQ(expected[i].score, (*actual)[i].score);
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, OrTopKCrossWindowStraddlingBlockMatchesBatch) {
  // Reproduces a final posting block starting inside window 0 (< 1024) and
  // ending in window 1 (doc 1600), where another term also hits doc 1600.
  constexpr uint32_t kRows = 2000;
  std::vector<std::pair<std::string, std::vector<uint32_t>>> postings;
  {
    std::vector<uint32_t> alpha;
    alpha.reserve(256);
    for (uint32_t d = 384; d < 512; ++d) {
      alpha.push_back(d);
    }
    for (uint32_t d = 1020; d < 1147; ++d) {
      alpha.push_back(d);
    }
    alpha.push_back(1600);
    std::vector<uint32_t> beta;
    for (uint32_t d = 0; d < 100; ++d) {
      beta.push_back(d);
    }
    std::vector<uint32_t> gamma;
    for (uint32_t d = 1600; d < 1700; ++d) {
      gamma.push_back(d);
    }
    // Equalize all document lengths so doc 1600 (alpha + gamma) is strictly #1.
    std::vector<uint32_t> filler;
    std::vector<uint32_t> counts(kRows, 0);
    for (const auto *vec : {&alpha, &beta, &gamma}) {
      for (uint32_t d : *vec) {
        counts[d] += 1;
      }
    }
    for (uint32_t d = 0; d < kRows; ++d) {
      if (counts[d] < 2) {
        filler.push_back(d);
      }
    }
    postings.emplace_back("alpha", std::move(alpha));
    postings.emplace_back("beta", std::move(beta));
    postings.emplace_back("filler", std::move(filler));
    postings.emplace_back("gamma", std::move(gamma));
  }

  std::vector<uint32_t> doc_lens(kRows, 0);
  uint64_t total_tokens = 0;
  for (const auto &[term, docs] : postings) {
    const uint32_t tf = (term == "filler") ? 1u : 1u;
    for (uint32_t d : docs) {
      uint32_t add = tf;
      if (term == "filler" && doc_lens[d] == 0) {
        add = 2u;
      }
      doc_lens[d] += add;
      total_tokens += add;
    }
  }

  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.base_generation = 9;
  metadata.row_count = kRows;
  format::FieldMetadata info;
  info.id[0] = 2;
  info.incarnation[0] = 100;
  info.name = "text_0";
  info.present_count = kRows;
  info.scoring_document_count = kRows;
  info.total_tokens = total_tokens;
  auto writer = FtsFieldWriter::Create(kRows, info, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t d = 0; d < kRows; ++d) {
    ASSERT_TRUE((*writer)->add_document(d, true, doc_lens[d]).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  std::vector<uint32_t> seen(kRows, 0);
  for (const auto &[term, docs] : postings) {
    ASSERT_TRUE((*writer)->begin_term(term).ok());
    for (uint32_t d : docs) {
      uint32_t tf = 1u;
      if (term == "filler" && seen[d] == 0) {
        tf = 2u;
      }
      seen[d] += tf;
      uint32_t emitted = 0;
      ASSERT_TRUE((*writer)
                      ->add_posting(d, tf,
                                    [&]() -> Result<std::optional<uint32_t>> {
                                      if (emitted == tf) {
                                        return std::optional<uint32_t>{};
                                      }
                                      return std::optional<uint32_t>{emitted++};
                                    })
                      .ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  }
  auto completed = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(completed);
  metadata.fields.push_back(*completed);
  ASSERT_TRUE((*container)->finish(metadata).ok());

  for (bool mmap : {false, true}) {
    for (uint32_t topk_limit : {1u, 10u, 100u}) {
      // Fresh reader per (mmap, topk) so pass 0 starts with cold runtime cache.
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      auto reader = OpenCustomFtsReader(*field);
      ASSERT_TRUE(reader);
      auto ta = (*reader)->lookup("alpha");
      auto tb = (*reader)->lookup("beta");
      auto tg = (*reader)->lookup("gamma");
      ASSERT_TRUE(ta && *ta && tb && *tb && tg && *tg);

      auto iter = CreateBatchDisjunction(
          {{*ta, 1.0f}, {*tb, 1.0f}, {*tg, 1.0f}}, (*reader)->scorer());
      ASSERT_TRUE(iter && *iter);
      FtsTopK expected_topk(topk_limit);
      while (true) {
        const uint32_t doc = (*iter)->next_doc();
        if (doc == DocIterator::NO_MORE_DOCS) {
          break;
        }
        expected_topk.add(doc, (*iter)->score());
      }
      ASSERT_TRUE((*iter)->status().ok());
      const auto expected = expected_topk.drain();
      ASSERT_FALSE(expected.empty());
      ASSERT_EQ(1600u, expected[0].doc_id);

      FtsColumnIndexer query;
      ASSERT_TRUE(query.open_reader(*field));
      OrNode ast;
      ast.children.push_back(std::make_unique<TermNode>("alpha"));
      ast.children.push_back(std::make_unique<TermNode>("beta"));
      ast.children.push_back(std::make_unique<TermNode>("gamma"));

      for (int pass = 0; pass < 3; ++pass) {
        FtsQueryParams params;
        params.topk = topk_limit;
        auto actual = query.search(ast, params);
        ASSERT_TRUE(actual);
        ASSERT_EQ(expected.size(), actual->size())
            << "mmap=" << mmap << " topk=" << topk_limit << " pass=" << pass;
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id)
              << "mmap=" << mmap << " topk=" << topk_limit << " pass=" << pass
              << " i=" << i;
          EXPECT_EQ(expected[i].score, (*actual)[i].score)
              << "mmap=" << mmap << " topk=" << topk_limit << " pass=" << pass
              << " i=" << i;
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, OrTopKManyTermsOver32EssentialMatchesBatch) {
  // Exercise the ordered fallback beyond the 32-bit match mask, including
  // a second window with a nonzero TopK threshold.
  constexpr uint32_t kTermCount = 40;
  std::vector<TermInput> terms;
  terms.reserve(kTermCount);
  for (uint32_t i = 0; i < kTermCount; ++i) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "t%02u", i);
    terms.push_back({buf, 320u - i, 1u + (i % 3u)});
  }
  build(terms, 1, 650);

  for (bool mmap : {false, true}) {
    // 40 simultaneous posting+skip windows exceed the 1 MiB default test cap.
    auto file = FtsContainerReader::Open(path_, mmap, 16 * 1024 * 1024);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);

    std::vector<std::pair<FtsReadTerm::Ptr, float>> batch_terms;
    OrNode ast;
    for (const auto &t : terms) {
      auto meta = (*reader)->lookup(t.text);
      ASSERT_TRUE(meta && *meta);
      batch_terms.emplace_back(*meta, 1.0f);
      ast.children.push_back(std::make_unique<TermNode>(t.text));
    }

    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));

    for (uint32_t topk_limit : {10u, 100u}) {
      auto iter = CreateBatchDisjunction(batch_terms, (*reader)->scorer());
      ASSERT_TRUE(iter) << iter.error().message();
      ASSERT_TRUE(*iter);
      FtsTopK expected_topk(topk_limit);
      while (true) {
        const uint32_t doc = (*iter)->next_doc();
        if (doc == DocIterator::NO_MORE_DOCS) {
          break;
        }
        expected_topk.add(doc, (*iter)->score());
      }
      ASSERT_TRUE((*iter)->status().ok());
      const auto expected = expected_topk.drain();

      for (int pass = 0; pass < 2; ++pass) {
        FtsQueryParams params;
        params.topk = topk_limit;
        auto actual = query.search(ast, params);
        ASSERT_TRUE(actual);
        ASSERT_EQ(expected.size(), actual->size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id);
          EXPECT_EQ(expected[i].score, (*actual)[i].score);
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, OrTopKSparseTailSingletonsAndMixedClausesMatchBatch) {
  constexpr uint32_t kRows = 20000;
  std::vector<std::pair<std::string, std::vector<uint32_t>>> postings;
  {
    std::vector<uint32_t> packed_tail;
    for (uint32_t d = 19700; d < 19960; ++d) {
      packed_tail.push_back(d);
    }
    std::vector<uint32_t> rare_a{19998u};
    std::vector<uint32_t> rare_b{19999u};
    std::vector<uint32_t> rare_varint;
    for (uint32_t d = 19990; d < 20000; ++d) {
      rare_varint.push_back(d);
    }
    postings.emplace_back("packed_tail", std::move(packed_tail));
    postings.emplace_back("rare_a", std::move(rare_a));
    postings.emplace_back("rare_b", std::move(rare_b));
    postings.emplace_back("rare_varint", std::move(rare_varint));
  }

  std::vector<uint32_t> doc_lens(kRows, 0u);
  uint64_t total_tokens = 0;
  for (const auto &[term, docs] : postings) {
    for (uint32_t d : docs) {
      doc_lens[d] += 1u;
    }
  }
  for (uint32_t dl : doc_lens) {
    total_tokens += dl;
  }

  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.base_generation = 9;
  metadata.row_count = kRows;
  format::FieldMetadata info;
  info.id[0] = 2;
  info.incarnation[0] = 100;
  info.name = "text_0";
  info.present_count = kRows;
  info.scoring_document_count = kRows;
  info.total_tokens = total_tokens;
  auto writer = FtsFieldWriter::Create(kRows, info, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t d = 0; d < kRows; ++d) {
    ASSERT_TRUE((*writer)->add_document(d, true, doc_lens[d]).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  for (const auto &[term, docs] : postings) {
    ASSERT_TRUE((*writer)->begin_term(term).ok());
    for (uint32_t d : docs) {
      bool emitted = false;
      ASSERT_TRUE((*writer)
                      ->add_posting(d, 1u,
                                    [&]() -> Result<std::optional<uint32_t>> {
                                      if (emitted) {
                                        return std::optional<uint32_t>{};
                                      }
                                      emitted = true;
                                      return std::optional<uint32_t>{0u};
                                    })
                      .ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  }
  auto completed = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(completed);
  metadata.fields.push_back(*completed);
  ASSERT_TRUE((*container)->finish(metadata).ok());

  const std::vector<std::vector<std::string>> queries = {
      {"rare_a", "rare_b"},
      {"rare_a", "rare_b", "rare_varint"},
      {"rare_a", "packed_tail"},
  };

  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));

    for (const auto &qterms : queries) {
      std::vector<std::pair<FtsReadTerm::Ptr, float>> batch_terms;
      OrNode ast;
      for (const auto &t : qterms) {
        auto meta = (*reader)->lookup(t);
        ASSERT_TRUE(meta && *meta);
        batch_terms.emplace_back(*meta, 1.0f);
        ast.children.push_back(std::make_unique<TermNode>(t));
      }
      auto iter = CreateBatchDisjunction(batch_terms, (*reader)->scorer());
      ASSERT_TRUE(iter && *iter);
      FtsTopK expected_topk(20u);
      while (true) {
        const uint32_t doc = (*iter)->next_doc();
        if (doc == DocIterator::NO_MORE_DOCS) {
          break;
        }
        expected_topk.add(doc, (*iter)->score());
      }
      ASSERT_TRUE((*iter)->status().ok());
      const auto expected = expected_topk.drain();

      for (int pass = 0; pass < 2; ++pass) {
        FtsQueryParams params;
        params.topk = 20u;
        auto actual = query.search(ast, params);
        ASSERT_TRUE(actual);
        ASSERT_EQ(expected.size(), actual->size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id);
          EXPECT_EQ(expected[i].score, (*actual)[i].score);
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, OrTopKConcurrentMixedStatsCacheInit) {
  build({{"a", 280, 1}, {"b", 220, 2}, {"c", 180, 1}, {"d", 150, 3}}, 1, 600);

  constexpr int kThreads = 8;
  for (bool mmap : {false, true}) {
    // On 16 KiB pages, eight readers pinning four posting/skip pairs plus
    // lengths exceed the single-reader 1 MiB test budget.
    auto file = FtsContainerReader::Open(path_, mmap, kThreads * (1u << 20));
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);

    auto ea = (*field)->lookup("a");
    auto eb = (*field)->lookup("b");
    auto ec = (*field)->lookup("c");
    auto ed = (*field)->lookup("d");
    ASSERT_TRUE(ea && eb && ec && ed);
    const std::vector<std::pair<const FtsDictionaryEntry *, float>> terms = {
        {&*ea, 1.0f}, {&*eb, 1.0f}, {&*ec, 1.0f}, {&*ed, 1.0f}};

    const SegmentStatsSnapshot default_stats{
        (*field)->metadata().scoring_document_count,
        (*field)->metadata().total_tokens};
    const SegmentStatsSnapshot custom_stats{5000u, 25000u};
    const BM25Params default_params = (*field)->scoring_params();
    const BM25Params custom_params{1.5f, 0.5f};

    // Open a second reader to get golden results before racing on `field`.
    auto ref_file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(ref_file);
    auto ref_field = FtsFieldReader::Open(*ref_file, 0);
    ASSERT_TRUE(ref_field);
    auto ref_reader = OpenCustomFtsReader(*ref_field);
    ASSERT_TRUE(ref_reader);
    auto ra = (*ref_reader)->lookup("a");
    auto rb = (*ref_reader)->lookup("b");
    auto rc = (*ref_reader)->lookup("c");
    auto rd = (*ref_reader)->lookup("d");
    ASSERT_TRUE(ra && *ra && rb && *rb && rc && *rc && rd && *rd);

    auto batch_golden = [&](SegmentStatsSnapshot stats, BM25Params params) {
      auto scorer = std::make_shared<BM25Scorer>(params);
      scorer->update_stats(stats.total_docs, stats.total_tokens);
      auto iter = CreateBatchDisjunction(
          {{*ra, 1.0f}, {*rb, 1.0f}, {*rc, 1.0f}, {*rd, 1.0f}}, scorer);
      EXPECT_TRUE(iter && *iter);
      FtsTopK topk(20u);
      while (true) {
        const uint32_t doc = (*iter)->next_doc();
        if (doc == DocIterator::NO_MORE_DOCS) {
          break;
        }
        topk.add(doc, (*iter)->score());
      }
      EXPECT_TRUE((*iter)->status().ok());
      return topk.drain();
    };
    const auto exp_default = batch_golden(default_stats, default_params);
    const auto exp_custom = batch_golden(custom_stats, custom_params);

    std::atomic<bool> start{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t]() {
        while (!start.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        const bool use_default = (t % 2 == 0);
        const SegmentStatsSnapshot stats =
            use_default ? default_stats : custom_stats;
        const BM25Params params = use_default ? default_params : custom_params;
        const auto &expected = use_default ? exp_default : exp_custom;
        for (int iter = 0; iter < 20; ++iter) {
          FtsTopK topk(20u);
          auto st = (*field)->collect_or_topk(terms, stats, params, topk);
          if (!st.ok()) {
            ADD_FAILURE() << st.message() << " mmap=" << mmap;
            failures.fetch_add(1, std::memory_order_relaxed);
            return;
          }
          const auto actual = topk.drain();
          if (actual.size() != expected.size()) {
            ADD_FAILURE() << actual.size() << " vs " << expected.size();
            failures.fetch_add(1, std::memory_order_relaxed);
            return;
          }
          for (size_t i = 0; i < expected.size(); ++i) {
            if (actual[i].doc_id != expected[i].doc_id ||
                actual[i].score != expected[i].score) {
              ADD_FAILURE()
                  << "mmap=" << mmap << " default=" << use_default
                  << " rank=" << i << " actual=" << actual[i].doc_id
                  << " expected=" << expected[i].doc_id
                  << " scores=" << actual[i].score << "/" << expected[i].score;
              failures.fetch_add(1, std::memory_order_relaxed);
              return;
            }
          }
        }
      });
    }
    start.store(true, std::memory_order_release);
    for (auto &th : threads) {
      th.join();
    }
    EXPECT_EQ(0, failures.load());
  }
}

#if !defined(_WIN32)
TEST_F(FtsFieldTest, OrTopKWorksOn128KiBThreadStack) {
  build({{"a", 280, 1}, {"b", 220, 2}, {"c", 180, 1}, {"d", 150, 3}}, 1, 600);

  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto ra = (*reader)->lookup("a");
    auto rb = (*reader)->lookup("b");
    auto rc = (*reader)->lookup("c");
    auto rd = (*reader)->lookup("d");
    ASSERT_TRUE(ra && *ra && rb && *rb && rc && *rc && rd && *rd);

    auto iter = CreateBatchDisjunction(
        {{*ra, 1.0f}, {*rb, 1.0f}, {*rc, 1.0f}, {*rd, 1.0f}},
        (*reader)->scorer());
    ASSERT_TRUE(iter && *iter);
    FtsTopK expected_topk(20u);
    while (true) {
      const uint32_t doc = (*iter)->next_doc();
      if (doc == DocIterator::NO_MORE_DOCS) {
        break;
      }
      expected_topk.add(doc, (*iter)->score());
    }
    ASSERT_TRUE((*iter)->status().ok());
    const auto expected = expected_topk.drain();

    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    ast.children.push_back(std::make_unique<TermNode>("a"));
    ast.children.push_back(std::make_unique<TermNode>("b"));
    ast.children.push_back(std::make_unique<TermNode>("c"));
    ast.children.push_back(std::make_unique<TermNode>("d"));

    struct SmallStackCtx {
      FtsColumnIndexer *query;
      const OrNode *ast;
      Result<std::vector<FtsResult>> actual;
    } ctx{&query, &ast, std::vector<FtsResult>{}};

    pthread_attr_t attr;
    ASSERT_EQ(0, pthread_attr_init(&attr));
    AILEGO_DEFER([&] { pthread_attr_destroy(&attr); });
    constexpr size_t kMuslDefaultStack = 128 * 1024;
    ASSERT_EQ(0, pthread_attr_setstacksize(&attr, kMuslDefaultStack));

    pthread_t tid;
    ASSERT_EQ(0, pthread_create(
                     &tid, &attr,
                     [](void *arg) -> void * {
                       auto *c = static_cast<SmallStackCtx *>(arg);
                       FtsQueryParams params;
                       params.topk = 20u;
                       c->actual = c->query->search(*c->ast, params);
                       return nullptr;
                     },
                     &ctx));
    ASSERT_EQ(0, pthread_join(tid, nullptr));
    ASSERT_TRUE(ctx.actual);
    ASSERT_EQ(expected.size(), ctx.actual->size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(expected[i].doc_id, (*ctx.actual)[i].doc_id);
      EXPECT_EQ(expected[i].score, (*ctx.actual)[i].score);
    }
  }
}
#endif

TEST_F(FtsFieldTest, OrTopKPropagatesNaturalEndFinalWindowLengthCorruption) {
  // Natural loop completion at the final window (both when the final window is
  // pruned and when it is scored by another essential clause) must still
  // propagate corrupted document lengths in non-essential tails.
  for (bool b_hits_final_window : {false, true}) {
    constexpr uint32_t kRows = 1028;
    std::vector<uint32_t> a_docs;
    for (uint32_t i = 0; i < 513; ++i) {
      a_docs.push_back(i * 2);  // 0, 2, ..., 1024
    }
    std::vector<uint32_t> b_docs;
    for (uint32_t i = 0; i < 257; ++i) {
      b_docs.push_back(i * 2);  // 0, 2, ..., 512
    }
    if (b_hits_final_window) {
      b_docs.push_back(1026u);
    }
    std::vector<uint32_t> doc_lens(kRows, 0u);
    uint64_t total_tokens = 0;
    for (uint32_t d : a_docs) {
      doc_lens[d] += 1u;
      total_tokens += 1u;
    }
    for (uint32_t d : b_docs) {
      doc_lens[d] += 1u;
      total_tokens += 1u;
    }

    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    format::Metadata metadata;
    metadata.base_id[0] = 1;
    metadata.base_generation = 9;
    metadata.row_count = kRows;
    format::FieldMetadata info;
    info.id[0] = 2;
    info.incarnation[0] = 100;
    info.name = "text_0";
    info.present_count = kRows;
    info.scoring_document_count = kRows;
    info.total_tokens = total_tokens;
    auto writer = FtsFieldWriter::Create(kRows, info, {}, workspace_);
    ASSERT_TRUE(writer);
    for (uint32_t d = 0; d < kRows; ++d) {
      ASSERT_TRUE((*writer)->add_document(d, true, doc_lens[d]).ok());
    }
    ASSERT_TRUE((*writer)->finish_documents().ok());
    for (const auto &[name, docs] :
         std::vector<std::pair<std::string, const std::vector<uint32_t> *>>{
             {"a", &a_docs}, {"b", &b_docs}}) {
      ASSERT_TRUE((*writer)->begin_term(name).ok());
      for (uint32_t d : *docs) {
        bool emitted = false;
        ASSERT_TRUE((*writer)
                        ->add_posting(d, 1u,
                                      [&]() -> Result<std::optional<uint32_t>> {
                                        if (emitted) {
                                          return std::optional<uint32_t>{};
                                        }
                                        emitted = true;
                                        return std::optional<uint32_t>{0u};
                                      })
                        .ok());
      }
      ASSERT_TRUE((*writer)->end_term().ok());
    }
    auto completed = (*writer)->finish(container->get(), 0);
    ASSERT_TRUE(completed);
    metadata.fields.push_back(*completed);
    ASSERT_TRUE((*container)->finish(metadata).ok());

    rewrite("field.0.doclen", [](std::string *bytes) {
      const size_t offset = format::DocLengthLayout::kHeaderBytes + 1024;
      ASSERT_LT(offset, bytes->size());
      (*bytes)[offset] = 0;  // Corrupt doc 1024 as missing while valid CRC.
    });

    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      FtsColumnIndexer query;
      ASSERT_TRUE(query.open_reader(*field));
      OrNode ast;
      ast.children.push_back(std::make_unique<TermNode>("a"));
      auto b_node = std::make_unique<TermNode>("b");
      b_node->boost = 10.0f;
      ast.children.push_back(std::move(b_node));
      FtsQueryParams params;
      params.topk = 1028u;
      auto actual = query.search(ast, params);
      ASSERT_FALSE(actual) << "b_hits_final_window=" << b_hits_final_window
                           << " mmap=" << mmap;
      EXPECT_EQ(StatusCode::INTERNAL_ERROR, actual.error().code());
      EXPECT_EQ(StatusCode::INTERNAL_ERROR,
                (*field)->verify(workspace_).code());
    }
  }
}

TEST_F(FtsFieldTest, OrTopKRejectsNegativeAndNonFiniteSkipMaxScore) {
  for (float bad_score : {-1.0f, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    build({{"a", 300, 1}, {"b", 200, 1}}, 1, 700);
    rewrite("field.0.skips", [bad_score](std::string *bytes) {
      ASSERT_GE(bytes->size(), format::kPostingSkipBytes);
      uint32_t bits = 0;
      std::memcpy(&bits, &bad_score, sizeof(bits));
      std::string encoded;
      format::AppendU32(bits, &encoded);
      bytes->replace(4, encoded.size(), encoded);
    });
    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto field = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(field);
      FtsColumnIndexer query;
      ASSERT_TRUE(query.open_reader(*field));
      OrNode ast;
      ast.children.push_back(std::make_unique<TermNode>("a"));
      ast.children.push_back(std::make_unique<TermNode>("b"));
      FtsQueryParams params;
      params.topk = 10u;
      auto actual = query.search(ast, params);
      ASSERT_FALSE(actual) << "bad_score=" << bad_score << " mmap=" << mmap;
      EXPECT_EQ(StatusCode::INTERNAL_ERROR, actual.error().code());
    }
  }
}

TEST_F(FtsFieldTest,
       OrTopKOpenedUnderDownwardRoundingMatchesBatchAfterRestore) {
  build({{"a", 200, 1}, {"b", 150, 2}, {"c", 129, 1}}, 1, 450);
  const int saved_round = std::fegetround();
  AILEGO_DEFER([saved_round] { std::fesetround(saved_round); });

  for (bool mmap : {false, true}) {
    // Open the reader while FE_DOWNWARD is active, then restore FE_TONEAREST
    // before querying. The LUT must not be contaminated by open-time rounding.
    ASSERT_EQ(0, std::fesetround(FE_DOWNWARD));
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    ASSERT_EQ(0, std::fesetround(FE_TONEAREST));

    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto ra = (*reader)->lookup("a");
    auto rb = (*reader)->lookup("b");
    auto rc = (*reader)->lookup("c");
    ASSERT_TRUE(ra && *ra && rb && *rb && rc && *rc);

    auto iter = CreateBatchDisjunction({{*ra, 1.0f}, {*rb, 1.0f}, {*rc, 1.0f}},
                                       (*reader)->scorer());
    ASSERT_TRUE(iter && *iter);
    FtsTopK expected_topk(200u);
    while (true) {
      const uint32_t doc = (*iter)->next_doc();
      if (doc == DocIterator::NO_MORE_DOCS) {
        break;
      }
      expected_topk.add(doc, (*iter)->score());
    }
    ASSERT_TRUE((*iter)->status().ok());
    const auto expected = expected_topk.drain();

    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    ast.children.push_back(std::make_unique<TermNode>("a"));
    ast.children.push_back(std::make_unique<TermNode>("b"));
    ast.children.push_back(std::make_unique<TermNode>("c"));

    for (int pass = 0; pass < 2; ++pass) {
      FtsQueryParams params;
      params.topk = 200u;
      auto actual = query.search(ast, params);
      ASSERT_TRUE(actual);
      ASSERT_EQ(expected.size(), actual->size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id);
        EXPECT_EQ(expected[i].score, (*actual)[i].score);
      }
    }

    // Also verify querying under FE_DOWNWARD itself matches
    // CreateBatchDisjunction under FE_DOWNWARD without using the FE_TONEAREST
    // LUT.
    ASSERT_EQ(0, std::fesetround(FE_DOWNWARD));
    auto down_iter = CreateBatchDisjunction(
        {{*ra, 1.0f}, {*rb, 1.0f}, {*rc, 1.0f}}, (*reader)->scorer());
    ASSERT_TRUE(down_iter && *down_iter);
    FtsTopK down_expected_topk(200u);
    while (true) {
      const uint32_t doc = (*down_iter)->next_doc();
      if (doc == DocIterator::NO_MORE_DOCS) {
        break;
      }
      down_expected_topk.add(doc, (*down_iter)->score());
    }
    ASSERT_TRUE((*down_iter)->status().ok());
    const auto down_expected = down_expected_topk.drain();

    FtsQueryParams down_params;
    down_params.topk = 200u;
    auto down_actual = query.search(ast, down_params);
    ASSERT_EQ(0, std::fesetround(FE_TONEAREST));
    ASSERT_TRUE(down_actual);
    ASSERT_EQ(down_expected.size(), down_actual->size());
    for (size_t i = 0; i < down_expected.size(); ++i) {
      EXPECT_EQ(down_expected[i].doc_id, (*down_actual)[i].doc_id);
      EXPECT_EQ(down_expected[i].score, (*down_actual)[i].score);
    }
  }
}

TEST_F(FtsFieldTest, OrTopKPropagatesSkippedMiddleBlockLengthCorruption) {
  // High-boost term hits doc 1024 in the final window, causing a point probe
  // to advance the non-essential term directly to its final block (skipping
  // block 3 containing corrupted doc 768). Unverified readers must still catch
  // the corrupted middle block.
  constexpr uint32_t kRows = 1028;
  std::vector<uint32_t> a_docs;
  for (uint32_t i = 0; i < 513; ++i) {
    a_docs.push_back(i * 2);  // 0, 2, ..., 1024 (block 3 covers 768..1022)
  }
  std::vector<uint32_t> b_docs;
  for (uint32_t i = 0; i < 256; ++i) {
    b_docs.push_back(i * 2);  // 0, 2, ..., 510
  }
  b_docs.push_back(
      1024u);  // Forces final-window point probe into a's last blk.

  std::vector<uint32_t> doc_lens(kRows, 0u);
  uint64_t total_tokens = 0;
  for (uint32_t d : a_docs) {
    doc_lens[d] += 1u;
    total_tokens += 1u;
  }
  for (uint32_t d : b_docs) {
    doc_lens[d] += 1u;
    total_tokens += 1u;
  }

  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::Metadata metadata;
  metadata.base_id[0] = 1;
  metadata.base_generation = 9;
  metadata.row_count = kRows;
  format::FieldMetadata info;
  info.id[0] = 2;
  info.incarnation[0] = 100;
  info.name = "text_0";
  info.present_count = kRows;
  info.scoring_document_count = kRows;
  info.total_tokens = total_tokens;
  auto writer = FtsFieldWriter::Create(kRows, info, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t d = 0; d < kRows; ++d) {
    ASSERT_TRUE((*writer)->add_document(d, true, doc_lens[d]).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  for (const auto &[name, docs] :
       std::vector<std::pair<std::string, const std::vector<uint32_t> *>>{
           {"a", &a_docs}, {"b", &b_docs}}) {
    ASSERT_TRUE((*writer)->begin_term(name).ok());
    for (uint32_t d : *docs) {
      bool emitted = false;
      ASSERT_TRUE((*writer)
                      ->add_posting(d, 1u,
                                    [&]() -> Result<std::optional<uint32_t>> {
                                      if (emitted) {
                                        return std::optional<uint32_t>{};
                                      }
                                      emitted = true;
                                      return std::optional<uint32_t>{0u};
                                    })
                      .ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  }
  auto completed = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(completed);
  metadata.fields.push_back(*completed);
  ASSERT_TRUE((*container)->finish(metadata).ok());

  rewrite("field.0.doclen", [](std::string *bytes) {
    const size_t offset = format::DocLengthLayout::kHeaderBytes + 768;
    ASSERT_LT(offset, bytes->size());
    (*bytes)[offset] = 0;  // Corrupt middle-block doc 768 while valid CRC.
  });

  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    ast.children.push_back(std::make_unique<TermNode>("a"));
    auto b_node = std::make_unique<TermNode>("b");
    b_node->boost = 10.0f;
    ast.children.push_back(std::move(b_node));
    FtsQueryParams params;
    params.topk = 1028u;
    auto actual = query.search(ast, params);
    ASSERT_FALSE(actual) << "mmap=" << mmap;
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, actual.error().code());
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, (*field)->verify(workspace_).code());
  }
}

TEST_F(FtsFieldTest, OrTopKMatchesBatchBitExactWithBoostedTwoTerms) {
  // Exercises AddWeightedNorm non-FMA rounding: two packed terms hitting 256
  // shared rows with boosts 1.0f and 2.0f must match CreateBatchDisjunction
  // bit-for-bit on every row (including when compiled with -march=haswell).
  build({{"a", 256, 1}, {"b", 256, 1}}, 1, 600);
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto field = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field);
    auto reader = OpenCustomFtsReader(*field);
    ASSERT_TRUE(reader);
    auto ra = (*reader)->lookup("a");
    auto rb = (*reader)->lookup("b");
    ASSERT_TRUE(ra && *ra && rb && *rb);

    auto iter =
        CreateBatchDisjunction({{*ra, 1.0f}, {*rb, 2.0f}}, (*reader)->scorer());
    ASSERT_TRUE(iter && *iter);
    FtsTopK expected_topk(256u);
    while (true) {
      const uint32_t doc = (*iter)->next_doc();
      if (doc == DocIterator::NO_MORE_DOCS) {
        break;
      }
      expected_topk.add(doc, (*iter)->score());
    }
    ASSERT_TRUE((*iter)->status().ok());
    const auto expected = expected_topk.drain();
    ASSERT_EQ(256u, expected.size());

    FtsColumnIndexer query;
    ASSERT_TRUE(query.open_reader(*field));
    OrNode ast;
    auto a_node = std::make_unique<TermNode>("a");
    a_node->boost = 1.0f;
    auto b_node = std::make_unique<TermNode>("b");
    b_node->boost = 2.0f;
    ast.children.push_back(std::move(a_node));
    ast.children.push_back(std::move(b_node));

    for (int pass = 0; pass < 2; ++pass) {
      FtsQueryParams params;
      params.topk = 256u;
      auto actual = query.search(ast, params);
      ASSERT_TRUE(actual);
      ASSERT_EQ(expected.size(), actual->size());
      for (size_t i = 0; i < expected.size(); ++i) {
        uint32_t exp_bits = 0, act_bits = 0;
        std::memcpy(&exp_bits, &expected[i].score, sizeof(exp_bits));
        std::memcpy(&act_bits, &(*actual)[i].score, sizeof(act_bits));
        EXPECT_EQ(expected[i].doc_id, (*actual)[i].doc_id)
            << "mmap=" << mmap << " pass=" << pass << " i=" << i;
        EXPECT_EQ(exp_bits, act_bits)
            << "mmap=" << mmap << " pass=" << pass << " i=" << i;
      }
    }
  }
}

TEST_F(FtsFieldTest, PositionSubblockBoundaryAndMalformedDirectory) {
  build({{"a", 1, 128}, {"b", 1, 129}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    ASSERT_TRUE((*reader)->verify(workspace_).ok());
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    ASSERT_TRUE((*cursor)->next());
    auto positions = (*cursor)->positions();
    ASSERT_TRUE(positions);
    auto last = (*positions)->seek_ge(63);
    ASSERT_TRUE(last);
    ASSERT_TRUE(last->has_value());
    EXPECT_EQ(**last, 63u);
    auto duplicate = (*positions)->next();
    ASSERT_TRUE(duplicate);
    ASSERT_TRUE(duplicate->has_value());
    EXPECT_EQ(**duplicate, 63u);
    auto eof = (*positions)->next();
    ASSERT_TRUE(eof);
    EXPECT_FALSE(eof->has_value());
  }
  rewrite("field.0.position_index", [](std::string *bytes) {
    ASSERT_EQ(bytes->size(), 64u);
    // First long-position subblock claims a count inconsistent with TF.
    bytes->replace(8, 4, 4, '\0');
  });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    EXPECT_EQ((*reader)->verify(workspace_).code(), StatusCode::INTERNAL_ERROR);
  }
}

TEST_F(FtsFieldTest, DocumentTotalsSurvivePageChangesAndTermRestarts) {
  constexpr uint32_t rows = 2097153;
  const std::array<uint32_t, 6> docs{0, 511, 512, 1048575, 1048576, rows - 1};
  // Revisit dirty pages in a later term, including an exact boundary and a
  // one-row tail. Missing and present-empty rows must retain their identity.
  // Rows 0, 1048576 and 2097152 collide with either a 4 or 8 MiB cache,
  // forcing writeback and reload while another dirty page remains resident
  // until finish().
  for (int invalid : {0, 1, 2}) {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    format::FieldMetadata field;
    field.id[0] = 1;
    field.incarnation[0] = 2;
    field.name = "text";
    field.present_count = field.scoring_document_count = rows - 1;
    field.total_tokens = docs.size() * 2;
    auto writer = FtsFieldWriter::Create(rows, field, {}, workspace_);
    ASSERT_TRUE(writer);
    for (uint32_t row = 0; row < rows; ++row) {
      const bool populated =
          std::find(docs.begin(), docs.end(), row) != docs.end();
      ASSERT_TRUE(
          (*writer)->add_document(row, row != 2, populated ? 2 : 0).ok());
    }
    ASSERT_TRUE((*writer)->finish_documents().ok());
    for (const auto *term : {"a", "b"}) {
      ASSERT_TRUE((*writer)->begin_term(term).ok());
      for (uint32_t doc : docs) {
        if (invalid == 1 && term[0] == 'b' && doc == docs.back()) {
          continue;
        }
        const uint32_t tf = invalid == 2 && term[0] == 'b' ? 2 : 1;
        uint32_t emitted = 0;
        auto status = (*writer)->add_posting(
            doc, tf, [&]() -> Result<std::optional<uint32_t>> {
              if (emitted == tf) {
                return std::optional<uint32_t>{};
              }
              return std::optional<uint32_t>{emitted++};
            });
        if (invalid == 2 && term[0] == 'b') {
          EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code());
          break;
        }
        ASSERT_TRUE(status.ok());
      }
      auto status = (*writer)->end_term();
      if (invalid == 2 && term[0] == 'b') {
        EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code());
      } else {
        ASSERT_TRUE(status.ok());
      }
    }
    auto completed = (*writer)->finish(container->get(), 0);
    if (invalid != 0) {
      ASSERT_FALSE(completed);
      EXPECT_EQ(StatusCode::INVALID_ARGUMENT, completed.error().code());
      continue;
    }
    ASSERT_TRUE(completed);
    format::Metadata metadata;
    metadata.base_id[0] = 1;
    metadata.base_generation = 1;
    metadata.row_count = rows;
    metadata.fields.push_back(*completed);
    ASSERT_TRUE((*container)->finish(metadata).ok());
    for (bool mmap : {false, true}) {
      auto file = FtsContainerReader::Open(path_, mmap);
      ASSERT_TRUE(file);
      auto reader = FtsFieldReader::Open(*file, 0);
      ASSERT_TRUE(reader);
      ASSERT_TRUE((*reader)->verify(workspace_).ok());
      for (uint32_t doc : docs) {
        auto length = (*reader)->document(doc);
        ASSERT_TRUE(length);
        EXPECT_TRUE(length->present);
        EXPECT_EQ(2u, length->length);
      }
      auto missing = (*reader)->document(2);
      auto empty = (*reader)->document(3);
      ASSERT_TRUE(missing);
      ASSERT_TRUE(empty);
      EXPECT_FALSE(missing->present);
      EXPECT_TRUE(empty->present);
      EXPECT_EQ(0u, empty->length);
    }
  }
}

using FtsFieldWriterTest = FtsWorkspaceTest;

TEST_F(FtsFieldWriterTest, DocumentStateKeepsPresenceAndFullUint32Range) {
  FtsBuildDocumentState missing{0, UINT32_MAX};
  EXPECT_FALSE(missing.present());
  EXPECT_TRUE(missing.complete());
  EXPECT_FALSE(missing.add_tf(1));
  EXPECT_EQ(UINT32_MAX, missing.accumulated);

  FtsBuildDocumentState empty{0, 0};
  EXPECT_TRUE(empty.present());
  EXPECT_TRUE(empty.complete());
  EXPECT_FALSE(empty.add_tf(1));

  FtsBuildDocumentState maximum{UINT32_MAX, 0};
  EXPECT_TRUE(maximum.present());
  EXPECT_FALSE(maximum.complete());
  ASSERT_TRUE(maximum.add_tf(UINT32_MAX - 1));
  EXPECT_FALSE(maximum.complete());
  EXPECT_FALSE(maximum.add_tf(2));
  EXPECT_EQ(UINT32_MAX - 1, maximum.accumulated);
  ASSERT_TRUE(maximum.add_tf(1));
  EXPECT_TRUE(maximum.present());
  EXPECT_TRUE(maximum.complete());
  EXPECT_FALSE(maximum.add_tf(1));
  EXPECT_EQ(UINT32_MAX, maximum.accumulated);

  FtsBuildDocumentState inconsistent{0, 1};
  EXPECT_FALSE(inconsistent.complete());
}

TEST_F(FtsFieldWriterTest, MaximumLengthAndTokenTotalAreNotTruncated) {
  for (uint32_t length : {UINT32_MAX - 1, UINT32_MAX}) {
    format::FieldMetadata field;
    field.present_count = field.scoring_document_count = 2;
    field.total_tokens = uint64_t{length} * 2;
    auto writer = FtsFieldWriter::Create(2, field, {}, workspace_);
    ASSERT_TRUE(writer);
    ASSERT_TRUE((*writer)->add_document(0, true, length).ok());
    ASSERT_TRUE((*writer)->add_document(1, true, length).ok());
    ASSERT_TRUE((*writer)->finish_documents().ok());
    ASSERT_TRUE((*writer)->begin_term("a").ok());
    bool called = false;
    // A source error stops immediately after the real row decoding and TF
    // check; no billions-of-positions fixture is needed for this boundary.
    auto status = (*writer)->add_posting(
        0, UINT32_MAX, [&]() -> Result<std::optional<uint32_t>> {
          called = true;
          return tl::make_unexpected(
              Status{StatusCode::UNAVAILABLE, "injected source failure"});
        });
    EXPECT_EQ(length == UINT32_MAX, called);
    EXPECT_EQ(length == UINT32_MAX ? StatusCode::UNAVAILABLE
                                   : StatusCode::INVALID_ARGUMENT,
              status.code());
  }
}

TEST_F(FtsFieldWriterTest, SourceErrorsAndInconsistentTotalsPreventFinish) {
  format::FieldMetadata field;
  field.present_count = field.scoring_document_count = 1;
  field.total_tokens = 2;
  auto writer = FtsFieldWriter::Create(1, field, {}, workspace_);
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->add_document(0, true, 1).ok());
  EXPECT_EQ((*writer)->finish_documents().code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ((*writer)->begin_term("a").code(), StatusCode::INVALID_ARGUMENT);
  writer = FtsFieldWriter::Create(1, field, {}, workspace_);
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->add_document(0, true, 2).ok());
  ASSERT_TRUE((*writer)->finish_documents().ok());
  ASSERT_TRUE((*writer)->begin_term("a").ok());
  EXPECT_EQ((*writer)
                ->add_posting(0, 2,
                              []() -> Result<std::optional<uint32_t>> {
                                return tl::make_unexpected(Status(
                                    StatusCode::UNAVAILABLE, "source failed"));
                              })
                .code(),
            StatusCode::UNAVAILABLE);
  EXPECT_EQ((*writer)->end_term().code(), StatusCode::UNAVAILABLE);
}

TEST_F(FtsFieldTest, TopKTieBreakPrefersSmallerDocIdAndVarintBoundExhausts) {
  // Equal scores must evict larger doc_id first and drain in ascending doc_id.
  FtsTopK topk(2);
  topk.add(10, 5.0f);
  topk.add(20, 5.0f);
  topk.add(30, 6.0f);
  auto results = topk.drain();
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ(30u, results[0].doc_id);
  EXPECT_EQ(10u, results[1].doc_id);

  FtsTopK tied(3);
  tied.add(2, 4.0f);
  tied.add(5, 4.0f);
  tied.add(9, 4.0f);
  results = tied.drain();
  ASSERT_EQ(3u, results.size());
  EXPECT_EQ(2u, results[0].doc_id);
  EXPECT_EQ(5u, results[1].doc_id);
  EXPECT_EQ(9u, results[2].doc_id);

  // An exhausted kVarint term must report a zero bound past its last document.
  build({{"a", 10, 1}});
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("a");
    ASSERT_TRUE(term);
    ASSERT_EQ(format::PostingTag::kVarint, term->metadata().posting_tag);
    auto cursor = (*reader)->postings(*term);
    ASSERT_TRUE(cursor);
    auto first = (*cursor)->next();
    ASSERT_TRUE(first && first->has_value());
    const uint32_t last_doc = (*cursor)->block_last_doc();
    auto in_range = (*cursor)->bound(last_doc);
    ASSERT_TRUE(in_range);
    EXPECT_GT(in_range->score, 0.0f);
    EXPECT_EQ(last_doc, in_range->last_doc);
    auto past_end = (*cursor)->bound(last_doc + 1);
    ASSERT_TRUE(past_end);
    EXPECT_EQ(0.0f, past_end->score);
    EXPECT_EQ(UINT32_MAX, past_end->last_doc);
  }
}

TEST_F(FtsFieldTest, FilteredOrAndTermTopKMatchBatchAcrossModes) {
  struct ModFilter final : public IndexFilter {
    ModFilter(uint64_t mod, bool delete_mode)
        : mod_(mod), delete_mode_(delete_mode) {}
    bool is_filtered(uint64_t id) const override {
      const bool hit = (id % mod_) == 0;
      return delete_mode_ ? hit : !hit;
    }
    uint64_t mod_;
    bool delete_mode_;
  };
  // Build enough rows across multiple windows (including both u8 and u16 doclen
  // layouts) to exercise single-term, sparse OR, multi-essential, and NE paths.
  for (uint32_t extra_len : {0u, 300u}) {
    constexpr uint32_t kRows = 6000;
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    format::FieldMetadata field;
    field.id[0] = 1;
    field.incarnation[0] = 1;
    field.dictionary_generation = 1;
    field.name = "text";
    field.present_count = field.scoring_document_count = kRows;
    std::vector<uint32_t> lengths(kRows, 0);
    std::vector<
        std::pair<std::string, std::vector<std::pair<uint32_t, uint32_t>>>>
        postings = {{"alpha", {}},
                    {"beta", {}},
                    {"gamma", {}},
                    {"rare", {}},
                    {"rare2", {}}};
    for (uint32_t doc = 0; doc < kRows; ++doc) {
      if (doc % 2 == 0) {
        const uint32_t tf = 1 + (doc % 3);
        postings[0].second.emplace_back(doc, tf);
        lengths[doc] += tf;
      }
      if (doc % 3 == 0) {
        const uint32_t tf = 1 + (doc % 2);
        postings[1].second.emplace_back(doc, tf);
        lengths[doc] += tf;
      }
      if (doc % 5 == 0) {
        postings[2].second.emplace_back(doc, 1u);
        lengths[doc] += 1u;
      }
      if (doc == 17 || doc == 4200) {
        postings[3].second.emplace_back(doc, 1u);
        lengths[doc] += 1u;
      }
      if (doc == 20 || doc == 4200 || doc == 4210) {
        postings[4].second.emplace_back(doc, 2u);
        lengths[doc] += 2u;
      }
      lengths[doc] += extra_len + 1u;
      field.total_tokens += lengths[doc];
    }
    if (extra_len > 0) {
      postings.push_back({"pad", {}});
      for (uint32_t doc = 0; doc < kRows; ++doc) {
        postings.back().second.emplace_back(doc, extra_len + 1u);
      }
    } else {
      postings.push_back({"pad", {}});
      for (uint32_t doc = 0; doc < kRows; ++doc) {
        postings.back().second.emplace_back(doc, 1u);
      }
    }
    std::sort(postings.begin(), postings.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    auto writer = FtsFieldWriter::Create(kRows, field, {}, workspace_);
    ASSERT_TRUE(writer);
    for (uint32_t doc = 0; doc < kRows; ++doc) {
      ASSERT_TRUE((*writer)->add_document(doc, true, lengths[doc]).ok());
    }
    ASSERT_TRUE((*writer)->finish_documents().ok());
    for (const auto &[term, list] : postings) {
      ASSERT_TRUE((*writer)->begin_term(term).ok());
      for (const auto &[doc, tf] : list) {
        std::vector<uint32_t> pos(tf);
        for (uint32_t p = 0; p < tf; ++p) {
          pos[p] = p;
        }
        ASSERT_TRUE((*writer)->add_posting(doc, pos.data(), tf).ok());
      }
      ASSERT_TRUE((*writer)->end_term().ok());
    }
    auto written = (*writer)->finish(container->get(), 0);
    ASSERT_TRUE(written);
    format::Metadata meta;
    meta.base_id[0] = 1;
    meta.base_generation = 1;
    meta.row_count = kRows;
    meta.layout_granule = 4096;
    meta.fields.push_back(*written);
    ASSERT_TRUE((*container)->finish(meta).ok());

    for (bool delete_mode : {false, true}) {
      ModFilter filter(10, delete_mode);  // Allow 10% or delete 10% of rows.
      for (bool mmap : {false, true}) {
        auto file = FtsContainerReader::Open(path_, mmap);
        ASSERT_TRUE(file);
        auto reader = FtsFieldReader::Open(*file, 0);
        ASSERT_TRUE(reader);
        auto seg = OpenCustomFtsReader(*reader);
        ASSERT_TRUE(seg);
        const auto stats = (*seg)->scorer()->stats();
        const auto params = (*reader)->scoring_params();

        // Compare single-term, sparse OR (total DF <= 256), and multi-term
        // filtered OR against exact scan.
        for (const auto &terms_list :
             std::vector<std::vector<std::pair<std::string, float>>>{
                 {{"alpha", 1.0f}},
                 {{"rare", 1.0f}, {"rare2", 1.5f}},
                 {{"alpha", 1.0f}, {"beta", 1.5f}, {"gamma", 2.0f}},
                 {{"rare", 1.0f}, {"gamma", 1.0f}}}) {
          std::vector<FtsDictionaryEntry> entries;
          std::vector<std::pair<const FtsDictionaryEntry *, float>> or_terms;
          entries.reserve(terms_list.size());
          for (const auto &[name, boost] : terms_list) {
            auto entry = (*reader)->lookup(name);
            ASSERT_TRUE(entry);
            entries.push_back(std::move(*entry));
          }
          for (size_t i = 0; i < terms_list.size(); ++i) {
            or_terms.emplace_back(&entries[i], terms_list[i].second);
          }

          // Reference via BatchDisjunctionIterator so FP32 evaluation matches
          // production batch scoring across compilers/targets (no test-side
          // FMA contraction across clause additions).
          std::vector<std::pair<FtsReadTerm::Ptr, float>> batch_terms;
          batch_terms.reserve(terms_list.size());
          for (const auto &[name, boost] : terms_list) {
            auto term = (*seg)->lookup(name);
            ASSERT_TRUE(term && *term);
            batch_terms.emplace_back(std::move(*term), boost);
          }
          auto batch_iter =
              CreateBatchDisjunction(std::move(batch_terms), (*seg)->scorer());
          ASSERT_TRUE(batch_iter.has_value()) << batch_iter.error().message();
          ASSERT_NE(nullptr, *batch_iter);
          FtsTopK expected_topk(25, &filter);
          while (true) {
            const uint32_t doc = (*batch_iter)->next_doc();
            if (doc == DocIterator::NO_MORE_DOCS) {
              break;
            }
            expected_topk.add(doc, (*batch_iter)->score());
          }
          ASSERT_TRUE((*batch_iter)->status().ok());
          const auto expected = expected_topk.drain();

          FtsTopK actual_topk(25, &filter);
          ASSERT_TRUE(
              (*reader)
                  ->collect_or_topk(or_terms, stats, params, actual_topk)
                  .ok());
          const auto actual = actual_topk.drain();
          ASSERT_EQ(expected.size(), actual.size());
          for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_FALSE(filter.is_filtered(actual[i].doc_id));
            EXPECT_EQ(expected[i].doc_id, actual[i].doc_id);
            uint32_t eb = 0, ab = 0;
            std::memcpy(&eb, &expected[i].score, 4);
            std::memcpy(&ab, &actual[i].score, 4);
            EXPECT_EQ(eb, ab);
          }
        }
      }
    }
  }
}

TEST_F(FtsFieldTest, RawPositionsAndMergeRejectCorruptInlineMultiTfPositions) {
  build({{"solo", 1, 3}}, 1, 4);
  rewrite("field.0.positions", [](std::string *bytes) {
    ASSERT_GE(bytes->size(), 3u);
    // Replace valid 3-byte deltas with a non-canonical varint so decoding must
    // reject the payload even though container CRCs remain valid.
    bytes->replace(0, 3, std::string("\x81\x00\x01", 3));
  });

  const std::string merged_path = path_ + ".merged";
  AILEGO_DEFER([&] { std::filesystem::remove(merged_path); });
  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto entry = (*reader)->lookup("solo");
    ASSERT_TRUE(entry);
    ASSERT_EQ(format::PostingTag::kInline, entry->metadata().posting_tag);
    ASSERT_EQ(3u, entry->metadata().inline_tf);

    auto cursor = (*reader)->postings(*entry);
    ASSERT_TRUE(cursor);
    auto hit = (*cursor)->next();
    ASSERT_TRUE(hit);
    ASSERT_TRUE(hit->has_value());
    std::string_view encoded;
    uint32_t single = 0;
    EXPECT_EQ(StatusCode::INTERNAL_ERROR,
              (*cursor)->raw_positions(true, &encoded, &single).code());

    auto source = OpenCustomFtsFieldSource(*reader);
    ASSERT_TRUE(source);
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(merged_path));
    auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(container);
    roaring::Roaring deleted;
    auto merged =
        MergeFtsField({*source}, deleted, FtsMergePolicy::kCoalesceRuns,
                      (*reader)->metadata(), container->get(), 0);
    ASSERT_FALSE(merged);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, merged.error().code());
  }
}

TEST_F(FtsFieldTest, ReplayWorkspaceRefusalAndWideOrMatchBatchBitExact) {
  constexpr uint32_t kRows = 6000;
  constexpr size_t kWideTerms = 40;
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::FieldMetadata field;
  field.id[0] = 1;
  field.incarnation[0] = 1;
  field.dictionary_generation = 1;
  field.name = "text";
  field.present_count = field.scoring_document_count = kRows;

  std::vector<uint32_t> lengths(kRows, 1u);
  std::vector<
      std::pair<std::string, std::vector<std::pair<uint32_t, uint32_t>>>>
      postings;
  postings.reserve(kWideTerms + 1);
  // Build 40 terms with varied frequencies and TFs across multiple windows so
  // both 6-term replay-refusal queries (w_ess_begin != 0 && win_count > 2) and
  // 40-term wide OR queries exercise block pruning and non-trivial FP32 sums.
  for (size_t t = 0; t < kWideTerms; ++t) {
    char name[16];
    std::snprintf(name, sizeof(name), "term_%02zu", t);
    postings.push_back({name, {}});
    const uint32_t stride = static_cast<uint32_t>(2 + (t % 11));
    const uint32_t phase = static_cast<uint32_t>(t % stride);
    for (uint32_t doc = phase; doc < kRows; doc += stride) {
      const uint32_t tf = 1u + ((doc + static_cast<uint32_t>(t)) % 3u);
      postings.back().second.emplace_back(doc, tf);
      lengths[doc] += tf;
    }
  }
  postings.push_back({"pad", {}});
  for (uint32_t doc = 0; doc < kRows; ++doc) {
    postings.back().second.emplace_back(doc, 1u);
    field.total_tokens += lengths[doc];
  }
  std::sort(postings.begin(), postings.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  auto writer = FtsFieldWriter::Create(kRows, field, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t doc = 0; doc < kRows; ++doc) {
    ASSERT_TRUE((*writer)->add_document(doc, true, lengths[doc]).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  for (const auto &[term, list] : postings) {
    ASSERT_TRUE((*writer)->begin_term(term).ok());
    for (const auto &[doc, tf] : list) {
      std::vector<uint32_t> pos(tf);
      for (uint32_t p = 0; p < tf; ++p) {
        pos[p] = p;
      }
      ASSERT_TRUE((*writer)->add_posting(doc, pos.data(), tf).ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  }
  auto written = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(written);
  format::Metadata meta;
  meta.base_id[0] = 1;
  meta.base_generation = 1;
  meta.row_count = kRows;
  meta.layout_granule = 4096;
  meta.fields.push_back(*written);
  ASSERT_TRUE((*container)->finish(meta).ok());

  const std::vector<std::pair<std::string, float>> replay_query = {
      {"term_00", 0.15f}, {"term_01", 0.35f}, {"term_02", 0.85f},
      {"term_03", 2.75f}, {"term_04", 5.50f}, {"term_05", 11.25f},
  };
  std::vector<std::pair<std::string, float>> wide_query;
  wide_query.reserve(kWideTerms);
  for (size_t t = 0; t < kWideTerms; ++t) {
    char name[16];
    std::snprintf(name, sizeof(name), "term_%02zu", t);
    wide_query.emplace_back(name, 0.25f + 0.37f * static_cast<float>(t));
  }

  for (bool mmap : {false, true}) {
    auto file = FtsContainerReader::Open(path_, mmap, 4 * 1024 * 1024);
    ASSERT_TRUE(file);
    auto reader = FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(reader);
    auto seg = OpenCustomFtsReader(*reader);
    ASSERT_TRUE(seg);
    const auto stats = (*seg)->scorer()->stats();
    const auto params = (*reader)->scoring_params();

    auto check_exact =
        [&](const std::vector<std::pair<std::string, float>> &terms_list,
            uint32_t topk_limit, bool force_replay_refusal) {
          std::vector<FtsDictionaryEntry> entries;
          std::vector<std::pair<const FtsDictionaryEntry *, float>> or_terms;
          entries.reserve(terms_list.size());
          for (const auto &[name, boost] : terms_list) {
            auto entry = (*reader)->lookup(name);
            ASSERT_TRUE(entry);
            entries.push_back(std::move(*entry));
          }
          for (size_t i = 0; i < terms_list.size(); ++i) {
            or_terms.emplace_back(&entries[i], terms_list[i].second);
          }

          std::vector<std::pair<FtsReadTerm::Ptr, float>> batch_terms;
          batch_terms.reserve(terms_list.size());
          for (const auto &[name, boost] : terms_list) {
            auto term = (*seg)->lookup(name);
            ASSERT_TRUE(term && *term);
            batch_terms.emplace_back(std::move(*term), boost);
          }
          auto batch_iter =
              CreateBatchDisjunction(std::move(batch_terms), (*seg)->scorer());
          ASSERT_TRUE(batch_iter.has_value()) << batch_iter.error().message();
          ASSERT_NE(nullptr, *batch_iter);
          FtsTopK expected_topk(topk_limit);
          while (true) {
            const uint32_t doc = (*batch_iter)->next_doc();
            if (doc == DocIterator::NO_MORE_DOCS) {
              break;
            }
            expected_topk.add(doc, (*batch_iter)->score());
          }
          ASSERT_TRUE((*batch_iter)->status().ok());
          const auto expected = expected_topk.drain();
          ASSERT_EQ(topk_limit, expected.size());

          // Optionally exhaust MemoryLimitPool so OrRunner::enable_replay()
          // must refuse its optional replay buffer and fall back to ordered
          // batch scoring.
          using Allocation = ailego::MemoryLimitPool::PendingAllocation;
          auto &pool = ailego::MemoryLimitPool::get_instance();
          Allocation blocker(pool, Allocation::Kind::kExternal);
          if (force_replay_refusal) {
            const size_t replay_bytes =
                terms_list.size() * 4096u * sizeof(float);
            constexpr size_t kPageHeadroom = 64u * 1024u;
            ASSERT_GT(replay_bytes, kPageHeadroom);
            const size_t available = pool.capacity() > pool.used()
                                         ? pool.capacity() - pool.used()
                                         : 0;
            if (available > kPageHeadroom) {
              ASSERT_TRUE(blocker.reserve(available - kPageHeadroom));
            }
            Allocation probe(pool, Allocation::Kind::kExternal);
            ASSERT_FALSE(probe.reserve(replay_bytes));
          }

          FtsTopK actual_topk(topk_limit);
          ASSERT_TRUE(
              (*reader)
                  ->collect_or_topk(or_terms, stats, params, actual_topk)
                  .ok());
          const auto actual = actual_topk.drain();
          ASSERT_EQ(expected.size(), actual.size());
          for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(expected[i].doc_id, actual[i].doc_id);
            uint32_t eb = 0, ab = 0;
            std::memcpy(&eb, &expected[i].score, 4);
            std::memcpy(&ab, &actual[i].score, 4);
            EXPECT_EQ(eb, ab);
          }
        };

    check_exact(replay_query, 15, /*force_replay_refusal=*/false);
    check_exact(replay_query, 15, /*force_replay_refusal=*/true);
    check_exact(wide_query, 20, /*force_replay_refusal=*/false);
  }
}

TEST_F(FtsFieldTest, MergeFtsFieldHonorsCooperativeCancellationAcrossPhases) {
  constexpr uint32_t kRows = 5000;
  constexpr uint32_t kTerms = 300;
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path_));
  auto container = FtsContainerWriter::Create(dumper, 4096, workspace_);
  ASSERT_TRUE(container);
  format::FieldMetadata field;
  field.id[0] = 1;
  field.incarnation[0] = 1;
  field.dictionary_generation = 1;
  field.name = "text";
  field.present_count = field.scoring_document_count = kRows;

  std::vector<uint32_t> lengths(kRows, 0);
  std::vector<
      std::pair<std::string, std::vector<std::pair<uint32_t, uint32_t>>>>
      postings;
  postings.push_back({"common", {}});
  for (uint32_t doc = 0; doc < kRows; ++doc) {
    postings.back().second.emplace_back(doc, 1u);
    lengths[doc] += 1u;
  }
  for (uint32_t t = 0; t < kTerms; ++t) {
    char name[16];
    std::snprintf(name, sizeof(name), "t_%03u", t);
    postings.push_back({name, {{t, 1u}}});
    lengths[t] += 1u;
  }
  for (uint32_t doc = 0; doc < kRows; ++doc) {
    field.total_tokens += lengths[doc];
  }
  std::sort(postings.begin(), postings.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  auto writer = FtsFieldWriter::Create(kRows, field, {}, workspace_);
  ASSERT_TRUE(writer);
  for (uint32_t doc = 0; doc < kRows; ++doc) {
    ASSERT_TRUE((*writer)->add_document(doc, true, lengths[doc]).ok());
  }
  ASSERT_TRUE((*writer)->finish_documents().ok());
  for (const auto &[term, list] : postings) {
    ASSERT_TRUE((*writer)->begin_term(term).ok());
    const uint32_t pos = 0;
    for (const auto &[doc, tf] : list) {
      ASSERT_TRUE((*writer)->add_posting(doc, &pos, tf).ok());
    }
    ASSERT_TRUE((*writer)->end_term().ok());
  }
  auto written = (*writer)->finish(container->get(), 0);
  ASSERT_TRUE(written);
  format::Metadata meta;
  meta.base_id[0] = 1;
  meta.base_generation = 1;
  meta.row_count = kRows;
  meta.layout_granule = 4096;
  meta.fields.push_back(*written);
  ASSERT_TRUE((*container)->finish(meta).ok());

  auto file = FtsContainerReader::Open(path_, true);
  ASSERT_TRUE(file);
  auto reader = FtsFieldReader::Open(*file, 0);
  ASSERT_TRUE(reader);
  auto base_source = OpenCustomFtsFieldSource(*reader);
  ASSERT_TRUE(base_source);

  enum class CancelPhase { kDocScan, kTermMerge, kPostingCopy };
  struct CancellingPosting final : public FtsReadPosting {
    FtsReadPosting::Ptr inner;
    std::atomic<bool> *stop;
    size_t *posting_reads;
    bool trigger;
    Result<uint32_t> next() override {
      if (++(*posting_reads) == 100 && trigger) {
        stop->store(true, std::memory_order_relaxed);
      }
      return inner->next();
    }
    Result<uint32_t> advance(uint32_t target) override {
      return inner->advance(target);
    }
    Result<FtsReadPayload> payload() override {
      return inner->payload();
    }
    Result<MergePayload> merge_payload() override {
      return inner->merge_payload();
    }
    Result<FtsReadPosition::Ptr> current_positions(
        const FtsReadTerm &term, uint32_t doc, bool retain_windows) override {
      return inner->current_positions(term, doc, retain_windows);
    }
    Result<RawPositions> current_raw_positions(const FtsReadTerm &term,
                                               uint32_t doc,
                                               bool retain_windows) override {
      return inner->current_raw_positions(term, doc, retain_windows);
    }
    Result<Bound> bound(uint32_t target, float boost) override {
      return inner->bound(target, boost);
    }
  };
  struct CancellingTerm final : public FtsReadTerm {
    FtsReadTerm::Ptr inner;
    std::atomic<bool> *stop;
    size_t *posting_reads;
    bool trigger;
    uint64_t df() const override {
      return inner->df();
    }
    float max_score(float boost) const override {
      return inner->max_score(boost);
    }
    Result<FtsReadPosting::Ptr> postings() const override {
      auto p = inner->postings();
      if (!p) {
        return p;
      }
      auto wrapped = std::make_unique<CancellingPosting>();
      wrapped->inner = std::move(*p);
      wrapped->stop = stop;
      wrapped->posting_reads = posting_reads;
      wrapped->trigger = trigger;
      return FtsReadPosting::Ptr(std::move(wrapped));
    }
    Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
      return inner->positions(doc);
    }
  };
  struct CancellingTerms final : public FtsSourceTerms {
    FtsSourceTerms::Ptr inner;
    CancelPhase phase;
    std::atomic<bool> *stop;
    size_t *term_reads;
    size_t *posting_reads;
    Result<std::optional<FtsSourceTerm>> next() override {
      auto item = inner->next();
      if (!item || !item->has_value()) {
        return item;
      }
      if (++(*term_reads) == 10 && phase == CancelPhase::kTermMerge) {
        stop->store(true, std::memory_order_relaxed);
      }
      if (phase == CancelPhase::kPostingCopy && (*item)->key == "common") {
        auto wrapped = std::make_shared<CancellingTerm>();
        wrapped->inner = std::move((*item)->reader);
        wrapped->stop = stop;
        wrapped->posting_reads = posting_reads;
        wrapped->trigger = true;
        (*item)->reader = std::move(wrapped);
      }
      return item;
    }
  };
  struct CancellingSource final : public FtsFieldSource {
    FtsFieldSource::Ptr inner;
    CancelPhase phase;
    std::atomic<bool> *stop;
    size_t *doc_reads;
    size_t *term_reads;
    size_t *posting_reads;
    const FtsSourceStatistics &statistics() const override {
      return inner->statistics();
    }
    const format::FieldMetadata &metadata() const override {
      return inner->metadata();
    }
    uint64_t term_workspace_limit() const override {
      return inner->term_workspace_limit();
    }
    Result<FtsDocumentLength> document(uint32_t row) override {
      if (++(*doc_reads) == 100 && phase == CancelPhase::kDocScan) {
        stop->store(true, std::memory_order_relaxed);
      }
      return inner->document(row);
    }
    Result<FtsSourceTerms::Ptr> terms() const override {
      auto t = inner->terms();
      if (!t) {
        return t;
      }
      auto wrapped = std::make_unique<CancellingTerms>();
      wrapped->inner = std::move(*t);
      wrapped->phase = phase;
      wrapped->stop = stop;
      wrapped->term_reads = term_reads;
      wrapped->posting_reads = posting_reads;
      return FtsSourceTerms::Ptr(std::move(wrapped));
    }
  };

  for (CancelPhase phase : {CancelPhase::kDocScan, CancelPhase::kTermMerge,
                            CancelPhase::kPostingCopy}) {
    std::atomic<bool> stop{false};
    size_t doc_reads = 0;
    size_t term_reads = 0;
    size_t posting_reads = 0;
    auto wrapped = std::make_shared<CancellingSource>();
    wrapped->inner = *base_source;
    wrapped->phase = phase;
    wrapped->stop = &stop;
    wrapped->doc_reads = &doc_reads;
    wrapped->term_reads = &term_reads;
    wrapped->posting_reads = &posting_reads;

    const std::string out_path = path_ + ".cancel";
    AILEGO_DEFER([&] { std::filesystem::remove(out_path); });
    auto out_dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, out_dumper->create(out_path));
    auto out_container =
        FtsContainerWriter::Create(out_dumper, 4096, workspace_);
    ASSERT_TRUE(out_container);
    roaring::Roaring deleted;
    auto merged = MergeFtsField({wrapped}, deleted, FtsMergePolicy::kCompact,
                                (*reader)->metadata(), out_container->get(), 0,
                                {}, &stop);
    ASSERT_FALSE(merged.has_value());
    EXPECT_EQ(StatusCode::CANCELLED, merged.error().code());
    if (phase == CancelPhase::kDocScan) {
      EXPECT_LT(doc_reads, kRows);
    } else if (phase == CancelPhase::kTermMerge) {
      EXPECT_LT(term_reads, kTerms);
    } else {
      EXPECT_LT(posting_reads, kRows);
    }
  }
}

}  // namespace
}  // namespace zvec::fts
