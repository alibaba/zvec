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

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <new>
#include <thread>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_encoder_pool.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/fts_column/fts_merge.h"
#include "db/index/column/fts_column/fts_mutable_snapshot.h"
#include "db/index/column/fts_column/fts_run.h"
#include "db/index/column/fts_column/fts_source.h"
#include "db/index/column/fts_column/fts_utils.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/fts_column/posting/bitpacked_posting_list.h"
#include "fts_workspace_test.h"

namespace zvec {
namespace {

TEST(FtsEncoderPoolTest, FullQueueWaitsForWorkerCapacity) {
  using namespace std::chrono_literals;
  auto pool = fts::FtsEncoderPool::Acquire();
  std::promise<void> release, filling;
  auto gate = release.get_future().share();
  std::vector<std::future<void>> jobs;
  auto producer = std::async(std::launch::async, [&] {
    // Even with both workers running, all 16 queue slots fill before job 19.
    for (unsigned i = 0; i < 19; ++i) {
      if (i == 16) {
        filling.set_value();
      }
      auto finished = std::make_shared<std::promise<void>>();
      jobs.push_back(finished->get_future());
      pool->submit([gate, finished] {
        gate.wait();
        finished->set_value();
      });
    }
  });
  filling.get_future().wait();
  EXPECT_EQ(std::future_status::timeout, producer.wait_for(50ms));
  release.set_value();
  producer.get();
  for (auto &job : jobs) {
    ASSERT_EQ(std::future_status::ready, job.wait_for(5s));
    EXPECT_NO_THROW(job.get());
  }
}

class FtsGenerationTest : public fts::FtsWorkspaceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(FtsWorkspaceTest::SetUp());
    ASSERT_EQ(0,
              ailego::MemoryLimitPool::get_instance().init(16 * 1024 * 1024));
    FileHelper::RemoveDirectory(path_);
    ASSERT_TRUE(FileHelper::CreateDirectory(path_));
    auto params = std::make_shared<FtsIndexParams>("whitespace");
    for (const char *name : {"title", "body"}) {
      fields_.push_back(
          std::make_shared<FieldSchema>(name, DataType::STRING, true, params));
    }
    source_ = FtsIndexer::CreateAndOpen(path_ + "/mutable", fields_, true);
    ASSERT_NE(nullptr, source_);
    ASSERT_TRUE(source_->insert("title", 0, "alpha alpha beta").ok());
    ASSERT_TRUE(source_->insert("title", 2, "beta").ok());
    ASSERT_TRUE(source_->insert("body", 0, "beta").ok());
    ASSERT_TRUE(source_->insert("body", 1, "").ok());
    ASSERT_TRUE(source_->insert("body", 2, "alpha beta").ok());
    ASSERT_TRUE(source_->flush().ok());
  }

  void TearDown() override {
    source_.reset();
    FileHelper::RemoveDirectory(path_);
  }

  void check_corrupt_run(bool mmap, unsigned count, const char *section);

  const std::string path_{"fts_generation.fixture"};
  FieldSchemaPtrList fields_;
  FtsIndexer::Ptr source_;

  FtsIndexer::CustomTarget target(bool mmap = false, uint32_t rows = 3) {
    return {
        path_,
        3,
        {7, BlockType::FTS_INDEX, 100, 100 + rows - 1, rows, {"title", "body"}},
        mmap};
  }
};

TEST_F(FtsGenerationTest, RunEncoderReturnsAllocationFailure) {
  auto run = fts::FtsRun::Write(
      path_, true, 1, 1, 0, 1,
      [](uint32_t) -> Result<fts::FtsRun::FieldSources> {
        throw std::bad_alloc{};
      },
      fts::FtsRetirementQueue::Create(),
      std::make_shared<fts::FtsReadBudget>(4u << 20));
  ASSERT_FALSE(run);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, run.error().code());
}

TEST_F(FtsGenerationTest, RunDiskChargeFollowsPinsAndFailedDeletion) {
  bool allow_remove = false;
  auto queue = fts::FtsRetirementQueue::Create([&](const std::string &) {
    return allow_remove ? Status::OK()
                        : Status::InternalError("injected unlink failure");
  });
  auto file = queue->track(path_ + "/retained.run", false, true);
  file->register_bytes(4096);
  file->register_bytes(4096);
  EXPECT_EQ(4096u, queue->uncheckpointed_bytes());
  file->preserve();
  EXPECT_EQ(0u, queue->uncheckpointed_bytes());
  auto reader = file;
  file->retire();
  file->retire();
  file.reset();
  EXPECT_EQ(4096u, queue->retired_bytes());
  EXPECT_EQ(0u, queue->pending());
  reader.reset();
  EXPECT_EQ(4096u, queue->retired_bytes());
  EXPECT_EQ(1u, queue->pending());
  EXPECT_EQ(0u, queue->retry());
  allow_remove = true;
  EXPECT_EQ(1u, queue->retry());
  EXPECT_EQ(0u, queue->retired_bytes());
}

TEST_F(FtsGenerationTest, LastReaderReturnsWhileWriterUnlinkIsBlocked) {
  using namespace std::chrono_literals;
  std::promise<void> started, resume;
  auto gate = resume.get_future().share();
  std::atomic<unsigned> attempts{0};
  auto queue = fts::FtsRetirementQueue::Create([&](const std::string &) {
    if (++attempts == 1) {
      started.set_value();
    }
    gate.wait();
    return Status::OK();
  });
  auto old = queue->track(path_ + "/old", false, true);
  auto reader = queue->track(path_ + "/pinned", false, false);
  reader->retire();
  auto writer =
      std::async(std::launch::async, [&, owner = std::move(old)]() mutable {
        owner.reset();
        queue->retry();
      });
  started.get_future().wait();
  auto read_done = std::async(
      std::launch::async, [pin = std::move(reader)]() mutable { pin.reset(); });
  EXPECT_EQ(std::future_status::ready, read_done.wait_for(5s));
  EXPECT_EQ(1u, attempts.load());
  resume.set_value();
  writer.get();
  read_done.get();
  EXPECT_EQ(1u, queue->retry());
  EXPECT_EQ(0u, queue->pending());
}

TEST_F(FtsGenerationTest, UnlinkReservesOnlyOverlappingPaths) {
  using namespace std::chrono_literals;
  const auto root = std::filesystem::path(path_);
  const auto directory = root / "generation";
  const auto file = directory / "postings";
  for (const auto &kinds : {std::pair{false, false}, std::pair{true, false},
                            std::pair{false, true}}) {
    const bool remove_directory = kinds.first;
    const bool adopt_directory = kinds.second;
    SCOPED_TRACE(testing::Message() << "remove directory=" << remove_directory
                                    << ", adopt directory=" << adopt_directory);
    std::filesystem::create_directories(directory);
    ASSERT_TRUE(std::ofstream(file) << "old");
    std::promise<void> removing, resume, adopting;
    auto resume_removal = resume.get_future();
    auto queue = fts::FtsRetirementQueue::Create([&](const std::string &) {
      removing.set_value();
      resume_removal.wait();
      return Status::OK();
    });
    auto old = queue->track((remove_directory ? directory : file).u8string(),
                            remove_directory, false);
    old->register_bytes(3);
    old->retire();
    auto cleanup =
        std::async(std::launch::async, [&, owner = std::move(old)]() mutable {
          owner.reset();
          queue->retry();
        });
    removing.get_future().wait();
    auto replacement = std::async(std::launch::async, [&] {
      adopting.set_value();
      auto pin = queue->track((adopt_directory ? directory : file).u8string(),
                              adopt_directory, false);
      std::filesystem::create_directories(directory);
      std::ofstream(file) << "new";
    });
    adopting.get_future().wait();
    // A sibling with the same string prefix must be usable during deletion.
    auto sibling = std::async(std::launch::async, [&] {
      auto pin =
          queue->track((root / "generation.backup").u8string(), true, false);
      return queue->pending();
    });
    EXPECT_EQ(std::future_status::ready, sibling.wait_for(5s));
    EXPECT_EQ(std::future_status::timeout, replacement.wait_for(20ms));
    EXPECT_EQ(3u, queue->retired_bytes());
    resume.set_value();
    EXPECT_EQ(1u, sibling.get());
    cleanup.get();
    replacement.get();
    std::string contents;
    std::ifstream(file) >> contents;
    EXPECT_EQ("new", contents);
    EXPECT_EQ(0u, queue->pending());
    EXPECT_EQ(0u, queue->retired_bytes());
  }
}

TEST_F(FtsGenerationTest, AdoptingChildCancelsDeferredDirectoryRemoval) {
  bool occupied = true;
  auto queue = fts::FtsRetirementQueue::Create([&](const std::string &) {
    return occupied ? Status::InternalError("directory occupied")
                    : Status::OK();
  });
  auto directory = queue->track(path_ + "/adopted", true, false);
  std::filesystem::create_directory(path_ + "/adopted");
  directory->register_bytes(3);
  directory->retire();
  directory.reset();
  ASSERT_EQ(1u, queue->pending());
  auto child = queue->track(path_ + "/adopted/data", false, false);
  ASSERT_TRUE(std::ofstream(path_ + "/adopted/data") << "new");
  child.reset();
  occupied = false;
  EXPECT_EQ(0u, queue->retry());
  EXPECT_EQ(0u, queue->retired_bytes());
  EXPECT_TRUE(std::filesystem::exists(path_ + "/adopted/data"));
}

TEST_F(FtsGenerationTest, WritingLayoutsPreserveLegacyScoresAndPhraseOrder) {
  CollectionSchema schema("layouts");
  ASSERT_TRUE(schema.add_field(fields_.front()).ok());
  auto legacy = FtsIndexer::CreateAndOpen(path_ + "/reference",
                                          schema.fts_fields(), true);
  ASSERT_TRUE(legacy);
  auto phrase = std::make_unique<fts::PhraseNode>();
  phrase->terms = {"hot", "hot"};
  auto combination = std::make_unique<fts::AndNode>();
  combination->children.push_back(std::make_unique<fts::TermNode>("hot"));
  combination->children.push_back(
      std::make_unique<fts::TermNode>("other", false, true));
  auto either = std::make_unique<fts::OrNode>();
  either->children.push_back(std::make_unique<fts::TermNode>("hot"));
  either->children.push_back(std::make_unique<fts::TermNode>("rare"));
  std::vector<fts::FtsAstNodePtr> queries;
  queries.push_back(std::make_unique<fts::TermNode>("hot"));
  queries.push_back(std::move(phrase));
  queries.push_back(std::move(combination));
  queries.push_back(std::move(either));
  const std::vector<std::optional<std::string_view>> values{
      "hot hot rare", "hot other",    "",          std::nullopt,
      "hot",          "hot rare hot", "other rare"};
  for (bool mmap : {false, true}) {
    auto retirement = fts::FtsRetirementQueue::Create();
    fts::FtsWritingOptions limits;
    limits.active_bytes = 1u << 20;
    limits.soft_runs = 3;
    limits.hard_runs = 4;
    auto writer = fts::FtsWritingIndex::Open(
        path_, 3, 7, mmap, schema, retirement,
        std::make_shared<fts::FtsReadBudget>(8u << 20), limits);
    ASSERT_TRUE(writer) << writer.error().message();
    for (uint32_t row = 0; row < 180; ++row) {
      const auto &v = values[(row * 17u + row / 13) % values.size()];
      auto pending = (*writer)->prepare({v});
      ASSERT_TRUE(pending) << pending.error().message();
      (*writer)->apply(**pending);
      if (!mmap && v) {
        ASSERT_TRUE(legacy->insert("title", row, std::string(*v)).ok());
      }
      if ((row + (mmap ? 2 : 0)) % 13 == 0 || row % 43 == 0) {
        auto status = (*writer)->flush();
        ASSERT_TRUE(status.ok()) << status.message();
      }
    }
    ASSERT_GT((*writer)->merge_count(), 1u);
    auto check = [&](fts::FtsWritingIndex &index) {
      auto reader = index.reader("title");
      ASSERT_TRUE(reader) << reader.error().message();
      for (const auto &query : queries) {
        SCOPED_TRACE(query->text());
        const std::vector<IndexFilter::Ptr> filters{
            nullptr,
            EasyIndexFilter::Create([](uint64_t id) { return id < 4; }),
            EasyIndexFilter::Create([](uint64_t id) { return id % 17 != 0; })};
        for (const auto &filter : filters) {
          fts::FtsQueryParams params;
          params.filter = filter;
          auto expected = legacy->get("title")->search(*query, params);
          auto actual = (*reader)->search(*query, params);
          ASSERT_TRUE(expected && actual);
          ASSERT_EQ(expected->size(), actual->size());
          for (size_t i = 0; i < actual->size(); ++i) {
            EXPECT_EQ(expected->at(i).doc_id, actual->at(i).doc_id);
            EXPECT_EQ(0, std::memcmp(&expected->at(i).score,
                                     &actual->at(i).score, sizeof(float)));
          }
        }
      }
    };
    check(**writer);
    auto root = (*writer)->checkpoint(1);
    ASSERT_TRUE(root) << root.error().message();
    (*writer)->publish_checkpoint();
    writer->reset();
    writer = fts::FtsWritingIndex::Open(
        path_, 3, 7, mmap, schema, retirement,
        std::make_shared<fts::FtsReadBudget>(8u << 20), limits, &*root);
    ASSERT_TRUE(writer) << writer.error().message();
    check(**writer);
    (*writer)->retire_checkpoint();
  }
}

TEST_F(FtsGenerationTest,
       DirectSealPreservesFieldsScoresAndSourceAcrossReopen) {
  auto retirement = fts::FtsRetirementQueue::Create();
  for (bool mmap : {false, true}) {
    FtsIndexer::CustomTarget target{
        path_,
        3,
        {7, BlockType::FTS_INDEX, 100, 102, 3, {"title", "body"}},
        mmap};
    auto prepared = source_->prepare_custom(target, fields_, retirement);
    ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
    ASSERT_TRUE((*prepared)->custom_block().has_value());
    target.block = *(*prepared)->custom_block();
    (*prepared)->preserve_files();
    auto reopened = FtsIndexer::OpenCustom(target, fields_, retirement);
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    for (const char *field : {"title", "body"}) {
      fts::TermNode query("beta");
      auto expected = source_->get(field)->search(query, {});
      ASSERT_TRUE(expected.has_value());
      for (const auto &generation : {*prepared, *reopened}) {
        auto actual = generation->get(field)->search(query, {});
        ASSERT_TRUE(actual.has_value());
        ASSERT_EQ(expected->size(), actual->size());
        for (size_t i = 0; i < actual->size(); ++i) {
          EXPECT_EQ((*expected)[i].doc_id, (*actual)[i].doc_id);
          EXPECT_EQ((*expected)[i].score, (*actual)[i].score);
        }
      }
    }
    EXPECT_TRUE(source_->get("title"));
    EXPECT_TRUE(source_->flush().ok());
  }
  // Conversion must retain the mutable source's auxiliary CFs for retry.
  EXPECT_TRUE(source_->insert("title", 3, "later").ok());
  EXPECT_TRUE(source_->flush().ok());
}

TEST_F(FtsGenerationTest, WideCheckpointSealsOneFieldAtATimeAfterReopen) {
  CollectionSchema schema("wide");
  std::vector<std::string> names;
  for (uint32_t f = 0; f < 256; ++f) {
    names.push_back("f" + std::to_string(f));
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        names.back(), DataType::STRING, true,
                        fields_[0]->index_params()))
                    .ok());
  }
  auto retirement = fts::FtsRetirementQueue::Create();
  auto budget = std::make_shared<fts::FtsReadBudget>(64u << 20);
  fts::FtsWritingOptions options;
  auto writer = fts::FtsWritingIndex::Open(path_, 3, 7, false, schema,
                                           retirement, budget, options);
  ASSERT_TRUE(writer) << writer.error().message();
  for (size_t row = 0; row < 4; ++row) {
    auto doc = (*writer)->prepare(fts::FtsWritingIndex::Fields(names.size()));
    ASSERT_TRUE(doc) << doc.error().message();
    (*writer)->apply(**doc);
    ASSERT_TRUE((*writer)->flush().ok());
  }
  auto root = (*writer)->checkpoint(1);
  ASSERT_TRUE(root);
  ASSERT_EQ(4u, root->runs.size());
  (*writer)->publish_checkpoint();
  writer->reset();
  options.temporary_bytes_per_job = 64u << 10;
  writer = fts::FtsWritingIndex::Open(path_, 3, 7, false, schema, retirement,
                                      budget, options, &*root);
  ASSERT_TRUE(writer) << writer.error().message();
  FtsIndexer::CustomTarget target{
      path_, 3, {7, BlockType::FTS_INDEX, 0, 3, 4, names}, false};
  auto sealed = (*writer)->seal(target);
  ASSERT_TRUE(sealed) << sealed.error().message();
  EXPECT_GT((*sealed)->spool_stats().peak_reserved_bytes,
            options.temporary_bytes_per_job);
  for (const auto &name : {names.front(), names.back()}) {
    auto source = (*sealed)->open_source(name, 4, {}, workspace_);
    ASSERT_TRUE(source);
    EXPECT_EQ(0u, (*source)->statistics().present);
    EXPECT_EQ(4u, (*source)->statistics().rows);
  }
}

static void FlipLastSectionByte(const std::string &path, const char *section) {
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_TRUE(storage && storage->init({}) == 0 &&
              storage->open(path, false) == 0);
  auto data = storage->get(section);
  ASSERT_TRUE(data && data->data_size() > 0);
  const auto offset = data->data_offset() + data->data_size() - 1;
  data.reset();
  ASSERT_EQ(0, storage->close());
  std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
  char byte;
  ASSERT_TRUE(file.seekg(offset).read(&byte, 1));
  byte ^= 1;
  ASSERT_TRUE(file.seekp(offset).write(&byte, 1));
}

void FtsGenerationTest::check_corrupt_run(bool mmap, unsigned count,
                                          const char *section) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto budget = std::make_shared<fts::FtsReadBudget>(8u << 20);
  CollectionSchema schema("corrupt");
  for (const auto &field : fields_) {
    ASSERT_TRUE(schema.add_field(field).ok());
  }
  auto writer =
      fts::FtsWritingIndex::Open(path_, 3, 7, mmap, schema, retirement, budget);
  ASSERT_TRUE(writer);
  for (unsigned i = 0; i < count; ++i) {
    auto doc = (*writer)->prepare({"one one", "two"});
    ASSERT_TRUE(doc);
    (*writer)->apply(**doc);
    ASSERT_TRUE((*writer)->flush().ok());
  }
  auto root = (*writer)->checkpoint(1);
  ASSERT_TRUE(root && root->runs.size() == count);
  (*writer)->publish_checkpoint();
  writer->reset();
  const auto &run = root->runs.front();
  const auto path =
      FileHelper::MakeFtsRunPath(path_, 7, run.generation, run.id);
  ASSERT_NO_FATAL_FAILURE(FlipLastSectionByte(path, section));
  auto damaged = fts::FtsContainerReader::Open(path, true);
  ASSERT_TRUE(damaged);
  ASSERT_FALSE((*damaged)->verify_all().ok());
  fts::FtsWritingOptions limits;
  limits.soft_runs = limits.hard_runs = 2;
  writer = fts::FtsWritingIndex::Open(path_, 3, 7, mmap, schema, retirement,
                                      budget, limits, &*root);
  ASSERT_TRUE(writer) << writer.error().message();
  auto sealed = (*writer)->seal(target(mmap, count));
  EXPECT_FALSE(sealed);
  if (!sealed) {
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, sealed.error().code());
  }
  if (count == 2) {
    // At the hard limit the next flush must compact the two existing runs.
    auto third = (*writer)->prepare({"three", "two"});
    ASSERT_TRUE(third);
    (*writer)->apply(**third);
    auto merged = (*writer)->flush();
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, merged.code()) << merged.message();
  }
  EXPECT_TRUE(FileHelper::FileExists(path));
}

TEST_F(FtsGenerationTest, SealedRewriteAndCompactionRejectCorruptInput) {
  auto files = fts::FtsRetirementQueue::Create();
  for (bool mmap : {false, true}) {
    auto original = source_->prepare_custom(target(mmap), fields_, files);
    ASSERT_TRUE(original) << original.error().message();
    auto reference = target(mmap);
    reference.block = *(*original)->custom_block();
    const auto path = (*original)->working_dir();
    (*original)->preserve_files();
    original->reset();
    ASSERT_NO_FATAL_FAILURE(FlipLastSectionByte(path, "field.0.positions"));
    auto reopened = FtsIndexer::OpenCustom(reference, fields_, files);
    ASSERT_TRUE(reopened) << reopened.error().message();
    // Neither opening nor executing a term query needs the position data.
    auto hits = (*reopened)->get("title")->search(fts::TermNode("beta"), {});
    ASSERT_TRUE(hits);
    ASSERT_EQ(2u, hits->size());
    auto source = [&](size_t, const FieldSchema::Ptr &field,
                      const auto &workspace) {
      return (*reopened)->open_source(field->name(), 3, {}, workspace);
    };
    for (size_t count : {1u, 2u}) {
      auto next = FtsIndexer::PrepareMerged(
          target(mmap, static_cast<uint32_t>(3 * count)), fields_, count,
          source, {},
          count == 1 ? fts::FtsMergePolicy::kRewrite
                     : fts::FtsMergePolicy::kCompact,
          files);
      ASSERT_FALSE(next);
      EXPECT_EQ(StatusCode::INTERNAL_ERROR, next.error().code());
      EXPECT_NE(std::string::npos, next.error().message().find("checksum"));
      EXPECT_TRUE(FileHelper::FileExists(path));
    }
  }
}

TEST_F(FtsGenerationTest, SingleRunSealRejectsCorruptedPositionBytes) {
  check_corrupt_run(true, 1, "field.0.positions");
}

TEST_F(FtsGenerationTest, MultiRunSealAndCompactionRejectCorruptedPositions) {
  for (bool mmap : {false, true}) {
    SCOPED_TRACE(mmap);
    check_corrupt_run(mmap, 2, "field.0.positions");
  }
}

TEST_F(FtsGenerationTest, RunRewritesRejectCorruptedDocumentLengths) {
  check_corrupt_run(true, 2, "field.0.doclen");
}

TEST_F(FtsGenerationTest, RunSealChecksTemporaryBudgetAndSourceOrder) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto read_budget = std::make_shared<fts::FtsReadBudget>(64u << 20);
  auto original = source_->prepare_custom(target(), fields_, retirement);
  ASSERT_TRUE(original);
  using Sources = std::vector<std::vector<fts::FtsFieldSource::Ptr>>;
  Sources sources;
  for (const auto &field : fields_) {
    auto source = (*original)->open_source(field->name(), 3, {}, workspace_);
    ASSERT_TRUE(source);
    sources.push_back({std::move(*source)});
  }
  const auto writer = fts::NewFtsIdentity();
  auto first = fts::FtsRun::Write(path_, false, 3, 7, 0, sources, retirement,
                                  read_budget, writer);
  auto second = fts::FtsRun::Write(path_, false, 3, 7, 3, sources, retirement,
                                   read_budget, writer);
  ASSERT_TRUE(first && second);
  EXPECT_EQ(
      (*first)->descriptor().file_size + (*second)->descriptor().file_size,
      retirement->uncheckpointed_bytes());
  EXPECT_EQ(0u, retirement->retired_bytes());
  auto single = FtsIndexer::PrepareRunSeal(target(), fields_, **first, writer,
                                           retirement, {}, 1);
  ASSERT_FALSE(single);
  EXPECT_EQ(single.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  single = FtsIndexer::PrepareRunSeal(target(), fields_, **first, writer,
                                      retirement);
  ASSERT_TRUE(single) << single.error().message();
  auto copy = fts::FtsContainerReader::Open((*single)->working_dir(), true,
                                            read_budget, *single);
  ASSERT_TRUE(copy);
  for (const auto &section : (*first)->container()->metadata().sections) {
    auto input = (*first)->container()->read(section.name, 0, section.length);
    auto output = (*copy)->read(section.name, 0, section.length);
    ASSERT_TRUE(input && output) << section.name;
    EXPECT_EQ(input->view(), output->view()) << section.name;
  }
  Sources runs;
  for (size_t ordinal = 0; ordinal < fields_.size(); ++ordinal) {
    auto left = (*first)->source(ordinal);
    auto right = (*second)->source(ordinal);
    ASSERT_TRUE(left && right);
    runs.push_back({std::move(*left), std::move(*right)});
  }
  auto wrong_writer =
      fts::FtsRun::Write(path_, false, 3, 7, 0, runs, retirement, read_budget,
                         fts::NewFtsIdentity());
  ASSERT_FALSE(wrong_writer);
  EXPECT_EQ(wrong_writer.error().code(), StatusCode::INVALID_ARGUMENT);
  auto seal = [&](uint64_t budget) {
    auto source = [&](size_t run, const FieldSchema::Ptr &field,
                      const std::shared_ptr<fts::FtsSpoolWorkspace> &) {
      return runs[std::find(fields_.begin(), fields_.end(), field) -
                  fields_.begin()][run];
    };
    return FtsIndexer::PrepareMerged(target(false, 6), fields_, 2, source, {},
                                     fts::FtsMergePolicy::kCoalesceRuns,
                                     retirement, {}, budget);
  };
  auto insufficient = seal(1);
  ASSERT_FALSE(insufficient);
  EXPECT_EQ(insufficient.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  auto sealed = seal(16u << 20);
  ASSERT_TRUE(sealed);
  EXPECT_EQ((*sealed)->spool_stats().read_bytes, 0u);
  EXPECT_EQ((*sealed)->spool_stats().written_bytes, 0u);
  EXPECT_LE((*sealed)->spool_stats().peak_reserved_bytes, 16u << 20);
  std::swap(runs[0][0], runs[0][1]);
  auto out_of_order = seal(16u << 20);
  ASSERT_FALSE(out_of_order);
  EXPECT_EQ(out_of_order.error().code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(FtsGenerationTest,
       ReopenedGenerationSupportsConcurrentMultiTermQueries) {
  fts::OrNode query;
  std::string text;
  for (uint32_t i = 0; i < 32; ++i) {
    const auto term = "word" + std::to_string(i);
    query.children.push_back(std::make_unique<fts::TermNode>(term));
    text += term + " ";
  }
  for (uint32_t row = 3; row < 203; ++row) {
    ASSERT_TRUE(source_->insert("title", row, text).ok());
  }
  ASSERT_TRUE(source_->flush().ok());
  const auto expected = source_->get("title")->search(query, {});
  ASSERT_TRUE(expected.has_value());
  ASSERT_FALSE(expected->empty());
  auto retirement = fts::FtsRetirementQueue::Create();
  for (bool mmap : {false, true}) {
    auto destination = target(mmap, 203);
    auto prepared = source_->prepare_custom(destination, fields_, retirement);
    ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
    destination.block = *(*prepared)->custom_block();
    auto reopened = FtsIndexer::OpenCustom(destination, fields_, retirement);
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto column = (*reopened)->get("title");
    auto first = column->search(query, {});
    ASSERT_TRUE(first.has_value()) << first.error().message();
    std::atomic<bool> success{true};
    std::atomic<uint32_t> ready{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    for (uint32_t worker = 0; worker < 4; ++worker) {
      workers.emplace_back([&] {
        ready.fetch_add(1);
        while (!start.load()) {
          std::this_thread::yield();
        }
        for (uint32_t iteration = 0; iteration < 5; ++iteration) {
          auto found = column->search(query, {});
          if (!found || found->size() != expected->size()) {
            success = false;
            return;
          }
          for (size_t i = 0; i < found->size(); ++i) {
            if ((*found)[i].doc_id != (*expected)[i].doc_id ||
                (*found)[i].score != (*expected)[i].score) {
              success = false;
              return;
            }
          }
        }
      });
    }
    while (ready.load() != workers.size()) {
      std::this_thread::yield();
    }
    start = true;
    for (auto &worker : workers) {
      worker.join();
    }
    EXPECT_TRUE(success.load());
  }
}

TEST_F(FtsGenerationTest, PublicationCollisionPreservesTheExistingFile) {
  auto retirement = fts::FtsRetirementQueue::Create();
  std::string occupied;
  auto result = source_->prepare_custom(
      target(), fields_, retirement, [&](auto stage, const std::string &path) {
        if (stage == DurableFile::Stage::kRename) {
          occupied = path;
          std::ofstream(path) << "another generation";
        }
        return Status::OK();
      });
  ASSERT_FALSE(result);
  ASSERT_FALSE(occupied.empty());
  retirement->retry();
  std::string contents;
  std::ifstream input(occupied);
  ASSERT_TRUE(std::getline(input, contents));
  EXPECT_EQ("another generation", contents);
  EXPECT_TRUE(std::filesystem::is_empty(
      std::filesystem::path(occupied).parent_path() / ".fts-tmp"));
}

TEST_F(FtsGenerationTest, FailedPublicationKeepsSourceWritableAndRetryable) {
  auto retirement = fts::FtsRetirementQueue::Create();
  uint32_t rows = 3;
  for (bool mmap : {false, true}) {
    for (auto stage :
         {DurableFile::Stage::kWrite, DurableFile::Stage::kFileSync,
          DurableFile::Stage::kRename, DurableFile::Stage::kDirectorySync}) {
      std::string output;
      auto failed = source_->prepare_custom(
          target(mmap, rows), fields_, retirement,
          [&](auto step, const std::string &path) {
            output = path;
            return step == stage ? Status::InternalError("injected")
                                 : Status::OK();
          });
      ASSERT_FALSE(failed.has_value());
      ASSERT_FALSE(output.empty());
      EXPECT_FALSE(std::filesystem::exists(output));
      const auto scratch =
          std::filesystem::path(output).parent_path() / ".fts-tmp";
      EXPECT_TRUE(std::filesystem::is_empty(scratch));
      ASSERT_TRUE(source_->insert("title", rows++, "beta").ok());
      ASSERT_TRUE(source_->flush().ok());
      auto retry =
          source_->prepare_custom(target(mmap, rows), fields_, retirement);
      ASSERT_TRUE(retry.has_value()) << retry.error().message();
      auto found = (*retry)->get("title")->search(fts::TermNode("beta"), {});
      ASSERT_TRUE(found.has_value());
      EXPECT_EQ(rows - 1, found->size());
      EXPECT_EQ(source_->get("title")->total_docs(),
                (*retry)->get("title")->total_docs());
      EXPECT_EQ(source_->get("body")->total_tokens(),
                (*retry)->get("body")->total_tokens());
    }
  }
}

TEST_F(FtsGenerationTest, FailedPublishedContainerIsChargedUntilUnlink) {
  for (bool fail_sync : {false, true}) {
    SCOPED_TRACE(fail_sync);
    bool allow_remove = false;
    auto files = fts::FtsRetirementQueue::Create([&](const std::string &) {
      return allow_remove ? Status::OK()
                          : Status::InternalError("unlink failed");
    });
    std::string output;
    auto candidate = source_->prepare_custom(
        target(), fields_, files, [&](auto stage, const std::string &path) {
          if (stage == DurableFile::Stage::kDirectorySync) {
            output = path;
            if (fail_sync) {
              return Status::InternalError("directory sync failed");
            }
            // Force the subsequent container open to fail after rename.
            std::ofstream(path, std::ios::binary) << "invalid container";
          }
          return Status::OK();
        });
    ASSERT_FALSE(candidate);
    ASSERT_TRUE(std::filesystem::exists(output));
    auto bytes = std::filesystem::file_size(output);
    ASSERT_GT(bytes, 0u);
    EXPECT_EQ(bytes, files->retired_bytes());
    EXPECT_EQ(0u, files->uncheckpointed_bytes());
    EXPECT_EQ(0u, files->retry());
    EXPECT_EQ(bytes, files->retired_bytes());
    allow_remove = true;
    EXPECT_EQ(1u, files->retry());
    EXPECT_EQ(0u, files->retired_bytes());
    EXPECT_FALSE(std::filesystem::exists(output));
  }
}

TEST_F(FtsGenerationTest, ReaderSetupFailureDiscardsPublishedOutput) {
  std::vector<std::string> removed;
  bool allow_remove = false;
  auto files = fts::FtsRetirementQueue::Create([&](const std::string &path) {
    removed.push_back(path);
    return allow_remove ? Status::OK() : Status::InternalError("unlink failed");
  });
  auto check_cleanup = [&] {
    ASSERT_EQ(1u, removed.size());
    const auto path = removed.front();
    EXPECT_EQ(std::filesystem::file_size(path), files->retired_bytes());
    EXPECT_EQ(0u, files->uncheckpointed_bytes());
    allow_remove = true;
    EXPECT_EQ(1u, files->retry());
    EXPECT_EQ(0u, files->retired_bytes());
    EXPECT_FALSE(std::filesystem::exists(path));
    removed.clear();
    allow_remove = false;
  };
  auto sealed = source_->prepare_custom(target(), fields_, files);
  ASSERT_TRUE(sealed);
  auto source = (*sealed)->open_source("title", 3, {}, workspace_);
  ASSERT_TRUE(source);
  auto bad_run = fts::FtsRun::WriteFields(
      path_, false, 3, 7, 0, 1,
      [&](uint32_t ordinal, fts::FtsContainerWriter *writer, uint32_t *rows) {
        // The container opens, but the field reader detects the short doclen.
        *rows = 4;
        return FtsIndexer::RewriteField(*source, 3, (*source)->metadata(),
                                        writer, ordinal);
      },
      files, files->read_budget(), UINT64_MAX);
  ASSERT_FALSE(bad_run);
  ASSERT_NO_FATAL_FAILURE(check_cleanup());

  auto snapshot = source_->capture_mutable(target(), fields_);
  ASSERT_TRUE(snapshot);
  auto bad_generation = FtsIndexer::PrepareGeneration(
      target(), fields_, files,
      [&](fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
          uint32_t ordinal) {
        identity.analysis_identity[0] ^= 1;
        return (*snapshot)->write_field(std::move(identity), {}, writer,
                                        ordinal);
      },
      {});
  ASSERT_FALSE(bad_generation);
  ASSERT_NO_FATAL_FAILURE(check_cleanup());
  EXPECT_EQ(0u, files->pending());
}

TEST_F(FtsGenerationTest, LegacyImportCanExceedFreshFlushQuota) {
  CollectionSchema schema("import");
  for (const auto &field : fields_) {
    ASSERT_TRUE(schema.add_field(field).ok());
  }
  std::string text;
  // Include enough distinct terms to exceed the quota with compact metadata.
  for (uint32_t i = 0; i < 8192; ++i) {
    text += " term" + std::to_string(i);
  }
  ASSERT_TRUE(source_->insert("title", 3, text).ok());
  ASSERT_TRUE(source_->flush().ok());
  fts::FtsWritingOptions limits;
  limits.temporary_bytes_per_job = 64u << 10;
  auto retirement = fts::FtsRetirementQueue::Create();
  auto writer =
      fts::FtsWritingIndex::Open(path_, 3, 7, false, schema, retirement,
                                 retirement->read_budget(), limits);
  ASSERT_TRUE(writer);
  auto status = (*writer)->import_legacy(*source_, target(false, 4));
  ASSERT_TRUE(status.ok()) << status.message();
  auto root = (*writer)->checkpoint(1);
  ASSERT_TRUE(root);
  ASSERT_EQ(root->runs.size(), 1);
  EXPECT_GT(root->runs[0].file_size, limits.temporary_bytes_per_job);
}

TEST_F(FtsGenerationTest, LegacySourceExportsExactLengthsPresenceAndTerms) {
  ASSERT_TRUE(source_->seal_all().ok());
  for (const auto &name : {"title", "body"}) {
    auto indexer = source_->get(name);
    uint32_t row = 0;
    const bool title = std::string(name) == "title";
    auto input = fts::OpenLegacyFtsFieldSource(
        indexer, 3,
        [&]() -> Result<std::optional<bool>> {
          if (row == 3) {
            return std::optional<bool>{};
          }
          const bool present = !title || row != 1;
          ++row;
          return std::optional<bool>{present};
        },
        fts::kFtsLegacyValueBudget, workspace_);
    ASSERT_TRUE(input.has_value()) << input.error().message();
    indexer.reset();
    if (!title) {
      source_.reset();
    }
    EXPECT_EQ(title ? 2 : 3, (*input)->statistics().scoring_documents);
    EXPECT_EQ(title ? 4 : 3, (*input)->statistics().total_tokens);
    EXPECT_EQ(title ? 2 : 3, (*input)->statistics().present);
    auto empty = (*input)->document(1);
    ASSERT_TRUE(empty.has_value());
    EXPECT_EQ(!title, empty->present);
    EXPECT_EQ(0, empty->length);
    auto terms = (*input)->terms();
    ASSERT_TRUE(terms.has_value());
    auto first = (*terms)->next();
    ASSERT_TRUE(first && first->has_value());
    auto bytes = (**first).bytes(0, 5);
    ASSERT_TRUE(bytes.has_value());
    EXPECT_EQ("alpha", *bytes);
    EXPECT_EQ(1, (**first).reader->df());
    auto postings = (**first).reader->postings();
    ASSERT_TRUE(postings.has_value());
    auto doc = (*postings)->next();
    ASSERT_TRUE(doc.has_value());
    EXPECT_EQ(title ? 0 : 2, *doc);
    auto payload = (*postings)->payload();
    ASSERT_TRUE(payload.has_value());
    EXPECT_EQ(title ? 2 : 1, payload->tf);
    EXPECT_EQ(title ? 3 : 2, payload->length);
    auto positions = (**first).reader->positions(*doc);
    ASSERT_TRUE(positions.has_value());
    auto position = (*positions)->next();
    ASSERT_TRUE(position && position->has_value());
    EXPECT_EQ(0, **position);
    auto retained_key = std::move((**first).bytes);
    first->reset();
    positions->reset();
    postings->reset();
    auto second = (*terms)->next();
    ASSERT_TRUE(second && second->has_value());
    auto beta = (**second).bytes(0, 4);
    ASSERT_TRUE(beta.has_value());
    EXPECT_EQ("beta", *beta);
    EXPECT_EQ(2, (**second).reader->df());
    auto end = (*terms)->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_FALSE(end->has_value());
    second->reset();
    terms->reset();
    input->reset();
    auto tail = retained_key(1, 4);
    ASSERT_TRUE(tail) << tail.error().message();
    EXPECT_EQ("lpha", *tail);
  }
}

TEST_F(FtsGenerationTest, MigratesEmptyAndInterleavedBinaryLegacyTerms) {
  auto params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"stemmer"});
  auto field =
      std::make_shared<FieldSchema>("text", DataType::STRING, true, params);
  auto index = FtsIndexer::CreateAndOpen(path_ + "/binary", {field}, true);
  ASSERT_TRUE(index);
  const std::string binary("a\0", 2);
  ASSERT_TRUE(index->insert("text", 0, "''s ''s a " + binary).ok());
  ASSERT_TRUE(index->insert("text", 1, "a").ok());
  ASSERT_TRUE(index->insert("text", 2, "''s").ok());
  ASSERT_TRUE(index->flush().ok());
  auto column = index->get("text");
  auto &ctx = *column->ctx();
  auto *cf = column->postings_cf();
  std::string empty_bitmap;
  ASSERT_TRUE(ctx.db_->Get(ctx.read_opts_, cf, "", &empty_bitmap).ok());
  ASSERT_TRUE(index->seal_all().ok());
  std::string empty_packed;
  ASSERT_TRUE(ctx.db_->Get(ctx.read_opts_, cf, "", &empty_packed).ok());
  ASSERT_TRUE(fts::BitPackedPostingList::is_bitpacked_format(
      empty_packed.data(), empty_packed.size()));
  fts::BM25Scorer scorer;
  scorer.update_stats(3, 6);
  uint32_t doc = 0, tf = 1, len = 4;
  const auto truncated =
      fts::BitPackedPostingList::encode(&doc, &tf, &len, 1, 1, scorer);
  std::string complete;
  ASSERT_TRUE(ctx.db_->Get(ctx.read_opts_, cf, "a", &complete).ok());
  for (bool historical_empty : {false, true}) {
    for (bool historical_binary : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << historical_empty << " " << historical_binary);
      ASSERT_TRUE(ctx.db_
                      ->Put(ctx.write_opts_, cf, "",
                            historical_empty ? empty_bitmap : empty_packed)
                      .ok());
      ASSERT_TRUE(ctx.db_
                      ->Put(ctx.write_opts_, cf, "a",
                            historical_binary ? truncated : complete)
                      .ok());
      uint32_t row = 0;
      auto input = fts::OpenLegacyFtsFieldSource(
          column, 3,
          [&]() -> Result<std::optional<bool>> {
            return row++ < 3 ? std::optional<bool>{true} : std::nullopt;
          },
          fts::kFtsLegacyValueBudget, workspace_);
      ASSERT_TRUE(input) << input.error().message();
      FtsIndexer::CustomTarget output{
          path_, 3, {7, BlockType::FTS_INDEX, 100, 102, 3, {"text"}}, false};
      auto migrated = FtsIndexer::PrepareGeneration(
          output, {field}, fts::FtsRetirementQueue::Create(),
          [&](fts::format::FieldMetadata identity,
              fts::FtsContainerWriter *writer, uint32_t ordinal) {
            return FtsIndexer::RewriteField(*input, 3, std::move(identity),
                                            writer, ordinal);
          },
          {});
      ASSERT_TRUE(migrated) << migrated.error().message();
      input = (*migrated)->open_source("text", 3, {}, workspace_);
      ASSERT_TRUE(input) << input.error().message();
      auto terms = (*input)->terms();
      ASSERT_TRUE(terms);
      for (const auto &name : {std::string{}, std::string{"a"}, binary}) {
        auto head = (*terms)->next();
        ASSERT_TRUE(head && head->has_value());
        auto key = (**head).bytes(0, (**head).length);
        ASSERT_TRUE(key);
        EXPECT_EQ(name, *key);
        auto postings = (**head).reader->postings();
        ASSERT_TRUE(postings);
        auto check = [&](uint32_t want_row, uint32_t length,
                         std::vector<uint32_t> positions) {
          auto found = (*postings)->next();
          ASSERT_TRUE(found);
          ASSERT_EQ(want_row, *found);
          auto payload = (*postings)->payload();
          ASSERT_TRUE(payload);
          EXPECT_EQ(length, payload->length);
          EXPECT_EQ(positions.size(), payload->tf);
          auto it = (**head).reader->positions(*found);
          ASSERT_TRUE(it);
          for (auto expected : positions) {
            auto pos = (*it)->next();
            ASSERT_TRUE(pos && pos->has_value());
            EXPECT_EQ(expected, **pos);
          }
        };
        if (name.empty()) {
          ASSERT_NO_FATAL_FAILURE(check(0, 4, {0, 1}));
          ASSERT_NO_FATAL_FAILURE(check(2, 1, {0}));
        } else if (name == "a") {
          ASSERT_NO_FATAL_FAILURE(check(0, 4, {2}));
          ASSERT_NO_FATAL_FAILURE(check(1, 1, {0}));
        } else {
          ASSERT_NO_FATAL_FAILURE(check(0, 4, {3}));
        }
        auto end = (*postings)->next();
        ASSERT_TRUE(end);
        EXPECT_EQ(UINT32_MAX, *end);
      }
    }
  }
  // With a missing original position record, neither source can reproduce
  // the stored token total. Migration must fail without publishing a repair.
  ASSERT_TRUE(ctx.db_
                  ->Delete(ctx.write_opts_, column->positions_cf(),
                           fts::make_doc_term_key("a", 1))
                  .ok());
  uint32_t row = 0;
  auto damaged = fts::OpenLegacyFtsFieldSource(
      column, 3,
      [&]() -> Result<std::optional<bool>> {
        return row++ < 3 ? std::optional<bool>{true} : std::nullopt;
      },
      fts::kFtsLegacyValueBudget, workspace_);
  EXPECT_FALSE(damaged);
}

TEST_F(FtsGenerationTest, MixedMergeUsesForwardRowRankAndPhysicalScoringCount) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto custom = source_->prepare_custom(target(), fields_, retirement);
  ASSERT_TRUE(custom.has_value()) << custom.error().message();
  ASSERT_TRUE(source_->seal_all().ok());
  for (bool mmap : {false, true}) {
    uint32_t row = 0;
    auto legacy = fts::OpenLegacyFtsFieldSource(
        source_->get("title"), 3,
        [&]() -> Result<std::optional<bool>> {
          if (row == 3) {
            return std::optional<bool>{};
          }
          return std::optional<bool>{row++ != 1};
        },
        fts::kFtsLegacyValueBudget, workspace_);
    ASSERT_TRUE(legacy.has_value()) << legacy.error().message();
    auto input = fts::FtsContainerReader::Open((*custom)->working_dir(), mmap,
                                               1024 * 1024, *custom);
    ASSERT_TRUE(input.has_value());
    auto field = fts::FtsFieldReader::Open(*input, 0);
    ASSERT_TRUE(field.has_value());
    auto source = fts::OpenCustomFtsFieldSource(*field);
    ASSERT_TRUE(source.has_value());
    const auto output = path_ + "/merged.zfts";
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(output));
    auto writer = fts::FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(writer.has_value());
    roaring::Roaring deleted;
    deleted.add(0);
    deleted.add(4);
    auto result = fts::MergeFtsField({*legacy, *source}, deleted,
                                     fts::FtsMergePolicy::kCompact,
                                     (*field)->metadata(), writer->get(), 0);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(4, result->scoring_document_count);
    EXPECT_EQ(3, result->present_count);
    EXPECT_EQ(5, result->total_tokens);
    fts::format::Metadata metadata;
    metadata.base_id[0] = 42;
    metadata.base_generation = 1;
    metadata.row_count = 4;
    metadata.fields.push_back(*result);
    ASSERT_TRUE((*writer)->finish(metadata).ok());
    auto container = fts::FtsContainerReader::Open(output, mmap);
    ASSERT_TRUE(container.has_value());
    auto merged = fts::FtsFieldReader::Open(*container, 0);
    ASSERT_TRUE(merged.has_value());
    auto verified = (*merged)->verify(workspace_);
    ASSERT_TRUE(verified.ok()) << verified.message();
    auto missing = (*merged)->document(0);
    ASSERT_TRUE(missing.has_value());
    EXPECT_FALSE(missing->present);
    EXPECT_EQ(0, missing->length);
    auto beta = (*merged)->lookup("beta");
    ASSERT_TRUE(beta.has_value());
    auto postings = (*merged)->postings(*beta);
    ASSERT_TRUE(postings.has_value());
    fts::BM25Scorer scorer;
    scorer.update_stats(4, 5);
    for (uint32_t expected : {1u, 2u, 3u}) {
      auto doc = (*postings)->next();
      ASSERT_TRUE(doc && doc->has_value());
      EXPECT_EQ(expected, (**doc).doc);
      EXPECT_EQ(1, (**doc).tf);
      auto length = (*postings)->doc_length();
      ASSERT_TRUE(length.has_value());
      EXPECT_EQ(expected == 2 ? 3 : 1, *length);
      auto positions = (*postings)->positions();
      ASSERT_TRUE(positions.has_value());
      auto position = (*positions)->next();
      ASSERT_TRUE(position && position->has_value());
      EXPECT_EQ(expected == 2 ? 2 : 0, **position);
      EXPECT_FLOAT_EQ(scorer.score(3, 1, *length),
                      (*merged)->score(3, 1, *length));
    }
    auto end = (*postings)->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_FALSE(end->has_value());
  }
}

TEST(FtsMergeBudgetTest, AdmitsTwoMaximumReadableLegacyPostings) {
  fts::FtsMergeBudget budget;
  const uint64_t posting =
      fts::kFtsLegacyCursorWorkspace + fts::kFtsLegacyValueBudget;
  EXPECT_TRUE(budget.add(posting));
  EXPECT_TRUE(budget.add(posting));
  EXPECT_FALSE(budget.add(1));
  // A long key can occupy both the decoder's slot and the RocksDB iterator.
  fts::FtsMergeBudget large_keys;
  EXPECT_TRUE(large_keys.add(fts::FtsSourceWorkspaceBound(false)));
  EXPECT_FALSE(large_keys.add(posting));
}

TEST(FtsMergeBudgetTest, ProbesOnlyConflictingBoundsOnce) {
  fts::FtsCompactionBudget group;
  const auto largest = fts::FtsSourceWorkspaceBound(false);
  const auto small = fts::kFtsLegacyCursorWorkspace + 100;
  int scanned = 0;
  auto short_terms = [&] {
    ++scanned;
    return small;
  };
  fts::FtsCompactionBudget::Estimate first{largest, short_terms};
  ASSERT_TRUE(group.add(first));
  EXPECT_EQ(0, scanned);
  fts::FtsCompactionBudget::Estimate second{largest, short_terms};
  ASSERT_TRUE(group.add(second));
  EXPECT_EQ(2, scanned);
  fts::FtsCompactionBudget::Estimate third{small, short_terms};
  ASSERT_TRUE(group.add(third));
  EXPECT_EQ(2, scanned);
  int failed_scans = 0;
  fts::FtsCompactionBudget::Estimate unreadable{largest, [&] {
                                                  ++failed_scans;
                                                  return largest;
                                                }};
  EXPECT_FALSE(group.add(unreadable));
  EXPECT_EQ(3, scanned);
  EXPECT_EQ(1, failed_scans);
  group = {};
  EXPECT_TRUE(group.add(unreadable));
  EXPECT_EQ(1, failed_scans);
}

TEST(FtsMergeBudgetTest, AFieldCanStillRefineAnInputAfterAnotherFieldSplits) {
  const auto largest = fts::FtsSourceWorkspaceBound(false);
  const auto small = fts::kFtsLegacyCursorWorkspace + 128;
  int probes = 0;
  // A heap-backed function, like a probe owning a RocksDB field handle, is
  // transferred by a move even on libraries that copy trivial small closures.
  std::array<uint64_t, 16> measured{small};
  auto measure = [measured, &probes] {
    ++probes;
    return measured.front();
  };
  fts::FtsCompactionBudget::Estimate narrow{largest, measure};
  fts::FtsCompactionBudget first, second;
  fts::FtsCompactionBudget::Estimate wide{largest, {}};
  ASSERT_TRUE(second.add(wide));
  ASSERT_TRUE(first.add(narrow));
  EXPECT_FALSE(second.add(wide));
  EXPECT_EQ(0, probes);
  // The same segment starts a new group after the second field rejected it.
  first = {};
  ASSERT_TRUE(first.add(narrow));
  fts::FtsCompactionBudget::Estimate next{small, {}};
  EXPECT_TRUE(first.add(next));
  EXPECT_EQ(1, probes);
}

TEST_F(FtsGenerationTest, ManySmallSourcesFitTheMergeWorkspace) {
  auto custom = source_->prepare_custom(target(), fields_,
                                        fts::FtsRetirementQueue::Create());
  ASSERT_TRUE(custom.has_value()) << custom.error().message();
  auto immutable = (*custom)->open_source("title", 3, {}, workspace_);
  ASSERT_TRUE(immutable.has_value());
  ASSERT_TRUE(source_->seal_all().ok());
  uint32_t row = 0;
  auto legacy = fts::OpenLegacyFtsFieldSource(
      source_->get("title"), 3,
      [&]() -> Result<std::optional<bool>> {
        if (row == 3) {
          return std::optional<bool>{};
        }
        return std::optional<bool>{row++ != 1};
      },
      fts::kFtsLegacyValueBudget, workspace_);
  ASSERT_TRUE(legacy.has_value());
  auto legacy_field = source_->get("title");
  ASSERT_TRUE(legacy_field->ctx()->flush().ok());
  const auto planned = fts::LegacyFtsWorkspaceBound(legacy_field);
  EXPECT_GE(planned, (*legacy)->term_workspace_limit());
  EXPECT_LT(planned, 1u << 20);
  EXPECT_EQ((*legacy)->term_workspace_limit(),
            fts::MeasureLegacyFtsWorkspace(legacy_field));
  for (size_t count : {8u, 65u, 129u}) {
    SCOPED_TRACE(count);
    std::vector<fts::FtsFieldSource::Ptr> inputs(
        count, count == 8 ? *legacy : *immutable);
    inputs.front() = *immutable;
    const auto path = path_ + "/many-" + std::to_string(count) + ".zfts";
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    auto writer = fts::FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(writer.has_value());
    auto merged =
        fts::MergeFtsField(inputs, {}, fts::FtsMergePolicy::kCompact,
                           (*immutable)->metadata(), writer->get(), 0);
    if (count == 129) {
      ASSERT_FALSE(merged.has_value());
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, merged.error().code());
      continue;
    }
    ASSERT_TRUE(merged.has_value()) << merged.error().message();
    EXPECT_EQ(count * 3, merged->scoring_document_count);
    EXPECT_EQ(count * 2, merged->present_count);
    EXPECT_EQ(count * 4, merged->total_tokens);
    fts::format::Metadata metadata;
    metadata.base_id[0] = 42;
    metadata.base_generation = 1;
    metadata.row_count = count * 3;
    metadata.fields.push_back(*merged);
    ASSERT_TRUE((*writer)->finish(metadata).ok());
    auto file = fts::FtsContainerReader::Open(path, true);
    ASSERT_TRUE(file.has_value());
    auto field = fts::FtsFieldReader::Open(*file, 0);
    ASSERT_TRUE(field.has_value());
    ASSERT_TRUE((*field)->verify(workspace_).ok());
    auto beta = (*field)->lookup("beta");
    ASSERT_TRUE(beta.has_value());
    auto postings = (*field)->postings(*beta);
    ASSERT_TRUE(postings.has_value());
    for (uint32_t segment = 0; segment < count; ++segment) {
      for (uint32_t local : {0u, 2u}) {
        auto doc = (*postings)->next();
        ASSERT_TRUE(doc && doc->has_value());
        EXPECT_EQ(segment * 3 + local, (**doc).doc);
      }
    }
    auto end = (*postings)->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_FALSE(end->has_value());
  }
}

TEST_F(FtsGenerationTest,
       LegacySourceRejectsMissingPresenceAndWorkspaceOverflow) {
  ASSERT_TRUE(source_->seal_all().ok());
  auto field = source_->get("title");
  for (int failure = 0; failure < 4; ++failure) {
    uint32_t row = 0;
    auto input = fts::OpenLegacyFtsFieldSource(
        field, 3,
        [&]() -> Result<std::optional<bool>> {
          if (failure == 2) {
            return tl::make_unexpected(Status{StatusCode::UNAVAILABLE,
                                              "injected forward read failure"});
          }
          if (row == (failure == 0 ? 2u : 3u)) {
            return std::optional<bool>{};
          }
          const bool present = failure != 1 && row != 1;
          ++row;
          return std::optional<bool>{present};
        },
        failure == 3 ? 1 : 8 * 1024 * 1024, workspace_);
    ASSERT_FALSE(input.has_value());
    EXPECT_EQ(failure == 3 ? StatusCode::RESOURCE_EXHAUSTED
                           : (failure == 2 ? StatusCode::UNAVAILABLE
                                           : StatusCode::INTERNAL_ERROR),
              input.error().code());
  }
}

TEST_F(FtsGenerationTest, PureRewritePreservesMissingRowsAndExactScores) {
  ASSERT_TRUE(source_->seal_all().ok());
  for (const auto &name : {"title", "body"}) {
    uint32_t row = 0;
    const bool title = std::string(name) == "title";
    auto input = fts::OpenLegacyFtsFieldSource(
        source_->get(name), 3,
        [&]() -> Result<std::optional<bool>> {
          if (row == 3) {
            return std::optional<bool>{};
          }
          return std::optional<bool>{row++ != 1 || !title};
        },
        fts::kFtsLegacyValueBudget, workspace_);
    ASSERT_TRUE(input.has_value());
    const auto output = path_ + "/rewrite.zfts";
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(output));
    auto writer = fts::FtsContainerWriter::Create(dumper, 4096, workspace_);
    ASSERT_TRUE(writer.has_value());
    fts::format::FieldMetadata identity;
    identity.id[0] = 1;
    identity.incarnation[0] = 2;
    identity.name = name;
    auto result =
        fts::MergeFtsField({*input}, {}, fts::FtsMergePolicy::kRewrite,
                           identity, writer->get(), 0);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(title ? 2 : 3, result->scoring_document_count);
    EXPECT_EQ(title ? 4 : 3, result->total_tokens);
    fts::format::Metadata metadata;
    metadata.base_id[0] = 8;
    metadata.base_generation = 1;
    metadata.row_count = 3;
    metadata.fields.push_back(*result);
    ASSERT_TRUE((*writer)->finish(metadata).ok());
    for (bool mmap : {false, true}) {
      auto container = fts::FtsContainerReader::Open(output, mmap);
      ASSERT_TRUE(container.has_value());
      auto field = fts::FtsFieldReader::Open(*container, 0);
      ASSERT_TRUE(field.has_value());
      ASSERT_TRUE((*field)->verify(workspace_).ok());
      auto empty = (*field)->document(1);
      ASSERT_TRUE(empty.has_value());
      EXPECT_EQ(!title, empty->present);
      EXPECT_EQ(0, empty->length);
      fts::FtsColumnIndexer actual;
      ASSERT_TRUE(actual.open_reader(*field).has_value());
      for (const auto &term : {"alpha", "beta"}) {
        auto expected = source_->get(name)->search(fts::TermNode(term), {});
        auto found = actual.search(fts::TermNode(term), {});
        ASSERT_TRUE(expected && found);
        ASSERT_EQ(expected->size(), found->size());
        for (size_t i = 0; i < expected->size(); ++i) {
          EXPECT_EQ((*expected)[i].doc_id, (*found)[i].doc_id);
          EXPECT_EQ((*expected)[i].score, (*found)[i].score);
        }
      }
    }
  }
}

TEST_F(FtsGenerationTest, RebuildWritesActiveTailIntoFinalFieldOrdinal) {
  auto files = fts::FtsRetirementQueue::Create();
  auto existing = source_->prepare_custom(target(), fields_, files);
  ASSERT_TRUE(existing);
  CollectionSchema schema("private");
  ASSERT_TRUE(schema.add_field(fields_[0]).ok());
  for (bool use_run : {false, true}) {
    auto builder = fts::FtsWritingIndex::Open(path_, 3, 7, false, schema, files,
                                              files->read_budget());
    ASSERT_TRUE(builder);
    const std::vector<std::optional<std::string_view>> values{
        "alpha alpha beta", std::nullopt, "beta"};
    for (size_t row = 0; row < values.size(); ++row) {
      auto pending = (*builder)->prepare({values[row]});
      ASSERT_TRUE(pending);
      (*builder)->apply(**pending);
      pending->reset();
      if (use_run && row == 0) {
        ASSERT_TRUE((*builder)->flush().ok());
      }
    }
    const auto run_bytes = (*builder)->io_stats().flush_output_bytes;
    auto output = FtsIndexer::PrepareGeneration(
        target(), {fields_[1], fields_[0]}, files,
        [&](fts::format::FieldMetadata field, fts::FtsContainerWriter *writer,
            uint32_t ordinal) -> Result<fts::format::FieldMetadata> {
          if (field.name == "title") {
            return (*builder)->finish_rebuilt_field(std::move(field), writer,
                                                    ordinal);
          }
          auto source =
              (*existing)->open_source(field.name, 3, {}, writer->workspace());
          if (!source) {
            return tl::make_unexpected(source.error());
          }
          return FtsIndexer::RewriteField(*source, 3, std::move(field), writer,
                                          ordinal);
        },
        {});
    ASSERT_TRUE(output) << output.error().message();
    EXPECT_EQ(run_bytes, (*builder)->io_stats().flush_output_bytes);
    for (const auto &name : {"title", "body"}) {
      fts::PhraseNode phrase;
      phrase.terms = {"alpha", "beta"};
      auto original = (*existing)->get(name)->search(phrase, {});
      auto rebuilt = (*output)->get(name)->search(phrase, {});
      ASSERT_TRUE(original && rebuilt);
      ASSERT_EQ(original->size(), 1);
      ASSERT_EQ(rebuilt->size(), original->size());
      EXPECT_EQ((*original)[0].doc_id, (*rebuilt)[0].doc_id);
      EXPECT_EQ((*original)[0].score, (*rebuilt)[0].score);
    }
  }
}

TEST_F(FtsGenerationTest, RewrittenGenerationPreservesFieldsAndReopens) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto original = source_->prepare_custom(target(), fields_, retirement);
  ASSERT_TRUE(original.has_value());
  ASSERT_TRUE(source_->seal_all().ok());
  fts::format::FieldMetadata original_title;
  std::weak_ptr<fts::FtsFieldSource> previous;
  auto open_source = [&](size_t, const FieldSchema::Ptr &field,
                         const auto &workspace) {
    EXPECT_TRUE(previous.expired());
    uint32_t row = 0;
    auto source = field->name() == "title"
                      ? (*original)->open_source("title", 3, {}, workspace_)
                      : source_->open_source(
                            "body", 3,
                            [&]() -> Result<std::optional<bool>> {
                              if (row++ < 3) {
                                return std::optional<bool>{true};
                              }
                              return std::optional<bool>{};
                            },
                            workspace);
    if (source) {
      previous = *source;
      if (field->name() == "title") {
        original_title = (*source)->metadata();
      }
    }
    return source;
  };
  auto rewritten =
      FtsIndexer::PrepareMerged(target(), fields_, 1, open_source, {},
                                fts::FtsMergePolicy::kRewrite, retirement);
  ASSERT_TRUE(rewritten.has_value()) << rewritten.error().message();
  auto reference = target();
  reference.block = *(*rewritten)->custom_block();
  EXPECT_NE((*original)->custom_block()->fts_base_->base_id,
            reference.block.fts_base_->base_id);
  auto reopened = FtsIndexer::OpenCustom(reference, fields_, retirement);
  ASSERT_TRUE(reopened.has_value());
  auto new_title = (*reopened)->open_source("title", 3, {}, workspace_);
  ASSERT_TRUE(new_title.has_value());
  EXPECT_EQ(original_title.id, (*new_title)->metadata().id);
  EXPECT_EQ(original_title.incarnation, (*new_title)->metadata().incarnation);
  for (const auto &name : {"title", "body"}) {
    auto expected = source_->get(name)->search(fts::TermNode("beta"), {});
    auto actual = (*reopened)->get(name)->search(fts::TermNode("beta"), {});
    ASSERT_TRUE(expected && actual);
    ASSERT_EQ(expected->size(), actual->size());
    for (size_t i = 0; i < actual->size(); ++i) {
      EXPECT_EQ((*expected)[i].doc_id, (*actual)[i].doc_id);
      EXPECT_EQ((*expected)[i].score, (*actual)[i].score);
    }
  }
  auto mismatch = target(false, 4);
  EXPECT_FALSE(FtsIndexer::PrepareMerged(mismatch, fields_, 1, open_source, {},
                                         fts::FtsMergePolicy::kRewrite,
                                         retirement)
                   .has_value());
}

TEST_F(FtsGenerationTest, FailedSnapshotCopyReleasesOnlyItsNewDirectory) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto generation = source_->prepare_custom(target(), fields_, retirement);
  ASSERT_TRUE(generation);
  // Only the immutable source is needed now. Hide its relative pathname
  // without unlinking a mapped file, including on Windows.
  source_.reset();
  const auto snapshot = std::filesystem::absolute(path_) / "retry-snapshot";
  const auto initial = std::filesystem::current_path();
  {
    auto restore = ailego::ScopeGuard::Make(
        [&] { std::filesystem::current_path(initial); });
    std::filesystem::current_path(workspace_->directory());
    EXPECT_FALSE((*generation)->create_snapshot(snapshot.u8string()).ok());
    EXPECT_FALSE(std::filesystem::exists(snapshot));
  }
  ASSERT_TRUE((*generation)->create_snapshot(snapshot.u8string()).ok());
  EXPECT_FALSE((*generation)->create_snapshot(snapshot.u8string()).ok());
  EXPECT_FALSE(std::filesystem::is_empty(snapshot));
}

TEST_F(FtsGenerationTest, ImmutableSnapshotSurvivesSourceRetirement) {
  auto retirement = fts::FtsRetirementQueue::Create();
  for (bool mmap : {false, true}) {
    auto generation =
        source_->prepare_custom(target(mmap), fields_, retirement);
    ASSERT_TRUE(generation.has_value());
    auto snapshot = target(mmap);
    snapshot.block = *(*generation)->custom_block();
    snapshot.segment_path =
        path_ + (mmap ? "/snapshot-mmap" : "/snapshot-buffer");
    auto status = (*generation)->create_snapshot(snapshot.segment_path);
    ASSERT_TRUE(status.ok()) << status.message();
    // Existing snapshot destinations are never silently overwritten.
    EXPECT_FALSE((*generation)->create_snapshot(snapshot.segment_path).ok());
    const auto original_path = (*generation)->working_dir();
    (*generation)->retire_files();
    generation->reset();
    retirement->retry();
    EXPECT_FALSE(std::filesystem::exists(original_path));
    auto copy = FtsIndexer::OpenCustom(snapshot, fields_, retirement);
    ASSERT_TRUE(copy.has_value()) << copy.error().message();
    for (const auto &name : {"title", "body"}) {
      auto expected = source_->get(name)->search(fts::TermNode("beta"), {});
      auto actual = (*copy)->get(name)->search(fts::TermNode("beta"), {});
      ASSERT_TRUE(expected && actual);
      ASSERT_EQ(expected->size(), actual->size());
      for (size_t i = 0; i < actual->size(); ++i) {
        EXPECT_EQ((*expected)[i].doc_id, (*actual)[i].doc_id);
        EXPECT_EQ((*expected)[i].score, (*actual)[i].score);
      }
    }
  }
}

TEST_F(FtsGenerationTest, ReopenRequiresExactDescriptorAndAnalysisIdentity) {
  auto retirement = fts::FtsRetirementQueue::Create();
  auto prepared = source_->prepare_custom(target(), fields_, retirement);
  ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
  auto committed = target();
  committed.block = *(*prepared)->custom_block();
  for (int mismatch = 0; mismatch < 5; ++mismatch) {
    auto bad = committed;
    if (mismatch == 0) {
      bad.block.fts_base_->metadata_digest[0] ^= 1;
    } else if (mismatch == 1) {
      ++bad.segment_id;
    } else if (mismatch == 2) {
      ++bad.block.fts_base_->row_count;
    } else if (mismatch == 3) {
      ++bad.block.fts_base_->generation;
    } else {
      bad.block.fts_base_->required_features = 1;
    }
    EXPECT_FALSE(FtsIndexer::OpenCustom(bad, fields_, retirement).has_value());
  }
  auto changed = fields_;
  changed[0] = std::make_shared<FieldSchema>(
      "title", DataType::STRING, true,
      std::make_shared<FtsIndexParams>("standard"));
  EXPECT_FALSE(
      FtsIndexer::OpenCustom(committed, changed, retirement).has_value());
  EXPECT_FALSE(
      source_->prepare_custom(target(), changed, retirement).has_value());
  EXPECT_FALSE((*prepared)->insert("title", 3, "later").ok());
}

TEST_F(FtsGenerationTest, RejectsOversizedConfigurationBeforeCreatingFiles) {
  auto retirement = fts::FtsRetirementQueue::Create();
  for (bool many_filters : {false, true}) {
    for (const auto &field : fields_) {
      auto params =
          std::static_pointer_cast<FtsIndexParams>(field->index_params());
      if (many_filters) {
        params->set_filters(
            std::vector<std::string>(fts::format::kMetadataBudget / 2, ""));
      } else {
        // Each field fits separately; the complete generation must fit too.
        params->set_extra_params(
            std::string(fts::format::kMetadataBudget / 2, 'x'));
      }
    }
    bool created = false;
    auto rejected = source_->prepare_custom(target(), fields_, retirement,
                                            [&](auto, const auto &) {
                                              created = true;
                                              return Status::OK();
                                            });
    EXPECT_FALSE(rejected.has_value());
    if (!rejected) {
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, rejected.error().code());
    }
    EXPECT_FALSE(created);
    for (const auto &field : fields_) {
      auto params =
          std::static_pointer_cast<FtsIndexParams>(field->index_params());
      params->set_extra_params("");
      params->set_filters({"lowercase"});
    }
  }
  EXPECT_TRUE(
      source_->prepare_custom(target(), fields_, retirement).has_value());
}

TEST_F(FtsGenerationTest, RetirementWaitsForReopenedAndQueryOwners) {
  bool allow_remove = false;
  auto retirement = fts::FtsRetirementQueue::Create([&](const std::string &) {
    return allow_remove ? Status::OK() : Status::InternalError("unlink failed");
  });
  CollectionSchema schema("writing");
  ASSERT_TRUE(schema.add_field(fields_.front()).ok());
  for (bool mmap : {false, true}) {
    SCOPED_TRACE(mmap);
    allow_remove = false;
    auto prepared = source_->prepare_custom(target(mmap), fields_, retirement);
    ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
    auto reference = target(mmap);
    reference.block = *(*prepared)->custom_block();
    const auto path = (*prepared)->working_dir();
    const auto bytes = std::filesystem::file_size(path);
    ASSERT_GT(bytes, 0u);
    fts::FtsWritingOptions limits;
    limits.max_uncheckpointed_bytes = limits.max_retired_bytes = bytes;
    auto writer =
        fts::FtsWritingIndex::Open(path_, 9, 1, mmap, schema, retirement,
                                   retirement->read_budget(), limits);
    ASSERT_TRUE(writer) << writer.error().message();
    auto reopened = FtsIndexer::OpenCustom(reference, fields_, retirement);
    ASSERT_TRUE(reopened.has_value());
    EXPECT_FALSE((*writer)->needs_checkpoint(0));
    EXPECT_EQ(0u, retirement->retired_bytes());
    (*prepared)->preserve_files();
    if (mmap) {
      // Recreate the file owner as on collection reopen.
      prepared->reset();
      reopened->reset();
      reopened = FtsIndexer::OpenCustom(reference, fields_, retirement);
      ASSERT_TRUE(reopened);
    }
    auto query_owner = (*reopened)->get("title");
    (*reopened)->retire_files();
    EXPECT_EQ(bytes, retirement->retired_bytes());
    EXPECT_EQ(0u, retirement->uncheckpointed_bytes());
    prepared->reset();
    EXPECT_TRUE(std::filesystem::exists(path));
    reopened->reset();
    EXPECT_TRUE(std::filesystem::exists(path));
    auto found = query_owner->search(fts::TermNode("beta"), {});
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(2, found->size());
    auto blocked = (*writer)->prepare({"next"});
    ASSERT_FALSE(blocked);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, blocked.error().code());
    query_owner.reset();
    EXPECT_EQ(0u, retirement->retry());
    EXPECT_EQ(bytes, retirement->retired_bytes());
    allow_remove = true;
    retirement->retry();
    EXPECT_EQ(0u, retirement->retired_bytes());
    EXPECT_TRUE((*writer)->prepare({"next"}));
    EXPECT_FALSE(std::filesystem::exists(path));
  }
}

TEST_F(FtsGenerationTest, AbandonedSealedFileIsChargedUntilDeletion) {
  bool allow_remove = false;
  auto queue = fts::FtsRetirementQueue::Create([&](const std::string &) {
    return allow_remove ? Status::OK() : Status::InternalError("unlink failed");
  });
  auto candidate = source_->prepare_custom(target(), fields_, queue);
  ASSERT_TRUE(candidate);
  const auto path = (*candidate)->working_dir();
  const auto bytes = std::filesystem::file_size(path);
  EXPECT_EQ(0u, queue->uncheckpointed_bytes());
  EXPECT_EQ(0u, queue->retired_bytes());
  candidate->reset();
  EXPECT_EQ(0u, queue->retry());
  EXPECT_EQ(bytes, queue->retired_bytes());
  allow_remove = true;
  EXPECT_EQ(1u, queue->retry());
  EXPECT_EQ(0u, queue->retired_bytes());
  EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(FtsGenerationTest, LegacyRetirementWaitsForContextHeldByQuery) {
  source_.reset();
  auto retirement = fts::FtsRetirementQueue::Create();
  const auto path = path_ + "/mutable";
  source_ = FtsIndexer::CreateAndOpen(path, fields_, false, false, retirement);
  ASSERT_NE(nullptr, source_);
  auto query_owner = source_->get("title");
  source_->retire_files();
  source_.reset();
  EXPECT_TRUE(std::filesystem::exists(path));
  auto found = query_owner->search(fts::TermNode("beta"), {});
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(2, found->size());
  query_owner.reset();
  retirement->retry();
  EXPECT_FALSE(std::filesystem::exists(path));
}

}  // namespace
}  // namespace zvec
