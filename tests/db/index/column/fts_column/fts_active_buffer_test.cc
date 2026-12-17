// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/column/fts_column/fts_active_buffer.h"
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_document_spill.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/fts_column/fts_writing_reader.h"

namespace zvec::fts {
namespace {

TEST(ActiveBufferTest, LongCjkDocumentCanBeAppliedInMemoryAndThroughSpill) {
  const std::string path{"fts_cjk_spill.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  auto retirement = FtsRetirementQueue::Create();
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  CollectionSchema schema("cjk");
  auto field = std::make_shared<FieldSchema>(
      "body", DataType::STRING, true,
      std::make_shared<zvec::FtsIndexParams>("standard"));
  ASSERT_TRUE(schema.add_field(field).ok());
  std::string input;
  for (size_t i = 0; i < 22000; ++i) {
    input += "中";
  }
  for (const bool spill : {false, true}) {
    FtsWritingOptions options;
    options.active_bytes = spill ? 16384 : 4u << 20;
    options.prepare_bytes = 4u << 20;
    auto budget = std::make_shared<FtsReadBudget>(8u << 20);
    auto writer = FtsWritingIndex::Open(path, 1, 2, true, schema, retirement,
                                        budget, options);
    ASSERT_TRUE(writer);
    auto doc = (*writer)->prepare({input});
    ASSERT_TRUE(doc) << doc.error().message();
    (*writer)->apply(**doc);
    EXPECT_EQ(spill, (*writer)->run_file_bytes() != 0);
    auto root = (*writer)->checkpoint(1);
    ASSERT_TRUE(root && root->runs.size() == 1);
    auto run =
        FtsRun::Open(path, true, 1, 2, root->runs.front(), retirement, budget);
    ASSERT_TRUE(run);
    auto reader = (*run)->reader(0);
    ASSERT_TRUE(reader);
    auto term = (*reader)->lookup("中");
    ASSERT_TRUE(term && *term);
    auto postings = (*term)->postings();
    ASSERT_TRUE(postings);
    ASSERT_EQ(0u, *(*postings)->next());
    EXPECT_EQ(22000u, (*postings)->payload()->tf);
    auto positions = (*term)->positions(0);
    ASSERT_TRUE(positions);
    EXPECT_EQ(21999u, **(*positions)->seek_ge(21999));
  }
}

TEST(ActiveBufferTest, CancellingASpilledRowReleasesItsDiskCharge) {
  const std::string path{"fts_cancel_spill.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  auto files = FtsRetirementQueue::Create();
  CollectionSchema schema("cancel");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true,
                      std::make_shared<zvec::FtsIndexParams>("whitespace")))
                  .ok());
  FtsWritingOptions options;
  options.active_bytes = 16384;
  auto writer = FtsWritingIndex::Open(path, 1, 2, false, schema, files,
                                      files->read_budget(), options);
  ASSERT_TRUE(writer);
  std::string input;
  for (size_t i = 0; i < 22000; ++i) {
    input += "a ";
  }
  auto doc = (*writer)->prepare({input});
  ASSERT_TRUE(doc);
  const auto prepare = static_cast<size_t>(FtsWriteBudget::Part::Prepare);
  EXPECT_EQ(options.document_spill_bytes,
            (*writer)->memory_usage().current[prepare]);
  ASSERT_GT(files->uncheckpointed_bytes(), 0u);
  (*writer)->cancel(std::move(*doc));
  EXPECT_EQ(0u, (*writer)->memory_usage().current[prepare]);
  EXPECT_EQ(0u, files->pending());
  EXPECT_EQ(0u, files->uncheckpointed_bytes());
  EXPECT_EQ(0u, (*writer)->rows());
  auto next = (*writer)->prepare({"next"});
  ASSERT_TRUE(next);
  (*writer)->apply(**next);
  EXPECT_EQ(1u, (*writer)->rows());
}

std::shared_ptr<FtsActiveBuffer> MakeBuffer(
    size_t active_bytes = 64 * 1024,
    std::shared_ptr<FtsWriteBudget> budget = {}) {
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{});
  FieldSchemaPtrList fields;
  for (const auto *name : {"first", "second"}) {
    fields.push_back(
        std::make_shared<FieldSchema>(name, DataType::STRING, true, params));
  }
  auto buffer = FtsActiveBuffer::Create(fields, active_bytes, 1024 * 1024,
                                        std::move(budget));
  return buffer ? *buffer : nullptr;
}

TEST(ActiveBufferTest, RepeatedTermFitsFullDocumentHashTable) {
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{});
  auto field =
      std::make_shared<FieldSchema>("body", DataType::STRING, true, params);
  auto buffer = FtsActiveBuffer::Create({field}, 65536, 3072);
  ASSERT_TRUE(buffer);
  auto doc = (*buffer)->prepare({"a b c d e f g h a b"});
  ASSERT_TRUE(doc) << doc.error().message();
  (*buffer)->apply(**doc);
  auto reader = (*buffer)->reader(0);
  ASSERT_TRUE(reader);
  auto term = (*reader)->lookup("b");
  ASSERT_TRUE(term && *term);
  auto positions = (*term)->positions(0);
  ASSERT_TRUE(positions);
  EXPECT_EQ(1u, **(*positions)->next());
  EXPECT_EQ(9u, **(*positions)->next());
}

TEST(ActiveBufferTest, AuxiliaryPositionsFollowPrimaryAcrossInlinePromotion) {
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{"code"});
  auto field =
      std::make_shared<FieldSchema>("body", DataType::STRING, true, params);
  auto buffer = FtsActiveBuffer::Create({field}, 65536, 1u << 20);
  ASSERT_TRUE(buffer);
  for (const auto text : {"key_x key", "key_x key_x key key_x key"}) {
    auto doc = (*buffer)->prepare({text});
    ASSERT_TRUE(doc);
    (*buffer)->apply(**doc);
  }
  auto reader = (*buffer)->reader(0);
  ASSERT_TRUE(reader);
  auto term = (*reader)->lookup("key");
  ASSERT_TRUE(term && *term);
  const std::vector<std::vector<uint32_t>> expected{
      {1, UINT32_MAX}, {2, 4, UINT32_MAX, UINT32_MAX, UINT32_MAX}};
  for (uint32_t row = 0; row < expected.size(); ++row) {
    auto positions = (*term)->positions(row);
    ASSERT_TRUE(positions);
    for (uint32_t pos : expected[row]) {
      auto next = (*positions)->next();
      ASSERT_TRUE(next && *next);
      EXPECT_EQ(pos, **next);
    }
    EXPECT_FALSE(*(*positions)->next());
  }
}

TEST(ActiveBufferTest, SpillKeepsAuxiliaryPositionsAfterPrimaryPositions) {
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{"code"});
  auto field =
      std::make_shared<FieldSchema>("body", DataType::STRING, true, params);
  auto schema =
      FtsWritingSchema::Open({field}, std::make_shared<FtsWriteBudget>());
  ASSERT_TRUE(schema);
  auto source =
      PrepareSpilledFtsDocument(**schema, {"key_x key_x key key_x key"}, 65536);
  ASSERT_TRUE(source);
  auto terms = source->front().front()->terms();
  ASSERT_TRUE(terms);
  auto key = (*terms)->next();
  ASSERT_TRUE(key && *key);
  ASSERT_EQ("key", (**key).key);
  auto positions = (**key).reader->positions(0);
  ASSERT_TRUE(positions);
  for (uint32_t expected : {2u, 4u, UINT32_MAX, UINT32_MAX, UINT32_MAX}) {
    auto next = (*positions)->next();
    ASSERT_TRUE(next && *next);
    EXPECT_EQ(expected, **next);
  }
  EXPECT_FALSE(*(*positions)->next());
}

TEST(ActiveBufferTest, InlineAndChunkedPositionsPreserveLargeGaps) {
  auto buffer = MakeBuffer();
  ASSERT_TRUE(buffer);
  std::string text;
  std::vector<uint32_t> expected;
  for (uint32_t pos = 0; pos < 500; ++pos) {
    // The two-byte gap to position 300 straddles the first chunk.
    if (pos < 23 || pos == 300 || pos >= 450) {
      expected.push_back(pos);
      text.append("key ");
    } else {
      text.append("gap ");
    }
  }
  for (std::string_view input :
       {std::string_view("key"), std::string_view("key key"),
        std::string_view(text)}) {
    auto doc = buffer->prepare({input, std::nullopt});
    ASSERT_TRUE(doc);
    buffer->apply(**doc);
  }
  auto reader = buffer->reader(0);
  ASSERT_TRUE(reader);
  auto term = (*reader)->lookup("key");
  ASSERT_TRUE(term && *term);
  for (uint32_t row = 0; row < 3; ++row) {
    auto positions = (*term)->positions(row);
    ASSERT_TRUE(positions);
    const size_t count = row == 2 ? expected.size() : row + 1;
    for (size_t i = 0; i < count; ++i) {
      auto pos = (*positions)->next();
      ASSERT_TRUE(pos && *pos);
      EXPECT_EQ(expected[i], **pos);
    }
    EXPECT_FALSE(*(*positions)->next());
  }
}

TEST(ActiveBufferTest,
     SingleTermTopKMatchesCandidateScoringAcrossRunAndActive) {
  const std::string path{"fts_term_collector.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  CollectionSchema schema("scores");
  auto params = std::make_shared<zvec::FtsIndexParams>("whitespace");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true, params))
                  .ok());
  auto files = FtsRetirementQueue::Create();
  auto writer = FtsWritingIndex::Open(path, 1, 2, false, schema, files,
                                      files->read_budget());
  ASSERT_TRUE(writer);
  const std::vector<std::string_view> docs{
      "key", "key key", "other", "key", "key rare rare", "key", "key"};
  for (size_t i = 0; i < docs.size(); ++i) {
    if (i == 3) {
      ASSERT_TRUE((*writer)->flush().ok());
    }
    auto row = (*writer)->prepare({docs[i]});
    ASSERT_TRUE(row);
    (*writer)->apply(**row);
  }
  auto reader = (*writer)->reader("body");
  ASSERT_TRUE(reader);
  TermNode node("key");
  node.boost = 1.27f;
  for (uint32_t k : {2u, 10u}) {
    for (bool filtered : {false, true}) {
      FtsQueryParams query;
      query.topk = k;
      if (filtered) {
        query.filter = EasyIndexFilter::Create(
            [](uint64_t row) { return row == 1 || row == 5; });
      }
      auto hits = (*reader)->search(node, query);
      ASSERT_TRUE(hits);
      query.candidate_ids = std::vector<uint64_t>{0, 1, 2, 3, 4, 5, 6};
      auto scalar = (*reader)->search(node, query);
      ASSERT_TRUE(scalar);
      ASSERT_EQ(hits->size(), scalar->size());
      ASSERT_FALSE(hits->empty());
      for (size_t i = 0; i < scalar->size(); ++i) {
        EXPECT_EQ((*hits)[i].doc_id, (*scalar)[i].doc_id);
        EXPECT_EQ((*hits)[i].score, (*scalar)[i].score);
      }
    }
  }
}

TEST(ActiveBufferTest, ConcurrentPostingBatchesShareTheReadLimit) {
  auto budget = std::make_shared<FtsReadBudget>(3000);
  auto params = std::make_shared<zvec::FtsIndexParams>("standard");
  auto active = FtsActiveBuffer::Create(
      {std::make_shared<FieldSchema>("body", DataType::STRING, true, params)},
      65536, 1u << 20, {}, budget);
  ASSERT_TRUE(active);
  auto doc = (*active)->prepare({"one two"});
  ASSERT_TRUE(doc);
  (*active)->apply(**doc);
  auto part = (*active)->reader(0);
  ASSERT_TRUE(part);
  auto reader = OpenWritingFtsReader({*part}, {1}, budget);
  ASSERT_TRUE(reader);
  auto first = (*reader)->lookup("one");
  auto second = (*reader)->lookup("two");
  ASSERT_TRUE(first && second);
  {
    auto a = (*first)->postings();
    ASSERT_TRUE(a && (*a)->next_batch());
    auto b = (*second)->postings();
    ASSERT_TRUE(b);
    auto denied = (*b)->next_batch();
    ASSERT_FALSE(denied);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, denied.error().code());
  }
  auto retry = (*second)->postings();
  ASSERT_TRUE(retry && (*retry)->next_batch());
}

TEST(ActiveBufferTest, AnalyzerMetadataSurvivesWriterRotationAndPinnedReaders) {
  const std::string path{"fts_pinned_analysis.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  CollectionSchema schema("analysis");
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "standard", std::vector<std::string>(180, "lowercase"));
  for (size_t i = 0; i < 300; ++i) {
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                "body" + std::to_string(i), DataType::STRING, true, params))
            .ok());
  }
  auto files = FtsRetirementQueue::Create();
  auto budget = std::make_shared<FtsWriteBudget>();
  auto open = [&](uint32_t segment) {
    return FtsWritingIndex::Open(path, segment, 1, true, schema, files,
                                 files->read_budget(),
                                 FtsWritingOptions::WithBudget(budget));
  };
  auto writer = open(1);
  ASSERT_TRUE(writer) << writer.error().message();
  const auto metadata = static_cast<size_t>(FtsWriteBudget::Part::Metadata);
  const size_t schema_bytes = budget->usage().current[metadata];
  ASSERT_GT(schema_bytes, 0u);
  FtsWritingIndex::Fields values(300);
  values.back() = "ONE";
  auto doc = (*writer)->prepare(values);
  ASSERT_TRUE(doc) << doc.error().message();
  (*writer)->apply(**doc);
  auto pinned = (*writer)->reader("body299");
  ASSERT_TRUE(pinned);
  auto checkpoint = (*writer)->checkpoint(1);
  ASSERT_TRUE(checkpoint) << checkpoint.error().message();
  ASSERT_EQ(1u, checkpoint->row_frontier);
  auto successor = open(2);
  ASSERT_TRUE(successor) << successor.error().message();
  EXPECT_EQ(schema_bytes, budget->usage().current[metadata]);
  auto changed = schema.fts_fields();
  changed.push_back(
      std::make_shared<FieldSchema>("extra", DataType::STRING, true, params));
  {
    auto held = budget->reserve(
        FtsWriteBudget::Part::Metadata,
        budget->limit(FtsWriteBudget::Part::Metadata) - schema_bytes);
    ASSERT_TRUE(held);
    auto denied = FtsWritingSchema::Open(changed, budget);
    ASSERT_FALSE(denied);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, denied.error().code());
    EXPECT_TRUE(open(3));
  }
  EXPECT_TRUE(FtsWritingSchema::Open(changed, budget));
  doc = (*successor)->prepare(values);
  ASSERT_TRUE(doc) << doc.error().message();
  (*successor)->apply(**doc);
  EXPECT_EQ(1u, (*pinned)->total_docs());
  auto flushed = (*successor)->flush();
  EXPECT_TRUE(flushed.ok()) << flushed.message();
  {
    // Spill charges field identities and sort buffers but reuses all
    // previously admitted analyzers.
    auto analysis = FtsWritingSchema::Open(schema.fts_fields(), budget);
    ASSERT_TRUE(analysis);
    auto spilled = PrepareSpilledFtsDocument(**analysis, values, 1u << 20);
    ASSERT_TRUE(spilled) << spilled.error().message();
    EXPECT_EQ(1u, spilled->back().front()->statistics().total_tokens);
    EXPECT_EQ(schema_bytes, budget->usage().current[metadata]);
  }
  writer->reset();
  successor->reset();
  EXPECT_EQ(schema_bytes, budget->usage().current[metadata]);
  pinned->reset();
  EXPECT_EQ(0u, budget->usage().current[metadata]);
}

TEST(ActiveBufferTest, EmptyTermCursorOutlivesFrozenSourceAndBuffer) {
  auto buffer = MakeBuffer();
  ASSERT_TRUE(buffer);
  auto source = buffer->source(0);
  ASSERT_TRUE(source);
  auto terms = (*source)->terms();
  ASSERT_TRUE(terms);
  source->reset();
  buffer.reset();
  auto next = (*terms)->next();
  ASSERT_TRUE(next);
  EXPECT_FALSE(*next);
}

TEST(ActiveBufferTest, CollectionAdmissionFollowsPrepareAndPinnedFrozenOwner) {
  EXPECT_FALSE(
      MakeBuffer(65536, std::make_shared<FtsWriteBudget>(16384, 4096)));
  auto budget = std::make_shared<FtsWriteBudget>(65536, 1024 * 1024);
  auto first = MakeBuffer(65536, budget);
  auto second = MakeBuffer(65536, budget);
  ASSERT_TRUE(first && second);
  auto doc = first->prepare({"first", std::nullopt});
  ASSERT_TRUE(doc);
  EXPECT_FALSE(second->prepare({"blocked by prepare", std::nullopt}));
  first->apply(**doc);
  EXPECT_FALSE(second->prepare({"blocked by active", std::nullopt}));
  auto source = first->source(0);
  ASSERT_TRUE(source);
  first.reset();
  auto other = second->prepare({"second", std::nullopt});
  ASSERT_TRUE(other);
  second->apply(**other);
  ASSERT_TRUE(second->source(0));
  auto third = MakeBuffer(65536, budget);
  ASSERT_TRUE(third);
  auto third_doc = third->prepare({"third", std::nullopt});
  ASSERT_TRUE(third_doc);
  third->apply(**third_doc);
  ASSERT_TRUE(third->source(0));
  auto fourth = MakeBuffer(65536, budget);
  ASSERT_TRUE(fourth);
  auto fourth_doc = fourth->prepare({"fourth", std::nullopt});
  ASSERT_TRUE(fourth_doc);
  fourth->apply(**fourth_doc);
  EXPECT_FALSE(fourth->source(0));
  source->reset();
  ASSERT_TRUE(fourth->source(0));
  second.reset();
  third.reset();
  fourth.reset();
  const auto usage = budget->usage();
  for (size_t i = 0; i < usage.current.size(); ++i) {
    EXPECT_EQ(usage.current[i], 0u);
    if (i < static_cast<size_t>(FtsWriteBudget::Part::Flush)) {
      EXPECT_GT(usage.peak[i], 0u);
    }
  }
  EXPECT_EQ(usage.peak[static_cast<size_t>(FtsWriteBudget::Part::Frozen)],
            3 * usage.peak[static_cast<size_t>(FtsWriteBudget::Part::Active)]);
  EXPECT_GT(usage.peak_prepare_vectors, 0u);
}

TEST(ActiveBufferTest, CancellationAndAtomicMultifieldApply) {
  auto buffer = MakeBuffer();
  ASSERT_TRUE(buffer);
  {
    auto prepared = buffer->prepare({"never visible", "rollback"});
    ASSERT_TRUE(prepared);
    auto view = buffer->reader(0);
    ASSERT_TRUE(view);
    auto hidden = (*view)->lookup("never");
    ASSERT_TRUE(hidden);
    EXPECT_FALSE(*hidden);
    EXPECT_FALSE(buffer->prepare({"concurrent", std::nullopt}));
    EXPECT_FALSE(buffer->source(0));
  }
  EXPECT_EQ(buffer->rows(), 0u);
  const std::string huge(65536, 'x');
  EXPECT_FALSE(buffer->prepare({"must roll back", huge}));
  EXPECT_EQ(buffer->rows(), 0u);
  auto first = buffer->prepare({"a a a a a a a a a a a", std::nullopt});
  ASSERT_TRUE(first);
  buffer->apply(**first);
  auto second = buffer->prepare({std::nullopt, ""});
  ASSERT_TRUE(second);
  buffer->apply(**second);
  auto third = buffer->prepare({"b a", "c"});
  ASSERT_TRUE(third);
  buffer->apply(**third);
  auto source = buffer->source(0);
  auto empty = buffer->source(1);
  ASSERT_TRUE(source && empty);
  EXPECT_FALSE(buffer->prepare({"frozen", "cannot change"}));
  EXPECT_EQ((*source)->statistics().scoring_documents, 2u);
  EXPECT_EQ((*source)->statistics().total_tokens, 13u);
  ASSERT_TRUE((*empty)->document(0));
  EXPECT_FALSE((*empty)->document(0)->present);
  EXPECT_TRUE((*empty)->document(1)->present);
  EXPECT_EQ((*empty)->document(1)->length, 0u);
  auto view = buffer->reader(0);
  ASSERT_TRUE(view);
  auto term = (*view)->lookup("a");
  ASSERT_TRUE(term && *term);
  auto postings = (*term)->postings();
  ASSERT_TRUE(postings);
  EXPECT_EQ(*(*postings)->advance(0), 0u);
  EXPECT_EQ((*postings)->payload()->tf, 11u);
  auto positions = (*term)->positions(0);
  ASSERT_TRUE(positions);
  for (uint32_t pos = 0; pos < 11; ++pos) {
    EXPECT_EQ(**(*positions)->next(), pos);
  }
  EXPECT_FALSE(*(*positions)->next());
  EXPECT_EQ(*(*postings)->advance(1), 2u);
  EXPECT_EQ((*postings)->payload()->length, 2u);
  EXPECT_EQ(*(*postings)->next(), UINT32_MAX);
  EXPECT_EQ(*(*postings)->advance(0), UINT32_MAX);
  auto terms = (*source)->terms();
  ASSERT_TRUE(terms);
  for (auto key : {"a", "b"}) {
    auto head = (*terms)->next();
    ASSERT_TRUE(head && *head);
    EXPECT_EQ((**head).key, key);
  }
  EXPECT_FALSE(*(*terms)->next());
}

TEST(ActiveBufferTest, RowDirectoryGrowsOnePageAtATime) {
  auto buffer = MakeBuffer(64 * 1024);
  ASSERT_TRUE(buffer);
  // The old exponential row block needed another 32 KiB for two fields
  // at row 2047. The arena still has room for more than a thousand rows.
  for (size_t row = 0; row < 3200; ++row) {
    if (row == 2047 || row == 2111) {
      auto discarded = buffer->prepare({"absent", ""});
      ASSERT_TRUE(discarded);
    }
    auto document = buffer->prepare(
        {row % 2 ? std::optional<std::string_view>("") : std::nullopt, ""});
    ASSERT_TRUE(document) << row;
    buffer->apply(**document);
  }
  auto source = buffer->source(0);
  ASSERT_TRUE(source);
  for (size_t row = 0; row < 3200; ++row) {
    auto document = (*source)->document(row);
    ASSERT_TRUE(document);
    EXPECT_EQ(document->present, row % 2 != 0);
  }
}

TEST(ActiveBufferTest, FixedArenaCanFreezeAtCapacity) {
  auto buffer = MakeBuffer();
  ASSERT_TRUE(buffer);
  for (;;) {
    std::string key = "term-" + std::to_string(buffer->rows());
    auto doc = buffer->prepare({key, std::nullopt});
    if (!doc) {
      EXPECT_EQ(doc.error().code(), StatusCode::RESOURCE_EXHAUSTED);
      break;
    }
    buffer->apply(**doc);
  }
  EXPECT_GT(buffer->rows(), 10u);
  auto source = buffer->source(0);
  ASSERT_TRUE(source);
  const auto rows = buffer->rows();
  std::weak_ptr<FtsActiveBuffer> pin = buffer;
  buffer.reset();
  EXPECT_FALSE(pin.expired());
  EXPECT_EQ((*source)->metadata().term_count, rows);
}

TEST(ActiveBufferTest, PostingBatchesCrossWritingPartsAndRetainCursorPosition) {
  std::vector<FtsSegmentReader::Ptr> parts;
  for (uint32_t rows : {140u, 2u, 1u}) {
    auto buffer = MakeBuffer();
    ASSERT_TRUE(buffer);
    for (uint32_t row = 0; row < rows; ++row) {
      auto doc = buffer->prepare({rows == 2 ? "other" : "a a b", std::nullopt});
      ASSERT_TRUE(doc);
      buffer->apply(**doc);
    }
    auto reader = buffer->reader(0);
    ASSERT_TRUE(reader);
    parts.push_back(*reader);
  }
  auto reader = OpenWritingFtsReader(std::move(parts), {140, 2, 1});
  ASSERT_TRUE(reader && (*reader)->supports_batches());
  auto term = (*reader)->lookup("a");
  ASSERT_TRUE(term && *term);
  EXPECT_EQ((*term)->df(), 141u);
  auto cursor = (*term)->postings();
  ASSERT_TRUE(cursor);
  auto gap = (*cursor)->bound(140, 1);
  ASSERT_TRUE(gap);
  EXPECT_EQ(0, gap->score);
  EXPECT_EQ(141u, gap->last_doc);
  auto tail = (*cursor)->bound(142, 1);
  ASSERT_TRUE(tail);
  EXPECT_GT(tail->score, 0);
  EXPECT_EQ(142u, tail->last_doc);
  EXPECT_EQ(*(*cursor)->next(), 0u);
  auto batch = (*cursor)->next_batch();
  ASSERT_TRUE(batch);
  ASSERT_EQ(batch->count, FtsPostingBatch::kCapacity);
  for (uint32_t i = 0; i < batch->count; ++i) {
    EXPECT_EQ(batch->docs[i], i + 1);
    EXPECT_EQ(batch->tfs[i], 2u);
    EXPECT_EQ(batch->lengths[i], 3u);
  }
  EXPECT_EQ(*(*cursor)->advance(139), 139u);
  batch = (*cursor)->next_batch();
  ASSERT_TRUE(batch);
  ASSERT_EQ(batch->count, 1u);
  EXPECT_EQ(batch->docs[0], 142u);
  EXPECT_EQ((*cursor)->payload()->tf, 2u);
  auto positions = (*cursor)->current_positions(**term, 142, true);
  ASSERT_TRUE(positions);
  EXPECT_EQ(std::optional<uint32_t>(0), *(*positions)->next());
  EXPECT_EQ(std::optional<uint32_t>(1), *(*positions)->next());
  EXPECT_FALSE((*cursor)->current_positions(**term, 139, true));
  EXPECT_EQ((*cursor)->next_batch()->count, 0u);
  EXPECT_EQ(*(*cursor)->advance(0), UINT32_MAX);
}

TEST(ActiveBufferTest, SpilledDocumentPreservesOrderAndPositions) {
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{});
  auto schema =
      std::make_shared<FieldSchema>("body", DataType::STRING, true, params);
  std::string input;
  const std::string prefix(kMaxTokenBytes - 1, 'x');
  for (int i = 0; i < 3000; ++i) {
    input += i == 5 || i == 1023 ? prefix + "z "
             : i == 6            ? prefix + "y "
                                 : (i % 2 ? "b " : "a ");
  }
  auto analysis =
      FtsWritingSchema::Open({schema}, std::make_shared<FtsWriteBudget>());
  ASSERT_TRUE(analysis);
  auto result = PrepareSpilledFtsDocument(**analysis, {input}, 1024 * 1024);
  ASSERT_TRUE(result) << result.error().message();
  auto source = result->front().front();
  EXPECT_EQ(source->statistics().total_tokens, 3000u);
  auto terms = source->terms();
  ASSERT_TRUE(terms);
  for (auto expected :
       {std::string("a"), std::string("b"), prefix + "y", prefix + "z"}) {
    auto term = (*terms)->next();
    ASSERT_TRUE(term && *term);
    EXPECT_EQ((**term).key, expected);
    if (expected == prefix + "z") {
      auto pos = (**term).reader->positions(0);
      ASSERT_TRUE(pos);
      EXPECT_EQ(**(*pos)->next(), 5u);
      EXPECT_EQ(**(*pos)->next(), 1023u);
      EXPECT_FALSE(*(*pos)->next());
    }
  }
  EXPECT_FALSE(*(*terms)->next());
  auto failed = PrepareSpilledFtsDocument(**analysis, {input}, 100);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED);
}

TEST(ActiveBufferTest, RefusedFlushAndMergeAreRetryableAtTheHardRunLimit) {
  const std::string path{"fts_active_budget.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  auto retirement = FtsRetirementQueue::Create();
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  CollectionSchema schema("budget");
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{});
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true, params))
                  .ok());
  FtsWritingOptions options;
  options.active_bytes = 65536;
  options.prepare_bytes = 256 * 1024;
  options.soft_runs = options.hard_runs = 2;
  options.memory = std::make_shared<FtsWriteBudget>(options.active_bytes,
                                                    options.prepare_bytes);
  auto writer =
      FtsWritingIndex::Open(path, 1, 1, true, schema, retirement,
                            std::make_shared<FtsReadBudget>(4u << 20), options);
  ASSERT_TRUE(writer);
  auto insert = [&]() {
    auto doc = (*writer)->prepare({"token"});
    ASSERT_TRUE(doc);
    (*writer)->apply(**doc);
  };
  insert();
  // Keep the original active arena alive through multiple freezes and a merge.
  auto slow_reader = (*writer)->reader("body");
  ASSERT_TRUE(slow_reader);
  {
    auto held = options.memory->reserve_job(FtsWriteBudget::Part::Flush);
    ASSERT_TRUE(held);
    EXPECT_EQ((*writer)->flush().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ((*writer)->rows(), 1u);
  }
  ASSERT_TRUE((*writer)->flush().ok());
  FtsIndexer::CustomTarget target{
      path, 1, {1, BlockType::FTS_INDEX, 0, 0, 1, {"body"}}, true};
  {
    auto held = options.memory->reserve_job(FtsWriteBudget::Part::Merge);
    ASSERT_TRUE(held);
    auto sealed = (*writer)->seal(target);
    ASSERT_FALSE(sealed);
    EXPECT_EQ(sealed.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  auto sealed = (*writer)->seal(target);
  ASSERT_TRUE(sealed) << sealed.error().message();
  insert();
  ASSERT_TRUE((*writer)->flush().ok());
  insert();
  {
    auto held = options.memory->reserve_job(FtsWriteBudget::Part::Merge);
    ASSERT_TRUE(held);
    EXPECT_EQ((*writer)->flush().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ((*writer)->rows(), 3u);
  }
  auto root = (*writer)->checkpoint(1);
  ASSERT_TRUE(root) << root.error().message();
  EXPECT_LE(root->runs.size(), 2u);
  EXPECT_EQ(root->row_frontier, 3u);
  EXPECT_EQ((*slow_reader)->total_docs(), 1u);
  const auto &io = (*writer)->io_stats();
  EXPECT_EQ(io.flush_spools.read_bytes, 0u);
  EXPECT_EQ(io.flush_spools.written_bytes, 0u);
  EXPECT_GT(io.merge_input_bytes, 0u);
  EXPECT_GT(io.merge_spools.peak_reserved_bytes, 0u);
  EXPECT_EQ(
      (*writer)->run_file_bytes(),
      io.flush_output_bytes + io.merge_output_bytes - io.merge_input_bytes);
  EXPECT_EQ((*writer)
                ->memory_usage()
                .current[static_cast<size_t>(FtsWriteBudget::Part::Merge)],
            0u);
}

TEST(ActiveBufferTest, RejectedInputsAndBusyLeaseDoNotRotateActiveRows) {
  const std::string path{"fts_rejected_input.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  auto files = FtsRetirementQueue::Create();
  CollectionSchema schema("input");
  for (const char *name : {"first", "second"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, true,
                        std::make_shared<zvec::FtsIndexParams>("whitespace")))
                    .ok());
  }
  FtsWritingOptions options;
  options.active_bytes = 64u << 10;
  options.prepare_bytes = 8u << 10;
  options.memory =
      std::make_shared<FtsWriteBudget>(options.active_bytes, 16u << 10);
  auto writer = FtsWritingIndex::Open(path, 1, 2, false, schema, files,
                                      files->read_budget(), options);
  ASSERT_TRUE(writer);
  auto row = (*writer)->prepare({"a", "b"});
  ASSERT_TRUE(row);
  (*writer)->apply(**row);

  // Check every input before analyzing even the first (invalid) token.
  const std::string oversized((16u << 10) + 1, ' ');
  auto rejected =
      (*writer)->prepare({std::string(kMaxTokenBytes + 1, 'x'), oversized});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, rejected.error().code());
  EXPECT_NE(std::string::npos,
            rejected.error().message().find("input byte limit"));
  {
    auto held = options.memory->reserve(FtsWriteBudget::Part::Prepare, 1);
    ASSERT_TRUE(held);
    auto busy = (*writer)->prepare({"c", "d"});
    ASSERT_FALSE(busy);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, busy.error().code());
  }
  EXPECT_EQ(0u, (*writer)
                    ->memory_usage()
                    .peak[static_cast<size_t>(FtsWriteBudget::Part::Frozen)]);
  EXPECT_EQ(0u, files->uncheckpointed_bytes());
  row = (*writer)->prepare({"c", "d"});
  ASSERT_TRUE(row);
  (*writer)->apply(**row);
  auto checkpoint = (*writer)->checkpoint(1);
  ASSERT_TRUE(checkpoint);
  ASSERT_EQ(1u, checkpoint->runs.size());
  EXPECT_EQ(2u, checkpoint->runs[0].rows);
}

TEST(ActiveBufferTest, DirectRunIsOnlyVisibleAfterWholeDocumentApply) {
  const std::string path{"fts_active_direct.fixture"};
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  auto retirement = FtsRetirementQueue::Create();
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
  CollectionSchema schema("direct");
  auto params = std::make_shared<zvec::FtsIndexParams>(
      "whitespace", std::vector<std::string>{});
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true, params))
                  .ok());
  FtsWritingOptions options;
  options.active_bytes = 16 * 1024;
  options.prepare_bytes = 256 * 1024;
  auto writer =
      FtsWritingIndex::Open(path, 1, 2, true, schema, retirement,
                            std::make_shared<FtsReadBudget>(4 << 20), options);
  ASSERT_TRUE(writer);
  std::string input;
  for (size_t i = 0; i < 500; ++i) {
    input += "term_" + std::to_string(i) + " ";
  }
  // Exceed active_bytes with a max-length token so the document takes the
  // direct-run path and remains invisible until apply.
  input.append(kMaxTokenBytes, 'x');
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT,
            (*writer)
                ->prepare({std::string(kMaxTokenBytes + 1, 'x')})
                .error()
                .code());
  {
    auto pending = (*writer)->prepare({input});
    ASSERT_TRUE(pending) << pending.error().message();
    EXPECT_EQ((*writer)->rows(), 0u);
    EXPECT_FALSE((*writer)->checkpoint(1));
  }
  EXPECT_EQ((*writer)->rows(), 0u);
  auto pending = (*writer)->prepare({input});
  ASSERT_TRUE(pending);
  (*writer)->apply(**pending);
  EXPECT_EQ((*writer)->rows(), 1u);
  auto root = (*writer)->checkpoint(1);
  ASSERT_TRUE(root) << root.error().message();
  ASSERT_EQ(root->runs.size(), 1u);
  EXPECT_EQ(root->runs[0].rows, 1u);
  EXPECT_EQ(root->runs[0].parent_begin, 0u);
  auto run = FtsRun::Open(path, true, 1, 2, root->runs[0], retirement,
                          std::make_shared<FtsReadBudget>(4u << 20));
  ASSERT_TRUE(run);
  auto view = (*run)->reader(0);
  ASSERT_TRUE(view);
  auto term =
      (*view)->lookup(std::string_view(input).substr(input.rfind(' ') + 1));
  ASSERT_TRUE(term && *term);
  auto positions = (*term)->positions(0);
  ASSERT_TRUE(positions);
  EXPECT_EQ(**(*positions)->next(), 500u);
}

}  // namespace
}  // namespace zvec::fts
