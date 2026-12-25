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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif
#include <gflags/gflags.h>
#include <roaring/roaring.h>
#include <rocksdb/advanced_cache.h>
#include <rocksdb/table.h>
#include <zvec/ailego/encoding/json.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/schema.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/rocksdb_context.h"
#include "db/common/typedef.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_ast_rewriter.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_indexer.h"
#include "db/index/column/fts_column/fts_pipeline.h"
#include "db/index/column/fts_column/fts_query_ast.h"
#include "db/index/column/fts_column/fts_rocksdb_merge.h"
#include "db/index/column/fts_column/fts_rocksdb_reducer.h"
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/column/fts_column/fts_utils.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/fts_column/posting/bitpacked_posting_list.h"
#include "db/index/column/inverted_column/inverted_search_result.h"
#include "db/index/common/delete_store.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/wal_file.h"
#include "fts_bench_input.h"

namespace {

// Helper: build a public FtsIndexParams from FLAGS_extra_params JSON string.
// The JSON may contain a "tokenizer" key that specifies the tokenizer name;
// the remaining JSON is passed through as extra_params verbatim.
static std::shared_ptr<zvec::FtsIndexParams> build_fts_index_params(
    const std::string &extra_params_json) {
  std::string tokenizer_name = "standard";
  zvec::ailego::JsonValue jv;
  if (jv.parse(extra_params_json) && jv.is_object()) {
    const auto &obj = jv.as_object();
    zvec::ailego::JsonValue tok_val = obj["tokenizer"];
    if (tok_val.is_string()) {
      tokenizer_name = tok_val.as_string().as_stl_string();
    }
  }
  return std::make_shared<zvec::FtsIndexParams>(
      std::move(tokenizer_name), std::vector<std::string>{"lowercase"},
      extra_params_json);
}

// Helper: build a transient FieldSchema for FTS field with index params.
static zvec::FieldSchema::Ptr make_fts_field_schema(
    const std::string &field_name,
    std::shared_ptr<zvec::FtsIndexParams> fts_params = nullptr) {
  if (!fts_params) {
    fts_params = std::make_shared<zvec::FtsIndexParams>();
  }
  return std::make_shared<zvec::FieldSchema>(field_name, zvec::DataType::STRING,
                                             false, fts_params);
}

}  // namespace

// ---------------------------------------------------------------------------
// gflags
// ---------------------------------------------------------------------------
DEFINE_string(cmd, "",
              "Command to execute: build, search, search-writing, stats. "
              "If empty, auto-detect from -corpus / -query flags.");
DEFINE_string(index, "", "Path to FTS index directory");
DEFINE_string(corpus, "", "Path to BEIR corpus.jsonl (build mode)");
DEFINE_string(query, "", "Path to BEIR queries.jsonl (search mode)");
DEFINE_string(qrels, "", "Path to BEIR qrels directory (search mode)");
DEFINE_int32(topk, 10, "Top-K results to retrieve per query");
DEFINE_string(extra_params, R"({"tokenizer":"standard"})",
              "Extra params JSON for tokenizer pipeline");
DEFINE_string(field, "text", "FTS field name");
DEFINE_int32(threads, 16, "Number of threads for multi-threaded search");
DEFINE_int32(max_queries, 0,
             "Maximum number of queries to run in search mode. "
             "0 means all queries (default).");
DEFINE_bool(reduce, false,
            "After build, run FtsRocksdbReducer to convert postings to "
            "BitPacked format. Reduced index is written to <index>-reduce.");
DEFINE_string(default_operator, "or",
              "Default operator used to combine query tokens when searching "
              "match_string-style queries. Valid values: 'or' (union, default) "
              "or 'and' (intersection).");
DEFINE_string(mode, "raw",
              "Execution mode: 'raw' (default) operates directly on RocksDB "
              "via FtsColumnIndexer; 'db' operates through "
              "the zvec Collection API (CreateAndOpen / insert / query); "
              "'index' compares legacy/custom FTS with identical input IDs; "
              "'writing' measures Collection WAL, mixed writes and replay.");
DEFINE_string(index_format, "rocksdb", "Index mode: rocksdb or custom");
DEFINE_string(index_writer, "rocksdb",
              "Mutable FTS backend: rocksdb or runs (custom seal)");
DEFINE_bool(
    index_wal, false,
    "Append serialized documents to the database WAL during index build");
DEFINE_int32(index_active_mb, 64, "Active inverted buffer budget in MiB");
DEFINE_int32(index_soft_runs, 8, "Start merging adjacent runs at this count");
DEFINE_int32(index_hard_runs, 16, "Maximum number of live disk runs");
DEFINE_int32(index_probe_every, 0,
             "Search the writing index after every N rows (0 disables)");
DEFINE_int32(writing_checkpoint_every, 0,
             "Collection checkpoint interval in input rows");
DEFINE_int32(writing_crash_after_replayed, 0,
             "With recover-crash, exit immediately after applying this many "
             "WAL records");
DEFINE_int32(writing_update_every, 0,
             "Update every Nth input row after inserting it");
DEFINE_int32(writing_delete_every, 0,
             "Delete every Nth input row after any update");
DEFINE_string(writing_probe_term, "the",
              "Term to query during collection ingest");
DEFINE_bool(index_mmap, false, "Custom index benchmark read mode");
DEFINE_bool(index_phrase, false,
            "Index search: match all query tokens as one ordered phrase");
DEFINE_int32(index_passes, 1, "Index benchmark query passes in one process");
DEFINE_uint32(index_delete_every, 0,
              "Exclude every Nth row starting at zero using the delete bitmap");
DEFINE_uint32(
    index_filter_every, 0,
    "Include every Nth row starting at zero using an inverted bitmap");
DEFINE_bool(index_filter_pushdown, false,
            "Force iterator filtering for bitmap comparisons");
DEFINE_int32(index_cache_mb, 64, "Custom buffer pool budget in MiB");
DEFINE_string(result_file, "",
              "Index mode exact query results (TSV, score bits)");

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
static const std::string kForwardCfName = "forward";

using namespace zvec;
using namespace zvec::fts;

// ---------------------------------------------------------------------------
// Query AST builder: combine tokens with the configured default operator.
// Returns nullptr when tokens is empty.
// ---------------------------------------------------------------------------
template <typename TokenContainer>
static FtsAstNodePtr build_query_ast_from_tokens(
    const TokenContainer &tokens, const std::string &default_operator,
    bool phrase = false) {
  if (tokens.empty()) {
    return nullptr;
  }
  if (phrase) {
    auto node = std::make_unique<zvec::fts::PhraseNode>();
    for (const auto &token : tokens) {
      node->terms.push_back(token.text);
    }
    return node;
  }
  // Match the natural-language search entry point: a single token is a TERM,
  // and repeated siblings in a composite are simplified before execution.
  if (tokens.size() == 1) {
    return std::make_unique<TermNode>(tokens.front().text);
  }
  FtsAstNodePtr ast;
  if (default_operator == "and") {
    auto and_node = std::make_unique<AndNode>();
    for (const auto &token : tokens) {
      and_node->children.push_back(std::make_unique<TermNode>(token.text));
    }
    ast = std::move(and_node);
  } else {
    // Default: OR
    auto or_node = std::make_unique<OrNode>();
    for (const auto &token : tokens) {
      or_node->children.push_back(std::make_unique<TermNode>(token.text));
    }
    ast = std::move(or_node);
  }
  zvec::fts::simplify(ast);
  return ast;
}

// Validate -default_operator flag value. Returns true if valid.
static bool validate_default_operator(const std::string &op) {
  return op == "or" || op == "and";
}

// ---------------------------------------------------------------------------
// Helper: open RocksdbStore with FTS column families.
//
// `with_side_cfs` controls whether the build-time only side CFs
// ($TF / $MAX_TF / $DOC_LEN) are listed in the open args.  These three CFs
// are dropped at the end of build (after convert_postings_to_bitpacked()
// inlines their payloads into BitPacked postings), mirroring
// MutableSegment::dump_fts_column_indexers().  Search/stats paths therefore
// open the store without them so that the open call doesn't fail with
// "column family not found" against a built index.
// ---------------------------------------------------------------------------
static bool open_fts_store(RocksdbContext *store, const std::string &field_name,
                           bool existing, const std::string &index_path = "",
                           bool with_side_cfs = true,
                           bool with_forward_cf = true) {
  const std::string &data_dir = index_path.empty() ? FLAGS_index : index_path;
  const std::string max_tf_cf = field_name + zvec::kFtsMaxTfSuffix;

  std::vector<std::string> cf_names = {
      field_name,
      field_name + zvec::kFtsPositionsSuffix,
      zvec::kFtsStatCfName,
  };
  if (with_forward_cf) {
    cf_names.push_back(kForwardCfName);
  }
  if (with_side_cfs) {
    cf_names.push_back(field_name + zvec::kFtsTfSuffix);
    cf_names.push_back(max_tf_cf);
    cf_names.push_back(field_name + zvec::kFtsDocLenSuffix);
  }

  // Build per-CF merge operators map
  std::unordered_map<std::string, std::shared_ptr<rocksdb::MergeOperator>>
      per_cf_merge_ops;
  per_cf_merge_ops[field_name] = std::make_shared<FtsPostingsMerge>();
  if (with_side_cfs) {
    per_cf_merge_ops[max_tf_cf] = std::make_shared<FtsMaxTfMerge>();
  }

  Status status;
  if (existing) {
    status = store->open(
        RocksdbContext::Args{data_dir, cf_names, nullptr, per_cf_merge_ops},
        false);
  } else {
    status = store->create(RocksdbContext::Args{data_dir, cf_names, nullptr,
                                                per_cf_merge_ops, true});
  }
  if (!status.ok()) {
    fprintf(stderr, "ERROR: Failed to open RocksdbStore at [%s], status[%s]\n",
            data_dir.c_str(), status.message().c_str());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Helper: drop $TF / $MAX_TF / $DOC_LEN CFs after convert_postings_to_bitpacked
// has inlined their payloads into BitPacked postings.  Mirrors
// MutableSegment::dump_fts_column_indexers().  The dumped immutable index is
// significantly smaller because these CFs no longer occupy SST space.
// Logs and ignores per-CF failures so that a partial drop (e.g. CF already
// missing on retry) does not abort the whole build.
// ---------------------------------------------------------------------------
static void drop_fts_side_cfs(RocksdbContext *store,
                              const std::string &field_name) {
  const std::vector<std::string> side_cf_names = {
      field_name + zvec::kFtsTfSuffix,
      field_name + zvec::kFtsMaxTfSuffix,
      field_name + zvec::kFtsDocLenSuffix,
  };
  for (const auto &cf_name : side_cf_names) {
    Status drop_status = store->drop_cf(cf_name);
    if (!drop_status.ok()) {
      fprintf(stderr,
              "WARN: Drop column family[%s] failed, status[%s] (ignored)\n",
              cf_name.c_str(), drop_status.message().c_str());
    }
  }
}


// ---------------------------------------------------------------------------
// Helper: parse a JSONL line and extract a string field
// ---------------------------------------------------------------------------
static bool parse_jsonl_line(
    const std::string &line,
    std::unordered_map<std::string, std::string> *out) {
  zvec::ailego::JsonValue jv;
  if (!jv.parse(line) || !jv.is_object()) {
    return false;
  }
  const auto &obj = jv.as_object();
  for (const auto &kv : obj) {
    if (kv.value().is_string()) {
      std::string key, value;
      if (!zvec::bench::DecodeJsonText(kv.key().as_stl_string(), &key) ||
          !zvec::bench::DecodeJsonText(kv.value().as_string().as_stl_string(),
                                       &value)) {
        return false;
      }
      (*out)[std::move(key)] = std::move(value);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Latency statistics helper
// ---------------------------------------------------------------------------
struct LatencyStats {
  std::vector<uint64_t> samples;  // microseconds

  void add(uint64_t us) {
    samples.push_back(us);
  }

  void print(const std::string &label) const {
    if (samples.empty()) {
      std::cout << label << ": no samples" << std::endl;
      return;
    }
    std::vector<uint64_t> sorted = samples;
    std::sort(sorted.begin(), sorted.end());

    uint64_t sum = 0;
    for (auto v : sorted) sum += v;
    double avg = static_cast<double>(sum) / sorted.size();

    auto percentile = [&](double p) -> uint64_t {
      size_t idx = static_cast<size_t>(p * sorted.size());
      if (idx >= sorted.size()) idx = sorted.size() - 1;
      return sorted[idx];
    };

    std::cout << label << " latency (us):" << std::endl;
    std::cout << "  Count  : " << sorted.size() << std::endl;
    std::cout << "  Average: " << static_cast<uint64_t>(avg) << std::endl;
    std::cout << "  Min    : " << sorted.front() << std::endl;
    std::cout << "  P50    : " << percentile(0.50) << std::endl;
    std::cout << "  P95    : " << percentile(0.95) << std::endl;
    std::cout << "  P99    : " << percentile(0.99) << std::endl;
    std::cout << "  Max    : " << sorted.back() << std::endl;
  }
};

// ---------------------------------------------------------------------------
// REDUCE MODE: convert Roaring Bitmap postings to BitPacked format
// ---------------------------------------------------------------------------
static int do_reduce(const std::string &src_index_path, uint32_t total_docs) {
  const std::string dst_index_path = src_index_path + "-reduce";
  std::cout << std::endl;
  std::cout << "=== REDUCE MODE ===" << std::endl;
  std::cout << "  Source : " << src_index_path << std::endl;
  std::cout << "  Dest   : " << dst_index_path << std::endl;

  // Create destination directory
  if (!zvec::FileHelper::DirectoryExists(dst_index_path)) {
    if (!zvec::FileHelper::CreateDirectory(dst_index_path)) {
      fprintf(stderr, "ERROR: Failed to create reduce output directory: %s\n",
              dst_index_path.c_str());
      return -1;
    }
  }

  // Open source store (existing).  $TF/$MAX_TF/$DOC_LEN were dropped at
  // build time after convert_postings_to_bitpacked(), so we open without
  // them.  The reducer never consumed these CFs anyway (BitPacked postings
  // already carry inline tf/doc_len/max_score payloads).
  RocksdbContext src_store;
  if (!open_fts_store(&src_store, FLAGS_field, /*existing=*/true,
                      src_index_path, /*with_side_cfs=*/false)) {
    fprintf(stderr, "ERROR: Failed to open source store for reduce\n");
    return -1;
  }

  // Open destination store (new) — same shape as a freshly-dumped immutable
  // index: no side CFs.
  RocksdbContext dst_store;
  if (!open_fts_store(&dst_store, FLAGS_field, /*existing=*/false,
                      dst_index_path, /*with_side_cfs=*/false)) {
    fprintf(stderr, "ERROR: Failed to open destination store for reduce\n");
    src_store.close();
    return -1;
  }

  // Get source column families
  rocksdb::ColumnFamilyHandle *src_postings = src_store.get_cf(FLAGS_field);
  rocksdb::ColumnFamilyHandle *src_positions =
      src_store.get_cf(FLAGS_field + zvec::kFtsPositionsSuffix);
  rocksdb::ColumnFamilyHandle *src_stat =
      src_store.get_cf(zvec::kFtsStatCfName);
  rocksdb::ColumnFamilyHandle *src_forward = src_store.get_cf(kForwardCfName);

  // Get destination column families
  rocksdb::ColumnFamilyHandle *dst_postings = dst_store.get_cf(FLAGS_field);
  rocksdb::ColumnFamilyHandle *dst_positions =
      dst_store.get_cf(FLAGS_field + zvec::kFtsPositionsSuffix);
  rocksdb::ColumnFamilyHandle *dst_stat =
      dst_store.get_cf(zvec::kFtsStatCfName);
  rocksdb::ColumnFamilyHandle *dst_forward = dst_store.get_cf(kForwardCfName);

  if (!src_postings || !src_positions || !src_stat || !dst_postings ||
      !dst_positions || !dst_stat) {
    fprintf(stderr, "ERROR: Failed to get column families for reduce\n");
    src_store.close();
    dst_store.close();
    return -1;
  }

  zvec::ailego::ElapsedTime reduce_timer;

  // Initialize reducer.  Side CFs ($TF/$MAX_TF/$DOC_LEN) are no longer
  // consumed by the reducer; they remain in the schema for SST compatibility
  // but the bench tool does not need to wire them in.
  FtsRocksdbReducer reducer;
  auto init_result = reducer.init(FLAGS_field, &dst_store, dst_postings,
                                  dst_positions, dst_stat);
  if (!init_result.has_value()) {
    fprintf(stderr, "ERROR: FtsRocksdbReducer init failed, status[%s]\n",
            init_result.error().message().c_str());
    src_store.close();
    dst_store.close();
    return -1;
  }

  // Feed source as a single segment: doc_id range [0, total_docs-1]
  FtsSegmentStats seg_stats;
  seg_stats.min_doc_id = 0;
  seg_stats.max_doc_id = total_docs > 0 ? total_docs - 1 : 0;

  auto feed_result =
      reducer.feed(seg_stats, &src_store, src_postings, src_positions);
  if (!feed_result.has_value()) {
    fprintf(stderr, "ERROR: FtsRocksdbReducer feed failed, status[%s]\n",
            feed_result.error().message().c_str());
    src_store.close();
    dst_store.close();
    return -1;
  }

  // Run reduce with no-delete filter (empty bitmap = nothing deleted).
  std::cout << "  Running reduce..." << std::endl;
  roaring::Roaring no_delete_bitmap;
  auto reduce_result = reducer.reduce(no_delete_bitmap);
  if (!reduce_result.has_value()) {
    fprintf(stderr, "ERROR: FtsRocksdbReducer reduce failed, status[%s]\n",
            reduce_result.error().message().c_str());
    src_store.close();
    dst_store.close();
    return -1;
  }

  // Copy forward CF (doc_id -> corpus_id mapping)
  if (src_forward && dst_forward) {
    std::cout << "  Copying forward CF..." << std::endl;
    auto iter = std::unique_ptr<rocksdb::Iterator>(
        src_store.db_->NewIterator(src_store.read_opts_, src_forward));
    while (iter->Valid()) {
      dst_store.db_->Put(dst_store.write_opts_, dst_forward,
                         iter->key().ToString(), iter->value().ToString());
      iter->Next();
    }
    // iter auto-closes via unique_ptr
  }

  // Flush and compact destination.  Side CFs are not present here.
  dst_store.flush();
  // compact not available in RocksdbContext


  uint64_t reduce_ms = reduce_timer.milli_seconds();

  std::cout << "=== REDUCE COMPLETE ===" << std::endl;
  std::cout << "  Reduce time : " << reduce_ms << " ms" << std::endl;
  std::cout << "  Output path : " << dst_index_path << std::endl;

  (void)reducer.cleanup();
  src_store.close();
  dst_store.close();
  return 0;
}


struct CorpusEntry {
  uint32_t doc_id;
  std::string corpus_id;
  std::string content;
};

static int do_build() {
  const int num_threads = std::max(1, FLAGS_threads);
  std::cout << "=== BUILD MODE ===" << std::endl;
  std::cout << "Index  : " << FLAGS_index << std::endl;
  std::cout << "Corpus : " << FLAGS_corpus << std::endl;
  std::cout << "Field  : " << FLAGS_field << std::endl;
  std::cout << "Threads: " << num_threads << std::endl;
  std::cout << "ExtraParams: " << FLAGS_extra_params << std::endl;

  // Remove existing index directory so that RocksdbContext::create() starts
  // fresh (it requires the path to NOT exist).
  if (zvec::FileHelper::DirectoryExists(FLAGS_index)) {
    std::cout << "Removing existing index directory: " << FLAGS_index
              << std::endl;
    zvec::FileHelper::RemoveDirectory(FLAGS_index);
  }

  // Open RocksDB (new)
  RocksdbContext store;
  if (!open_fts_store(&store, FLAGS_field, /*existing=*/false)) {
    return -1;
  }

  // Get column families
  const std::string max_tf_cf_name = FLAGS_field + zvec::kFtsMaxTfSuffix;

  rocksdb::ColumnFamilyHandle *postings_cf = store.get_cf(FLAGS_field);
  rocksdb::ColumnFamilyHandle *positions_cf =
      store.get_cf(FLAGS_field + zvec::kFtsPositionsSuffix);
  rocksdb::ColumnFamilyHandle *term_freq_cf =
      store.get_cf(FLAGS_field + zvec::kFtsTfSuffix);
  rocksdb::ColumnFamilyHandle *max_tf_cf = store.get_cf(max_tf_cf_name);
  rocksdb::ColumnFamilyHandle *doc_len_cf =
      store.get_cf(FLAGS_field + zvec::kFtsDocLenSuffix);
  rocksdb::ColumnFamilyHandle *stat_cf = store.get_cf(zvec::kFtsStatCfName);
  rocksdb::ColumnFamilyHandle *forward_cf = store.get_cf(kForwardCfName);

  if (!postings_cf || !positions_cf || !term_freq_cf || !max_tf_cf ||
      !doc_len_cf || !stat_cf || !forward_cf) {
    fprintf(stderr, "ERROR: Failed to get column families\n");
    return -1;
  }

  // Pre-load all corpus entries into memory with pre-assigned doc_ids
  std::vector<CorpusEntry> corpus_entries;
  uint64_t parse_failed_count = 0;
  {
    std::ifstream corpus_file(FLAGS_corpus);
    if (!corpus_file.is_open()) {
      fprintf(stderr, "ERROR: Failed to open corpus file: %s\n",
              FLAGS_corpus.c_str());
      return -1;
    }

    uint32_t doc_id = 0;
    std::string line;
    while (std::getline(corpus_file, line)) {
      if (line.empty()) continue;

      std::unordered_map<std::string, std::string> fields;
      if (!parse_jsonl_line(line, &fields)) {
        fprintf(stderr, "WARN: Failed to parse line: %s\n",
                line.substr(0, 100).c_str());
        ++parse_failed_count;
        continue;
      }

      const std::string &corpus_id = fields["_id"];
      if (corpus_id.empty()) {
        ++parse_failed_count;
        continue;
      }

      std::string content;
      if (!fields["title"].empty()) {
        content = fields["title"] + " " + fields["text"];
      } else {
        content = fields["text"];
      }

      corpus_entries.push_back(
          {doc_id, std::move(corpus_id), std::move(content)});
      ++doc_id;
    }
  }
  std::cout << "Loaded " << corpus_entries.size() << " corpus entries."
            << std::endl;
  if (parse_failed_count > 0) {
    std::cout << "  Warning: " << parse_failed_count
              << " entries failed to parse." << std::endl;
  }

  auto fts_params = build_fts_index_params(FLAGS_extra_params);
  auto field_meta = make_fts_field_schema(FLAGS_field, fts_params);

  FtsColumnIndexer indexer;
  auto open_result = indexer.open(field_meta, &store, postings_cf, positions_cf,
                                  term_freq_cf, max_tf_cf, doc_len_cf, stat_cf);
  if (!open_result.has_value()) {
    fprintf(stderr, "ERROR: Failed to open FtsColumnIndexer, status[%s]\n",
            open_result.error().message().c_str());
    return -1;
  }

  // Shared atomic index for work-stealing across threads
  std::atomic<size_t> next_entry_index{0};

  // Per-thread result accumulators
  struct ThreadResult {
    uint64_t indexed_count{0};
    uint64_t failed_count{0};
  };
  std::vector<ThreadResult> thread_results(num_threads);

  std::cout << "Building index with " << num_threads << " thread(s)..."
            << std::endl;

  zvec::ailego::ElapsedTime timer;

  auto worker = [&](int thread_id) {
    ThreadResult &result = thread_results[thread_id];

    while (true) {
      size_t entry_idx =
          next_entry_index.fetch_add(1, std::memory_order_relaxed);
      if (entry_idx >= corpus_entries.size()) break;

      const CorpusEntry &entry = corpus_entries[entry_idx];

      auto insert_result = indexer.insert(entry.doc_id, entry.content);
      if (!insert_result.has_value()) {
        fprintf(stderr,
                "WARN: Thread[%d] failed to insert doc_id[%u] corpus_id[%s], "
                "status[%s]\n",
                thread_id, entry.doc_id, entry.corpus_id.c_str(),
                insert_result.error().message().c_str());
        ++result.failed_count;
        continue;
      }

      // Write forward mapping: doc_id -> corpus_id
      std::string doc_id_key;
      fts::encode_uint32_big_endian(entry.doc_id, &doc_id_key);
      store.db_->Put(store.write_opts_, forward_cf, doc_id_key,
                     entry.corpus_id);

      ++result.indexed_count;

      // Progress reporting (only from thread 0 to avoid interleaving)
      if (thread_id == 0 && result.indexed_count % 1000 == 0) {
        size_t total_done = 0;
        for (const auto &tr : thread_results) {
          total_done += tr.indexed_count + tr.failed_count;
        }
        std::cout << "\r  Indexed ~" << total_done << " / "
                  << corpus_entries.size() << " docs..." << std::flush;
      }
    }
  };

  // Launch threads
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    threads.emplace_back(worker, thread_id);
  }
  for (auto &thread : threads) {
    thread.join();
  }

  uint64_t build_ms = timer.milli_seconds();

  // Merge per-thread results
  uint64_t total_indexed = 0;
  uint64_t total_failed = 0;
  for (const auto &result : thread_results) {
    total_indexed += result.indexed_count;
    total_failed += result.failed_count;
  }

  std::cout << "\r  Indexed " << total_indexed << " docs total." << std::endl;
  if (total_failed > 0) {
    std::cout << "  Warning: " << total_failed << " docs failed to index."
              << std::endl;
  }

  // Flush statistics — single indexer tracks all docs/tokens atomically
  std::cout << "Flushing statistics (total_docs=" << indexer.total_docs()
            << ", total_tokens=" << indexer.total_tokens() << ")..."
            << std::endl;
  auto flush_result = indexer.flush();
  if (!flush_result.has_value()) {
    fprintf(stderr, "WARN: FtsColumnIndexer flush failed, status[%s]\n",
            flush_result.error().message().c_str());
  }

  // Convert Roaring postings to BitPacked before close/dump, mirroring
  // MutableSegment::dump_fts_column_indexers().  Must run before close()
  // for symmetry with the single-threaded path; convert itself does not
  // depend on the tokenizer pipeline.
  std::cout << "Converting postings to BitPacked..." << std::endl;
  zvec::ailego::ElapsedTime bitpacked_timer2;
  auto bitpacked_result = indexer.convert_postings_to_bitpacked();
  if (!bitpacked_result.has_value()) {
    fprintf(stderr,
            "WARN: FtsColumnIndexer convert_postings_to_bitpacked failed, "
            "status[%s]\n",
            bitpacked_result.error().message().c_str());
  }
  std::cout << "convert_postings_to_bitpacked took "
            << bitpacked_timer2.micro_seconds() / 1000.0 << " ms" << std::endl;

  // Drop $TF / $MAX_TF / $DOC_LEN CFs after their payloads have been inlined
  // into BitPacked postings.  Mirrors MutableSegment::dump_fts_column_
  // indexers(): reset_side_cfs() first so any concurrent reader-path access
  // through the indexer falls back to default tf=1/doc_len=1 instead of
  // touching a dropped handle, then drop the CFs from the underlying store.
  indexer.reset_side_cfs();
  drop_fts_side_cfs(&store, FLAGS_field);
  // Local pointers are now dangling; null them out so accidental use becomes
  // an obvious crash instead of a use-after-free.
  term_freq_cf = nullptr;
  max_tf_cf = nullptr;
  doc_len_cf = nullptr;

  (void)indexer.close();

  // Flush RocksDB memtables + dump checkpoint
  zvec::ailego::ElapsedTime dump_timer;
  store.flush();

  // Trigger compaction + checkpoint
  std::cout << "Running compaction..." << std::endl;
  store.compact();

  uint64_t dump_ms = dump_timer.milli_seconds();
  uint64_t elapsed_ms = timer.milli_seconds();
  std::cout << "=== BUILD COMPLETE ===" << std::endl;
  std::cout << "  Total docs  : " << total_indexed << std::endl;
  std::cout << "  Threads     : " << num_threads << std::endl;
  std::cout << "  Build time  : " << build_ms << " ms" << std::endl;
  std::cout << "  Dump time   : " << dump_ms << " ms (flush + compaction)"
            << std::endl;
  std::cout << "  Total time  : " << elapsed_ms << " ms" << std::endl;
  std::cout << "  Throughput  : "
            << (total_indexed > 0
                    ? total_indexed * 1000ULL / (build_ms > 0 ? build_ms : 1)
                    : 0)
            << " docs/s (build only)" << std::endl;

  store.close();

  // Optional: run reduce to convert postings to BitPacked format
  if (FLAGS_reduce) {
    int reduce_ret = do_reduce(FLAGS_index, total_indexed);
    if (reduce_ret != 0) {
      fprintf(stderr, "ERROR: Reduce step failed, ret[%d]\n", reduce_ret);
      return reduce_ret;
    }
  }

  return 0;
}

// ---------------------------------------------------------------------------
// BUILD MODE (db): use zvec Collection API
// ---------------------------------------------------------------------------
static int do_build_db() {
  const int num_threads = std::max(1, FLAGS_threads);
  std::cout << "=== BUILD MODE (db) ===" << std::endl;
  std::cout << "Index  : " << FLAGS_index << std::endl;
  std::cout << "Corpus : " << FLAGS_corpus << std::endl;
  std::cout << "Field  : " << FLAGS_field << std::endl;
  std::cout << "Threads: " << num_threads << std::endl;

  // Remove existing collection directory
  if (zvec::FileHelper::DirectoryExists(FLAGS_index)) {
    std::cout << "Removing existing collection directory: " << FLAGS_index
              << std::endl;
    zvec::FileHelper::RemoveDirectory(FLAGS_index);
  }

  // Build schema: pk (implicit) + FTS field.
  // Build FtsIndexParams from FLAGS_extra_params so that the tokenizer
  // pipeline configuration (e.g. enable_simple_closet) matches raw mode.
  auto db_fts_params = build_fts_index_params(FLAGS_extra_params);

  CollectionSchema schema("fts_bench");
  schema.add_field(std::make_shared<FieldSchema>(FLAGS_field, DataType::STRING,
                                                 false, db_fts_params));

  CollectionOptions options;
  options.read_only_ = false;

  auto create_result = Collection::CreateAndOpen(FLAGS_index, schema, options);
  if (!create_result.has_value()) {
    fprintf(stderr, "ERROR: Failed to create collection at [%s]: %s\n",
            FLAGS_index.c_str(), create_result.error().message().c_str());
    return -1;
  }
  auto collection = create_result.value();

  // Pre-load corpus entries
  std::vector<CorpusEntry> corpus_entries;
  uint64_t parse_failed_count = 0;
  {
    std::ifstream corpus_file(FLAGS_corpus);
    if (!corpus_file.is_open()) {
      fprintf(stderr, "ERROR: Failed to open corpus file: %s\n",
              FLAGS_corpus.c_str());
      return -1;
    }
    uint32_t doc_id = 0;
    std::string line;
    while (std::getline(corpus_file, line)) {
      if (line.empty()) continue;
      std::unordered_map<std::string, std::string> fields;
      if (!parse_jsonl_line(line, &fields)) {
        ++parse_failed_count;
        continue;
      }
      const std::string &corpus_id = fields["_id"];
      if (corpus_id.empty()) {
        ++parse_failed_count;
        continue;
      }
      std::string content;
      if (!fields["title"].empty()) {
        content = fields["title"] + " " + fields["text"];
      } else {
        content = fields["text"];
      }
      corpus_entries.push_back(
          {doc_id, std::move(corpus_id), std::move(content)});
      ++doc_id;
    }
  }
  std::cout << "Loaded " << corpus_entries.size() << " corpus entries."
            << std::endl;
  if (parse_failed_count > 0) {
    std::cout << "  Warning: " << parse_failed_count
              << " entries failed to parse." << std::endl;
  }

  // Insert in batches via Collection::insert
  const size_t batch_size = 1000;
  uint64_t total_indexed = 0;
  uint64_t total_failed = 0;

  std::cout << "Inserting documents via Collection API..." << std::endl;
  zvec::ailego::ElapsedTime timer;

  for (size_t offset = 0; offset < corpus_entries.size();
       offset += batch_size) {
    size_t end = std::min(offset + batch_size, corpus_entries.size());
    std::vector<Doc> docs;
    docs.reserve(end - offset);
    for (size_t i = offset; i < end; ++i) {
      const CorpusEntry &entry = corpus_entries[i];
      Doc doc;
      doc.set_pk(entry.corpus_id);
      doc.set<std::string>(FLAGS_field, entry.content);
      docs.push_back(std::move(doc));
    }
    auto insert_result = collection->insert(docs);
    if (!insert_result.has_value()) {
      fprintf(stderr, "WARN: Batch insert failed at offset[%zu]: %s\n", offset,
              insert_result.error().message().c_str());
      total_failed += (end - offset);
    } else {
      total_indexed += (end - offset);
    }
    if (total_indexed % 10000 < batch_size) {
      std::cout << "\r  Inserted " << total_indexed << " / "
                << corpus_entries.size() << " docs..." << std::flush;
    }
  }

  uint64_t build_ms = timer.milli_seconds();

  // Flush collection
  auto flush_status = collection->flush();
  if (!flush_status.ok()) {
    fprintf(stderr, "WARN: Collection flush failed: %s\n",
            flush_status.message().c_str());
  }

  // Optimize triggers segment dump which converts Roaring postings to
  // BitPacked format (with inline tf/doc_len payloads).  Without this step
  // the immutable reader path falls back to tf=1/doc_len=1 because the
  // side CFs (_tf/_doc_len/_max_tf) are not opened for read-only segments.
  auto optimize_status = collection->optimize();
  if (!optimize_status.ok()) {
    fprintf(stderr, "WARN: Collection optimize failed: %s\n",
            optimize_status.message().c_str());
  }

  std::cout << "\r  Inserted " << total_indexed << " docs total." << std::endl;
  if (total_failed > 0) {
    std::cout << "  Warning: " << total_failed << " docs failed to insert."
              << std::endl;
  }
  std::cout << "=== BUILD COMPLETE (db) ===" << std::endl;
  std::cout << "  Total docs  : " << total_indexed << std::endl;
  std::cout << "  Build time  : " << build_ms << " ms" << std::endl;
  std::cout << "  Throughput  : "
            << (total_indexed > 0
                    ? total_indexed * 1000ULL / (build_ms > 0 ? build_ms : 1)
                    : 0)
            << " docs/s" << std::endl;

  return 0;
}

// ---------------------------------------------------------------------------
// SEARCH MODE
// ---------------------------------------------------------------------------

// Parse qrels TSV file: returns map of query_id -> set<corpus_id>
static std::unordered_map<std::string, std::unordered_set<std::string>>
load_qrels(const std::string &qrels_dir) {
  std::unordered_map<std::string, std::unordered_set<std::string>> qrels;

  // Try test.tsv first, then train.tsv
  std::vector<std::string> candidates = {qrels_dir + "/test.tsv",
                                         qrels_dir + "/train.tsv"};
  std::string qrels_file;
  for (const auto &f : candidates) {
    if (FileHelper::FileExists(f)) {
      qrels_file = f;
      break;
    }
  }

  if (qrels_file.empty()) {
    fprintf(stderr, "ERROR: No qrels file found in directory: %s\n",
            qrels_dir.c_str());
    return qrels;
  }

  std::cout << "Loading qrels from: " << qrels_file << std::endl;

  std::ifstream f(qrels_file);
  if (!f.is_open()) {
    fprintf(stderr, "ERROR: Failed to open qrels file: %s\n",
            qrels_file.c_str());
    return qrels;
  }

  std::string line;
  bool first_line = true;
  while (std::getline(f, line)) {
    if (first_line) {
      first_line = false;
      continue;  // skip header
    }
    if (line.empty()) continue;

    std::istringstream ss(line);
    std::string query_id, corpus_id, score_str;
    if (!std::getline(ss, query_id, '\t') ||
        !std::getline(ss, corpus_id, '\t') ||
        !std::getline(ss, score_str, '\t')) {
      continue;
    }
    // Only include relevant docs (score > 0)
    int score = std::stoi(score_str);
    if (score > 0) {
      qrels[query_id].insert(corpus_id);
    }
  }

  std::cout << "Loaded qrels for " << qrels.size() << " queries." << std::endl;
  return qrels;
}

// ---------------------------------------------------------------------------
// Unified single-/multi-threaded search:
//   * Always pre-loads queries into memory and dispatches them to
//     FLAGS_threads workers via an atomic index counter.
//   * FtsColumnIndexer::search() and the shared TokenizerPipeline are both
//     read-only / fork-safe, so a single shared reader and pipeline are
//     reused across workers.
//   * When FLAGS_threads == 1 the path collapses to a single worker,
//     behaving equivalently to a sequential single-threaded search.
// ---------------------------------------------------------------------------

struct QueryEntry {
  std::string query_id;
  std::string match_text;
};

struct RecallCounter {
  double sum{0.0};
  uint64_t total{0};
  void add(double recall_value) {
    sum += recall_value;
    total++;
  }
  double ratio() const {
    return total > 0 ? sum / static_cast<double>(total) : 0.0;
  }
};


static int do_search() {
  if (!validate_default_operator(FLAGS_default_operator)) {
    fprintf(stderr,
            "ERROR: Invalid -default_operator[%s]. Must be 'or' or 'and'.\n",
            FLAGS_default_operator.c_str());
    return -1;
  }

  const int num_threads = std::max(1, FLAGS_threads);

  const std::string fts_index_path = FLAGS_index;

  std::cout << "=== SEARCH MODE ===" << std::endl;
  std::cout << "Index            : " << fts_index_path << std::endl;
  std::cout << "Query            : " << FLAGS_query << std::endl;
  std::cout << "Qrels            : " << FLAGS_qrels << std::endl;
  std::cout << "TopK             : " << FLAGS_topk << std::endl;
  std::cout << "Field            : " << FLAGS_field << std::endl;
  std::cout << "Threads          : " << num_threads << std::endl;
  std::cout << "Default operator : " << FLAGS_default_operator << std::endl;

  // Open FTS RocksDB (existing) — shared across threads (RocksDB reads are
  // thread-safe at the CF level).  Open without $TF/$MAX_TF/$DOC_LEN since
  // those CFs were dropped at build time after convert_postings_to_bitpacked().
  RocksdbContext store;
  if (!open_fts_store(&store, FLAGS_field, /*existing=*/true,
                      /*index_path=*/fts_index_path,
                      /*with_side_cfs=*/false,
                      /*with_forward_cf=*/true)) {
    return -1;
  }

  rocksdb::ColumnFamilyHandle *postings_cf = store.get_cf(FLAGS_field);
  rocksdb::ColumnFamilyHandle *positions_cf =
      store.get_cf(FLAGS_field + zvec::kFtsPositionsSuffix);
  rocksdb::ColumnFamilyHandle *stat_cf = store.get_cf(zvec::kFtsStatCfName);
  rocksdb::ColumnFamilyHandle *forward_cf = store.get_cf(kForwardCfName);

  if (!postings_cf || !positions_cf || !stat_cf || !forward_cf) {
    fprintf(stderr, "ERROR: Failed to get column families\n");
    return -1;
  }

  // Load qrels
  auto qrels = load_qrels(FLAGS_qrels);

  // Pre-load all queries into memory so threads can access them without I/O
  // contention
  std::vector<QueryEntry> queries;
  {
    std::ifstream query_file(FLAGS_query);
    if (!query_file.is_open()) {
      fprintf(stderr, "ERROR: Failed to open query file: %s\n",
              FLAGS_query.c_str());
      return -1;
    }
    std::string line;
    while (std::getline(query_file, line)) {
      if (line.empty()) continue;
      std::unordered_map<std::string, std::string> fields;
      if (!parse_jsonl_line(line, &fields)) continue;
      const std::string &query_id = fields["_id"];
      const std::string &query_text = fields["text"];
      if (query_id.empty() || query_text.empty()) continue;
      queries.push_back({query_id, query_text});
    }
  }
  std::cout << "Loaded " << queries.size() << " queries." << std::endl;

  // Limit the number of queries if configured: first keep only queries that
  // have qrels entries (relevant results), then truncate to max_queries.
  if (FLAGS_max_queries > 0) {
    std::vector<QueryEntry> filtered;
    for (auto &q : queries) {
      if (qrels.count(q.query_id) > 0) {
        filtered.push_back(std::move(q));
      }
    }
    queries = std::move(filtered);
    if (static_cast<size_t>(FLAGS_max_queries) < queries.size()) {
      queries.resize(FLAGS_max_queries);
    }
    std::cout << "Limited to " << queries.size()
              << " queries with qrels (--max_queries)." << std::endl;
  }

  // Shared atomic index for work-stealing across threads
  std::atomic<size_t> next_query_index{0};

  // Per-thread result accumulators, merged after all threads finish
  struct ThreadResult {
    LatencyStats latency_stats;
    RecallCounter recall1;
    RecallCounter recall5;
    RecallCounter recall10;
    RecallCounter recall_k;
    uint64_t no_result_count{0};
    uint64_t query_count{0};
  };
  std::vector<ThreadResult> thread_results(num_threads);

  auto query_fts_params = build_fts_index_params(FLAGS_extra_params);
  auto pipeline_result = zvec::detail::AcquireFtsPipeline(*query_fts_params);
  if (!pipeline_result.has_value()) {
    fprintf(stderr,
            "ERROR: Failed to create tokenizer pipeline for "
            "extra_params[%s]: %s\n",
            FLAGS_extra_params.c_str(),
            pipeline_result.error().message().c_str());
    return -1;
  }
  auto &query_pipeline = pipeline_result.value();

  std::cout << "Running queries with " << num_threads << " thread(s)..."
            << std::endl;

  // Create a single shared FtsColumnIndexer in read-only mode. search() is a
  // const method that only performs read-only RocksDB lookups, so it is safe
  // to share across threads.
  FtsColumnIndexer reader;
  {
    // $TF/$MAX_TF/$DOC_LEN are dropped at build time; pass nullptr — the
    // BitPacked path doesn't need them and the Roaring fallback degrades
    // to default tf=1/doc_len=1 when these pointers are null.
    auto open_result =
        reader.open_reader(FLAGS_field, &store, postings_cf, positions_cf,
                           /*term_freq_cf=*/nullptr,
                           /*max_tf_cf=*/nullptr,
                           /*doc_len_cf=*/nullptr, stat_cf);
    if (!open_result.has_value()) {
      fprintf(stderr, "ERROR: Failed to open FtsColumnIndexer, status[%s]\n",
              open_result.error().message().c_str());
      return -1;
    }
  }

  auto worker = [&](int thread_id) {
    ThreadResult &result = thread_results[thread_id];

    while (true) {
      size_t query_idx =
          next_query_index.fetch_add(1, std::memory_order_relaxed);
      if (query_idx >= queries.size()) break;

      const QueryEntry &entry = queries[query_idx];

      std::vector<FtsResult> results;
      bool search_ok = true;
      uint64_t elapsed_us = 0;
      {
        zvec::ailego::ElapsedTime timer;
        // Tokenize query text (match_string style: tokenize then build AST
        // combining tokens with the configured default operator).
        auto tokens = query_pipeline->process(entry.match_text);
        auto ast_root =
            build_query_ast_from_tokens(tokens, FLAGS_default_operator);
        if (ast_root) {
          fts::FtsQueryParams query_params;
          query_params.topk = static_cast<uint32_t>(FLAGS_topk);
          auto search_result = reader.search(*ast_root, query_params);
          if (!search_result.has_value()) {
            fprintf(stderr,
                    "WARN: Thread[%d] search failed for query_id[%s], "
                    "status[%s]\n",
                    thread_id, entry.query_id.c_str(),
                    search_result.error().message().c_str());
            search_ok = false;
          } else {
            results = std::move(search_result.value());
          }
        }
        elapsed_us = timer.micro_seconds();
      }

      if (!search_ok) {
        continue;
      }

      result.latency_stats.add(elapsed_us);
      ++result.query_count;

      if (results.empty()) {
        ++result.no_result_count;
      }

      // Resolve doc_id -> corpus_id (a.k.a. pk) via the forward CF.
      std::vector<std::string> retrieved_corpus_ids;
      retrieved_corpus_ids.reserve(results.size());
      for (const auto &r : results) {
        std::string corpus_id;
        std::string doc_id_key;
        fts::encode_uint32_big_endian(r.doc_id, &doc_id_key);
        if (!store.db_
                 ->Get(store.read_opts_, forward_cf, doc_id_key, &corpus_id)
                 .ok()) {
          corpus_id = "";
        }
        retrieved_corpus_ids.push_back(corpus_id);
      }

      // Compute recall at various cutoffs
      const auto qrels_it = qrels.find(entry.query_id);
      if (qrels_it == qrels.end()) continue;

      const auto &relevant = qrels_it->second;

      // Standard IR Recall@K = |retrieved_topK ∩ relevant| / |relevant|
      auto compute_recall = [&](int cutoff) -> double {
        if (relevant.empty()) return 0.0;
        int limit =
            std::min(cutoff, static_cast<int>(retrieved_corpus_ids.size()));
        int hits = 0;
        for (int i = 0; i < limit; ++i) {
          if (relevant.count(retrieved_corpus_ids[i]) > 0) {
            hits++;
          }
        }
        return static_cast<double>(hits) / static_cast<double>(relevant.size());
      };

      result.recall1.add(compute_recall(1));
      result.recall5.add(compute_recall(5));
      result.recall10.add(compute_recall(10));
      result.recall_k.add(compute_recall(FLAGS_topk));
    }
  };

  // Launch threads and measure total wall-clock time
  auto wall_start = std::chrono::steady_clock::now();

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    threads.emplace_back(worker, thread_id);
  }
  for (auto &thread : threads) {
    thread.join();
  }

  auto wall_end = std::chrono::steady_clock::now();
  uint64_t wall_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(wall_end -
                                                            wall_start)
          .count());

  // Merge per-thread results
  LatencyStats merged_latency;
  RecallCounter merged_recall1, merged_recall5, merged_recall10,
      merged_recall_k;
  uint64_t total_query_count = 0;
  uint64_t total_no_result_count = 0;

  for (const auto &result : thread_results) {
    for (uint64_t sample : result.latency_stats.samples) {
      merged_latency.add(sample);
    }
    merged_recall1.sum += result.recall1.sum;
    merged_recall1.total += result.recall1.total;
    merged_recall5.sum += result.recall5.sum;
    merged_recall5.total += result.recall5.total;
    merged_recall10.sum += result.recall10.sum;
    merged_recall10.total += result.recall10.total;
    merged_recall_k.sum += result.recall_k.sum;
    merged_recall_k.total += result.recall_k.total;
    total_query_count += result.query_count;
    total_no_result_count += result.no_result_count;
  }

  // Output results
  std::cout << std::endl;
  std::cout << "=== SEARCH RESULTS ===" << std::endl;
  std::cout << "Threads          : " << num_threads << std::endl;
  std::cout << "Total queries    : " << total_query_count << std::endl;
  std::cout << "No-result queries: " << total_no_result_count << std::endl;
  std::cout << "Wall-clock time  : " << wall_ms << " ms" << std::endl;
  if (wall_ms > 0) {
    std::cout << "Throughput       : " << total_query_count * 1000ULL / wall_ms
              << " queries/s" << std::endl;
  }
  std::cout << std::endl;

  merged_latency.print("Search (per-query)");
  std::cout << std::endl;

  if (merged_recall1.total > 0) {
    std::cout << "=== RECALL ===" << std::endl;
    std::cout << "  Recall@1  : " << merged_recall1.ratio() << " (evaluated on "
              << merged_recall1.total << " queries)" << std::endl;
    std::cout << "  Recall@5  : " << merged_recall5.ratio() << " (evaluated on "
              << merged_recall5.total << " queries)" << std::endl;
    std::cout << "  Recall@10 : " << merged_recall10.ratio()
              << " (evaluated on " << merged_recall10.total << " queries)"
              << std::endl;
    if (FLAGS_topk > 10) {
      std::cout << "  Recall@" << FLAGS_topk << " : " << merged_recall_k.ratio()
                << " (evaluated on " << merged_recall_k.total << " queries)"
                << std::endl;
    }
  } else {
    std::cout << "No qrels matched for evaluated queries." << std::endl;
  }

  store.close();
  return 0;
}

// ---------------------------------------------------------------------------
// SEARCH MODE (db): use zvec Collection::query(Fts)
// ---------------------------------------------------------------------------
static int do_search_db() {
  const int num_threads = std::max(1, FLAGS_threads);

  std::cout << "=== SEARCH MODE (db) ===" << std::endl;
  std::cout << "Index            : " << FLAGS_index << std::endl;
  std::cout << "Query            : " << FLAGS_query << std::endl;
  std::cout << "Qrels            : " << FLAGS_qrels << std::endl;
  std::cout << "TopK             : " << FLAGS_topk << std::endl;
  std::cout << "Field            : " << FLAGS_field << std::endl;
  std::cout << "Threads          : " << num_threads << std::endl;

  // Open existing collection in read-only mode
  CollectionOptions options;
  options.read_only_ = true;

  auto open_result = Collection::Open(FLAGS_index, options);
  if (!open_result.has_value()) {
    fprintf(stderr, "ERROR: Failed to open collection at [%s]: %s\n",
            FLAGS_index.c_str(), open_result.error().message().c_str());
    return -1;
  }
  auto collection = open_result.value();

  // Load qrels
  auto qrels = load_qrels(FLAGS_qrels);

  // Pre-load queries
  std::vector<QueryEntry> queries;
  {
    std::ifstream query_file(FLAGS_query);
    if (!query_file.is_open()) {
      fprintf(stderr, "ERROR: Failed to open query file: %s\n",
              FLAGS_query.c_str());
      return -1;
    }
    std::string line;
    while (std::getline(query_file, line)) {
      if (line.empty()) continue;
      std::unordered_map<std::string, std::string> fields;
      if (!parse_jsonl_line(line, &fields)) continue;
      const std::string &query_id = fields["_id"];
      const std::string &query_text = fields["text"];
      if (query_id.empty() || query_text.empty()) continue;
      queries.push_back({query_id, query_text});
    }
  }
  std::cout << "Loaded " << queries.size() << " queries." << std::endl;

  // Limit the number of queries if configured: first keep only queries that
  // have qrels entries (relevant results), then truncate to max_queries.
  if (FLAGS_max_queries > 0) {
    std::vector<QueryEntry> filtered;
    for (auto &q : queries) {
      if (qrels.count(q.query_id) > 0) {
        filtered.push_back(std::move(q));
      }
    }
    queries = std::move(filtered);
    if (static_cast<size_t>(FLAGS_max_queries) < queries.size()) {
      queries.resize(FLAGS_max_queries);
    }
    std::cout << "Limited to " << queries.size()
              << " queries with qrels (--max_queries)." << std::endl;
  }

  // Per-thread result accumulators
  std::atomic<size_t> next_query_index{0};
  std::atomic<bool> fatal_error{false};

  struct ThreadResult {
    LatencyStats latency_stats;
    RecallCounter recall1;
    RecallCounter recall5;
    RecallCounter recall10;
    RecallCounter recall_k;
    uint64_t no_result_count{0};
    uint64_t query_count{0};
  };
  std::vector<ThreadResult> thread_results(num_threads);

  std::cout << "Running queries via Collection API with " << num_threads
            << " thread(s)..." << std::endl;

  auto worker = [&](int thread_id) {
    ThreadResult &result = thread_results[thread_id];

    while (true) {
      if (fatal_error.load(std::memory_order_relaxed)) break;
      size_t query_idx =
          next_query_index.fetch_add(1, std::memory_order_relaxed);
      if (query_idx >= queries.size()) break;

      const QueryEntry &entry = queries[query_idx];

      SearchQuery vq;
      vq.target_.field_name_ = FLAGS_field;
      vq.topk_ = FLAGS_topk;
      FtsClause fts;
      fts.match_string_ = entry.match_text;
      vq.target_.clause_ = fts;

      uint64_t elapsed_us = 0;
      std::vector<std::string> retrieved_corpus_ids;
      {
        zvec::ailego::ElapsedTime query_timer;
        auto query_result = collection->query(vq);
        elapsed_us = query_timer.micro_seconds();

        if (query_result.has_value()) {
          const auto &doc_list = query_result.value();
          retrieved_corpus_ids.reserve(doc_list.size());
          for (const auto &doc_ptr : doc_list) {
            retrieved_corpus_ids.push_back(doc_ptr->pk());
          }
        } else {
          fprintf(stderr, "ERROR: Thread[%d] Fts failed for query_id[%s]: %s\n",
                  thread_id, entry.query_id.c_str(),
                  query_result.error().message().c_str());
          fatal_error.store(true, std::memory_order_relaxed);
          break;
        }
      }

      result.latency_stats.add(elapsed_us);
      ++result.query_count;

      if (retrieved_corpus_ids.empty()) {
        ++result.no_result_count;
      }

      // Compute recall
      const auto qrels_it = qrels.find(entry.query_id);
      if (qrels_it == qrels.end()) continue;
      const auto &relevant = qrels_it->second;

      auto compute_recall = [&](int cutoff) -> double {
        if (relevant.empty()) return 0.0;
        int limit =
            std::min(cutoff, static_cast<int>(retrieved_corpus_ids.size()));
        int hits = 0;
        for (int i = 0; i < limit; ++i) {
          if (relevant.count(retrieved_corpus_ids[i]) > 0) {
            hits++;
          }
        }
        return static_cast<double>(hits) / static_cast<double>(relevant.size());
      };

      result.recall1.add(compute_recall(1));
      result.recall5.add(compute_recall(5));
      result.recall10.add(compute_recall(10));
      result.recall_k.add(compute_recall(FLAGS_topk));
    }
  };

  auto wall_start = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    threads.emplace_back(worker, thread_id);
  }
  for (auto &thread : threads) {
    thread.join();
  }

  if (fatal_error.load()) {
    fprintf(stderr, "ERROR: Aborting: Fts failed during search\n");
    return -1;
  }

  auto wall_end = std::chrono::steady_clock::now();
  uint64_t wall_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(wall_end -
                                                            wall_start)
          .count());

  // Merge per-thread results
  LatencyStats merged_latency;
  RecallCounter merged_recall1, merged_recall5, merged_recall10,
      merged_recall_k;
  uint64_t total_query_count = 0;
  uint64_t total_no_result_count = 0;

  for (const auto &result : thread_results) {
    for (uint64_t sample : result.latency_stats.samples) {
      merged_latency.add(sample);
    }
    merged_recall1.sum += result.recall1.sum;
    merged_recall1.total += result.recall1.total;
    merged_recall5.sum += result.recall5.sum;
    merged_recall5.total += result.recall5.total;
    merged_recall10.sum += result.recall10.sum;
    merged_recall10.total += result.recall10.total;
    merged_recall_k.sum += result.recall_k.sum;
    merged_recall_k.total += result.recall_k.total;
    total_query_count += result.query_count;
    total_no_result_count += result.no_result_count;
  }

  std::cout << std::endl;
  std::cout << "=== SEARCH RESULTS (db) ===" << std::endl;
  std::cout << "Threads          : " << num_threads << std::endl;
  std::cout << "Total queries    : " << total_query_count << std::endl;
  std::cout << "No-result queries: " << total_no_result_count << std::endl;
  std::cout << "Wall-clock time  : " << wall_ms << " ms" << std::endl;
  if (wall_ms > 0) {
    std::cout << "Throughput       : " << total_query_count * 1000ULL / wall_ms
              << " queries/s" << std::endl;
  }
  std::cout << std::endl;

  merged_latency.print("Search (per-query)");
  std::cout << std::endl;

  if (merged_recall1.total > 0) {
    std::cout << "=== RECALL ===" << std::endl;
    std::cout << "  Recall@1  : " << merged_recall1.ratio() << " (evaluated on "
              << merged_recall1.total << " queries)" << std::endl;
    std::cout << "  Recall@5  : " << merged_recall5.ratio() << " (evaluated on "
              << merged_recall5.total << " queries)" << std::endl;
    std::cout << "  Recall@10 : " << merged_recall10.ratio()
              << " (evaluated on " << merged_recall10.total << " queries)"
              << std::endl;
    if (FLAGS_topk > 10) {
      std::cout << "  Recall@" << FLAGS_topk << " : " << merged_recall_k.ratio()
                << " (evaluated on " << merged_recall_k.total << " queries)"
                << std::endl;
    }
  } else {
    std::cout << "No qrels matched for evaluated queries." << std::endl;
  }

  return 0;
}

// ---------------------------------------------------------------------------
// STATS MODE
// ---------------------------------------------------------------------------
static int do_stats() {
  std::cout << "=== STATS MODE ===" << std::endl;
  std::cout << "Index : " << FLAGS_index << std::endl;
  std::cout << "Field : " << FLAGS_field << std::endl;

  // Open RocksDB (existing).  $TF/$MAX_TF/$DOC_LEN are dropped at build
  // time, so open without them.  Sections that scan these CFs are now
  // gated on the corresponding pointers being non-null (always null here
  // post-drop) and simply skipped with an explanatory message.
  RocksdbContext store;
  if (!open_fts_store(&store, FLAGS_field, /*existing=*/true,
                      /*index_path=*/"", /*with_side_cfs=*/false)) {
    return -1;
  }

  rocksdb::ColumnFamilyHandle *postings_cf = store.get_cf(FLAGS_field);
  rocksdb::ColumnFamilyHandle *stat_cf = store.get_cf(zvec::kFtsStatCfName);
  // $MAX_TF/$DOC_LEN are not opened above; keep nullptrs so the
  // doc-length / max-tf scan sections degrade gracefully.
  rocksdb::ColumnFamilyHandle *max_tf_cf = nullptr;
  rocksdb::ColumnFamilyHandle *doc_len_cf = nullptr;

  if (!postings_cf || !stat_cf) {
    fprintf(stderr, "ERROR: Failed to get required column families\n");
    return -1;
  }

  // ---------------------------------------------------------------
  // 1. Segment-level statistics (total_docs, total_tokens)
  // ---------------------------------------------------------------
  uint64_t total_docs = 0;
  uint64_t total_tokens = 0;
  {
    const std::string total_docs_key = FLAGS_field + "_total_docs";
    const std::string total_tokens_key = FLAGS_field + "_total_tokens";
    std::string value;
    if (store.db_->Get(store.read_opts_, stat_cf, total_docs_key, &value)
            .ok() &&
        value.size() >= sizeof(uint64_t)) {
      std::memcpy(&total_docs, value.data(), sizeof(uint64_t));
    }
    value.clear();
    if (store.db_->Get(store.read_opts_, stat_cf, total_tokens_key, &value)
            .ok() &&
        value.size() >= sizeof(uint64_t)) {
      std::memcpy(&total_tokens, value.data(), sizeof(uint64_t));
    }
  }

  double avg_doc_len = total_docs > 0 ? static_cast<double>(total_tokens) /
                                            static_cast<double>(total_docs)
                                      : 0.0;

  std::cout << std::endl;
  std::cout << "--- Segment Statistics ---" << std::endl;
  std::cout << "  Total documents : " << total_docs << std::endl;
  std::cout << "  Total tokens    : " << total_tokens << std::endl;
  std::cout << "  Avg doc length  : " << avg_doc_len << std::endl;

  // ---------------------------------------------------------------
  // 2. Vocabulary & posting list statistics
  // ---------------------------------------------------------------
  std::cout << std::endl;
  std::cout << "--- Vocabulary & Posting List Statistics ---" << std::endl;
  std::cout << "  Scanning postings CF..." << std::flush;

  uint64_t vocab_size = 0;
  uint64_t total_postings_entries = 0;  // sum of all posting list lengths
  uint64_t total_postings_bytes = 0;    // sum of serialized bitmap sizes
  uint64_t max_posting_len = 0;
  std::string max_posting_term;

  // Posting list length distribution buckets
  // [1], [2-10], [11-100], [101-1K], [1K-10K], [10K-100K], [100K+]
  uint64_t bucket_1 = 0;
  uint64_t bucket_2_10 = 0;
  uint64_t bucket_11_100 = 0;
  uint64_t bucket_101_1k = 0;
  uint64_t bucket_1k_10k = 0;
  uint64_t bucket_10k_100k = 0;
  uint64_t bucket_100k_plus = 0;

  // Format counters
  uint64_t roaring_count = 0;
  uint64_t bitpacked_count = 0;

  {
    auto iter = std::unique_ptr<rocksdb::Iterator>(
        store.db_->NewIterator(store.read_opts_, postings_cf));
    while (iter->Valid()) {
      const std::string term = iter->key().ToString();
      const std::string posting_data = iter->value().ToString();

      ++vocab_size;
      total_postings_bytes += posting_data.size();

      uint64_t cardinality = 0;

      if (BitPackedPostingList::is_bitpacked_format(posting_data.data(),
                                                    posting_data.size())) {
        // BitPacked format: read num_docs from FileHeader
        ++bitpacked_count;
        fts::BitPackedPostingIterator bp_iter;
        if (bp_iter.open(posting_data.data(), posting_data.size()) == 0) {
          cardinality = bp_iter.cost();
        }
      } else {
        // Roaring Bitmap format
        ++roaring_count;
        roaring_bitmap_t *bitmap = roaring_bitmap_portable_deserialize_safe(
            posting_data.data(), posting_data.size());
        if (bitmap) {
          cardinality = roaring_bitmap_get_cardinality(bitmap);
          roaring_bitmap_free(bitmap);
        }
      }

      total_postings_entries += cardinality;

      if (cardinality > max_posting_len) {
        max_posting_len = cardinality;
        max_posting_term = term;
      }

      // Bucket distribution
      if (cardinality <= 1) {
        ++bucket_1;
      } else if (cardinality <= 10) {
        ++bucket_2_10;
      } else if (cardinality <= 100) {
        ++bucket_11_100;
      } else if (cardinality <= 1000) {
        ++bucket_101_1k;
      } else if (cardinality <= 10000) {
        ++bucket_1k_10k;
      } else if (cardinality <= 100000) {
        ++bucket_10k_100k;
      } else {
        ++bucket_100k_plus;
      }

      if (vocab_size % 10000 == 0) {
        std::cout << "\r  Scanning postings CF... " << vocab_size << " terms"
                  << std::flush;
      }

      iter->Next();
    }
    // iter auto-closes via unique_ptr
  }

  std::cout << "\r  Scanning postings CF... done.          " << std::endl;
  std::cout << "  Posting format        : " << roaring_count << " Roaring, "
            << bitpacked_count << " BitPacked" << std::endl;
  std::cout << "  Vocabulary size       : " << vocab_size << std::endl;
  std::cout << "  Total postings entries : " << total_postings_entries
            << std::endl;
  std::cout << "  Total postings bytes   : " << total_postings_bytes / 1024
            << " KB" << std::endl;
  if (vocab_size > 0) {
    std::cout << "  Avg posting list len  : "
              << static_cast<double>(total_postings_entries) / vocab_size
              << std::endl;
    std::cout << "  Avg posting bytes     : "
              << static_cast<double>(total_postings_bytes) / vocab_size << " B"
              << std::endl;
  }
  std::cout << "  Max posting list len  : " << max_posting_len;
  if (!max_posting_term.empty()) {
    std::cout << " (term: \"" << max_posting_term << "\")";
  }
  std::cout << std::endl;

  std::cout << std::endl;
  std::cout << "  Posting list length distribution:" << std::endl;
  std::cout << "    [1]          : " << bucket_1 << std::endl;
  std::cout << "    [2-10]       : " << bucket_2_10 << std::endl;
  std::cout << "    [11-100]     : " << bucket_11_100 << std::endl;
  std::cout << "    [101-1K]     : " << bucket_101_1k << std::endl;
  std::cout << "    [1K-10K]     : " << bucket_1k_10k << std::endl;
  std::cout << "    [10K-100K]   : " << bucket_10k_100k << std::endl;
  std::cout << "    [100K+]      : " << bucket_100k_plus << std::endl;

  // ---------------------------------------------------------------
  // 3. Document length distribution
  // ---------------------------------------------------------------
  std::cout << std::endl;
  std::cout << "--- Document Length Distribution ---" << std::endl;

  uint64_t doc_count = 0;
  uint64_t sum_doc_len = 0;
  uint32_t min_doc_len = UINT32_MAX;
  uint32_t max_doc_len = 0;
  std::vector<uint32_t> all_doc_lens;

  if (doc_len_cf) {
    auto iter = std::unique_ptr<rocksdb::Iterator>(
        store.db_->NewIterator(store.read_opts_, doc_len_cf));
    while (iter->Valid()) {
      const std::string value = iter->value().ToString();
      if (value.size() >= sizeof(uint32_t)) {
        uint32_t doc_len = 0;
        std::memcpy(&doc_len, value.data(), sizeof(uint32_t));
        ++doc_count;
        sum_doc_len += doc_len;
        if (doc_len < min_doc_len) min_doc_len = doc_len;
        if (doc_len > max_doc_len) max_doc_len = doc_len;
        all_doc_lens.push_back(doc_len);
      }
      iter->Next();
    }
    // iter auto-closes via unique_ptr
  } else {
    std::cout << "  $DOC_LEN CF was dropped at build time after"
              << " convert_postings_to_bitpacked()." << std::endl
              << "  Per-doc length info is now inlined in BitPacked"
              << " postings; skipping distribution scan." << std::endl;
  }

  if (doc_count > 0) {
    std::sort(all_doc_lens.begin(), all_doc_lens.end());

    auto percentile = [&](double p) -> uint32_t {
      size_t idx = static_cast<size_t>(p * all_doc_lens.size());
      if (idx >= all_doc_lens.size()) idx = all_doc_lens.size() - 1;
      return all_doc_lens[idx];
    };

    std::cout << "  Doc count     : " << doc_count << std::endl;
    std::cout << "  Avg doc length: "
              << static_cast<double>(sum_doc_len) / doc_count << std::endl;
    std::cout << "  Min doc length: " << min_doc_len << std::endl;
    std::cout << "  P25 doc length: " << percentile(0.25) << std::endl;
    std::cout << "  P50 doc length: " << percentile(0.50) << std::endl;
    std::cout << "  P75 doc length: " << percentile(0.75) << std::endl;
    std::cout << "  P95 doc length: " << percentile(0.95) << std::endl;
    std::cout << "  P99 doc length: " << percentile(0.99) << std::endl;
    std::cout << "  Max doc length: " << max_doc_len << std::endl;
  } else {
    std::cout << "  No documents found in $DOC_LEN CF." << std::endl;
  }

  // ---------------------------------------------------------------
  // 4. Max-TF statistics (top terms by max term frequency)
  // ---------------------------------------------------------------
  if (max_tf_cf) {
    std::cout << std::endl;
    std::cout << "--- Top Terms by Max Term Frequency ---" << std::endl;

    struct TermMaxTf {
      std::string term;
      uint32_t max_tf;
    };

    // Collect all and sort by max_tf descending, show top 20
    std::vector<TermMaxTf> term_max_tfs;
    {
      auto iter = std::unique_ptr<rocksdb::Iterator>(
          store.db_->NewIterator(store.read_opts_, max_tf_cf));
      while (iter->Valid()) {
        const std::string term = iter->key().ToString();
        const std::string value = iter->value().ToString();
        uint32_t max_tf = 0;
        if (value.size() >= sizeof(uint32_t)) {
          std::memcpy(&max_tf, value.data(), sizeof(uint32_t));
        }
        term_max_tfs.push_back({term, max_tf});
        iter->Next();
      }
      // iter auto-closes via unique_ptr
    }

    std::sort(term_max_tfs.begin(), term_max_tfs.end(),
              [](const TermMaxTf &a, const TermMaxTf &b) {
                return a.max_tf > b.max_tf;
              });

    size_t show_count = std::min<size_t>(20, term_max_tfs.size());
    for (size_t i = 0; i < show_count; ++i) {
      std::cout << "  " << (i + 1) << ". \"" << term_max_tfs[i].term
                << "\" max_tf=" << term_max_tfs[i].max_tf << std::endl;
    }
  }

  // ---------------------------------------------------------------
  // 5. Storage size summary
  // ---------------------------------------------------------------
  std::cout << std::endl;
  std::cout << "--- Storage Size Summary ---" << std::endl;
  std::cout << "  Postings CF ($POSTINGS) : " << total_postings_bytes / 1024
            << " KB (serialized bitmap data)" << std::endl;
  std::cout << "  (Other CF sizes require RocksDB property queries or dump)"
            << std::endl;

  std::cout << std::endl;
  std::cout << "=== STATS COMPLETE ===" << std::endl;

  store.close();
  return 0;
}


// Standalone FTS comparison: both formats use exactly the same mutable
// field schema and row IDs. The descriptor below belongs
// to this benchmark, not to a Collection; it is never a production manifest.
static double index_milliseconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

static void index_report_resources() {
#if defined(__APPLE__) || defined(__linux__)
  struct rusage usage = {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    uint64_t bytes = usage.ru_maxrss;
#if defined(__linux__)
    bytes *= 1024;
#endif
    std::cout << "METRIC\tpeak_rss_bytes\t" << bytes << '\n';
    std::cout << "METRIC\tcpu_user_s\t"
              << usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1e-6
              << "\nMETRIC\tcpu_system_s\t"
              << usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1e-6 << '\n';
  }
#endif
  const auto pool = ailego::MemoryLimitPool::get_instance().stats();
  std::cout << "METRIC\tbuffer_pool_used_bytes\t" << pool.used << '\n'
            << "METRIC\tbuffer_pool_budget_bytes\t" << pool.pool_size << '\n';
}

static Result<uint64_t> index_bytes(const std::string &path,
                                    bool sst_only = false) {
  std::error_code error;
  uint64_t bytes = 0;
  std::filesystem::recursive_directory_iterator it(path, error), end;
  while (!error && it != end) {
    const auto type = it->symlink_status(error);
    if (error) {
      break;
    }
    if (std::filesystem::is_regular_file(type) &&
        (!sst_only || it->path().extension() == ".sst")) {
      auto size = it->file_size(error);
      if (error) {
        break;
      }
      bytes += size;
    }
    it.increment(error);
  }
  if (error) {
    return tl::make_unexpected(
        Status::InternalError("Cannot measure index: ", error.message()));
  }
  return bytes;
}

static Status index_sync_tree(const std::string &path) {
  std::error_code error;
  std::vector<std::filesystem::path> directories{path};
  std::filesystem::recursive_directory_iterator it(path, error), end;
  while (!error && it != end) {
    const auto type = it->symlink_status(error);
    if (error) {
      break;
    }
    if (std::filesystem::is_directory(type)) {
      directories.push_back(it->path());
    } else if (std::filesystem::is_regular_file(type)) {
      auto status = DurableFile::SyncPath(it->path().u8string());
      CHECK_RETURN_STATUS(status);
    } else {
      return Status::InvalidArgument("Unexpected benchmark file type");
    }
    it.increment(error);
  }
  if (error) {
    return Status::InternalError("Cannot sync index tree: ", error.message());
  }
  for (auto it = directories.rbegin(); it != directories.rend(); ++it) {
    auto status = DurableFile::SyncDirectory(it->u8string());
    CHECK_RETURN_STATUS(status);
  }
  return Status::OK();
}

static bool index_valid_id(const std::string &id) {
  return !id.empty() && id.find_first_of("\t\r\n") == std::string::npos;
}

static void index_report_rocksdb(const FtsIndexer::Ptr &indexer,
                                 const std::string &field) {
  auto *ctx = indexer->get(field)->ctx();
  if (!ctx) {
    return;
  }
  const auto options = ctx->db_->GetOptions(ctx->get_cf(field));
  const auto *table =
      options.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
  std::cout << "METRIC\twrite_buffer_bytes\t" << options.write_buffer_size
            << '\n'
            << "METRIC\tcompression_enum\t"
            << static_cast<int>(options.compression) << '\n'
            << "METRIC\trocksdb_cache_capacity_bytes\t"
            << (table && table->block_cache ? table->block_cache->GetCapacity()
                                            : 0)
            << '\n';
}

using BenchmarkColumn = std::function<Result<FtsColumnIndexerPtr>()>;
static Status index_query_passes(const FieldSchema &field,
                                 const BenchmarkColumn &open_column);

static Status index_build(bool search_writing) {
  if (search_writing &&
      (FLAGS_threads != 1 || FLAGS_index_passes < 1 || FLAGS_topk < 1 ||
       FLAGS_query.empty() || FLAGS_result_file.empty())) {
    return Status::InvalidArgument(
        "search-writing needs one reader, query and result files, and positive "
        "passes and topk");
  }
  const bool use_runs = FLAGS_index_writer == "runs";
  if ((!use_runs && FLAGS_index_writer != "rocksdb") ||
      (use_runs && FLAGS_index_format != "custom") ||
      FLAGS_index_active_mb < 1 || FLAGS_index_active_mb > 64 ||
      FLAGS_index_soft_runs < 2 ||
      FLAGS_index_hard_runs < FLAGS_index_soft_runs ||
      static_cast<size_t>(FLAGS_index_hard_runs) >
          FtsWritingDescriptor::kMaxRuns ||
      FLAGS_index_probe_every < 0) {
    return Status::InvalidArgument("Invalid mutable writer, format or budget");
  }
  if (FLAGS_corpus.empty() ||
      (FLAGS_index_format != "rocksdb" && FLAGS_index_format != "custom")) {
    return Status::InvalidArgument(
        "Index build requires corpus and rocksdb/custom format");
  }
  std::ifstream corpus(FLAGS_corpus);
  if (!corpus) {
    return Status::InvalidArgument("Cannot open corpus");
  }
  std::error_code error;
  if (!std::filesystem::create_directory(FLAGS_index, error)) {
    return Status::InvalidArgument("Index destination must be new: ",
                                   error.message());
  }
  const auto started = std::chrono::steady_clock::now();
  const auto fields = FieldSchemaPtrList{make_fts_field_schema(
      FLAGS_field, build_fts_index_params(FLAGS_extra_params))};
  auto retirement = FtsRetirementQueue::ForDirectory(FLAGS_index);
  const auto mutable_path = FileHelper::MakeFtsIndexPath(FLAGS_index, 0);
  CollectionSchema schema{"fts_bench"};
  auto status = schema.add_field(fields[0]);
  CHECK_RETURN_STATUS(status);
  FtsIndexer::Ptr mutable_index;
  FtsWritingIndex::Ptr writer;
  if (use_runs) {
    FtsWritingOptions options;
    options.active_bytes = size_t(FLAGS_index_active_mb) << 20;
    options.soft_runs = FLAGS_index_soft_runs;
    options.hard_runs = FLAGS_index_hard_runs;
    auto result = FtsWritingIndex::Open(
        FLAGS_index, 0, 0, FLAGS_index_mmap, schema, retirement,
        std::make_shared<FtsReadBudget>(64u << 20), options);
    if (!result) {
      return result.error();
    }
    writer = std::move(*result);
  } else {
    mutable_index = FtsIndexer::CreateAndOpen(mutable_path, fields, true, false,
                                              retirement);
    if (!mutable_index) {
      return Status::InternalError("Cannot create mutable FTS");
    }
    index_report_rocksdb(mutable_index, FLAGS_field);
  }
  WalFilePtr wal;
  if (FLAGS_index_wal) {
    WalOptions options;
    options.create_new = true;
    if (WalFile::CreateAndOpen(FLAGS_index + "/benchmark.wal", options, &wal) !=
        0) {
      return Status::InternalError("Cannot create benchmark WAL");
    }
  }
  std::cout << "METRIC\tindex_writer\t" << FLAGS_index_writer
            << "\nMETRIC\tindex_wal\t" << FLAGS_index_wal << '\n';
  std::cout << "METRIC\tingest_threads\t1\n";
  std::ofstream ids(FLAGS_index + "/document_ids.tsv");
  if (!ids) {
    return Status::InternalError("Cannot create document ID mapping");
  }
  uint64_t rows = 0;
  // Fixed histogram; report the first integer microsecond covering the
  // percentile. The final bucket collects latencies of 100 ms and longer.
  std::vector<uint64_t> latency(100001);
  double longest_ms = 0, probe_ms = 0;
  uint64_t probes = 0;
  std::string line;
  while (std::getline(corpus, line)) {
    std::unordered_map<std::string, std::string> doc;
    if (!parse_jsonl_line(line, &doc) || !index_valid_id(doc["_id"]) ||
        !doc.count("text") || rows >= UINT32_MAX) {
      return Status::InvalidArgument("Invalid corpus row ", rows);
    }
    const auto content =
        doc["title"].empty() ? doc["text"] : doc["title"] + " " + doc["text"];
    const auto write_start = std::chrono::steady_clock::now();
    std::unique_ptr<PreparedFtsDocument> candidate;
    if (writer) {
      auto prepared = writer->prepare({content});
      if (!prepared) {
        return prepared.error();
      }
      candidate = std::move(*prepared);
    }
    if (wal) {
      Doc record;
      record.set_pk(doc["_id"]);
      record.set_operator(Operator::INSERT);
      record.set(FLAGS_field, content);
      const auto payload = record.serialize();
      if (wal->append(std::string(payload.begin(), payload.end())) != 0) {
        return Status::InternalError("Benchmark WAL append failed");
      }
    }
    if (writer) {
      writer->apply(*candidate);
    } else {
      status = mutable_index->insert(FLAGS_field, rows, content);
      CHECK_RETURN_STATUS(status);
    }
    const auto ms = index_milliseconds(write_start);
    longest_ms = std::max(longest_ms, ms);
    ++latency[std::min<size_t>(latency.size() - 1, std::ceil(ms * 1000))];
    ids << rows << '\t' << doc["_id"] << '\n';
    ++rows;
    if (FLAGS_index_probe_every && rows % FLAGS_index_probe_every == 0) {
      auto start = std::chrono::steady_clock::now();
      auto pipeline = detail::AcquireFtsPipeline(
          *std::static_pointer_cast<zvec::FtsIndexParams>(
              fields[0]->index_params()));
      if (!pipeline) {
        return pipeline.error();
      }
      auto tokens = (*pipeline)->process(content);
      if (!tokens.empty()) {
        auto column =
            writer
                ? writer->reader(FLAGS_field)
                : Result<FtsColumnIndexerPtr>(mutable_index->get(FLAGS_field));
        if (!column) {
          return column.error();
        }
        fts::FtsQueryParams params;
        params.topk = FLAGS_topk;
        auto hits = (*column)->search(TermNode(tokens.front().text), params);
        if (!hits || hits->empty()) {
          return hits ? Status::InternalError(
                            "Writing probe missed a present term")
                      : hits.error();
        }
        ++probes;
      }
      probe_ms += index_milliseconds(start);
    }
    if (rows % 10000 == 0) {
      std::cout << "Indexed " << rows << " rows" << std::endl;
    }
  }
  ids.close();
  if (corpus.bad() || ids.fail() || rows == 0) {
    return Status::InternalError(
        "Corpus or ID mapping I/O failed, or empty corpus");
  }
  if (search_writing) {
    // Query the open writer before the final flush or seal. Acquire the
    // current column for each query, as a read of a writing segment does.
    std::cout << "METRIC\tsearch_state\twriting\nMETRIC\ttotal_docs\t" << rows
              << "\nMETRIC\tingest_before_search_ms\t"
              << index_milliseconds(started) << std::endl;
    if (writer) {
      std::cout << "METRIC\tpublished_flushes\t" << writer->flush_count()
                << "\nMETRIC\tpublished_merges\t" << writer->merge_count()
                << std::endl;
    }
    auto open_column = [&]() -> Result<FtsColumnIndexerPtr> {
      if (writer) {
        return writer->reader(FLAGS_field);
      }
      return mutable_index->get(FLAGS_field);
    };
    return index_query_passes(*fields.front(), open_column);
  }
  const auto ingest_only = index_milliseconds(started);
  if (wal && wal->flush() != 0) {
    return Status::InternalError("Benchmark WAL flush failed");
  }
  status = writer ? writer->flush() : mutable_index->flush();
  CHECK_RETURN_STATUS(status);
  const auto ingest_ms = index_milliseconds(started);
  const auto mutable_sst =
      writer ? Result<uint64_t>(0) : index_bytes(mutable_path, true);
  if (!mutable_sst) {
    return mutable_sst.error();
  }
  auto column =
      writer ? writer->reader(FLAGS_field)
             : Result<FtsColumnIndexerPtr>(mutable_index->get(FLAGS_field));
  if (!column) {
    return column.error();
  }
  const auto tokens = (*column)->total_tokens();
  column->reset();
  const auto seal_started = std::chrono::steady_clock::now();
  BlockMeta block{0,        BlockType::FTS_INDEX,        0,
                  rows - 1, static_cast<uint32_t>(rows), {FLAGS_field}};
  FtsIndexer::Ptr prepared;
  if (FLAGS_index_format == "custom") {
    FtsIndexer::CustomTarget target{FLAGS_index, 0, block, FLAGS_index_mmap};
    auto result =
        writer ? writer->seal(target)
               : mutable_index->prepare_custom(target, fields, retirement);
    if (!result) {
      return result.error();
    }
    prepared = std::move(*result);
    block = *prepared->custom_block();
  } else {
    status = mutable_index->seal_all();
    CHECK_RETURN_STATUS(status);
    status = mutable_index->flush();
    CHECK_RETURN_STATUS(status);
  }
  // Closing stops background mutation before syncing the full file set.
  if (mutable_index) {
    status = mutable_index->close();
    CHECK_RETURN_STATUS(status);
  }
  status = index_sync_tree(FLAGS_index);
  CHECK_RETURN_STATUS(status);
  const auto seal_ms = index_milliseconds(seal_started);
  Version descriptor;
  descriptor.set_schema(schema);
  descriptor.set_enable_mmap(FLAGS_index_mmap);
  auto segment = std::make_shared<SegmentMeta>(0);
  segment->add_persisted_block(block);
  status = descriptor.add_persisted_segment_meta(segment);
  CHECK_RETURN_STATUS(status);
  const auto publish_started = std::chrono::steady_clock::now();
  status = Version::Save(FLAGS_index + "/benchmark.manifest", descriptor);
  CHECK_RETURN_STATUS(status);
  status = index_sync_tree(FLAGS_index);
  CHECK_RETURN_STATUS(status);
  if (prepared) {
    prepared->preserve_files();
    // Mutable input is retained through descriptor durability. It is not
    // counted as the final immutable custom index.
    if (writer) {
      std::cout << "METRIC\trun_flushes\t" << writer->flush_count()
                << "\nMETRIC\trun_merges\t" << writer->merge_count() << '\n';
      const auto &io = writer->io_stats();
      std::cout << "METRIC\trun_flush_output_file_bytes\t"
                << io.flush_output_bytes
                << "\nMETRIC\trun_merge_input_file_bytes\t"
                << io.merge_input_bytes
                << "\nMETRIC\trun_merge_output_file_bytes\t"
                << io.merge_output_bytes
                << "\nMETRIC\trun_seal_input_file_bytes\t"
                << writer->run_file_bytes() << '\n';
      auto report_spools = [](const char *stage,
                              const zvec::fts::FtsSpoolStats &stats) {
        std::cout << "METRIC\t" << stage << "_spool_read_bytes\t"
                  << stats.read_bytes << "\nMETRIC\t" << stage
                  << "_spool_written_bytes\t" << stats.written_bytes
                  << "\nMETRIC\t" << stage << "_job_peak_reserved_disk_bytes\t"
                  << stats.peak_reserved_bytes << '\n';
      };
      report_spools("run_flush", io.flush_spools);
      report_spools("run_merge", io.merge_spools);
      report_spools("run_seal", prepared->spool_stats());
      const auto usage = writer->memory_usage();
      const char *const metrics[] = {"writing_active_arena_peak_bytes",
                                     "writing_frozen_arena_peak_bytes",
                                     "writing_prepare_admission_peak_bytes",
                                     "writing_metadata_reserved_peak_bytes",
                                     "writing_flush_admission_peak_bytes",
                                     "writing_merge_admission_peak_bytes"};
      static_assert(std::size(metrics) == zvec::fts::FtsWriteBudget::kParts);
      for (size_t i = 0; i < std::size(metrics); ++i) {
        std::cout << "METRIC\t" << metrics[i] << '\t' << usage.peak[i] << '\n';
      }
      std::cout << "METRIC\twriting_total_reserved_peak_bytes\t"
                << usage.peak_total
                << "\nMETRIC\twriting_prepare_vectors_peak_bytes\t"
                << usage.peak_prepare_vectors
                << "\nMETRIC\twriting_active_arena_used_peak_bytes\t"
                << usage.peak_active_used
                << "\nMETRIC\twriting_frozen_arena_used_peak_bytes\t"
                << usage.peak_frozen_used << '\n';
      writer.reset();
      retirement->retry();
    } else {
      std::filesystem::remove_all(mutable_path, error);
    }
    if (error) {
      return Status::InternalError("Cannot retire mutable benchmark input: ",
                                   error.message());
    }
  }
  const uint64_t wal_bytes = wal ? wal->size_bytes() : 0;
  if (wal && wal->remove() != 0) {
    return Status::InternalError("Benchmark WAL cleanup failed");
  }
  const auto publish_ms = index_milliseconds(publish_started);
  uint64_t final_bytes = 0;
  if (prepared) {
    final_bytes = std::filesystem::file_size(prepared->working_dir(), error);
    if (error) {
      return Status::InternalError(error.message());
    }
  } else {
    auto bytes = index_bytes(mutable_path);
    if (!bytes) {
      return bytes.error();
    }
    final_bytes = *bytes;
  }
  uint64_t seen = 0;
  size_t bucket = 0;
  for (int percentile : {50, 95, 99}) {
    while (bucket < latency.size() && seen * 100 < rows * percentile) {
      seen += latency[bucket++];
    }
    std::cout << "METRIC\twrite_p" << percentile << "_us\t" << bucket - 1
              << '\n';
  }
  std::cout << std::setprecision(12) << "METRIC\trows\t" << rows << '\n'
            << "METRIC\twal_file_bytes\t" << wal_bytes << '\n'
            << "METRIC\tingest_before_flush_ms\t" << ingest_only << '\n'
            << "METRIC\twrite_max_ms\t" << longest_ms << '\n'
            << "METRIC\tprobe_count\t" << probes << '\n'
            << "METRIC\tprobe_ms\t" << probe_ms << '\n'
            << "METRIC\ttotal_tokens\t" << tokens << '\n'
            << "METRIC\tmutable_sst_bytes\t" << *mutable_sst << '\n'
            << "METRIC\tfinal_index_bytes\t" << final_bytes << '\n'
            << "METRIC\tingest_flush_ms\t" << ingest_ms << '\n'
            << "METRIC\tseal_sync_ms\t" << seal_ms << '\n'
            << "METRIC\tpublication_cleanup_ms\t" << publish_ms << '\n'
            << "METRIC\tbuild_total_ms\t" << index_milliseconds(started)
            << '\n';
  return Status::OK();
}

static Status index_search_or_stats(bool stats_only) {
  Version descriptor;
  auto status = Version::Load(FLAGS_index + "/benchmark.manifest", &descriptor);
  CHECK_RETURN_STATUS(status);
  const auto segments = descriptor.persisted_segment_metas();
  if (segments.size() != 1 || segments[0]->persisted_blocks().size() != 1) {
    return Status::InvalidArgument("Invalid benchmark descriptor");
  }
  const auto block = segments[0]->persisted_blocks()[0];
  const auto fields = descriptor.schema().fts_fields();
  if (fields.size() != 1 || FLAGS_index_passes < 1 || FLAGS_threads < 1 ||
      FLAGS_topk < 1) {
    return Status::InvalidArgument("Invalid benchmark fields or query limits");
  }
  const auto field_name = fields[0]->name();
  const auto opened_at = std::chrono::steady_clock::now();
  FtsIndexer::Ptr indexer;
  if (block.fts_base_) {
    auto opened = FtsIndexer::OpenCustom(
        {FLAGS_index, 0, block, FLAGS_index_mmap}, fields,
        FtsRetirementQueue::ForDirectory(FLAGS_index));
    if (!opened) {
      return opened.error();
    }
    indexer = std::move(*opened);
  } else {
    indexer = FtsIndexer::CreateAndOpen(
        FileHelper::MakeFtsIndexPath(FLAGS_index, 0), fields, false, true);
    if (!indexer) {
      return Status::InternalError("Cannot reopen legacy benchmark index");
    }
  }
  index_report_rocksdb(indexer, field_name);
  std::cout << "METRIC\topen_ms\t" << index_milliseconds(opened_at) << '\n'
            << "METRIC\ttotal_docs\t" << indexer->get(field_name)->total_docs()
            << '\n'
            << "METRIC\ttotal_tokens\t"
            << indexer->get(field_name)->total_tokens() << '\n';
  if (stats_only) {
    if (block.fts_base_) {
      auto container =
          FtsContainerReader::Open(indexer->working_dir(), FLAGS_index_mmap);
      if (!container) {
        return container.error();
      }
      for (const auto &section : (*container)->metadata().sections) {
        std::cout << "SECTION\t" << section.name << '\t' << section.length
                  << '\n';
      }
    } else {
      auto *ctx = indexer->get(field_name)->ctx();
      for (auto *cf : ctx->cf_handles_) {
        uint64_t bytes = 0;
        if (!ctx->db_->GetIntProperty(cf, "rocksdb.total-sst-files-size",
                                      &bytes)) {
          return Status::InternalError("Cannot get CF SST size");
        }
        std::cout << "CF_SST\t" << cf->GetName() << '\t' << bytes << '\n';
      }
    }
    return Status::OK();
  }
  return index_query_passes(*fields.front(),
                            [&] { return indexer->get(field_name); });
}

static Status index_query_passes(const FieldSchema &field,
                                 const BenchmarkColumn &open_column) {
  if (FLAGS_query.empty() || FLAGS_result_file.empty()) {
    return Status::InvalidArgument(
        "Index search requires query and result_file");
  }
  auto pipeline = detail::AcquireFtsPipeline(
      *std::dynamic_pointer_cast<zvec::FtsIndexParams>(field.index_params()));
  if (!pipeline) {
    return pipeline.error();
  }
  std::vector<QueryEntry> queries;
  std::ifstream input(FLAGS_query);
  if (!input) {
    return Status::InvalidArgument("Cannot open queries");
  }
  const auto qrels =
      FLAGS_qrels.empty()
          ? std::unordered_map<std::string, std::unordered_set<std::string>>{}
          : load_qrels(FLAGS_qrels);
  if (!FLAGS_qrels.empty() && qrels.empty()) {
    return Status::InvalidArgument("No usable qrels");
  }
  std::string line;
  while (std::getline(input, line)) {
    std::unordered_map<std::string, std::string> query;
    if (!parse_jsonl_line(line, &query) || !index_valid_id(query["_id"]) ||
        !query.count("text")) {
      return Status::InvalidArgument("Invalid query record");
    }
    if (!qrels.empty() && !qrels.count(query["_id"])) {
      continue;
    }
    queries.push_back({query["_id"], query["text"]});
    if (FLAGS_max_queries > 0 &&
        queries.size() >= static_cast<size_t>(FLAGS_max_queries)) {
      break;
    }
  }
  if (input.bad() || queries.empty()) {
    return Status::InvalidArgument("Query I/O failure or empty selection");
  }
  fts::FtsQueryParams params;
  params.topk = FLAGS_topk;
  // Index mode has a single dense row domain. Build the same masks for both
  // backends before timing, without rewriting postings or BM25 statistics.
  if (FLAGS_index_delete_every || FLAGS_index_filter_every) {
    if (FLAGS_index_delete_every && FLAGS_index_filter_every) {
      return Status::InvalidArgument("Select one index filter at a time");
    }
    auto column = open_column();
    if (!column) {
      return column.error();
    }
    const uint64_t rows = (*column)->total_docs();
    if (FLAGS_index_delete_every) {
      auto deletes = std::make_shared<DeleteStore>("fts_bench");
      for (uint64_t i = 0; i < rows; i += FLAGS_index_delete_every) {
        deletes->mark_deleted(i);
      }
      params.filter = deletes->make_filter();
    } else {
      auto allowed = std::make_shared<InvertedSearchResult>();
      auto *bitmap = roaring_bitmap_create();
      if (!bitmap) {
        return {StatusCode::RESOURCE_EXHAUSTED,
                "Cannot allocate filter bitmap"};
      }
      allowed->set_and_own_bitmap(bitmap);
      for (uint64_t i = 0; i < rows; i += FLAGS_index_filter_every) {
        roaring_bitmap_add(bitmap, static_cast<uint32_t>(i));
      }
      params.filter = allowed->make_filter();
    }
    params.bitmap_filter = !FLAGS_index_filter_pushdown;
  }
  for (int pass = 0; pass < FLAGS_index_passes; ++pass) {
    std::vector<std::vector<FtsResult>> results(queries.size());
    std::vector<uint64_t> latency(queries.size());
    std::atomic<size_t> next{0};
    std::mutex error_mutex;
    Status failure;
    const auto pass_start = std::chrono::steady_clock::now();
    auto worker = [&]() {
      while (true) {
        const auto i = next.fetch_add(1);
        if (i >= queries.size()) {
          break;
        }
        const auto start = std::chrono::steady_clock::now();
        auto tokens = (*pipeline)->process(queries[i].match_text);
        auto ast = build_query_ast_from_tokens(tokens, FLAGS_default_operator,
                                               FLAGS_index_phrase);
        if (ast) {
          auto column = open_column();
          if (!column) {
            std::lock_guard lock(error_mutex);
            failure = column.error();
            break;
          }
          auto found = (*column)->search(*ast, params);
          if (!found) {
            std::lock_guard lock(error_mutex);
            failure = Status{found.error().code(),
                             "Query " + queries[i].query_id + ": " +
                                 found.error().message()};
            break;
          }
          results[i] = std::move(*found);
        }
        latency[i] = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < FLAGS_threads; ++i) {
      threads.emplace_back(worker);
    }
    worker();
    for (auto &thread : threads) {
      thread.join();
    }
    const double elapsed_ms = index_milliseconds(pass_start);
    CHECK_RETURN_STATUS(failure);
    std::ofstream output(FLAGS_result_file + ".pass" + std::to_string(pass));
    if (!output) {
      return Status::InternalError("Cannot create exact result file");
    }
    for (size_t i = 0; i < queries.size(); ++i) {
      output << queries[i].query_id << '\t';
      for (const auto &result : results[i]) {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(result.score));
        std::memcpy(&bits, &result.score, sizeof(bits));
        output << result.doc_id << ':' << bits << ',';
      }
      output << '\n';
    }
    output.close();
    if (output.fail()) {
      return Status::InternalError("Exact result write failed");
    }
    std::sort(latency.begin(), latency.end());
    auto percentile = [&](double p) {
      return latency[std::min(latency.size() - 1,
                              static_cast<size_t>(p * latency.size()))];
    };
    std::cout << std::setprecision(12) << "PASS\t" << pass << "\tqueries\t"
              << queries.size() << "\tthreads\t" << FLAGS_threads
              << "\telapsed_ms\t" << elapsed_ms << "\tqps\t"
              << queries.size() * 1000.0 / elapsed_ms << "\tp50_us\t"
              << percentile(0.50) << "\tp95_us\t" << percentile(0.95)
              << "\tp99_us\t" << percentile(0.99) << std::endl;
  }
  return Status::OK();
}

static int do_index_bench(const std::string &command) {
  if (FLAGS_index_cache_mb < 1 || FLAGS_index_cache_mb > 4096 ||
      !validate_default_operator(FLAGS_default_operator)) {
    std::cerr << "Invalid cache budget or query operator\n";
    return 1;
  }
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  // Initialize the shared workers before installing the benchmark cache limit.
  GlobalResource::Instance().initialize();
  if (ailego::MemoryLimitPool::get_instance().init(
          static_cast<size_t>(FLAGS_index_cache_mb) * 1024 * 1024) != 0) {
    return 1;
  }
  auto status =
      (command == "build" || command == "search-writing")
          ? index_build(command == "search-writing")
      : command == "search" ? index_search_or_stats(false)
      : command == "stats"
          ? index_search_or_stats(true)
          : Status::InvalidArgument("Unsupported index benchmark command");
  if (!status.ok()) {
    std::cerr << "Index benchmark failed: " << status.message() << std::endl;
    return 1;
  }
  index_report_resources();
  return 0;
}

namespace {
using BenchClock = std::chrono::steady_clock;
constexpr char kReplayKey[] = "zvecbenchwalprobe";
constexpr char kReplacedText[] = "zvecbenchwalold";
constexpr char kReplayText[] = "zvecbenchwalrecovered";

// Keep instrumentation memory fixed. Quantiles are microsecond upper bounds;
// for a quantile above 100 ms the upper bound is the longest observed call.
class WritingLatency {
 public:
  void add(BenchClock::time_point start) {
    const auto us =
        static_cast<uint64_t>(std::ceil(index_milliseconds(start) * 1000));
    ++buckets_[std::min<uint64_t>(us, buckets_.size() - 1)];
    maximum_ = std::max(maximum_, us);
    total_ += us;
    ++count_;
  }
  void report(const char *label) const {
    std::cout << "METRIC\t" << label << "_count\t" << count_ << '\n'
              << "METRIC\t" << label << "_sum_ms\t" << total_ / 1000.0 << '\n'
              << "METRIC\t" << label << "_max_us\t" << maximum_ << '\n';
    if (!count_) {
      return;
    }
    for (const unsigned percentile : {50, 95, 99}) {
      uint64_t seen = 0;
      for (size_t i = 0; i < buckets_.size(); ++i) {
        seen += buckets_[i];
        if (seen >= (count_ * percentile + 99) / 100) {
          std::cout << "METRIC\t" << label << "_p" << percentile
                    << "_us_upper\t"
                    << (i + 1 == buckets_.size() ? maximum_ : i) << '\n';
          break;
        }
      }
    }
  }

 private:
  std::vector<uint64_t> buckets_ = std::vector<uint64_t>(100002);
  uint64_t count_{0}, maximum_{0}, total_{0};
};

Status SingleWrite(const Result<WriteResults> &result) {
  if (!result) {
    return result.error();
  }
  return result->size() == 1
             ? result->front()
             : Status::InternalError("Expected one document status");
}

Result<DocPtrList> WritingSearch(Collection &db, const std::string &term) {
  SearchQuery query;
  query.topk_ = FLAGS_topk;
  query.target_.field_name_ = FLAGS_field;
  FtsClause clause;
  clause.match_string_ = term;
  query.target_.clause_ = std::move(clause);
  return db.query(query);
}

Status ReplayProbe(Collection &db, bool create) {
  if (create) {
    std::vector<Doc> doc(1);
    doc.front().set_pk(kReplayKey);
    doc.front().set(FLAGS_field, std::string(kReplacedText));
    auto status = SingleWrite(db.insert(doc));
    CHECK_RETURN_STATUS(status);
    status = SingleWrite(db.upsert(doc));
    CHECK_RETURN_STATUS(status);
    status = SingleWrite(db.delete_({kReplayKey}));
    CHECK_RETURN_STATUS(status);
    doc.front().set(FLAGS_field, std::string(kReplayText));
    status = SingleWrite(db.upsert(doc));
    CHECK_RETURN_STATUS(status);
  }
  auto docs = db.fetch({kReplayKey});
  auto old_hits = WritingSearch(db, kReplacedText);
  auto hits = WritingSearch(db, kReplayText);
  if (!docs || !old_hits || !hits) {
    return !docs ? docs.error() : (!old_hits ? old_hits.error() : hits.error());
  }
  if (!docs->count(kReplayKey) || !docs->at(kReplayKey) ||
      docs->at(kReplayKey)->get<std::string>(FLAGS_field) != kReplayText ||
      !old_hits->empty() || hits->size() != 1 ||
      hits->front()->pk_ref() != kReplayKey) {
    return Status::InternalError("Writing benchmark replay probe mismatch");
  }
  return Status::OK();
}

Status CollectionWritingBench(const std::string &cmd) {
  if ((FLAGS_index_writer != "runs" && FLAGS_index_writer != "rocksdb") ||
      FLAGS_writing_checkpoint_every < 0 || FLAGS_writing_update_every < 0 ||
      FLAGS_writing_delete_every < 0 || FLAGS_index_probe_every < 0 ||
      FLAGS_topk <= 0 || FLAGS_writing_crash_after_replayed < 0 ||
      (FLAGS_writing_crash_after_replayed && cmd != "recover-crash")) {
    return Status::InvalidArgument(
        "Invalid collection writing benchmark options");
  }
  const CollectionOptions options(false, FLAGS_index_mmap);
  if (cmd == "migrate") {
    auto db = Collection::Open(FLAGS_index, options);
    if (!db) {
      return db.error();
    }
    const auto start = BenchClock::now();
    auto status = internal::MigrateFtsWritingCollection(**db);
    CHECK_RETURN_STATUS(status);
    std::cout << "METRIC\tmigration_ms\t" << index_milliseconds(start) << '\n';
    return (*db)->close();
  }
  std::cout << "METRIC\twriter\t" << FLAGS_index_writer << "\nMETRIC\tmmap\t"
            << FLAGS_index_mmap << "\nMETRIC\tupdate_every\t"
            << FLAGS_writing_update_every << "\nMETRIC\tdelete_every\t"
            << FLAGS_writing_delete_every << "\nMETRIC\tquery_every\t"
            << FLAGS_index_probe_every << "\nMETRIC\tcheckpoint_every\t"
            << FLAGS_writing_checkpoint_every << '\n';
  if (cmd == "recover" || cmd == "recover-crash") {
    auto start = BenchClock::now();
    const auto target =
        static_cast<uint64_t>(FLAGS_writing_crash_after_replayed);
    auto db = target ? internal::OpenWithWalReplayObserver(
                           FLAGS_index, options,
                           [target](uint64_t applied) {
                             if (applied == target) {
                               std::cout << "METRIC\tcrash_after_replayed\t"
                                         << applied << std::endl;
                               std::_Exit(0);
                             }
                           })
                     : Collection::Open(FLAGS_index, options);
    if (!db) {
      return db.error();
    }
    if (target) {
      return Status::InvalidArgument(
          "Replay did not reach the requested crash point");
    }
    std::cout << "METRIC\treopen_ms\t" << index_milliseconds(start) << '\n';
    auto status = ReplayProbe(**db, false);
    CHECK_RETURN_STATUS(status);
    std::cout << "METRIC\treplay_probe_ok\t1" << std::endl;
    if (cmd == "recover-crash") {
      std::_Exit(0);  // Leave the same replay source for another process.
    }
    return (*db)->close();
  }
  if (cmd != "build" && cmd != "crash" && cmd != "create") {
    return Status::InvalidArgument(
        "Writing mode commands: create, build, crash, recover, recover-crash, "
        "migrate");
  }
  std::ifstream input(FLAGS_corpus);
  if (cmd != "create" && !input) {
    return Status::InvalidArgument("Cannot open writing benchmark corpus");
  }
  CollectionSchema schema("fts_writing_bench");
  auto status = schema.add_field(make_fts_field_schema(
      FLAGS_field, build_fts_index_params(FLAGS_extra_params)));
  CHECK_RETURN_STATUS(status);
  auto db =
      FLAGS_index_writer == "runs"
          ? Collection::CreateAndOpen(FLAGS_index, schema, options)
          : internal::CreateLegacyFtsCollection(FLAGS_index, schema, options);
  if (!db) {
    return db.error();
  }
  if (cmd == "create") {
    return (*db)->close();
  }
  WritingLatency writes, queries, checkpoints;
  uint64_t rows = 0;
  std::string line;
  const auto started = BenchClock::now();
  auto every = [&](int interval) { return interval && rows % interval == 0; };
  auto write = [&](auto &&call) {
    const auto start = BenchClock::now();
    auto result = SingleWrite(call());
    writes.add(start);
    return result;
  };
  while (std::getline(input, line)) {
    std::unordered_map<std::string, std::string> fields;
    if (!parse_jsonl_line(line, &fields) || !index_valid_id(fields["_id"]) ||
        fields["_id"] == kReplayKey || !fields.count("text")) {
      return Status::InvalidArgument("Invalid or reserved corpus ID at row ",
                                     rows);
    }
    auto content = fields["title"].empty()
                       ? std::move(fields["text"])
                       : fields["title"] + " " + fields["text"];
    std::vector<Doc> docs(1);
    docs.front().set_pk(fields["_id"]);
    docs.front().set(FLAGS_field, content);
    status = write([&]() { return (*db)->insert(docs); });
    CHECK_RETURN_STATUS(status);
    ++rows;
    if (every(FLAGS_writing_update_every)) {
      docs.front().set(FLAGS_field, content + " revision");
      status = write([&]() { return (*db)->update(docs); });
      CHECK_RETURN_STATUS(status);
    }
    if (every(FLAGS_writing_delete_every)) {
      status = write([&]() { return (*db)->delete_({fields["_id"]}); });
      CHECK_RETURN_STATUS(status);
    }
    if (every(FLAGS_index_probe_every)) {
      const auto start = BenchClock::now();
      auto hits = WritingSearch(**db, FLAGS_writing_probe_term);
      if (!hits) {
        return hits.error();
      }
      queries.add(start);
    }
    if (every(FLAGS_writing_checkpoint_every)) {
      const auto start = BenchClock::now();
      status = (*db)->flush();
      CHECK_RETURN_STATUS(status);
      checkpoints.add(start);
    }
  }
  if (!rows || input.bad()) {
    return Status::InternalError("Empty corpus or read error");
  }
  const auto ingest_ms = index_milliseconds(started);
  std::cout << "METRIC\trows\t" << rows << "\nMETRIC\tingest_ms\t" << ingest_ms
            << "\nMETRIC\tingest_rows_per_second\t" << rows * 1000.0 / ingest_ms
            << '\n';
  writes.report("write");
  queries.report("mixed_query");
  checkpoints.report("periodic_checkpoint");
  if (cmd == "crash") {
    status = ReplayProbe(**db, true);
    CHECK_RETURN_STATUS(status);
    index_report_resources();
    std::cout << "METRIC\tcrash_after_ack\t1" << std::endl;
    std::_Exit(0);
  }
  auto start = BenchClock::now();
  status = (*db)->flush();
  CHECK_RETURN_STATUS(status);
  std::cout << "METRIC\tfinal_checkpoint_ms\t" << index_milliseconds(start)
            << "\nMETRIC\tthrough_checkpoint_ms\t"
            << index_milliseconds(started) << '\n';
  start = BenchClock::now();
  status = (*db)->optimize();
  CHECK_RETURN_STATUS(status);
  status = (*db)->close();
  CHECK_RETURN_STATUS(status);
  std::cout << "METRIC\toptimize_close_ms\t" << index_milliseconds(start)
            << "\nMETRIC\tthrough_optimize_ms\t" << index_milliseconds(started)
            << '\n';
  auto bytes = index_bytes(FLAGS_index);
  if (!bytes) {
    return bytes.error();
  }
  std::cout << "METRIC\tdatabase_bytes\t" << *bytes << '\n';
  return Status::OK();
}
}  // namespace

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, false);


  if (FLAGS_index.empty()) {
    std::cerr << "Error: -index is required." << std::endl;
    std::cerr << "Usage:" << std::endl;
    std::cerr << "  Build : bin/fts_bench -cmd build -index <path> -corpus "
                 "<corpus.jsonl>"
              << std::endl;
    std::cerr << "  Search : bin/fts_bench -cmd search "
                 "-index <path> -query <queries.jsonl> -qrels <qrels_dir>"
              << std::endl;
    std::cerr << "  Stats : bin/fts_bench -cmd stats -index <path>"
              << std::endl;
    return 1;
  }

  // Determine command: explicit -cmd flag takes priority, otherwise auto-detect
  std::string cmd = FLAGS_cmd;
  if (cmd.empty()) {
    if (!FLAGS_corpus.empty()) {
      cmd = "build";
    } else if (!FLAGS_query.empty()) {
      cmd = "search";
    } else {
      std::cerr << "Error: specify -cmd (build/search/stats) or -corpus/-query."
                << std::endl;
      return 1;
    }
  }


  if (FLAGS_mode == "index") {
    return do_index_bench(cmd);
  }
  if (FLAGS_mode == "writing") {
    GlobalResource::Instance().initialize();
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
    if (FLAGS_index_cache_mb <= 0 || FLAGS_index_cache_mb > 4096 ||
        ailego::MemoryLimitPool::get_instance().init(
            size_t(FLAGS_index_cache_mb) << 20) != 0) {
      return 1;
    }
    auto status = CollectionWritingBench(cmd);
    if (!status.ok()) {
      std::cerr << status.message() << std::endl;
      return 1;
    }
    index_report_resources();
    return 0;
  }

  // Validate -mode flag
  const bool db_mode = (FLAGS_mode == "db");
  if (FLAGS_mode != "raw" && FLAGS_mode != "db") {
    std::cerr << "Error: unknown -mode '" << FLAGS_mode
              << "'. Use 'raw' or 'db'." << std::endl;
    return 1;
  }


  if (cmd == "build") {
    if (FLAGS_corpus.empty()) {
      std::cerr << "Error: -corpus is required in build mode." << std::endl;
      return 1;
    }
    return db_mode ? do_build_db() : do_build();
  } else if (cmd == "search") {
    if (FLAGS_query.empty()) {
      std::cerr << "Error: -query is required in search mode." << std::endl;
      return 1;
    }
    if (FLAGS_qrels.empty()) {
      std::cerr << "Error: -qrels is required in search mode." << std::endl;
      return 1;
    }
    return db_mode ? do_search_db() : do_search();
  } else if (cmd == "stats") {
    if (db_mode) {
      std::cerr << "Error: stats command is not supported in db mode."
                << std::endl;
      return 1;
    }
    return do_stats();
  } else {
    std::cerr << "Error: unknown command '" << cmd
              << "'. Use build, search, or stats." << std::endl;
    return 1;
  }
}
