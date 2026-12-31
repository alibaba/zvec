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

#include "workloads.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/query_params.h>
#if !defined(_WIN32)
#include <unistd.h>
#else
#include <process.h>
#endif

namespace zvec::benchmarks::sqlengine {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kSingleDim = 16;
constexpr uint32_t kRankedDim = 128;
constexpr uint32_t kParquetDim = 16;

struct PresetDims {
  int64_t single_docs{20000};
  int ranked_segs{8};
  int64_t ranked_docs_per_seg{2000};
  int scalar_segs{8};
  int64_t scalar_docs_per_seg{2500};
  int64_t parquet_docs{4000};
  int64_t del_docs{10000};
};

PresetDims GetPresetDims(Preset preset) {
  PresetDims d;
  if (preset == Preset::kLarge) {
    d.single_docs = 1000000;
    d.ranked_segs = 8;
    d.ranked_docs_per_seg = 10000;
    d.scalar_segs = 16;
    d.scalar_docs_per_seg = 500000;
    d.parquet_docs = 1000000;
    d.del_docs = 500000;
  }
  return d;
}

std::vector<std::string> SplitCsv(const std::string &csv) {
  std::vector<std::string> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto first = item.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) continue;
    const auto last = item.find_last_not_of(" \t\r\n");
    out.push_back(item.substr(first, last - first + 1));
  }
  return out;
}

bool GlobMatch(const std::string &pattern, const std::string &text) {
  size_t p = 0;
  size_t t = 0;
  size_t star = std::string::npos;
  size_t match = 0;
  while (t < text.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
      ++p;
      ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      match = t;
    } else if (star != std::string::npos) {
      p = star + 1;
      t = ++match;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

bool MatchesCaseFilter(const std::string &name,
                       const std::vector<std::string> &patterns) {
  if (patterns.empty()) {
    return true;
  }
  for (const auto &pat : patterns) {
    if (pat.find('*') != std::string::npos ||
        pat.find('?') != std::string::npos) {
      if (GlobMatch(pat, name)) return true;
    } else if (name.find(pat) != std::string::npos) {
      return true;
    }
  }
  return false;
}

uint64_t CurrentPid() {
#if !defined(_WIN32)
  return static_cast<uint64_t>(getpid());
#else
  return static_cast<uint64_t>(_getpid());
#endif
}

struct CaseSpec {
  CaseDescriptor desc;
  // Query builders / parameters.
  std::string filter;
  std::string fts_expr;
  bool use_vec{false};
  bool use_fts{false};
  bool include_vector{false};
  int topk{10};
  int hnsw_ef{64};
  uint32_t vec_dim{kSingleDim};
  std::vector<std::string> output_fields;
  std::string group_by_field;
  uint32_t group_count{5};
  uint32_t topk_per_group{3};
  bool delete_mutates{false};
};

std::string ComplexForwardFilter() {
  return "(fwd_pct >= 20 and fwd_pct <= 80) and (category != 'cat_13') and "
         "(fwd_pct != 37) and (fwd_pct != 73)";
}

const std::vector<CaseSpec> &AllCaseSpecs() {
  static const std::vector<CaseSpec> kSpecs = []() {
    std::vector<CaseSpec> s;
    auto add_vec = [&](const std::string &name, const std::string &suite,
                       const std::string &ds, const std::string &filter,
                       int topk, uint32_t dim, bool inc_vec,
                       std::vector<std::string> cols, int d_it, int l_it,
                       bool conc = false) {
      CaseSpec c;
      c.desc = {name, suite, ds, OpKind::kQuery, d_it, l_it, conc};
      c.use_vec = true;
      c.filter = filter;
      c.topk = topk;
      c.vec_dim = dim;
      c.include_vector = inc_vec;
      c.output_fields = std::move(cols);
      s.push_back(std::move(c));
    };
    auto add_fts = [&](const std::string &name, const std::string &suite,
                       const std::string &ds, const std::string &fts_expr,
                       const std::string &filter, int topk,
                       std::vector<std::string> cols, int d_it, int l_it) {
      CaseSpec c;
      c.desc = {name, suite, ds, OpKind::kQuery, d_it, l_it, false};
      c.use_fts = true;
      c.fts_expr = fts_expr;
      c.filter = filter;
      c.topk = topk;
      c.output_fields = std::move(cols);
      s.push_back(std::move(c));
    };
    auto add_groupby = [&](const std::string &name, const std::string &suite,
                           const std::string &ds, const std::string &filter,
                           uint32_t dim, const std::string &gfield,
                           uint32_t gcount, uint32_t gtopk,
                           std::vector<std::string> cols, int d_it, int l_it) {
      CaseSpec c;
      c.desc = {name, suite, ds, OpKind::kGroupBy, d_it, l_it, false};
      c.use_vec = true;
      c.filter = filter;
      c.vec_dim = dim;
      c.group_by_field = gfield;
      c.group_count = gcount;
      c.topk_per_group = gtopk;
      c.output_fields = std::move(cols);
      s.push_back(std::move(c));
    };
    auto add_scalar = [&](const std::string &name, const std::string &suite,
                          const std::string &ds, const std::string &filter,
                          int topk, std::vector<std::string> cols, int d_it,
                          int l_it, bool conc = false) {
      CaseSpec c;
      c.desc = {name, suite, ds, OpKind::kQuery, d_it, l_it, conc};
      c.filter = filter;
      c.topk = topk;
      c.output_fields = std::move(cols);
      s.push_back(std::move(c));
    };
    auto add_del = [&](const std::string &name, const std::string &suite,
                       const std::string &ds, const std::string &filter,
                       bool mutates, int d_it, int l_it) {
      CaseSpec c;
      c.desc = {name, suite, ds, OpKind::kDeleteByFilter, d_it, l_it, false};
      c.filter = filter;
      c.delete_mutates = mutates;
      s.push_back(std::move(c));
    };

    const std::vector<std::string> ss_cols = {"inv_bucket", "fwd_val"};
    const std::vector<std::string> rk_cols = {"id", "fwd_pct", "category"};
    const std::vector<std::string> sc_cols = {"id", "fwd_val"};
    const std::vector<std::string> pq_cols = {"inv_bucket", "fwd_val",
                                              "category"};
    const std::vector<std::string> dl_cols = {"keep"};

    // ---- Suite 1: single (single-segment sealed IPC) ----
    add_vec("ss_vec_no_filter", "single", "single_ipc", "", 10, kSingleDim,
            false, ss_cols, 30, 15);
    add_vec("ss_vec_include_vec_top100", "single", "single_ipc", "", 100,
            kSingleDim, true, ss_cols, 20, 11);
    add_vec("ss_vec_fwd_filter", "single", "single_ipc",
            "fwd_val >= 25 and fwd_val <= 75", 10, kSingleDim, false, ss_cols,
            20, 11);
    add_fts("ss_fts_no_filter", "single", "single_ipc", "rareterm", "", 10,
            ss_cols, 25, 11);
    add_groupby("ss_groupby_vec", "single", "single_ipc", "", kSingleDim,
                "group_key", 5, 3, ss_cols, 20, 11);
    add_scalar("ss_fwd_scan_low_sel_top20", "single", "single_ipc",
               "fwd_val < 5", 20, ss_cols, 30, 15);
    add_scalar("ss_fwd_scan_range_top1000", "single", "single_ipc",
               "fwd_val >= 25 and fwd_val <= 75", 1000, ss_cols, 20, 11);
    add_scalar("ss_invert_plus_fwd_top20", "single", "single_ipc",
               "inv_bucket < 10 and fwd_val < 50", 20, ss_cols, 30, 15);

    // Hybrid inverted + 90% forward selectivity sweep.
    add_vec("hnsw_inv10_bf_fwd90", "single", "single_ipc",
            "inv_bucket < 10 and fwd_val < 90", 10, kSingleDim, false, ss_cols,
            15, 11);
    add_vec("hnsw_inv12_sparse_fwd90", "single", "single_ipc",
            "inv_bucket < 12 and fwd_val < 90", 10, kSingleDim, false, ss_cols,
            15, 11);
    add_vec("hnsw_inv13_dense_fwd90", "single", "single_ipc",
            "inv_bucket < 13 and fwd_val < 90", 10, kSingleDim, false, ss_cols,
            15, 11);
    add_vec("hnsw_inv30_dense_fwd90", "single", "single_ipc",
            "inv_bucket < 30 and fwd_val < 90", 10, kSingleDim, false, ss_cols,
            15, 11, /*conc=*/true);
    add_fts("fts_rare_inv30_fwd90", "single", "single_ipc", "rareterm",
            "inv_bucket < 30 and fwd_val < 90", 10, ss_cols, 15, 11);

    // BF + uncompilable forward expressions (CONTAIN_ANY & complex LIKE).
    add_vec("hnsw_bf1_contain_any", "single", "single_ipc",
            "inv_bucket < 1 and tags contain_any (1, 2)", 10, kSingleDim, false,
            ss_cols, 15, 9);
    add_vec("hnsw_bf5_contain_any", "single", "single_ipc",
            "inv_bucket < 5 and tags contain_any (1, 2)", 10, kSingleDim, false,
            ss_cols, 11, 5);
    add_vec("hnsw_bf10_contain_any", "single", "single_ipc",
            "inv_bucket < 10 and tags contain_any (1, 2)", 10, kSingleDim,
            false, ss_cols, 9, 3);
    add_vec("hnsw_bf1_complex_like", "single", "single_ipc",
            "inv_bucket < 1 and text like 'item_1_5%'", 10, kSingleDim, false,
            ss_cols, 15, 9);
    add_vec("hnsw_bf5_complex_like", "single", "single_ipc",
            "inv_bucket < 5 and text like 'item_1_5%'", 10, kSingleDim, false,
            ss_cols, 11, 5);
    add_vec("hnsw_bf10_complex_like", "single", "single_ipc",
            "inv_bucket < 10 and text like 'item_1_5%'", 10, kSingleDim, false,
            ss_cols, 9, 3);
    add_fts("fts_bf5_contain_any", "single", "single_ipc", "rareterm",
            "inv_bucket < 5 and tags contain_any (1, 2)", 10, ss_cols, 11, 5);

    // Pure forward scan low/zero selectivity across topk=10/256/257.
    add_scalar("fwd_0pct_top10", "single", "single_ipc", "fwd_val < 0", 10,
               ss_cols, 20, 15);
    add_scalar("fwd_0pct_top256", "single", "single_ipc", "fwd_val < 0", 256,
               ss_cols, 20, 15);
    add_scalar("fwd_0pct_top257", "single", "single_ipc", "fwd_val < 0", 257,
               ss_cols, 20, 15);
    add_scalar("fwd_001pct_top10", "single", "single_ipc", "fwd_rare = 0", 10,
               ss_cols, 20, 15);
    add_scalar("fwd_001pct_top256", "single", "single_ipc", "fwd_rare = 0", 256,
               ss_cols, 20, 15);
    add_scalar("fwd_001pct_top257", "single", "single_ipc", "fwd_rare = 0", 257,
               ss_cols, 20, 15);

    // ---- Suite 2: ranked (8-segment HNSW/FTS selectivity sweeps & GroupBy)
    // ----
    add_vec("ms_vec_no_filter", "ranked", "multi_ranked_ipc", "", 10,
            kRankedDim, false, rk_cols, 25, 11);
    add_vec("ms_vec_include_vec_top50", "ranked", "multi_ranked_ipc", "", 50,
            kRankedDim, true, rk_cols, 20, 11);
    add_vec("ms_vec_complex_fwd_filter", "ranked", "multi_ranked_ipc",
            ComplexForwardFilter(), 10, kRankedDim, false, rk_cols, 20, 11);
    add_fts("ms_fts_query_no_filter", "ranked", "multi_ranked_ipc",
            "alpha AND common", "", 10, rk_cols, 25, 11);
    add_fts("ms_fts_query_complex_filter", "ranked", "multi_ranked_ipc",
            "alpha AND common", ComplexForwardFilter(), 10, rk_cols, 20, 11);
    add_groupby("ms_groupby_vec_complex_filter", "ranked", "multi_ranked_ipc",
                ComplexForwardFilter(), kRankedDim, "group_key", 5, 3, rk_cols,
                15, 7);

    // HNSW selectivity sweep across 0% / 2% / 7% / 30% / 95% / hetero / fwd.
    add_vec("hnsw_inv_0pct", "ranked", "multi_ranked_ipc", "inv_pct < 0", 10,
            kRankedDim, false, rk_cols, 25, 11);
    add_vec("hnsw_inv_2pct_bf", "ranked", "multi_ranked_ipc", "inv_pct < 2", 10,
            kRankedDim, false, rk_cols, 20, 11);
    add_vec("hnsw_inv_2pct_bf_plus_fwd", "ranked", "multi_ranked_ipc",
            "inv_pct < 2 and fwd_pct < 50", 10, kRankedDim, false, rk_cols, 20,
            11);
    add_vec("hnsw_inv_7pct_bf", "ranked", "multi_ranked_ipc", "inv_pct < 7", 10,
            kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_inv_30pct_ann", "ranked", "multi_ranked_ipc", "inv_pct < 30",
            10, kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_inv_30pct_plus_fwd", "ranked", "multi_ranked_ipc",
            "inv_pct < 30 and fwd_pct < 50", 10, kRankedDim, false, rk_cols, 15,
            9);
    add_vec("hnsw_inv_95pct_single_stage", "ranked", "multi_ranked_ipc",
            "inv_pct >= 5", 10, kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_hetero_3mode", "ranked", "multi_ranked_ipc",
            "hetero_pct >= 5", 10, kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_fwd_2pct", "ranked", "multi_ranked_ipc", "fwd_pct < 2", 10,
            kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_fwd_30pct", "ranked", "multi_ranked_ipc", "fwd_pct < 30", 10,
            kRankedDim, false, rk_cols, 15, 9);
    add_vec("hnsw_fwd_95pct", "ranked", "multi_ranked_ipc", "fwd_pct >= 5", 10,
            kRankedDim, false, rk_cols, 15, 9);

    // FTS selectivity sweep (BF vs WAND vs single-stage).
    add_fts("fts_inv_0pct", "ranked", "multi_ranked_ipc", "alpha AND common",
            "inv_pct < 0", 10, rk_cols, 25, 11);
    add_fts("fts_inv_2pct_bf", "ranked", "multi_ranked_ipc", "alpha AND common",
            "inv_pct < 2", 10, rk_cols, 20, 11);
    add_fts("fts_inv_2pct_bf_plus_fwd", "ranked", "multi_ranked_ipc",
            "alpha AND common", "inv_pct < 2 and fwd_pct < 50", 10, rk_cols, 20,
            11);
    add_fts("fts_inv_7pct_wand", "ranked", "multi_ranked_ipc",
            "alpha OR common", "inv_pct < 7", 10, rk_cols, 15, 9);
    add_fts("fts_inv_30pct_wand", "ranked", "multi_ranked_ipc",
            "alpha OR common", "inv_pct < 30", 10, rk_cols, 15, 9);
    add_fts("fts_inv_95pct_single_stage", "ranked", "multi_ranked_ipc",
            "alpha AND common", "inv_pct >= 5", 10, rk_cols, 15, 9);
    add_fts("fts_fwd_30pct", "ranked", "multi_ranked_ipc", "alpha AND common",
            "fwd_pct < 30", 10, rk_cols, 15, 9);

    // ---- Suite 3: scalar (multi-segment scalar scans & delete_by_filter) ----
    add_scalar("ms_fwd_scan_no_filter_top100", "scalar", "multi_scalar_ipc", "",
               100, sc_cols, 25, 15);
    add_scalar("ms_fwd_scan_low_sel_top20", "scalar", "multi_scalar_ipc",
               "fwd_val < 5", 20, sc_cols, 25, 15);
    add_scalar("ms_fwd_scan_range_top2000", "scalar", "multi_scalar_ipc",
               "fwd_val >= 250 and fwd_val <= 750", 2000, sc_cols, 20, 11);
    add_scalar("ms_invert_scalar_complex", "scalar", "multi_scalar_ipc",
               "invert_tag = 'tag_0' and fwd_val >= 200 and fwd_val <= 800",
               100, sc_cols, 25, 11);
    add_scalar("ms_nomatch_num_top10", "scalar", "multi_scalar_ipc",
               "fwd_val < 0", 10, sc_cols, 20, 11, /*conc=*/true);
    add_scalar("ms_nomatch_num_top257", "scalar", "multi_scalar_ipc",
               "fwd_val < 0", 257, sc_cols, 20, 11);
    add_scalar("ms_nomatch_like_top10", "scalar", "multi_scalar_ipc",
               "text like 'item_9_9_no%'", 10, sc_cols, 15, 7, /*conc=*/true);
    add_scalar("ms_nomatch_contain_top10", "scalar", "multi_scalar_ipc",
               "tags contain_any (99, 100)", 10, sc_cols, 15, 7);
    add_scalar("ms_oldest_seg_hit_top10", "scalar", "multi_scalar_ipc",
               "id < 20", 10, sc_cols, 20, 11);

    add_del("del_by_filter_num_0hit", "scalar", "multi_scalar_ipc",
            "fwd_val < 0", false, 15, 9);
    add_del("del_by_filter_like_0hit", "scalar", "multi_scalar_ipc",
            "text like 'item_9_9_no%'", false, 11, 5);
    add_del("del_by_filter_low_hit_10rows", "scalar", "multi_scalar_ipc",
            "id < 10", true, 7, 5);

    // ---- Suite 4: parquet (Parquet BufferPool fallback, enable_mmap=false)
    // ----
    add_scalar("parquet_fwd_no_filter_top20", "parquet", "parquet", "", 20,
               pq_cols, 25, 11);
    add_scalar("parquet_fwd_5pct_top20", "parquet", "parquet", "fwd_val < 5",
               20, pq_cols, 20, 11);
    add_scalar("parquet_fwd_50pct_top2000", "parquet", "parquet",
               "fwd_val < 50", 2000, pq_cols, 15, 7);
    add_scalar("parquet_inv10_fwd0_top10", "parquet", "parquet",
               "inv_bucket < 10 and fwd_val < 0", 10, pq_cols, 15, 7);
    add_scalar("parquet_inv30_fwd0_top10", "parquet", "parquet",
               "inv_bucket < 30 and fwd_val < 0", 10, pq_cols, 11, 5);
    add_scalar("parquet_inv10_fwd0_top4096", "parquet", "parquet",
               "inv_bucket < 10 and fwd_val < 0", 4096, pq_cols, 15, 7);
    add_scalar("parquet_inv10_fwd1_top10", "parquet", "parquet",
               "inv_bucket < 10 and fwd_val = 99", 10, pq_cols, 20, 11);
    add_vec("parquet_vec_fwd_30pct", "parquet", "parquet", "fwd_val < 30", 10,
            kParquetDim, false, pq_cols, 15, 7);

    // ---- Suite 5: deletion (0% / 50% / 90% deleted + complex predicates) ----
    add_scalar("del0_like_nomatch", "deletion", "del_0pct",
               "text like 'item_9_9_no%'", 10, dl_cols, 15, 11);
    add_scalar("del50_like_nomatch", "deletion", "del_50pct",
               "text like 'item_9_9_no%'", 10, dl_cols, 15, 11);
    add_scalar("del90_like_nomatch", "deletion", "del_90pct",
               "text like 'item_9_9_no%'", 10, dl_cols, 15, 11);
    add_scalar("del0_contain_nomatch", "deletion", "del_0pct",
               "tags contain_any (99, 100)", 10, dl_cols, 15, 11);
    add_scalar("del50_contain_nomatch", "deletion", "del_50pct",
               "tags contain_any (99, 100)", 10, dl_cols, 15, 11);
    add_scalar("del90_contain_nomatch", "deletion", "del_90pct",
               "tags contain_any (99, 100)", 10, dl_cols, 15, 11);
    add_scalar("del0_like_hit_top20", "deletion", "del_0pct",
               "text like 'item_1_5%'", 20, dl_cols, 20, 11);
    add_scalar("del50_like_hit_top20", "deletion", "del_50pct",
               "text like 'item_1_5%'", 20, dl_cols, 20, 11);
    add_scalar("del90_like_hit_top20", "deletion", "del_90pct",
               "text like 'item_1_5%'", 20, dl_cols, 20, 11);
    return s;
  }();
  return kSpecs;
}

bool MatchesSuiteFilter(const std::string &suite,
                        const std::vector<std::string> &suites) {
  if (suites.empty()) return true;
  for (const auto &s : suites) {
    if (s == "all" || s == suite) return true;
  }
  return false;
}

Status EnsureSingleIpcDataset(const std::string &dir, int64_t num_docs,
                              bool rebuild) {
  const std::string fp = "v1:single_ipc:" + std::to_string(num_docs);
  if (!rebuild && IsDatasetReady(dir, fp)) {
    return Status::OK();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(fs::path(dir).parent_path(), ec);

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");
  auto hnsw_params = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 40);

  CollectionSchema schema(
      "single_ipc",
      {
          std::make_shared<FieldSchema>("inv_bucket", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("fwd_val", DataType::INT32, false),
          std::make_shared<FieldSchema>("fwd_rare", DataType::INT32, false),
          std::make_shared<FieldSchema>("group_key", DataType::STRING, false),
          std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, false),
          std::make_shared<FieldSchema>("text", DataType::STRING, false),
          std::make_shared<FieldSchema>("fts_body", DataType::STRING, false,
                                        fts_params),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32,
                                        kSingleDim, false, hnsw_params),
      });
  schema.set_max_doc_count_per_segment(static_cast<uint64_t>(num_docs) +
                                       100000ULL);

  CollectionOptions opts(false, true, 64 * 1024 * 1024, 0);
  auto created = Collection::CreateAndOpen(dir, schema, opts);
  if (!created.has_value()) return created.error();
  auto col = created.value();

  constexpr int64_t kBatch = 1024;
  std::vector<Doc> batch;
  batch.reserve(kBatch);
  for (int64_t i = 0; i < num_docs; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    const int32_t inv_b = static_cast<int32_t>(i % 100);
    const int32_t fwd_v =
        static_cast<int32_t>(((i / 100) * 17 + (i % 100) * 37) % 100);
    d.set<int32_t>("inv_bucket", inv_b);
    d.set<int32_t>("fwd_val", fwd_v);
    d.set<int32_t>("fwd_rare", static_cast<int32_t>(i % 10000));
    d.set<std::string>("group_key", "grp_" + std::to_string(i % 20));
    d.set<std::vector<int32_t>>(
        "tags",
        {static_cast<int32_t>(i % 20), static_cast<int32_t>((i * 3 + 5) % 20)});
    d.set<std::string>("text", "item_" + std::to_string(i % 1000) + "_payload");
    d.set<std::string>("fts_body", (i % 500 == 0) ? "common rareterm doc"
                                                  : "common filler doc");
    d.set<std::vector<float>>(
        "vec", MakeDeterministicVec(static_cast<uint64_t>(i), kSingleDim));
    batch.push_back(std::move(d));
    if (static_cast<int64_t>(batch.size()) == kBatch || i + 1 == num_docs) {
      auto r = col->insert(batch);
      if (!r.has_value()) return r.error();
      batch.clear();
    }
  }
  auto s = col->flush();
  if (!s.ok()) return s;
  s = col->optimize();
  if (!s.ok()) return s;
  s = col->close();
  if (!s.ok()) return s;
  MarkDatasetReady(dir, fp);
  std::printf(
      "[SETUP] single_ipc (%lld docs): %.1fs\n",
      static_cast<long long>(num_docs),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  std::fflush(stdout);
  return Status::OK();
}

Status EnsureMultiRankedDataset(const std::string &dir, int num_segs,
                                int64_t docs_per_seg, bool rebuild) {
  const std::string fp = "v1:multi_ranked_ipc:" + std::to_string(num_segs) +
                         "x" + std::to_string(docs_per_seg);
  if (!rebuild && IsDatasetReady(dir, fp)) {
    return Status::OK();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(fs::path(dir).parent_path(), ec);

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");
  auto hnsw_params = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 64);

  CollectionSchema schema(
      "multi_ranked_ipc",
      {
          std::make_shared<FieldSchema>("id", DataType::INT64, false),
          std::make_shared<FieldSchema>("fwd_pct", DataType::INT32, false),
          std::make_shared<FieldSchema>("inv_pct", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("hetero_pct", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("del_mark", DataType::INT32, false),
          std::make_shared<FieldSchema>("category", DataType::STRING, false),
          std::make_shared<FieldSchema>("group_key", DataType::STRING, false),
          std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                        fts_params),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32,
                                        kRankedDim, false, hnsw_params),
      });
  schema.set_max_doc_count_per_segment(static_cast<uint64_t>(docs_per_seg));

  CollectionOptions opts(false, true, 64 * 1024 * 1024, 0);
  auto created = Collection::CreateAndOpen(dir, schema, opts);
  if (!created.has_value()) return created.error();
  auto col = created.value();

  constexpr int64_t kBatch = 512;
  std::vector<Doc> batch;
  batch.reserve(kBatch);
  const int64_t total = static_cast<int64_t>(num_segs) * docs_per_seg;
  for (int64_t g = 0; g < total; ++g) {
    const int seg_idx = static_cast<int>(g / docs_per_seg);
    const int64_t local = g % docs_per_seg;
    Doc d;
    d.set_pk("rk_" + std::to_string(g));
    d.set<int64_t>("id", g);
    const int32_t inv_pct = static_cast<int32_t>(local % 100);
    const int32_t fwd_pct =
        static_cast<int32_t>(((local / 100) * 17 + (local % 100) * 37) % 100);
    int32_t h_pct = 0;
    if (seg_idx % 3 == 0) {
      h_pct = (local % 50 == 0) ? 50 : 0;  // ~2% (BF)
    } else if (seg_idx % 3 == 1) {
      h_pct = (local % 10 < 3) ? 50 : 0;  // ~30% (ANN)
    } else {
      h_pct = inv_pct;  // ~95% (single-stage forward rewrite)
    }
    d.set<int32_t>("fwd_pct", fwd_pct);
    d.set<int32_t>("inv_pct", inv_pct);
    d.set<int32_t>("hetero_pct", h_pct);
    // ~2% live deletions with prime stride avoiding the 2% inv_pct < 2 bucket.
    d.set<int32_t>("del_mark", (g > 0 && g % 53 == 0) ? 1 : 0);
    d.set<std::string>("category", "cat_" + std::to_string(local % 20));
    d.set<std::string>("group_key", "grp_" + std::to_string(local % 20));
    d.set<std::string>("content", (local % 2 == 0) ? "alpha common token"
                                                   : "beta common other");
    const uint64_t seed = (static_cast<uint64_t>(seg_idx + 1) << 28) ^
                          static_cast<uint64_t>(local);
    d.set<std::vector<float>>("vec", MakeDeterministicVec(seed, kRankedDim));
    batch.push_back(std::move(d));
    if (static_cast<int64_t>(batch.size()) == kBatch || g + 1 == total) {
      auto r = col->insert(batch);
      if (!r.has_value()) return r.error();
      batch.clear();
    }
  }
  auto s = col->flush();
  if (!s.ok()) return s;
  s = col->optimize();
  if (!s.ok()) return s;
  // Apply ~2% live deletions after optimize so DeleteStore stays populated.
  s = col->delete_by_filter("del_mark = 1");
  if (!s.ok()) return s;
  s = col->flush();
  if (!s.ok()) return s;
  s = col->close();
  if (!s.ok()) return s;
  MarkDatasetReady(dir, fp);
  std::printf(
      "[SETUP] multi_ranked_ipc (%d x %lld = %lld docs): %.1fs\n", num_segs,
      static_cast<long long>(docs_per_seg), static_cast<long long>(total),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  std::fflush(stdout);
  return Status::OK();
}

Status EnsureMultiScalarDataset(const std::string &dir, int num_segs,
                                int64_t docs_per_seg, bool rebuild) {
  const std::string fp = "v1:multi_scalar_ipc:" + std::to_string(num_segs) +
                         "x" + std::to_string(docs_per_seg);
  if (!rebuild && IsDatasetReady(dir, fp)) {
    return Status::OK();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(fs::path(dir).parent_path(), ec);

  auto inv_params = std::make_shared<InvertIndexParams>(false);
  CollectionSchema schema(
      "multi_scalar_ipc",
      {
          std::make_shared<FieldSchema>("id", DataType::INT64, false),
          std::make_shared<FieldSchema>("fwd_val", DataType::INT32, false),
          std::make_shared<FieldSchema>("invert_tag", DataType::STRING, false,
                                        inv_params),
          std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, false),
          std::make_shared<FieldSchema>("text", DataType::STRING, false),
      });
  schema.set_max_doc_count_per_segment(static_cast<uint64_t>(docs_per_seg));

  CollectionOptions opts(false, true, 64 * 1024 * 1024, 0);
  auto created = Collection::CreateAndOpen(dir, schema, opts);
  if (!created.has_value()) return created.error();
  auto col = created.value();

  constexpr int64_t kBatch = 1024;
  std::vector<Doc> batch;
  batch.reserve(kBatch);
  const int64_t total = static_cast<int64_t>(num_segs) * docs_per_seg;
  for (int64_t i = 0; i < total; ++i) {
    Doc d;
    d.set_pk("ms_" + std::to_string(i));
    d.set<int64_t>("id", i);
    d.set<int32_t>("fwd_val", static_cast<int32_t>(i % 1000));
    d.set<std::string>("invert_tag", "tag_" + std::to_string(i % 20));
    d.set<std::vector<int32_t>>(
        "tags",
        {static_cast<int32_t>(i % 20), static_cast<int32_t>((i * 3 + 5) % 20)});
    d.set<std::string>("text", "item_" + std::to_string(i % 1000) + "_payload");
    batch.push_back(std::move(d));
    if (static_cast<int64_t>(batch.size()) == kBatch || i + 1 == total) {
      auto r = col->insert(batch);
      if (!r.has_value()) return r.error();
      batch.clear();
    }
  }
  auto s = col->flush();
  if (!s.ok()) return s;
  s = col->close();
  if (!s.ok()) return s;
  MarkDatasetReady(dir, fp);
  std::printf(
      "[SETUP] multi_scalar_ipc (%d x %lld = %lld docs): %.1fs\n", num_segs,
      static_cast<long long>(docs_per_seg), static_cast<long long>(total),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  std::fflush(stdout);
  return Status::OK();
}

Status EnsureParquetDataset(const std::string &dir, int64_t num_docs,
                            bool rebuild) {
  const std::string fp = "v1:parquet:" + std::to_string(num_docs);
  if (!rebuild && IsDatasetReady(dir, fp)) {
    return Status::OK();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(fs::path(dir).parent_path(), ec);

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto flat_params = std::make_shared<FlatIndexParams>(MetricType::L2);
  CollectionSchema schema(
      "parquet_bench",
      {
          std::make_shared<FieldSchema>("inv_bucket", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("fwd_val", DataType::INT32, false),
          std::make_shared<FieldSchema>("category", DataType::STRING, false),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32,
                                        kParquetDim, false, flat_params),
      });
  schema.set_max_doc_count_per_segment(static_cast<uint64_t>(num_docs) +
                                       100000ULL);

  // enable_mmap=false selects Parquet BufferPool storage.
  CollectionOptions opts(false, /*enable_mmap=*/false, 64 * 1024 * 1024, 0);
  auto created = Collection::CreateAndOpen(dir, schema, opts);
  if (!created.has_value()) return created.error();
  auto col = created.value();

  constexpr int64_t kBatch = 1024;
  std::vector<Doc> batch;
  batch.reserve(kBatch);
  for (int64_t i = 0; i < num_docs; ++i) {
    Doc d;
    d.set_pk("pq_" + std::to_string(i));
    const int32_t inv_b = static_cast<int32_t>(i % 100);
    const int32_t fwd_v =
        static_cast<int32_t>(((i / 100) * 17 + (i % 100) * 37) % 100);
    d.set<int32_t>("inv_bucket", inv_b);
    d.set<int32_t>("fwd_val", fwd_v);
    d.set<std::string>("category", "cat_" + std::to_string(i % 20));
    d.set<std::vector<float>>(
        "vec", MakeDeterministicVec(static_cast<uint64_t>(i), kParquetDim));
    batch.push_back(std::move(d));
    if (static_cast<int64_t>(batch.size()) == kBatch || i + 1 == num_docs) {
      auto r = col->insert(batch);
      if (!r.has_value()) return r.error();
      batch.clear();
    }
  }
  auto s = col->flush();
  if (!s.ok()) return s;
  s = col->close();
  if (!s.ok()) return s;
  MarkDatasetReady(dir, fp);
  std::printf(
      "[SETUP] parquet (%lld docs): %.1fs\n", static_cast<long long>(num_docs),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  std::fflush(stdout);
  return Status::OK();
}

Status EnsureDeletionDataset(const std::string &dir, int64_t num_docs,
                             int del_pct, bool rebuild) {
  const std::string fp =
      "v1:del_" + std::to_string(del_pct) + "pct:" + std::to_string(num_docs);
  if (!rebuild && IsDatasetReady(dir, fp)) {
    return Status::OK();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(fs::path(dir).parent_path(), ec);

  CollectionSchema schema(
      "del_" + std::to_string(del_pct) + "pct",
      {
          std::make_shared<FieldSchema>("keep", DataType::INT32, false),
          std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, false),
          std::make_shared<FieldSchema>("text", DataType::STRING, false),
      });
  schema.set_max_doc_count_per_segment(static_cast<uint64_t>(num_docs) +
                                       100000ULL);

  CollectionOptions opts(false, true, 64 * 1024 * 1024, 0);
  auto created = Collection::CreateAndOpen(dir, schema, opts);
  if (!created.has_value()) return created.error();
  auto col = created.value();

  constexpr int64_t kBatch = 1024;
  std::vector<Doc> batch;
  batch.reserve(kBatch);
  for (int64_t i = 0; i < num_docs; ++i) {
    Doc d;
    d.set_pk("dl_" + std::to_string(i));
    const int32_t keep = (static_cast<int>(i % 100) >= del_pct) ? 1 : 0;
    d.set<int32_t>("keep", keep);
    d.set<std::vector<int32_t>>(
        "tags",
        {static_cast<int32_t>(i % 20), static_cast<int32_t>((i * 3 + 5) % 20)});
    d.set<std::string>("text", "item_" + std::to_string(i % 1000) + "_payload");
    batch.push_back(std::move(d));
    if (static_cast<int64_t>(batch.size()) == kBatch || i + 1 == num_docs) {
      auto r = col->insert(batch);
      if (!r.has_value()) return r.error();
      batch.clear();
    }
  }
  auto s = col->flush();
  if (!s.ok()) return s;
  if (del_pct > 0) {
    s = col->delete_by_filter("keep = 0");
    if (!s.ok()) return s;
    s = col->flush();
    if (!s.ok()) return s;
  }
  s = col->close();
  if (!s.ok()) return s;
  MarkDatasetReady(dir, fp);
  std::printf(
      "[SETUP] del_%dpct (%lld docs): %.1fs\n", del_pct,
      static_cast<long long>(num_docs),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  std::fflush(stdout);
  return Status::OK();
}

// Measures Collection::delete_by_filter in --mode db on writable clones so the
// shared persisted dataset is never mutated.
CaseMetrics MeasureDeleteByFilterDb(const CaseSpec &spec,
                                    const std::string &src_dir,
                                    bool enable_mmap, const RunConfig &cfg) {
  const int default_iters = cfg.preset == Preset::kLarge
                                ? spec.desc.default_iters_large
                                : spec.desc.default_iters_default;
  const std::string work_dir = cfg.data_dir + "/.tmp_del_" + spec.desc.name +
                               "_" + std::to_string(CurrentPid());
  auto cleanup = [&]() {
    std::error_code ec;
    fs::remove_all(work_dir, ec);
  };

  if (!spec.delete_mutates) {
    // 0-hit delete_by_filter does not mutate the collection; reuse one writable
    // clone across warmup and measured iterations.
    if (!CopyDirectoryFast(src_dir, work_dir)) {
      CaseMetrics m;
      m.name = spec.desc.name;
      m.suite = spec.desc.suite;
      m.dataset = spec.desc.dataset;
      m.op = spec.desc.op;
      m.error = "Failed to clone dataset for delete_by_filter";
      return m;
    }
    auto opened =
        Collection::Open(work_dir, CollectionOptions(false, enable_mmap));
    if (!opened.has_value()) {
      cleanup();
      CaseMetrics m;
      m.name = spec.desc.name;
      m.suite = spec.desc.suite;
      m.dataset = spec.desc.dataset;
      m.op = spec.desc.op;
      m.error = opened.error().c_str();
      return m;
    }
    auto col = opened.value();
    auto before_st = col->stats();
    const uint64_t before = before_st.has_value() ? before_st->doc_count : 0;
    auto metrics = MeasureCase(spec.desc.name, spec.desc.suite,
                               spec.desc.dataset, spec.desc.op, default_iters,
                               false, cfg, [&]() -> Result<size_t> {
                                 auto st = col->delete_by_filter(spec.filter);
                                 if (!st.ok()) return tl::make_unexpected(st);
                                 return static_cast<size_t>(0);
                               });
    auto after_st = col->stats();
    if (metrics.ok && after_st.has_value() && after_st->doc_count != before) {
      metrics.ok = false;
      metrics.error = "Non-mutating delete_by_filter changed doc_count";
    }
    col->close();
    cleanup();
    return metrics;
  }

  // Mutating delete_by_filter: clone and open outside the timed region so each
  // iteration measures identical live-row deletion work.
  CaseMetrics m;
  m.name = spec.desc.name;
  m.suite = spec.desc.suite;
  m.dataset = spec.desc.dataset;
  m.op = spec.desc.op;
  m.warmup = std::max(1, cfg.warmup);
  m.iterations =
      cfg.iterations_override > 0 ? cfg.iterations_override : default_iters;

  auto run_one = [&](double *elapsed_us, double *cpu_us) -> Result<size_t> {
    if (!CopyDirectoryFast(src_dir, work_dir)) {
      return tl::make_unexpected(Status::InternalError(
          "Failed to clone dataset for delete_by_filter"));
    }
    auto opened =
        Collection::Open(work_dir, CollectionOptions(false, enable_mmap));
    if (!opened.has_value()) {
      cleanup();
      return tl::make_unexpected(opened.error());
    }
    auto col = opened.value();
    auto before_st = col->stats();
    if (!before_st.has_value()) {
      col->close();
      cleanup();
      return tl::make_unexpected(before_st.error());
    }
    const uint64_t before = before_st->doc_count;

    const double c0 = ProcessCpuUs();
    const auto t0 = std::chrono::steady_clock::now();
    auto st = col->delete_by_filter(spec.filter);
    const auto t1 = std::chrono::steady_clock::now();
    const double c1 = ProcessCpuUs();

    if (!st.ok()) {
      col->close();
      cleanup();
      return tl::make_unexpected(st);
    }
    auto after_st = col->stats();
    col->close();
    cleanup();
    if (!after_st.has_value()) {
      return tl::make_unexpected(after_st.error());
    }
    if (elapsed_us) {
      *elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    if (cpu_us) {
      *cpu_us = c1 - c0;
    }
    return static_cast<size_t>(before - after_st->doc_count);
  };

  size_t expected_deleted = 0;
  for (int w = 0; w < m.warmup; ++w) {
    auto r = run_one(nullptr, nullptr);
    if (!r.has_value()) {
      m.error = r.error().c_str();
      return m;
    }
    if (w == 0) expected_deleted = r.value();
  }
  m.rows = expected_deleted;

  std::vector<double> samples_us;
  samples_us.reserve(static_cast<size_t>(m.iterations));
  double total_cpu_us = 0.0;
  for (int i = 0; i < m.iterations; ++i) {
    double lat = 0.0;
    double cpu = 0.0;
    auto r = run_one(&lat, &cpu);
    if (!r.has_value()) {
      m.error = r.error().c_str();
      return m;
    }
    if (r.value() != expected_deleted) {
      m.error = "Deleted row count changed across iterations";
      return m;
    }
    samples_us.push_back(lat);
    total_cpu_us += cpu;
  }
  std::sort(samples_us.begin(), samples_us.end());
  auto pct = [&](double p) {
    size_t idx =
        static_cast<size_t>(p * static_cast<double>(samples_us.size()));
    return samples_us[std::min(idx, samples_us.size() - 1)];
  };
  m.p50_us = pct(0.50);
  m.p90_us = pct(0.90);
  m.p99_us = pct(0.99);
  m.min_us = samples_us.front();
  m.mean_us = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) /
              static_cast<double>(samples_us.size());
  m.cpu_us = total_cpu_us / static_cast<double>(m.iterations);
  m.qps = m.mean_us > 0.0 ? 1e6 / m.mean_us : 0.0;
  m.ok = true;

  std::printf(
      "[BENCH] %-38s | mode=%-6s | rows=%6zu | p50=%9.1fus | p99=%9.1fus | "
      "cpu=%9.1fus | qps=%8.1f\n",
      m.name.c_str(), ModeName(cfg.mode), m.rows, m.p50_us, m.p99_us, m.cpu_us,
      m.qps);
  std::fflush(stdout);
  return m;
}

}  // namespace

std::vector<CaseDescriptor> SelectCases(const std::string &suite_filter,
                                        const std::string &case_filter) {
  const auto suites = SplitCsv(suite_filter);
  const auto patterns = SplitCsv(case_filter);
  std::vector<CaseDescriptor> out;
  for (const auto &spec : AllCaseSpecs()) {
    if (MatchesSuiteFilter(spec.desc.suite, suites) &&
        MatchesCaseFilter(spec.desc.name, patterns)) {
      out.push_back(spec.desc);
    }
  }
  return out;
}

bool RunSelectedWorkloads(const RunConfig &cfg, const std::string &suite_filter,
                          const std::string &case_filter,
                          std::vector<CaseMetrics> *out_results,
                          std::string *out_datasets_json) {
  const auto suites = SplitCsv(suite_filter);
  const auto patterns = SplitCsv(case_filter);
  const PresetDims dims = GetPresetDims(cfg.preset);

  std::vector<const CaseSpec *> selected;
  std::unordered_set<std::string> needed_datasets;
  for (const auto &spec : AllCaseSpecs()) {
    if (MatchesSuiteFilter(spec.desc.suite, suites) &&
        MatchesCaseFilter(spec.desc.name, patterns)) {
      selected.push_back(&spec);
      needed_datasets.insert(spec.desc.dataset);
    }
  }
  if (selected.empty()) {
    std::fprintf(stderr, "No benchmark cases matched suite='%s' filter='%s'\n",
                 suite_filter.c_str(), case_filter.c_str());
    return false;
  }

  const std::string preset_root = cfg.data_dir + "/" + PresetName(cfg.preset);
  std::error_code ec;
  fs::create_directories(preset_root, ec);

  struct DatasetMeta {
    std::string dir;
    bool enable_mmap{true};
    int segments{1};
    int64_t docs{0};
    std::string storage{"ipc"};
  };
  std::unordered_map<std::string, DatasetMeta> ds_meta;
  ds_meta["single_ipc"] = {preset_root + "/single_ipc", true, 1,
                           dims.single_docs, "ipc"};
  ds_meta["multi_ranked_ipc"] = {
      preset_root + "/multi_ranked_ipc", true, dims.ranked_segs,
      dims.ranked_segs * dims.ranked_docs_per_seg, "ipc"};
  ds_meta["multi_scalar_ipc"] = {
      preset_root + "/multi_scalar_ipc", true, dims.scalar_segs,
      dims.scalar_segs * dims.scalar_docs_per_seg, "ipc"};
  ds_meta["parquet"] = {preset_root + "/parquet", false, 1, dims.parquet_docs,
                        "parquet"};
  ds_meta["del_0pct"] = {preset_root + "/del_0pct", true, 1, dims.del_docs,
                         "ipc"};
  ds_meta["del_50pct"] = {preset_root + "/del_50pct", true, 1, dims.del_docs,
                          "ipc"};
  ds_meta["del_90pct"] = {preset_root + "/del_90pct", true, 1, dims.del_docs,
                          "ipc"};

  auto ensure_dataset = [&](const std::string &name) -> Status {
    const auto &meta = ds_meta.at(name);
    if (name == "single_ipc") {
      return EnsureSingleIpcDataset(meta.dir, dims.single_docs, cfg.rebuild);
    }
    if (name == "multi_ranked_ipc") {
      return EnsureMultiRankedDataset(meta.dir, dims.ranked_segs,
                                      dims.ranked_docs_per_seg, cfg.rebuild);
    }
    if (name == "multi_scalar_ipc") {
      return EnsureMultiScalarDataset(meta.dir, dims.scalar_segs,
                                      dims.scalar_docs_per_seg, cfg.rebuild);
    }
    if (name == "parquet") {
      return EnsureParquetDataset(meta.dir, dims.parquet_docs, cfg.rebuild);
    }
    if (name == "del_0pct") {
      return EnsureDeletionDataset(meta.dir, dims.del_docs, 0, cfg.rebuild);
    }
    if (name == "del_50pct") {
      return EnsureDeletionDataset(meta.dir, dims.del_docs, 50, cfg.rebuild);
    }
    if (name == "del_90pct") {
      return EnsureDeletionDataset(meta.dir, dims.del_docs, 90, cfg.rebuild);
    }
    return Status::InvalidArgument("Unknown dataset: ", name);
  };

  // Group execution by dataset so only one dataset is held open at a time,
  // keeping peak RSS minimal on the large preset.
  const std::vector<std::string> dataset_order = {
      "single_ipc", "multi_ranked_ipc", "multi_scalar_ipc", "parquet",
      "del_0pct",   "del_50pct",        "del_90pct"};

  const std::string qvec_16 = MakeQueryVecRaw(kSingleDim);
  const std::string qvec_128 = MakeQueryVecRaw(kRankedDim);

  std::ostringstream ds_json;
  ds_json << "{";
  bool first_ds = true;
  bool all_ok = true;

  for (const auto &ds_name : dataset_order) {
    if (needed_datasets.count(ds_name) == 0) {
      continue;
    }
    auto setup_status = ensure_dataset(ds_name);
    if (!setup_status.ok()) {
      std::fprintf(stderr, "Failed to prepare dataset '%s': %s\n",
                   ds_name.c_str(), setup_status.c_str());
      return false;
    }
    const auto &meta = ds_meta.at(ds_name);
    auto opened = DatasetHandle::Open(meta.dir, cfg.mode, meta.enable_mmap);
    if (!opened.has_value()) {
      std::fprintf(stderr, "Failed to open dataset '%s' in mode '%s': %s\n",
                   ds_name.c_str(), ModeName(cfg.mode), opened.error().c_str());
      return false;
    }
    auto handle = std::move(opened.value());
    if (!first_ds) ds_json << ",";
    first_ds = false;
    ds_json << "\"" << ds_name << "\":{"
            << "\"storage\":\"" << meta.storage << "\","
            << "\"segments\":" << meta.segments << ","
            << "\"physical_docs\":" << meta.docs << ","
            << "\"live_docs\":" << handle->doc_count() << "}";

    for (const CaseSpec *spec : selected) {
      if (spec->desc.dataset != ds_name) {
        continue;
      }
      const int default_iters = cfg.preset == Preset::kLarge
                                    ? spec->desc.default_iters_large
                                    : spec->desc.default_iters_default;
      CaseMetrics metrics;
      if (spec->desc.op == OpKind::kDeleteByFilter &&
          cfg.mode == BenchMode::kDb) {
        metrics =
            MeasureDeleteByFilterDb(*spec, meta.dir, meta.enable_mmap, cfg);
      } else if (spec->desc.op == OpKind::kDeleteByFilter) {
        metrics = MeasureCase(spec->desc.name, spec->desc.suite,
                              spec->desc.dataset, spec->desc.op, default_iters,
                              false, cfg, [&]() -> Result<size_t> {
                                return handle->ExecuteDeleteByFilter(
                                    spec->filter, spec->delete_mutates, "");
                              });
      } else if (spec->desc.op == OpKind::kGroupBy) {
        GroupByVectorQuery gq;
        gq.target_.field_name_ = "vec";
        gq.target_.set_vector(spec->vec_dim == kRankedDim ? qvec_128 : qvec_16);
        gq.target_.query_params_ =
            std::make_shared<HnswQueryParams>(spec->hnsw_ef);
        gq.filter_ = spec->filter;
        gq.group_by_field_name_ = spec->group_by_field;
        gq.group_count_ = spec->group_count;
        gq.topk_per_group_ = spec->topk_per_group;
        gq.output_fields_ = spec->output_fields;
        metrics = MeasureCase(
            spec->desc.name, spec->desc.suite, spec->desc.dataset,
            spec->desc.op, default_iters, spec->desc.supports_concurrent, cfg,
            [&]() -> Result<size_t> { return handle->ExecuteGroupBy(gq); });
      } else {
        SearchQuery q;
        q.topk_ = spec->topk;
        q.filter_ = spec->filter;
        q.include_vector_ = spec->include_vector;
        q.output_fields_ = spec->output_fields;
        if (spec->use_vec) {
          q.target_.field_name_ = "vec";
          q.target_.set_vector(spec->vec_dim == kRankedDim ? qvec_128
                                                           : qvec_16);
          if (meta.storage == "ipc") {
            q.target_.query_params_ =
                std::make_shared<HnswQueryParams>(spec->hnsw_ef);
          }
        } else if (spec->use_fts) {
          q.target_.field_name_ =
              (ds_name == "single_ipc") ? "fts_body" : "content";
          FtsClause fts;
          fts.query_string_ = spec->fts_expr;
          q.target_.clause_ = fts;
        }
        metrics = MeasureCase(
            spec->desc.name, spec->desc.suite, spec->desc.dataset,
            spec->desc.op, default_iters, spec->desc.supports_concurrent, cfg,
            [&]() -> Result<size_t> { return handle->ExecuteQuery(q); });
      }
      if (!metrics.ok) {
        all_ok = false;
      }
      out_results->push_back(std::move(metrics));
    }
  }
  ds_json << "}";
  if (out_datasets_json) {
    *out_datasets_json = ds_json.str();
  }
  return all_ok;
}

}  // namespace zvec::benchmarks::sqlengine
