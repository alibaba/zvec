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

#include "db/sqlengine/executor/native_executor.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/config.h>
#include <zvec/db/index_params.h>
#include "db/common/global_resource.h"
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/column/vector_column/vector_column_params.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/filter_expr_builder.h"
#include "db/sqlengine/executor/group_key_reader.h"
#include "db/sqlengine/executor/scalar_scan.h"
#include "db/sqlengine/executor/topk_candidates.h"
#include "db/sqlengine/planner/optimizer.h"

namespace zvec::sqlengine {
namespace cp = ::arrow::compute;
namespace {

class EmptyIndexResults final : public IndexResults {
 public:
  size_t count() const override {
    return 0;
  }
  IteratorUPtr create_iterator() override {
    struct EmptyIter final : public Iterator {
      idx_t doc_id() const override {
        return INVALID_DOC_ID;
      }
      float score() const override {
        return 0.0f;
      }
      void next() override {}
      bool valid() const override {
        return false;
      }
    };
    return std::make_unique<EmptyIter>();
  }
};

// Runs `tasks` in reverse-segment bounded windows of size <= pool->count().
// On any submission or worker error, drains all submitted workers before
// returning. Immediately passes each completed window's IndexResults to
// `on_result(segment, results)` and releases them before the next window.
template <typename OnResultFn>
Status run_bounded_recall_windows(
    std::vector<NativeExecutor::RecallTask> &tasks, ailego::ThreadPool *pool,
    OnResultFn &&on_result) {
  if (tasks.empty()) {
    return Status::OK();
  }
  // Single segment or already on the query thread pool: run inline to avoid
  // thread handoff overhead and nested-pool deadlock.
  const bool dispatch =
      (tasks.size() > 1) && pool && pool->count() && pool->indexof_this() < 0;
  const size_t window =
      dispatch ? std::min<size_t>(pool->count(), tasks.size()) : 1;

  std::vector<Result<IndexResults::Ptr>> results(window);
  std::vector<std::exception_ptr> exceptions(window);
  std::vector<uint8_t> oom(window, 0);

  for (size_t end = tasks.size(); end > 0;) {
    const size_t count = std::min(window, end);
    for (size_t i = 0; i < count; ++i) {
      exceptions[i] = nullptr;
      oom[i] = 0;
    }
    auto recall = [&](size_t i) {
      try {
        results[i] = tasks[end - 1 - i]();
      } catch (const std::bad_alloc &) {
        oom[i] = 1;
      } catch (...) {
        exceptions[i] = std::current_exception();
      }
    };
    if (dispatch) {
      auto group = pool->make_group();
      try {
        for (size_t i = 0; i < count; ++i) {
          group->execute(recall, i);
        }
      } catch (...) {
        // Drain all submitted workers that still reference
        // `results`/`exceptions`/`oom`.
        group->wait_finish();
        throw;
      }
      group->wait_finish();
    } else {
      for (size_t i = 0; i < count; ++i) {
        recall(i);
      }
    }

    for (size_t i = 0; i < count; ++i) {
      if (oom[i]) {
        return Status(StatusCode::RESOURCE_EXHAUSTED, std::string());
      }
      if (exceptions[i]) {
        std::rethrow_exception(exceptions[i]);
      }
      const size_t segment = end - 1 - i;
      if (!results[i]) {
        return results[i].error();
      }
      if (!*results[i]) {
        return Status::InternalError("Missing recall results");
      }
      auto s = on_result(segment, **results[i]);
      results[i]->reset();
      tasks[segment] = nullptr;
      if (!s.ok()) {
        return s;
      }
    }
    end -= count;
  }
  return Status::OK();
}

// Builds per-segment recall tasks for Vector or FTS queries (reusing PR1's
// single QueryInfo analysis and unbound base forward Expression cache).
Result<std::vector<NativeExecutor::RecallTask>> build_ranked_recall_tasks(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    const QueryInfo::Ptr &base_query_info, bool is_vector) {
  const bool has_base_invert = base_query_info->invert_cond() != nullptr;
  Optimizer::Ptr optimizer;
  if (has_base_invert) {
    optimizer = InvertCondOptimizer::CreateInvertCondOptimizer(
        const_cast<CollectionSchema *>(&schema));
  }
  const bool clone_per_segment = (segments.size() > 1) && has_base_invert;
  // Cache ONLY the unbound base Arrow compute::Expression for segments where
  // InvertCondOptimizer did not rewrite filter_cond. Every segment still binds
  // and initializes its own independent KernelState inside DocFilter.
  std::optional<cp::Expression> parsed_base_forward_filter;

  std::vector<NativeExecutor::RecallTask> tasks(segments.size());
  for (size_t idx = 0; idx < segments.size(); ++idx) {
    const auto &segment = segments[idx];
    QueryInfo::Ptr seg_info =
        clone_per_segment ? base_query_info->clone() : base_query_info;

    const bool only_invert_before_opt = seg_info->invert_cond() != nullptr &&
                                        seg_info->filter_cond() == nullptr;
    bool rewritten = false;
    if (optimizer && seg_info->invert_cond()) {
      rewritten = optimizer->optimize(segment.get(), seg_info.get());
      LOG_DEBUG(
          "Segment filter plan. collection[%s] segment[%zu] "
          "invert_to_forward_rewrite[%s] has_invert_filter[%d] "
          "has_forward_filter[%d]",
          schema.name().c_str(), static_cast<size_t>(segment->id()),
          rewritten ? "applied" : "unchanged",
          seg_info->invert_cond() != nullptr,
          seg_info->filter_cond() != nullptr);
    }
    const bool only_forward_after_opt = seg_info->invert_cond() == nullptr &&
                                        seg_info->filter_cond() != nullptr;
    const bool single_stage_search =
        only_invert_before_opt && only_forward_after_opt;

    std::unique_ptr<cp::Expression> forward_filter;
    if (seg_info->filter_cond()) {
      if (!rewritten && parsed_base_forward_filter.has_value()) {
        forward_filter =
            std::make_unique<cp::Expression>(*parsed_base_forward_filter);
      } else {
        auto parsed =
            FilterExprBuilder::Build(schema, seg_info->filter_cond().get());
        if (!parsed) {
          LOG_ERROR("Parse filter failed: %s", parsed.error().c_str());
          return tl::make_unexpected(parsed.error());
        }
        if (!rewritten) {
          parsed_base_forward_filter = parsed.value();
        }
        forward_filter =
            std::make_unique<cp::Expression>(std::move(parsed.value()));
      }
    }

    ForwardFilterMode fwd_mode = ForwardFilterMode::kNone;
    if (forward_filter) {
      fwd_mode = single_stage_search ? ForwardFilterMode::kPerCandidate
                                     : ForwardFilterMode::kPrecomputed;
    }
    DocFilter::Ptr doc_filter;
    if (seg_info->invert_cond() || forward_filter || segment->get_filter()) {
      doc_filter = std::make_shared<DocFilter>(
          segment, seg_info, std::move(forward_filter), fwd_mode);
    }

    auto recall_fn =
        is_vector ? NativeExecutor::recall_vector : NativeExecutor::recall_fts;
    tasks[idx] = [segment, info = std::move(seg_info),
                  filter = std::move(doc_filter),
                  recall_fn] { return recall_fn(segment, info, filter); };
  }
  return tasks;
}

}  // namespace

Result<IndexResults::Ptr> NativeExecutor::recall_vector(
    const Segment::Ptr &segment, const QueryInfo::Ptr &query_info,
    const DocFilter::Ptr &doc_filter) {
  auto &vector_cond = query_info->vector_cond_info();

  // Compute filter BEFORE capturing CombinedVectorColumnIndexer so any
  // concurrent writing-block insert observed by inverted search is also
  // covered by the combined vector indexer's block doc_count snapshot.
  const float bf_ratio = GlobalConfig::Instance().brute_force_by_keys_ratio();
  if (doc_filter) {
    auto filter_status = doc_filter->compute_filter(bf_ratio);
    if (!filter_status.ok()) {
      return tl::make_unexpected(filter_status);
    }
  }

  CombinedVectorColumnIndexer::Ptr vector_indexer;
  if (auto *vector_params = dynamic_cast<const VectorIndexParams *>(
          vector_cond->vector_schema()->index_params().get());
      vector_params == nullptr ||
      vector_params->quantize_type() == QuantizeType::UNDEFINED) {
    vector_indexer =
        segment->get_combined_vector_indexer(vector_cond->vector_field_name());
  } else {
    vector_indexer = segment->get_quant_combined_vector_indexer(
        vector_cond->vector_field_name());
  }
  if (!vector_indexer) {
    return tl::make_unexpected(Status::InvalidArgument(
        "vector index not found:", vector_cond->vector_field_name()));
  }

  vector_column_params::QueryParams query_params;
  query_params.topk = query_info->query_topn();
  query_params.data_type = vector_cond->vector_schema()->data_type();
  query_params.dimension = vector_cond->dimension();
  query_params.query_params = vector_cond->query_params();

  if (doc_filter && doc_filter->all_filtered()) {
    auto valid = vector_indexer->validate_query_params(query_params);
    if (!valid.ok()) {
      return tl::make_unexpected(valid);
    }
    return std::make_shared<EmptyIndexResults>();
  }

  IndexFilter::Ptr live_deletion;
  if (doc_filter) {
    auto brute_force_keys = doc_filter->get_bf_by_keys_and_update(bf_ratio);
    if (brute_force_keys) {
      if (brute_force_keys->empty()) {
        auto valid = vector_indexer->validate_query_params(query_params);
        if (!valid.ok()) {
          return tl::make_unexpected(valid);
        }
        return std::make_shared<EmptyIndexResults>();
      }
      query_params.bf_pks.emplace_back(std::move(brute_force_keys.value()));
    }
    // Set filter after brute force check so unfiltered fast paths stay nullptr.
    query_params.filter = doc_filter->empty() ? nullptr : doc_filter.get();
  } else {
    // Re-check deletion state at execution time so a concurrent first delete
    // arriving after planning is still observed.
    live_deletion = segment->get_filter();
    if (live_deletion) {
      auto prep = segment->prepare_forward_read({}, true);
      if (prep.ok() && prep->deletion_filter) {
        live_deletion = std::move(prep->deletion_filter);
      }
      query_params.filter = live_deletion.get();
    }
  }

  // Keep GroupKeyReader alive on this stack frame; callback captures only
  // weak_ptr so thread-local index contexts never retain mmap buffers.
  GroupKeyReader::Ptr group_key_reader;
  if (const auto &group_by = query_info->group_by(); group_by) {
    group_key_reader = GroupKeyReader::Create(
        segment, group_by->group_by_field, query_info->group_by_schema_ptr());
    if (auto err = group_key_reader->error(); !err.ok()) {
      return tl::make_unexpected(err);
    }
    query_params.group_by =
        std::make_unique<vector_column_params::GroupByParams>(
            group_by->group_topk, group_by->group_count,
            group_key_reader->make_callback());
  }

  vector_column_params::VectorData vector_data;
  if (vector_cond->vector_schema()->is_dense_vector()) {
    vector_data.vector =
        vector_column_params::DenseVector{vector_cond->vector_term().data()};
  } else {
    vector_data.vector = vector_column_params::SparseVector{
        vector_cond->sparse_count(),
        vector_cond->vector_sparse_indices().data(),
        vector_cond->vector_sparse_values().data()};
  }

  auto result = vector_indexer->search(vector_data, query_params);
  if (doc_filter) {
    auto cb_err = doc_filter->callback_error();
    if (!cb_err.ok()) {
      return tl::make_unexpected(cb_err);
    }
  }
  if (group_key_reader) {
    auto gk_err = group_key_reader->error();
    if (!gk_err.ok()) {
      return tl::make_unexpected(gk_err);
    }
  }
  return result;
}

Result<IndexResults::Ptr> NativeExecutor::recall_fts(
    const Segment::Ptr &segment, const QueryInfo::Ptr &query_info,
    const DocFilter::Ptr &doc_filter) {
  const auto &fts_cond = query_info->fts_cond_info();
  if (!fts_cond) {
    return tl::make_unexpected(
        Status::InvalidArgument("NativeExecutor: no fts_cond_info in query"));
  }

  const float bf_ratio =
      GlobalConfig::Instance().fts_brute_force_by_keys_ratio();
  if (doc_filter) {
    auto filter_status = doc_filter->compute_filter(bf_ratio);
    if (!filter_status.ok()) {
      return tl::make_unexpected(filter_status);
    }
  }

  fts::FtsQueryParams params;
  params.topk = query_info->query_topn();
  if (doc_filter) {
    if (auto bf_keys = doc_filter->get_bf_by_keys_and_update(bf_ratio)) {
      params.candidate_ids = std::move(bf_keys.value());
    } else if (doc_filter->all_filtered()) {
      // Pass an explicit empty candidate vector rather than returning early so
      // FtsColumnIndexer::search() still performs query-level AST validation
      // (e.g. rejecting root-level must_not) before short-circuiting on empty.
      params.candidate_ids.emplace();
    }
    params.filter = doc_filter->empty() ? nullptr : doc_filter;
  } else {
    // Re-check deletion state at execution time for concurrent first delete.
    auto live_deletion = segment->get_filter();
    if (live_deletion) {
      auto prep = segment->prepare_forward_read({}, true);
      if (prep.ok() && prep->deletion_filter) {
        live_deletion = std::move(prep->deletion_filter);
      }
      params.filter = std::move(live_deletion);
    }
  }

  auto results =
      segment->fts_search(fts_cond->field_name, *fts_cond->fts_ast, params);
  if (doc_filter) {
    auto cb_err = doc_filter->callback_error();
    if (!cb_err.ok()) {
      return tl::make_unexpected(cb_err);
    }
  }
  if (!results) {
    return tl::make_unexpected(results.error());
  }
  return std::make_shared<FtsIndexResults>(std::move(results.value()));
}

Result<DocPtrList> NativeExecutor::execute_ranked_tasks(
    std::vector<RecallTask> tasks, const std::vector<Segment::Ptr> &segments,
    const QueryInfo &output_info, bool descending,
    ailego::ThreadPool *pool) try {
  struct TasksCleaner {
    std::vector<RecallTask> *tasks;
    ~TasksCleaner() {
      if (tasks) tasks->clear();
    }
  } cleaner{&tasks};

  if (segments.empty() || tasks.size() != segments.size()) {
    return tl::make_unexpected(
        Status::InternalError("Invalid ranked recall plan"));
  }
  const uint32_t topn = output_info.query_topn();
  if (topn == 0) {
    return DocPtrList{};
  }

  // Single-segment fast path: inline synchronous execution, no heap merge.
  if (segments.size() == 1) {
    Result<IndexResults::Ptr> res;
    try {
      res = tasks[0]();
    } catch (const std::bad_alloc &) {
      return tl::make_unexpected(
          Status(StatusCode::RESOURCE_EXHAUSTED, std::string()));
    }
    tasks[0] = nullptr;
    if (!res) {
      return tl::make_unexpected(res.error());
    }
    if (!*res) {
      return tl::make_unexpected(
          Status::InternalError("Missing single-segment recall results"));
    }
    auto iter = (*res)->create_iterator();
    if (!iter) {
      return tl::make_unexpected(
          Status::InternalError("Missing recall result iterator"));
    }
    std::vector<int> rows;
    std::vector<float> scores;
    const size_t initial_cap = std::min<size_t>(topn, (*res)->count());
    rows.reserve(std::min<size_t>(initial_cap, 1024));
    scores.reserve(std::min<size_t>(initial_cap, 1024));
    for (uint32_t i = 0; i < topn && iter->valid(); ++i, iter->next()) {
      const auto row = iter->doc_id();
      if (row > static_cast<idx_t>(std::numeric_limits<int32_t>::max())) {
        return tl::make_unexpected(
            Status::InvalidArgument("Local row ID overflow"));
      }
      rows.push_back(static_cast<int>(row));
      scores.push_back(iter->score());
    }
    if (rows.empty()) {
      return DocPtrList{};
    }
    DocPtrList docs(rows.size());
    std::vector<Doc *> doc_ptrs(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      docs[i] = std::make_shared<Doc>();
      doc_ptrs[i] = docs[i].get();
    }
    auto s = DocMaterializer::materialize_single_segment(
        *segments[0], output_info, rows, scores.data(), doc_ptrs.data());
    if (!s.ok()) {
      return tl::make_unexpected(s);
    }
    return docs;
  }

  // Multi-segment bounded-window recall + global TopKCandidates heap.
  TopKCandidates candidates(topn, descending);
  auto status = run_bounded_recall_windows(
      tasks, pool, [&](size_t segment, IndexResults &results) -> Status {
        auto iter = results.create_iterator();
        if (!iter) {
          return Status::InvalidArgument("Missing topK result iterator");
        }
        for (uint64_t ordinal = 0; ordinal < topn && iter->valid();
             ++ordinal, iter->next()) {
          const auto row = iter->doc_id();
          if (row > static_cast<idx_t>(std::numeric_limits<int32_t>::max())) {
            return Status::InvalidArgument("Local row ID overflow");
          }
          candidates.offer(
              {segment, ordinal, static_cast<int32_t>(row), iter->score()});
        }
        return Status::OK();
      });
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }

  candidates.finish();
  const auto &winners = candidates.rows();
  if (winners.empty()) {
    return DocPtrList{};
  }

  DocPtrList docs(winners.size());
  std::vector<Doc *> doc_ptrs(winners.size());
  std::vector<RowTarget> targets;
  targets.reserve(winners.size());
  for (size_t i = 0; i < winners.size(); ++i) {
    docs[i] = std::make_shared<Doc>();
    doc_ptrs[i] = docs[i].get();
    targets.push_back(
        RowTarget{winners[i].segment, winners[i].row, winners[i].score, i});
  }
  auto ms = DocMaterializer::materialize(segments, output_info, targets, true,
                                         doc_ptrs.data());
  if (!ms.ok()) {
    return tl::make_unexpected(ms);
  }
  return docs;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::INTERNAL_ERROR, std::string{}));
} catch (const std::exception &error) {
  return tl::make_unexpected(Status::InternalError(error.what()));
} catch (...) {
  return tl::make_unexpected(
      Status::InternalError("Ranked recall execution failed"));
}

Result<DocPtrList> NativeExecutor::execute(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    QueryInfo::Ptr query_info, ailego::ThreadPool *pool) {
  if (segments.empty()) {
    return DocPtrList{};
  }
  if (!query_info) {
    return tl::make_unexpected(
        Status::InvalidArgument("query_info is null:", schema.name()));
  }

  LOG_DEBUG("Making plan for collection[%s] segments[%zu]",
            schema.name().c_str(), segments.size());

  const bool has_vector = query_info->vector_cond_info() != nullptr;
  const bool has_fts = query_info->fts_cond_info() != nullptr;

  if (!has_vector && !has_fts) {
    return ScalarScanExecutor::execute(schema, segments, query_info);
  }

  if (!pool) {
    pool = GlobalResource::Instance().query_thread_pool();
  }
  auto tasks_res =
      build_ranked_recall_tasks(schema, segments, query_info, has_vector);
  if (!tasks_res) {
    return tl::make_unexpected(tasks_res.error());
  }
  const bool descending =
      has_vector ? query_info->vector_cond_info()->is_reverse_sort() : true;
  return execute_ranked_tasks(std::move(tasks_res.value()), segments,
                              *query_info, descending, pool);
}

Result<GroupResults> NativeExecutor::execute_group_by(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    QueryInfo::Ptr query_info, ailego::ThreadPool *pool) try {
  if (segments.empty()) {
    return GroupResults{};
  }
  if (!query_info || !query_info->group_by() ||
      !query_info->vector_cond_info()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid group_by query_info"));
  }
  LOG_DEBUG("Making plan for collection[%s] segments[%zu]",
            schema.name().c_str(), segments.size());
  const uint32_t group_count = query_info->group_by()->group_count;
  const uint32_t group_topk = query_info->group_by()->group_topk;
  if (group_count == 0 || group_topk == 0) {
    return GroupResults{};
  }

  if (!pool) {
    pool = GlobalResource::Instance().query_thread_pool();
  }
  auto tasks_res =
      build_ranked_recall_tasks(schema, segments, query_info, true);
  if (!tasks_res) {
    return tl::make_unexpected(tasks_res.error());
  }
  auto tasks = std::move(tasks_res.value());
  struct TasksCleaner {
    std::vector<RecallTask> *tasks;
    ~TasksCleaner() {
      if (tasks) tasks->clear();
    }
  } cleaner{&tasks};

  const bool descending = query_info->vector_cond_info()->is_reverse_sort();
  const TopKCandidates::Better better{descending};
  std::unordered_map<std::string, std::vector<RankedDoc>> group_to_ranked;

  auto status = run_bounded_recall_windows(
      tasks, pool, [&](size_t segment, IndexResults &results) -> Status {
        auto iter = results.create_iterator();
        if (!iter) {
          return Status::InvalidArgument("Missing group_by result iterator");
        }
        for (uint64_t ordinal = 0; iter->valid(); ++ordinal, iter->next()) {
          const auto &gid = iter->group_id();
          const auto row = iter->doc_id();
          if (row > static_cast<idx_t>(std::numeric_limits<int32_t>::max())) {
            return Status::InvalidArgument("Local row ID overflow");
          }
          group_to_ranked[gid].push_back(RankedDoc{
              segment, ordinal, static_cast<int32_t>(row), iter->score()});
        }
        return Status::OK();
      });
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }

  if (group_to_ranked.empty()) {
    return GroupResults{};
  }

  struct RankedGroup {
    std::string group_id;
    std::vector<RankedDoc> docs;
  };
  std::vector<RankedGroup> groups;
  groups.reserve(group_to_ranked.size());
  for (auto &kv : group_to_ranked) {
    auto &vec = kv.second;
    if (vec.empty()) continue;
    const size_t keep = std::min<size_t>(group_topk, vec.size());
    std::partial_sort(vec.begin(), vec.begin() + keep, vec.end(), better);
    vec.resize(keep);
    groups.push_back(RankedGroup{kv.first, std::move(vec)});
  }

  auto group_better = [descending](const RankedGroup &a, const RankedGroup &b) {
    const float sa = a.docs[0].score;
    const float sb = b.docs[0].score;
    const bool a_nan = std::isnan(sa);
    const bool b_nan = std::isnan(sb);
    if (a_nan != b_nan) return !a_nan;
    if (!a_nan && sa != sb) {
      return descending ? (sa > sb) : (sa < sb);
    }
    return a.group_id < b.group_id;
  };

  const size_t keep_groups = std::min<size_t>(group_count, groups.size());
  std::partial_sort(groups.begin(), groups.begin() + keep_groups, groups.end(),
                    group_better);
  groups.resize(keep_groups);

  // Pre-size final GroupResults and materialize winning docs in-place without
  // intermediate shared_ptr<Doc> allocations or moves.
  GroupResults result;
  result.reserve(groups.size());
  size_t total_docs = 0;
  for (auto &g : groups) {
    total_docs += g.docs.size();
    GroupResult gr;
    gr.group_by_value_ = std::move(g.group_id);
    gr.docs_.resize(g.docs.size());
    result.emplace_back(std::move(gr));
  }

  std::vector<Doc *> out_doc_ptrs;
  std::vector<RowTarget> targets;
  out_doc_ptrs.reserve(total_docs);
  targets.reserve(total_docs);
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    for (size_t di = 0; di < groups[gi].docs.size(); ++di) {
      const auto &rd = groups[gi].docs[di];
      const size_t out_idx = out_doc_ptrs.size();
      out_doc_ptrs.push_back(&result[gi].docs_[di]);
      targets.push_back(RowTarget{rd.segment, rd.row, rd.score, out_idx});
    }
  }

  auto ms = DocMaterializer::materialize(segments, *query_info, targets, true,
                                         out_doc_ptrs.data());
  if (!ms.ok()) {
    return tl::make_unexpected(ms);
  }
  return result;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::INTERNAL_ERROR, std::string{}));
} catch (const std::exception &error) {
  return tl::make_unexpected(Status::InternalError(error.what()));
} catch (...) {
  return tl::make_unexpected(Status::InternalError("GroupBy execution failed"));
}

Result<std::vector<uint64_t>> NativeExecutor::execute_doc_ids(
    const CollectionSchema &schema, const std::vector<Segment::Ptr> &segments,
    QueryInfo::Ptr query_info, ailego::ThreadPool * /*pool*/) {
  if (!query_info) {
    return tl::make_unexpected(
        Status::InvalidArgument("query_info is null:", schema.name()));
  }
  if (query_info->vector_cond_info() || query_info->fts_cond_info() ||
      query_info->group_by()) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Document ID scans only support scalar filters"));
  }
  if (segments.empty()) {
    return std::vector<uint64_t>{};
  }
  return ScalarScanExecutor::execute_doc_ids(schema, segments, query_info);
}

}  // namespace zvec::sqlengine
