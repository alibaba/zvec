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
#include <memory>
#include <optional>
#include "inverted_column_indexer.h"
#include "inverted_prefix_correction.h"
#include "inverted_range_posting_reader.h"


namespace zvec {


RangeQueryPlan InvertedColumnIndexer::explain_range(const std::string &value,
                                                    CompareOp op) const {
  switch (op) {
    case CompareOp::LT:
      return plan_range(encode(value), true, false, range_cache());
    case CompareOp::LE:
      return plan_range(encode(value), true, true, range_cache());
    case CompareOp::GT:
      return plan_range(encode(value), false, false, range_cache());
    case CompareOp::GE:
      return plan_range(encode(value), false, true, range_cache());
    default:
      return {};
  }
}


RangeQueryPlan InvertedColumnIndexer::plan_range(
    const std::string &term, bool query_left, bool include_eq,
    const InvertedRangeCache *index) const {
  RangeQueryPlan plan;
  // Every candidate builds either L or its complement R. GT is the complement
  // of LE, and GE is the complement of LT, including at a repeated value.
  plan.left_inclusive = query_left ? include_eq : !include_eq;
  if (!index) {
    const bool complement = range_covers_most_values(
        term, query_left ? CompareOp::LT : CompareOp::GT);
    const bool build_left = query_left != complement;
    plan.path =
        build_left ? RangeQueryPath::ScanLeft : RangeQueryPath::ScanRight;
    plan.flip = complement;
    return plan;
  }

  const auto &buckets = index->buckets;
  const auto matches_left = [&](const std::string &value) {
    return cmp_lt(value.data(), value.size(), term.data(), term.size(),
                  plan.left_inclusive);
  };
  // [0,left_end) consists of complete left buckets; [right_begin,n) of
  // complete right buckets. At most one bucket needs exact term processing.
  const size_t left_end =
      std::partition_point(buckets.begin(), buckets.end(),
                           [&](const InvertedRangeCache::Bucket &bucket) {
                             return matches_left(bucket.end);
                           }) -
      buckets.begin();
  const size_t right_begin =
      std::partition_point(buckets.begin(), buckets.end(),
                           [&](const InvertedRangeCache::Bucket &bucket) {
                             return matches_left(bucket.begin);
                           }) -
      buckets.begin();
  const size_t boundary = left_end < right_begin ? left_end : SIZE_MAX;
  // A range bitmap does not tell us how many distinct point postings lie on
  // either side of a boundary. Even a small change in the number of complete
  // buckets can otherwise select thousands more point seeks/merges. Preserve
  // the existing physical boundary side for the fallback plan, except at exact
  // endpoints below.
  const bool legacy_build_left =
      query_left != range_covers_most_values(
                        term, query_left ? CompareOp::LT : CompareOp::GT);
  const bool single_left = boundary != SIZE_MAX && plan.left_inclusive &&
                           term == buckets[boundary].begin;
  const bool single_right = boundary != SIZE_MAX && !plan.left_inclusive &&
                            term == buckets[boundary].end;
  const auto boundary_side_allowed = [&](const RangeQueryPlan &candidate) {
    const bool builds_left_boundary =
        candidate.path == RangeQueryPath::ScanLeft ||
        candidate.path == RangeQueryPath::PrefixAdd;
    return boundary == SIZE_MAX || builds_left_boundary == legacy_build_left ||
           (builds_left_boundary ? single_left : single_right);
  };
  const auto sum_work = [&](size_t begin, size_t end) {
    return (end ? buckets[end - 1].cumulative_decode_work : 0) -
           (begin ? buckets[begin - 1].cumulative_decode_work : 0);
  };
  // This is a deterministic byte-work proxy, not a calibrated latency model.
  // A boundary is conservatively charged as its complete source bucket; using
  // zero would spuriously favor scanning a bucket containing a large term.
  const uint64_t boundary_work =
      boundary != SIZE_MAX ? sum_work(boundary, boundary + 1) : 0;
  const uint64_t doc_id_domain = static_cast<uint64_t>(max_id_.load()) + 1;
  const bool covers_full_domain = index->total_cardinality == doc_id_domain;
  const uint64_t flip_bytes = ((doc_id_domain + 63) / 64) * sizeof(uint64_t);
  auto make_plan = [&](RangeQueryPath path, size_t begin, size_t end,
                       size_t prefix_index, bool flip) {
    RangeQueryPlan candidate;
    candidate.path = path;
    candidate.prefix_index = prefix_index;
    candidate.range_begin = begin;
    candidate.range_end = end;
    candidate.boundary_bucket = boundary;
    candidate.left_inclusive = plan.left_inclusive;
    candidate.flip = flip;
    const uint64_t bucket_work = sum_work(begin, end);
    candidate.estimated_work = bucket_work + boundary_work;
    if (prefix_index == SIZE_MAX && boundary == SIZE_MAX && end > begin) {
      const auto cardinality =
          (end ? buckets[end - 1].cumulative_cardinality : 0) -
          (begin ? buckets[begin - 1].cumulative_cardinality : 0);
      const uint64_t containers = index->prefixes.front().container_count;
      // Below Roaring's lazy array threshold, a short sequence of unions can
      // stay sparse and avoid allocating/scanning dense temporary containers.
      // Only complete buckets are eligible: an unmeasured TERM boundary may
      // add many more unions than the full-bucket count suggests.
      candidate.sparse_union =
          cardinality <= containers * 1024 &&
          cardinality * (end - begin + 1) < containers * 8192;
    }
    if (prefix_index != SIZE_MAX) {
      candidate.estimated_work += index->prefixes[prefix_index].copy_bytes;
      candidate.estimated_work +=
          index->prefixes[prefix_index].container_count *
          InvertedRangeCache::kContainerSetupWork;
    }
    if (flip) {
      uint64_t complement_work = flip_bytes;
      if (covers_full_domain && prefix_index == SIZE_MAX &&
          boundary == SIZE_MAX) {
        // Roaring creates full runs for absent containers. Use the scanned
        // bucket work as a proxy for flipping occupied containers.
        constexpr uint64_t kDocIdsPerContainer = uint64_t{1} << 16;
        const uint64_t containers =
            (doc_id_domain + kDocIdsPerContainer - 1) / kDocIdsPerContainer;
        complement_work = std::min(
            flip_bytes,
            containers * InvertedRangeCache::kContainerSetupWork + bucket_work);
      } else if (covers_full_domain && prefix_index != SIZE_MAX &&
                 index->prefixes[prefix_index].runs_only) {
        // A run-only prefix with no NULLs can remain compact through the
        // complement. Charge the prefix and correction payload.
        complement_work =
            std::min(flip_bytes, index->prefixes[prefix_index].copy_bytes +
                                     bucket_work + boundary_work);
      }
      candidate.estimated_work += complement_work;
    }
    return candidate;
  };

  // Start from direct execution. Equal-cost ties prefer no final flip and no
  // subtraction; the proxy intentionally does not assign fitted weights.
  const bool initial_build_left =
      boundary == SIZE_MAX ? query_left : legacy_build_left;
  plan = initial_build_left ? make_plan(RangeQueryPath::ScanLeft, 0, left_end,
                                        SIZE_MAX, !query_left)
                            : make_plan(RangeQueryPath::ScanRight, right_begin,
                                        buckets.size(), SIZE_MAX, query_left);
  // For an interior term, only plans walking the same boundary side as the
  // original scan are eligible. At the ends there may be no such prefix.
  if (boundary != SIZE_MAX && !single_left && !single_right &&
      (legacy_build_left ? index->prefixes.front().end_bucket > left_end
                         : index->prefixes.back().end_bucket < right_begin)) {
    return plan;
  }
  auto consider = [&](RangeQueryPlan candidate) {
    if (!boundary_side_allowed(candidate)) {
      return;
    }
    const auto penalty = [](const RangeQueryPlan &p) {
      return static_cast<unsigned>(p.flip) +
             static_cast<unsigned>(p.path == RangeQueryPath::PrefixSubtract);
    };
    if (candidate.estimated_work < plan.estimated_work ||
        (candidate.estimated_work == plan.estimated_work &&
         penalty(candidate) < penalty(plan))) {
      plan = candidate;
    }
  };
  consider(
      make_plan(RangeQueryPath::ScanLeft, 0, left_end, SIZE_MAX, !query_left));
  consider(make_plan(RangeQueryPath::ScanRight, right_begin, buckets.size(),
                     SIZE_MAX, query_left));

  // Try the closest prefixes first. Farther prefixes can still win when
  // they are cheaper to copy, until the correction alone exceeds the best plan.
  for (size_t i = index->prefixes.size(); i > 0; --i) {
    const size_t end = index->prefixes[i - 1].end_bucket;
    if (end > left_end) {
      continue;
    }
    if (sum_work(end, left_end) + boundary_work > plan.estimated_work) {
      break;
    }
    consider(make_plan(RangeQueryPath::PrefixAdd, end, left_end, i - 1,
                       !query_left));
  }
  for (size_t i = 0; i < index->prefixes.size(); ++i) {
    const size_t end = index->prefixes[i].end_bucket;
    if (end < right_begin) {
      continue;
    }
    if (sum_work(right_begin, end) + boundary_work > plan.estimated_work) {
      break;
    }
    consider(make_plan(RangeQueryPath::PrefixSubtract, right_begin, end, i,
                       !query_left));
  }

  if (boundary != SIZE_MAX && plan.path == RangeQueryPath::PrefixAdd) {
    // A later prefix can use fewer buckets when it drops the entire boundary
    // bucket and adds back the matching TERMS, just as the additive plan does.
    const size_t add_buckets = plan.range_end - plan.range_begin;
    for (size_t i = 0; i < index->prefixes.size(); ++i) {
      const size_t end = index->prefixes[i].end_bucket;
      if (end < right_begin) {
        continue;
      }
      if (end - boundary >= add_buckets) {
        break;
      }
      auto candidate = make_plan(RangeQueryPath::PrefixSubtractAddBoundary,
                                 boundary, end, i, plan.flip);
      const auto &prefix = index->prefixes[i];
      if (candidate.estimated_work < plan.estimated_work &&
          (prefix.batch_subtractable || prefix.runs_only)) {
        plan = candidate;
      }
    }
  }
  return plan;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::execute_range_plan(
    const std::string &term, const RangeQueryPlan &plan,
    const InvertedRangeCache *index) const {
  const bool scan_left = plan.path == RangeQueryPath::ScanLeft;
  bool scan_partial_bucket = false;
  if (index && plan.prefix_index == SIZE_MAX &&
      plan.boundary_bucket != SIZE_MAX) {
    const auto &bucket = index->buckets[plan.boundary_bucket];
    const bool single_term = scan_left
                                 ? plan.left_inclusive && term == bucket.begin
                                 : !plan.left_inclusive && term == bucket.end;
    scan_partial_bucket = !single_term;
  }

  // The traditional scan already walks both iterators to a partial boundary.
  // Keep using it when the planner did not find a cheaper prefix.
  if (!index || scan_partial_bucket) {
    auto result = scan_left ? get_bitmap_lt_raw(term, plan.left_inclusive)
                            : get_bitmap_gt_raw(term, !plan.left_inclusive);
    if (result && plan.flip) {
      result = flip_bitmap(result.value());
    }
    return result;
  }

  const bool subtract_terms = plan.path == RangeQueryPath::PrefixSubtract;
  const bool subtract_ranges =
      subtract_terms || plan.path == RangeQueryPath::PrefixSubtractAddBoundary;
  const bool use_prefix = plan.prefix_index != SIZE_MAX;
  InvertedRangeCache::BitmapPtr bitmap(
      use_prefix
          ? roaring_bitmap_copy(index->prefixes[plan.prefix_index].bitmap.get())
          : roaring_bitmap_create());
  if (!bitmap) {
    return tl::make_unexpected(Status::InternalError());
  }
  std::optional<InvertedPrefixCorrection> correction;
  if (subtract_ranges && plan.range_end - plan.range_begin > 1 &&
      index->prefixes[plan.prefix_index].batch_subtractable) {
    correction.emplace(bitmap.get());
  }
  bool needs_repair = false;
  InvertedRangePostingReader reader;
  auto merge = [&](const rocksdb::Slice &value, bool subtract) {
    if (correction) {
      if (correction->merge(value.data(), value.size(), subtract)) {
        return Status::OK();
      }
      if (!correction->finish()) {
        return Status::InternalError();
      }
      correction.reset();
    }
    if (use_prefix && needs_repair && !value.empty() && value[0] != 0) {
      // Point additions require repaired bitset cardinalities.
      roaring_bitmap_repair_after_lazy(bitmap.get());
      needs_repair = false;
    }
    const auto status =
        use_prefix
            ? reader.merge(value.data(), value.size(), bitmap.get(), subtract)
            : InvertedIndexCodec::merge_or(value.data(), value.size(), true,
                                           bitmap.get(), !plan.sparse_union);
    if (status.ok() && !subtract && value[0] == 0) {
      needs_repair = true;
    }
    return status;
  };

  if (plan.range_begin < plan.range_end) {
    std::unique_ptr<rocksdb::Iterator> ranges(
        ctx_.db_->NewIterator(ctx_.read_opts_, cf_ranges_));
    ranges->Seek(index->buckets[plan.range_begin].key);
    for (size_t i = plan.range_begin; i < plan.range_end; ++i) {
      if (!ranges->Valid() || ranges->key() != index->buckets[i].key) {
        return tl::make_unexpected(Status::InternalError());
      }
      const auto value = ranges->value();
      auto status = merge(value, subtract_ranges);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
      ranges->Next();
    }
    if (!ranges->status().ok()) {
      return tl::make_unexpected(Status::InternalError());
    }
  }

  if (plan.boundary_bucket != SIZE_MAX) {
    const auto &bucket = index->buckets[plan.boundary_bucket];
    const bool boundary_left =
        plan.path != RangeQueryPath::ScanRight && !subtract_terms;
    const bool single_term = boundary_left
                                 ? plan.left_inclusive && term == bucket.begin
                                 : !plan.left_inclusive && term == bucket.end;
    if (single_term) {
      std::string value;
      const auto read_status =
          ctx_.db_->Get(ctx_.read_opts_, cf_terms_, term, &value);
      if (!read_status.ok()) {
        return tl::make_unexpected(Status::InternalError());
      }
      const auto status = merge(rocksdb::Slice(value), subtract_terms);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
    } else {
      std::unique_ptr<rocksdb::Iterator> terms(
          ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_));
      if (boundary_left) {
        terms->Seek(bucket.begin);
      } else {
        terms->Seek(term);
        if (plan.left_inclusive && terms->Valid() && terms->key() == term) {
          terms->Next();
        }
      }
      while (terms->Valid()) {
        const auto key = terms->key();
        if (cmp(key.data(), key.size(), bucket.end.data(), bucket.end.size()) >
                0 ||
            (boundary_left && !cmp_lt(key.data(), key.size(), term.data(),
                                      term.size(), plan.left_inclusive))) {
          break;
        }
        auto status = merge(terms->value(), subtract_terms);
        if (!status.ok()) {
          return tl::make_unexpected(status);
        }
        terms->Next();
      }
      if (!terms->status().ok()) {
        return tl::make_unexpected(Status::InternalError());
      }
    }
  }

  if (correction && !correction->finish()) {
    return tl::make_unexpected(Status::InternalError());
  }
  // An exact cached boundary needs only a bitmap copy. Repair cardinality
  // only when lazy OR was used.
  if (needs_repair) {
    roaring_bitmap_repair_after_lazy(bitmap.get());
  }
  if (plan.flip) {
    flip_bitmap(bitmap.get());
  }
  return bitmap.release();
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::search_range(
    const std::string &term, bool query_left, bool include_eq) const {
  const auto *cache = range_cache();
  return execute_range_plan(
      term, plan_range(term, query_left, include_eq, cache), cache);
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_lt(
    const std::string &term, bool include_eq) const {
  if (field_.element_data_type() == DataType::BOOL) {
    return tl::make_unexpected(Status::InternalError());
  }
  return search_range(term, true, include_eq);
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_gt(
    const std::string &term, bool include_eq) const {
  if (field_.element_data_type() == DataType::BOOL) {
    return tl::make_unexpected(Status::InternalError());
  }
  return search_range(term, false, include_eq);
}


}  // namespace zvec
