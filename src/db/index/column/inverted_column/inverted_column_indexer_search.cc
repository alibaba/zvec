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
#include <ailego/pattern/defer.h>
#include <zvec/ailego/pattern/expected.hpp>
#include "inverted_codec.h"
#include "inverted_column_indexer.h"
#include "inverted_prefix_correction.h"
#include "inverted_range_posting_reader.h"


namespace zvec {


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_eq(
    const std::string &term) const {
  PinnableSlice bitmap_slice;
  auto s = ctx_.db_->Get(ctx_.read_opts_, cf_terms_, term, &bitmap_slice);
  if (!s.ok()) {
    if (s.code() == rocksdb::Status::kNotFound) {
      return nullptr;
    }
    LOG_ERROR(
        "Failed to retrieve data for term[%s] from %s, code[%d], reason[%s]",
        term.c_str(), id().c_str(), s.code(), s.ToString().c_str());
    return tl::make_unexpected(Status::InternalError());
  }

  roaring_bitmap_t *bitmap{nullptr};
  Status status = InvertedIndexCodec::Deserialize(bitmap_slice.data(),
                                                  bitmap_slice.size(), &bitmap);
  if (status.ok()) {
    return bitmap;
  } else {
    LOG_ERROR(
        "Failed to deserialize bitmap for term[%s] from %s, bitmap size[%zu]",
        term.c_str(), id().c_str(), bitmap_slice.size());
    return tl::make_unexpected(Status::InternalError());
  }
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_contain(
    const std::vector<std::string> &terms, bool is_any) const {
  if (terms.empty()) {
    LOG_ERROR("Terms is empty");
    return tl::make_unexpected(Status::InvalidArgument());
  }

  // Shall we sort the terms here? Does it make any difference in performance?
  std::vector<Slice> slice_terms(terms.begin(), terms.end());
  std::vector<PinnableSlice> bitmap_slices;
  bitmap_slices.resize(terms.size());
  std::vector<rocksdb::Status> statuses;
  statuses.resize(terms.size());
  ctx_.db_->MultiGet(ctx_.read_opts_, cf_terms_, slice_terms.size(),
                     slice_terms.data(), bitmap_slices.data(), statuses.data(),
                     false);

  roaring_bitmap_t *bitmap{nullptr};
  Status s = Status::OK();
  AILEGO_DEFER([&]() {
    if (!s.ok() && bitmap) {
      roaring_bitmap_free(bitmap);
    }
  });

  auto init_or_merge_at_i = [&](size_t i) {
    if (bitmap == nullptr) {
      s = InvertedIndexCodec::Deserialize(bitmap_slices[i].data(),
                                          bitmap_slices[i].size(), &bitmap);
      if (!s.ok()) {
        LOG_ERROR("Failed to deserialize bitmap for term[%s] from %s",
                  terms[i].c_str(), id().c_str());
      }
      return;
    }

    if (is_any) {
      s = InvertedIndexCodec::merge_or(bitmap_slices[i].data(),
                                       bitmap_slices[i].size(), true, bitmap);
    } else {
      s = InvertedIndexCodec::merge_and(bitmap_slices[i].data(),
                                        bitmap_slices[i].size(), bitmap);
    }
    if (!s.ok()) {
      LOG_ERROR("Failed to merge bitmap for term[%s] from %s", terms[i].c_str(),
                id().c_str());
    }
  };

  for (size_t i = 0; i < terms.size(); i++) {
    if (statuses[i].ok()) {
      init_or_merge_at_i(i);
      if (!s.ok()) {
        return tl::make_unexpected(s);
      }
    } else if (statuses[i].code() == rocksdb::Status::kNotFound) {
      if (!is_any) {  // For contain_all, if any term is not found, return empty
        s = Status::NotFound();
        return nullptr;
      }
    } else {
      LOG_ERROR(
          "Failed to retrieve data for term[%s] from %s, code[%d], reason[%s]",
          terms[i].c_str(), id().c_str(), statuses[i].code(),
          statuses[i].ToString().c_str());
      s = Status::InternalError();
      return tl::make_unexpected(s);
    }
  }

  if (is_any && bitmap) {
    roaring_bitmap_repair_after_lazy(bitmap);
  }
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_ne(
    const std::string &term) const {
  if (is_sealed()) {
    auto ret = get_bitmap_eq(term);
    if (ret) {
      ret = flip_bitmap(ret.value());
    } else {
      LOG_ERROR("Failed to retrieve bitmap for term[%s] from %s", term.c_str(),
                id().c_str());
    }
    return ret;
  } else {
    roaring_bitmap_t *bitmap = roaring_bitmap_create();
    if (!bitmap) {
      LOG_ERROR("Failed to create bitmap");
      return tl::make_unexpected(Status::InternalError());
    }
    auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_);
    AILEGO_DEFER([&]() { delete iter; });
    Status s;
    iter->SeekToFirst();
    while (iter->Valid()) {
      if (iter->key() == term) {
        iter->Next();
        continue;
      }
      s = InvertedIndexCodec::merge_or(iter->value().data(),
                                       iter->value().size(), true, bitmap);
      if (s.ok()) {
        iter->Next();
      } else {
        roaring_bitmap_free(bitmap);
        LOG_ERROR("Failed to merge bitmap from %s", id().c_str());
        return tl::make_unexpected(s);
      }
    }
    roaring_bitmap_repair_after_lazy(bitmap);
    return bitmap;
  }
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_not_contain(
    const std::vector<std::string> &terms, bool is_any) const {
  if (terms.empty()) {
    LOG_ERROR("Terms is empty");
    return tl::make_unexpected(Status::InvalidArgument());
  }

  auto non_null_result = get_bitmap_non_null();
  if (!non_null_result) {
    return non_null_result;
  }
  auto *non_null_bitmap = non_null_result.value();
  AILEGO_DEFER([&]() {
    if (non_null_bitmap) {
      roaring_bitmap_free(non_null_bitmap);
    }
  });

  auto ret = get_bitmap_contain(terms, is_any);
  if (ret) {
    if (ret.value() == nullptr) {
      ret = roaring_bitmap_create();
    }
    roaring_bitmap_flip_inplace(ret.value(), 0, max_id_ + 1);
  } else {
    LOG_ERROR("Failed to retrieve bitmap[%s] from %s, term size[%zu]",
              is_any ? "contain_any" : "contain_all", id().c_str(),
              terms.size());
    return ret;
  }

  roaring_bitmap_and_inplace(ret.value(), non_null_bitmap);
  return ret;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::search_range(
    const std::string &term, CompareOp op) const {
  if (field_.element_data_type() == DataType::BOOL) {
    LOG_ERROR("Bool type is not supported for range query");
    return tl::make_unexpected(Status::InternalError());
  }
  const auto *cache = range_cache();
  const auto plan = plan_range(term, op, cache);
  return execute_range_plan(term, plan, cache);
}


RangeQueryPlan InvertedColumnIndexer::plan_range(
    const std::string &term, CompareOp op,
    const InvertedRangeCache *index) const {
  const bool query_left = op == CompareOp::LT || op == CompareOp::LE;
  const bool include_eq = op == CompareOp::LE || op == CompareOp::GE;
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
    auto result = scan_left ? scan_bitmap_lt(term, plan.left_inclusive)
                            : scan_bitmap_gt(term, !plan.left_inclusive);
    if (!result || !plan.flip) {
      return result;
    }
    return flip_bitmap(result.value());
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
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "Failed to allocate range query bitmap"));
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
      if (auto status = correction->finish(); !status.ok()) {
        return status;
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
    if (!status.ok()) {
      return status;
    }
    if (!subtract && value[0] == 0) {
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
        const auto read_status = ranges->status();
        return tl::make_unexpected(
            Status::InternalError("Failed to find expected range bucket: ",
                                  read_status.ok() ? "unexpected end or key"
                                                   : read_status.ToString()));
      }
      const auto value = ranges->value();
      auto status = merge(value, subtract_ranges);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
      ranges->Next();
    }
    if (auto read_status = ranges->status(); !read_status.ok()) {
      return tl::make_unexpected(Status::InternalError(
          "Failed to read range buckets: ", read_status.ToString()));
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
        return tl::make_unexpected(Status::InternalError(
            "Failed to read range boundary term: ", read_status.ToString()));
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
      if (auto read_status = terms->status(); !read_status.ok()) {
        return tl::make_unexpected(Status::InternalError(
            "Failed to read range boundary terms: ", read_status.ToString()));
      }
    }
  }

  if (correction) {
    if (auto status = correction->finish(); !status.ok()) {
      return tl::make_unexpected(status);
    }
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


Result<roaring_bitmap_t *> InvertedColumnIndexer::scan_bitmap_lt(
    const std::string &term, bool include_eq) const {
  Status s = Status::OK();
  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "Failed to allocate range scan bitmap"));
  }
  AILEGO_DEFER([&]() {
    if (!s.ok()) {
      roaring_bitmap_free(bitmap);
    }
  });

  rocksdb::Iterator *iter_point, *iter_range;
  iter_point = ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_);
  iter_point->SeekToFirst();
  AILEGO_DEFER([&]() { delete iter_point; });
  if (auto read_status = iter_point->status(); !read_status.ok()) {
    s = Status::InternalError("Failed to seek to the first term: ",
                              read_status.ToString());
    return tl::make_unexpected(s);
  }
  if (is_sealed() && cf_ranges_) {
    iter_range = ctx_.db_->NewIterator(ctx_.read_opts_, cf_ranges_);
    iter_range->SeekToFirst();
  } else {
    iter_range = nullptr;
  }
  AILEGO_DEFER([&]() {
    if (iter_range) {
      delete iter_range;
    }
  });

  bool lt;  // True if the current range or term is "less than" the search term

  // Process pre-aggregated range entries and merge matching bitmaps
  if (iter_range) {
    const bool has_ranges = iter_range->Valid();
    std::optional<std::string> point_seek_start_pos;
    // 1. Merge ranges where the end boundary is less than the search term
    while (iter_range->Valid()) {
      char *range_begin, *range_end;
      size_t range_begin_key_size, range_end_key_size;
      InvertedIndexCodec::decode_range_key(
          iter_range->key().data(), iter_range->key().size(), &range_begin,
          &range_begin_key_size, &range_end, &range_end_key_size);
      lt = cmp_lt(range_end, range_end_key_size, term.data(), term.length(),
                  include_eq);
      if (!lt) {
        point_seek_start_pos.emplace(range_begin, range_begin_key_size);
        break;
      }
      s = InvertedIndexCodec::merge_or(
          iter_range->value().data(), iter_range->value().size(), true, bitmap);
      if (!s.ok()) {
        LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
        return tl::make_unexpected(s);
      }
      iter_range->Next();
    }
    if (auto read_status = iter_range->status(); !read_status.ok()) {
      s = Status::InternalError("Failed to read range buckets: ",
                                read_status.ToString());
      return tl::make_unexpected(s);
    }
    // 2. Change the start position of the point iterator
    if (point_seek_start_pos) {
      iter_point->Seek(*point_seek_start_pos);
      if (iter_point->Valid() && iter_point->key() != *point_seek_start_pos) {
        LOG_ERROR(
            "Failed to initialize the point iterator, seek_pos[%s], "
            "first_key_found[%s], term[%s]",
            (*point_seek_start_pos).c_str(),
            iter_point->key().ToStringView().data(), term.c_str());
        s = Status::InternalError();
        return tl::make_unexpected(s);
      }
    } else if (has_ranges) {
      iter_point->SeekToLast();
    }
  }

  // Process individual point entries
  while (iter_point->Valid()) {
    lt = cmp_lt(iter_point->key().data(), iter_point->key().size(), term.data(),
                term.size(), include_eq);
    if (!lt) {
      break;
    }
    s = InvertedIndexCodec::merge_or(iter_point->value().data(),
                                     iter_point->value().size(), true, bitmap);
    if (!s.ok()) {
      LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
    iter_point->Next();
  }

  if (auto read_status = iter_point->status(); !read_status.ok()) {
    s = Status::InternalError("Failed to read range terms: ",
                              read_status.ToString());
    return tl::make_unexpected(s);
  }
  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::scan_bitmap_gt(
    const std::string &term, bool include_eq) const {
  Status s = Status::OK();
  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                      "Failed to allocate range scan bitmap"));
  }
  AILEGO_DEFER([&]() {
    if (!s.ok()) {
      roaring_bitmap_free(bitmap);
    }
  });

  rocksdb::Iterator *iter_point, *iter_range;
  iter_point = ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_);
  AILEGO_DEFER([&]() { delete iter_point; });
  if (is_sealed() && cf_ranges_) {
    iter_range = ctx_.db_->NewIterator(ctx_.read_opts_, cf_ranges_);
  } else {
    iter_range = nullptr;
  }
  AILEGO_DEFER([&]() {
    if (iter_range) {
      delete iter_range;
    }
  });

  std::optional<std::string> point_seek_end_pos;

  // Process pre-aggregated range entries and merge matching bitmaps
  if (iter_range) {
    // 1. Seek to the first range entry that is greater than the search term
    iter_range->Seek(term);
    if (iter_range->Valid()) {
      char *range_begin, *range_end;
      size_t range_begin_key_size, range_end_key_size;
      InvertedIndexCodec::decode_range_key(
          iter_range->key().data(), iter_range->key().size(), &range_begin,
          &range_begin_key_size, &range_end, &range_end_key_size);
      int ret =
          cmp(range_begin, range_begin_key_size, term.data(), term.size());
      if (ret == 0 && !include_eq) {
        iter_range->Next();
        if (iter_range->Valid()) {
          InvertedIndexCodec::decode_range_key(
              iter_range->key().data(), iter_range->key().size(), &range_begin,
              &range_begin_key_size, &range_end, &range_end_key_size);
          point_seek_end_pos.emplace(range_begin, range_begin_key_size);
        }
      } else {
        point_seek_end_pos.emplace(range_begin, range_begin_key_size);
      }
    }
    // 2. Merge ranges where the begin boundary is greater than the search term
    while (iter_range->Valid()) {
      s = InvertedIndexCodec::merge_or(
          iter_range->value().data(), iter_range->value().size(), true, bitmap);
      if (!s.ok()) {
        LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
        return tl::make_unexpected(s);
      }
      iter_range->Next();
    }
    if (auto read_status = iter_range->status(); !read_status.ok()) {
      s = Status::InternalError("Failed to read range buckets: ",
                                read_status.ToString());
      return tl::make_unexpected(s);
    }
  }

  // Process individual point entries
  iter_point->Seek(term);
  if (!include_eq) {
    if (iter_point->Valid() && iter_point->key() == term) {
      iter_point->Next();
    }
  }
  while (iter_point->Valid()) {
    if (point_seek_end_pos &&
        cmp(iter_point->key().data(), iter_point->key().size(),
            (*point_seek_end_pos).data(), (*point_seek_end_pos).size()) >= 0) {
      break;
    }
    s = InvertedIndexCodec::merge_or(iter_point->value().data(),
                                     iter_point->value().size(), true, bitmap);
    if (!s.ok()) {
      LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
    iter_point->Next();
  }

  if (auto read_status = iter_point->status(); !read_status.ok()) {
    s = Status::InternalError("Failed to read range terms: ",
                              read_status.ToString());
    return tl::make_unexpected(s);
  }
  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_array_len_eq(
    uint32_t len) const {
  std::string encoded_len = InvertedIndexCodec::Encode(
      std::string((char *)&len, sizeof(uint32_t)), DataType::UINT32);

  PinnableSlice bitmap_slice;
  auto rs =
      ctx_.db_->Get(ctx_.read_opts_, cf_array_len_, encoded_len, &bitmap_slice);
  if (!rs.ok()) {
    if (rs.code() == rocksdb::Status::kNotFound) {
      return nullptr;
    }
    LOG_ERROR(
        "Failed to retrieve data for len[%u] from %s, code[%d], reason[%s]",
        len, id().c_str(), rs.code(), rs.ToString().c_str());
    return tl::make_unexpected(Status::InternalError());
  }

  roaring_bitmap_t *bitmap{nullptr};
  Status status = InvertedIndexCodec::Deserialize(bitmap_slice.data(),
                                                  bitmap_slice.size(), &bitmap);
  if (status.ok()) {
    return bitmap;
  } else {
    LOG_ERROR(
        "Failed to deserialize bitmap for len[%u] from %s, bitmap size[%zu]",
        len, id().c_str(), bitmap_slice.size());
    return tl::make_unexpected(Status::InternalError());
  }
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_array_len_ne(
    uint32_t len) const {
  std::string encoded_len = InvertedIndexCodec::Encode(
      std::string((char *)&len, sizeof(uint32_t)), DataType::UINT32);

  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status::InternalError());
  }
  auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_array_len_);
  AILEGO_DEFER([&]() { delete iter; });
  Status s;
  iter->SeekToFirst();
  while (iter->Valid()) {
    if (iter->key() == encoded_len) {
      iter->Next();
      continue;
    }
    s = InvertedIndexCodec::merge_or(iter->value().data(), iter->value().size(),
                                     true, bitmap);
    if (s.ok()) {
      iter->Next();
    } else {
      roaring_bitmap_free(bitmap);
      LOG_ERROR("Failed to merge bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
  }
  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_array_len_lt(
    uint32_t len, bool include_eq) const {
  std::string encoded_len = InvertedIndexCodec::Encode(
      std::string((char *)&len, sizeof(uint32_t)), DataType::UINT32);

  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status::InternalError());
  }
  auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_array_len_);
  AILEGO_DEFER([&]() { delete iter; });
  Status s;
  iter->SeekToFirst();
  while (iter->Valid()) {
    bool lt = cmp_lt(iter->key().data(), iter->key().size(), encoded_len.data(),
                     encoded_len.size(), include_eq);
    if (!lt) {
      break;
    }
    s = InvertedIndexCodec::merge_or(iter->value().data(), iter->value().size(),
                                     true, bitmap);
    if (s.ok()) {
      iter->Next();
    } else {
      roaring_bitmap_free(bitmap);
      LOG_ERROR("Failed to merge bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
  }
  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_array_len_gt(
    uint32_t len, bool include_eq) const {
  std::string encoded_len = InvertedIndexCodec::Encode(
      std::string((char *)&len, sizeof(uint32_t)), DataType::UINT32);

  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status::InternalError());
  }
  auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_array_len_);
  AILEGO_DEFER([&]() { delete iter; });
  Status s;
  iter->Seek(encoded_len);
  if (!include_eq) {
    if (iter->Valid() && iter->key() == encoded_len) {
      iter->Next();
    }
  }
  while (iter->Valid()) {
    s = InvertedIndexCodec::merge_or(iter->value().data(), iter->value().size(),
                                     true, bitmap);
    if (s.ok()) {
      iter->Next();
    } else {
      roaring_bitmap_free(bitmap);
      LOG_ERROR("Failed to merge bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
  }
  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_like(
    std::string term) const {
  // convert to `is not null` if `%` is the only character
  if (term == "%") {
    return get_bitmap_non_null();
  }
  size_t percent_loc = std::string::npos;
  size_t size = 0;
  int percent_count = 0;
  // unescape \% and \_, detect % location
  for (size_t i = 0; i < term.size(); i++) {
    if (term[i] == '\\') {
      i++;
      if (i < term.size()) {
        term[size++] = term[i];
      }
      continue;
    }
    if (term[i] == '%') {
      percent_loc = size;
      percent_count += 1;
    }
    term[size++] = term[i];
  }
  term.resize(size);
  // convert to `=` filter if no percent
  if (percent_count == 0) {
    return get_bitmap_eq(term);
  } else if (percent_count != 1) {
    return tl::make_unexpected(Status::InvalidArgument(
        "like should have exactly one percent, unescaped:", term));
  }
  if (percent_loc == 0) {
    return get_bitmap_suffix(term.substr(1));
  } else if (percent_loc == size - 1) {
    return get_bitmap_prefix(term.substr(0, percent_loc));
  } else {
    std::string prefix = term.substr(0, percent_loc);
    std::string suffix = term.substr(percent_loc + 1, size - percent_loc - 1);
    return get_bitmap_prefix(prefix, suffix);
  }
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_prefix(
    const std::string &term, const std::string &suffix) const {
  auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_);
  AILEGO_DEFER([&]() { delete iter; });

  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status::InternalError());
  }

  Status s;
  iter->Seek(term);
  while (iter->Valid()) {
    if (!has_prefix(iter->key().data(), iter->key().size(), term.data(),
                    term.size())) {
      break;
    }
    // Validate both literals on the same term; LIKE cannot overlap them.
    if (!suffix.empty() &&
        (iter->key().size() < term.size() + suffix.size() ||
         memcmp(iter->key().data() + iter->key().size() - suffix.size(),
                suffix.data(), suffix.size()) != 0)) {
      iter->Next();
      continue;
    }
    s = InvertedIndexCodec::merge_or(iter->value().data(), iter->value().size(),
                                     true, bitmap);
    if (!s.ok()) {
      roaring_bitmap_free(bitmap);
      LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
    iter->Next();
  }

  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_suffix(
    const std::string &term) const {
  if (!cf_reversed_terms_) {
    LOG_ERROR("%s doesn't support suffix matching", id().c_str());
    return tl::make_unexpected(Status::PermissionDenied());
  }

  auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf_reversed_terms_);
  AILEGO_DEFER([&]() { delete iter; });

  roaring_bitmap_t *bitmap = roaring_bitmap_create();
  if (!bitmap) {
    LOG_ERROR("Failed to create bitmap");
    return tl::make_unexpected(Status::InternalError());
  }

  Status s;
  auto reversed_term = encode_reversed(term);
  iter->Seek(reversed_term);
  while (iter->Valid()) {
    if (!has_prefix(iter->key().data(), iter->key().size(),
                    reversed_term.data(), reversed_term.size())) {
      break;
    }
    s = InvertedIndexCodec::merge_or(iter->value().data(), iter->value().size(),
                                     true, bitmap);
    if (!s.ok()) {
      roaring_bitmap_free(bitmap);
      LOG_ERROR("Failed to merge range bitmap from %s", id().c_str());
      return tl::make_unexpected(s);
    }
    iter->Next();
  }

  roaring_bitmap_repair_after_lazy(bitmap);
  return bitmap;
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_null() const {
  return null_bitmap_.copy();
}


Result<roaring_bitmap_t *> InvertedColumnIndexer::get_bitmap_non_null() const {
  if (is_sealed()) {
    roaring_bitmap_t *bitmap = null_bitmap_.copy();
    roaring_bitmap_flip_inplace(bitmap, 0, max_id_ + 1);
    return bitmap;
  } else {
    Status s = Status::OK();
    // Empty arrays have a length entry but no term entries.
    auto *cf = field_.is_array_type() ? cf_array_len_ : cf_terms_;
    auto iter = ctx_.db_->NewIterator(ctx_.read_opts_, cf);
    AILEGO_DEFER([&]() { delete iter; });
    roaring_bitmap_t *bitmap = roaring_bitmap_create();
    if (!bitmap) {
      LOG_ERROR("Failed to create bitmap");
      return tl::make_unexpected(Status::InternalError());
    }
    iter->SeekToFirst();
    while (iter->Valid()) {
      s = InvertedIndexCodec::merge_or(iter->value().data(),
                                       iter->value().size(), true, bitmap);
      if (s.ok()) {
        iter->Next();
      } else {
        roaring_bitmap_free(bitmap);
        LOG_ERROR("Failed to merge bitmap from %s", id().c_str());
        return tl::make_unexpected(s);
      }
    }
    roaring_bitmap_repair_after_lazy(bitmap);
    return bitmap;
  }
}


InvertedSearchResult::Ptr InvertedColumnIndexer::search(
    const std::string &value, CompareOp op) const {
  if (field_.is_array_type()) {
    LOG_ERROR("%s: array type doesn't support single value search",
              id().c_str());
    return nullptr;
  }

  std::string encoded_value = encode(value);
  auto search_res = std::make_shared<InvertedSearchResult>();
  Result<roaring_bitmap_t *> bitmap_res;

  switch (op) {
    case CompareOp::EQ: {
      bitmap_res = get_bitmap_eq(encoded_value);
      break;
    }
    case CompareOp::NE: {
      bitmap_res = get_bitmap_ne(encoded_value);
      break;
    }
    case CompareOp::LT:
    case CompareOp::LE:
    case CompareOp::GT:
    case CompareOp::GE: {
      bitmap_res = search_range(encoded_value, op);
      break;
    }
    case CompareOp::LIKE: {
      bitmap_res = get_bitmap_like(std::move(encoded_value));
      break;
    }
    case CompareOp::HAS_PREFIX: {
      bitmap_res = get_bitmap_prefix(std::move(encoded_value));
      break;
    }
    case CompareOp::HAS_SUFFIX: {
      bitmap_res = get_bitmap_suffix(std::move(encoded_value));
      break;
    }
    default:
      LOG_ERROR("%s: unsupported operator[%u]", id().c_str(),
                static_cast<uint32_t>(op));
      return nullptr;
  }

  if (bitmap_res) {
    search_res->set_and_own_bitmap(bitmap_res.value());
    return search_res;
  } else {
    LOG_ERROR("%s: failed to search, code[%d]", id().c_str(),
              static_cast<int>(bitmap_res.error().code()));
    return nullptr;
  }
}


InvertedSearchResult::Ptr InvertedColumnIndexer::multi_search(
    const std::vector<std::string> &values, CompareOp op) const {
  auto encoded_values = encode(values);
  auto search_res = std::make_shared<InvertedSearchResult>();
  Result<roaring_bitmap_t *> bitmap_res;

  switch (op) {
    case CompareOp::CONTAIN_ANY: {
      bitmap_res = get_bitmap_contain(encoded_values, true);
      break;
    }
    case CompareOp::CONTAIN_ALL: {
      bitmap_res = get_bitmap_contain(encoded_values, false);
      break;
    }
    case CompareOp::NOT_CONTAIN_ANY: {
      bitmap_res = get_bitmap_not_contain(encoded_values, true);
      break;
    }
    case CompareOp::NOT_CONTAIN_ALL: {
      bitmap_res = get_bitmap_not_contain(encoded_values, false);
      break;
    }
    default:
      LOG_ERROR("%s: unsupported operator[%u]", id().c_str(),
                static_cast<uint32_t>(op));
      return nullptr;
  }

  if (bitmap_res) {
    search_res->set_and_own_bitmap(bitmap_res.value());
    return search_res;
  } else {
    LOG_ERROR("%s: failed to search, code[%d]", id().c_str(),
              static_cast<int>(bitmap_res.error().code()));
    return nullptr;
  }
}


InvertedSearchResult::Ptr InvertedColumnIndexer::search_array_len(
    uint32_t len, CompareOp op) const {
  if (!field_.is_array_type()) {
    LOG_ERROR("%s: non-array type doesn't array length search", id().c_str());
    return nullptr;
  }

  auto search_res = std::make_shared<InvertedSearchResult>();
  Result<roaring_bitmap_t *> bitmap_res;

  switch (op) {
    case CompareOp::EQ: {
      bitmap_res = get_bitmap_array_len_eq(len);
      break;
    }
    case CompareOp::NE: {
      bitmap_res = get_bitmap_array_len_ne(len);
      break;
    }
    case CompareOp::LT: {
      bitmap_res = get_bitmap_array_len_lt(len, false);
      break;
    }
    case CompareOp::LE: {
      bitmap_res = get_bitmap_array_len_lt(len, true);
      break;
    }
    case CompareOp::GT: {
      bitmap_res = get_bitmap_array_len_gt(len, false);
      break;
    }
    case CompareOp::GE: {
      bitmap_res = get_bitmap_array_len_gt(len, true);
      break;
    }
    default:
      LOG_ERROR("%s: unsupported operator[%u]", id().c_str(),
                static_cast<uint32_t>(op));
      return nullptr;
  }

  if (bitmap_res) {
    search_res->set_and_own_bitmap(bitmap_res.value());
    return search_res;
  } else {
    LOG_ERROR("%s: failed to search, code[%d]", id().c_str(),
              static_cast<int>(bitmap_res.error().code()));
    return nullptr;
  }
}


InvertedSearchResult::Ptr InvertedColumnIndexer::search_null() const {
  auto search_res = std::make_shared<InvertedSearchResult>();
  auto bitmap_res = get_bitmap_null();
  if (bitmap_res) {
    search_res->set_and_own_bitmap(bitmap_res.value());
    return search_res;
  } else {
    LOG_ERROR("%s: failed to search, code[%d]", id().c_str(),
              static_cast<int>(bitmap_res.error().code()));
    return nullptr;
  }
}


InvertedSearchResult::Ptr InvertedColumnIndexer::search_non_null() const {
  auto search_res = std::make_shared<InvertedSearchResult>();
  auto bitmap_res = get_bitmap_non_null();
  if (bitmap_res) {
    search_res->set_and_own_bitmap(bitmap_res.value());
    return search_res;
  } else {
    LOG_ERROR("%s: failed to search, code[%d]", id().c_str(),
              static_cast<int>(bitmap_res.error().code()));
    return nullptr;
  }
}


InvertedColumnIndexer::RangeMatch InvertedColumnIndexer::classify_range(
    const std::string &value, CompareOp op, uint64_t rows) const {
  const auto *cache = range_cache();
  if (!cache || cache->buckets.empty() ||
      uint64_t(max_id_.load()) + 1 != rows) {
    return RangeMatch::Unknown;
  }
  const auto type = field_.data_type();
  if (type != DataType::INT32 && type != DataType::INT64 &&
      type != DataType::UINT32 && type != DataType::UINT64) {
    return RangeMatch::Unknown;
  }

  // Bucket endpoints are actual ordered keys. The CDF used by evaluate_ratio
  // is an estimate and cannot prove that a predicate is constant.
  const auto &first = cache->buckets.front().begin;
  const auto &last = cache->buckets.back().end;
  if (value.size() != field_.element_data_size() ||
      first.size() != value.size() || last.size() != value.size()) {
    return RangeMatch::Unknown;
  }
  const auto term = encode(value);
  // A NULL never satisfies an inequality. Only the non-NULL rows contribute
  // to total_cardinality, even if all the indexed keys pass.
  const auto all =
      cache->total_cardinality == rows ? RangeMatch::All : RangeMatch::Unknown;
  switch (op) {
    case CompareOp::LT:
      if (first >= term) return RangeMatch::None;
      if (last < term) return all;
      break;
    case CompareOp::LE:
      if (first > term) return RangeMatch::None;
      if (last <= term) return all;
      break;
    case CompareOp::GT:
      if (last <= term) return RangeMatch::None;
      if (first > term) return all;
      break;
    case CompareOp::GE:
      if (last < term) return RangeMatch::None;
      if (first >= term) return all;
      break;
    default:
      break;
  }
  return RangeMatch::Unknown;
}


Status InvertedColumnIndexer::evaluate_ratio(const std::string &value,
                                             CompareOp op, uint64_t *total_size,
                                             uint64_t *range_size) const {
  if (field_.is_array_type()) {
    LOG_ERROR("%s: array type doesn't support ratio evaluation", id().c_str());
    return Status::PermissionDenied();
  }

  if (is_sealed() && doc_range_stat_) {
    std::string encoded_value = encode(value);
    doc_range_stat_->evaluate_ratio(encoded_value, op, total_size, range_size);
  } else {
    *range_size = 0;
    *total_size = 1;
  }
  return Status::OK();
}


inline Status InvertedColumnIndexer::estimate_range_ratio(
    const std::string &term, CompareOp op, uint64_t *total_count,
    uint64_t *matching_count) const {
  if (field_.is_array_type() || field_.element_data_type() == DataType::BOOL) {
    LOG_ERROR("%s: type[%d] doesn't support range ratio estimation",
              id().c_str(), (int)field_.data_type());
    return Status::PermissionDenied();
  }

  if (is_sealed() && doc_range_stat_) {
    doc_range_stat_->evaluate_ratio(term, op, total_count, matching_count);
  } else {
    *matching_count = 0;
    *total_count = 1;
  }
  return Status::OK();
}


inline bool InvertedColumnIndexer::range_covers_most_values(
    const std::string &term, CompareOp op) const {
  constexpr float HIGH_SELECTIVITY_THRESHOLD = 0.7;

  // Estimation is only available for sealed indexes as they have the cumulative
  // distribution index.
  if (!is_sealed()) {
    return false;
  }

  uint64_t total_cnt{0}, matching_cnt{0};
  if (auto s = estimate_range_ratio(term, op, &total_cnt, &matching_cnt);
      s.ok()) {
    return (total_cnt != 0) &&
           ((1.0f * matching_cnt / total_cnt) > HIGH_SELECTIVITY_THRESHOLD);

  } else {
    return false;
  }
}


inline roaring_bitmap_t *InvertedColumnIndexer::flip_bitmap(
    roaring_bitmap_t *bitmap) const {
  roaring_bitmap_t *ret;
  if (ret = bitmap; ret == nullptr) {
    ret = null_bitmap_.copy();
  } else {
    roaring_bitmap_or_inplace(ret, null_bitmap_.bitmap());
  }
  roaring_bitmap_flip_inplace(ret, 0, max_id_ + 1);
  return ret;
}


}  // namespace zvec
