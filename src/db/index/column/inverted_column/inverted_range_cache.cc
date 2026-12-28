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

#include "inverted_range_cache.h"
#include <cstring>
#include <string_view>
#include "inverted_codec.h"
#include "inverted_prefix_correction.h"
#include "inverted_range_posting_reader.h"


namespace zvec {

namespace {

constexpr std::string_view kMetadataVersion = "zvec-range-prefix-v1";
// Schema field names cannot contain '$', so these keys cannot shadow CDF stats.
constexpr char kPrefixNamespace[] = "$PREFIX$";
constexpr char kMetadataSuffix[] = "meta";

// Type codes from the pinned CRoaring amalgamation.
constexpr uint8_t kArrayContainer = 2;
constexpr uint8_t kRunContainer = 3;
constexpr uint8_t kSharedContainer = 4;

std::string prefix_key(const std::string &key_prefix, size_t index) {
  return key_prefix + static_cast<char>('a' + index);
}


template <class T>
void append_number(std::string &out, T number) {
  for (size_t i = 0; i < sizeof(T); ++i) {
    out.push_back(static_cast<char>(number & 0xff));
    number >>= 8;
  }
}


void append_key(std::string &out, const std::string &key) {
  append_number(out, uint64_t(key.size()));
  out.append(key);
}


template <class T>
bool take_number(std::string_view &input, T &number) {
  if (input.size() < sizeof(T)) {
    return false;
  }
  number = 0;
  for (size_t i = 0; i < sizeof(T); ++i) {
    number |= T(static_cast<unsigned char>(input[i])) << (8 * i);
  }
  input.remove_prefix(sizeof(T));
  return true;
}


bool take_key(std::string_view &input, std::string_view &key) {
  uint64_t size;
  if (!take_number(input, size) || size > input.size()) {
    return false;
  }
  key = input.substr(0, size);
  input.remove_prefix(size);
  return true;
}


bool before(std::string_view a, std::string_view b) {
  return InvertedIndexCodec::CMP(a.data(), a.size(), b.data(), b.size()) < 0;
}


bool decode_bucket(std::string_view key, InvertedRangeCache::Bucket &bucket) {
  if (key.size() < 9) {
    return false;
  }
  uint64_t size = 0;
  std::memcpy(&size, key.data() + key.size() - 8, 8);
  if (size > key.size() - 9 || key[size] != '\0') {
    return false;
  }
  bucket.key = key;
  bucket.begin.assign(key.data(), size);
  bucket.end.assign(key.data() + size + 1, key.size() - size - 9);
  return true;
}

}  // namespace


void InvertedRangeCache::Prefix::prepare_layout() {
  const auto &containers = bitmap->high_low_container;
  container_count = containers.size;
  uint32_t run_count = 0;
  uint32_t array_count = 0;
  for (int32_t i = 0; i < containers.size; ++i) {
    const uint8_t type = containers.typecodes[i];
    // Prefixes own their containers. Use CRoaring to unwrap shared containers
    // if a copy-on-write bitmap is supplied.
    if (type == kSharedContainer) {
      roaring_statistics_t statistics;
      roaring_bitmap_statistics(bitmap.get(), &statistics);
      run_count = statistics.n_run_containers;
      array_count = statistics.n_array_containers;
      break;
    }
    run_count += type == kRunContainer;
    array_count += type == kArrayContainer;
  }
  runs_only = container_count != 0 && run_count == container_count;
  batch_subtractable =
      run_count == 0 &&
      array_count <= InvertedPrefixCorrection::kMaxArrayContainers;
}


Status InvertedRangeCache::Build(RocksdbContext &context,
                                 rocksdb::ColumnFamilyHandle *ranges,
                                 uint32_t max_id,
                                 const roaring_bitmap_t *null_bitmap,
                                 std::unique_ptr<InvertedRangeCache> *out,
                                 const std::atomic<bool> *stop_flag) {
  if (!ranges) {
    return Status::InvalidArgument("Range column family handle is null");
  }
  if (!out) {
    return Status::InvalidArgument("Range cache output is null");
  }
  const uint64_t domain = uint64_t(max_id) + 1;
  const uint64_t null_count =
      null_bitmap ? roaring_bitmap_get_cardinality(null_bitmap) : 0;
  if (null_count > domain ||
      (null_count && roaring_bitmap_maximum(null_bitmap) > max_id)) {
    return Status::InternalError("NULL DocIDs exceed the range cache domain");
  }
  auto cache = std::make_unique<InvertedRangeCache>();
  rocksdb::ReadOptions options = context.read_opts_;
  options.fill_cache = false;
  std::unique_ptr<rocksdb::Iterator> iter(
      context.db_->NewIterator(options, ranges));
  uint64_t decode_work = 0;
  InvertedRangePostingReader reader;
  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if (stop_flag && stop_flag->load(std::memory_order_relaxed))
      return Status::Cancelled();
    Bucket bucket;
    if (!decode_bucket(iter->key().ToString(), bucket)) {
      return Status::InternalError("Invalid range bucket key");
    }
    if (before(bucket.end, bucket.begin) ||
        (!cache->buckets.empty() &&
         !before(cache->buckets.back().end, bucket.begin))) {
      out->reset();
      return Status::OK();
    }
    const auto value = iter->value();
    roaring_bitmap_t *decoded = nullptr;
    auto status = reader.deserialize(value.data(), value.size(), &decoded);
    if (!status.ok()) {
      return status;
    }
    BitmapPtr bitmap(decoded);
    const uint64_t cardinality = roaring_bitmap_get_cardinality(bitmap.get());
    if (!cardinality) {
      return Status::InternalError("Empty range bucket bitmap");
    }
    if (cardinality > domain - null_count - cache->total_cardinality) {
      return Status::InternalError("Range postings exceed the DocID domain");
    }
    cache->total_cardinality += cardinality;
    bucket.cumulative_cardinality = cache->total_cardinality;
    // Estimate the cost of decoding and merging the serialized posting.
    decode_work +=
        uint64_t(iter->value().size()) * 2 +
        uint64_t(bitmap->high_low_container.size) * kContainerSetupWork;
    bucket.cumulative_decode_work = decode_work;
    cache->buckets.push_back(std::move(bucket));
  }
  if (auto status = iter->status(); !status.ok()) {
    return Status::InternalError("Failed to read range buckets: ",
                                 status.ToString());
  }
  // Complement plans require a complete DocID domain with NULLs excluded.
  if (cache->buckets.size() < 2 ||
      cache->total_cardinality + null_count != domain) {
    out->reset();
    return Status::OK();
  }

  cache->prefixes.reserve(kQuantiles - 1);
  BitmapPtr cumulative(roaring_bitmap_create());
  if (!cumulative) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Failed to allocate cumulative range bitmap");
  }
  size_t bucket_index = 0;
  unsigned quantile = 1;
  const auto cutoff = [&](unsigned q) {
    return (cache->total_cardinality * q + kQuantiles - 1) / kQuantiles;
  };
  for (iter->SeekToFirst(); iter->Valid(); iter->Next(), ++bucket_index) {
    if (stop_flag && stop_flag->load(std::memory_order_relaxed))
      return Status::Cancelled();
    if (bucket_index >= cache->buckets.size() ||
        iter->key() != cache->buckets[bucket_index].key) {
      return Status::InternalError("Range bucket changed during prefix build");
    }
    const auto value = iter->value();
    roaring_bitmap_t *decoded = nullptr;
    auto status = reader.deserialize(value.data(), value.size(), &decoded);
    if (!status.ok()) {
      return status;
    }
    BitmapPtr bitmap(decoded);
    roaring_bitmap_or_inplace(cumulative.get(), bitmap.get());
    const uint64_t cardinality =
        cache->buckets[bucket_index].cumulative_cardinality;
    if (quantile >= kQuantiles || cardinality < cutoff(quantile)) {
      continue;
    }
    do {
      ++quantile;
    } while (quantile < kQuantiles && cardinality >= cutoff(quantile));
    // A repeated value may cross multiple quantiles. Store that boundary once,
    // and omit the final full-domain prefix.
    if (bucket_index + 1 == cache->buckets.size()) {
      continue;
    }
    BitmapPtr prefix(roaring_bitmap_copy(cumulative.get()));
    if (!prefix) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Failed to copy range prefix bitmap");
    }
    roaring_bitmap_run_optimize(prefix.get());
    roaring_bitmap_shrink_to_fit(prefix.get());
    const auto copy_bytes = roaring_bitmap_portable_size_in_bytes(prefix.get());
    cache->prefixes.push_back(
        {bucket_index + 1, std::move(prefix), copy_bytes});
    cache->prefixes.back().prepare_layout();
  }
  if (auto status = iter->status(); !status.ok()) {
    return Status::InternalError("Failed to read range buckets: ",
                                 status.ToString());
  }
  if (bucket_index != cache->buckets.size() ||
      roaring_bitmap_get_cardinality(cumulative.get()) !=
          cache->total_cardinality ||
      roaring_bitmap_maximum(cumulative.get()) > max_id ||
      (null_count && roaring_bitmap_intersect(cumulative.get(), null_bitmap))) {
    return Status::InternalError(
        "Range postings do not match the DocID domain");
  }
  if (cache->prefixes.empty()) {
    out->reset();
    return Status::OK();
  }
  *out = std::move(cache);
  return Status::OK();
}


rocksdb::Status InvertedRangeCache::store(rocksdb::WriteBatch &batch,
                                          rocksdb::ColumnFamilyHandle *cdf,
                                          const std::string &field) const {
  const auto key_prefix = field + kPrefixNamespace;
  std::string encoded(kMetadataVersion);
  append_number(encoded, uint64_t(buckets.size()));
  for (const auto &bucket : buckets) {
    append_key(encoded, bucket.key);
    append_number(encoded, bucket.cumulative_cardinality);
    append_number(encoded, bucket.cumulative_decode_work);
  }

  append_number(encoded, uint32_t(prefixes.size()));
  std::string value;
  for (unsigned i = 0; i < prefixes.size(); ++i) {
    const auto &prefix = prefixes[i];
    append_number(encoded, uint64_t(prefix.end_bucket));
    value.resize(prefix.copy_bytes);
    roaring_bitmap_portable_serialize(prefix.bitmap.get(), value.data());
    auto status = batch.Put(cdf, prefix_key(key_prefix, i), value);
    if (!status.ok()) {
      return status;
    }
  }
  auto status = batch.Put(cdf, key_prefix + kMetadataSuffix, encoded);
  if (!status.ok()) {
    return status;
  }
  return Delete(batch, cdf, field, prefixes.size());
}


Status InvertedRangeCache::Load(RocksdbContext &context,
                                rocksdb::ColumnFamilyHandle *cdf,
                                const std::string &field, uint32_t max_id,
                                const roaring_bitmap_t *null_bitmap,
                                std::unique_ptr<InvertedRangeCache> *out) {
  if (!cdf) {
    return Status::InvalidArgument("CDF column family handle is null");
  }
  if (!out) {
    return Status::InvalidArgument("Range cache output is null");
  }
  rocksdb::ReadOptions options = context.read_opts_;
  options.fill_cache = false;
  const auto key_prefix = field + kPrefixNamespace;
  rocksdb::PinnableSlice metadata;
  auto read_status =
      context.db_->Get(options, cdf, key_prefix + kMetadataSuffix, &metadata);
  if (read_status.IsNotFound()) {
    out->reset();
    return Status::OK();
  }
  if (!read_status.ok()) {
    return Status::InternalError("Failed to read range prefix metadata: ",
                                 read_status.ToString());
  }
  std::string_view input(metadata.data(), metadata.size());
  if (input.substr(0, kMetadataVersion.size()) != kMetadataVersion) {
    return Status::InternalError("Invalid range prefix metadata version");
  }
  input.remove_prefix(kMetadataVersion.size());
  uint64_t bucket_count;
  if (!take_number(input, bucket_count) || bucket_count < 2 ||
      bucket_count > input.size() / (3 * sizeof(uint64_t))) {
    return Status::InternalError("Invalid range prefix bucket count");
  }

  const uint64_t domain = uint64_t(max_id) + 1;
  const uint64_t null_count =
      null_bitmap ? roaring_bitmap_get_cardinality(null_bitmap) : 0;
  if (null_count >= domain ||
      (null_count && roaring_bitmap_maximum(null_bitmap) > max_id)) {
    return Status::InternalError(
        "Invalid DocID domain for stored range prefixes");
  }
  auto cache = std::make_unique<InvertedRangeCache>();
  cache->buckets.reserve(bucket_count);
  uint64_t previous_cardinality = 0;
  uint64_t previous_work = 0;
  for (uint64_t i = 0; i < bucket_count; ++i) {
    Bucket bucket;
    std::string_view key;
    if (!take_key(input, key) || !decode_bucket(key, bucket) ||
        before(bucket.end, bucket.begin) ||
        (!cache->buckets.empty() &&
         !before(cache->buckets.back().end, bucket.begin)) ||
        !take_number(input, bucket.cumulative_cardinality) ||
        !take_number(input, bucket.cumulative_decode_work) ||
        bucket.cumulative_cardinality <= previous_cardinality ||
        bucket.cumulative_cardinality > domain - null_count ||
        bucket.cumulative_decode_work <= previous_work) {
      return Status::InternalError("Invalid range prefix bucket metadata");
    }
    previous_cardinality = bucket.cumulative_cardinality;
    previous_work = bucket.cumulative_decode_work;
    cache->buckets.push_back(std::move(bucket));
  }
  if (previous_cardinality != domain - null_count) {
    return Status::InternalError(
        "Stored range buckets do not cover the DocID domain");
  }
  cache->total_cardinality = previous_cardinality;

  uint32_t prefix_count;
  if (!take_number(input, prefix_count) || !prefix_count ||
      prefix_count >= kQuantiles) {
    return Status::InternalError("Invalid range prefix count");
  }
  cache->prefixes.reserve(prefix_count);
  uint64_t previous_end = 0;
  InvertedRangePostingReader reader;
  for (unsigned i = 0; i < prefix_count; ++i) {
    uint64_t end;
    if (!take_number(input, end) || end <= previous_end ||
        end >= bucket_count) {
      return Status::InternalError("Invalid range prefix boundary");
    }
    previous_end = end;
    const auto &bucket = cache->buckets[end - 1];
    Prefix prefix;
    prefix.end_bucket = end;
    rocksdb::PinnableSlice value;
    read_status =
        context.db_->Get(options, cdf, prefix_key(key_prefix, i), &value);
    if (!read_status.ok()) {
      return Status::InternalError("Failed to read range prefix bitmap: ",
                                   read_status.ToString());
    }
    roaring_bitmap_t *decoded = nullptr;
    auto status =
        reader.deserialize_portable(value.data(), value.size(), &decoded, true);
    if (!status.ok()) {
      return status;
    }
    prefix.bitmap.reset(decoded);
    const char *validation_error = nullptr;
    if (!roaring_bitmap_internal_validate(prefix.bitmap.get(),
                                          &validation_error) ||
        roaring_bitmap_get_cardinality(prefix.bitmap.get()) !=
            bucket.cumulative_cardinality ||
        roaring_bitmap_maximum(prefix.bitmap.get()) > max_id) {
      return Status::InternalError("Invalid stored range prefix bitmap");
    }
    prefix.copy_bytes = value.size();
    prefix.prepare_layout();
    cache->prefixes.push_back(std::move(prefix));
  }
  if (!input.empty()) {
    return Status::InternalError("Trailing data in range prefix metadata");
  }
  *out = std::move(cache);
  return Status::OK();
}


rocksdb::Status InvertedRangeCache::Delete(rocksdb::WriteBatch &batch,
                                           rocksdb::ColumnFamilyHandle *cdf,
                                           const std::string &field,
                                           size_t keep) {
  const auto key_prefix = field + kPrefixNamespace;
  if (keep == 0) {
    auto status = batch.Delete(cdf, key_prefix + kMetadataSuffix);
    if (!status.ok()) {
      return status;
    }
  }
  for (size_t i = keep; i < kQuantiles - 1; ++i) {
    auto status = batch.Delete(cdf, prefix_key(key_prefix, i));
    if (!status.ok()) {
      return status;
    }
  }
  return rocksdb::Status::OK();
}


}  // namespace zvec
