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


#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/encoding/json.h>
#include "inverted_codec.h"
#include "inverted_column_indexer.h"


namespace zvec {
namespace {
Status WriteFailure(const rocksdb::Status &s) {
  if (s.IsMemoryLimit()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, s.ToString());
  }
  return Status::InternalError(s.ToString());
}
}  // namespace


Status InvertedColumnIndexer::insert(uint32_t id, const std::string &value) {
  if (read_only_) {
    return Status::PermissionDenied();
  }

  std::string encoded_id = std::string{1}.append(
      reinterpret_cast<const char *>(&id), sizeof(uint32_t));

  rocksdb::Status s;
  AILEGO_DEFER([&]() {
    if (!s.ok()) {
      LOG_ERROR("Failed to insert terms of id[%u] to %s, code[%d], reason[%s]",
                id, this->id().c_str(), s.code(), s.ToString().c_str());
    }
  });

  if (field_.is_array_type()) {
    const auto width = field_.element_data_size();
    if (!width || value.size() % width != 0) {
      return Status::InvalidArgument("Invalid packed array size");
    }
    rocksdb::WriteBatch write_batch;
    s = index_array_len(write_batch, encoded_id, value.size() / width);
    if (!s.ok()) return WriteFailure(s);
    for (size_t offset = 0; offset < value.size(); offset += width) {
      auto term = InvertedIndexCodec::Encode(
          std::string_view(value.data() + offset, width),
          field_.element_data_type());
      s = write_batch.Merge(cf_terms_, term, encoded_id);
      if (!s.ok()) return WriteFailure(s);
    }
    s = ctx_.db_->Write(ctx_.write_opts_, &write_batch);
    if (!s.ok()) return WriteFailure(s);
  } else {
    std::string encoded_value = encode(value);
    s = ctx_.db_->Merge(ctx_.write_opts_, cf_terms_, encoded_value, encoded_id);
    if (!s.ok()) {
      return WriteFailure(s);
    }
    if (cf_reversed_terms_) {
      s = ctx_.db_->Merge(ctx_.write_opts_, cf_reversed_terms_,
                          encode_reversed(value), encoded_id);
      if (!s.ok()) {
        return WriteFailure(s);
      }
    }
  }

  update_max_id(id);
  return Status::OK();
}


Status InvertedColumnIndexer::insert(uint32_t id,
                                     const std::vector<std::string> &values) {
  if (read_only_) {
    return Status::PermissionDenied();
  }

  std::string encoded_id = std::string{1}.append(
      reinterpret_cast<const char *>(&id), sizeof(uint32_t));

  rocksdb::Status s;
  AILEGO_DEFER([&]() {
    if (!s.ok()) {
      LOG_ERROR("Failed to insert terms of id[%u] to %s, code[%d], reason[%s]",
                id, this->id().c_str(), s.code(), s.ToString().c_str());
    }
  });

  // Publish length and terms together, without a second array of encoded keys.
  rocksdb::WriteBatch write_batch;
  s = index_array_len(write_batch, encoded_id, values.size());
  if (!s.ok()) return WriteFailure(s);
  for (const auto &value : values) {
    s = write_batch.Merge(cf_terms_, encode(value), encoded_id);
    if (!s.ok()) return WriteFailure(s);
  }
  s = ctx_.db_->Write(ctx_.write_opts_, &write_batch);
  if (s.ok()) {
    update_max_id(id);
    return Status::OK();
  } else {
    return WriteFailure(s);
  }
}


Status InvertedColumnIndexer::insert(uint32_t id, bool value) {
  if (read_only_) {
    return Status::PermissionDenied();
  }

  std::string encoded_id = std::string{1}.append(
      reinterpret_cast<const char *>(&id), sizeof(uint32_t));
  std::string encoded_value = encode(value);

  auto s =
      ctx_.db_->Merge(ctx_.write_opts_, cf_terms_, encoded_value, encoded_id);
  if (s.ok()) {
    update_max_id(id);
    return Status::OK();
  } else {
    LOG_ERROR("Failed to insert terms of id[%u] to %s, code[%d], reason[%s]",
              id, this->id().c_str(), s.code(), s.ToString().c_str());
    return WriteFailure(s);
  }
}


Status InvertedColumnIndexer::insert(uint32_t id,
                                     const std::vector<bool> &values) {
  if (read_only_) {
    return Status::PermissionDenied();
  }

  std::string encoded_id = std::string{1}.append(
      reinterpret_cast<const char *>(&id), sizeof(uint32_t));

  rocksdb::WriteBatch write_batch;
  auto rs = index_array_len(write_batch, encoded_id, values.size());
  if (!rs.ok()) {
    LOG_ERROR("Failed to index array length for %s", this->id().c_str());
    return WriteFailure(rs);
  }

  bool has_true = false;
  bool has_false = false;
  for (bool value : values) {
    if (value) {
      has_true = true;
    } else {
      has_false = true;
    }
  }

  if (has_true) {
    rs = write_batch.Merge(cf_terms_, encode(true), encoded_id);
    if (!rs.ok()) return WriteFailure(rs);
  }
  if (has_false) {
    rs = write_batch.Merge(cf_terms_, encode(false), encoded_id);
    if (!rs.ok()) return WriteFailure(rs);
  }
  rs = ctx_.db_->Write(ctx_.write_opts_, &write_batch);
  if (rs.ok()) {
    update_max_id(id);
    return Status::OK();
  } else {
    LOG_ERROR("Failed to insert terms of id[%u] to %s, code[%d], reason[%s]",
              id, this->id().c_str(), rs.code(), rs.ToString().c_str());
    return WriteFailure(rs);
  }
}


Status InvertedColumnIndexer::insert_null(uint32_t id) {
  if (read_only_) {
    return Status::PermissionDenied();
  }
  null_bitmap_.add(id);
  update_max_id(id);
  return Status::OK();
}


Status InvertedColumnIndexer::flush_special_values(bool budgeted) {
  if (read_only_) {
    return Status::PermissionDenied();
  }

  ailego::MemoryReservation workspace;
  std::string value;
  if (null_bitmap_.cardinality() != 0) {
    // A standalone flush can precede seal(), which has its own reservation.
    if (budgeted) {
      try {
        workspace.add(null_bitmap_.storage_size_in_bytes());
      } catch (const std::bad_alloc &) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      "Insufficient inverted null bitmap budget");
      }
    }
    if (!null_bitmap_.serialize(&value).ok()) {
      LOG_ERROR("Failed to serialize null bitmap");
      return Status::InternalError();
    }
    auto s = ctx_.db_->Put(ctx_.write_opts_, key_null(), value);
    if (!s.ok()) {
      LOG_ERROR("Failed to insert null bitmap to %s, code[%d], reason[%s]",
                id().c_str(), s.code(), s.ToString().c_str());
      return WriteFailure(s);
    }
  }

  auto s =
      ctx_.db_->Put(ctx_.write_opts_, key_max_id(), std::to_string(max_id_));
  if (s.ok()) {
    LOG_DEBUG("Special values flushed to %s", id().c_str());
    return Status::OK();
  } else {
    LOG_ERROR("Failed to insert max_id to %s, code[%d], reason[%s]",
              id().c_str(), s.code(), s.ToString().c_str());
    return WriteFailure(s);
  }
}


rocksdb::Status InvertedColumnIndexer::index_array_len(
    rocksdb::WriteBatch &batch, const std::string &encoded_id, uint32_t len) {
  if (!cf_array_len_) {
    LOG_ERROR("%s doesn't support array length index", id().c_str());
    return rocksdb::Status::NotSupported();
  }

  std::string encoded_len = InvertedIndexCodec::Encode(
      std::string((char *)&len, sizeof(uint32_t)), DataType::UINT32);

  return batch.Merge(cf_array_len_, encoded_len, encoded_id);
}


Status InvertedColumnIndexer::generate_statistical_indexes(
    const std::atomic<bool> *stop_flag) {
  if (read_only_) {
    return Status::PermissionDenied();
  }
  if (!enable_range_optimization_) {
    return Status::PermissionDenied();
  }

  if (auto status = ctx_.reset_cf(cf_name_ranges()); !status.ok()) {
    LOG_ERROR("Failed to reset range index: %s", status.c_str());
    return status;
  }
  cf_ranges_ = ctx_.get_cf(cf_name_ranges());
  if (!cf_ranges_) {
    LOG_ERROR("Failed to get column families for %s", id().c_str());
    return Status::InternalError();
  }

  // TODO: make them configurable
  const uint32_t num_range_slot = 1000;
  const uint32_t num_cdf_slot = 100;

  const uint32_t num_doc_per_range_slot = (max_id_ + 1) / num_range_slot;
  const uint32_t num_doc_per_cdf_slot = (max_id_ + 1) / num_cdf_slot;

  // Iterator for terms in the inverted index
  auto iter_term = ctx_.db_->NewIterator(ctx_.read_opts_, cf_terms_);
  iter_term->SeekToFirst();
  AILEGO_DEFER([&]() { delete iter_term; });

  size_t doc_count = 0, term_count = 0;
  Status s;
  rocksdb::Status rs;

  // Range tracking variables
  std::string range_begin_key{""}, range_end_key{""};
  size_t range_slot_doc_count{0};
  size_t num_range_slot_created = 0;
  roaring_bitmap_t *bitmap_range = roaring_bitmap_create();
  if (bitmap_range == nullptr) {
    LOG_ERROR("Failed to create bitmap");
    return Status::InternalError();
  }
  AILEGO_DEFER([&]() { roaring_bitmap_free(bitmap_range); });

  // Function to create a range slot
  auto create_range_slot = [&]() -> Status {
    std::string range_key = range_begin_key;
    range_key.append(1, '\0');  // Separator byte
    range_key.append(range_end_key.data(), range_end_key.size());
    uint64_t range_key_begin_size = range_begin_key.size();
    range_key.append((char *)&range_key_begin_size, sizeof(uint64_t));
    std::string range_value_str;
    s = InvertedIndexCodec::Serialize(bitmap_range, &range_value_str);
    if (!s.ok()) {
      LOG_ERROR("Failed to serialize bitmap");
      return s;
    }
    rs =
        ctx_.db_->Put(ctx_.write_opts_, cf_ranges_, range_key, range_value_str);
    if (!rs.ok()) {
      if (rs.IsMemoryLimit()) return WriteFailure(rs);
      LOG_ERROR("Failed to put range slot: %s", rs.ToString().c_str());
      return Status::InternalError("Failed to write range bucket: ",
                                   rs.ToString());
    }
    num_range_slot_created++;
    return Status::OK();
  };

  // CDF tracking variables
  ailego::JsonArray cdf_json_array;
  size_t cdf_slot_doc_count = 0;

  // Function to create a CDF slot
  auto create_cdf_slot = [&]() {
    ailego::JsonObject json_obj;
    json_obj.set(ailego::JsonString("key").encode(),
                 ailego::JsonString(range_end_key).encode());
    json_obj.set(ailego::JsonString("doc_count").encode(),
                 ailego::JsonValue(doc_count));
    cdf_json_array.push(json_obj);
  };

  // Is the current slot initialized?
  bool range_slot_initialized{false}, cdf_slot_initialized{false};


  // Scan
  roaring_bitmap_t *bitmap_cur{nullptr};
  AILEGO_DEFER([&]() {
    if (bitmap_cur) {
      roaring_bitmap_free(bitmap_cur);
    }
  });

  while (iter_term->Valid()) {
    if (stop_flag && stop_flag->load(std::memory_order_relaxed))
      return Status::Cancelled();
    term_count++;
    s = InvertedIndexCodec::Deserialize(iter_term->value().data(),
                                        iter_term->value().size(), &bitmap_cur);
    if (!s.ok()) {
      LOG_ERROR("Failed to deserialize bitmap for term[%s] from %s",
                iter_term->key().ToString().c_str(), id().c_str());
      return s;
    }
    // The count of documents for the current term
    auto term_doc_count = roaring_bitmap_get_cardinality(bitmap_cur);
    doc_count += term_doc_count;

    // Range
    if (!range_slot_initialized) {
      range_slot_initialized = true;
      range_slot_doc_count = 0;
      range_begin_key = iter_term->key().ToString();
      roaring_bitmap_clear(bitmap_range);
    }
    range_end_key = iter_term->key().ToString();
    range_slot_doc_count += term_doc_count;
    roaring_bitmap_or_inplace(bitmap_range, bitmap_cur);
    if (range_slot_doc_count >= num_doc_per_range_slot) {
      if (auto status = create_range_slot(); !status.ok()) {
        return status;
      }
      range_slot_initialized = false;
    }

    // CDF
    if (!cdf_slot_initialized) {
      cdf_slot_initialized = true;
      cdf_slot_doc_count = 0;
    }
    cdf_slot_doc_count += term_doc_count;
    if (cdf_slot_doc_count >= num_doc_per_cdf_slot) {
      create_cdf_slot();
      cdf_slot_initialized = false;
    }

    roaring_bitmap_free(bitmap_cur);
    bitmap_cur = nullptr;
    iter_term->Next();
  }

  if (auto read_status = iter_term->status(); !read_status.ok()) {
    if (read_status.IsMemoryLimit()) return WriteFailure(read_status);
    return Status::InternalError("Failed to read terms while sealing: ",
                                 read_status.ToString());
  }

  // Finalize
  if (range_slot_initialized) {
    if (auto status = create_range_slot(); !status.ok()) {
      return status;
    }
  }
  if (num_range_slot_created >= term_count) {
    LOG_DEBUG(
        "Drop range index in %s, range_slot_count[%ld] vs term_count[%ld].",
        id().c_str(), num_range_slot_created, term_count);
    if (auto status = ctx_.reset_cf(cf_name_ranges()); !status.ok()) {
      LOG_ERROR("Failed to drop range index: %s", status.c_str());
      return status;
    }
    cf_ranges_ = ctx_.get_cf(cf_name_ranges());
    if (!cf_ranges_) {
      LOG_ERROR("Failed to get cf_ranges for %s", id().c_str());
      return Status::InternalError();
    }
  }

  if (cdf_slot_initialized) {
    create_cdf_slot();
  }
  ailego::JsonObject cdf_json_obj;
  cdf_json_obj.set("field_value_histogram", cdf_json_array);
  cdf_json_obj.set("total_doc_count", ailego::JsonValue(doc_count));
  ailego::JsonValue cdf_json(std::move(cdf_json_obj));
  rs = ctx_.db_->Put(ctx_.write_opts_, cf_cdf_, field_.name(),
                     cdf_json.as_json_string().as_stl_string());
  if (!rs.ok()) {
    if (rs.IsMemoryLimit()) return WriteFailure(rs);
    LOG_ERROR("Failed to insert CDF of field[%s] to %s, code[%d], reason[%s]",
              field_.name().c_str(), id().c_str(), rs.code(),
              rs.ToString().c_str());
    return Status::InternalError("Failed to write the field CDF: ",
                                 rs.ToString());
  }

  doc_range_stat_ =
      SegmentDocRangeStat::Create(cdf_json.as_json_string().as_stl_string());
  if (!doc_range_stat_) {
    LOG_ERROR("Failed to create doc range stats from %s", id().c_str());
    return Status::InternalError();
  }

  LOG_INFO("Generated statistical indexes in %s", id().c_str());
  return Status::OK();
}


uint64_t InvertedColumnIndexer::seal_workspace_bytes() const {
  if (!enable_range_optimization_ && !null_bitmap_.cardinality()) return 0;
  // Plan for a decoded posting, the accumulator and serialization scratch.
  // The seal batch can hold up to kQuantiles - 1 serialized prefixes.
  // Persistent prefix bitmaps have a separate, index-wide lifetime.
  const uint64_t rows = uint64_t(max_id_.load()) + 1;
  const uint64_t containers = (rows + 65535) / 65536;
  const auto bitmap = std::min(rows * 2, containers * 8192) + containers * 256;
  return enable_range_optimization_
             ? bitmap * (3 + InvertedRangeCache::kQuantiles - 1)
             : bitmap;
}

Status InvertedColumnIndexer::seal(const std::atomic<bool> *stop_flag) {
  if (stop_flag && stop_flag->load(std::memory_order_relaxed))
    return Status::Cancelled();
  if (read_only_) {
    return Status::PermissionDenied();
  }

  Status status = flush_special_values();
  if (!status.ok()) {
    LOG_ERROR("Failed to flush special values to %s", id().c_str());
    return status;
  }

  rocksdb::WriteBatch batch;
  std::unique_ptr<InvertedRangeCache> cache;
  if (enable_range_optimization_) {
    status = generate_statistical_indexes(stop_flag);
    if (!status.ok()) {
      LOG_ERROR("Failed to generate statistical indexes in %s", id().c_str());
      return status;
    }
    status =
        InvertedRangeCache::Build(ctx_, cf_ranges_, max_id_.load(),
                                  null_bitmap_.bitmap(), &cache, stop_flag);
    if (!status.ok()) {
      LOG_ERROR("Failed to build range prefixes for %s: %s", id().c_str(),
                status.c_str());
      return status;
    }
    auto rs = cache ? cache->store(batch, cf_cdf_, field_.name())
                    : InvertedRangeCache::Delete(batch, cf_cdf_, field_.name());
    if (!rs.ok()) {
      if (rs.IsMemoryLimit()) return WriteFailure(rs);
      return Status::InternalError("Failed to update range prefixes: ",
                                   rs.ToString());
    }
  }

  auto rs = batch.Put(key_sealed(), "sealed");
  if (!rs.ok()) {
    if (rs.IsMemoryLimit()) return WriteFailure(rs);
    return Status::InternalError("Failed to add seal marker: ", rs.ToString());
  }
  rs = ctx_.db_->Write(ctx_.write_opts_, &batch);
  if (!rs.ok()) {
    if (rs.IsMemoryLimit()) return WriteFailure(rs);
    LOG_ERROR("Failed to seal %s: %s", id().c_str(), rs.ToString().c_str());
    return Status::InternalError("Failed to persist sealed index: ",
                                 rs.ToString());
  }
  read_only_ = true;
  range_cache_ = std::move(cache);
  sealed_.store(true, std::memory_order_release);

  return Status::OK();
}


}  // namespace zvec
