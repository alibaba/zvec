// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstring>
#include <random>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "utility/ordinal_access_holder.h"
#include "utility/temporary_buffer_storage.h"

namespace zvec::core {

// Preserve SampleIndexFeatures' reservoir order. Ordinal sources only need
// the selected row numbers. For a one-pass input store the selected rows
// themselves so the iterator's reusable row buffer never escapes.
class ClusterSample final : public IndexHolder,
                            public OrdinalAccessHolder,
                            public std::enable_shared_from_this<ClusterSample> {
 public:
  int collect(IndexHolder::Pointer source, size_t limit,
              const std::string &path, const std::string &default_path = {}) {
    const size_t expected = source->count();
    limit = std::min(limit, expected);
    width_ = source->element_size();
    dim_ = source->dimension();
    type_ = source->data_type();
    if (!limit || !width_ || limit > SIZE_MAX / width_)
      return IndexError_InvalidArgument;
    auto *ordinal = dynamic_cast<OrdinalAccessHolder *>(source.get());
    if (ordinal) {
      Reader::Pointer probe;
      const int ret = ordinal->create_ordinal_reader(&probe);
      if (!ret) {
        if (!probe) return IndexError_Runtime;
        source_ = source;
        positions_.resize(limit);
      } else if (ret != IndexError_NotImplemented) {
        return ret;
      }
    }
    if (source_ && expected != SIZE_MAX) {
      std::mt19937 rng;
      for (size_t n = 0; n < expected; ++n) {
        size_t slot =
            n < limit ? n : std::uniform_int_distribution<size_t>(0, n)(rng);
        if (slot < limit) positions_[slot] = n;
      }
      count_ = limit;
      return 0;
    }
    if (!source_) {
      const size_t bytes = limit * width_;
      if (path.empty() &&
          bytes <= TemporaryBufferStorage::EstimatedOverheadBytes(bytes)) {
        rows_.resize(bytes);
      } else {
        int ret = TemporaryBufferStorage::CreateWithDefault(
            path.empty() ? default_path : path, "zvec-ivf-sample", bytes,
            &storage_);
        if (ret) return ret;
      }
    }
    Iterator::Pointer it;
    int ret = CreateHolderIterator(source.get(), &it);
    if (ret) return ret;
    std::mt19937 rng;
    size_t n = 0;
    for (; it->is_valid(); it->next(), ++n) {
      if (int error = it->status()) return error;
      if (n >= expected) return IndexError_Mismatch;
      const void *data = it->data();
      if (int error = it->status()) return error;
      if (!data) return IndexError_ReadData;
      size_t slot =
          n < limit ? n : std::uniform_int_distribution<size_t>(0, n)(rng);
      if (slot >= limit) continue;
      if (source_)
        positions_[slot] = n;
      else if (storage_) {
        ret = storage_->write(slot * width_, data, width_);
        if (ret) return ret;
      } else {
        std::memcpy(rows_.data() + slot * width_, data, width_);
      }
    }
    if (int error = it->status()) return error;
    if (!n || (expected != SIZE_MAX && n != expected))
      return IndexError_Mismatch;
    count_ = std::min(n, limit);
    return storage_ ? storage_->flush() : 0;
  }

  size_t count() const override {
    return count_;
  }
  size_t dimension() const override {
    return dim_;
  }
  size_t element_size() const override {
    return width_;
  }
  IndexMeta::DataType data_type() const override {
    return type_;
  }
  bool multipass() const override {
    return true;
  }

  class Cursor final : public Reader, public Iterator {
   public:
    explicit Cursor(std::shared_ptr<ClusterSample> sample)
        : sample_(std::move(sample)) {}
    int init() {
      if (sample_->source_) {
        auto *src = dynamic_cast<OrdinalAccessHolder *>(sample_->source_.get());
        int ret = src->create_ordinal_reader(&reader_);
        if (ret == IndexError_NotImplemented) return IndexError_ReadData;
        if (ret) return ret;
        if (!reader_) return IndexError_Runtime;
      }
      return 0;
    }
    int read(size_t i, uint64_t *key, const void **out) override {
      if (i >= sample_->count_) return IndexError_OutOfRange;
      if (reader_) {
        int ret = reader_->read(sample_->positions_[i], key, out);
        if (ret == IndexError_NotImplemented) return IndexError_ReadData;
        if (ret) return ret;
        if (!*out) return IndexError_ReadData;
      } else if (sample_->storage_) {
        row_.resize(sample_->width_, 64);
        int ret = sample_->storage_->read(i * sample_->width_, row_.data(),
                                          sample_->width_);
        if (ret) return ret;
        *out = row_.data();
      } else {
        *out = sample_->rows_.data() + i * sample_->width_;
      }
      *key = i;
      return 0;
    }
    void reset() override {
      if (reader_) reader_->reset();
      row_ = {};
    }
    const void *data() const override {
      return row_data_;
    }
    uint64_t key() const override {
      return index_;
    }
    bool is_valid() const override {
      return !status_ && index_ < sample_->count_;
    }
    int status() const override {
      return status_;
    }
    void next() override {
      ++index_;
      if (is_valid()) load();
    }
    void load() {
      uint64_t key;
      status_ = read(index_, &key, &row_data_);
    }

   private:
    std::shared_ptr<ClusterSample> sample_;
    Reader::Pointer reader_;
    ailego::BudgetedAlignedBuffer row_;
    const void *row_data_{nullptr};
    size_t index_{0};
    int status_{0};
  };

  int create_ordinal_reader(Reader::Pointer *out) override {
    auto cur = std::make_unique<Cursor>(shared_from_this());
    int ret = cur->init();
    if (!ret) *out = std::move(cur);
    return ret;
  }
  int create_sequential_iterator(Iterator::Pointer *out) override {
    auto cur = std::make_unique<Cursor>(shared_from_this());
    int ret = cur->init();
    if (ret) return ret;
    cur->load();
    *out = std::move(cur);
    return 0;
  }
  Iterator::Pointer create_iterator() override {
    Iterator::Pointer iter;
    if (create_sequential_iterator(&iter)) return nullptr;
    return iter;
  }

 private:
  IndexHolder::Pointer source_;
  ailego::BudgetedVector<size_t> positions_;
  ailego::BudgetedVector<uint8_t> rows_;
  TemporaryBufferStorage::Pointer storage_;
  size_t count_{0}, width_{0}, dim_{0};
  IndexMeta::DataType type_{IndexMeta::DT_UNDEFINED};
};

}  // namespace zvec::core
