// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec::detail {

// One pending append at a time, under MemForwardStore's exclusive cache lock.
// The logical size excludes the prepared slot until publication. Only chunk
// pointers move when the directory grows, so existing rows stay in place.
template <typename T>
class ForwardWriteBuffer {
  static constexpr size_t kChunkSize = 64;
  using Chunk = ailego::ConditionalBudgetedVector<T>;
  using Directory = ailego::ConditionalBudgetedVector<std::unique_ptr<Chunk>>;

 public:
  explicit ForwardWriteBuffer(bool budgeted)
      : chunks_(typename Directory::allocator_type(budgeted)) {}

  void reserve_directory(size_t rows) {
    chunks_.reserve((rows + kChunkSize - 1) / kChunkSize);
  }

  class PendingPush {
   public:
    PendingPush() = default;
    PendingPush(const PendingPush &) = delete;
    PendingPush &operator=(const PendingPush &) = delete;

    ~PendingPush() {
      if (!owner_) return;
      if (!chunk_) owner_->chunks_.back()->pop_back();
      if (old_directory_) owner_->replace_directory(*old_directory_);
    }

    explicit operator bool() const {
      return owner_ != nullptr;
    }

    const T &value() const {
      assert(owner_);
      return chunk_ ? chunk_->back() : owner_->chunks_.back()->back();
    }

   private:
    friend class ForwardWriteBuffer;
    ForwardWriteBuffer *owner_{nullptr};
    std::unique_ptr<Chunk> chunk_;
    std::optional<Directory> old_directory_;
  };

  // Construct the element in its final slot before WAL append. Even moving
  // a Doc can allocate on some standard library implementations.
  T &prepare_push(PendingPush &pending) {
    assert(!pending);
    if (size_ % kChunkSize) {
      auto &slot = chunks_.back()->emplace_back();
      pending.owner_ = this;
      return slot;
    }

    auto chunk = std::make_unique<Chunk>(
        typename Chunk::allocator_type(chunks_.get_allocator()));
    chunk->reserve(kChunkSize);
    auto &slot = chunk->emplace_back();
    if (chunks_.size() == chunks_.capacity()) {
      auto &next = pending.old_directory_.emplace(chunks_.get_allocator());
      next.reserve(std::max<size_t>(1, chunks_.size() * 2));
      replace_directory(next);
    }
    pending.chunk_ = std::move(chunk);
    pending.owner_ = this;
    return slot;
  }

  void commit_push(PendingPush &pending) noexcept {
    assert(pending.owner_ == this);
    if (pending.chunk_) chunks_.push_back(std::move(pending.chunk_));
    ++size_;
    pending.owner_ = nullptr;
    pending.old_directory_.reset();
  }

  template <typename U>
  void push_back(U &&value) {
    PendingPush pending;
    prepare_push(pending) = std::forward<U>(value);
    commit_push(pending);
  }

  size_t size() const {
    return size_;
  }

  bool empty() const {
    return size_ == 0;
  }

  void clear() {
    chunks_.clear();
    size_ = 0;
  }

  const T &operator[](size_t i) const {
    return (*chunks_[i / kChunkSize])[i % kChunkSize];
  }

  T &operator[](size_t i) {
    return (*chunks_[i / kChunkSize])[i % kChunkSize];
  }

  class ConstIterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using pointer = const T *;
    using reference = const T &;

    ConstIterator() = default;
    ConstIterator(const ForwardWriteBuffer *owner, size_t i)
        : owner_(owner), index_(i) {}

    reference operator*() const {
      return (*owner_)[index_];
    }
    pointer operator->() const {
      return std::addressof(**this);
    }
    ConstIterator &operator++() {
      ++index_;
      return *this;
    }
    ConstIterator operator++(int) {
      auto old = *this;
      ++*this;
      return old;
    }
    bool operator==(const ConstIterator &other) const {
      return owner_ == other.owner_ && index_ == other.index_;
    }
    bool operator!=(const ConstIterator &other) const {
      return !(*this == other);
    }

   private:
    const ForwardWriteBuffer *owner_{nullptr};
    size_t index_{0};
  };

  ConstIterator begin() const {
    return {this, 0};
  }
  ConstIterator end() const {
    return {this, size_};
  }

 private:
  // The empty directory retains its allocation for rollback. Neither the
  // forward transfer nor its inverse needs to allocate.
  void replace_directory(Directory &next) noexcept {
    assert(next.empty() && next.capacity() >= chunks_.size());
    for (auto &chunk : chunks_) next.push_back(std::move(chunk));
    chunks_.clear();
    chunks_.swap(next);
  }

  Directory chunks_;
  size_t size_{0};
};

}  // namespace zvec::detail
