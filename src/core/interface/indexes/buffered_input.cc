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

#include "buffered_input.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <limits>
#include <map>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/utility/file_helper.h>
#include "utility/temporary_buffer_storage.h"

namespace zvec::core_interface {
namespace {

// Charge before allocating, including container reallocation peaks and the
// implementation's map node size. These are live bytes, not an RSS promise.
template <class T>
class InputAllocator {
 public:
  using value_type = T;
  InputAllocator() = default;
  template <class U>
  InputAllocator(const InputAllocator<U> &) {}
  T *allocate(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::bad_alloc();
    const size_t bytes = n * sizeof(T);
    auto &pool = ailego::MemoryLimitPool::get_instance();
    using Pending = ailego::MemoryLimitPool::PendingAllocation;
    Pending pending(pool, Pending::Kind::kExternal);
    if (!pending.reserve(bytes) &&
        !(pool.wait_for_available(bytes, std::chrono::milliseconds(100)) &&
          pending.reserve(bytes))) {
      throw std::bad_alloc();
    }
    T *data = std::allocator<T>{}.allocate(n);
    pending.commit();
    return data;
  }
  void deallocate(T *p, size_t n) {
    std::allocator<T>{}.deallocate(p, n);
    ailego::MemoryLimitPool::get_instance().release_external(n * sizeof(T));
  }
  template <class U>
  bool operator==(const InputAllocator<U> &) const {
    return true;
  }
  template <class U>
  bool operator!=(const InputAllocator<U> &) const {
    return false;
  }
};

template <class T>
using InputVector = std::vector<T, InputAllocator<T>>;

std::string RetryPrefixInAncestor(const std::string &path) {
  namespace fs = std::filesystem;
  std::error_code error;
  const auto target =
      fs::absolute(ailego::FileHelper::PathFromUtf8(path), error);
  if (error) return {};
  const auto parent = target.parent_path();
  auto directory = parent;
  while (!fs::is_directory(directory, error)) {
    if (error && error != std::errc::no_such_file_or_directory &&
        error != std::errc::not_a_directory) {
      return {};
    }
    const auto ancestor = directory.parent_path();
    if (ancestor.empty() || ancestor == directory) return {};
    directory = ancestor;
  }
  if (directory == parent) return {};
  return ailego::FileHelper::PathToUtf8(directory / "zvec-merge-retry");
}

}  // namespace

struct BufferedInput::State {
  using Entry = std::pair<uint32_t, size_t>;
  using Map = std::map<uint32_t, size_t, std::less<uint32_t>,
                       InputAllocator<std::pair<const uint32_t, size_t>>>;
  core::IndexQueryMeta meta;
  std::string prefix;
  core::TemporaryBufferStorage::Pointer file;
  InputVector<core::IndexStorage::Segment::Pointer> segments;
  Map slots;
  InputVector<Entry> ordinals;
  size_t rows_per_segment{0};
  size_t allocated_slots{0};
  size_t spare{std::numeric_limits<size_t>::max()};
  bool prepared{false};
  std::atomic<int> read_status{0};

  int fail_read(int error) {
    int expected = 0;
    read_status.compare_exchange_strong(expected, error,
                                        std::memory_order_relaxed);
    return error;
  }

  // Public std::string output belongs to the caller. Its storage cannot carry
  // a reservation without changing that API; internal readers instead own a
  // budgeted row buffer and admit it before calling read().
  int read(size_t slot, void *out) const {
    const size_t bytes = meta.element_size();
    const size_t segment = slot / rows_per_segment;
    if (segment >= segments.size()) return core::IndexError_OutOfRange;
    const auto &input = segments[segment];
    return input->fetch((slot % rows_per_segment) * bytes, out, bytes) == bytes
               ? 0
               : input->read_error();
  }
};

BufferedInput::BufferedInput(core::IndexQueryMeta meta, std::string prefix)
    : state_(std::make_unique<State>()) {
  state_->meta = std::move(meta);
  state_->prefix = std::move(prefix);
  if (element_size() != 0)
    state_->rows_per_segment = std::max<size_t>(1, (4U << 20) / element_size());
}
BufferedInput::~BufferedInput() = default;

int BufferedInput::CopyForRetry(core::IndexHolder &source,
                                const std::string &path,
                                std::shared_ptr<BufferedInput> *out) try {
  const core::IndexQueryMeta meta(source.data_type(), source.dimension());
  if (meta.element_size() != source.element_size() ||
      source.count() > std::numeric_limits<uint32_t>::max()) {
    return core::IndexError_Mismatch;
  }
  auto input = std::make_shared<BufferedInput>(meta, path + ".retry");
  auto iter = source.create_iterator();
  if (!iter) return core::IndexError_NoReady;
  size_t ordinal = 0;
  for (; iter->is_valid(); iter->next(), ++ordinal) {
    if (iter->status() != 0) return iter->status();
    const uint64_t key = iter->key();
    const void *data = iter->data();
    if (iter->status() != 0) return iter->status();
    if (ordinal >= source.count() || key != ordinal)
      return core::IndexError_Mismatch;
    if (!data) return core::IndexError_ReadData;
    int ret = input->add(static_cast<uint32_t>(key), data);
    if (ret == core::IndexError_OpenFile && ordinal == 0) {
      // A blocked parent must not make retry staging depend on system temp.
      auto prefix = RetryPrefixInAncestor(path);
      if (!prefix.empty()) {
        input = std::make_shared<BufferedInput>(meta, std::move(prefix));
        ret = input->add(static_cast<uint32_t>(key), data);
      }
    }
    if (ret == core::IndexError_OpenFile && ordinal == 0) {
      std::string prefix;
      ret = core::TemporaryBufferStorage::DefaultPrefix("zvec-merge-retry",
                                                         &prefix);
      if (ret != 0) return ret;
      input = std::make_shared<BufferedInput>(meta, std::move(prefix));
      ret = input->add(static_cast<uint32_t>(key), data);
    }
    if (ret != 0) return ret;
  }
  if (iter->status() != 0) return iter->status();
  if (ordinal != source.count()) return core::IndexError_Mismatch;
  const int ret = input->prepare();
  if (ret != 0) return ret;
  *out = std::move(input);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int BufferedInput::add(uint32_t key, const void *data) {
  auto &s = *state_;
  if (!data || element_size() == 0) return core::IndexError_InvalidArgument;
  try {
    if (!s.file) {
      int ret = core::TemporaryBufferStorage::CreateEmpty(s.prefix, &s.file);
      if (ret != 0) return ret;
    }
    const size_t slot = s.spare != std::numeric_limits<size_t>::max()
                            ? s.spare
                            : s.allocated_slots;
    const size_t segment = slot / s.rows_per_segment;
    if (segment == s.segments.size()) {
      // Reserve the segment handle before growing the file. If append/get
      // fails, a retry reuses the same segment name rather than losing rows.
      s.segments.reserve(segment + 1);
      const auto name = "input_" + std::to_string(segment);
      auto next = s.file->storage()->get(name);
      if (!next) {
        int ret = s.file->storage()->append(
            name, s.rows_per_segment * element_size());
        if (ret != 0) return ret;
        next = s.file->storage()->get(name);
      }
      if (!next) return core::IndexError_Runtime;
      s.segments.push_back(std::move(next));
    }
    // Insert metadata before I/O, but only publish the new slot after a full
    // write. Overwrites are copy-on-write with one reusable spare slot, so a
    // failed/short write cannot corrupt a previously accepted document.
    auto inserted = s.slots.emplace(key, slot);
    const size_t old = inserted.first->second;
    size_t written = 0;
    try {
      written = s.segments[segment]->write(
          (slot % s.rows_per_segment) * element_size(), data, element_size());
    } catch (...) {
      if (inserted.second) s.slots.erase(inserted.first);
      throw;
    }
    if (written != element_size()) {
      if (inserted.second) s.slots.erase(inserted.first);
      return s.segments[segment]->write_error();
    }
    inserted.first->second = slot;
    if (slot == s.allocated_slots) ++s.allocated_slots;
    s.spare = inserted.second ? std::numeric_limits<size_t>::max() : old;
    s.prepared = false;
    InputVector<State::Entry>().swap(s.ordinals);
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  } catch (const std::exception &) {
    return core::IndexError_WriteData;
  }
}

int BufferedInput::fetch(uint32_t key, std::string *out) const {
  if (!out) return core::IndexError_InvalidArgument;
  ailego::BudgetedStringBuffer result;
  int ret = fetch(key, &result);
  if (ret == 0) *out = std::move(result.data);
  return ret;
}

int BufferedInput::fetch(uint32_t key,
                         ailego::BudgetedStringBuffer *out) const {
  if (!out) return core::IndexError_InvalidArgument;
  const auto &s = *state_;
  const auto it = s.slots.find(key);
  if (it == s.slots.end()) {
    return s.slots.empty() || key > s.slots.rbegin()->first
               ? core::IndexError_OutOfRange
               : core::IndexError_NoExist;
  }
  try {
    // The public fetch result is caller-owned. No full-input copy or pin
    // survives this call, just this one row.
    ailego::BudgetedStringBuffer result;
    result.reserve(element_size());
    result.data.resize(element_size());
    int ret = s.read(it->second, result.data.data());
    if (ret == 0) *out = std::move(result);
    return ret;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  } catch (const std::exception &) {
    return core::IndexError_ReadData;
  }
}

int BufferedInput::prepare() {
  auto &s = *state_;
  reset_status();
  if (s.prepared) return 0;
  // Make ingestion pages reclaimable before competing with training scratch.
  // A failed flush leaves the accepted documents available for retry.
  const int ret = flush();
  if (ret != 0) return ret;
  try {
    InputVector<State::Entry> next;
    next.reserve(s.slots.size());
    for (const auto &entry : s.slots)
      next.emplace_back(entry.first, entry.second);
    s.ordinals.swap(next);
    s.prepared = true;
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }
}

int BufferedInput::status() const {
  return state_->read_status.load(std::memory_order_relaxed);
}

void BufferedInput::reset_status() {
  state_->read_status.store(0, std::memory_order_relaxed);
}

int BufferedInput::flush() {
  return state_->file ? state_->file->flush() : 0;
}
void BufferedInput::clear() {
  auto &s = *state_;
  InputVector<State::Entry>().swap(s.ordinals);
  State::Map().swap(s.slots);
  InputVector<core::IndexStorage::Segment::Pointer>().swap(s.segments);
  s.file.reset();
  s.allocated_slots = 0;
  s.spare = std::numeric_limits<size_t>::max();
  s.prepared = false;
  reset_status();
}
size_t BufferedInput::count() const {
  return state_->slots.size();
}
size_t BufferedInput::dimension() const {
  return state_->meta.dimension();
}
core::IndexMeta::DataType BufferedInput::data_type() const {
  return state_->meta.data_type();
}
size_t BufferedInput::element_size() const {
  return state_->meta.element_size();
}

class BufferedInput::Reader : public core::OrdinalAccessHolder::Reader {
 public:
  explicit Reader(std::shared_ptr<BufferedInput> owner)
      : owner_(std::move(owner)) {}
  int read(size_t ordinal, uint64_t *key, const void **data) override {
    if (!key || !data) return core::IndexError_InvalidArgument;
    *data = nullptr;
    auto &s = *owner_->state_;
    if (!s.prepared) return s.fail_read(core::IndexError_NoReady);
    if (ordinal >= s.ordinals.size()) return core::IndexError_OutOfRange;
    try {
      row_.resize_or_throw(owner_->element_size());
      const auto &entry = s.ordinals[ordinal];
      int ret = s.read(entry.second, row_.data());
      if (ret != 0) return s.fail_read(ret);
      *key = entry.first;
      *data = row_.data();
      return 0;
    } catch (const std::bad_alloc &) {
      return s.fail_read(core::IndexError_NoMemory);
    } catch (const std::exception &) {
      return s.fail_read(core::IndexError_ReadData);
    }
  }
  void reset() override {
    row_.clear();
  }

 private:
  std::shared_ptr<BufferedInput> owner_;
  ailego::BudgetedMappedBuffer row_;
};

class BufferedInput::Iterator : public core::IndexHolder::Iterator {
 public:
  explicit Iterator(std::shared_ptr<BufferedInput> owner)
      : owner_(std::move(owner)), reader_(owner_) {}
  bool is_valid() const override {
    if (status_ != 0 || ordinal_ >= owner_->count()) return false;
    // Builders may consume data immediately after is_valid(). Expose an
    // ordinal only once its bytes are available, including on I/O failure.
    if (!data_) status_ = reader_.read(ordinal_, &key_, &data_);
    return status_ == 0;
  }
  int status() const override {
    return status_;
  }
  const void *data() const override {
    return is_valid() ? data_ : nullptr;
  }
  uint64_t key() const override {
    data();
    return key_;
  }
  void next() override {
    ++ordinal_;
    data_ = nullptr;
  }

 private:
  std::shared_ptr<BufferedInput> owner_;
  mutable Reader reader_;
  size_t ordinal_{0};
  mutable uint64_t key_{0};
  mutable const void *data_{nullptr};
  mutable int status_{0};
};

core::IndexHolder::Iterator::Pointer BufferedInput::create_iterator() {
  return std::make_unique<Iterator>(shared_from_this());
}
int BufferedInput::create_ordinal_reader(
    core::OrdinalAccessHolder::Reader::Pointer *out) {
  if (!out) return core::IndexError_InvalidArgument;
  if (!state_->prepared) return core::IndexError_NoReady;
  try {
    *out = std::make_unique<Reader>(shared_from_this());
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }
}

}  // namespace zvec::core_interface
