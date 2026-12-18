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

#include "fts_file_lifetime.h"
#include <algorithm>
#include <filesystem>
#include <vector>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include "fts_container.h"

namespace zvec::fts {

namespace {

std::string RegistryPath(const std::string &path) {
  const auto native = ailego::FileHelper::PathFromUtf8(path);
  std::error_code error;
  // A writer registers the collection before creating it. Anchor the missing
  // suffix to the same absolute parent used by readers after creation.
  auto absolute = std::filesystem::absolute(native, error);
  if (error) {
    absolute = native;
  }
  auto key = std::filesystem::weakly_canonical(absolute, error);
  if (error) {
    key = absolute.lexically_normal();
  }
  if (!key.has_filename() && key.has_relative_path()) {
    key = key.parent_path();
  }
  return key.make_preferred().u8string();
}

// Paths in the registry are canonical or lexically normalized. Compare at
// component boundaries, including the trailing separator on a volume root.
bool ContainsPath(const std::string &directory, const std::string &path) {
  constexpr auto separator = std::filesystem::path::preferred_separator;
  return path.size() > directory.size() && !directory.empty() &&
         path.compare(0, directory.size(), directory) == 0 &&
         (directory.back() == separator || path[directory.size()] == separator);
}

}  // namespace

FtsRetirementQueue::FtsRetirementQueue(Hook hook)
    : hook_(std::move(hook)),
      read_budget_(std::make_shared<FtsReadBudget>(64u << 20)) {}

FtsFileOwner::FtsFileOwner(std::string path, bool directory, bool candidate)
    : entry_{{std::move(path), directory}}, remove_(candidate) {}

FtsFileOwner::~FtsFileOwner() {
  // The last pin can belong to a query. Only hand off the preallocated
  // entry here; writer maintenance performs any filesystem operations.
  if (queue_) {
    queue_->release(this);
  }
}

// Only regular files beneath an owned directory contribute to its charge.
// Recovery never follows links outside the retired tree.
uint64_t FtsFileOwner::DirectoryBytes(
    const std::filesystem::path &directory, std::error_code &error,
    const std::unordered_set<std::string> &excluded) {
  uint64_t total = 0;
  for (std::filesystem::recursive_directory_iterator it(directory, error), end;
       !error && it != end; it.increment(error)) {
    if (!excluded.empty() && excluded.count(it->path().u8string())) {
      it.disable_recursion_pending();
      continue;
    }
    const auto type = it->symlink_status(error);
    if (error == std::errc::no_such_file_or_directory) {
      // Background compaction can release files from a live RocksDB source.
      error.clear();
      continue;
    }
    if (error) {
      break;
    }
    if (!std::filesystem::is_regular_file(type)) {
      continue;
    }
    const auto bytes = it->file_size(error);
    if (error == std::errc::no_such_file_or_directory) {
      error.clear();
      continue;
    }
    if (error) {
      break;
    }
    if (bytes > UINT64_MAX - total) {
      error = std::make_error_code(std::errc::value_too_large);
      break;
    }
    total += bytes;
  }
  return total;
}

void FtsFileOwner::register_bytes(uint64_t bytes, Charge charge) {
  std::lock_guard lock(queue_->mutex_);
  auto &entry = entry_.front();
  if (file_bytes_ == 0) {
    file_bytes_ = bytes;
    if (charge == Charge::kRetiredOnly && !entry.retired) {
      return;
    }
    entry.bytes = bytes;
    if (remove_.load()) {
      auto &account = entry.retired ? queue_->retired_bytes_
                                    : queue_->uncheckpointed_bytes_;
      account += bytes;
    }
  }
}

void FtsFileOwner::preserve() noexcept {
  std::lock_guard lock(queue_->mutex_);
  auto &entry = entry_.front();
  if (remove_.exchange(false)) {
    auto &account =
        entry.retired ? queue_->retired_bytes_ : queue_->uncheckpointed_bytes_;
    account -= entry.bytes;
    entry.retired = false;
  }
}

void FtsFileOwner::retire() noexcept {
  std::lock_guard lock(queue_->mutex_);
  retire_locked();
}

void FtsFileOwner::retire_from_disk() {
  const auto &entry = entry_.front();
  std::unordered_set<std::string> excluded;
  {
    std::lock_guard lock(queue_->mutex_);
    if (file_bytes_ != 0) {
      retire_locked();
      return;
    }
    if (entry.directory) {
      // A pinned or pending child may already be charged independently.
      // Leave its charge in place until that child's own unlink succeeds.
      auto exclude = [&](const Entry &child, uint64_t file_bytes) {
        if ((child.bytes || file_bytes) &&
            ContainsPath(entry.path, child.path)) {
          excluded.insert(child.path);
        }
      };
      for (const auto &item : queue_->owners_) {
        const auto *owner = item.second.identity;
        if (owner->remove_.load()) {
          exclude(owner->entry_.front(), owner->file_bytes_);
        }
      }
      for (const auto &child : queue_->pending_) {
        exclude(child, 0);
      }
      for (const auto &child : queue_->removing_) {
        exclude(child, 0);
      }
    }
  }
  const auto path = ailego::FileHelper::PathFromUtf8(entry.path);
  std::error_code error;
  const auto bytes = entry.directory ? DirectoryBytes(path, error, excluded)
                                     : std::filesystem::file_size(path, error);
  if (!error) {
    register_bytes(bytes, Charge::kRetiredOnly);
  } else if (error != std::errc::no_such_file_or_directory) {
    LOG_WARN("Cannot measure retired path %s: %s", entry.path.c_str(),
             error.message().c_str());
  }
  retire();
}

void FtsFileOwner::retire_locked() noexcept {
  auto &entry = entry_.front();
  if (!entry.retired) {
    if (remove_.exchange(true)) {
      queue_->uncheckpointed_bytes_ -= entry.bytes;
    }
    entry.bytes = file_bytes_;
    queue_->retired_bytes_ += entry.bytes;
    entry.retired = true;
  }
}

FtsRetirementQueue::Pointer FtsRetirementQueue::Create(Hook before_remove) {
  return Pointer(new FtsRetirementQueue(std::move(before_remove)));
}

FtsRetirementQueue::Pointer FtsRetirementQueue::ForDirectory(
    const std::string &path) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::weak_ptr<FtsRetirementQueue>>
      queues;
  const auto key = RegistryPath(path);
  std::lock_guard lock(mutex);
  auto existing = queues.find(key);
  if (existing != queues.end()) {
    if (auto queue = existing->second.lock()) {
      return queue;
    }
  }
  for (auto it = queues.begin(); it != queues.end();) {
    if (it->second.expired()) {
      it = queues.erase(it);
    } else {
      ++it;
    }
  }
  auto queue = Create();
  queues[key] = queue;
  return queue;
}

FtsFileOwner::Pointer FtsRetirementQueue::track(std::string path,
                                                bool directory,
                                                bool candidate) {
  path = RegistryPath(path);
  FtsFileOwner::Pointer owner;
  std::unique_lock lock(mutex_);
  removal_finished_.wait(lock,
                         [&] { return !removal_overlaps(path, directory); });
  auto existing = owners_.find(path);
  if (existing != owners_.end()) {
    if (auto registered = existing->second.owner.lock()) {
      return registered;
    }
  }
  owner.reset(new FtsFileOwner(path, directory, candidate));
  std::vector<std::string> expired_parents;
  auto parent_path = ailego::FileHelper::PathFromUtf8(path).parent_path();
  while (!parent_path.empty()) {
    auto parent = owners_.find(parent_path.u8string());
    if (parent != owners_.end() && parent->second.directory) {
      if (auto pin = parent->second.owner.lock()) {
        owner->parent_ = std::move(pin);
        break;
      }
      // The directory's last release is waiting for this lock. A replacement
      // child adopted before that release must survive recursive deletion.
      expired_parents.push_back(parent->first);
    }
    const auto ancestor = parent_path.parent_path();
    if (ancestor == parent_path) {
      break;
    }
    parent_path = ancestor;
  }
  owners_[path] = {owner, owner.get(), directory};
  owner->queue_ = shared_from_this();
  for (const auto &expired : expired_parents) {
    owners_.erase(expired);
  }
  // Recovery can reclaim an orphan whose name is later adopted again.
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (it->path == path || (it->directory && ContainsPath(it->path, path))) {
      auto &account = it->retired ? retired_bytes_ : uncheckpointed_bytes_;
      account -= it->bytes;
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }
  return owner;
}

void FtsRetirementQueue::release(FtsFileOwner *owner) {
  std::lock_guard lock(mutex_);
  auto tracked = owners_.find(owner->entry_.front().path);
  if (tracked != owners_.end() && tracked->second.identity == owner) {
    owners_.erase(tracked);
    if (owner->remove_.load(std::memory_order_acquire)) {
      if (owner->entry_.front().bytes != owner->file_bytes_) {
        // An abandoned sealed candidate is now eligible for deletion.
        owner->retire_locked();
      }
      pending_.splice(pending_.end(), owner->entry_);
    }
  } else if (owner->remove_.load(std::memory_order_acquire)) {
    // The last strong reference expired before release acquired the lock.
    // A concurrent track already adopted this name or a path beneath it.
    const auto &entry = owner->entry_.front();
    (entry.retired ? retired_bytes_ : uncheckpointed_bytes_) -= entry.bytes;
  }
}

bool FtsRetirementQueue::removal_overlaps(const std::string &path,
                                          bool directory) const {
  return std::any_of(
      removing_.begin(), removing_.end(), [&](const auto &entry) {
        return entry.path == path ||
               (entry.directory && ContainsPath(entry.path, path)) ||
               (directory && ContainsPath(path, entry.path));
      });
}

size_t FtsRetirementQueue::pending() const {
  std::lock_guard lock(mutex_);
  return pending_.size() + removing_.size();
}

size_t FtsRetirementQueue::retry() {
  std::unique_lock lock(mutex_);
  const auto attempts = pending_.size();
  size_t removed = 0;
  for (size_t i = 0; i < attempts; ++i) {
    auto it = pending_.end();
    removal_finished_.wait(lock, [&] {
      it = std::find_if(pending_.begin(), pending_.end(),
                        [&](const auto &entry) {
                          return !removal_overlaps(entry.path, entry.directory);
                        });
      return it != pending_.end() || pending_.empty();
    });
    if (it == pending_.end()) {
      break;
    }
    // Reserve this path (and its subtree) while unlink runs, so unrelated
    // trackers and removers can proceed. The list node owns the path and charge
    // until success, and a failed removal can be requeued without allocating.
    const auto &entry = *it;
    removing_.splice(removing_.end(), pending_, it);
    lock.unlock();
    bool success = false;
    try {
      if (!hook_ || hook_(entry.path).ok()) {
        const auto path = ailego::FileHelper::PathFromUtf8(entry.path);
        std::error_code error;
        if (entry.directory) {
          std::filesystem::remove_all(path, error);
        } else {
          std::filesystem::remove(path, error);
        }
        success = !error;
      }
    } catch (...) {
      // An allocation or hook failure must release waiting trackers. Keep the
      // original entry and its disk charge for a later retry.
    }
    lock.lock();
    if (success) {
      (it->retired ? retired_bytes_ : uncheckpointed_bytes_) -= it->bytes;
      removing_.erase(it);
      ++removed;
    } else {
      pending_.splice(pending_.end(), removing_, it);
    }
    removal_finished_.notify_all();
  }
  return removed;
}

}  // namespace zvec::fts
