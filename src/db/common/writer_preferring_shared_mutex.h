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
#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace zvec {

// A portable writer-preferring shared mutex compatible with std::unique_lock,
// std::lock_guard, and std::shared_lock. Prevents continuous overlapping
// readers from starving waiting writers on platforms whose std::shared_mutex
// (such as Linux glibc/musl pthread_rwlock_t) defaults to reader preference.
class WriterPreferringSharedMutex {
 public:
  WriterPreferringSharedMutex() = default;
  WriterPreferringSharedMutex(const WriterPreferringSharedMutex &) = delete;
  WriterPreferringSharedMutex &operator=(const WriterPreferringSharedMutex &) =
      delete;
  WriterPreferringSharedMutex(WriterPreferringSharedMutex &&) = delete;
  WriterPreferringSharedMutex &operator=(WriterPreferringSharedMutex &&) =
      delete;

  void lock() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++waiting_writers_;
    writer_cv_.wait(lock, [this] { return !writer_active_ && readers_ == 0; });
    --waiting_writers_;
    writer_active_ = true;
  }

  bool try_lock() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (writer_active_ || readers_ != 0) {
      return false;
    }
    writer_active_ = true;
    return true;
  }

  void unlock() {
    std::lock_guard<std::mutex> lock(mutex_);
    writer_active_ = false;
    if (waiting_writers_ > 0) {
      writer_cv_.notify_one();
    } else {
      reader_cv_.notify_all();
    }
  }

  void lock_shared() {
    std::unique_lock<std::mutex> lock(mutex_);
    reader_cv_.wait(
        lock, [this] { return !writer_active_ && waiting_writers_ == 0; });
    ++readers_;
  }

  bool try_lock_shared() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (writer_active_ || waiting_writers_ > 0) {
      return false;
    }
    ++readers_;
    return true;
  }

  void unlock_shared() {
    std::lock_guard<std::mutex> lock(mutex_);
    --readers_;
    if (readers_ == 0 && waiting_writers_ > 0) {
      writer_cv_.notify_one();
    }
  }

 private:
  std::mutex mutex_;
  std::condition_variable reader_cv_;
  std::condition_variable writer_cv_;
  size_t readers_{0};
  size_t waiting_writers_{0};
  bool writer_active_{false};
};

}  // namespace zvec
