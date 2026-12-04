// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <memory>
#include <ailego/parallel/semaphore.h>
#include <zvec/ailego/parallel/thread_pool.h>

namespace zvec::fts {

// The writers own the pool. The last writer drains its jobs before releasing
// the pool, so no producer can enqueue after shutdown begins.
class FtsEncoderPool {
 public:
  static std::shared_ptr<FtsEncoderPool> Acquire();
  void submit(std::function<void()> encode);
  size_t pending_count() const {
    return workers_.pending_count();
  }
  size_t worker_count() const {
    return workers_.count();
  }

 private:
  ailego::Semaphore queue_slots_{16};
  ailego::ThreadPool workers_{2, false};
};

}  // namespace zvec::fts
