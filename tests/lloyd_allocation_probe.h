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

#include <atomic>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <ailego/pattern/scope_guard.h>
#include <zvec/core/framework/index_holder.h>

// Include in just one translation unit of a test executable.
namespace {

// Intercept one allocation in this test binary only. Workers are joined
// before train returns, so the probe and optional weak reference outlive them.
struct AllocationProbe;
std::atomic<AllocationProbe *> active_probe{nullptr};
struct AllocationProbe {
  const size_t bytes;
  const bool worker;
  const int reject;
  const std::thread::id caller = std::this_thread::get_id();
  std::atomic<int> hits{0};
  const std::weak_ptr<const void> *source = nullptr;
  bool retained = false;

  size_t outer_row_bytes = 0;
  std::atomic<int> outer_hits{0};

  static AllocationProbe LloydBatch(size_t row_bytes, bool nested = false,
                                    int occurrence = 1) {
    // NumericalVectorArray and NibbleVectorArray resize an empty string to
    // hold a transposed batch. Match the capacity of this standard library.
    std::string batch, first;
    batch.resize(32 * row_bytes);
    if (nested) first.append(row_bytes, 'x');
    return {batch.capacity() + 1,
            true,
            occurrence,
            std::this_thread::get_id(),
            0,
            nullptr,
            false,
            nested ? first.capacity() + 1 : 0};
  }

  template <class Fn>
  int run(Fn fn) {
    active_probe = this;
    auto clear = zvec::ailego::ScopeGuard::Make([] { active_probe = nullptr; });
    return fn();
  }

  template <class Pq>
  int train(Pq &pq, zvec::core::IndexHolder::Pointer holder) {
    return run([&] { return pq.train(std::move(holder)); });
  }
};

}  // namespace

void *operator new(std::size_t size) {
  if (auto *probe = active_probe.load();
      probe && (std::this_thread::get_id() != probe->caller) == probe->worker) {
    // Outer PQ and MultiChunk workers append a row before constructing
    // their local pool. Exclude their own matrix and KMC2 allocations.
    thread_local bool outer = false;
    if (probe->outer_row_bytes && size == probe->outer_row_bytes) {
      outer = true;
      ++probe->outer_hits;
    }
    if (size == probe->bytes && !(probe->outer_row_bytes && outer) &&
        ++probe->hits == probe->reject) {
      if (probe->source) probe->retained = !probe->source->expired();
      throw std::bad_alloc();
    }
  }
  if (void *p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void *operator new[](std::size_t size) {
  return ::operator new(size);
}
// Factory registration allocates with nothrow new. Route it through the same
// malloc/free pair as the throwing overloads, including under ASan.
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, const std::nothrow_t &tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete(void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete[](void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete(void *p) noexcept {
  std::free(p);
}
void operator delete[](void *p) noexcept {
  std::free(p);
}
#if defined(__cpp_sized_deallocation)
void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}
#endif
