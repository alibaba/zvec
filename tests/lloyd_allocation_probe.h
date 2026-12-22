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
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_holder.h>

// Include in just one translation unit of a test executable.
namespace {

// The allocator can request extra space for alignment, e.g. for large
// buffers on MSVC. Observe the request on the calibrating thread only.
thread_local volatile size_t last_request_bytes = 0;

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
  bool aligned = false;

  template <class Buffer, class Fill>
  static size_t Measure(Fill fill) {
    Buffer buffer;
    last_request_bytes = 0;
    fill(buffer);
    // Pass the buffer to an opaque call. GCC can elide the allocation
    // even when data() is stored in a volatile pointer.
    void (*volatile observe)(const void *) = [](const void *) {};
    observe(buffer.data());
    return last_request_bytes;
  }

  static size_t FirstRowBytes(size_t row_bytes) {
    return Measure<std::string>([&](auto &row) { row.append(row_bytes, 'x'); });
  }

  template <class T>
  static size_t VectorBytes(size_t count) {
    return Measure<std::vector<T>>([&](auto &v) { v.resize(count); });
  }

  static AllocationProbe LloydBatch(size_t row_bytes, bool nested = false,
                                    int occurrence = 1) {
    // NumericalVectorArray and NibbleVectorArray resize an empty string.
    const size_t bytes = Measure<std::string>(
        [&](auto &batch) { batch.resize(32 * row_bytes); });
    return {bytes, true,    occurrence, std::this_thread::get_id(),
            0,     nullptr, false,      nested ? FirstRowBytes(row_bytes) : 0};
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

static void ObserveLloydAllocation(std::size_t size, bool aligned) {
  last_request_bytes = size;
  if (auto *probe = active_probe.load();
      probe && probe->aligned == aligned &&
      (std::this_thread::get_id() != probe->caller) == probe->worker) {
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
}

void *operator new(std::size_t size, std::align_val_t alignment) {
  ObserveLloydAllocation(size, true);
  void *p =
      ailego_aligned_malloc(size ? size : 1, static_cast<size_t>(alignment));
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void *p, std::align_val_t) noexcept {
  ailego_aligned_free(p);
}

void operator delete(void *p, std::size_t,
                     std::align_val_t alignment) noexcept {
  ::operator delete(p, alignment);
}

void *operator new(std::size_t size) {
  ObserveLloydAllocation(size, false);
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
