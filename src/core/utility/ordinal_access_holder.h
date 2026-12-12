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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_provider.h>

namespace zvec {
namespace core {

// Internal, optional capability; does not change the public IndexHolder ABI.
// Allows holders and wrapper views to propagate explicit sequential iterator
// creation errors (such as transient IndexError_NoMemory) without poisoning
// shared holder status. All errors must leave iter unchanged.
class SequentialIteratorHolder {
 public:
  virtual ~SequentialIteratorHolder() = default;

  virtual int create_sequential_iterator(
      IndexHolder::Iterator::Pointer *iter) = 0;
};

// Internal, optional capability; does not change the public IndexHolder ABI.
// The source must remain immutable and outlive its readers. Ordinals refer to
// the holder's iteration order, not its keys. Each reader is single-threaded.
class OrdinalAccessHolder : public SequentialIteratorHolder {
 public:
  class Reader {
   public:
    using Pointer = std::unique_ptr<Reader>;
    virtual ~Reader() = default;

    // On success, data is valid until the next read/reset or reader
    // destruction. Consumers must copy it before then; it may be a provider's
    // scratch buffer.
    virtual int read(size_t ordinal, uint64_t *key, const void **data) = 0;

    // Release the current provider/buffers, retaining the ordinal mapping so
    // that a later dump can read the source again.
    virtual void reset() = 0;
  };

  ~OrdinalAccessHolder() override = default;

  // All errors must leave reader unchanged. NotImplemented must consume no
  // source data; other errors are not a request to fall back to
  // materialization.
  virtual int create_ordinal_reader(Reader::Pointer *reader) = 0;

  int create_sequential_iterator(
      IndexHolder::Iterator::Pointer * /*iter*/) override {
    return IndexError_NotImplemented;
  }
};

inline int CreateHolderIterator(IndexHolder *holder,
                                IndexHolder::Iterator::Pointer *out,
                                int null_error = IndexError_Runtime) {
  if (!holder || !out) return IndexError_InvalidArgument;
  if (auto *sequential = dynamic_cast<SequentialIteratorHolder *>(holder)) {
    IndexHolder::Iterator::Pointer candidate;
    const int ret = sequential->create_sequential_iterator(&candidate);
    if (ret != IndexError_NotImplemented) {
      if (ret != 0) return ret;
      if (!candidate) return null_error;
      *out = std::move(candidate);
      return 0;
    }
  }
  auto candidate = holder->create_iterator();
  if (!candidate) return null_error;
  *out = std::move(candidate);
  return 0;
}

// Some providers expose physical slots, including holes, to ordinary readers.
// Merge iterates only live rows but still uses count() as the source ID span.
class MergeIteratorHolder {
 public:
  virtual ~MergeIteratorHolder() = default;
  virtual int create_merge_iterator(IndexHolder::Iterator::Pointer *out) = 0;
};

inline int CreateMergeIterator(IndexHolder *holder,
                               IndexHolder::Iterator::Pointer *out,
                               int null_error = IndexError_Runtime) {
  if (auto *source = dynamic_cast<MergeIteratorHolder *>(holder)) {
    return source->create_merge_iterator(out);
  }
  return CreateHolderIterator(holder, out, null_error);
}

// Internal, optional capability; does not change the public IndexBuilder ABI.
// Allows callers to release cached dump-only lookup tables while keeping the
// built result and input filter plan intact for retry.
class DeferredDumpBuilder {
 public:
  virtual ~DeferredDumpBuilder() = default;

  // Release cached dump-only lookup tables while keeping the built result and
  // input filter plan intact for retry.
  virtual void release_deferred_dump_cache() {}
};

inline void ReleaseBuilderDeferredDumpCache(IndexBuilder *builder) {
  if (auto *deferred = dynamic_cast<DeferredDumpBuilder *>(builder)) {
    deferred->release_deferred_dump_cache();
  }
}

}  // namespace core
}  // namespace zvec
