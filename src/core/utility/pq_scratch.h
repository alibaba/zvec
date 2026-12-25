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

#include <ailego/algorithm/lloyd_cluster.h>
#include "temporary_buffer_storage.h"

namespace zvec::core {

// Keep the storage factory in core. Turbo only sees Lloyd's matrix contract.
// Small sample sets cost less to keep resident than to open a page table.
inline int CreatePqScratch(
    size_t bytes, std::shared_ptr<ailego::LloydClusterMatrixStorage> *out) {
  if (!out || !bytes) return IndexError_InvalidArgument;
  if (bytes <= TemporaryBufferStorage::EstimatedOverheadBytes(bytes)) {
    out->reset();
    return 0;
  }
  class PqMatrix final : public ailego::LloydClusterMatrixStorage {
   public:
    explicit PqMatrix(TemporaryBufferStorage::Pointer storage)
        : storage_(std::move(storage)) {}

    int read(size_t offset, void *out, size_t bytes) const override {
      return storage_->read(offset, out, bytes);
    }

    int write(size_t offset, const void *data, size_t bytes) override {
      return storage_->write(offset, data, bytes);
    }

   private:
    TemporaryBufferStorage::Pointer storage_;
  };

  TemporaryBufferStorage::Pointer storage;
  int ret =
      TemporaryBufferStorage::CreateWithDefault({}, "zvec-pq", bytes, &storage);
  if (ret == 0) *out = std::make_shared<PqMatrix>(std::move(storage));
  return ret;
}

}  // namespace zvec::core
