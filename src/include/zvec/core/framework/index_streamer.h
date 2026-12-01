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

#include <memory>
#include <zvec/core/framework/index_context.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_runner.h>
#include <zvec/core/framework/index_stats.h>

namespace zvec {
namespace turbo {
class Quantizer;
}  // namespace turbo
namespace core {

/*! Index Streamer
 */
class IndexStreamer : public IndexRunner {
 public:
  //! Index Streamer Pointer
  typedef std::shared_ptr<IndexStreamer> Pointer;

  class PreparedAdd {
   public:
    virtual ~PreparedAdd() = default;
    // The index must stay open until the operation is committed or dropped.
    // Dropping the handle does not publish the target vector.
    virtual void commit() noexcept = 0;
  };

  //! Destructor
  ~IndexStreamer() override = default;

  //! Report a failed query context admission with its original status.
  virtual int create_context_with_status(Context::Pointer &context) const {
    context = create_context();
    return context ? 0 : IndexError_Runtime;
  }

  virtual int get_sparse_doc_count(uint32_t *count) const {
    auto provider = create_sparse_provider();
    if (!provider) return IndexError_Runtime;
    *count = provider->count();
    return 0;
  }

  //! Initialize the streamer
  virtual int init(const IndexMeta & /*meta*/,
                   const ailego::Params & /*params*/) {
    return IndexError_NotImplemented;
  }

  //! Initialize the streamer with a quantizer for distance computation
  virtual int init(
      const IndexMeta & /*meta*/, const ailego::Params & /*params*/,
      const std::shared_ptr<zvec::turbo::Quantizer> & /*quantizer*/) {
    return IndexError_NotImplemented;
  }

  //! Bind a provider which supplies the original vectors to build the
  //! index from. Default implementation reports not implemented.
  virtual int set_provider(IndexProvider::Pointer /*provider*/,
                           const IndexMeta & /*provider_meta*/) {
    return IndexError_NotImplemented;
  }

  //! Original build vectors keyed by destination ID, when supplied.
  virtual IndexProvider::Pointer original_provider() const {
    return nullptr;
  }

  //! Open a index from storage
  virtual int open(IndexStorage::Pointer stg) = 0;

  //! Open with explicit access intent. Legacy streamers retain their open
  //! behavior; implementations may skip build-only state for read-only use.
  virtual int open(IndexStorage::Pointer stg, bool /*read_only*/) {
    return open(stg);
  }

  //! Flush index
  virtual int flush(uint64_t check_point) = 0;

  //! Close index
  virtual int close() = 0;

  //! Persist converter/reformer parameters learned after opening a target.
  virtual void merge_trained_meta(const IndexMeta & /*meta*/) {}

  //! Retrieve meta of index
  virtual const IndexMeta &meta() const = 0;

  virtual int prepare_add_with_id(uint32_t, const void *,
                                  const IndexQueryMeta &, Context::Pointer &,
                                  std::unique_ptr<PreparedAdd> *) {
    return IndexError_NotImplemented;
  }

  virtual int prepare_add_with_id(uint32_t, uint32_t, const uint32_t *,
                                  const void *, const IndexQueryMeta &,
                                  Context::Pointer &,
                                  std::unique_ptr<PreparedAdd> *) {
    return IndexError_NotImplemented;
  }

  //! Release an unsuccessful open without persisting streamer metadata.
  //! The storage owner closes its handle afterwards. Streamers whose normal
  //! cleanup performs allocating persistence must override this rollback hook.
  virtual int abort_open() {
    return cleanup();
  }
};

}  // namespace core
}  // namespace zvec
