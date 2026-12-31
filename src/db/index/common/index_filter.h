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
#include <functional>
#include <memory>
#include <vector>


namespace zvec {


class IndexFilter {
 public:
  using Ptr = std::shared_ptr<IndexFilter>;

  IndexFilter() = default;

  virtual ~IndexFilter() = default;

  IndexFilter(const IndexFilter &) = delete;

  IndexFilter &operator=(const IndexFilter &) = delete;

  /**
   * @return true if the document is filtered (should be excluded)
   * @return false if the document is not filtered (should be included)
   */
  virtual bool is_filtered(uint64_t id) const = 0;

  //! Return true when is_filtered_batch() provides a faster batch path and is
  //! safe for speculative evaluation (before dynamic threshold tightening or
  //! early exit). Filters with side effects or strict short-circuit error
  //! semantics should return false.
  virtual bool has_fast_batch_filter() const {
    return false;
  }

  //! Write one exclusion flag per input ID to `out_filtered[0..count)` in
  //! request order (non-zero = excluded, 0 = kept). Default falls back to
  //! scalar is_filtered().
  virtual void is_filtered_batch(const uint64_t *ids, size_t count,
                                 uint8_t *out_filtered) const {
    for (size_t i = 0; i < count; ++i) {
      out_filtered[i] = is_filtered(ids[i]);
    }
  }

  // Collects local offsets `off` in `[0, count)` whose row `base_row + off` is
  // NOT filtered, returning false early as soon as more than `max_live` live
  // rows are found. Returns true when at most `max_live` live rows exist.
  virtual bool collect_unfiltered_offsets_bounded(
      uint64_t base_row, size_t count, size_t max_live,
      std::vector<uint32_t> *out_offsets) const {
    out_offsets->clear();
    for (size_t i = 0; i < count; ++i) {
      if (!is_filtered(base_row + static_cast<uint64_t>(i))) {
        if (out_offsets->size() >= max_live) {
          return false;
        }
        out_offsets->push_back(static_cast<uint32_t>(i));
      }
    }
    return true;
  }

  /**
   * Count how many of `ids` are filtered out.
   *
   * The default implementation calls is_filtered() per id. Subclasses backed by
   * a shared structure (e.g. the delete-store bitmap) can override this to do a
   * single lock acquisition / batch lookup instead of one per id.
   *
   * @return number of ids for which is_filtered() is true
   */
  virtual uint64_t count_filtered(const std::vector<uint64_t> &ids) const {
    uint64_t count = 0;
    for (auto id : ids) {
      if (is_filtered(id)) {
        ++count;
      }
    }
    return count;
  }
};

class EasyIndexFilter : public IndexFilter {
 public:
  using FilterFunction = std::function<bool(uint64_t)>;

  /**
   * Create an IndexFilter::Ptr from a lambda expression or function
   * @param filter_func A function that takes a uint64_t id and returns true
   *                    if the document should be filtered (excluded)
   */
  static IndexFilter::Ptr Create(FilterFunction filter_func) {
    return std::make_shared<EasyIndexFilter>(std::move(filter_func));
  }

  /**
   * Constructor that takes a filter function
   * @param filter_func A function that takes a uint64_t id and returns true
   *                    if the document should be filtered (excluded)
   */
  explicit EasyIndexFilter(FilterFunction filter_func)
      : filter_func_(std::move(filter_func)) {}

  /**
   * Check if a document should be filtered
   * @param id The document ID
   * @return true if the document should be filtered (excluded)
   * @return false if the document should not be filtered (included)
   */
  bool is_filtered(uint64_t id) const override {
    return filter_func_(id);
  }

 private:
  FilterFunction filter_func_;
};


}  // namespace zvec
